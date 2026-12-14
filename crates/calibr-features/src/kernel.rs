//! Strict kernel boundary isolating all `cadr::brep` arena, topology, and transform operations.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4, PI, TAU};

use cadr::brep::{
    BooleanOp, BoundaryContinuity, BoundaryContinuityConstraint, BoundaryFillSpec, BrepError,
    BrepModel, CoEdge, Curve, Curve2d, DEFAULT_EXACT_TOL, Edge, EdgeEvolution, EdgeId,
    EdgeSignature, EndCondition, EntityKind, EvolutionHistory, EvolutionKind, ExtrudeConfig, Face,
    FaceEvolution, FaceId, FaceSignature, HoleKind, HoleSpec, LocalRole, Loop, MassProperties,
    NurbsLoftSpec, NurbsSweepSpec, OriginFeature, PathChain, PersistentRef, Profile2d,
    ProfileLoop2d, ProfileSegment2d, RadiusLaw, RevolveConfig, SewConfig, Shell, ShellId,
    ShellOffsetConfig, Solid, SolidId, Surface, SurfaceExtendSide, SurfaceKind, TessellationLod,
    TopoTag, TriangleBvh, Vertex, VertexEvolution, VertexId, VertexSignature, boolean_solids,
    chamfer_edges, combine_mass_properties, extend_surface, extrude_profile, fill_surface_g2,
    fillet_edges, fillet_edges_variable, hole_feature, knit_faces, loft_nurbs_solid, make_cone,
    make_sphere, make_torus, offset_solid, revolve_profile, sew_faces, shell_solid,
    sweep_nurbs_solid, sweep_nurbs_surface, sweep_nurbs_two_rail_surface,
    sweep_profile_along_chain, thicken_open_shell, trim_mutual_surfaces,
};
use cadr::nurbs::{NurbsCurve, NurbsCurve2d, NurbsSurface};
use cadr::predicates::{ExactPlane, ExactRational};
use calibr_model::{BodyId, ContentHash, EntityAnchor, FeatureId, PtnResolution, PtnResolver};

use crate::error::FeatureError;
use crate::spec::{
    BoundaryContinuitySpec, BoundarySurfaceSpec, ConeSpec, DraftSpec, FarSideSeatSpec,
    FilletRadiusLaw, HelixThreadSpec, LoftSurfaceSpec, NurbsLoftEndCondition, NurbsLoftFeatureSpec,
    NurbsSectionSpec, NurbsSweepFeatureSpec, PrismSpec, RibSide, RibSpec, SphereSpec,
    SurfaceExtendSideSpec, SurfaceExtendSpec, SurfaceKnitSpec, SurfaceTrimSpec, SweepSurfaceSpec,
    Text3dSpec, ThickenSpec, TorusSpec, WedgeSpec,
};

const ISO_TOL: f64 = 1e-8;
const AXIS_DEGEN_TOL: f64 = 1e-12;

struct SolidAdjacency {
    face_adj: BTreeMap<FaceId, BTreeSet<FaceId>>,
    edge_faces: BTreeMap<EdgeId, BTreeSet<FaceId>>,
    vertex_edges: BTreeMap<VertexId, BTreeSet<EdgeId>>,
    vertex_faces: BTreeMap<VertexId, BTreeSet<FaceId>>,
}

/// Analytic cylinder parameters and axial span extracted from a cylindrical B-Rep face.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CylinderFaceInfo {
    /// Point on the cylinder axis in millimeters.
    pub origin: [f64; 3],
    /// Unit cylinder axis direction vector.
    pub axis: [f64; 3],
    /// Cylinder radius in millimeters.
    pub radius: f64,
    /// `true` for an exterior boss cylinder, `false` for an interior bore cylinder.
    pub is_exterior_boss: bool,
    /// Minimum axial projection `(p - origin) . axis` over the face's vertices.
    pub s_min: f64,
    /// Maximum axial projection `(p - origin) . axis` over the face's vertices.
    pub s_max: f64,
}

type PlaneFaceEntry = (FaceId, [f64; 3], [f64; 3]);

/// Owned `cadr::brep` solid paired with its arena [`BrepModel`].
#[derive(Debug, Clone)]
pub struct KernelSolid {
    /// Arena model storing all B-Rep entities referenced by [`Self::solid`].
    pub model: BrepModel,
    /// Handle to the closed solid inside [`Self::model`].
    pub solid: SolidId,
}

impl KernelSolid {
    /// Wraps an existing `solid` inside `model` after checking that the solid handle is live.
    pub fn new(model: BrepModel, solid: SolidId) -> Result<Self, FeatureError> {
        if !model.solids.contains(solid) {
            return Err(FeatureError::Kernel(BrepError::InvalidEntityId(format!(
                "missing solid {solid:?}"
            ))));
        }
        Ok(Self { model, solid })
    }

    /// Returns `(vertices, edges, faces)` counts reachable from [`Self::solid`].
    pub fn topology_counts(&self) -> (usize, usize, usize) {
        let Some(solid) = self.model.solids.get(self.solid) else {
            return (0, 0, 0);
        };
        let mut verts = BTreeSet::new();
        let mut edges = BTreeSet::new();
        let mut faces = BTreeSet::new();

        for sh_id in std::iter::once(solid.outer_shell).chain(solid.inner_shells.iter().copied()) {
            let Some(shell) = self.model.shells.get(sh_id) else {
                continue;
            };
            for &fid in &shell.faces {
                faces.insert(fid);
                let Some(face) = self.model.faces.get(fid) else {
                    continue;
                };
                for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied())
                {
                    let Ok(ces) = self.model.loop_coedges(lid) else {
                        continue;
                    };
                    for ce_id in ces {
                        let Some(ce) = self.model.coedges.get(ce_id) else {
                            continue;
                        };
                        edges.insert(ce.edge);
                        if let Some(edge) = self.model.edges.get(ce.edge) {
                            verts.insert(edge.start);
                            verts.insert(edge.end);
                        }
                    }
                }
            }
        }

        (verts.len(), edges.len(), faces.len())
    }

    /// Validates closedness, edge radial degree, orientation, and Euler-Poincare invariants.
    pub fn validate(&self) -> Result<(), FeatureError> {
        let report = self
            .model
            .check_manifold_and_euler(self.solid)
            .map_err(|err| match err {
                BrepError::NonManifoldEdge(msg) | BrepError::OpenShell(msg) => {
                    FeatureError::NonManifold(msg)
                }
                other => FeatureError::Kernel(other),
            })?;
        if !report.volume.is_finite() || report.volume <= 0.0 {
            return Err(FeatureError::NonManifold(format!(
                "solid has non-positive volume {}",
                report.volume
            )));
        }
        Ok(())
    }

    /// Validates an open surface shell: solid handle is live and contains at least one face.
    pub fn validate_open_shell(&self) -> Result<(), FeatureError> {
        if !self.model.solids.contains(self.solid) {
            return Err(FeatureError::Kernel(BrepError::InvalidEntityId(format!(
                "missing open shell carrier solid {:?}",
                self.solid
            ))));
        }
        if self.face_ids().is_empty() {
            return Err(FeatureError::NonManifold(
                "open surface shell contains zero faces".to_string(),
            ));
        }
        Ok(())
    }

    /// Computes zero-volume mass properties (`volume = 0.0`, `mass = 0.0`) and bounding box
    /// for an open surface shell body.
    pub fn open_shell_mass_properties(&self, density: f64) -> Result<MassProperties, FeatureError> {
        if !density.is_finite() || density <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "density must be finite and positive, got {density}"
            )));
        }
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for vid in self.vertex_ids() {
            if let Some(v) = self.model.vertices.get(vid) {
                for k in 0..3 {
                    bmin[k] = bmin[k].min(v.point[k]);
                    bmax[k] = bmax[k].max(v.point[k]);
                }
            }
        }
        if !bmin[0].is_finite() {
            bmin = [0.0; 3];
            bmax = [0.0; 3];
        }
        let centroid = [
            0.5 * (bmin[0] + bmax[0]),
            0.5 * (bmin[1] + bmax[1]),
            0.5 * (bmin[2] + bmax[2]),
        ];
        Ok(MassProperties {
            volume: 0.0,
            surface_area: 0.0,
            mass: 0.0,
            density,
            centroid,
            inertia_origin: [[0.0; 3]; 3],
            inertia_centroid: [[0.0; 3]; 3],
            principal_moments: [0.0; 3],
            principal_axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            bounding_box: (bmin, bmax),
        })
    }

    /// Computes a deterministic BLAKE3 digest for an open surface shell using precomputed `mass`.
    pub fn canonical_open_shell_hash(
        &self,
        mass: &MassProperties,
    ) -> Result<ContentHash, FeatureError> {
        let (v_cnt, e_cnt, f_cnt) = self.topology_counts();
        let verts = self.vertex_ids();
        let faces = self.face_ids();

        let mut coords: Vec<[f64; 3]> = Vec::with_capacity(verts.len());
        for vid in verts {
            let p = self
                .model
                .vertices
                .get(vid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {vid:?}")))?;
            coords.push(canonical_vec3(p.point));
        }
        coords.sort_by(cmp_vec3);

        let mut face_kinds: Vec<u8> = Vec::with_capacity(faces.len());
        for fid in faces {
            let face = self
                .model
                .faces
                .get(fid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
            face_kinds.push(surface_kind_tag(face.surface.kind()));
        }
        face_kinds.sort_unstable();

        let mut hasher = blake3::Hasher::new();
        hasher.update(b"calibr-kernel-open-shell-v1");
        hasher.update(&(v_cnt as u64).to_le_bytes());
        hasher.update(&(e_cnt as u64).to_le_bytes());
        hasher.update(&(f_cnt as u64).to_le_bytes());
        hasher.update(&(coords.len() as u64).to_le_bytes());
        for c in coords {
            hash_vec3(&mut hasher, c);
        }
        hasher.update(&(face_kinds.len() as u64).to_le_bytes());
        hasher.update(&face_kinds);
        hash_mass_properties(&mut hasher, mass);

        Ok(ContentHash(*hasher.finalize().as_bytes()))
    }

    /// Computes exact integral mass properties for uniform `density` (mass per cubic length unit).
    pub fn mass_properties(&self, density: f64) -> Result<MassProperties, FeatureError> {
        if !density.is_finite() || density <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "density must be finite and positive, got {density}"
            )));
        }
        Ok(self.model.mass_properties(self.solid, density)?)
    }

    /// Computes a deterministic BLAKE3 digest over sorted vertex coordinates, topology counts,
    /// surface classifications, and exact mass properties.
    pub fn canonical_hash(&self, density: f64) -> Result<ContentHash, FeatureError> {
        let (v_cnt, e_cnt, f_cnt) = self.topology_counts();
        let verts = self.vertex_ids();
        let faces = self.face_ids();
        let mass = self.mass_properties(density)?;

        let mut coords: Vec<[f64; 3]> = Vec::with_capacity(verts.len());
        for vid in verts {
            let p = self
                .model
                .vertices
                .get(vid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {vid:?}")))?;
            coords.push(canonical_vec3(p.point));
        }
        coords.sort_by(cmp_vec3);

        let mut face_kinds: Vec<u8> = Vec::with_capacity(faces.len());
        for fid in faces {
            let face = self
                .model
                .faces
                .get(fid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
            face_kinds.push(surface_kind_tag(face.surface.kind()));
        }
        face_kinds.sort_unstable();

        let mut hasher = blake3::Hasher::new();
        hasher.update(b"calibr-kernel-solid-v1");
        hasher.update(&(v_cnt as u64).to_le_bytes());
        hasher.update(&(e_cnt as u64).to_le_bytes());
        hasher.update(&(f_cnt as u64).to_le_bytes());
        hasher.update(&(coords.len() as u64).to_le_bytes());
        for c in coords {
            hash_vec3(&mut hasher, c);
        }
        hasher.update(&(face_kinds.len() as u64).to_le_bytes());
        hasher.update(&face_kinds);
        hash_mass_properties(&mut hasher, &mass);

        Ok(ContentHash(*hasher.finalize().as_bytes()))
    }

    /// Returns all face handles belonging to [`Self::solid`] in deterministic shell order.
    pub fn face_ids(&self) -> Vec<FaceId> {
        let Some(solid) = self.model.solids.get(self.solid) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for sh_id in std::iter::once(solid.outer_shell).chain(solid.inner_shells.iter().copied()) {
            if let Some(shell) = self.model.shells.get(sh_id) {
                out.extend_from_slice(&shell.faces);
            }
        }
        out
    }

    /// Returns all distinct edge handles belonging to [`Self::solid`] in deterministic order.
    pub fn edge_ids(&self) -> Vec<EdgeId> {
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for fid in self.face_ids() {
            let Some(face) = self.model.faces.get(fid) else {
                continue;
            };
            for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied()) {
                let Ok(ces) = self.model.loop_coedges(lid) else {
                    continue;
                };
                for ce_id in ces {
                    if let Some(ce) = self.model.coedges.get(ce_id)
                        && seen.insert(ce.edge)
                    {
                        out.push(ce.edge);
                    }
                }
            }
        }
        out
    }

    /// Returns all distinct vertex handles belonging to [`Self::solid`] in deterministic order.
    pub fn vertex_ids(&self) -> Vec<VertexId> {
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for eid in self.edge_ids() {
            if let Some(edge) = self.model.edges.get(eid) {
                if seen.insert(edge.start) {
                    out.push(edge.start);
                }
                if seen.insert(edge.end) {
                    out.push(edge.end);
                }
            }
        }
        out
    }

    /// Returns `(origin, outward_normal)` for planar face `face_id`.
    pub fn face_plane_info(&self, face_id: FaceId) -> Result<([f64; 3], [f64; 3]), FeatureError> {
        let face = self
            .model
            .faces
            .get(face_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;
        let Surface::Plane { origin, .. } = face.surface else {
            return Err(FeatureError::UnsupportedFeature(format!(
                "face {face_id:?} is {:?}, expected Plane",
                face.surface.kind()
            )));
        };
        Ok((origin, face.face_normal_at(0.0, 0.0)))
    }

    /// Returns the [`SurfaceKind`] of `face_id`.
    pub fn face_surface_kind(&self, face_id: FaceId) -> Result<SurfaceKind, FeatureError> {
        let face = self
            .model
            .faces
            .get(face_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;
        Ok(face.surface.kind())
    }

    /// Returns `(origin, unit_axis)` for a cylindrical or conical face `face_id`.
    pub fn face_axis_info(&self, face_id: FaceId) -> Result<([f64; 3], [f64; 3]), FeatureError> {
        let face = self
            .model
            .faces
            .get(face_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;
        match face.surface {
            Surface::Cylinder { origin, axis, .. } => {
                Ok((origin, normalize3(axis, "cylinder axis")?))
            }
            Surface::Cone { apex, axis, .. } => Ok((apex, normalize3(axis, "cone axis")?)),
            _ => Err(FeatureError::UnsupportedFeature(format!(
                "face {face_id:?} is {:?}, expected Cylinder or Cone for axis extraction",
                face.surface.kind()
            ))),
        }
    }

    /// Returns analytic cylinder geometry and axial span for cylindrical face `face_id`.
    pub fn face_cylinder_info(&self, face_id: FaceId) -> Result<CylinderFaceInfo, FeatureError> {
        let face = self
            .model
            .faces
            .get(face_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;
        let Surface::Cylinder {
            origin,
            axis,
            radius,
            ..
        } = face.surface
        else {
            return Err(FeatureError::UnsupportedFeature(format!(
                "face {face_id:?} is {:?}, expected Cylinder",
                face.surface.kind()
            )));
        };
        let a_hat = normalize3(axis, "cylinder axis")?;
        let mut s_min = f64::INFINITY;
        let mut s_max = f64::NEG_INFINITY;
        for eid in self.face_edge_ids(face_id)? {
            let edge = self
                .model
                .edges
                .get(eid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
            for vid in [edge.start, edge.end] {
                let pt = vpt(&self.model, vid)?;
                let s = dot3(sub3(pt, origin), a_hat);
                s_min = s_min.min(s);
                s_max = s_max.max(s);
            }
        }
        if !s_min.is_finite() || !s_max.is_finite() || s_max - s_min <= 1e-6 {
            return Err(FeatureError::NonManifold(format!(
                "cylindrical face {face_id:?} has degenerate axial span [{s_min}, {s_max}]"
            )));
        }
        Ok(CylinderFaceInfo {
            origin,
            axis: a_hat,
            radius,
            is_exterior_boss: face.sense,
            s_min,
            s_max,
        })
    }

    /// Deletes a fillet (`Cylinder`) or chamfer (`Plane` bevel) face `face_id` by extending
    /// its two adjacent planar faces to their sharp intersection edge and healing the solid
    /// directly in B-Rep topology.
    pub fn delete_blend_face_and_heal(
        &self,
        face_id: FaceId,
        origin: OriginFeature,
    ) -> Result<Option<(KernelSolid, EvolutionHistory)>, FeatureError> {
        let face = self
            .model
            .faces
            .get(face_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;
        if !face.inner_loops.is_empty() {
            return Ok(None);
        }
        let adj_faces = self.adjacent_face_ids(face_id)?;
        if adj_faces.len() < 2 {
            return Ok(None);
        }

        let mut adj_planes: Vec<(FaceId, [f64; 3], [f64; 3])> = Vec::new();
        for &afid in &adj_faces {
            if let Ok((orig, norm)) = self.face_plane_info(afid) {
                adj_planes.push((afid, orig, norm));
            }
        }
        if adj_planes.len() < 2 {
            return Ok(None);
        }

        let (f1_info, f2_info, a_hat) = match face.surface {
            Surface::Cylinder { axis, .. } => {
                let c_axis = normalize3(axis, "fillet cylinder axis")?;
                let side_planes: Vec<(FaceId, [f64; 3], [f64; 3])> = adj_planes
                    .iter()
                    .copied()
                    .filter(|&(_, _, n)| dot3(n, c_axis).abs() <= 1e-3)
                    .collect();
                let Some((p1, p2)) = find_non_parallel_plane_pair(&side_planes) else {
                    return Ok(None);
                };
                (p1, p2, c_axis)
            }
            Surface::Plane { .. } => {
                let (_, n_b) = self.face_plane_info(face_id)?;
                let bevel_planes: Vec<(FaceId, [f64; 3], [f64; 3])> = adj_planes
                    .iter()
                    .copied()
                    .filter(|&(_, _, n)| {
                        let d = dot3(n, n_b).abs();
                        d > 1e-3 && d < 1.0 - 1e-4
                    })
                    .collect();
                let mut found = None;
                'outer: for i in 0..bevel_planes.len() {
                    for j in (i + 1)..bevel_planes.len() {
                        let cross = cross3(bevel_planes[i].2, bevel_planes[j].2);
                        let clen = norm3(cross);
                        if clen > 1e-4 {
                            let axis = [cross[0] / clen, cross[1] / clen, cross[2] / clen];
                            if dot3(axis, n_b).abs() <= 1e-3 {
                                found = Some((bevel_planes[i], bevel_planes[j], axis));
                                break 'outer;
                            }
                        }
                    }
                }
                let Some((p1, p2, axis)) = found else {
                    return Ok(None);
                };
                (p1, p2, axis)
            }
            _ => return Ok(None),
        };

        let (f1_id, o1, n1) = f1_info;
        let (f2_id, o2, n2) = f2_info;

        let blend_edges: Vec<EdgeId> = self.face_edge_ids(face_id)?;
        if blend_edges.len() != 4 {
            return Ok(None);
        }
        let blend_edge_set: BTreeSet<EdgeId> = blend_edges.iter().copied().collect();
        let f1_edges: BTreeSet<EdgeId> = self.face_edge_ids(f1_id)?.into_iter().collect();
        let f2_edges: BTreeSet<EdgeId> = self.face_edge_ids(f2_id)?.into_iter().collect();

        let Some(e1) = blend_edge_set.intersection(&f1_edges).next().copied() else {
            return Ok(None);
        };
        let Some(e2) = blend_edge_set.intersection(&f2_edges).next().copied() else {
            return Ok(None);
        };
        if e1 == e2 {
            return Ok(None);
        }

        let e1_rec = self
            .model
            .edges
            .get(e1)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {e1:?}")))?;
        let e2_rec = self
            .model
            .edges
            .get(e2)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {e2:?}")))?;

        let (v1_lo, v1_hi) = if dot3(vpt(&self.model, e1_rec.start)?, a_hat)
            <= dot3(vpt(&self.model, e1_rec.end)?, a_hat)
        {
            (e1_rec.start, e1_rec.end)
        } else {
            (e1_rec.end, e1_rec.start)
        };
        let (v2_lo, v2_hi) = if dot3(vpt(&self.model, e2_rec.start)?, a_hat)
            <= dot3(vpt(&self.model, e2_rec.end)?, a_hat)
        {
            (e2_rec.start, e2_rec.end)
        } else {
            (e2_rec.end, e2_rec.start)
        };

        let s_lo = dot3(vpt(&self.model, v1_lo)?, a_hat);
        let s_hi = dot3(vpt(&self.model, v1_hi)?, a_hat);
        if (s_hi - s_lo).abs() <= 1e-6 {
            return Ok(None);
        }

        let d1 = dot3(n1, o1);
        let d2 = dot3(n2, o2);
        let Some(p_sharp_lo) = solve_3x3_planes(n1, d1, n2, d2, a_hat, s_lo) else {
            return Ok(None);
        };
        let Some(p_sharp_hi) = solve_3x3_planes(n1, d1, n2, d2, a_hat, s_hi) else {
            return Ok(None);
        };

        // Rebuild BrepModel contracting (v1_lo, v2_lo) -> v_sharp_lo, (v1_hi, v2_hi) -> v_sharp_hi,
        // (e1, e2) -> e_sharp, dropping the 2 cap blend edges and face_id.
        let mut dst = BrepModel::new();
        let (new_solid, new_shell) = dst.create_solid_shell();
        let mut v_map: BTreeMap<VertexId, VertexId> = BTreeMap::new();
        let v_sharp_lo = dst.add_vertex(p_sharp_lo)?;
        let v_sharp_hi = dst.add_vertex(p_sharp_hi)?;
        v_map.insert(v1_lo, v_sharp_lo);
        v_map.insert(v2_lo, v_sharp_lo);
        v_map.insert(v1_hi, v_sharp_hi);
        v_map.insert(v2_hi, v_sharp_hi);

        let moved_old_verts: BTreeSet<VertexId> =
            [v1_lo, v2_lo, v1_hi, v2_hi].into_iter().collect();
        for old_vid in self.vertex_ids() {
            if v_map.contains_key(&old_vid) {
                continue;
            }
            let old_v =
                self.model.vertices.get(old_vid).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing vertex {old_vid:?}"))
                })?;
            let new_vid = dst.vertices.insert(Vertex {
                point: old_v.point,
                exact: old_v.exact.clone(),
            });
            v_map.insert(old_vid, new_vid);
        }

        let sharp_dir = sub3(p_sharp_hi, p_sharp_lo);
        let sharp_len = norm3(sharp_dir);
        let e_sharp = dst.add_edge(
            v_sharp_lo,
            v_sharp_hi,
            Curve::line(p_sharp_lo, sharp_dir)?,
            (0.0, sharp_len),
        );

        let mut e_map: BTreeMap<EdgeId, Option<(EdgeId, bool)>> = BTreeMap::new();
        for old_eid in self.edge_ids() {
            let old_e =
                self.model.edges.get(old_eid).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing edge {old_eid:?}"))
                })?;
            if old_eid == e1 || old_eid == e2 {
                let flip = v_map[&old_e.start] == v_sharp_hi;
                e_map.insert(old_eid, Some((e_sharp, flip)));
                continue;
            }
            let ns = v_map[&old_e.start];
            let ne = v_map[&old_e.end];
            if ns == ne {
                // Collapsed blend end-cap arc/line edge.
                e_map.insert(old_eid, None);
                continue;
            }
            let touched =
                moved_old_verts.contains(&old_e.start) || moved_old_verts.contains(&old_e.end);
            let new_eid = if touched {
                let ps = vpt(&dst, ns)?;
                let pe = vpt(&dst, ne)?;
                let d = sub3(pe, ps);
                let l = norm3(d);
                if !l.is_finite() || l <= 1e-6 {
                    return Ok(None);
                }
                dst.add_edge(ns, ne, Curve::line(ps, d)?, (0.0, l))
            } else {
                dst.add_edge(ns, ne, old_e.curve.clone(), old_e.t_range)
            };
            e_map.insert(old_eid, Some((new_eid, false)));
        }

        let mut f_map: BTreeMap<FaceId, FaceId> = BTreeMap::new();
        for old_fid in self.face_ids() {
            if old_fid == face_id {
                continue;
            }
            let old_face =
                self.model.faces.get(old_fid).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing face {old_fid:?}"))
                })?;
            let outer_ces = self.model.loop_coedges(old_face.outer_loop)?;
            let mut mapped_outer = Vec::with_capacity(outer_ces.len());
            for ce_id in outer_ces {
                let ce = self.model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                if let Some((new_eid, flip)) = e_map[&ce.edge] {
                    let is_planar = old_face.surface.kind() == SurfaceKind::Plane;
                    let pc = if is_planar { None } else { ce.pcurve.clone() };
                    mapped_outer.push((new_eid, ce.sense ^ flip, pc));
                }
            }
            let mut mapped_inners = Vec::with_capacity(old_face.inner_loops.len());
            for &in_lid in &old_face.inner_loops {
                let ces = self.model.loop_coedges(in_lid)?;
                let mut inner_vec = Vec::with_capacity(ces.len());
                for ce_id in ces {
                    let ce = self.model.coedges.get(ce_id).ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                    })?;
                    if let Some((new_eid, flip)) = e_map[&ce.edge] {
                        let is_planar = old_face.surface.kind() == SurfaceKind::Plane;
                        let pc = if is_planar { None } else { ce.pcurve.clone() };
                        inner_vec.push((new_eid, ce.sense ^ flip, pc));
                    }
                }
                mapped_inners.push(inner_vec);
            }
            let new_fid = dst.add_face_with_loops(
                new_shell,
                old_face.surface.clone(),
                old_face.sense,
                &mapped_outer,
                &mapped_inners,
            )?;
            f_map.insert(old_fid, new_fid);
        }

        let out = KernelSolid::new(dst, new_solid)?;
        out.validate()?;

        let mut hist = EvolutionHistory::new();
        hist.push_face(FaceEvolution {
            source: TopoTag::from_face(0, face_id),
            kind: EvolutionKind::Deleted,
            results: Vec::new(),
            signature: self.face_signature(face_id).ok(),
        });
        for (&old_fid, &new_fid) in &f_map {
            hist.push_face(FaceEvolution {
                source: TopoTag::from_face(0, old_fid),
                kind: EvolutionKind::Modified,
                results: vec![new_fid],
                signature: self.face_signature(old_fid).ok(),
            });
        }
        for (&old_eid, mapped) in &e_map {
            match mapped {
                Some((new_eid, _)) => hist.push_edge(EdgeEvolution {
                    source: TopoTag::from_edge(0, old_eid),
                    kind: EvolutionKind::Modified,
                    results: vec![*new_eid],
                    signature: None,
                }),
                None => hist.push_edge(EdgeEvolution {
                    source: TopoTag::from_edge(0, old_eid),
                    kind: EvolutionKind::Deleted,
                    results: Vec::new(),
                    signature: None,
                }),
            }
        }
        let _ = origin;
        Ok(Some((out, hist)))
    }

    /// Extracts an oriented [`Profile2d`] and outward unit normal for planar face `face_id`.
    pub fn planar_face_profile(
        &self,
        face_id: FaceId,
    ) -> Result<(Profile2d, [f64; 3]), FeatureError> {
        let face = self
            .model
            .faces
            .get(face_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;
        let Surface::Plane {
            origin,
            normal,
            u_axis,
            v_axis,
        } = face.surface
        else {
            return Err(FeatureError::UnsupportedFeature(format!(
                "face {face_id:?} is {:?}, expected Plane",
                face.surface.kind()
            )));
        };

        let (v_prof, out_normal) = if face.sense {
            (v_axis, normal)
        } else {
            (neg3(v_axis), neg3(normal))
        };

        let outer =
            self.extract_planar_profile_loop(face.outer_loop, origin, u_axis, v_prof, out_normal)?;
        let mut holes = Vec::with_capacity(face.inner_loops.len());
        for &in_lid in &face.inner_loops {
            holes.push(
                self.extract_planar_profile_loop(in_lid, origin, u_axis, v_prof, out_normal)?,
            );
        }
        let profile = Profile2d::new(origin, u_axis, v_prof, outer, holes)?;
        Ok((profile, out_normal))
    }

    fn extract_planar_profile_loop(
        &self,
        loop_id: cadr::brep::LoopId,
        origin: [f64; 3],
        u_axis: [f64; 3],
        v_axis: [f64; 3],
        out_normal: [f64; 3],
    ) -> Result<ProfileLoop2d, FeatureError> {
        let ces = self.model.loop_coedges(loop_id)?;
        let mut segs = Vec::with_capacity(ces.len());

        for ce_id in ces {
            let ce =
                self.model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
            let edge =
                self.model.edges.get(ce.edge).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge))
                })?;
            let (vs, ve) = if ce.sense {
                (edge.start, edge.end)
            } else {
                (edge.end, edge.start)
            };
            let ps = self
                .model
                .vertices
                .get(vs)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {vs:?}")))?
                .point;
            let pe = self
                .model
                .vertices
                .get(ve)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {ve:?}")))?
                .point;

            let seg = match &edge.curve {
                Curve::Line { .. } => ProfileSegment2d::Line {
                    start: project_uv(ps, origin, u_axis, v_axis),
                    end: project_uv(pe, origin, u_axis, v_axis),
                },
                Curve::Circle {
                    center,
                    axis,
                    radius,
                    ..
                } => {
                    let c_uv = project_uv(*center, origin, u_axis, v_axis);
                    let ccw = (dot3(*axis, out_normal) > 0.0) == ce.sense;
                    let span = edge.t_range.1 - edge.t_range.0;
                    if edge.start == edge.end && (span - TAU).abs() <= 1e-6 {
                        ProfileSegment2d::Circle {
                            center: c_uv,
                            radius: *radius,
                            ccw,
                        }
                    } else {
                        let uv_s = project_uv(ps, origin, u_axis, v_axis);
                        let start_angle = (uv_s[1] - c_uv[1]).atan2(uv_s[0] - c_uv[0]);
                        let sweep = if ccw { span } else { -span };
                        ProfileSegment2d::Arc {
                            center: c_uv,
                            radius: *radius,
                            start_angle,
                            sweep,
                        }
                    }
                }
                Curve::Nurbs(nc) => {
                    let sliced = slice_nurbs3_for_edge(nc, edge.t_range)?;
                    let oriented = if ce.sense { sliced } else { sliced.reverse() };
                    let ctrl_2d: Vec<[f64; 3]> = oriented
                        .control_points()
                        .iter()
                        .map(|&[wx, wy, wz, w]| {
                            let p = [wx / w, wy / w, wz / w];
                            let uv = project_uv(p, origin, u_axis, v_axis);
                            [uv[0] * w, uv[1] * w, w]
                        })
                        .collect();
                    let nc2 =
                        NurbsCurve2d::new(oriented.degree(), oriented.knots().to_vec(), ctrl_2d)
                            .map_err(BrepError::from)?;
                    ProfileSegment2d::Nurbs(nc2)
                }
                Curve::Ellipse { .. } => {
                    return Err(FeatureError::UnsupportedFeature(
                        "elliptical edge loops are not supported in planar profile extraction"
                            .to_string(),
                    ));
                }
            };
            segs.push(seg);
        }

        Ok(ProfileLoop2d::from_segments(segs)?)
    }

    /// Resolves a face [`EntityAnchor`] against `history` without silent fallback.
    pub fn resolve_face_anchor(
        &self,
        history: &[EvolutionHistory],
        anchor: &EntityAnchor,
        feature: FeatureId,
    ) -> Result<FaceId, FeatureError> {
        let resolution =
            PtnResolver::new().resolve_face_anchor_in_model(&self.model, history, anchor)?;
        unwrap_ptn_resolution(resolution, feature)
    }

    /// Resolves an edge [`EntityAnchor`] against `history` without silent fallback.
    pub fn resolve_edge_anchor(
        &self,
        history: &[EvolutionHistory],
        anchor: &EntityAnchor,
        feature: FeatureId,
    ) -> Result<EdgeId, FeatureError> {
        let resolution =
            PtnResolver::new().resolve_edge_anchor_in_model(&self.model, history, anchor)?;
        unwrap_ptn_resolution(resolution, feature)
    }

    /// Resolves a vertex [`EntityAnchor`] against `history` without silent fallback.
    pub fn resolve_vertex_anchor(
        &self,
        history: &[EvolutionHistory],
        anchor: &EntityAnchor,
        feature: FeatureId,
    ) -> Result<VertexId, FeatureError> {
        let resolution =
            PtnResolver::new().resolve_vertex_anchor_in_model(&self.model, history, anchor)?;
        unwrap_ptn_resolution(resolution, feature)
    }

    /// Finds the vertex whose coordinates lie closest to `point` within `tol`.
    pub fn matching_vertex_near(
        &self,
        point: [f64; 3],
        tol: f64,
    ) -> Result<VertexId, FeatureError> {
        check_finite3(point, "vertex probe point")?;
        if !tol.is_finite() || tol < 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "vertex probe tolerance must be finite and non-negative, got {tol}"
            )));
        }
        let mut best: Option<(f64, VertexId)> = None;
        for vid in self.vertex_ids() {
            if let Some(v) = self.model.vertices.get(vid) {
                let dist = norm3(sub3(v.point, point));
                if dist <= tol {
                    match best {
                        None => best = Some((dist, vid)),
                        Some((best_dist, best_vid))
                            if dist < best_dist - 1e-12
                                || ((dist - best_dist).abs() <= 1e-12 && vid < best_vid) =>
                        {
                            best = Some((dist, vid));
                        }
                        Some(_) => {}
                    }
                }
            }
        }
        best.map(|(_, vid)| vid).ok_or_else(|| {
            FeatureError::InvalidParameter(format!(
                "no vertex matched within {tol} mm of point {point:?}"
            ))
        })
    }

    /// Evaluates the 3D midpoint of `edge_id` along its curve domain.
    pub fn edge_midpoint(&self, edge_id: EdgeId) -> Result<[f64; 3], FeatureError> {
        let edge = self
            .model
            .edges
            .get(edge_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {edge_id:?}")))?;
        let t_mid = 0.5 * (edge.t_range.0 + edge.t_range.1);
        Ok(edge.curve.try_eval(t_mid)?)
    }

    /// Returns distinct neighboring face IDs adjacent to `face_id` across its boundary edges.
    pub fn adjacent_face_ids(&self, face_id: FaceId) -> Result<Vec<FaceId>, FeatureError> {
        let face = self
            .model
            .faces
            .get(face_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;
        let mut adj = BTreeSet::new();
        for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied()) {
            for ce_id in self.model.loop_coedges(lid)? {
                let ce = self.model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                for radial_ce_id in self.model.edge_coedges(ce.edge)? {
                    let radial_ce = self.model.coedges.get(radial_ce_id).ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing coedge {radial_ce_id:?}"))
                    })?;
                    let lp = self.model.loops.get(radial_ce.face_loop).ok_or_else(|| {
                        BrepError::InvalidEntityId(format!(
                            "missing loop {:?}",
                            radial_ce.face_loop
                        ))
                    })?;
                    if lp.face != face_id {
                        adj.insert(lp.face);
                    }
                }
            }
        }
        Ok(adj.into_iter().collect())
    }

    /// Returns all edge IDs bounding `face_id` in deterministic order.
    pub fn face_edge_ids(&self, face_id: FaceId) -> Result<Vec<EdgeId>, FeatureError> {
        let face = self
            .model
            .faces
            .get(face_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied()) {
            for ce_id in self.model.loop_coedges(lid)? {
                let ce = self.model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                if seen.insert(ce.edge) {
                    out.push(ce.edge);
                }
            }
        }
        Ok(out)
    }

    /// Detects whether planar face `face_id` is a simple boss cap or pocket floor whose side walls
    /// all terminate cleanly on a single parallel supporting plane, returning `(profile, signed_offset)`.
    pub fn find_healable_face_offset(
        &self,
        face_id: FaceId,
    ) -> Result<Option<(Profile2d, f64)>, FeatureError> {
        let face = self
            .model
            .faces
            .get(face_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;
        if !face.inner_loops.is_empty() || face.surface.kind() != SurfaceKind::Plane {
            return Ok(None);
        }
        let (profile, out_normal) = self.planar_face_profile(face_id)?;
        let face_origin = profile.plane_origin;
        let face_edges: BTreeSet<EdgeId> = self.face_edge_ids(face_id)?.into_iter().collect();
        let side_faces = self.adjacent_face_ids(face_id)?;
        if side_faces.is_empty() {
            return Ok(None);
        }

        let mut target_offset: Option<f64> = None;
        for &side_fid in &side_faces {
            let side_face = self.model.faces.get(side_fid).ok_or_else(|| {
                BrepError::InvalidEntityId(format!("missing side face {side_fid:?}"))
            })?;
            if side_face.surface.kind() != SurfaceKind::Plane {
                return Ok(None);
            }
            for &eid in &self.face_edge_ids(side_fid)? {
                if face_edges.contains(&eid) {
                    continue;
                }
                let edge =
                    self.model.edges.get(eid).ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing edge {eid:?}"))
                    })?;
                for vid in [edge.start, edge.end] {
                    let pt = self
                        .model
                        .vertices
                        .get(vid)
                        .ok_or_else(|| {
                            BrepError::InvalidEntityId(format!("missing vertex {vid:?}"))
                        })?
                        .point;
                    let signed = dot3(sub3(pt, face_origin), out_normal);
                    if signed.abs() <= 1e-6 {
                        continue;
                    }
                    match target_offset {
                        None => target_offset = Some(signed),
                        Some(prev) if (prev - signed).abs() <= 1e-6 => {}
                        Some(_) => return Ok(None),
                    }
                }
            }
        }

        let Some(offset) = target_offset else {
            return Ok(None);
        };
        if offset.abs() <= 1e-6 {
            return Ok(None);
        }
        Ok(Some((profile, offset)))
    }

    /// Computes the exact 3D axis-aligned bounding box `([min_x, min_y, min_z], [max_x, max_y, max_z])`.
    pub fn bounding_box(&self) -> Result<([f64; 3], [f64; 3]), FeatureError> {
        Ok(self.mass_properties(1.0)?.bounding_box)
    }

    /// Computes the geometric [`FaceSignature`] for `face_id` in this solid.
    pub fn face_signature(&self, face_id: FaceId) -> Result<FaceSignature, FeatureError> {
        Ok(FaceSignature::from_model(&self.model, face_id)?)
    }

    /// Returns `true` when `edge_id` is a periodic seam edge bounding only one face.
    pub fn is_seam_edge(&self, edge_id: EdgeId) -> Result<bool, FeatureError> {
        let ring = self.model.edge_coedges(edge_id)?;
        let mut faces = BTreeSet::new();
        for ce_id in ring {
            let ce =
                self.model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
            let lp = self.model.loops.get(ce.face_loop).ok_or_else(|| {
                BrepError::InvalidEntityId(format!("missing loop {:?}", ce.face_loop))
            })?;
            faces.insert(lp.face);
        }
        Ok(faces.len() <= 1)
    }

    /// Returns `true` when `edge_id` is a non-seam manifold edge of [`Self::solid`] whose
    /// adjacent face normals meet at a sharp (non-tangent) dihedral angle.
    ///
    /// Smooth/tangent edges (where `||n1 x n2|| <= 1e-6`), seam edges, and degenerate edges
    /// return `false`.
    pub fn is_sharp_edge(&self, edge_id: EdgeId) -> Result<bool, FeatureError> {
        let solid_faces: BTreeSet<FaceId> = self.face_ids().into_iter().collect();
        Ok(self.classify_sharp_edge(edge_id, &solid_faces)?.is_some())
    }

    /// Returns all kernel-blendable sharp edges belonging to [`Self::solid`] in deterministic
    /// order, skipping smooth/tangent edges, periodic seams, open partial arcs on tangent
    /// blends, and straight `Plane-Plane` edges whose endpoints violate `cadr::brep`'s planar
    /// cap / full-corner vertex preconditions (non-planar cap faces, mixed convexity, or
    /// partial `1 < k < valence` miter vertices).
    pub fn sharp_edge_ids(&self) -> Result<Vec<EdgeId>, FeatureError> {
        let solid_faces: BTreeSet<FaceId> = self.face_ids().into_iter().collect();
        let adj = collect_adjacency(self)?;
        let edge_ids = self.edge_ids();

        let mut sharp_info: BTreeMap<EdgeId, (FaceId, FaceId, bool)> = BTreeMap::new();
        for &eid in &edge_ids {
            if let Some(info) = self.classify_sharp_edge(eid, &solid_faces)? {
                sharp_info.insert(eid, info);
            }
        }

        let mut closed_rings: BTreeSet<EdgeId> = BTreeSet::new();
        let mut pp_candidates: BTreeSet<EdgeId> = BTreeSet::new();
        let mut pp_endpoints: BTreeMap<EdgeId, (VertexId, VertexId)> = BTreeMap::new();

        for &eid in &edge_ids {
            let Some(&(f1_id, f2_id, is_convex)) = sharp_info.get(&eid) else {
                continue;
            };
            let e = self
                .model
                .edges
                .get(eid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
            let f1 = self
                .model
                .faces
                .get(f1_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {f1_id:?}")))?;
            let f2 = self
                .model
                .faces
                .get(f2_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {f2_id:?}")))?;

            // Closed full circular Plane-Cylinder rings (e.g., orthogonal bore or cylinder cap
            // edges) have no endpoint cap faces and take the exact analytic torus / ruled-cone path.
            if e.start == e.end
                && matches!(e.curve, Curve::Circle { .. })
                && ((e.t_range.1 - e.t_range.0) - TAU).abs() <= 1e-4
                && is_orthogonal_plane_cylinder(&f1.surface, &f2.surface)
            {
                closed_rings.insert(eid);
                continue;
            }

            // Straight Plane-Plane edges require planar cap faces at both endpoints (otherwise
            // `cadr::brep` planar fillet/chamfer cap trimming fails `intersect_line_plane`) and
            // uniform convexity across incident sharp edges at both endpoints.
            if f1.surface.kind() == SurfaceKind::Plane
                && f2.surface.kind() == SurfaceKind::Plane
                && matches!(e.curve, Curve::Line { .. })
                && self.endpoints_planar_and_uniform_convexity(
                    e.start,
                    e.end,
                    is_convex,
                    &adj,
                    &sharp_info,
                )?
            {
                pp_candidates.insert(eid);
                pp_endpoints.insert(eid, (e.start, e.end));
            }
        }

        // Prune partial-blend vertices (`1 < k < valence`) where `cadr::brep`'s 2-of-3 miter
        // branch trims the untouched cap face with an unattached cylinder circle (OpenShell).
        // Every surviving vertex has either `k == 1` (single-edge planar cap) or `k == valence`
        // (full corner sphere / 3-way chamfer corner).
        prune_partial_blend_vertices(&mut pp_candidates, &pp_endpoints, &adj);

        let out = edge_ids
            .into_iter()
            .filter(|eid| closed_rings.contains(eid) || pp_candidates.contains(eid))
            .collect();
        Ok(out)
    }

    fn classify_sharp_edge(
        &self,
        edge_id: EdgeId,
        solid_faces: &BTreeSet<FaceId>,
    ) -> Result<Option<(FaceId, FaceId, bool)>, FeatureError> {
        let mut adj_faces: Vec<(FaceId, bool)> = Vec::with_capacity(2);
        for ce_id in self.model.edge_coedges(edge_id)? {
            let ce =
                self.model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
            let lp = self.model.loops.get(ce.face_loop).ok_or_else(|| {
                BrepError::InvalidEntityId(format!("missing loop {:?}", ce.face_loop))
            })?;
            if solid_faces.contains(&lp.face) {
                adj_faces.push((lp.face, ce.sense));
            }
        }
        let &[(f1_id, sense1), (f2_id, _)] = adj_faces.as_slice() else {
            return Ok(None);
        };
        if f1_id == f2_id {
            return Ok(None);
        }

        let e = self
            .model
            .edges
            .get(edge_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {edge_id:?}")))?;
        let (t0, t1) = e.t_range;
        if !t0.is_finite() || !t1.is_finite() || t1 <= t0 + 1e-12 {
            return Ok(None);
        }
        let t_mid = 0.5 * (t0 + t1);
        let p_mid = e.curve.try_eval(t_mid)?;
        let p_start = self
            .model
            .vertices
            .get(e.start)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {:?}", e.start)))?
            .point;
        let p_end = self
            .model
            .vertices
            .get(e.end)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {:?}", e.end)))?
            .point;
        if norm3(sub3(p_start, p_mid)) + norm3(sub3(p_mid, p_end)) <= 1e-12 {
            return Ok(None);
        }

        let f1 = self
            .model
            .faces
            .get(f1_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {f1_id:?}")))?;
        let f2 = self
            .model
            .faces
            .get(f2_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {f2_id:?}")))?;

        let (u1, v1) = f1.surface.uv_project(p_mid)?;
        let (u2, v2) = f2.surface.uv_project(p_mid)?;
        let (u1, v1) = clamp_surface_uv(&f1.surface, u1, v1);
        let (u2, v2) = clamp_surface_uv(&f2.surface, u2, v2);
        let raw_n1 = f1.surface.try_normal(u1, v1)?;
        let raw_n2 = f2.surface.try_normal(u2, v2)?;
        let n1 = if f1.sense { raw_n1 } else { neg3(raw_n1) };
        let n2 = if f2.sense { raw_n2 } else { neg3(raw_n2) };

        let c = cross3(n1, n2);
        if norm3(c) <= 1e-6 {
            return Ok(None);
        }
        let t_e = e.curve.tangent(t_mid)?;
        let dir1 = if sense1 { t_e } else { neg3(t_e) };
        let is_convex = dot3(c, dir1) > 0.0;
        Ok(Some((f1_id, f2_id, is_convex)))
    }

    fn endpoints_planar_and_uniform_convexity(
        &self,
        start: VertexId,
        end: VertexId,
        is_convex: bool,
        adj: &SolidAdjacency,
        sharp_info: &BTreeMap<EdgeId, (FaceId, FaceId, bool)>,
    ) -> Result<bool, FeatureError> {
        for vid in [start, end] {
            let Some(v_faces) = adj.vertex_faces.get(&vid) else {
                return Ok(false);
            };
            for &vf_id in v_faces {
                let vf =
                    self.model.faces.get(vf_id).ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing face {vf_id:?}"))
                    })?;
                if vf.surface.kind() != SurfaceKind::Plane {
                    return Ok(false);
                }
            }
            if let Some(v_edges) = adj.vertex_edges.get(&vid) {
                for ve_id in v_edges {
                    if let Some(&(_, _, other_convex)) = sharp_info.get(ve_id)
                        && other_convex != is_convex
                    {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }

    /// Returns `true` when `edge_id` is a strictly concave edge shared by two distinct faces of [`Self::solid`].
    pub fn is_edge_concave(&self, edge_id: EdgeId) -> Result<bool, FeatureError> {
        let solid_faces: BTreeSet<FaceId> = self.face_ids().into_iter().collect();
        let mut adj: Vec<(FaceId, bool)> = Vec::with_capacity(2);
        for ce_id in self.model.edge_coedges(edge_id)? {
            let ce =
                self.model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
            let lp = self.model.loops.get(ce.face_loop).ok_or_else(|| {
                BrepError::InvalidEntityId(format!("missing loop {:?}", ce.face_loop))
            })?;
            if solid_faces.contains(&lp.face) {
                adj.push((lp.face, ce.sense));
            }
        }
        let &[(f1_id, sense1), (f2_id, _)] = adj.as_slice() else {
            return Ok(false);
        };
        if f1_id == f2_id {
            return Ok(false);
        }

        let e = self
            .model
            .edges
            .get(edge_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {edge_id:?}")))?;
        let (t0, t1) = e.t_range;
        if !t0.is_finite() || !t1.is_finite() || t1 <= t0 + 1e-12 {
            return Ok(false);
        }
        let t_mid = 0.5 * (t0 + t1);
        let p_mid = e.curve.try_eval(t_mid)?;
        let t_e = e.curve.tangent(t_mid)?;
        let dir1 = if sense1 { t_e } else { neg3(t_e) };

        let f1 = self
            .model
            .faces
            .get(f1_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {f1_id:?}")))?;
        let f2 = self
            .model
            .faces
            .get(f2_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {f2_id:?}")))?;

        let (u1, v1) = f1.surface.uv_project(p_mid)?;
        let (u2, v2) = f2.surface.uv_project(p_mid)?;
        let (u1, v1) = clamp_surface_uv(&f1.surface, u1, v1);
        let (u2, v2) = clamp_surface_uv(&f2.surface, u2, v2);
        let raw_n1 = f1.surface.try_normal(u1, v1)?;
        let raw_n2 = f2.surface.try_normal(u2, v2)?;
        let n1 = if f1.sense { raw_n1 } else { neg3(raw_n1) };
        let n2 = if f2.sense { raw_n2 } else { neg3(raw_n2) };

        let c = cross3(n1, n2);
        if norm3(c) <= 1e-7 {
            return Ok(false);
        }
        Ok(dot3(c, dir1) < -1e-7)
    }

    /// Finds the face whose centroid lies closest to `point` within `tol`.
    pub fn matching_face_near(&self, point: [f64; 3], tol: f64) -> Result<FaceId, FeatureError> {
        check_finite3(point, "face probe point")?;
        if !tol.is_finite() || tol < 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "face probe tolerance must be finite and non-negative, got {tol}"
            )));
        }
        let mut best: Option<(f64, FaceId)> = None;
        for fid in self.face_ids() {
            let sig = FaceSignature::from_model(&self.model, fid)?;
            let dist = norm3(sub3(sig.centroid, point));
            if dist <= tol {
                match best {
                    None => best = Some((dist, fid)),
                    Some((best_dist, best_fid))
                        if dist < best_dist - 1e-12
                            || ((dist - best_dist).abs() <= 1e-12 && fid < best_fid) =>
                    {
                        best = Some((dist, fid));
                    }
                    Some(_) => {}
                }
            }
        }
        best.map(|(_, fid)| fid).ok_or_else(|| {
            FeatureError::InvalidParameter(format!(
                "no face matched within {tol} mm of point {point:?}"
            ))
        })
    }

    /// Returns all distinct non-seam edges whose midpoint or curve projection lies within tolerance of `points`.
    pub fn matching_edges_near(
        &self,
        points: &[([f64; 3], f64)],
    ) -> Result<Vec<EdgeId>, FeatureError> {
        let mut out = Vec::new();
        for eid in self.edge_ids() {
            if self.is_seam_edge(eid)? {
                continue;
            }
            let edge = self
                .model
                .edges
                .get(eid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
            let t_mid = 0.5 * (edge.t_range.0 + edge.t_range.1);
            let mid = edge.curve.try_eval(t_mid)?;
            let matched = points.iter().any(|&(target, tol)| {
                if !tol.is_finite() || tol < 0.0 {
                    return false;
                }
                if norm3(sub3(mid, target)) <= tol {
                    return true;
                }
                if let Ok((mut t, proj)) = edge.curve.project(target) {
                    let lo = edge.t_range.0 - 1e-6;
                    let hi = edge.t_range.1 + 1e-6;
                    if matches!(edge.curve, Curve::Circle { .. } | Curve::Ellipse { .. }) {
                        while t < lo {
                            t += TAU;
                        }
                        while t > hi {
                            t -= TAU;
                        }
                    }
                    return t >= lo && t <= hi && norm3(sub3(proj, target)) <= tol;
                }
                false
            });
            if matched {
                out.push(eid);
            }
        }
        Ok(out)
    }

    /// Builds a structured PTN [`EntityAnchor`] for live face `face_id` using the latest `history`.
    pub fn anchor_for_face(
        &self,
        history: &[EvolutionHistory],
        face_id: FaceId,
    ) -> Result<EntityAnchor, FeatureError> {
        let sig = FaceSignature::from_model(&self.model, face_id)?;
        let last = history.last();
        let mut query = match last.and_then(|h| h.face_result_ref(face_id)) {
            Some(pref) => cadr::brep::FaceQuery::from_ref(pref),
            None => cadr::brep::FaceQuery::new(TopoTag::from_face(0, face_id)),
        }
        .with_signature(sig);
        if let Some(adj_refs) = last.and_then(|h| h.face_adjacency(face_id)) {
            query = query.with_adjacency(adj_refs.iter().copied());
        }
        Ok(EntityAnchor::from(&query))
    }

    /// Builds a structured PTN [`EntityAnchor`] for live edge `edge_id` using the latest `history`.
    pub fn anchor_for_edge(
        &self,
        history: &[EvolutionHistory],
        edge_id: EdgeId,
    ) -> Result<EntityAnchor, FeatureError> {
        let sig = EdgeSignature::from_model(&self.model, 0, edge_id)?;
        let last = history.last();
        let mut query = match last.and_then(|h| h.edge_result_ref(edge_id)) {
            Some(pref) => cadr::brep::EdgeQuery::from_ref(pref),
            None => cadr::brep::EdgeQuery::new(TopoTag::from_edge(0, edge_id)),
        }
        .with_signature(sig);
        if let Some(adj_refs) = last.and_then(|h| h.edge_adjacency(edge_id)) {
            query = query.with_adjacency(adj_refs.iter().copied());
        }
        Ok(EntityAnchor::from(&query))
    }

    /// Finds the first face matching `origin` and `role` in `last_hist`, if present.
    pub fn find_face_by_origin_role(
        &self,
        last_hist: &EvolutionHistory,
        origin: OriginFeature,
        role: LocalRole,
    ) -> Option<FaceId> {
        let target_pref = PersistentRef::root(origin, EntityKind::Face, role);
        self.face_ids()
            .into_iter()
            .find(|&fid| last_hist.face_result_ref(fid) == Some(target_pref))
    }
}

/// Returns `true` when 3D bounding boxes `a` and `b` overlap within padding `pad`.
#[inline]
pub fn bboxes_overlap(a: ([f64; 3], [f64; 3]), b: ([f64; 3], [f64; 3]), pad: f64) -> bool {
    a.0[0] - pad <= b.1[0]
        && a.1[0] + pad >= b.0[0]
        && a.0[1] - pad <= b.1[1]
        && a.1[1] + pad >= b.0[1]
        && a.0[2] - pad <= b.1[2]
        && a.1[2] + pad >= b.0[2]
}

/// Shifts `profile` along its unit plane normal by `distance` (`[-/+]`).
pub fn shift_profile_along_normal(
    profile: &Profile2d,
    distance: f64,
) -> Result<Profile2d, FeatureError> {
    if !distance.is_finite() {
        return Err(FeatureError::InvalidParameter(format!(
            "profile shift distance must be finite, got {distance}"
        )));
    }
    let norm_p = profile.validate_and_normalize()?;
    let n = norm_p.plane_normal()?;
    let new_origin = [
        norm_p.plane_origin[0] + distance * n[0],
        norm_p.plane_origin[1] + distance * n[1],
        norm_p.plane_origin[2] + distance * n[2],
    ];
    Ok(Profile2d::new(
        new_origin,
        norm_p.u_axis,
        norm_p.v_axis,
        norm_p.outer,
        norm_p.holes,
    )?)
}

fn unwrap_ptn_resolution<Id>(
    res: PtnResolution<Id>,
    feature: FeatureId,
) -> Result<Id, FeatureError> {
    match res {
        PtnResolution::Resolved { id, .. } => Ok(id),
        PtnResolution::Deleted { at_step } => Err(FeatureError::PtnUnresolved {
            feature,
            reason: format!("referenced entity deleted at history step {at_step}"),
        }),
        PtnResolution::MissingHistory => Err(FeatureError::PtnUnresolved {
            feature,
            reason: "missing evolution history for referenced entity".to_string(),
        }),
        PtnResolution::IncompatibleGeometry => Err(FeatureError::PtnUnresolved {
            feature,
            reason: "surviving entities failed geometric compatibility checks".to_string(),
        }),
    }
}

/// 4x4 row-major affine spatial transform for solid copying, patterns, and mirrors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KernelTransform {
    matrix: [[f64; 4]; 4],
}

impl Default for KernelTransform {
    fn default() -> Self {
        Self::identity()
    }
}

impl KernelTransform {
    /// Returns the 4x4 identity transform.
    #[inline]
    pub const fn identity() -> Self {
        Self {
            matrix: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Returns a pure translation transform by `delta` (`[dx, dy, dz]`).
    #[inline]
    pub const fn translation(delta: [f64; 3]) -> Self {
        Self {
            matrix: [
                [1.0, 0.0, 0.0, delta[0]],
                [0.0, 1.0, 0.0, delta[1]],
                [0.0, 0.0, 1.0, delta[2]],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Constructs a rigid rotation by `angle` radians around `(origin, axis)`.
    pub fn rotation_axis_angle(
        origin: [f64; 3],
        axis: [f64; 3],
        angle: f64,
    ) -> Result<Self, FeatureError> {
        check_finite3(origin, "rotation origin")?;
        let u = normalize3(axis, "rotation axis")?;
        if !angle.is_finite() {
            return Err(FeatureError::InvalidParameter(format!(
                "rotation angle must be finite, got {angle}"
            )));
        }
        let (s, c) = clean_sin_cos(angle);
        let ic = 1.0 - c;
        let [ux, uy, uz] = u;

        let r00 = snap_unit_component(c + ux * ux * ic);
        let r01 = snap_unit_component(ux * uy * ic - uz * s);
        let r02 = snap_unit_component(ux * uz * ic + uy * s);

        let r10 = snap_unit_component(uy * ux * ic + uz * s);
        let r11 = snap_unit_component(c + uy * uy * ic);
        let r12 = snap_unit_component(uy * uz * ic - ux * s);

        let r20 = snap_unit_component(uz * ux * ic - uy * s);
        let r21 = snap_unit_component(uz * uy * ic + ux * s);
        let r22 = snap_unit_component(c + uz * uz * ic);

        let tx =
            snap_zero_component(origin[0] - (r00 * origin[0] + r01 * origin[1] + r02 * origin[2]));
        let ty =
            snap_zero_component(origin[1] - (r10 * origin[0] + r11 * origin[1] + r12 * origin[2]));
        let tz =
            snap_zero_component(origin[2] - (r20 * origin[0] + r21 * origin[1] + r22 * origin[2]));

        Ok(Self {
            matrix: [
                [r00, r01, r02, tx],
                [r10, r11, r12, ty],
                [r20, r21, r22, tz],
                [0.0, 0.0, 0.0, 1.0],
            ],
        })
    }

    /// Constructs a Householder reflection across the plane through `origin` with `normal`.
    pub fn mirror_plane(origin: [f64; 3], normal: [f64; 3]) -> Result<Self, FeatureError> {
        check_finite3(origin, "mirror plane origin")?;
        let n = normalize3(normal, "mirror plane normal")?;
        let [nx, ny, nz] = n;
        let d = dot3(n, origin);

        let m00 = snap_unit_component(1.0 - 2.0 * nx * nx);
        let m01 = snap_unit_component(-2.0 * nx * ny);
        let m02 = snap_unit_component(-2.0 * nx * nz);

        let m10 = snap_unit_component(-2.0 * ny * nx);
        let m11 = snap_unit_component(1.0 - 2.0 * ny * ny);
        let m12 = snap_unit_component(-2.0 * ny * nz);

        let m20 = snap_unit_component(-2.0 * nz * nx);
        let m21 = snap_unit_component(-2.0 * nz * ny);
        let m22 = snap_unit_component(1.0 - 2.0 * nz * nz);

        Ok(Self {
            matrix: [
                [m00, m01, m02, snap_zero_component(2.0 * d * nx)],
                [m10, m11, m12, snap_zero_component(2.0 * d * ny)],
                [m20, m21, m22, snap_zero_component(2.0 * d * nz)],
                [0.0, 0.0, 0.0, 1.0],
            ],
        })
    }

    /// Wraps an explicit 4x4 row-major affine matrix (with bottom row `[0, 0, 0, 1]`).
    pub fn from_matrix(matrix: [[f64; 4]; 4]) -> Result<Self, FeatureError> {
        for row in &matrix {
            for &v in row {
                if !v.is_finite() {
                    return Err(FeatureError::InvalidParameter(
                        "transform matrix contains non-finite value".to_string(),
                    ));
                }
            }
        }
        Ok(Self { matrix })
    }

    /// Returns the underlying 4x4 row-major matrix.
    #[inline]
    pub const fn matrix(&self) -> &[[f64; 4]; 4] {
        &self.matrix
    }

    /// Composes `self` after `rhs` (`x -> self(rhs(x))`).
    pub fn compose(&self, rhs: &Self) -> Self {
        let mut out = [[0.0_f64; 4]; 4];
        for (i, out_row) in out.iter_mut().enumerate() {
            for (j, cell) in out_row.iter_mut().enumerate() {
                *cell = self.matrix[i][0] * rhs.matrix[0][j]
                    + self.matrix[i][1] * rhs.matrix[1][j]
                    + self.matrix[i][2] * rhs.matrix[2][j]
                    + self.matrix[i][3] * rhs.matrix[3][j];
            }
        }
        Self { matrix: out }
    }

    /// Returns the determinant of the upper-left 3x3 linear submatrix.
    pub fn determinant(&self) -> f64 {
        let m = &self.matrix;
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }

    /// Transforms a 3D point `p` (`A * p + t`).
    #[inline]
    pub fn apply_point(&self, p: [f64; 3]) -> [f64; 3] {
        let m = &self.matrix;
        [
            m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
            m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
            m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
        ]
    }

    /// Transforms a 3D free vector `v` (`A * v`).
    #[inline]
    pub fn apply_vector(&self, v: [f64; 3]) -> [f64; 3] {
        let m = &self.matrix;
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    }

    /// Transforms and normalizes a surface normal vector via `(A^{-T}) * n`.
    pub fn apply_normal(&self, n: [f64; 3]) -> [f64; 3] {
        let m = &self.matrix;
        let det = self.determinant();
        if det.abs() <= AXIS_DEGEN_TOL {
            return [0.0, 0.0, 0.0];
        }
        // Cofactor matrix of upper-left 3x3 A divided by det equals A^{-T}.
        let c00 = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / det;
        let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]) / det;
        let c02 = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / det;

        let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]) / det;
        let c11 = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / det;
        let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]) / det;

        let c20 = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / det;
        let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]) / det;
        let c22 = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / det;

        let raw = [
            c00 * n[0] + c01 * n[1] + c02 * n[2],
            c10 * n[0] + c11 * n[1] + c12 * n[2],
            c20 * n[0] + c21 * n[1] + c22 * n[2],
        ];
        let len = norm3(raw);
        if len > AXIS_DEGEN_TOL && len.is_finite() {
            [raw[0] / len, raw[1] / len, raw[2] / len]
        } else {
            [0.0, 0.0, 0.0]
        }
    }

    fn isotropic_scale(&self) -> Result<f64, FeatureError> {
        let c0 = [self.matrix[0][0], self.matrix[1][0], self.matrix[2][0]];
        let c1 = [self.matrix[0][1], self.matrix[1][1], self.matrix[2][1]];
        let c2 = [self.matrix[0][2], self.matrix[1][2], self.matrix[2][2]];
        let s0 = norm3(c0);
        let s1 = norm3(c1);
        let s2 = norm3(c2);
        if s0 <= AXIS_DEGEN_TOL || !s0.is_finite() || !s1.is_finite() || !s2.is_finite() {
            return Err(FeatureError::InvalidParameter(
                "singular or non-finite transform matrix".to_string(),
            ));
        }
        let max_s = s0.max(s1).max(s2);
        if (s0 - s1).abs() > ISO_TOL * max_s || (s0 - s2).abs() > ISO_TOL * max_s {
            return Err(FeatureError::InvalidParameter(
                "non-uniform scaling cannot preserve analytic B-Rep surfaces".to_string(),
            ));
        }
        let d01 = dot3(c0, c1) / (s0 * s1);
        let d02 = dot3(c0, c2) / (s0 * s2);
        let d12 = dot3(c1, c2) / (s1 * s2);
        if d01.abs() > ISO_TOL || d02.abs() > ISO_TOL || d12.abs() > ISO_TOL {
            return Err(FeatureError::InvalidParameter(
                "sheared affine transform cannot preserve analytic B-Rep surfaces".to_string(),
            ));
        }
        let s = (s0 + s1 + s2) / 3.0;
        Ok(if (s - 1.0).abs() <= 1e-12 { 1.0 } else { s })
    }
}

fn clean_sin_cos(angle: f64) -> (f64, f64) {
    let o_f = (angle / FRAC_PI_4).round();
    if (angle - o_f * FRAC_PI_4).abs() <= 1e-12 {
        return match (o_f as i64).rem_euclid(8) {
            0 => (0.0, 1.0),
            1 => (FRAC_1_SQRT_2, FRAC_1_SQRT_2),
            2 => (1.0, 0.0),
            3 => (FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
            4 => (0.0, -1.0),
            5 => (-FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
            6 => (-1.0, 0.0),
            _ => (-FRAC_1_SQRT_2, FRAC_1_SQRT_2),
        };
    }

    let wrapped = angle.rem_euclid(TAU);
    let q = (wrapped / FRAC_PI_2).floor() as i64;
    let local = (wrapped - (q as f64) * FRAC_PI_2).clamp(0.0, FRAC_PI_2);
    let (s0, c0) = local.sin_cos();
    match q.rem_euclid(4) {
        0 => (s0, c0),
        1 => (c0, -s0),
        2 => (-s0, -c0),
        _ => (-c0, s0),
    }
}

#[inline]
fn snap_zero_component(x: f64) -> f64 {
    if x.abs() <= 1e-13 { 0.0 } else { x }
}

#[inline]
fn snap_unit_component(x: f64) -> f64 {
    if x.abs() <= 1e-13 {
        0.0
    } else if (x - 1.0).abs() <= 1e-13 {
        1.0
    } else if (x + 1.0).abs() <= 1e-13 {
        -1.0
    } else {
        x
    }
}

/// Exact rational representation of a 3D affine transform for vertex/plane preservation.
struct ExactAffine {
    a: [[ExactRational; 3]; 3],
    t: [ExactRational; 3],
    a_inv_t: [[ExactRational; 3]; 3],
}

impl ExactAffine {
    fn from_transform(xform: &KernelTransform) -> Result<Self, FeatureError> {
        let m = xform.matrix();
        let a = [
            [
                ExactRational::from_f64(m[0][0]).map_err(BrepError::from)?,
                ExactRational::from_f64(m[0][1]).map_err(BrepError::from)?,
                ExactRational::from_f64(m[0][2]).map_err(BrepError::from)?,
            ],
            [
                ExactRational::from_f64(m[1][0]).map_err(BrepError::from)?,
                ExactRational::from_f64(m[1][1]).map_err(BrepError::from)?,
                ExactRational::from_f64(m[1][2]).map_err(BrepError::from)?,
            ],
            [
                ExactRational::from_f64(m[2][0]).map_err(BrepError::from)?,
                ExactRational::from_f64(m[2][1]).map_err(BrepError::from)?,
                ExactRational::from_f64(m[2][2]).map_err(BrepError::from)?,
            ],
        ];
        let t = [
            ExactRational::from_f64(m[0][3]).map_err(BrepError::from)?,
            ExactRational::from_f64(m[1][3]).map_err(BrepError::from)?,
            ExactRational::from_f64(m[2][3]).map_err(BrepError::from)?,
        ];

        let c00 = &(&a[1][1] * &a[2][2]) - &(&a[1][2] * &a[2][1]);
        let c01 = -(&(&a[1][0] * &a[2][2]) - &(&a[1][2] * &a[2][0]));
        let c02 = &(&a[1][0] * &a[2][1]) - &(&a[1][1] * &a[2][0]);
        let det = &(&(&a[0][0] * &c00) + &(&a[0][1] * &c01)) + &(&a[0][2] * &c02);
        if det.is_zero() {
            return Err(FeatureError::InvalidParameter(
                "transform matrix has zero exact determinant".to_string(),
            ));
        }

        let c10 = -(&(&a[0][1] * &a[2][2]) - &(&a[0][2] * &a[2][1]));
        let c11 = &(&a[0][0] * &a[2][2]) - &(&a[0][2] * &a[2][0]);
        let c12 = -(&(&a[0][0] * &a[2][1]) - &(&a[0][1] * &a[2][0]));

        let c20 = &(&a[0][1] * &a[1][2]) - &(&a[0][2] * &a[1][1]);
        let c21 = -(&(&a[0][0] * &a[1][2]) - &(&a[0][2] * &a[1][0]));
        let c22 = &(&a[0][0] * &a[1][1]) - &(&a[0][1] * &a[1][0]);

        let a_inv_t = [
            [
                c00.checked_div(&det).map_err(BrepError::from)?,
                c01.checked_div(&det).map_err(BrepError::from)?,
                c02.checked_div(&det).map_err(BrepError::from)?,
            ],
            [
                c10.checked_div(&det).map_err(BrepError::from)?,
                c11.checked_div(&det).map_err(BrepError::from)?,
                c12.checked_div(&det).map_err(BrepError::from)?,
            ],
            [
                c20.checked_div(&det).map_err(BrepError::from)?,
                c21.checked_div(&det).map_err(BrepError::from)?,
                c22.checked_div(&det).map_err(BrepError::from)?,
            ],
        ];

        Ok(Self { a, t, a_inv_t })
    }

    fn apply_point(&self, p: &[ExactRational; 3]) -> [ExactRational; 3] {
        [
            &(&(&self.a[0][0] * &p[0]) + &(&self.a[0][1] * &p[1]))
                + &(&(&self.a[0][2] * &p[2]) + &self.t[0]),
            &(&(&self.a[1][0] * &p[0]) + &(&self.a[1][1] * &p[1]))
                + &(&(&self.a[1][2] * &p[2]) + &self.t[1]),
            &(&(&self.a[2][0] * &p[0]) + &(&self.a[2][1] * &p[1]))
                + &(&(&self.a[2][2] * &p[2]) + &self.t[2]),
        ]
    }

    fn apply_plane(&self, plane: &ExactPlane, align_normal: [f64; 3]) -> ExactPlane {
        let mut normal = [
            &(&(&self.a_inv_t[0][0] * &plane.normal[0])
                + &(&self.a_inv_t[0][1] * &plane.normal[1]))
                + &(&self.a_inv_t[0][2] * &plane.normal[2]),
            &(&(&self.a_inv_t[1][0] * &plane.normal[0])
                + &(&self.a_inv_t[1][1] * &plane.normal[1]))
                + &(&self.a_inv_t[1][2] * &plane.normal[2]),
            &(&(&self.a_inv_t[2][0] * &plane.normal[0])
                + &(&self.a_inv_t[2][1] * &plane.normal[1]))
                + &(&self.a_inv_t[2][2] * &plane.normal[2]),
        ];
        let shift =
            &(&(&normal[0] * &self.t[0]) + &(&normal[1] * &self.t[1])) + &(&normal[2] * &self.t[2]);
        let mut d = &plane.d - &shift;

        let n_f64 = [
            normal[0].to_f64_nearest(),
            normal[1].to_f64_nearest(),
            normal[2].to_f64_nearest(),
        ];
        if dot3(n_f64, align_normal) < 0.0 {
            normal = [-&normal[0], -&normal[1], -&normal[2]];
            d = -d;
        }
        ExactPlane { normal, d }
    }
}

/// Deep-copies all entities reachable from `src.solid` into a fresh [`BrepModel`], applying
/// `xform`, preserving/recomputing exact rational planes, flipping planar/NURBS `Face.sense`
/// and reversing loops on negative-determinant mirrors, emitting [`EvolutionHistory`] with
/// [`PersistentRef`] provenance, and validating manifold/Euler invariants.
pub fn transform_solid(
    src: &KernelSolid,
    xform: &KernelTransform,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let old_solid = src
        .model
        .solids
        .get(src.solid)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing solid {:?}", src.solid)))?;

    let scale = xform.isotropic_scale()?;
    let det = xform.determinant();
    if !det.is_finite() || det.abs() <= AXIS_DEGEN_TOL {
        return Err(FeatureError::InvalidParameter(
            "transform determinant must be finite and non-zero".to_string(),
        ));
    }
    let is_mirror = det < 0.0;
    let exact_xform = ExactAffine::from_transform(xform)?;

    let old_shells: Vec<ShellId> = std::iter::once(old_solid.outer_shell)
        .chain(old_solid.inner_shells.iter().copied())
        .collect();
    let old_faces = src.face_ids();
    let old_edges = src.edge_ids();
    let old_verts = src.vertex_ids();

    if old_faces.is_empty() || old_edges.is_empty() || old_verts.is_empty() {
        return Err(FeatureError::NonManifold(
            "cannot transform empty solid".to_string(),
        ));
    }

    let mut dst = BrepModel::new();
    let mut v_map: BTreeMap<VertexId, VertexId> = BTreeMap::new();
    let mut e_map: BTreeMap<EdgeId, EdgeId> = BTreeMap::new();
    let mut f_map: BTreeMap<FaceId, FaceId> = BTreeMap::new();
    let mut sh_map: BTreeMap<ShellId, ShellId> = BTreeMap::new();

    for old_vid in old_verts {
        let old_v = src
            .model
            .vertices
            .get(old_vid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {old_vid:?}")))?;
        let new_pt = xform.apply_point(old_v.point);
        check_finite3(new_pt, "transformed vertex")?;
        let new_exact = old_v.exact.as_ref().map(|ex| exact_xform.apply_point(ex));
        let new_vid = dst.vertices.insert(Vertex {
            point: new_pt,
            exact: new_exact,
        });
        let tol = src.model.vertex_tolerance(old_vid);
        if tol > DEFAULT_EXACT_TOL {
            dst.set_vertex_tolerance(new_vid, tol * scale)?;
        }
        v_map.insert(old_vid, new_vid);
    }

    for old_eid in old_edges {
        let old_e = src
            .model
            .edges
            .get(old_eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {old_eid:?}")))?;
        let new_start = *v_map
            .get(&old_e.start)
            .ok_or_else(|| BrepError::InvalidEntityId("missing mapped start vertex".to_string()))?;
        let new_end = *v_map
            .get(&old_e.end)
            .ok_or_else(|| BrepError::InvalidEntityId("missing mapped end vertex".to_string()))?;
        let (new_curve, new_t_range) =
            transform_curve(&old_e.curve, old_e.t_range, xform, scale, is_mirror)?;
        let new_eid = dst.edges.insert(Edge {
            start: new_start,
            end: new_end,
            curve: new_curve,
            t_range: new_t_range,
            radial_head: None,
        });
        let tol = src.model.edge_tolerance(old_eid);
        if tol > DEFAULT_EXACT_TOL {
            dst.set_edge_tolerance(new_eid, tol * scale)?;
        }
        e_map.insert(old_eid, new_eid);
    }

    let new_solid = dst.solids.insert(Solid {
        outer_shell: old_solid.outer_shell,
        inner_shells: Vec::new(),
    });
    for &old_sh_id in &old_shells {
        let new_sh_id = dst.shells.insert(Shell {
            solid: new_solid,
            faces: Vec::new(),
        });
        sh_map.insert(old_sh_id, new_sh_id);
    }
    let new_outer_sh = *sh_map
        .get(&old_solid.outer_shell)
        .ok_or_else(|| BrepError::InvalidEntityId("missing mapped outer shell".to_string()))?;
    let mut new_inner_shs = Vec::with_capacity(old_solid.inner_shells.len());
    for &old_in in &old_solid.inner_shells {
        let mapped = *sh_map
            .get(&old_in)
            .ok_or_else(|| BrepError::InvalidEntityId("missing mapped inner shell".to_string()))?;
        new_inner_shs.push(mapped);
    }
    if let Some(sol) = dst.solids.get_mut(new_solid) {
        sol.outer_shell = new_outer_sh;
        sol.inner_shells = new_inner_shs;
    }

    for &old_sh_id in &old_shells {
        let old_sh =
            src.model.shells.get(old_sh_id).ok_or_else(|| {
                BrepError::InvalidEntityId(format!("missing shell {old_sh_id:?}"))
            })?;
        let new_sh_id = *sh_map
            .get(&old_sh_id)
            .ok_or_else(|| BrepError::InvalidEntityId("missing mapped shell".to_string()))?;
        let mut new_sh_faces = Vec::with_capacity(old_sh.faces.len());

        for &old_fid in &old_sh.faces {
            let old_face =
                src.model.faces.get(old_fid).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing face {old_fid:?}"))
                })?;

            let (new_surf, new_sense, negate_pcurve_u) =
                transform_surface(&old_face.surface, old_face.sense, xform, scale, is_mirror)?;

            let new_exact_plane = match (&new_surf, &old_face.exact_plane) {
                (Surface::Plane { normal, .. }, Some(ep)) => {
                    Some(exact_xform.apply_plane(ep, *normal))
                }
                _ => None,
            };

            let new_fid = dst.faces.insert(Face {
                shell: new_sh_id,
                surface: new_surf,
                exact_plane: new_exact_plane,
                outer_loop: old_face.outer_loop,
                inner_loops: Vec::new(),
                sense: new_sense,
            });

            let loop_ctx = LoopTransformCtx {
                edge_map: &e_map,
                is_mirror,
                is_plane: matches!(old_face.surface, Surface::Plane { .. }),
                negate_pcurve_u,
                scale,
            };
            let new_outer_lid = copy_transformed_loop(
                &src.model,
                &mut dst,
                old_face.outer_loop,
                new_fid,
                true,
                &loop_ctx,
            )?;
            let mut new_inner_lids = Vec::with_capacity(old_face.inner_loops.len());
            for &old_in_lid in &old_face.inner_loops {
                new_inner_lids.push(copy_transformed_loop(
                    &src.model, &mut dst, old_in_lid, new_fid, false, &loop_ctx,
                )?);
            }
            if let Some(f) = dst.faces.get_mut(new_fid) {
                f.outer_loop = new_outer_lid;
                f.inner_loops = new_inner_lids;
            }
            let f_tol = src.model.face_tolerance(old_fid);
            if f_tol > DEFAULT_EXACT_TOL {
                dst.set_face_tolerance(new_fid, f_tol * scale)?;
            }
            f_map.insert(old_fid, new_fid);
            new_sh_faces.push(new_fid);
        }

        if let Some(sh) = dst.shells.get_mut(new_sh_id) {
            sh.faces = new_sh_faces;
        }
    }

    let out = KernelSolid::new(dst, new_solid)?;
    out.validate()?;
    let hist = build_transform_history(src, &out, &f_map, &e_map, &v_map, origin)?;
    Ok((out, hist))
}

struct LoopTransformCtx<'a> {
    edge_map: &'a BTreeMap<EdgeId, EdgeId>,
    is_mirror: bool,
    is_plane: bool,
    negate_pcurve_u: bool,
    scale: f64,
}

struct TransformedCoEdgeSpec {
    edge: EdgeId,
    sense: bool,
    pcurve: Option<Curve2d>,
}

fn copy_transformed_loop(
    src_model: &BrepModel,
    dst_model: &mut BrepModel,
    old_lid: cadr::brep::LoopId,
    new_fid: FaceId,
    is_outer: bool,
    ctx: &LoopTransformCtx<'_>,
) -> Result<cadr::brep::LoopId, FeatureError> {
    let old_ces = src_model.loop_coedges(old_lid)?;
    let Some(&placeholder_ce) = old_ces.first() else {
        return Err(FeatureError::NonManifold(format!(
            "cannot transform empty loop {old_lid:?}"
        )));
    };

    let mut specs = Vec::with_capacity(old_ces.len());
    for old_ce_id in old_ces {
        let old_ce = src_model
            .coedges
            .get(old_ce_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {old_ce_id:?}")))?;
        let old_edge = src_model
            .edges
            .get(old_ce.edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", old_ce.edge)))?;
        let new_eid = *ctx
            .edge_map
            .get(&old_ce.edge)
            .ok_or_else(|| BrepError::InvalidEntityId("missing mapped edge".to_string()))?;
        let new_sense = if ctx.is_mirror {
            !old_ce.sense
        } else {
            old_ce.sense
        };
        let is_line_3d = matches!(old_edge.curve, Curve::Line { .. });
        let drop_synthetic_planar_nurbs = ctx.is_mirror
            && ctx.is_plane
            && matches!(old_edge.curve, Curve::Line { .. } | Curve::Circle { .. })
            && matches!(old_ce.pcurve, Some(Curve2d::Nurbs(_)));
        let new_pcurve = if drop_synthetic_planar_nurbs {
            None
        } else {
            match &old_ce.pcurve {
                Some(pc) => Some(transform_pcurve(
                    pc,
                    old_edge.t_range,
                    ctx.negate_pcurve_u,
                    if is_line_3d { ctx.scale } else { 1.0 },
                )?),
                None => None,
            }
        };
        specs.push(TransformedCoEdgeSpec {
            edge: new_eid,
            sense: new_sense,
            pcurve: new_pcurve,
        });
    }

    if ctx.is_mirror {
        specs.reverse();
    }

    let mut inserted = Vec::with_capacity(specs.len());
    for spec in specs {
        let ce_id = dst_model.coedges.insert(CoEdge {
            edge: spec.edge,
            face_loop: old_lid,
            sense: spec.sense,
            pcurve: spec.pcurve,
            next: placeholder_ce,
            prev: placeholder_ce,
            radial_next: placeholder_ce,
            radial_prev: placeholder_ce,
        });
        if let Some(ce) = dst_model.coedges.get_mut(ce_id) {
            ce.radial_next = ce_id;
            ce.radial_prev = ce_id;
        }
        inserted.push((spec.edge, ce_id));
    }

    let new_lid = dst_model.loops.insert(Loop {
        face: new_fid,
        coedge: inserted[0].1,
        is_outer,
    });

    let n = inserted.len();
    for i in 0..n {
        let (new_eid, cur) = inserted[i];
        let next = inserted[(i + 1) % n].1;
        let prev = inserted[(i + n - 1) % n].1;
        if let Some(ce) = dst_model.coedges.get_mut(cur) {
            ce.face_loop = new_lid;
            ce.next = next;
            ce.prev = prev;
        }
        dst_model.link_radial(new_eid, cur)?;
    }

    Ok(new_lid)
}

fn transform_curve(
    curve: &Curve,
    t_range: (f64, f64),
    xform: &KernelTransform,
    scale: f64,
    is_mirror: bool,
) -> Result<(Curve, (f64, f64)), FeatureError> {
    match curve {
        Curve::Line { origin, dir } => {
            let new_origin = xform.apply_point(*origin);
            let new_dir = xform.apply_vector(*dir);
            let c = Curve::line(new_origin, new_dir)?;
            let new_range = (t_range.0 * scale, t_range.1 * scale);
            Ok((c, new_range))
        }
        Curve::Circle {
            center,
            axis,
            ref_dir,
            radius,
        } => {
            let new_center = xform.apply_point(*center);
            let new_ref = xform.apply_vector(*ref_dir);
            let raw_axis = xform.apply_vector(*axis);
            let new_axis = if is_mirror { neg3(raw_axis) } else { raw_axis };
            let c = Curve::circle(new_center, new_axis, Some(new_ref), *radius * scale)?;
            Ok((c, t_range))
        }
        Curve::Ellipse {
            center,
            axis,
            major_dir,
            major_radius,
            minor_radius,
        } => {
            let new_center = xform.apply_point(*center);
            let new_major = xform.apply_vector(*major_dir);
            let raw_axis = xform.apply_vector(*axis);
            let new_axis = if is_mirror { neg3(raw_axis) } else { raw_axis };
            let c = Curve::ellipse(
                new_center,
                new_axis,
                new_major,
                *major_radius * scale,
                *minor_radius * scale,
            )?;
            Ok((c, t_range))
        }
        Curve::Nurbs(nc) => {
            let new_ctrl: Vec<[f64; 4]> = nc
                .control_points()
                .iter()
                .map(|&[wx, wy, wz, w]| {
                    let p = xform.apply_point([wx / w, wy / w, wz / w]);
                    [p[0] * w, p[1] * w, p[2] * w, w]
                })
                .collect();
            let c = NurbsCurve::new(nc.degree(), nc.knots().to_vec(), new_ctrl)
                .map_err(BrepError::from)?;
            Ok((Curve::Nurbs(c), t_range))
        }
    }
}

fn transform_surface(
    surface: &Surface,
    old_sense: bool,
    xform: &KernelTransform,
    scale: f64,
    is_mirror: bool,
) -> Result<(Surface, bool, bool), FeatureError> {
    match surface {
        Surface::Plane {
            origin,
            u_axis,
            v_axis,
            ..
        } => {
            let new_origin = xform.apply_point(*origin);
            let new_u = normalize3(xform.apply_vector(*u_axis), "transformed plane u_axis")?;
            let raw_v = normalize3(xform.apply_vector(*v_axis), "transformed plane v_axis")?;
            let new_n = normalize3(cross3(new_u, raw_v), "transformed plane normal")?;
            let new_v = normalize3(cross3(new_n, new_u), "transformed plane v_axis")?;
            let surf = Surface::Plane {
                origin: new_origin,
                normal: new_n,
                u_axis: new_u,
                v_axis: new_v,
            };
            let new_sense = if is_mirror { !old_sense } else { old_sense };
            Ok((surf, new_sense, false))
        }
        Surface::Cylinder {
            origin,
            axis,
            ref_dir,
            radius,
        } => {
            let surf = Surface::cylinder(
                xform.apply_point(*origin),
                xform.apply_vector(*axis),
                Some(xform.apply_vector(*ref_dir)),
                *radius * scale,
            )?;
            Ok((surf, old_sense, is_mirror))
        }
        Surface::Cone {
            apex,
            axis,
            ref_dir,
            half_angle,
        } => {
            let surf = Surface::cone(
                xform.apply_point(*apex),
                xform.apply_vector(*axis),
                Some(xform.apply_vector(*ref_dir)),
                *half_angle,
            )?;
            Ok((surf, old_sense, is_mirror))
        }
        Surface::Sphere {
            center,
            axis,
            ref_dir,
            radius,
        } => {
            let surf = Surface::sphere(
                xform.apply_point(*center),
                xform.apply_vector(*axis),
                Some(xform.apply_vector(*ref_dir)),
                *radius * scale,
            )?;
            Ok((surf, old_sense, is_mirror))
        }
        Surface::Torus {
            center,
            axis,
            ref_dir,
            major_radius,
            minor_radius,
        } => {
            let surf = Surface::torus(
                xform.apply_point(*center),
                xform.apply_vector(*axis),
                Some(xform.apply_vector(*ref_dir)),
                *major_radius * scale,
                *minor_radius * scale,
            )?;
            Ok((surf, old_sense, is_mirror))
        }
        Surface::Nurbs(ns) => {
            let new_ctrl: Vec<[f64; 4]> = ns
                .control_points()
                .iter()
                .map(|&[wx, wy, wz, w]| {
                    let p = xform.apply_point([wx / w, wy / w, wz / w]);
                    [p[0] * w, p[1] * w, p[2] * w, w]
                })
                .collect();
            let new_ns = NurbsSurface::new(
                ns.degree_u(),
                ns.degree_v(),
                ns.knots_u().to_vec(),
                ns.knots_v().to_vec(),
                ns.num_u(),
                ns.num_v(),
                new_ctrl,
            )
            .map_err(BrepError::from)?;
            let new_sense = if is_mirror { !old_sense } else { old_sense };
            Ok((Surface::Nurbs(new_ns), new_sense, false))
        }
    }
}

fn transform_pcurve(
    pc: &Curve2d,
    t_range: (f64, f64),
    negate_u: bool,
    t_scale: f64,
) -> Result<Curve2d, FeatureError> {
    let inv_t = 1.0 / t_scale;
    match pc {
        Curve2d::Line { origin, dir } => {
            let new_origin = if negate_u {
                [-origin[0], origin[1]]
            } else {
                *origin
            };
            let raw_dir = if negate_u { [-dir[0], dir[1]] } else { *dir };
            Ok(Curve2d::line(
                new_origin,
                [raw_dir[0] * inv_t, raw_dir[1] * inv_t],
            )?)
        }
        Curve2d::Circle { center, radius } => {
            if !negate_u {
                return Ok(Curve2d::circle(*center, *radius)?);
            }
            let (t0, t1) = t_range;
            let span = t1 - t0;
            if !span.is_finite() || span <= 0.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "invalid 2D circle pcurve t_range {t_range:?}"
                )));
            }
            let narcs = (span / FRAC_PI_2).ceil().max(1.0) as usize;
            let dtheta = -span / (narcs as f64);
            let start_ang = std::f64::consts::PI - t0;
            let wm = (0.5 * dtheta).cos();
            let c_mir = [-center[0], center[1]];

            let mut knots = Vec::with_capacity(2 * narcs + 4);
            knots.extend([t0, t0, t0]);
            for i in 1..narcs {
                let u = t0 + span * ((i as f64) / (narcs as f64));
                knots.push(u);
                knots.push(u);
            }
            knots.extend([t1, t1, t1]);

            let mut ctrl = Vec::with_capacity(2 * narcs + 1);
            for i in 0..=narcs {
                let theta = start_ang + (i as f64) * dtheta;
                let (s, c) = theta.sin_cos();
                ctrl.push([c_mir[0] + radius * c, c_mir[1] + radius * s, 1.0]);
                if i < narcs {
                    let tm = start_ang + ((i as f64) + 0.5) * dtheta;
                    let (sm, cm) = tm.sin_cos();
                    ctrl.push([wm * c_mir[0] + radius * cm, wm * c_mir[1] + radius * sm, wm]);
                }
            }
            let nc2 = NurbsCurve2d::new(2, knots, ctrl).map_err(BrepError::from)?;
            Ok(Curve2d::Nurbs(nc2))
        }
        Curve2d::Nurbs(nc) => {
            let new_knots: Vec<f64> = if (t_scale - 1.0).abs() <= 1e-12 {
                nc.knots().to_vec()
            } else {
                nc.knots().iter().map(|&k| k * t_scale).collect()
            };
            let new_ctrl: Vec<[f64; 3]> = nc
                .control_points()
                .iter()
                .map(|&[wu, wv, w]| if negate_u { [-wu, wv, w] } else { [wu, wv, w] })
                .collect();
            let nc2 =
                NurbsCurve2d::new(nc.degree(), new_knots, new_ctrl).map_err(BrepError::from)?;
            Ok(Curve2d::Nurbs(nc2))
        }
    }
}

fn collect_adjacency(solid: &KernelSolid) -> Result<SolidAdjacency, FeatureError> {
    let mut face_adj: BTreeMap<FaceId, BTreeSet<FaceId>> = BTreeMap::new();
    let mut edge_faces: BTreeMap<EdgeId, BTreeSet<FaceId>> = BTreeMap::new();
    let mut vertex_edges: BTreeMap<VertexId, BTreeSet<EdgeId>> = BTreeMap::new();
    let mut vertex_faces: BTreeMap<VertexId, BTreeSet<FaceId>> = BTreeMap::new();

    for fid in solid.face_ids() {
        let face = solid
            .model
            .faces
            .get(fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
        for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied()) {
            for ce_id in solid.model.loop_coedges(lid)? {
                let ce = solid.model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                edge_faces.entry(ce.edge).or_default().insert(fid);
                let edge = solid.model.edges.get(ce.edge).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge))
                })?;
                for vid in [edge.start, edge.end] {
                    vertex_edges.entry(vid).or_default().insert(ce.edge);
                    vertex_faces.entry(vid).or_default().insert(fid);
                }
            }
        }
    }

    for fids in edge_faces.values() {
        for &fa in fids {
            for &fb in fids {
                if fa != fb {
                    face_adj.entry(fa).or_default().insert(fb);
                }
            }
        }
    }

    Ok(SolidAdjacency {
        face_adj,
        edge_faces,
        vertex_edges,
        vertex_faces,
    })
}

fn is_orthogonal_plane_cylinder(s1: &Surface, s2: &Surface) -> bool {
    match (s1, s2) {
        (Surface::Plane { normal, .. }, Surface::Cylinder { axis, .. })
        | (Surface::Cylinder { axis, .. }, Surface::Plane { normal, .. }) => {
            dot3(*normal, *axis).abs() > 1.0 - 1e-8
        }
        _ => false,
    }
}

fn prune_partial_blend_vertices(
    pp_candidates: &mut BTreeSet<EdgeId>,
    pp_endpoints: &BTreeMap<EdgeId, (VertexId, VertexId)>,
    adj: &SolidAdjacency,
) {
    loop {
        let mut bad_verts: BTreeSet<VertexId> = BTreeSet::new();
        let mut vert_selected_deg: BTreeMap<VertexId, usize> = BTreeMap::new();
        for (&vid, v_edges) in &adj.vertex_edges {
            let k = v_edges.iter().filter(|e| pp_candidates.contains(e)).count();
            vert_selected_deg.insert(vid, k);
            if k > 1 && k < v_edges.len() {
                bad_verts.insert(vid);
            }
        }
        if bad_verts.is_empty() {
            break;
        }

        // Deterministically pick one edge to drop: prefer edges whose BOTH endpoints are
        // partial-blend violations (preserving intact `k == valence` corners), then edges whose
        // other endpoint has `k <= 1`, breaking ties by `EdgeId`.
        let mut drop_choice: Option<(u8, EdgeId)> = None;
        for &eid in pp_candidates.iter() {
            let Some(&(va, vb)) = pp_endpoints.get(&eid) else {
                continue;
            };
            let a_bad = bad_verts.contains(&va);
            let b_bad = bad_verts.contains(&vb);
            if !a_bad && !b_bad {
                continue;
            }
            let priority = if a_bad && b_bad {
                0_u8
            } else {
                let other_v = if a_bad { vb } else { va };
                let other_k = vert_selected_deg.get(&other_v).copied().unwrap_or(0);
                if other_k <= 1 { 1_u8 } else { 2_u8 }
            };
            if drop_choice.is_none_or(|(best_p, best_e)| (priority, eid) < (best_p, best_e)) {
                drop_choice = Some((priority, eid));
            }
        }
        if let Some((_, drop_eid)) = drop_choice {
            pp_candidates.remove(&drop_eid);
        } else {
            break;
        }
    }
}

fn build_transform_history(
    src: &KernelSolid,
    dst: &KernelSolid,
    f_map: &BTreeMap<FaceId, FaceId>,
    e_map: &BTreeMap<EdgeId, EdgeId>,
    v_map: &BTreeMap<VertexId, VertexId>,
    origin: OriginFeature,
) -> Result<EvolutionHistory, FeatureError> {
    let mut hist = EvolutionHistory::new();
    let adj = collect_adjacency(dst)?;

    let mut new_face_refs: BTreeMap<FaceId, PersistentRef> = BTreeMap::new();
    for (idx, (&old_fid, &new_fid)) in f_map.iter().enumerate() {
        let idx_u32 = u32::try_from(idx)
            .map_err(|_| FeatureError::InvalidParameter("face count overflows u32".to_string()))?;
        let pref =
            PersistentRef::root(origin, EntityKind::Face, LocalRole::Body { index: idx_u32 });
        new_face_refs.insert(new_fid, pref);
        let old_sig = FaceSignature::from_model(&src.model, old_fid)?;
        let new_sig = FaceSignature::from_model(&dst.model, new_fid)?;
        let tag = TopoTag::from_face(0, old_fid);
        hist.push_face(FaceEvolution {
            source: tag,
            kind: EvolutionKind::Modified,
            results: vec![new_fid],
            signature: Some(old_sig),
        });
        hist.record_face_signature(new_fid, new_sig);
        hist.record_face_source_ref(tag, pref);
        hist.record_face_result_ref(new_fid, pref);
    }

    for &new_fid in f_map.values() {
        if let Some(nbs) = adj.face_adj.get(&new_fid) {
            let adj_refs: BTreeSet<PersistentRef> = nbs
                .iter()
                .filter_map(|nb| new_face_refs.get(nb).copied())
                .collect();
            if !adj_refs.is_empty() {
                hist.record_face_adjacency(new_fid, adj_refs);
            }
        }
    }

    let mut new_edge_refs: BTreeMap<EdgeId, PersistentRef> = BTreeMap::new();
    for (idx, (&old_eid, &new_eid)) in e_map.iter().enumerate() {
        let idx_u32 = u32::try_from(idx)
            .map_err(|_| FeatureError::InvalidParameter("edge count overflows u32".to_string()))?;
        let pref =
            PersistentRef::root(origin, EntityKind::Edge, LocalRole::Body { index: idx_u32 });
        new_edge_refs.insert(new_eid, pref);
        let old_sig = EdgeSignature::from_model(&src.model, 0, old_eid)?;
        let mut new_sig = EdgeSignature::from_model(&dst.model, 0, new_eid)?;
        let adj_refs: BTreeSet<PersistentRef> = adj
            .edge_faces
            .get(&new_eid)
            .into_iter()
            .flat_map(|s| s.iter())
            .filter_map(|fid| new_face_refs.get(fid).copied())
            .collect();
        new_sig.adjacent_face_refs = adj_refs.clone();
        new_sig.canonicalize();
        let tag = TopoTag::from_edge(0, old_eid);
        hist.push_edge(EdgeEvolution {
            source: tag,
            kind: EvolutionKind::Modified,
            results: vec![new_eid],
            signature: Some(old_sig),
        });
        hist.record_edge_signature(new_eid, new_sig);
        hist.record_edge_source_ref(tag, pref);
        hist.record_edge_result_ref(new_eid, pref);
        if !adj_refs.is_empty() {
            hist.record_edge_adjacency(new_eid, adj_refs);
        }
    }

    for (idx, (&old_vid, &new_vid)) in v_map.iter().enumerate() {
        let idx_u32 = u32::try_from(idx).map_err(|_| {
            FeatureError::InvalidParameter("vertex count overflows u32".to_string())
        })?;
        let pref = PersistentRef::root(
            origin,
            EntityKind::Vertex,
            LocalRole::Body { index: idx_u32 },
        );
        let old_sig = VertexSignature::from_model(&src.model, 0, old_vid)?;
        let mut new_sig = VertexSignature::from_model(&dst.model, 0, new_vid)?;
        let inc_e: BTreeSet<PersistentRef> = adj
            .vertex_edges
            .get(&new_vid)
            .into_iter()
            .flat_map(|s| s.iter())
            .filter_map(|eid| new_edge_refs.get(eid).copied())
            .collect();
        let inc_f: BTreeSet<PersistentRef> = adj
            .vertex_faces
            .get(&new_vid)
            .into_iter()
            .flat_map(|s| s.iter())
            .filter_map(|fid| new_face_refs.get(fid).copied())
            .collect();
        new_sig.incident_edge_refs = inc_e.clone();
        new_sig.incident_face_refs = inc_f.clone();
        let tag = TopoTag::from_vertex(0, old_vid);
        hist.push_vertex(VertexEvolution {
            source: tag,
            kind: EvolutionKind::Modified,
            results: vec![new_vid],
            signature: Some(old_sig),
        });
        hist.record_vertex_signature(new_vid, new_sig);
        hist.record_vertex_source_ref(tag, pref);
        hist.record_vertex_result_ref(new_vid, pref);
        let adj_refs: BTreeSet<PersistentRef> = inc_e.into_iter().chain(inc_f).collect();
        if !adj_refs.is_empty() {
            hist.record_vertex_adjacency(new_vid, adj_refs);
        }
    }

    Ok(hist)
}

/// Extrudes a closed 2D [`Profile2d`] into a validated [`KernelSolid`] and [`EvolutionHistory`].
pub fn kernel_extrude(
    profile: &Profile2d,
    config: ExtrudeConfig,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mut model = BrepModel::new();
    let (solid, hist) = extrude_profile(&mut model, profile, config)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
}

/// One perimeter segment of a stationary sheet-metal base core in 2D XY coordinates.
pub(crate) struct SheetBaseEdgeSeg {
    pub(crate) p0: [f64; 2],
    pub(crate) p1: [f64; 2],
    pub(crate) covered_by_flange: bool,
}

/// One bent flange extrusion paired with its origin and closing root side-face index.
pub(crate) struct SheetFlangePatch {
    pub(crate) solid: KernelSolid,
    pub(crate) origin: OriginFeature,
    pub(crate) history: EvolutionHistory,
    pub(crate) root_side_index: u32,
}

/// Assembles a watertight manifold multi-flange sheet-metal solid by combining planar base caps,
/// uncovered perimeter side walls, and open bent flange strips (omitting each flange's internal
/// root wall) via exact topological face sewing (`sew_faces`).
pub(crate) fn kernel_assemble_sheet_metal_solid(
    thickness_mm: f64,
    perimeter: &[SheetBaseEdgeSeg],
    flanges: &[SheetFlangePatch],
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if !thickness_mm.is_finite() || thickness_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "sheet thickness_mm must be finite and positive, got {thickness_mm}"
        )));
    }
    let n = perimeter.len();
    if n < 3 {
        return Err(FeatureError::InvalidParameter(format!(
            "sheet base perimeter requires at least 3 segments, got {n}"
        )));
    }

    let mut signed_area = 0.0_f64;
    for (idx, seg) in perimeter.iter().enumerate() {
        if !seg.p0[0].is_finite()
            || !seg.p0[1].is_finite()
            || !seg.p1[0].is_finite()
            || !seg.p1[1].is_finite()
        {
            return Err(FeatureError::InvalidParameter(format!(
                "base perimeter segment {idx} contains non-finite coordinates"
            )));
        }
        let next = &perimeter[(idx + 1) % n];
        let seg_len = (seg.p1[0] - seg.p0[0]).hypot(seg.p1[1] - seg.p0[1]);
        if seg_len <= 1e-6 {
            return Err(FeatureError::InvalidParameter(format!(
                "base perimeter segment {idx} has degenerate length {seg_len}"
            )));
        }
        let gap = (seg.p1[0] - next.p0[0]).hypot(seg.p1[1] - next.p0[1]);
        if gap > 1e-6 {
            return Err(FeatureError::InvalidParameter(format!(
                "base perimeter segments {idx} and {} are disconnected by {gap}",
                (idx + 1) % n
            )));
        }
        signed_area += 0.5 * (seg.p0[0] * seg.p1[1] - seg.p0[1] * seg.p1[0]);
    }
    if signed_area <= 1e-9 {
        return Err(FeatureError::InvalidParameter(format!(
            "base perimeter must be counter-clockwise with positive area, got {signed_area}"
        )));
    }

    let mut model = BrepModel::new();
    let (temp_solid, temp_shell) = model.create_solid_shell();
    let mut sew_list = Vec::new();

    let mut bot_verts = Vec::with_capacity(n);
    let mut top_verts = Vec::with_capacity(n);
    for seg in perimeter {
        bot_verts.push(model.add_vertex([seg.p0[0], seg.p0[1], 0.0])?);
        top_verts.push(model.add_vertex([seg.p0[0], seg.p0[1], thickness_mm])?);
    }

    let mut bot_edges = Vec::with_capacity(n);
    let mut top_edges = Vec::with_capacity(n);
    for (idx, (vb0, vt0)) in bot_verts.iter().zip(top_verts.iter()).enumerate() {
        let next = (idx + 1) % n;
        let vb1 = bot_verts[next];
        let vt1 = top_verts[next];
        let pb0 = vpt(&model, *vb0)?;
        let pb1 = vpt(&model, vb1)?;
        let pt0 = vpt(&model, *vt0)?;
        let pt1 = vpt(&model, vt1)?;
        let d_bot = sub3(pb1, pb0);
        let d_top = sub3(pt1, pt0);
        bot_edges.push(model.add_edge(*vb0, vb1, Curve::line(pb0, d_bot)?, (0.0, norm3(d_bot))));
        top_edges.push(model.add_edge(*vt0, vt1, Curve::line(pt0, d_top)?, (0.0, norm3(d_top))));
    }

    let mut vert_edges: Vec<Option<EdgeId>> = vec![None; n];
    for (idx, seg) in perimeter.iter().enumerate() {
        if seg.covered_by_flange {
            continue;
        }
        for corner in [idx, (idx + 1) % n] {
            if vert_edges[corner].is_none() {
                let pb = vpt(&model, bot_verts[corner])?;
                let eid = model.add_edge(
                    bot_verts[corner],
                    top_verts[corner],
                    Curve::line(pb, [0.0, 0.0, 1.0])?,
                    (0.0, thickness_mm),
                );
                vert_edges[corner] = Some(eid);
            }
        }
    }

    let p_ref = perimeter[0].p0;
    let bot_surf =
        Surface::plane_with_u([p_ref[0], p_ref[1], 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0])?;
    let bot_loop: Vec<(EdgeId, bool, Option<Curve2d>)> = bot_edges
        .iter()
        .rev()
        .map(|&eid| (eid, false, None))
        .collect();
    sew_list.push(model.add_face_with_loops(temp_shell, bot_surf, true, &bot_loop, &[])?);

    let top_surf = Surface::plane_with_u(
        [p_ref[0], p_ref[1], thickness_mm],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    )?;
    let top_loop: Vec<(EdgeId, bool, Option<Curve2d>)> =
        top_edges.iter().map(|&eid| (eid, true, None)).collect();
    sew_list.push(model.add_face_with_loops(temp_shell, top_surf, true, &top_loop, &[])?);

    for (idx, seg) in perimeter.iter().enumerate() {
        if seg.covered_by_flange {
            continue;
        }
        let next = (idx + 1) % n;
        let pb0 = vpt(&model, bot_verts[idx])?;
        let pb1 = vpt(&model, bot_verts[next])?;
        let d = sub3(pb1, pb0);
        let side_surf = Surface::plane_with_u(pb0, cross3(d, [0.0, 0.0, 1.0]), d)?;
        let ev0 = vert_edges[idx].ok_or_else(|| {
            FeatureError::NonManifold("missing start vertical edge on free base wall".to_string())
        })?;
        let ev1 = vert_edges[next].ok_or_else(|| {
            FeatureError::NonManifold("missing end vertical edge on free base wall".to_string())
        })?;
        let wall_fid = model.add_face_with_loops(
            temp_shell,
            side_surf,
            true,
            &[
                (bot_edges[idx], true, None),
                (ev1, true, None),
                (top_edges[idx], false, None),
                (ev0, false, None),
            ],
            &[],
        )?;
        sew_list.push(wall_fid);
    }

    for patch in flanges {
        copy_flange_faces_without_root(patch, &mut model, temp_shell, &mut sew_list)?;
    }

    let max_tol = (0.1 * thickness_mm).clamp(1e-6, 1e-4);
    let sew_cfg = SewConfig {
        max_tolerance: max_tol,
        min_tolerance: DEFAULT_EXACT_TOL,
        allow_flip_normals: true,
        split_t_junctions: true,
        sample_count: 17,
        origin_feature: Some(origin),
    };
    let sew_rep = sew_faces(&mut model, &sew_list, &sew_cfg)?;
    model.shells.remove(temp_shell);
    model.solids.remove(temp_solid);

    let [solid_id] = sew_rep.solids.as_slice() else {
        return Err(FeatureError::NonManifold(format!(
            "sheet-metal sewing expected 1 closed solid, got {} solids, {} open shells, {} free edges, {} non-manifold edges",
            sew_rep.solids.len(),
            sew_rep.open_shells.len(),
            sew_rep.free_edges.len(),
            sew_rep.non_manifold_edges.len(),
        )));
    };
    if !sew_rep.open_shells.is_empty()
        || !sew_rep.free_edges.is_empty()
        || !sew_rep.non_manifold_edges.is_empty()
    {
        return Err(FeatureError::NonManifold(format!(
            "sheet-metal sewing left open/non-manifold boundaries (open_shells={}, free_edges={}, non_manifold_edges={})",
            sew_rep.open_shells.len(),
            sew_rep.free_edges.len(),
            sew_rep.non_manifold_edges.len(),
        )));
    }

    let ks = KernelSolid::new(model, *solid_id)?;
    ks.validate()?;
    Ok((ks, sew_rep.history))
}

fn copy_solid_faces_excluding_seam(
    solid: &KernelSolid,
    seam_origin: [f64; 3],
    seam_normal: [f64; 3],
    dst: &mut BrepModel,
    temp_shell: ShellId,
    sew_list: &mut Vec<FaceId>,
) -> Result<usize, FeatureError> {
    solid.validate()?;
    let src = &solid.model;
    let mut v_map: BTreeMap<VertexId, VertexId> = BTreeMap::new();
    let mut e_map: BTreeMap<EdgeId, EdgeId> = BTreeMap::new();
    let mut skipped = 0usize;

    for old_fid in solid.face_ids() {
        if let Ok((f_orig, f_norm)) = solid.face_plane_info(old_fid)
            && dot3(f_norm, seam_normal) > 1.0 - 1e-5
            && dot3(sub3(f_orig, seam_origin), seam_normal).abs() <= 1e-5
        {
            skipped += 1;
            continue;
        }
        let old_face = src
            .faces
            .get(old_fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {old_fid:?}")))?;
        let copy_loop = |lid,
                         dst: &mut BrepModel,
                         v_map: &mut BTreeMap<VertexId, VertexId>,
                         e_map: &mut BTreeMap<EdgeId, EdgeId>|
         -> Result<Vec<(EdgeId, bool, Option<Curve2d>)>, FeatureError> {
            let ces = src.loop_coedges(lid)?;
            let mut mapped = Vec::with_capacity(ces.len());
            for ce_id in ces {
                let ce = src.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                let new_eid = intern_patch_edge(src, dst, v_map, e_map, ce.edge)?;
                mapped.push((new_eid, ce.sense, ce.pcurve.clone()));
            }
            Ok(mapped)
        };
        let mapped_outer = copy_loop(old_face.outer_loop, dst, &mut v_map, &mut e_map)?;
        let mut mapped_inners = Vec::with_capacity(old_face.inner_loops.len());
        for &in_lid in &old_face.inner_loops {
            mapped_inners.push(copy_loop(in_lid, dst, &mut v_map, &mut e_map)?);
        }
        let new_fid = dst.add_face_with_loops(
            temp_shell,
            old_face.surface.clone(),
            old_face.sense,
            &mapped_outer,
            &mapped_inners,
        )?;
        sew_list.push(new_fid);
    }
    Ok(skipped)
}

/// Joins two manifold solids meeting flush across a shared planar seam `(seam_origin, seam_normal)`
/// where `solid_a` has outward normal `-seam_normal` and `solid_b` has outward normal `+seam_normal`.
pub(crate) fn kernel_sew_flush_solids(
    solid_a: &KernelSolid,
    solid_b: &KernelSolid,
    seam_origin: [f64; 3],
    seam_normal: [f64; 3],
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let n_hat = normalize3(seam_normal, "flush seam normal")?;
    let neg_n = neg3(n_hat);
    let mut model = BrepModel::new();
    let (temp_solid, temp_shell) = model.create_solid_shell();
    let mut sew_list = Vec::new();

    let skipped_a = copy_solid_faces_excluding_seam(
        solid_a,
        seam_origin,
        neg_n,
        &mut model,
        temp_shell,
        &mut sew_list,
    )?;
    let skipped_b = copy_solid_faces_excluding_seam(
        solid_b,
        seam_origin,
        n_hat,
        &mut model,
        temp_shell,
        &mut sew_list,
    )?;
    if skipped_a == 0 || skipped_b == 0 {
        return Err(FeatureError::NonManifold(format!(
            "flush seam sewing expected seam faces on both halves (skipped_a={skipped_a}, skipped_b={skipped_b})"
        )));
    }

    let sew_cfg = SewConfig {
        max_tolerance: 1e-4,
        min_tolerance: DEFAULT_EXACT_TOL,
        allow_flip_normals: true,
        split_t_junctions: true,
        sample_count: 17,
        origin_feature: Some(origin),
    };
    let sew_rep = sew_faces(&mut model, &sew_list, &sew_cfg)?;
    model.shells.remove(temp_shell);
    model.solids.remove(temp_solid);

    let [solid_id] = sew_rep.solids.as_slice() else {
        return Err(FeatureError::NonManifold(format!(
            "flush seam sewing expected 1 closed solid, got {} solids, {} open shells, {} free edges, {} non-manifold edges",
            sew_rep.solids.len(),
            sew_rep.open_shells.len(),
            sew_rep.free_edges.len(),
            sew_rep.non_manifold_edges.len(),
        )));
    };
    if !sew_rep.open_shells.is_empty()
        || !sew_rep.free_edges.is_empty()
        || !sew_rep.non_manifold_edges.is_empty()
    {
        return Err(FeatureError::NonManifold(format!(
            "flush seam sewing left open/non-manifold boundaries (open_shells={}, free_edges={}, non-manifold={})",
            sew_rep.open_shells.len(),
            sew_rep.free_edges.len(),
            sew_rep.non_manifold_edges.len(),
        )));
    }
    let ks = KernelSolid::new(model, *solid_id)?;
    ks.validate()?;
    Ok((ks, sew_rep.history))
}

fn vpt(model: &BrepModel, id: VertexId) -> Result<[f64; 3], BrepError> {
    model
        .vertices
        .get(id)
        .map(|v| v.point)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {id:?}")))
}

fn copy_flange_faces_without_root(
    patch: &SheetFlangePatch,
    dst: &mut BrepModel,
    temp_shell: ShellId,
    sew_list: &mut Vec<FaceId>,
) -> Result<(), FeatureError> {
    patch.solid.validate()?;
    let root_fid = patch
        .solid
        .find_face_by_origin_role(
            &patch.history,
            patch.origin,
            LocalRole::Side {
                index: patch.root_side_index,
            },
        )
        .ok_or_else(|| {
            FeatureError::NonManifold(format!(
                "missing closing root face Side({}) on sheet-metal flange",
                patch.root_side_index
            ))
        })?;

    let mut v_map: BTreeMap<VertexId, VertexId> = BTreeMap::new();
    let mut e_map: BTreeMap<EdgeId, EdgeId> = BTreeMap::new();
    let src = &patch.solid.model;

    for old_fid in patch.solid.face_ids() {
        if old_fid == root_fid {
            continue;
        }
        let old_face = src
            .faces
            .get(old_fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {old_fid:?}")))?;
        if !old_face.inner_loops.is_empty() {
            return Err(FeatureError::NonManifold(
                "flange patch face unexpectedly contains inner hole loops".to_string(),
            ));
        }
        let outer_ces = src.loop_coedges(old_face.outer_loop)?;
        let mut mapped_outer = Vec::with_capacity(outer_ces.len());
        for ce_id in outer_ces {
            let ce = src
                .coedges
                .get(ce_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
            let new_eid = intern_patch_edge(src, dst, &mut v_map, &mut e_map, ce.edge)?;
            mapped_outer.push((new_eid, ce.sense, ce.pcurve.clone()));
        }
        let new_fid = dst.add_face_with_loops(
            temp_shell,
            old_face.surface.clone(),
            old_face.sense,
            &mapped_outer,
            &[],
        )?;
        sew_list.push(new_fid);
    }

    Ok(())
}

fn intern_patch_vertex(
    src: &BrepModel,
    dst: &mut BrepModel,
    v_map: &mut BTreeMap<VertexId, VertexId>,
    old_vid: VertexId,
) -> Result<VertexId, FeatureError> {
    if let Some(&mapped) = v_map.get(&old_vid) {
        return Ok(mapped);
    }
    let old_v = src
        .vertices
        .get(old_vid)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {old_vid:?}")))?;
    let new_vid = dst.vertices.insert(Vertex {
        point: old_v.point,
        exact: old_v.exact.clone(),
    });
    v_map.insert(old_vid, new_vid);
    Ok(new_vid)
}

fn intern_patch_edge(
    src: &BrepModel,
    dst: &mut BrepModel,
    v_map: &mut BTreeMap<VertexId, VertexId>,
    e_map: &mut BTreeMap<EdgeId, EdgeId>,
    old_eid: EdgeId,
) -> Result<EdgeId, FeatureError> {
    if let Some(&mapped) = e_map.get(&old_eid) {
        return Ok(mapped);
    }
    let old_e = src
        .edges
        .get(old_eid)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {old_eid:?}")))?;
    let new_start = intern_patch_vertex(src, dst, v_map, old_e.start)?;
    let new_end = intern_patch_vertex(src, dst, v_map, old_e.end)?;
    let new_eid = dst.add_edge(new_start, new_end, old_e.curve.clone(), old_e.t_range);
    e_map.insert(old_eid, new_eid);
    Ok(new_eid)
}

/// Revolves a coplanar 2D [`Profile2d`] into a validated [`KernelSolid`] and [`EvolutionHistory`].
pub fn kernel_revolve(
    profile: &Profile2d,
    config: RevolveConfig,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mut model = BrepModel::new();
    let (solid, hist) = revolve_profile(&mut model, profile, config)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
}

fn align_z_axis_to(
    axis: [f64; 3],
    target_origin: [f64; 3],
) -> Result<KernelTransform, FeatureError> {
    check_finite3(target_origin, "primitive origin")?;
    let a = normalize3(axis, "primitive axis")?;
    let rot = if a[0].abs() <= 1e-12 && a[1].abs() <= 1e-12 {
        if a[2] >= 0.0 {
            KernelTransform::identity()
        } else {
            KernelTransform::rotation_axis_angle(
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                std::f64::consts::PI,
            )?
        }
    } else {
        let rot_axis = cross3([0.0, 0.0, 1.0], a);
        let angle = a[2].clamp(-1.0, 1.0).acos();
        KernelTransform::rotation_axis_angle([0.0, 0.0, 0.0], rot_axis, angle)?
    };
    Ok(KernelTransform::translation(target_origin).compose(&rot))
}

fn is_identity_transform(xform: &KernelTransform) -> bool {
    let m = xform.matrix();
    let id = KernelTransform::identity();
    let im = id.matrix();
    for i in 0..4 {
        for j in 0..4 {
            if (m[i][j] - im[i][j]).abs() > 1e-12 {
                return false;
            }
        }
    }
    true
}

fn finalize_primitive_solid(
    base: KernelSolid,
    xform: &KernelTransform,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let (ks, mut hist) = if is_identity_transform(xform) {
        (base, EvolutionHistory::new())
    } else {
        transform_solid(&base, xform, origin)?
    };
    enrich_step_history(
        None,
        None,
        &ks,
        origin,
        HistoryRoleKind::Primitive,
        &mut hist,
    )?;
    ks.validate()?;
    Ok((ks, hist))
}

/// Constructs a validated analytic sphere solid from `spec`.
pub fn kernel_sphere(
    spec: &SphereSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    check_finite3(spec.center, "sphere center")?;
    if !spec.radius.is_finite() || spec.radius <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "sphere radius must be finite and positive, got {}",
            spec.radius
        )));
    }
    let (model, solid) = make_sphere(spec.radius)?;
    let base = KernelSolid::new(model, solid)?;
    let xform = KernelTransform::translation(spec.center);
    finalize_primitive_solid(base, &xform, origin)
}

/// Constructs a validated analytic cone or circular frustum solid from `spec`.
pub fn kernel_cone(
    spec: &ConeSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    check_finite3(spec.base_center, "cone base_center")?;
    let axis_hat = normalize3(spec.axis, "cone axis")?;
    if !spec.height.is_finite()
        || spec.height <= 0.0
        || !spec.bottom_radius.is_finite()
        || !spec.top_radius.is_finite()
        || spec.bottom_radius < 0.0
        || spec.top_radius < 0.0
        || (spec.bottom_radius <= 0.0 && spec.top_radius <= 0.0)
    {
        return Err(FeatureError::InvalidParameter(format!(
            "invalid cone parameters: bottom_radius={}, top_radius={}, height={}",
            spec.bottom_radius, spec.top_radius, spec.height
        )));
    }

    if spec.top_radius <= 1e-12 {
        let (model, solid) = make_cone(spec.bottom_radius, spec.height)?;
        let base = KernelSolid::new(model, solid)?;
        let xform = align_z_axis_to(axis_hat, spec.base_center)?;
        finalize_primitive_solid(base, &xform, origin)
    } else if spec.bottom_radius <= 1e-12 {
        let (model, solid) = make_cone(spec.top_radius, spec.height)?;
        let base = KernelSolid::new(model, solid)?;
        let top_center = [
            spec.base_center[0] + spec.height * axis_hat[0],
            spec.base_center[1] + spec.height * axis_hat[1],
            spec.base_center[2] + spec.height * axis_hat[2],
        ];
        let xform = align_z_axis_to(neg3(axis_hat), top_center)?;
        finalize_primitive_solid(base, &xform, origin)
    } else if (spec.bottom_radius - spec.top_radius).abs() <= 1e-12 {
        let (u_axis, v_axis) = orthonormal_basis_from_normal(axis_hat)?;
        let loop_outer = ProfileLoop2d::from_segments(vec![ProfileSegment2d::Circle {
            center: [0.0, 0.0],
            radius: spec.bottom_radius,
            ccw: true,
        }])?;
        let profile = Profile2d::new(spec.base_center, u_axis, v_axis, loop_outer, Vec::new())?;
        kernel_extrude(&profile, ExtrudeConfig::new(spec.height, false, origin))
    } else {
        let loop_outer = ProfileLoop2d::from_segments(vec![
            ProfileSegment2d::Line {
                start: [0.0, 0.0],
                end: [spec.bottom_radius, 0.0],
            },
            ProfileSegment2d::Line {
                start: [spec.bottom_radius, 0.0],
                end: [spec.top_radius, spec.height],
            },
            ProfileSegment2d::Line {
                start: [spec.top_radius, spec.height],
                end: [0.0, spec.height],
            },
            ProfileSegment2d::Line {
                start: [0.0, spec.height],
                end: [0.0, 0.0],
            },
        ])?;
        let profile = Profile2d::new(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            loop_outer,
            Vec::new(),
        )?;
        let (base, rev_hist) = kernel_revolve(
            &profile,
            RevolveConfig::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], TAU, origin),
        )?;
        let xform = align_z_axis_to(axis_hat, spec.base_center)?;
        if is_identity_transform(&xform) {
            Ok((base, rev_hist))
        } else {
            finalize_primitive_solid(base, &xform, origin)
        }
    }
}

/// Constructs a validated analytic torus solid from `spec`.
pub fn kernel_torus(
    spec: &TorusSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    check_finite3(spec.center, "torus center")?;
    let axis_hat = normalize3(spec.axis, "torus axis")?;
    if !spec.major_radius.is_finite()
        || !spec.minor_radius.is_finite()
        || spec.minor_radius <= 0.0
        || spec.major_radius <= spec.minor_radius
    {
        return Err(FeatureError::InvalidParameter(format!(
            "torus requires 0 < minor_radius < major_radius, got R={}, r={}",
            spec.major_radius, spec.minor_radius
        )));
    }
    let (model, solid) = make_torus(spec.major_radius, spec.minor_radius)?;
    let base = KernelSolid::new(model, solid)?;
    let xform = align_z_axis_to(axis_hat, spec.center)?;
    finalize_primitive_solid(base, &xform, origin)
}

/// Constructs a validated right-triangular wedge solid from `spec`.
pub fn kernel_wedge(
    spec: &WedgeSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    check_finite3(spec.origin, "wedge origin")?;
    if !spec.size_x.is_finite()
        || !spec.size_y.is_finite()
        || !spec.size_z.is_finite()
        || spec.size_x <= 0.0
        || spec.size_y <= 0.0
        || spec.size_z <= 0.0
    {
        return Err(FeatureError::InvalidParameter(format!(
            "wedge requires finite positive extents, got ({}, {}, {})",
            spec.size_x, spec.size_y, spec.size_z
        )));
    }
    // Plane with u = +Z, v = +X gives normal u x v = +Y; extrude along +Y by size_y.
    let loop_outer = ProfileLoop2d::from_segments(vec![
        ProfileSegment2d::Line {
            start: [0.0, 0.0],
            end: [spec.size_z, 0.0],
        },
        ProfileSegment2d::Line {
            start: [spec.size_z, 0.0],
            end: [0.0, spec.size_x],
        },
        ProfileSegment2d::Line {
            start: [0.0, spec.size_x],
            end: [0.0, 0.0],
        },
    ])?;
    let profile = Profile2d::new(
        spec.origin,
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        loop_outer,
        Vec::new(),
    )?;
    kernel_extrude(&profile, ExtrudeConfig::new(spec.size_y, false, origin))
}

/// Constructs a validated regular polygonal prism solid from `spec`.
pub fn kernel_prism(
    spec: &PrismSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    check_finite3(spec.center, "prism center")?;
    if spec.sides < 3
        || !spec.radius.is_finite()
        || spec.radius <= 0.0
        || !spec.height.is_finite()
        || spec.height <= 0.0
    {
        return Err(FeatureError::InvalidParameter(format!(
            "prism requires sides >= 3, radius > 0, height > 0, got sides={}, radius={}, height={}",
            spec.sides, spec.radius, spec.height
        )));
    }
    let mut pts = Vec::with_capacity(spec.sides);
    for idx in 0..spec.sides {
        let theta = TAU * (idx as f64) / (spec.sides as f64);
        pts.push([spec.radius * theta.cos(), spec.radius * theta.sin()]);
    }
    let mut segs = Vec::with_capacity(spec.sides);
    for idx in 0..spec.sides {
        segs.push(ProfileSegment2d::Line {
            start: pts[idx],
            end: pts[(idx + 1) % spec.sides],
        });
    }
    let loop_outer = ProfileLoop2d::from_segments(segs)?;
    let profile = Profile2d::new(
        spec.center,
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        loop_outer,
        Vec::new(),
    )?;
    kernel_extrude(&profile, ExtrudeConfig::new(spec.height, false, origin))
}

/// Computes the exact analytical volume in `mm^3` for [`Text3dSpec`] with `text`, `height_mm`,
/// and `depth_mm`.
pub fn text3d_analytical_volume(
    text: &str,
    height_mm: f64,
    depth_mm: f64,
) -> Result<f64, FeatureError> {
    if !height_mm.is_finite() || height_mm <= 0.0 || !depth_mm.is_finite() || depth_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "text3d requires finite positive height_mm ({height_mm}) and depth_mm ({depth_mm})"
        )));
    }
    let (cells, cell_size) = build_text3d_grid(text, height_mm)?;
    Ok((cells.len() as f64) * cell_size * cell_size * depth_mm)
}

/// Constructs a validated 3D extruded geometric block-letter solid from `spec`.
pub fn kernel_text3d(
    spec: &Text3dSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    check_finite3(spec.origin, "text3d origin")?;
    if !spec.height_mm.is_finite()
        || spec.height_mm <= 0.0
        || !spec.depth_mm.is_finite()
        || spec.depth_mm <= 0.0
    {
        return Err(FeatureError::InvalidParameter(format!(
            "text3d requires finite positive height_mm ({}) and depth_mm ({})",
            spec.height_mm, spec.depth_mm
        )));
    }
    let (cells, cell_size) = build_text3d_grid(&spec.text, spec.height_mm)?;
    let (outer, holes) = extract_grid_profile_loops(&cells, cell_size)?;
    let profile = Profile2d::new(spec.origin, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], outer, holes)?;
    kernel_extrude(&profile, ExtrudeConfig::new(spec.depth_mm, false, origin))
}

fn build_text3d_grid(
    text: &str,
    height_mm: f64,
) -> Result<(BTreeSet<(i32, i32)>, f64), FeatureError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(FeatureError::InvalidParameter(
            "text3d string must contain at least one non-whitespace character".to_string(),
        ));
    }

    let chars: Vec<char> = trimmed.chars().collect();
    let non_space_count = chars.iter().filter(|c| !c.is_whitespace()).count();
    if non_space_count == 0 {
        return Err(FeatureError::InvalidParameter(
            "text3d string must contain at least one non-whitespace character".to_string(),
        ));
    }

    let add_baseline = non_space_count > 1;
    let total_rows = if add_baseline { 8.0 } else { 7.0 };
    let y_offset: i32 = if add_baseline { 1 } else { 0 };
    let cell_size = height_mm / total_rows;

    let mut cells: BTreeSet<(i32, i32)> = BTreeSet::new();
    let mut cursor_x: i32 = 0;

    for (idx, ch) in chars.iter().copied().enumerate() {
        if ch.is_whitespace() {
            cursor_x += 3;
            continue;
        }
        let bitmap = block_glyph_5x7(ch)?;
        for (row_idx, row_str) in bitmap.iter().enumerate() {
            let gy = (6 - row_idx as i32) + y_offset;
            for (col_idx, b) in row_str.bytes().enumerate() {
                if b == b'#' {
                    cells.insert((cursor_x + col_idx as i32, gy));
                }
            }
        }
        cursor_x += 5;
        if idx + 1 < chars.len() && !chars[idx + 1].is_whitespace() {
            cursor_x += 1;
        }
    }

    if add_baseline {
        for gx in 0..cursor_x {
            cells.insert((gx, 0));
        }
    }

    Ok((cells, cell_size))
}

fn block_glyph_5x7(ch: char) -> Result<[&'static str; 7], FeatureError> {
    // Strictly 4-connected 5x7 orthogonal block glyphs (zero diagonal-only pinch vertices)
    // with bottom-row contact so multi-character strings connect cleanly to row 0.
    let upper = ch.to_ascii_uppercase();
    let glyph = match upper {
        'A' => [
            "#####", "#...#", "#...#", "#####", "#...#", "#...#", "#...#",
        ],
        'B' => [
            "####.", "#..##", "#..##", "####.", "#..##", "#..##", "####.",
        ],
        'C' => [
            "#####", "#....", "#....", "#....", "#....", "#....", "#####",
        ],
        'D' => [
            "####.", "#..##", "#...#", "#...#", "#...#", "#..##", "####.",
        ],
        'E' => [
            "#####", "#....", "#....", "####.", "#....", "#....", "#####",
        ],
        'F' => [
            "#####", "#....", "#....", "####.", "#....", "#....", "#....",
        ],
        'G' => [
            "#####", "#....", "#....", "#.###", "#...#", "#...#", "#####",
        ],
        'H' => [
            "#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#",
        ],
        'I' => [
            "#####", "..#..", "..#..", "..#..", "..#..", "..#..", "#####",
        ],
        'J' => [
            "#####", "...#.", "...#.", "...#.", "#..#.", "#..#.", "####.",
        ],
        'K' => [
            "#..##", "#..#.", "####.", "###..", "####.", "#..#.", "#..##",
        ],
        'L' => [
            "#....", "#....", "#....", "#....", "#....", "#....", "#####",
        ],
        'M' => [
            "##.##", "#####", "#.#.#", "#.#.#", "#...#", "#...#", "#...#",
        ],
        'N' => [
            "##..#", "###.#", "#####", "#.###", "#..##", "#...#", "#...#",
        ],
        'O' => [
            "#####", "#...#", "#...#", "#...#", "#...#", "#...#", "#####",
        ],
        'P' => [
            "#####", "#...#", "#...#", "#####", "#....", "#....", "#....",
        ],
        'Q' => [
            "#####", "#...#", "#...#", "#...#", "#..##", "#..##", "#####",
        ],
        'R' => [
            "#####", "#...#", "#...#", "#####", "###..", "####.", "#..##",
        ],
        'S' => [
            "#####", "#....", "#....", "#####", "....#", "....#", "#####",
        ],
        'T' => [
            "#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#..",
        ],
        'U' => [
            "#...#", "#...#", "#...#", "#...#", "#...#", "#...#", "#####",
        ],
        'V' => [
            "#...#", "#...#", "#...#", "##.##", ".###.", ".###.", "..#..",
        ],
        'W' => [
            "#...#", "#...#", "#...#", "#.#.#", "#.#.#", "#####", "##.##",
        ],
        'X' => [
            "##.##", ".###.", "..#..", ".###.", "##.##", "#...#", "#...#",
        ],
        'Y' => [
            "#...#", "#...#", "##.##", ".###.", "..#..", "..#..", "..#..",
        ],
        'Z' => [
            "#####", "...##", "..###", ".###.", "###..", "##...", "#####",
        ],
        '0' => [
            "#####", "#...#", "#...#", "#...#", "#...#", "#...#", "#####",
        ],
        '1' => [
            ".##..", "..#..", "..#..", "..#..", "..#..", "..#..", "#####",
        ],
        '2' => [
            "#####", "....#", "....#", "#####", "#....", "#....", "#####",
        ],
        '3' => [
            "#####", "....#", "....#", "#####", "....#", "....#", "#####",
        ],
        '4' => [
            "#...#", "#...#", "#...#", "#####", "....#", "....#", "....#",
        ],
        '5' => [
            "#####", "#....", "#....", "#####", "....#", "....#", "#####",
        ],
        '6' => [
            "#####", "#....", "#....", "#####", "#...#", "#...#", "#####",
        ],
        '7' => [
            "#####", "....#", "....#", "...##", "...#.", "...#.", "...#.",
        ],
        '8' => [
            "#####", "#...#", "#...#", "#####", "#...#", "#...#", "#####",
        ],
        '9' => [
            "#####", "#...#", "#...#", "#####", "....#", "....#", "#####",
        ],
        '_' => [
            ".....", ".....", ".....", ".....", ".....", ".....", "#####",
        ],
        '.' => [
            ".....", ".....", ".....", ".....", ".....", ".##..", ".##..",
        ],
        '!' => [
            "..#..", "..#..", "..#..", "..#..", "..#..", "..#..", "..#..",
        ],
        other => {
            return Err(FeatureError::InvalidParameter(format!(
                "unsupported text3d glyph `{other}` (supported: A-Z, 0-9, space, `_`, `.`, `!`)"
            )));
        }
    };
    Ok(glyph)
}

fn extract_grid_profile_loops(
    cells: &BTreeSet<(i32, i32)>,
    cell_size: f64,
) -> Result<(ProfileLoop2d, Vec<ProfileLoop2d>), FeatureError> {
    let mut next_edge: BTreeMap<(i32, i32), (i32, i32)> = BTreeMap::new();
    for &(x, y) in cells {
        let edges = [
            ((x, y - 1), (x, y), (x + 1, y)),
            ((x + 1, y), (x + 1, y), (x + 1, y + 1)),
            ((x, y + 1), (x + 1, y + 1), (x, y + 1)),
            ((x - 1, y), (x, y + 1), (x, y)),
        ];
        for (neighbor, start, end) in edges {
            if !cells.contains(&neighbor) && next_edge.insert(start, end).is_some() {
                return Err(FeatureError::NonManifold(format!(
                    "non-manifold pinch vertex at grid point {start:?} in text3d profile"
                )));
            }
        }
    }

    let mut visited: BTreeSet<(i32, i32)> = BTreeSet::new();
    let mut outer_loop: Option<ProfileLoop2d> = None;
    let mut hole_loops: Vec<ProfileLoop2d> = Vec::new();

    for &start in next_edge.keys() {
        if visited.contains(&start) {
            continue;
        }
        let mut raw_pts: Vec<(i32, i32)> = Vec::new();
        let mut cur = start;
        loop {
            if !visited.insert(cur) {
                return Err(FeatureError::NonManifold(
                    "self-intersecting boundary loop in text3d profile".to_string(),
                ));
            }
            raw_pts.push(cur);
            cur = *next_edge.get(&cur).ok_or_else(|| {
                FeatureError::NonManifold("open boundary loop in text3d profile".to_string())
            })?;
            if cur == start {
                break;
            }
        }

        // Collapse collinear intermediate vertices.
        let n = raw_pts.len();
        let mut corners: Vec<(i32, i32)> = Vec::with_capacity(n);
        for i in 0..n {
            let prev = raw_pts[(i + n - 1) % n];
            let curr = raw_pts[i];
            let next = raw_pts[(i + 1) % n];
            let d1 = (curr.0 - prev.0, curr.1 - prev.1);
            let d2 = (next.0 - curr.0, next.1 - curr.1);
            if d1.0 * d2.1 - d1.1 * d2.0 != 0 {
                corners.push(curr);
            }
        }
        if corners.len() < 3 {
            return Err(FeatureError::NonManifold(
                "degenerate boundary loop in text3d profile".to_string(),
            ));
        }

        let mut signed_area2: i64 = 0;
        for i in 0..corners.len() {
            let a = corners[i];
            let b = corners[(i + 1) % corners.len()];
            signed_area2 += i64::from(a.0) * i64::from(b.1) - i64::from(b.0) * i64::from(a.1);
        }

        let mut segs = Vec::with_capacity(corners.len());
        for i in 0..corners.len() {
            let a = corners[i];
            let b = corners[(i + 1) % corners.len()];
            segs.push(ProfileSegment2d::Line {
                start: [f64::from(a.0) * cell_size, f64::from(a.1) * cell_size],
                end: [f64::from(b.0) * cell_size, f64::from(b.1) * cell_size],
            });
        }
        let ploop = ProfileLoop2d::from_segments(segs)?;
        if signed_area2 > 0 {
            if outer_loop.is_some() {
                return Err(FeatureError::NonManifold(
                    "disconnected outer loops in text3d profile".to_string(),
                ));
            }
            outer_loop = Some(ploop);
        } else {
            hole_loops.push(ploop);
        }
    }

    let outer = outer_loop.ok_or_else(|| {
        FeatureError::NonManifold("missing outer boundary loop in text3d profile".to_string())
    })?;
    Ok((outer, hole_loops))
}

/// Cuts a simple, drilled, counterbored, or countersunk hole defined by `spec` into `target`.
pub fn kernel_hole(
    target: &KernelSolid,
    spec: HoleSpec,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let (model, solid, hist) = hole_feature(&target.model, target.solid, spec)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
}

fn hole_axial_bounds(
    target: &KernelSolid,
    entry_point: [f64; 3],
    d_unit: [f64; 3],
    outer_diam: f64,
    csink_overhang_cap: Option<f64>,
) -> Result<(f64, f64), FeatureError> {
    let (bmin, bmax) = target.bounding_box()?;
    let mut proj_min = f64::INFINITY;
    let mut proj_max = f64::NEG_INFINITY;
    for ix in [bmin[0], bmax[0]] {
        for iy in [bmin[1], bmax[1]] {
            for iz in [bmin[2], bmax[2]] {
                let s = dot3(sub3([ix, iy, iz], entry_point), d_unit);
                proj_min = proj_min.min(s);
                proj_max = proj_max.max(s);
            }
        }
    }
    if !proj_max.is_finite() || proj_max <= 1e-6 {
        return Err(FeatureError::InvalidParameter(
            "hole direction does not enter target solid bounding box".to_string(),
        ));
    }
    let span = (proj_max - proj_min).max(outer_diam).max(1.0);
    let overhang = csink_overhang_cap.unwrap_or_else(|| (0.15 * span).clamp(0.05, 1.0));
    let exit_margin = (0.25 * span).clamp(0.1, 2.0);
    Ok((overhang, proj_max + exit_margin))
}

/// Builds the standalone revolved analytic cutter solid for a [`HoleSpec`] against `target`.
pub(crate) fn build_hole_cutter_solid(
    target: &KernelSolid,
    spec: HoleSpec,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    target.validate()?;
    check_finite3(spec.entry_point, "hole entry_point")?;
    let d_unit = normalize3(spec.direction, "hole direction")?;

    let (outer_diam, csink_overhang_cap) = match spec.kind {
        HoleKind::Simple {
            diameter,
            depth,
            tip_angle,
        } => {
            if !diameter.is_finite() || diameter <= 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "hole diameter must be finite and positive, got {diameter}"
                )));
            }
            if let Some(d) = depth
                && (!d.is_finite() || d <= 1e-6)
            {
                return Err(FeatureError::InvalidParameter(format!(
                    "hole depth must be finite and positive, got {d}"
                )));
            }
            if let Some(alpha) = tip_angle {
                if depth.is_none() {
                    return Err(FeatureError::InvalidParameter(
                        "through-hole cannot specify tip_angle".to_string(),
                    ));
                }
                if !alpha.is_finite() || alpha <= 1e-6 || alpha >= PI - 1e-6 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "hole tip_angle must be finite in (0, PI), got {alpha}"
                    )));
                }
            }
            (diameter, None)
        }
        HoleKind::Counterbore {
            diameter,
            depth,
            cbore_diameter,
            cbore_depth,
        } => {
            if !diameter.is_finite()
                || diameter <= 1e-6
                || !cbore_diameter.is_finite()
                || cbore_diameter <= diameter + 1e-6
            {
                return Err(FeatureError::InvalidParameter(format!(
                    "counterbore diameter ({cbore_diameter}) must exceed bore diameter ({diameter})"
                )));
            }
            if !cbore_depth.is_finite() || cbore_depth <= 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "counterbore depth must be finite and positive, got {cbore_depth}"
                )));
            }
            if let Some(d) = depth
                && (!d.is_finite() || d <= cbore_depth + 1e-6)
            {
                return Err(FeatureError::InvalidParameter(format!(
                    "counterbore total depth ({d}) must exceed cbore_depth ({cbore_depth})"
                )));
            }
            (cbore_diameter, None)
        }
        HoleKind::Countersink {
            diameter,
            depth,
            csink_diameter,
            csink_angle,
        } => {
            if !diameter.is_finite()
                || diameter <= 1e-6
                || !csink_diameter.is_finite()
                || csink_diameter <= diameter + 1e-6
            {
                return Err(FeatureError::InvalidParameter(format!(
                    "countersink diameter ({csink_diameter}) must exceed bore diameter ({diameter})"
                )));
            }
            if !csink_angle.is_finite() || csink_angle <= 1e-6 || csink_angle >= PI - 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "countersink angle must be finite in (0, PI), got {csink_angle}"
                )));
            }
            let half_tan = (0.5 * csink_angle).tan();
            let h_csink = 0.5 * (csink_diameter - diameter) / half_tan;
            if !h_csink.is_finite() || h_csink <= 1e-6 {
                return Err(FeatureError::InvalidParameter(
                    "countersink cone axial height is degenerate".to_string(),
                ));
            }
            if let Some(d) = depth
                && (!d.is_finite() || d <= h_csink + 1e-6)
            {
                return Err(FeatureError::InvalidParameter(format!(
                    "countersink total depth ({d}) must exceed countersink height ({h_csink:.6})"
                )));
            }
            let oh = (0.15 * csink_diameter / half_tan.max(0.25)).clamp(0.02, 0.5 * csink_diameter);
            (csink_diameter, Some(oh))
        }
    };

    let (oh, z_through) = hole_axial_bounds(
        target,
        spec.entry_point,
        d_unit,
        outer_diam,
        csink_overhang_cap,
    )?;

    let pts: Vec<[f64; 2]> = match spec.kind {
        HoleKind::Simple {
            diameter,
            depth,
            tip_angle: None,
        } => {
            let r = 0.5 * diameter;
            let z_end = depth.unwrap_or(z_through);
            vec![[0.0, -oh], [r, -oh], [r, z_end], [0.0, z_end]]
        }
        HoleKind::Simple {
            diameter,
            depth: Some(d),
            tip_angle: Some(alpha),
        } => {
            let r = 0.5 * diameter;
            let h_tip = r / (0.5 * alpha).tan();
            vec![[0.0, -oh], [r, -oh], [r, d], [0.0, d + h_tip]]
        }
        HoleKind::Simple {
            depth: None,
            tip_angle: Some(_),
            ..
        } => {
            return Err(FeatureError::InvalidParameter(
                "through-hole cannot specify tip_angle".to_string(),
            ));
        }
        HoleKind::Counterbore {
            diameter,
            depth,
            cbore_diameter,
            cbore_depth,
        } => {
            let r = 0.5 * diameter;
            let r_cb = 0.5 * cbore_diameter;
            let z_end = depth.unwrap_or_else(|| z_through.max(cbore_depth + 0.5));
            vec![
                [0.0, -oh],
                [r_cb, -oh],
                [r_cb, cbore_depth],
                [r, cbore_depth],
                [r, z_end],
                [0.0, z_end],
            ]
        }
        HoleKind::Countersink {
            diameter,
            depth,
            csink_diameter,
            csink_angle,
        } => {
            let r = 0.5 * diameter;
            let r_cs = 0.5 * csink_diameter;
            let half_tan = (0.5 * csink_angle).tan();
            let h_csink = (r_cs - r) / half_tan;
            let r_top = r_cs + oh * half_tan;
            let z_end = depth.unwrap_or_else(|| z_through.max(h_csink + 0.5));
            vec![
                [0.0, -oh],
                [r_top, -oh],
                [r, h_csink],
                [r, z_end],
                [0.0, z_end],
            ]
        }
    };

    let (r_dir, _) = orthonormal_basis_from_normal(d_unit)?;
    let loop_2d = ProfileLoop2d::polygon(&pts)?;
    let prof = Profile2d::new(spec.entry_point, r_dir, d_unit, loop_2d, Vec::new())?;
    kernel_revolve(
        &prof,
        RevolveConfig::new(spec.entry_point, d_unit, TAU, spec.origin),
    )
}

/// Builds the standalone teardrop cutter solid for `target`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_teardrop_cutter_solid(
    target: &KernelSolid,
    entry_point: [f64; 3],
    direction: [f64; 3],
    diameter_mm: f64,
    depth_mm: Option<f64>,
    overhang_angle_deg: f64,
    up_axis: [f64; 3],
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    target.validate()?;
    check_finite3(entry_point, "teardrop hole entry_point")?;
    let d_unit = normalize3(direction, "teardrop hole direction")?;
    check_finite3(up_axis, "teardrop up_axis")?;
    if !diameter_mm.is_finite() || diameter_mm <= 1e-6 {
        return Err(FeatureError::InvalidParameter(format!(
            "teardrop hole diameter_mm must be finite and positive, got {diameter_mm}"
        )));
    }
    if let Some(d) = depth_mm
        && (!d.is_finite() || d <= 1e-6)
    {
        return Err(FeatureError::InvalidParameter(format!(
            "teardrop hole depth_mm must be finite and positive, got {d}"
        )));
    }
    if !overhang_angle_deg.is_finite()
        || overhang_angle_deg <= 1e-3
        || overhang_angle_deg >= 90.0 - 1e-3
    {
        return Err(FeatureError::InvalidParameter(format!(
            "teardrop hole overhang_angle_deg must be finite in (0, 90), got {overhang_angle_deg}"
        )));
    }

    let v_proj = sub3(up_axis, scale3(d_unit, dot3(up_axis, d_unit)));
    let v_axis = normalize3(v_proj, "teardrop up_axis projection onto entry plane")?;
    let u_axis = normalize3(cross3(v_axis, d_unit), "teardrop entry plane u_axis")?;

    let r = 0.5 * diameter_mm;
    let alpha = overhang_angle_deg.to_radians();
    let (sin_a, cos_a) = alpha.sin_cos();
    let p_left = [-r * cos_a, r * sin_a];
    let p_right = [r * cos_a, r * sin_a];
    let y_peak = r / sin_a;
    let p_peak = [0.0, y_peak];

    let outer = ProfileLoop2d::from_segments(vec![
        ProfileSegment2d::Arc {
            center: [0.0, 0.0],
            radius: r,
            start_angle: PI - alpha,
            sweep: PI + 2.0 * alpha,
        },
        ProfileSegment2d::Line {
            start: p_right,
            end: p_peak,
        },
        ProfileSegment2d::Line {
            start: p_peak,
            end: p_left,
        },
    ])?;

    let (bmin, bmax) = target.bounding_box()?;
    let mut proj_min = f64::INFINITY;
    let mut proj_max = f64::NEG_INFINITY;
    for ix in [bmin[0], bmax[0]] {
        for iy in [bmin[1], bmax[1]] {
            for iz in [bmin[2], bmax[2]] {
                let s = dot3(sub3([ix, iy, iz], entry_point), d_unit);
                proj_min = proj_min.min(s);
                proj_max = proj_max.max(s);
            }
        }
    }
    if !proj_max.is_finite() || proj_max <= 1e-6 {
        return Err(FeatureError::InvalidParameter(
            "teardrop hole direction does not enter target solid bounding box".to_string(),
        ));
    }

    let span = (proj_max - proj_min)
        .max(diameter_mm.max(2.0 * y_peak))
        .max(1.0);
    let overhang = (0.15 * span).clamp(0.05, 1.0);
    let z_end = match depth_mm {
        Some(d) => d,
        None => proj_max + (0.25 * span).clamp(0.1, 2.0),
    };
    let cutter_origin = add3(entry_point, scale3(d_unit, -overhang));
    let profile = Profile2d::new(cutter_origin, u_axis, v_axis, outer, Vec::new())?;
    kernel_extrude(
        &profile,
        ExtrudeConfig::new(z_end + overhang, false, origin),
    )
}

/// Cuts a self-supporting teardrop hole along `direction` (with roof peak aligned toward
/// `up_axis` projected onto the hole entry plane) from `target`.
#[allow(clippy::too_many_arguments)]
pub fn kernel_teardrop_hole(
    target: &KernelSolid,
    entry_point: [f64; 3],
    direction: [f64; 3],
    diameter_mm: f64,
    depth_mm: Option<f64>,
    overhang_angle_deg: f64,
    up_axis: [f64; 3],
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let (cutter_solid, _) = build_teardrop_cutter_solid(
        target,
        entry_point,
        direction,
        diameter_mm,
        depth_mm,
        overhang_angle_deg,
        up_axis,
        origin,
    )?;
    let (out_solid, hist) = kernel_boolean(target, &cutter_solid, BooleanOp::Difference)?;
    let any_cutter_survived = hist
        .faces
        .iter()
        .any(|fe| fe.source.source == 1 && !fe.results.is_empty());
    if !any_cutter_survived {
        return Err(FeatureError::InvalidParameter(
            "teardrop hole cutter does not intersect target solid".to_string(),
        ));
    }
    out_solid.validate()?;
    Ok((out_solid, hist))
}

fn resolve_far_side_seat_exit(
    base_before_hole: &KernelSolid,
    entry_point: [f64; 3],
    direction: [f64; 3],
    bore_diameter_mm: f64,
    front_seat_depth_mm: f64,
    seat: FarSideSeatSpec,
) -> Result<([f64; 3], [f64; 3]), FeatureError> {
    check_finite3(entry_point, "far-side hole entry_point")?;
    let d_unit = normalize3(direction, "far-side hole direction")?;
    let (bmin, bmax) = base_before_hole.bounding_box()?;
    let diag = norm3(sub3(bmax, bmin));
    if !diag.is_finite() || diag <= 1e-6 {
        return Err(FeatureError::InvalidParameter(
            "target solid bounding box is degenerate for far-side hole".to_string(),
        ));
    }

    let mesh = base_before_hole
        .model
        .tessellate_solid(base_before_hole.solid, TessellationLod::Fine)?;
    let bvh = TriangleBvh::from_mesh(&mesh.welded_positions, &mesh.welded_triangles);
    let hits = bvh.ray_intersect_all(entry_point, d_unit, -1e-4, diag + 10.0, 1e-6, 1e-6);

    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    for h in &hits {
        t_min = t_min.min(h.t);
        t_max = t_max.max(h.t);
    }
    if !t_max.is_finite() || t_max <= 1e-3 {
        return Err(FeatureError::InvalidParameter(
            "far-side hole ray failed to hit an exit face along hole direction".to_string(),
        ));
    }
    let t_enter = t_min.max(0.0);
    let axis_span = t_max - t_enter;
    if axis_span <= 1e-3 {
        return Err(FeatureError::InvalidParameter(format!(
            "far-side hole solid thickness ({axis_span}) along axis is too small"
        )));
    }
    let exit_point = add3(entry_point, scale3(d_unit, t_max));
    let inward_dir = neg3(d_unit);

    match seat {
        FarSideSeatSpec::Counterbore {
            diameter_mm,
            depth_mm,
        } => {
            if !diameter_mm.is_finite() || diameter_mm <= bore_diameter_mm + 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "far_side_counterbore diameter ({diameter_mm}) must exceed bore diameter ({bore_diameter_mm})"
                )));
            }
            if !depth_mm.is_finite() || depth_mm <= 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "far_side_counterbore depth ({depth_mm}) must be positive"
                )));
            }
            if depth_mm + front_seat_depth_mm >= axis_span - 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "far_side_counterbore depth ({depth_mm}) plus front seat ({front_seat_depth_mm}) exceeds plate thickness ({axis_span})"
                )));
            }
        }
        FarSideSeatSpec::Countersink {
            diameter_mm,
            angle_deg,
        } => {
            if !diameter_mm.is_finite() || diameter_mm <= bore_diameter_mm + 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "far_side_countersink diameter ({diameter_mm}) must exceed bore diameter ({bore_diameter_mm})"
                )));
            }
            if !angle_deg.is_finite() || angle_deg <= 1e-3 || angle_deg >= 180.0 - 1e-3 {
                return Err(FeatureError::InvalidParameter(format!(
                    "far_side_countersink angle_deg must be finite in (0, 180), got {angle_deg}"
                )));
            }
            let half_tan = (0.5 * angle_deg.to_radians()).tan();
            let h_csink = (0.5 * diameter_mm - 0.5 * bore_diameter_mm) / half_tan;
            if !h_csink.is_finite() || h_csink <= 1e-6 {
                return Err(FeatureError::InvalidParameter(
                    "far_side_countersink height is degenerate".to_string(),
                ));
            }
            if h_csink + front_seat_depth_mm >= axis_span - 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "far_side_countersink height ({h_csink}) plus front seat ({front_seat_depth_mm}) exceeds plate thickness ({axis_span})"
                )));
            }
        }
    }
    Ok((exit_point, inward_dir))
}

/// Builds the standalone far-side counterbore or countersink cutter solid for `base_before_hole`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_far_side_seat_cutter_solid(
    base_before_hole: &KernelSolid,
    entry_point: [f64; 3],
    direction: [f64; 3],
    bore_diameter_mm: f64,
    front_seat_depth_mm: f64,
    seat: FarSideSeatSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let (exit_point, inward_dir) = resolve_far_side_seat_exit(
        base_before_hole,
        entry_point,
        direction,
        bore_diameter_mm,
        front_seat_depth_mm,
        seat,
    )?;
    match seat {
        FarSideSeatSpec::Counterbore {
            diameter_mm,
            depth_mm,
        } => {
            let spec = HoleSpec::new(
                exit_point,
                inward_dir,
                HoleKind::Simple {
                    diameter: diameter_mm,
                    depth: Some(depth_mm),
                    tip_angle: None,
                },
                origin,
            );
            build_hole_cutter_solid(base_before_hole, spec)
        }
        FarSideSeatSpec::Countersink {
            diameter_mm,
            angle_deg,
        } => {
            let half_tan = (0.5 * angle_deg.to_radians()).tan();
            let r_cs = 0.5 * diameter_mm;
            let oh = (0.15 * diameter_mm / half_tan.max(0.25)).clamp(0.02, 0.5 * diameter_mm);
            let r_top = r_cs + oh * half_tan;
            let h_apex = r_cs / half_tan;
            let (r_dir, _) = orthonormal_basis_from_normal(inward_dir)?;
            let rz_loop = ProfileLoop2d::polygon(&[[0.0, -oh], [r_top, -oh], [0.0, h_apex]])?;
            let prof = Profile2d::new(exit_point, r_dir, inward_dir, rz_loop, Vec::new())?;
            kernel_revolve(
                &prof,
                RevolveConfig::new(exit_point, inward_dir, TAU, origin),
            )
        }
    }
}

/// Locates the through-hole exit point on `base_before_hole` along `(entry_point, direction)`
/// and cuts a far-side counterbore or countersink `seat` inward along `-direction`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn kernel_far_side_seat(
    base_before_hole: &KernelSolid,
    after_main_hole: &KernelSolid,
    entry_point: [f64; 3],
    direction: [f64; 3],
    bore_diameter_mm: f64,
    front_seat_depth_mm: f64,
    seat: FarSideSeatSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let (exit_point, inward_dir) = resolve_far_side_seat_exit(
        base_before_hole,
        entry_point,
        direction,
        bore_diameter_mm,
        front_seat_depth_mm,
        seat,
    )?;

    match seat {
        FarSideSeatSpec::Counterbore {
            diameter_mm,
            depth_mm,
        } => {
            let spec = HoleSpec::new(
                exit_point,
                inward_dir,
                HoleKind::Simple {
                    diameter: diameter_mm,
                    depth: Some(depth_mm),
                    tip_angle: None,
                },
                origin,
            );
            kernel_hole(after_main_hole, spec)
        }
        FarSideSeatSpec::Countersink { .. } => {
            let (cone_cutter, _) = build_far_side_seat_cutter_solid(
                base_before_hole,
                entry_point,
                direction,
                bore_diameter_mm,
                front_seat_depth_mm,
                seat,
                origin,
            )?;
            let (out_solid, hist) =
                kernel_boolean(after_main_hole, &cone_cutter, BooleanOp::Difference)?;
            let any_cutter_survived = hist
                .faces
                .iter()
                .any(|fe| fe.source.source == 1 && !fe.results.is_empty());
            if !any_cutter_survived {
                return Err(FeatureError::InvalidParameter(
                    "far_side_countersink cone cutter did not intersect target solid".to_string(),
                ));
            }
            out_solid.validate()?;
            Ok((out_solid, hist))
        }
    }
}

/// Applies a solid Boolean operation (`Union`, `Difference`, `Intersection`) producing one solid.
pub fn kernel_boolean(
    a: &KernelSolid,
    b: &KernelSolid,
    op: BooleanOp,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let (mut solids, hist) = kernel_boolean_multi(a, b, op)?;
    if solids.len() != 1 {
        return Err(FeatureError::NonManifold(format!(
            "boolean operation expected 1 solid, got {}",
            solids.len()
        )));
    }
    let solid = solids.pop().ok_or_else(|| {
        FeatureError::NonManifold("boolean operation produced empty solid list".to_string())
    })?;
    Ok((solid, hist))
}

/// Applies a solid Boolean operation returning one or more disjoint manifold [`KernelSolid`]s.
pub fn kernel_boolean_multi(
    a: &KernelSolid,
    b: &KernelSolid,
    op: BooleanOp,
) -> Result<(Vec<KernelSolid>, EvolutionHistory), FeatureError> {
    match boolean_solids(&a.model, a.solid, &b.model, b.solid, op) {
        Ok((out_model, hist)) => finalize_boolean_output(out_model, hist),
        Err(orig_err @ BrepError::BooleanError(_)) => {
            boolean_solids_perturbed_fallback(a, b, op, orig_err)
        }
        Err(other) => Err(other.into()),
    }
}

#[path = "kernel_fallback.rs"]
mod fallback;

use fallback::{
    boolean_solids_perturbed_fallback, chamfer_vertex_disjoint_batches, finalize_boolean_output,
};

/// Applies constant-radius rolling-ball edge fillets of `radius` to `edges` of `target`.
pub fn kernel_fillet(
    target: &KernelSolid,
    edges: &[EdgeId],
    radius: f64,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mut model = target.model.clone();
    let (solid, hist) = fillet_edges(&mut model, target.solid, edges, radius)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
}

/// Applies asymmetric setback chamfers `(d1, d2)` to `edges` of `target`.
pub fn kernel_chamfer(
    target: &KernelSolid,
    edges: &[EdgeId],
    d1: f64,
    d2: f64,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mut model = target.model.clone();
    match chamfer_edges(&mut model, target.solid, edges, d1, d2) {
        Ok((solid, hist)) => {
            let ks = KernelSolid::new(model, solid)?;
            ks.validate()?;
            Ok((ks, hist))
        }
        Err(BrepError::BooleanError(msg))
            if edges.len() > 1 && msg.contains("expected 1 solid from chamfer") =>
        {
            chamfer_vertex_disjoint_batches(target, edges, d1, d2)
                .map_err(|_| FeatureError::Kernel(BrepError::BooleanError(msg)))
        }
        Err(err) => Err(FeatureError::Kernel(err)),
    }
}

/// Shells `target` into a thin-walled solid of wall `thickness` (positive inward, negative
/// outward), optionally opening `open_faces`.
pub fn kernel_shell(
    target: &KernelSolid,
    thickness: f64,
    open_faces: &[FaceId],
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mut model = target.model.clone();
    let cfg = ShellOffsetConfig::default();
    let (solid, hist) = shell_solid(&mut model, target.solid, thickness, open_faces, &cfg)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
}

/// Uniformly offsets every face of `target` along its outward normal by `distance`.
///
/// Supports both closed manifold solids and open surface shells.
pub fn kernel_offset_solid(
    target: &KernelSolid,
    distance: f64,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if target.validate().is_err() && target.validate_open_shell().is_ok() {
        return kernel_offset_open_shell(target, distance, OriginFeature::new(0, 0));
    }
    let mut model = target.model.clone();
    let (solid, hist) = offset_solid(&mut model, target.solid, distance)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
}

fn is_full_domain_nurbs_face(model: &BrepModel, face: &Face, ns: &NurbsSurface) -> bool {
    if !face.inner_loops.is_empty() {
        return false;
    }
    let Ok(ces) = model.loop_coedges(face.outer_loop) else {
        return false;
    };
    if ces.len() != 4 {
        return false;
    }
    let (u0, u1) = ns.domain_u();
    let (v0, v1) = ns.domain_v();
    let (Ok(p00), Ok(p10), Ok(p11), Ok(p01)) = (
        ns.eval(u0, v0),
        ns.eval(u1, v0),
        ns.eval(u1, v1),
        ns.eval(u0, v1),
    ) else {
        return false;
    };
    let expected = [p00, p10, p11, p01];
    for (ce_id, exp_pt) in ces.into_iter().zip(expected) {
        let Some(ce) = model.coedges.get(ce_id) else {
            return false;
        };
        let Some(edge) = model.edges.get(ce.edge) else {
            return false;
        };
        let v_start = if ce.sense { edge.start } else { edge.end };
        let Some(v) = model.vertices.get(v_start) else {
            return false;
        };
        if norm3(sub3(v.point, exp_pt)) > 1e-5 {
            return false;
        }
    }
    true
}

fn offset_point_on_surface_or_probe(
    surf: &Surface,
    point: [f64; 3],
    signed_dist: f64,
) -> Result<[f64; 3], FeatureError> {
    if signed_dist == 0.0 {
        return Ok(point);
    }
    let (u, v) = surf.uv_project(point)?;
    let normal = match surf.try_normal(u, v) {
        Ok(n) => n,
        Err(_) => {
            if let Surface::Nurbs(ns) = surf {
                let (u0, u1) = ns.domain_u();
                let (v0, v1) = ns.domain_v();
                let du = 1e-4 * (u1 - u0);
                let dv = 1e-4 * (v1 - v0);
                let u_probe = u.clamp(u0 + du, u1 - du);
                let v_probe = v.clamp(v0 + dv, v1 - dv);
                ns.normal(u_probe, v_probe).map_err(BrepError::from)?
            } else {
                surf.try_normal(u, v)?
            }
        }
    };
    Ok(add3(point, scale3(normal, signed_dist)))
}

fn offset_curve_on_surface(
    surf: &Surface,
    curve: &Curve,
    t_range: (f64, f64),
    ce_sense: bool,
    signed_dist: f64,
) -> Result<(Curve, (f64, f64)), FeatureError> {
    let (t_start, t_end) = if ce_sense {
        t_range
    } else {
        (t_range.1, t_range.0)
    };
    if matches!(curve, Curve::Line { .. })
        && matches!(
            surf,
            Surface::Plane { .. } | Surface::Cylinder { .. } | Surface::Cone { .. }
        )
    {
        let p0 = offset_point_on_surface_or_probe(surf, curve.try_eval(t_start)?, signed_dist)?;
        let p1 = offset_point_on_surface_or_probe(surf, curve.try_eval(t_end)?, signed_dist)?;
        let seg = sub3(p1, p0);
        let len = norm3(seg);
        if len > 1e-12 {
            return Ok((
                Curve::Line {
                    origin: p0,
                    dir: scale3(seg, 1.0 / len),
                },
                (0.0, len),
            ));
        }
    }
    const SAMPLES: usize = 17;
    let mut pts = Vec::with_capacity(SAMPLES);
    for k in 0..SAMPLES {
        let frac = (k as f64) / ((SAMPLES - 1) as f64);
        let t = t_start + (t_end - t_start) * frac;
        let p = curve.try_eval(t)?;
        pts.push(offset_point_on_surface_or_probe(surf, p, signed_dist)?);
    }
    let nc = NurbsCurve::interpolate(&pts, 3).map_err(BrepError::from)?;
    let dom = nc.domain();
    Ok((Curve::Nurbs(nc), dom))
}

fn build_offset_loop_edges(
    src: &BrepModel,
    dst: &mut BrepModel,
    orig_surf: &Surface,
    loop_id: cadr::brep::LoopId,
    signed_dist: f64,
) -> Result<Vec<(EdgeId, bool, Option<Curve2d>)>, FeatureError> {
    let ces = src.loop_coedges(loop_id)?;
    let mut segments = Vec::with_capacity(ces.len());
    for ce_id in ces {
        let ce = src
            .coedges
            .get(ce_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
        let edge = src
            .edges
            .get(ce.edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
        let (off_curve, off_range) =
            offset_curve_on_surface(orig_surf, &edge.curve, edge.t_range, ce.sense, signed_dist)?;
        let p0 = off_curve.try_eval(off_range.0)?;
        segments.push((off_curve, off_range, p0));
    }
    let mut verts = Vec::with_capacity(segments.len());
    for (_, _, p0) in &segments {
        verts.push(dst.add_vertex(*p0)?);
    }
    let n = segments.len();
    let mut out = Vec::with_capacity(n);
    for (idx, (off_curve, off_range, _)) in segments.into_iter().enumerate() {
        let v_start = verts[idx];
        let v_end = verts[(idx + 1) % n];
        let eid = dst.add_edge(v_start, v_end, off_curve, off_range);
        out.push((eid, true, None));
    }
    Ok(out)
}

fn clamp_interior_probe(val: f64, lo: f64, hi: f64, eps: f64) -> f64 {
    if (val - lo).abs() <= eps {
        (lo + eps).min(hi)
    } else if (hi - val).abs() <= eps {
        (hi - eps).max(lo)
    } else {
        val
    }
}

fn accumulate_edge_normal_fallback(
    ns: &NurbsSurface,
    u_probe: f64,
    v_probe: f64,
    u_min: f64,
    u_max: f64,
    v_min: f64,
    v_max: f64,
) -> Option<[f64; 3]> {
    let mut acc = [0.0, 0.0, 0.0];
    for k in 0..8 {
        let s = (k as f64 + 0.5) / 8.0;
        let vk = v_min + (v_max - v_min) * s;
        if let Ok(nk) = ns.normal(u_probe, vk) {
            acc = add3(acc, nk);
        }
    }
    let len = norm3(acc);
    if len > 1e-12 {
        return Some(scale3(acc, 1.0 / len));
    }
    let mut acc_u = [0.0, 0.0, 0.0];
    for k in 0..8 {
        let s = (k as f64 + 0.5) / 8.0;
        let uk = u_min + (u_max - u_min) * s;
        if let Ok(nk) = ns.normal(uk, v_probe) {
            acc_u = add3(acc_u, nk);
        }
    }
    let len_u = norm3(acc_u);
    if len_u > 1e-12 {
        return Some(scale3(acc_u, 1.0 / len_u));
    }
    ns.normal(0.5 * (u_min + u_max), 0.5 * (v_min + v_max)).ok()
}

fn eval_nurbs_offset_pt(
    ns: &NurbsSurface,
    u: f64,
    v: f64,
    distance: f64,
) -> Result<[f64; 3], FeatureError> {
    let p = ns.eval(u, v).map_err(BrepError::from)?;
    let n = match ns.normal(u, v) {
        Ok(n) => n,
        Err(orig_err) => {
            let (u_min, u_max) = ns.domain_u();
            let (v_min, v_max) = ns.domain_v();
            let u_probe = clamp_interior_probe(u, u_min, u_max, 1e-5 * (u_max - u_min));
            let v_probe = clamp_interior_probe(v, v_min, v_max, 1e-5 * (v_max - v_min));
            match ns.normal(u_probe, v_probe) {
                Ok(n_in) => n_in,
                Err(_) => accumulate_edge_normal_fallback(
                    ns, u_probe, v_probe, u_min, u_max, v_min, v_max,
                )
                .ok_or_else(|| BrepError::from(orig_err))?,
            }
        }
    };
    Ok(add3(p, scale3(n, distance)))
}

fn check_nurbs_offset_foldback_local(ns: &NurbsSurface, distance: f64) -> Result<(), FeatureError> {
    const CHECK_SAMPLES: usize = 16;
    let (u_min, u_max) = ns.domain_u();
    let (v_min, v_max) = ns.domain_v();
    let abs_d = distance.abs();
    for iu in 0..=CHECK_SAMPLES {
        let u = u_min + (u_max - u_min) * ((iu as f64) / (CHECK_SAMPLES as f64));
        for iv in 0..=CHECK_SAMPLES {
            let v = v_min + (v_max - v_min) * ((iv as f64) / (CHECK_SAMPLES as f64));
            let Ok((k1, k2)) = ns.principal_curvatures(u, v) else {
                continue;
            };
            for k in [k1, k2] {
                if k.is_finite() && k * distance > 0.0 {
                    let min_radius = 1.0 / k.abs();
                    if min_radius <= abs_d + 1e-12 {
                        return Err(BrepError::SelfIntersectingOffset(format!(
                            "NURBS offset distance {distance} folds surface at ({u:.4}, {v:.4}): \
                             min radius of curvature {min_radius:.6} <= |distance| ({abs_d:.6})"
                        ))
                        .into());
                    }
                }
            }
        }
    }
    Ok(())
}

fn initial_offset_axis_params_local(
    knots: &[f64],
    d_min: f64,
    d_max: f64,
    degree: usize,
    num_ctrl: usize,
) -> Vec<f64> {
    let mut breaks = vec![d_min];
    for &k in knots {
        if k > *breaks.last().unwrap_or(&d_min) + 1e-12 && k < d_max - 1e-12 {
            breaks.push(k);
        }
    }
    breaks.push(d_max);
    let n_spans = breaks.len().saturating_sub(1).max(1);
    let sub_per_span = if degree <= 1 && num_ctrl <= 2 && n_spans == 1 {
        3
    } else {
        let min_total = (num_ctrl * 2).clamp(8, 16);
        (degree + 1)
            .max(3)
            .max(min_total.div_ceil(n_spans))
            .min((16 / n_spans).max(2))
    };
    let mut out = Vec::with_capacity(n_spans * sub_per_span + 1);
    for (idx, w) in breaks.windows(2).enumerate() {
        let start = usize::from(idx > 0);
        for s in start..=sub_per_span {
            out.push(w[0] + (w[1] - w[0]) * ((s as f64) / (sub_per_span as f64)));
        }
    }
    out
}

fn averaged_grid_centripetal_params_local(grid: &[Vec<[f64; 3]>]) -> (Vec<f64>, Vec<f64>) {
    let nu = grid.len();
    let nv = grid[0].len();
    let mut u_bar = vec![0.0_f64; nu];
    let mut u_count = 0usize;
    for j in 0..nv {
        let mut chord = vec![0.0_f64; nu];
        for i in 1..nu {
            chord[i] = chord[i - 1] + norm3(sub3(grid[i][j], grid[i - 1][j])).sqrt();
        }
        let total = chord[nu - 1];
        if total > 1e-14 {
            for (slot, &c) in u_bar.iter_mut().zip(chord.iter()).skip(1) {
                *slot += c / total;
            }
            u_count += 1;
        }
    }
    if u_count > 0 {
        for val in &mut u_bar[1..nu - 1] {
            *val /= u_count as f64;
        }
        u_bar[nu - 1] = 1.0;
    } else {
        for (i, val) in u_bar.iter_mut().enumerate() {
            *val = (i as f64) / ((nu - 1) as f64);
        }
    }

    let mut v_bar = vec![0.0_f64; nv];
    let mut v_count = 0usize;
    for row in grid {
        let mut chord = vec![0.0_f64; nv];
        for j in 1..nv {
            chord[j] = chord[j - 1] + norm3(sub3(row[j], row[j - 1])).sqrt();
        }
        let total = chord[nv - 1];
        if total > 1e-14 {
            for (slot, &c) in v_bar.iter_mut().zip(chord.iter()).skip(1) {
                *slot += c / total;
            }
            v_count += 1;
        }
    }
    if v_count > 0 {
        for val in &mut v_bar[1..nv - 1] {
            *val /= v_count as f64;
        }
        v_bar[nv - 1] = 1.0;
    } else {
        for (j, val) in v_bar.iter_mut().enumerate() {
            *val = (j as f64) / ((nv - 1) as f64);
        }
    }

    (u_bar, v_bar)
}

fn local_project_nurbs_err_local(
    surf: &NurbsSurface,
    target: [f64; 3],
    init_u: f64,
    init_v: f64,
) -> f64 {
    let (u0, u1) = surf.domain_u();
    let (v0, v1) = surf.domain_v();
    let mut u = init_u.clamp(u0, u1);
    let mut v = init_v.clamp(v0, v1);
    let mut best = f64::INFINITY;
    for _ in 0..8 {
        let Ok(ders) = surf.eval_derivatives(u, v, 1) else {
            break;
        };
        let p = ders[0][0];
        let du = ders[1][0];
        let dv = ders[0][1];
        let r = sub3(p, target);
        let dist = norm3(r);
        if dist < best {
            best = dist;
        }
        if dist <= 1e-12 {
            break;
        }
        let j_uu = dot3(du, du) + 1e-14;
        let j_vv = dot3(dv, dv) + 1e-14;
        let j_uv = dot3(du, dv);
        let g_u = dot3(r, du);
        let g_v = dot3(r, dv);
        let det = j_uu * j_vv - j_uv * j_uv;
        if det.abs() <= 1e-28 {
            break;
        }
        let step_u = (-g_u * j_vv + g_v * j_uv) / det;
        let step_v = (-j_uu * g_v + j_uv * g_u) / det;
        let nu = (u + step_u).clamp(u0, u1);
        let nv = (v + step_v).clamp(v0, v1);
        if (nu - u).abs() <= 1e-14 && (nv - v).abs() <= 1e-14 {
            break;
        }
        u = nu;
        v = nv;
    }
    best
}

fn refine_axis_params_local(
    params: &[f64],
    interval_err: &[f64],
    tol: f64,
    max_samples: usize,
) -> Vec<f64> {
    let budget = max_samples.saturating_sub(params.len());
    if budget == 0 {
        return params.to_vec();
    }
    let axis_max = interval_err.iter().copied().fold(0.0_f64, f64::max);
    let mark_thresh = (0.25 * axis_max).max(tol);
    let mut candidates: Vec<(usize, f64)> = interval_err
        .iter()
        .enumerate()
        .filter(|&(_, &e)| e > mark_thresh)
        .map(|(i, &e)| (i, e))
        .collect();
    if candidates.is_empty() {
        candidates = interval_err
            .iter()
            .enumerate()
            .filter(|&(_, &e)| e > tol)
            .map(|(i, &e)| (i, e))
            .collect();
    }
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    candidates.truncate(budget);
    let mut split_flags = vec![false; interval_err.len()];
    for (idx, _) in candidates {
        split_flags[idx] = true;
    }
    let mut out = Vec::with_capacity(params.len() + budget);
    out.push(params[0]);
    for (i, w) in params.windows(2).enumerate() {
        if split_flags[i] {
            out.push(0.5 * (w[0] + w[1]));
        }
        out.push(w[1]);
    }
    out
}

fn offset_nurbs_surface_separable(
    ns: &NurbsSurface,
    distance: f64,
    fit_tol: f64,
) -> Result<NurbsSurface, FeatureError> {
    const MAX_AXIS_SAMPLES: usize = 49;
    const MAX_PASSES: usize = 6;
    if distance == 0.0 {
        return Ok(ns.clone());
    }
    check_nurbs_offset_foldback_local(ns, distance)?;
    let (u_min, u_max) = ns.domain_u();
    let (v_min, v_max) = ns.domain_v();
    let mut us =
        initial_offset_axis_params_local(ns.knots_u(), u_min, u_max, ns.degree_u(), ns.num_u());
    let mut vs =
        initial_offset_axis_params_local(ns.knots_v(), v_min, v_max, ns.degree_v(), ns.num_v());
    let mut best_surf: Option<NurbsSurface> = None;

    for _ in 0..MAX_PASSES {
        let nu = us.len();
        let nv = vs.len();
        let mut grid = Vec::with_capacity(nu);
        for &u in &us {
            let mut row = Vec::with_capacity(nv);
            for &v in &vs {
                row.push(eval_nurbs_offset_pt(ns, u, v, distance)?);
            }
            grid.push(row);
        }
        let deg_u = 3usize.min(nu - 1);
        let deg_v = 3usize.min(nv - 1);
        let offset_surf =
            NurbsSurface::interpolate(&grid, deg_u, deg_v).map_err(BrepError::from)?;
        let (u_bar, v_bar) = averaged_grid_centripetal_params_local(&grid);

        let mut err_u = vec![0.0_f64; nu - 1];
        for (iu, eu_slot) in err_u.iter_mut().enumerate() {
            let u_mid = 0.5 * (us[iu] + us[iu + 1]);
            let u_off = 0.5 * (u_bar[iu] + u_bar[iu + 1]);
            for (&v_val, &v_off) in vs.iter().zip(v_bar.iter()) {
                let p_exact = eval_nurbs_offset_pt(ns, u_mid, v_val, distance)?;
                let p_approx = offset_surf.eval(u_off, v_off).map_err(BrepError::from)?;
                let mut err = norm3(sub3(p_exact, p_approx));
                if err > fit_tol {
                    err = err.min(local_project_nurbs_err_local(
                        &offset_surf,
                        p_exact,
                        u_off,
                        v_off,
                    ));
                }
                if err > *eu_slot {
                    *eu_slot = err;
                }
            }
        }

        let mut err_v = vec![0.0_f64; nv - 1];
        for (iv, ev_slot) in err_v.iter_mut().enumerate() {
            let v_mid = 0.5 * (vs[iv] + vs[iv + 1]);
            let v_off = 0.5 * (v_bar[iv] + v_bar[iv + 1]);
            for (&u_val, &u_off) in us.iter().zip(u_bar.iter()) {
                let p_exact = eval_nurbs_offset_pt(ns, u_val, v_mid, distance)?;
                let p_approx = offset_surf.eval(u_off, v_off).map_err(BrepError::from)?;
                let mut err = norm3(sub3(p_exact, p_approx));
                if err > fit_tol {
                    err = err.min(local_project_nurbs_err_local(
                        &offset_surf,
                        p_exact,
                        u_off,
                        v_off,
                    ));
                }
                if err > *ev_slot {
                    *ev_slot = err;
                }
            }
        }

        let max_err = err_u
            .iter()
            .chain(err_v.iter())
            .copied()
            .fold(0.0_f64, f64::max);
        if max_err <= fit_tol {
            return Ok(offset_surf);
        }

        best_surf = Some(offset_surf);
        let next_us = refine_axis_params_local(&us, &err_u, fit_tol, MAX_AXIS_SAMPLES);
        let next_vs = refine_axis_params_local(&vs, &err_v, fit_tol, MAX_AXIS_SAMPLES);
        if next_us.len() == us.len() && next_vs.len() == vs.len() {
            break;
        }
        us = next_us;
        vs = next_vs;
    }

    best_surf.ok_or_else(|| {
        FeatureError::Kernel(BrepError::DegenerateTopology(
            "failed to construct adaptive NURBS offset surface".to_string(),
        ))
    })
}

/// Offsets an open surface shell `target` along its face normals by `distance`.
pub fn kernel_offset_open_shell(
    target: &KernelSolid,
    distance: f64,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if !distance.is_finite() {
        return Err(FeatureError::InvalidParameter(format!(
            "open shell offset distance must be finite, got {distance}"
        )));
    }
    let face_ids = target.face_ids();
    if face_ids.is_empty() {
        return Err(FeatureError::NonManifold(
            "offset open shell target has no faces".to_string(),
        ));
    }
    if distance == 0.0 {
        let model = target.model.clone();
        let ks = KernelSolid::new(model, target.solid)?;
        ks.validate_open_shell()?;
        let mut hist = EvolutionHistory::new();
        enrich_step_history(
            Some((target, &[])),
            None,
            &ks,
            origin,
            HistoryRoleKind::Surface,
            &mut hist,
        )?;
        return Ok((ks, hist));
    }

    if face_ids.len() == 1
        && let Some(face) = target.model.faces.get(face_ids[0])
        && let Surface::Nurbs(ref ns) = face.surface
        && is_full_domain_nurbs_face(&target.model, face, ns)
    {
        let signed_dist = if face.sense { distance } else { -distance };
        let off_ns = offset_nurbs_surface_separable(ns, signed_dist, 1e-4)?;
        let (ks, mut hist) = build_open_nurbs_face_solid_with_sense(off_ns, face.sense, origin)?;
        enrich_step_history(
            Some((target, &[])),
            None,
            &ks,
            origin,
            HistoryRoleKind::Surface,
            &mut hist,
        )?;
        return Ok((ks, hist));
    }

    let mut work = BrepModel::new();
    let (_, tmp_shell) = work.create_solid_shell();
    let mut built_faces = Vec::with_capacity(face_ids.len());
    for fid in face_ids {
        let face = target
            .model
            .faces
            .get(fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
        let signed_dist = if face.sense { distance } else { -distance };
        let off_surf = face.surface.offset(signed_dist)?;
        let outer = build_offset_loop_edges(
            &target.model,
            &mut work,
            &face.surface,
            face.outer_loop,
            signed_dist,
        )?;
        let mut inners = Vec::with_capacity(face.inner_loops.len());
        for &in_lid in &face.inner_loops {
            inners.push(build_offset_loop_edges(
                &target.model,
                &mut work,
                &face.surface,
                in_lid,
                signed_dist,
            )?);
        }
        let new_fid = work.add_face_with_loops(tmp_shell, off_surf, face.sense, &outer, &inners)?;
        built_faces.push(new_fid);
    }

    if built_faces.len() > 1 {
        let _ = sew_faces(&mut work, &built_faces, &SewConfig::default())?;
    }
    let surviving: Vec<FaceId> = built_faces
        .into_iter()
        .filter(|fid| work.faces.contains(*fid))
        .collect();
    let (ks, mut hist) = pack_faces_into_open_shell_solid(&work, &surviving, origin)?;
    enrich_step_history(
        Some((target, &[])),
        None,
        &ks,
        origin,
        HistoryRoleKind::Surface,
        &mut hist,
    )?;
    Ok((ks, hist))
}

/// Applies constant- or variable-radius rolling-ball fillets to `edge_laws` of `target`.
pub fn kernel_variable_fillet(
    target: &KernelSolid,
    edge_laws: &[(EdgeId, FilletRadiusLaw)],
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mapped: Vec<(EdgeId, RadiusLaw)> = edge_laws
        .iter()
        .map(|(eid, law)| (*eid, to_cadr_radius_law(law)))
        .collect();
    let mut model = target.model.clone();
    let (solid, hist) = fillet_edges_variable(&mut model, target.solid, &mapped)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
}

/// Sweeps a closed NURBS profile along a 3D NURBS spine into a validated [`KernelSolid`].
pub fn kernel_nurbs_sweep(
    spec: &NurbsSweepFeatureSpec,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let profile = build_closed_nurbs_curve(&spec.profile)?;
    let spine = build_spine_nurbs_curve(&spec.spine_points, spec.closed_spine)?;
    let nurbs_spec = NurbsSweepSpec {
        profile,
        spine,
        spine_samples: spec.spine_samples,
    };
    let mut model = BrepModel::new();
    let (solid, hist) = sweep_nurbs_solid(&mut model, &nurbs_spec)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
}

/// Sweeps a closed 2D [`Profile2d`] along a composite [`PathChain`] spine into `model`,
/// returning the created [`SolidId`] and [`EvolutionHistory`].
pub fn kernel_sweep_profile_along_chain(
    model: &mut BrepModel,
    profile: &Profile2d,
    spine: &PathChain,
    samples_per_segment: usize,
) -> Result<(SolidId, EvolutionHistory), FeatureError> {
    Ok(sweep_profile_along_chain(
        model,
        profile,
        spine,
        samples_per_segment,
    )?)
}

/// Sweeps a closed 2D [`Profile2d`] along a composite [`PathChain`] spine into a validated
/// [`KernelSolid`] and [`EvolutionHistory`].
pub(crate) fn kernel_sweep_profile_chain_solid(
    profile: &Profile2d,
    spine: &PathChain,
    samples_per_segment: usize,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mut model = BrepModel::new();
    let (solid, hist) =
        kernel_sweep_profile_along_chain(&mut model, profile, spine, samples_per_segment)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
}

/// Lofts a closed manifold NURBS solid through ordered closed 3D sections and optional guide rails.
pub fn kernel_nurbs_loft(
    spec: &NurbsLoftFeatureSpec,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if spec.sections.len() < 2 {
        return Err(FeatureError::InvalidParameter(format!(
            "NURBS loft requires at least 2 sections, got {}",
            spec.sections.len()
        )));
    }
    let mut sections = Vec::with_capacity(spec.sections.len());
    for sec in &spec.sections {
        sections.push(build_closed_nurbs_curve(sec)?);
    }
    let mut guides = Vec::with_capacity(spec.guides.len());
    for guide_pts in &spec.guides {
        guides.push(build_spine_nurbs_curve(guide_pts, false)?);
    }
    let nurbs_spec = NurbsLoftSpec {
        sections,
        start_condition: to_cadr_end_condition(spec.start_condition),
        end_condition: to_cadr_end_condition(spec.end_condition),
        guides,
    };
    let mut model = BrepModel::new();
    let (solid, hist) = loft_nurbs_solid(&mut model, &nurbs_spec)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
}

/// Applies a planar face draft angle along `pull_direction` relative to `neutral_origin`
/// on `draft_face_ids` (or all planar side faces perpendicular to `pull_direction` when empty).
pub fn kernel_draft(
    target: &KernelSolid,
    spec: &DraftSpec,
    neutral_origin: [f64; 3],
    pull_direction: [f64; 3],
    draft_face_ids: &[FaceId],
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if !spec.angle_deg.is_finite() || spec.angle_deg.abs() >= 89.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "draft angle_deg must be finite and in (-89, 89), got {}",
            spec.angle_deg
        )));
    }
    check_finite3(neutral_origin, "draft neutral plane origin")?;
    let d_hat = normalize3(pull_direction, "draft pull direction")?;

    if spec.angle_deg.abs() <= 1e-9 {
        return transform_solid(target, &KernelTransform::identity(), origin);
    }

    let all_faces = target.face_ids();
    let draft_set: BTreeSet<FaceId> = if draft_face_ids.is_empty() {
        let mut auto = BTreeSet::new();
        for &fid in &all_faces {
            if let Ok((_, n)) = target.face_plane_info(fid)
                && dot3(n, d_hat).abs() <= 1e-3
            {
                auto.insert(fid);
            }
        }
        auto
    } else {
        let mut sel = BTreeSet::new();
        for &fid in draft_face_ids {
            let _ = target.face_plane_info(fid)?;
            sel.insert(fid);
        }
        sel
    };

    if draft_set.is_empty() {
        return Err(FeatureError::InvalidParameter(
            "draft found no planar side faces to taper".to_string(),
        ));
    }

    let alpha = spec.angle_deg.to_radians();
    let (sin_a, cos_a) = alpha.sin_cos();

    // Compute updated (plane_origin, outward_normal, d = n . origin) for every planar face.
    let mut new_planes: BTreeMap<FaceId, ([f64; 3], [f64; 3], f64)> = BTreeMap::new();
    for &fid in &all_faces {
        let (orig, n_f) = target.face_plane_info(fid)?;
        if draft_set.contains(&fid) {
            let nd = dot3(n_f, d_hat);
            let u_raw = sub3(d_hat, scale3(n_f, nd));
            let u_hat = normalize3(u_raw, "draft face tilt vector")?;
            let n_new = normalize3(
                add3(scale3(n_f, cos_a), scale3(u_hat, sin_a)),
                "drafted face normal",
            )?;
            // Point on the hinge line intersecting original face plane and neutral plane.
            let t_hat = normalize3(cross3(d_hat, n_f), "draft hinge line")?;
            let hinge_pt = solve_3x3_planes(
                n_f,
                dot3(n_f, orig),
                d_hat,
                dot3(d_hat, neutral_origin),
                t_hat,
                dot3(t_hat, orig),
            )
            .ok_or_else(|| {
                FeatureError::InvalidParameter(format!(
                    "draft face {fid:?} is parallel to the neutral plane"
                ))
            })?;
            new_planes.insert(fid, (hinge_pt, n_new, dot3(n_new, hinge_pt)));
        } else {
            new_planes.insert(fid, (orig, n_f, dot3(n_f, orig)));
        }
    }

    let adj = collect_adjacency(target)?;
    let old_verts = target.vertex_ids();
    let old_edges = target.edge_ids();

    let mut new_v_pts: BTreeMap<VertexId, [f64; 3]> = BTreeMap::new();
    for &vid in &old_verts {
        let old_pt = vpt(&target.model, vid)?;
        let Some(inc_f) = adj.vertex_faces.get(&vid) else {
            new_v_pts.insert(vid, old_pt);
            continue;
        };
        if inc_f.iter().all(|fid| !draft_set.contains(fid))
            || dot3(sub3(old_pt, neutral_origin), d_hat).abs() <= 1e-9
        {
            new_v_pts.insert(vid, old_pt);
            continue;
        }
        let inc_list: Vec<FaceId> = inc_f.iter().copied().collect();
        let mut best_triple: Option<(f64, [f64; 3])> = None;
        for i in 0..inc_list.len() {
            for j in (i + 1)..inc_list.len() {
                for k in (j + 1)..inc_list.len() {
                    let (_, n1, d1) = new_planes[&inc_list[i]];
                    let (_, n2, d2) = new_planes[&inc_list[j]];
                    let (_, n3, d3) = new_planes[&inc_list[k]];
                    let det = dot3(n1, cross3(n2, n3)).abs();
                    if det > 1e-8
                        && best_triple.is_none_or(|(best_det, _)| det > best_det)
                        && let Some(pt) = solve_3x3_planes(n1, d1, n2, d2, n3, d3)
                    {
                        best_triple = Some((det, pt));
                    }
                }
            }
        }
        let Some((_, solved_pt)) = best_triple else {
            return Err(FeatureError::NonManifold(format!(
                "draft vertex {vid:?} cannot be resolved from incident planes"
            )));
        };
        for &fid in &inc_list {
            let (_, n_k, d_k) = new_planes[&fid];
            if (dot3(n_k, solved_pt) - d_k).abs() > 1e-4 {
                return Err(FeatureError::NonManifold(format!(
                    "draft angle produces over-constrained non-coincident vertex {vid:?}"
                )));
            }
        }
        new_v_pts.insert(vid, solved_pt);
    }

    // Rebuild BrepModel with updated vertices, line edges, and drafted planar faces.
    let mut dst = BrepModel::new();
    let (new_solid, new_shell) = dst.create_solid_shell();
    let mut v_map: BTreeMap<VertexId, VertexId> = BTreeMap::new();
    let mut e_map: BTreeMap<EdgeId, EdgeId> = BTreeMap::new();
    let mut f_map: BTreeMap<FaceId, FaceId> = BTreeMap::new();

    for &old_vid in &old_verts {
        let new_vid = dst.add_vertex(new_v_pts[&old_vid])?;
        v_map.insert(old_vid, new_vid);
    }

    for &old_eid in &old_edges {
        let old_e = target
            .model
            .edges
            .get(old_eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {old_eid:?}")))?;
        let ns = v_map[&old_e.start];
        let ne = v_map[&old_e.end];
        let ps = vpt(&dst, ns)?;
        let pe = vpt(&dst, ne)?;
        let dir = sub3(pe, ps);
        let len = norm3(dir);
        if !len.is_finite() || len <= 1e-6 {
            return Err(FeatureError::NonManifold(format!(
                "draft collapsed edge {old_eid:?} to length {len}"
            )));
        }
        let new_eid = dst.add_edge(ns, ne, Curve::line(ps, dir)?, (0.0, len));
        e_map.insert(old_eid, new_eid);
    }

    for &old_fid in &all_faces {
        let old_face = target
            .model
            .faces
            .get(old_fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {old_fid:?}")))?;
        let (p_orig, n_new, _) = new_planes[&old_fid];
        let (u_axis, _) = orthonormal_basis_from_normal(n_new)?;
        let surf = Surface::plane_with_u(p_orig, n_new, u_axis)?;

        let outer_ces = target.model.loop_coedges(old_face.outer_loop)?;
        let mut mapped_outer = Vec::with_capacity(outer_ces.len());
        for ce_id in outer_ces {
            let ce =
                target.model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
            mapped_outer.push((e_map[&ce.edge], ce.sense, None));
        }

        let mut mapped_inners = Vec::with_capacity(old_face.inner_loops.len());
        for &in_lid in &old_face.inner_loops {
            let ces = target.model.loop_coedges(in_lid)?;
            let mut inner_vec = Vec::with_capacity(ces.len());
            for ce_id in ces {
                let ce = target.model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                inner_vec.push((e_map[&ce.edge], ce.sense, None));
            }
            mapped_inners.push(inner_vec);
        }

        let new_fid =
            dst.add_face_with_loops(new_shell, surf, true, &mapped_outer, &mapped_inners)?;
        f_map.insert(old_fid, new_fid);
    }

    let out = KernelSolid::new(dst, new_solid)?;
    out.validate()?;
    let hist = build_transform_history(target, &out, &f_map, &e_map, &v_map, origin)?;
    Ok((out, hist))
}

/// Builds a structural rib/web solid from `spec` on `resolved_plane`, unions it into
/// `target_solid`, and returns the combined solid and Boolean evolution history.
pub fn kernel_rib(
    target_solid: &KernelSolid,
    spec: &RibSpec,
    resolved_plane: &crate::spec::SketchPlaneSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory, EvolutionHistory), FeatureError> {
    if !spec.thickness_mm.is_finite() || spec.thickness_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "rib thickness_mm must be finite and positive, got {}",
            spec.thickness_mm
        )));
    }
    if spec.profile_points_uv_mm.len() < 2 {
        return Err(FeatureError::InvalidParameter(format!(
            "rib profile requires at least 2 points, got {}",
            spec.profile_points_uv_mm.len()
        )));
    }
    let sp = resolved_plane.to_sketch_plane()?;
    let plane_origin = sp.origin;
    let u_axis = sp.u_axis;
    let v_axis = sp.v_axis;

    let poly_uv = close_rib_profile_polygon(
        target_solid,
        &spec.profile_points_uv_mm,
        spec.extrude_dir_uv,
        plane_origin,
        u_axis,
        v_axis,
    )?;

    let outer = ProfileLoop2d::polygon(&poly_uv)?;
    let base_prof = Profile2d::new(plane_origin, u_axis, v_axis, outer, Vec::new())?;
    let (extrude_prof, symmetric) = match spec.side {
        RibSide::MidPlane => (base_prof, true),
        RibSide::Positive => (base_prof, false),
        RibSide::Negative => (
            shift_profile_along_normal(&base_prof, -spec.thickness_mm)?,
            false,
        ),
    };

    let (rib_solid, rib_hist) = kernel_extrude(
        &extrude_prof,
        ExtrudeConfig::new(spec.thickness_mm, symmetric, origin),
    )?;
    let (out_solid, bool_hist) = kernel_boolean(target_solid, &rib_solid, BooleanOp::Union)?;
    out_solid.validate()?;
    Ok((out_solid, rib_hist, bool_hist))
}

fn close_rib_profile_polygon(
    target_solid: &KernelSolid,
    pts: &[[f64; 2]],
    extrude_dir_uv: Option<[f64; 2]>,
    plane_origin: [f64; 3],
    u_axis: [f64; 3],
    v_axis: [f64; 3],
) -> Result<Vec<[f64; 2]>, FeatureError> {
    let mut clean = pts.to_vec();
    if clean.len() >= 3
        && let (Some(&first), Some(&last)) = (clean.first(), clean.last())
        && (first[0] - last[0]).hypot(first[1] - last[1]) <= 1e-6
    {
        clean.pop();
        return orient_polygon_ccw(clean);
    }

    // Project target solid bounding box corners onto the rib plane to locate body support.
    let (bb_min, bb_max) = target_solid.bounding_box()?;
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for &x in &[bb_min[0], bb_max[0]] {
        for &y in &[bb_min[1], bb_max[1]] {
            for &z in &[bb_min[2], bb_max[2]] {
                let uv = project_uv([x, y, z], plane_origin, u_axis, v_axis);
                u_min = u_min.min(uv[0]);
                u_max = u_max.max(uv[0]);
                v_min = v_min.min(uv[1]);
                v_max = v_max.max(uv[1]);
            }
        }
    }
    if clean.len() == 2 {
        let p0 = clean[0];
        let p1 = clean[1];
        let du = (p1[0] - p0[0]).abs();
        let dv = (p1[1] - p0[1]).abs();
        if du > 1e-6 && dv > 1e-6 {
            // Diagonal gusset rib: pick the right-angle closing corner closest to target body faces.
            let c1 = [p0[0], p1[1]];
            let c2 = [p1[0], p0[1]];
            let mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
            let corner = if let Some(dir) = extrude_dir_uv {
                let d1 = (c1[0] - mid[0]) * dir[0] + (c1[1] - mid[1]) * dir[1];
                let d2 = (c2[0] - mid[0]) * dir[0] + (c2[1] - mid[1]) * dir[1];
                if d1 >= d2 { c1 } else { c2 }
            } else {
                let to_3d = |uv: [f64; 2]| -> [f64; 3] {
                    [
                        plane_origin[0] + uv[0] * u_axis[0] + uv[1] * v_axis[0],
                        plane_origin[1] + uv[0] * u_axis[1] + uv[1] * v_axis[1],
                        plane_origin[2] + uv[0] * u_axis[2] + uv[1] * v_axis[2],
                    ]
                };
                let d1 = min_dist_to_solid_faces(target_solid, to_3d(c1));
                let d2 = min_dist_to_solid_faces(target_solid, to_3d(c2));
                if d1 <= d2 { c1 } else { c2 }
            };
            return orient_polygon_ccw(vec![p0, p1, corner]);
        }
    }

    // Horizontal, vertical, or multi-segment open polyline: project ends along `extrude_dir_uv`
    // (defaulting to `[0, -1]`) down to the body bounding-box boundary.
    let dir = extrude_dir_uv.unwrap_or([0.0, -1.0]);
    let dlen = dir[0].hypot(dir[1]);
    if !dlen.is_finite() || dlen <= 1e-12 {
        return Err(FeatureError::InvalidParameter(
            "rib extrude_dir_uv must be non-zero".to_string(),
        ));
    }
    let dir_u = [dir[0] / dlen, dir[1] / dlen];
    let first = clean[0];
    let last = clean[clean.len() - 1];
    let ext_dist = ((u_max - u_min).hypot(v_max - v_min)).max(1.0);
    let proj_end = |p: [f64; 2]| -> [f64; 2] {
        let mut t = ext_dist;
        if dir_u[0] < -1e-9 {
            t = t.min(((u_min - p[0]) / dir_u[0]).max(0.0));
        } else if dir_u[0] > 1e-9 {
            t = t.min(((u_max - p[0]) / dir_u[0]).max(0.0));
        }
        if dir_u[1] < -1e-9 {
            t = t.min(((v_min - p[1]) / dir_u[1]).max(0.0));
        } else if dir_u[1] > 1e-9 {
            t = t.min(((v_max - p[1]) / dir_u[1]).max(0.0));
        }
        [p[0] + t * dir_u[0], p[1] + t * dir_u[1]]
    };
    clean.push(proj_end(last));
    clean.push(proj_end(first));
    orient_polygon_ccw(clean)
}

fn min_dist_to_solid_faces(solid: &KernelSolid, pt: [f64; 3]) -> f64 {
    let mut best = f64::INFINITY;
    for fid in solid.face_ids() {
        if let Ok(sig) = solid.face_signature(fid) {
            best = best.min(norm3(sub3(sig.centroid, pt)));
        }
    }
    for vid in solid.vertex_ids() {
        if let Ok(v) = vpt(&solid.model, vid) {
            best = best.min(norm3(sub3(v, pt)));
        }
    }
    best
}

fn orient_polygon_ccw(mut pts: Vec<[f64; 2]>) -> Result<Vec<[f64; 2]>, FeatureError> {
    if pts.len() < 3 {
        return Err(FeatureError::InvalidParameter(
            "closed rib polygon requires at least 3 vertices".to_string(),
        ));
    }
    let mut area2 = 0.0_f64;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        area2 += a[0] * b[1] - a[1] * b[0];
    }
    if area2.abs() <= 1e-9 {
        return Err(FeatureError::InvalidParameter(
            "rib profile polygon has zero area".to_string(),
        ));
    }
    if area2 < 0.0 {
        pts.reverse();
    }
    Ok(pts)
}

/// Sweeps a parametric helical thread solid along a cylindrical axis in the radial-axial frame
/// with optional 3D-printing radial and axial clearance adjustments.
///
/// When `spec.cut` is `true` (internal thread cutter), effective major/minor radii expand by
/// `+radial_mm` and groove width widens by `+axial_mm` (clamped strictly below pitch). When
/// `spec.cut` is `false` (external bolt tooth), radii shrink by `-radial_mm` and tooth width
/// narrows by `-axial_mm` (clamped against collapse).
pub fn kernel_helix_thread(
    spec: &HelixThreadSpec,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    check_finite3(spec.axis_origin_mm, "helix axis_origin_mm")?;
    let a_hat = normalize3(spec.axis_dir, "helix axis_dir")?;
    if !spec.pitch_mm.is_finite() || spec.pitch_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "helix pitch_mm must be finite and positive, got {}",
            spec.pitch_mm
        )));
    }
    if !spec.turns.is_finite() || spec.turns <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "helix turns must be finite and positive, got {}",
            spec.turns
        )));
    }
    if !spec.minor_radius_mm.is_finite() || spec.minor_radius_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "helix minor_radius_mm must be finite and positive, got {}",
            spec.minor_radius_mm
        )));
    }
    if !spec.major_radius_mm.is_finite() || spec.major_radius_mm <= spec.minor_radius_mm {
        return Err(FeatureError::InvalidParameter(format!(
            "helix major_radius_mm ({}) must exceed minor_radius_mm ({})",
            spec.major_radius_mm, spec.minor_radius_mm
        )));
    }

    let (radial_clr, axial_clr) = spec.clearance.clearances_mm();
    if !radial_clr.is_finite() || radial_clr < 0.0 || !axial_clr.is_finite() || axial_clr < 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "helix clearance offsets must be finite and non-negative, got ({radial_clr}, {axial_clr})"
        )));
    }

    let nom_depth = spec.major_radius_mm - spec.minor_radius_mm;
    if nom_depth <= 1e-6 {
        return Err(FeatureError::InvalidParameter(format!(
            "helix thread depth ({nom_depth}) is too small"
        )));
    }

    // True 60-degree ISO/Unified trapezoidal thread profile:
    // crest flat = pitch / 8, 30-degree flank half-angle -> flank run = depth * tan(30 deg).
    let w_crest_nom = 0.125 * spec.pitch_mm;
    let nom_flank_run = nom_depth / 3.0_f64.sqrt();
    let tooth_width_nom = w_crest_nom + 2.0 * nom_flank_run;
    if !tooth_width_nom.is_finite() || tooth_width_nom >= spec.pitch_mm {
        return Err(FeatureError::InvalidParameter(format!(
            "helix 60-degree trapezoidal thread profile self-intersects: tooth_width ({tooth_width_nom:.6} mm) >= pitch ({:.6} mm)",
            spec.pitch_mm
        )));
    }

    let min_rad = 1e-4_f64;
    let (eff_minor, eff_major) = if spec.cut {
        (
            spec.minor_radius_mm + radial_clr,
            spec.major_radius_mm + radial_clr,
        )
    } else {
        let r_min = (spec.minor_radius_mm - radial_clr).max(min_rad);
        let r_maj = (spec.major_radius_mm - radial_clr).max(r_min + min_rad);
        (r_min, r_maj)
    };
    let eff_depth = eff_major - eff_minor;
    let eff_flank_run = eff_depth / 3.0_f64.sqrt();

    let min_crest = (1e-4 * spec.pitch_mm).min(0.25 * w_crest_nom);
    let min_flank = (1e-4 * spec.pitch_mm).min(0.25 * eff_flank_run);
    let (w_crest, w_root) = if spec.cut {
        let pitch_gap = (1e-4 * spec.pitch_mm).min(0.25 * (spec.pitch_mm - tooth_width_nom));
        let max_root = spec.pitch_mm - pitch_gap.max(1e-6 * spec.pitch_mm);
        let root = (tooth_width_nom + axial_clr).min(max_root);
        let crest = (w_crest_nom + axial_clr)
            .min(root - 2.0 * min_flank)
            .max(min_crest);
        (crest, root)
    } else {
        let crest = (w_crest_nom - axial_clr).max(min_crest);
        let min_root = crest + 2.0 * min_flank;
        let root = (tooth_width_nom - axial_clr)
            .max(min_root)
            .min(spec.pitch_mm - 1e-4 * spec.pitch_mm);
        (crest, root)
    };

    let (e1, e2) = orthonormal_basis_from_normal(a_hat)?;
    let n_stations = if spec.spine_samples == 0 {
        ((spec.turns * 48.0).ceil() as usize).max(32)
    } else {
        spec.spine_samples.max(8)
    };
    let hand = if spec.right_handed { 1.0 } else { -1.0 };
    let half_root = 0.5 * w_root;
    let half_crest = 0.5 * w_crest;
    let trap_knots = vec![0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0];

    let eval_trap = |u_frac: f64, reverse_loop: bool| -> [[f64; 3]; 5] {
        let theta = hand * TAU * spec.turns * u_frac;
        let z = spec.pitch_mm * spec.turns * u_frac;
        let (sin_t, cos_t) = theta.sin_cos();
        let e_r = [
            cos_t * e1[0] + sin_t * e2[0],
            cos_t * e1[1] + sin_t * e2[1],
            cos_t * e1[2] + sin_t * e2[2],
        ];
        let pt = |r: f64, dz: f64| -> [f64; 3] {
            [
                spec.axis_origin_mm[0] + r * e_r[0] + (z + dz) * a_hat[0],
                spec.axis_origin_mm[1] + r * e_r[1] + (z + dz) * a_hat[1],
                spec.axis_origin_mm[2] + r * e_r[2] + (z + dz) * a_hat[2],
            ]
        };
        let p0 = pt(eff_minor, -half_root);
        let p1 = pt(eff_major, -half_crest);
        let p2 = pt(eff_major, half_crest);
        let p3 = pt(eff_minor, half_root);
        if reverse_loop {
            [p0, p3, p2, p1, p0]
        } else {
            [p0, p1, p2, p3, p0]
        }
    };

    // Choose loop traversal direction so each side patch's surface normal `(dS/du x dS/dv)` points outward.
    let s0_fwd = eval_trap(0.0, false);
    let s1_fwd = eval_trap(1.0 / (n_stations as f64), false);
    let crest_u = sub3(s0_fwd[2], s0_fwd[1]);
    let crest_v = sub3(s1_fwd[2], s0_fwd[2]);
    let reverse_loop = dot3(cross3(crest_u, crest_v), e1) < 0.0;

    let mut sections = Vec::with_capacity(n_stations + 1);
    for k in 0..=n_stations {
        let u_frac = (k as f64) / (n_stations as f64);
        let corners = eval_trap(u_frac, reverse_loop);
        let ctrl: Vec<[f64; 4]> = corners.iter().map(|&p| [p[0], p[1], p[2], 1.0]).collect();
        sections.push(NurbsCurve::new(1, trap_knots.clone(), ctrl).map_err(BrepError::from)?);
    }

    let surf =
        NurbsSurface::interpolate_g2(&sections, None, None, None, None).map_err(BrepError::from)?;
    let deg_v = surf.degree_v();
    let knots_v = surf.knots_v().to_vec();
    let num_v = surf.num_v();
    let (v0, v1) = surf.domain_v();
    let v_span = v1 - v0;
    let ctrl_all = surf.control_points();

    let mut patches = Vec::with_capacity(4);
    for i in 0..4 {
        let mut patch_ctrl = Vec::with_capacity(2 * num_v);
        patch_ctrl.extend_from_slice(&ctrl_all[i * num_v..(i + 1) * num_v]);
        patch_ctrl.extend_from_slice(&ctrl_all[(i + 1) * num_v..(i + 2) * num_v]);
        let patch = NurbsSurface::new(
            1,
            deg_v,
            vec![0.0, 0.0, 1.0, 1.0],
            knots_v.clone(),
            2,
            num_v,
            patch_ctrl,
        )
        .map_err(BrepError::from)?;
        patches.push(patch);
    }

    let mut model = BrepModel::new();
    let (solid_id, shell_id) = model.create_solid_shell();

    let mut bot_pts = [[0.0_f64; 3]; 4];
    let mut top_pts = [[0.0_f64; 3]; 4];
    let mut bot_verts = Vec::with_capacity(4);
    let mut top_verts = Vec::with_capacity(4);
    let mut e_rails = Vec::with_capacity(4);

    for i in 0..4 {
        let bp = patches[i].eval(0.0, v0).map_err(BrepError::from)?;
        let tp = patches[i].eval(0.0, v1).map_err(BrepError::from)?;
        bot_pts[i] = bp;
        top_pts[i] = tp;
        bot_verts.push(model.add_vertex(bp)?);
        top_verts.push(model.add_vertex(tp)?);
    }

    for i in 0..4 {
        let iso = patches[i].isocurve_u(0.0).map_err(BrepError::from)?;
        e_rails.push(model.add_edge(bot_verts[i], top_verts[i], Curve::Nurbs(iso), (v0, v1)));
    }

    let mut e_bot = Vec::with_capacity(4);
    let mut len_bot = [0.0_f64; 4];
    let mut e_top = Vec::with_capacity(4);
    let mut len_top = [0.0_f64; 4];
    for i in 0..4 {
        let next = (i + 1) % 4;
        let d_bot = sub3(bot_pts[next], bot_pts[i]);
        let l_bot = norm3(d_bot);
        if !l_bot.is_finite() || l_bot <= 1e-9 {
            return Err(FeatureError::NonManifold(format!(
                "helix thread start section edge {i} collapsed (length {l_bot})"
            )));
        }
        len_bot[i] = l_bot;
        e_bot.push(model.add_edge(
            bot_verts[i],
            bot_verts[next],
            Curve::line(bot_pts[i], d_bot)?,
            (0.0, l_bot),
        ));

        let d_top = sub3(top_pts[next], top_pts[i]);
        let l_top = norm3(d_top);
        if !l_top.is_finite() || l_top <= 1e-9 {
            return Err(FeatureError::NonManifold(format!(
                "helix thread end section edge {i} collapsed (length {l_top})"
            )));
        }
        len_top[i] = l_top;
        e_top.push(model.add_edge(
            top_verts[i],
            top_verts[next],
            Curve::line(top_pts[i], d_top)?,
            (0.0, l_top),
        ));
    }

    let v_mid = 0.5 * (v0 + v1);
    let mut c_mid = [0.0_f64; 3];
    for patch in &patches {
        let cp = patch.eval(0.0, v_mid).map_err(BrepError::from)?;
        c_mid = add3(c_mid, scale3(cp, 0.25));
    }

    for (i, patch) in patches.into_iter().enumerate() {
        let next = (i + 1) % 4;
        let p_mid = patch.eval(0.5, v_mid).map_err(BrepError::from)?;
        let n_mid = patch.normal(0.5, v_mid).map_err(BrepError::from)?;
        if dot3(n_mid, sub3(p_mid, c_mid)) <= 0.0 {
            return Err(FeatureError::NonManifold(format!(
                "helix thread face {i} normal points inward"
            )));
        }
        let _ = model.add_face_with_loops(
            shell_id,
            Surface::Nurbs(patch),
            true,
            &[
                (
                    e_bot[i],
                    true,
                    Some(Curve2d::Line {
                        origin: [0.0, v0],
                        dir: [1.0 / len_bot[i], 0.0],
                    }),
                ),
                (
                    e_rails[next],
                    true,
                    Some(Curve2d::Line {
                        origin: [1.0, 0.0],
                        dir: [0.0, 1.0],
                    }),
                ),
                (
                    e_top[i],
                    false,
                    Some(Curve2d::Line {
                        origin: [0.0, v1],
                        dir: [1.0 / len_top[i], 0.0],
                    }),
                ),
                (
                    e_rails[i],
                    false,
                    Some(Curve2d::Line {
                        origin: [0.0, 0.0],
                        dir: [0.0, 1.0],
                    }),
                ),
            ],
            &[],
        )?;
    }

    // Bottom end cap at v = v0 (`e_bot` traversed in reverse: 0 -> 3 -> 2 -> 1 -> 0).
    let c_bot = scale3(
        add3(add3(bot_pts[0], bot_pts[1]), add3(bot_pts[2], bot_pts[3])),
        0.25,
    );
    let mut c_bot_in = [0.0_f64; 3];
    for eid in &e_rails {
        let p_in = model
            .edges
            .get(*eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing rail edge {eid:?}")))?
            .curve
            .try_eval(v0 + 0.05 * v_span)?;
        c_bot_in = add3(c_bot_in, scale3(p_in, 0.25));
    }
    let mut n_bot = normalize3(
        cross3(sub3(bot_pts[3], bot_pts[0]), sub3(bot_pts[2], bot_pts[0])),
        "helix bottom cap normal",
    )?;
    if dot3(n_bot, sub3(c_bot_in, c_bot)) > 0.0 {
        n_bot = neg3(n_bot);
    }
    let u_bot = normalize3(sub3(bot_pts[3], bot_pts[0]), "helix bottom cap u_axis")?;
    let plane_bot = Surface::plane_with_u(c_bot, n_bot, u_bot)?;
    let _ = model.add_face_with_loops(
        shell_id,
        plane_bot,
        true,
        &[
            (e_bot[3], false, None),
            (e_bot[2], false, None),
            (e_bot[1], false, None),
            (e_bot[0], false, None),
        ],
        &[],
    )?;

    // Top end cap at v = v1 (`e_top` traversed forward: 0 -> 1 -> 2 -> 3 -> 0).
    let c_top = scale3(
        add3(add3(top_pts[0], top_pts[1]), add3(top_pts[2], top_pts[3])),
        0.25,
    );
    let mut c_top_in = [0.0_f64; 3];
    for eid in &e_rails {
        let p_in = model
            .edges
            .get(*eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing rail edge {eid:?}")))?
            .curve
            .try_eval(v1 - 0.05 * v_span)?;
        c_top_in = add3(c_top_in, scale3(p_in, 0.25));
    }
    let mut n_top = normalize3(
        cross3(sub3(top_pts[1], top_pts[0]), sub3(top_pts[2], top_pts[0])),
        "helix top cap normal",
    )?;
    if dot3(n_top, sub3(c_top_in, c_top)) > 0.0 {
        n_top = neg3(n_top);
    }
    let u_top = normalize3(sub3(top_pts[1], top_pts[0]), "helix top cap u_axis")?;
    let plane_top = Surface::plane_with_u(c_top, n_top, u_top)?;
    let _ = model.add_face_with_loops(
        shell_id,
        plane_top,
        true,
        &[
            (e_top[0], true, None),
            (e_top[1], true, None),
            (e_top[2], true, None),
            (e_top[3], true, None),
        ],
        &[],
    )?;

    let ks = KernelSolid::new(model, solid_id)?;
    ks.validate()?;
    let hist = build_generated_history(&ks)?;
    Ok((ks, hist))
}

fn build_generated_history(solid: &KernelSolid) -> Result<EvolutionHistory, FeatureError> {
    let mut hist = EvolutionHistory::new();
    for fid in solid.face_ids() {
        let sig = FaceSignature::from_model(&solid.model, fid)?;
        hist.push_face(FaceEvolution {
            source: TopoTag::from_face(0, fid),
            kind: EvolutionKind::Generated,
            results: vec![fid],
            signature: Some(sig.clone()),
        });
        hist.record_face_signature(fid, sig);
    }
    for eid in solid.edge_ids() {
        let sig = EdgeSignature::from_model(&solid.model, 0, eid)?;
        hist.push_edge(EdgeEvolution {
            source: TopoTag::from_edge(0, eid),
            kind: EvolutionKind::Generated,
            results: vec![eid],
            signature: Some(sig.clone()),
        });
        hist.record_edge_signature(eid, sig);
    }
    for vid in solid.vertex_ids() {
        let sig = VertexSignature::from_model(&solid.model, 0, vid)?;
        hist.push_vertex(VertexEvolution {
            source: TopoTag::from_vertex(0, vid),
            kind: EvolutionKind::Generated,
            results: vec![vid],
            signature: Some(sig.clone()),
        });
        hist.record_vertex_signature(vid, sig);
    }
    Ok(hist)
}

/// Converts a [`SurfaceExtendSideSpec`] into the kernel [`SurfaceExtendSide`].
const fn to_cadr_extend_side(side: SurfaceExtendSideSpec) -> SurfaceExtendSide {
    match side {
        SurfaceExtendSideSpec::UMin => SurfaceExtendSide::UMin,
        SurfaceExtendSideSpec::UMax => SurfaceExtendSide::UMax,
        SurfaceExtendSideSpec::VMin => SurfaceExtendSide::VMin,
        SurfaceExtendSideSpec::VMax => SurfaceExtendSide::VMax,
    }
}

fn build_open_nurbs_face_solid(
    surf: NurbsSurface,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    build_open_nurbs_face_solid_with_sense(surf, true, origin)
}

fn build_open_nurbs_face_solid_with_sense(
    surf: NurbsSurface,
    sense: bool,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mut model = BrepModel::new();
    let (solid_id, shell_id) = model.create_solid_shell();
    let (u0, u1) = surf.domain_u();
    let (v0, v1) = surf.domain_v();
    let du = u1 - u0;
    let dv = v1 - v0;

    let v00 = model.add_vertex(surf.eval(u0, v0).map_err(BrepError::from)?)?;
    let v10 = model.add_vertex(surf.eval(u1, v0).map_err(BrepError::from)?)?;
    let v11 = model.add_vertex(surf.eval(u1, v1).map_err(BrepError::from)?)?;
    let v01 = model.add_vertex(surf.eval(u0, v1).map_err(BrepError::from)?)?;

    let e0 = model.add_edge(
        v00,
        v10,
        Curve::Nurbs(surf.isocurve_v(v0).map_err(BrepError::from)?),
        (u0, u1),
    );
    let e1 = model.add_edge(
        v10,
        v11,
        Curve::Nurbs(surf.isocurve_u(u1).map_err(BrepError::from)?),
        (v0, v1),
    );
    let e2 = model.add_edge(
        v01,
        v11,
        Curve::Nurbs(surf.isocurve_v(v1).map_err(BrepError::from)?),
        (u0, u1),
    );
    let e3 = model.add_edge(
        v00,
        v01,
        Curve::Nurbs(surf.isocurve_u(u0).map_err(BrepError::from)?),
        (v0, v1),
    );

    let _ = model.add_face_with_loops(
        shell_id,
        Surface::Nurbs(surf),
        sense,
        &[
            (
                e0,
                true,
                Some(Curve2d::Line {
                    origin: [u0, v0],
                    dir: [du, 0.0],
                }),
            ),
            (
                e1,
                true,
                Some(Curve2d::Line {
                    origin: [u1, v0],
                    dir: [0.0, dv],
                }),
            ),
            (
                e2,
                false,
                Some(Curve2d::Line {
                    origin: [u0, v1],
                    dir: [du, 0.0],
                }),
            ),
            (
                e3,
                false,
                Some(Curve2d::Line {
                    origin: [u0, v0],
                    dir: [0.0, dv],
                }),
            ),
        ],
        &[],
    )?;

    let ks = KernelSolid::new(model, solid_id)?;
    ks.validate_open_shell()?;
    let mut hist = EvolutionHistory::new();
    enrich_step_history(None, None, &ks, origin, HistoryRoleKind::Surface, &mut hist)?;
    Ok((ks, hist))
}

fn partition_connected_face_components(src: &BrepModel, face_ids: &[FaceId]) -> Vec<Vec<FaceId>> {
    let face_set: BTreeSet<FaceId> = face_ids.iter().copied().collect();
    let mut edge_to_faces: BTreeMap<EdgeId, Vec<FaceId>> = BTreeMap::new();
    for &fid in face_ids {
        let Some(face) = src.faces.get(fid) else {
            continue;
        };
        for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied()) {
            let Ok(ces) = src.loop_coedges(lid) else {
                continue;
            };
            for ce_id in ces {
                if let Some(ce) = src.coedges.get(ce_id) {
                    edge_to_faces.entry(ce.edge).or_default().push(fid);
                }
            }
        }
    }
    let mut adj: BTreeMap<FaceId, BTreeSet<FaceId>> = BTreeMap::new();
    for faces in edge_to_faces.values() {
        for &fa in faces {
            for &fb in faces {
                if fa != fb {
                    adj.entry(fa).or_default().insert(fb);
                }
            }
        }
    }
    let mut visited: BTreeSet<FaceId> = BTreeSet::new();
    let mut components = Vec::new();
    for &seed in face_ids {
        if !face_set.contains(&seed) || !visited.insert(seed) {
            continue;
        }
        let mut comp = Vec::new();
        let mut queue = VecDeque::new();
        queue.push_back(seed);
        while let Some(cur) = queue.pop_front() {
            comp.push(cur);
            if let Some(nbs) = adj.get(&cur) {
                for &nb in nbs {
                    if visited.insert(nb) {
                        queue.push_back(nb);
                    }
                }
            }
        }
        components.push(comp);
    }
    components
}

fn pack_faces_into_open_shell_solid(
    src: &BrepModel,
    face_ids: &[FaceId],
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if face_ids.is_empty() {
        return Err(FeatureError::NonManifold(
            "surface operation produced zero faces".to_string(),
        ));
    }
    let components = partition_connected_face_components(src, face_ids);
    if components.is_empty() {
        return Err(FeatureError::NonManifold(
            "surface operation produced zero valid faces".to_string(),
        ));
    }
    let mut dst = BrepModel::new();
    let (solid_id, outer_shell) = dst.create_solid_shell();
    let mut v_map: BTreeMap<VertexId, VertexId> = BTreeMap::new();
    let mut e_map: BTreeMap<EdgeId, EdgeId> = BTreeMap::new();

    for (comp_idx, comp_faces) in components.into_iter().enumerate() {
        let shell_id = if comp_idx == 0 {
            outer_shell
        } else {
            dst.add_void_shell(solid_id)?
        };
        for old_fid in comp_faces {
            let old_face = src
                .faces
                .get(old_fid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {old_fid:?}")))?;
            let outer_ces = src.loop_coedges(old_face.outer_loop)?;
            let mut mapped_outer = Vec::with_capacity(outer_ces.len());
            for ce_id in outer_ces {
                let ce = src.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                let new_eid = intern_patch_edge(src, &mut dst, &mut v_map, &mut e_map, ce.edge)?;
                mapped_outer.push((new_eid, ce.sense, ce.pcurve.clone()));
            }
            let mut mapped_inners = Vec::with_capacity(old_face.inner_loops.len());
            for &in_lid in &old_face.inner_loops {
                let ces = src.loop_coedges(in_lid)?;
                let mut inner_vec = Vec::with_capacity(ces.len());
                for ce_id in ces {
                    let ce = src.coedges.get(ce_id).ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                    })?;
                    let new_eid =
                        intern_patch_edge(src, &mut dst, &mut v_map, &mut e_map, ce.edge)?;
                    inner_vec.push((new_eid, ce.sense, ce.pcurve.clone()));
                }
                mapped_inners.push(inner_vec);
            }
            let new_fid = dst.add_face_with_loops(
                shell_id,
                old_face.surface.clone(),
                old_face.sense,
                &mapped_outer,
                &mapped_inners,
            )?;
            if let Some(nf) = dst.faces.get_mut(new_fid) {
                nf.exact_plane = old_face.exact_plane.clone();
            }
        }
    }

    let ks = KernelSolid::new(dst, solid_id)?;
    ks.validate_open_shell()?;
    let mut hist = EvolutionHistory::new();
    enrich_step_history(None, None, &ks, origin, HistoryRoleKind::Surface, &mut hist)?;
    Ok((ks, hist))
}

fn copy_body_faces_into_model(
    src: &KernelSolid,
    dst: &mut BrepModel,
    dst_shell: ShellId,
) -> Result<Vec<FaceId>, FeatureError> {
    let mut v_map: BTreeMap<VertexId, VertexId> = BTreeMap::new();
    let mut e_map: BTreeMap<EdgeId, EdgeId> = BTreeMap::new();
    let mut out = Vec::new();

    for old_fid in src.face_ids() {
        let old_face = src
            .model
            .faces
            .get(old_fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {old_fid:?}")))?;
        let outer_ces = src.model.loop_coedges(old_face.outer_loop)?;
        let mut mapped_outer = Vec::with_capacity(outer_ces.len());
        for ce_id in outer_ces {
            let ce =
                src.model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
            let new_eid = intern_patch_edge(&src.model, dst, &mut v_map, &mut e_map, ce.edge)?;
            mapped_outer.push((new_eid, ce.sense, ce.pcurve.clone()));
        }
        let mut mapped_inners = Vec::with_capacity(old_face.inner_loops.len());
        for &in_lid in &old_face.inner_loops {
            let ces = src.model.loop_coedges(in_lid)?;
            let mut inner_vec = Vec::with_capacity(ces.len());
            for ce_id in ces {
                let ce = src.model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                let new_eid = intern_patch_edge(&src.model, dst, &mut v_map, &mut e_map, ce.edge)?;
                inner_vec.push((new_eid, ce.sense, ce.pcurve.clone()));
            }
            mapped_inners.push(inner_vec);
        }
        let new_fid = dst.add_face_with_loops(
            dst_shell,
            old_face.surface.clone(),
            old_face.sense,
            &mapped_outer,
            &mapped_inners,
        )?;
        if let Some(nf) = dst.faces.get_mut(new_fid) {
            nf.exact_plane = old_face.exact_plane.clone();
        }
        out.push(new_fid);
    }

    Ok(out)
}

fn dehomogenize_ctrl(c: [f64; 4]) -> [f64; 3] {
    let w = if c[3].abs() > 1e-14 { c[3] } else { 1.0 };
    [c[0] / w, c[1] / w, c[2] / w]
}

fn averaged_section_v_params(compat: &[NurbsCurve]) -> Vec<f64> {
    let num_sec = compat.len();
    if num_sec <= 1 {
        return vec![0.0; num_sec];
    }
    let uniform = || -> Vec<f64> {
        (0..num_sec)
            .map(|j| (j as f64) / ((num_sec - 1) as f64))
            .collect()
    };
    let num_u = compat[0].num_control_points();
    let mut v_sum = vec![0.0_f64; num_sec];
    let mut valid_cols = 0usize;
    for i in 0..num_u {
        let mut chord = vec![0.0_f64; num_sec];
        for j in 1..num_sec {
            let p_prev = dehomogenize_ctrl(compat[j - 1].control_points()[i]);
            let p_cur = dehomogenize_ctrl(compat[j].control_points()[i]);
            let d = norm3(sub3(p_cur, p_prev)).sqrt();
            chord[j] = chord[j - 1] + d;
        }
        let total = chord[num_sec - 1];
        if total.is_finite() && total > 1e-14 {
            let ok = chord[1..(num_sec - 1)].iter().all(|&c| {
                let u = c / total;
                u.is_finite() && u > 0.0 && u < 1.0
            });
            if ok {
                for (sum, &c) in v_sum[1..(num_sec - 1)]
                    .iter_mut()
                    .zip(&chord[1..(num_sec - 1)])
                {
                    *sum += c / total;
                }
                v_sum[num_sec - 1] += 1.0;
                valid_cols += 1;
            }
        }
    }
    if valid_cols == 0 {
        return uniform();
    }
    let mut v_bar = vec![0.0_f64; num_sec];
    v_bar[num_sec - 1] = 1.0;
    for (slot, &sum) in v_bar[1..(num_sec - 1)]
        .iter_mut()
        .zip(&v_sum[1..(num_sec - 1)])
    {
        *slot = sum / (valid_cols as f64);
    }
    for pair in v_bar.windows(2) {
        if pair[1] <= pair[0] + 1e-12 {
            return uniform();
        }
    }
    v_bar
}

fn build_g0_piecewise_linear_surface(
    compat: &[NurbsCurve],
    v_bar: &[f64],
) -> Result<NurbsSurface, FeatureError> {
    let deg_u = compat[0].degree();
    let knots_u = compat[0].knots().to_vec();
    let num_u = compat[0].num_control_points();
    let num_v = compat.len();
    let mut knots_v = Vec::with_capacity(num_v + 2);
    knots_v.push(0.0);
    knots_v.push(0.0);
    if num_v > 2 {
        knots_v.extend_from_slice(&v_bar[1..(num_v - 1)]);
    }
    knots_v.push(1.0);
    knots_v.push(1.0);
    let mut ctrl_pts = Vec::with_capacity(num_u * num_v);
    for i in 0..num_u {
        for sec in compat {
            ctrl_pts.push(sec.control_points()[i]);
        }
    }
    Ok(
        NurbsSurface::new(deg_u, 1, knots_u, knots_v, num_u, num_v, ctrl_pts)
            .map_err(BrepError::from)?,
    )
}

type BoundaryDerivs4 = (Vec<[f64; 3]>, Vec<[f64; 3]>, Vec<[f64; 3]>, Vec<[f64; 3]>);

fn estimate_section_boundary_derivs(compat: &[NurbsCurve], v_bar: &[f64]) -> BoundaryDerivs4 {
    let num_u = compat[0].num_control_points();
    let num_sec = compat.len();
    let mut s_d1 = Vec::with_capacity(num_u);
    let mut e_d1 = Vec::with_capacity(num_u);
    let mut s_d2 = Vec::with_capacity(num_u);
    let mut e_d2 = Vec::with_capacity(num_u);

    for i in 0..num_u {
        let p = |j: usize| dehomogenize_ctrl(compat[j].control_points()[i]);
        if num_sec <= 2 {
            let dv = (v_bar[1] - v_bar[0]).max(1e-9);
            let d1 = scale3(sub3(p(1), p(0)), 1.0 / dv);
            s_d1.push(d1);
            e_d1.push(d1);
            s_d2.push([0.0; 3]);
            e_d2.push([0.0; 3]);
        } else {
            let h0 = (v_bar[1] - v_bar[0]).max(1e-9);
            let h1 = (v_bar[2] - v_bar[1]).max(1e-9);
            let sec0 = scale3(sub3(p(1), p(0)), 1.0 / h0);
            let sec1 = scale3(sub3(p(2), p(1)), 1.0 / h1);
            let c_start = scale3(sub3(sec1, sec0), 1.0 / (h0 + h1));
            s_d2.push(scale3(c_start, 2.0));
            s_d1.push(sub3(sec0, scale3(c_start, h0)));

            let k = num_sec - 1;
            let ha = (v_bar[k - 1] - v_bar[k - 2]).max(1e-9);
            let hb = (v_bar[k] - v_bar[k - 1]).max(1e-9);
            let seca = scale3(sub3(p(k - 1), p(k - 2)), 1.0 / ha);
            let secb = scale3(sub3(p(k), p(k - 1)), 1.0 / hb);
            let c_end = scale3(sub3(secb, seca), 1.0 / (ha + hb));
            e_d2.push(scale3(c_end, 2.0));
            e_d1.push(add3(secb, scale3(c_end, hb)));
        }
    }
    (s_d1, e_d1, s_d2, e_d2)
}

fn estimate_section_secant_d1(
    compat: &[NurbsCurve],
    v_bar: &[f64],
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let num_u = compat[0].num_control_points();
    let num_sec = compat.len();
    let mut s_d1 = Vec::with_capacity(num_u);
    let mut e_d1 = Vec::with_capacity(num_u);
    let dv0 = (v_bar[1] - v_bar[0]).max(1e-9);
    let k = num_sec - 1;
    let dv1 = (v_bar[k] - v_bar[k - 1]).max(1e-9);
    for i in 0..num_u {
        let p = |j: usize| dehomogenize_ctrl(compat[j].control_points()[i]);
        s_d1.push(scale3(sub3(p(1), p(0)), 1.0 / dv0));
        e_d1.push(scale3(sub3(p(k), p(k - 1)), 1.0 / dv1));
    }
    (s_d1, e_d1)
}

fn sample_surface_sections_v(
    surf: &NurbsSurface,
    n_sections: usize,
) -> Result<Vec<NurbsCurve>, FeatureError> {
    let count = n_sections.max(2);
    let (v0, v1) = surf.domain_v();
    let mut sections = Vec::with_capacity(count);
    for k in 0..count {
        let v = v0 + (v1 - v0) * ((k as f64) / ((count - 1) as f64));
        sections.push(surf.isocurve_v(v).map_err(BrepError::from)?);
    }
    Ok(sections)
}

fn apply_loft_continuity(
    compat: &[NurbsCurve],
    start_condition: NurbsLoftEndCondition,
    end_condition: NurbsLoftEndCondition,
    continuity: BoundaryContinuitySpec,
) -> Result<NurbsSurface, FeatureError> {
    let v_bar = averaged_section_v_params(compat);
    let n_u = compat[0].num_control_points();
    match continuity {
        BoundaryContinuitySpec::G0 => build_g0_piecewise_linear_surface(compat, &v_bar),
        _ if compat.len() == 2
            && start_condition == NurbsLoftEndCondition::Free
            && end_condition == NurbsLoftEndCondition::Free =>
        {
            Ok(NurbsSurface::interpolate_g2(compat, None, None, None, None)
                .map_err(BrepError::from)?)
        }
        BoundaryContinuitySpec::G1 => {
            let (est_sd1, est_ed1) = estimate_section_secant_d1(compat, &v_bar);
            let s_d1 = match to_cadr_end_condition(start_condition) {
                EndCondition::Free => est_sd1,
                EndCondition::Tangent(d1) | EndCondition::Curvature { d1, .. } => vec![d1; n_u],
            };
            let e_d1 = match to_cadr_end_condition(end_condition) {
                EndCondition::Free => est_ed1,
                EndCondition::Tangent(d1) | EndCondition::Curvature { d1, .. } => vec![d1; n_u],
            };
            Ok(
                NurbsSurface::interpolate_g2(compat, Some(&s_d1), Some(&e_d1), None, None)
                    .map_err(BrepError::from)?,
            )
        }
        BoundaryContinuitySpec::G2 => {
            let (est_sd1, est_ed1, est_sd2, est_ed2) =
                estimate_section_boundary_derivs(compat, &v_bar);
            let (s_d1, s_d2) = match to_cadr_end_condition(start_condition) {
                EndCondition::Free => (est_sd1, est_sd2),
                EndCondition::Tangent(d1) => (vec![d1; n_u], est_sd2),
                EndCondition::Curvature { d1, d2 } => (vec![d1; n_u], vec![d2; n_u]),
            };
            let (e_d1, e_d2) = match to_cadr_end_condition(end_condition) {
                EndCondition::Free => (est_ed1, est_ed2),
                EndCondition::Tangent(d1) => (vec![d1; n_u], est_ed2),
                EndCondition::Curvature { d1, d2 } => (vec![d1; n_u], vec![d2; n_u]),
            };
            Ok(NurbsSurface::interpolate_g2(
                compat,
                Some(&s_d1),
                Some(&e_d1),
                Some(&s_d2),
                Some(&e_d2),
            )
            .map_err(BrepError::from)?)
        }
    }
}

/// Lofts an open NURBS surface shell through ordered 3D section curves and optional guide rails.
pub fn kernel_loft_surface(
    spec: &LoftSurfaceSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if spec.sections.len() < 2 {
        return Err(FeatureError::InvalidParameter(format!(
            "loft_surface requires at least 2 sections, got {}",
            spec.sections.len()
        )));
    }
    let mut sections = Vec::with_capacity(spec.sections.len());
    for sec in &spec.sections {
        sections.push(build_spine_nurbs_curve(sec, false)?);
    }
    let surf = if spec.guides.is_empty() {
        let compat = NurbsCurve::make_compatible(&sections).map_err(BrepError::from)?;
        apply_loft_continuity(
            &compat,
            spec.start_condition,
            spec.end_condition,
            spec.continuity,
        )?
    } else {
        let mut guides = Vec::with_capacity(spec.guides.len());
        for guide_pts in &spec.guides {
            guides.push(build_spine_nurbs_curve(guide_pts, false)?);
        }
        let gordon = NurbsSurface::gordon_surface(&sections, &guides).map_err(BrepError::from)?;
        match spec.continuity {
            BoundaryContinuitySpec::G0 => {
                let sampled = sample_surface_sections_v(&gordon, gordon.num_v().clamp(2, 9))?;
                let compat = NurbsCurve::make_compatible(&sampled).map_err(BrepError::from)?;
                apply_loft_continuity(
                    &compat,
                    NurbsLoftEndCondition::Free,
                    NurbsLoftEndCondition::Free,
                    BoundaryContinuitySpec::G0,
                )?
            }
            BoundaryContinuitySpec::G1 => gordon,
            BoundaryContinuitySpec::G2 => {
                if gordon.degree_v() >= 5 {
                    gordon
                } else {
                    let sampled = sample_surface_sections_v(&gordon, gordon.num_v().clamp(4, 17))?;
                    let compat = NurbsCurve::make_compatible(&sampled).map_err(BrepError::from)?;
                    apply_loft_continuity(
                        &compat,
                        NurbsLoftEndCondition::Free,
                        NurbsLoftEndCondition::Free,
                        BoundaryContinuitySpec::G2,
                    )?
                }
            }
        }
    };
    build_open_nurbs_face_solid(surf, origin)
}

/// Sweeps an open 1-rail or 2-rail NURBS surface shell from `spec`.
pub fn kernel_sweep_surface(
    spec: &SweepSurfaceSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let profile = build_spine_nurbs_curve(&spec.profile_points, false)?;
    let rail1 = build_spine_nurbs_curve(&spec.rail_points, false)?;
    let base_surf = if let Some(ref rail2_pts) = spec.rail2_points {
        let rail2 = build_spine_nurbs_curve(rail2_pts, false)?;
        sweep_nurbs_two_rail_surface(&profile, &rail1, &rail2, spec.tolerance_mm)?
    } else {
        sweep_nurbs_surface(&[(0.0, profile)], &rail1, spec.spine_samples)?
    };
    let surf = match spec.continuity {
        BoundaryContinuitySpec::G0 => {
            let sampled = sample_surface_sections_v(&base_surf, base_surf.num_v().clamp(2, 9))?;
            let compat = NurbsCurve::make_compatible(&sampled).map_err(BrepError::from)?;
            apply_loft_continuity(
                &compat,
                NurbsLoftEndCondition::Free,
                NurbsLoftEndCondition::Free,
                BoundaryContinuitySpec::G0,
            )?
        }
        BoundaryContinuitySpec::G1 => {
            if base_surf.degree_v() >= 3 {
                base_surf
            } else {
                let sampled =
                    sample_surface_sections_v(&base_surf, base_surf.num_v().clamp(4, 17))?;
                let compat = NurbsCurve::make_compatible(&sampled).map_err(BrepError::from)?;
                apply_loft_continuity(
                    &compat,
                    NurbsLoftEndCondition::Free,
                    NurbsLoftEndCondition::Free,
                    BoundaryContinuitySpec::G1,
                )?
            }
        }
        BoundaryContinuitySpec::G2 => {
            let sampled = sample_surface_sections_v(&base_surf, base_surf.num_v().clamp(4, 17))?;
            let compat = NurbsCurve::make_compatible(&sampled).map_err(BrepError::from)?;
            apply_loft_continuity(
                &compat,
                NurbsLoftEndCondition::Free,
                NurbsLoftEndCondition::Free,
                BoundaryContinuitySpec::G2,
            )?
        }
    };
    build_open_nurbs_face_solid(surf, origin)
}

fn to_cadr_boundary_continuity(c: BoundaryContinuitySpec) -> BoundaryContinuity {
    match c {
        BoundaryContinuitySpec::G0 => BoundaryContinuity::G0,
        BoundaryContinuitySpec::G1 => BoundaryContinuity::G1,
        BoundaryContinuitySpec::G2 => BoundaryContinuity::G2,
    }
}

fn point_dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn point_to_segment_dist3(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let ab_len2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let t = if ab_len2 <= 1e-24 {
        0.0
    } else {
        ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / ab_len2).clamp(0.0, 1.0)
    };
    let q = [a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]];
    point_dist3(p, q)
}

fn curve_point_to_edge_dist(
    edge: &Edge,
    p: [f64; 3],
    alpha: f64,
    forward: bool,
) -> Result<f64, FeatureError> {
    let (t0, t1) = edge.t_range;
    let t_direct = if forward {
        t0 + alpha * (t1 - t0)
    } else {
        t1 - alpha * (t1 - t0)
    };
    let direct_err = point_dist3(p, edge.curve.try_eval(t_direct)?);
    if direct_err <= 1e-6 {
        return Ok(direct_err);
    }

    const SAMPLES: usize = 16;
    let mut best = direct_err;
    let mut prev = edge.curve.try_eval(t0)?;
    for k in 1..=SAMPLES {
        let t = t0 + (t1 - t0) * (k as f64 / SAMPLES as f64);
        let cur = edge.curve.try_eval(t)?;
        let d = point_to_segment_dist3(p, prev, cur);
        if d < best {
            best = d;
        }
        prev = cur;
    }
    Ok(best)
}

fn collect_boundary_continuity_constraints(
    target: &KernelSolid,
    curves: &[NurbsCurve],
    continuity: BoundaryContinuity,
    tolerance_mm: f64,
) -> Result<Vec<BoundaryContinuityConstraint>, FeatureError> {
    if continuity == BoundaryContinuity::G0 || curves.is_empty() {
        return Ok(Vec::new());
    }

    let mut edge_faces: BTreeMap<EdgeId, BTreeSet<FaceId>> = BTreeMap::new();
    for fid in target.face_ids() {
        let Some(face) = target.model.faces.get(fid) else {
            continue;
        };
        for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied()) {
            let Ok(ces) = target.model.loop_coedges(lid) else {
                continue;
            };
            for ce_id in ces {
                if let Some(ce) = target.model.coedges.get(ce_id) {
                    edge_faces.entry(ce.edge).or_default().insert(fid);
                }
            }
        }
    }

    if edge_faces.is_empty() {
        return Ok(Vec::new());
    }

    let tol = tolerance_mm.max(1e-6);
    let mut constraints = Vec::new();

    for (boundary_index, curve) in curves.iter().enumerate() {
        let (u0, u1) = curve.domain();
        let c0 = curve.eval(u0).map_err(BrepError::from)?;
        let c1 = curve.eval(u1).map_err(BrepError::from)?;
        let c_q1 = curve.eval(u0 + 0.25 * (u1 - u0)).map_err(BrepError::from)?;
        let c_mid = curve.eval(u0 + 0.50 * (u1 - u0)).map_err(BrepError::from)?;
        let c_q3 = curve.eval(u0 + 0.75 * (u1 - u0)).map_err(BrepError::from)?;

        // Tuple: (is_interior_edge, max_error, neighbor_face) so free edges win over interior edges.
        let mut best: Option<(bool, f64, FaceId)> = None;

        for (&eid, faces) in &edge_faces {
            let Some(&neighbor_face) = faces.iter().next() else {
                continue;
            };
            let Some(edge) = target.model.edges.get(eid) else {
                continue;
            };
            let (Some(v_start), Some(v_end)) = (
                target.model.vertices.get(edge.start),
                target.model.vertices.get(edge.end),
            ) else {
                continue;
            };

            let d00 = point_dist3(c0, v_start.point);
            let d11 = point_dist3(c1, v_end.point);
            let d01 = point_dist3(c0, v_end.point);
            let d10 = point_dist3(c1, v_start.point);

            let (forward, end_err) = if d00 <= tol && d11 <= tol {
                (true, d00.max(d11))
            } else if d01 <= tol && d10 <= tol {
                (false, d01.max(d10))
            } else {
                continue;
            };

            let mid_err = curve_point_to_edge_dist(edge, c_mid, 0.50, forward)?;
            if mid_err > tol {
                continue;
            }
            let q1_err = curve_point_to_edge_dist(edge, c_q1, 0.25, forward)?;
            if q1_err > tol {
                continue;
            }
            let q3_err = curve_point_to_edge_dist(edge, c_q3, 0.75, forward)?;
            if q3_err > tol {
                continue;
            }

            let max_err = end_err.max(mid_err).max(q1_err).max(q3_err);
            let is_interior = faces.len() > 1;
            let replace = match best {
                None => true,
                Some((best_interior, best_err, _)) => {
                    (!is_interior && best_interior)
                        || (is_interior == best_interior && max_err < best_err)
                }
            };
            if replace {
                best = Some((is_interior, max_err, neighbor_face));
            }
        }

        if let Some((_, _, neighbor_face)) = best {
            constraints.push(BoundaryContinuityConstraint {
                boundary_index,
                continuity,
                neighbor_face,
            });
        }
    }

    Ok(constraints)
}

/// Constructs an open G2 boundary-fill surface shell from `spec`.
///
/// When `target` is `Some`, existing faces sharing edges with `spec.boundary_curves`
/// automatically supply [`BoundaryContinuityConstraint`] entries into
/// [`BoundaryFillSpec::adjacent_tangents`].
pub fn kernel_boundary_surface(
    target: Option<&KernelSolid>,
    spec: &BoundarySurfaceSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if spec.boundary_curves.len() < 2 {
        return Err(FeatureError::InvalidParameter(format!(
            "boundary_surface requires at least 2 boundary curves, got {}",
            spec.boundary_curves.len()
        )));
    }
    let mut curves = Vec::with_capacity(spec.boundary_curves.len());
    for pts in &spec.boundary_curves {
        curves.push(build_spine_nurbs_curve(pts, false)?);
    }
    let continuity = to_cadr_boundary_continuity(spec.continuity);
    let (mut model, adjacent_tangents) = match target {
        Some(existing) => {
            let constraints = collect_boundary_continuity_constraints(
                existing,
                &curves,
                continuity,
                spec.tolerance_mm,
            )?;
            (existing.model.clone(), constraints)
        }
        None => (BrepModel::new(), Vec::new()),
    };
    let fill_spec = BoundaryFillSpec {
        curves,
        tolerance: spec.tolerance_mm,
        adjacent_tangents,
    };
    let faces = fill_surface_g2(&mut model, &[], &fill_spec)?;
    let packed_faces = match target {
        Some(existing) => {
            let mut combined = existing.face_ids();
            for fid in faces {
                if !combined.contains(&fid) {
                    combined.push(fid);
                }
            }
            combined
        }
        None => faces,
    };
    pack_faces_into_open_shell_solid(&model, &packed_faces, origin)
}

/// Mutually trims all faces of `target` against all faces of `tool` using `trim_mutual_surfaces`.
pub fn kernel_surface_trim(
    target: &KernelSolid,
    tool: &KernelSolid,
    spec: &SurfaceTrimSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mut work = BrepModel::new();
    let (_, tmp_shell) = work.create_solid_shell();
    let target_faces = copy_body_faces_into_model(target, &mut work, tmp_shell)?;
    if target_faces.is_empty() {
        return Err(FeatureError::NonManifold(
            "surface_trim target body has no faces".to_string(),
        ));
    }
    let tool_faces = copy_body_faces_into_model(tool, &mut work, tmp_shell)?;
    if tool_faces.is_empty() {
        return Err(FeatureError::NonManifold(
            "surface_trim tool body has no faces".to_string(),
        ));
    }
    let is_no_intersection = |err: &BrepError| -> bool {
        matches!(
            err,
            BrepError::DegenerateTopology(msg) if msg.contains("no 1D intersection curve")
        )
    };
    let mut any_trimmed = false;
    let mut active_targets = target_faces.clone();
    for &fb in &tool_faces {
        let mut next_targets = Vec::with_capacity(active_targets.len());
        for fa in active_targets {
            match trim_mutual_surfaces(
                &mut work,
                fa,
                fb,
                spec.keep_target_positive,
                spec.keep_tool_positive,
                spec.tolerance_mm,
            ) {
                Ok((kept_a, _kept_b)) => {
                    any_trimmed = true;
                    next_targets.extend(kept_a);
                }
                Err(ref err) if is_no_intersection(err) => {
                    next_targets.push(fa);
                }
                Err(err) => return Err(err.into()),
            }
        }
        active_targets = next_targets;
    }
    if spec.keep_tool {
        let mut active_tools = tool_faces;
        for &fa in &target_faces {
            let mut next_tools = Vec::with_capacity(active_tools.len());
            for fb in active_tools {
                match trim_mutual_surfaces(
                    &mut work,
                    fa,
                    fb,
                    spec.keep_target_positive,
                    spec.keep_tool_positive,
                    spec.tolerance_mm,
                ) {
                    Ok((_kept_a, kept_b)) => {
                        any_trimmed = true;
                        next_tools.extend(kept_b);
                    }
                    Err(ref err) if is_no_intersection(err) => {
                        next_tools.push(fb);
                    }
                    Err(err) => return Err(err.into()),
                }
            }
            active_tools = next_tools;
        }
        active_targets.extend(active_tools);
    }
    if !any_trimmed {
        return Err(FeatureError::NonManifold(
            "surface_trim found no 1D intersection curve between target and tool faces".to_string(),
        ));
    }
    let final_faces = if active_targets.len() > 1 {
        let sew_cfg = SewConfig {
            max_tolerance: spec.tolerance_mm.max(1e-5),
            ..SewConfig::default()
        };
        let sew_rep = sew_faces(&mut work, &active_targets, &sew_cfg)?;
        let mut sewn = Vec::new();
        for sh_id in &sew_rep.open_shells {
            if let Some(sh) = work.shells.get(*sh_id) {
                sewn.extend_from_slice(&sh.faces);
            }
        }
        for s_id in &sew_rep.solids {
            if let Some(s) = work.solids.get(*s_id)
                && let Some(sh) = work.shells.get(s.outer_shell)
            {
                sewn.extend_from_slice(&sh.faces);
            }
        }
        if sewn.is_empty() {
            active_targets
                .into_iter()
                .filter(|fid| work.faces.contains(*fid))
                .collect()
        } else {
            sewn
        }
    } else {
        active_targets
    };
    pack_faces_into_open_shell_solid(&work, &final_faces, origin)
}

/// Extends `face_id` on `target` along `spec.side` by `spec.distance_mm`.
pub fn kernel_surface_extend(
    target: &KernelSolid,
    face_id: FaceId,
    spec: &SurfaceExtendSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mut work = target.model.clone();
    let ext_fid = extend_surface(
        &mut work,
        face_id,
        to_cadr_extend_side(spec.side),
        spec.distance_mm,
    )?;

    // For a single-face NURBS open shell, re-interpolate the extended surface onto a clean
    // uniform `[0, 1] x [0, 1]` parameterization so downstream thickening/trimming avoids
    // multi-knot domain overshoot.
    if target.face_ids().len() == 1
        && let Some(ext_face) = work.faces.get(ext_fid)
        && let Surface::Nurbs(ref ns) = ext_face.surface
    {
        let (u0, u1) = ns.domain_u();
        let (v0, v1) = ns.domain_v();
        let nu = ns.num_u().clamp(4, 17);
        let nv = ns.num_v().clamp(4, 17);
        let mut grid = Vec::with_capacity(nu);
        for iu in 0..nu {
            let u = u0 + (u1 - u0) * (iu as f64 / (nu - 1) as f64);
            let mut row = Vec::with_capacity(nv);
            for iv in 0..nv {
                let v = v0 + (v1 - v0) * (iv as f64 / (nv - 1) as f64);
                row.push(ns.eval(u, v).map_err(BrepError::from)?);
            }
            grid.push(row);
        }
        let deg_u = ns.degree_u().min(nu - 1);
        let deg_v = ns.degree_v().min(nv - 1);
        let smooth = NurbsSurface::interpolate(&grid, deg_u, deg_v).map_err(BrepError::from)?;
        return build_open_nurbs_face_solid(smooth, origin);
    }

    let mut final_faces = Vec::new();
    for fid in target.face_ids() {
        if fid == face_id {
            final_faces.push(ext_fid);
        } else {
            final_faces.push(fid);
        }
    }
    pack_faces_into_open_shell_solid(&work, &final_faces, origin)
}

/// Knits faces from `sources` via `knit_faces`; returns `(body, is_closed_solid, history)`.
///
/// Upgrades to a validated watertight closed solid when `report.free_edges.is_empty()` and a
/// single closed solid is produced.
pub fn kernel_surface_knit(
    sources: &[&KernelSolid],
    spec: &SurfaceKnitSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, bool, EvolutionHistory), FeatureError> {
    if sources.is_empty() {
        return Err(FeatureError::InvalidParameter(
            "surface_knit requires at least one source body".to_string(),
        ));
    }
    let mut work = BrepModel::new();
    let (_, tmp_shell) = work.create_solid_shell();
    let mut all_faces = Vec::new();
    for src in sources {
        all_faces.extend(copy_body_faces_into_model(src, &mut work, tmp_shell)?);
    }
    let sew_cfg = SewConfig {
        max_tolerance: spec.tolerance_mm,
        ..SewConfig::default()
    };
    let report = knit_faces(&mut work, &all_faces, &sew_cfg, spec.fill_holes)?;
    if report.free_edges.is_empty() && report.solids.len() == 1 {
        let solid_id = report.solids[0];
        let ks = KernelSolid::new(work, solid_id)?;
        ks.validate()?;
        let mut hist = EvolutionHistory::new();
        enrich_step_history(None, None, &ks, origin, HistoryRoleKind::Surface, &mut hist)?;
        return Ok((ks, true, hist));
    }

    let mut open_faces = Vec::new();
    for sh_id in &report.open_shells {
        if let Some(sh) = work.shells.get(*sh_id) {
            open_faces.extend_from_slice(&sh.faces);
        }
    }
    if open_faces.is_empty() {
        open_faces = all_faces
            .into_iter()
            .filter(|fid| work.faces.contains(*fid))
            .collect();
    }
    let (ks, hist) = pack_faces_into_open_shell_solid(&work, &open_faces, origin)?;
    Ok((ks, false, hist))
}

fn is_non_rational_distinct_quad(ns: &NurbsSurface) -> Result<bool, FeatureError> {
    if ns
        .control_points()
        .iter()
        .any(|c| (c[3] - 1.0).abs() > 1e-12)
    {
        return Ok(false);
    }
    let (u0, u1) = ns.domain_u();
    let (v0, v1) = ns.domain_v();
    let corners = [
        ns.eval(u0, v0).map_err(BrepError::from)?,
        ns.eval(u1, v0).map_err(BrepError::from)?,
        ns.eval(u1, v1).map_err(BrepError::from)?,
        ns.eval(u0, v1).map_err(BrepError::from)?,
    ];
    for (i, &pi) in corners.iter().enumerate() {
        for &pj in corners.iter().skip(i + 1) {
            if norm3(sub3(pi, pj)) <= 1e-4 {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn add_oriented_quad_face(
    model: &mut BrepModel,
    shell_id: ShellId,
    surf: NurbsSurface,
    face_sense: bool,
    ccw_coedges: &[(EdgeId, bool, Option<Curve2d>); 4],
) -> Result<FaceId, FeatureError> {
    if face_sense {
        Ok(model.add_face_with_loops(shell_id, Surface::Nurbs(surf), true, ccw_coedges, &[])?)
    } else {
        let cw: Vec<(EdgeId, bool, Option<Curve2d>)> = ccw_coedges
            .iter()
            .rev()
            .map(|(eid, s, pc)| (*eid, !*s, pc.clone()))
            .collect();
        Ok(model.add_face_with_loops(shell_id, Surface::Nurbs(surf), false, &cw, &[])?)
    }
}

fn line_pillar_edge(
    model: &mut BrepModel,
    v_bot: VertexId,
    p_bot: [f64; 3],
    v_top: VertexId,
    p_top: [f64; 3],
) -> Option<(EdgeId, f64)> {
    let seg = sub3(p_top, p_bot);
    let len = norm3(seg);
    if !len.is_finite() || len <= 1e-6 {
        return None;
    }
    let eid = model.add_edge(
        v_bot,
        v_top,
        Curve::Line {
            origin: p_bot,
            dir: scale3(seg, 1.0 / len),
        },
        (0.0, len),
    );
    Some((eid, len))
}

fn quad_domain_coedges(
    edges: [EdgeId; 4],
    u_dom: (f64, f64),
    v_dom: (f64, f64),
) -> [(EdgeId, bool, Option<Curve2d>); 4] {
    let (u0, u1) = u_dom;
    let (v0, v1) = v_dom;
    let du = u1 - u0;
    let dv = v1 - v0;
    [
        (
            edges[0],
            true,
            Some(Curve2d::Line {
                origin: [u0, v0],
                dir: [du, 0.0],
            }),
        ),
        (
            edges[1],
            true,
            Some(Curve2d::Line {
                origin: [u1, v0],
                dir: [0.0, dv],
            }),
        ),
        (
            edges[2],
            false,
            Some(Curve2d::Line {
                origin: [u0, v1],
                dir: [du, 0.0],
            }),
        ),
        (
            edges[3],
            false,
            Some(Curve2d::Line {
                origin: [u0, v0],
                dir: [0.0, dv],
            }),
        ),
    ]
}

fn wall_pcurve(dom: (f64, f64), v_const: f64, reversed: bool) -> Curve2d {
    let (d0, d1) = dom;
    let span = d1 - d0;
    if reversed {
        Curve2d::Line {
            origin: [d1 / span, v_const],
            dir: [-1.0 / span, 0.0],
        }
    } else {
        Curve2d::Line {
            origin: [-d0 / span, v_const],
            dir: [1.0 / span, 0.0],
        }
    }
}

fn try_thicken_full_domain_nurbs_face(
    target: &KernelSolid,
    spec: &ThickenSpec,
    origin: OriginFeature,
) -> Result<Option<(KernelSolid, EvolutionHistory)>, FeatureError> {
    let face_ids = target.face_ids();
    if face_ids.len() != 1 {
        return Ok(None);
    }
    let Some(face) = target.model.faces.get(face_ids[0]) else {
        return Ok(None);
    };
    let Surface::Nurbs(ref orig_ns) = face.surface else {
        return Ok(None);
    };
    if !is_full_domain_nurbs_face(&target.model, face, orig_ns)
        || !is_non_rational_distinct_quad(orig_ns)?
    {
        return Ok(None);
    }

    let (d_top, d_bot) = if spec.symmetric {
        let half = 0.5 * spec.thickness_mm.abs();
        (half, -half)
    } else if spec.thickness_mm > 0.0 {
        (spec.thickness_mm, 0.0)
    } else {
        (0.0, spec.thickness_mm)
    };
    let signed_top = if face.sense { d_top } else { -d_top };
    let signed_bot = if face.sense { d_bot } else { -d_bot };
    let fit_tol = (spec.tolerance_mm * 0.01).clamp(1e-5, 1e-4);

    let top_ns = offset_nurbs_surface_separable(orig_ns, signed_top, fit_tol)?;
    let bot_ns = offset_nurbs_surface_separable(orig_ns, signed_bot, fit_tol)?;
    if !is_non_rational_distinct_quad(&top_ns)? || !is_non_rational_distinct_quad(&bot_ns)? {
        return Ok(None);
    }

    let (tu0, tu1) = top_ns.domain_u();
    let (tv0, tv1) = top_ns.domain_v();
    let (bu0, bu1) = bot_ns.domain_u();
    let (bv0, bv1) = bot_ns.domain_v();
    if (tu1 - tu0) <= 1e-12 || (tv1 - tv0) <= 1e-12 || (bu1 - bu0) <= 1e-12 || (bv1 - bv0) <= 1e-12
    {
        return Ok(None);
    }

    let tp = [
        top_ns.eval(tu0, tv0).map_err(BrepError::from)?,
        top_ns.eval(tu1, tv0).map_err(BrepError::from)?,
        top_ns.eval(tu1, tv1).map_err(BrepError::from)?,
        top_ns.eval(tu0, tv1).map_err(BrepError::from)?,
    ];
    let bp = [
        bot_ns.eval(bu0, bv0).map_err(BrepError::from)?,
        bot_ns.eval(bu1, bv0).map_err(BrepError::from)?,
        bot_ns.eval(bu1, bv1).map_err(BrepError::from)?,
        bot_ns.eval(bu0, bv1).map_err(BrepError::from)?,
    ];

    let mut model = BrepModel::new();
    let (solid_id, shell_id) = model.create_solid_shell();
    let tv = [
        model.add_vertex(tp[0])?,
        model.add_vertex(tp[1])?,
        model.add_vertex(tp[2])?,
        model.add_vertex(tp[3])?,
    ];
    let bv = [
        model.add_vertex(bp[0])?,
        model.add_vertex(bp[1])?,
        model.add_vertex(bp[2])?,
        model.add_vertex(bp[3])?,
    ];

    let top_curves = [
        top_ns.isocurve_v(tv0).map_err(BrepError::from)?,
        top_ns.isocurve_u(tu1).map_err(BrepError::from)?,
        top_ns.isocurve_v(tv1).map_err(BrepError::from)?,
        top_ns.isocurve_u(tu0).map_err(BrepError::from)?,
    ];
    let bot_curves = [
        bot_ns.isocurve_v(bv0).map_err(BrepError::from)?,
        bot_ns.isocurve_u(bu1).map_err(BrepError::from)?,
        bot_ns.isocurve_v(bv1).map_err(BrepError::from)?,
        bot_ns.isocurve_u(bu0).map_err(BrepError::from)?,
    ];

    let top_doms = [(tu0, tu1), (tv0, tv1), (tu0, tu1), (tv0, tv1)];
    let bot_doms = [(bu0, bu1), (bv0, bv1), (bu0, bu1), (bv0, bv1)];
    let top_edges = [
        model.add_edge(
            tv[0],
            tv[1],
            Curve::Nurbs(top_curves[0].clone()),
            top_doms[0],
        ),
        model.add_edge(
            tv[1],
            tv[2],
            Curve::Nurbs(top_curves[1].clone()),
            top_doms[1],
        ),
        model.add_edge(
            tv[3],
            tv[2],
            Curve::Nurbs(top_curves[2].clone()),
            top_doms[2],
        ),
        model.add_edge(
            tv[0],
            tv[3],
            Curve::Nurbs(top_curves[3].clone()),
            top_doms[3],
        ),
    ];
    let bot_edges = [
        model.add_edge(
            bv[0],
            bv[1],
            Curve::Nurbs(bot_curves[0].clone()),
            bot_doms[0],
        ),
        model.add_edge(
            bv[1],
            bv[2],
            Curve::Nurbs(bot_curves[1].clone()),
            bot_doms[1],
        ),
        model.add_edge(
            bv[3],
            bv[2],
            Curve::Nurbs(bot_curves[2].clone()),
            bot_doms[2],
        ),
        model.add_edge(
            bv[0],
            bv[3],
            Curve::Nurbs(bot_curves[3].clone()),
            bot_doms[3],
        ),
    ];

    let mut pillars = Vec::with_capacity(4);
    for ((&v_bot, &p_bot), (&v_top, &p_top)) in
        bv.iter().zip(bp.iter()).zip(tv.iter().zip(tp.iter()))
    {
        let Some(p) = line_pillar_edge(&mut model, v_bot, p_bot, v_top, p_top) else {
            return Ok(None);
        };
        pillars.push(p);
    }

    let out_sense = face.sense;
    let top_coedges = quad_domain_coedges(top_edges, (tu0, tu1), (tv0, tv1));
    let bot_coedges = quad_domain_coedges(bot_edges, (bu0, bu1), (bv0, bv1));
    let _ = add_oriented_quad_face(&mut model, shell_id, top_ns, out_sense, &top_coedges)?;
    let _ = add_oriented_quad_face(&mut model, shell_id, bot_ns, !out_sense, &bot_coedges)?;

    for (k, &rev) in [false, false, true, true].iter().enumerate() {
        let (bc, tc) = if rev {
            (bot_curves[k].reverse(), top_curves[k].reverse())
        } else {
            (bot_curves[k].clone(), top_curves[k].clone())
        };
        let wall_surf = NurbsSurface::interpolate_g2(&[bc, tc], None, None, None, None)
            .map_err(BrepError::from)?;
        let (pe_start, plen_start) = pillars[k];
        let (pe_end, plen_end) = pillars[(k + 1) % 4];
        let wall_coedges = [
            (bot_edges[k], !rev, Some(wall_pcurve(bot_doms[k], 0.0, rev))),
            (
                pe_end,
                true,
                Some(Curve2d::Line {
                    origin: [1.0, 0.0],
                    dir: [0.0, 1.0 / plen_end],
                }),
            ),
            (top_edges[k], rev, Some(wall_pcurve(top_doms[k], 1.0, rev))),
            (
                pe_start,
                false,
                Some(Curve2d::Line {
                    origin: [0.0, 0.0],
                    dir: [0.0, 1.0 / plen_start],
                }),
            ),
        ];
        let _ = add_oriented_quad_face(&mut model, shell_id, wall_surf, out_sense, &wall_coedges)?;
    }

    let ks = KernelSolid::new(model, solid_id)?;
    if ks.validate().is_err() {
        return Ok(None);
    }
    let mut hist = EvolutionHistory::new();
    enrich_step_history(None, None, &ks, origin, HistoryRoleKind::Shell, &mut hist)?;
    Ok(Some((ks, hist)))
}

/// Thickens an open surface shell into a validated watertight closed solid.
pub fn kernel_thicken(
    target: &KernelSolid,
    spec: &ThickenSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if !spec.thickness_mm.is_finite() || spec.thickness_mm.abs() <= 1e-12 {
        return Err(FeatureError::Kernel(BrepError::DegenerateTopology(
            format!(
                "thicken thickness_mm must be finite and non-zero, got {}",
                spec.thickness_mm
            ),
        )));
    }
    if !spec.tolerance_mm.is_finite() || spec.tolerance_mm <= 0.0 {
        return Err(FeatureError::Kernel(BrepError::DegenerateTopology(
            format!(
                "thicken tolerance_mm must be finite and positive, got {}",
                spec.tolerance_mm
            ),
        )));
    }
    if let Some(res) = try_thicken_full_domain_nurbs_face(target, spec, origin)? {
        return Ok(res);
    }
    let shell_faces = target.face_ids();
    if shell_faces.is_empty() {
        return Err(FeatureError::NonManifold(
            "thicken target surface has no faces".to_string(),
        ));
    }
    let mut work = target.model.clone();
    let solid_id = thicken_open_shell(
        &mut work,
        &shell_faces,
        spec.thickness_mm,
        spec.symmetric,
        spec.tolerance_mm,
    )?;
    let ks = KernelSolid::new(work, solid_id)?;
    ks.validate()?;
    let mut hist = EvolutionHistory::new();
    enrich_step_history(None, None, &ks, origin, HistoryRoleKind::Shell, &mut hist)?;
    Ok((ks, hist))
}

/// Offsets a curved face (`Sphere`, `Cone`, `Torus`, or `Nurbs`) on `body` by `distance_mm`
/// via [`Surface::offset`], propagating foldback/spindle errors directly from `cadr-brep`.
pub fn kernel_offset_curved_face(
    body: &KernelSolid,
    history_chain: &[EvolutionHistory],
    face_id: FaceId,
    distance_mm: f64,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let face = body
        .model
        .faces
        .get(face_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;
    let signed_dist = if face.sense {
        distance_mm
    } else {
        -distance_mm
    };
    let offset_surf = face.surface.offset(signed_dist)?;
    let orig_kind = face.surface.kind();

    let (out_solid, mut hist) = match offset_surf {
        Surface::Sphere { center, radius, .. } if body.face_ids().len() == 1 => {
            let spec = SphereSpec {
                body: BodyId(0),
                center,
                radius,
                role: crate::spec::BodyRole::Solid,
            };
            kernel_sphere(&spec, origin)?
        }
        Surface::Torus {
            center,
            axis,
            major_radius,
            minor_radius,
            ..
        } if body.face_ids().len() == 1 => {
            let spec = TorusSpec {
                body: BodyId(0),
                center,
                axis,
                major_radius,
                minor_radius,
                role: crate::spec::BodyRole::Solid,
            };
            kernel_torus(&spec, origin)?
        }
        Surface::Cone {
            apex,
            axis,
            half_angle,
            ..
        } if body.face_ids().len() <= 3 => {
            let a_hat = normalize3(axis, "cone axis")?;
            let mut s_min = f64::INFINITY;
            let mut s_max = f64::NEG_INFINITY;
            for vid in body.vertex_ids() {
                let pt = vpt(&body.model, vid)?;
                let s = dot3(sub3(pt, apex), a_hat);
                s_min = s_min.min(s);
                s_max = s_max.max(s);
            }
            if !s_min.is_finite() || !s_max.is_finite() || s_max - s_min <= 1e-6 {
                return Err(FeatureError::NonManifold(
                    "conical face has degenerate axial span".to_string(),
                ));
            }
            let tan_a = half_angle.tan();
            let r_lo = (s_min * tan_a).max(0.0);
            let r_hi = (s_max * tan_a).max(0.0);
            let base_center = add3(apex, scale3(a_hat, s_min));
            let spec = ConeSpec {
                body: BodyId(0),
                base_center,
                axis: a_hat,
                bottom_radius: r_lo,
                top_radius: r_hi,
                height: s_max - s_min,
                role: crate::spec::BodyRole::Solid,
            };
            kernel_cone(&spec, origin)?
        }
        Surface::Nurbs(ns) if body.validate().is_err() => build_open_nurbs_face_solid(ns, origin)?,
        _ => {
            let mut work = body.model.clone();
            let delta_sid = thicken_open_shell(&mut work, &[face_id], distance_mm, false, 1e-2)?;
            let delta_ks = KernelSolid::new(work, delta_sid)?;
            let bool_op = if distance_mm > 0.0 {
                BooleanOp::Union
            } else {
                BooleanOp::Difference
            };
            kernel_boolean(body, &delta_ks, bool_op)?
        }
    };

    // Map the original curved face to the surviving curved face(s) in `out_solid`.
    let matching_faces: Vec<FaceId> = out_solid
        .face_ids()
        .into_iter()
        .filter(|&fid| out_solid.face_surface_kind(fid).ok() == Some(orig_kind))
        .collect();
    if !matching_faces.is_empty() {
        let src_tag = TopoTag::from_face(0, face_id);
        let mut updated = false;
        for fe in &mut hist.faces {
            if fe.source == src_tag {
                fe.kind = EvolutionKind::Modified;
                fe.results = matching_faces.clone();
                updated = true;
            }
        }
        if !updated {
            hist.push_face(FaceEvolution {
                source: src_tag,
                kind: EvolutionKind::Modified,
                results: matching_faces,
                signature: None,
            });
        }
    }

    enrich_step_history(
        Some((body, history_chain)),
        None,
        &out_solid,
        origin,
        HistoryRoleKind::DirectEdit,
        &mut hist,
    )?;
    if body.validate().is_ok() {
        out_solid.validate()?;
    }
    Ok((out_solid, hist))
}

/// Constructs an extruded cylinder or annular ring along `(origin, axis)` spanning `[s_min, s_max]`.
pub fn kernel_extrude_cylinder_or_ring(
    origin: [f64; 3],
    axis: [f64; 3],
    s_min: f64,
    s_max: f64,
    outer_radius: f64,
    inner_radius: Option<f64>,
    feat_origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let a_hat = normalize3(axis, "cylinder axis")?;
    let height = s_max - s_min;
    if !height.is_finite() || height <= 1e-6 {
        return Err(FeatureError::InvalidParameter(format!(
            "cylinder height must be positive, got {height}"
        )));
    }
    let (u_axis, v_axis) = orthonormal_basis_from_normal(a_hat)?;
    let base_origin = add3(origin, scale3(a_hat, s_min));
    let outer = ProfileLoop2d::circle([0.0, 0.0], outer_radius)?;
    let holes = match inner_radius {
        Some(r_in) => vec![ProfileLoop2d::circle([0.0, 0.0], r_in)?],
        None => Vec::new(),
    };
    let prof = Profile2d::new(base_origin, u_axis, v_axis, outer, holes)?;
    kernel_extrude(&prof, ExtrudeConfig::new(height, false, feat_origin))
}

fn find_non_parallel_plane_pair(
    planes: &[PlaneFaceEntry],
) -> Option<(PlaneFaceEntry, PlaneFaceEntry)> {
    for i in 0..planes.len() {
        for j in (i + 1)..planes.len() {
            if norm3(cross3(planes[i].2, planes[j].2)) > 1e-4 {
                return Some((planes[i], planes[j]));
            }
        }
    }
    None
}

fn solve_3x3_planes(
    n1: [f64; 3],
    d1: f64,
    n2: [f64; 3],
    d2: f64,
    n3: [f64; 3],
    d3: f64,
) -> Option<[f64; 3]> {
    let c23 = cross3(n2, n3);
    let det = dot3(n1, c23);
    if !det.is_finite() || det.abs() <= 1e-12 {
        return None;
    }
    let c31 = cross3(n3, n1);
    let c12 = cross3(n1, n2);
    let inv = 1.0 / det;
    Some([
        (d1 * c23[0] + d2 * c31[0] + d3 * c12[0]) * inv,
        (d1 * c23[1] + d2 * c31[1] + d3 * c12[1]) * inv,
        (d1 * c23[2] + d2 * c31[2] + d3 * c12[2]) * inv,
    ])
}

fn orthonormal_basis_from_normal(n: [f64; 3]) -> Result<([f64; 3], [f64; 3]), FeatureError> {
    let ref_vec = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = normalize3(cross3(ref_vec, n), "orthonormal basis u")?;
    let v = normalize3(cross3(n, u), "orthonormal basis v")?;
    Ok((u, v))
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

fn to_cadr_radius_law(law: &FilletRadiusLaw) -> RadiusLaw {
    match law {
        FilletRadiusLaw::Constant(r) => RadiusLaw::Constant(*r),
        FilletRadiusLaw::Linear { start, end } => RadiusLaw::Linear {
            start: *start,
            end: *end,
        },
        FilletRadiusLaw::CubicHermite {
            start,
            end,
            start_slope,
            end_slope,
        } => RadiusLaw::CubicHermite {
            start: *start,
            end: *end,
            start_slope: *start_slope,
            end_slope: *end_slope,
        },
        FilletRadiusLaw::Samples(pts) => RadiusLaw::Samples(pts.clone()),
    }
}

const fn to_cadr_end_condition(cond: NurbsLoftEndCondition) -> EndCondition {
    match cond {
        NurbsLoftEndCondition::Free => EndCondition::Free,
        NurbsLoftEndCondition::Tangent(d1) => EndCondition::Tangent(d1),
        NurbsLoftEndCondition::Curvature { d1, d2 } => EndCondition::Curvature { d1, d2 },
    }
}

fn build_closed_nurbs_curve(spec: &NurbsSectionSpec) -> Result<NurbsCurve, FeatureError> {
    match spec {
        NurbsSectionSpec::Circle {
            center_mm,
            u_axis,
            v_axis,
            radius_mm,
        } => {
            check_finite3(*center_mm, "circle section center")?;
            if !radius_mm.is_finite() || *radius_mm <= 0.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "circle section radius must be finite and positive, got {radius_mm}"
                )));
            }
            let u_hat = normalize3(*u_axis, "circle section u_axis")?;
            let v_raw = normalize3(*v_axis, "circle section v_axis")?;
            let uv_dot = dot3(u_hat, v_raw);
            let v_orth = [
                v_raw[0] - uv_dot * u_hat[0],
                v_raw[1] - uv_dot * u_hat[1],
                v_raw[2] - uv_dot * u_hat[2],
            ];
            let v_hat = normalize3(v_orth, "circle section v_axis orthogonal component")?;
            NurbsCurve::circle_arc(*center_mm, u_hat, v_hat, *radius_mm, 0.0, TAU)
                .map_err(|e| FeatureError::Kernel(BrepError::from(e)))
        }
        NurbsSectionSpec::Points { points_mm, degree } => {
            if points_mm.len() < 3 {
                return Err(FeatureError::InvalidParameter(format!(
                    "closed NURBS section requires at least 3 points, got {}",
                    points_mm.len()
                )));
            }
            for (idx, &p) in points_mm.iter().enumerate() {
                check_finite3(p, &format!("section point {idx}"))?;
            }
            let mut pts = points_mm.clone();
            if let (Some(&first), Some(&last)) = (pts.first(), pts.last())
                && norm3(sub3(last, first)) > 1e-7
            {
                pts.push(first);
            }
            let req_deg = if *degree == 0 { 3 } else { *degree };
            let deg = req_deg.min(pts.len().saturating_sub(1)).max(1);
            if deg >= 3
                && let Some(d1) = periodic_seam_tangent(&pts)
            {
                return NurbsCurve::interpolate_g2(&pts, Some(d1), Some(d1), None, None)
                    .map_err(|e| FeatureError::Kernel(BrepError::from(e)));
            }
            NurbsCurve::interpolate(&pts, deg).map_err(|e| FeatureError::Kernel(BrepError::from(e)))
        }
    }
}

fn periodic_seam_tangent(pts: &[[f64; 3]]) -> Option<[f64; 3]> {
    if pts.len() < 4 {
        return None;
    }
    let mut total = 0.0_f64;
    let mut first_seg = 0.0_f64;
    let mut last_seg = 0.0_f64;
    for (idx, pair) in pts.windows(2).enumerate() {
        let seg = norm3(sub3(pair[1], pair[0])).sqrt();
        if !seg.is_finite() || seg <= 0.0 {
            return None;
        }
        if idx == 0 {
            first_seg = seg;
        }
        last_seg = seg;
        total += seg;
    }
    if !total.is_finite() || total <= 0.0 {
        return None;
    }
    let du_next = first_seg / total;
    let du_prev = last_seg / total;
    let span = du_prev + du_next;
    if !du_next.is_finite()
        || !du_prev.is_finite()
        || du_next <= 1e-14
        || du_prev <= 1e-14
        || span <= 1e-14
    {
        return None;
    }
    let alpha = du_prev / (du_next * span);
    let beta = du_next / (du_prev * span);
    let d1 = add3(
        scale3(sub3(pts[1], pts[0]), alpha),
        scale3(sub3(pts[pts.len() - 1], pts[pts.len() - 2]), beta),
    );
    (d1.iter().all(|v| v.is_finite()) && norm3(d1) > 1e-12).then_some(d1)
}

fn build_spine_nurbs_curve(
    spine_points: &[[f64; 3]],
    closed_spine: bool,
) -> Result<NurbsCurve, FeatureError> {
    let min_pts = if closed_spine { 3 } else { 2 };
    if spine_points.len() < min_pts {
        return Err(FeatureError::InvalidParameter(format!(
            "NURBS sweep spine requires at least {min_pts} points, got {}",
            spine_points.len()
        )));
    }
    for (idx, &p) in spine_points.iter().enumerate() {
        check_finite3(p, &format!("spine point {idx}"))?;
    }
    let mut pts = spine_points.to_vec();
    if closed_spine
        && let (Some(&first), Some(&last)) = (pts.first(), pts.last())
        && norm3(sub3(last, first)) > 1e-7
    {
        pts.push(first);
    }
    let deg = 3usize.min(pts.len().saturating_sub(1)).max(1);
    NurbsCurve::interpolate(&pts, deg).map_err(|e| FeatureError::Kernel(BrepError::from(e)))
}

/// Category of kernel operation used when synthesizing provenance roles for new entities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistoryRoleKind {
    /// Solid Boolean union, difference, or intersection.
    Boolean,
    /// Edge fillet or chamfer blend operation.
    Blend,
    /// Non-destructive direct face edit (`OffsetFace`, `MoveFace`, `DeleteFace`).
    DirectEdit,
    /// Thin-wall solid shelling operation.
    Shell,
    /// Uniform solid face offset operation.
    Offset,
    /// Curved NURBS solid sweep operation.
    Sweep,
    /// Curved NURBS solid loft operation.
    Loft,
    /// Planar side-face draft operation.
    Draft,
    /// Structural rib or web operation.
    Rib,
    /// Helical thread sweep operation.
    Helix,
    /// Sheet-metal flange, hem, or jog operation.
    SheetMetal,
    /// Analytic or extruded geometric primitive operation.
    Primitive,
    /// Open surface creation, trimming, extension, or knitting operation.
    Surface,
}

/// Rewrites `hist` after a signed direct-edit Boolean so `target_face_id` (`source = 0`)
/// maps via `EvolutionKind::Modified` to the surviving offset cap faces from `delta_cap_fid`
/// (`source = 1`), preserving downstream PTN continuity when the face survives.
pub fn retarget_direct_edit_history(
    hist: &mut EvolutionHistory,
    out_solid: &KernelSolid,
    target_face_id: FaceId,
    delta_cap_fid: FaceId,
) {
    let target_tag = TopoTag::from_face(0, target_face_id);
    let delta_tag = TopoTag::from_face(1, delta_cap_fid);
    let live_faces: BTreeSet<FaceId> = out_solid.face_ids().into_iter().collect();

    let mut moved_fids: Vec<FaceId> = hist
        .faces
        .iter()
        .filter(|fe| fe.source == delta_tag && fe.kind != EvolutionKind::Deleted)
        .flat_map(|fe| fe.results.iter().copied())
        .filter(|fid| live_faces.contains(fid))
        .collect();
    moved_fids.sort();
    moved_fids.dedup();

    if moved_fids.is_empty() {
        return;
    }

    let mut updated_target = false;
    for fe in &mut hist.faces {
        if fe.source == target_tag {
            fe.kind = EvolutionKind::Modified;
            fe.results = moved_fids.clone();
            updated_target = true;
        } else if fe.source == delta_tag {
            fe.kind = EvolutionKind::Deleted;
            fe.results.clear();
        }
    }
    if !updated_target {
        hist.push_face(FaceEvolution {
            source: target_tag,
            kind: EvolutionKind::Modified,
            results: moved_fids,
            signature: None,
        });
    }
}

/// Propagates upstream [`PersistentRef`] provenance, avoids `Generated`/`Modified` `TopoTag`
/// collisions, assigns deterministic semantic roles to new entities, and populates signatures
/// and adjacencies on `hist` for `out_solid`.
pub fn enrich_step_history(
    prev_a: Option<(&KernelSolid, &[EvolutionHistory])>,
    prev_b: Option<(&KernelSolid, &[EvolutionHistory])>,
    out_solid: &KernelSolid,
    origin: OriginFeature,
    role_kind: HistoryRoleKind,
    hist: &mut EvolutionHistory,
) -> Result<(), FeatureError> {
    guard_generated_tag_collisions(hist);
    propagate_face_refs(prev_a, prev_b, origin, hist)?;
    propagate_edge_refs(prev_a, prev_b, origin, hist)?;
    assign_generated_entities_and_signatures(out_solid, origin, role_kind, hist)
}

fn propagate_face_refs(
    prev_a: Option<(&KernelSolid, &[EvolutionHistory])>,
    prev_b: Option<(&KernelSolid, &[EvolutionHistory])>,
    origin: OriginFeature,
    hist: &mut EvolutionHistory,
) -> Result<(), FeatureError> {
    let prev_a_faces = collect_prev_face_refs(0, prev_a);
    let prev_b_faces = collect_prev_face_refs(1, prev_b);

    let face_updates: Vec<(TopoTag, Option<PersistentRef>, Vec<FaceId>)> = hist
        .faces
        .iter()
        .map(|fe| {
            let pref = hist
                .face_source_ref(fe.source)
                .or_else(|| prev_a_faces.get(&fe.source).copied())
                .or_else(|| prev_b_faces.get(&fe.source).copied());
            let res = if fe.kind == EvolutionKind::Deleted {
                Vec::new()
            } else {
                fe.results.clone()
            };
            (fe.source, pref, res)
        })
        .collect();

    for (tag, pref_opt, results) in face_updates {
        if let Some(pref) = pref_opt {
            if hist.face_source_ref(tag).is_none() {
                hist.record_face_source_ref(tag, pref);
            }
            if let [single] = results.as_slice() {
                if hist.face_result_ref(*single).is_none() {
                    hist.record_face_result_ref(*single, pref);
                }
            } else {
                for (s_idx, &res_fid) in results.iter().enumerate() {
                    if hist.face_result_ref(res_fid).is_none() {
                        let s_u32 = u32::try_from(s_idx).map_err(|_| {
                            FeatureError::InvalidParameter(
                                "face split index overflows u32".to_string(),
                            )
                        })?;
                        hist.record_face_result_ref(res_fid, pref.derive_split(origin, s_u32));
                    }
                }
            }
        }
    }
    Ok(())
}

fn propagate_edge_refs(
    prev_a: Option<(&KernelSolid, &[EvolutionHistory])>,
    prev_b: Option<(&KernelSolid, &[EvolutionHistory])>,
    origin: OriginFeature,
    hist: &mut EvolutionHistory,
) -> Result<(), FeatureError> {
    let prev_a_edges = collect_prev_edge_refs(0, prev_a);
    let prev_b_edges = collect_prev_edge_refs(1, prev_b);

    let edge_updates: Vec<(TopoTag, Option<PersistentRef>, Vec<EdgeId>)> = hist
        .edges
        .iter()
        .map(|ee| {
            let pref = hist
                .edge_source_ref(ee.source)
                .or_else(|| prev_a_edges.get(&ee.source).copied())
                .or_else(|| prev_b_edges.get(&ee.source).copied());
            let res = if ee.kind == EvolutionKind::Deleted {
                Vec::new()
            } else {
                ee.results.clone()
            };
            (ee.source, pref, res)
        })
        .collect();

    for (tag, pref_opt, results) in edge_updates {
        if let Some(pref) = pref_opt {
            if hist.edge_source_ref(tag).is_none() {
                hist.record_edge_source_ref(tag, pref);
            }
            if let [single] = results.as_slice() {
                if hist.edge_result_ref(*single).is_none() {
                    hist.record_edge_result_ref(*single, pref);
                }
            } else {
                for (s_idx, &res_eid) in results.iter().enumerate() {
                    if hist.edge_result_ref(res_eid).is_none() {
                        let s_u32 = u32::try_from(s_idx).map_err(|_| {
                            FeatureError::InvalidParameter(
                                "edge split index overflows u32".to_string(),
                            )
                        })?;
                        hist.record_edge_result_ref(res_eid, pref.derive_split(origin, s_u32));
                    }
                }
            }
        }
    }
    Ok(())
}

fn assign_generated_entities_and_signatures(
    out_solid: &KernelSolid,
    origin: OriginFeature,
    role_kind: HistoryRoleKind,
    hist: &mut EvolutionHistory,
) -> Result<(), FeatureError> {
    let adj = collect_adjacency(out_solid)?;

    let mut unmapped_faces: Vec<(FaceId, FaceSignature)> = Vec::new();
    for fid in out_solid.face_ids() {
        let sig = FaceSignature::from_model(&out_solid.model, fid)?;
        if hist.face_result_ref(fid).is_none() {
            unmapped_faces.push((fid, sig.clone()));
        }
        hist.record_face_signature(fid, sig);
    }
    unmapped_faces.sort_by(|a, b| a.1.cmp_deterministic(&b.1).then_with(|| a.0.cmp(&b.0)));

    for (idx, (fid, _)) in unmapped_faces.into_iter().enumerate() {
        let idx_u32 = u32::try_from(idx).map_err(|_| {
            FeatureError::InvalidParameter("generated face count overflows u32".to_string())
        })?;
        let role = generated_role(role_kind, 0, idx_u32);
        let pref = PersistentRef::root(origin, EntityKind::Face, role);
        hist.record_face_result_ref(fid, pref);
    }

    let mut face_refs: BTreeMap<FaceId, PersistentRef> = BTreeMap::new();
    for fid in out_solid.face_ids() {
        if let Some(pref) = hist.face_result_ref(fid) {
            face_refs.insert(fid, pref);
        }
    }
    for (&fid, nbs) in &adj.face_adj {
        let adj_refs: BTreeSet<PersistentRef> = nbs
            .iter()
            .filter_map(|nb| face_refs.get(nb).copied())
            .collect();
        if !adj_refs.is_empty() {
            hist.record_face_adjacency(fid, adj_refs);
        }
    }

    let mut unmapped_edges: Vec<(EdgeId, EdgeSignature)> = Vec::new();
    for eid in out_solid.edge_ids() {
        let mut sig = EdgeSignature::from_model(&out_solid.model, 0, eid)?;
        let adj_refs: BTreeSet<PersistentRef> = adj
            .edge_faces
            .get(&eid)
            .into_iter()
            .flat_map(|s| s.iter())
            .filter_map(|fid| face_refs.get(fid).copied())
            .collect();
        sig.adjacent_face_refs = adj_refs.clone();
        sig.canonicalize();
        if hist.edge_result_ref(eid).is_none() {
            unmapped_edges.push((eid, sig.clone()));
        }
        hist.record_edge_signature(eid, sig);
        if !adj_refs.is_empty() {
            hist.record_edge_adjacency(eid, adj_refs);
        }
    }
    unmapped_edges.sort_by(|a, b| a.1.cmp_deterministic(&b.1).then_with(|| a.0.cmp(&b.0)));

    for (idx, (eid, _)) in unmapped_edges.into_iter().enumerate() {
        let idx_u32 = u32::try_from(idx).map_err(|_| {
            FeatureError::InvalidParameter("generated edge count overflows u32".to_string())
        })?;
        let role = generated_role(role_kind, 1, idx_u32);
        hist.record_edge_result_ref(eid, PersistentRef::root(origin, EntityKind::Edge, role));
    }

    let mut edge_refs: BTreeMap<EdgeId, PersistentRef> = BTreeMap::new();
    for eid in out_solid.edge_ids() {
        if let Some(pref) = hist.edge_result_ref(eid) {
            edge_refs.insert(eid, pref);
        }
    }
    for vid in out_solid.vertex_ids() {
        let mut sig = VertexSignature::from_model(&out_solid.model, 0, vid)?;
        let inc_e: BTreeSet<PersistentRef> = adj
            .vertex_edges
            .get(&vid)
            .into_iter()
            .flat_map(|s| s.iter())
            .filter_map(|eid| edge_refs.get(eid).copied())
            .collect();
        let inc_f: BTreeSet<PersistentRef> = adj
            .vertex_faces
            .get(&vid)
            .into_iter()
            .flat_map(|s| s.iter())
            .filter_map(|fid| face_refs.get(fid).copied())
            .collect();
        sig.incident_edge_refs = inc_e.clone();
        sig.incident_face_refs = inc_f.clone();
        hist.record_vertex_signature(vid, sig);
        let adj_refs: BTreeSet<PersistentRef> = inc_e.into_iter().chain(inc_f).collect();
        if !adj_refs.is_empty() {
            hist.record_vertex_adjacency(vid, adj_refs);
        }
    }

    Ok(())
}

const fn generated_role(role_kind: HistoryRoleKind, b_slot: u32, index: u32) -> LocalRole {
    match role_kind {
        HistoryRoleKind::Blend => LocalRole::Blend { index },
        HistoryRoleKind::Boolean => LocalRole::Intersection {
            a_slot: 0,
            b_slot,
            branch: index,
        },
        HistoryRoleKind::DirectEdit
        | HistoryRoleKind::Shell
        | HistoryRoleKind::Offset
        | HistoryRoleKind::Draft
        | HistoryRoleKind::SheetMetal
        | HistoryRoleKind::Primitive => LocalRole::Body { index },
        HistoryRoleKind::Sweep
        | HistoryRoleKind::Loft
        | HistoryRoleKind::Rib
        | HistoryRoleKind::Helix
        | HistoryRoleKind::Surface => LocalRole::Side { index },
    }
}

fn guard_generated_tag_collisions(hist: &mut EvolutionHistory) {
    let non_gen_face_tags: BTreeSet<TopoTag> = hist
        .faces
        .iter()
        .filter(|fe| fe.kind != EvolutionKind::Generated)
        .map(|fe| fe.source)
        .collect();
    for fe in &mut hist.faces {
        if fe.kind == EvolutionKind::Generated && non_gen_face_tags.contains(&fe.source) {
            fe.source.source = fe.source.source.saturating_add(10);
        }
    }

    let non_gen_edge_tags: BTreeSet<TopoTag> = hist
        .edges
        .iter()
        .filter(|ee| ee.kind != EvolutionKind::Generated)
        .map(|ee| ee.source)
        .collect();
    for ee in &mut hist.edges {
        if ee.kind == EvolutionKind::Generated && non_gen_edge_tags.contains(&ee.source) {
            ee.source.source = ee.source.source.saturating_add(10);
        }
    }
}

fn collect_prev_face_refs(
    source_slot: u32,
    prev: Option<(&KernelSolid, &[EvolutionHistory])>,
) -> BTreeMap<TopoTag, PersistentRef> {
    let Some((solid, history)) = prev else {
        return BTreeMap::new();
    };
    let Some(last) = history.last() else {
        return BTreeMap::new();
    };
    let mut out = BTreeMap::new();
    for fid in solid.face_ids() {
        if let Some(pref) = last.face_result_ref(fid) {
            out.insert(TopoTag::from_face(source_slot, fid), pref);
        }
    }
    out
}

fn collect_prev_edge_refs(
    source_slot: u32,
    prev: Option<(&KernelSolid, &[EvolutionHistory])>,
) -> BTreeMap<TopoTag, PersistentRef> {
    let Some((solid, history)) = prev else {
        return BTreeMap::new();
    };
    let Some(last) = history.last() else {
        return BTreeMap::new();
    };
    let mut out = BTreeMap::new();
    for eid in solid.edge_ids() {
        if let Some(pref) = last.edge_result_ref(eid) {
            out.insert(TopoTag::from_edge(source_slot, eid), pref);
        }
    }
    out
}

/// Combines mass properties across disjoint solid bodies via exact parallel-axis shifts.
pub fn kernel_combine_mass(parts: &[MassProperties]) -> Result<MassProperties, FeatureError> {
    if parts.is_empty() {
        return Err(FeatureError::InvalidParameter(
            "cannot combine an empty slice of MassProperties".to_string(),
        ));
    }
    Ok(combine_mass_properties(parts)?)
}

fn slice_nurbs3_for_edge(nc: &NurbsCurve, t_range: (f64, f64)) -> Result<NurbsCurve, FeatureError> {
    let (d0, _d1) = nc.domain();
    let mut cur = nc.clone();
    if t_range.0 > d0 + 1e-11 {
        let (_, right) = cur.split(t_range.0).map_err(BrepError::from)?;
        cur = right;
    }
    let (_, cur_d1) = cur.domain();
    if t_range.1 < cur_d1 - 1e-11 {
        let (left, _) = cur.split(t_range.1).map_err(BrepError::from)?;
        cur = left;
    }
    Ok(cur)
}

#[inline]
fn clamp_surface_uv(surface: &Surface, u: f64, v: f64) -> (f64, f64) {
    match surface {
        Surface::Nurbs(ns) => {
            let (u_min, u_max) = ns.domain_u();
            let (v_min, v_max) = ns.domain_v();
            let uc = if u >= u_min - 1e-10 && u <= u_max + 1e-10 {
                u.clamp(u_min, u_max)
            } else {
                u
            };
            let vc = if v >= v_min - 1e-10 && v <= v_max + 1e-10 {
                v.clamp(v_min, v_max)
            } else {
                v
            };
            (uc, vc)
        }
        _ => (u, v),
    }
}

#[inline]
fn project_uv(p: [f64; 3], origin: [f64; 3], u_axis: [f64; 3], v_axis: [f64; 3]) -> [f64; 2] {
    let rel = sub3(p, origin);
    [dot3(rel, u_axis), dot3(rel, v_axis)]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn neg3(v: [f64; 3]) -> [f64; 3] {
    [-v[0], -v[1], -v[2]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

fn check_finite3(v: [f64; 3], label: &str) -> Result<(), FeatureError> {
    if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() {
        Ok(())
    } else {
        Err(FeatureError::InvalidParameter(format!(
            "{label} has non-finite coordinates"
        )))
    }
}

fn normalize3(v: [f64; 3], label: &str) -> Result<[f64; 3], FeatureError> {
    check_finite3(v, label)?;
    let len = norm3(v);
    if !len.is_finite() || len <= AXIS_DEGEN_TOL {
        return Err(FeatureError::InvalidParameter(format!(
            "{label} has zero length"
        )));
    }
    Ok([v[0] / len, v[1] / len, v[2] / len])
}

#[inline]
fn canonical_f64(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

#[inline]
fn canonical_vec3(v: [f64; 3]) -> [f64; 3] {
    [
        canonical_f64(v[0]),
        canonical_f64(v[1]),
        canonical_f64(v[2]),
    ]
}

fn cmp_vec3(a: &[f64; 3], b: &[f64; 3]) -> std::cmp::Ordering {
    canonical_f64(a[0])
        .total_cmp(&canonical_f64(b[0]))
        .then_with(|| canonical_f64(a[1]).total_cmp(&canonical_f64(b[1])))
        .then_with(|| canonical_f64(a[2]).total_cmp(&canonical_f64(b[2])))
}

const fn surface_kind_tag(kind: SurfaceKind) -> u8 {
    match kind {
        SurfaceKind::Plane => 0,
        SurfaceKind::Cylinder => 1,
        SurfaceKind::Cone => 2,
        SurfaceKind::Sphere => 3,
        SurfaceKind::Torus => 4,
        SurfaceKind::Nurbs => 5,
    }
}

fn hash_f64(hasher: &mut blake3::Hasher, x: f64) {
    hasher.update(&canonical_f64(x).to_bits().to_le_bytes());
}

fn hash_vec3(hasher: &mut blake3::Hasher, v: [f64; 3]) {
    hash_f64(hasher, v[0]);
    hash_f64(hasher, v[1]);
    hash_f64(hasher, v[2]);
}

pub(crate) fn hash_mass_properties(hasher: &mut blake3::Hasher, mass: &MassProperties) {
    hash_f64(hasher, mass.volume);
    hash_f64(hasher, mass.surface_area);
    hash_f64(hasher, mass.mass);
    hash_f64(hasher, mass.density);
    hash_vec3(hasher, mass.centroid);
    for row in &mass.inertia_centroid {
        hash_vec3(hasher, *row);
    }
    hash_vec3(hasher, mass.principal_moments);
    hash_vec3(hasher, mass.bounding_box.0);
    hash_vec3(hasher, mass.bounding_box.1);
}

/// Propagates from `seed_edges` along tangent-continuous (G1) B-Rep edges of `solid` whose
/// unit tangent vectors agree within `angle_tol_deg` degrees at shared vertices.
///
/// Returns the discovered edge chain in deterministic BFS order without duplicates.
pub fn propagate_tangent_chain(
    solid: &KernelSolid,
    seed_edges: &[EdgeId],
    angle_tol_deg: f64,
) -> Vec<EdgeId> {
    if seed_edges.is_empty() || !angle_tol_deg.is_finite() {
        return Vec::new();
    }
    let Ok(adj) = collect_adjacency(solid) else {
        return Vec::new();
    };
    let cos_tol = angle_tol_deg.clamp(0.0, 180.0).to_radians().cos();

    let mut visited: BTreeSet<EdgeId> = BTreeSet::new();
    let mut queue: VecDeque<EdgeId> = VecDeque::new();
    let mut result: Vec<EdgeId> = Vec::new();

    for &eid in seed_edges {
        if solid.model.edges.contains(eid) && visited.insert(eid) {
            queue.push_back(eid);
            result.push(eid);
        }
    }

    while let Some(cur_eid) = queue.pop_front() {
        let Some(cur_edge) = solid.model.edges.get(cur_eid) else {
            continue;
        };
        if cur_edge.start == cur_edge.end {
            continue;
        }
        for &(vid, is_end) in &[(cur_edge.start, false), (cur_edge.end, true)] {
            let Some(t_in) = edge_incoming_tangent_at(cur_edge, is_end) else {
                continue;
            };
            let Some(inc_edges) = adj.vertex_edges.get(&vid) else {
                continue;
            };
            let mut best_next: Option<(f64, EdgeId)> = None;
            for &cand_eid in inc_edges {
                if cand_eid == cur_eid || visited.contains(&cand_eid) {
                    continue;
                }
                let Some(cand_edge) = solid.model.edges.get(cand_eid) else {
                    continue;
                };
                if cand_edge.start == cand_edge.end {
                    continue;
                }
                let cand_is_start = cand_edge.start == vid;
                if !cand_is_start && cand_edge.end != vid {
                    continue;
                }
                let Some(t_out) = edge_outgoing_tangent_at(cand_edge, cand_is_start) else {
                    continue;
                };
                let alignment = dot3(t_in, t_out);
                if alignment >= cos_tol
                    && best_next.is_none_or(|(best_align, _)| alignment > best_align)
                {
                    best_next = Some((alignment, cand_eid));
                }
            }
            if let Some((_, next_eid)) = best_next
                && visited.insert(next_eid)
            {
                queue.push_back(next_eid);
                result.push(next_eid);
            }
        }
    }

    result
}

fn edge_incoming_tangent_at(edge: &Edge, at_end: bool) -> Option<[f64; 3]> {
    let t = if at_end {
        edge.t_range.1
    } else {
        edge.t_range.0
    };
    let raw = edge.curve.tangent(t).ok()?;
    let unit = normalize3(raw, "edge tangent").ok()?;
    if at_end {
        Some(unit)
    } else {
        Some([-unit[0], -unit[1], -unit[2]])
    }
}

fn edge_outgoing_tangent_at(edge: &Edge, at_start: bool) -> Option<[f64; 3]> {
    let t = if at_start {
        edge.t_range.0
    } else {
        edge.t_range.1
    };
    let raw = edge.curve.tangent(t).ok()?;
    let unit = normalize3(raw, "edge tangent").ok()?;
    if at_start {
        Some(unit)
    } else {
        Some([-unit[0], -unit[1], -unit[2]])
    }
}

/// Converts a closed 2D [`Profile2d`] into a hollow thin-walled [`Profile2d`] by offsetting
/// the outer boundary inward by `wall_thickness_mm` and adding the inner boundary as a hole loop.
pub fn make_thin_wall_profile(
    profile: &Profile2d,
    wall_thickness_mm: f64,
) -> Result<Profile2d, FeatureError> {
    if !wall_thickness_mm.is_finite() || wall_thickness_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "thin_wall_mm must be finite and positive, got {wall_thickness_mm}"
        )));
    }
    let norm = profile.validate_and_normalize()?;
    let segs = &norm.outer.segments;

    let inner_loop = if segs.len() == 1
        && let ProfileSegment2d::Circle { center, radius, .. } = segs[0]
    {
        let r_in = radius - wall_thickness_mm;
        if r_in <= 1e-6 {
            return Err(FeatureError::InvalidParameter(format!(
                "thin_wall_mm ({wall_thickness_mm}) must be smaller than circle radius ({radius})"
            )));
        }
        ProfileLoop2d::circle(center, r_in)?
    } else if segs
        .iter()
        .all(|s| matches!(s, ProfileSegment2d::Line { .. }))
    {
        offset_polygon_loop_inward(segs, wall_thickness_mm)?
    } else {
        offset_general_loop_inward(segs, wall_thickness_mm)?
    };

    let mut holes = norm.holes;
    holes.push(inner_loop);
    Ok(Profile2d::new(
        norm.plane_origin,
        norm.u_axis,
        norm.v_axis,
        norm.outer,
        holes,
    )?)
}

fn offset_polygon_loop_inward(
    segs: &[ProfileSegment2d],
    thickness: f64,
) -> Result<ProfileLoop2d, FeatureError> {
    let n = segs.len();
    if n < 3 {
        return Err(FeatureError::InvalidParameter(
            "thin-wall polygon requires at least 3 edges".to_string(),
        ));
    }
    let mut dirs: Vec<[f64; 2]> = Vec::with_capacity(n);
    let mut off_pts: Vec<[f64; 2]> = Vec::with_capacity(n);
    for seg in segs {
        let ProfileSegment2d::Line { start, end } = *seg else {
            return Err(FeatureError::InvalidParameter(
                "expected line segment in polygon thin-wall offset".to_string(),
            ));
        };
        let dx = end[0] - start[0];
        let dy = end[1] - start[1];
        let len = dx.hypot(dy);
        if len <= 1e-9 {
            return Err(FeatureError::InvalidParameter(
                "degenerate zero-length edge in thin-wall profile".to_string(),
            ));
        }
        let u = [dx / len, dy / len];
        let n_in = [-u[1], u[0]];
        dirs.push(u);
        off_pts.push([
            start[0] + thickness * n_in[0],
            start[1] + thickness * n_in[1],
        ]);
    }

    let mut inner_verts: Vec<[f64; 2]> = Vec::with_capacity(n);
    for i in 0..n {
        let prev = (i + n - 1) % n;
        let u0 = dirs[prev];
        let u1 = dirs[i];
        let q0 = off_pts[prev];
        let q1 = off_pts[i];
        let denom = u0[0] * u1[1] - u0[1] * u1[0];
        let v = if denom.abs() <= 1e-9 {
            q1
        } else {
            let rhs = [q1[0] - q0[0], q1[1] - q0[1]];
            let s = (rhs[0] * u1[1] - rhs[1] * u1[0]) / denom;
            [q0[0] + s * u0[0], q0[1] + s * u0[1]]
        };
        inner_verts.push(v);
    }

    let mut area2 = 0.0_f64;
    for i in 0..n {
        let a = inner_verts[i];
        let b = inner_verts[(i + 1) % n];
        let edge_vec = [b[0] - a[0], b[1] - a[1]];
        if edge_vec[0] * dirs[i][0] + edge_vec[1] * dirs[i][1] <= 1e-6 {
            return Err(FeatureError::InvalidParameter(format!(
                "thin_wall_mm ({thickness}) collapses or inverts profile edge {i}"
            )));
        }
        area2 += a[0] * b[1] - a[1] * b[0];
    }
    if area2 <= 1e-6 {
        return Err(FeatureError::InvalidParameter(format!(
            "thin_wall_mm ({thickness}) exceeds profile interior width"
        )));
    }

    // Hole loop is oriented CW (reverse of CCW inner_verts) or normalized by Profile2d::new.
    Ok(ProfileLoop2d::polygon(&inner_verts)?)
}

fn offset_general_loop_inward(
    segs: &[ProfileSegment2d],
    thickness: f64,
) -> Result<ProfileLoop2d, FeatureError> {
    let mut inner_segs: Vec<ProfileSegment2d> = Vec::with_capacity(segs.len());
    for seg in segs {
        match *seg {
            ProfileSegment2d::Line { start, end } => {
                let dx = end[0] - start[0];
                let dy = end[1] - start[1];
                let len = dx.hypot(dy);
                if len <= 1e-9 {
                    continue;
                }
                let n_in = [-dy / len, dx / len];
                inner_segs.push(ProfileSegment2d::Line {
                    start: [
                        start[0] + thickness * n_in[0],
                        start[1] + thickness * n_in[1],
                    ],
                    end: [end[0] + thickness * n_in[0], end[1] + thickness * n_in[1]],
                });
            }
            ProfileSegment2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                let r_in = if sweep >= 0.0 {
                    radius - thickness
                } else {
                    radius + thickness
                };
                if r_in <= 1e-6 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "thin_wall_mm ({thickness}) exceeds arc radius ({radius})"
                    )));
                }
                inner_segs.push(ProfileSegment2d::Arc {
                    center,
                    radius: r_in,
                    start_angle,
                    sweep,
                });
            }
            ProfileSegment2d::Circle {
                center,
                radius,
                ccw,
            } => {
                let r_in = radius - thickness;
                if r_in <= 1e-6 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "thin_wall_mm ({thickness}) exceeds circle radius ({radius})"
                    )));
                }
                inner_segs.push(ProfileSegment2d::Circle {
                    center,
                    radius: r_in,
                    ccw,
                });
            }
            ProfileSegment2d::Nurbs(_) => {
                return Err(FeatureError::UnsupportedFeature(
                    "thin_wall_mm is not yet supported on NURBS profile segments".to_string(),
                ));
            }
        }
    }
    Ok(ProfileLoop2d::from_segments(inner_segs)?)
}

/// Extrudes `profile` by `distance_mm` (optionally `symmetric`) with an optional draft taper
/// angle `draft_deg` in degrees (`> 0` tapers inward along `+plane_normal`).
pub fn kernel_extrude_drafted(
    profile: &Profile2d,
    distance_mm: f64,
    symmetric: bool,
    draft_deg: f64,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if !draft_deg.is_finite() || draft_deg.abs() >= 89.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "extrude draft_deg must be finite and in (-89, 89), got {draft_deg}"
        )));
    }
    if draft_deg.abs() <= 1e-9 {
        return kernel_extrude(profile, ExtrudeConfig::new(distance_mm, symmetric, origin));
    }

    let norm = profile.validate_and_normalize()?;
    let n_hat = norm.plane_normal()?;

    // Exact analytical frustum for circular profiles.
    if norm.holes.is_empty()
        && norm.outer.segments.len() == 1
        && let ProfileSegment2d::Circle { center, radius, .. } = norm.outer.segments[0]
    {
        let tan_a = draft_deg.to_radians().tan();
        let (z_bot, r_bot, r_top) = if symmetric {
            let half = 0.5 * distance_mm;
            (-half, radius + half * tan_a, radius - half * tan_a)
        } else {
            (0.0, radius, radius - distance_mm * tan_a)
        };
        if r_bot <= 1e-6 || r_top < 0.0 || (r_top <= 1e-6 && r_bot <= 1e-6) {
            return Err(FeatureError::InvalidParameter(format!(
                "extrude draft_deg ({draft_deg}) collapses circular profile (r_bot={r_bot}, r_top={r_top})"
            )));
        }
        let base_center = [
            norm.plane_origin[0]
                + center[0] * norm.u_axis[0]
                + center[1] * norm.v_axis[0]
                + z_bot * n_hat[0],
            norm.plane_origin[1]
                + center[0] * norm.u_axis[1]
                + center[1] * norm.v_axis[1]
                + z_bot * n_hat[1],
            norm.plane_origin[2]
                + center[0] * norm.u_axis[2]
                + center[1] * norm.v_axis[2]
                + z_bot * n_hat[2],
        ];
        let cone_spec = ConeSpec {
            body: BodyId(0),
            base_center,
            axis: n_hat,
            bottom_radius: r_bot,
            top_radius: r_top,
            height: distance_mm,
            role: crate::spec::BodyRole::Solid,
        };
        return kernel_cone(&cone_spec, origin);
    }

    let (base_solid, _base_hist) =
        kernel_extrude(&norm, ExtrudeConfig::new(distance_mm, symmetric, origin))?;
    let draft_spec = DraftSpec {
        body: BodyId(0),
        pull_direction: n_hat,
        neutral_plane_origin_mm: norm.plane_origin,
        neutral_face: None,
        angle_deg: draft_deg,
        faces: Vec::new(),
    };
    kernel_draft(
        &base_solid,
        &draft_spec,
        norm.plane_origin,
        n_hat,
        &[],
        origin,
    )
}

/// Converts a validated closed [`Profile2d`] into a [`NurbsSectionSpec`] either in local
/// `(u, v, 0)` coordinates (for [`NurbsSweepFeatureSpec`]) or in 3D world coordinates on the
/// profile's supporting plane (for [`NurbsLoftFeatureSpec`]).
pub fn profile2d_to_nurbs_section(
    profile: &Profile2d,
    in_local_frame: bool,
) -> Result<NurbsSectionSpec, FeatureError> {
    let norm = profile.validate_and_normalize()?;
    let segs = &norm.outer.segments;
    if segs.len() == 1
        && let ProfileSegment2d::Circle { center, radius, .. } = segs[0]
    {
        if in_local_frame {
            return Ok(NurbsSectionSpec::Circle {
                center_mm: [center[0], center[1], 0.0],
                u_axis: [1.0, 0.0, 0.0],
                v_axis: [0.0, 1.0, 0.0],
                radius_mm: radius,
            });
        }
        let c3 = [
            norm.plane_origin[0] + center[0] * norm.u_axis[0] + center[1] * norm.v_axis[0],
            norm.plane_origin[1] + center[0] * norm.u_axis[1] + center[1] * norm.v_axis[1],
            norm.plane_origin[2] + center[0] * norm.u_axis[2] + center[1] * norm.v_axis[2],
        ];
        return Ok(NurbsSectionSpec::Circle {
            center_mm: c3,
            u_axis: norm.u_axis,
            v_axis: norm.v_axis,
            radius_mm: radius,
        });
    }

    let mut uv_pts: Vec<[f64; 2]> = Vec::new();
    let mut has_curved = false;
    for seg in segs {
        match seg {
            ProfileSegment2d::Line { start, .. } => {
                push_uv_dedup(&mut uv_pts, *start);
            }
            ProfileSegment2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                has_curved = true;
                let steps = ((sweep.abs() / FRAC_PI_4).ceil() as usize).clamp(4, 32);
                for k in 0..steps {
                    let ang = start_angle + sweep * (k as f64 / steps as f64);
                    let (s, c) = ang.sin_cos();
                    push_uv_dedup(
                        &mut uv_pts,
                        [center[0] + radius * c, center[1] + radius * s],
                    );
                }
            }
            ProfileSegment2d::Circle {
                center,
                radius,
                ccw,
            } => {
                has_curved = true;
                let steps = 32usize;
                let sign = if *ccw { 1.0 } else { -1.0 };
                for k in 0..steps {
                    let ang = sign * TAU * (k as f64 / steps as f64);
                    let (s, c) = ang.sin_cos();
                    push_uv_dedup(
                        &mut uv_pts,
                        [center[0] + radius * c, center[1] + radius * s],
                    );
                }
            }
            ProfileSegment2d::Nurbs(nc) => {
                has_curved = true;
                let (t0, t1) = nc.domain();
                let steps = 16usize;
                for k in 0..steps {
                    let t = t0 + (t1 - t0) * (k as f64 / steps as f64);
                    if let Ok(p) = nc.eval(t) {
                        push_uv_dedup(&mut uv_pts, p);
                    }
                }
            }
        }
    }

    if uv_pts.len() < 3 {
        return Err(FeatureError::InvalidParameter(
            "sketch profile yielded fewer than 3 distinct points for NURBS section".to_string(),
        ));
    }

    let points_mm: Vec<[f64; 3]> = uv_pts
        .into_iter()
        .map(|[u, v]| {
            if in_local_frame {
                [u, v, 0.0]
            } else {
                [
                    norm.plane_origin[0] + u * norm.u_axis[0] + v * norm.v_axis[0],
                    norm.plane_origin[1] + u * norm.u_axis[1] + v * norm.v_axis[1],
                    norm.plane_origin[2] + u * norm.u_axis[2] + v * norm.v_axis[2],
                ]
            }
        })
        .collect();

    Ok(NurbsSectionSpec::Points {
        points_mm,
        degree: if has_curved { 3 } else { 1 },
    })
}

fn push_uv_dedup(pts: &mut Vec<[f64; 2]>, p: [f64; 2]) {
    if let Some(&last) = pts.last()
        && (last[0] - p[0]).hypot(last[1] - p[1]) <= 1e-7
    {
        return;
    }
    pts.push(p);
}

#[cfg(test)]
#[path = "kernel_tests.rs"]
mod tests;
