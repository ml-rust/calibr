//! KernelSolid B-Rep wrapper, topology queries, adjacency, and deterministic hashing.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;

use cadr::brep::{
    BrepError, BrepModel, Curve, EdgeEvolution, EdgeId, EdgeSignature, EntityKind,
    EvolutionHistory, EvolutionKind, FaceEvolution, FaceId, FaceSignature, LocalRole,
    MassProperties, OriginFeature, PersistentRef, Profile2d, ProfileLoop2d, ProfileSegment2d,
    SolidId, Surface, SurfaceKind, TopoTag, Vertex, VertexId,
};
use cadr::nurbs::NurbsCurve2d;
use calibr_model::{ContentHash, EntityAnchor, FeatureId, PtnResolution, PtnResolver};

use crate::error::FeatureError;

use super::helpers::{
    canonical_vec3, check_finite3, clamp_surface_uv, cmp_vec3, cross3, dot3,
    find_non_parallel_plane_pair, hash_mass_properties, hash_vec3, neg3, norm3, normalize3,
    project_uv, slice_nurbs3_for_edge, solve_3x3_planes, sub3, surface_kind_tag,
};
use super::sheet_metal::vpt;
use super::transform::{
    collect_adjacency, is_orthogonal_plane_cylinder, prune_partial_blend_vertices,
};

pub(super) const ISO_TOL: f64 = 1e-8;

pub(super) const AXIS_DEGEN_TOL: f64 = 1e-12;

pub(super) struct SolidAdjacency {
    pub(super) face_adj: BTreeMap<FaceId, BTreeSet<FaceId>>,
    pub(super) edge_faces: BTreeMap<EdgeId, BTreeSet<FaceId>>,
    pub(super) vertex_edges: BTreeMap<VertexId, BTreeSet<EdgeId>>,
    pub(super) vertex_faces: BTreeMap<VertexId, BTreeSet<FaceId>>,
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

pub(super) type PlaneFaceEntry = (FaceId, [f64; 3], [f64; 3]);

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
