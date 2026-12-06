//! Strict kernel boundary isolating all `cadr::brep` arena, topology, and transform operations.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4, TAU};

use cadr::brep::{
    BooleanOp, BrepError, BrepModel, CoEdge, Curve, Curve2d, DEFAULT_EXACT_TOL, Edge,
    EdgeEvolution, EdgeId, EdgeSignature, EndCondition, EntityKind, EvolutionHistory,
    EvolutionKind, ExtrudeConfig, Face, FaceEvolution, FaceId, FaceSignature, HoleSpec, LocalRole,
    Loop, MassProperties, NurbsLoftSpec, NurbsSweepSpec, OriginFeature, PersistentRef, Profile2d,
    ProfileLoop2d, ProfileSegment2d, RadiusLaw, RevolveConfig, SewConfig, Shell, ShellId,
    ShellOffsetConfig, Solid, SolidId, Surface, SurfaceKind, TopoTag, Vertex, VertexEvolution,
    VertexId, VertexSignature, boolean_solids, chamfer_edges, combine_mass_properties,
    extrude_profile, fillet_edges, fillet_edges_variable, hole_feature, loft_nurbs_solid,
    offset_solid, revolve_profile, sew_faces, shell_solid, sweep_nurbs_solid,
};
use cadr::nurbs::{NurbsCurve, NurbsCurve2d, NurbsSurface};
use cadr::predicates::{ExactPlane, ExactRational};
use calibr_model::{ContentHash, EntityAnchor, FeatureId, PtnResolution, PtnResolver};

use crate::error::FeatureError;
use crate::spec::{
    FilletRadiusLaw, NurbsLoftEndCondition, NurbsLoftFeatureSpec, NurbsSectionSpec,
    NurbsSweepFeatureSpec,
};

const ISO_TOL: f64 = 1e-8;
const AXIS_DEGEN_TOL: f64 = 1e-12;

struct SolidAdjacency {
    face_adj: BTreeMap<FaceId, BTreeSet<FaceId>>,
    edge_faces: BTreeMap<EdgeId, BTreeSet<FaceId>>,
    vertex_edges: BTreeMap<VertexId, BTreeSet<EdgeId>>,
    vertex_faces: BTreeMap<VertexId, BTreeSet<FaceId>>,
}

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
        let new_pcurve = match &old_ce.pcurve {
            Some(pc) => Some(transform_pcurve(
                pc,
                old_edge.t_range,
                ctx.negate_pcurve_u,
                if is_line_3d { ctx.scale } else { 1.0 },
            )?),
            None => None,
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
            let narcs = ((span / FRAC_PI_2).ceil() as usize).clamp(1, 4);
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
    let (out_model, hist) = boolean_solids(&a.model, a.solid, &b.model, b.solid, op)?;
    let solid_ids: Vec<SolidId> = out_model.solids.iter().map(|(sid, _)| sid).collect();
    if solid_ids.is_empty() {
        return Err(FeatureError::NonManifold(
            "boolean operation produced empty geometry".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(solid_ids.len());
    if solid_ids.len() == 1 {
        let ks = KernelSolid::new(out_model, solid_ids[0])?;
        ks.validate()?;
        out.push(ks);
    } else {
        for sid in solid_ids {
            let ks = KernelSolid::new(out_model.clone(), sid)?;
            ks.validate()?;
            out.push(ks);
        }
    }
    Ok((out, hist))
}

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
    let (solid, hist) = chamfer_edges(&mut model, target.solid, edges, d1, d2)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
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
pub fn kernel_offset_solid(
    target: &KernelSolid,
    distance: f64,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mut model = target.model.clone();
    let (solid, hist) = offset_solid(&mut model, target.solid, distance)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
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

/// Lofts a closed manifold NURBS solid through ordered closed 3D sections.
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
    let nurbs_spec = NurbsLoftSpec {
        sections,
        start_condition: to_cadr_end_condition(spec.start_condition),
        end_condition: to_cadr_end_condition(spec.end_condition),
        guides: Vec::new(),
    };
    let mut model = BrepModel::new();
    let (solid, hist) = loft_nurbs_solid(&mut model, &nurbs_spec)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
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
            NurbsCurve::interpolate(&pts, deg).map_err(|e| FeatureError::Kernel(BrepError::from(e)))
        }
    }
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
        HistoryRoleKind::DirectEdit | HistoryRoleKind::Shell | HistoryRoleKind::Offset => {
            LocalRole::Body { index }
        }
        HistoryRoleKind::Sweep | HistoryRoleKind::Loft => LocalRole::Side { index },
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

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI};

    use super::*;

    #[test]
    fn transform_solid_rotation_and_mirror_keep_positive_volume_and_euler()
    -> Result<(), Box<dyn std::error::Error>> {
        let outer = ProfileLoop2d::polygon(&[[0.0, 0.0], [10.0, 0.0], [10.0, 5.0], [0.0, 5.0]])?;
        let prof = Profile2d::xy(outer, Vec::new())?;
        let (box_solid, _) = kernel_extrude(
            &prof,
            ExtrudeConfig::new(4.0, false, OriginFeature::new(1, 0)),
        )?;
        assert_eq!(box_solid.topology_counts(), (8, 12, 6));

        let rot =
            KernelTransform::rotation_axis_angle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], FRAC_PI_2)?;
        let (rotated, _) = transform_solid(&box_solid, &rot, OriginFeature::new(2, 0))?;
        rotated.validate()?;
        let m_rot = rotated.mass_properties(1.0)?;
        assert!((m_rot.volume - 200.0).abs() < 1e-9);

        let mir = KernelTransform::mirror_plane([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])?;
        assert!((mir.determinant() + 1.0).abs() < 1e-12);
        let (mirrored, _) = transform_solid(&box_solid, &mir, OriginFeature::new(3, 0))?;
        mirrored.validate()?;
        let m_mir = mirrored.mass_properties(1.0)?;
        assert!((m_mir.volume - 200.0).abs() < 1e-9);
        assert!((m_mir.centroid[0] + 5.0).abs() < 1e-9);

        // Mirrored cylinder also maintains exact positive volume and Euler invariants.
        let circ = ProfileLoop2d::circle([4.0, 0.0], 2.0)?;
        let cyl_prof = Profile2d::xy(circ, Vec::new())?;
        let (cyl_solid, _) = kernel_extrude(
            &cyl_prof,
            ExtrudeConfig::new(5.0, false, OriginFeature::new(4, 0)),
        )?;
        let (cyl_mir, _) = transform_solid(&cyl_solid, &mir, OriginFeature::new(5, 0))?;
        cyl_mir.validate()?;
        let m_cyl = cyl_mir.mass_properties(1.0)?;
        assert!((m_cyl.volume - PI * 4.0 * 5.0).abs() < 1e-6);
        assert!((m_cyl.centroid[0] + 4.0).abs() < 1e-6);
        Ok(())
    }
}
