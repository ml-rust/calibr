//! `StudioState` picking and BVH caching.

use std::collections::BTreeSet;
use std::sync::Arc;

use cadr::brep::{EdgeId, FaceId, Surface};
use calibr::assembly::MateFrame;
use calibr::features::{KernelSolid, parse_entity_anchor};
use calibr::model::{BodyId, EntityKindDto, FeatureId};
use calibr::view::{HoverState, OrbitCamera, PickEntity, PickHit, ProjectionMode, SceneBvh};

use super::inspector::format_persistent_ref_anchor;
use super::{
    InspectorPanel, MassPropsCache, PartCollectorTarget, SimCollectorTarget, StudioState,
    WorkspaceMode, collect_coplanar_extremal_faces,
};
use crate::document::compute_scene_mass_props;
use crate::error::AppError;

pub(crate) fn pixel_pick_tolerance_for(
    camera: &OrbitCamera,
    viewport_size: (u32, u32),
    px: f64,
) -> f64 {
    let h = f64::from(viewport_size.1.max(1));
    let half_h = 0.5 * h;
    let world_tol = match camera.projection {
        ProjectionMode::Perspective => {
            let dx = camera.target[0] - camera.eye[0];
            let dy = camera.target[1] - camera.eye[1];
            let dz = camera.target[2] - camera.eye[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-3);
            dist * (camera.fov_y * 0.5).tan() * (px / half_h)
        }
        ProjectionMode::Orthographic => camera.ortho_half_height * (px / half_h),
    };
    world_tol.max(1e-4)
}

pub(crate) fn ray_for_pixel_with(
    camera: &OrbitCamera,
    viewport_size: (u32, u32),
    px: f64,
    py: f64,
) -> ([f64; 3], [f64; 3]) {
    let w = f64::from(viewport_size.0.max(1));
    let h = f64::from(viewport_size.1.max(1));
    let ndc_x = (px / w) * 2.0 - 1.0;
    let ndc_y = 1.0 - (py / h) * 2.0;
    let aspect = w / h;
    camera.screen_ray(ndc_x, ndc_y, aspect)
}

pub(crate) fn hover_pick_with_bvh(
    bvh: &SceneBvh,
    camera: &OrbitCamera,
    viewport_size: (u32, u32),
    px: f64,
    py: f64,
) -> HoverState {
    let (origin, dir) = ray_for_pixel_with(camera, viewport_size, px, py);
    let edge_tol = pixel_pick_tolerance_for(camera, viewport_size, 6.0);
    let vert_tol = pixel_pick_tolerance_for(camera, viewport_size, 9.0);
    let hits = bvh.pick_ray(origin, dir, edge_tol, vert_tol);
    if let Some(hit) = hits.first() {
        match hit.entity {
            PickEntity::Face(fid) => HoverState {
                body_id: Some(hit.body_id),
                face_id: Some(fid),
                edge_id: None,
                vertex_id: None,
            },
            PickEntity::Edge(eid) => HoverState {
                body_id: Some(hit.body_id),
                face_id: None,
                edge_id: Some(eid),
                vertex_id: None,
            },
            PickEntity::Vertex(vid) => HoverState {
                body_id: Some(hit.body_id),
                face_id: None,
                edge_id: None,
                vertex_id: Some(vid),
            },
        }
    } else {
        HoverState::default()
    }
}
type MatePickAnchor = (u64, Option<String>, String, ([f64; 3], [f64; 3]));

impl StudioState {
    /// Returns the cached [`SceneBvh`] for the current `geometry_revision`, building it once on miss.
    pub fn cached_bvh(&mut self) -> Arc<SceneBvh> {
        if let Some((rev, ref bvh)) = self.bvh_cache
            && rev == self.geometry_revision
        {
            return Arc::clone(bvh);
        }
        let bvh = Arc::new(SceneBvh::build(&self.scene));
        self.bvh_build_count = self.bvh_build_count.saturating_add(1);
        self.bvh_cache = Some((self.geometry_revision, Arc::clone(&bvh)));
        bvh
    }

    /// Computes world-space picking tolerance corresponding to `px` screen pixels at the camera target.
    #[must_use]
    pub fn pixel_pick_tolerance(&self, px: f64) -> f64 {
        pixel_pick_tolerance_for(&self.scene.camera, self.viewport_size, px)
    }

    pub(super) fn ray_for_pixel(&self, px: f64, py: f64) -> ([f64; 3], [f64; 3]) {
        ray_for_pixel_with(&self.scene.camera, self.viewport_size, px, py)
    }

    fn apply_pick_hit(&mut self, hit: PickHit, suffix: Option<(usize, usize)>) {
        self.scene.selection.selected_bodies.clear();
        self.scene.selection.selected_faces.clear();
        self.scene.selection.selected_edges.clear();
        let base = match hit.entity {
            PickEntity::Face(face_id) => {
                self.scene
                    .selection
                    .selected_faces
                    .insert((hit.body_id, face_id));
                format!("Face {} (Body {})", face_id.index(), hit.body_id.0)
            }
            PickEntity::Edge(edge_id) => {
                self.scene
                    .selection
                    .selected_edges
                    .insert((hit.body_id, edge_id));
                format!("Edge {} (Body {})", edge_id.index(), hit.body_id.0)
            }
            PickEntity::Vertex(vertex_id) => {
                self.scene.selection.selected_bodies.insert(hit.body_id);
                format!("Vertex {} (Body {})", vertex_id.index(), hit.body_id.0)
            }
        };
        self.selection_label = match suffix {
            Some((idx, total)) if total > 1 => format!("{base} [{}/{total}]", idx + 1),
            _ => base,
        };
    }

    /// Performs exact cached SAH BVH ray picking at viewport pixel `(px, py)` using screen-space
    /// pixel tolerances and updates selection state and the `Select Other` hit stack.
    pub fn pick_at(&mut self, px: f64, py: f64) {
        let (origin, dir) = self.ray_for_pixel(px, py);
        let edge_tol = self.pixel_pick_tolerance(6.0);
        let vert_tol = self.pixel_pick_tolerance(9.0);
        let bvh = self.cached_bvh();
        let hits = bvh.pick_ray(origin, dir, edge_tol, vert_tol);
        self.last_pick_hits = hits;
        self.last_pick_index = 0;

        if let Some(&hit) = self.last_pick_hits.first() {
            let total = self.last_pick_hits.len();
            self.apply_pick_hit(hit, Some((0, total)));
            if let Some(target) = self.active_part_collector {
                let hits = self.last_pick_hits.clone();
                if self.apply_part_collector_hits(target, &hits) {
                    let keep_open = matches!(
                        target,
                        PartCollectorTarget::BuilderFaces | PartCollectorTarget::BuilderEdges
                    );
                    if !keep_open {
                        self.active_part_collector = None;
                    }
                }
            } else if let Some(target) = self.active_sim_collector
                && self.inspector == InspectorPanel::SimSetup
                && let Some(face_hit) = self
                    .last_pick_hits
                    .iter()
                    .find(|h| matches!(h.entity, PickEntity::Face(_)))
                && let PickEntity::Face(face_id) = face_hit.entity
            {
                let res = match target {
                    SimCollectorTarget::Fixed => {
                        self.sim_assign_picked_face_to_support(face_hit.body_id.0, face_id.index())
                    }
                    SimCollectorTarget::Load => {
                        self.sim_assign_picked_face_to_load(face_hit.body_id.0, face_id.index())
                    }
                    SimCollectorTarget::ThermalBc => self
                        .sim_assign_picked_face_to_thermal_bc(face_hit.body_id.0, face_id.index()),
                    SimCollectorTarget::ContactMaster => self.sim_assign_picked_face_to_contact(
                        face_hit.body_id.0,
                        face_id.index(),
                        true,
                    ),
                    SimCollectorTarget::ContactSlave => self.sim_assign_picked_face_to_contact(
                        face_hit.body_id.0,
                        face_id.index(),
                        false,
                    ),
                    SimCollectorTarget::BoltPreload => {
                        self.sim_assign_picked_face_to_bolt(face_hit.body_id.0, face_id.index())
                    }
                };
                if res.is_ok() {
                    self.active_sim_collector = None;
                }
            } else if self.inspector == InspectorPanel::ExplodedView {
                self.select_explode_body(hit.body_id.0);
            }
        } else {
            self.scene.selection.selected_bodies.clear();
            self.scene.selection.selected_faces.clear();
            self.scene.selection.selected_edges.clear();
            self.inspector_dismissed = false;
            self.selection_label = "0 selected".to_string();
        }
        self.refresh_gizmo_handles();
        self.bump_scene_revision();
    }

    /// Performs cached SAH BVH hover picking at viewport pixel `(px, py)` and repaints only when hover changes.
    pub fn hover_at(&mut self, px: f64, py: f64) {
        let bvh = self.cached_bvh();
        let next_hover = hover_pick_with_bvh(&bvh, &self.scene.camera, self.viewport_size, px, py);
        let in_sim = self.workspace == WorkspaceMode::Sim || self.active_sim_collector.is_some();
        if self.scene.hover == next_hover {
            let need_expand = in_sim
                && next_hover.body_id.is_some()
                && next_hover.face_id.is_some()
                && self.scene.selection.hovered_faces.is_empty();
            let need_clear = !in_sim && !self.scene.selection.hovered_faces.is_empty();
            if !need_expand && !need_clear {
                return;
            }
        }
        let next_hovered_faces =
            if in_sim && let (Some(bid), Some(fid)) = (next_hover.body_id, next_hover.face_id) {
                collect_coplanar_extremal_faces(&self.scene, bid, fid)
            } else {
                BTreeSet::new()
            };
        if self.scene.hover != next_hover
            || self.scene.selection.hovered_faces != next_hovered_faces
        {
            self.scene.hover = next_hover;
            self.scene.selection.hovered_faces = next_hovered_faces;
            self.bump_scene_revision();
        }
    }

    /// Cycles the active selection through overlapping `Select Other` ray hits (`delta` = `+1` or `-1`).
    pub fn cycle_select_other(&mut self, delta: i32) -> bool {
        let total = self.last_pick_hits.len();
        if total <= 1 {
            return false;
        }
        let step = if delta >= 0 { 1 } else { total - 1 };
        self.last_pick_index = (self.last_pick_index + step) % total;
        if let Some(&hit) = self.last_pick_hits.get(self.last_pick_index) {
            self.apply_pick_hit(hit, Some((self.last_pick_index, total)));
            self.bump_scene_revision();
            return true;
        }
        false
    }

    fn format_selection_summary_label(&self) -> String {
        let body_n = self.scene.selection.selected_bodies.len();
        let face_n = self.scene.selection.selected_faces.len();
        let edge_n = self.scene.selection.selected_edges.len();
        let total = body_n + face_n + edge_n;
        if total == 0 {
            return "0 selected".to_owned();
        }
        if total == 1 {
            if let Some(&bid) = self.scene.selection.selected_bodies.iter().next() {
                return format!("Body {}", bid.0);
            }
            if let Some(&(bid, fid)) = self.scene.selection.selected_faces.iter().next() {
                return format!("Face {} (Body {})", fid.index(), bid.0);
            }
            if let Some(&(bid, eid)) = self.scene.selection.selected_edges.iter().next() {
                return format!("Edge {} (Body {})", eid.index(), bid.0);
            }
        }
        format!("{total} selected ({body_n} bodies, {face_n} faces, {edge_n} edges)")
    }

    fn resolve_face_id(&self, body_id: u64, face_index: u32) -> Result<FaceId, AppError> {
        let bid = BodyId(body_id);
        if let Some(eval) = &self.last_eval
            && let Some(body) = eval.bodies.get(&bid)
            && let Some(fid) = body
                .solid
                .face_ids()
                .into_iter()
                .find(|f| f.index() == face_index)
        {
            return Ok(fid);
        }
        if let Some(body) = self.scene.bodies.get(&bid)
            && let Some(&fid) = body
                .mesh
                .triangle_faces
                .iter()
                .find(|f| f.index() == face_index)
        {
            return Ok(fid);
        }
        Err(AppError::Cli(format!(
            "unknown face_index {face_index} on body {body_id}"
        )))
    }

    fn resolve_edge_id(&self, body_id: u64, edge_index: u32) -> Result<EdgeId, AppError> {
        let bid = BodyId(body_id);
        if let Some(eval) = &self.last_eval
            && let Some(body) = eval.bodies.get(&bid)
            && let Some(eid) = body
                .solid
                .edge_ids()
                .into_iter()
                .find(|e| e.index() == edge_index)
        {
            return Ok(eid);
        }
        if let Some(body) = self.scene.bodies.get(&bid)
            && let Some(edge) = body
                .mesh
                .edges
                .iter()
                .find(|e| e.edge.index() == edge_index)
        {
            return Ok(edge.edge);
        }
        Err(AppError::Cli(format!(
            "unknown edge_index {edge_index} on body {body_id}"
        )))
    }

    /// Selects a body by `body_id`, replacing or appending to the active selection.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `body_id` does not exist in the active scene or evaluation.
    pub fn select_body(&mut self, body_id: u64, append: bool) -> Result<(), AppError> {
        let bid = BodyId(body_id);
        let exists = self.scene.bodies.contains_key(&bid)
            || self
                .last_eval
                .as_ref()
                .is_some_and(|eval| eval.bodies.contains_key(&bid));
        if !exists {
            return Err(AppError::Cli(format!("unknown body_id {body_id}")));
        }
        if !append {
            self.scene.selection.selected_bodies.clear();
            self.scene.selection.selected_faces.clear();
            self.scene.selection.selected_edges.clear();
            if matches!(self.inspector, InspectorPanel::FeatureEdit { .. }) {
                self.inspector = InspectorPanel::Hidden;
            }
        }
        self.inspector_dismissed = false;
        self.scene.selection.selected_bodies.insert(bid);
        self.selection_label = self.format_selection_summary_label();
        self.refresh_gizmo_handles();
        self.bump_scene_revision();
        #[cfg(not(target_arch = "wasm32"))]
        self.sync_live_axp_engine();
        Ok(())
    }

    /// Selects a topological face by `(body_id, face_index)`, replacing or appending to the active selection.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `body_id` or `face_index` does not exist.
    pub fn select_face(
        &mut self,
        body_id: u64,
        face_index: u32,
        append: bool,
    ) -> Result<(), AppError> {
        let fid = self.resolve_face_id(body_id, face_index)?;
        if !append {
            self.scene.selection.selected_bodies.clear();
            self.scene.selection.selected_faces.clear();
            self.scene.selection.selected_edges.clear();
        }
        self.scene
            .selection
            .selected_faces
            .insert((BodyId(body_id), fid));
        self.selection_label = self.format_selection_summary_label();
        self.refresh_gizmo_handles();
        self.bump_scene_revision();
        #[cfg(not(target_arch = "wasm32"))]
        self.sync_live_axp_engine();
        Ok(())
    }

    /// Selects a topological edge by `(body_id, edge_index)`, replacing or appending to the active selection.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `body_id` or `edge_index` does not exist.
    pub fn select_edge(
        &mut self,
        body_id: u64,
        edge_index: u32,
        append: bool,
    ) -> Result<(), AppError> {
        let eid = self.resolve_edge_id(body_id, edge_index)?;
        if !append {
            self.scene.selection.selected_bodies.clear();
            self.scene.selection.selected_faces.clear();
            self.scene.selection.selected_edges.clear();
        }
        self.scene
            .selection
            .selected_edges
            .insert((BodyId(body_id), eid));
        self.selection_label = self.format_selection_summary_label();
        self.refresh_gizmo_handles();
        self.bump_scene_revision();
        #[cfg(not(target_arch = "wasm32"))]
        self.sync_live_axp_engine();
        Ok(())
    }

    /// Clears all active body, face, and edge selections.
    pub fn clear_selection(&mut self) {
        self.scene.selection.selected_bodies.clear();
        self.scene.selection.selected_faces.clear();
        self.scene.selection.selected_edges.clear();
        self.inspector_dismissed = false;
        self.last_pick_hits.clear();
        self.last_pick_index = 0;
        self.selection_label = "0 selected".to_owned();
        self.refresh_gizmo_handles();
        self.bump_scene_revision();
        #[cfg(not(target_arch = "wasm32"))]
        self.sync_live_axp_engine();
    }

    /// Computes or returns the cached always-on mass-properties & measure status strip label.
    #[must_use]
    pub fn live_mass_props_label(&mut self) -> String {
        if let Some((res, _)) = self.active_measures.last() {
            return format!("Dist: {:.2} mm", res.min_distance_mm);
        }
        if let Some(ref cache) = self.mass_props_cache
            && cache.geometry_revision == self.geometry_revision
        {
            return cache.summary.clone();
        }
        let summary = if let Some(mp) = self.active_measure_mass_properties() {
            let vol_cm3 = mp.volume / 1000.0;
            let area_cm2 = mp.surface_area / 100.0;
            let mass_g = mp.mass * 1000.0;
            if vol_cm3 > 1e-6 {
                format!("Vol {vol_cm3:.2} cm³ · {mass_g:.1} g · {area_cm2:.1} cm²")
            } else {
                format!("Area {area_cm2:.1} cm² · Open Shell")
            }
        } else {
            let (vol_cm3, area_cm2, mass_g) = compute_scene_mass_props(&self.scene);
            if vol_cm3 > 1e-6 {
                format!("Vol {vol_cm3:.2} cm³ · {mass_g:.1} g · {area_cm2:.1} cm²")
            } else {
                "0.00 cm³ · 0.0 g".to_string()
            }
        };
        self.mass_props_cache = Some(MassPropsCache {
            geometry_revision: self.geometry_revision,
            summary: summary.clone(),
        });
        summary
    }

    pub(crate) fn resolve_edge_ptn_anchor(
        &self,
        bid: BodyId,
        eid: EdgeId,
        fallback_pt: [f64; 3],
    ) -> String {
        if let Some(eval) = self.last_eval.as_ref()
            && let Some(body) = eval.bodies.get(&bid)
            && let Some(pref) = body
                .history
                .iter()
                .rev()
                .find_map(|h| h.edge_result_ref(eid))
        {
            return format_persistent_ref_anchor(&pref);
        }
        if let Some(comp) = self.assembly_components.get(&bid)
            && let Some(pref) = comp
                .history
                .iter()
                .rev()
                .find_map(|h| h.edge_result_ref(eid))
        {
            return format_persistent_ref_anchor(&pref);
        }
        format!(
            "near:[{:.3} mm, {:.3} mm, {:.3} mm]",
            fallback_pt[0], fallback_pt[1], fallback_pt[2]
        )
    }

    pub(crate) fn body_solid_and_history(
        &self,
        bid: BodyId,
    ) -> Option<(&KernelSolid, &[cadr::brep::EvolutionHistory])> {
        if let Some(eval) = self.last_eval.as_ref()
            && let Some(body) = eval.bodies.get(&bid)
        {
            return Some((&body.solid, &body.history));
        }
        if let Some(comp) = self.assembly_components.get(&bid) {
            return Some((&comp.solid, &comp.history));
        }
        None
    }

    fn resolve_mate_frame_from_hits(&self, hits: &[PickHit]) -> Option<MatePickAnchor> {
        if let Some(fh) = hits
            .iter()
            .find(|h| matches!(h.entity, PickEntity::Face(_)))
            .copied()
            && let PickEntity::Face(fid) = fh.entity
        {
            let bid = fh.body_id;
            let anchor_str = self.resolve_face_ptn_anchor(bid, fid);
            if let Some((solid, history)) = self.body_solid_and_history(bid) {
                if let Some(ref raw_anchor) = anchor_str
                    && let Ok(entity_anchor) = parse_entity_anchor(raw_anchor, EntityKindDto::Face)
                    && let Ok(frame) = MateFrame::from_face_anchor(
                        solid,
                        history,
                        &entity_anchor,
                        FeatureId(bid.0),
                    )
                {
                    let label = format!("Body {} Face #{}", bid.0, fid.index());
                    return Some((bid.0, anchor_str, label, (frame.origin, frame.axis)));
                }
                if let Some(face) = solid.model.faces.get(fid)
                    && let Ok(sig) = cadr::brep::FaceSignature::from_model(&solid.model, fid)
                {
                    let (origin, axis) = match face.surface {
                        Surface::Cylinder { origin, axis, .. }
                        | Surface::Cone {
                            apex: origin, axis, ..
                        } => (origin, axis),
                        Surface::Sphere { center, axis, .. }
                        | Surface::Torus { center, axis, .. } => (center, axis),
                        _ => (sig.centroid, face.face_normal_at(0.0, 0.0)),
                    };
                    if let Ok(frame) = MateFrame::new(origin, axis) {
                        let label = format!("Body {} Face #{}", bid.0, fid.index());
                        return Some((bid.0, anchor_str, label, (frame.origin, frame.axis)));
                    }
                }
            }
        }
        if let Some(eh) = hits
            .iter()
            .find(|h| matches!(h.entity, PickEntity::Edge(_)))
            .copied()
            && let PickEntity::Edge(eid) = eh.entity
        {
            let bid = eh.body_id;
            if let Some((solid, _)) = self.body_solid_and_history(bid)
                && let Some(edge) = solid.model.edges.get(eid)
                && let (Some(vs), Some(ve)) = (
                    solid.model.vertices.get(edge.start),
                    solid.model.vertices.get(edge.end),
                )
            {
                let d = [
                    ve.point[0] - vs.point[0],
                    ve.point[1] - vs.point[1],
                    ve.point[2] - vs.point[2],
                ];
                if let Ok(frame) = MateFrame::new(vs.point, d) {
                    let anchor_str = self.resolve_edge_ptn_anchor(bid, eid, eh.point);
                    let label = format!("Body {} Edge #{}", bid.0, eid.index());
                    return Some((bid.0, Some(anchor_str), label, (frame.origin, frame.axis)));
                }
            }
        }
        None
    }

    fn resolve_face_collector_pair(
        &self,
        bid: BodyId,
        fid: FaceId,
        fallback_pt: [f64; 3],
    ) -> (String, String) {
        let anchor = self.resolve_face_ptn_anchor(bid, fid).unwrap_or_else(|| {
            format!(
                "near:[{:.3} mm, {:.3} mm, {:.3} mm]",
                fallback_pt[0], fallback_pt[1], fallback_pt[2]
            )
        });
        let label = format!("Body {} Face #{}", bid.0, fid.index());
        (anchor, label)
    }

    fn resolve_axis_from_hits(&self, hits: &[PickHit]) -> Option<([f64; 3], [f64; 3], String)> {
        let eval = self.last_eval.as_ref();
        for hit in hits {
            match hit.entity {
                PickEntity::Edge(eid) => {
                    if let Some(body) = eval.and_then(|e| e.bodies.get(&hit.body_id))
                        && let Some(edge) = body.solid.model.edges.get(eid)
                        && let (Some(vs), Some(ve)) = (
                            body.solid.model.vertices.get(edge.start),
                            body.solid.model.vertices.get(edge.end),
                        )
                    {
                        let d = [
                            ve.point[0] - vs.point[0],
                            ve.point[1] - vs.point[1],
                            ve.point[2] - vs.point[2],
                        ];
                        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                        if len > 1e-6 {
                            let dir = [d[0] / len, d[1] / len, d[2] / len];
                            let lbl = format!("Body {} Edge #{}", hit.body_id.0, eid.index());
                            return Some((vs.point, dir, lbl));
                        }
                    }
                }
                PickEntity::Face(fid) => {
                    if let Some(body) = eval.and_then(|e| e.bodies.get(&hit.body_id))
                        && let Some(face) = body.solid.model.faces.get(fid)
                    {
                        match face.surface {
                            Surface::Cylinder { origin, axis, .. } => {
                                let lbl = format!("Cyl Axis F#{}", fid.index());
                                return Some((origin, axis, lbl));
                            }
                            Surface::Plane { origin, normal, .. } => {
                                let lbl = format!("Normal F#{}", fid.index());
                                return Some((origin, normal, lbl));
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        None
    }

    fn resolve_plane_from_hits(&self, hits: &[PickHit]) -> Option<([f64; 3], [f64; 3], String)> {
        let eval = self.last_eval.as_ref();
        for hit in hits {
            if let PickEntity::Face(fid) = hit.entity
                && let Some(body) = eval.and_then(|e| e.bodies.get(&hit.body_id))
                && let Some(face) = body.solid.model.faces.get(fid)
                && let Surface::Plane { origin, normal, .. } = face.surface
            {
                let lbl = format!("Body {} Face #{}", hit.body_id.0, fid.index());
                return Some((origin, normal, lbl));
            }
        }
        None
    }

    pub(crate) fn apply_part_collector_hits(
        &mut self,
        target: PartCollectorTarget,
        hits: &[PickHit],
    ) -> bool {
        let Some(&first) = hits.first() else {
            return false;
        };
        let face_hit = hits
            .iter()
            .find(|h| matches!(h.entity, PickEntity::Face(_)))
            .copied();
        let edge_hit = hits
            .iter()
            .find(|h| matches!(h.entity, PickEntity::Edge(_)))
            .copied();
        let vertex_hit = hits
            .iter()
            .find(|h| matches!(h.entity, PickEntity::Vertex(_)))
            .copied();
        let axis_picked = self.resolve_axis_from_hits(hits);
        let plane_picked = self.resolve_plane_from_hits(hits);

        match target {
            PartCollectorTarget::TargetBody => {
                if let InspectorPanel::FeatureBuilder(ref mut fb) = self.inspector {
                    fb.target_body_id = Some(first.body_id.0);
                    return true;
                }
                if let InspectorPanel::ToolSetup(ref mut setup) = self.inspector {
                    setup.source_body_id = Some(first.body_id.0);
                    setup.source_body_label = format!("Body {}", first.body_id.0);
                    return true;
                }
                false
            }
            PartCollectorTarget::BuilderFace => {
                let (bid, fid, pt) = match face_hit {
                    Some(fh) => match fh.entity {
                        PickEntity::Face(fid) => (fh.body_id, fid, fh.point),
                        _ => return false,
                    },
                    None => return false,
                };
                let (anchor, label) = self.resolve_face_collector_pair(bid, fid, pt);
                if let InspectorPanel::FeatureBuilder(ref mut fb) = self.inspector {
                    fb.target_face_anchor = Some(anchor);
                    fb.target_face_label = label;
                    if matches!(fb.kind, super::FeatureBuilderKind::Hole) {
                        fb.target_vertex_point = Some(pt);
                        fb.target_vertex_label =
                            format!("[{:.1}, {:.1}, {:.1}]", pt[0], pt[1], pt[2]);
                    }
                    return true;
                }
                false
            }
            PartCollectorTarget::BuilderFaces => {
                let (bid, fid, pt) = match face_hit {
                    Some(fh) => match fh.entity {
                        PickEntity::Face(fid) => (fh.body_id, fid, fh.point),
                        _ => return false,
                    },
                    None => return false,
                };
                let (anchor, label) = self.resolve_face_collector_pair(bid, fid, pt);
                if let InspectorPanel::FeatureBuilder(ref mut fb) = self.inspector {
                    if !fb.target_faces.iter().any(|(a, _)| a == &anchor) {
                        fb.target_faces.push((anchor, label));
                    }
                    return true;
                }
                false
            }
            PartCollectorTarget::BuilderPoint => {
                let pt = vertex_hit.unwrap_or(first).point;
                if let InspectorPanel::FeatureBuilder(ref mut fb) = self.inspector {
                    fb.target_vertex_point = Some(pt);
                    fb.target_vertex_label = format!("[{:.2}, {:.2}, {:.2}]", pt[0], pt[1], pt[2]);
                    return true;
                }
                false
            }
            PartCollectorTarget::BuilderEdges => {
                let Some(eh) = edge_hit else {
                    return false;
                };
                let PickEntity::Edge(eid) = eh.entity else {
                    return false;
                };
                let anchor = self.resolve_edge_ptn_anchor(eh.body_id, eid, eh.point);
                let label = format!("Body {} Edge #{}", eh.body_id.0, eid.index());
                if let InspectorPanel::FeatureBuilder(ref mut fb) = self.inspector {
                    if !fb.target_edges.iter().any(|(a, _)| a == &anchor) {
                        fb.target_edges.push((anchor, label));
                    }
                    fb.edge_mode = "selected".to_string();
                    return true;
                }
                false
            }
            PartCollectorTarget::BuilderAxis => {
                let Some(ax) = axis_picked else {
                    return false;
                };
                if let InspectorPanel::FeatureBuilder(ref mut fb) = self.inspector {
                    fb.axis_ref = Some(ax);
                    return true;
                }
                false
            }
            PartCollectorTarget::ToolAxis => {
                let Some(ax) = axis_picked else {
                    return false;
                };
                if let InspectorPanel::ToolSetup(ref mut setup) = self.inspector {
                    setup.axis_ref = Some(ax);
                    return true;
                }
                false
            }
            PartCollectorTarget::ToolAxis2 => {
                let Some(ax) = axis_picked else {
                    return false;
                };
                if let InspectorPanel::ToolSetup(ref mut setup) = self.inspector {
                    setup.axis2_ref = Some(ax);
                    return true;
                }
                false
            }
            PartCollectorTarget::ToolPlane => {
                let Some(pl) = plane_picked else {
                    return false;
                };
                if let InspectorPanel::ToolSetup(ref mut setup) = self.inspector {
                    setup.plane_ref = Some(pl);
                    return true;
                }
                false
            }
            PartCollectorTarget::ToolFace => {
                let Some(fh) = face_hit else {
                    return false;
                };
                let PickEntity::Face(fid) = fh.entity else {
                    return false;
                };
                let (anchor, label) = self.resolve_face_collector_pair(fh.body_id, fid, fh.point);
                if let InspectorPanel::ToolSetup(ref mut setup) = self.inspector {
                    setup.face_anchor = Some(anchor);
                    setup.face_label = label;
                    setup.point_mm = Some(fh.point);
                    if matches!(
                        setup.kind,
                        super::ToolSetupKind::SurfaceExtend
                            | super::ToolSetupKind::SurfaceThicken
                            | super::ToolSetupKind::SurfaceOffset
                            | super::ToolSetupKind::SurfaceTrim
                    ) {
                        setup.source_body_id = Some(fh.body_id.0);
                        setup.source_body_label = format!("Body {}", fh.body_id.0);
                    }
                    return true;
                }
                false
            }
            PartCollectorTarget::ToolFace2 => {
                let Some(fh) = face_hit else {
                    return false;
                };
                let PickEntity::Face(fid) = fh.entity else {
                    return false;
                };
                let (anchor, label) = self.resolve_face_collector_pair(fh.body_id, fid, fh.point);
                if let InspectorPanel::ToolSetup(ref mut setup) = self.inspector {
                    setup.face2_anchor = Some(anchor);
                    setup.face2_label = label;
                    setup.tool_body2_id = Some(fh.body_id.0);
                    return true;
                }
                false
            }
            PartCollectorTarget::ToolBody2 => {
                if let InspectorPanel::ToolSetup(ref mut setup) = self.inspector {
                    setup.tool_body2_id = Some(first.body_id.0);
                    return true;
                }
                false
            }
            PartCollectorTarget::ToolEdges => {
                let Some(eh) = edge_hit else {
                    return false;
                };
                let PickEntity::Edge(eid) = eh.entity else {
                    return false;
                };
                let anchor = self.resolve_edge_ptn_anchor(eh.body_id, eid, eh.point);
                let label = format!("Body {} Edge #{}", eh.body_id.0, eid.index());
                if let InspectorPanel::ToolSetup(ref mut setup) = self.inspector {
                    if !setup
                        .surface_edges
                        .iter()
                        .any(|(bid, a, _)| *bid == eh.body_id.0 && a == &anchor)
                    {
                        setup.surface_edges.push((eh.body_id.0, anchor, label));
                    }
                    return true;
                }
                false
            }
            PartCollectorTarget::ToolEdge => {
                let Some(eh) = edge_hit else {
                    return false;
                };
                let PickEntity::Edge(eid) = eh.entity else {
                    return false;
                };
                let mid_pt = self
                    .body_solid_and_history(eh.body_id)
                    .and_then(|(solid, _)| {
                        let edge = solid.model.edges.get(eid)?;
                        let (t0, t1) = edge.t_range;
                        edge.curve.try_eval(0.5 * (t0 + t1)).ok()
                    })
                    .unwrap_or(eh.point);
                let anchor = self.resolve_edge_ptn_anchor(eh.body_id, eid, mid_pt);
                let resolved_side = self.resolve_sheet_edge_from_point(eh.body_id, mid_pt);
                let label = format!(
                    "Body {} Edge #{} ({resolved_side})",
                    eh.body_id.0,
                    eid.index()
                );
                if let InspectorPanel::ToolSetup(ref mut setup) = self.inspector {
                    setup.tool_edge = Some((eh.body_id.0, anchor, label, mid_pt));
                    if matches!(
                        setup.kind,
                        super::ToolSetupKind::SheetEdgeFlange
                            | super::ToolSetupKind::SheetHem
                            | super::ToolSetupKind::SheetJog
                    ) {
                        setup.source_body_id = Some(eh.body_id.0);
                        setup.source_body_label = format!("Body {}", eh.body_id.0);
                        setup.mode = resolved_side.to_string();
                    }
                    return true;
                }
                false
            }
            PartCollectorTarget::ToolEdge2 => {
                let Some(eh) = edge_hit else {
                    return false;
                };
                let PickEntity::Edge(eid) = eh.entity else {
                    return false;
                };
                let anchor = self.resolve_edge_ptn_anchor(eh.body_id, eid, eh.point);
                let label = format!("Body {} Edge #{}", eh.body_id.0, eid.index());
                if let InspectorPanel::ToolSetup(ref mut setup) = self.inspector {
                    setup.tool_edge2 = Some((eh.body_id.0, anchor, label));
                    return true;
                }
                false
            }
            PartCollectorTarget::MateFrameA => {
                let Some((bid, anchor, label, frame)) = self.resolve_mate_frame_from_hits(hits)
                else {
                    return false;
                };
                if let InspectorPanel::ToolSetup(ref mut setup) = self.inspector {
                    setup.mate_body_a = Some(bid);
                    setup.mate_anchor_a = anchor;
                    setup.mate_label_a = label;
                    setup.mate_frame_a = Some(frame);
                    return true;
                }
                false
            }
            PartCollectorTarget::MateFrameB => {
                let Some((bid, anchor, label, frame)) = self.resolve_mate_frame_from_hits(hits)
                else {
                    return false;
                };
                if let InspectorPanel::ToolSetup(ref mut setup) = self.inspector {
                    setup.mate_body_b = Some(bid);
                    setup.mate_anchor_b = anchor;
                    setup.mate_label_b = label;
                    setup.mate_frame_b = Some(frame);
                    return true;
                }
                false
            }
        }
    }
}
