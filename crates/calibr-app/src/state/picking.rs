//! `StudioState` picking and BVH caching.

use std::sync::Arc;

use cadr::brep::{EdgeId, FaceId};
use calibr::model::BodyId;
use calibr::view::{HoverState, OrbitCamera, PickEntity, PickHit, ProjectionMode, SceneBvh};

use super::{InspectorPanel, MassPropsCache, SimCollectorTarget, StudioState};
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
            if let Some(target) = self.active_sim_collector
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
            self.selection_label = "0 selected".to_string();
        }
        self.refresh_gizmo_handles();
        self.bump_scene_revision();
    }

    /// Performs cached SAH BVH hover picking at viewport pixel `(px, py)` and repaints only when hover changes.
    pub fn hover_at(&mut self, px: f64, py: f64) {
        let bvh = self.cached_bvh();
        let next_hover = hover_pick_with_bvh(&bvh, &self.scene.camera, self.viewport_size, px, py);
        if self.scene.hover != next_hover {
            self.scene.hover = next_hover;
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
        }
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
        let (vol_cm3, area_cm2, mass_g) = compute_scene_mass_props(&self.scene);
        let summary = if vol_cm3 > 1e-6 {
            format!("Vol {vol_cm3:.2} cm³ · {mass_g:.1} g · {area_cm2:.1} cm²")
        } else {
            "0.00 cm³ · 0.0 g".to_string()
        };
        self.mass_props_cache = Some(MassPropsCache {
            geometry_revision: self.geometry_revision,
            summary: summary.clone(),
        });
        summary
    }
}
