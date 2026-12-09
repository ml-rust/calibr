//! `StudioState` picking and BVH caching.

use std::sync::Arc;

use calibr::view::{HoverState, PickEntity, PickHit, ProjectionMode, SceneBvh};

use super::{InspectorPanel, MassPropsCache, StudioState};
use crate::document::compute_scene_mass_props;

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
        let h = f64::from(self.viewport_size.1.max(1));
        let half_h = 0.5 * h;
        let world_tol = match self.scene.camera.projection {
            ProjectionMode::Perspective => {
                let dx = self.scene.camera.target[0] - self.scene.camera.eye[0];
                let dy = self.scene.camera.target[1] - self.scene.camera.eye[1];
                let dz = self.scene.camera.target[2] - self.scene.camera.eye[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-3);
                dist * (self.scene.camera.fov_y * 0.5).tan() * (px / half_h)
            }
            ProjectionMode::Orthographic => self.scene.camera.ortho_half_height * (px / half_h),
        };
        world_tol.max(1e-4)
    }

    pub(super) fn ray_for_pixel(&self, px: f64, py: f64) -> ([f64; 3], [f64; 3]) {
        let w = f64::from(self.viewport_size.0.max(1));
        let h = f64::from(self.viewport_size.1.max(1));
        let ndc_x = (px / w) * 2.0 - 1.0;
        let ndc_y = 1.0 - (py / h) * 2.0;
        let aspect = w / h;
        self.scene.camera.screen_ray(ndc_x, ndc_y, aspect)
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
            if self.inspector == InspectorPanel::ExplodedView {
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
        let (origin, dir) = self.ray_for_pixel(px, py);
        let edge_tol = self.pixel_pick_tolerance(6.0);
        let vert_tol = self.pixel_pick_tolerance(9.0);
        let bvh = self.cached_bvh();
        let hits = bvh.pick_ray(origin, dir, edge_tol, vert_tol);

        let next_hover = if let Some(hit) = hits.first() {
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
        };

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
