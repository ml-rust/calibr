//! Core `StudioState` plumbing: revisions, sheets, ids, and palette toggling.

use std::collections::BTreeSet;

use calibr::model::{BodyId, CstItem, FeatureId};
use calibr::view::{OrbitCamera, ProjectionMode, ShadingMode, StandardView, ThemeMode};
#[cfg(not(target_arch = "wasm32"))]
use calibr_axp::{ActivityPhase, ActorKind};

use super::{
    InspectorPanel, StudioState, WorkspaceMode, WorkspaceProfile, palette_items_for_profile,
};
use crate::error::AppError;

impl StudioState {
    /// Publishes an `ActivityEvent` onto the in-process [`ActivityBus`](calibr_axp::ActivityBus).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn publish_activity(&self, actor: ActorKind, phase: ActivityPhase, detail: Option<String>) {
        let _ = self.activity_bus.publish(actor, phase, detail);
    }

    /// Synchronizes the semantic UI tree and studio automation state onto `activity_bus`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn sync_automation(&self) {
        if !self.automation_enabled {
            return;
        }
        crate::automation::sync_automation_snapshots(self, None);
    }

    /// Bumps the monotonic viewport scene revision so the custom widget repaints.
    pub fn bump_scene_revision(&mut self) {
        self.scene_revision = self.scene_revision.saturating_add(1);
    }

    /// Bumps the geometry revision (invalidating cached `SceneBvh`, mass properties, and FEA mesh wireframe) and scene revision.
    pub fn bump_geometry_revision(&mut self) {
        self.geometry_revision = self.geometry_revision.saturating_add(1);
        self.bvh_cache = None;
        self.mass_props_cache = None;
        if !self.sim_mesh_wireframe_lines.is_empty() {
            self.sim_mesh_wireframe_lines.clear();
            self.sketch_revision = self.sketch_revision.saturating_add(1);
        }
        self.bump_scene_revision();
    }

    /// Bumps the sketch/overlay revision and scene revision.
    pub fn bump_sketch_revision(&mut self) {
        self.sketch_revision = self.sketch_revision.saturating_add(1);
        self.bump_scene_revision();
    }

    /// Returns the total number of times `SceneBvh` has been rebuilt (diagnostic/test counter).
    #[must_use]
    pub const fn bvh_build_count(&self) -> u64 {
        self.bvh_build_count
    }

    /// Returns the total number of times render meshes have been rebuilt (diagnostic/test counter).
    #[must_use]
    pub const fn mesh_rebuild_count(&self) -> u64 {
        self.mesh_rebuild_count
    }

    /// Returns `true` when unsaved edits exist in the active document history.
    #[must_use]
    pub const fn is_dirty(&self) -> bool {
        self.history.dirty
    }

    /// Updates cached viewport pixel dimensions.
    pub fn set_viewport_size(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.viewport_size = (width, height);
        }
    }

    /// Orbits the active 3D camera by pixel deltas `(dx, dy)` without rebuilding any meshes.
    pub fn orbit_by(&mut self, dx: f64, dy: f64) {
        let scale = 0.008;
        self.scene.camera.orbit(dx * scale, dy * scale);
        self.bump_scene_revision();
    }

    /// Pans the active 3D camera by pixel deltas `(dx, dy)` so geometry tracks the pointer 1:1.
    pub fn pan_by(&mut self, dx: f64, dy: f64) {
        let h = f64::from(self.viewport_size.1.max(1));
        self.scene.camera.pan(dx / h, dy / h);
        self.bump_scene_revision();
    }

    /// Zooms the active 3D camera toward normalized cursor coordinates `(ndc_x, ndc_y)`.
    ///
    /// Positive `delta_y` zooms out (`factor > 1.0`), negative `delta_y` zooms in (`factor < 1.0`),
    /// and zero / non-finite deltas are ignored.
    pub fn zoom_by(&mut self, delta_y: f64, ndc_x: f64, ndc_y: f64) {
        if !delta_y.is_finite() || delta_y.abs() <= f64::EPSILON {
            return;
        }
        let factor = if delta_y > 0.0 { 1.12 } else { 1.0 / 1.12 };
        self.scene.camera.zoom_toward_cursor(ndc_x, ndc_y, factor);
        self.bump_scene_revision();
    }

    /// Zooms the active 3D camera from a native `winit`/`dioxus-native` wheel delta where
    /// positive `wheel_delta_y` is scroll-up (zoom in by default, reversed when
    /// `invert_scroll_zoom` is enabled).
    pub fn zoom_wheel(&mut self, wheel_delta_y: f64, ndc_x: f64, ndc_y: f64) {
        let signed = if self.invert_scroll_zoom {
            wheel_delta_y
        } else {
            -wheel_delta_y
        };
        self.zoom_by(signed, ndc_x, ndc_y);
    }

    /// Fits all visible bodies into the active viewport without rebuilding meshes.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::View`] if camera fitting fails.
    pub fn fit_all(&mut self) -> Result<(), AppError> {
        let aspect =
            f64::from(self.viewport_size.0.max(1)) / f64::from(self.viewport_size.1.max(1));
        self.scene.fit_all(aspect)?;
        self.bump_scene_revision();
        Ok(())
    }

    /// Snaps the camera to a standard orthogonal or isometric view without rebuilding meshes.
    pub fn snap_view(&mut self, view: StandardView) {
        let bbox = self.scene.bounding_box();
        self.scene.camera.snap_view(view, bbox);
        self.bump_scene_revision();
    }

    /// Toggles between Perspective and Orthographic projection.
    pub fn toggle_projection(&mut self) {
        self.scene.camera.projection = match self.scene.camera.projection {
            ProjectionMode::Perspective => ProjectionMode::Orthographic,
            ProjectionMode::Orthographic => ProjectionMode::Perspective,
        };
        self.bump_scene_revision();
    }

    /// Switches viewport shading mode and closes the shading dropdown.
    pub fn set_shading_mode(&mut self, mode: ShadingMode) {
        self.scene.shading = mode;
        self.active_mode_pill_open = false;
        self.bump_scene_revision();
    }

    /// Applies a resolved [`ThemeMode`] across UI, 3D viewport, and exploded-view witness lines.
    pub fn apply_resolved_theme(&mut self, mode: ThemeMode) {
        if self.theme == mode && self.scene.theme == mode {
            return;
        }
        self.theme = mode;
        self.scene.theme = mode;
        if self.exploded_view {
            let trail_color = self.explode_trail_color();
            for line in &mut self.witness_lines {
                line.2 = trail_color;
            }
        }
        self.bump_scene_revision();
    }

    /// Updates and persists the user's [`ThemePreference`](crate::settings::ThemePreference),
    /// resolving `System` against `system_theme` or [`detect_os_theme_hint`](crate::settings::detect_os_theme_hint).
    pub fn set_theme_preference(
        &mut self,
        pref: crate::settings::ThemePreference,
        system_theme: Option<ThemeMode>,
    ) -> ThemeMode {
        self.copilot.settings.studio.theme = pref;
        let resolved = pref.resolve(system_theme.or_else(crate::settings::detect_os_theme_hint));
        self.apply_resolved_theme(resolved);
        self.toast = Some((false, format!("Theme: {}", pref.label())));
        #[cfg(all(not(target_arch = "wasm32"), not(test)))]
        if !self.automation_enabled {
            let _ = self.copilot.settings.save_default();
        }
        resolved
    }

    /// Toggles Dark / Light theme across UI and 3D viewport, persisting the explicit choice.
    pub fn toggle_theme(&mut self) {
        let next = match self.theme {
            ThemeMode::Dark => ThemeMode::Light,
            ThemeMode::Light => ThemeMode::Dark,
        };
        self.copilot.settings.studio.theme = match next {
            ThemeMode::Dark => crate::settings::ThemePreference::Dark,
            ThemeMode::Light => crate::settings::ThemePreference::Light,
        };
        self.apply_resolved_theme(next);
        #[cfg(all(not(target_arch = "wasm32"), not(test)))]
        if !self.automation_enabled {
            let _ = self.copilot.settings.save_default();
        }
    }

    /// Toggles the expanded/collapsed state of a body node in the Left Dock feature tree.
    pub fn toggle_body_expanded(&mut self, body_id: u64) {
        if !self.collapsed_bodies.remove(&body_id) {
            self.collapsed_bodies.insert(body_id);
        }
    }

    /// Toggles Zen mode (`>= 94%` viewport area).
    pub fn toggle_zen_mode(&mut self) {
        self.zen_mode = !self.zen_mode;
        self.bump_scene_revision();
    }

    /// Restores a 3D perspective isometric camera and fits visible bodies when present.
    pub(super) fn restore_3d_camera(&mut self) {
        if self.scene.bodies.is_empty() {
            self.scene.camera = OrbitCamera::default();
            self.snap_view(StandardView::Isometric);
        } else {
            self.scene.camera.projection = ProjectionMode::Perspective;
            self.snap_view(StandardView::Isometric);
            let _ = self.fit_all();
        }
        self.bump_scene_revision();
    }

    /// Frames a comfortable centered top-down orthographic view for a blank 2D sketch canvas.
    pub(super) fn frame_blank_sketch_camera(&mut self) {
        self.scene.camera.projection = ProjectionMode::Orthographic;
        self.scene.camera.target = [30.0, 20.0, 0.0];
        self.scene.camera.eye = [30.0, 20.0, 160.0];
        self.scene.camera.up = [0.0, 1.0, 0.0];
        self.scene.camera.ortho_half_height = 55.0;
        self.scene.camera.near = 0.1;
        self.scene.camera.far = 10_000.0;
        self.bump_scene_revision();
    }

    /// Clears `InspectorPanel::SimSetup` and simulation overlay arrows when leaving `Sim`.
    pub(super) fn clear_sim_ui_on_workspace_switch(
        &mut self,
        prev_workspace: WorkspaceMode,
        next_workspace: WorkspaceMode,
    ) {
        if next_workspace == WorkspaceMode::Sim {
            return;
        }
        let had_sim_setup = self.inspector == InspectorPanel::SimSetup;
        if had_sim_setup {
            self.inspector = InspectorPanel::Hidden;
        }
        if prev_workspace == WorkspaceMode::Sim || had_sim_setup {
            self.overlay_3d_lines.clear();
            self.sim_mesh_wireframe_lines.clear();
            self.colored_callouts.clear();
            self.bump_sketch_revision();
        }
    }

    /// Switches active workspace mode (`Part`, `Surface`, `Sketch`, `Assembly`, `Drawing`, `SheetMetal`, `Sim`, `Inspect`, `Render`).
    pub fn set_workspace(&mut self, mode: WorkspaceMode) {
        let prev_workspace = self.workspace;
        if mode != WorkspaceMode::Assembly
            && (self.exploded_view || self.inspector == InspectorPanel::ExplodedView)
        {
            self.close_explode_panel();
        }
        self.clear_sim_ui_on_workspace_switch(prev_workspace, mode);
        self.workspace = mode;
        self.active_tool = None;
        if mode == WorkspaceMode::Sketch {
            if self.active_sketch.is_none() {
                let _ = self.ensure_active_sketch();
                self.refresh_sketch_dof();
            }
            if self.scene.bodies.is_empty()
                && self
                    .active_sketch
                    .as_ref()
                    .is_none_or(|(sk, _)| sk.segments.is_empty())
            {
                self.frame_blank_sketch_camera();
            }
        } else if prev_workspace == WorkspaceMode::Sketch
            && matches!(
                mode,
                WorkspaceMode::Part
                    | WorkspaceMode::Surface
                    | WorkspaceMode::Assembly
                    | WorkspaceMode::SheetMetal
                    | WorkspaceMode::Sim
                    | WorkspaceMode::Inspect
                    | WorkspaceMode::Render
            )
        {
            self.restore_3d_camera();
        }
        if mode == WorkspaceMode::Drawing {
            if self.scene.drawing_sheet.is_none() && !self.history.doc.features().is_empty() {
                let _ = self.rebuild_drawing_sheet(false, true, true);
            } else if self.scene.drawing_sheet.is_some() {
                self.bump_scene_revision();
            }
        } else if prev_workspace == WorkspaceMode::Drawing {
            self.bump_scene_revision();
        }
        if mode == WorkspaceMode::Render {
            self.inspector = InspectorPanel::RenderStudio;
            self.scene.shading = ShadingMode::RealisticPbr;
            self.bump_scene_revision();
        }
    }

    /// Switches active [`WorkspaceProfile`], updates default [`NavPreset`](calibr::view::NavPreset), and refreshes command ranking.
    pub fn set_profile(&mut self, profile: WorkspaceProfile) {
        self.active_profile = profile;
        self.nav_preset = profile.default_nav_preset();
        self.active_tool = None;
        if let Some((ref query, ref mut items)) = self.command_palette {
            let ranked = palette_items_for_profile(profile);
            if query.is_empty() {
                *items = ranked;
            } else {
                let q = query.to_ascii_lowercase();
                *items = ranked
                    .into_iter()
                    .filter(|(label, _, _)| label.to_ascii_lowercase().contains(&q))
                    .collect();
            }
        }
        self.toast = Some((
            false,
            format!(
                "Profile: {} · Nav: {}",
                profile.label(),
                self.nav_preset.label()
            ),
        ));
    }

    /// Cycles to the next [`WorkspaceProfile`] in canonical selector order.
    pub fn cycle_profile(&mut self) {
        self.set_profile(self.active_profile.next());
    }

    /// Toggles `F3` object snap state and returns the new value.
    pub fn toggle_osnap(&mut self) -> bool {
        self.osnap_enabled = !self.osnap_enabled;
        self.toast = Some((
            false,
            if self.osnap_enabled {
                "OSNAP enabled (F3)".to_string()
            } else {
                "OSNAP disabled (F3)".to_string()
            },
        ));
        self.osnap_enabled
    }

    /// Toggles `F8` orthogonal lock state and returns the new value.
    pub fn toggle_ortho(&mut self) -> bool {
        self.ortho_enabled = !self.ortho_enabled;
        self.toast = Some((
            false,
            if self.ortho_enabled {
                "ORTHO enabled (F8)".to_string()
            } else {
                "ORTHO disabled (F8)".to_string()
            },
        ));
        self.ortho_enabled
    }

    /// Returns `true` when the compact bottom 2D command bar is visible.
    #[must_use]
    pub const fn is_drafting_bar_visible(&self) -> bool {
        !self.zen_mode
            && !matches!(self.workspace, WorkspaceMode::Drawing)
            && (matches!(self.active_profile, WorkspaceProfile::Drafting2d)
                || matches!(self.workspace, WorkspaceMode::Sketch))
    }

    pub(super) fn next_feature_id(&self) -> FeatureId {
        let max_doc = self
            .history
            .doc
            .items()
            .iter()
            .filter_map(|item| match item {
                CstItem::Feature(f) => Some(f.id.0),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let max_ui = self.features.iter().map(|f| f.id).max().unwrap_or(0);
        FeatureId(max_doc.max(max_ui).saturating_add(1))
    }

    pub(super) fn next_body_id(&self) -> BodyId {
        let max_doc = self
            .history
            .doc
            .items()
            .iter()
            .filter_map(|item| match item {
                CstItem::Body(b) => Some(b.id.0),
                CstItem::Feature(f) => f.body.map(|b| b.0),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let max_scene = self.scene.bodies.keys().map(|b| b.0).max().unwrap_or(0);
        let max_ui = self.bodies.iter().map(|b| b.id).max().unwrap_or(0);
        BodyId(max_doc.max(max_scene).max(max_ui).saturating_add(1))
    }

    pub(super) fn active_body_id(&self) -> BodyId {
        self.scene
            .selection
            .selected_bodies
            .iter()
            .next()
            .copied()
            .or_else(|| {
                self.scene
                    .selection
                    .selected_faces
                    .iter()
                    .next()
                    .map(|&(b, _)| b)
            })
            .or_else(|| self.bodies.first().map(|b| BodyId(b.id)))
            .or_else(|| self.scene.bodies.keys().next().copied())
            .unwrap_or(BodyId(1))
    }

    pub(super) fn latest_feature_id_for_body(&self, body: BodyId) -> Option<FeatureId> {
        self.history
            .doc
            .features()
            .into_iter()
            .rev()
            .find(|f| f.body.unwrap_or(BodyId(1)) == body)
            .map(|f| f.id)
    }

    pub(super) fn doc_body_ids(&self) -> Vec<BodyId> {
        let mut ids: BTreeSet<BodyId> = self.scene.bodies.keys().copied().collect();
        if ids.is_empty() {
            for f in self.history.doc.features() {
                if let Some(b) = f.body {
                    ids.insert(b);
                }
            }
        }
        if ids.is_empty() {
            ids.insert(BodyId(1));
        }
        ids.into_iter().collect()
    }

    /// Toggles the `Ctrl+K` command palette overlay with commands prioritized for `active_profile`.
    pub fn toggle_command_palette(&mut self) {
        if self.command_palette.is_some() {
            self.command_palette = None;
        } else {
            self.command_palette = Some((
                String::new(),
                palette_items_for_profile(self.active_profile),
            ));
        }
    }

    /// Dismisses transient overlays (command palette, dropdowns, modals, context menu, HUD)
    /// and aborts any active gizmo drag with zero CST mutation.
    pub fn dismiss_overlays(&mut self) {
        let had_modal_or_transient = self.active_gizmo_drag.is_some()
            || self.sketch_draw_anchor.is_some()
            || !self.sketch_scribble_points.is_empty()
            || self.command_palette.is_some()
            || self.active_mode_pill_open
            || self.nav_menu_open
            || self.tooltip.is_some()
            || self.cascade_dialog.is_some()
            || self.toast.is_some()
            || self.context_menu.is_some()
            || self.dim_hud.is_some()
            || self.file_prompt.is_some()
            || self.dirty_close_prompt
            || self.show_start_hub
            || matches!(self.inspector, InspectorPanel::ExportModal { .. })
            || self.copilot.mention_picker_open
            || self.sidebar_drag_item.is_some();

        let _ = self.cancel_gizmo_drag();
        self.sketch_draw_anchor = None;
        self.sketch_hover_point = None;
        self.sketch_scribble_points.clear();
        self.command_palette = None;
        self.active_mode_pill_open = false;
        self.nav_menu_open = false;
        self.tooltip = None;
        self.cascade_dialog = None;
        self.toast = None;
        self.context_menu = None;
        self.dim_hud = None;
        self.file_prompt = None;
        self.dirty_close_prompt = false;
        self.show_start_hub = false;
        self.copilot.mention_picker_open = false;
        self.sidebar_drag_item = None;
        self.text_input_focused = false;
        if matches!(self.inspector, InspectorPanel::ExportModal { .. }) {
            self.inspector = InspectorPanel::Hidden;
        }
        if !had_modal_or_transient && self.inspector == InspectorPanel::ExplodedView {
            self.close_explode_panel();
        } else if !had_modal_or_transient
            && matches!(self.inspector, InspectorPanel::FeatureBuilder(_))
        {
            self.close_feature_builder();
        } else if !had_modal_or_transient && self.copilot.open {
            self.copilot.open = false;
            self.copilot.popup.open = false;
            self.copilot.settings.copilot_popup = self.copilot.popup;
        }
    }

    /// Computes the world-space axis-aligned bounding box of `body_id` from its tessellated mesh.
    #[must_use]
    pub(super) fn body_bounding_box(&self, body_id: BodyId) -> Option<([f64; 3], [f64; 3])> {
        let body = self.scene.bodies.get(&body_id)?;
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        let mut any = false;
        for &p in &body.mesh.welded_positions {
            any = true;
            for k in 0..3 {
                bmin[k] = bmin[k].min(p[k]);
                bmax[k] = bmax[k].max(p[k]);
            }
        }
        if any && bmin[0].is_finite() && bmax[0].is_finite() {
            Some((bmin, bmax))
        } else {
            None
        }
    }

    /// Sets the Studio UI interface size percentage (snapped to a supported preset),
    /// syncing persisted settings when interactive.
    pub fn set_ui_zoom_percent(&mut self, percent: u16) -> u16 {
        let normalized = crate::settings::normalize_ui_zoom_percent(percent);
        self.ui_zoom_percent = normalized;
        self.copilot.settings.studio.ui_zoom_percent = normalized;
        self.toast = Some((false, format!("Interface size: {normalized}%")));
        #[cfg(not(target_arch = "wasm32"))]
        if !self.automation_enabled {
            let _ = self.copilot.settings.save_default();
        }
        normalized
    }

    /// Cycles the Studio UI interface size through `90% -> 100% -> 110% -> 125% -> 90%`.
    pub fn cycle_ui_zoom_percent(&mut self) -> u16 {
        let next = crate::settings::next_ui_zoom_percent(self.ui_zoom_percent);
        self.set_ui_zoom_percent(next)
    }

    /// Updates scroll-wheel zoom inversion and persists the preference when interactive.
    pub fn set_invert_scroll_zoom(&mut self, invert: bool) -> bool {
        self.invert_scroll_zoom = invert;
        self.copilot.settings.studio.invert_scroll_zoom = invert;
        self.toast = Some((
            false,
            if invert {
                "Scroll zoom: Inverted".to_string()
            } else {
                "Scroll zoom: Standard".to_string()
            },
        ));
        #[cfg(not(target_arch = "wasm32"))]
        if !self.automation_enabled {
            let _ = self.copilot.settings.save_default();
        }
        invert
    }
}
