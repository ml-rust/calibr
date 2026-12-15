//! Core `StudioState` plumbing: revisions, sheets, ids, and palette toggling.

use std::collections::{BTreeMap, BTreeSet};

use calibr::model::{BodyId, CstItem, FeatureId};
use calibr::view::{NavPreset, OrbitCamera, ProjectionMode, ShadingMode, StandardView, ThemeMode};
#[cfg(not(target_arch = "wasm32"))]
use calibr_axp::{ActivityPhase, ActorKind};

use super::{
    DocumentSessionSnapshot, DocumentTabEntry, DocumentTabSummary, InspectorPanel,
    PendingCloseAction, SketchSessionState, StudioState, WorkspaceMode, WorkspaceProfile,
    palette_items_for_profile,
};
use crate::document::CommandHistory;
use crate::error::AppError;

pub(crate) fn orbit_camera_by(camera: &mut OrbitCamera, dx: f64, dy: f64) {
    let scale = 0.008;
    camera.orbit(dx * scale, dy * scale);
}

pub(crate) fn pan_camera_by(camera: &mut OrbitCamera, viewport_h: u32, dx: f64, dy: f64) {
    let h = f64::from(viewport_h.max(1));
    camera.pan(dx / h, dy / h);
}

pub(crate) fn zoom_camera_by(camera: &mut OrbitCamera, delta_y: f64, ndc_x: f64, ndc_y: f64) {
    if !delta_y.is_finite() || delta_y.abs() <= f64::EPSILON {
        return;
    }
    let factor = if delta_y > 0.0 { 1.12 } else { 1.0 / 1.12 };
    camera.zoom_toward_cursor(ndc_x, ndc_y, factor);
}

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

    /// Clears cached path-traced preview bytes when in Render workspace so stale renders
    /// never linger across camera navigation or geometry/material edits.
    pub(crate) fn invalidate_render_preview_if_active(&mut self) {
        if self.workspace == WorkspaceMode::Render {
            self.render_studio.last_frame_rgba = None;
        }
    }

    /// Bumps the geometry revision (invalidating cached `SceneBvh`, mass properties, and FEA mesh wireframe) and scene revision.
    pub fn bump_geometry_revision(&mut self) {
        self.geometry_revision = self.geometry_revision.saturating_add(1);
        self.bvh_cache = None;
        self.mass_props_cache = None;
        self.invalidate_render_preview_if_active();
        for sheet in &mut self.paper_sheets {
            sheet.invalidate_cache();
        }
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

    /// Bumps the monotonic layout revision (dock, panel, workspace, tab, zoom, or viewport size).
    pub fn bump_layout_revision(&mut self) {
        self.layout_revision = self.layout_revision.saturating_add(1);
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

    /// Updates cached viewport pixel dimensions, bumping `layout_revision` only when dimensions change.
    pub fn set_viewport_size(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 && self.viewport_size != (width, height) {
            self.viewport_size = (width, height);
            self.bump_layout_revision();
        }
    }

    /// Orbits the active 3D camera by pixel deltas `(dx, dy)` without rebuilding any meshes.
    pub fn orbit_by(&mut self, dx: f64, dy: f64) {
        orbit_camera_by(&mut self.scene.camera, dx, dy);
        self.invalidate_render_preview_if_active();
        self.bump_scene_revision();
    }

    /// Pans the active 3D camera by pixel deltas `(dx, dy)` so geometry tracks the pointer 1:1.
    pub fn pan_by(&mut self, dx: f64, dy: f64) {
        pan_camera_by(&mut self.scene.camera, self.viewport_size.1, dx, dy);
        self.invalidate_render_preview_if_active();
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
        zoom_camera_by(&mut self.scene.camera, delta_y, ndc_x, ndc_y);
        self.invalidate_render_preview_if_active();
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
        self.invalidate_render_preview_if_active();
        self.bump_scene_revision();
        Ok(())
    }

    /// Snaps the camera to a standard orthogonal or isometric view without rebuilding meshes.
    pub fn snap_view(&mut self, view: StandardView) {
        let bbox = self.scene.bounding_box();
        self.scene.camera.snap_view(view, bbox);
        self.invalidate_render_preview_if_active();
        self.bump_scene_revision();
    }

    /// Snaps the camera along `dir_to_eye` (with optional `up_hint`) framing scene bounds without rebuilding meshes.
    pub fn snap_view_direction(&mut self, dir_to_eye: [f64; 3], up_hint: Option<[f64; 3]>) {
        let bbox = self.scene.bounding_box();
        self.scene.camera.snap_direction(dir_to_eye, up_hint, bbox);
        self.invalidate_render_preview_if_active();
        self.bump_scene_revision();
    }

    /// Toggles between Perspective and Orthographic projection.
    pub fn toggle_projection(&mut self) {
        self.scene.camera.projection = match self.scene.camera.projection {
            ProjectionMode::Perspective => ProjectionMode::Orthographic,
            ProjectionMode::Orthographic => ProjectionMode::Perspective,
        };
        self.invalidate_render_preview_if_active();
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
        self.save_settings_if_interactive();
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
        self.save_settings_if_interactive();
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
        self.bump_layout_revision();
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

    /// Frames a finished 2D sketch in 3/4 isometric perspective, keeping local focus on the
    /// sketch even inside large multi-body scenes, or falls back to [`Self::restore_3d_camera`]
    /// when the sketch has no finite geometry bounds.
    pub(super) fn frame_finished_sketch_camera(
        &mut self,
        sketch_bbox: Option<([f64; 3], [f64; 3])>,
    ) {
        let Some((smin, smax)) = sketch_bbox else {
            self.restore_3d_camera();
            return;
        };
        let center = [
            0.5 * (smin[0] + smax[0]),
            0.5 * (smin[1] + smax[1]),
            0.5 * (smin[2] + smax[2]),
        ];
        let sext = [smax[0] - smin[0], smax[1] - smin[1], smax[2] - smin[2]];
        let sketch_r = 0.5 * (sext[0] * sext[0] + sext[1] * sext[1] + sext[2] * sext[2]).sqrt();
        if !center.iter().all(|v| v.is_finite()) || !sketch_r.is_finite() {
            self.restore_3d_camera();
            return;
        }

        self.snap_view(StandardView::Isometric);
        self.scene.camera.projection = ProjectionMode::Perspective;

        let radius = if let Some((bmin, bmax)) = self.scene.bounding_box() {
            let bext = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];
            let scene_r = 0.5 * (bext[0] * bext[0] + bext[1] * bext[1] + bext[2] * bext[2]).sqrt();
            sketch_r
                .mul_add(2.2, 0.0)
                .max(scene_r.min(sketch_r * 3.5))
                .max(20.0)
        } else {
            (sketch_r * 1.45).max(15.0)
        };
        let half = radius / 3.0_f64.sqrt();
        let fit_min = [center[0] - half, center[1] - half, center[2] - half];
        let fit_max = [center[0] + half, center[1] + half, center[2] + half];
        let aspect =
            f64::from(self.viewport_size.0.max(1)) / f64::from(self.viewport_size.1.max(1));
        self.scene.camera.fit_bounds(fit_min, fit_max, aspect);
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
        self.active_sim_collector = None;
        let had_sim_setup = self.inspector == InspectorPanel::SimSetup;
        if had_sim_setup {
            self.inspector = InspectorPanel::Hidden;
        }
        if prev_workspace == WorkspaceMode::Sim || had_sim_setup {
            self.overlay_3d_lines.clear();
            self.scene.overlay_meshes.clear();
            self.sim_mesh_wireframe_lines.clear();
            self.colored_callouts.clear();
            self.bump_scene_revision();
            self.bump_sketch_revision();
        }
    }

    /// Returns `true` when a modal contextual 2D sketch session is currently active.
    #[must_use]
    pub const fn in_sketch_session(&self) -> bool {
        self.sketch_session.is_some() || matches!(self.workspace, WorkspaceMode::Sketch)
    }

    /// Returns the top-level workbench shown in the Workspace Switcher (never `Sketch`).
    #[must_use]
    pub const fn active_switcher_workspace(&self) -> WorkspaceMode {
        if let Some(session) = self.sketch_session {
            if matches!(session.return_workspace, WorkspaceMode::Sketch) {
                WorkspaceMode::Part
            } else {
                session.return_workspace
            }
        } else if matches!(self.workspace, WorkspaceMode::Sketch) {
            WorkspaceMode::Part
        } else {
            self.workspace
        }
    }

    /// Enters a modal contextual 2D sketch session, remembering the current workbench to restore on exit.
    pub fn enter_sketch_session(&mut self) {
        let return_ws = self.active_switcher_workspace();
        self.sketch_session = Some(SketchSessionState {
            return_workspace: return_ws,
        });
        self.inspector_dismissed = false;
        self.set_workspace(WorkspaceMode::Sketch);
    }

    /// Switches active workspace mode (`Part`, `Surface`, `Sketch`, `Assembly`, `Drawing`, `SheetMetal`, `Sim`, `Inspect`, `Render`).
    pub fn set_workspace(&mut self, mode: WorkspaceMode) {
        let prev_workspace = self.workspace;
        if prev_workspace != mode {
            let _ = self.cancel_gizmo_drag();
            if matches!(self.inspector, InspectorPanel::FeatureBuilder(_)) {
                self.close_feature_builder();
            }
        }
        if mode != WorkspaceMode::Assembly
            && (self.exploded_view || self.inspector == InspectorPanel::ExplodedView)
        {
            self.close_explode_panel();
        }
        self.clear_sim_ui_on_workspace_switch(prev_workspace, mode);
        self.clear_cam_ui_on_workspace_switch(prev_workspace, mode);
        self.clear_motion_ui_on_workspace_switch(prev_workspace, mode);
        self.open_popover_id = None;
        self.material_library_modal.open = false;
        self.design_table_modal.open = false;
        self.workspace = mode;
        self.active_tool = None;
        if mode == WorkspaceMode::Sketch {
            if self.sketch_session.is_none() {
                let return_ws = if prev_workspace == WorkspaceMode::Sketch {
                    WorkspaceMode::Part
                } else {
                    prev_workspace
                };
                self.sketch_session = Some(SketchSessionState {
                    return_workspace: return_ws,
                });
            }
            if self.active_sketch.is_none() {
                if self.has_selected_planar_face() {
                    let _ = self.start_sketch_on_selected_face();
                    self.pending_sketch_plane_pick = false;
                } else {
                    self.pending_sketch_plane_pick = true;
                    self.sketch_plane_offset_mm = 0.0;
                    self.sketch_dof_label = "Select a sketch plane (XY, XZ, YZ)".to_string();
                    self.bump_sketch_revision();
                }
            } else {
                self.pending_sketch_plane_pick = false;
            }
        } else {
            self.pending_sketch_plane_pick = false;
            self.sketch_session = None;
            if prev_workspace == WorkspaceMode::Sketch
                && matches!(
                    mode,
                    WorkspaceMode::Part
                        | WorkspaceMode::Surface
                        | WorkspaceMode::Assembly
                        | WorkspaceMode::SheetMetal
                        | WorkspaceMode::Sim
                        | WorkspaceMode::Cam
                        | WorkspaceMode::Motion
                        | WorkspaceMode::Inspect
                        | WorkspaceMode::Render
                )
            {
                self.restore_3d_camera();
            }
        }
        if mode == WorkspaceMode::Drawing || prev_workspace == WorkspaceMode::Drawing {
            self.bump_scene_revision();
        }
        if mode == WorkspaceMode::Render {
            self.inspector = InspectorPanel::RenderStudio;
            self.scene.shading = ShadingMode::RealisticPbr;
            self.bump_scene_revision();
        }
        if mode == WorkspaceMode::Cam {
            self.open_cam_setup();
        }
        if mode == WorkspaceMode::Motion {
            self.open_motion_setup();
        }
        if mode == WorkspaceMode::Drawing && !self.scene.bodies.is_empty() {
            let needs_rebuild = self.scene.drawing_sheet.is_none()
                || self
                    .paper_sheets
                    .get(self.active_sheet_index)
                    .is_none_or(|s| s.cached_render.is_none());
            if needs_rebuild {
                let _ = self.rebuild_active_drawing_sheet();
            }
        }
        if prev_workspace != mode {
            self.inspector_dismissed = false;
            self.toast = None;
            self.focused_semantic_id = None;
            self.active_gizmo_handles.clear();
            self.bump_sketch_revision();
            self.bump_layout_revision();
        }
        self.sync_active_tab_metadata();
    }

    /// Switches active [`WorkspaceProfile`] and refreshes command ranking without overwriting `nav_preset`.
    pub fn set_profile(&mut self, profile: WorkspaceProfile) {
        self.active_profile = profile;
        self.active_tool = None;
        if let Some((query, _)) = self.command_palette.take() {
            self.filter_command_palette(&query);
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

    /// Updates and persists the active viewport [`NavPreset`] independently of workspace/profile.
    pub fn set_nav_preset(&mut self, preset: NavPreset) -> NavPreset {
        self.nav_preset = preset;
        self.copilot.settings.studio.nav_preset =
            crate::settings::nav_preset_slug(preset).to_owned();
        self.toast = Some((false, format!("Navigation preset: {}", preset.label())));
        self.save_settings_if_interactive();
        preset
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
            && !self.pending_sketch_plane_pick
            && !matches!(self.workspace, WorkspaceMode::Drawing)
            && (matches!(self.active_profile, WorkspaceProfile::Drafting2d)
                || self.in_sketch_session())
    }

    pub(crate) fn next_feature_id(&self) -> FeatureId {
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
        let max_asm = self
            .assembly_components
            .keys()
            .map(|b| b.0)
            .max()
            .unwrap_or(0);
        BodyId(
            max_doc
                .max(max_scene)
                .max(max_ui)
                .max(max_asm)
                .saturating_add(1),
        )
    }

    pub(crate) fn active_body_id(&self) -> BodyId {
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

    pub(crate) fn latest_feature_id_for_body(&self, body: BodyId) -> Option<FeatureId> {
        let features = self.history.doc.features();
        let active_limit = if let Some(rollback_fid) = self.history.doc.header().rollback
            && let Some(pos) = features.iter().position(|f| f.id == rollback_fid)
        {
            pos + 1
        } else if let Some(idx) = self.rollback_index {
            (idx + 1).min(features.len())
        } else {
            features.len()
        };
        features[..active_limit]
            .iter()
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
            || self.open_popover_id.is_some()
            || self.tooltip.is_some()
            || self.cascade_dialog.is_some()
            || self.toast.is_some()
            || self.context_menu.is_some()
            || self.dim_hud.is_some()
            || self.file_prompt.is_some()
            || self.dirty_close_prompt
            || self.material_library_modal.open
            || self.design_table_modal.open
            || self.show_start_hub
            || matches!(self.inspector, InspectorPanel::ExportModal { .. })
            || self.copilot.mention_picker_open
            || self.sidebar_drag_item.is_some();

        let _ = self.cancel_gizmo_drag();
        if let Some(drag) = self.active_sketch_drag.take()
            && let Some((ref mut sk, _)) = self.active_sketch
        {
            *sk = drag.initial_sketch;
            self.refresh_sketch_dof();
        }
        self.sketch_draw_anchor = None;
        self.sketch_hover_point = None;
        self.sketch_scribble_points.clear();
        self.selected_sketch_constraint = None;
        self.hovered_sketch_constraint = None;
        self.sketch_dim_edit = None;
        self.pending_sketch_plane_pick = false;
        self.active_sim_collector = None;
        self.active_part_collector = None;
        self.renaming_feature = None;
        self.hovered_feature_id = None;
        self.command_palette = None;
        self.active_mode_pill_open = false;
        self.nav_menu_open = false;
        self.open_popover_id = None;
        self.tooltip = None;
        self.cascade_dialog = None;
        self.cascade_blocked_feature = None;
        self.toast = None;
        self.context_menu = None;
        self.dim_hud = None;
        self.file_prompt = None;
        self.dirty_close_prompt = false;
        self.pending_close_action = None;
        self.material_library_modal.open = false;
        self.design_table_modal.open = false;
        self.show_start_hub = false;
        self.copilot.mention_picker_open = false;
        self.sidebar_drag_item = None;
        self.text_input_focused = false;
        self.focused_semantic_id = None;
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

    pub(crate) fn save_settings_if_interactive(&self) {
        #[cfg(all(not(target_arch = "wasm32"), not(test)))]
        if !self.automation_enabled {
            let _ = self.copilot.settings.save_default();
        }
    }

    /// Sets the Studio UI interface size percentage (snapped to a supported preset),
    /// syncing persisted settings when interactive.
    pub fn set_ui_zoom_percent(&mut self, percent: u16) -> u16 {
        let normalized = crate::settings::normalize_ui_zoom_percent(percent);
        if self.ui_zoom_percent != normalized {
            self.ui_zoom_percent = normalized;
            self.bump_layout_revision();
        }
        self.copilot.settings.studio.ui_zoom_percent = normalized;
        self.toast = Some((false, format!("Interface size: {normalized}%")));
        self.save_settings_if_interactive();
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
        self.save_settings_if_interactive();
        invert
    }

    fn ensure_open_tabs_initialized(&mut self) {
        if self.open_tabs.is_empty() {
            self.open_tabs.push(DocumentTabEntry {
                id: 1,
                title: self.doc_title.clone(),
                dirty: self.is_dirty(),
                workspace: self.workspace,
                session: None,
            });
            self.active_tab_idx = 0;
            self.next_tab_id = self.next_tab_id.max(2);
        } else if self.active_tab_idx >= self.open_tabs.len() {
            self.active_tab_idx = 0;
        }
    }

    pub(crate) fn sync_active_tab_metadata(&mut self) {
        if self.open_tabs.is_empty() {
            return;
        }
        let idx = self.active_tab_idx.min(self.open_tabs.len() - 1);
        let title = self.doc_title.clone();
        let dirty = self.is_dirty();
        let workspace = self.workspace;
        if let Some(tab) = self.open_tabs.get_mut(idx) {
            tab.title = title;
            tab.dirty = dirty;
            tab.workspace = workspace;
            tab.session = None;
        }
    }

    fn capture_active_tab_snapshot(&self) -> DocumentSessionSnapshot {
        DocumentSessionSnapshot {
            doc_title: self.doc_title.clone(),
            lifecycle: self.lifecycle,
            configs: self.configs.clone(),
            active_config: self.active_config.clone(),
            active_config_id: self.active_config_id,
            baseline_doc: self.baseline_doc.clone(),
            workspace: self.workspace,
            sketch_session: self.sketch_session,
            history: self.history.clone(),
            last_eval: self.last_eval.clone(),
            last_eval_digest: self.last_eval_digest,
            scene: self.scene.clone(),
            active_sketch: self.active_sketch.clone(),
            features: self.features.clone(),
            rollback_index: self.rollback_index,
            bodies: self.bodies.clone(),
            hole_bodies: self.hole_bodies.clone(),
            params: self.params.clone(),
            collapsed_bodies: self.collapsed_bodies.clone(),
            inspector: self.inspector.clone(),
            sketch_dof_label: self.sketch_dof_label.clone(),
            selection_label: self.selection_label.clone(),
            unit_label: self.unit_label.clone(),
            paper_sheets: self.paper_sheets.clone(),
            active_sheet_index: self.active_sheet_index,
            mesh_bodies: self.mesh_bodies.clone(),
            converted_brep_bodies: self.converted_brep_bodies.clone(),
            assembly_components: self.assembly_components.clone(),
            assembly_instance_transforms: self.assembly_instance_transforms.clone(),
            assembly_bom_kind: self.assembly_bom_kind,
            assembly_last_bom: self.assembly_last_bom.clone(),
            assembly_last_interference: self.assembly_last_interference.clone(),
            assembly_mates: self.assembly_mates.clone(),
            assembly_joints: self.assembly_joints.clone(),
            drawing_setup_tab: self.drawing_setup_tab.clone(),
            kinematic_base_meshes: self.kinematic_base_meshes.clone(),
            exploded_view: self.exploded_view,
            exploded_offsets: self.exploded_offsets.clone(),
            exploded_base_positions: self.exploded_base_positions.clone(),
            explode_steps: self.explode_steps.clone(),
            explode_factor: self.explode_factor,
            explode_selected_step: self.explode_selected_step,
            explode_draft_body_id: self.explode_draft_body_id,
            explode_draft_axis: self.explode_draft_axis.clone(),
            explode_draft_distance_mm: self.explode_draft_distance_mm,
            explode_draft_distance_text: self.explode_draft_distance_text.clone(),
            sim_setup: self.sim_setup.clone(),
            material_library_modal: self.material_library_modal.clone(),
            design_table_modal: self.design_table_modal.clone(),
            active_sim_collector: self.active_sim_collector,
            active_part_collector: self.active_part_collector,
            collapsed_features: self.collapsed_features.clone(),
            pending_sketch_plane_pick: self.pending_sketch_plane_pick,
            sketch_plane_offset_mm: self.sketch_plane_offset_mm,
            open_popover_id: self.open_popover_id.clone(),
            focused_semantic_id: self.focused_semantic_id.clone(),
            design_study: self.design_study.clone(),
            render_studio: self.render_studio.clone(),
            ergo: self.ergo.clone(),
            print_preflight: self.print_preflight.clone(),
            cam: self.cam.clone(),
            motion: self.motion.clone(),
            active_measures: self.active_measures.clone(),
            world_triad_anchor: self.world_triad_anchor,
            mass_summary: self.mass_summary.clone(),
            drafting_layers: self.drafting_layers.clone(),
            active_layer: self.active_layer.clone(),
            drafting_blocks: self.drafting_blocks.clone(),
            drafting_xrefs: self.drafting_xrefs.clone(),
            overlay_3d_lines: self.overlay_3d_lines.clone(),
            sim_mesh_wireframe_lines: self.sim_mesh_wireframe_lines.clone(),
            world_callouts: self.world_callouts.clone(),
            colored_callouts: self.colored_callouts.clone(),
            witness_lines: self.witness_lines.clone(),
        }
    }

    fn restore_tab_snapshot(&mut self, snap: DocumentSessionSnapshot) {
        self.doc_title = snap.doc_title;
        self.lifecycle = snap.lifecycle;
        self.configs = snap.configs;
        self.active_config = snap.active_config;
        self.active_config_id = snap.active_config_id;
        self.baseline_doc = snap.baseline_doc;
        self.workspace = snap.workspace;
        self.sketch_session = snap.sketch_session;
        self.history = snap.history;
        self.last_eval = snap.last_eval;
        self.last_eval_digest = snap.last_eval_digest;
        self.scene = snap.scene;
        self.active_sketch = snap.active_sketch;
        self.features = snap.features;
        self.rollback_index = snap.rollback_index;
        self.bodies = snap.bodies;
        self.hole_bodies = snap.hole_bodies;
        self.params = snap.params;
        self.collapsed_bodies = snap.collapsed_bodies;
        self.inspector = snap.inspector;
        self.inspector_dismissed = false;
        self.sketch_dof_label = snap.sketch_dof_label;
        self.selection_label = snap.selection_label;
        self.unit_label = snap.unit_label;
        self.paper_sheets = snap.paper_sheets;
        self.active_sheet_index = snap.active_sheet_index;
        self.mesh_bodies = snap.mesh_bodies;
        self.converted_brep_bodies = snap.converted_brep_bodies;
        self.assembly_components = snap.assembly_components;
        self.assembly_instance_transforms = snap.assembly_instance_transforms;
        self.assembly_bom_kind = snap.assembly_bom_kind;
        self.assembly_last_bom = snap.assembly_last_bom;
        self.assembly_last_interference = snap.assembly_last_interference;
        self.assembly_mates = snap.assembly_mates;
        self.assembly_joints = snap.assembly_joints;
        self.drawing_setup_tab = snap.drawing_setup_tab;
        self.kinematic_base_meshes = snap.kinematic_base_meshes;
        self.exploded_view = snap.exploded_view;
        self.exploded_offsets = snap.exploded_offsets;
        self.exploded_base_positions = snap.exploded_base_positions;
        self.explode_steps = snap.explode_steps;
        self.explode_factor = snap.explode_factor;
        self.explode_selected_step = snap.explode_selected_step;
        self.explode_draft_body_id = snap.explode_draft_body_id;
        self.explode_draft_axis = snap.explode_draft_axis;
        self.explode_draft_distance_mm = snap.explode_draft_distance_mm;
        self.explode_draft_distance_text = snap.explode_draft_distance_text;
        self.sim_setup = snap.sim_setup;
        self.material_library_modal = snap.material_library_modal;
        self.design_table_modal = snap.design_table_modal;
        self.active_sim_collector = snap.active_sim_collector;
        self.active_part_collector = snap.active_part_collector;
        self.collapsed_features = snap.collapsed_features;
        self.renaming_feature = None;
        self.hovered_feature_id = None;
        self.pending_sketch_plane_pick = snap.pending_sketch_plane_pick;
        self.sketch_plane_offset_mm = snap.sketch_plane_offset_mm;
        self.open_popover_id = snap.open_popover_id;
        self.focused_semantic_id = snap.focused_semantic_id;
        self.design_study = snap.design_study;
        self.render_studio = snap.render_studio;
        self.ergo = snap.ergo;
        self.print_preflight = snap.print_preflight;
        self.cam = snap.cam;
        self.motion = snap.motion;
        self.active_measures = snap.active_measures;
        self.world_triad_anchor = snap.world_triad_anchor;
        self.mass_summary = snap.mass_summary;
        self.drafting_layers = snap.drafting_layers;
        self.active_layer = snap.active_layer;
        self.drafting_blocks = snap.drafting_blocks;
        self.drafting_xrefs = snap.drafting_xrefs;
        self.overlay_3d_lines = snap.overlay_3d_lines;
        self.sim_mesh_wireframe_lines = snap.sim_mesh_wireframe_lines;
        self.world_callouts = snap.world_callouts;
        self.colored_callouts = snap.colored_callouts;
        self.witness_lines = snap.witness_lines;
        self.scene.theme = self.theme;
        if self.exploded_view {
            let trail_color = self.explode_trail_color();
            for line in &mut self.witness_lines {
                line.2 = trail_color;
            }
        }
        self.active_tool = None;
        self.active_gizmo_handles.clear();
        self.active_gizmo_drag = None;
        self.sketch_draw_anchor = None;
        self.sketch_hover_point = None;
        self.sketch_scribble_points.clear();
        self.active_sketch_drag = None;
        self.selected_sketch_segments.clear();
        self.selected_sketch_constraint = None;
        self.hovered_sketch_constraint = None;
        self.sketch_dim_edit = None;
        self.sketch_undo_stack.clear();
        self.sketch_redo_stack.clear();
        self.isolated_body = None;
        self.isolated_instance = None;
        self.pre_isolation_visibility.clear();
        self.bump_geometry_revision();
        self.bump_sketch_revision();
    }

    /// Returns ordered summaries of all open document tabs for the TopBar tab strip.
    #[must_use]
    pub fn doc_tab_summaries(&self) -> Vec<DocumentTabSummary> {
        if self.open_tabs.is_empty() {
            return vec![DocumentTabSummary {
                id: 1,
                title: self.doc_title.clone(),
                dirty: self.is_dirty(),
                workspace: self.workspace,
                active: true,
            }];
        }
        let active_idx = self.active_tab_idx.min(self.open_tabs.len() - 1);
        self.open_tabs
            .iter()
            .enumerate()
            .map(|(idx, entry)| {
                let is_active = idx == active_idx;
                DocumentTabSummary {
                    id: entry.id,
                    title: if is_active {
                        self.doc_title.clone()
                    } else {
                        entry.title.clone()
                    },
                    dirty: if is_active {
                        self.is_dirty()
                    } else {
                        entry.dirty
                    },
                    workspace: if is_active {
                        self.workspace
                    } else {
                        entry.workspace
                    },
                    active: is_active,
                }
            })
            .collect()
    }

    fn suspend_active_tab(&mut self) {
        let prev_idx = self.active_tab_idx;
        let title = self.doc_title.clone();
        let dirty = self.is_dirty();
        let workspace = self.workspace;
        let snapshot = self.capture_active_tab_snapshot();
        if let Some(prev_tab) = self.open_tabs.get_mut(prev_idx) {
            prev_tab.title = title;
            prev_tab.dirty = dirty;
            prev_tab.workspace = workspace;
            prev_tab.session = Some(Box::new(snapshot));
        }
    }

    /// Opens a fresh blank Part document tab and switches focus to it.
    pub fn new_document_tab(&mut self) -> usize {
        self.copilot_discard_pending_patch();
        self.ensure_open_tabs_initialized();
        self.suspend_active_tab();

        let new_id = self.next_tab_id;
        self.next_tab_id = self.next_tab_id.saturating_add(1);
        let new_title = format!("untitled_{new_id}.calibr");
        let blank_doc = crate::document::blank_cst_document();
        let mut blank_scene = calibr::view::CadScene::new();
        blank_scene.theme = self.theme;
        let fresh = DocumentSessionSnapshot {
            doc_title: new_title.clone(),
            lifecycle: calibr::model::LifecycleState::InWork,
            configs: vec!["Default".to_string()],
            active_config: "Default".to_string(),
            active_config_id: None,
            baseline_doc: blank_doc.clone(),
            workspace: WorkspaceMode::Part,
            sketch_session: None,
            history: CommandHistory::new(blank_doc, crate::document::DEFAULT_UNDO_CAPACITY),
            last_eval: None,
            last_eval_digest: None,
            scene: blank_scene,
            active_sketch: None,
            features: Vec::new(),
            rollback_index: None,
            bodies: Vec::new(),
            hole_bodies: BTreeSet::new(),
            params: Vec::new(),
            collapsed_bodies: BTreeSet::new(),
            inspector: InspectorPanel::Hidden,
            sketch_dof_label: "Manifold Ready".to_string(),
            selection_label: "0 selected".to_string(),
            unit_label: "mm".to_string(),
            paper_sheets: vec![super::DrawingSheetConfig::with_name("Sheet 1")],
            active_sheet_index: 0,
            mesh_bodies: BTreeMap::new(),
            converted_brep_bodies: BTreeMap::new(),
            assembly_components: BTreeMap::new(),
            assembly_instance_transforms: BTreeMap::new(),
            assembly_bom_kind: calibr::assembly::BomKind::Engineering,
            assembly_last_bom: None,
            assembly_last_interference: None,
            assembly_mates: Vec::new(),
            assembly_joints: Vec::new(),
            drawing_setup_tab: "Views".to_string(),
            kinematic_base_meshes: BTreeMap::new(),
            exploded_view: false,
            exploded_offsets: BTreeMap::new(),
            exploded_base_positions: BTreeMap::new(),
            explode_steps: Vec::new(),
            explode_factor: 0.0,
            explode_selected_step: None,
            explode_draft_body_id: None,
            explode_draft_axis: "+X".to_string(),
            explode_draft_distance_mm: 40.0,
            explode_draft_distance_text: "40.0".to_string(),
            sim_setup: super::SimSetupState::default(),
            material_library_modal: super::MaterialLibraryModalState::default(),
            design_table_modal: super::DesignTableModalState::default(),
            active_sim_collector: None,
            active_part_collector: None,
            collapsed_features: BTreeSet::new(),
            pending_sketch_plane_pick: false,
            sketch_plane_offset_mm: 0.0,
            open_popover_id: None,
            focused_semantic_id: None,
            design_study: crate::study::DesignStudyState::default(),
            render_studio: crate::render_studio::RenderStudioState::default(),
            ergo: crate::ergo::ErgoPanelState::default(),
            print_preflight: crate::print_preflight::PrintPreflightState::default(),
            cam: crate::cam::CamWorkbenchState::default(),
            motion: crate::motion::MotionWorkbenchState::default(),
            active_measures: Vec::new(),
            world_triad_anchor: None,
            mass_summary: None,
            drafting_layers: vec![
                "0".to_string(),
                "VISIBLE".to_string(),
                "HIDDEN".to_string(),
                "CENTER".to_string(),
                "DIM".to_string(),
            ],
            active_layer: "VISIBLE".to_string(),
            drafting_blocks: Vec::new(),
            drafting_xrefs: Vec::new(),
            overlay_3d_lines: Vec::new(),
            sim_mesh_wireframe_lines: Vec::new(),
            world_callouts: Vec::new(),
            colored_callouts: Vec::new(),
            witness_lines: Vec::new(),
        };
        self.restore_tab_snapshot(fresh);
        self.open_tabs.push(DocumentTabEntry {
            id: new_id,
            title: new_title,
            dirty: false,
            workspace: WorkspaceMode::Part,
            session: None,
        });
        self.active_tab_idx = self.open_tabs.len() - 1;
        self.show_start_hub = false;
        self.bump_layout_revision();
        self.active_tab_idx
    }

    /// Switches to the open document tab at `idx`, suspending the previously active tab.
    pub fn switch_document_tab(&mut self, idx: usize) -> bool {
        self.ensure_open_tabs_initialized();
        if idx >= self.open_tabs.len() || idx == self.active_tab_idx {
            return false;
        }
        self.copilot_discard_pending_patch();
        self.suspend_active_tab();
        let next_session = self
            .open_tabs
            .get_mut(idx)
            .and_then(|tab| tab.session.take());
        self.active_tab_idx = idx;
        if let Some(session) = next_session {
            self.restore_tab_snapshot(*session);
        }
        self.sync_active_tab_metadata();
        self.bump_layout_revision();
        true
    }

    /// Returns `true` when the active document or any background open tab has unsaved edits.
    #[must_use]
    pub fn has_any_dirty_tab(&self) -> bool {
        self.is_dirty()
            || self
                .open_tabs
                .iter()
                .enumerate()
                .any(|(i, tab)| i != self.active_tab_idx && tab.dirty)
    }

    /// Closes the document tab at `idx` when clean and more than one tab is open.
    ///
    /// Opens [`Self::dirty_close_prompt`] with [`PendingCloseAction::CloseTab`] when the target
    /// tab has unsaved edits.
    pub fn close_document_tab(&mut self, idx: usize) -> bool {
        self.ensure_open_tabs_initialized();
        if idx >= self.open_tabs.len() {
            return false;
        }
        let tab_dirty = if idx == self.active_tab_idx {
            self.is_dirty()
        } else {
            self.open_tabs[idx].dirty
        };
        if tab_dirty {
            self.dirty_close_prompt = true;
            self.pending_close_action = Some(PendingCloseAction::CloseTab(idx));
            return false;
        }
        self.close_document_tab_force(idx)
    }

    /// Closes the document tab at `idx` unconditionally when more than one tab is open.
    pub(crate) fn close_document_tab_force(&mut self, idx: usize) -> bool {
        self.ensure_open_tabs_initialized();
        if self.open_tabs.len() <= 1 || idx >= self.open_tabs.len() {
            return false;
        }
        if idx == self.active_tab_idx {
            let next_idx = if idx > 0 { idx - 1 } else { 1 };
            let _ = self.switch_document_tab(next_idx);
        }
        self.open_tabs.remove(idx);
        if self.active_tab_idx > idx {
            self.active_tab_idx -= 1;
        }
        if self.active_tab_idx >= self.open_tabs.len() {
            self.active_tab_idx = self.open_tabs.len().saturating_sub(1);
        }
        self.sync_active_tab_metadata();
        self.bump_layout_revision();
        true
    }

    /// Snapshot adapter returning the active [`ViewportSnapshot`](crate::viewport_bridge::ViewportSnapshot)
    /// for `PersistentStudioRenderer` and `SharedViewportBridge`.
    #[must_use]
    pub fn active_workspace_snapshot(&self) -> crate::viewport_bridge::ViewportSnapshot {
        crate::viewport_bridge::ViewportSnapshot::from_state(self)
    }

    /// Snapshot adapter returning the active [`StudioAutomationState`](calibr_axp::StudioAutomationState)
    /// for `calibr-axp` and `LiveStudioController`.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn active_automation_snapshot(&self) -> calibr_axp::StudioAutomationState {
        crate::automation::build_studio_automation_state(self)
    }
}
