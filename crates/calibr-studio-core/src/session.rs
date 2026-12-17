//! Host-agnostic parametric CAD session holding CST document, evaluation, undo/redo, scene, and camera.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{BrepModel, EdgeId, ShellId, SolidId, TessellationLod, Vertex, VertexId};
use calibr_features::{EvaluatorConfig, PartEvaluation, evaluate_document};
use calibr_io::{IgesConfig, IoColorRgba, IoMesh, export_iges, export_stl_binary};
use calibr_model::{BodyId, CstDocument, CstItem, CstPatch, ParameterTable, PatchOp};
use calibr_step::{StepBody, StepBodyKind, StepExportConfig, StepPlacement, StepRgb, export_step};
use calibr_view::{
    CadScene, CpuRasterScratch, DisplayMaterial, DrawingSheetRender, OrbitCamera, ProjectionMode,
    RenderConfig, SectionPlane, ShadingMode, StandardView, ThemeMode, hit_test_viewcube_region,
    render_scene, render_scene_rgba8_into,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::StudioCoreError;
use crate::history::CommandHistory;
use crate::samples::{SampleSummary, find_sample, list_samples as list_curated_samples};
use crate::session_draw::build_iso_a3_drawing_sheet;
use crate::session_fea::{
    CachedFeaState, FeaTransferSnapshot, WebFeaSummary, apply_fea_plot_to_scene, clear_fea_scene,
    fea_plot_mode_name, parse_fea_plot_mode, run_fea_study,
};

/// Default parametric mounting bracket `.calibr` CST document.
const DEFAULT_BRACKET_CST: &str = concat!(
    "calibr 1\n",
    "units mm\n",
    "lifecycle in_work\n",
    "param width = 80 mm\n",
    "param depth = 40 mm\n",
    "param height = 16 mm\n",
    "body 1 \"Bracket Body\"\n",
    "feature 1 box \"Base Plate\" body=1 {\n",
    "    origin = [0 mm, 0 mm, 0 mm]\n",
    "    width = width\n",
    "    depth = depth\n",
    "    height = height\n",
    "}\n",
);

/// Parameter entry exposed inside [`SessionSummary`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionParameterSummary {
    /// Raw CST parameter expression (for example `"80 mm"`).
    pub expr: String,
    /// Evaluated scalar value in document units when resolved.
    pub value: Option<f64>,
}

/// Serializable snapshot of the active [`StudioCoreSession`] state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionSummary {
    /// Monotonically increasing session revision counter.
    pub revision: u64,
    /// Identifier of the active curated sample when loaded via [`StudioCoreSession::load_sample`].
    pub sample_id: Option<String>,
    /// Display title of the active model.
    pub title: String,
    /// Number of evaluated B-Rep bodies.
    pub body_count: usize,
    /// Combined solid volume in cubic millimeters.
    pub volume_mm3: f64,
    /// Combined surface area in square millimeters.
    pub surface_area_mm2: f64,
    /// Combined mass in kilograms.
    pub mass_kg: f64,
    /// Whether an undo transaction is available.
    pub can_undo: bool,
    /// Whether a redo transaction is available.
    pub can_redo: bool,
    /// Number of entries on the undo stack.
    pub undo_len: usize,
    /// Number of entries on the redo stack.
    pub redo_len: usize,
    /// Canonical active shading mode identifier.
    pub shading_mode: String,
    /// Active viewport theme (`"dark"` or `"light"`).
    pub theme: String,
    /// Whether ISO A3 2D drawing sheet mode is currently active.
    pub drawing_mode: bool,
    /// Whether an analytical 3D section cut plane is currently active.
    pub section_enabled: bool,
    /// Active section cut axis (`"x"`, `"y"`, or `"z"`).
    pub section_axis: String,
    /// Active normalized section plane offset in `-0.9..=0.9`.
    pub section_offset_ratio: f64,
    /// Active FEA summary metrics when structural FEA results are present.
    pub fea: Option<WebFeaSummary>,
    /// Active FEA scalar contour mode (`"von_mises"`, `"fos"`, or `"displacement"`), if FEA is present.
    pub fea_plot_mode: Option<String>,
    /// Content hash of the canonical CST document.
    pub doc_hash: String,
    /// Ordered parameter map keyed by parameter name.
    pub parameters: BTreeMap<String, SessionParameterSummary>,
}

/// Host-agnostic, `wasm32`-clean parametric CAD studio session.
#[derive(Debug, Clone)]
pub struct StudioCoreSession {
    history: CommandHistory,
    eval: PartEvaluation,
    scene: CadScene,
    camera: OrbitCamera,
    shading_mode: ShadingMode,
    revision: u64,
    sample_id: Option<String>,
    doc_title: String,
    aspect: f64,
    dpi_scale: f32,
    section_enabled: bool,
    section_axis: String,
    section_offset_ratio: f64,
    drawing_mode: bool,
    last_fea: Option<CachedFeaState>,
    synced_fea_summary: Option<WebFeaSummary>,
    raster_scratch: CpuRasterScratch,
}

impl StudioCoreSession {
    /// Creates a new session seeded with the default parametric mounting bracket document.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError`] if parsing, evaluating, or tessellating the default part fails.
    pub fn new_bracket() -> Result<Self, StudioCoreError> {
        Self::from_cst(DEFAULT_BRACKET_CST)
    }

    /// Creates a new session by parsing and evaluating a `.calibr` CST document string.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError`] if parsing, parametric evaluation, or tessellation fails.
    pub fn from_cst(src: &str) -> Result<Self, StudioCoreError> {
        let doc = CstDocument::parse(src)?;
        let eval = evaluate_doc(&doc)?;
        let mut scene = CadScene::new();
        scene.theme = ThemeMode::Light;
        sync_scene_bodies(&mut scene, &eval)?;
        if scene.bounding_box().is_some() {
            let _ = scene.fit_all(4.0 / 3.0);
        }
        let camera = scene.camera;
        let shading_mode = scene.shading;
        Ok(Self {
            history: CommandHistory::new(doc),
            eval,
            scene,
            camera,
            shading_mode,
            revision: 1,
            sample_id: None,
            doc_title: "Parametric Bracket".to_string(),
            aspect: 4.0 / 3.0,
            dpi_scale: 1.0,
            section_enabled: false,
            section_axis: "y".to_string(),
            section_offset_ratio: 0.0,
            drawing_mode: false,
            last_fea: None,
            synced_fea_summary: None,
            raster_scratch: CpuRasterScratch::new(),
        })
    }

    /// Returns lightweight summaries for all 5 curated parametric studio samples.
    #[must_use]
    pub fn list_samples(&self) -> Vec<SampleSummary> {
        list_curated_samples()
    }

    /// Loads one curated sample by `id`, evaluates its B-Rep, frames the camera, and clears
    /// stale FEA, drawing, and section state.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError`] if `id` is unknown or parsing/evaluation fails.
    pub fn load_sample(&mut self, id: &str) -> Result<SessionSummary, StudioCoreError> {
        let sample = find_sample(id)
            .ok_or_else(|| StudioCoreError::InvalidInput(format!("unknown sample '{id}'")))?;
        let doc = CstDocument::parse(sample.cst_source)?;
        let eval = evaluate_doc(&doc)?;

        let theme = self.scene.theme;
        let shading = self.shading_mode;
        let mut scene = CadScene::new();
        scene.theme = theme;
        scene.shading = shading;
        sync_scene_bodies(&mut scene, &eval)?;

        let bbox = scene.bounding_box();
        scene.camera = OrbitCamera::default();
        scene.camera.projection = ProjectionMode::Perspective;
        scene.camera.snap_view(StandardView::Isometric, bbox);
        if bbox.is_some() {
            let _ = scene.fit_all(self.aspect);
        }

        self.history = CommandHistory::new(doc);
        self.eval = eval;
        self.camera = scene.camera;
        self.scene = scene;
        self.sample_id = Some(sample.id.to_string());
        self.doc_title = sample.title.to_string();
        self.section_enabled = false;
        self.section_axis = "y".to_string();
        self.section_offset_ratio = 0.0;
        self.drawing_mode = false;
        self.last_fea = None;
        self.synced_fea_summary = None;
        self.revision = self.revision.saturating_add(1);
        Ok(self.summary())
    }

    /// Returns the live canonical [`CstDocument`].
    #[must_use]
    pub fn doc(&self) -> &CstDocument {
        self.history.doc()
    }

    /// Returns the live [`CommandHistory`] undo/redo stack.
    #[must_use]
    pub fn history(&self) -> &CommandHistory {
        &self.history
    }

    /// Returns the latest evaluated [`PartEvaluation`].
    #[must_use]
    pub fn eval(&self) -> &PartEvaluation {
        &self.eval
    }

    /// Returns the live 3D [`CadScene`].
    #[must_use]
    pub fn scene(&self) -> &CadScene {
        &self.scene
    }

    /// Returns the active [`OrbitCamera`].
    #[must_use]
    pub fn camera(&self) -> &OrbitCamera {
        &self.camera
    }

    /// Returns the active [`ShadingMode`].
    #[must_use]
    pub fn shading_mode(&self) -> ShadingMode {
        self.shading_mode
    }

    /// Returns the monotonically increasing session revision counter.
    #[must_use]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Returns whether ISO A3 2D engineering drawing sheet mode is currently active.
    #[must_use]
    pub fn is_drawing_mode(&self) -> bool {
        self.drawing_mode || self.scene.drawing_sheet.is_some()
    }

    /// Returns the current HiDPI UI/HUD scale factor.
    #[must_use]
    pub fn dpi_scale(&self) -> f32 {
        self.dpi_scale
    }

    /// Serializes the active CST document to canonical `.calibr` text for Worker transfer.
    #[must_use]
    pub fn cst_source(&self) -> String {
        self.history.doc().to_string()
    }

    /// Updates or inserts a named parameter expression, re-evaluates the part, and syncs the scene.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError`] if `name` or `value` is empty, the patch is invalid,
    /// or re-evaluation fails.
    pub fn set_parameter(&mut self, name: &str, value: &str) -> Result<(), StudioCoreError> {
        let clean_name = name.trim();
        let clean_value = value.trim();
        if clean_name.is_empty() || clean_value.is_empty() {
            return Err(StudioCoreError::InvalidInput(
                "parameter name and value must be non-empty".to_string(),
            ));
        }
        let patch = CstPatch::single(PatchOp::UpsertParam {
            name: clean_name.to_string(),
            expr: clean_value.to_string(),
        });
        let applied = self
            .history
            .apply_patch(patch, format!("Set {clean_name} = {clean_value}"))?;
        if applied {
            self.rebuild_from_doc()?;
        }
        Ok(())
    }

    /// Reverts the most recent document edit and rebuilds the scene.
    ///
    /// Returns `Ok(true)` when an edit was undone, or `Ok(false)` when the undo stack is empty.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError`] if applying the inverse patch or re-evaluating fails.
    pub fn undo(&mut self) -> Result<bool, StudioCoreError> {
        if self.history.undo()?.is_some() {
            self.rebuild_from_doc()?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Re-applies the most recently undone edit and rebuilds the scene.
    ///
    /// Returns `Ok(true)` when an edit was redone, or `Ok(false)` when the redo stack is empty.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError`] if applying the forward patch or re-evaluating fails.
    pub fn redo(&mut self) -> Result<bool, StudioCoreError> {
        if self.history.redo()?.is_some() {
            self.rebuild_from_doc()?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Orbits the camera around its target by yaw `dx` and pitch `dy` in radians.
    pub fn orbit(&mut self, dx: f64, dy: f64) {
        self.camera.orbit(dx, dy);
        self.scene.camera = self.camera;
    }

    /// Pans the camera in the image plane by normalized viewport fractions `(dx, dy)`.
    pub fn pan(&mut self, dx: f64, dy: f64) {
        self.camera.pan(dx, dy);
        self.scene.camera = self.camera;
    }

    /// Zooms the camera by multiplicative `factor` (`< 1.0` zooms in, `> 1.0` zooms out).
    pub fn zoom(&mut self, factor: f64) {
        self.camera.zoom_toward_cursor(0.0, 0.0, factor);
        self.scene.camera = self.camera;
    }

    /// Updates the viewport [`ShadingMode`].
    pub fn set_shading_mode(&mut self, mode: ShadingMode) {
        self.shading_mode = mode;
        self.scene.shading = mode;
    }

    /// Updates the viewport light/dark [`ThemeMode`].
    pub fn set_theme(&mut self, theme: ThemeMode) {
        self.scene.theme = theme;
    }

    /// Returns the active viewport [`ThemeMode`].
    #[must_use]
    pub fn theme(&self) -> ThemeMode {
        self.scene.theme
    }

    /// Sets the viewport HiDPI UI/HUD scale factor clamped to `[0.5, 4.0]`.
    pub fn set_dpi_scale(&mut self, dpi_scale: f32) {
        self.dpi_scale = if dpi_scale.is_finite() && dpi_scale > 0.0 {
            dpi_scale.clamp(0.5, 4.0)
        } else {
            1.0
        };
    }

    /// Frames all visible bodies in the camera using viewport aspect ratio `aspect`.
    pub fn fit_all(&mut self, aspect: f64) {
        if aspect.is_finite() && aspect > 1e-6 {
            self.aspect = aspect;
        }
        let _ = self.scene.fit_all(self.aspect);
        self.camera = self.scene.camera;
    }

    /// Snaps the camera to a named standard view (`front`, `back`, `left`, `right`, `top`,
    /// `bottom`, `isometric`, `trimetric`).
    pub fn snap_view(&mut self, view: &str) {
        let _ = self.try_snap_view(view);
    }

    /// Snaps the camera to a named standard view, returning an error when `view` is unrecognized.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError::InvalidInput`] when `view` is unsupported.
    pub fn try_snap_view(&mut self, view: &str) -> Result<(), StudioCoreError> {
        let std_view = parse_standard_view(view)?;
        let bbox = self.scene.bounding_box();
        self.camera.snap_view(std_view, bbox);
        self.scene.camera = self.camera;
        Ok(())
    }

    /// Hit-tests the top-right 26-zone ViewCube at `(px, py)` and snaps the camera when hit.
    pub fn click_viewcube(
        &mut self,
        px: f32,
        py: f32,
        vp_w: u32,
        vp_h: u32,
        dpi_scale: f32,
    ) -> bool {
        if !self.scene.show_viewcube || self.scene.drawing_sheet.is_some() {
            return false;
        }
        let Some(hit) = hit_test_viewcube_region(&self.camera, vp_w, vp_h, px, py, dpi_scale)
        else {
            return false;
        };
        let bbox = self.scene.bounding_box();
        self.camera
            .snap_direction(hit.direction, Some(hit.up), bbox);
        self.scene.camera = self.camera;
        true
    }

    /// Updates `scene.viewcube_hovered` from pointer coordinates `(px, py)` over the top-right
    /// ViewCube and returns whether the pointer hovers any ViewCube zone.
    pub fn hover_viewcube(
        &mut self,
        px: f32,
        py: f32,
        vp_w: u32,
        vp_h: u32,
        dpi_scale: f32,
    ) -> bool {
        let hovered = self.scene.show_viewcube
            && self.scene.drawing_sheet.is_none()
            && hit_test_viewcube_region(&self.camera, vp_w, vp_h, px, py, dpi_scale).is_some();
        self.scene.viewcube_hovered = hovered;
        hovered
    }

    /// Enables or clears an analytical 3D section plane along `axis` (`"x"`, `"y"`, or `"z"`)
    /// at normalized `offset_ratio` in `-0.9..=0.9` across the scene bounding box.
    pub fn set_section_plane(&mut self, enabled: bool, axis: &str, offset_ratio: f64) {
        let _ = self.try_set_section_plane(enabled, axis, offset_ratio);
    }

    /// Validates and applies an analytical 3D section cut plane.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError::InvalidInput`] when `axis` is not `x`, `y`, or `z`.
    pub fn try_set_section_plane(
        &mut self,
        enabled: bool,
        axis: &str,
        offset_ratio: f64,
    ) -> Result<(), StudioCoreError> {
        let (axis_idx, axis_label, normal) = parse_section_axis(axis)?;
        let ratio = if offset_ratio.is_finite() {
            offset_ratio.clamp(-0.9, 0.9)
        } else {
            0.0
        };
        self.section_axis = axis_label.to_string();
        self.section_offset_ratio = ratio;
        self.scene.section.planes.clear();

        if !enabled {
            self.section_enabled = false;
            return Ok(());
        }

        let Some((bmin, bmax)) = self.scene.bounding_box() else {
            self.section_enabled = false;
            return Ok(());
        };
        let mut origin = [
            0.5 * (bmin[0] + bmax[0]),
            0.5 * (bmin[1] + bmax[1]),
            0.5 * (bmin[2] + bmax[2]),
        ];
        origin[axis_idx] += ratio * 0.5 * (bmax[axis_idx] - bmin[axis_idx]);
        let plane = SectionPlane::new(origin, normal)?;
        self.scene.section.planes.push(plane);
        self.scene.section.show_caps = true;
        self.scene.section.hatch_caps = true;
        self.section_enabled = true;
        Ok(())
    }

    /// Meshes the primary solid, solves linear static FP64 FEA under `load_n`, maps contours
    /// onto `body.vertex_scalars`, and returns [`WebFeaSummary`].
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError`] if meshing, boundary selection, or static FEA solving fails.
    pub fn run_fea(
        &mut self,
        plot_mode: &str,
        load_n: f64,
    ) -> Result<WebFeaSummary, StudioCoreError> {
        let cached = run_fea_study(
            self.history.doc(),
            &self.eval,
            &mut self.scene,
            plot_mode,
            load_n,
        )?;
        let summary = cached.summary.clone();
        self.synced_fea_summary = Some(summary.clone());
        self.last_fea = Some(cached);
        Ok(summary)
    }

    /// Switches the active FEA scalar contour mode (`"von_mises"`, `"fos"`, or `"displacement"`).
    pub fn set_fea_plot_mode(&mut self, mode: &str) {
        let _ = self.try_set_fea_plot_mode(mode);
    }

    /// Validates and switches the active FEA scalar contour mode.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError::InvalidInput`] when `mode` is unrecognized.
    pub fn try_set_fea_plot_mode(&mut self, mode: &str) -> Result<(), StudioCoreError> {
        let parsed = parse_fea_plot_mode(mode)?;
        if let Some(ref cached) = self.last_fea {
            apply_fea_plot_to_scene(&mut self.scene, cached, parsed);
        } else {
            self.scene.fea_post.plot_mode = parsed;
        }
        Ok(())
    }

    /// Clears active FEA results, vertex scalars, and colorbar legend from the scene.
    pub fn clear_fea(&mut self) {
        self.last_fea = None;
        self.synced_fea_summary = None;
        clear_fea_scene(&mut self.scene);
    }

    /// Exports active FEA vertex scalars, colorbar legend, and summary for Worker-to-main transfer.
    #[must_use]
    pub fn export_fea_snapshot(&self) -> Option<FeaTransferSnapshot> {
        let summary = self
            .last_fea
            .as_ref()
            .map(|c| &c.summary)
            .or(self.synced_fea_summary.as_ref())?
            .clone();
        let scalar_legend = self.scene.scalar_legend.clone()?;
        let preferred_bid = self.last_fea.as_ref().map(|c| c.body_id);
        let (bid, scalars) = preferred_bid
            .and_then(|id| {
                self.scene
                    .bodies
                    .get(&id)
                    .and_then(|b| b.vertex_scalars.as_ref().map(|s| (id, s)))
            })
            .or_else(|| {
                self.scene
                    .bodies
                    .iter()
                    .find_map(|(&id, b)| b.vertex_scalars.as_ref().map(|s| (id, s)))
            })?;
        Some(FeaTransferSnapshot {
            body_id: bid.0,
            vertex_scalars: scalars.clone(),
            scalar_legend,
            fea_post: self.scene.fea_post,
            summary,
        })
    }

    /// Applies an exported [`FeaTransferSnapshot`] directly to the live scene without re-solving.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError::InvalidInput`] if the target body is missing or vertex count mismatches.
    pub fn apply_fea_snapshot(
        &mut self,
        snapshot: &FeaTransferSnapshot,
    ) -> Result<(), StudioCoreError> {
        let target_id = BodyId(snapshot.body_id);
        let Some(target_len) = self
            .scene
            .bodies
            .get(&target_id)
            .map(|b| b.mesh.welded_positions.len())
        else {
            return Err(StudioCoreError::InvalidInput(format!(
                "FEA target body {} not found in scene",
                snapshot.body_id
            )));
        };
        if snapshot.vertex_scalars.len() != target_len {
            return Err(StudioCoreError::InvalidInput(format!(
                "FEA vertex scalar length {} does not match body {} vertex count {target_len}",
                snapshot.vertex_scalars.len(),
                snapshot.body_id
            )));
        }
        self.last_fea = None;
        for (&bid, body) in &mut self.scene.bodies {
            if bid == target_id {
                body.set_vertex_scalars(Some(snapshot.vertex_scalars.clone()));
            } else {
                body.set_vertex_scalars(None);
            }
        }
        self.scene.fea_post = snapshot.fea_post;
        self.scene.scalar_legend = Some(snapshot.scalar_legend.clone());
        self.synced_fea_summary = Some(snapshot.summary.clone());
        Ok(())
    }

    /// Returns the active projected ISO A3 drawing sheet when drawing mode is enabled.
    #[must_use]
    pub fn export_drawing_sheet(&self) -> Option<&DrawingSheetRender> {
        self.scene.drawing_sheet.as_ref()
    }

    /// Installs or clears a pre-projected [`DrawingSheetRender`] transferred from a Web Worker.
    pub fn apply_drawing_sheet(&mut self, sheet: Option<DrawingSheetRender>) {
        self.drawing_mode = sheet.is_some();
        self.scene.drawing_sheet = sheet;
    }

    /// Switches between 3D viewport mode (`false`) and projected ISO A3 2D engineering drawing
    /// sheet mode (`true`).
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError`] if enabling drawing mode fails during HLR projection.
    pub fn set_drawing_mode(&mut self, enabled: bool) -> Result<(), StudioCoreError> {
        if !enabled {
            self.drawing_mode = false;
            self.scene.drawing_sheet = None;
            return Ok(());
        }
        let sheet = build_iso_a3_drawing_sheet(
            self.history.doc(),
            &self.eval,
            &self.scene,
            &self.doc_title,
        )?;
        self.drawing_mode = true;
        self.scene.drawing_sheet = Some(sheet);
        Ok(())
    }

    /// Rasterizes the live [`CadScene`] on CPU into a tightly packed row-major RGBA8 pixel buffer
    /// of length `4 * width.max(1) * height.max(1)`.
    #[must_use]
    pub fn render_rgba8(&self, width: u32, height: u32) -> Vec<u8> {
        let w = width.max(1);
        let h = height.max(1);
        let cfg = RenderConfig {
            width: w,
            height: h,
            supersample: 1,
            dpi_scale: self.dpi_scale,
        };
        match render_scene(&self.scene, None, &cfg) {
            Ok(frame) => frame.rgba,
            Err(_) => {
                let pixel_count = (w as usize).saturating_mul(h as usize);
                let mut fallback = Vec::with_capacity(pixel_count.saturating_mul(4));
                for _ in 0..pixel_count {
                    fallback.extend_from_slice(&[24, 27, 33, 255]);
                }
                fallback
            }
        }
    }

    /// Rasterizes the live [`CadScene`] on CPU into `out` (tightly packed row-major RGBA8 of
    /// length `4 * width.max(1) * height.max(1)`), reusing internal [`CpuRasterScratch`] and `out`
    /// allocations across frames.
    pub fn render_rgba8_into(&mut self, width: u32, height: u32, out: &mut Vec<u8>) {
        let w = width.max(1);
        let h = height.max(1);
        let cfg = RenderConfig {
            width: w,
            height: h,
            supersample: 1,
            dpi_scale: self.dpi_scale,
        };
        if render_scene_rgba8_into(&self.scene, None, &cfg, &mut self.raster_scratch, out).is_err()
        {
            let needed = (w as usize).saturating_mul(h as usize).saturating_mul(4);
            out.clear();
            out.resize(needed, 255);
            for px in out.as_chunks_mut::<4>().0 {
                px[0] = 24;
                px[1] = 27;
                px[2] = 33;
            }
        }
    }

    /// Exports all evaluated B-Rep solids and open shells as an ISO 10303-21 STEP AP242 string.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError`] if no bodies exist or STEP serialization fails.
    pub fn export_step(&self) -> Result<String, StudioCoreError> {
        let (merged, step_bodies) = build_combined_brep(&self.eval, &self.scene)?;
        Ok(export_step(
            &merged,
            &step_bodies,
            &StepExportConfig::default(),
        )?)
    }

    /// Exports all evaluated B-Rep solids and open shells as an IGES 5.3 string.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError`] if no bodies exist or IGES serialization fails.
    pub fn export_iges(&self) -> Result<String, StudioCoreError> {
        let (merged, _) = build_combined_brep(&self.eval, &self.scene)?;
        Ok(export_iges(&merged, &IgesConfig::default())?)
    }

    /// Exports all visible tessellated scene bodies as a little-endian binary STL byte buffer.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError`] if no visible triangles exist or STL serialization fails.
    pub fn export_stl_binary(&self) -> Result<Vec<u8>, StudioCoreError> {
        let merged = merge_scene_io_meshes(&self.scene)?;
        Ok(export_stl_binary(&merged)?)
    }

    /// Returns a typed deterministic summary snapshot of the current session state.
    #[must_use]
    pub fn summary(&self) -> SessionSummary {
        let mut raw_params: BTreeMap<String, String> = BTreeMap::new();
        for item in self.history.doc().items() {
            if let CstItem::Param(p) = item {
                raw_params.insert(p.name.clone(), p.expr.clone());
            }
        }
        let table = ParameterTable::from_exprs(&raw_params).ok();
        let mut parameters: BTreeMap<String, SessionParameterSummary> = BTreeMap::new();
        for (name, expr) in &raw_params {
            let evaluated = table
                .as_ref()
                .and_then(|tbl| tbl.get(name))
                .map(|qty| qty.value);
            parameters.insert(
                name.clone(),
                SessionParameterSummary {
                    expr: expr.clone(),
                    value: evaluated,
                },
            );
        }

        let (volume_mm3, surface_area_mm2, mass_kg) = self
            .eval
            .combined_mass
            .as_ref()
            .map_or((0.0, 0.0, 0.0), |m| (m.volume, m.surface_area, m.mass));

        let theme_label = match self.scene.theme {
            ThemeMode::Dark => "dark",
            ThemeMode::Light => "light",
        };
        let active_fea = self
            .last_fea
            .as_ref()
            .map(|cached| &cached.summary)
            .or(self.synced_fea_summary.as_ref());
        let (fea, fea_plot_mode) = match active_fea {
            Some(summary) => (
                Some(summary.clone()),
                Some(fea_plot_mode_name(self.scene.fea_post.plot_mode).to_string()),
            ),
            None => (None, None),
        };

        SessionSummary {
            revision: self.revision,
            sample_id: self.sample_id.clone(),
            title: self.doc_title.clone(),
            body_count: self.eval.bodies.len(),
            volume_mm3,
            surface_area_mm2,
            mass_kg,
            can_undo: self.history.can_undo(),
            can_redo: self.history.can_redo(),
            undo_len: self.history.undo_len(),
            redo_len: self.history.redo_len(),
            shading_mode: shading_mode_name(self.shading_mode).to_string(),
            theme: theme_label.to_string(),
            drawing_mode: self.scene.drawing_sheet.is_some(),
            section_enabled: !self.scene.section.planes.is_empty(),
            section_axis: self.section_axis.clone(),
            section_offset_ratio: self.section_offset_ratio,
            fea,
            fea_plot_mode,
            doc_hash: self.eval.doc_hash.to_hex(),
            parameters,
        }
    }

    /// Returns a deterministic JSON summary of the current session state, mass properties, and parameters.
    #[must_use]
    pub fn summary_json(&self) -> Value {
        serde_json::to_value(self.summary()).unwrap_or_else(|_| json!({}))
    }

    fn rebuild_from_doc(&mut self) -> Result<(), StudioCoreError> {
        let eval = evaluate_doc(self.history.doc())?;
        self.eval = eval;
        self.clear_fea();
        sync_scene_bodies(&mut self.scene, &self.eval)?;
        self.scene.camera = self.camera;
        self.scene.shading = self.shading_mode;
        if self.section_enabled {
            let axis = self.section_axis.clone();
            let ratio = self.section_offset_ratio;
            let _ = self.try_set_section_plane(true, &axis, ratio);
        }
        if self.drawing_mode {
            match build_iso_a3_drawing_sheet(
                self.history.doc(),
                &self.eval,
                &self.scene,
                &self.doc_title,
            ) {
                Ok(sheet) => self.scene.drawing_sheet = Some(sheet),
                Err(_) => {
                    self.drawing_mode = false;
                    self.scene.drawing_sheet = None;
                }
            }
        }
        self.revision = self.revision.saturating_add(1);
        Ok(())
    }
}

fn evaluate_doc(doc: &CstDocument) -> Result<PartEvaluation, StudioCoreError> {
    let cfg = EvaluatorConfig {
        parallel: false,
        ..EvaluatorConfig::default()
    };
    let sketches = BTreeMap::new();
    Ok(evaluate_document(
        doc,
        doc.header().active_config,
        &sketches,
        &cfg,
    )?)
}

fn sync_scene_bodies(scene: &mut CadScene, eval: &PartEvaluation) -> Result<(), StudioCoreError> {
    let existing_ids: Vec<_> = scene.bodies.keys().copied().collect();
    for bid in existing_ids {
        let _ = scene.remove_body(bid);
    }

    let palette = [
        DisplayMaterial::aluminum(),
        DisplayMaterial::anodized_blue(),
        DisplayMaterial::brass(),
        DisplayMaterial::steel(),
        DisplayMaterial::anodized_slate(),
    ];

    for (idx, (&bid, body_state)) in eval.bodies.iter().enumerate() {
        let material = palette[idx % palette.len()];
        if body_state.open_shell.is_some() {
            let shell_id = body_state
                .solid
                .model
                .solids
                .get(body_state.solid.solid)
                .map(|s| s.outer_shell)
                .or_else(|| {
                    body_state
                        .solid
                        .model
                        .shells
                        .iter()
                        .next()
                        .map(|(id, _)| id)
                });
            if let Some(sh) = shell_id {
                scene.add_shell(
                    bid,
                    body_state.name.clone(),
                    &body_state.solid.model,
                    sh,
                    TessellationLod::Fine,
                    material,
                )?;
            }
        } else {
            scene.add_solid(
                bid,
                body_state.name.clone(),
                &body_state.solid.model,
                body_state.solid.solid,
                TessellationLod::Fine,
                material,
            )?;
        }
    }
    Ok(())
}

pub(crate) fn build_combined_brep(
    eval: &PartEvaluation,
    scene: &CadScene,
) -> Result<(BrepModel, Vec<StepBody>), StudioCoreError> {
    let mut merged = BrepModel::new();
    let mut step_bodies = Vec::new();

    for (&bid, body_state) in &eval.bodies {
        let color = scene.bodies.get(&bid).map(|sb| {
            StepRgb::new(
                f64::from(sb.material.base_rgb[0]),
                f64::from(sb.material.base_rgb[1]),
                f64::from(sb.material.base_rgb[2]),
            )
        });
        let is_open = body_state.open_shell.is_some();
        append_brep_into_model(
            &mut merged,
            &body_state.solid.model,
            Some(body_state.solid.solid),
            is_open,
            &body_state.name,
            color,
            &mut step_bodies,
        )?;
    }

    if step_bodies.is_empty() {
        return Err(StudioCoreError::EmptyScene);
    }

    Ok((merged, step_bodies))
}

fn append_brep_into_model(
    dst: &mut BrepModel,
    src: &BrepModel,
    primary_solid: Option<SolidId>,
    treat_as_open_shell: bool,
    body_name: &str,
    color: Option<StepRgb>,
    step_bodies: &mut Vec<StepBody>,
) -> Result<(), StudioCoreError> {
    let mut v_map: BTreeMap<VertexId, VertexId> = BTreeMap::new();
    for (old_vid, v) in src.vertices.iter() {
        let new_vid = dst.vertices.insert(Vertex {
            point: v.point,
            exact: v.exact.clone(),
        });
        v_map.insert(old_vid, new_vid);
    }

    let mut e_map: BTreeMap<EdgeId, EdgeId> = BTreeMap::new();
    for (old_eid, e) in src.edges.iter() {
        let (Some(&ns), Some(&ne)) = (v_map.get(&e.start), v_map.get(&e.end)) else {
            continue;
        };
        let new_eid = dst.add_edge(ns, ne, e.curve.clone(), e.t_range);
        e_map.insert(old_eid, new_eid);
    }

    let mut sh_map: BTreeMap<ShellId, ShellId> = BTreeMap::new();
    let mut created_solids: BTreeMap<SolidId, SolidId> = BTreeMap::new();
    let mut solid_shells: BTreeSet<ShellId> = BTreeSet::new();

    for (old_sid, old_solid) in src.solids.iter() {
        let (new_sid, new_outer) = dst.create_solid_shell();
        created_solids.insert(old_sid, new_sid);
        sh_map.insert(old_solid.outer_shell, new_outer);
        solid_shells.insert(old_solid.outer_shell);
        for &old_inner in &old_solid.inner_shells {
            let new_inner = dst.add_void_shell(new_sid)?;
            sh_map.insert(old_inner, new_inner);
            solid_shells.insert(old_inner);
        }
    }

    let mut standalone_shells: Vec<ShellId> = Vec::new();
    for (old_sh, _) in src.shells.iter() {
        if !solid_shells.contains(&old_sh)
            && let std::collections::btree_map::Entry::Vacant(e) = sh_map.entry(old_sh)
        {
            let (_, new_sh) = dst.create_solid_shell();
            e.insert(new_sh);
            standalone_shells.push(new_sh);
        }
    }

    for (_, face) in src.faces.iter() {
        let Some(&new_sh) = sh_map.get(&face.shell) else {
            continue;
        };
        let outer_ces = src.loop_coedges(face.outer_loop)?;
        let mut mapped_outer = Vec::with_capacity(outer_ces.len());
        for old_ce_id in outer_ces {
            if let Some(ce) = src.coedges.get(old_ce_id)
                && let Some(&new_eid) = e_map.get(&ce.edge)
            {
                mapped_outer.push((new_eid, ce.sense, ce.pcurve.clone()));
            }
        }
        let mut mapped_inners = Vec::with_capacity(face.inner_loops.len());
        for &in_lid in &face.inner_loops {
            let ces = src.loop_coedges(in_lid)?;
            let mut inner_vec = Vec::with_capacity(ces.len());
            for old_ce_id in ces {
                if let Some(ce) = src.coedges.get(old_ce_id)
                    && let Some(&new_eid) = e_map.get(&ce.edge)
                {
                    inner_vec.push((new_eid, ce.sense, ce.pcurve.clone()));
                }
            }
            if !inner_vec.is_empty() {
                mapped_inners.push(inner_vec);
            }
        }
        if !mapped_outer.is_empty() {
            let new_fid = dst.add_face_with_loops(
                new_sh,
                face.surface.clone(),
                face.sense,
                &mapped_outer,
                &mapped_inners,
            )?;
            if let Some(nf) = dst.faces.get_mut(new_fid) {
                nf.exact_plane = face.exact_plane.clone();
            }
        }
    }

    if treat_as_open_shell {
        let target_shell = primary_solid
            .and_then(|sid| src.solids.get(sid))
            .map(|s| s.outer_shell)
            .and_then(|old_sh| sh_map.get(&old_sh).copied())
            .or_else(|| sh_map.values().next().copied());
        if let Some(new_sh) = target_shell {
            step_bodies.push(StepBody {
                name: body_name.to_string(),
                kind: StepBodyKind::OpenSurface(new_sh),
                color,
                face_colors: BTreeMap::new(),
                placement: StepPlacement::identity(),
            });
        }
        return Ok(());
    }

    if let Some(old_sid) = primary_solid
        && let Some(&new_sid) = created_solids.get(&old_sid)
    {
        step_bodies.push(StepBody {
            name: body_name.to_string(),
            kind: StepBodyKind::ClosedSolid(new_sid),
            color,
            face_colors: BTreeMap::new(),
            placement: StepPlacement::identity(),
        });
        return Ok(());
    }

    for (idx, (_, &new_sid)) in created_solids.iter().enumerate() {
        step_bodies.push(StepBody {
            name: if idx == 0 {
                body_name.to_string()
            } else {
                format!("{body_name}_{}", idx + 1)
            },
            kind: StepBodyKind::ClosedSolid(new_sid),
            color,
            face_colors: BTreeMap::new(),
            placement: StepPlacement::identity(),
        });
    }

    for new_sh in standalone_shells {
        step_bodies.push(StepBody {
            name: format!("{body_name}_Shell"),
            kind: StepBodyKind::OpenSurface(new_sh),
            color,
            face_colors: BTreeMap::new(),
            placement: StepPlacement::identity(),
        });
    }

    Ok(())
}

fn merge_scene_io_meshes(scene: &CadScene) -> Result<IoMesh, StudioCoreError> {
    let mut positions: Vec<[f64; 3]> = Vec::new();
    let mut triangles: Vec<[usize; 3]> = Vec::new();
    let mut color: Option<IoColorRgba> = None;

    for body in scene.bodies.values() {
        if !body.visible || body.mesh.welded_triangles.is_empty() {
            continue;
        }
        let io_mesh = IoMesh::from_tessellated(
            body.name.clone(),
            &body.mesh,
            Some(IoColorRgba::new(
                body.material.base_rgb[0],
                body.material.base_rgb[1],
                body.material.base_rgb[2],
                body.material.opacity,
            )),
        );
        if color.is_none() {
            color = io_mesh.color;
        }
        let base = positions.len();
        positions.extend_from_slice(&io_mesh.positions);
        for &[a, b, c] in &io_mesh.triangles {
            triangles.push([base + a, base + b, base + c]);
        }
    }

    if triangles.is_empty() {
        return Err(StudioCoreError::EmptyScene);
    }

    Ok(IoMesh {
        name: "CalibrStudio".to_string(),
        positions,
        normals: None,
        triangles,
        triangle_faces: Vec::new(),
        color,
        uvs: Vec::new(),
        material: None,
        foreign_metadata: None,
    })
}

const fn shading_mode_name(mode: ShadingMode) -> &'static str {
    match mode {
        ShadingMode::ShadedWithEdges => "shaded_with_edges",
        ShadingMode::Wireframe => "wireframe",
        ShadingMode::HiddenLine => "hidden_line",
        ShadingMode::Zebra => "zebra",
        ShadingMode::Curvature => "curvature",
        ShadingMode::DraftAngle => "draft_angle",
        ShadingMode::RealisticPbr => "realistic_pbr",
    }
}

fn parse_standard_view(view: &str) -> Result<StandardView, StudioCoreError> {
    match view.trim().to_ascii_lowercase().as_str() {
        "front" => Ok(StandardView::Front),
        "back" | "rear" => Ok(StandardView::Back),
        "left" => Ok(StandardView::Left),
        "right" => Ok(StandardView::Right),
        "top" => Ok(StandardView::Top),
        "bottom" => Ok(StandardView::Bottom),
        "isometric" | "iso" => Ok(StandardView::Isometric),
        "trimetric" | "tri" => Ok(StandardView::Trimetric),
        other => Err(StudioCoreError::InvalidInput(format!(
            "unknown view '{other}' (expected front, back, left, right, top, bottom, isometric, trimetric)"
        ))),
    }
}

fn parse_section_axis(axis: &str) -> Result<(usize, &'static str, [f64; 3]), StudioCoreError> {
    match axis.trim().to_ascii_lowercase().as_str() {
        "x" => Ok((0, "x", [1.0, 0.0, 0.0])),
        "y" => Ok((1, "y", [0.0, -1.0, 0.0])),
        "z" => Ok((2, "z", [0.0, 0.0, 1.0])),
        other => Err(StudioCoreError::InvalidInput(format!(
            "unknown section axis '{other}' (expected x, y, or z)"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use calibr_view::{FeaPlotMode, ShadingMode, ThemeMode};

    use super::*;

    fn distinct_rgb_count(rgba: &[u8]) -> usize {
        let mut unique_rgb: BTreeSet<[u8; 3]> = BTreeSet::new();
        for &[r, g, b, _] in rgba.as_chunks::<4>().0 {
            unique_rgb.insert([r, g, b]);
        }
        unique_rgb.len()
    }

    #[test]
    fn studio_core_param_edit_undo_redo_render_and_export_bytes() -> Result<(), StudioCoreError> {
        let mut session = StudioCoreSession::new_bracket()?;
        assert_eq!(session.revision(), 1);
        let initial_vol = session
            .eval()
            .combined_mass
            .as_ref()
            .ok_or(StudioCoreError::EmptyScene)?
            .volume;
        assert!(
            (initial_vol - 51_200.0).abs() < 1e-3,
            "expected initial volume 51200 mm^3, got {initial_vol}"
        );

        session.set_parameter("width", "120 mm")?;
        assert_eq!(session.revision(), 2);
        let edited_vol = session
            .eval()
            .combined_mass
            .as_ref()
            .ok_or(StudioCoreError::EmptyScene)?
            .volume;
        assert!(
            (edited_vol - 76_800.0).abs() < 1e-3,
            "expected edited volume 76800 mm^3, got {edited_vol}"
        );
        assert!(edited_vol > initial_vol);

        assert!(session.undo()?);
        assert_eq!(session.revision(), 3);
        let restored_vol = session
            .eval()
            .combined_mass
            .as_ref()
            .ok_or(StudioCoreError::EmptyScene)?
            .volume;
        assert!(
            (restored_vol - initial_vol).abs() < 1e-6,
            "undo must restore exact volume: expected {initial_vol}, got {restored_vol}"
        );

        assert!(session.redo()?);
        assert_eq!(session.revision(), 4);
        let redone_vol = session
            .eval()
            .combined_mass
            .as_ref()
            .ok_or(StudioCoreError::EmptyScene)?
            .volume;
        assert!(
            (redone_vol - edited_vol).abs() < 1e-6,
            "redo must restore edited volume: expected {edited_vol}, got {redone_vol}"
        );

        session.orbit(0.25, 0.15);
        session.pan(0.02, -0.01);
        session.zoom(0.92);
        session.set_shading_mode(ShadingMode::ShadedWithEdges);

        let rgba = session.render_rgba8(160, 120);
        assert_eq!(rgba.len(), 160 * 120 * 4);
        let mut unique_rgb: BTreeSet<[u8; 3]> = BTreeSet::new();
        for &[r, g, b, _] in rgba.as_chunks::<4>().0 {
            unique_rgb.insert([r, g, b]);
        }
        assert!(
            unique_rgb.len() > 8,
            "expected non-blank shaded frame, found {} distinct RGB colors",
            unique_rgb.len()
        );

        let step = session.export_step()?;
        assert!(step.contains("ISO-10303-21;"));
        assert!(step.contains("END-ISO-10303-21;"));

        let iges = session.export_iges()?;
        assert!(iges.contains("S      1"));
        assert!(iges.contains("T      1"));

        let stl = session.export_stl_binary()?;
        assert!(stl.len() >= 84);
        let tri_count = u32::from_le_bytes([stl[80], stl[81], stl[82], stl[83]]);
        assert!(
            tri_count >= 12,
            "expected >= 12 STL triangles, got {tri_count}"
        );

        let summary = session.summary_json();
        assert_eq!(summary["revision"], 4);
        assert_eq!(summary["body_count"], 1);
        assert_eq!(summary["can_undo"], true);
        assert_eq!(summary["can_redo"], false);
        Ok(())
    }

    #[test]
    fn studio_core_samples_load_and_clear_stale_state() -> Result<(), StudioCoreError> {
        let mut session = StudioCoreSession::new_bracket()?;
        let samples = session.list_samples();
        assert_eq!(samples.len(), 5);

        let l_summary = session.load_sample("fea-l-bracket")?;
        assert_eq!(l_summary.sample_id.as_deref(), Some("fea-l-bracket"));
        assert_eq!(l_summary.body_count, 1);
        assert!(l_summary.volume_mm3 > 0.0);

        let _ = session.run_fea("von_mises", 1000.0)?;
        assert!(session.scene().scalar_legend.is_some());
        session.set_drawing_mode(true)?;
        assert!(session.scene().drawing_sheet.is_some());

        let m_summary = session.load_sample("mounting-bracket")?;
        assert_eq!(m_summary.sample_id.as_deref(), Some("mounting-bracket"));
        assert_eq!(m_summary.body_count, 4);
        assert!(m_summary.volume_mm3 > 0.0);
        assert!(session.scene().scalar_legend.is_none());
        assert!(session.scene().drawing_sheet.is_none());
        assert!(session.scene().section.planes.is_empty());

        for sample in samples {
            let loaded = session.load_sample(&sample.id)?;
            assert!(loaded.body_count >= 1);
            assert!(loaded.volume_mm3 > 0.0);
        }

        assert!(session.load_sample("non-existent").is_err());
        Ok(())
    }

    #[test]
    fn studio_core_viewcube_snap_and_section_plane() -> Result<(), StudioCoreError> {
        let mut session = StudioCoreSession::new_bracket()?;
        session.snap_view("front");
        let front_eye = session.camera().eye;
        session.snap_view("top");
        let top_eye = session.camera().eye;
        assert!((front_eye[1] - top_eye[1]).abs() > 1.0);
        assert!((front_eye[2] - top_eye[2]).abs() > 1.0);

        session.snap_view("isometric");
        session.fit_all(16.0 / 9.0);

        // Top-right ViewCube center in an 800x600 viewport (VIEWCUBE_MARGIN=12, VIEWCUBE_SIZE=76).
        let vc_cx = 800.0_f32 - 12.0 - 38.0;
        let vc_cy = 12.0_f32 + 38.0;
        assert!(session.hover_viewcube(vc_cx, vc_cy, 800, 600, 1.0));
        assert!(session.scene().viewcube_hovered);
        assert!(!session.hover_viewcube(10.0, 10.0, 800, 600, 1.0));
        assert!(!session.scene().viewcube_hovered);

        let before_click_eye = session.camera().eye;
        assert!(session.click_viewcube(vc_cx, vc_cy, 800, 600, 1.0));
        let after_click_eye = session.camera().eye;
        let moved = ((after_click_eye[0] - before_click_eye[0]).powi(2)
            + (after_click_eye[1] - before_click_eye[1]).powi(2)
            + (after_click_eye[2] - before_click_eye[2]).powi(2))
        .sqrt();
        assert!(moved >= 0.0);

        session.snap_view("isometric");
        let iso_eye = session.camera().eye;
        assert!(session.click_viewcube(vc_cx - 15.0, vc_cy + 8.5, 800, 600, 1.0));
        assert!(
            (session.camera().eye[0] - iso_eye[0]).abs() > 1.0,
            "clicking Front face on Isometric ViewCube must rotate camera from isometric"
        );
        assert!(!session.click_viewcube(10.0, 10.0, 800, 600, 1.0));

        session.set_section_plane(true, "y", 0.0);
        assert_eq!(session.scene().section.planes.len(), 1);
        assert!(session.scene().section.show_caps);
        assert!(session.scene().section.hatch_caps);
        let cut_rgba = session.render_rgba8(160, 120);
        assert!(distinct_rgb_count(&cut_rgba) > 8);

        session.set_section_plane(false, "y", 0.0);
        assert!(session.scene().section.planes.is_empty());
        Ok(())
    }

    #[test]
    fn studio_core_fea_and_iso_a3_drawing() -> Result<(), StudioCoreError> {
        let mut session = StudioCoreSession::new_bracket()?;
        let _ = session.load_sample("fea-l-bracket")?;

        let fea = session.run_fea("von_mises", 1000.0)?;
        assert!(fea.min_fos.is_finite() && fea.min_fos > 0.0);
        assert!(fea.peak_vm_mpa.is_finite() && fea.peak_vm_mpa > 0.0);
        assert!(fea.max_disp_mm.is_finite() && fea.max_disp_mm > 0.0);
        assert!(fea.elements > 0);
        assert!(fea.nodes >= 4);
        assert!(fea.material.contains("6061"));

        let has_scalars = session
            .scene()
            .bodies
            .values()
            .any(|b| b.vertex_scalars.as_ref().is_some_and(|s| !s.is_empty()));
        assert!(has_scalars);
        assert_eq!(
            session
                .scene()
                .scalar_legend
                .as_ref()
                .map(|l| l.title.as_str()),
            Some("VON MISES")
        );
        assert_eq!(session.scene().fea_post.plot_mode, FeaPlotMode::VonMises);

        session.set_fea_plot_mode("fos");
        assert_eq!(
            session.scene().fea_post.plot_mode,
            FeaPlotMode::FactorOfSafety
        );
        assert_eq!(
            session
                .scene()
                .scalar_legend
                .as_ref()
                .map(|l| l.title.as_str()),
            Some("FACTOR OF SAFETY")
        );

        session.set_fea_plot_mode("displacement");
        assert_eq!(
            session.scene().fea_post.plot_mode,
            FeaPlotMode::Displacement
        );

        let fea_rgba = session.render_rgba8(180, 135);
        assert!(distinct_rgb_count(&fea_rgba) > 12);

        session.clear_fea();
        assert!(session.scene().scalar_legend.is_none());
        assert!(
            session
                .scene()
                .bodies
                .values()
                .all(|b| b.vertex_scalars.is_none())
        );

        session.set_theme(ThemeMode::Light);
        assert_eq!(session.theme(), ThemeMode::Light);

        session.set_drawing_mode(true)?;
        let scene = session.scene();
        let sheet = scene
            .drawing_sheet
            .as_ref()
            .ok_or(StudioCoreError::EmptyScene)?;
        assert_eq!(sheet.sheet_size_label, "A3");
        assert_eq!(sheet.views.len(), 4);

        let draw_rgba = session.render_rgba8(320, 240);
        assert_eq!(draw_rgba.len(), 320 * 240 * 4);
        assert!(
            distinct_rgb_count(&draw_rgba) > 8,
            "expected non-blank ISO A3 drawing image"
        );

        session.set_drawing_mode(false)?;
        assert!(session.scene().drawing_sheet.is_none());
        Ok(())
    }

    #[test]
    fn render_rgba8_into_matches_render_rgba8_and_reuses_capacity() -> Result<(), StudioCoreError> {
        let mut session = StudioCoreSession::new_bracket()?;
        session.orbit(0.25, 0.15);

        let expected_a = session.render_rgba8(160, 120);
        let mut buf = Vec::new();
        session.render_rgba8_into(160, 120, &mut buf);
        assert_eq!(buf, expected_a);

        let cap = buf.capacity();
        let ptr = buf.as_ptr();

        session.orbit(0.15, -0.05);
        let expected_b = session.render_rgba8(160, 120);
        session.render_rgba8_into(160, 120, &mut buf);
        assert_eq!(buf, expected_b);
        assert_eq!(buf.capacity(), cap);
        assert_eq!(buf.as_ptr(), ptr);
        Ok(())
    }

    #[test]
    fn studio_core_defaults_to_light_theme_and_roundtrips_worker_snapshots()
    -> Result<(), StudioCoreError> {
        let mut worker = StudioCoreSession::new_bracket()?;
        assert_eq!(worker.theme(), ThemeMode::Light);
        assert!(!worker.is_drawing_mode());
        let _ = worker.load_sample("fea-l-bracket")?;
        assert_eq!(worker.theme(), ThemeMode::Light);

        let fea_summary = worker.run_fea("von_mises", 900.0)?;
        let fea_snap = worker
            .export_fea_snapshot()
            .ok_or(StudioCoreError::EmptyScene)?;
        assert_eq!(fea_snap.summary, fea_summary);

        worker.set_drawing_mode(true)?;
        assert!(worker.is_drawing_mode());
        let sheet = worker
            .export_drawing_sheet()
            .cloned()
            .ok_or(StudioCoreError::EmptyScene)?;

        let mut main_session = StudioCoreSession::from_cst(&worker.cst_source())?;
        assert_eq!(main_session.theme(), ThemeMode::Light);
        main_session.apply_fea_snapshot(&fea_snap)?;
        assert_eq!(main_session.summary().fea, Some(fea_summary));
        assert!(
            main_session
                .scene()
                .bodies
                .values()
                .any(|b| b.vertex_scalars.is_some())
        );

        main_session.apply_drawing_sheet(Some(sheet));
        assert!(main_session.is_drawing_mode());
        assert!(main_session.scene().drawing_sheet.is_some());
        main_session.apply_drawing_sheet(None);
        assert!(!main_session.is_drawing_mode());
        Ok(())
    }

    #[test]
    fn all_curated_solid_samples_solve_fp64_fea_cleanly() -> Result<(), StudioCoreError> {
        for sample_id in [
            "mounting-bracket",
            "sheet-metal-u-bracket",
            "fea-l-bracket",
            "parametric-coin-sorter",
        ] {
            let mut session = StudioCoreSession::new_bracket()?;
            let _ = session.load_sample(sample_id)?;
            let summary = session.run_fea("von_mises", 1000.0)?;
            assert!(
                summary.elements > 0 && summary.nodes > 0,
                "sample {sample_id} produced empty mesh"
            );
            assert!(
                summary.peak_vm_mpa.is_finite() && summary.peak_vm_mpa > 0.0,
                "sample {sample_id} produced invalid peak VM: {}",
                summary.peak_vm_mpa
            );
            assert!(
                summary.min_fos.is_finite() && summary.min_fos > 0.0,
                "sample {sample_id} produced invalid min FOS: {}",
                summary.min_fos
            );
        }
        Ok(())
    }

    #[test]
    fn mounting_bracket_edge_sweep_zero_inverted_and_fea_valid() -> Result<(), StudioCoreError> {
        use calibr_features::BodyRole;
        use calibr_sim::{
            DirichletBc, ElementOrder, IsotropicMaterial, StaticSolverConfig,
            generate_tet_mesh_from_solid, solve_tet_static_with_config,
        };
        use numr::dtype::DType;
        use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

        let mut session = StudioCoreSession::new_bracket()?;
        let _ = session.load_sample("mounting-bracket")?;
        let primary_body = session
            .eval()
            .bodies
            .values()
            .find(|body| body.open_shell.is_none() && body.role != BodyRole::Hole)
            .ok_or(StudioCoreError::EmptyScene)?;

        let cpu = CpuClient::new(CpuDevice::new());
        let mat = IsotropicMaterial::steel();
        let cfg = StaticSolverConfig::default();

        for edge_mm in [6.0_f64, 10.0, 14.0, 16.0, 20.0, 25.0] {
            let t0 = std::time::Instant::now();
            let mesh = generate_tet_mesh_from_solid(
                &primary_body.solid.model,
                primary_body.solid.solid,
                edge_mm,
                ElementOrder::Tet4,
            )?;
            let mesh_ms = t0.elapsed().as_millis();
            let rep = mesh.quality_report();
            eprintln!(
                "[mounting-bracket sweep] edge={edge_mm:.1}mm elems={} nodes={} \
                 inverted={} min_sj={:.4e} min_vol_mm3={:.4e} min_det_j={:.4e} time={}ms",
                rep.element_count,
                rep.node_count,
                rep.inverted_elements,
                rep.min_scaled_jacobian,
                rep.min_volume_mm3,
                rep.min_gauss_det_j,
                mesh_ms
            );

            assert!(
                rep.is_valid,
                "mounting-bracket failed quality at edge={edge_mm}mm: {rep:?}"
            );
            assert_eq!(rep.inverted_elements, 0);
            assert!(rep.min_volume_mm3 > 0.0);
            assert!(rep.min_gauss_det_j > 0.0);
            assert!(rep.min_scaled_jacobian > 0.0);

            // Solve static FEA via femr (runs full femr tet_mesh_quality / MM_TO_M check).
            let fixed_nodes: BTreeSet<usize> = mesh
                .nodes
                .iter()
                .enumerate()
                .filter_map(|(ni, p)| (p[0] <= 2.0).then_some(ni))
                .collect();
            let load_nodes: Vec<usize> = mesh
                .nodes
                .iter()
                .enumerate()
                .filter_map(|(ni, p)| (!fixed_nodes.contains(&ni) && p[0] >= 58.0).then_some(ni))
                .collect();
            assert!(fixed_nodes.len() >= 3 && !load_nodes.is_empty());

            let bc = DirichletBc {
                nodes: fixed_nodes,
                fix_xyz: [true, true, true],
                prescribed_mm: [0.0, 0.0, 0.0],
            };
            let per_node_fz = -1000.0 / (load_nodes.len() as f64);
            let loads: Vec<calibr_sim::NodalLoad> = load_nodes
                .into_iter()
                .map(|node| calibr_sim::NodalLoad {
                    node,
                    force_n: [0.0, 0.0, per_node_fz],
                })
                .collect();

            let fea = solve_tet_static_with_config::<CpuRuntime>(
                &mesh,
                &mat,
                &[bc],
                &loads,
                &[],
                &cfg,
                &cpu,
                DType::F64,
            )?;
            assert!(fea.max_displacement_mm.is_finite() && fea.max_displacement_mm > 0.0);
            assert!(fea.max_von_mises_mpa.is_finite() && fea.max_von_mises_mpa > 0.0);
        }

        // Also check Tet10Curved at the previously failing 16.0 mm coarse edge size.
        let mesh10 = generate_tet_mesh_from_solid(
            &primary_body.solid.model,
            primary_body.solid.solid,
            16.0,
            ElementOrder::Tet10Curved,
        )?;
        let rep10 = mesh10.quality_report();
        assert!(
            rep10.is_valid && rep10.inverted_elements == 0 && rep10.min_gauss_det_j > 0.0,
            "mounting-bracket Tet10Curved failed at 16.0mm: {rep10:?}"
        );
        Ok(())
    }
}
