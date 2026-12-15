//! `StudioState` document import/export and slicer hand-off.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use calibr::model::{BodyId, CstDocument, CstPatch, FeatureDecl, ModelStore, PatchOp};

use super::palette::profile_outer_points_cst;
use super::{BodyTreeRow, InspectorPanel, StudioState, shared_axp_tokio_rt};
use crate::document::{
    CommandHistory, ImportedFileResult, count_scene_faces, default_material_for_index,
    export_scene_with_eval_and_meshes, import_file_from_disk, is_preview_ghost_body,
    strip_preview_ghost_bodies, tessellated_to_half_edge,
};
use crate::error::AppError;

impl StudioState {
    /// Opens `InspectorPanel::ExportModal` populated with real scene face/triangle counts.
    pub fn open_export_modal(&mut self) {
        let tri_count: usize = self
            .scene
            .bodies
            .values()
            .filter(|b| b.visible && !is_preview_ghost_body(&b.name))
            .map(|b| b.mesh.welded_triangles.len())
            .sum();
        let face_count = count_scene_faces(&self.scene);
        self.inspector = InspectorPanel::ExportModal {
            active_format: "STEP AP242".to_string(),
            unit: self.unit_label.clone(),
            lod_fine: true,
            tri_count,
            face_count,
            est_bytes: (tri_count * 50 + face_count * 512).max(2048),
        };
    }

    /// Writes the active export format to `path` on disk and reports exact written bytes.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if serialization or filesystem write fails.
    pub fn export_to_disk(&mut self, path: &Path) -> Result<usize, AppError> {
        let (fmt, unit) = match &self.inspector {
            InspectorPanel::ExportModal {
                active_format,
                unit,
                ..
            } => (active_format.clone(), unit.clone()),
            _ => ("STEP AP242".to_string(), self.unit_label.clone()),
        };
        let bytes = export_scene_with_eval_and_meshes(
            &self.scene,
            self.last_eval.as_deref(),
            &self.mesh_bodies,
            &self.converted_brep_bodies,
            &fmt,
            &unit,
            path,
        )?;
        self.inspector = InspectorPanel::Hidden;
        self.toast = Some((
            false,
            format!("Exported {fmt} ({bytes} B) → {}", path.display()),
        ));
        Ok(bytes)
    }

    /// Opens or imports a `.calibr`, `.step`, `.stl`, `.3mf`, `.obj`, `.glb`, or `.dxf` file from disk.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if reading or parsing fails.
    pub fn open_file(&mut self, path: &Path) -> Result<(), AppError> {
        let res = import_file_from_disk(path)?;
        self.apply_imported_file_result(path, res)
    }

    /// Starts a non-blocking background file import on native desktop targets, falling back to
    /// synchronous import on `wasm32`.
    pub fn open_file_async(&mut self, path: PathBuf) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if self.import_in_progress {
                self.toast = Some((true, "File import already in progress".to_string()));
                return;
            }
            if let Err(err) = self.spawn_background_import(path) {
                self.import_in_progress = false;
                self.toast = Some((true, format!("Import start failed: {err}")));
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            if let Err(err) = self.open_file(&path) {
                self.toast = Some((true, format!("Import failed: {err}")));
            }
        }
    }

    /// Spawns disk reading and CAD parsing for `path` on `shared_axp_tokio_rt()?.spawn_blocking`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if an import is already active or starting the shared Tokio runtime fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn spawn_background_import(&mut self, path: PathBuf) -> Result<(), AppError> {
        if self.import_in_progress {
            return Err(AppError::Render(
                "a file import is already in progress".to_string(),
            ));
        }
        let rt = shared_axp_tokio_rt()?;
        self.import_in_progress = true;
        self.toast = Some((false, format!("Importing {}...", path.display())));
        let slot = Arc::clone(&self.pending_import_result);
        let _handle = rt.spawn_blocking(move || {
            let res = import_file_from_disk(&path);
            if let Ok(mut guard) = slot.lock() {
                *guard = Some((path, res));
            }
        });
        Ok(())
    }

    /// Polls and applies any completed background file import staged by [`Self::spawn_background_import`].
    ///
    /// Returns `Ok(true)` when a completed import was applied, or `Ok(false)` when none is ready.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the background import or scene update fails.
    pub fn poll_background_import(&mut self) -> Result<bool, AppError> {
        #[cfg(target_arch = "wasm32")]
        {
            Ok(false)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let ready = {
                let Ok(mut guard) = self.pending_import_result.lock() else {
                    return Ok(false);
                };
                guard.take()
            };
            let Some((path, outcome)) = ready else {
                return Ok(false);
            };
            self.import_in_progress = false;
            match outcome {
                Ok(res) => {
                    self.apply_imported_file_result(&path, res)?;
                    Ok(true)
                }
                Err(err) => {
                    self.toast = Some((true, format!("Import failed: {err}")));
                    Err(err)
                }
            }
        }
    }

    /// Applies an already-parsed [`ImportedFileResult`] loaded from `path` into `self.scene`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if scene population or evaluation fails.
    pub fn apply_imported_file_result(
        &mut self,
        path: &Path,
        res: ImportedFileResult,
    ) -> Result<(), AppError> {
        self.copilot_discard_pending_patch();
        strip_preview_ghost_bodies(&mut self.scene);
        self.close_explode_panel();
        self.explode_steps.clear();
        self.kinematic_base_meshes.clear();
        self.clear_motion_runtime();
        self.cam.program = None;
        self.cam.dexel_grid = None;
        self.cam.gouge_report = None;
        self.cam.collision_report = None;
        if self.workspace == super::WorkspaceMode::Cam
            || self.inspector == super::InspectorPanel::CamSetup
        {
            self.overlay_3d_lines.clear();
            self.scene.overlay_meshes.clear();
        }
        self.assembly_components.clear();
        self.assembly_instance_transforms.clear();
        self.assembly_mates.clear();
        self.assembly_joints.clear();
        self.assembly_last_bom = None;
        self.assembly_last_interference = None;
        self.isolated_body = None;
        self.isolated_instance = None;
        self.pre_isolation_visibility.clear();
        self.import_in_progress = false;
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("imported")
            .to_string();

        match res {
            ImportedFileResult::CalibrDoc { doc, bodies } => {
                self.baseline_doc = doc.clone();
                self.history = CommandHistory::new(doc, 128);
                self.history.file_path = Some(path.to_path_buf());
                self.doc_title = file_name.clone();
                self.params = self.history.extract_param_rows();
                self.active_config_id = None;
                self.configs = vec!["Default".to_string()];
                self.active_config = "Default".to_string();
                self.sync_configs_from_doc();
                self.mesh_bodies.clear();
                self.converted_brep_bodies.clear();
                self.last_eval = None;
                self.last_eval_digest = None;
                if !self.history.doc.features().is_empty() && self.evaluate_and_sync_scene().is_ok()
                {
                    let _ = self.fit_all();
                } else if !bodies.is_empty() {
                    self.replace_scene_bodies(bodies)?;
                }
                self.toast = Some((false, format!("Opened {file_name}")));
            }
            ImportedFileResult::Step { report, bodies } => {
                self.doc_title = file_name.clone();
                self.last_eval = None;
                self.last_eval_digest = None;
                self.replace_scene_bodies(bodies)?;
                self.inspector = InspectorPanel::HealReport(report);
                self.toast = Some((false, format!("Imported STEP: {file_name}")));
            }
            ImportedFileResult::Svg { profiles, bodies } => {
                self.doc_title = file_name.clone();
                let mut appended = 0_usize;
                for (idx, prof) in profiles.iter().enumerate() {
                    if let Some(pts_str) = profile_outer_points_cst(prof) {
                        let fid = self.next_feature_id();
                        let bid = self.next_body_id();
                        let mut params = BTreeMap::new();
                        params.insert("plane".to_string(), "xy".to_string());
                        params.insert("points".to_string(), pts_str);
                        params.insert("distance".to_string(), "5 mm".to_string());
                        let label = format!("SVG Sketch {}", idx + 1);
                        let mut decl =
                            FeatureDecl::new(fid, "extrude", label.clone()).with_params(params);
                        decl.body = Some(bid);
                        let patch = CstPatch::new(vec![
                            PatchOp::UpsertBody {
                                id: bid,
                                name: label,
                            },
                            PatchOp::InsertFeature {
                                before: None,
                                feature: Box::new(decl),
                            },
                        ]);
                        if self
                            .history
                            .apply_patch(patch, format!("Import SVG #{}", idx + 1))
                            .is_ok()
                        {
                            appended += 1;
                        }
                    }
                }
                if appended > 0 && self.evaluate_and_sync_scene().is_ok() {
                    let _ = self.fit_all();
                } else {
                    self.replace_scene_bodies(bodies)?;
                }
                self.toast = Some((
                    false,
                    format!("Imported SVG: {file_name} ({} profiles)", profiles.len()),
                ));
            }
            ImportedFileResult::Meshes(bodies) => {
                self.doc_title = file_name.clone();
                self.last_eval = None;
                self.last_eval_digest = None;
                self.mesh_bodies.clear();
                self.converted_brep_bodies.clear();
                for (bid, _, mesh) in &bodies {
                    if let Ok(he) = tessellated_to_half_edge(mesh) {
                        self.mesh_bodies.insert(*bid, he);
                    }
                }
                self.replace_scene_bodies(bodies)?;
                self.toast = Some((
                    false,
                    format!(
                        "Imported {file_name} ({} mesh bodies)",
                        self.mesh_bodies.len()
                    ),
                ));
            }
        }
        self.file_prompt = None;
        self.hovered_file = None;
        self.record_recent_file(path.display().to_string());
        #[cfg(not(target_arch = "wasm32"))]
        self.sync_live_axp_engine();
        Ok(())
    }

    fn replace_scene_bodies(
        &mut self,
        bodies: Vec<(BodyId, String, cadr::brep::TessellatedMesh)>,
    ) -> Result<(), AppError> {
        self.scene.bodies.clear();
        self.bodies.clear();
        for (idx, (bid, name, mesh)) in bodies.into_iter().enumerate() {
            let mat = default_material_for_index(idx);
            self.scene.add_mesh(bid, name.clone(), mesh, mat, false)?;
            self.bodies.push(BodyTreeRow {
                id: bid.0,
                label: name,
                is_open_surface: false,
                visible: true,
                color_hex: [
                    (mat.base_rgb[0] * 255.0) as u8,
                    (mat.base_rgb[1] * 255.0) as u8,
                    (mat.base_rgb[2] * 255.0) as u8,
                ],
            });
        }
        let _ = self.fit_all();
        self.bump_geometry_revision();
        Ok(())
    }

    /// Saves the canonical `.calibr` CST document to `path`, clearing the dirty flag.
    ///
    /// Uses crash-safe atomic temporary-file replacement on non-WASM targets so an
    /// interrupted write never leaves a truncated `.calibr` file on disk.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::StdIo`] if writing to disk fails.
    pub fn save_document(&mut self, path: &Path) -> Result<usize, AppError> {
        strip_preview_ghost_bodies(&mut self.scene);
        self.ensure_history_seeded();
        let src = self.history.doc.to_text();
        #[cfg(not(target_arch = "wasm32"))]
        calibr::model::write_atomic_str(path, &src)?;
        #[cfg(target_arch = "wasm32")]
        std::fs::write(path, src.as_bytes())?;
        self.history.mark_saved(Some(path.to_path_buf()));
        self.baseline_doc = self.history.doc.clone();
        if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
            self.doc_title = name.to_string();
        }
        self.file_prompt = None;
        self.dirty_close_prompt = false;
        self.record_recent_file(path.display().to_string());
        self.toast = Some((false, format!("Saved {} ({} B)", path.display(), src.len())));
        Ok(src.len())
    }

    /// Checks `store` for uncommitted WAL crash-recovery patches matching the active document.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Model`] if reading the WAL fails.
    pub fn check_wal_recovery(&mut self, store: &ModelStore) -> Result<usize, AppError> {
        let count = self.history.check_wal_recovery(store)?;
        self.wal_recovery_available = count > 0;
        Ok(count)
    }

    /// Applies all pending WAL crash-recovery patches to the active document.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Model`] if applying a recovered patch fails.
    pub fn apply_wal_recovery(&mut self) -> Result<usize, AppError> {
        let n = self.history.apply_wal_recovery()?;
        self.wal_recovery_available = false;
        self.sync_params_from_history();
        self.bump_geometry_revision();
        self.toast = Some((false, format!("Recovered {n} uncommitted WAL edits")));
        Ok(n)
    }

    /// Discards pending WAL crash-recovery patches.
    pub fn discard_wal_recovery(&mut self) {
        self.history.discard_wal_recovery();
        self.wal_recovery_available = false;
        self.toast = Some((false, "Discarded WAL recovery patches".to_string()));
    }

    /// Replaces the active `CstDocument` in `self.history` and evaluates it live when features exist.
    pub fn set_cst_document(&mut self, doc: CstDocument) {
        self.copilot_discard_pending_patch();
        strip_preview_ghost_bodies(&mut self.scene);
        self.close_explode_panel();
        self.explode_steps.clear();
        self.baseline_doc = doc.clone();
        self.history = CommandHistory::new(doc, 128);
        self.active_config_id = None;
        self.configs = vec!["Default".to_string()];
        self.active_config = "Default".to_string();
        self.sync_configs_from_doc();
        self.last_eval = None;
        self.last_eval_digest = None;
        self.params = self.history.extract_param_rows();
        if !self.history.doc.features().is_empty() && self.evaluate_and_sync_scene().is_ok() {
            return;
        }
        if self.history.doc.features().is_empty() {
            self.scene.bodies.clear();
            self.scene.selection.selected_bodies.clear();
            self.scene.selection.selected_faces.clear();
            self.scene.selection.selected_edges.clear();
            self.exploded_offsets.clear();
            self.exploded_base_positions.clear();
            self.kinematic_base_meshes.clear();
            self.clear_motion_runtime();
            self.cam.program = None;
            self.cam.dexel_grid = None;
            self.cam.gouge_report = None;
            self.cam.collision_report = None;
            if self.workspace == super::WorkspaceMode::Cam
                || self.inspector == super::InspectorPanel::CamSetup
            {
                self.overlay_3d_lines.clear();
                self.scene.overlay_meshes.clear();
            }
            self.bodies.clear();
            self.features.clear();
            self.hole_bodies.clear();
            self.rollback_index = None;
            self.mass_summary = None;
            self.selection_label = "0 selected".to_string();
            self.sketch_dof_label = "Manifold Ready".to_string();
        }
        self.bump_geometry_revision();
        #[cfg(not(target_arch = "wasm32"))]
        self.sync_live_axp_engine();
    }

    /// Auto-orients the active body onto the `Z = 0` print bed plane via `drop_to_workplane`
    /// and exports a multi-body `3MF` package ready for 3D-printer slicers.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if bed drop or 3MF export fails.
    pub fn send_to_slicer_3mf(&mut self, path: &Path) -> Result<usize, AppError> {
        if !self.history.doc.features().is_empty() {
            let _ = self.drop_to_workplane()?;
        }
        let bytes = export_scene_with_eval_and_meshes(
            &self.scene,
            self.last_eval.as_deref(),
            &self.mesh_bodies,
            &self.converted_brep_bodies,
            "3MF",
            &self.unit_label,
            path,
        )?;
        self.toast = Some((
            false,
            format!("Sent to Slicer (3MF, {bytes} B) → {}", path.display()),
        ));
        Ok(bytes)
    }
}
