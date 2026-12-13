//! `StudioState` FEA preparation and Sim workspace actions.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use calibr::sim::{StressProbeResult, compute_nodal_fos, probe_point_stress};
use calibr::view::{FeaPlotMode, OverlayMesh3d, ScalarColorbar, ThemeMode};

use super::fea_solve::{
    FaceLoadGeometry, face_geometry_metrics, map_nodal_scalars_to_scene_bodies,
    max_principal_stress_mpa, von_mises_stress_mpa,
};
use super::{
    ComputeRevisionStamp, FeaSolveInput, FeaSolveOutput, InspectorPanel, SimCollectorTarget,
    SimLoadDirection, SimLoadKind, SimMeshInput, SimMeshOutput, StudioState, execute_fea_solve,
    execute_sim_mesh, extract_face_boundary_box,
};
use crate::error::AppError;

impl StudioState {
    /// Prepares a self-contained `Send + 'static` [`FeaSolveInput`] snapshot from the active
    /// evaluated B-Rep solid and current [`SimSetupState`] for synchronous or background solving.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no evaluated solid exists or evaluation fails.
    pub(crate) fn prepare_fea_solve_input_stamped(
        &mut self,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<(FeaSolveInput, ComputeRevisionStamp), AppError> {
        let cancel_requested = self
            .sim_setup
            .active_cancel
            .as_deref()
            .is_some_and(|c| c.load(Ordering::Relaxed));
        if self.sim_setup.is_solving && !cancel_requested {
            return Err(AppError::Render(
                "an FEA mesh or solve job is already running".to_string(),
            ));
        }
        if self.sim_setup.fixed_set.trim().is_empty() {
            let msg = "Select a Fixed Support face in SimSetup before running FEA".to_string();
            self.active_sim_collector = Some(SimCollectorTarget::Fixed);
            self.inspector = InspectorPanel::SimSetup;
            self.toast = Some((true, msg.clone()));
            return Err(AppError::Cli(msg));
        }
        if self.sim_setup.load_set.trim().is_empty() {
            let msg = "Select a Load face in SimSetup before running FEA".to_string();
            self.active_sim_collector = Some(SimCollectorTarget::Load);
            self.inspector = InspectorPanel::SimSetup;
            self.toast = Some((true, msg.clone()));
            return Err(AppError::Cli(msg));
        }
        if self.last_eval.is_none() {
            if !self.history.doc.features().is_empty() {
                let _ = self.evaluate_and_sync_scene()?;
            } else {
                return Err(AppError::Render(
                    "no evaluated B-Rep solid available for live FEA".to_string(),
                ));
            }
        }
        let eval = self
            .last_eval
            .as_ref()
            .ok_or_else(|| AppError::Render("missing evaluated B-Rep document".to_string()))?
            .clone();
        let target_bid = self.active_body_id();
        if !eval.bodies.contains_key(&target_bid) && eval.bodies.is_empty() {
            return Err(AppError::Render(
                "no solid body in evaluation for FEA".to_string(),
            ));
        }
        let scene_bbox = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let fixed_face_box = extract_face_boundary_box(&self.scene, &self.sim_setup.fixed_set);
        let load_face_box = extract_face_boundary_box(&self.scene, &self.sim_setup.load_set);
        let load_face_geom = face_geometry_metrics(&self.scene, &self.sim_setup.load_set);

        let stamp = self.next_compute_stamp();
        let study_label = self.sim_setup.study_kind.label();
        self.sim_setup.is_solving = true;
        self.sim_setup.active_job_id = stamp.job_id;
        self.sim_setup.active_cancel = cancel.clone();
        self.toast = Some((false, format!("Running {study_label} FEA (CPU FP64)...")));

        Ok((
            FeaSolveInput {
                eval,
                target_bid,
                scene_bbox,
                fixed_face_box,
                load_face_box,
                load_face_geom,
                setup: self.sim_setup.clone(),
                cancel,
            },
            stamp,
        ))
    }

    /// Cancels any in-flight asynchronous FEA solve by signalling its atomic cancellation token.
    pub fn cancel_active_fea(&mut self) {
        if let Some(ref cancel) = self.sim_setup.active_cancel {
            cancel.store(true, Ordering::Relaxed);
            self.toast = Some((false, "Cancelling FEA study...".to_string()));
        }
    }

    /// Applies a completed [`FeaSolveOutput`] onto `self.sim_setup` and `self.scene`, updating
    /// contours, colorbar, reaction balance, buckling/modal/h-adaptive diagnostics, and overlays.
    /// Returns the peak Von Mises stress in `MPa` (or peak mode amplitude for modal studies).
    pub(crate) fn apply_fea_solve_output(&mut self, output: FeaSolveOutput) -> f32 {
        self.sim_setup.is_solving = false;
        self.sim_setup.active_cancel = None;
        self.sim_setup.total_applied_load_n = output.total_applied_load_n;
        self.sim_setup.total_reaction_n = output.total_reaction_n;
        self.sim_setup.reaction_balance_residual_n = output.reaction_balance_residual_n;
        self.sim_setup.buckling_load_factor = output.buckling_load_factor;
        self.sim_setup.modal_frequencies_hz = output.modal_frequencies_hz;
        self.sim_setup.h_adaptive_steps = output.h_adaptive_steps;
        self.sim_setup.possible_singularity = output.possible_singularity;
        self.sim_setup.last_fea_mesh = Some(Arc::clone(&output.mesh));
        self.sim_setup.last_fea_result = output.static_result.clone();
        self.sim_setup.last_probe = None;

        let n_elems = output.mesh.elements.len();
        let peak_metric = if let Some(ref static_res) = output.static_result {
            let peak_vm = static_res
                .nodal_stress_mpa
                .iter()
                .map(|&s| von_mises_stress_mpa(s) as f32)
                .fold(0.0_f32, f32::max);
            self.apply_fea_post_settings();
            let sf_val = self.sim_setup.min_fos.unwrap_or(99.9);
            self.sketch_dof_label = format!("FEA · SF {sf_val:.2}");
            let extra = if let Some(blf) = output.buckling_load_factor {
                format!(" · BLF {blf:.2}")
            } else if !self.sim_setup.h_adaptive_steps.is_empty() {
                format!(" · {} passes", self.sim_setup.h_adaptive_steps.len())
            } else {
                String::new()
            };
            self.toast = Some((
                false,
                format!(
                    "{} FEA converged ({}): Peak VM {peak_vm:.2} MPa{extra} · {n_elems} {}",
                    output.study_title, output.backend_label, output.elem_tag
                ),
            ));
            peak_vm
        } else {
            // Modal study: contour first mode shape displacement amplitude.
            let mode_vals: Vec<f32> = output
                .nodal_displacement_mag_mm
                .iter()
                .map(|&v| v as f32)
                .collect();
            let peak_amp = mode_vals.iter().copied().fold(0.0_f32, f32::max);
            map_nodal_scalars_to_scene_bodies(&mut self.scene, &output.mesh.nodes, &mode_vals);
            self.sim_setup.min_fos = None;
            self.scene.fea_post.plot_mode = FeaPlotMode::Displacement;
            self.scene.fea_post.fos_threshold = self.sim_setup.fos_threshold;
            self.scene.fea_post.iso_clip_enabled = self.sim_setup.iso_clip_enabled;
            self.scene.fea_post.iso_clip_min = self.sim_setup.iso_clip_min;
            let f1 = self
                .sim_setup
                .modal_frequencies_hz
                .first()
                .copied()
                .unwrap_or(0.0);
            self.scene.scalar_legend = Some(ScalarColorbar {
                title: format!("MODE 1 ({f1:.1} Hz)"),
                unit: "mm".to_string(),
                min_val: 0.0,
                max_val: peak_amp.max(1e-6),
                safety_factor: None,
            });
            self.sketch_dof_label = format!(
                "Modal ({} · {}) · f1 {f1:.1} Hz",
                output.backend_label, output.setup_snapshot.material_name
            );
            self.toast = Some((
                false,
                format!(
                    "Modal FEA converged ({}): f1 = {f1:.1} Hz ({} modes) · {n_elems} {}",
                    output.backend_label,
                    self.sim_setup.modal_frequencies_hz.len(),
                    output.elem_tag
                ),
            ));
            peak_amp
        };

        self.sim_mesh_wireframe_lines.clear();
        self.update_sim_overlay_arrows();
        self.inspector = InspectorPanel::SimSetup;
        self.bump_sketch_revision();
        peak_metric
    }

    /// Applies a completed [`FeaSolveOutput`] only if `stamp` still owns `sim_setup.active_job_id`
    /// and `(geometry_revision, doc_hash)` have not changed (`scene_revision` changes stay valid).
    ///
    /// # Errors
    ///
    /// Currently infallible; returns `Result<bool, AppError>` for uniform compute-commit handling.
    pub(crate) fn try_apply_fea_solve_output(
        &mut self,
        output: FeaSolveOutput,
        stamp: ComputeRevisionStamp,
    ) -> Result<bool, AppError> {
        if self.sim_setup.active_job_id != stamp.job_id {
            return Ok(false);
        }
        if !self.is_compute_stamp_current(stamp) {
            self.sim_setup.is_solving = false;
            self.sim_setup.active_cancel = None;
            self.toast = Some((
                false,
                "Discarded stale FEA result (document changed)".to_string(),
            ));
            return Ok(false);
        }
        let _ = self.apply_fea_solve_output(output);
        Ok(true)
    }

    /// Clears active FEA busy/cancel state and records `err` only if `stamp.job_id` still owns
    /// `sim_setup.active_job_id`.
    pub(crate) fn fail_fea_job_if_active(
        &mut self,
        stamp: ComputeRevisionStamp,
        err: &str,
    ) -> bool {
        if self.sim_setup.active_job_id != stamp.job_id {
            return false;
        }
        self.sim_setup.is_solving = false;
        self.sim_setup.active_cancel = None;
        self.toast = Some((true, err.to_string()));
        true
    }

    /// Synchronizes `self.scene.fea_post` and re-maps `SceneBody.vertex_scalars` and
    /// `self.scene.scalar_legend` instantaneously from the cached FEA mesh and static result
    /// without re-solving.
    pub fn apply_fea_post_settings(&mut self) {
        self.scene.fea_post.plot_mode = self.sim_setup.plot_mode;
        self.scene.fea_post.fos_threshold = self.sim_setup.fos_threshold.max(0.1);
        self.scene.fea_post.iso_clip_enabled = self.sim_setup.iso_clip_enabled;
        self.scene.fea_post.iso_clip_min = self.sim_setup.iso_clip_min;

        let (Some(mesh), Some(res)) = (
            self.sim_setup.last_fea_mesh.clone(),
            self.sim_setup.last_fea_result.clone(),
        ) else {
            self.bump_scene_revision();
            return;
        };

        let yield_mpa = self.sim_setup.yield_mpa.max(1.0);
        let (nodal_fos, min_fos) = compute_nodal_fos(&res, yield_mpa);
        self.sim_setup.min_fos = Some(min_fos);
        let sf_badge = Some(min_fos.clamp(0.01, 99.9) as f32);

        let (nodal_vals, colorbar): (Vec<f32>, ScalarColorbar) = match self.sim_setup.plot_mode {
            FeaPlotMode::VonMises => {
                let vals: Vec<f32> = res
                    .nodal_stress_mpa
                    .iter()
                    .map(|&s| von_mises_stress_mpa(s) as f32)
                    .collect();
                let peak = vals.iter().copied().fold(0.0_f32, f32::max);
                (
                    vals,
                    ScalarColorbar {
                        title: "VON MISES".to_string(),
                        unit: "MPa".to_string(),
                        min_val: 0.0,
                        max_val: peak.max(1e-3),
                        safety_factor: sf_badge,
                    },
                )
            }
            FeaPlotMode::Displacement => {
                let vals: Vec<f32> = res
                    .displacements_mm
                    .iter()
                    .map(|&u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt() as f32)
                    .collect();
                let peak = vals.iter().copied().fold(0.0_f32, f32::max);
                (
                    vals,
                    ScalarColorbar {
                        title: "DISPLACEMENT".to_string(),
                        unit: "mm".to_string(),
                        min_val: 0.0,
                        max_val: peak.max(1e-6),
                        safety_factor: sf_badge,
                    },
                )
            }
            FeaPlotMode::FactorOfSafety => {
                let vals: Vec<f32> = nodal_fos.into_iter().map(|v| v as f32).collect();
                let max_fos = (self.sim_setup.fos_threshold * 2.5).max(5.0) as f32;
                (
                    vals,
                    ScalarColorbar {
                        title: "FACTOR OF SAFETY".to_string(),
                        unit: "FOS".to_string(),
                        min_val: 0.0,
                        max_val: max_fos,
                        safety_factor: sf_badge,
                    },
                )
            }
            FeaPlotMode::PrincipalMax => {
                let vals: Vec<f32> = res
                    .nodal_stress_mpa
                    .iter()
                    .map(|&s| max_principal_stress_mpa(s) as f32)
                    .collect();
                let lo = vals.iter().copied().fold(f32::INFINITY, f32::min).min(0.0);
                let hi = vals
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max)
                    .max(lo + 1e-3);
                (
                    vals,
                    ScalarColorbar {
                        title: "MAX PRINCIPAL".to_string(),
                        unit: "MPa".to_string(),
                        min_val: lo,
                        max_val: hi,
                        safety_factor: sf_badge,
                    },
                )
            }
        };

        map_nodal_scalars_to_scene_bodies(&mut self.scene, &mesh.nodes, &nodal_vals);
        self.scene.scalar_legend = Some(colorbar);
        self.bump_scene_revision();
    }

    /// Probes exact barycentric stress, displacement, and Factor of Safety at `point_mm` using the
    /// cached tetrahedral FEA mesh and static result, storing the readout in `sim_setup.last_probe`.
    pub fn probe_stress_at_point(&mut self, point_mm: [f64; 3]) -> Option<StressProbeResult> {
        let mesh = self.sim_setup.last_fea_mesh.as_ref()?;
        let result = self.sim_setup.last_fea_result.as_ref()?;
        let yield_mpa = self.sim_setup.yield_mpa.max(1.0);
        let probe = probe_point_stress(mesh, result, point_mm, Some(yield_mpa))?;
        self.sim_setup.last_probe = Some(probe);
        let fos_label = probe
            .factor_of_safety
            .map_or_else(|| "N/A".to_string(), |f| format!("{f:.2}"));
        let msg = format!(
            "Stress: {:.1} MPa · Disp: {:.3} mm · FOS: {fos_label}",
            probe.von_mises_mpa, probe.displacement_mag_mm
        );
        self.sketch_dof_label = msg.clone();
        self.toast = Some((false, msg));
        self.bump_sketch_revision();
        Some(probe)
    }

    /// Runs live 3D structural FEA synchronously in FP64 (`CpuRuntime` `DType::F64`) on the active
    /// evaluated `BRepSolid`, maps nodal scalars onto `SceneBody.vertex_scalars`, and populates
    /// `CadScene.scalar_legend` and reaction/FOS diagnostics. Returns the peak Von Mises stress in `MPa`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no evaluated solid exists, tet meshing fails, or the FEA solver fails.
    pub fn run_live_fea(&mut self) -> Result<f32, AppError> {
        let (input, stamp) = self.prepare_fea_solve_input_stamped(None)?;
        match execute_fea_solve(input) {
            Ok(output) => Ok(self.apply_fea_solve_output(output)),
            Err(err) => {
                let _ = self.fail_fea_job_if_active(stamp, &err.to_string());
                Err(err)
            }
        }
    }

    // -------------------------------------------------------------------------
    // Sim Workspace Actions (Fix Support, Apply Load, Mesh, Setup Inspector)
    // -------------------------------------------------------------------------

    /// Opens the configurable `InspectorPanel::SimSetup` drawer.
    pub fn open_sim_setup_inspector(&mut self) {
        self.inspector = InspectorPanel::SimSetup;
        self.update_sim_overlay_arrows();
        self.bump_sketch_revision();
    }

    /// Assigns the currently selected face (or cycles `"X-min"` / `"Y-min"` / `"Z-min"`) as the fixed support.
    pub fn sim_assign_fixed_support(&mut self) {
        let next_set = if let Some(&(bid, fid)) = self.scene.selection.selected_faces.iter().next()
        {
            format!("Face {} (Body {})", fid.index(), bid.0)
        } else {
            match self.sim_setup.fixed_set.as_str() {
                "X-min" => "Y-min".to_string(),
                "Y-min" => "Z-min".to_string(),
                _ => "X-min".to_string(),
            }
        };
        self.sim_setup.fixed_set = next_set.clone();
        self.inspector = InspectorPanel::SimSetup;
        self.update_sim_overlay_arrows();
        self.sketch_dof_label = format!("Fixed Support: {next_set}");
        self.toast = Some((false, format!("Assigned fixed support: {next_set}")));
        self.bump_sketch_revision();
    }

    /// Assigns the structural load vector and target region on `self.sim_setup` and updates 3D load arrows.
    pub fn sim_assign_load(&mut self, force_n: Option<[f64; 3]>) {
        if let Some(f) = force_n {
            self.sim_setup.load_force_n = f;
        } else if let Some(&(bid, fid)) = self.scene.selection.selected_faces.iter().next() {
            self.sim_setup.load_set = format!("Face {} (Body {})", fid.index(), bid.0);
        } else {
            self.sim_setup.load_set = match self.sim_setup.load_set.as_str() {
                "X-max" => "Y-max".to_string(),
                "Y-max" => "Z-max".to_string(),
                _ => "X-max".to_string(),
            };
        }
        self.inspector = InspectorPanel::SimSetup;
        self.update_sim_overlay_arrows();
        let f = self.sim_setup.load_force_n;
        self.sketch_dof_label = format!(
            "Load [{:.0}, {:.0}, {:.0}] N on {}",
            f[0], f[1], f[2], self.sim_setup.load_set
        );
        self.toast = Some((
            false,
            format!(
                "Assigned load [{:.0}, {:.0}, {:.0}] N on {}",
                f[0], f[1], f[2], self.sim_setup.load_set
            ),
        ));
        self.bump_sketch_revision();
    }

    /// Assigns the FEA fixed-support boundary condition from an explicit `(body_id, face_index)`,
    /// an explicit `face_set` label, or the active face selection.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `body_face` is invalid or `face_set` is empty.
    pub fn sim_set_fixed_support(
        &mut self,
        face_set: Option<&str>,
        body_face: Option<(u64, u32)>,
    ) -> Result<(), AppError> {
        let trimmed_face_set = match face_set {
            Some(raw_set) => {
                let trimmed = raw_set.trim();
                if trimmed.is_empty() {
                    return Err(AppError::Cli("face_set must not be empty".to_owned()));
                }
                Some(trimmed)
            }
            None => None,
        };
        if let Some((bid, fid)) = body_face {
            self.select_face(bid, fid, false)?;
        }
        if let Some(trimmed) = trimmed_face_set {
            self.sim_setup.fixed_set = trimmed.to_owned();
            self.inspector = InspectorPanel::SimSetup;
            self.update_sim_overlay_arrows();
            self.sketch_dof_label = format!("Fixed Support: {trimmed}");
            self.toast = Some((false, format!("Assigned fixed support: {trimmed}")));
            self.bump_sketch_revision();
        } else {
            self.sim_assign_fixed_support();
        }
        self.active_sim_collector = None;
        Ok(())
    }

    /// Assigns the FEA structural load vector and target face from an explicit `(body_id, face_index)`,
    /// an explicit `face_set` label, or the active face selection.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `force_n` has non-finite components, `body_face` is invalid, or `face_set` is empty.
    pub fn sim_set_load(
        &mut self,
        force_n: Option<[f64; 3]>,
        face_set: Option<&str>,
        body_face: Option<(u64, u32)>,
    ) -> Result<(), AppError> {
        if let Some(f) = force_n
            && !f.iter().all(|v| v.is_finite())
        {
            return Err(AppError::Cli(
                "load force_n components must be finite".to_owned(),
            ));
        }
        let trimmed_face_set = match face_set {
            Some(raw_set) => {
                let trimmed = raw_set.trim();
                if trimmed.is_empty() {
                    return Err(AppError::Cli("face_set must not be empty".to_owned()));
                }
                Some(trimmed)
            }
            None => None,
        };
        if let Some((bid, fid)) = body_face {
            self.select_face(bid, fid, false)?;
        }
        if let Some(trimmed) = trimmed_face_set {
            self.sim_setup.load_set = trimmed.to_owned();
            if let Some(f) = force_n {
                self.sim_setup.load_force_n = f;
                self.sim_setup.load_direction = SimLoadDirection::from_force_vector(f);
            }
        } else if let Some(f) = force_n {
            self.sim_setup.load_force_n = f;
            self.sim_setup.load_direction = SimLoadDirection::from_force_vector(f);
            if let Some(&(bid, fid)) = self.scene.selection.selected_faces.iter().next() {
                self.sim_setup.load_set = format!("Face {} (Body {})", fid.index(), bid.0);
            }
        } else {
            self.sim_assign_load(None);
            return Ok(());
        }
        self.inspector = InspectorPanel::SimSetup;
        self.update_sim_overlay_arrows();
        let f = self.sim_setup.load_force_n;
        self.sketch_dof_label = format!(
            "Load [{:.0}, {:.0}, {:.0}] N on {}",
            f[0], f[1], f[2], self.sim_setup.load_set
        );
        self.toast = Some((
            false,
            format!(
                "Assigned load [{:.0}, {:.0}, {:.0}] N on {}",
                f[0], f[1], f[2], self.sim_setup.load_set
            ),
        ));
        self.active_sim_collector = None;
        self.bump_sketch_revision();
        Ok(())
    }

    /// Prepares a self-contained `Send + 'static` [`SimMeshInput`] snapshot for synchronous or
    /// background tetrahedral meshing and claims `sim_setup.is_solving` under a fresh [`ComputeRevisionStamp`].
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if an FEA job is already active, evaluation fails, or no solid exists.
    pub(crate) fn prepare_sim_mesh_input(
        &mut self,
    ) -> Result<(SimMeshInput, ComputeRevisionStamp), AppError> {
        let cancel_requested = self
            .sim_setup
            .active_cancel
            .as_deref()
            .is_some_and(|c| c.load(Ordering::Relaxed));
        if self.sim_setup.is_solving && !cancel_requested {
            return Err(AppError::Render(
                "an FEA mesh or solve job is already running".to_string(),
            ));
        }
        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        }
        let eval = self
            .last_eval
            .as_ref()
            .ok_or_else(|| AppError::Render("no evaluated solid available to mesh".to_string()))?
            .clone();
        let target_bid = self.active_body_id();
        if eval
            .bodies
            .get(&target_bid)
            .or_else(|| eval.bodies.values().next())
            .is_none()
        {
            return Err(AppError::Render(
                "no solid body in evaluation to mesh".to_string(),
            ));
        }

        let scene_bbox = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let element_order = self.sim_setup.element_order;
        let stamp = self.next_compute_stamp();
        self.sim_setup.is_solving = true;
        self.sim_setup.active_job_id = stamp.job_id;
        self.sim_setup.active_cancel = None;
        self.toast = Some((false, "Generating tetrahedral FEA mesh...".to_string()));

        Ok((
            SimMeshInput {
                eval,
                target_bid,
                scene_bbox,
                element_order,
            },
            stamp,
        ))
    }

    /// Applies a completed [`SimMeshOutput`] onto `self`, clearing `sim_setup.is_solving`
    /// and returning `(node_count, element_count)`.
    pub(crate) fn apply_sim_mesh_output(&mut self, output: SimMeshOutput) -> (usize, usize) {
        self.sim_setup.is_solving = false;
        self.sim_setup.active_cancel = None;
        self.sim_mesh_wireframe_lines = output.surface_wireframe_lines;
        self.update_sim_overlay_arrows();
        self.sketch_dof_label = format!(
            "Mesh ({}): {} nodes · {} elements",
            output.order_tag, output.node_count, output.element_count
        );
        self.toast = Some((
            false,
            format!(
                "Generated {} mesh: {} nodes, {} elements",
                output.order_tag, output.node_count, output.element_count
            ),
        ));
        self.bump_sketch_revision();
        (output.node_count, output.element_count)
    }

    /// Applies a completed [`SimMeshOutput`] only if `stamp` still owns `sim_setup.active_job_id`
    /// and `(geometry_revision, doc_hash)` have not changed (`scene_revision` changes stay valid).
    ///
    /// # Errors
    ///
    /// Currently infallible; returns `Result<bool, AppError>` for uniform compute-commit handling.
    pub(crate) fn try_apply_sim_mesh_output(
        &mut self,
        output: SimMeshOutput,
        stamp: ComputeRevisionStamp,
    ) -> Result<bool, AppError> {
        if self.sim_setup.active_job_id != stamp.job_id {
            return Ok(false);
        }
        if !self.is_compute_stamp_current(stamp) {
            self.sim_setup.is_solving = false;
            self.sim_setup.active_cancel = None;
            self.toast = Some((
                false,
                "Discarded stale FEA mesh result (document changed)".to_string(),
            ));
            return Ok(false);
        }
        let _ = self.apply_sim_mesh_output(output);
        Ok(true)
    }

    /// Generates a live tetrahedral FEA mesh on the active solid using `self.sim_setup.element_order`
    /// and reports `(node_count, element_count)`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if an FEA job is already active, evaluation fails, or tetrahedral meshing fails.
    pub fn sim_generate_mesh(&mut self) -> Result<(usize, usize), AppError> {
        let (input, stamp) = self.prepare_sim_mesh_input()?;
        match execute_sim_mesh(input) {
            Ok(output) => Ok(self.apply_sim_mesh_output(output)),
            Err(err) => {
                let _ = self.fail_fea_job_if_active(stamp, &err.to_string());
                Err(err)
            }
        }
    }

    /// Populates face-anchored 3D shaded fixed-support cones, solid load arrows/torques,
    /// translucent boundary face tints, and unobstructed callouts for `self.sim_setup`.
    pub fn update_sim_overlay_arrows(&mut self) {
        self.rebuild_fea_overlay_glyphs();
    }

    /// Rebuilds solid-shaded 3D FEA glyph meshes and translucent boundary face tints on
    /// `self.scene.overlay_meshes`, plus unobstructed load magnitude callouts.
    pub fn rebuild_fea_overlay_glyphs(&mut self) {
        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let mid = [
            0.5 * (bmin[0] + bmax[0]),
            0.5 * (bmin[1] + bmax[1]),
            0.5 * (bmin[2] + bmax[2]),
        ];
        let max_span = (bmax[0] - bmin[0])
            .max(bmax[1] - bmin[1])
            .max(bmax[2] - bmin[2])
            .max(10.0);
        let arrow_len = max_span * 0.28;

        let fix_geom = face_geometry_metrics(&self.scene, &self.sim_setup.fixed_set);
        let (fix_pt, fix_normal) = fix_geom.as_ref().map_or_else(
            || match self.sim_setup.fixed_set.as_str() {
                "Y-min" => ([mid[0], bmin[1], mid[2]], [0.0, -1.0, 0.0]),
                "Z-min" => ([mid[0], mid[1], bmin[2]], [0.0, 0.0, -1.0]),
                _ => ([bmin[0], mid[1], mid[2]], [-1.0, 0.0, 0.0]),
            },
            |g| (g.centroid, g.normal),
        );
        let load_geom = face_geometry_metrics(&self.scene, &self.sim_setup.load_set);
        let (load_pt, load_normal, load_bounds) = load_geom.as_ref().map_or_else(
            || {
                let (pt, n) = match self.sim_setup.load_set.as_str() {
                    "Y-max" => ([mid[0], bmax[1], mid[2]], [0.0, 1.0, 0.0]),
                    "Z-max" => ([mid[0], mid[1], bmax[2]], [0.0, 0.0, 1.0]),
                    _ => ([bmax[0], mid[1], mid[2]], [1.0, 0.0, 0.0]),
                };
                (pt, n, (bmin, bmax))
            },
            |g| (g.centroid, g.normal, g.bounds),
        );

        let f = self.sim_setup.load_force_n;
        let f_mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt().max(1e-6);
        let dir = match self.sim_setup.load_kind {
            SimLoadKind::Pressure => {
                let sign = if self.sim_setup.load_pressure_mpa >= 0.0 {
                    -1.0
                } else {
                    1.0
                };
                [
                    load_normal[0] * sign,
                    load_normal[1] * sign,
                    load_normal[2] * sign,
                ]
            }
            _ => match self.sim_setup.load_direction {
                SimLoadDirection::NormalToFace => {
                    [-load_normal[0], -load_normal[1], -load_normal[2]]
                }
                _ => [f[0] / f_mag, f[1] / f_mag, f[2] / f_mag],
            },
        };
        let surface_pad = 0.12;
        let anchor_out = [
            load_pt[0] + load_normal[0] * surface_pad,
            load_pt[1] + load_normal[1] * surface_pad,
            load_pt[2] + load_normal[2] * surface_pad,
        ];

        self.overlay_3d_lines.clear();
        self.scene.overlay_meshes.clear();
        self.colored_callouts.clear();

        let has_fixed = !self.sim_setup.fixed_set.trim().is_empty();
        let has_load = !self.sim_setup.load_set.trim().is_empty();
        if !has_fixed && !has_load {
            self.bump_scene_revision();
            return;
        }

        // Solid 12-segment green constraint cones + translucent fixed-face tint.
        if has_fixed {
            let (ft1, ft2) = orthonormal_tangent_basis(fix_normal);
            if let Some(ref fg) = fix_geom
                && let Some(tint_mesh) =
                    build_face_tint_mesh(fg, fix_normal, 0.08, [0.10, 0.65, 0.36, 0.20])
            {
                self.scene.overlay_meshes.push(tint_mesh);
            }
            let (u_span, v_span) = fix_geom
                .as_ref()
                .and_then(|fg| {
                    face_uv_spans(fg, ft1, ft2).map(|(u0, u1, v0, v1)| (u1 - u0, v1 - v0))
                })
                .unwrap_or((arrow_len, arrow_len));
            let min_face_dim = u_span.min(v_span).max(4.0);
            let cone_r = (min_face_dim * 0.16).clamp(1.0, arrow_len * 0.14);
            let cone_h = cone_r * 1.45;
            let fix_grid = fix_geom.as_ref().map_or_else(
                || vec![fix_pt],
                |fg| sample_face_grid_adaptive(fg, ft1, ft2, fix_normal, 0.10),
            );
            let mut fix_builder = OverlayMeshBuilder::default();
            for pt in fix_grid {
                let apex = [
                    pt[0] + fix_normal[0] * 0.15,
                    pt[1] + fix_normal[1] * 0.15,
                    pt[2] + fix_normal[2] * 0.15,
                ];
                let base_c = [
                    apex[0] + fix_normal[0] * cone_h,
                    apex[1] + fix_normal[1] * cone_h,
                    apex[2] + fix_normal[2] * cone_h,
                ];
                fix_builder.push_cone(base_c, apex, cone_r, 12);
            }
            if !fix_builder.indices.is_empty() {
                self.scene
                    .overlay_meshes
                    .push(fix_builder.into_mesh([0.10, 0.65, 0.36, 1.0]));
            }
        }

        // Solid red/orange structural load FBD meshes + translucent load-face tint + unobstructed callout.
        if has_load {
            let callout_col = match self.theme {
                ThemeMode::Light => [0.73, 0.11, 0.11, 1.0],
                ThemeMode::Dark => [0.97, 0.44, 0.44, 1.0],
            };
            let (tu, tv) = orthonormal_tangent_basis(load_normal);
            let dir_tag = self.sim_setup.load_direction.short_tag();

            if let Some(ref lg) = load_geom
                && let Some(tint_mesh) =
                    build_face_tint_mesh(lg, load_normal, 0.08, [0.88, 0.18, 0.18, 0.22])
            {
                self.scene.overlay_meshes.push(tint_mesh);
            }

            let (callout_anchor, label_pos, force_label) = match self.sim_setup.load_kind {
                SimLoadKind::DistributedForce | SimLoadKind::Pressure => {
                    let grid_pts = load_geom.as_ref().map_or_else(
                        || {
                            distributed_face_anchors_adaptive(
                                anchor_out,
                                load_bounds,
                                tu,
                                tv,
                                arrow_len * 0.45,
                            )
                        },
                        |lg| sample_face_grid_adaptive(lg, tu, tv, load_normal, surface_pad),
                    );
                    let mut load_builder = OverlayMeshBuilder::default();
                    let mut center_tail = anchor_out;
                    let mid_idx = grid_pts.len() / 2;
                    for (idx, pt) in grid_pts.iter().enumerate() {
                        let (tail, tip) =
                            oriented_arrow_endpoints(*pt, dir, load_normal, arrow_len);
                        if idx == mid_idx {
                            center_tail = tail;
                        }
                        load_builder.push_arrow(tail, tip, dir, arrow_len, false);
                    }
                    if !load_builder.indices.is_empty() {
                        self.scene
                            .overlay_meshes
                            .push(load_builder.into_mesh([0.88, 0.18, 0.18, 1.0]));
                    }
                    let label = match self.sim_setup.load_kind {
                        SimLoadKind::Pressure => {
                            format!(
                                "{:.2} MPa · Normal (Pressure)",
                                self.sim_setup.load_pressure_mpa
                            )
                        }
                        _ => format!("{} · {dir_tag} (Distributed)", format_force_label(f, f_mag)),
                    };
                    let lbl_pos =
                        unobstructed_load_callout_pos(load_pt, dir, load_normal, arrow_len);
                    (center_tail, lbl_pos, label)
                }
                SimLoadKind::PointForce => {
                    let (tail, tip) =
                        oriented_arrow_endpoints(anchor_out, dir, load_normal, arrow_len);
                    let mut load_builder = OverlayMeshBuilder::default();
                    load_builder.push_arrow(tail, tip, dir, arrow_len, true);
                    load_builder.push_sphere(anchor_out, arrow_len * 0.085, 10, 6);
                    self.scene
                        .overlay_meshes
                        .push(load_builder.into_mesh([0.88, 0.18, 0.18, 1.0]));
                    let lbl_pos =
                        unobstructed_load_callout_pos(load_pt, dir, load_normal, arrow_len);
                    (
                        tail,
                        lbl_pos,
                        format!("{} · {dir_tag} (Point)", format_force_label(f, f_mag)),
                    )
                }
                SimLoadKind::Torque => {
                    let r = arrow_len * 0.40;
                    let tube_r = arrow_len * 0.036;
                    let ccw = self.sim_setup.load_torque_nm >= 0.0;
                    let sweep = if ccw {
                        1.5 * std::f64::consts::PI
                    } else {
                        -1.5 * std::f64::consts::PI
                    };
                    let arc_center = [
                        anchor_out[0] + load_normal[0] * (tube_r * 1.4),
                        anchor_out[1] + load_normal[1] * (tube_r * 1.4),
                        anchor_out[2] + load_normal[2] * (tube_r * 1.4),
                    ];
                    let mut torque_builder = OverlayMeshBuilder::default();
                    let (end_pt, end_tangent) = torque_builder.push_torus_arc(
                        arc_center,
                        tu,
                        tv,
                        load_normal,
                        r,
                        tube_r,
                        sweep,
                        24,
                        10,
                    );
                    let head_len = arrow_len * 0.22;
                    let head_r = arrow_len * 0.10;
                    let apex = [
                        end_pt[0] + end_tangent[0] * head_len,
                        end_pt[1] + end_tangent[1] * head_len,
                        end_pt[2] + end_tangent[2] * head_len,
                    ];
                    torque_builder.push_cone(end_pt, apex, head_r, 12);
                    self.scene
                        .overlay_meshes
                        .push(torque_builder.into_mesh([0.88, 0.35, 0.12, 1.0]));
                    let lbl_pos = [
                        end_pt[0] + load_normal[0] * (arrow_len * 0.35),
                        end_pt[1] + load_normal[1] * (arrow_len * 0.35),
                        end_pt[2] + load_normal[2] * (arrow_len * 0.35),
                    ];
                    (
                        end_pt,
                        lbl_pos,
                        format!("{:.1} N·m (Torque)", self.sim_setup.load_torque_nm),
                    )
                }
            };

            self.colored_callouts = vec![(
                (callout_anchor, callout_anchor, label_pos, force_label),
                callout_col,
            )];
        }
        self.bump_scene_revision();
    }
}

fn unobstructed_load_callout_pos(
    centroid: [f64; 3],
    load_dir: [f64; 3],
    face_normal: [f64; 3],
    arrow_len: f64,
) -> [f64; 3] {
    let outward_dot =
        load_dir[0] * face_normal[0] + load_dir[1] * face_normal[1] + load_dir[2] * face_normal[2];
    let dir_sign = if outward_dot > 0.2 { 1.0 } else { -1.0 };
    [
        centroid[0]
            + load_dir[0] * (dir_sign * arrow_len * 1.35)
            + face_normal[0] * (arrow_len * 0.25),
        centroid[1]
            + load_dir[1] * (dir_sign * arrow_len * 1.35)
            + face_normal[1] * (arrow_len * 0.25),
        centroid[2]
            + load_dir[2] * (dir_sign * arrow_len * 1.35)
            + face_normal[2] * (arrow_len * 0.25),
    ]
}

fn build_face_tint_mesh(
    geom: &FaceLoadGeometry,
    normal: [f64; 3],
    offset: f64,
    color: [f32; 4],
) -> Option<OverlayMesh3d> {
    if geom.triangles.is_empty() {
        return None;
    }
    let shift = [normal[0] * offset, normal[1] * offset, normal[2] * offset];
    let n_f32 = [normal[0] as f32, normal[1] as f32, normal[2] as f32];
    let mut positions = Vec::with_capacity(geom.triangles.len() * 3);
    let mut normals = Vec::with_capacity(geom.triangles.len() * 3);
    let mut indices = Vec::with_capacity(geom.triangles.len());
    for tri in &geom.triangles {
        let Ok(base) = u32::try_from(positions.len()) else {
            break;
        };
        for p in tri {
            positions.push([p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]]);
            normals.push(n_f32);
        }
        indices.push([base, base + 1, base + 2]);
    }
    (!indices.is_empty()).then_some(OverlayMesh3d {
        positions,
        normals,
        indices,
        color,
    })
}

#[derive(Default)]
struct OverlayMeshBuilder {
    positions: Vec<[f64; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<[u32; 3]>,
}

impl OverlayMeshBuilder {
    fn into_mesh(self, color: [f32; 4]) -> OverlayMesh3d {
        OverlayMesh3d {
            positions: self.positions,
            normals: self.normals,
            indices: self.indices,
            color,
        }
    }

    fn push_vertex(&mut self, pos: [f64; 3], normal: [f64; 3]) -> u32 {
        let idx = u32::try_from(self.positions.len()).unwrap_or(u32::MAX);
        self.positions.push(pos);
        self.normals
            .push([normal[0] as f32, normal[1] as f32, normal[2] as f32]);
        idx
    }

    fn push_disc(
        &mut self,
        center: [f64; 3],
        u: [f64; 3],
        v: [f64; 3],
        radius: f64,
        normal: [f64; 3],
        segs: usize,
    ) {
        let c_idx = self.push_vertex(center, normal);
        let mut ring = Vec::with_capacity(segs);
        for i in 0..segs {
            let ang = std::f64::consts::TAU * (i as f64) / (segs as f64);
            let (s, c) = ang.sin_cos();
            let p = offset2(center, u, radius * c, v, radius * s);
            ring.push(self.push_vertex(p, normal));
        }
        for i in 0..segs {
            let next = (i + 1) % segs;
            self.indices.push([c_idx, ring[i], ring[next]]);
        }
    }

    fn push_cylinder(&mut self, p0: [f64; 3], p1: [f64; 3], radius: f64, segs: usize) {
        let axis_raw = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let len =
            (axis_raw[0] * axis_raw[0] + axis_raw[1] * axis_raw[1] + axis_raw[2] * axis_raw[2])
                .sqrt();
        if len <= 1e-9 {
            return;
        }
        let axis = [axis_raw[0] / len, axis_raw[1] / len, axis_raw[2] / len];
        let (u, v) = orthonormal_tangent_basis(axis);
        let mut r0 = Vec::with_capacity(segs);
        let mut r1 = Vec::with_capacity(segs);
        for i in 0..segs {
            let ang = std::f64::consts::TAU * (i as f64) / (segs as f64);
            let (s, c) = ang.sin_cos();
            let radial = [
                u[0] * c + v[0] * s,
                u[1] * c + v[1] * s,
                u[2] * c + v[2] * s,
            ];
            r0.push(self.push_vertex(offset2(p0, u, radius * c, v, radius * s), radial));
            r1.push(self.push_vertex(offset2(p1, u, radius * c, v, radius * s), radial));
        }
        for i in 0..segs {
            let next = (i + 1) % segs;
            self.indices.push([r0[i], r0[next], r1[next]]);
            self.indices.push([r0[i], r1[next], r1[i]]);
        }
        self.push_disc(p0, u, v, radius, [-axis[0], -axis[1], -axis[2]], segs);
        self.push_disc(p1, u, v, radius, axis, segs);
    }

    fn push_cone(&mut self, base_c: [f64; 3], apex: [f64; 3], radius: f64, segs: usize) {
        let axis_raw = [
            apex[0] - base_c[0],
            apex[1] - base_c[1],
            apex[2] - base_c[2],
        ];
        let len =
            (axis_raw[0] * axis_raw[0] + axis_raw[1] * axis_raw[1] + axis_raw[2] * axis_raw[2])
                .sqrt();
        if len <= 1e-9 {
            return;
        }
        let axis = [axis_raw[0] / len, axis_raw[1] / len, axis_raw[2] / len];
        let (u, v) = orthonormal_tangent_basis(axis);
        let n_len = (len * len + radius * radius).sqrt().max(1e-9);
        let k_rad = len / n_len;
        let k_ax = radius / n_len;

        let mut ring = Vec::with_capacity(segs);
        for i in 0..segs {
            let ang = std::f64::consts::TAU * (i as f64) / (segs as f64);
            let (s, c) = ang.sin_cos();
            let radial = [
                u[0] * c + v[0] * s,
                u[1] * c + v[1] * s,
                u[2] * c + v[2] * s,
            ];
            let side_n = [
                radial[0] * k_rad + axis[0] * k_ax,
                radial[1] * k_rad + axis[1] * k_ax,
                radial[2] * k_rad + axis[2] * k_ax,
            ];
            let p = offset2(base_c, u, radius * c, v, radius * s);
            ring.push(self.push_vertex(p, side_n));
        }
        for i in 0..segs {
            let next = (i + 1) % segs;
            let mid_ang = std::f64::consts::TAU * ((i as f64) + 0.5) / (segs as f64);
            let (s, c) = mid_ang.sin_cos();
            let mid_n = [
                (u[0] * c + v[0] * s) * k_rad + axis[0] * k_ax,
                (u[1] * c + v[1] * s) * k_rad + axis[1] * k_ax,
                (u[2] * c + v[2] * s) * k_rad + axis[2] * k_ax,
            ];
            let apex_v = self.push_vertex(apex, mid_n);
            self.indices.push([ring[i], ring[next], apex_v]);
        }
        self.push_disc(base_c, u, v, radius, [-axis[0], -axis[1], -axis[2]], segs);
    }

    fn push_arrow(
        &mut self,
        tail: [f64; 3],
        tip: [f64; 3],
        dir: [f64; 3],
        arrow_len: f64,
        bold: bool,
    ) {
        let head_len = arrow_len * 0.30;
        let shaft_r = arrow_len * if bold { 0.052 } else { 0.042 };
        let head_r = arrow_len * if bold { 0.14 } else { 0.125 };
        let head_base = [
            tip[0] - dir[0] * head_len,
            tip[1] - dir[1] * head_len,
            tip[2] - dir[2] * head_len,
        ];
        self.push_cylinder(tail, head_base, shaft_r, 12);
        self.push_cone(head_base, tip, head_r, 12);
    }

    fn push_sphere(&mut self, center: [f64; 3], radius: f64, u_segs: usize, v_segs: usize) {
        let mut rings: Vec<Vec<u32>> = Vec::with_capacity(v_segs + 1);
        for iv in 0..=v_segs {
            let phi = std::f64::consts::PI * (iv as f64) / (v_segs as f64);
            let (sin_p, cos_p) = phi.sin_cos();
            let mut row = Vec::with_capacity(u_segs);
            for iu in 0..u_segs {
                let theta = std::f64::consts::TAU * (iu as f64) / (u_segs as f64);
                let (sin_t, cos_t) = theta.sin_cos();
                let n = [sin_p * cos_t, sin_p * sin_t, cos_p];
                let p = [
                    center[0] + radius * n[0],
                    center[1] + radius * n[1],
                    center[2] + radius * n[2],
                ];
                row.push(self.push_vertex(p, n));
            }
            rings.push(row);
        }
        for iv in 0..v_segs {
            for iu in 0..u_segs {
                let next_u = (iu + 1) % u_segs;
                let a = rings[iv][iu];
                let b = rings[iv + 1][iu];
                let c = rings[iv + 1][next_u];
                let d = rings[iv][next_u];
                self.indices.push([a, b, c]);
                self.indices.push([a, c, d]);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_torus_arc(
        &mut self,
        center: [f64; 3],
        tu: [f64; 3],
        tv: [f64; 3],
        normal: [f64; 3],
        major_r: f64,
        tube_r: f64,
        sweep: f64,
        arc_segs: usize,
        tube_segs: usize,
    ) -> ([f64; 3], [f64; 3]) {
        let sign = if sweep >= 0.0 { 1.0 } else { -1.0 };
        let mut rings: Vec<Vec<u32>> = Vec::with_capacity(arc_segs + 1);
        let mut end_center = center;
        let mut end_tangent = tv;

        for ia in 0..=arc_segs {
            let theta = sweep * (ia as f64) / (arc_segs as f64);
            let (sin_t, cos_t) = theta.sin_cos();
            let radial = [
                tu[0] * cos_t + tv[0] * sin_t,
                tu[1] * cos_t + tv[1] * sin_t,
                tu[2] * cos_t + tv[2] * sin_t,
            ];
            let spine = offset2(center, radial, major_r, normal, 0.0);
            if ia == arc_segs {
                end_center = spine;
                end_tangent = [
                    (-sin_t * tu[0] + cos_t * tv[0]) * sign,
                    (-sin_t * tu[1] + cos_t * tv[1]) * sign,
                    (-sin_t * tu[2] + cos_t * tv[2]) * sign,
                ];
            }
            let mut ring = Vec::with_capacity(tube_segs);
            for it in 0..tube_segs {
                let phi = std::f64::consts::TAU * (it as f64) / (tube_segs as f64);
                let (sin_p, cos_p) = phi.sin_cos();
                let n = [
                    radial[0] * cos_p + normal[0] * sin_p,
                    radial[1] * cos_p + normal[1] * sin_p,
                    radial[2] * cos_p + normal[2] * sin_p,
                ];
                let p = [
                    spine[0] + tube_r * n[0],
                    spine[1] + tube_r * n[1],
                    spine[2] + tube_r * n[2],
                ];
                ring.push(self.push_vertex(p, n));
            }
            rings.push(ring);
        }
        for ia in 0..arc_segs {
            for it in 0..tube_segs {
                let next_t = (it + 1) % tube_segs;
                let a = rings[ia][it];
                let b = rings[ia + 1][it];
                let c = rings[ia + 1][next_t];
                let d = rings[ia][next_t];
                self.indices.push([a, b, c]);
                self.indices.push([a, c, d]);
            }
        }
        let start_tangent = [tv[0] * sign, tv[1] * sign, tv[2] * sign];
        let start_center = offset2(center, tu, major_r, normal, 0.0);
        self.push_disc(
            start_center,
            tu,
            normal,
            tube_r,
            [-start_tangent[0], -start_tangent[1], -start_tangent[2]],
            tube_segs,
        );
        (end_center, end_tangent)
    }
}

fn oriented_arrow_endpoints(
    anchor_out: [f64; 3],
    dir: [f64; 3],
    load_normal: [f64; 3],
    arrow_len: f64,
) -> ([f64; 3], [f64; 3]) {
    let outward_dot = dir[0] * load_normal[0] + dir[1] * load_normal[1] + dir[2] * load_normal[2];
    if outward_dot > 0.2 {
        (
            anchor_out,
            [
                anchor_out[0] + dir[0] * arrow_len,
                anchor_out[1] + dir[1] * arrow_len,
                anchor_out[2] + dir[2] * arrow_len,
            ],
        )
    } else {
        (
            [
                anchor_out[0] - dir[0] * arrow_len,
                anchor_out[1] - dir[1] * arrow_len,
                anchor_out[2] - dir[2] * arrow_len,
            ],
            anchor_out,
        )
    }
}

fn closest_point_on_triangle_3d(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = [p[0] - b[0], p[1] - b[1], p[2] - b[2]];
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-12);
        return [a[0] + ab[0] * v, a[1] + ab[1] * v, a[2] + ab[2] * v];
    }
    let cp = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        return [a[0] + ac[0] * w, a[1] + ac[1] * w, a[2] + ac[2] * w];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-12);
        return [
            b[0] + (c[0] - b[0]) * w,
            b[1] + (c[1] - b[1]) * w,
            b[2] + (c[2] - b[2]) * w,
        ];
    }
    let denom = 1.0 / (va + vb + vc).max(1e-12);
    let v = vb * denom;
    let w = vc * denom;
    [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ]
}

fn face_uv_spans(
    geom: &FaceLoadGeometry,
    tu: [f64; 3],
    tv: [f64; 3],
) -> Option<(f64, f64, f64, f64)> {
    let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for tri in &geom.triangles {
        for &p in tri {
            let rel = [
                p[0] - geom.centroid[0],
                p[1] - geom.centroid[1],
                p[2] - geom.centroid[2],
            ];
            let u = dot(rel, tu);
            let v = dot(rel, tv);
            u_min = u_min.min(u);
            u_max = u_max.max(u);
            v_min = v_min.min(v);
            v_max = v_max.max(v);
        }
    }
    (u_min.is_finite() && u_max.is_finite() && v_min.is_finite() && v_max.is_finite())
        .then_some((u_min, u_max, v_min, v_max))
}

pub(crate) fn sample_face_grid_adaptive(
    geom: &FaceLoadGeometry,
    tu: [f64; 3],
    tv: [f64; 3],
    normal: [f64; 3],
    pad: f64,
) -> Vec<[f64; 3]> {
    let Some((u_min, u_max, v_min, v_max)) = face_uv_spans(geom, tu, tv) else {
        let base = [
            geom.centroid[0] + normal[0] * pad,
            geom.centroid[1] + normal[1] * pad,
            geom.centroid[2] + normal[2] * pad,
        ];
        return distributed_face_anchors_adaptive(base, geom.bounds, tu, tv, 12.0);
    };
    let u_span = (u_max - u_min).max(0.0);
    let v_span = (v_max - v_min).max(0.0);
    let u_inset = u_span * 0.18;
    let v_inset = v_span * 0.18;
    let u0 = u_min + u_inset;
    let u1 = u_max - u_inset;
    let v0 = v_min + v_inset;
    let v1 = v_max - v_inset;

    let (nu, nv) = if u_span > v_span * 2.2 {
        (4_u32, 1_u32)
    } else if v_span > u_span * 2.2 {
        (1_u32, 4_u32)
    } else if u_span >= v_span {
        (3_u32, 2_u32)
    } else {
        (2_u32, 3_u32)
    };

    let mut out = Vec::with_capacity((nu * nv) as usize);
    for row in 0..nv {
        let vf = if nv <= 1 {
            0.5
        } else {
            f64::from(row) / f64::from(nv - 1)
        };
        let v = v0 + (v1 - v0) * vf;
        for col in 0..nu {
            let uf = if nu <= 1 {
                0.5
            } else {
                f64::from(col) / f64::from(nu - 1)
            };
            let u = u0 + (u1 - u0) * uf;
            let raw = offset2(geom.centroid, tu, u, tv, v);
            let snapped = if geom.triangles.is_empty() {
                raw
            } else {
                let mut best_pt = raw;
                let mut best_d2 = f64::INFINITY;
                for &[a, b, c] in &geom.triangles {
                    let cand = closest_point_on_triangle_3d(raw, a, b, c);
                    let d2 = (cand[0] - raw[0]).powi(2)
                        + (cand[1] - raw[1]).powi(2)
                        + (cand[2] - raw[2]).powi(2);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_pt = cand;
                    }
                }
                best_pt
            };
            out.push([
                snapped[0] + normal[0] * pad,
                snapped[1] + normal[1] * pad,
                snapped[2] + normal[2] * pad,
            ]);
        }
    }
    out
}

fn distributed_face_anchors_adaptive(
    center: [f64; 3],
    bounds: ([f64; 3], [f64; 3]),
    tu: [f64; 3],
    tv: [f64; 3],
    max_step: f64,
) -> Vec<[f64; 3]> {
    let half_span = [
        0.32 * (bounds.1[0] - bounds.0[0]).max(0.0),
        0.32 * (bounds.1[1] - bounds.0[1]).max(0.0),
        0.32 * (bounds.1[2] - bounds.0[2]).max(0.0),
    ];
    let project_span = |axis: [f64; 3]| -> f64 {
        (axis[0].abs() * half_span[0] + axis[1].abs() * half_span[1] + axis[2].abs() * half_span[2])
            .min(max_step)
            .max(1.0)
    };
    let u_span = project_span(tu);
    let v_span = project_span(tv);
    let (nu, nv) = if u_span > v_span * 2.2 {
        (4_u32, 1_u32)
    } else if v_span > u_span * 2.2 {
        (1_u32, 4_u32)
    } else if u_span >= v_span {
        (3_u32, 2_u32)
    } else {
        (2_u32, 3_u32)
    };
    let mut pts = Vec::with_capacity((nu * nv) as usize);
    for row in 0..nv {
        let vf = if nv <= 1 {
            0.0
        } else {
            (f64::from(row) / f64::from(nv - 1)) * 2.0 - 1.0
        };
        for col in 0..nu {
            let uf = if nu <= 1 {
                0.0
            } else {
                (f64::from(col) / f64::from(nu - 1)) * 2.0 - 1.0
            };
            pts.push(offset2(center, tu, uf * u_span, tv, vf * v_span));
        }
    }
    pts
}

#[cfg(test)]
pub(crate) fn fea_orthonormal_tangent_basis(axis: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    orthonormal_tangent_basis(axis)
}

fn orthonormal_tangent_basis(axis: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ref_ax = if axis[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let c1 = [
        axis[1] * ref_ax[2] - axis[2] * ref_ax[1],
        axis[2] * ref_ax[0] - axis[0] * ref_ax[2],
        axis[0] * ref_ax[1] - axis[1] * ref_ax[0],
    ];
    let len1 = (c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2])
        .sqrt()
        .max(1e-12);
    let t1 = [c1[0] / len1, c1[1] / len1, c1[2] / len1];
    let t2 = [
        axis[1] * t1[2] - axis[2] * t1[1],
        axis[2] * t1[0] - axis[0] * t1[2],
        axis[0] * t1[1] - axis[1] * t1[0],
    ];
    (t1, t2)
}

#[inline]
fn offset2(origin: [f64; 3], a: [f64; 3], sa: f64, b: [f64; 3], sb: f64) -> [f64; 3] {
    [
        origin[0] + a[0] * sa + b[0] * sb,
        origin[1] + a[1] * sa + b[1] * sb,
        origin[2] + a[2] * sa + b[2] * sb,
    ]
}

fn format_force_label(f: [f64; 3], f_mag: f64) -> String {
    let nz: Vec<f64> = f.into_iter().filter(|&v| v.abs() > 1e-3).collect();
    if nz.len() == 1 {
        format!("{:.0} N", nz[0])
    } else {
        format!("{f_mag:.0} N")
    }
}
