//! `StudioState` FEA preparation and Sim workspace actions.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use calibr::sim::{StressProbeResult, compute_nodal_fos, probe_point_stress};
use calibr::view::{FeaPlotMode, GpuOverlayLine3d, ScalarColorbar, ThemeMode};

use super::fea_solve::{
    face_anchor_and_normal, map_nodal_scalars_to_scene_bodies, max_principal_stress_mpa,
    von_mises_stress_mpa,
};
use super::{
    ComputeRevisionStamp, FeaSolveInput, FeaSolveOutput, InspectorPanel, SimCollectorTarget,
    SimMeshInput, SimMeshOutput, StudioState, execute_fea_solve, execute_sim_mesh,
    extract_face_boundary_box,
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
            }
        } else if let Some(f) = force_n {
            self.sim_setup.load_force_n = f;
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

    /// Populates face-anchored 3D fixed-support glyphs, multi-wing force arrows, and
    /// force magnitude callouts for `self.sim_setup`.
    pub fn update_sim_overlay_arrows(&mut self) {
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

        let (fix_pt, fix_normal) = face_anchor_and_normal(&self.scene, &self.sim_setup.fixed_set)
            .unwrap_or_else(|| match self.sim_setup.fixed_set.as_str() {
                "Y-min" => ([mid[0], bmin[1], mid[2]], [0.0, -1.0, 0.0]),
                "Z-min" => ([mid[0], mid[1], bmin[2]], [0.0, 0.0, -1.0]),
                _ => ([bmin[0], mid[1], mid[2]], [-1.0, 0.0, 0.0]),
            });
        let (load_pt, load_normal) = face_anchor_and_normal(&self.scene, &self.sim_setup.load_set)
            .unwrap_or_else(|| match self.sim_setup.load_set.as_str() {
                "Y-max" => ([mid[0], bmax[1], mid[2]], [0.0, 1.0, 0.0]),
                "Z-max" => ([mid[0], mid[1], bmax[2]], [0.0, 0.0, 1.0]),
                _ => ([bmax[0], mid[1], mid[2]], [1.0, 0.0, 0.0]),
            });

        let f = self.sim_setup.load_force_n;
        let f_mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt().max(1e-6);
        let dir = [f[0] / f_mag, f[1] / f_mag, f[2] / f_mag];
        let outward_dot =
            dir[0] * load_normal[0] + dir[1] * load_normal[1] + dir[2] * load_normal[2];
        let surface_pad = (max_span * 0.02).clamp(1.0, 3.0);
        let anchor_out = [
            load_pt[0] + load_normal[0] * surface_pad,
            load_pt[1] + load_normal[1] * surface_pad,
            load_pt[2] + load_normal[2] * surface_pad,
        ];
        let (load_tail, load_tip) = if outward_dot > 0.2 {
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
        };

        self.overlay_3d_lines.clear();
        self.colored_callouts.clear();

        let has_fixed = !self.sim_setup.fixed_set.trim().is_empty();
        let has_load = !self.sim_setup.load_set.trim().is_empty();
        if !has_fixed && !has_load {
            return;
        }

        // Surface-normal-aligned fixed-support pyramid & ground hatch outside fixed face.
        if has_fixed {
            let fix_col = match self.theme {
                ThemeMode::Light => [0.04, 0.55, 0.28, 1.0],
                ThemeMode::Dark => [0.18, 0.85, 0.45, 1.0],
            };
            let (ft1, ft2) = orthonormal_tangent_basis(fix_normal);
            let s = arrow_len * 0.28;
            let apex = [
                fix_pt[0] + fix_normal[0] * 0.8,
                fix_pt[1] + fix_normal[1] * 0.8,
                fix_pt[2] + fix_normal[2] * 0.8,
            ];
            let base_c = [
                apex[0] + fix_normal[0] * (s * 0.85),
                apex[1] + fix_normal[1] * (s * 0.85),
                apex[2] + fix_normal[2] * (s * 0.85),
            ];
            let half_b = s * 0.65;
            let corners = [
                offset2(base_c, ft1, half_b, ft2, half_b),
                offset2(base_c, ft1, -half_b, ft2, half_b),
                offset2(base_c, ft1, -half_b, ft2, -half_b),
                offset2(base_c, ft1, half_b, ft2, -half_b),
            ];
            for i in 0..4 {
                self.overlay_3d_lines.push(GpuOverlayLine3d {
                    start: apex,
                    end: corners[i],
                    color: fix_col,
                });
                self.overlay_3d_lines.push(GpuOverlayLine3d {
                    start: corners[i],
                    end: corners[(i + 1) % 4],
                    color: fix_col,
                });
            }
            for frac in [-0.7, 0.0, 0.7] {
                let h_start = offset2(base_c, ft1, frac * half_b, ft2, 0.0);
                let h_end = [
                    h_start[0] + fix_normal[0] * (s * 0.32) - ft1[0] * (s * 0.28),
                    h_start[1] + fix_normal[1] * (s * 0.32) - ft1[1] * (s * 0.28),
                    h_start[2] + fix_normal[2] * (s * 0.32) - ft1[2] * (s * 0.28),
                ];
                self.overlay_3d_lines.push(GpuOverlayLine3d {
                    start: h_start,
                    end: h_end,
                    color: fix_col,
                });
            }
        }

        // Red structural load arrow (shaft + 4 arrowhead chevron wings) + force callout.
        if has_load {
            let load_col = match self.theme {
                ThemeMode::Light => [0.78, 0.11, 0.11, 1.0],
                ThemeMode::Dark => [0.96, 0.28, 0.24, 1.0],
            };
            self.overlay_3d_lines.push(GpuOverlayLine3d {
                start: load_tail,
                end: load_tip,
                color: load_col,
            });
            let (lu, lv) = orthonormal_tangent_basis(dir);
            let head_len = arrow_len * 0.28;
            let head_r = arrow_len * 0.12;
            let head_base = [
                load_tip[0] - dir[0] * head_len,
                load_tip[1] - dir[1] * head_len,
                load_tip[2] - dir[2] * head_len,
            ];
            for wing_end in [
                offset2(head_base, lu, head_r, lv, 0.0),
                offset2(head_base, lu, -head_r, lv, 0.0),
                offset2(head_base, lu, 0.0, lv, head_r),
                offset2(head_base, lu, 0.0, lv, -head_r),
            ] {
                self.overlay_3d_lines.push(GpuOverlayLine3d {
                    start: load_tip,
                    end: wing_end,
                    color: load_col,
                });
            }

            let force_label = format_force_label(f, f_mag);
            let callout_col = match self.theme {
                ThemeMode::Light => [0.73, 0.11, 0.11, 1.0],
                ThemeMode::Dark => [0.97, 0.44, 0.44, 1.0],
            };
            let label_pos = [
                load_tail[0] + load_normal[0] * (arrow_len * 0.18),
                load_tail[1] + load_normal[1] * (arrow_len * 0.18),
                load_tail[2] + load_normal[2] * (arrow_len * 0.18) + arrow_len * 0.12,
            ];
            self.colored_callouts =
                vec![((load_tail, load_tail, label_pos, force_label), callout_col)];
        }
    }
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
