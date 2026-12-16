//! `StudioState` FEA solve preparation, result application, and Sim setup actions.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use calibr::sim::{StressProbeResult, compute_nodal_fos, probe_point_stress};
use calibr::view::{FeaPlotMode, ScalarColorbar};

use super::super::fea_solve::{
    face_geometry_metrics, map_nodal_scalars_to_scene_bodies, max_principal_stress_mpa,
    von_mises_stress_mpa,
};
use super::super::{
    ComputeRevisionStamp, FeaSolveInput, FeaSolveOutput, InspectorPanel, SimBoltPreloadItem,
    SimCollectorTarget, SimContactItem, SimLoadDirection, SimLoadKind, SimMeshInput, SimMeshOutput,
    SimSetupTab, SimStudyKind, SimTargetRegion, SimThermalBcItem, StudioState, execute_fea_solve,
    execute_sim_mesh, extract_face_boundary_box,
};
use super::glyphs::average_elem_density_to_nodes;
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
        self.sim_setup.reconcile_legacy_sync();
        if self.sim_setup.study_kind == SimStudyKind::Thermal {
            let has_thermal_bc = self
                .sim_setup
                .thermal_bcs
                .iter()
                .any(|t| t.enabled && !t.target.is_empty());
            let has_legacy_faces = !self.sim_setup.fixed_set.trim().is_empty()
                || !self.sim_setup.load_set.trim().is_empty();
            if !has_thermal_bc && !has_legacy_faces {
                let msg =
                    "Add a Thermal BC or select a face in SimSetup before running Thermal FEA"
                        .to_string();
                self.active_sim_collector = Some(SimCollectorTarget::ThermalBc);
                self.inspector = InspectorPanel::SimSetup;
                self.toast = Some((true, msg.clone()));
                return Err(AppError::Cli(msg));
            }
        } else {
            let has_active_support = self
                .sim_setup
                .supports
                .iter()
                .any(|s| s.enabled && !s.target.is_empty());
            if !has_active_support {
                let msg = "Select a Fixed Support face in SimSetup before running FEA".to_string();
                self.active_sim_collector = Some(SimCollectorTarget::Fixed);
                self.inspector = InspectorPanel::SimSetup;
                self.toast = Some((true, msg.clone()));
                return Err(AppError::Cli(msg));
            }
            let has_active_load = self.sim_setup.loads.iter().any(|l| {
                l.enabled
                    && (matches!(l.kind, SimLoadKind::Gravity | SimLoadKind::Centrifugal)
                        || !l.target.is_empty())
            });
            let has_active_bolt = self.sim_setup.study_kind == SimStudyKind::BoltPreload
                && self
                    .sim_setup
                    .bolt_preloads
                    .iter()
                    .any(|b| b.enabled && !b.target.is_empty());
            if !has_active_load && !has_active_bolt {
                let msg = "Select a Load face in SimSetup before running FEA".to_string();
                self.active_sim_collector = Some(SimCollectorTarget::Load);
                self.inspector = InspectorPanel::SimSetup;
                self.toast = Some((true, msg.clone()));
                return Err(AppError::Cli(msg));
            }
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
        self.sim_setup.net_applied_moment_nm = output.net_applied_moment_nm;
        self.sim_setup.net_reaction_moment_nm = output.net_reaction_moment_nm;
        self.sim_setup.moment_balance_residual_n_m = output.moment_balance_residual_n_m;
        self.sim_setup.buckling_load_factor = output.buckling_load_factor;
        self.sim_setup.modal_frequencies_hz = output.modal_frequencies_hz;
        self.sim_setup.h_adaptive_steps = output.h_adaptive_steps;
        self.sim_setup.possible_singularity = output.possible_singularity;
        self.sim_setup.thermal_min_temp_c = output.thermal_min_temp_c;
        self.sim_setup.thermal_max_temp_c = output.thermal_max_temp_c;
        self.sim_setup.last_temperatures_c = output.temperatures_c.unwrap_or_default();
        self.sim_setup.simp_densities = output.simp_densities;
        self.sim_setup.simp_initial_compliance = output.simp_initial_compliance;
        self.sim_setup.simp_final_compliance = output.simp_final_compliance;
        self.sim_setup.simp_iterations = output.simp_iterations;
        self.sim_setup.contact_pair_results = output.contact_pair_results;
        self.sim_setup.contact_iterations = output.contact_iterations;
        self.sim_setup.contact_converged = output.contact_converged;
        self.sim_setup.bolt_closure_mm = output.bolt_closure_mm;
        self.sim_setup.bolt_final_axial_force_n = output.bolt_final_axial_force_n;
        self.sim_setup.flange_clamping_force_n = output.flange_clamping_force_n;
        self.sim_setup.flange_separated = output.flange_separated;
        self.sim_setup.nodal_plastic_strain = output.nodal_plastic_strain;
        self.sim_setup.max_plastic_strain = output.max_plastic_strain;
        self.sim_setup.elastoplastic_converged = output.elastoplastic_converged;
        self.sim_setup.last_fea_mesh = Some(Arc::clone(&output.mesh));
        self.sim_setup.last_fea_result = output.static_result.clone();
        self.sim_setup.last_probe = None;

        if output.study_title == "Thermal" {
            self.sim_setup.plot_mode = FeaPlotMode::Temperature;
        } else if output.study_title == "SIMP Topology" {
            self.sim_setup.plot_mode = FeaPlotMode::Density;
        } else if output.study_title == "Elastoplastic"
            && self
                .sim_setup
                .max_plastic_strain
                .is_some_and(|eps| eps > 0.0)
        {
            self.sim_setup.plot_mode = FeaPlotMode::PlasticStrain;
        } else if matches!(
            self.sim_setup.plot_mode,
            FeaPlotMode::Temperature | FeaPlotMode::Density | FeaPlotMode::PlasticStrain
        ) {
            let valid_for_output = match self.sim_setup.plot_mode {
                FeaPlotMode::Temperature => !self.sim_setup.last_temperatures_c.is_empty(),
                FeaPlotMode::Density => !self.sim_setup.simp_densities.is_empty(),
                FeaPlotMode::PlasticStrain => !self.sim_setup.nodal_plastic_strain.is_empty(),
                _ => true,
            };
            if !valid_for_output {
                self.sim_setup.plot_mode = FeaPlotMode::VonMises;
            }
        }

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
            } else if let Some(comp) = self.sim_setup.simp_final_compliance {
                format!(" · Compliance {comp:.2}")
            } else if let Some(max_ep) = self.sim_setup.max_plastic_strain {
                format!(" · Max εp {max_ep:.4}")
            } else if let Some(f_bolt) = self.sim_setup.bolt_final_axial_force_n.first() {
                format!(" · Bolt {f_bolt:.0} N")
            } else if let Some(conv) = self.sim_setup.contact_converged {
                if conv {
                    format!(
                        " · {} contact pairs",
                        self.sim_setup.contact_pair_results.len()
                    )
                } else {
                    " · Contact unconverged".to_string()
                }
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
        } else if !self.sim_setup.last_temperatures_c.is_empty() {
            self.apply_fea_post_settings();
            let tmin = self.sim_setup.thermal_min_temp_c.unwrap_or(0.0);
            let tmax = self.sim_setup.thermal_max_temp_c.unwrap_or(0.0);
            self.sketch_dof_label = format!("Thermal · {tmin:.1}..{tmax:.1} °C");
            self.toast = Some((
                false,
                format!(
                    "Thermal FEA converged ({}): {tmin:.1}..{tmax:.1} °C · {n_elems} {}",
                    output.backend_label, output.elem_tag
                ),
            ));
            tmax as f32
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
        self.sim_setup.active_tab = SimSetupTab::Results;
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

        let Some(mesh) = self.sim_setup.last_fea_mesh.clone() else {
            self.bump_scene_revision();
            return;
        };

        if self.sim_setup.plot_mode == FeaPlotMode::Temperature
            && self.sim_setup.last_temperatures_c.len() == mesh.nodes.len()
        {
            let vals: Vec<f32> = self
                .sim_setup
                .last_temperatures_c
                .iter()
                .map(|&t| t as f32)
                .collect();
            let lo = vals.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = vals
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max)
                .max(lo + 1e-3);
            self.sim_setup.min_fos = None;
            map_nodal_scalars_to_scene_bodies(&mut self.scene, &mesh.nodes, &vals);
            self.scene.scalar_legend = Some(ScalarColorbar {
                title: "TEMPERATURE".to_string(),
                unit: "°C".to_string(),
                min_val: lo,
                max_val: hi,
                safety_factor: None,
            });
            self.bump_scene_revision();
            return;
        }

        if self.sim_setup.plot_mode == FeaPlotMode::Density
            && self.sim_setup.simp_densities.len() == mesh.elements.len()
        {
            let nodal = average_elem_density_to_nodes(
                mesh.nodes.len(),
                &mesh.elements,
                &self.sim_setup.simp_densities,
            );
            let vals: Vec<f32> = nodal.into_iter().map(|d| d as f32).collect();
            self.sim_setup.min_fos = None;
            map_nodal_scalars_to_scene_bodies(&mut self.scene, &mesh.nodes, &vals);
            self.scene.scalar_legend = Some(ScalarColorbar {
                title: "SIMP DENSITY".to_string(),
                unit: "ρ".to_string(),
                min_val: 0.0,
                max_val: 1.0,
                safety_factor: None,
            });
            self.rebuild_fea_overlay_glyphs();
            self.bump_scene_revision();
            return;
        }

        if self.sim_setup.plot_mode == FeaPlotMode::PlasticStrain
            && self.sim_setup.nodal_plastic_strain.len() == mesh.nodes.len()
        {
            let vals: Vec<f32> = self
                .sim_setup
                .nodal_plastic_strain
                .iter()
                .map(|&e| e as f32)
                .collect();
            let hi = vals.iter().copied().fold(0.0_f32, f32::max).max(1e-6);
            map_nodal_scalars_to_scene_bodies(&mut self.scene, &mesh.nodes, &vals);
            self.scene.scalar_legend = Some(ScalarColorbar {
                title: "PLASTIC STRAIN".to_string(),
                unit: "εp".to_string(),
                min_val: 0.0,
                max_val: hi,
                safety_factor: None,
            });
            self.bump_scene_revision();
            return;
        }

        let Some(res) = self.sim_setup.last_fea_result.clone() else {
            self.bump_scene_revision();
            return;
        };

        let yield_mpa = self
            .sim_setup
            .body_materials
            .values()
            .map(|m| m.yield_strength_mpa)
            .fold(self.sim_setup.yield_mpa, f64::min)
            .max(1.0);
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
            FeaPlotMode::Temperature | FeaPlotMode::Density | FeaPlotMode::PlasticStrain => {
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
        let yield_mpa = self
            .sim_setup
            .body_materials
            .values()
            .map(|m| m.yield_strength_mpa)
            .fold(self.sim_setup.yield_mpa, f64::min)
            .max(1.0);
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
        self.sim_setup.active_tab = SimSetupTab::Setup;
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
        self.sim_setup.sync_legacy_to_items();
        self.sim_setup.supports_section_open = true;
        self.sim_setup.expanded_support_id = self.sim_setup.supports.first().map(|s| s.id);
        self.sim_setup.expanded_load_id = None;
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
        self.sim_setup.sync_legacy_to_items();
        self.sim_setup.loads_section_open = true;
        self.sim_setup.expanded_load_id = self.sim_setup.loads.first().map(|l| l.id);
        self.sim_setup.expanded_support_id = None;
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
            self.sim_setup.sync_legacy_to_items();
            self.sim_setup.supports_section_open = true;
            self.sim_setup.expanded_support_id = self.sim_setup.supports.first().map(|s| s.id);
            self.sim_setup.expanded_load_id = None;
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
        self.sim_setup.sync_legacy_to_items();
        self.sim_setup.loads_section_open = true;
        self.sim_setup.expanded_load_id = self.sim_setup.loads.first().map(|l| l.id);
        self.sim_setup.expanded_support_id = None;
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

    /// Assigns a viewport-picked `(body_id, face_index)` onto `sim_setup.supports[active_support_idx]`
    /// (creating `supports[0]` when empty) and synchronizes legacy fields.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `(body_id, face_index)` does not match an evaluated face.
    pub fn sim_assign_picked_face_to_support(
        &mut self,
        body_id: u64,
        face_index: u32,
    ) -> Result<(), AppError> {
        self.select_face(body_id, face_index, false)?;
        let label = format!("Face {face_index} (Body {body_id})");
        self.sim_setup.reconcile_legacy_sync();
        if self.sim_setup.supports.is_empty() {
            return self.sim_set_fixed_support(Some(&label), None);
        }
        let idx = self
            .sim_setup
            .active_support_idx
            .min(self.sim_setup.supports.len() - 1);
        let sup_id = self.sim_setup.supports[idx].id;
        self.sim_setup.supports[idx]
            .target
            .set_primary_face(label.clone());
        self.sim_setup.sync_items_to_legacy();
        self.sim_setup.supports_section_open = true;
        self.sim_setup.expanded_support_id = Some(sup_id);
        self.sim_setup.expanded_load_id = None;
        self.inspector = InspectorPanel::SimSetup;
        self.update_sim_overlay_arrows();
        self.sketch_dof_label = format!("Fixed Support: {label}");
        self.toast = Some((false, format!("Assigned support {} face: {label}", idx + 1)));
        self.active_sim_collector = None;
        self.bump_sketch_revision();
        Ok(())
    }

    /// Assigns a viewport-picked `(body_id, face_index)` onto `sim_setup.loads[active_load_idx]`
    /// (creating `loads[0]` when empty) and synchronizes legacy fields.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `(body_id, face_index)` does not match an evaluated face.
    pub fn sim_assign_picked_face_to_load(
        &mut self,
        body_id: u64,
        face_index: u32,
    ) -> Result<(), AppError> {
        self.select_face(body_id, face_index, false)?;
        let label = format!("Face {face_index} (Body {body_id})");
        self.sim_setup.reconcile_legacy_sync();
        if self.sim_setup.loads.is_empty() {
            return self.sim_set_load(None, Some(&label), None);
        }
        let idx = self
            .sim_setup
            .active_load_idx
            .min(self.sim_setup.loads.len() - 1);
        let load_id = self.sim_setup.loads[idx].id;
        self.sim_setup.loads[idx]
            .target
            .set_primary_face(label.clone());
        self.sim_setup.sync_items_to_legacy();
        self.sim_setup.loads_section_open = true;
        self.sim_setup.expanded_load_id = Some(load_id);
        self.sim_setup.expanded_support_id = None;
        self.inspector = InspectorPanel::SimSetup;
        self.update_sim_overlay_arrows();
        let f = self.sim_setup.loads[idx].force_n;
        self.sketch_dof_label =
            format!("Load [{:.0}, {:.0}, {:.0}] N on {label}", f[0], f[1], f[2]);
        self.toast = Some((false, format!("Assigned load {} face: {label}", idx + 1)));
        self.active_sim_collector = None;
        self.bump_sketch_revision();
        Ok(())
    }

    /// Assigns a viewport-picked `(body_id, face_index)` onto `sim_setup.thermal_bcs[active_thermal_bc_idx]`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `(body_id, face_index)` does not match an evaluated face.
    pub fn sim_assign_picked_face_to_thermal_bc(
        &mut self,
        body_id: u64,
        face_index: u32,
    ) -> Result<(), AppError> {
        self.select_face(body_id, face_index, false)?;
        let label = format!("Face {face_index} (Body {body_id})");
        if self.sim_setup.thermal_bcs.is_empty() {
            let id = self.sim_setup.next_thermal_bc_id();
            self.sim_setup.thermal_bcs.push(SimThermalBcItem {
                id,
                name: format!("Thermal BC {id}"),
                target: SimTargetRegion::Faces(vec![label.clone()]),
                ..SimThermalBcItem::default()
            });
            self.sim_setup.active_thermal_bc_idx = 0;
        } else {
            let idx = self
                .sim_setup
                .active_thermal_bc_idx
                .min(self.sim_setup.thermal_bcs.len() - 1);
            self.sim_setup.thermal_bcs[idx]
                .target
                .set_primary_face(label.clone());
        }
        self.inspector = InspectorPanel::SimSetup;
        self.update_sim_overlay_arrows();
        self.toast = Some((false, format!("Assigned thermal BC face: {label}")));
        self.active_sim_collector = None;
        self.bump_sketch_revision();
        Ok(())
    }

    /// Assigns a viewport-picked `(body_id, face_index)` onto `sim_setup.contacts[active_contact_idx]`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `(body_id, face_index)` does not match an evaluated face.
    pub fn sim_assign_picked_face_to_contact(
        &mut self,
        body_id: u64,
        face_index: u32,
        is_master: bool,
    ) -> Result<(), AppError> {
        self.select_face(body_id, face_index, false)?;
        let label = format!("Face {face_index} (Body {body_id})");
        if self.sim_setup.contacts.is_empty() {
            let id = self.sim_setup.next_contact_id();
            self.sim_setup.contacts.push(SimContactItem {
                id,
                name: format!("Contact {id}"),
                ..SimContactItem::default()
            });
            self.sim_setup.active_contact_idx = 0;
        }
        let idx = self
            .sim_setup
            .active_contact_idx
            .min(self.sim_setup.contacts.len() - 1);
        if is_master {
            self.sim_setup.contacts[idx]
                .master_target
                .set_primary_face(label.clone());
        } else {
            self.sim_setup.contacts[idx]
                .slave_target
                .set_primary_face(label.clone());
        }
        self.inspector = InspectorPanel::SimSetup;
        self.update_sim_overlay_arrows();
        let side = if is_master { "master" } else { "slave" };
        self.toast = Some((false, format!("Assigned contact {side} face: {label}")));
        self.active_sim_collector = None;
        self.bump_sketch_revision();
        Ok(())
    }

    /// Assigns a viewport-picked `(body_id, face_index)` onto `sim_setup.bolt_preloads[active_bolt_idx]`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `(body_id, face_index)` does not match an evaluated face.
    pub fn sim_assign_picked_face_to_bolt(
        &mut self,
        body_id: u64,
        face_index: u32,
    ) -> Result<(), AppError> {
        self.select_face(body_id, face_index, false)?;
        let label = format!("Face {face_index} (Body {body_id})");
        if self.sim_setup.bolt_preloads.is_empty() {
            let id = self.sim_setup.next_bolt_id();
            self.sim_setup.bolt_preloads.push(SimBoltPreloadItem {
                id,
                name: format!("Bolt {id}"),
                target: SimTargetRegion::Faces(vec![label.clone()]),
                ..SimBoltPreloadItem::default()
            });
            self.sim_setup.active_bolt_idx = 0;
        } else {
            let idx = self
                .sim_setup
                .active_bolt_idx
                .min(self.sim_setup.bolt_preloads.len() - 1);
            self.sim_setup.bolt_preloads[idx]
                .target
                .set_primary_face(label.clone());
        }
        self.inspector = InspectorPanel::SimSetup;
        self.update_sim_overlay_arrows();
        self.toast = Some((false, format!("Assigned bolt preload face: {label}")));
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

        self.sim_setup.reconcile_legacy_sync();
        let scene_bbox = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let element_order = self.sim_setup.element_order;
        let setup = self.sim_setup.clone();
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
                setup,
            },
            stamp,
        ))
    }

    /// Applies a completed [`SimMeshOutput`] onto `self`, clearing `sim_setup.is_solving`
    /// and returning `(node_count, element_count)`.
    pub(crate) fn apply_sim_mesh_output(&mut self, output: SimMeshOutput) -> (usize, usize) {
        self.sim_setup.is_solving = false;
        self.sim_setup.active_cancel = None;
        self.sim_setup.last_fea_mesh = Some(output.mesh);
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
}
