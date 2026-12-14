//! `StudioState` FEA preparation and Sim workspace actions.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use calibr::sim::{
    ContactStatus, LoadCsys, StressProbeResult, TetMesh, compute_nodal_fos, probe_point_stress,
};
use calibr::view::{FeaPlotMode, OverlayMesh3d, ScalarColorbar, ThemeMode};

use super::fea_solve::{
    FaceLoadGeometry, face_geometry_metrics, map_nodal_scalars_to_scene_bodies,
    max_principal_stress_mpa, von_mises_stress_mpa,
};
use super::{
    ComputeRevisionStamp, FeaSolveInput, FeaSolveOutput, InspectorPanel, SimBoltPreloadItem,
    SimCollectorTarget, SimContactItem, SimLoadDirection, SimLoadItem, SimLoadKind, SimMeshInput,
    SimMeshOutput, SimStudyKind, SimSupportItem, SimSupportKind, SimTargetRegion, SimThermalBcItem,
    SimThermalBcKind, StudioState, execute_fea_solve, execute_sim_mesh, extract_face_boundary_box,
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
        self.sim_setup.active_tab = super::SimSetupTab::Results;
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
        self.sim_setup.active_tab = super::SimSetupTab::Setup;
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
    /// `self.scene.overlay_meshes`, plus unobstructed load magnitude callouts across all
    /// enabled supports and loads.
    pub fn rebuild_fea_overlay_glyphs(&mut self) {
        self.sim_setup.reconcile_legacy_sync();
        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let max_span = (bmax[0] - bmin[0])
            .max(bmax[1] - bmin[1])
            .max(bmax[2] - bmin[2])
            .max(10.0);
        let arrow_len = max_span * 0.28;

        self.overlay_3d_lines.clear();
        self.scene.overlay_meshes.clear();
        self.colored_callouts.clear();

        let callout_col = match self.theme {
            ThemeMode::Light => [0.73, 0.11, 0.11, 1.0],
            ThemeMode::Dark => [0.97, 0.44, 0.44, 1.0],
        };

        let supports = self.sim_setup.supports.clone();
        for sup in &supports {
            if !sup.enabled || sup.target.is_empty() {
                continue;
            }
            let target = resolve_glyph_target(&self.scene, &sup.target, (bmin, bmax), true);
            emit_support_glyphs(
                &mut self.scene.overlay_meshes,
                sup,
                &target,
                arrow_len,
                max_span,
            );
        }

        let loads = self.sim_setup.loads.clone();
        for load in &loads {
            if !load.enabled {
                continue;
            }
            let is_body = matches!(load.kind, SimLoadKind::Gravity | SimLoadKind::Centrifugal);
            if !is_body && load.target.is_empty() {
                continue;
            }
            let target = resolve_glyph_target(&self.scene, &load.target, (bmin, bmax), false);
            if let Some(callout) = emit_load_glyphs(
                &mut self.scene.overlay_meshes,
                load,
                &target,
                (bmin, bmax),
                arrow_len,
                max_span,
            ) {
                self.colored_callouts.push((callout, callout_col));
            }
        }

        if matches!(
            self.sim_setup.study_kind,
            SimStudyKind::Thermal | SimStudyKind::ThermoMech
        ) {
            let thermal_bcs = self.sim_setup.thermal_bcs.clone();
            for tbc in &thermal_bcs {
                if !tbc.enabled || tbc.target.is_empty() {
                    continue;
                }
                let target = resolve_glyph_target(&self.scene, &tbc.target, (bmin, bmax), false);
                let (tint, frame) = match tbc.kind {
                    SimThermalBcKind::FixedTemp => {
                        if tbc.temperature_c >= 30.0 {
                            ([0.96, 0.28, 0.16, 0.34], [0.98, 0.34, 0.18, 0.96])
                        } else {
                            ([0.16, 0.56, 0.96, 0.34], [0.22, 0.64, 0.98, 0.96])
                        }
                    }
                    SimThermalBcKind::HeatFlux => {
                        ([0.98, 0.54, 0.12, 0.34], [0.98, 0.62, 0.16, 0.96])
                    }
                    SimThermalBcKind::Convection => {
                        ([0.16, 0.80, 0.84, 0.34], [0.20, 0.86, 0.90, 0.96])
                    }
                };
                emit_target_tint_and_frame(
                    &mut self.scene.overlay_meshes,
                    &target,
                    tint,
                    frame,
                    arrow_len,
                );
            }
        }

        if self.sim_setup.study_kind == SimStudyKind::Simp
            && let Some(ref mesh) = self.sim_setup.last_fea_mesh
            && self.sim_setup.simp_densities.len() == mesh.elements.len()
            && let Some(simp_mesh) = build_simp_threshold_overlay_mesh(
                mesh,
                &self.sim_setup.simp_densities,
                self.sim_setup.simp_config.density_threshold,
            )
        {
            self.scene.overlay_meshes.push(simp_mesh);
        }

        if self.sim_setup.study_kind == SimStudyKind::Contact {
            let contacts = self.sim_setup.contacts.clone();
            for contact in &contacts {
                if !contact.enabled {
                    continue;
                }
                if !contact.master_target.is_empty() {
                    let tgt = resolve_glyph_target(
                        &self.scene,
                        &contact.master_target,
                        (bmin, bmax),
                        false,
                    );
                    emit_target_tint_and_frame(
                        &mut self.scene.overlay_meshes,
                        &tgt,
                        [0.16, 0.68, 0.96, 0.30],
                        [0.20, 0.74, 0.98, 0.94],
                        arrow_len,
                    );
                }
                if !contact.slave_target.is_empty() {
                    let tgt = resolve_glyph_target(
                        &self.scene,
                        &contact.slave_target,
                        (bmin, bmax),
                        false,
                    );
                    let (tint, frame) = if !self.sim_setup.contact_pair_results.is_empty() {
                        let any_stick = self
                            .sim_setup
                            .contact_pair_results
                            .iter()
                            .any(|r| r.status == ContactStatus::Stick);
                        let any_slip = self
                            .sim_setup
                            .contact_pair_results
                            .iter()
                            .any(|r| r.status == ContactStatus::Slip);
                        if any_stick {
                            ([0.16, 0.80, 0.42, 0.34], [0.18, 0.86, 0.46, 0.96])
                        } else if any_slip {
                            ([0.96, 0.68, 0.16, 0.34], [0.98, 0.74, 0.18, 0.96])
                        } else {
                            ([0.92, 0.22, 0.22, 0.34], [0.96, 0.26, 0.26, 0.96])
                        }
                    } else {
                        ([0.86, 0.30, 0.90, 0.30], [0.90, 0.36, 0.94, 0.94])
                    };
                    emit_target_tint_and_frame(
                        &mut self.scene.overlay_meshes,
                        &tgt,
                        tint,
                        frame,
                        arrow_len,
                    );
                }
            }
        }

        if self.sim_setup.study_kind == SimStudyKind::BoltPreload {
            let bolts = self.sim_setup.bolt_preloads.clone();
            for bolt in &bolts {
                if !bolt.enabled || bolt.target.is_empty() {
                    continue;
                }
                let tgt = resolve_glyph_target(&self.scene, &bolt.target, (bmin, bmax), false);
                let bolt_col = if self.sim_setup.flange_separated == Some(true) {
                    [0.94, 0.24, 0.22, 0.96]
                } else {
                    [0.98, 0.64, 0.14, 0.96]
                };
                emit_target_tint_and_frame(
                    &mut self.scene.overlay_meshes,
                    &tgt,
                    [bolt_col[0], bolt_col[1], bolt_col[2], 0.28],
                    bolt_col,
                    arrow_len,
                );
                let ax = bolt.bolt_axis.unwrap_or(tgt.normal);
                let len = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2])
                    .sqrt()
                    .max(1e-9);
                let u = [ax[0] / len, ax[1] / len, ax[2] / len];
                let mut builder = OverlayMeshBuilder::default();
                let a_len = arrow_len * 0.75;
                let tip_a = tgt.centroid;
                let tail_a = [
                    tip_a[0] + u[0] * a_len,
                    tip_a[1] + u[1] * a_len,
                    tip_a[2] + u[2] * a_len,
                ];
                let neg_u = [-u[0], -u[1], -u[2]];
                builder.push_arrow(tail_a, tip_a, neg_u, a_len, true);
                let tail_b = [
                    tip_a[0] - u[0] * a_len,
                    tip_a[1] - u[1] * a_len,
                    tip_a[2] - u[2] * a_len,
                ];
                builder.push_arrow(tail_b, tip_a, u, a_len, true);
                if !builder.indices.is_empty() {
                    self.scene.overlay_meshes.push(builder.into_mesh(bolt_col));
                }
            }
        }

        self.bump_scene_revision();
    }
}

fn average_elem_density_to_nodes(
    n_nodes: usize,
    elements: &[Vec<usize>],
    densities: &[f64],
) -> Vec<f64> {
    let mut sums = vec![0.0_f64; n_nodes];
    let mut counts = vec![0_usize; n_nodes];
    for (elem, &rho) in elements.iter().zip(densities.iter()) {
        for &ni in elem {
            if ni < n_nodes {
                sums[ni] += rho;
                counts[ni] += 1;
            }
        }
    }
    for ni in 0..n_nodes {
        if counts[ni] > 0 {
            sums[ni] /= counts[ni] as f64;
        }
    }
    sums
}

fn build_simp_threshold_overlay_mesh(
    mesh: &TetMesh,
    densities: &[f64],
    threshold: f64,
) -> Option<OverlayMesh3d> {
    let thresh = if threshold.is_finite() {
        threshold.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let mut face_map: BTreeMap<[usize; 3], ([usize; 3], usize)> = BTreeMap::new();
    for (ei, elem) in mesh.elements.iter().enumerate() {
        if elem.len() < 4 {
            continue;
        }
        let rho = densities.get(ei).copied().unwrap_or(0.0);
        if rho < thresh {
            continue;
        }
        let c = [elem[0], elem[1], elem[2], elem[3]];
        let tris = [
            [c[0], c[2], c[1]],
            [c[0], c[1], c[3]],
            [c[0], c[3], c[2]],
            [c[1], c[2], c[3]],
        ];
        for tri in tris {
            let mut key = tri;
            key.sort_unstable();
            face_map
                .entry(key)
                .and_modify(|(_, count)| *count += 1)
                .or_insert((tri, 1));
        }
    }

    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();
    for (_, (tri, count)) in face_map {
        if count != 1 {
            continue;
        }
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            mesh.nodes.get(tri[0]),
            mesh.nodes.get(tri[1]),
            mesh.nodes.get(tri[2]),
        ) else {
            continue;
        };
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cross = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let len = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
        if len <= 1e-12 {
            continue;
        }
        let n = [
            (cross[0] / len) as f32,
            (cross[1] / len) as f32,
            (cross[2] / len) as f32,
        ];
        let Ok(base) = u32::try_from(positions.len()) else {
            break;
        };
        positions.push(p0);
        positions.push(p1);
        positions.push(p2);
        normals.push(n);
        normals.push(n);
        normals.push(n);
        indices.push([base, base + 1, base + 2]);
    }
    (!indices.is_empty()).then_some(OverlayMesh3d {
        positions,
        normals,
        indices,
        color: [0.14, 0.78, 0.68, 0.78],
    })
}

enum GlyphPatch {
    Circular {
        center_mm: [f64; 3],
        diameter_mm: f64,
    },
    Rect {
        center_mm: [f64; 3],
        width_mm: f64,
        height_mm: f64,
        tangent_u: [f64; 3],
    },
    Point {
        pos_mm: [f64; 3],
    },
    AllBodies,
}

struct GlyphTargetInfo {
    centroid: [f64; 3],
    normal: [f64; 3],
    bounds: ([f64; 3], [f64; 3]),
    face_geom: Option<FaceLoadGeometry>,
    patch: Option<GlyphPatch>,
}

fn fallback_face_anchor_normal(
    label: &str,
    bbox: ([f64; 3], [f64; 3]),
    is_support: bool,
) -> ([f64; 3], [f64; 3]) {
    let (bmin, bmax) = bbox;
    let mid = [
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        0.5 * (bmin[2] + bmax[2]),
    ];
    let lower = label.trim().to_ascii_lowercase();
    if lower.contains("y-min") {
        ([mid[0], bmin[1], mid[2]], [0.0, -1.0, 0.0])
    } else if lower.contains("y-max") {
        ([mid[0], bmax[1], mid[2]], [0.0, 1.0, 0.0])
    } else if lower.contains("z-min") {
        ([mid[0], mid[1], bmin[2]], [0.0, 0.0, -1.0])
    } else if lower.contains("z-max") {
        ([mid[0], mid[1], bmax[2]], [0.0, 0.0, 1.0])
    } else if lower.contains("x-min") {
        ([bmin[0], mid[1], mid[2]], [-1.0, 0.0, 0.0])
    } else if lower.contains("x-max") {
        ([bmax[0], mid[1], mid[2]], [1.0, 0.0, 0.0])
    } else if is_support {
        ([bmin[0], mid[1], mid[2]], [-1.0, 0.0, 0.0])
    } else {
        ([bmax[0], mid[1], mid[2]], [1.0, 0.0, 0.0])
    }
}

fn resolve_glyph_target(
    scene: &calibr::view::CadScene,
    region: &SimTargetRegion,
    bbox: ([f64; 3], [f64; 3]),
    is_support: bool,
) -> GlyphTargetInfo {
    match region {
        SimTargetRegion::Faces(labels) => {
            let first = labels
                .iter()
                .find(|l| !l.trim().is_empty())
                .map_or("", String::as_str);
            let geom = face_geometry_metrics(scene, first);
            let (centroid, normal, bounds) = geom.as_ref().map_or_else(
                || {
                    let (pt, n) = fallback_face_anchor_normal(first, bbox, is_support);
                    (pt, n, bbox)
                },
                |g| (g.centroid, g.normal, g.bounds),
            );
            GlyphTargetInfo {
                centroid,
                normal,
                bounds,
                face_geom: geom,
                patch: None,
            }
        }
        SimTargetRegion::CircularPatch {
            face,
            center_mm,
            diameter_mm,
        } => {
            let geom = face_geometry_metrics(scene, face);
            let (normal, bounds) = geom.as_ref().map_or_else(
                || (fallback_face_anchor_normal(face, bbox, is_support).1, bbox),
                |g| (g.normal, g.bounds),
            );
            let center = snap_point_to_geom(*center_mm, geom.as_ref());
            GlyphTargetInfo {
                centroid: center,
                normal,
                bounds,
                face_geom: geom,
                patch: Some(GlyphPatch::Circular {
                    center_mm: center,
                    diameter_mm: *diameter_mm,
                }),
            }
        }
        SimTargetRegion::RectPatch {
            face,
            center_mm,
            width_mm,
            height_mm,
            tangent_u,
        } => {
            let geom = face_geometry_metrics(scene, face);
            let (normal, bounds) = geom.as_ref().map_or_else(
                || (fallback_face_anchor_normal(face, bbox, is_support).1, bbox),
                |g| (g.normal, g.bounds),
            );
            let center = snap_point_to_geom(*center_mm, geom.as_ref());
            GlyphTargetInfo {
                centroid: center,
                normal,
                bounds,
                face_geom: geom,
                patch: Some(GlyphPatch::Rect {
                    center_mm: center,
                    width_mm: *width_mm,
                    height_mm: *height_mm,
                    tangent_u: *tangent_u,
                }),
            }
        }
        SimTargetRegion::Point { pos_mm } => GlyphTargetInfo {
            centroid: *pos_mm,
            normal: [0.0, 0.0, 1.0],
            bounds: bbox,
            face_geom: None,
            patch: Some(GlyphPatch::Point { pos_mm: *pos_mm }),
        },
        SimTargetRegion::AllBodies => {
            let mid = [
                0.5 * (bbox.0[0] + bbox.1[0]),
                0.5 * (bbox.0[1] + bbox.1[1]),
                0.5 * (bbox.0[2] + bbox.1[2]),
            ];
            GlyphTargetInfo {
                centroid: mid,
                normal: [0.0, 0.0, 1.0],
                bounds: bbox,
                face_geom: None,
                patch: Some(GlyphPatch::AllBodies),
            }
        }
    }
}

fn snap_point_to_geom(p: [f64; 3], geom: Option<&FaceLoadGeometry>) -> [f64; 3] {
    let Some(fg) = geom else {
        return p;
    };
    if fg.triangles.is_empty() {
        return p;
    }
    let mut best_pt = p;
    let mut best_d2 = f64::INFINITY;
    for &[a, b, c] in &fg.triangles {
        let cand = closest_point_on_triangle_3d(p, a, b, c);
        let d2 = (cand[0] - p[0]).powi(2) + (cand[1] - p[1]).powi(2) + (cand[2] - p[2]).powi(2);
        if d2 < best_d2 {
            best_d2 = d2;
            best_pt = cand;
        }
    }
    best_pt
}

fn in_plane_tangent_basis(normal: [f64; 3], preferred_u: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let dot_un =
        preferred_u[0] * normal[0] + preferred_u[1] * normal[1] + preferred_u[2] * normal[2];
    let proj = [
        preferred_u[0] - dot_un * normal[0],
        preferred_u[1] - dot_un * normal[1],
        preferred_u[2] - dot_un * normal[2],
    ];
    let len = (proj[0] * proj[0] + proj[1] * proj[1] + proj[2] * proj[2]).sqrt();
    if len <= 1e-9 {
        return orthonormal_tangent_basis(normal);
    }
    let u = [proj[0] / len, proj[1] / len, proj[2] / len];
    let v = [
        normal[1] * u[2] - normal[2] * u[1],
        normal[2] * u[0] - normal[0] * u[2],
        normal[0] * u[1] - normal[1] * u[0],
    ];
    (u, v)
}

fn sample_target_points(
    info: &GlyphTargetInfo,
    tu: [f64; 3],
    tv: [f64; 3],
    pad: f64,
    arrow_len: f64,
) -> Vec<[f64; 3]> {
    let n = info.normal;
    let lift = |p: [f64; 3]| [p[0] + n[0] * pad, p[1] + n[1] * pad, p[2] + n[2] * pad];
    match &info.patch {
        Some(GlyphPatch::Circular {
            center_mm,
            diameter_mm,
        }) => {
            let r = 0.5 * diameter_mm.max(0.5);
            let c = lift(*center_mm);
            if r < 2.0 {
                return vec![c];
            }
            let d = r * 0.48;
            vec![
                c,
                offset2(c, tu, d, tv, 0.0),
                offset2(c, tu, -d, tv, 0.0),
                offset2(c, tu, 0.0, tv, d),
                offset2(c, tu, 0.0, tv, -d),
            ]
        }
        Some(GlyphPatch::Rect {
            center_mm,
            width_mm,
            height_mm,
            tangent_u,
        }) => {
            let (ru, rv) = in_plane_tangent_basis(n, *tangent_u);
            let hw = 0.30 * width_mm.max(0.5);
            let hh = 0.30 * height_mm.max(0.5);
            let c = lift(*center_mm);
            if hw < 1.0 || hh < 1.0 {
                return vec![c];
            }
            vec![
                offset2(c, ru, -hw, rv, -hh),
                offset2(c, ru, hw, rv, -hh),
                offset2(c, ru, -hw, rv, hh),
                offset2(c, ru, hw, rv, hh),
            ]
        }
        Some(GlyphPatch::Point { pos_mm }) => vec![lift(*pos_mm)],
        Some(GlyphPatch::AllBodies) => vec![lift(info.centroid)],
        None => info.face_geom.as_ref().map_or_else(
            || {
                distributed_face_anchors_adaptive(
                    lift(info.centroid),
                    info.bounds,
                    tu,
                    tv,
                    arrow_len * 0.45,
                )
            },
            |fg| sample_face_grid_adaptive(fg, tu, tv, n, pad),
        ),
    }
}

fn emit_target_tint_and_frame(
    overlays: &mut Vec<OverlayMesh3d>,
    info: &GlyphTargetInfo,
    tint_color: [f32; 4],
    frame_color: [f32; 4],
    arrow_len: f64,
) {
    let n = info.normal;
    let (tu, tv) = orthonormal_tangent_basis(n);
    match &info.patch {
        Some(GlyphPatch::Circular {
            center_mm,
            diameter_mm,
        }) => {
            let r = (0.5 * diameter_mm).max(0.5);
            let c = [
                center_mm[0] + n[0] * 0.10,
                center_mm[1] + n[1] * 0.10,
                center_mm[2] + n[2] * 0.10,
            ];
            let mut tint = OverlayMeshBuilder::default();
            tint.push_disc(c, tu, tv, r, n, 24);
            if !tint.indices.is_empty() {
                overlays.push(tint.into_mesh(tint_color));
            }
            let tube_r = (r * 0.08).clamp(0.25, arrow_len * 0.04);
            let mut ring = OverlayMeshBuilder::default();
            let ring_c = [
                c[0] + n[0] * (tube_r * 0.6),
                c[1] + n[1] * (tube_r * 0.6),
                c[2] + n[2] * (tube_r * 0.6),
            ];
            let _ = ring.push_torus_arc(ring_c, tu, tv, n, r, tube_r, std::f64::consts::TAU, 28, 8);
            if !ring.indices.is_empty() {
                overlays.push(ring.into_mesh(frame_color));
            }
        }
        Some(GlyphPatch::Rect {
            center_mm,
            width_mm,
            height_mm,
            tangent_u,
        }) => {
            let (ru, rv) = in_plane_tangent_basis(n, *tangent_u);
            let hw = (0.5 * width_mm).max(0.5);
            let hh = (0.5 * height_mm).max(0.5);
            let c = [
                center_mm[0] + n[0] * 0.10,
                center_mm[1] + n[1] * 0.10,
                center_mm[2] + n[2] * 0.10,
            ];
            let p00 = offset2(c, ru, -hw, rv, -hh);
            let p10 = offset2(c, ru, hw, rv, -hh);
            let p11 = offset2(c, ru, hw, rv, hh);
            let p01 = offset2(c, ru, -hw, rv, hh);
            let mut tint = OverlayMeshBuilder::default();
            tint.push_quad(p00, p10, p11, p01, n);
            if !tint.indices.is_empty() {
                overlays.push(tint.into_mesh(tint_color));
            }
            let tube_r = (width_mm.min(*height_mm) * 0.035).clamp(0.25, arrow_len * 0.04);
            let lift = [
                n[0] * tube_r * 0.6,
                n[1] * tube_r * 0.6,
                n[2] * tube_r * 0.6,
            ];
            let q = [
                [p00[0] + lift[0], p00[1] + lift[1], p00[2] + lift[2]],
                [p10[0] + lift[0], p10[1] + lift[1], p10[2] + lift[2]],
                [p11[0] + lift[0], p11[1] + lift[1], p11[2] + lift[2]],
                [p01[0] + lift[0], p01[1] + lift[1], p01[2] + lift[2]],
            ];
            let mut frame = OverlayMeshBuilder::default();
            for i in 0..4 {
                let next = (i + 1) % 4;
                frame.push_cylinder(q[i], q[next], tube_r, 8);
                frame.push_sphere(q[i], tube_r * 1.15, 8, 5);
            }
            if !frame.indices.is_empty() {
                overlays.push(frame.into_mesh(frame_color));
            }
        }
        Some(GlyphPatch::Point { .. } | GlyphPatch::AllBodies) => {}
        None => {
            if let Some(fg) = &info.face_geom
                && let Some(tint_mesh) = build_face_tint_mesh(fg, n, 0.08, tint_color)
            {
                overlays.push(tint_mesh);
            }
        }
    }
}

fn normalized_or_fallback(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-9 && len.is_finite() {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        fallback
    }
}

fn emit_support_glyphs(
    overlays: &mut Vec<OverlayMesh3d>,
    sup: &SimSupportItem,
    info: &GlyphTargetInfo,
    arrow_len: f64,
    max_span: f64,
) {
    let n = sup
        .normal
        .map_or(info.normal, |ov| normalized_or_fallback(ov, info.normal));
    let (tu, tv) = orthonormal_tangent_basis(n);
    let (u_span, v_span) = info
        .face_geom
        .as_ref()
        .and_then(|fg| face_uv_spans(fg, tu, tv).map(|(u0, u1, v0, v1)| (u1 - u0, v1 - v0)))
        .unwrap_or((arrow_len, arrow_len));
    let min_face_dim = u_span.min(v_span).max(4.0);
    let glyph_r = (min_face_dim * 0.16).clamp(1.0, arrow_len * 0.14);

    let (tint_color, solid_color) = match sup.kind {
        SimSupportKind::Fixed => ([0.10, 0.65, 0.36, 0.20], [0.10, 0.65, 0.36, 1.0]),
        SimSupportKind::Roller => ([0.12, 0.56, 0.85, 0.20], [0.12, 0.56, 0.85, 1.0]),
        SimSupportKind::Pin => ([0.08, 0.68, 0.76, 0.20], [0.08, 0.68, 0.76, 1.0]),
        SimSupportKind::PrescribedDisplacement => {
            ([0.90, 0.58, 0.10, 0.18], [0.90, 0.58, 0.10, 1.0])
        }
        SimSupportKind::Symmetry => ([0.45, 0.42, 0.92, 0.22], [0.45, 0.42, 0.92, 1.0]),
        SimSupportKind::ElasticWinkler => ([0.52, 0.72, 0.16, 0.20], [0.52, 0.72, 0.16, 1.0]),
    };
    emit_target_tint_and_frame(overlays, info, tint_color, solid_color, arrow_len);

    let pts = if info.patch.is_some() {
        sample_target_points(info, tu, tv, 0.12, arrow_len)
    } else {
        info.face_geom.as_ref().map_or_else(
            || vec![info.centroid],
            |fg| sample_face_grid_adaptive(fg, tu, tv, info.normal, 0.10),
        )
    };

    let mut builder = OverlayMeshBuilder::default();
    match sup.kind {
        SimSupportKind::Fixed => {
            let cone_h = glyph_r * 1.45;
            for pt in pts {
                let apex = [
                    pt[0] + n[0] * 0.15,
                    pt[1] + n[1] * 0.15,
                    pt[2] + n[2] * 0.15,
                ];
                let base_c = [
                    apex[0] + n[0] * cone_h,
                    apex[1] + n[1] * cone_h,
                    apex[2] + n[2] * cone_h,
                ];
                builder.push_cone(base_c, apex, glyph_r, 12);
            }
        }
        SimSupportKind::Roller => {
            let sphere_r = glyph_r * 0.72;
            let plate_t = sphere_r * 0.38;
            for pt in &pts {
                let c = [
                    pt[0] + n[0] * (sphere_r + 0.12),
                    pt[1] + n[1] * (sphere_r + 0.12),
                    pt[2] + n[2] * (sphere_r + 0.12),
                ];
                builder.push_sphere(c, sphere_r, 10, 6);
                let p0 = [
                    pt[0] + n[0] * (2.0 * sphere_r + 0.15),
                    pt[1] + n[1] * (2.0 * sphere_r + 0.15),
                    pt[2] + n[2] * (2.0 * sphere_r + 0.15),
                ];
                let p1 = [
                    p0[0] + n[0] * plate_t,
                    p0[1] + n[1] * plate_t,
                    p0[2] + n[2] * plate_t,
                ];
                builder.push_cylinder(p0, p1, sphere_r * 1.55, 12);
            }
        }
        SimSupportKind::Pin => {
            let ax = normalized_or_fallback(sup.axis_dir, n);
            let (pu, pv) = orthonormal_tangent_basis(ax);
            let ring_r = (min_face_dim * 0.32).clamp(glyph_r * 1.3, arrow_len * 0.45);
            let tube_r = (ring_r * 0.14).clamp(0.35, arrow_len * 0.04);
            let half_off = ring_r * 0.32;
            for sgn in [-1.0_f64, 1.0_f64] {
                let c = [
                    info.centroid[0] + ax[0] * (sgn * half_off),
                    info.centroid[1] + ax[1] * (sgn * half_off),
                    info.centroid[2] + ax[2] * (sgn * half_off),
                ];
                let _ = builder.push_torus_arc(
                    c,
                    pu,
                    pv,
                    ax,
                    ring_r,
                    tube_r,
                    std::f64::consts::TAU,
                    24,
                    8,
                );
            }
            let p0 = [
                info.centroid[0] - ax[0] * (half_off * 1.3),
                info.centroid[1] - ax[1] * (half_off * 1.3),
                info.centroid[2] - ax[2] * (half_off * 1.3),
            ];
            let p1 = [
                info.centroid[0] + ax[0] * (half_off * 1.3),
                info.centroid[1] + ax[1] * (half_off * 1.3),
                info.centroid[2] + ax[2] * (half_off * 1.3),
            ];
            builder.push_cylinder(p0, p1, tube_r * 0.85, 10);
        }
        SimSupportKind::PrescribedDisplacement => {
            let disp_len = arrow_len * 0.65;
            let basis = match sup.csys {
                LoadCsys::LocalCartesian { x_axis, z_axis, .. } => {
                    let z = normalized_or_fallback(z_axis, [0.0, 0.0, 1.0]);
                    let (x, y) = in_plane_tangent_basis(z, x_axis);
                    [x, y, z]
                }
                _ => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            };
            for pt in pts.into_iter().take(4) {
                builder.push_sphere(pt, glyph_r * 0.45, 8, 5);
                for (axis_idx, &fixed) in sup.fix_xyz.iter().enumerate() {
                    if !fixed {
                        continue;
                    }
                    let sign = if sup.disp_mm[axis_idx] < 0.0 {
                        -1.0
                    } else {
                        1.0
                    };
                    let d = [
                        basis[axis_idx][0] * sign,
                        basis[axis_idx][1] * sign,
                        basis[axis_idx][2] * sign,
                    ];
                    let (tail, tip) = oriented_arrow_endpoints(pt, d, n, disp_len);
                    builder.push_arrow(tail, tip, d, disp_len, false);
                }
            }
        }
        SimSupportKind::Symmetry => {
            let hw = (0.58 * u_span).max(max_span * 0.14);
            let hh = (0.58 * v_span).max(max_span * 0.14);
            let c = [
                info.centroid[0] + n[0] * 0.14,
                info.centroid[1] + n[1] * 0.14,
                info.centroid[2] + n[2] * 0.14,
            ];
            let p00 = offset2(c, tu, -hw, tv, -hh);
            let p10 = offset2(c, tu, hw, tv, -hh);
            let p11 = offset2(c, tu, hw, tv, hh);
            let p01 = offset2(c, tu, -hw, tv, hh);
            let tube_r = (arrow_len * 0.032).clamp(0.3, 1.5);
            let corners = [p00, p10, p11, p01];
            for i in 0..4 {
                let next = (i + 1) % 4;
                builder.push_cylinder(corners[i], corners[next], tube_r, 8);
            }
            let tip_out = [
                c[0] + n[0] * (arrow_len * 0.45),
                c[1] + n[1] * (arrow_len * 0.45),
                c[2] + n[2] * (arrow_len * 0.45),
            ];
            builder.push_arrow(c, tip_out, n, arrow_len * 0.45, false);
        }
        SimSupportKind::ElasticWinkler => {
            let coil_h = arrow_len * 0.52;
            let coil_r = glyph_r * 0.65;
            let wire_r = (coil_r * 0.22).clamp(0.22, arrow_len * 0.028);
            let steps = 8_usize;
            for pt in pts {
                let mut prev = [
                    pt[0] + n[0] * 0.15,
                    pt[1] + n[1] * 0.15,
                    pt[2] + n[2] * 0.15,
                ];
                for s in 1..=steps {
                    let t = (s as f64) / (steps as f64);
                    let ang = std::f64::consts::TAU * 2.0 * t;
                    let (sin_a, cos_a) = ang.sin_cos();
                    let next = [
                        pt[0]
                            + n[0] * (0.15 + coil_h * t)
                            + tu[0] * (coil_r * cos_a)
                            + tv[0] * (coil_r * sin_a),
                        pt[1]
                            + n[1] * (0.15 + coil_h * t)
                            + tu[1] * (coil_r * cos_a)
                            + tv[1] * (coil_r * sin_a),
                        pt[2]
                            + n[2] * (0.15 + coil_h * t)
                            + tu[2] * (coil_r * cos_a)
                            + tv[2] * (coil_r * sin_a),
                    ];
                    builder.push_cylinder(prev, next, wire_r, 8);
                    prev = next;
                }
                let pad_top = [
                    pt[0] + n[0] * (0.15 + coil_h + wire_r * 1.8),
                    pt[1] + n[1] * (0.15 + coil_h + wire_r * 1.8),
                    pt[2] + n[2] * (0.15 + coil_h + wire_r * 1.8),
                ];
                builder.push_cylinder(prev, pad_top, coil_r * 1.15, 10);
            }
        }
    }
    if !builder.indices.is_empty() {
        overlays.push(builder.into_mesh(solid_color));
    }
}

type CalloutAnchor = ([f64; 3], [f64; 3], [f64; 3], String);

fn emit_load_glyphs(
    overlays: &mut Vec<OverlayMesh3d>,
    load: &SimLoadItem,
    info: &GlyphTargetInfo,
    bbox: ([f64; 3], [f64; 3]),
    arrow_len: f64,
    max_span: f64,
) -> Option<CalloutAnchor> {
    let load_pt = info.centroid;
    let load_normal = info.normal;
    let (tu, tv) = orthonormal_tangent_basis(load_normal);
    let surface_pad = 0.12;
    let anchor_out = [
        load_pt[0] + load_normal[0] * surface_pad,
        load_pt[1] + load_normal[1] * surface_pad,
        load_pt[2] + load_normal[2] * surface_pad,
    ];
    let f = load.force_n;
    let f_mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt().max(1e-6);
    let dir = match load.kind {
        SimLoadKind::Pressure | SimLoadKind::Hydrostatic => {
            let sign = if load.pressure_mpa >= 0.0 { -1.0 } else { 1.0 };
            [
                load_normal[0] * sign,
                load_normal[1] * sign,
                load_normal[2] * sign,
            ]
        }
        _ => match load.direction {
            SimLoadDirection::NormalToFace => [-load_normal[0], -load_normal[1], -load_normal[2]],
            _ => [f[0] / f_mag, f[1] / f_mag, f[2] / f_mag],
        },
    };
    let dir_tag = load.direction.short_tag();
    let normal_dot = dir[0] * load_normal[0] + dir[1] * load_normal[1] + dir[2] * load_normal[2];
    let is_tangential_force = normal_dot.abs() < 0.7
        && matches!(
            load.kind,
            SimLoadKind::DistributedForce | SimLoadKind::PointForce
        );
    let dist_head_r = arrow_len * 0.125;
    let bold_head_r = arrow_len * 0.14;

    let (tint_color, solid_color) = match load.kind {
        SimLoadKind::Hydrostatic => ([0.14, 0.48, 0.88, 0.22], [0.14, 0.48, 0.88, 1.0]),
        SimLoadKind::Bearing => ([0.92, 0.36, 0.14, 0.22], [0.92, 0.36, 0.14, 1.0]),
        SimLoadKind::Torque => ([0.88, 0.18, 0.18, 0.22], [0.88, 0.35, 0.12, 1.0]),
        SimLoadKind::RemoteForce => ([0.82, 0.22, 0.56, 0.20], [0.82, 0.22, 0.56, 1.0]),
        SimLoadKind::Gravity => ([0.65, 0.35, 0.85, 0.15], [0.65, 0.35, 0.85, 1.0]),
        SimLoadKind::Centrifugal => ([0.85, 0.45, 0.12, 0.15], [0.85, 0.45, 0.12, 1.0]),
        _ => ([0.88, 0.18, 0.18, 0.22], [0.88, 0.18, 0.18, 1.0]),
    };

    if !matches!(load.kind, SimLoadKind::Gravity | SimLoadKind::Centrifugal) {
        emit_target_tint_and_frame(overlays, info, tint_color, solid_color, arrow_len);
    }

    let mut builder = OverlayMeshBuilder::default();
    let callout = match load.kind {
        SimLoadKind::DistributedForce | SimLoadKind::Pressure => {
            let sample_pad = if is_tangential_force {
                (0.5 * arrow_len * normal_dot.abs() + dist_head_r * 1.15).max(dist_head_r * 2.5)
            } else {
                surface_pad
            };
            let grid_pts = sample_target_points(info, tu, tv, sample_pad, arrow_len);
            let mut center_tail = anchor_out;
            let mid_idx = grid_pts.len() / 2;
            for (idx, pt) in grid_pts.iter().enumerate() {
                let (tail, tip) = if is_tangential_force {
                    tangential_centered_arrow_endpoints(*pt, dir, arrow_len)
                } else {
                    oriented_arrow_endpoints(*pt, dir, load_normal, arrow_len)
                };
                if idx == mid_idx {
                    center_tail = tail;
                }
                builder.push_arrow(tail, tip, dir, arrow_len, false);
            }
            let label = match load.kind {
                SimLoadKind::Pressure => {
                    format!("{:.2} MPa · Normal (Pressure)", load.pressure_mpa)
                }
                _ => format!("{} · {dir_tag} (Distributed)", format_force_label(f, f_mag)),
            };
            let lbl_pos = unobstructed_load_callout_pos(load_pt, dir, load_normal, arrow_len);
            (center_tail, center_tail, lbl_pos, label)
        }
        SimLoadKind::Hydrostatic => {
            let grid_pts = sample_target_points(info, tu, tv, surface_pad, arrow_len);
            let g_vec = load.gravity_m_s2;
            let p_at = |pt: [f64; 3]| -> f64 {
                let dx_m = (pt[0] - load.ref_point_mm[0]) * 1e-3;
                let dy_m = (pt[1] - load.ref_point_mm[1]) * 1e-3;
                let dz_m = (pt[2] - load.ref_point_mm[2]) * 1e-3;
                let p_mpa = load.pressure_mpa
                    + (load.fluid_density_kg_m3
                        * (g_vec[0] * dx_m + g_vec[1] * dy_m + g_vec[2] * dz_m))
                        * 1e-6;
                if load.compressive_only {
                    p_mpa.max(0.0)
                } else {
                    p_mpa
                }
            };
            let p_max = grid_pts
                .iter()
                .map(|pt| p_at(*pt).abs())
                .fold(1e-6_f64, f64::max);
            let mut center_tail = anchor_out;
            let mid_idx = grid_pts.len() / 2;
            for (idx, pt) in grid_pts.iter().enumerate() {
                let p_val = p_at(*pt);
                let scale = (0.35 + 0.75 * (p_val.abs() / p_max)).clamp(0.35, 1.15);
                let d_pt = if p_val >= 0.0 {
                    [-load_normal[0], -load_normal[1], -load_normal[2]]
                } else {
                    load_normal
                };
                let (tail, tip) =
                    oriented_arrow_endpoints(*pt, d_pt, load_normal, arrow_len * scale);
                if idx == mid_idx {
                    center_tail = tail;
                }
                builder.push_arrow(tail, tip, d_pt, arrow_len * scale, false);
            }
            let lbl_pos = unobstructed_load_callout_pos(load_pt, dir, load_normal, arrow_len);
            (
                center_tail,
                center_tail,
                lbl_pos,
                format!("{:.2} MPa (Hydrostatic)", load.pressure_mpa),
            )
        }
        SimLoadKind::PointForce => {
            let pt_anchor = if is_tangential_force {
                let pad = (0.5 * arrow_len * normal_dot.abs() + bold_head_r * 1.15)
                    .max(bold_head_r * 2.5);
                [
                    load_pt[0] + load_normal[0] * pad,
                    load_pt[1] + load_normal[1] * pad,
                    load_pt[2] + load_normal[2] * pad,
                ]
            } else {
                anchor_out
            };
            let (tail, tip) = if is_tangential_force {
                tangential_centered_arrow_endpoints(pt_anchor, dir, arrow_len)
            } else {
                oriented_arrow_endpoints(pt_anchor, dir, load_normal, arrow_len)
            };
            builder.push_arrow(tail, tip, dir, arrow_len, true);
            builder.push_sphere(pt_anchor, arrow_len * 0.085, 10, 6);
            let lbl_pos = unobstructed_load_callout_pos(load_pt, dir, load_normal, arrow_len);
            (
                tail,
                tail,
                lbl_pos,
                format!("{} · {dir_tag} (Point)", format_force_label(f, f_mag)),
            )
        }
        SimLoadKind::Bearing => {
            let ax = normalized_or_fallback(load.axis_dir, [0.0, 0.0, 1.0]);
            let load_d = normalized_or_fallback(load.bearing_load_dir, [0.0, 0.0, -1.0]);
            let dot_la = load_d[0] * ax[0] + load_d[1] * ax[1] + load_d[2] * ax[2];
            let perp = normalized_or_fallback(
                [
                    load_d[0] - dot_la * ax[0],
                    load_d[1] - dot_la * ax[1],
                    load_d[2] - dot_la * ax[2],
                ],
                tu,
            );
            let ortho = [
                ax[1] * perp[2] - ax[2] * perp[1],
                ax[2] * perp[0] - ax[0] * perp[2],
                ax[0] * perp[1] - ax[1] * perp[0],
            ];
            let r_fan = (arrow_len * 0.45).max(4.0);
            let center = load.axis_origin_mm.unwrap_or(load_pt);
            for k in -2_i32..=2_i32 {
                let theta = (f64::from(k) / 2.5) * (std::f64::consts::FRAC_PI_2 * 0.85);
                let (sin_t, cos_t) = theta.sin_cos();
                let rad = [
                    perp[0] * cos_t + ortho[0] * sin_t,
                    perp[1] * cos_t + ortho[1] * sin_t,
                    perp[2] * cos_t + ortho[2] * sin_t,
                ];
                let len = arrow_len * 0.72 * cos_t.max(0.35);
                let tip = [
                    center[0] + rad[0] * r_fan,
                    center[1] + rad[1] * r_fan,
                    center[2] + rad[2] * r_fan,
                ];
                let tail = [
                    tip[0] - rad[0] * len,
                    tip[1] - rad[1] * len,
                    tip[2] - rad[2] * len,
                ];
                builder.push_arrow(tail, tip, rad, len, false);
            }
            let lbl_pos = unobstructed_load_callout_pos(center, perp, load_normal, arrow_len);
            (
                center,
                center,
                lbl_pos,
                format!("{:.0} N (Bearing)", load.bearing_total_force_n),
            )
        }
        SimLoadKind::Torque => {
            let ax = load
                .torque_axis_dir
                .map_or(load_normal, |v| normalized_or_fallback(v, load_normal));
            let (atu, atv) = orthonormal_tangent_basis(ax);
            let origin = load.axis_origin_mm.unwrap_or(load_pt);
            let r = arrow_len * 0.40;
            let tube_r = arrow_len * 0.036;
            let ccw = load.torque_nm >= 0.0;
            let sweep = if ccw {
                1.5 * std::f64::consts::PI
            } else {
                -1.5 * std::f64::consts::PI
            };
            let arc_center = [
                origin[0] + ax[0] * (tube_r * 1.4 + surface_pad),
                origin[1] + ax[1] * (tube_r * 1.4 + surface_pad),
                origin[2] + ax[2] * (tube_r * 1.4 + surface_pad),
            ];
            let (end_pt, end_tangent) =
                builder.push_torus_arc(arc_center, atu, atv, ax, r, tube_r, sweep, 24, 10);
            let head_len = arrow_len * 0.22;
            let head_r = arrow_len * 0.10;
            let apex = [
                end_pt[0] + end_tangent[0] * head_len,
                end_pt[1] + end_tangent[1] * head_len,
                end_pt[2] + end_tangent[2] * head_len,
            ];
            builder.push_cone(end_pt, apex, head_r, 12);
            let lbl_pos = [
                end_pt[0] + ax[0] * (arrow_len * 0.35),
                end_pt[1] + ax[1] * (arrow_len * 0.35),
                end_pt[2] + ax[2] * (arrow_len * 0.35),
            ];
            (
                end_pt,
                end_pt,
                lbl_pos,
                format!("{:.1} N·m (Torque)", load.torque_nm),
            )
        }
        SimLoadKind::RemoteForce => {
            let pilot = load.ref_point_mm;
            let grid_pts = sample_target_points(info, tu, tv, surface_pad, arrow_len);
            let leader_r = (arrow_len * 0.018).clamp(0.22, 1.0);
            for pt in grid_pts.iter().take(4) {
                builder.push_cylinder(pilot, *pt, leader_r, 8);
            }
            builder.push_sphere(pilot, arrow_len * 0.09, 10, 6);
            let f_dir = normalized_or_fallback(f, [0.0, 0.0, -1.0]);
            let tip = [
                pilot[0] + f_dir[0] * arrow_len,
                pilot[1] + f_dir[1] * arrow_len,
                pilot[2] + f_dir[2] * arrow_len,
            ];
            builder.push_arrow(pilot, tip, f_dir, arrow_len, true);
            let lbl_pos = [
                tip[0] + f_dir[0] * (arrow_len * 0.25),
                tip[1] + f_dir[1] * (arrow_len * 0.25),
                tip[2] + f_dir[2] * (arrow_len * 0.25),
            ];
            (
                pilot,
                pilot,
                lbl_pos,
                format!("{} (Remote)", format_force_label(f, f_mag)),
            )
        }
        SimLoadKind::Gravity => {
            let g = load.gravity_m_s2;
            let g_mag = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            let g_dir = normalized_or_fallback(g, [0.0, 0.0, -1.0]);
            let corner = [
                bbox.1[0] + max_span * 0.14,
                bbox.1[1] + max_span * 0.14,
                bbox.1[2] + max_span * 0.14,
            ];
            let g_len = arrow_len * 0.85;
            let tip = [
                corner[0] + g_dir[0] * g_len,
                corner[1] + g_dir[1] * g_len,
                corner[2] + g_dir[2] * g_len,
            ];
            builder.push_sphere(corner, arrow_len * 0.075, 10, 6);
            builder.push_arrow(corner, tip, g_dir, g_len, true);
            let lbl_pos = [
                tip[0] + g_dir[0] * (arrow_len * 0.25),
                tip[1] + g_dir[1] * (arrow_len * 0.25),
                tip[2] + g_dir[2] * (arrow_len * 0.25),
            ];
            (
                corner,
                corner,
                lbl_pos,
                format!("{g_mag:.2} m/s² (Gravity)"),
            )
        }
        SimLoadKind::Centrifugal => {
            let ax = normalized_or_fallback(load.axis_dir, [0.0, 0.0, 1.0]);
            let origin = load.axis_origin_mm.unwrap_or(load.ref_point_mm);
            let half_ax = max_span * 0.65;
            let p0 = [
                origin[0] - ax[0] * half_ax,
                origin[1] - ax[1] * half_ax,
                origin[2] - ax[2] * half_ax,
            ];
            let p1 = [
                origin[0] + ax[0] * half_ax,
                origin[1] + ax[1] * half_ax,
                origin[2] + ax[2] * half_ax,
            ];
            let shaft_r = (arrow_len * 0.028).clamp(0.3, 1.5);
            builder.push_cylinder(p0, p1, shaft_r, 10);
            let (au, av) = orthonormal_tangent_basis(ax);
            let arc_r = arrow_len * 0.35;
            let (end_pt, end_tan) = builder.push_torus_arc(
                p1,
                au,
                av,
                ax,
                arc_r,
                shaft_r,
                1.5 * std::f64::consts::PI,
                20,
                8,
            );
            let cone_apex = [
                end_pt[0] + end_tan[0] * (arrow_len * 0.18),
                end_pt[1] + end_tan[1] * (arrow_len * 0.18),
                end_pt[2] + end_tan[2] * (arrow_len * 0.18),
            ];
            builder.push_cone(end_pt, cone_apex, arrow_len * 0.08, 10);
            let rad_len = arrow_len * 0.55;
            for dir_r in [au, [-au[0], -au[1], -au[2]], av, [-av[0], -av[1], -av[2]]] {
                let tail = [
                    origin[0] + dir_r[0] * (arc_r * 0.4),
                    origin[1] + dir_r[1] * (arc_r * 0.4),
                    origin[2] + dir_r[2] * (arc_r * 0.4),
                ];
                let tip = [
                    tail[0] + dir_r[0] * rad_len,
                    tail[1] + dir_r[1] * rad_len,
                    tail[2] + dir_r[2] * rad_len,
                ];
                builder.push_arrow(tail, tip, dir_r, rad_len, false);
            }
            let lbl_pos = [
                p1[0] + ax[0] * (arrow_len * 0.25),
                p1[1] + ax[1] * (arrow_len * 0.25),
                p1[2] + ax[2] * (arrow_len * 0.25),
            ];
            (
                p1,
                p1,
                lbl_pos,
                format!("{:.1} rad/s (Centrifugal)", load.omega_rad_s),
            )
        }
    };

    if !builder.indices.is_empty() {
        overlays.push(builder.into_mesh(solid_color));
    }
    Some(callout)
}

fn unobstructed_load_callout_pos(
    centroid: [f64; 3],
    load_dir: [f64; 3],
    face_normal: [f64; 3],
    arrow_len: f64,
) -> [f64; 3] {
    let outward_dot =
        load_dir[0] * face_normal[0] + load_dir[1] * face_normal[1] + load_dir[2] * face_normal[2];
    let dir_scale = if outward_dot.abs() < 0.7 {
        0.75 * arrow_len
    } else if outward_dot > 0.2 {
        1.35 * arrow_len
    } else {
        -1.35 * arrow_len
    };
    let normal_lift = if outward_dot.abs() < 0.7 {
        (0.5 * arrow_len * outward_dot.abs() + 0.35 * arrow_len).max(0.48 * arrow_len)
    } else {
        0.25 * arrow_len
    };
    [
        centroid[0] + load_dir[0] * dir_scale + face_normal[0] * normal_lift,
        centroid[1] + load_dir[1] * dir_scale + face_normal[1] * normal_lift,
        centroid[2] + load_dir[2] * dir_scale + face_normal[2] * normal_lift,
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

    fn push_quad(
        &mut self,
        p0: [f64; 3],
        p1: [f64; 3],
        p2: [f64; 3],
        p3: [f64; 3],
        normal: [f64; 3],
    ) {
        let a = self.push_vertex(p0, normal);
        let b = self.push_vertex(p1, normal);
        let c = self.push_vertex(p2, normal);
        let d = self.push_vertex(p3, normal);
        self.indices.push([a, b, c]);
        self.indices.push([a, c, d]);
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
        if (sweep.abs() - std::f64::consts::TAU).abs() > 1e-4 {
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
        }
        (end_center, end_tangent)
    }
}

fn tangential_centered_arrow_endpoints(
    anchor_out: [f64; 3],
    dir: [f64; 3],
    arrow_len: f64,
) -> ([f64; 3], [f64; 3]) {
    let half = 0.5 * arrow_len;
    (
        [
            anchor_out[0] - dir[0] * half,
            anchor_out[1] - dir[1] * half,
            anchor_out[2] - dir[2] * half,
        ],
        [
            anchor_out[0] + dir[0] * half,
            anchor_out[1] + dir[1] * half,
            anchor_out[2] + dir[2] * half,
        ],
    )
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
