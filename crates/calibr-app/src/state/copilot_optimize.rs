//! Closed-loop FP64 CAD-FEA design optimization driver on [`StudioState`].

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use calibr::ai::{
    DEFAULT_OPTIMIZE_MAX_ITERATIONS, DEFAULT_OPTIMIZE_MIN_FOS, MAX_OPTIMIZE_ITERATIONS,
    MIN_OPTIMIZE_ITERATIONS, OptimizeGoal, OptimizeOutcome,
};
use calibr::features::{EvaluatorConfig, PartEvaluation, evaluate_document};
use calibr::model::{ConfigId, CstDocument, EntityAnchor};
use calibr::sim::{ElementOrder, IsotropicMaterial, StaticSolverConfig};
use calibr::sketch::Sketch2d;
use calibr_study::{ClosedLoopConfig, FeaEvalConfig, run_closed_loop_optimize};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    ComputeRevisionStamp, CopilotFeaComparison, CopilotMessage, SimLoadDirection, SimLoadKind,
    SimSetupState, StudioState, build_bcs_and_loads_for_candidate, extract_face_anchor_for_set,
    extract_face_boundary_box,
};

/// Result returned by [`StudioState::copilot_run_design_optimize`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizeRunSummary {
    /// Complete closed-loop CAD + FP64 FEA optimization outcome and evaluation trace.
    pub outcome: OptimizeOutcome,
    /// Human-readable summary of enforced design constraints.
    pub goal_summary: String,
    /// Concise status summary posted to the Assistant transcript.
    pub message: String,
    /// `true` when an atomic dry-run `CstPatch` was staged on `copilot.pending_patch`.
    pub patch_staged: bool,
}

/// Optional temporary simulation overrides passed into closed-loop design optimization.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OptimizeSimOverrides {
    /// Optional material preset slug or alias overriding the study material during optimization.
    pub material: Option<String>,
    /// Optional scalar load force magnitude in Newtons (negative acts along `-Z`).
    pub load_newtons: Option<f64>,
    /// Optional fixed support face set label (for example `"X-min"` or `"x_min"`).
    pub fixed_set: Option<String>,
    /// Optional loaded face set label (for example `"X-max"` or `"x_max"`).
    pub load_set: Option<String>,
    /// Optional target tetrahedral element edge length in millimeters (`> 0`).
    pub target_edge_mm: Option<f64>,
}

/// Self-contained `Send + 'static` snapshot prepared for off-thread closed-loop CAD + FEA optimization.
#[derive(Debug, Clone)]
pub struct PreparedOptimizeJob {
    /// Validated optimization objectives and parameter constraints.
    pub goal: OptimizeGoal,
    /// Cloned `.calibr` CST document evaluated per candidate.
    pub doc: CstDocument,
    /// Active configuration identifier, if any.
    pub config_id: Option<ConfigId>,
    /// Snapshot of active parametric sketches.
    pub sketches: BTreeMap<String, Sketch2d>,
    /// Cloned simulation setup snapshot with temporary overrides applied.
    pub sim_setup: SimSetupState,
    /// Immutable snapshot of the baseline B-Rep evaluation, if available.
    pub eval: Option<Arc<PartEvaluation>>,
    /// Parametric evaluator configuration including active material density.
    pub eval_config: EvaluatorConfig,
    /// Linear elastic isotropic material properties for FEA solves.
    pub material: IsotropicMaterial,
    /// Material yield strength in MPa used for Factor of Safety calculation.
    pub yield_strength_mpa: f64,
    /// Tetrahedral finite element interpolation order.
    pub element_order: ElementOrder,
    /// Target tetrahedral element edge length in millimeters (`> 0`).
    pub target_edge_mm: f64,
    /// Persistent topological anchor for the fixed support face, when available.
    pub fixed_face_anchor: Option<EntityAnchor>,
    /// Persistent topological anchor for the loaded face, when available.
    pub load_face_anchor: Option<EntityAnchor>,
    /// Fallback bounding box for the fixed face when no anchor exists.
    pub fixed_face_box: Option<([f64; 3], [f64; 3])>,
    /// Fallback bounding box for the loaded face when no anchor exists.
    pub load_face_box: Option<([f64; 3], [f64; 3])>,
    /// Revision stamp captured at job preparation time for stale-result rejection.
    pub stamp: ComputeRevisionStamp,
    /// Cooperative cancellation flag polled between iterations and inside the FEA solver.
    pub cancel: Arc<AtomicBool>,
}

/// Pure CPU-bound result returned by [`execute_design_optimize_job`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClosedLoopOutcome {
    /// Complete closed-loop CAD + FP64 FEA optimization outcome and evaluation trace.
    pub outcome: OptimizeOutcome,
    /// Material density in `kg/m^3` used for closed-loop mass calculation.
    pub density_kg_m3: f64,
}

pub(crate) fn build_optimize_goal(
    min_fos: Option<f64>,
    max_disp_mm: Option<f64>,
    max_mass_g: Option<f64>,
    target_param: Option<&str>,
    max_iters: Option<usize>,
) -> OptimizeGoal {
    let resolved_min_fos = if min_fos.is_none() && max_disp_mm.is_none() && max_mass_g.is_none() {
        Some(DEFAULT_OPTIMIZE_MIN_FOS)
    } else {
        min_fos
    };
    let target_params: Vec<String> = target_param
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .into_iter()
        .collect();
    OptimizeGoal {
        min_fos: resolved_min_fos,
        max_disp_mm,
        max_mass_g,
        target_params,
        max_iterations: max_iters
            .unwrap_or(DEFAULT_OPTIMIZE_MAX_ITERATIONS)
            .clamp(MIN_OPTIMIZE_ITERATIONS, MAX_OPTIMIZE_ITERATIONS),
    }
}

pub(crate) fn optimize_run_summary_to_json(
    run: &OptimizeRunSummary,
    has_pending_patch: bool,
) -> Value {
    let status = if run.outcome.already_satisfied {
        "already_satisfied"
    } else if run.outcome.converged {
        "converged"
    } else {
        "max_iterations_reached"
    };
    json!({
        "status": status,
        "converged": run.outcome.converged,
        "already_satisfied": run.outcome.already_satisfied,
        "iterations": run.outcome.iterations,
        "target_param": run.outcome.target_param,
        "param_before": run.outcome.param_before,
        "param_after": run.outcome.param_after,
        "param_unit": run.outcome.param_unit,
        "before": run.outcome.before,
        "after": run.outcome.after,
        "patch": run.outcome.patch,
        "history": run.outcome.history,
        "patch_staged": run.patch_staged,
        "has_pending_patch": has_pending_patch,
        "goal_summary": run.goal_summary,
        "dry_run": true,
    })
}

/// Runs closed-loop CAD + FP64 FEA design optimization purely off the UI thread from an
/// immutable [`PreparedOptimizeJob`] snapshot with zero `&mut StudioState` locks.
///
/// # Errors
///
/// Returns an error string if optimization is cancelled, no design variable can be resolved, or
/// CAD/FEA evaluation fails.
pub fn execute_design_optimize_job(job: PreparedOptimizeJob) -> Result<ClosedLoopOutcome, String> {
    if job.cancel.load(Ordering::Relaxed) {
        return Err("optimization cancelled".to_owned());
    }

    let cancel_for_solver = Some(Arc::clone(&job.cancel));
    let cancel_for_loop = Some(Arc::clone(&job.cancel));
    let setup = job.sim_setup;
    let fixed_face_anchor = job.fixed_face_anchor;
    let load_face_anchor = job.load_face_anchor;
    let fixed_face_box = job.fixed_face_box;
    let load_face_box = job.load_face_box;

    let fea_cfg = FeaEvalConfig {
        material: job.material,
        target_edge_mm: job.target_edge_mm,
        element_order: job.element_order,
        yield_strength_mpa: job.yield_strength_mpa,
        solver_config: StaticSolverConfig {
            cancel: cancel_for_solver,
            ..StaticSolverConfig::default()
        },
        build_bcs_and_loads: Box::new(move |body, mesh| {
            build_bcs_and_loads_for_candidate(
                body,
                mesh,
                &setup,
                fixed_face_anchor.as_ref(),
                load_face_anchor.as_ref(),
                fixed_face_box,
                load_face_box,
            )
        }),
    };

    let outcome = run_closed_loop_optimize(
        &job.doc,
        &job.sketches,
        &job.goal,
        ClosedLoopConfig {
            eval_config: job.eval_config,
            config_id: job.config_id,
            fea_config: fea_cfg,
            cancel: cancel_for_loop,
        },
    )?;

    Ok(ClosedLoopOutcome {
        outcome,
        density_kg_m3: job.eval_config.density_kg_m3,
    })
}

fn format_optimize_message(outcome: &OptimizeOutcome, goal_summary: &str) -> String {
    let mut msg = String::new();
    if outcome.already_satisfied {
        let _ = write!(
            msg,
            "Current design already satisfies {goal_summary} (Min FOS {:.2}, Peak VM {:.1} MPa, Max Disp {:.3} mm, Mass {:.1} g). No geometry edit needed.",
            outcome.before.min_fos,
            outcome.before.peak_vm_mpa,
            outcome.before.max_disp_mm,
            outcome.before.mass_g,
        );
        return msg;
    }

    let param_note = match (
        outcome.target_param.as_deref(),
        outcome.param_before,
        outcome.param_after,
    ) {
        (Some(name), Some(b), Some(a)) => {
            let unit = outcome.param_unit.trim();
            if unit.is_empty() {
                format!("{name}: {b:.2} -> {a:.2}")
            } else {
                format!("{name}: {b:.2} -> {a:.2} {unit}")
            }
        }
        _ => "design sizing".to_owned(),
    };

    if outcome.converged && outcome.patch.is_some() {
        let _ = write!(
            msg,
            "Converged in {} FP64 FEA eval(s) ({param_note}): {}. Dry-run ghost diff staged for approval.",
            outcome.iterations,
            outcome.format_summary(),
        );
    } else if outcome.patch.is_some() {
        let _ = write!(
            msg,
            "Best candidate after {} FP64 FEA eval(s) ({param_note}, target {goal_summary} not fully reached): {}. Staged for review.",
            outcome.iterations,
            outcome.format_summary(),
        );
    } else {
        let _ = write!(
            msg,
            "Optimization did not converge for {goal_summary} within {} eval(s) (baseline Min FOS {:.2}, Peak VM {:.1} MPa, Max Disp {:.3} mm, Mass {:.1} g).",
            outcome.iterations,
            outcome.before.min_fos,
            outcome.before.peak_vm_mpa,
            outcome.before.max_disp_mm,
            outcome.before.mass_g,
        );
    }
    msg
}

impl StudioState {
    /// Captures an immutable `Send + 'static` [`PreparedOptimizeJob`] snapshot for synchronous or
    /// off-thread closed-loop CAD + FEA design optimization.
    ///
    /// # Errors
    ///
    /// Returns an error string if `goal` or any temporary simulation override is invalid.
    pub fn prepare_design_optimize_job(
        &self,
        goal: OptimizeGoal,
        overrides: OptimizeSimOverrides,
    ) -> Result<PreparedOptimizeJob, String> {
        goal.validate()?;

        let doc = if !self.params.is_empty()
            && self.history.undo_stack.undo_len() == 0
            && !self.history.dirty
            && self
                .history
                .extract_param_rows()
                .iter()
                .all(|dp| self.params.iter().all(|sp| sp.name != dp.name))
        {
            crate::document::CommandHistory::from_params(&self.params).doc
        } else {
            self.history.doc.clone()
        };
        let config_id = self.active_config_id;
        let sketches = self.active_sketches_map();
        let eval = if let Some(existing) = self.last_eval.as_ref() {
            Some(Arc::clone(existing))
        } else if !doc.features().is_empty() {
            evaluate_document(&doc, config_id, &sketches, &EvaluatorConfig::default())
                .ok()
                .map(Arc::new)
        } else {
            None
        };

        let mut setup = self.sim_setup.clone();
        setup.reconcile_legacy_sync();

        let scene_bbox = self
            .scene
            .bounding_box()
            .or_else(|| {
                eval.as_ref()
                    .and_then(|ev| ev.combined_mass.as_ref().map(|m| m.bounding_box))
            })
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let (bmin, bmax) = scene_bbox;
        let dx = (bmax[0] - bmin[0]).abs().max(1.0);
        let dy = (bmax[1] - bmin[1]).abs().max(1.0);
        let dz = (bmax[2] - bmin[2]).abs().max(1.0);
        let max_ext = dx.max(dy).max(dz);
        let min_span = dx.min(dy).min(dz);
        let target_edge_mm = match overrides.target_edge_mm {
            Some(v) => {
                if !v.is_finite() || v <= 0.0 {
                    return Err(format!(
                        "target_edge_mm must be finite and positive, got {v}"
                    ));
                }
                v
            }
            None => {
                if max_ext.is_finite() && min_span.is_finite() {
                    (min_span * 0.45)
                        .max(1.5)
                        .min(max_ext * 0.12)
                        .clamp(1.5, 16.0)
                } else {
                    10.0
                }
            }
        };

        let mut legacy_overridden = false;
        if let Some(ref fs) = overrides.fixed_set {
            let trimmed = fs.trim();
            if !trimmed.is_empty() {
                setup.fixed_set = trimmed.to_owned();
                legacy_overridden = true;
            }
        }
        if let Some(ref ls) = overrides.load_set {
            let trimmed = ls.trim();
            if !trimmed.is_empty() {
                setup.load_set = trimmed.to_owned();
                legacy_overridden = true;
            }
        }
        if let Some(f) = overrides.load_newtons {
            if !f.is_finite() {
                return Err(format!("load_newtons must be finite, got {f}"));
            }
            let fz = if f < 0.0 { f } else { -f };
            setup.load_kind = SimLoadKind::DistributedForce;
            setup.load_force_n = [0.0, 0.0, fz];
            setup.load_direction = SimLoadDirection::GlobalNegZ;
            legacy_overridden = true;
        }
        if legacy_overridden {
            setup.sync_legacy_to_items();
        }

        let (default_fixed, default_load) = if dx >= dy && dx >= dz {
            ("X-min", "X-max")
        } else if dy >= dx && dy >= dz {
            ("Y-min", "Y-max")
        } else {
            ("Z-min", "Z-max")
        };
        if setup.fixed_set.trim().is_empty() {
            setup.fixed_set = default_fixed.to_owned();
        }
        if setup.load_set.trim().is_empty() {
            setup.load_set = default_load.to_owned();
        }
        let [fx, fy, fz] = setup.load_force_n;
        let force_sq = fx * fx + fy * fy + fz * fz;
        if setup.load_kind != SimLoadKind::Pressure && (!force_sq.is_finite() || force_sq <= 1e-12)
        {
            setup.load_force_n = [0.0, 0.0, -1000.0];
            setup.load_direction = SimLoadDirection::GlobalNegZ;
        }

        let target_bid = self.active_body_id();
        if let Some(ref raw_mat) = overrides.material {
            let trimmed = raw_mat.trim();
            if !trimmed.is_empty() {
                let canonical = calibr_axp::resolve_solid_material_alias(trimmed);
                let applied =
                    setup.apply_matlr_preset_for_body(Some(target_bid), Some(target_bid), trimmed)
                        || setup.apply_matlr_preset_for_body(
                            Some(target_bid),
                            Some(target_bid),
                            &canonical,
                        );
                if !applied {
                    return Err(format!("unknown material preset `{trimmed}`"));
                }
            }
        }
        let body_mat = setup.effective_material_for_body(target_bid);
        let material = body_mat.to_isotropic_material();
        let yield_strength_mpa = body_mat.yield_strength_mpa.max(1.0);
        let element_order = setup.element_order;

        let eval_config = EvaluatorConfig {
            density_kg_m3: material.density_kg_m3.max(1.0),
            ..EvaluatorConfig::default()
        };

        let fixed_face_anchor = extract_face_anchor_for_set(eval.as_deref(), &setup.fixed_set);
        let load_face_anchor = extract_face_anchor_for_set(eval.as_deref(), &setup.load_set);
        let fixed_face_box = if fixed_face_anchor.is_none() {
            extract_face_boundary_box(&self.scene, &setup.fixed_set)
        } else {
            None
        };
        let load_face_box = if load_face_anchor.is_none() {
            extract_face_boundary_box(&self.scene, &setup.load_set)
        } else {
            None
        };

        let stamp = ComputeRevisionStamp {
            geometry_revision: self.geometry_revision,
            doc_hash: doc.content_hash(),
            job_id: self.next_compute_job_id,
        };

        Ok(PreparedOptimizeJob {
            goal,
            doc,
            config_id,
            sketches,
            sim_setup: setup,
            eval,
            eval_config,
            material,
            yield_strength_mpa,
            element_order,
            target_edge_mm,
            fixed_face_anchor,
            load_face_anchor,
            fixed_face_box,
            load_face_box,
            stamp,
            cancel: Arc::new(AtomicBool::new(false)),
        })
    }

    pub(crate) fn prepare_design_optimize_job_stamped(
        &mut self,
        goal: OptimizeGoal,
        overrides: OptimizeSimOverrides,
    ) -> Result<PreparedOptimizeJob, String> {
        goal.validate()?;
        self.ensure_history_seeded();
        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene().map_err(|e| e.to_string())?;
        }
        let mut job = self.prepare_design_optimize_job(goal, overrides)?;
        job.stamp = self.next_compute_stamp();
        Ok(job)
    }

    /// Commits a completed [`ClosedLoopOutcome`] onto `self`, staging the non-destructive
    /// `dry_run` ghost-diff preview, attaching before/after FEA metrics, and optionally posting a
    /// concise Assistant transcript message.
    ///
    /// # Errors
    ///
    /// Returns an error string if staging the `dry_run` ghost-diff preview fails.
    pub fn apply_design_optimize_outcome(
        &mut self,
        goal: OptimizeGoal,
        closed_loop: ClosedLoopOutcome,
        post_chat_message: bool,
    ) -> Result<OptimizeRunSummary, String> {
        let outcome = closed_loop.outcome;
        let goal_summary = goal.summary();
        let message = format_optimize_message(&outcome, &goal_summary);
        let comparison = CopilotFeaComparison {
            before: outcome.before,
            after: outcome.after,
            iterations: outcome.iterations,
            converged: outcome.converged,
            goal_summary: goal_summary.clone(),
        };
        let sf_delta = format!(
            "Min FOS {:.2} -> {:.2}",
            outcome.before.min_fos, outcome.after.min_fos
        );

        let mut patch_staged = false;
        if let Some(patch) = outcome.patch.clone() {
            let param_label = outcome.target_param.as_deref().unwrap_or("design");
            let unit_suffix = if outcome.param_unit.trim().is_empty() {
                String::new()
            } else {
                format!(" {}", outcome.param_unit.trim())
            };
            let title = match (outcome.param_before, outcome.param_after) {
                (Some(b), Some(a)) => {
                    format!("Optimize {param_label}: {b:.2} -> {a:.2}{unit_suffix}")
                }
                _ => format!("Optimize {param_label}"),
            };
            let card_summary = if outcome.converged {
                format!("{goal_summary} met in {} FEA eval(s)", outcome.iterations)
            } else {
                format!(
                    "Best candidate across {} FEA eval(s); target ({goal_summary}) not reached",
                    outcome.iterations
                )
            };
            self.copilot_stage_dry_run_patch_with_density(
                title,
                card_summary,
                patch,
                "",
                sf_delta,
                Some(closed_loop.density_kg_m3),
            )
            .map_err(|e| e.to_string())?;
            if let Some(ref mut pending) = self.copilot.pending_patch {
                pending.fea_comparison = Some(comparison);
            }
            patch_staged = true;
        }

        if post_chat_message {
            self.copilot.messages.push(CopilotMessage {
                is_user: false,
                text: message.clone(),
                tool_traces: Vec::new(),
                traces_expanded: false,
                turn_elapsed_ms: None,
            });
        }

        Ok(OptimizeRunSummary {
            outcome,
            goal_summary,
            message,
            patch_staged,
        })
    }

    /// Prepares an assistant optimization turn on `StudioState`, returning `Ok(None)` when a
    /// turn is already running or `Ok(Some(job))` when ready for background execution.
    ///
    /// # Errors
    ///
    /// Returns an error string if validation or snapshot preparation fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn begin_assistant_optimize_turn(
        &mut self,
        goal: OptimizeGoal,
        prompt: Option<&str>,
        started_at: std::time::Instant,
    ) -> Result<Option<PreparedOptimizeJob>, String> {
        if self.copilot.is_running {
            return Ok(None);
        }
        if let Some(user_prompt) = prompt {
            self.record_copilot_user_prompt(user_prompt);
        }
        match self.prepare_design_optimize_job_stamped(goal, OptimizeSimOverrides::default()) {
            Ok(job) => {
                self.copilot.active_tab = super::CopilotTab::Chat;
                self.copilot.is_running = true;
                self.copilot.turn_started_at = Some(started_at);
                self.copilot.live_status_label = Some("Optimizing design...".to_owned());
                self.copilot.active_tool_traces.clear();
                self.publish_activity(
                    calibr_axp::ActorKind::Assistant,
                    calibr_axp::ActivityPhase::ToolRunning {
                        tool: "calibr.sim.optimize".to_owned(),
                        label: "Optimizing design".to_owned(),
                    },
                    None,
                );
                self.sync_automation();
                Ok(Some(job))
            }
            Err(err) => {
                self.toast = Some((true, err.clone()));
                if prompt.is_some() {
                    let elapsed_ms =
                        u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
                    self.copilot.messages.push(CopilotMessage {
                        is_user: false,
                        text: format!("Optimization failed: {err}"),
                        tool_traces: Vec::new(),
                        traces_expanded: false,
                        turn_elapsed_ms: Some(elapsed_ms),
                    });
                }
                Err(err)
            }
        }
    }

    /// Commits or cleans up a completed background assistant optimization turn on `StudioState`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn finish_assistant_optimize_turn(
        &mut self,
        stamp: ComputeRevisionStamp,
        goal: OptimizeGoal,
        cancelled: bool,
        outcome: Result<Result<ClosedLoopOutcome, String>, ()>,
        elapsed_ms: u64,
    ) {
        self.copilot.is_running = false;
        self.copilot.live_status_label = None;
        self.copilot.turn_started_at = None;
        let err_msg = match outcome {
            Ok(Ok(_closed_loop)) if !self.is_compute_stamp_current(stamp) => {
                let msg = "Discarded stale optimization result (document changed).".to_owned();
                self.toast = Some((false, msg.clone()));
                Some(msg)
            }
            Ok(Ok(closed_loop)) => self
                .apply_design_optimize_outcome(goal, closed_loop, true)
                .err()
                .map(|err| {
                    self.toast = Some((true, err.clone()));
                    format!("Optimization failed: {err}")
                }),
            Ok(Err(_)) if cancelled => Some("Optimization cancelled.".to_owned()),
            Ok(Err(err)) => {
                self.toast = Some((true, err.clone()));
                Some(format!("Optimization failed: {err}"))
            }
            Err(()) => {
                let msg = "Optimization worker terminated unexpectedly".to_owned();
                self.toast = Some((true, msg.clone()));
                Some(msg)
            }
        };
        if let Some(text) = err_msg {
            self.copilot.messages.push(CopilotMessage {
                is_user: false,
                text,
                tool_traces: Vec::new(),
                traces_expanded: false,
                turn_elapsed_ms: Some(elapsed_ms),
            });
        }
        self.publish_activity(
            calibr_axp::ActorKind::Assistant,
            calibr_axp::ActivityPhase::Idle,
            None,
        );
        self.sync_automation();
        self.sync_live_axp_engine();
    }

    /// Runs deterministic closed-loop CAD + FP64 FEA optimization for `goal` and stages any
    /// winning `CstPatch` as a non-destructive 3D ghost-diff preview on `copilot.pending_patch`.
    ///
    /// Neither `self.history.doc` nor `self.scene.bodies` is mutated until the user approves the
    /// staged preview patch.
    ///
    /// # Errors
    ///
    /// Returns an error string when `goal` is invalid, no solid geometry/design variable can be
    /// resolved, or CAD/FEA evaluation fails.
    pub fn copilot_run_design_optimize(
        &mut self,
        goal: OptimizeGoal,
    ) -> Result<OptimizeRunSummary, String> {
        self.copilot_run_design_optimize_with_overrides(goal, &OptimizeSimOverrides::default())
    }

    /// Runs closed-loop CAD + FP64 FEA optimization with temporary material, BC, load,
    /// and mesh size overrides without mutating [`Self::sim_setup`] or `history.doc`.
    ///
    /// # Errors
    ///
    /// Returns an error string when `goal` or overrides are invalid, no solid geometry/design
    /// variable can be resolved, or CAD/FEA evaluation fails.
    pub fn copilot_run_design_optimize_with_overrides(
        &mut self,
        goal: OptimizeGoal,
        overrides: &OptimizeSimOverrides,
    ) -> Result<OptimizeRunSummary, String> {
        let job = self.prepare_design_optimize_job_stamped(goal.clone(), overrides.clone())?;
        let closed_loop = execute_design_optimize_job(job)?;
        self.apply_design_optimize_outcome(goal, closed_loop, true)
    }
}
