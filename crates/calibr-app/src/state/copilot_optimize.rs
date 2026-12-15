//! Closed-loop FP64 CAD-FEA design optimization driver on [`StudioState`].

use std::fmt::Write as _;

use calibr::ai::{OptimizeGoal, OptimizeOutcome};
use calibr::features::EvaluatorConfig;
use calibr::sim::StaticSolverConfig;
use calibr_study::{ClosedLoopConfig, FeaEvalConfig, run_closed_loop_optimize};
use serde::{Deserialize, Serialize};

use super::{
    CopilotFeaComparison, CopilotMessage, SimLoadDirection, SimLoadKind, StudioState,
    build_bcs_and_loads_for_candidate, extract_face_anchor_for_set, extract_face_boundary_box,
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
        goal.validate()?;
        self.ensure_history_seeded();
        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene().map_err(|e| e.to_string())?;
        }

        let doc = self.history.doc.clone();
        let config_id = self.active_config_id;
        let sketches = self.active_sketches_map();

        let mut setup = self.sim_setup.clone();
        setup.reconcile_legacy_sync();

        let scene_bbox = self
            .scene
            .bounding_box()
            .or_else(|| {
                self.last_eval
                    .as_ref()
                    .and_then(|ev| ev.combined_mass.as_ref().map(|m| m.bounding_box))
            })
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let (bmin, bmax) = scene_bbox;
        let dx = (bmax[0] - bmin[0]).abs().max(1.0);
        let dy = (bmax[1] - bmin[1]).abs().max(1.0);
        let dz = (bmax[2] - bmin[2]).abs().max(1.0);
        let max_ext = dx.max(dy).max(dz);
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
                if max_ext.is_finite() {
                    (max_ext / 4.0).clamp(4.0, 20.0)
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

        let fixed_face_anchor =
            extract_face_anchor_for_set(self.last_eval.as_deref(), &setup.fixed_set);
        let load_face_anchor =
            extract_face_anchor_for_set(self.last_eval.as_deref(), &setup.load_set);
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

        let fea_cfg = FeaEvalConfig {
            material,
            target_edge_mm,
            element_order,
            yield_strength_mpa,
            solver_config: StaticSolverConfig::default(),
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
            &doc,
            &sketches,
            &goal,
            ClosedLoopConfig {
                eval_config,
                config_id,
                fea_config: fea_cfg,
                cancel: None,
            },
        )?;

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
            self.copilot_stage_dry_run_patch(title, card_summary, patch, "", sf_delta)
                .map_err(|e| e.to_string())?;
            if let Some(ref mut pending) = self.copilot.pending_patch {
                pending.fea_comparison = Some(comparison);
            }
            patch_staged = true;
        }

        self.copilot.messages.push(CopilotMessage {
            is_user: false,
            text: message.clone(),
            tool_traces: Vec::new(),
            traces_expanded: false,
            turn_elapsed_ms: None,
        });

        Ok(OptimizeRunSummary {
            outcome,
            goal_summary,
            message,
            patch_staged,
        })
    }
}
