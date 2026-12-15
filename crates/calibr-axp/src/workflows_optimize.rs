//! Closed-loop FP64 CAD-FEA design optimization handler backing `calibr.sim.optimize`.

use std::collections::{BTreeMap, BTreeSet};

use axp_core::{CancellationToken, Error as AxpError, InProcessOutput, JobEmitter};
use calibr::ai::{
    DEFAULT_OPTIMIZE_MAX_ITERATIONS, DEFAULT_OPTIMIZE_MIN_FOS, MAX_OPTIMIZE_ITERATIONS,
    MIN_OPTIMIZE_ITERATIONS, ModelDiff, OptimizeGoal, OptimizeOutcome, diff_evaluations,
};
use calibr::features::{EvaluatorConfig, PartEvaluation, evaluate_document};
use calibr::model::{CstDocument, CstPatch};
use calibr::sim::{DirichletBc, ElementOrder, IsotropicMaterial, NodalLoad, StaticSolverConfig};
use calibr::sketch::Sketch2d;
use calibr::study::{ClosedLoopConfig, FeaEvalConfig, run_closed_loop_optimize};
use matlr::{ElasticLaw, MaterialRegistry, PlasticLaw};
use serde_json::{Value, json};

use crate::controller::StudioAction;
use crate::engine::{CadSessionEngine, extract_inline_sketches};
use crate::error::CalibrAxpError;
use crate::provider::output_from_live_data;
use crate::workflows::{active_model_bounds_mm, resolve_solid_material_alias};

const DEFAULT_HEADLESS_LOAD_NEWTONS: f64 = 1000.0;
const DEFAULT_STEEL_YIELD_MPA: f64 = 530.0;

struct OptimizeRequest {
    goal: OptimizeGoal,
    target_param: Option<String>,
    max_iters: Option<usize>,
    material: Option<String>,
    load_newtons: Option<f64>,
    fixed_set: Option<String>,
    load_set: Option<String>,
    target_edge_mm: Option<f64>,
}

fn opt_str(params: &Value, key: &str) -> Option<String> {
    params
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn opt_f64(params: &Value, key: &str) -> Option<f64> {
    params
        .get(key)
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
}

fn opt_usize(params: &Value, key: &str) -> Result<Option<usize>, AxpError> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(val) => {
            let Some(n) = val.as_u64() else {
                return Err(AxpError::InvalidParams {
                    reason: format!("parameter `{key}` must be a positive integer"),
                });
            };
            let parsed = usize::try_from(n).map_err(|_| AxpError::InvalidParams {
                reason: format!("parameter `{key}` exceeds usize bounds"),
            })?;
            Ok(Some(parsed))
        }
    }
}

fn parse_optimize_request(params: &Value) -> Result<OptimizeRequest, AxpError> {
    let mut min_fos = opt_f64(params, "min_fos");
    let max_disp_mm = opt_f64(params, "max_disp_mm");
    let max_mass_g = opt_f64(params, "max_mass_g");
    if min_fos.is_none() && max_disp_mm.is_none() && max_mass_g.is_none() {
        min_fos = Some(DEFAULT_OPTIMIZE_MIN_FOS);
    }

    let target_param = opt_str(params, "target_param");
    let max_iters = opt_usize(params, "max_iters")?;
    let max_iterations = max_iters
        .unwrap_or(DEFAULT_OPTIMIZE_MAX_ITERATIONS)
        .clamp(MIN_OPTIMIZE_ITERATIONS, MAX_OPTIMIZE_ITERATIONS);

    let goal = OptimizeGoal {
        min_fos,
        max_disp_mm,
        max_mass_g,
        target_params: target_param.clone().into_iter().collect(),
        max_iterations,
    };
    goal.validate()
        .map_err(|reason| AxpError::InvalidParams { reason })?;

    Ok(OptimizeRequest {
        goal,
        target_param,
        max_iters,
        material: opt_str(params, "material"),
        load_newtons: opt_f64(params, "load_newtons"),
        fixed_set: opt_str(params, "fixed_set"),
        load_set: opt_str(params, "load_set"),
        target_edge_mm: opt_f64(params, "target_edge_mm"),
    })
}

fn resolve_headless_material(
    explicit_slug: Option<&str>,
    sim_study: Option<&Value>,
    body_materials: &BTreeMap<u64, String>,
) -> Result<(IsotropicMaterial, f64), CalibrAxpError> {
    let registry = MaterialRegistry::with_builtin_presets();
    if let Some(slug) = explicit_slug {
        let canonical = resolve_solid_material_alias(slug);
        let mat = registry
            .solid_by_str(slug)
            .or_else(|| registry.solid_by_str(&canonical))
            .ok_or_else(|| {
                CalibrAxpError::InvalidInput(format!("unknown material preset `{slug}`"))
            })?;
        return Ok(extract_matlr_elastic_yield(mat));
    }

    if let Some(study) = sim_study {
        let e = study.get("youngs_modulus_mpa").and_then(Value::as_f64);
        let nu = study.get("poissons_ratio").and_then(Value::as_f64);
        let y = study.get("yield_mpa").and_then(Value::as_f64);
        if let (Some(e_mpa), Some(nu_val), Some(yield_mpa)) = (e, nu, y)
            && e_mpa.is_finite()
            && e_mpa > 0.0
            && nu_val.is_finite()
            && yield_mpa.is_finite()
            && yield_mpa > 0.0
        {
            let rho = study
                .get("material_id")
                .and_then(Value::as_str)
                .and_then(|id| registry.solid_by_str(id))
                .map_or(2_700.0, |m| m.density_kg_m3);
            return Ok((
                IsotropicMaterial {
                    youngs_modulus_mpa: e_mpa,
                    poisson_ratio: nu_val.clamp(0.01, 0.49),
                    density_kg_m3: rho,
                    thermal_conductivity_w_mk: 50.0,
                },
                yield_mpa,
            ));
        }
    }

    if let Some(mat_id) = body_materials.values().next()
        && let Some(mat) = registry
            .solid_by_str(mat_id)
            .or_else(|| registry.solid_by_str(&resolve_solid_material_alias(mat_id)))
    {
        return Ok(extract_matlr_elastic_yield(mat));
    }

    Ok((IsotropicMaterial::steel(), DEFAULT_STEEL_YIELD_MPA))
}

fn extract_matlr_elastic_yield(mat: &matlr::SolidMaterial) -> (IsotropicMaterial, f64) {
    let (e_mpa, nu) = match mat.elastic {
        ElasticLaw::Isotropic { e_pa, nu } => (e_pa / 1e6, nu),
        ElasticLaw::Orthotropic { ex_pa, nu_xy, .. } => (ex_pa / 1e6, nu_xy),
    };
    let yield_mpa = mat
        .plastic
        .as_ref()
        .map_or(DEFAULT_STEEL_YIELD_MPA, |p| match *p {
            PlasticLaw::J2VoceChaboche {
                yield_stress_pa, ..
            }
            | PlasticLaw::Hill48 {
                yield_stress_pa, ..
            } => yield_stress_pa / 1e6,
            PlasticLaw::DruckerPrager { cohesion_pa, .. } => cohesion_pa / 1e6,
        });
    let clamped_nu = if nu.is_finite() {
        nu.clamp(0.01, 0.49)
    } else {
        0.30
    };
    (
        IsotropicMaterial {
            youngs_modulus_mpa: e_mpa.max(1.0),
            poisson_ratio: clamped_nu,
            density_kg_m3: mat.density_kg_m3.max(1.0),
            thermal_conductivity_w_mk: mat.thermal.conductivity_w_mk.max(0.01),
        },
        yield_mpa.max(1.0),
    )
}

fn resolve_headless_bcs_and_mesh(
    req: &OptimizeRequest,
    sim_study: Option<&Value>,
    eval: Option<&PartEvaluation>,
) -> (String, String, [f64; 3], f64) {
    let (bmin, bmax) = active_model_bounds_mm(eval);

    let dx = (bmax[0] - bmin[0]).abs().max(1.0);
    let dy = (bmax[1] - bmin[1]).abs().max(1.0);
    let dz = (bmax[2] - bmin[2]).abs().max(1.0);
    let min_span = dx.min(dy).min(dz);
    let max_span = dx.max(dy).max(dz);

    let (default_fixed, default_load) = if dx >= dy && dx >= dz {
        ("x_min", "x_max")
    } else if dy >= dx && dy >= dz {
        ("y_min", "y_max")
    } else {
        ("z_min", "z_max")
    };

    let fixed_set = req
        .fixed_set
        .clone()
        .or_else(|| {
            sim_study
                .and_then(|s| s.get("fixed_set"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| default_fixed.to_owned());

    let load_set = req
        .load_set
        .clone()
        .or_else(|| {
            sim_study
                .and_then(|s| s.get("load_set"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| default_load.to_owned());

    let force_n = if let Some(f) = req.load_newtons {
        let fz = if f < 0.0 { f } else { -f };
        [0.0, 0.0, fz]
    } else if let Some(arr) = sim_study
        .and_then(|s| s.get("loads"))
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|l| l.get("force_n"))
        .and_then(Value::as_array)
        && arr.len() == 3
        && let (Some(fx), Some(fy), Some(fz)) = (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64())
        && fx.is_finite()
        && fy.is_finite()
        && fz.is_finite()
        && (fx * fx + fy * fy + fz * fz) > 1e-9
    {
        [fx, fy, fz]
    } else {
        [0.0, 0.0, -DEFAULT_HEADLESS_LOAD_NEWTONS]
    };

    let target_edge_mm = req
        .target_edge_mm
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| {
            let edge = (min_span * 0.6).max(max_span / 18.0);
            if edge.is_finite() {
                edge.clamp(4.0, 12.0)
            } else {
                8.0
            }
        });

    (fixed_set, load_set, force_n, target_edge_mm)
}

fn select_extremal_nodes(nodes: &[[f64; 3]], label: &str, default_max: bool) -> BTreeSet<usize> {
    if nodes.is_empty() {
        return BTreeSet::new();
    }
    let lower = label.trim().to_ascii_lowercase();
    let (axis, want_max) = if lower.contains("y-max") || lower.contains("y_max") {
        (1_usize, true)
    } else if lower.contains("y-min") || lower.contains("y_min") {
        (1_usize, false)
    } else if lower.contains("z-max") || lower.contains("z_max") {
        (2_usize, true)
    } else if lower.contains("z-min") || lower.contains("z_min") {
        (2_usize, false)
    } else if lower.contains("x-max") || lower.contains("x_max") {
        (0_usize, true)
    } else if lower.contains("x-min") || lower.contains("x_min") {
        (0_usize, false)
    } else {
        (0_usize, default_max)
    };

    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for p in nodes {
        lo = lo.min(p[axis]);
        hi = hi.max(p[axis]);
    }
    let span = (hi - lo).abs().max(1e-3);
    let tol = (span * 1e-3).max(1e-3);
    let mut out = BTreeSet::new();
    for (idx, p) in nodes.iter().enumerate() {
        let hit = if want_max {
            (p[axis] - hi).abs() <= tol
        } else {
            (p[axis] - lo).abs() <= tol
        };
        if hit {
            out.insert(idx);
        }
    }
    out
}

fn compute_diff_for_outcome(
    doc: &CstDocument,
    base_eval: Option<&PartEvaluation>,
    sketches: &BTreeMap<String, Sketch2d>,
    active_config: Option<calibr::model::ConfigId>,
    eval_cfg: &EvaluatorConfig,
    patch: Option<&CstPatch>,
) -> Result<ModelDiff, CalibrAxpError> {
    let mut base_sketches = sketches.clone();
    for (k, v) in extract_inline_sketches(doc, active_config) {
        base_sketches.entry(k).or_insert(v);
    }
    let baseline_holder;
    let base_ref = match base_eval {
        Some(ev) => ev,
        None => {
            baseline_holder = evaluate_document(doc, active_config, &base_sketches, eval_cfg)?;
            &baseline_holder
        }
    };

    if let Some(p) = patch {
        let mut staged = doc.clone();
        let _inv = staged.apply_patch(p)?;
        for (k, v) in extract_inline_sketches(&staged, active_config) {
            base_sketches.insert(k, v);
        }
        let new_eval = evaluate_document(&staged, active_config, &base_sketches, eval_cfg)?;
        Ok(diff_evaluations(doc, Some(base_ref), &staged, &new_eval)?)
    } else {
        Ok(diff_evaluations(doc, Some(base_ref), doc, base_ref)?)
    }
}

fn format_status(outcome: &OptimizeOutcome) -> &'static str {
    if outcome.already_satisfied {
        "already_satisfied"
    } else if outcome.converged {
        "converged"
    } else {
        "max_iterations_reached"
    }
}

/// Executes `calibr.sim.optimize` either by forwarding to the live Studio controller
/// (staging a non-destructive review card and ghost diff) or running deterministic headless
/// FP64 closed-loop optimization without mutating the session document.
pub(crate) async fn execute_sim_optimize_cap(
    eng: &CadSessionEngine,
    params: &Value,
    emitter: Option<JobEmitter>,
    cancel: CancellationToken,
) -> Result<InProcessOutput, AxpError> {
    let req = parse_optimize_request(params)?;

    if let Some(ctrl) = eng.live_controller() {
        if let Some(ref em) = emitter {
            em.emit_progress(
                15.0,
                "Running closed-loop design optimization in Studio",
                None,
            );
        }
        let res = ctrl
            .dispatch(StudioAction::AssistantOptimizeDesign {
                min_fos: req.goal.min_fos,
                max_disp_mm: req.goal.max_disp_mm,
                max_mass_g: req.goal.max_mass_g,
                target_param: req.target_param.clone(),
                max_iters: req.max_iters,
            })
            .await
            .map_err(|reason| AxpError::JobSpawn { reason })?;
        if let Some(ref em) = emitter {
            em.emit_progress(100.0, "Closed-loop optimization review staged", None);
        }
        return output_from_live_data(
            json!({
                "status": "staged_review",
                "action": "assistant_optimize_design",
                "live_synced": true,
                "dry_run": true,
                "summary": res.summary,
            }),
            &res,
        );
    }

    if cancel.is_cancelled() {
        return Err(AxpError::JobCancelled);
    }
    if let Some(ref em) = emitter {
        em.emit_progress(10.0, "Discovering design variables and FEA baseline", None);
    }

    let (doc, mut sketches, active_config, mut eval_cfg, base_eval, body_materials, sim_study) = {
        let guard = eng.read_inner();
        (
            guard.doc.clone(),
            guard.sketches.clone(),
            guard.active_config,
            guard.config,
            guard.evaluation.clone(),
            guard.body_materials.clone(),
            guard.sim_study.clone(),
        )
    };

    let (material, yield_strength_mpa) =
        resolve_headless_material(req.material.as_deref(), sim_study.as_ref(), &body_materials)
            .map_err(CalibrAxpError::into_axp_error)?;
    eval_cfg.density_kg_m3 = material.density_kg_m3;

    let (fixed_set, load_set, force_n, target_edge_mm) =
        resolve_headless_bcs_and_mesh(&req, sim_study.as_ref(), base_eval.as_deref());

    let em_clone = emitter.clone();
    let cancel_clone = cancel.clone();
    let goal = req.goal;

    let (outcome, diff) = tokio::task::spawn_blocking(
        move || -> Result<(OptimizeOutcome, ModelDiff), CalibrAxpError> {
            if cancel_clone.is_cancelled() {
                return Err(CalibrAxpError::Cancelled);
            }
            for (k, v) in extract_inline_sketches(&doc, active_config) {
                sketches.entry(k).or_insert(v);
            }
            if let Some(ref em) = em_clone {
                em.emit_progress(35.0, "Running closed-loop FP64 CAD-FEA iterations", None);
            }

            let fea_cfg = FeaEvalConfig {
                material,
                target_edge_mm,
                element_order: ElementOrder::Tet4,
                yield_strength_mpa,
                solver_config: StaticSolverConfig::default(),
                build_bcs_and_loads: Box::new(move |_body, mesh| {
                    let fixed_nodes = select_extremal_nodes(&mesh.nodes, &fixed_set, false);
                    let mut load_nodes: Vec<usize> =
                        select_extremal_nodes(&mesh.nodes, &load_set, true)
                            .into_iter()
                            .filter(|idx| !fixed_nodes.contains(idx))
                            .collect();
                    if load_nodes.is_empty() {
                        load_nodes = (0..mesh.nodes.len())
                            .filter(|idx| !fixed_nodes.contains(idx))
                            .collect();
                    }
                    let n_load = load_nodes.len().max(1) as f64;
                    let per_node = [
                        force_n[0] / n_load,
                        force_n[1] / n_load,
                        force_n[2] / n_load,
                    ];
                    let bcs = vec![DirichletBc {
                        nodes: fixed_nodes,
                        fix_xyz: [true, true, true],
                        prescribed_mm: [0.0, 0.0, 0.0],
                    }];
                    let loads = load_nodes
                        .into_iter()
                        .map(|node| NodalLoad {
                            node,
                            force_n: per_node,
                        })
                        .collect();
                    Ok((bcs, loads, Vec::new()))
                }),
            };

            let outcome = run_closed_loop_optimize(
                &doc,
                &sketches,
                &goal,
                ClosedLoopConfig {
                    eval_config: eval_cfg,
                    config_id: active_config,
                    fea_config: fea_cfg,
                },
            )
            .map_err(CalibrAxpError::InvalidInput)?;

            if cancel_clone.is_cancelled() {
                return Err(CalibrAxpError::Cancelled);
            }
            if let Some(ref em) = em_clone {
                em.emit_progress(85.0, "Computing B-Rep volumetric and semantic diff", None);
            }
            let diff = compute_diff_for_outcome(
                &doc,
                base_eval.as_deref(),
                &sketches,
                active_config,
                &eval_cfg,
                outcome.patch.as_ref(),
            )?;
            Ok((outcome, diff))
        },
    )
    .await
    .map_err(|err| AxpError::JobSpawn {
        reason: err.to_string(),
    })?
    .map_err(CalibrAxpError::into_axp_error)?;

    if let Some(ref em) = emitter {
        em.emit_progress(
            100.0,
            "Closed-loop FP64 FEA optimization complete",
            Some(json!({
                "converged": outcome.converged,
                "iterations": outcome.iterations,
                "min_fos_before": outcome.before.min_fos,
                "min_fos_after": outcome.after.min_fos,
            })),
        );
    }

    InProcessOutput::json(&json!({
        "status": format_status(&outcome),
        "converged": outcome.converged,
        "already_satisfied": outcome.already_satisfied,
        "iterations": outcome.iterations,
        "target_param": outcome.target_param,
        "param_before": outcome.param_before,
        "param_after": outcome.param_after,
        "param_unit": outcome.param_unit,
        "before": outcome.before,
        "after": outcome.after,
        "patch": outcome.patch,
        "diff": diff,
        "history": outcome.history,
        "dry_run": true,
    }))
}
