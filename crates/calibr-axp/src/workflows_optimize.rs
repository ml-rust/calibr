//! Closed-loop FP64 CAD-FEA design optimization handler backing `calibr.sim.optimize`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axp_core::{CancellationToken, Error as AxpError, InProcessOutput, JobEmitter};
use cadr::brep::{FaceId, FaceSignature, SurfaceKind};
use calibr::ai::{
    DEFAULT_OPTIMIZE_MAX_ITERATIONS, DEFAULT_OPTIMIZE_MIN_FOS, MAX_OPTIMIZE_ITERATIONS,
    MIN_OPTIMIZE_ITERATIONS, ModelDiff, OptimizeGoal, OptimizeOutcome, diff_evaluations,
};
use calibr::features::{BodyState, EvaluatorConfig, PartEvaluation, evaluate_document};
use calibr::model::{BodyId, CstDocument, CstPatch};
use calibr::sim::{
    DirichletBc, ElementOrder, IsotropicMaterial, NodalLoad, StaticSolverConfig, SurfaceTraction,
    TetMesh,
};
use calibr::sketch::Sketch2d;
use calibr::study::{
    ClosedLoopConfig, FeaEvalConfig, collect_face_nodes_and_tris_on_mesh, run_closed_loop_optimize,
};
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

fn parse_extremal_axis(label: &str) -> Option<(usize, bool)> {
    let lower = label.trim().to_ascii_lowercase();
    if lower.contains("y-max") || lower.contains("y_max") {
        Some((1, true))
    } else if lower.contains("y-min") || lower.contains("y_min") {
        Some((1, false))
    } else if lower.contains("z-max") || lower.contains("z_max") {
        Some((2, true))
    } else if lower.contains("z-min") || lower.contains("z_min") {
        Some((2, false))
    } else if lower.contains("x-max") || lower.contains("x_max") {
        Some((0, true))
    } else if lower.contains("x-min") || lower.contains("x_min") {
        Some((0, false))
    } else {
        None
    }
}

fn parse_face_set_name(set_name: &str) -> Option<(u32, BodyId)> {
    let trimmed = set_name.trim();
    let rest = trimmed
        .strip_prefix("Face ")
        .or_else(|| trimmed.strip_prefix("face "))?;
    let (face_part, body_part) = rest.split_once("(Body ")?;
    let face_idx = face_part.trim().parse::<u32>().ok()?;
    let body_num = body_part
        .trim()
        .strip_suffix(')')?
        .trim()
        .parse::<u64>()
        .ok()?;
    Some((face_idx, BodyId(body_num)))
}

fn resolve_headless_element_order(sim_study: Option<&Value>) -> ElementOrder {
    let Some(raw) = sim_study
        .and_then(|s| s.get("element_order"))
        .and_then(Value::as_str)
    else {
        return ElementOrder::Tet4;
    };
    let norm: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    match norm.as_str() {
        "tet10curved" | "curvedtet10" => ElementOrder::Tet10Curved,
        "tet10straight" | "tet10" | "quadratic" => ElementOrder::Tet10Straight,
        _ => ElementOrder::Tet4,
    }
}

fn resolve_boundary_face_ids(body: &BodyState, mesh: &TetMesh, label: &str) -> Vec<FaceId> {
    let face_ids = body.solid.face_ids();
    if let Some((face_idx, parsed_bid)) = parse_face_set_name(label) {
        if body.id != parsed_bid {
            return Vec::new();
        }
        return face_ids
            .into_iter()
            .find(|fid| fid.index() == face_idx)
            .into_iter()
            .collect();
    }
    let Some((axis, want_max)) = parse_extremal_axis(label) else {
        return Vec::new();
    };

    struct MeshFaceStats {
        fid: FaceId,
        area2: f64,
        weighted_c_axis: f64,
        fmin: [f64; 3],
        fmax: [f64; 3],
    }

    let mut global_min = [f64::INFINITY; 3];
    let mut global_max = [f64::NEG_INFINITY; 3];
    let mut stats: Vec<MeshFaceStats> = Vec::with_capacity(face_ids.len());
    for fid in face_ids {
        let Some(tris) = mesh.boundary_face_tris.get(&fid) else {
            continue;
        };
        let mut area2 = 0.0_f64;
        let mut wc_axis = 0.0_f64;
        let mut fmin = [f64::INFINITY; 3];
        let mut fmax = [f64::NEG_INFINITY; 3];
        for tri in tris {
            let (Some(&p0), Some(&p1), Some(&p2)) = (
                mesh.nodes.get(tri[0]),
                mesh.nodes.get(tri[1]),
                mesh.nodes.get(tri[2]),
            ) else {
                continue;
            };
            for p in [p0, p1, p2] {
                for k in 0..3 {
                    global_min[k] = global_min[k].min(p[k]);
                    global_max[k] = global_max[k].max(p[k]);
                    fmin[k] = fmin[k].min(p[k]);
                    fmax[k] = fmax[k].max(p[k]);
                }
            }
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let cross = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let a2 = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2])
                .sqrt()
                .max(1e-12);
            area2 += a2;
            wc_axis += ((p0[axis] + p1[axis] + p2[axis]) / 3.0) * a2;
        }
        if area2 > 0.0 {
            stats.push(MeshFaceStats {
                fid,
                area2,
                weighted_c_axis: wc_axis,
                fmin,
                fmax,
            });
        }
    }
    if stats.is_empty() {
        return Vec::new();
    }

    let span = (global_max[axis] - global_min[axis]).max(1.0);
    let tol = (span * 1e-3).max(1e-2);
    let target_ext = if want_max {
        global_max[axis]
    } else {
        global_min[axis]
    };
    let mut flat: Vec<FaceId> = Vec::new();
    for s in &stats {
        let touches = if want_max {
            s.fmax[axis] >= target_ext - tol
        } else {
            s.fmin[axis] <= target_ext + tol
        };
        let sig_is_plane = match FaceSignature::from_model(&body.solid.model, s.fid) {
            Ok(sig) => matches!(sig.kind, SurfaceKind::Plane),
            Err(_) => true,
        };
        let is_planar = (s.fmax[axis] - s.fmin[axis]) <= tol && sig_is_plane;
        if touches && is_planar {
            flat.push(s.fid);
        }
    }
    if !flat.is_empty() {
        return flat;
    }

    let mut best: Option<&MeshFaceStats> = None;
    for s in &stats {
        let touches = if want_max {
            s.fmax[axis] >= target_ext - tol
        } else {
            s.fmin[axis] <= target_ext + tol
        };
        if !touches {
            continue;
        }
        let c_val = s.weighted_c_axis / s.area2;
        let replace = match best {
            None => true,
            Some(prev) => {
                let prev_val = prev.weighted_c_axis / prev.area2;
                if want_max {
                    c_val > prev_val
                } else {
                    c_val < prev_val
                }
            }
        };
        if replace {
            best = Some(s);
        }
    }
    best.map(|s| vec![s.fid]).unwrap_or_default()
}

fn mesh_triangles_area_mm2(nodes: &[[f64; 3]], tris: &[[usize; 3]]) -> f64 {
    let mut area2 = 0.0_f64;
    for tri in tris {
        let (Some(&p0), Some(&p1), Some(&p2)) =
            (nodes.get(tri[0]), nodes.get(tri[1]), nodes.get(tri[2]))
        else {
            continue;
        };
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cx = e1[1] * e2[2] - e1[2] * e2[1];
        let cy = e1[2] * e2[0] - e1[0] * e2[2];
        let cz = e1[0] * e2[1] - e1[1] * e2[0];
        area2 += (cx * cx + cy * cy + cz * cz).sqrt();
    }
    0.5 * area2
}

fn select_extremal_nodes(nodes: &[[f64; 3]], label: &str, default_max: bool) -> BTreeSet<usize> {
    if nodes.is_empty() {
        return BTreeSet::new();
    }
    let (axis, want_max) = parse_extremal_axis(label).unwrap_or((0_usize, default_max));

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

fn build_headless_bcs_and_loads(
    body: &BodyState,
    mesh: &TetMesh,
    fixed_set: &str,
    load_set: &str,
    force_n: [f64; 3],
) -> (Vec<DirichletBc>, Vec<NodalLoad>, Vec<SurfaceTraction>) {
    let fixed_fids = resolve_boundary_face_ids(body, mesh, fixed_set);
    let mut fixed_nodes = BTreeSet::new();
    for fid in fixed_fids {
        let (fnodes, _) = collect_face_nodes_and_tris_on_mesh(mesh, fid);
        fixed_nodes.extend(fnodes);
    }
    if fixed_nodes.is_empty() {
        fixed_nodes = select_extremal_nodes(&mesh.nodes, fixed_set, false);
    }

    let load_fids = resolve_boundary_face_ids(body, mesh, load_set);
    let mut load_face_nodes = BTreeSet::new();
    let mut load_tris: Vec<[usize; 3]> = Vec::new();
    for fid in load_fids {
        let (fnodes, ftris) = collect_face_nodes_and_tris_on_mesh(mesh, fid);
        load_face_nodes.extend(fnodes);
        load_tris.extend(ftris);
    }

    let bcs = vec![DirichletBc {
        nodes: fixed_nodes.clone(),
        fix_xyz: [true, true, true],
        prescribed_mm: [0.0, 0.0, 0.0],
    }];

    let area_mm2 = mesh_triangles_area_mm2(&mesh.nodes, &load_tris);
    let all_tris_restrained = !load_tris.is_empty()
        && load_tris
            .iter()
            .all(|tri| tri.iter().all(|ni| fixed_nodes.contains(ni)));
    if !load_tris.is_empty() && area_mm2 > 1e-9 && !all_tris_restrained {
        let inv_area = area_mm2.recip();
        let traction = SurfaceTraction {
            triangles: load_tris,
            traction_mpa: [
                force_n[0] * inv_area,
                force_n[1] * inv_area,
                force_n[2] * inv_area,
            ],
        };
        return (bcs, Vec::new(), vec![traction]);
    }

    let mut load_nodes: Vec<usize> = load_face_nodes
        .into_iter()
        .filter(|idx| !fixed_nodes.contains(idx))
        .collect();
    if load_nodes.is_empty() {
        load_nodes = select_extremal_nodes(&mesh.nodes, load_set, true)
            .into_iter()
            .filter(|idx| !fixed_nodes.contains(idx))
            .collect();
    }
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
    let loads = load_nodes
        .into_iter()
        .map(|node| NodalLoad {
            node,
            force_n: per_node,
        })
        .collect();
    (bcs, loads, Vec::new())
}

fn normalize_live_optimize_result(
    mut res: crate::controller::StudioActionResult,
) -> crate::controller::StudioActionResult {
    if let Some(obj) = res.data.as_object_mut() {
        obj.entry("action".to_owned())
            .or_insert_with(|| json!("assistant_optimize_design"));
        obj.entry("live_synced".to_owned())
            .or_insert_with(|| json!(true));
        obj.entry("dry_run".to_owned())
            .or_insert_with(|| json!(true));
        if !obj.contains_key("status") {
            let derived = if obj.get("already_satisfied").and_then(Value::as_bool) == Some(true) {
                "already_satisfied"
            } else if obj.get("converged").and_then(Value::as_bool) == Some(true) {
                "converged"
            } else if obj.get("converged").and_then(Value::as_bool) == Some(false) {
                "max_iterations_reached"
            } else {
                "staged_review"
            };
            obj.insert("status".to_owned(), json!(derived));
        }
        if !res.summary.is_empty() && !obj.contains_key("summary") {
            obj.insert("summary".to_owned(), json!(res.summary));
        }
    }
    res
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

    if cancel.is_cancelled() {
        return Err(AxpError::JobCancelled);
    }

    if let Some(ctrl) = eng.live_controller() {
        if let Some(ref em) = emitter {
            em.emit_progress(
                15.0,
                "Running closed-loop design optimization in Studio",
                None,
            );
        }
        let res = tokio::select! {
            () = cancel.cancelled() => return Err(AxpError::JobCancelled),
            dispatched = ctrl.dispatch(StudioAction::AssistantOptimizeDesign {
                min_fos: req.goal.min_fos,
                max_disp_mm: req.goal.max_disp_mm,
                max_mass_g: req.goal.max_mass_g,
                target_param: req.target_param.clone(),
                max_iters: req.max_iters,
                material: req.material.clone(),
                load_newtons: req.load_newtons,
                fixed_set: req.fixed_set.clone(),
                load_set: req.load_set.clone(),
                target_edge_mm: req.target_edge_mm,
            }) => dispatched.map_err(|reason| AxpError::JobSpawn { reason })?,
        };
        if cancel.is_cancelled() {
            return Err(AxpError::JobCancelled);
        }
        let normalized = normalize_live_optimize_result(res);
        if let Some(ref em) = emitter {
            em.emit_progress(100.0, "Closed-loop optimization review staged", None);
        }
        return output_from_live_data(
            json!({
                "status": "staged_review",
                "action": "assistant_optimize_design",
                "live_synced": true,
                "dry_run": true,
                "summary": normalized.summary,
            }),
            &normalized,
        );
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
    let element_order = resolve_headless_element_order(sim_study.as_ref());

    let (fixed_set, load_set, force_n, target_edge_mm) =
        resolve_headless_bcs_and_mesh(&req, sim_study.as_ref(), base_eval.as_deref());

    let em_clone = emitter.clone();
    let cancel_clone = cancel.clone();
    let cancel_flag = Arc::new(AtomicBool::new(cancel.is_cancelled()));
    let cancel_flag_watcher = Arc::clone(&cancel_flag);
    let cancel_watcher_token = cancel.clone();
    let cancel_watcher = tokio::spawn(async move {
        cancel_watcher_token.cancelled().await;
        cancel_flag_watcher.store(true, Ordering::Release);
    });
    let goal = req.goal;

    let blocking_res = tokio::task::spawn_blocking(
        move || -> Result<(OptimizeOutcome, ModelDiff), CalibrAxpError> {
            if cancel_clone.is_cancelled() || cancel_flag.load(Ordering::Acquire) {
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
                element_order,
                yield_strength_mpa,
                solver_config: StaticSolverConfig {
                    cancel: Some(Arc::clone(&cancel_flag)),
                    ..StaticSolverConfig::default()
                },
                build_bcs_and_loads: Box::new(move |body, mesh| {
                    Ok(build_headless_bcs_and_loads(
                        body, mesh, &fixed_set, &load_set, force_n,
                    ))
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
                    cancel: Some(Arc::clone(&cancel_flag)),
                },
            )
            .map_err(|reason| {
                if cancel_clone.is_cancelled() || cancel_flag.load(Ordering::Acquire) {
                    CalibrAxpError::Cancelled
                } else {
                    CalibrAxpError::InvalidInput(reason)
                }
            })?;

            if cancel_clone.is_cancelled() || cancel_flag.load(Ordering::Acquire) {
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
    .await;
    cancel_watcher.abort();

    let (outcome, diff) = blocking_res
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

#[cfg(test)]
mod tests {
    use calibr::features::EvaluatorConfig;
    use calibr::sim::generate_tet_mesh_from_solid;

    use super::*;

    #[test]
    fn parse_extremal_axis_and_element_order_handle_underscore_and_variants() {
        assert_eq!(parse_extremal_axis("x_min"), Some((0, false)));
        assert_eq!(parse_extremal_axis("X-max"), Some((0, true)));
        assert_eq!(parse_extremal_axis("y_min"), Some((1, false)));
        assert_eq!(parse_extremal_axis("Y-Max"), Some((1, true)));
        assert_eq!(parse_extremal_axis("z_min"), Some((2, false)));
        assert_eq!(parse_extremal_axis("z_max"), Some((2, true)));
        assert_eq!(parse_extremal_axis("Face 1 (Body 1)"), None);

        assert_eq!(resolve_headless_element_order(None), ElementOrder::Tet4);
        assert_eq!(
            resolve_headless_element_order(Some(&json!({ "element_order": "Tet4" }))),
            ElementOrder::Tet4
        );
        assert_eq!(
            resolve_headless_element_order(Some(&json!({ "element_order": "Tet10Straight" }))),
            ElementOrder::Tet10Straight
        );
        assert_eq!(
            resolve_headless_element_order(Some(&json!({ "element_order": "tet10" }))),
            ElementOrder::Tet10Straight
        );
        assert_eq!(
            resolve_headless_element_order(Some(&json!({ "element_order": "Tet10Curved" }))),
            ElementOrder::Tet10Curved
        );
    }

    #[test]
    fn headless_bcs_and_loads_prefer_surface_traction_on_resolved_face() -> Result<(), String> {
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "body 1 \"Beam\"\n",
            "feature 1 box \"Beam\" body=1 {\n",
            "    dx = 60 mm\n",
            "    dy = 10 mm\n",
            "    dz = 10 mm\n",
            "}\n",
        );
        let doc = CstDocument::parse(src).map_err(|e| e.to_string())?;
        let eval = evaluate_document(&doc, None, &BTreeMap::new(), &EvaluatorConfig::default())
            .map_err(|e| e.to_string())?;
        let body = eval
            .bodies
            .values()
            .next()
            .ok_or_else(|| "missing solid body".to_owned())?;
        let mesh = generate_tet_mesh_from_solid(
            &body.solid.model,
            body.solid.solid,
            5.0,
            ElementOrder::Tet4,
        )
        .map_err(|e| e.to_string())?;

        // Resolved extremal face applies SurfaceTraction with exact total force = traction * area.
        let (bcs, loads, tractions) =
            build_headless_bcs_and_loads(body, &mesh, "x_min", "x_max", [0.0, 0.0, -500.0]);
        assert_eq!(bcs.len(), 1);
        assert!(!bcs[0].nodes.is_empty());
        assert!(
            loads.is_empty(),
            "expected SurfaceTraction without nodal fallback"
        );
        assert_eq!(tractions.len(), 1);
        let area = mesh_triangles_area_mm2(&mesh.nodes, &tractions[0].triangles);
        assert!(
            (area - 100.0).abs() < 1e-3,
            "expected 10x10mm face area, got {area}"
        );
        let total_fz = tractions[0].traction_mpa[2] * area;
        assert!((total_fz - (-500.0)).abs() < 1e-6);

        // Unresolvable label falls back to nodal load split cleanly.
        let (_bcs_fb, loads_fb, tractions_fb) = build_headless_bcs_and_loads(
            body,
            &mesh,
            "x_min",
            "unmatched_label",
            [0.0, 0.0, -500.0],
        );
        assert!(tractions_fb.is_empty());
        assert!(!loads_fb.is_empty());
        Ok(())
    }

    #[test]
    fn normalize_live_optimize_result_populates_canonical_fields() {
        let res = crate::controller::StudioActionResult {
            ok: true,
            summary: "Converged in 2 evals".to_owned(),
            toast: None,
            state: None,
            data: json!({
                "converged": true,
                "already_satisfied": false,
                "iterations": 2,
                "before": { "min_fos": 1.2 },
                "after": { "min_fos": 2.7 },
            }),
        };
        let norm = normalize_live_optimize_result(res);
        assert_eq!(norm.data["status"], json!("converged"));
        assert_eq!(norm.data["dry_run"], json!(true));
        assert_eq!(norm.data["action"], json!("assistant_optimize_design"));
        assert_eq!(norm.data["live_synced"], json!(true));
        assert_eq!(norm.data["iterations"], json!(2));
        assert_eq!(norm.data["before"]["min_fos"], json!(1.2));
        assert_eq!(norm.data["after"]["min_fos"], json!(2.7));
    }
}
