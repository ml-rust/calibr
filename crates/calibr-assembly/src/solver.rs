//! Cluster-parallel `SE(3)` Lie-algebra assembly mate solver generic over `numr::Runtime` and `DType`.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{BinaryOps, MatmulOps, ScalarOps, TensorOps, UtilityOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;
#[cfg(feature = "rayon")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::AssemblyError;
use crate::ids::{InstanceId, MateId};
use crate::mate::{MateKind, MateSpec};
use crate::math::{add3, cross3, dot3, norm3, normalize3, orthonormal_complement, scale3, sub3};
use crate::scene::{AssemblyScene, Se3};

const MAX_DAMPING: f64 = 1e16;
const MIN_DAMPING: f64 = 1e-15;

/// Numerical tolerances and Levenberg-Marquardt limits for [`solve_assembly`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MateSolverConfig {
    /// Maximum Levenberg-Marquardt iterations executed per connected cluster.
    pub max_iterations: usize,
    /// Residual L2 norm threshold terminating iterations early.
    pub residual_tol: f64,
    /// Lie-algebra step L2 norm threshold terminating converged iterations early.
    pub step_tol: f64,
    /// Initial Levenberg-Marquardt damping factor `lambda` (`> 0`).
    pub initial_damping: f64,
}

impl Default for MateSolverConfig {
    #[inline]
    fn default() -> Self {
        Self {
            max_iterations: 100,
            residual_tol: 1e-9,
            step_tol: 1e-12,
            initial_damping: 1e-3,
        }
    }
}

/// Summary report returned after solving all enabled mates in an [`AssemblyScene`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AssemblySolveReport {
    /// `true` when all clusters converged within tolerance.
    pub converged: bool,
    /// Global residual L2 norm across all enabled mates after pose writeback.
    pub residual_norm: f64,
    /// Total Levenberg-Marquardt iterations executed across all clusters.
    pub iterations: usize,
    /// Number of independent free-instance clusters solved.
    pub clusters_solved: usize,
    /// Remaining degrees of freedom (`cols - rank` across clusters plus unmated free instances).
    pub remaining_dof: usize,
    /// Number of redundant equations (`rows - rank`) detected by SVD.
    pub redundant_equations: usize,
}

#[derive(Debug, Clone)]
struct CompiledMate {
    id: MateId,
    name: String,
    instance_a: InstanceId,
    instance_b: InstanceId,
    origin_a: [f64; 3],
    axis_a: [f64; 3],
    e1_a_loc: [f64; 3],
    e2_a_loc: [f64; 3],
    origin_b: [f64; 3],
    axis_b: [f64; 3],
    e1_b_loc: [f64; 3],
    kind: MateKind,
}

#[derive(Debug, Clone)]
struct ClusterProblem {
    free_ids: Vec<InstanceId>,
    free_index: BTreeMap<InstanceId, usize>,
    initial_poses: BTreeMap<InstanceId, Se3>,
    mates: Vec<CompiledMate>,
    pivot: [f64; 3],
}

#[derive(Debug, Clone)]
struct ClusterOutcome {
    solved_free: Vec<(InstanceId, Se3)>,
    iterations: usize,
    residual_norm: f64,
    dof: usize,
    redundant: usize,
}

/// Solves all enabled assembly mates via cluster-parallel `SE(3)` Lie-algebra Levenberg-Marquardt
/// optimization on `client` in floating-point `dtype` (`F64` or `F32`).
///
/// Grounded instances remain fixed boundary anchors. Connected components of non-grounded instances
/// are decomposed into independent clusters and solved using exact Rodrigues `exp_twist` updates,
/// damped normal equations `(J^T J + lambda I) dx = -J^T r`, and SVD rank/DOF analysis.
pub fn solve_assembly<R>(
    scene: &mut AssemblyScene,
    client: &R::Client,
    dtype: DType,
    cfg: &MateSolverConfig,
) -> Result<AssemblySolveReport, AssemblyError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    validate_solver_inputs::<R>(dtype, cfg)?;
    let worlds = scene.world_transforms()?;

    let res_tol = cfg
        .residual_tol
        .max(if dtype == DType::F32 { 1e-5 } else { 0.0 });
    let step_tol = cfg
        .step_tol
        .max(if dtype == DType::F32 { 1e-6 } else { 0.0 });
    let consistency_tol = cfg
        .residual_tol
        .max(if dtype == DType::F32 { 1e-4 } else { 1e-6 });

    let mut compiled_mates = Vec::new();
    let mut adj: BTreeMap<InstanceId, BTreeSet<InstanceId>> = BTreeMap::new();
    let mut free_in_mates: BTreeSet<InstanceId> = BTreeSet::new();

    for mate in scene.mates.values() {
        if !mate.enabled {
            continue;
        }
        let compiled = compile_mate(scene, mate)?;
        let node_a = scene
            .instances
            .get(&compiled.instance_a)
            .ok_or(AssemblyError::UnknownInstance(compiled.instance_a.0))?;
        let node_b = scene
            .instances
            .get(&compiled.instance_b)
            .ok_or(AssemblyError::UnknownInstance(compiled.instance_b.0))?;

        if node_a.grounded && node_b.grounded {
            let r = eval_single_mate_residuals(
                &compiled,
                &worlds[&compiled.instance_a],
                &worlds[&compiled.instance_b],
            )?;
            let err = l2_norm(&r);
            if !err.is_finite() || err > consistency_tol {
                return Err(AssemblyError::MateConflict(format!(
                    "mate {} ('{}') connects two grounded instances with residual {err:.3e}",
                    compiled.id.0, compiled.name
                )));
            }
            continue;
        }

        if !node_a.grounded {
            free_in_mates.insert(compiled.instance_a);
            adj.entry(compiled.instance_a).or_default();
        }
        if !node_b.grounded {
            free_in_mates.insert(compiled.instance_b);
            adj.entry(compiled.instance_b).or_default();
        }
        if !node_a.grounded && !node_b.grounded {
            adj.entry(compiled.instance_a)
                .or_default()
                .insert(compiled.instance_b);
            adj.entry(compiled.instance_b)
                .or_default()
                .insert(compiled.instance_a);
        }
        compiled_mates.push(compiled);
    }

    let unmated_free_count = worlds
        .keys()
        .filter(|id| {
            scene
                .instances
                .get(id)
                .is_some_and(|n| !n.grounded && !n.suppressed && !free_in_mates.contains(id))
        })
        .count();

    let clusters = build_clusters(&free_in_mates, &adj, &worlds, &compiled_mates)?;
    if clusters.is_empty() {
        let global_res = eval_global_residual(&compiled_mates, &worlds)?;
        return Ok(AssemblySolveReport {
            converged: true,
            residual_norm: global_res,
            iterations: 0,
            clusters_solved: 0,
            remaining_dof: 6 * unmated_free_count,
            redundant_equations: 0,
        });
    }

    let tols = SolveTols {
        res_tol,
        step_tol,
        consistency_tol,
    };

    #[cfg(feature = "rayon")]
    let outcomes: Vec<Result<ClusterOutcome, AssemblyError>> = clusters
        .par_iter()
        .map(|cluster| solve_cluster::<R>(cluster, client, dtype, cfg, tols))
        .collect();
    #[cfg(not(feature = "rayon"))]
    let outcomes: Vec<Result<ClusterOutcome, AssemblyError>> = clusters
        .iter()
        .map(|cluster| solve_cluster::<R>(cluster, client, dtype, cfg, tols))
        .collect();

    let mut solved_world = worlds;
    let mut total_iterations = 0usize;
    let mut total_dof = 6 * unmated_free_count;
    let mut total_redundant = 0usize;

    for outcome_res in outcomes {
        let outcome = outcome_res?;
        total_iterations += outcome.iterations;
        total_dof += outcome.dof;
        total_redundant += outcome.redundant;
        let _ = outcome.residual_norm;
        for (id, pose) in outcome.solved_free {
            solved_world.insert(id, pose);
        }
    }

    let global_residual = eval_global_residual(&compiled_mates, &solved_world)?;
    if !global_residual.is_finite()
        || global_residual > consistency_tol * (clusters.len().max(1) as f64)
    {
        return Err(AssemblyError::NonConverged {
            residual_norm: global_residual,
            iterations: total_iterations,
        });
    }

    // Write back solved poses in canonical InstanceId order only after all clusters converge.
    let active_ids: Vec<InstanceId> = solved_world.keys().copied().collect();
    for id in active_ids {
        let Some(node) = scene.instances.get(&id) else {
            continue;
        };
        if node.grounded {
            continue;
        }
        let target_world = solved_world
            .get(&id)
            .copied()
            .ok_or(AssemblyError::UnknownInstance(id.0))?;
        let new_local = match node.parent {
            Some(pid) => {
                let p_world = solved_world
                    .get(&pid)
                    .copied()
                    .ok_or(AssemblyError::UnknownInstance(pid.0))?;
                p_world.inverse().compose(&target_world)
            }
            None => target_world,
        };
        if let Some(mut_node) = scene.instances.get_mut(&id) {
            mut_node.local_se3 = new_local;
        }
    }

    Ok(AssemblySolveReport {
        converged: true,
        residual_norm: global_residual,
        iterations: total_iterations,
        clusters_solved: clusters.len(),
        remaining_dof: total_dof,
        redundant_equations: total_redundant,
    })
}

#[derive(Debug, Clone, Copy)]
struct SolveTols {
    res_tol: f64,
    step_tol: f64,
    consistency_tol: f64,
}

fn validate_solver_inputs<R: Runtime<DType = DType>>(
    dtype: DType,
    cfg: &MateSolverConfig,
) -> Result<(), AssemblyError> {
    if !matches!(dtype, DType::F64 | DType::F32) || !R::computes_float_dtype(dtype) {
        return Err(AssemblyError::UnsupportedDType(dtype));
    }
    if !cfg.residual_tol.is_finite() || cfg.residual_tol < 0.0 {
        return Err(AssemblyError::InvalidParameter(format!(
            "residual_tol must be finite and non-negative, got {}",
            cfg.residual_tol
        )));
    }
    if !cfg.step_tol.is_finite() || cfg.step_tol < 0.0 {
        return Err(AssemblyError::InvalidParameter(format!(
            "step_tol must be finite and non-negative, got {}",
            cfg.step_tol
        )));
    }
    if !cfg.initial_damping.is_finite() || cfg.initial_damping <= 0.0 {
        return Err(AssemblyError::InvalidParameter(format!(
            "initial_damping must be finite and positive, got {}",
            cfg.initial_damping
        )));
    }
    Ok(())
}

fn compile_mate(scene: &AssemblyScene, mate: &MateSpec) -> Result<CompiledMate, AssemblyError> {
    let node_a = scene
        .instances
        .get(&mate.instance_a)
        .ok_or(AssemblyError::UnknownInstance(mate.instance_a.0))?;
    let node_b = scene
        .instances
        .get(&mate.instance_b)
        .ok_or(AssemblyError::UnknownInstance(mate.instance_b.0))?;
    if node_a.suppressed || node_b.suppressed {
        return Err(AssemblyError::InvalidParameter(format!(
            "enabled mate {} ('{}') references a suppressed instance",
            mate.id.0, mate.name
        )));
    }
    if mate.instance_a == mate.instance_b {
        return Err(AssemblyError::MateConflict(format!(
            "mate {} ('{}') cannot constrain instance {} to itself",
            mate.id.0, mate.name, mate.instance_a.0
        )));
    }

    if !mate.frame_a.origin[0].is_finite()
        || !mate.frame_a.origin[1].is_finite()
        || !mate.frame_a.origin[2].is_finite()
        || !mate.frame_b.origin[0].is_finite()
        || !mate.frame_b.origin[1].is_finite()
        || !mate.frame_b.origin[2].is_finite()
    {
        return Err(AssemblyError::InvalidParameter(format!(
            "mate {} ('{}') frame origin contains non-finite values",
            mate.id.0, mate.name
        )));
    }

    let axis_a = normalize3(mate.frame_a.axis, "mate frame_a axis")?;
    let axis_b = normalize3(mate.frame_b.axis, "mate frame_b axis")?;
    let (e1_a_loc, e2_a_loc) = orthonormal_complement(axis_a)?;
    let (e1_b_loc, _) = orthonormal_complement(axis_b)?;

    match mate.kind {
        MateKind::Distance { distance_mm, .. } => {
            if !distance_mm.is_finite() {
                return Err(AssemblyError::InvalidParameter(format!(
                    "mate {} ('{}') distance_mm must be finite",
                    mate.id.0, mate.name
                )));
            }
        }
        MateKind::Angle { angle_rad } => {
            if !angle_rad.is_finite() {
                return Err(AssemblyError::InvalidParameter(format!(
                    "mate {} ('{}') angle_rad must be finite",
                    mate.id.0, mate.name
                )));
            }
        }
        MateKind::Gear { ratio } => {
            if !ratio.is_finite() || ratio == 0.0 {
                return Err(AssemblyError::InvalidParameter(format!(
                    "mate {} ('{}') gear ratio must be finite and non-zero, got {ratio}",
                    mate.id.0, mate.name
                )));
            }
        }
        MateKind::RackAndPinion { pitch_radius_mm } => {
            if !pitch_radius_mm.is_finite() || pitch_radius_mm <= 0.0 {
                return Err(AssemblyError::InvalidParameter(format!(
                    "mate {} ('{}') pitch_radius_mm must be finite and positive, got {pitch_radius_mm}",
                    mate.id.0, mate.name
                )));
            }
        }
        MateKind::Coincident { .. }
        | MateKind::Concentric { .. }
        | MateKind::Parallel
        | MateKind::Perpendicular
        | MateKind::Revolute
        | MateKind::Slider
        | MateKind::Cylindrical
        | MateKind::Ball => {}
    }

    Ok(CompiledMate {
        id: mate.id,
        name: mate.name.clone(),
        instance_a: mate.instance_a,
        instance_b: mate.instance_b,
        origin_a: mate.frame_a.origin,
        axis_a,
        e1_a_loc,
        e2_a_loc,
        origin_b: mate.frame_b.origin,
        axis_b,
        e1_b_loc,
        kind: mate.kind,
    })
}

fn build_clusters(
    free_in_mates: &BTreeSet<InstanceId>,
    adj: &BTreeMap<InstanceId, BTreeSet<InstanceId>>,
    worlds: &BTreeMap<InstanceId, Se3>,
    compiled_mates: &[CompiledMate],
) -> Result<Vec<ClusterProblem>, AssemblyError> {
    let mut visited = BTreeSet::new();
    let mut node_to_cluster: BTreeMap<InstanceId, usize> = BTreeMap::new();
    let mut cluster_nodes: Vec<Vec<InstanceId>> = Vec::new();

    for &start in free_in_mates {
        if !visited.insert(start) {
            continue;
        }
        let mut comp = Vec::new();
        let mut stack = vec![start];
        while let Some(cur) = stack.pop() {
            comp.push(cur);
            if let Some(neighbors) = adj.get(&cur) {
                for &nb in neighbors {
                    if visited.insert(nb) {
                        stack.push(nb);
                    }
                }
            }
        }
        comp.sort();
        let c_idx = cluster_nodes.len();
        for &id in &comp {
            node_to_cluster.insert(id, c_idx);
        }
        cluster_nodes.push(comp);
    }

    let mut cluster_mates: Vec<Vec<CompiledMate>> = vec![Vec::new(); cluster_nodes.len()];
    for m in compiled_mates {
        if let Some(&c_idx) = node_to_cluster
            .get(&m.instance_a)
            .or_else(|| node_to_cluster.get(&m.instance_b))
        {
            cluster_mates[c_idx].push(m.clone());
        }
    }

    let mut problems = Vec::with_capacity(cluster_nodes.len());
    for (free_ids, mates) in cluster_nodes.into_iter().zip(cluster_mates) {
        let mut free_index = BTreeMap::new();
        let mut initial_poses = BTreeMap::new();
        let mut pivot = [0.0_f64; 3];

        for (i, &id) in free_ids.iter().enumerate() {
            free_index.insert(id, i);
            let pose = worlds
                .get(&id)
                .copied()
                .ok_or(AssemblyError::UnknownInstance(id.0))?;
            pivot = add3(pivot, pose.trans);
            initial_poses.insert(id, pose);
        }
        if !free_ids.is_empty() {
            pivot = scale3(pivot, 1.0 / (free_ids.len() as f64));
        }
        for m in &mates {
            for &id in &[m.instance_a, m.instance_b] {
                if let std::collections::btree_map::Entry::Vacant(e) = initial_poses.entry(id) {
                    let pose = worlds
                        .get(&id)
                        .copied()
                        .ok_or(AssemblyError::UnknownInstance(id.0))?;
                    e.insert(pose);
                }
            }
        }

        problems.push(ClusterProblem {
            free_ids,
            free_index,
            initial_poses,
            mates,
            pivot,
        });
    }
    Ok(problems)
}

fn solve_cluster<R: Runtime<DType = DType>>(
    cluster: &ClusterProblem,
    client: &R::Client,
    dtype: DType,
    cfg: &MateSolverConfig,
    tols: SolveTols,
) -> Result<ClusterOutcome, AssemblyError>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    let mut poses = cluster.initial_poses.clone();
    break_initial_saddles(cluster, &mut poses)?;

    let cols = 6 * cluster.free_ids.len();
    let mut lambda = cfg.initial_damping;
    let mut nu = 2.0_f64;
    let mut iterations = 0usize;

    for _ in 0..cfg.max_iterations {
        let (r_vec, j_flat, rows) = assemble_cluster_system(cluster, &poses)?;
        if rows == 0 || cols == 0 {
            break;
        }
        let r_norm = l2_norm(&r_vec);
        if !r_norm.is_finite() {
            return Err(AssemblyError::NonConverged {
                residual_norm: r_norm,
                iterations,
            });
        }
        if r_norm <= tols.res_tol {
            break;
        }

        let (delta, jtr_host) =
            solve_lm_linear_step::<R>(client, &j_flat, &r_vec, rows, cols, lambda, dtype)?;
        iterations += 1;

        if !delta.iter().all(|v| v.is_finite()) {
            lambda *= nu;
            nu *= 2.0;
            if lambda > MAX_DAMPING {
                break;
            }
            continue;
        }

        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let mut accepted_step_norm = f64::INFINITY;
        let mut accepted_trial_norm = r_norm;

        for _ in 0..=8 {
            let mut trial_poses = poses.clone();
            let mut valid = true;
            for (i, &id) in cluster.free_ids.iter().enumerate() {
                let base = 6 * i;
                let xi = [
                    alpha * delta[base],
                    alpha * delta[base + 1],
                    alpha * delta[base + 2],
                    alpha * delta[base + 3],
                    alpha * delta[base + 4],
                    alpha * delta[base + 5],
                ];
                let Ok(updated) = apply_cluster_twist(&poses[&id], xi, cluster.pivot) else {
                    valid = false;
                    break;
                };
                trial_poses.insert(id, updated);
            }
            if !valid {
                alpha *= 0.5;
                continue;
            }

            let r_trial = eval_cluster_residuals(cluster, &trial_poses)?;
            let r_trial_norm = l2_norm(&r_trial);
            let actual_red = 0.5 * (r_norm * r_norm - r_trial_norm * r_trial_norm);
            let pred_red = 0.5
                * delta
                    .iter()
                    .zip(&jtr_host)
                    .map(|(&d, &g)| {
                        let ad = alpha * d;
                        ad * (lambda * ad - g)
                    })
                    .sum::<f64>();

            let rho = if !r_trial_norm.is_finite() {
                -1.0
            } else if pred_red > 0.0 {
                actual_red / pred_red
            } else if actual_red > 0.0 {
                1.0
            } else {
                -1.0
            };

            if rho > 0.0 {
                poses = trial_poses;
                accepted_step_norm = alpha * l2_norm(&delta);
                accepted_trial_norm = r_trial_norm;
                if (alpha - 1.0).abs() < 1e-12 {
                    let t = 2.0 * rho - 1.0;
                    let factor = (1.0 - t * t * t).max(1.0 / 3.0);
                    lambda = (lambda * factor).max(MIN_DAMPING);
                }
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }

        if accepted {
            nu = 2.0;
            if accepted_step_norm <= tols.step_tol && accepted_trial_norm <= tols.consistency_tol {
                break;
            }
        } else {
            lambda *= nu;
            nu *= 2.0;
            if lambda > MAX_DAMPING {
                break;
            }
        }
    }

    let (r_final, j_final, rows) = assemble_cluster_system(cluster, &poses)?;
    let r_final_norm = l2_norm(&r_final);
    if !r_final_norm.is_finite() || r_final_norm > tols.consistency_tol {
        return Err(AssemblyError::NonConverged {
            residual_norm: r_final_norm,
            iterations,
        });
    }

    let rank = if rows == 0 || cols == 0 {
        0
    } else {
        compute_jacobian_rank::<R>(client, &j_final, rows, cols, dtype)?
    };
    let dof = cols.saturating_sub(rank);
    let redundant = rows.saturating_sub(rank);

    let solved_free = cluster
        .free_ids
        .iter()
        .map(|&id| (id, poses[&id]))
        .collect();

    Ok(ClusterOutcome {
        solved_free,
        iterations,
        residual_norm: r_final_norm,
        dof,
        redundant,
    })
}

fn break_initial_saddles(
    cluster: &ClusterProblem,
    poses: &mut BTreeMap<InstanceId, Se3>,
) -> Result<(), AssemblyError> {
    let mut nudged = BTreeSet::new();
    for m in &cluster.mates {
        let pa = poses[&m.instance_a];
        let pb = poses[&m.instance_b];
        let u_a = pa.apply_dir(m.axis_a);
        let u_b = pb.apply_dir(m.axis_b);

        let need_kick = match m.kind {
            MateKind::Angle { angle_rad } => {
                let target = angle_rad.cos().acos();
                target > 1e-5 && (PI - target).abs() > 1e-5 && norm3(cross3(u_a, u_b)) < 1e-5
            }
            MateKind::Coincident { flipped } => {
                let sign = if flipped { -1.0 } else { 1.0 };
                dot3(u_a, scale3(u_b, sign)) < -0.9998
            }
            MateKind::Concentric { aligned } => {
                let sign = if aligned { 1.0 } else { -1.0 };
                dot3(u_a, scale3(u_b, sign)) < -0.9998
            }
            MateKind::Revolute | MateKind::Cylindrical => dot3(u_a, u_b) < -0.9998,
            MateKind::Slider => {
                let e1_a = pa.apply_dir(m.e1_a_loc);
                let e1_b = pb.apply_dir(m.e1_b_loc);
                dot3(u_a, u_b) < -0.9998 || dot3(e1_a, e1_b) < -0.9998
            }
            _ => false,
        };

        if !need_kick {
            continue;
        }

        let target_id = if cluster.free_index.contains_key(&m.instance_b) {
            Some(m.instance_b)
        } else if cluster.free_index.contains_key(&m.instance_a) {
            Some(m.instance_a)
        } else {
            None
        };
        if let Some(tid) = target_id
            && nudged.insert(tid)
        {
            let (e1, e2) = orthonormal_complement(u_a)?;
            let kick_axis = normalize3(add3(e1, scale3(e2, 0.37)), "saddle kick axis")?;
            let angle = 0.2_f64;
            let xi = [
                kick_axis[0] * angle,
                kick_axis[1] * angle,
                kick_axis[2] * angle,
                0.0,
                0.0,
                0.0,
            ];
            let updated = apply_cluster_twist(&poses[&tid], xi, cluster.pivot)?;
            poses.insert(tid, updated);
        }
    }
    Ok(())
}

fn apply_cluster_twist(pose: &Se3, xi: [f64; 6], pivot: [f64; 3]) -> Result<Se3, AssemblyError> {
    let delta = Se3::exp_twist(xi)?;
    let shifted = Se3::translation([-pivot[0], -pivot[1], -pivot[2]]).compose(pose);
    Ok(Se3::translation(pivot).compose(&delta.compose(&shifted)))
}

fn assemble_cluster_system(
    cluster: &ClusterProblem,
    poses: &BTreeMap<InstanceId, Se3>,
) -> Result<(Vec<f64>, Vec<f64>, usize), AssemblyError> {
    let cols = 6 * cluster.free_ids.len();
    let mut r_all = Vec::new();
    let mut j_all = Vec::new();

    for m in &cluster.mates {
        let col_a = cluster
            .free_index
            .get(&m.instance_a)
            .copied()
            .map(|i| 6 * i);
        let col_b = cluster
            .free_index
            .get(&m.instance_b)
            .copied()
            .map(|i| 6 * i);
        eval_mate_rows(
            m,
            &poses[&m.instance_a],
            &poses[&m.instance_b],
            cluster.pivot,
            cols,
            col_a,
            col_b,
            &mut r_all,
            Some(&mut j_all),
        )?;
    }

    let rows = r_all.len();
    Ok((r_all, j_all, rows))
}

fn eval_cluster_residuals(
    cluster: &ClusterProblem,
    poses: &BTreeMap<InstanceId, Se3>,
) -> Result<Vec<f64>, AssemblyError> {
    let mut r_all = Vec::new();
    for m in &cluster.mates {
        eval_mate_rows(
            m,
            &poses[&m.instance_a],
            &poses[&m.instance_b],
            cluster.pivot,
            0,
            None,
            None,
            &mut r_all,
            None,
        )?;
    }
    Ok(r_all)
}

fn eval_single_mate_residuals(
    m: &CompiledMate,
    pose_a: &Se3,
    pose_b: &Se3,
) -> Result<Vec<f64>, AssemblyError> {
    let mut r = Vec::new();
    eval_mate_rows(m, pose_a, pose_b, [0.0; 3], 0, None, None, &mut r, None)?;
    Ok(r)
}

fn eval_global_residual(
    mates: &[CompiledMate],
    worlds: &BTreeMap<InstanceId, Se3>,
) -> Result<f64, AssemblyError> {
    let mut sum_sq = 0.0_f64;
    for m in mates {
        let pa = worlds
            .get(&m.instance_a)
            .ok_or(AssemblyError::UnknownInstance(m.instance_a.0))?;
        let pb = worlds
            .get(&m.instance_b)
            .ok_or(AssemblyError::UnknownInstance(m.instance_b.0))?;
        let r = eval_single_mate_residuals(m, pa, pb)?;
        sum_sq += r.iter().map(|&v| v * v).sum::<f64>();
    }
    Ok(sum_sq.sqrt())
}

#[allow(clippy::too_many_arguments)]
fn eval_mate_rows(
    m: &CompiledMate,
    pose_a: &Se3,
    pose_b: &Se3,
    pivot: [f64; 3],
    cols: usize,
    col_a: Option<usize>,
    col_b: Option<usize>,
    r_out: &mut Vec<f64>,
    mut j_out: Option<&mut Vec<f64>>,
) -> Result<(), AssemblyError> {
    let p_a = pose_a.apply_point(m.origin_a);
    let p_b = pose_b.apply_point(m.origin_b);
    let q_a = sub3(p_a, pivot);
    let q_b = sub3(p_b, pivot);
    let u_a = pose_a.apply_dir(m.axis_a);
    let u_b = pose_b.apply_dir(m.axis_b);
    let e1_a = pose_a.apply_dir(m.e1_a_loc);
    let e2_a = pose_a.apply_dir(m.e2_a_loc);
    let e1_b = pose_b.apply_dir(m.e1_b_loc);
    let delta = sub3(p_b, p_a);

    let mut push_row = |res: f64, jac_a: [f64; 6], jac_b: [f64; 6]| {
        r_out.push(res);
        if let Some(j_vec) = j_out.as_deref_mut() {
            let row_start = j_vec.len();
            j_vec.resize(row_start + cols, 0.0);
            if let Some(ca) = col_a {
                j_vec[row_start + ca..row_start + ca + 6].copy_from_slice(&jac_a);
            }
            if let Some(cb) = col_b {
                j_vec[row_start + cb..row_start + cb + 6].copy_from_slice(&jac_b);
            }
        }
    };

    match m.kind {
        MateKind::Coincident { flipped } => {
            push_plane_offset_row(delta, q_b, u_a, 0.0, &mut push_row);
            let sign = if flipped { -1.0 } else { 1.0 };
            push_axis_align_rows(u_a, e1_a, e2_a, u_b, sign, &mut push_row);
        }
        MateKind::Concentric { aligned } => {
            push_plane_offset_row(delta, q_b, e1_a, 0.0, &mut push_row);
            push_plane_offset_row(delta, q_b, e2_a, 0.0, &mut push_row);
            let sign = if aligned { 1.0 } else { -1.0 };
            push_axis_align_rows(u_a, e1_a, e2_a, u_b, sign, &mut push_row);
        }
        MateKind::Parallel => {
            let sign = if dot3(u_a, u_b) >= 0.0 { 1.0 } else { -1.0 };
            push_axis_align_rows(u_a, e1_a, e2_a, u_b, sign, &mut push_row);
        }
        MateKind::Perpendicular => {
            let res = dot3(u_a, u_b);
            let gb = cross3(u_b, u_a);
            let ga = cross3(u_a, u_b);
            push_row(
                res,
                [ga[0], ga[1], ga[2], 0.0, 0.0, 0.0],
                [gb[0], gb[1], gb[2], 0.0, 0.0, 0.0],
            );
        }
        MateKind::Distance {
            distance_mm,
            flipped,
        } => {
            let signed_d = if flipped { -distance_mm } else { distance_mm };
            push_plane_offset_row(delta, q_b, u_a, signed_d, &mut push_row);
        }
        MateKind::Angle { angle_rad } => {
            let target = angle_rad.cos().acos();
            if target <= 1e-9 {
                push_axis_align_rows(u_a, e1_a, e2_a, u_b, 1.0, &mut push_row);
            } else if (PI - target).abs() <= 1e-9 {
                push_axis_align_rows(u_a, e1_a, e2_a, u_b, -1.0, &mut push_row);
            } else {
                let cos_a = dot3(u_a, u_b).clamp(-1.0, 1.0);
                let alpha = cos_a.acos();
                let res = alpha - target;
                let cross_ab = cross3(u_a, u_b);
                let sin_a = norm3(cross_ab);
                let gb = if sin_a > 1e-12 {
                    scale3(cross_ab, 1.0 / sin_a)
                } else {
                    e1_a
                };
                let ga = [-gb[0], -gb[1], -gb[2]];
                push_row(
                    res,
                    [ga[0], ga[1], ga[2], 0.0, 0.0, 0.0],
                    [gb[0], gb[1], gb[2], 0.0, 0.0, 0.0],
                );
            }
        }
        MateKind::Revolute => {
            push_point_coincident_rows(delta, q_a, q_b, &mut push_row);
            push_axis_align_rows(u_a, e1_a, e2_a, u_b, 1.0, &mut push_row);
        }
        MateKind::Slider => {
            push_plane_offset_row(delta, q_b, e1_a, 0.0, &mut push_row);
            push_plane_offset_row(delta, q_b, e2_a, 0.0, &mut push_row);
            push_axis_align_rows(u_a, e1_a, e2_a, u_b, 1.0, &mut push_row);
            let c_roll = dot3(e1_b, e1_a);
            let d_roll = ((1.0 + c_roll) * 0.5).max(1e-6);
            let denom = d_roll.sqrt();
            let p_roll = dot3(e1_b, e2_a);
            let res = p_roll / denom;
            let mut gb = scale3(cross3(e1_b, e2_a), 1.0 / denom);
            if c_roll > 2e-6 - 1.0 {
                let corr = scale3(cross3(e1_b, e1_a), p_roll / (4.0 * d_roll * denom));
                gb = sub3(gb, corr);
            }
            push_row(
                res,
                [-gb[0], -gb[1], -gb[2], 0.0, 0.0, 0.0],
                [gb[0], gb[1], gb[2], 0.0, 0.0, 0.0],
            );
        }
        MateKind::Cylindrical => {
            push_plane_offset_row(delta, q_b, e1_a, 0.0, &mut push_row);
            push_plane_offset_row(delta, q_b, e2_a, 0.0, &mut push_row);
            push_axis_align_rows(u_a, e1_a, e2_a, u_b, 1.0, &mut push_row);
        }
        MateKind::Ball => {
            push_point_coincident_rows(delta, q_a, q_b, &mut push_row);
        }
        MateKind::Gear { ratio } => {
            let theta_a = spin_angle_around_axis(e1_a, u_a)?;
            let theta_b = spin_angle_around_axis(e1_b, u_b)?;
            let res = theta_b - ratio * theta_a;
            let ga = scale3(u_a, -ratio);
            let gb = u_b;
            push_row(
                res,
                [ga[0], ga[1], ga[2], 0.0, 0.0, 0.0],
                [gb[0], gb[1], gb[2], 0.0, 0.0, 0.0],
            );
        }
        MateKind::RackAndPinion { pitch_radius_mm } => {
            let theta_a = spin_angle_around_axis(e1_a, u_a)?;
            let disp = dot3(delta, u_b);
            let res = disp - pitch_radius_mm * theta_a;
            let omega_b = cross3(q_a, u_b);
            let omega_a = sub3(scale3(u_a, -pitch_radius_mm), omega_b);
            push_row(
                res,
                [
                    omega_a[0], omega_a[1], omega_a[2], -u_b[0], -u_b[1], -u_b[2],
                ],
                [omega_b[0], omega_b[1], omega_b[2], u_b[0], u_b[1], u_b[2]],
            );
        }
    }
    Ok(())
}

fn spin_angle_around_axis(e1_world: [f64; 3], u_world: [f64; 3]) -> Result<f64, AssemblyError> {
    let (w1, w2) = orthonormal_complement(u_world)?;
    Ok(dot3(e1_world, w2).atan2(dot3(e1_world, w1)))
}

fn push_point_coincident_rows(
    delta: [f64; 3],
    q_a: [f64; 3],
    q_b: [f64; 3],
    push_row: &mut impl FnMut(f64, [f64; 6], [f64; 6]),
) {
    // r = p_b - p_a; dr/d(omega_b) = -skew(q_b), dr/d(omega_a) = +skew(q_a)
    push_row(
        delta[0],
        [0.0, -q_a[2], q_a[1], -1.0, 0.0, 0.0],
        [0.0, q_b[2], -q_b[1], 1.0, 0.0, 0.0],
    );
    push_row(
        delta[1],
        [q_a[2], 0.0, -q_a[0], 0.0, -1.0, 0.0],
        [-q_b[2], 0.0, q_b[0], 0.0, 1.0, 0.0],
    );
    push_row(
        delta[2],
        [-q_a[1], q_a[0], 0.0, 0.0, 0.0, -1.0],
        [q_b[1], -q_b[0], 0.0, 0.0, 0.0, 1.0],
    );
}

fn push_plane_offset_row(
    delta: [f64; 3],
    q_b: [f64; 3],
    dir_a: [f64; 3],
    target_offset: f64,
    push_row: &mut impl FnMut(f64, [f64; 6], [f64; 6]),
) {
    let res = dot3(delta, dir_a) - target_offset;
    let w_b = cross3(q_b, dir_a);
    push_row(
        res,
        [-w_b[0], -w_b[1], -w_b[2], -dir_a[0], -dir_a[1], -dir_a[2]],
        [w_b[0], w_b[1], w_b[2], dir_a[0], dir_a[1], dir_a[2]],
    );
}

fn push_axis_align_rows(
    u_a: [f64; 3],
    e1_a: [f64; 3],
    e2_a: [f64; 3],
    u_b: [f64; 3],
    sign: f64,
    push_row: &mut impl FnMut(f64, [f64; 6], [f64; 6]),
) {
    let n = scale3(u_b, sign);
    let c = dot3(u_a, n);
    let d = ((1.0 + c) * 0.5).max(1e-6);
    let denom = d.sqrt();
    let d_term = if c > 2e-6 - 1.0 {
        1.0 / (4.0 * d * denom)
    } else {
        0.0
    };
    let n_x_m = cross3(n, u_a);

    for e_k in [e1_a, e2_a] {
        let p_k = dot3(e_k, n);
        let res = p_k / denom;
        let base_gb = scale3(cross3(n, e_k), 1.0 / denom);
        let gb = sub3(base_gb, scale3(n_x_m, p_k * d_term));
        push_row(
            res,
            [-gb[0], -gb[1], -gb[2], 0.0, 0.0, 0.0],
            [gb[0], gb[1], gb[2], 0.0, 0.0, 0.0],
        );
    }
}

fn solve_lm_linear_step<R: Runtime<DType = DType>>(
    client: &R::Client,
    j_flat: &[f64],
    r_vec: &[f64],
    rows: usize,
    cols: usize,
    lambda: f64,
    dtype: DType,
) -> Result<(Vec<f64>, Vec<f64>), AssemblyError>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    let device = client.device();
    let j_tensor = upload_float_tensor::<R>(j_flat, &[rows, cols], dtype, device)?;
    let r_tensor = upload_float_tensor::<R>(r_vec, &[rows, 1], dtype, device)?;
    let jt = j_tensor.transpose(0, 1)?.contiguous()?;
    let jtj = client.matmul(&jt, &j_tensor)?;
    let jtr = client.matmul(&jt, &r_tensor)?;
    let neg_jtr = client.mul_scalar(&jtr, -1.0)?;
    let eye = client.eye(cols, None, dtype)?;
    let damping = client.mul_scalar(&eye, lambda)?;
    let a_damped = client.add(&jtj, &damping)?;

    let delta_tensor = match LinearAlgebraAlgorithms::solve(client, &a_damped, &neg_jtr) {
        Ok(sol) => sol,
        Err(_) => LinearAlgebraAlgorithms::lstsq_rcond(client, &a_damped, &neg_jtr, None)?.solution,
    };

    let delta = download_float_vec(&delta_tensor, dtype)?;
    let jtr_host = download_float_vec(&jtr, dtype)?;
    Ok((delta, jtr_host))
}

fn compute_jacobian_rank<R: Runtime<DType = DType>>(
    client: &R::Client,
    j_flat: &[f64],
    rows: usize,
    cols: usize,
    dtype: DType,
) -> Result<usize, AssemblyError>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    let j_tensor = upload_float_tensor::<R>(j_flat, &[rows, cols], dtype, client.device())?;
    let svd_input = if rows < cols {
        j_tensor.transpose(0, 1)?.contiguous()?
    } else {
        j_tensor
    };
    let svd = LinearAlgebraAlgorithms::svd_decompose(client, &svd_input)?;
    let s_vals = download_float_vec(&svd.s, dtype)?;
    let s_max = s_vals.iter().copied().fold(0.0_f64, f64::max);
    if s_max == 0.0 || !s_max.is_finite() {
        return Ok(0);
    }
    let eps = if dtype == DType::F32 { 1e-5 } else { 1e-10 };
    let tol = (rows.max(cols) as f64) * eps * s_max;
    Ok(s_vals
        .iter()
        .filter(|&&s| s.is_finite() && s > tol)
        .count()
        .min(rows.min(cols)))
}

fn upload_float_tensor<R: Runtime<DType = DType>>(
    data: &[f64],
    shape: &[usize],
    dtype: DType,
    device: &R::Device,
) -> Result<Tensor<R>, AssemblyError> {
    match dtype {
        DType::F64 => Ok(Tensor::<R>::from_slice(data, shape, device)?),
        DType::F32 => {
            let f32_data: Vec<f32> = data.iter().map(|&v| v as f32).collect();
            Ok(Tensor::<R>::from_slice(&f32_data, shape, device)?)
        }
        other => Err(AssemblyError::UnsupportedDType(other)),
    }
}

fn download_float_vec<R: Runtime<DType = DType>>(
    tensor: &Tensor<R>,
    dtype: DType,
) -> Result<Vec<f64>, AssemblyError> {
    let contig = tensor.contiguous()?;
    match dtype {
        DType::F64 => Ok(contig.try_to_vec::<f64>()?),
        DType::F32 => {
            let vals = contig.try_to_vec::<f32>()?;
            Ok(vals.into_iter().map(f64::from).collect())
        }
        other => Err(AssemblyError::UnsupportedDType(other)),
    }
}

#[inline]
fn l2_norm(vals: &[f64]) -> f64 {
    vals.iter().map(|&v| v * v).sum::<f64>().sqrt()
}
