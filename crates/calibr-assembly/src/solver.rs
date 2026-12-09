//! Cluster-parallel `SE(3)` Lie-algebra assembly mate solver generic over `numr::Runtime` and `DType`.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{BinaryOps, MatmulOps, ScalarOps, TensorOps, UtilityOps};
use numr::runtime::cpu::{CpuDevice, CpuRuntime};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;
#[cfg(feature = "rayon")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::AssemblyError;
use crate::ids::{InstanceId, JointId, MateId};
use crate::mate::{KinematicJointKind, MateFrame, MateKind, MateSpec};
use crate::math::{
    add3, check_finite3, cross3, dot3, is_finite3, norm3, normalize3, orthonormal_complement,
    scale3, sub3,
};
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

/// Converged assembly snapshot returned for a single step of [`solve_kinematic_motion`].
#[derive(Debug, Clone)]
pub struct SolvedAssembly {
    /// Driving parameter value applied at this step (radians or millimetres).
    pub step_value: f64,
    /// Converged assembly scene with updated instance transforms.
    pub scene: AssemblyScene,
    /// Solver convergence report for this step.
    pub report: AssemblySolveReport,
}

/// Converged motion sequence returned by [`solve_kinematic_joint_driver`].
#[derive(Debug, Clone)]
pub struct KinematicMotionResult {
    /// Driven kinematic joint identifier.
    pub joint_id: JointId,
    /// Target joint value passed to the driver (`rad` for revolute/continuous, `m` for prismatic).
    pub target_value: f64,
    /// Ordered sequence of converged assembly snapshots from start toward `target_value`.
    pub steps: Vec<SolvedAssembly>,
}

/// Classification of an assembly mate's geometric satisfaction state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MateStatus {
    /// Mate residuals lie within the configured translational and angular tolerances.
    Satisfied,
    /// Mate is satisfied within tolerance, but redundantly constrains a pair already constrained
    /// by an identical mate kind.
    OverConstrained,
    /// Mate violates translational or angular tolerance under the evaluated poses.
    Conflicting,
}

/// Per-mate geometric residual and conflict classification produced by [`diagnose_mates`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MateDiagnostic {
    /// Identifier of the diagnosed mate.
    pub mate_id: MateId,
    /// First mated instance identifier.
    pub instance_a: InstanceId,
    /// Second mated instance identifier.
    pub instance_b: InstanceId,
    /// Geometric translation residual in millimetres (`>= 0.0`).
    pub translation_err_mm: f64,
    /// Geometric angular residual in degrees (`>= 0.0`).
    pub angle_err_deg: f64,
    /// World-space origin `[x, y, z]` of `frame_a` (mm).
    pub world_frame_a: [f64; 3],
    /// World-space origin `[x, y, z]` of `frame_b` (mm).
    pub world_frame_b: [f64; 3],
    /// Satisfaction or conflict status of this mate.
    pub status: MateStatus,
}

/// Evaluates exact per-mate translational (`mm`) and angular (`deg`) residuals for every active
/// mate in `scene` under `solved_poses` (falling back to identity for absent or grounded
/// instances) and classifies each mate as [`MateStatus::Satisfied`],
/// [`MateStatus::OverConstrained`], or [`MateStatus::Conflicting`].
#[must_use]
pub fn diagnose_mates(
    scene: &AssemblyScene,
    solved_poses: &BTreeMap<InstanceId, Se3>,
    pos_tol_mm: f64,
    angle_tol_deg: f64,
) -> Vec<MateDiagnostic> {
    let pos_tol = if pos_tol_mm.is_finite() && pos_tol_mm >= 0.0 {
        pos_tol_mm
    } else {
        0.0
    };
    let ang_tol = if angle_tol_deg.is_finite() && angle_tol_deg >= 0.0 {
        angle_tol_deg
    } else {
        0.0
    };

    let mut seen_satisfied: BTreeSet<(InstanceId, InstanceId, u8)> = BTreeSet::new();
    let mut diagnostics = Vec::new();

    for mate in scene.mates.values() {
        if !mate.enabled {
            continue;
        }
        let pose_a = solved_poses
            .get(&mate.instance_a)
            .copied()
            .unwrap_or_else(Se3::identity);
        let pose_b = solved_poses
            .get(&mate.instance_b)
            .copied()
            .unwrap_or_else(Se3::identity);

        let (world_frame_a, world_frame_b, translation_err_mm, angle_err_deg) =
            evaluate_mate_diagnostic_residuals(mate, &pose_a, &pose_b);

        let is_conflicting = !translation_err_mm.is_finite()
            || !angle_err_deg.is_finite()
            || translation_err_mm > pos_tol
            || angle_err_deg > ang_tol;

        let pair_key = (
            mate.instance_a.min(mate.instance_b),
            mate.instance_a.max(mate.instance_b),
            mate_kind_tag(&mate.kind),
        );

        let status = if is_conflicting {
            MateStatus::Conflicting
        } else if !seen_satisfied.insert(pair_key) {
            MateStatus::OverConstrained
        } else {
            MateStatus::Satisfied
        };

        diagnostics.push(MateDiagnostic {
            mate_id: mate.id,
            instance_a: mate.instance_a,
            instance_b: mate.instance_b,
            translation_err_mm,
            angle_err_deg,
            world_frame_a,
            world_frame_b,
            status,
        });
    }

    diagnostics
}

const fn mate_kind_tag(kind: &MateKind) -> u8 {
    match kind {
        MateKind::Coincident { .. } => 0,
        MateKind::Concentric { .. } => 1,
        MateKind::Parallel => 2,
        MateKind::Perpendicular => 3,
        MateKind::Distance { .. } => 4,
        MateKind::Angle { .. } => 5,
        MateKind::Revolute => 6,
        MateKind::Slider => 7,
        MateKind::Cylindrical => 8,
        MateKind::Ball => 9,
        MateKind::Gear { .. } => 10,
        MateKind::RackAndPinion { .. } => 11,
        MateKind::Slot { .. } => 12,
        MateKind::Cam { .. } => 13,
        MateKind::Screw { .. } => 14,
        MateKind::Width { .. } => 15,
        MateKind::Symmetric { .. } => 16,
    }
}

fn evaluate_mate_diagnostic_residuals(
    mate: &MateSpec,
    pose_a: &Se3,
    pose_b: &Se3,
) -> ([f64; 3], [f64; 3], f64, f64) {
    let mut origin_a = mate.frame_a.origin;
    let mut axis_a_raw = mate.frame_a.axis;
    let mut origin_b = mate.frame_b.origin;
    let mut axis_b_raw = mate.frame_b.axis;

    match mate.kind {
        MateKind::Slot {
            axis_a,
            origin_a: slot_origin,
            point_b,
            ..
        } => {
            origin_a = slot_origin;
            axis_a_raw = axis_a;
            origin_b = point_b;
        }
        MateKind::Cam {
            center_a,
            axis_a,
            point_b,
            ..
        } => {
            origin_a = center_a;
            axis_a_raw = axis_a;
            origin_b = point_b;
        }
        MateKind::Screw {
            axis_a,
            origin_a: screw_origin_a,
            axis_b,
            origin_b: screw_origin_b,
            ..
        } => {
            origin_a = screw_origin_a;
            axis_a_raw = axis_a;
            origin_b = screw_origin_b;
            axis_b_raw = axis_b;
        }
        MateKind::Width {
            plane_a1,
            plane_a2,
            point_b,
        } => {
            origin_a = scale3(add3(plane_a1.origin, plane_a2.origin), 0.5);
            axis_a_raw = plane_a1.axis;
            origin_b = point_b;
        }
        MateKind::Symmetric {
            point_a, point_b, ..
        } => {
            origin_a = point_a;
            origin_b = point_b;
        }
        MateKind::Coincident { .. }
        | MateKind::Concentric { .. }
        | MateKind::Parallel
        | MateKind::Perpendicular
        | MateKind::Distance { .. }
        | MateKind::Angle { .. }
        | MateKind::Revolute
        | MateKind::Slider
        | MateKind::Cylindrical
        | MateKind::Ball
        | MateKind::Gear { .. }
        | MateKind::RackAndPinion { .. } => {}
    }

    let p_a = pose_a.apply_point(origin_a);
    let p_b = pose_b.apply_point(origin_b);
    if !is_finite3(origin_a) || !is_finite3(origin_b) || !is_finite3(p_a) || !is_finite3(p_b) {
        return (p_a, p_b, f64::NAN, f64::NAN);
    }

    let Ok(axis_a_loc) = normalize3(axis_a_raw, "diagnostic axis_a") else {
        return (p_a, p_b, f64::NAN, f64::NAN);
    };
    let Ok(axis_b_loc) = normalize3(axis_b_raw, "diagnostic axis_b") else {
        return (p_a, p_b, f64::NAN, f64::NAN);
    };
    let Ok(u_a) = normalize3(pose_a.apply_dir(axis_a_loc), "diagnostic world axis_a") else {
        return (p_a, p_b, f64::NAN, f64::NAN);
    };
    let Ok(u_b) = normalize3(pose_b.apply_dir(axis_b_loc), "diagnostic world axis_b") else {
        return (p_a, p_b, f64::NAN, f64::NAN);
    };
    let Ok((e1_a_loc, e2_a_loc)) = orthonormal_complement(axis_a_loc) else {
        return (p_a, p_b, f64::NAN, f64::NAN);
    };
    let Ok((e1_b_loc, _)) = orthonormal_complement(axis_b_loc) else {
        return (p_a, p_b, f64::NAN, f64::NAN);
    };
    let e1_a = pose_a.apply_dir(e1_a_loc);
    let e2_a = pose_a.apply_dir(e2_a_loc);
    let e1_b = pose_b.apply_dir(e1_b_loc);
    if !is_finite3(e1_a) || !is_finite3(e2_a) || !is_finite3(e1_b) {
        return (p_a, p_b, f64::NAN, f64::NAN);
    }
    let delta = sub3(p_b, p_a);

    let (trans_err, angle_err_rad) = match mate.kind {
        MateKind::Coincident { flipped } => {
            let sign = if flipped { -1.0 } else { 1.0 };
            let target_u = scale3(u_a, sign);
            let plane_err = dot3(delta, u_a).abs();
            let ang = dot3(u_b, target_u).clamp(-1.0, 1.0).acos();
            (plane_err, ang)
        }
        MateKind::Concentric { aligned } => {
            let sign = if aligned { 1.0 } else { -1.0 };
            let target_u = scale3(u_a, sign);
            let radial = norm3(sub3(delta, scale3(u_a, dot3(delta, u_a))));
            let ang = dot3(u_b, target_u).clamp(-1.0, 1.0).acos();
            (radial, ang)
        }
        MateKind::Parallel => {
            let ang = dot3(u_a, u_b).abs().clamp(0.0, 1.0).acos();
            (0.0, ang)
        }
        MateKind::Perpendicular => {
            let actual = dot3(u_a, u_b).clamp(-1.0, 1.0).acos();
            (0.0, (actual - FRAC_PI_2).abs())
        }
        MateKind::Distance {
            distance_mm,
            flipped,
        } => {
            let signed_d = if flipped { -distance_mm } else { distance_mm };
            ((dot3(delta, u_a) - signed_d).abs(), 0.0)
        }
        MateKind::Angle { angle_rad } => {
            let target = angle_rad.cos().acos();
            let actual = dot3(u_a, u_b).clamp(-1.0, 1.0).acos();
            (0.0, (actual - target).abs())
        }
        MateKind::Revolute => {
            let pt_err = norm3(delta);
            let ang = dot3(u_a, u_b).clamp(-1.0, 1.0).acos();
            (pt_err, ang)
        }
        MateKind::Slider => {
            let radial = norm3(sub3(delta, scale3(u_a, dot3(delta, u_a))));
            let axis_ang = dot3(u_a, u_b).clamp(-1.0, 1.0).acos();
            let roll_ang = dot3(e1_b, e2_a).atan2(dot3(e1_b, e1_a)).abs();
            (radial, axis_ang.max(roll_ang))
        }
        MateKind::Cylindrical => {
            let radial = norm3(sub3(delta, scale3(u_a, dot3(delta, u_a))));
            let ang = dot3(u_a, u_b).clamp(-1.0, 1.0).acos();
            (radial, ang)
        }
        MateKind::Ball => (norm3(delta), 0.0),
        MateKind::Gear { ratio } => {
            if !ratio.is_finite() || ratio == 0.0 {
                return (p_a, p_b, f64::NAN, f64::NAN);
            }
            let Ok(theta_a) = spin_angle_around_axis(e1_a, u_a) else {
                return (p_a, p_b, f64::NAN, f64::NAN);
            };
            let Ok(theta_b) = spin_angle_around_axis(e1_b, u_b) else {
                return (p_a, p_b, f64::NAN, f64::NAN);
            };
            (0.0, (theta_b - ratio * theta_a).abs())
        }
        MateKind::RackAndPinion { pitch_radius_mm } => {
            if !pitch_radius_mm.is_finite() || pitch_radius_mm <= 0.0 {
                return (p_a, p_b, f64::NAN, f64::NAN);
            }
            let Ok(theta_a) = spin_angle_around_axis(e1_a, u_a) else {
                return (p_a, p_b, f64::NAN, f64::NAN);
            };
            let disp = dot3(delta, u_b);
            ((disp - pitch_radius_mm * theta_a).abs(), 0.0)
        }
        MateKind::Slot { length, .. } => {
            if !length.is_finite() || length < 0.0 {
                return (p_a, p_b, f64::NAN, f64::NAN);
            }
            let s_c = dot3(delta, u_a).clamp(0.0, length);
            let closest = add3(p_a, scale3(u_a, s_c));
            (norm3(sub3(p_b, closest)), 0.0)
        }
        MateKind::Cam { radius, .. } => {
            if !radius.is_finite() || radius <= 0.0 {
                return (p_a, p_b, f64::NAN, f64::NAN);
            }
            let s = dot3(delta, u_a);
            let rho = norm3(sub3(delta, scale3(u_a, s)));
            ((rho - radius).abs(), 0.0)
        }
        MateKind::Screw { pitch, .. } => {
            if !pitch.is_finite() || pitch == 0.0 {
                return (p_a, p_b, f64::NAN, f64::NAN);
            }
            let dz = dot3(delta, u_a);
            let radial = norm3(sub3(delta, scale3(u_a, dz)));
            let k_lead = pitch / TAU;
            let theta_wrap = dot3(e1_b, e2_a).atan2(dot3(e1_b, e1_a));
            let turns = if k_lead.abs() > 1e-12 {
                ((dz / k_lead - theta_wrap) / TAU).round()
            } else {
                0.0
            };
            let theta = theta_wrap + TAU * turns;
            let axial_err = (dz - k_lead * theta).abs();
            let ang = dot3(u_a, u_b).clamp(-1.0, 1.0).acos();
            (radial.hypot(axial_err), ang)
        }
        MateKind::Width {
            plane_a1, plane_a2, ..
        } => {
            if !is_finite3(plane_a1.origin)
                || !is_finite3(plane_a2.origin)
                || normalize3(plane_a2.axis, "diagnostic width plane_a2").is_err()
            {
                return (p_a, p_b, f64::NAN, f64::NAN);
            }
            (dot3(delta, u_a).abs(), 0.0)
        }
        MateKind::Symmetric {
            mirror_plane_origin,
            mirror_plane_normal,
            ..
        } => {
            if !is_finite3(mirror_plane_origin) {
                return (p_a, p_b, f64::NAN, f64::NAN);
            }
            let Ok(n) = normalize3(mirror_plane_normal, "diagnostic mirror normal") else {
                return (p_a, p_b, f64::NAN, f64::NAN);
            };
            let signed_a = dot3(sub3(p_a, mirror_plane_origin), n);
            let reflected_a = sub3(p_a, scale3(n, 2.0 * signed_a));
            (norm3(sub3(p_b, reflected_a)), 0.0)
        }
    };

    (p_a, p_b, trans_err, angle_err_rad.to_degrees())
}

#[derive(Debug, Clone, Copy)]
enum DriverOverride {
    AngleAroundAxis {
        mate_id: MateId,
        angle_rad: f64,
        is_screw: bool,
    },
    AxialOffset {
        mate_id: MateId,
        offset_mm: f64,
    },
    CamAngle {
        mate_id: MateId,
        angle_rad: f64,
    },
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
    driver: Option<DriverOverride>,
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
    solve_assembly_with_driver::<R>(scene, client, dtype, cfg, None)
}

/// Steps the driving parameter of `driver_mate_id` across `steps` and returns the converged
/// pose sequence using warm-started `SE(3)` Levenberg-Marquardt solves.
///
/// Supported driving mates:
/// - [`MateKind::Screw`]: `step` is the rotation angle in radians (`dz = pitch * theta / (2 * pi)`).
/// - [`MateKind::Revolute`]: `step` is the relative rotation angle in radians.
/// - [`MateKind::Angle`]: `step` is the target angle in radians.
/// - [`MateKind::Slider`], [`MateKind::Cylindrical`], [`MateKind::Slot`]: `step` is axial offset in mm.
/// - [`MateKind::Distance`]: `step` is target distance in mm.
/// - [`MateKind::Cam`]: `step` is cam follower azimuth angle in radians.
pub fn solve_kinematic_motion<R>(
    assembly: &AssemblyScene,
    driver_mate_id: MateId,
    steps: &[f64],
    client: &R::Client,
    dtype: DType,
    cfg: &MateSolverConfig,
) -> Result<Vec<SolvedAssembly>, AssemblyError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    validate_solver_inputs::<R>(dtype, cfg)?;
    let Some(base_mate) = assembly.mates.get(&driver_mate_id) else {
        return Err(AssemblyError::InvalidParameter(format!(
            "unknown driver mate id {}",
            driver_mate_id.0
        )));
    };
    if !base_mate.enabled {
        return Err(AssemblyError::InvalidParameter(format!(
            "driver mate {} ('{}') is disabled",
            driver_mate_id.0, base_mate.name
        )));
    }
    for (idx, &step_val) in steps.iter().enumerate() {
        if !step_val.is_finite() {
            return Err(AssemblyError::InvalidParameter(format!(
                "kinematic step[{idx}] must be finite, got {step_val}"
            )));
        }
    }

    let mut current = assembly.clone();
    let mut results = Vec::with_capacity(steps.len());

    for &step_val in steps {
        let kind = current
            .mates
            .get(&driver_mate_id)
            .ok_or_else(|| {
                AssemblyError::InvalidParameter(format!(
                    "unknown driver mate id {}",
                    driver_mate_id.0
                ))
            })?
            .kind;

        let driver = match kind {
            MateKind::Angle { .. } => {
                if let Some(m) = current.mates.get_mut(&driver_mate_id) {
                    m.kind = MateKind::Angle {
                        angle_rad: step_val,
                    };
                }
                None
            }
            MateKind::Distance { flipped, .. } => {
                if let Some(m) = current.mates.get_mut(&driver_mate_id) {
                    m.kind = MateKind::Distance {
                        distance_mm: step_val,
                        flipped,
                    };
                }
                None
            }
            MateKind::Revolute => Some(DriverOverride::AngleAroundAxis {
                mate_id: driver_mate_id,
                angle_rad: step_val,
                is_screw: false,
            }),
            MateKind::Screw { .. } => Some(DriverOverride::AngleAroundAxis {
                mate_id: driver_mate_id,
                angle_rad: step_val,
                is_screw: true,
            }),
            MateKind::Slider | MateKind::Cylindrical => Some(DriverOverride::AxialOffset {
                mate_id: driver_mate_id,
                offset_mm: step_val,
            }),
            MateKind::Slot { length, .. } => {
                if step_val < 0.0 || step_val > length {
                    return Err(AssemblyError::InvalidParameter(format!(
                        "slot driver step {step_val} lies outside [0, {length}]"
                    )));
                }
                Some(DriverOverride::AxialOffset {
                    mate_id: driver_mate_id,
                    offset_mm: step_val,
                })
            }
            MateKind::Cam { .. } => Some(DriverOverride::CamAngle {
                mate_id: driver_mate_id,
                angle_rad: step_val,
            }),
            _ => {
                return Err(AssemblyError::InvalidParameter(format!(
                    "mate {} ('{}') kind does not support kinematic motion driving",
                    driver_mate_id.0, base_mate.name
                )));
            }
        };

        let report = solve_assembly_with_driver::<R>(&mut current, client, dtype, cfg, driver)?;
        results.push(SolvedAssembly {
            step_value: step_val,
            scene: current.clone(),
            report,
        });
    }

    Ok(results)
}

/// Drives [`KinematicJoint`](crate::mate::KinematicJoint) `joint_id` (`Revolute`, `Continuous`,
/// or `Prismatic`) from `0.0` to `target_value` over `steps` equal increments and delegates to
/// [`solve_kinematic_motion`] on [`CpuRuntime`].
///
/// `target_value` is specified in radians for `Revolute`/`Continuous` joints and in metres for
/// `Prismatic` joints (converted internally to millimetres for `SE(3)` solving).
pub fn solve_kinematic_joint_driver(
    scene: &AssemblyScene,
    joint_id: JointId,
    target_value: f64,
    steps: usize,
) -> Result<KinematicMotionResult, AssemblyError> {
    if steps == 0 {
        return Err(AssemblyError::InvalidParameter(
            "kinematic joint driver requires steps >= 1".to_string(),
        ));
    }
    if !target_value.is_finite() {
        return Err(AssemblyError::InvalidParameter(format!(
            "kinematic joint driver target_value must be finite, got {target_value}"
        )));
    }

    let Some(joint) = scene.joints.get(&joint_id) else {
        return Err(AssemblyError::InvalidParameter(format!(
            "unknown joint id {}",
            joint_id.0
        )));
    };
    if joint.parent == joint.child {
        return Err(AssemblyError::CyclicHierarchy(vec![joint.parent.0]));
    }
    check_finite3(joint.origin_local_mm, "joint origin_local_mm")?;
    let axis_b = normalize3(joint.axis_local, "joint axis_local")?;

    let (mate_kind, scale_to_driver, is_rotary) = match joint.kind {
        KinematicJointKind::Fixed => {
            return Err(AssemblyError::InvalidParameter(format!(
                "fixed joint {} ('{}') has zero degrees of freedom and cannot be driven",
                joint_id.0, joint.name
            )));
        }
        KinematicJointKind::Revolute { lower, upper, .. } => {
            if !lower.is_finite() || !upper.is_finite() || lower > upper {
                return Err(AssemblyError::InvalidParameter(format!(
                    "revolute joint {} ('{}') has invalid limits [{lower}, {upper}]",
                    joint_id.0, joint.name
                )));
            }
            if target_value < lower - 1e-12 || target_value > upper + 1e-12 {
                return Err(AssemblyError::InvalidParameter(format!(
                    "revolute joint {} ('{}') target_value {target_value} lies outside [{lower}, {upper}] rad",
                    joint_id.0, joint.name
                )));
            }
            (MateKind::Revolute, 1.0_f64, true)
        }
        KinematicJointKind::Continuous { .. } => (MateKind::Revolute, 1.0_f64, true),
        KinematicJointKind::Prismatic { lower, upper, .. } => {
            if !lower.is_finite() || !upper.is_finite() || lower > upper {
                return Err(AssemblyError::InvalidParameter(format!(
                    "prismatic joint {} ('{}') has invalid limits [{lower}, {upper}]",
                    joint_id.0, joint.name
                )));
            }
            if target_value < lower - 1e-12 || target_value > upper + 1e-12 {
                return Err(AssemblyError::InvalidParameter(format!(
                    "prismatic joint {} ('{}') target_value {target_value} lies outside [{lower}, {upper}] m",
                    joint_id.0, joint.name
                )));
            }
            (MateKind::Slider, 1000.0_f64, false)
        }
    };

    let worlds = scene.world_transforms()?;
    let parent_world = worlds
        .get(&joint.parent)
        .copied()
        .ok_or(AssemblyError::UnknownInstance(joint.parent.0))?;
    let child_world = worlds
        .get(&joint.child)
        .copied()
        .ok_or(AssemblyError::UnknownInstance(joint.child.0))?;

    let p_world = child_world.apply_point(joint.origin_local_mm);
    let u_world = normalize3(child_world.apply_dir(axis_b), "joint world axis")?;
    let parent_inv = parent_world.inverse();
    let origin_a = parent_inv.apply_point(p_world);
    let axis_a = normalize3(parent_inv.apply_dir(u_world), "joint parent local axis")?;

    let base_driver = if is_rotary {
        let (e1_a_loc, e2_a_loc) = orthonormal_complement(axis_a)?;
        let (e1_b_loc, _) = orthonormal_complement(axis_b)?;
        let e1_a = parent_world.apply_dir(e1_a_loc);
        let e2_a = parent_world.apply_dir(e2_a_loc);
        let e1_b = child_world.apply_dir(e1_b_loc);
        dot3(e1_b, e2_a).atan2(dot3(e1_b, e1_a))
    } else {
        0.0
    };

    let mut working = scene.clone();
    if !working
        .instances
        .values()
        .any(|n| !n.suppressed && n.grounded)
        && let Some(parent_node) = working.instances.get_mut(&joint.parent)
    {
        parent_node.grounded = true;
    }

    let driver_mate_id = MateId(
        working
            .mates
            .keys()
            .next_back()
            .map_or(1, |id| id.0.saturating_add(1)),
    );
    working.add_mate(MateSpec {
        id: driver_mate_id,
        name: format!("__joint_driver_{}", joint_id.0),
        instance_a: joint.parent,
        frame_a: MateFrame::new(origin_a, axis_a)?,
        instance_b: joint.child,
        frame_b: MateFrame::new(joint.origin_local_mm, axis_b)?,
        kind: mate_kind,
        enabled: true,
    });

    let target_driver = target_value * scale_to_driver;
    let mut step_values = Vec::with_capacity(steps);
    for idx in 1..=steps {
        let frac = (idx as f64) / (steps as f64);
        step_values.push(base_driver + frac * target_driver);
    }

    let client = CpuRuntime::default_client(&CpuDevice::new());
    let cfg = MateSolverConfig::default();
    let solved_steps = solve_kinematic_motion::<CpuRuntime>(
        &working,
        driver_mate_id,
        &step_values,
        &client,
        DType::F64,
        &cfg,
    )?;

    Ok(KinematicMotionResult {
        joint_id,
        target_value,
        steps: solved_steps,
    })
}

fn solve_assembly_with_driver<R>(
    scene: &mut AssemblyScene,
    client: &R::Client,
    dtype: DType,
    cfg: &MateSolverConfig,
    driver: Option<DriverOverride>,
) -> Result<AssemblySolveReport, AssemblyError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    validate_solver_inputs::<R>(dtype, cfg)?;
    let worlds = scene.world_transforms()?;

    let res_tol = cfg
        .residual_tol
        .max(if dtype == DType::F32 { 1e-8 } else { 0.0 });
    let step_tol = cfg
        .step_tol
        .max(if dtype == DType::F32 { 1e-8 } else { 0.0 });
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
                driver,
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

    let clusters = build_clusters(&free_in_mates, &adj, &worlds, &compiled_mates, driver)?;
    if clusters.is_empty() {
        let global_res = eval_global_residual(&compiled_mates, &worlds, driver)?;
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

    let global_residual = eval_global_residual(&compiled_mates, &solved_world, driver)?;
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

    let mut origin_a = mate.frame_a.origin;
    let mut axis_a = normalize3(mate.frame_a.axis, "mate frame_a axis")?;
    let mut origin_b = mate.frame_b.origin;
    let mut axis_b = normalize3(mate.frame_b.axis, "mate frame_b axis")?;
    let mut kind = mate.kind;

    match kind {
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
        MateKind::Slot {
            axis_a: slot_axis,
            origin_a: slot_origin,
            length,
            point_b,
        } => {
            check_finite3(slot_origin, "slot origin_a")?;
            check_finite3(point_b, "slot point_b")?;
            let unit_slot = normalize3(slot_axis, "slot axis_a")?;
            if !length.is_finite() || length < 0.0 {
                return Err(AssemblyError::InvalidParameter(format!(
                    "mate {} ('{}') slot length must be finite and non-negative, got {length}",
                    mate.id.0, mate.name
                )));
            }
            origin_a = slot_origin;
            axis_a = unit_slot;
            origin_b = point_b;
            kind = MateKind::Slot {
                axis_a: unit_slot,
                origin_a: slot_origin,
                length,
                point_b,
            };
        }
        MateKind::Cam {
            center_a,
            axis_a: cam_axis,
            radius,
            point_b,
        } => {
            check_finite3(center_a, "cam center_a")?;
            check_finite3(point_b, "cam point_b")?;
            let unit_cam = normalize3(cam_axis, "cam axis_a")?;
            if !radius.is_finite() || radius <= 0.0 {
                return Err(AssemblyError::InvalidParameter(format!(
                    "mate {} ('{}') cam radius must be finite and positive, got {radius}",
                    mate.id.0, mate.name
                )));
            }
            origin_a = center_a;
            axis_a = unit_cam;
            origin_b = point_b;
            kind = MateKind::Cam {
                center_a,
                axis_a: unit_cam,
                radius,
                point_b,
            };
        }
        MateKind::Screw {
            axis_a: screw_axis_a,
            origin_a: screw_origin_a,
            axis_b: screw_axis_b,
            origin_b: screw_origin_b,
            pitch,
        } => {
            check_finite3(screw_origin_a, "screw origin_a")?;
            check_finite3(screw_origin_b, "screw origin_b")?;
            let unit_a = normalize3(screw_axis_a, "screw axis_a")?;
            let unit_b = normalize3(screw_axis_b, "screw axis_b")?;
            if !pitch.is_finite() || pitch == 0.0 {
                return Err(AssemblyError::InvalidParameter(format!(
                    "mate {} ('{}') screw pitch must be finite and non-zero, got {pitch}",
                    mate.id.0, mate.name
                )));
            }
            origin_a = screw_origin_a;
            axis_a = unit_a;
            origin_b = screw_origin_b;
            axis_b = unit_b;
            kind = MateKind::Screw {
                axis_a: unit_a,
                origin_a: screw_origin_a,
                axis_b: unit_b,
                origin_b: screw_origin_b,
                pitch,
            };
        }
        MateKind::Width {
            plane_a1,
            plane_a2,
            point_b,
        } => {
            check_finite3(plane_a1.origin, "width plane_a1 origin")?;
            check_finite3(plane_a2.origin, "width plane_a2 origin")?;
            check_finite3(point_b, "width point_b")?;
            let n1 = normalize3(plane_a1.axis, "width plane_a1 normal")?;
            let n2 = normalize3(plane_a2.axis, "width plane_a2 normal")?;
            if dot3(n1, n2).abs() < 1.0 - 1e-6 {
                return Err(AssemblyError::InvalidParameter(format!(
                    "mate {} ('{}') width planes must be parallel",
                    mate.id.0, mate.name
                )));
            }
            origin_a = scale3(add3(plane_a1.origin, plane_a2.origin), 0.5);
            axis_a = n1;
            origin_b = point_b;
            kind = MateKind::Width {
                plane_a1: crate::mate::MateFrame {
                    origin: plane_a1.origin,
                    axis: n1,
                },
                plane_a2: crate::mate::MateFrame {
                    origin: plane_a2.origin,
                    axis: n2,
                },
                point_b,
            };
        }
        MateKind::Symmetric {
            mirror_plane_origin,
            mirror_plane_normal,
            point_a,
            point_b,
        } => {
            check_finite3(mirror_plane_origin, "symmetric mirror_plane_origin")?;
            let unit_n = normalize3(mirror_plane_normal, "symmetric mirror_plane_normal")?;
            check_finite3(point_a, "symmetric point_a")?;
            check_finite3(point_b, "symmetric point_b")?;
            origin_a = point_a;
            origin_b = point_b;
            kind = MateKind::Symmetric {
                mirror_plane_origin,
                mirror_plane_normal: unit_n,
                point_a,
                point_b,
            };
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

    let (e1_a_loc, e2_a_loc) = orthonormal_complement(axis_a)?;
    let (e1_b_loc, _) = orthonormal_complement(axis_b)?;

    Ok(CompiledMate {
        id: mate.id,
        name: mate.name.clone(),
        instance_a: mate.instance_a,
        instance_b: mate.instance_b,
        origin_a,
        axis_a,
        e1_a_loc,
        e2_a_loc,
        origin_b,
        axis_b,
        e1_b_loc,
        kind,
    })
}

fn build_clusters(
    free_in_mates: &BTreeSet<InstanceId>,
    adj: &BTreeMap<InstanceId, BTreeSet<InstanceId>>,
    worlds: &BTreeMap<InstanceId, Se3>,
    compiled_mates: &[CompiledMate],
    driver: Option<DriverOverride>,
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
            driver,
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
            MateKind::Revolute | MateKind::Cylindrical | MateKind::Screw { .. } => {
                let mut kick = dot3(u_a, u_b) < -0.9998;
                if let Some(DriverOverride::AngleAroundAxis {
                    mate_id, angle_rad, ..
                }) = cluster.driver
                    && mate_id == m.id
                {
                    let e1_a = pa.apply_dir(m.e1_a_loc);
                    let e2_a = pa.apply_dir(m.e2_a_loc);
                    let e1_b = pb.apply_dir(m.e1_b_loc);
                    let t1_a = add3(scale3(e1_a, angle_rad.cos()), scale3(e2_a, angle_rad.sin()));
                    if dot3(e1_b, t1_a) < -0.9998 {
                        kick = true;
                    }
                }
                kick
            }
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
            let kick_axis = normalize3(
                add3(add3(e1, scale3(e2, 0.37)), scale3(u_a, 0.5)),
                "saddle kick axis",
            )?;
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
            cluster.driver,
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
            cluster.driver,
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
    driver: Option<DriverOverride>,
) -> Result<Vec<f64>, AssemblyError> {
    let mut r = Vec::new();
    eval_mate_rows(
        m, pose_a, pose_b, [0.0; 3], driver, 0, None, None, &mut r, None,
    )?;
    Ok(r)
}

fn eval_global_residual(
    mates: &[CompiledMate],
    worlds: &BTreeMap<InstanceId, Se3>,
    driver: Option<DriverOverride>,
) -> Result<f64, AssemblyError> {
    let mut sum_sq = 0.0_f64;
    for m in mates {
        let pa = worlds
            .get(&m.instance_a)
            .ok_or(AssemblyError::UnknownInstance(m.instance_a.0))?;
        let pb = worlds
            .get(&m.instance_b)
            .ok_or(AssemblyError::UnknownInstance(m.instance_b.0))?;
        let r = eval_single_mate_residuals(m, pa, pb, driver)?;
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
    driver: Option<DriverOverride>,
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
        MateKind::Slot { length, .. } => {
            let s = dot3(delta, u_a);
            if s < 0.0 || s > length {
                let s_c = s.clamp(0.0, length);
                let c = add3(p_a, scale3(u_a, s_c));
                let q_c = sub3(c, pivot);
                let r = sub3(p_b, c);
                push_point_coincident_rows(r, q_c, q_b, &mut push_row);
            } else {
                let c = add3(p_a, scale3(u_a, s));
                let q_c = sub3(c, pivot);
                let r = sub3(p_b, c);
                let q_b_x_u = cross3(q_b, u_a);
                let basis = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
                for (i, e_i) in basis.into_iter().enumerate() {
                    let w_i = sub3(e_i, scale3(u_a, u_a[i]));
                    let wb = cross3(q_b, w_i);
                    let wa = add3(scale3(cross3(q_c, e_i), -1.0), scale3(q_b_x_u, u_a[i]));
                    push_row(
                        r[i],
                        [wa[0], wa[1], wa[2], -w_i[0], -w_i[1], -w_i[2]],
                        [wb[0], wb[1], wb[2], w_i[0], w_i[1], w_i[2]],
                    );
                }
            }
        }
        MateKind::Cam { radius, .. } => {
            let s = dot3(delta, u_a);
            let d_perp = sub3(delta, scale3(u_a, s));
            let rho = norm3(d_perp);
            let n = if rho > 1e-12 {
                scale3(d_perp, 1.0 / rho)
            } else {
                e1_a
            };
            let res = rho - radius;
            let w_b = cross3(q_b, n);
            push_row(
                res,
                [-w_b[0], -w_b[1], -w_b[2], -n[0], -n[1], -n[2]],
                [w_b[0], w_b[1], w_b[2], n[0], n[1], n[2]],
            );
        }
        MateKind::Screw { pitch, .. } => {
            push_plane_offset_row(delta, q_b, e1_a, 0.0, &mut push_row);
            push_plane_offset_row(delta, q_b, e2_a, 0.0, &mut push_row);
            push_axis_align_rows(u_a, e1_a, e2_a, u_b, 1.0, &mut push_row);
            let c = dot3(e1_b, e1_a);
            let s = dot3(e1_b, e2_a);
            let theta_wrap = s.atan2(c);
            let k_lead = pitch / TAU;
            let dz = dot3(delta, u_a);
            let ref_theta = match driver {
                Some(DriverOverride::AngleAroundAxis {
                    mate_id,
                    angle_rad,
                    is_screw: true,
                }) if mate_id == m.id => angle_rad,
                _ => dz / k_lead,
            };
            let turns = ((ref_theta - theta_wrap) / TAU).round();
            let theta = theta_wrap + TAU * turns;
            let res = dz - k_lead * theta;
            let rho2 = c * c + s * s;
            let g_b = if rho2 > 1e-12 {
                scale3(
                    cross3(e1_b, sub3(scale3(e2_a, c), scale3(e1_a, s))),
                    1.0 / rho2,
                )
            } else {
                u_a
            };
            let w_b = cross3(q_b, u_a);
            let omega_b = sub3(w_b, scale3(g_b, k_lead));
            push_row(
                res,
                [
                    -omega_b[0],
                    -omega_b[1],
                    -omega_b[2],
                    -u_a[0],
                    -u_a[1],
                    -u_a[2],
                ],
                [omega_b[0], omega_b[1], omega_b[2], u_a[0], u_a[1], u_a[2]],
            );
        }
        MateKind::Width { .. } => {
            push_plane_offset_row(delta, q_b, u_a, 0.0, &mut push_row);
        }
        MateKind::Symmetric {
            mirror_plane_origin,
            mirror_plane_normal,
            ..
        } => {
            let n = mirror_plane_normal;
            let signed_a = dot3(sub3(p_a, mirror_plane_origin), n);
            let reflected_a = sub3(p_a, scale3(n, 2.0 * signed_a));
            let r = sub3(p_b, reflected_a);
            let basis = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            for (i, e_i) in basis.into_iter().enumerate() {
                let h_i = sub3(e_i, scale3(n, 2.0 * n[i]));
                let wa = scale3(cross3(q_a, h_i), -1.0);
                let wb = cross3(q_b, e_i);
                push_row(
                    r[i],
                    [wa[0], wa[1], wa[2], -h_i[0], -h_i[1], -h_i[2]],
                    [wb[0], wb[1], wb[2], e_i[0], e_i[1], e_i[2]],
                );
            }
        }
    }

    if let Some(drv) = driver {
        match drv {
            DriverOverride::AngleAroundAxis {
                mate_id, angle_rad, ..
            } if mate_id == m.id => {
                let ca = angle_rad.cos();
                let sa = angle_rad.sin();
                let t1_a = add3(scale3(e1_a, ca), scale3(e2_a, sa));
                let t2_a = add3(scale3(e1_a, -sa), scale3(e2_a, ca));
                let c_drv = dot3(e1_b, t1_a);
                let s_drv = dot3(e1_b, t2_a);
                let res = s_drv.atan2(c_drv);
                let rho2 = c_drv * c_drv + s_drv * s_drv;
                let gb = if rho2 > 1e-12 {
                    scale3(
                        cross3(e1_b, sub3(scale3(t2_a, c_drv), scale3(t1_a, s_drv))),
                        1.0 / rho2,
                    )
                } else {
                    u_a
                };
                push_row(
                    res,
                    [-gb[0], -gb[1], -gb[2], 0.0, 0.0, 0.0],
                    [gb[0], gb[1], gb[2], 0.0, 0.0, 0.0],
                );
            }
            DriverOverride::AxialOffset { mate_id, offset_mm } if mate_id == m.id => {
                push_plane_offset_row(delta, q_b, u_a, offset_mm, &mut push_row);
            }
            DriverOverride::CamAngle { mate_id, angle_rad } if mate_id == m.id => {
                if let MateKind::Cam { radius, .. } = m.kind {
                    let ca = angle_rad.cos();
                    let sa = angle_rad.sin();
                    let t1_a = add3(scale3(e1_a, ca), scale3(e2_a, sa));
                    let t2_a = add3(scale3(e1_a, -sa), scale3(e2_a, ca));
                    push_plane_offset_row(delta, q_b, t1_a, radius, &mut push_row);
                    push_plane_offset_row(delta, q_b, t2_a, 0.0, &mut push_row);
                }
            }
            _ => {}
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

#[cfg(test)]
mod tests {
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    use super::*;
    use crate::ids::ComponentId;
    use crate::mate::MateFrame;
    use crate::scene::{ComponentDef, InstanceNode, PartMetadata};

    fn make_stub_scene(
        pose_a: Se3,
        grounded_a: bool,
        pose_b: Se3,
        grounded_b: bool,
    ) -> Result<AssemblyScene, AssemblyError> {
        let mut scene = AssemblyScene::new();
        let comp = ComponentDef {
            id: ComponentId(1),
            meta: PartMetadata {
                part_number: "TEST-1".to_string(),
                name: "Part".to_string(),
                revision: "A".to_string(),
                material: "Steel".to_string(),
                is_buy_cots: false,
                vendor_sku: None,
                bom_excluded: false,
            },
            solid: None,
            local_bbox: ([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]),
            density_kg_m3: 7850.0,
            cots_mass_override: None,
            is_fastener: false,
        };
        scene.add_component(comp);
        scene.add_instance(InstanceNode {
            id: InstanceId(1),
            name: "A".to_string(),
            component: ComponentId(1),
            parent: None,
            config_id: None,
            local_se3: pose_a,
            grounded: grounded_a,
            suppressed: false,
        });
        scene.add_instance(InstanceNode {
            id: InstanceId(2),
            name: "B".to_string(),
            component: ComponentId(1),
            parent: None,
            config_id: None,
            local_se3: pose_b,
            grounded: grounded_b,
            suppressed: false,
        });
        Ok(scene)
    }

    fn default_frame() -> Result<MateFrame, AssemblyError> {
        MateFrame::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    }

    #[test]
    fn slot_mate_converges_interior_and_clamped_on_f64_and_f32()
    -> Result<(), Box<dyn std::error::Error>> {
        let client = CpuRuntime::default_client(&CpuDevice::new());
        let cfg = MateSolverConfig::default();

        for dtype in [DType::F64, DType::F32] {
            // Interior projection: point_b starts off-axis at [15, 7, -4], projects onto [15, 0, 0].
            let mut scene = make_stub_scene(
                Se3::identity(),
                true,
                Se3::translation([15.0, 7.0, -4.0]),
                false,
            )?;
            scene.add_mate(MateSpec {
                id: MateId(1),
                name: "SlotInterior".to_string(),
                instance_a: InstanceId(1),
                frame_a: default_frame()?,
                instance_b: InstanceId(2),
                frame_b: default_frame()?,
                kind: MateKind::Slot {
                    axis_a: [1.0, 0.0, 0.0],
                    origin_a: [0.0, 0.0, 0.0],
                    length: 40.0,
                    point_b: [0.0, 0.0, 0.0],
                },
                enabled: true,
            });
            let report = solve_assembly::<CpuRuntime>(&mut scene, &client, dtype, &cfg)?;
            assert!(report.converged);
            assert!(
                report.residual_norm < 1e-7,
                "Slot interior ({dtype:?}) residual={:.3e}",
                report.residual_norm
            );
            let pb = scene.instances[&InstanceId(2)]
                .local_se3
                .apply_point([0.0, 0.0, 0.0]);
            assert!((0.0..=40.0).contains(&pb[0]));
            assert!(pb[1].abs() < 1e-6 && pb[2].abs() < 1e-6);

            // Clamped endpoint: point_b starts past length at [55, 5, 3], clamps to [40, 0, 0].
            let mut clamped = make_stub_scene(
                Se3::identity(),
                true,
                Se3::translation([55.0, 5.0, 3.0]),
                false,
            )?;
            clamped.add_mate(MateSpec {
                id: MateId(2),
                name: "SlotClamped".to_string(),
                instance_a: InstanceId(1),
                frame_a: default_frame()?,
                instance_b: InstanceId(2),
                frame_b: default_frame()?,
                kind: MateKind::Slot {
                    axis_a: [1.0, 0.0, 0.0],
                    origin_a: [0.0, 0.0, 0.0],
                    length: 40.0,
                    point_b: [0.0, 0.0, 0.0],
                },
                enabled: true,
            });
            let rep2 = solve_assembly::<CpuRuntime>(&mut clamped, &client, dtype, &cfg)?;
            assert!(rep2.converged);
            assert!(
                rep2.residual_norm < 1e-7,
                "Slot clamped ({dtype:?}) residual={:.3e}",
                rep2.residual_norm
            );
            let pb2 = clamped.instances[&InstanceId(2)]
                .local_se3
                .apply_point([0.0, 0.0, 0.0]);
            assert!((pb2[0] - 40.0).abs() < 1e-6 && pb2[1].abs() < 1e-6 && pb2[2].abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn cam_mate_converges_to_cylinder_radius_on_f64_and_f32()
    -> Result<(), Box<dyn std::error::Error>> {
        let client = CpuRuntime::default_client(&CpuDevice::new());
        let cfg = MateSolverConfig::default();

        for dtype in [DType::F64, DType::F32] {
            let mut scene = make_stub_scene(
                Se3::identity(),
                true,
                Se3::translation([22.0, 14.0, 5.0]),
                false,
            )?;
            let radius = 15.0;
            scene.add_mate(MateSpec {
                id: MateId(1),
                name: "CamFollower".to_string(),
                instance_a: InstanceId(1),
                frame_a: default_frame()?,
                instance_b: InstanceId(2),
                frame_b: default_frame()?,
                kind: MateKind::Cam {
                    center_a: [2.0, -1.0, 0.0],
                    axis_a: [0.0, 0.0, 1.0],
                    radius,
                    point_b: [0.0, 0.0, 0.0],
                },
                enabled: true,
            });
            let report = solve_assembly::<CpuRuntime>(&mut scene, &client, dtype, &cfg)?;
            assert!(report.converged);
            assert!(
                report.residual_norm < 1e-7,
                "Cam ({dtype:?}) residual={:.3e}",
                report.residual_norm
            );
            let pb = scene.instances[&InstanceId(2)]
                .local_se3
                .apply_point([0.0, 0.0, 0.0]);
            let rho = (pb[0] - 2.0).hypot(pb[1] + 1.0);
            assert!(
                (rho - radius).abs() < 1e-6,
                "expected rho={radius}, got {rho}"
            );
        }
        Ok(())
    }

    #[test]
    fn screw_mate_couples_dz_and_theta_on_f64_and_f32() -> Result<(), Box<dyn std::error::Error>> {
        let client = CpuRuntime::default_client(&CpuDevice::new());
        let cfg = MateSolverConfig::default();
        let pitch = 4.0;

        for dtype in [DType::F64, DType::F32] {
            let init_rot = Se3::rotation_axis_angle([0.0, 0.0, 1.0], FRAC_PI_2)?;
            let init_b = Se3::translation([3.0, -2.0, 0.3]).compose(&init_rot);
            let mut scene = make_stub_scene(Se3::identity(), true, init_b, false)?;
            scene.add_mate(MateSpec {
                id: MateId(1),
                name: "LeadScrew".to_string(),
                instance_a: InstanceId(1),
                frame_a: default_frame()?,
                instance_b: InstanceId(2),
                frame_b: default_frame()?,
                kind: MateKind::Screw {
                    axis_a: [0.0, 0.0, 1.0],
                    origin_a: [0.0, 0.0, 0.0],
                    axis_b: [0.0, 0.0, 1.0],
                    origin_b: [0.0, 0.0, 0.0],
                    pitch,
                },
                enabled: true,
            });
            let report = solve_assembly::<CpuRuntime>(&mut scene, &client, dtype, &cfg)?;
            assert!(report.converged);
            assert!(
                report.residual_norm < 1e-7,
                "Screw ({dtype:?}) residual={:.3e}",
                report.residual_norm
            );
            assert_eq!(report.remaining_dof, 1);

            let pose_b = scene.instances[&InstanceId(2)].local_se3;
            let pb = pose_b.apply_point([0.0, 0.0, 0.0]);
            assert!(pb[0].abs() < 1e-6 && pb[1].abs() < 1e-6);
            let (e1, e2) = orthonormal_complement([0.0, 0.0, 1.0])?;
            let e1_b = pose_b.apply_dir(e1);
            let theta = dot3(e1_b, e2).atan2(dot3(e1_b, e1));
            let expected_dz = pitch * theta / TAU;
            assert!(
                (pb[2] - expected_dz).abs() < 1e-6,
                "expected dz={expected_dz}, got {}",
                pb[2]
            );
        }
        Ok(())
    }

    #[test]
    fn width_mate_centers_point_between_parallel_planes_on_f64_and_f32()
    -> Result<(), Box<dyn std::error::Error>> {
        let client = CpuRuntime::default_client(&CpuDevice::new());
        let cfg = MateSolverConfig::default();

        for dtype in [DType::F64, DType::F32] {
            let mut scene = make_stub_scene(
                Se3::identity(),
                true,
                Se3::translation([3.0, 27.0, -5.0]),
                false,
            )?;
            scene.add_mate(MateSpec {
                id: MateId(1),
                name: "WidthCenter".to_string(),
                instance_a: InstanceId(1),
                frame_a: default_frame()?,
                instance_b: InstanceId(2),
                frame_b: default_frame()?,
                kind: MateKind::Width {
                    plane_a1: MateFrame::new([0.0, 4.0, 0.0], [0.0, 1.0, 0.0])?,
                    plane_a2: MateFrame::new([0.0, 20.0, 0.0], [0.0, 1.0, 0.0])?,
                    point_b: [0.0, 0.0, 0.0],
                },
                enabled: true,
            });
            let report = solve_assembly::<CpuRuntime>(&mut scene, &client, dtype, &cfg)?;
            assert!(report.converged);
            assert!(
                report.residual_norm < 1e-7,
                "Width ({dtype:?}) residual={:.3e}",
                report.residual_norm
            );
            let pb = scene.instances[&InstanceId(2)]
                .local_se3
                .apply_point([0.0, 0.0, 0.0]);
            assert!(
                (pb[1] - 12.0).abs() < 1e-6,
                "expected y=12.0, got {}",
                pb[1]
            );
        }
        Ok(())
    }

    #[test]
    fn symmetric_mate_enforces_mirror_reflection_on_f64_and_f32()
    -> Result<(), Box<dyn std::error::Error>> {
        let client = CpuRuntime::default_client(&CpuDevice::new());
        let cfg = MateSolverConfig::default();

        for dtype in [DType::F64, DType::F32] {
            let mut scene = make_stub_scene(
                Se3::translation([10.0, 5.0, -3.0]),
                true,
                Se3::translation([1.0, 1.0, 1.0]),
                false,
            )?;
            scene.add_mate(MateSpec {
                id: MateId(1),
                name: "MirrorSym".to_string(),
                instance_a: InstanceId(1),
                frame_a: default_frame()?,
                instance_b: InstanceId(2),
                frame_b: default_frame()?,
                kind: MateKind::Symmetric {
                    mirror_plane_origin: [2.0, 0.0, 0.0],
                    mirror_plane_normal: [1.0, 0.0, 0.0],
                    point_a: [0.0, 0.0, 0.0],
                    point_b: [0.0, 0.0, 0.0],
                },
                enabled: true,
            });
            let report = solve_assembly::<CpuRuntime>(&mut scene, &client, dtype, &cfg)?;
            assert!(report.converged);
            assert!(
                report.residual_norm < 1e-7,
                "Symmetric ({dtype:?}) residual={:.3e}",
                report.residual_norm
            );
            // Mirror of x=10 across x=2 is x = 2 - (10 - 2) = -6.
            let pb = scene.instances[&InstanceId(2)]
                .local_se3
                .apply_point([0.0, 0.0, 0.0]);
            assert!((pb[0] + 6.0).abs() < 1e-6);
            assert!((pb[1] - 5.0).abs() < 1e-6);
            assert!((pb[2] + 3.0).abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn kinematic_motion_screw_and_slider_sequences() -> Result<(), Box<dyn std::error::Error>> {
        let client = CpuRuntime::default_client(&CpuDevice::new());
        let cfg = MateSolverConfig::default();
        let pitch = 6.0;

        // Multi-step screw motion including multi-turn (> 2*pi) steps.
        let mut screw_scene = make_stub_scene(Se3::identity(), true, Se3::identity(), false)?;
        screw_scene.add_mate(MateSpec {
            id: MateId(10),
            name: "DriveScrew".to_string(),
            instance_a: InstanceId(1),
            frame_a: default_frame()?,
            instance_b: InstanceId(2),
            frame_b: default_frame()?,
            kind: MateKind::Screw {
                axis_a: [0.0, 0.0, 1.0],
                origin_a: [0.0, 0.0, 0.0],
                axis_b: [0.0, 0.0, 1.0],
                origin_b: [0.0, 0.0, 0.0],
                pitch,
            },
            enabled: true,
        });

        let angles = [0.0, FRAC_PI_2, PI, 1.5 * PI, TAU, 3.0 * PI];
        for dtype in [DType::F64, DType::F32] {
            let seq = solve_kinematic_motion::<CpuRuntime>(
                &screw_scene,
                MateId(10),
                &angles,
                &client,
                dtype,
                &cfg,
            )?;
            assert_eq!(seq.len(), angles.len());
            for (step, &theta) in seq.iter().zip(&angles) {
                assert!(step.report.converged);
                assert!(
                    step.report.residual_norm < 1e-7,
                    "Screw motion step theta={theta:.3} ({dtype:?}) residual={:.3e}",
                    step.report.residual_norm
                );
                let pb = step.scene.instances[&InstanceId(2)]
                    .local_se3
                    .apply_point([0.0, 0.0, 0.0]);
                let expected_dz = pitch * theta / TAU;
                assert!(
                    (pb[2] - expected_dz).abs() < 1e-5,
                    "theta={theta:.3}: expected dz={expected_dz:.6}, got {:.6}",
                    pb[2]
                );
            }
        }

        // Multi-step slider motion.
        let mut slider_scene = make_stub_scene(Se3::identity(), true, Se3::identity(), false)?;
        slider_scene.add_mate(MateSpec {
            id: MateId(20),
            name: "DriveSlider".to_string(),
            instance_a: InstanceId(1),
            frame_a: MateFrame::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])?,
            instance_b: InstanceId(2),
            frame_b: MateFrame::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])?,
            kind: MateKind::Slider,
            enabled: true,
        });
        let offsets = [0.0, 12.5, 25.0, 40.0];
        let slider_seq = solve_kinematic_motion::<CpuRuntime>(
            &slider_scene,
            MateId(20),
            &offsets,
            &client,
            DType::F64,
            &cfg,
        )?;
        assert_eq!(slider_seq.len(), offsets.len());
        for (step, &x_off) in slider_seq.iter().zip(&offsets) {
            assert!(step.report.converged);
            assert!(step.report.residual_norm < 1e-7);
            let pb = step.scene.instances[&InstanceId(2)]
                .local_se3
                .apply_point([0.0, 0.0, 0.0]);
            assert!((pb[0] - x_off).abs() < 1e-6);
            assert!(pb[1].abs() < 1e-6 && pb[2].abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn diagnose_mates_flags_conflicting_and_overconstrained_mates()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut scene = make_stub_scene(
            Se3::identity(),
            true,
            Se3::translation([10.0, 0.0, 0.0]),
            true,
        )?;
        let frame_x = MateFrame::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])?;
        scene.add_mate(MateSpec {
            id: MateId(1),
            name: "Distance10".to_string(),
            instance_a: InstanceId(1),
            frame_a: frame_x,
            instance_b: InstanceId(2),
            frame_b: frame_x,
            kind: MateKind::Distance {
                distance_mm: 10.0,
                flipped: false,
            },
            enabled: true,
        });
        scene.add_mate(MateSpec {
            id: MateId(2),
            name: "Distance25Conflict".to_string(),
            instance_a: InstanceId(1),
            frame_a: frame_x,
            instance_b: InstanceId(2),
            frame_b: frame_x,
            kind: MateKind::Distance {
                distance_mm: 25.0,
                flipped: false,
            },
            enabled: true,
        });
        scene.add_mate(MateSpec {
            id: MateId(3),
            name: "Distance10Redundant".to_string(),
            instance_a: InstanceId(1),
            frame_a: frame_x,
            instance_b: InstanceId(2),
            frame_b: frame_x,
            kind: MateKind::Distance {
                distance_mm: 10.0,
                flipped: false,
            },
            enabled: true,
        });

        let poses = scene.world_transforms()?;
        let diags = diagnose_mates(&scene, &poses, 0.05, 0.1);
        assert_eq!(diags.len(), 3);

        assert_eq!(diags[0].mate_id, MateId(1));
        assert_eq!(diags[0].status, MateStatus::Satisfied);
        assert!(diags[0].translation_err_mm < 1e-9);
        assert_eq!(diags[0].world_frame_a, [0.0, 0.0, 0.0]);
        assert_eq!(diags[0].world_frame_b, [10.0, 0.0, 0.0]);

        assert_eq!(diags[1].mate_id, MateId(2));
        assert_eq!(diags[1].status, MateStatus::Conflicting);
        assert!(diags[1].translation_err_mm > 5.0);
        assert!((diags[1].translation_err_mm - 15.0).abs() < 1e-9);

        assert_eq!(diags[2].mate_id, MateId(3));
        assert_eq!(diags[2].status, MateStatus::OverConstrained);
        assert!(diags[2].translation_err_mm < 1e-9);
        Ok(())
    }

    #[test]
    fn diagnose_mates_rejects_degenerate_frames_and_normalizes_pair_order()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut scene = make_stub_scene(
            Se3::identity(),
            true,
            Se3::translation([0.0, 0.0, 0.0]),
            true,
        )?;
        let valid_frame = MateFrame::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])?;
        let zero_axis_frame = MateFrame {
            origin: [0.0, 0.0, 0.0],
            axis: [0.0, 0.0, 0.0],
        };
        let nan_origin_frame = MateFrame {
            origin: [f64::NAN, 0.0, 0.0],
            axis: [0.0, 0.0, 1.0],
        };

        scene.add_mate(MateSpec {
            id: MateId(1),
            name: "ParallelForward".to_string(),
            instance_a: InstanceId(1),
            frame_a: valid_frame,
            instance_b: InstanceId(2),
            frame_b: valid_frame,
            kind: MateKind::Parallel,
            enabled: true,
        });
        scene.add_mate(MateSpec {
            id: MateId(2),
            name: "ParallelReversedOverConstrained".to_string(),
            instance_a: InstanceId(2),
            frame_a: valid_frame,
            instance_b: InstanceId(1),
            frame_b: valid_frame,
            kind: MateKind::Parallel,
            enabled: true,
        });
        scene.add_mate(MateSpec {
            id: MateId(3),
            name: "ZeroAxisConflict".to_string(),
            instance_a: InstanceId(1),
            frame_a: zero_axis_frame,
            instance_b: InstanceId(2),
            frame_b: valid_frame,
            kind: MateKind::Parallel,
            enabled: true,
        });
        scene.add_mate(MateSpec {
            id: MateId(4),
            name: "NanOriginConflict".to_string(),
            instance_a: InstanceId(1),
            frame_a: nan_origin_frame,
            instance_b: InstanceId(2),
            frame_b: valid_frame,
            kind: MateKind::Parallel,
            enabled: true,
        });
        scene.add_mate(MateSpec {
            id: MateId(5),
            name: "NanMirrorNormalConflict".to_string(),
            instance_a: InstanceId(1),
            frame_a: valid_frame,
            instance_b: InstanceId(2),
            frame_b: valid_frame,
            kind: MateKind::Symmetric {
                mirror_plane_origin: [0.0, 0.0, 0.0],
                mirror_plane_normal: [f64::NAN, 0.0, 0.0],
                point_a: [0.0, 0.0, 0.0],
                point_b: [0.0, 0.0, 0.0],
            },
            enabled: true,
        });

        let poses = scene.world_transforms()?;
        let diags = diagnose_mates(&scene, &poses, f64::NAN, f64::NEG_INFINITY);
        assert_eq!(diags.len(), 5);
        assert_eq!(diags[0].status, MateStatus::Satisfied);
        assert_eq!(diags[1].status, MateStatus::OverConstrained);
        assert_eq!(diags[2].status, MateStatus::Conflicting);
        assert!(diags[2].translation_err_mm.is_nan());
        assert_eq!(diags[3].status, MateStatus::Conflicting);
        assert!(diags[3].translation_err_mm.is_nan());
        assert_eq!(diags[4].status, MateStatus::Conflicting);
        assert!(diags[4].translation_err_mm.is_nan());
        Ok(())
    }

    #[test]
    fn kinematic_joint_driver_revolute_prismatic_and_per_instance_config()
    -> Result<(), Box<dyn std::error::Error>> {
        use calibr_model::ConfigId;

        use crate::ids::JointId;
        use crate::mate::KinematicJoint;

        // 1. Revolute joint around off-center Z pivot [10, 0, 0] + distinct per-instance config_id.
        let mut rev_scene = make_stub_scene(Se3::identity(), true, Se3::identity(), false)?;
        if let Some(a) = rev_scene.instances.get_mut(&InstanceId(1)) {
            a.config_id = Some(ConfigId(101));
        }
        if let Some(b) = rev_scene.instances.get_mut(&InstanceId(2)) {
            b.config_id = Some(ConfigId(202));
        }
        rev_scene.add_joint(KinematicJoint {
            id: JointId(1),
            name: "HingeZ".to_string(),
            parent: InstanceId(1),
            child: InstanceId(2),
            origin_local_mm: [10.0, 0.0, 0.0],
            axis_local: [0.0, 0.0, 1.0],
            kind: KinematicJointKind::Revolute {
                lower: -PI,
                upper: PI,
                effort: 20.0,
                velocity: 5.0,
            },
        });

        let rev_out = solve_kinematic_joint_driver(&rev_scene, JointId(1), FRAC_PI_2, 4)?;
        assert_eq!(rev_out.joint_id, JointId(1));
        assert!((rev_out.target_value - FRAC_PI_2).abs() < 1e-12);
        assert_eq!(rev_out.steps.len(), 4);
        let final_rev = &rev_out.steps[3];
        assert!(final_rev.report.converged);
        assert!(final_rev.report.residual_norm < 1e-7);
        assert_eq!(
            final_rev.scene.instances[&InstanceId(1)].config_id,
            Some(ConfigId(101))
        );
        assert_eq!(
            final_rev.scene.instances[&InstanceId(2)].config_id,
            Some(ConfigId(202))
        );

        let child_rev_pose = final_rev.scene.instances[&InstanceId(2)].local_se3;
        let pivot_world = child_rev_pose.apply_point([10.0, 0.0, 0.0]);
        assert!((pivot_world[0] - 10.0).abs() < 1e-6);
        assert!(pivot_world[1].abs() < 1e-6);
        assert!(pivot_world[2].abs() < 1e-6);
        let tip_world = child_rev_pose.apply_point([20.0, 0.0, 0.0]);
        assert!((tip_world[0] - 10.0).abs() < 1e-6);
        assert!((tip_world[1] - 10.0).abs() < 1e-6);
        assert!(tip_world[2].abs() < 1e-6);

        // Out-of-limits revolute target must error.
        assert!(solve_kinematic_joint_driver(&rev_scene, JointId(1), 4.0, 2).is_err());

        // Verify InstanceNode config_id JSON serialization round-trip.
        let inst_json = serde_json::to_string(&final_rev.scene.instances[&InstanceId(2)])?;
        let decoded_inst: InstanceNode = serde_json::from_str(&inst_json)?;
        assert_eq!(decoded_inst.config_id, Some(ConfigId(202)));

        // 2. Prismatic joint translating +25 mm (0.025 m) along +X.
        let mut pris_scene = make_stub_scene(Se3::identity(), true, Se3::identity(), false)?;
        pris_scene.add_joint(KinematicJoint {
            id: JointId(2),
            name: "SlideX".to_string(),
            parent: InstanceId(1),
            child: InstanceId(2),
            origin_local_mm: [0.0, 0.0, 0.0],
            axis_local: [1.0, 0.0, 0.0],
            kind: KinematicJointKind::Prismatic {
                lower: 0.0,
                upper: 0.05,
                effort: 50.0,
                velocity: 1.0,
            },
        });
        let pris_out = solve_kinematic_joint_driver(&pris_scene, JointId(2), 0.025, 5)?;
        assert_eq!(pris_out.steps.len(), 5);
        let final_pris = &pris_out.steps[4];
        assert!(final_pris.report.converged);
        assert!(final_pris.report.residual_norm < 1e-7);
        let pb = final_pris.scene.instances[&InstanceId(2)]
            .local_se3
            .apply_point([0.0, 0.0, 0.0]);
        assert!((pb[0] - 25.0).abs() < 1e-6);
        assert!(pb[1].abs() < 1e-6 && pb[2].abs() < 1e-6);
        Ok(())
    }
}
