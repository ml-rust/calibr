//! Rigid-body Incremental Potential Contact (IPC) solver on `SE(3)`.
//!
//! Implements the $C^2$ IPC log-barrier contact potential, $C^1$-smoothed Coulomb friction
//! dissipation potential, curved `SE(3)` Conservative Advancement continuous collision
//! detection (CCD), damped Newton minimization with PSD-projected local Hessians and
//! CCD-clamped backtracking line search, self-locking jam detection, and exportable
//! `calibr-sim` FEA contact reaction loads.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use cadr::brep::{BvhAabb, TriangleBvh};
use calibr_assembly::Se3;
use calibr_sim::NodalLoad;
use serde::{Deserialize, Serialize};

use crate::contact::{
    ContactSceneSpec, ContactShape, ContactTrajectoryStep, RampSlot, StaticColliderSpec, so3_exp,
};
use crate::error::{
    MbdError, add3, cross3, dot3, mul_mat3, mul_mat3_vec3, norm3, normalize3, orthonormal_basis,
    orthonormalize_rot, scale3, solve_dense_linear_system, sub3, transpose3,
};

const RAMP_DECK_THICKNESS_M: f64 = 0.004;
const RAMP_WALL_HEIGHT_M: f64 = 0.025;
const CCD_MAX_ITERS: usize = 64;
const CCD_MIN_ALPHA: f64 = 1e-12;
const NUM_RIM_SAMPLES: usize = 8;

/// Evaluates the $C^2$ IPC log-barrier potential `b(d, d_hat)`.
///
/// Returns `-(d - d_hat)^2 * ln(d / d_hat)` for `0 < d < d_hat`, `0.0` for `d >= d_hat`,
/// and `f64::INFINITY` for `d <= 0.0` (interpenetration).
#[inline]
#[must_use]
pub fn ipc_barrier(d: f64, d_hat: f64) -> f64 {
    if d_hat <= 0.0 || !d.is_finite() || !d_hat.is_finite() {
        return f64::INFINITY;
    }
    if d <= 0.0 {
        return f64::INFINITY;
    }
    if d >= d_hat {
        return 0.0;
    }
    let u = d - d_hat;
    -(u * u) * (d / d_hat).ln()
}

/// Evaluates the exact first derivative `db/dd` of [`ipc_barrier`].
///
/// Returns `0.0` for `d >= d_hat` and negative values for `0 < d < d_hat`
/// (producing repulsive force `-kappa * db/dd > 0`).
#[inline]
#[must_use]
pub fn ipc_barrier_grad(d: f64, d_hat: f64) -> f64 {
    if d_hat <= 0.0 || !d.is_finite() || !d_hat.is_finite() || d <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if d >= d_hat {
        return 0.0;
    }
    let u = d - d_hat;
    -u * (2.0 * (d / d_hat).ln() + u / d)
}

/// Evaluates the exact second derivative `d2b/dd2` of [`ipc_barrier`], clamped non-negative for PSD.
///
/// Returns `0.0` for `d >= d_hat` and strictly positive values for `0 < d < d_hat`.
#[inline]
#[must_use]
pub fn ipc_barrier_hess(d: f64, d_hat: f64) -> f64 {
    if d_hat <= 0.0 || !d.is_finite() || !d_hat.is_finite() || d <= 0.0 {
        return f64::INFINITY;
    }
    if d >= d_hat {
        return 0.0;
    }
    let ratio = d / d_hat;
    let term1 = -2.0 * ratio.ln();
    let term2 = (d_hat - d) * (d_hat + 3.0 * d) / (d * d);
    (term1 + term2).max(0.0)
}

/// Evaluates the $C^2$ smoothed Coulomb friction potential mollifier `f_0(x, eps_v)`.
///
/// For `x >= 0`: returns `-x^3 / (3 * eps_v^2) + x^2 / eps_v + eps_v / 3` when `x < eps_v`,
/// and `x` when `x >= eps_v`. Its derivative with respect to `x` is [`f1`].
#[inline]
#[must_use]
pub fn f0_friction(x: f64, eps_v: f64) -> f64 {
    let x_pos = x.max(0.0);
    if eps_v <= 0.0 {
        return x_pos;
    }
    if x_pos >= eps_v {
        x_pos
    } else {
        let r = x_pos / eps_v;
        eps_v * (-(r * r * r) / 3.0 + r * r + 1.0 / 3.0)
    }
}

/// Evaluates the $C^1$-smoothed Coulomb friction force scaling `f_1(x, eps_v) = df_0/dx`.
///
/// Smoothly transitions from `0` at `x = 0` to `1` for `x >= eps_v`.
#[inline]
#[must_use]
pub fn f1(x: f64, eps_v: f64) -> f64 {
    let x_pos = x.max(0.0);
    if eps_v <= 0.0 {
        return if x_pos > 0.0 { 1.0 } else { 0.0 };
    }
    if x_pos >= eps_v {
        1.0
    } else {
        let r = x_pos / eps_v;
        r * (2.0 - r)
    }
}

/// Evaluates the exact derivative `df_1/dx` of [`f1`].
///
/// Returns `2 * (1 - x / eps_v) / eps_v` for `0 <= x < eps_v` and `0.0` for `x >= eps_v`.
#[inline]
#[must_use]
pub fn f1_deriv(x: f64, eps_v: f64) -> f64 {
    let x_pos = x.max(0.0);
    if eps_v <= 0.0 || x_pos >= eps_v {
        0.0
    } else {
        2.0 * (1.0 - x_pos / eps_v) / eps_v
    }
}

/// Solver parameters for [`simulate_ipc_scene`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IpcConfig {
    /// Time step `h` in seconds (`> 0`).
    pub dt_s: f64,
    /// Number of time steps (`>= 1`).
    pub steps: usize,
    /// Barrier activation distance `d_hat` in meters (`> 0`).
    pub d_hat_m: f64,
    /// Barrier stiffness parameter `kappa` in `N/m` (`> 0`).
    pub barrier_stiffness: f64,
    /// Tangential slip regularization threshold `eps_v` in `m/s` (`> 0`).
    pub eps_v_m_s: f64,
    /// Maximum damped Newton iterations per implicit step (`>= 1`).
    pub max_newton_iters: usize,
    /// Newton step convergence tolerance in meters / radians (`> 0`).
    pub newton_tol: f64,
    /// Maximum backtracking line search halvings per Newton iteration (`>= 1`).
    pub max_line_search_iters: usize,
    /// CCD line-search safety factor in `(0, 1)` (default `0.9`, clamping `alpha <= 0.9 * alpha_toi`).
    pub ccd_safety_factor: f64,
    /// Impact normal speed threshold (`m/s`) below which elastic restitution is suppressed.
    pub restitution_velocity_threshold_m_s: f64,
    /// Speed threshold (`m/s`) below which a body in contact is counted as statically stalled.
    pub jam_speed_threshold_m_s: f64,
    /// Continuous stall duration (`s`) required to flag a body in `jammed_body_ids`.
    pub jam_stall_duration_s: f64,
    /// Trajectory snapshot stride in steps (`>= 1`).
    pub record_stride: usize,
}

impl Default for IpcConfig {
    fn default() -> Self {
        Self {
            dt_s: 1e-3,
            steps: 500,
            d_hat_m: 1e-4,
            barrier_stiffness: 1e5,
            eps_v_m_s: 1e-4,
            max_newton_iters: 50,
            newton_tol: 1e-8,
            max_line_search_iters: 24,
            ccd_safety_factor: 0.9,
            restitution_velocity_threshold_m_s: 0.05,
            jam_speed_threshold_m_s: 1e-3,
            jam_stall_duration_s: 0.2,
            record_stride: 1,
        }
    }
}

/// Exact IPC barrier and friction contact reaction load exportable to `calibr-sim` FEA.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IpcReactionLoad {
    /// Dynamic rigid-body identifier.
    pub body_id: usize,
    /// Simulation timestamp in seconds.
    pub time_s: f64,
    /// Contact point in world meters.
    pub contact_point_m: [f64; 3],
    /// Outward unit contact normal pointing onto the dynamic body.
    pub normal: [f64; 3],
    /// World-frame contact reaction force vector `[Fx, Fy, Fz]` in Newtons.
    pub force_n: [f64; 3],
}

impl IpcReactionLoad {
    /// Exports this contact reaction force directly as a `calibr-sim` 3-DOF [`NodalLoad`] in Newtons.
    #[must_use]
    pub const fn to_sim_nodal_load(&self, node: usize) -> NodalLoad {
        NodalLoad {
            node,
            force_n: self.force_n,
        }
    }
}

/// Complete rigid-body IPC simulation result returned by [`simulate_ipc_scene`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IpcSimResult {
    /// Recorded trajectory snapshots.
    pub trajectory: Vec<ContactTrajectoryStep>,
    /// Final world center-of-mass position in meters per body ID.
    pub final_positions_m: BTreeMap<usize, [f64; 3]>,
    /// Final catch bin name per body ID (`None` if outside all configured bins).
    pub final_bins: BTreeMap<usize, Option<String>>,
    /// Exact barrier and friction reaction loads at recorded steps.
    pub reaction_loads: Vec<IpcReactionLoad>,
    /// Sorted body IDs flagged as statically jammed (self-locked).
    pub jammed_body_ids: BTreeSet<usize>,
    /// Maximum continuous stall duration recorded per jammed body, in seconds.
    pub stall_duration_s: BTreeMap<usize, f64>,
    /// Minimum separation distance observed across all steps and contacts, in meters.
    pub min_distance_m: f64,
    /// Total damped Newton iterations executed across the simulation.
    pub total_newton_iters: usize,
    /// Total CCD line-search clamps (`alpha_toi < 1`) executed across the simulation.
    pub total_ccd_clamps: usize,
}

#[derive(Clone, Copy)]
enum DynShape {
    Sphere { radius_m: f64 },
    CylinderDisk { radius_m: f64, half_h_m: f64 },
}

impl DynShape {
    #[inline]
    fn bounding_radius(self) -> f64 {
        match self {
            Self::Sphere { radius_m } => radius_m,
            Self::CylinderDisk { radius_m, half_h_m } => radius_m.hypot(half_h_m),
        }
    }

    #[inline]
    fn rotational_excursion_radius(self) -> f64 {
        match self {
            Self::Sphere { .. } => 0.0,
            Self::CylinderDisk { radius_m, half_h_m } => radius_m.hypot(half_h_m),
        }
    }

    #[inline]
    fn rolling_radius(self) -> f64 {
        match self {
            Self::Sphere { radius_m } | Self::CylinderDisk { radius_m, .. } => radius_m,
        }
    }

    fn from_contact_shape(shape: &ContactShape, label: &str) -> Result<Self, MbdError> {
        match *shape {
            ContactShape::Sphere { radius_m } => {
                if !radius_m.is_finite() || radius_m <= 0.0 {
                    return Err(MbdError::InvalidParameter(format!(
                        "{label}: Sphere radius_m must be finite and > 0"
                    )));
                }
                Ok(Self::Sphere { radius_m })
            }
            ContactShape::CylinderDisk {
                radius_m,
                thickness_m,
            } => {
                if !radius_m.is_finite()
                    || radius_m <= 0.0
                    || !thickness_m.is_finite()
                    || thickness_m <= 0.0
                {
                    return Err(MbdError::InvalidParameter(format!(
                        "{label}: CylinderDisk radius_m and thickness_m must be finite and > 0"
                    )));
                }
                Ok(Self::CylinderDisk {
                    radius_m,
                    half_h_m: 0.5 * thickness_m,
                })
            }
            _ => Err(MbdError::InvalidParameter(format!(
                "{label}: dynamic body must use Sphere or CylinderDisk"
            ))),
        }
    }
}

struct PreparedMesh {
    positions_m: Vec<[f64; 3]>,
    triangles: Vec<[usize; 3]>,
    normals: Vec<[f64; 3]>,
    bvh: TriangleBvh,
}

enum PreparedObstacle {
    Plane {
        origin_m: [f64; 3],
        normal: [f64; 3],
    },
    SlottedRamp {
        origin_m: [f64; 3],
        tangent: [f64; 3],
        normal: [f64; 3],
        lateral: [f64; 3],
        length_m: f64,
        width_m: f64,
        slots: Vec<RampSlot>,
    },
    TriMesh(PreparedMesh),
}

impl PreparedObstacle {
    fn from_contact_shape(shape: &ContactShape, label: &str) -> Result<Self, MbdError> {
        match shape {
            ContactShape::StaticPlane { origin_m, normal } => Ok(Self::Plane {
                origin_m: *origin_m,
                normal: normalize3(*normal, "StaticPlane normal")?,
            }),
            ContactShape::StaticSlottedRamp {
                origin_m,
                tangent,
                normal,
                lateral,
                length_m,
                width_m,
                slots,
            } => {
                if !length_m.is_finite()
                    || *length_m <= 0.0
                    || !width_m.is_finite()
                    || *width_m <= 0.0
                {
                    return Err(MbdError::InvalidParameter(format!(
                        "{label}: StaticSlottedRamp length_m and width_m must be finite and > 0"
                    )));
                }
                Ok(Self::SlottedRamp {
                    origin_m: *origin_m,
                    tangent: normalize3(*tangent, "StaticSlottedRamp tangent")?,
                    normal: normalize3(*normal, "StaticSlottedRamp normal")?,
                    lateral: normalize3(*lateral, "StaticSlottedRamp lateral")?,
                    length_m: *length_m,
                    width_m: *width_m,
                    slots: slots.clone(),
                })
            }
            ContactShape::StaticTriMesh {
                positions_m,
                triangles,
            } => {
                let mut normals = Vec::with_capacity(triangles.len());
                for &[i0, i1, i2] in triangles {
                    if i0 >= positions_m.len() || i1 >= positions_m.len() || i2 >= positions_m.len()
                    {
                        return Err(MbdError::InvalidParameter(format!(
                            "{label}: StaticTriMesh contains out-of-bounds triangle index"
                        )));
                    }
                    let e1 = sub3(positions_m[i1], positions_m[i0]);
                    let e2 = sub3(positions_m[i2], positions_m[i0]);
                    let raw_n = cross3(e1, e2);
                    let len = norm3(raw_n);
                    let n = if len > 1e-15 {
                        scale3(raw_n, len.recip())
                    } else {
                        [0.0, 0.0, 1.0]
                    };
                    normals.push(n);
                }
                let bvh = TriangleBvh::from_mesh(positions_m, triangles);
                Ok(Self::TriMesh(PreparedMesh {
                    positions_m: positions_m.clone(),
                    triangles: triangles.clone(),
                    normals,
                    bvh,
                }))
            }
            _ => Err(MbdError::InvalidParameter(format!(
                "{label}: obstacle must be StaticPlane, StaticSlottedRamp, or StaticTriMesh"
            ))),
        }
    }
}

struct IpcStatic {
    obstacle: PreparedObstacle,
    mu_static: f64,
    restitution: f64,
}

#[derive(Clone)]
struct IpcBody {
    id: usize,
    shape: DynShape,
    mass_kg: f64,
    inertia_body: [f64; 3],
    pos: [f64; 3],
    rot: [[f64; 3]; 3],
    vel: [f64; 3],
    omega: [f64; 3],
    mu_static: f64,
    restitution: f64,
}

impl IpcBody {
    #[inline]
    fn inertia_world(&self, rot: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let rt = transpose3(rot);
        let d = self.inertia_body;
        let scaled = [
            [rot[0][0] * d[0], rot[0][1] * d[1], rot[0][2] * d[2]],
            [rot[1][0] * d[0], rot[1][1] * d[1], rot[1][2] * d[2]],
            [rot[2][0] * d[0], rot[2][1] * d[1], rot[2][2] * d[2]],
        ];
        mul_mat3(&scaled, &rt)
    }
}

/// Evaluates the exact `SO(3)` logarithm map `log(R)` returning the world-frame rotation vector.
fn so3_log(r: &[[f64; 3]; 3]) -> [f64; 3] {
    let trace = r[0][0] + r[1][1] + r[2][2];
    let cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0);
    let theta = cos_theta.acos();
    let w = [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]];

    if theta < 1e-7 {
        let factor = 0.5 * (1.0 + theta * theta / 6.0);
        scale3(w, factor)
    } else if theta < PI - 1e-5 {
        let factor = 0.5 * theta / theta.sin();
        scale3(w, factor)
    } else {
        // Near 180 deg rotation: extract unit axis from diagonal of (R + I) / 2.
        let mut ax = [
            ((r[0][0] + 1.0) * 0.5).max(0.0).sqrt(),
            ((r[1][1] + 1.0) * 0.5).max(0.0).sqrt(),
            ((r[2][2] + 1.0) * 0.5).max(0.0).sqrt(),
        ];
        if r[0][1] < 0.0 && ax[0] >= ax[1] && ax[0] >= ax[2] {
            ax[1] = -ax[1];
        }
        if r[0][2] < 0.0 && ax[0] >= ax[1] && ax[0] >= ax[2] {
            ax[2] = -ax[2];
        }
        let len = norm3(ax);
        if len > 1e-12 {
            scale3(ax, theta / len)
        } else {
            [theta, 0.0, 0.0]
        }
    }
}

#[inline]
fn shape_support_along_neg_dir(shape: DynShape, rot: &[[f64; 3]; 3], dir: [f64; 3]) -> f64 {
    match shape {
        DynShape::Sphere { radius_m } => radius_m,
        DynShape::CylinderDisk { radius_m, half_h_m } => {
            let axis = [rot[0][2], rot[1][2], rot[2][2]];
            let c = dot3(axis, dir).abs().min(1.0);
            let s = (1.0 - c * c).max(0.0).sqrt();
            half_h_m * c + radius_m * s
        }
    }
}

fn cylinder_local_rim_samples(radius_m: f64, half_h_m: f64) -> Vec<[f64; 3]> {
    let mut pts = Vec::with_capacity(NUM_RIM_SAMPLES * 2);
    for &z_sign in &[-1.0_f64, 1.0_f64] {
        let z = z_sign * half_h_m;
        for k in 0..NUM_RIM_SAMPLES {
            let angle = (2.0 * PI * (k as f64)) / (NUM_RIM_SAMPLES as f64);
            pts.push([radius_m * angle.cos(), radius_m * angle.sin(), z]);
        }
    }
    pts
}

fn closest_point_on_triangle(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return add3(a, scale3(ab, v));
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return add3(a, scale3(ac, w));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return add3(b, scale3(sub3(c, b), w));
    }

    let denom = (va + vb + vc).recip();
    let v = vb * denom;
    let w = vc * denom;
    add3(a, add3(scale3(ab, v), scale3(ac, w)))
}

fn closest_point_on_cylinder_world(
    pos: [f64; 3],
    rot: &[[f64; 3]; 3],
    radius_m: f64,
    half_h_m: f64,
    query: [f64; 3],
) -> [f64; 3] {
    let rel = sub3(query, pos);
    let local = mul_mat3_vec3(&transpose3(rot), rel);
    let z_clamped = local[2].clamp(-half_h_m, half_h_m);
    let r = local[0].hypot(local[1]);
    let (x_c, y_c) = if r > radius_m && r > 1e-15 {
        (local[0] * radius_m / r, local[1] * radius_m / r)
    } else {
        (local[0], local[1])
    };
    add3(pos, mul_mat3_vec3(rot, [x_c, y_c, z_clamped]))
}

/// Evaluates the minimum separation distance and separating unit normal (pointing from obstacle
/// to body) between a dynamic shape at `(pos, rot)` and a prepared static obstacle.
fn min_distance_to_obstacle(
    shape: DynShape,
    pos: [f64; 3],
    rot: &[[f64; 3]; 3],
    obstacle: &PreparedObstacle,
) -> (f64, [f64; 3]) {
    match obstacle {
        PreparedObstacle::Plane { origin_m, normal } => {
            let support = shape_support_along_neg_dir(shape, rot, *normal);
            let d = dot3(sub3(pos, *origin_m), *normal) - support;
            (d, *normal)
        }
        PreparedObstacle::SlottedRamp {
            origin_m,
            tangent,
            normal,
            lateral,
            length_m,
            width_m,
            slots,
        } => {
            let rel = sub3(pos, *origin_m);
            let s = dot3(rel, *tangent);
            let y = dot3(rel, *lateral);
            let z = dot3(rel, *normal);
            let r_bound = shape.bounding_radius();
            let mut best_d = f64::INFINITY;
            let mut best_n = *normal;

            // 1. Deck distance (when laterally/longitudinally over solid deck, not inside open slot).
            if s >= -r_bound
                && s <= *length_m + r_bound
                && y.abs() <= 0.5 * *width_m + r_bound
                && z > -RAMP_DECK_THICKNESS_M
            {
                let fits_slot = slots.iter().any(|sl| {
                    s > sl.start_m && s < sl.end_m && y.abs() + r_bound < 0.5 * sl.opening_width_m
                });
                if !fits_slot {
                    let support = shape_support_along_neg_dir(shape, rot, *normal);
                    let d_deck = z - support;
                    if d_deck < best_d {
                        best_d = d_deck;
                        best_n = *normal;
                    }
                }
            }

            // 2. Side guide rails at lateral = +-width_m / 2.
            if s >= -r_bound
                && s <= *length_m + r_bound
                && z >= -0.001 - r_bound
                && z <= RAMP_WALL_HEIGHT_M + r_bound
            {
                let half_w = 0.5 * *width_m;
                let r_lat = shape.rolling_radius();
                let d_pos = half_w - (y + r_lat);
                if d_pos < best_d {
                    best_d = d_pos;
                    best_n = scale3(*lateral, -1.0);
                }
                let d_neg = half_w - (-y + r_lat);
                if d_neg < best_d {
                    best_d = d_neg;
                    best_n = *lateral;
                }
            }

            (best_d, best_n)
        }
        PreparedObstacle::TriMesh(mesh) => {
            if mesh.bvh.is_empty() {
                return (f64::INFINITY, [0.0, 0.0, 1.0]);
            }
            let r = shape.bounding_radius();
            let query = BvhAabb {
                min: [pos[0] - r, pos[1] - r, pos[2] - r],
                max: [pos[0] + r, pos[1] + r, pos[2] + r],
            }
            .expanded(1.0);
            min_distance_to_mesh_candidates(shape, pos, rot, mesh, &mesh.bvh.aabb_query(&query))
        }
    }
}

fn min_distance_to_mesh_candidates(
    shape: DynShape,
    pos: [f64; 3],
    rot: &[[f64; 3]; 3],
    mesh: &PreparedMesh,
    tri_indices: &[usize],
) -> (f64, [f64; 3]) {
    let mut best_d = f64::INFINITY;
    let mut best_n = [0.0, 0.0, 1.0];

    match shape {
        DynShape::Sphere { radius_m } => {
            for &ti in tri_indices {
                let [i0, i1, i2] = mesh.triangles[ti];
                let q = closest_point_on_triangle(
                    pos,
                    mesh.positions_m[i0],
                    mesh.positions_m[i1],
                    mesh.positions_m[i2],
                );
                let diff = sub3(pos, q);
                let dist = norm3(diff);
                let d = dist - radius_m;
                if d < best_d {
                    best_d = d;
                    best_n = if dist > 1e-12 {
                        scale3(diff, dist.recip())
                    } else {
                        mesh.normals[ti]
                    };
                }
            }
        }
        DynShape::CylinderDisk { radius_m, half_h_m } => {
            let rim_local = cylinder_local_rim_samples(radius_m, half_h_m);
            let rim_world: Vec<[f64; 3]> = rim_local
                .iter()
                .map(|&rl| add3(pos, mul_mat3_vec3(rot, rl)))
                .collect();

            for &ti in tri_indices {
                let [i0, i1, i2] = mesh.triangles[ti];
                let v0 = mesh.positions_m[i0];
                let v1 = mesh.positions_m[i1];
                let v2 = mesh.positions_m[i2];
                let tri_n = mesh.normals[ti];

                // Check all rim sample points against triangle.
                for &p in &rim_world {
                    let q = closest_point_on_triangle(p, v0, v1, v2);
                    let diff = sub3(p, q);
                    let d = norm3(diff);
                    if d < best_d {
                        best_d = d;
                        best_n = if d > 1e-12 {
                            scale3(diff, d.recip())
                        } else {
                            tri_n
                        };
                    }
                }

                // Also check closest point on triangle to body center projected onto cylinder.
                let q_c = closest_point_on_triangle(pos, v0, v1, v2);
                let p_cyl = closest_point_on_cylinder_world(pos, rot, radius_m, half_h_m, q_c);
                let q_tri = closest_point_on_triangle(p_cyl, v0, v1, v2);
                let diff = sub3(p_cyl, q_tri);
                let d = norm3(diff);
                if d < best_d {
                    best_d = d;
                    best_n = if d > 1e-12 {
                        scale3(diff, d.recip())
                    } else {
                        tri_n
                    };
                }
            }
        }
    }

    (best_d, best_n)
}

/// Computes the conservative advancement time-of-impact fraction `alpha_toi` in `(0, 1]`
/// for a moving rigid body on a curved `SE(3)` trajectory against a prepared static obstacle.
fn compute_se3_toi_prepared(
    shape: DynShape,
    pos0_m: [f64; 3],
    rot0: &[[f64; 3]; 3],
    delta_pos_m: [f64; 3],
    delta_rotvec_rad: [f64; 3],
    obstacle: &PreparedObstacle,
) -> f64 {
    let omega_mag = norm3(delta_rotvec_rad);
    let r_rot = shape.rotational_excursion_radius();
    let rot_excursion = r_rot * omega_mag;

    // Pre-query swept BVH once for triangle meshes.
    let swept_tris: Option<Vec<usize>> = match obstacle {
        PreparedObstacle::TriMesh(mesh) => {
            if mesh.bvh.is_empty() {
                return 1.0;
            }
            let r = shape.bounding_radius() + rot_excursion;
            let p1 = add3(pos0_m, delta_pos_m);
            let query = BvhAabb {
                min: [
                    pos0_m[0].min(p1[0]) - r,
                    pos0_m[1].min(p1[1]) - r,
                    pos0_m[2].min(p1[2]) - r,
                ],
                max: [
                    pos0_m[0].max(p1[0]) + r,
                    pos0_m[1].max(p1[1]) + r,
                    pos0_m[2].max(p1[2]) + r,
                ],
            }
            .expanded(1e-4);
            let tris = mesh.bvh.aabb_query(&query);
            if tris.is_empty() {
                return 1.0;
            }
            Some(tris)
        }
        _ => None,
    };

    let eval_dist = |t: f64| -> (f64, [f64; 3]) {
        let pos_t = add3(pos0_m, scale3(delta_pos_m, t));
        let rot_t = if omega_mag > 1e-15 {
            mul_mat3(&so3_exp(scale3(delta_rotvec_rad, t)), rot0)
        } else {
            *rot0
        };
        if let (PreparedObstacle::TriMesh(mesh), Some(tris)) = (obstacle, swept_tris.as_ref()) {
            min_distance_to_mesh_candidates(shape, pos_t, &rot_t, mesh, tris)
        } else {
            min_distance_to_obstacle(shape, pos_t, &rot_t, obstacle)
        }
    };

    let (d0, _) = eval_dist(0.0);
    if !d0.is_finite() {
        return 1.0;
    }
    if d0 <= 0.0 {
        return CCD_MIN_ALPHA;
    }

    let d_tol = (1e-9_f64).min(0.01 * d0);
    let mut t = 0.0_f64;

    for _ in 0..CCD_MAX_ITERS {
        let (d, n) = eval_dist(t);
        if !d.is_finite() {
            return 1.0;
        }
        if d <= d_tol {
            return t.clamp(CCD_MIN_ALPHA, 1.0);
        }
        // Conservative upper bound on closing rate `-dd/dt` along curved SE(3) motion:
        // linear approach `-dot(dx, n)` plus rotational arc excursion `r_max * ||dtheta||`.
        let v_close = -dot3(delta_pos_m, n) + rot_excursion;
        if v_close <= 1e-12 {
            // Check whether endpoint is still strictly separated (for non-planar/ramp obstacles).
            if matches!(obstacle, PreparedObstacle::Plane { .. }) {
                return 1.0;
            }
            let (d_end, _) = eval_dist(1.0);
            if d_end > d_tol {
                return 1.0;
            }
            // Fallback to full translational speed bound if normal rotated near an edge/slot.
            let v_bound = norm3(delta_pos_m) + rot_excursion;
            if v_bound <= 1e-12 {
                return 1.0;
            }
            let dt_step = d / v_bound;
            if t + dt_step >= 1.0 {
                return 1.0;
            }
            t += dt_step;
            continue;
        }
        let dt_step = d / v_close;
        if t + dt_step >= 1.0 {
            return 1.0;
        }
        t += dt_step;
    }

    t.clamp(CCD_MIN_ALPHA, 1.0)
}

/// Computes the curved `SE(3)` Conservative Advancement time-of-impact fraction `alpha_toi`
/// in `(0, 1]` for a moving `Sphere` or `CylinderDisk` against a static obstacle
/// (`StaticPlane`, `StaticSlottedRamp`, or `StaticTriMesh`).
///
/// Accounts for both translational displacement `delta_pos_m` and rotational arc excursion
/// `r_max * ||delta_rotvec_rad||`, guaranteeing zero tunneling even for thin bodies
/// moving at high velocity relative to thin obstacles or slots.
pub fn compute_se3_toi(
    shape: &ContactShape,
    pos0_m: [f64; 3],
    rot0: [[f64; 3]; 3],
    delta_pos_m: [f64; 3],
    delta_rotvec_rad: [f64; 3],
    obstacle: &ContactShape,
) -> Result<f64, MbdError> {
    let dyn_shape = DynShape::from_contact_shape(shape, "compute_se3_toi shape")?;
    let prep_obs = PreparedObstacle::from_contact_shape(obstacle, "compute_se3_toi obstacle")?;
    Ok(compute_se3_toi_prepared(
        dyn_shape,
        pos0_m,
        &rot0,
        delta_pos_m,
        delta_rotvec_rad,
        &prep_obs,
    ))
}

/// Computes conservative advancement TOI between two moving dynamic bodies.
#[allow(clippy::too_many_arguments)]
fn compute_pair_se3_toi(
    a: &IpcBody,
    b: &IpcBody,
    pos_a0: [f64; 3],
    pos_b0: [f64; 3],
    dpos_a: [f64; 3],
    drot_a: [f64; 3],
    dpos_b: [f64; 3],
    drot_b: [f64; 3],
) -> f64 {
    let r_sum = a.shape.bounding_radius() + b.shape.bounding_radius();
    let d_rel = sub3(dpos_a, dpos_b);
    let rot_exc = a.shape.rotational_excursion_radius() * norm3(drot_a)
        + b.shape.rotational_excursion_radius() * norm3(drot_b);

    let mut t = 0.0_f64;
    for _ in 0..CCD_MAX_ITERS {
        let pa = add3(pos_a0, scale3(dpos_a, t));
        let pb = add3(pos_b0, scale3(dpos_b, t));
        let diff = sub3(pa, pb);
        let dist = norm3(diff);
        let d = dist - r_sum;
        if d <= 1e-9 {
            return t.clamp(CCD_MIN_ALPHA, 1.0);
        }
        let n = if dist > 1e-12 {
            scale3(diff, dist.recip())
        } else {
            [0.0, 0.0, 1.0]
        };
        let v_close = -dot3(d_rel, n) + rot_exc;
        if v_close <= 1e-12 {
            return 1.0;
        }
        let dt_step = d / v_close;
        if t + dt_step >= 1.0 {
            return 1.0;
        }
        t += dt_step;
    }
    t.clamp(CCD_MIN_ALPHA, 1.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct IpcContactId {
    body_a: usize,
    other_is_static: bool,
    other_idx: usize,
    feature: u32,
}

#[derive(Clone)]
struct ActiveContact {
    id: IpcContactId,
    body_a: usize,
    body_b: Option<usize>,
    /// Contact point on body A in body-A local coordinates.
    r_local_a: [f64; 3],
    /// Contact point on body B in body-B local coordinates (when `body_b.is_some()`).
    r_local_b: [f64; 3],
    /// Reference point on static obstacle (for plane/ramp/mesh distance evaluation).
    obstacle_point: [f64; 3],
    /// Outward unit contact normal pointing onto body A.
    normal: [f64; 3],
    /// Orthonormal tangent basis vectors `(t1, t2)`.
    t1: [f64; 3],
    t2: [f64; 3],
    /// True when body A is a sphere (normal distance independent of rotation).
    sphere_a: bool,
    /// True when body B is a sphere.
    sphere_b: bool,
    /// Sphere radius offset for sphere contacts (`0` for cylinder rim points).
    radius_offset: f64,
    /// Combined static Coulomb friction coefficient.
    mu: f64,
    /// Combined coefficient of restitution.
    restitution: f64,
    /// Lagged normal barrier force magnitude `lambda_k >= 0` in Newtons.
    lambda_n: f64,
}

impl ActiveContact {
    /// Evaluates the signed separation distance `d(q)` at candidate poses `(pos, rot)`.
    #[inline]
    fn distance(&self, pos: &[[f64; 3]], rot: &[[[f64; 3]; 3]]) -> f64 {
        if let Some(ib) = self.body_b {
            let pa = if self.sphere_a {
                pos[self.body_a]
            } else {
                add3(
                    pos[self.body_a],
                    mul_mat3_vec3(&rot[self.body_a], self.r_local_a),
                )
            };
            let pb = if self.sphere_b {
                pos[ib]
            } else {
                add3(pos[ib], mul_mat3_vec3(&rot[ib], self.r_local_b))
            };
            dot3(sub3(pa, pb), self.normal) - self.radius_offset
        } else {
            let pa = if self.sphere_a {
                pos[self.body_a]
            } else {
                add3(
                    pos[self.body_a],
                    mul_mat3_vec3(&rot[self.body_a], self.r_local_a),
                )
            };
            dot3(sub3(pa, self.obstacle_point), self.normal) - self.radius_offset
        }
    }

    /// Evaluates the contact point world position on body A at `(pos, rot)`.
    #[inline]
    fn world_point_a(&self, pos: &[[f64; 3]], rot: &[[[f64; 3]; 3]]) -> [f64; 3] {
        if self.sphere_a {
            sub3(pos[self.body_a], scale3(self.normal, self.radius_offset))
        } else {
            add3(
                pos[self.body_a],
                mul_mat3_vec3(&rot[self.body_a], self.r_local_a),
            )
        }
    }

    /// Evaluates the 2D tangential slip displacement `u` over the step `[q^n -> q]`.
    #[inline]
    fn tangential_slip(
        &self,
        pos_cur: &[[f64; 3]],
        rot_cur: &[[[f64; 3]; 3]],
        pos_prev: &[[f64; 3]],
        rot_prev: &[[[f64; 3]; 3]],
    ) -> [f64; 2] {
        let pa_cur = add3(
            pos_cur[self.body_a],
            mul_mat3_vec3(&rot_cur[self.body_a], self.r_local_a),
        );
        let pa_prev = add3(
            pos_prev[self.body_a],
            mul_mat3_vec3(&rot_prev[self.body_a], self.r_local_a),
        );
        let mut dp = sub3(pa_cur, pa_prev);
        if let Some(ib) = self.body_b {
            let pb_cur = add3(pos_cur[ib], mul_mat3_vec3(&rot_cur[ib], self.r_local_b));
            let pb_prev = add3(pos_prev[ib], mul_mat3_vec3(&rot_prev[ib], self.r_local_b));
            dp = sub3(dp, sub3(pb_cur, pb_prev));
        }
        [dot3(dp, self.t1), dot3(dp, self.t2)]
    }
}

/// Builds the candidate contact set for all bodies within an inflated proximity envelope
/// around `(pos, rot)` so barrier activation is smooth throughout the Newton solve.
fn build_candidate_contacts(
    bodies: &[IpcBody],
    pos: &[[f64; 3]],
    rot: &[[[f64; 3]; 3]],
    statics: &[IpcStatic],
    envelope_m: f64,
    prev_lambdas: &BTreeMap<IpcContactId, f64>,
) -> Vec<ActiveContact> {
    let mut contacts = Vec::new();

    for (bi, body) in bodies.iter().enumerate() {
        let p_b = pos[bi];
        let r_b = &rot[bi];
        let rt_b = transpose3(r_b);

        for (si, sc) in statics.iter().enumerate() {
            let mu = (body.mu_static * sc.mu_static).sqrt();
            let restitution = body.restitution.max(sc.restitution);

            match &sc.obstacle {
                PreparedObstacle::Plane { origin_m, normal } => {
                    let (t1, t2) = orthonormal_basis(*normal);
                    match body.shape {
                        DynShape::Sphere { radius_m } => {
                            let d = dot3(sub3(p_b, *origin_m), *normal) - radius_m;
                            if d <= envelope_m {
                                let id = IpcContactId {
                                    body_a: bi,
                                    other_is_static: true,
                                    other_idx: si,
                                    feature: 0,
                                };
                                let r_world = scale3(*normal, -radius_m);
                                let r_local_a = mul_mat3_vec3(&rt_b, r_world);
                                contacts.push(ActiveContact {
                                    id,
                                    body_a: bi,
                                    body_b: None,
                                    r_local_a,
                                    r_local_b: [0.0; 3],
                                    obstacle_point: *origin_m,
                                    normal: *normal,
                                    t1,
                                    t2,
                                    sphere_a: true,
                                    sphere_b: false,
                                    radius_offset: radius_m,
                                    mu,
                                    restitution,
                                    lambda_n: prev_lambdas.get(&id).copied().unwrap_or(0.0),
                                });
                            }
                        }
                        DynShape::CylinderDisk { radius_m, half_h_m } => {
                            let rim = cylinder_local_rim_samples(radius_m, half_h_m);
                            for (k, r_local) in rim.into_iter().enumerate() {
                                let pt = add3(p_b, mul_mat3_vec3(r_b, r_local));
                                let d = dot3(sub3(pt, *origin_m), *normal);
                                if d <= envelope_m {
                                    let id = IpcContactId {
                                        body_a: bi,
                                        other_is_static: true,
                                        other_idx: si,
                                        feature: k as u32,
                                    };
                                    contacts.push(ActiveContact {
                                        id,
                                        body_a: bi,
                                        body_b: None,
                                        r_local_a: r_local,
                                        r_local_b: [0.0; 3],
                                        obstacle_point: *origin_m,
                                        normal: *normal,
                                        t1,
                                        t2,
                                        sphere_a: false,
                                        sphere_b: false,
                                        radius_offset: 0.0,
                                        mu,
                                        restitution,
                                        lambda_n: prev_lambdas.get(&id).copied().unwrap_or(0.0),
                                    });
                                }
                            }
                        }
                    }
                }
                PreparedObstacle::SlottedRamp {
                    origin_m,
                    tangent,
                    normal,
                    lateral,
                    length_m,
                    width_m,
                    slots,
                } => {
                    let rel = sub3(p_b, *origin_m);
                    let s_c = dot3(rel, *tangent);
                    let y_c = dot3(rel, *lateral);
                    let z_c = dot3(rel, *normal);
                    let r_bound = body.shape.bounding_radius();
                    if s_c < -r_bound - envelope_m
                        || s_c > *length_m + r_bound + envelope_m
                        || y_c.abs() > 0.5 * *width_m + r_bound + envelope_m
                        || z_c < -RAMP_DECK_THICKNESS_M
                    {
                        continue;
                    }
                    let (t1, t2) = orthonormal_basis(*normal);

                    // 1. Deck points outside slots.
                    match body.shape {
                        DynShape::Sphere { radius_m } => {
                            let pt = sub3(p_b, scale3(*normal, radius_m));
                            let r_pt = sub3(pt, *origin_m);
                            let s_pt = dot3(r_pt, *tangent);
                            let y_pt = dot3(r_pt, *lateral);
                            let d = dot3(r_pt, *normal);
                            let in_slot = slots.iter().any(|sl| {
                                s_pt > sl.start_m
                                    && s_pt < sl.end_m
                                    && y_pt.abs() < 0.5 * sl.opening_width_m
                            });
                            if !in_slot
                                && s_pt >= 0.0
                                && s_pt <= *length_m
                                && y_pt.abs() <= 0.5 * *width_m
                                && d <= envelope_m
                            {
                                let id = IpcContactId {
                                    body_a: bi,
                                    other_is_static: true,
                                    other_idx: si,
                                    feature: 0,
                                };
                                let r_local_a = mul_mat3_vec3(&rt_b, scale3(*normal, -radius_m));
                                contacts.push(ActiveContact {
                                    id,
                                    body_a: bi,
                                    body_b: None,
                                    r_local_a,
                                    r_local_b: [0.0; 3],
                                    obstacle_point: *origin_m,
                                    normal: *normal,
                                    t1,
                                    t2,
                                    sphere_a: true,
                                    sphere_b: false,
                                    radius_offset: radius_m,
                                    mu,
                                    restitution,
                                    lambda_n: prev_lambdas.get(&id).copied().unwrap_or(0.0),
                                });
                            }
                        }
                        DynShape::CylinderDisk { radius_m, half_h_m } => {
                            let rim = cylinder_local_rim_samples(radius_m, half_h_m);
                            for (k, r_local) in rim.into_iter().enumerate() {
                                let pt = add3(p_b, mul_mat3_vec3(r_b, r_local));
                                let r_pt = sub3(pt, *origin_m);
                                let s_pt = dot3(r_pt, *tangent);
                                let y_pt = dot3(r_pt, *lateral);
                                let d = dot3(r_pt, *normal);
                                let in_slot = slots.iter().any(|sl| {
                                    s_pt > sl.start_m
                                        && s_pt < sl.end_m
                                        && y_pt.abs() < 0.5 * sl.opening_width_m
                                });
                                if !in_slot
                                    && s_pt >= 0.0
                                    && s_pt <= *length_m
                                    && y_pt.abs() <= 0.5 * *width_m + 0.01
                                    && d <= envelope_m
                                {
                                    let id = IpcContactId {
                                        body_a: bi,
                                        other_is_static: true,
                                        other_idx: si,
                                        feature: k as u32,
                                    };
                                    contacts.push(ActiveContact {
                                        id,
                                        body_a: bi,
                                        body_b: None,
                                        r_local_a: r_local,
                                        r_local_b: [0.0; 3],
                                        obstacle_point: *origin_m,
                                        normal: *normal,
                                        t1,
                                        t2,
                                        sphere_a: false,
                                        sphere_b: false,
                                        radius_offset: 0.0,
                                        mu,
                                        restitution,
                                        lambda_n: prev_lambdas.get(&id).copied().unwrap_or(0.0),
                                    });
                                }
                            }
                        }
                    }

                    // 2. Side guide rails.
                    if (0.0..=*length_m).contains(&s_c)
                        && (-0.001..=RAMP_WALL_HEIGHT_M).contains(&z_c)
                    {
                        let half_w = 0.5 * *width_m;
                        let r_lat = body.shape.rolling_radius();
                        let d_pos = half_w - (y_c + r_lat);
                        if d_pos <= envelope_m {
                            let n_rail = scale3(*lateral, -1.0);
                            let (rt1, rt2) = orthonormal_basis(n_rail);
                            let obs_pt = add3(*origin_m, scale3(*lateral, half_w));
                            let id = IpcContactId {
                                body_a: bi,
                                other_is_static: true,
                                other_idx: si,
                                feature: 100,
                            };
                            let r_local_a = mul_mat3_vec3(&rt_b, scale3(*lateral, r_lat));
                            contacts.push(ActiveContact {
                                id,
                                body_a: bi,
                                body_b: None,
                                r_local_a,
                                r_local_b: [0.0; 3],
                                obstacle_point: obs_pt,
                                normal: n_rail,
                                t1: rt1,
                                t2: rt2,
                                sphere_a: true,
                                sphere_b: false,
                                radius_offset: r_lat,
                                mu,
                                restitution,
                                lambda_n: prev_lambdas.get(&id).copied().unwrap_or(0.0),
                            });
                        }
                        let d_neg = half_w - (-y_c + r_lat);
                        if d_neg <= envelope_m {
                            let n_rail = *lateral;
                            let (rt1, rt2) = orthonormal_basis(n_rail);
                            let obs_pt = sub3(*origin_m, scale3(*lateral, half_w));
                            let id = IpcContactId {
                                body_a: bi,
                                other_is_static: true,
                                other_idx: si,
                                feature: 101,
                            };
                            let r_local_a = mul_mat3_vec3(&rt_b, scale3(*lateral, -r_lat));
                            contacts.push(ActiveContact {
                                id,
                                body_a: bi,
                                body_b: None,
                                r_local_a,
                                r_local_b: [0.0; 3],
                                obstacle_point: obs_pt,
                                normal: n_rail,
                                t1: rt1,
                                t2: rt2,
                                sphere_a: true,
                                sphere_b: false,
                                radius_offset: r_lat,
                                mu,
                                restitution,
                                lambda_n: prev_lambdas.get(&id).copied().unwrap_or(0.0),
                            });
                        }
                    }
                }
                PreparedObstacle::TriMesh(mesh) => {
                    if mesh.bvh.is_empty() {
                        continue;
                    }
                    let r = body.shape.bounding_radius() + envelope_m;
                    let query = BvhAabb {
                        min: [p_b[0] - r, p_b[1] - r, p_b[2] - r],
                        max: [p_b[0] + r, p_b[1] + r, p_b[2] + r],
                    };
                    let tris = mesh.bvh.aabb_query(&query);
                    if tris.is_empty() {
                        continue;
                    }

                    match body.shape {
                        DynShape::Sphere { radius_m } => {
                            let mut best: Option<(f64, [f64; 3], [f64; 3])> = None;
                            for &ti in &tris {
                                let [i0, i1, i2] = mesh.triangles[ti];
                                let q = closest_point_on_triangle(
                                    p_b,
                                    mesh.positions_m[i0],
                                    mesh.positions_m[i1],
                                    mesh.positions_m[i2],
                                );
                                let diff = sub3(p_b, q);
                                let dist = norm3(diff);
                                let d = dist - radius_m;
                                if d <= envelope_m && best.is_none_or(|(bd, _, _)| d < bd) {
                                    let n = if dist > 1e-12 {
                                        scale3(diff, dist.recip())
                                    } else {
                                        mesh.normals[ti]
                                    };
                                    best = Some((d, q, n));
                                }
                            }
                            if let Some((_, q, n)) = best {
                                let (t1, t2) = orthonormal_basis(n);
                                let id = IpcContactId {
                                    body_a: bi,
                                    other_is_static: true,
                                    other_idx: si,
                                    feature: 0,
                                };
                                let r_local_a = mul_mat3_vec3(&rt_b, scale3(n, -radius_m));
                                contacts.push(ActiveContact {
                                    id,
                                    body_a: bi,
                                    body_b: None,
                                    r_local_a,
                                    r_local_b: [0.0; 3],
                                    obstacle_point: q,
                                    normal: n,
                                    t1,
                                    t2,
                                    sphere_a: true,
                                    sphere_b: false,
                                    radius_offset: radius_m,
                                    mu,
                                    restitution,
                                    lambda_n: prev_lambdas.get(&id).copied().unwrap_or(0.0),
                                });
                            }
                        }
                        DynShape::CylinderDisk { radius_m, half_h_m } => {
                            let rim = cylinder_local_rim_samples(radius_m, half_h_m);
                            for (k, r_local) in rim.into_iter().enumerate() {
                                let pt = add3(p_b, mul_mat3_vec3(r_b, r_local));
                                let mut best: Option<(f64, [f64; 3], [f64; 3])> = None;
                                for &ti in &tris {
                                    let [i0, i1, i2] = mesh.triangles[ti];
                                    let q = closest_point_on_triangle(
                                        pt,
                                        mesh.positions_m[i0],
                                        mesh.positions_m[i1],
                                        mesh.positions_m[i2],
                                    );
                                    let diff = sub3(pt, q);
                                    let d = norm3(diff);
                                    if d <= envelope_m && best.is_none_or(|(bd, _, _)| d < bd) {
                                        let n = if d > 1e-12 {
                                            scale3(diff, d.recip())
                                        } else {
                                            mesh.normals[ti]
                                        };
                                        best = Some((d, q, n));
                                    }
                                }
                                if let Some((_, q, n)) = best {
                                    let (t1, t2) = orthonormal_basis(n);
                                    let id = IpcContactId {
                                        body_a: bi,
                                        other_is_static: true,
                                        other_idx: si,
                                        feature: k as u32,
                                    };
                                    contacts.push(ActiveContact {
                                        id,
                                        body_a: bi,
                                        body_b: None,
                                        r_local_a: r_local,
                                        r_local_b: [0.0; 3],
                                        obstacle_point: q,
                                        normal: n,
                                        t1,
                                        t2,
                                        sphere_a: false,
                                        sphere_b: false,
                                        radius_offset: 0.0,
                                        mu,
                                        restitution,
                                        lambda_n: prev_lambdas.get(&id).copied().unwrap_or(0.0),
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Dynamic-dynamic bounding-sphere proximity contacts.
    for ia in 0..bodies.len() {
        for ib in (ia + 1)..bodies.len() {
            let r_sum = bodies[ia].shape.bounding_radius() + bodies[ib].shape.bounding_radius();
            let diff = sub3(pos[ia], pos[ib]);
            let dist = norm3(diff);
            let d = dist - r_sum;
            if d <= envelope_m {
                let n = if dist > 1e-12 {
                    scale3(diff, dist.recip())
                } else {
                    [0.0, 0.0, 1.0]
                };
                let (t1, t2) = orthonormal_basis(n);
                let id = IpcContactId {
                    body_a: ia,
                    other_is_static: false,
                    other_idx: ib,
                    feature: 0,
                };
                let ra = bodies[ia].shape.bounding_radius();
                let rb = bodies[ib].shape.bounding_radius();
                let r_local_a = mul_mat3_vec3(&transpose3(&rot[ia]), scale3(n, -ra));
                let r_local_b = mul_mat3_vec3(&transpose3(&rot[ib]), scale3(n, rb));
                let mu = (bodies[ia].mu_static * bodies[ib].mu_static).sqrt();
                let restitution = bodies[ia].restitution.max(bodies[ib].restitution);
                contacts.push(ActiveContact {
                    id,
                    body_a: ia,
                    body_b: Some(ib),
                    r_local_a,
                    r_local_b,
                    obstacle_point: [0.0; 3],
                    normal: n,
                    t1,
                    t2,
                    sphere_a: true,
                    sphere_b: true,
                    radius_offset: r_sum,
                    mu,
                    restitution,
                    lambda_n: prev_lambdas.get(&id).copied().unwrap_or(0.0),
                });
            }
        }
    }

    contacts
}

#[allow(clippy::too_many_arguments)]
fn eval_incremental_potential(
    bodies: &[IpcBody],
    pos: &[[f64; 3]],
    rot: &[[[f64; 3]; 3]],
    pos_prev: &[[f64; 3]],
    rot_prev: &[[[f64; 3]; 3]],
    x_tilde: &[[f64; 3]],
    r_tilde: &[[[f64; 3]; 3]],
    contacts: &[ActiveContact],
    gravity: [f64; 3],
    config: &IpcConfig,
) -> f64 {
    let h = config.dt_s;
    let h2 = h * h;
    let mut energy = 0.0;

    // 1. Inertial + gravitational potential: 0.5 ||q - q_tilde||_M^2 + h^2 V_ext(q).
    for (i, body) in bodies.iter().enumerate() {
        let dx = sub3(pos[i], x_tilde[i]);
        energy += 0.5 * body.mass_kg * dot3(dx, dx);
        energy -= h2 * body.mass_kg * dot3(gravity, sub3(pos[i], pos_prev[i]));

        let r_err = mul_mat3(&rot[i], &transpose3(&r_tilde[i]));
        let theta_err = so3_log(&r_err);
        let i_w = body.inertia_world(&rot[i]);
        let iw_th = mul_mat3_vec3(&i_w, theta_err);
        energy += 0.5 * dot3(theta_err, iw_th);
    }

    // 2. IPC barrier potential + C^1 Coulomb friction dissipation potential.
    let eps_u = config.eps_v_m_s * h;
    for c in contacts {
        let d = c.distance(pos, rot);
        if d <= 0.0 {
            return f64::INFINITY;
        }
        if d < config.d_hat_m {
            energy += h2 * config.barrier_stiffness * ipc_barrier(d, config.d_hat_m);
        }
        if c.lambda_n > 0.0 && c.mu > 0.0 {
            let u = c.tangential_slip(pos, rot, pos_prev, rot_prev);
            let u_norm = u[0].hypot(u[1]);
            energy += h2 * c.mu * c.lambda_n * f0_friction(u_norm, eps_u);
        }
    }

    energy
}

/// Assembles the global gradient `g` (size `6N`) and PSD-projected Hessian `H` (size `6N x 6N`).
#[allow(clippy::too_many_arguments)]
fn assemble_grad_and_hess(
    bodies: &[IpcBody],
    pos: &[[f64; 3]],
    rot: &[[[f64; 3]; 3]],
    pos_prev: &[[f64; 3]],
    rot_prev: &[[[f64; 3]; 3]],
    x_tilde: &[[f64; 3]],
    r_tilde: &[[[f64; 3]; 3]],
    contacts: &[ActiveContact],
    gravity: [f64; 3],
    config: &IpcConfig,
) -> (Vec<f64>, Vec<f64>) {
    let n_bodies = bodies.len();
    let dim = 6 * n_bodies;
    let mut grad = vec![0.0_f64; dim];
    let mut hess = vec![0.0_f64; dim * dim];

    let h = config.dt_s;
    let h2 = h * h;

    // 1. Inertial + gravity gradient and Hessian.
    for (i, body) in bodies.iter().enumerate() {
        let off = 6 * i;
        let dx = sub3(pos[i], x_tilde[i]);
        let g_lin = sub3(scale3(dx, body.mass_kg), scale3(gravity, h2 * body.mass_kg));
        for a in 0..3 {
            grad[off + a] += g_lin[a];
            hess[(off + a) * dim + (off + a)] += body.mass_kg;
        }

        let r_err = mul_mat3(&rot[i], &transpose3(&r_tilde[i]));
        let theta_err = so3_log(&r_err);
        let i_w = body.inertia_world(&rot[i]);
        let g_rot = mul_mat3_vec3(&i_w, theta_err);
        for a in 0..3 {
            grad[off + 3 + a] += g_rot[a];
            for b in 0..3 {
                hess[(off + 3 + a) * dim + (off + 3 + b)] += i_w[a][b];
            }
        }
    }

    // 2. Contact barrier + C^1 Coulomb friction contributions (PSD-projected local Hessians).
    let eps_u = config.eps_v_m_s * h;
    for c in contacts {
        let d = c.distance(pos, rot);
        let ra_w = mul_mat3_vec3(&rot[c.body_a], c.r_local_a);
        let rb_w = c
            .body_b
            .map_or([0.0; 3], |ib| mul_mat3_vec3(&rot[ib], c.r_local_b));

        // Normal Jacobian row(s).
        let jn_a = if c.sphere_a {
            [c.normal[0], c.normal[1], c.normal[2], 0.0, 0.0, 0.0]
        } else {
            let rxn = cross3(ra_w, c.normal);
            [
                c.normal[0],
                c.normal[1],
                c.normal[2],
                rxn[0],
                rxn[1],
                rxn[2],
            ]
        };
        let jn_b = c.body_b.map(|_| {
            if c.sphere_b {
                [-c.normal[0], -c.normal[1], -c.normal[2], 0.0, 0.0, 0.0]
            } else {
                let rxn = cross3(rb_w, c.normal);
                [
                    -c.normal[0],
                    -c.normal[1],
                    -c.normal[2],
                    -rxn[0],
                    -rxn[1],
                    -rxn[2],
                ]
            }
        });

        // Barrier gradient & PSD Gauss-Newton Hessian.
        if d > 0.0 && d < config.d_hat_m {
            let b_grad = h2 * config.barrier_stiffness * ipc_barrier_grad(d, config.d_hat_m);
            let b_hess = h2 * config.barrier_stiffness * ipc_barrier_hess(d, config.d_hat_m);
            accumulate_rank1_grad_hess(
                &mut grad,
                &mut hess,
                dim,
                c.body_a,
                c.body_b,
                &jn_a,
                jn_b.as_ref(),
                b_grad,
                b_hess,
            );
        }

        // C^1 friction gradient & PSD Hessian.
        if c.lambda_n > 0.0 && c.mu > 0.0 {
            let u = c.tangential_slip(pos, rot, pos_prev, rot_prev);
            let r = u[0].hypot(u[1]);
            let coeff = h2 * c.mu * c.lambda_n;

            let (g_u, h_u) = if r > 1e-12 {
                let f1_val = f1(r, eps_u);
                let f1p_val = f1_deriv(r, eps_u).max(0.0);
                let s1 = (f1_val / r).max(0.0);
                let ux = u[0] / r;
                let uy = u[1] / r;
                let gu = [coeff * s1 * u[0], coeff * s1 * u[1]];
                // PSD tangent Hessian: s1 * (I - u_hat u_hat^T) + f1p * (u_hat u_hat^T)
                let hu = [
                    [
                        coeff * (s1 * (1.0 - ux * ux) + f1p_val * ux * ux),
                        coeff * ((f1p_val - s1) * ux * uy),
                    ],
                    [
                        coeff * ((f1p_val - s1) * ux * uy),
                        coeff * (s1 * (1.0 - uy * uy) + f1p_val * uy * uy),
                    ],
                ];
                (gu, hu)
            } else {
                // Smooth analytical limit as r -> 0: f1(r)/r -> 2/eps_u, f1'(0) = 2/eps_u.
                let s0 = 2.0 / eps_u;
                let gu = [coeff * s0 * u[0], coeff * s0 * u[1]];
                let hu = [[coeff * s0, 0.0], [0.0, coeff * s0]];
                (gu, hu)
            };

            let rxt1_a = cross3(ra_w, c.t1);
            let rxt2_a = cross3(ra_w, c.t2);
            let jt_a = [
                [c.t1[0], c.t1[1], c.t1[2], rxt1_a[0], rxt1_a[1], rxt1_a[2]],
                [c.t2[0], c.t2[1], c.t2[2], rxt2_a[0], rxt2_a[1], rxt2_a[2]],
            ];
            let jt_b = c.body_b.map(|_| {
                let rxt1_b = cross3(rb_w, c.t1);
                let rxt2_b = cross3(rb_w, c.t2);
                [
                    [
                        -c.t1[0], -c.t1[1], -c.t1[2], -rxt1_b[0], -rxt1_b[1], -rxt1_b[2],
                    ],
                    [
                        -c.t2[0], -c.t2[1], -c.t2[2], -rxt2_b[0], -rxt2_b[1], -rxt2_b[2],
                    ],
                ]
            });

            accumulate_2d_grad_hess(
                &mut grad,
                &mut hess,
                dim,
                c.body_a,
                c.body_b,
                &jt_a,
                jt_b.as_ref(),
                g_u,
                h_u,
            );
        }
    }

    (grad, hess)
}

#[allow(clippy::too_many_arguments)]
fn accumulate_rank1_grad_hess(
    grad: &mut [f64],
    hess: &mut [f64],
    dim: usize,
    body_a: usize,
    body_b: Option<usize>,
    ja: &[f64; 6],
    jb: Option<&[f64; 6]>,
    g_scalar: f64,
    h_scalar: f64,
) {
    let oa = 6 * body_a;
    for r in 0..6 {
        grad[oa + r] += g_scalar * ja[r];
        for c in 0..6 {
            hess[(oa + r) * dim + (oa + c)] += h_scalar * ja[r] * ja[c];
        }
    }
    if let (Some(ib), Some(jb_row)) = (body_b, jb) {
        let ob = 6 * ib;
        for r in 0..6 {
            grad[ob + r] += g_scalar * jb_row[r];
            for c in 0..6 {
                hess[(ob + r) * dim + (ob + c)] += h_scalar * jb_row[r] * jb_row[c];
                let cross_val = h_scalar * ja[r] * jb_row[c];
                hess[(oa + r) * dim + (ob + c)] += cross_val;
                hess[(ob + c) * dim + (oa + r)] += cross_val;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_2d_grad_hess(
    grad: &mut [f64],
    hess: &mut [f64],
    dim: usize,
    body_a: usize,
    body_b: Option<usize>,
    ja: &[[f64; 6]; 2],
    jb: Option<&[[f64; 6]; 2]>,
    g_u: [f64; 2],
    h_u: [[f64; 2]; 2],
) {
    let oa = 6 * body_a;
    for r in 0..6 {
        grad[oa + r] += ja[0][r] * g_u[0] + ja[1][r] * g_u[1];
        for c in 0..6 {
            let val = ja[0][r] * (h_u[0][0] * ja[0][c] + h_u[0][1] * ja[1][c])
                + ja[1][r] * (h_u[1][0] * ja[0][c] + h_u[1][1] * ja[1][c]);
            hess[(oa + r) * dim + (oa + c)] += val;
        }
    }
    if let (Some(ib), Some(jb_mat)) = (body_b, jb) {
        let ob = 6 * ib;
        for r in 0..6 {
            grad[ob + r] += jb_mat[0][r] * g_u[0] + jb_mat[1][r] * g_u[1];
            for c in 0..6 {
                let bb = jb_mat[0][r] * (h_u[0][0] * jb_mat[0][c] + h_u[0][1] * jb_mat[1][c])
                    + jb_mat[1][r] * (h_u[1][0] * jb_mat[0][c] + h_u[1][1] * jb_mat[1][c]);
                hess[(ob + r) * dim + (ob + c)] += bb;

                let ab = ja[0][r] * (h_u[0][0] * jb_mat[0][c] + h_u[0][1] * jb_mat[1][c])
                    + ja[1][r] * (h_u[1][0] * jb_mat[0][c] + h_u[1][1] * jb_mat[1][c]);
                hess[(oa + r) * dim + (ob + c)] += ab;
                hess[(ob + c) * dim + (oa + r)] += ab;
            }
        }
    }
}

fn solve_damped_newton_direction(
    hess: &[f64],
    grad: &[f64],
    dim: usize,
) -> Result<Vec<f64>, MbdError> {
    let rhs: Vec<f64> = grad.iter().map(|&g| -g).collect();
    if let Ok(dq) = solve_dense_linear_system(hess, &rhs, dim) {
        let dir_deriv: f64 = grad.iter().zip(dq.iter()).map(|(g, d)| g * d).sum();
        if dir_deriv <= 0.0 && dq.iter().all(|v| v.is_finite()) {
            return Ok(dq);
        }
    }

    // Levenberg-Marquardt diagonal regularization fallback for ill-conditioned steps.
    let mut reg = 1e-8;
    for _ in 0..12 {
        let mut h_reg = hess.to_vec();
        for i in 0..dim {
            h_reg[i * dim + i] += reg;
        }
        if let Ok(dq) = solve_dense_linear_system(&h_reg, &rhs, dim) {
            let dir_deriv: f64 = grad.iter().zip(dq.iter()).map(|(g, d)| g * d).sum();
            if dir_deriv <= 0.0 && dq.iter().all(|v| v.is_finite()) {
                return Ok(dq);
            }
        }
        reg *= 10.0;
    }

    Err(MbdError::SingularSystem(
        "IPC Newton Hessian remained singular after diagonal regularization".to_string(),
    ))
}

fn validate_ipc_scene_and_config(
    scene: &ContactSceneSpec,
    config: &IpcConfig,
) -> Result<(Vec<IpcBody>, Vec<IpcStatic>), MbdError> {
    if !config.dt_s.is_finite() || config.dt_s <= 0.0 {
        return Err(MbdError::InvalidParameter(format!(
            "dt_s must be finite and > 0, got {}",
            config.dt_s
        )));
    }
    if config.steps == 0 {
        return Err(MbdError::InvalidParameter("steps must be >= 1".to_string()));
    }
    if !config.d_hat_m.is_finite() || config.d_hat_m <= 0.0 {
        return Err(MbdError::InvalidParameter(format!(
            "d_hat_m must be finite and > 0, got {}",
            config.d_hat_m
        )));
    }
    if !config.barrier_stiffness.is_finite() || config.barrier_stiffness <= 0.0 {
        return Err(MbdError::InvalidParameter(format!(
            "barrier_stiffness must be finite and > 0, got {}",
            config.barrier_stiffness
        )));
    }
    if !config.eps_v_m_s.is_finite() || config.eps_v_m_s <= 0.0 {
        return Err(MbdError::InvalidParameter(format!(
            "eps_v_m_s must be finite and > 0, got {}",
            config.eps_v_m_s
        )));
    }
    if config.max_newton_iters == 0 {
        return Err(MbdError::InvalidParameter(
            "max_newton_iters must be >= 1".to_string(),
        ));
    }
    if !config.newton_tol.is_finite() || config.newton_tol <= 0.0 {
        return Err(MbdError::InvalidParameter(
            "newton_tol must be finite and > 0".to_string(),
        ));
    }
    if config.max_line_search_iters == 0 {
        return Err(MbdError::InvalidParameter(
            "max_line_search_iters must be >= 1".to_string(),
        ));
    }
    if !config.ccd_safety_factor.is_finite()
        || config.ccd_safety_factor <= 0.0
        || config.ccd_safety_factor >= 1.0
    {
        return Err(MbdError::InvalidParameter(
            "ccd_safety_factor must be in (0, 1)".to_string(),
        ));
    }
    if config.record_stride == 0 {
        return Err(MbdError::InvalidParameter(
            "record_stride must be >= 1".to_string(),
        ));
    }
    if !scene.gravity_m_s2.iter().all(|g| g.is_finite()) {
        return Err(MbdError::InvalidParameter(
            "gravity_m_s2 must be finite".to_string(),
        ));
    }
    if scene.bodies.is_empty() {
        return Err(MbdError::InvalidParameter(
            "ContactSceneSpec must contain at least one dynamic body".to_string(),
        ));
    }

    let mut seen_ids = BTreeSet::new();
    let mut bodies = Vec::with_capacity(scene.bodies.len());
    for b in &scene.bodies {
        if !seen_ids.insert(b.id) {
            return Err(MbdError::InvalidParameter(format!(
                "duplicate dynamic body id {}",
                b.id
            )));
        }
        if !b.mass_kg.is_finite() || b.mass_kg <= 0.0 {
            return Err(MbdError::InvalidParameter(format!(
                "body {} ('{}') mass_kg must be finite and > 0",
                b.id, b.name
            )));
        }
        if !b
            .inertia_diag_kg_m2
            .iter()
            .all(|&v| v.is_finite() && v > 0.0)
        {
            return Err(MbdError::InvalidParameter(format!(
                "body {} ('{}') inertia_diag_kg_m2 must be finite and > 0",
                b.id, b.name
            )));
        }
        if !b.restitution.is_finite() || !(0.0..=1.0).contains(&b.restitution) {
            return Err(MbdError::InvalidParameter(format!(
                "body {} ('{}') restitution must be in [0, 1]",
                b.id, b.name
            )));
        }
        let shape = DynShape::from_contact_shape(&b.shape, &b.name)?;
        bodies.push(IpcBody {
            id: b.id,
            shape,
            mass_kg: b.mass_kg,
            inertia_body: b.inertia_diag_kg_m2,
            pos: b.initial_pos_m,
            rot: orthonormalize_rot(&b.initial_rot)?,
            vel: b.initial_vel_m_s,
            omega: b.initial_omega_rad_s,
            mu_static: b.mu_static.max(0.0),
            restitution: b.restitution,
        });
    }

    let mut statics = Vec::with_capacity(scene.static_colliders.len());
    for sc in &scene.static_colliders {
        statics.push(prepare_static(sc)?);
    }

    Ok((bodies, statics))
}

fn prepare_static(sc: &StaticColliderSpec) -> Result<IpcStatic, MbdError> {
    Ok(IpcStatic {
        obstacle: PreparedObstacle::from_contact_shape(&sc.shape, &sc.name)?,
        mu_static: sc.mu_static.max(0.0),
        restitution: sc.restitution.clamp(0.0, 1.0),
    })
}

fn compute_global_step_toi(
    bodies: &[IpcBody],
    pos: &[[f64; 3]],
    rot: &[[[f64; 3]; 3]],
    dq: &[f64],
    statics: &[IpcStatic],
) -> f64 {
    let mut alpha_toi = 1.0_f64;
    for (bi, body) in bodies.iter().enumerate() {
        let off = 6 * bi;
        let dpos = [dq[off], dq[off + 1], dq[off + 2]];
        let drot = [dq[off + 3], dq[off + 4], dq[off + 5]];
        if norm3(dpos) <= 1e-15 && norm3(drot) <= 1e-15 {
            continue;
        }
        for sc in statics {
            let toi =
                compute_se3_toi_prepared(body.shape, pos[bi], &rot[bi], dpos, drot, &sc.obstacle);
            if toi < alpha_toi {
                alpha_toi = toi;
            }
        }
    }

    for ia in 0..bodies.len() {
        let oa = 6 * ia;
        let dpos_a = [dq[oa], dq[oa + 1], dq[oa + 2]];
        let drot_a = [dq[oa + 3], dq[oa + 4], dq[oa + 5]];
        for ib in (ia + 1)..bodies.len() {
            let ob = 6 * ib;
            let dpos_b = [dq[ob], dq[ob + 1], dq[ob + 2]];
            let drot_b = [dq[ob + 3], dq[ob + 4], dq[ob + 5]];
            let toi = compute_pair_se3_toi(
                &bodies[ia],
                &bodies[ib],
                pos[ia],
                pos[ib],
                dpos_a,
                drot_a,
                dpos_b,
                drot_b,
            );
            if toi < alpha_toi {
                alpha_toi = toi;
            }
        }
    }

    alpha_toi.clamp(CCD_MIN_ALPHA, 1.0)
}

fn record_snapshot(time_s: f64, bodies: &[IpcBody]) -> ContactTrajectoryStep {
    let mut poses_m = BTreeMap::new();
    let mut linear_velocities_m_s = BTreeMap::new();
    let mut angular_velocities_rad_s = BTreeMap::new();
    for b in bodies {
        poses_m.insert(
            b.id,
            Se3 {
                rot: b.rot,
                trans: b.pos,
            },
        );
        linear_velocities_m_s.insert(b.id, b.vel);
        angular_velocities_rad_s.insert(b.id, b.omega);
    }
    ContactTrajectoryStep {
        time_s,
        poses_m,
        linear_velocities_m_s,
        angular_velocities_rad_s,
    }
}

/// Simulates a rigid-body contact scene using Implicit Euler Incremental Potential Contact (IPC)
/// on `SE(3)`.
///
/// Each time step minimizes the incremental potential
/// `E(q) = 0.5 ||q - q_tilde||_M^2 + h^2 V_ext(q) + sum h^2 kappa b(d_k(q), d_hat) + sum D_k(q)`
/// via damped Newton with PSD-projected local Hessians and curved `SE(3)` CCD-clamped
/// backtracking line search (`alpha <= ccd_safety_factor * alpha_toi`).
pub fn simulate_ipc_scene(
    scene: &ContactSceneSpec,
    config: &IpcConfig,
) -> Result<IpcSimResult, MbdError> {
    let (mut bodies, statics) = validate_ipc_scene_and_config(scene, config)?;
    let n_bodies = bodies.len();
    let dim = 6 * n_bodies;
    let h = config.dt_s;

    let mut trajectory = Vec::with_capacity(config.steps / config.record_stride + 2);
    let mut reaction_loads = Vec::new();
    let mut min_distance_m = f64::INFINITY;
    let mut total_newton_iters = 0usize;
    let mut total_ccd_clamps = 0usize;

    let mut prev_lambdas: BTreeMap<IpcContactId, f64> = BTreeMap::new();
    let mut stall_accum = vec![0.0_f64; n_bodies];
    let mut max_stall = vec![0.0_f64; n_bodies];

    trajectory.push(record_snapshot(0.0, &bodies));

    for step in 1..=config.steps {
        let time_s = (step as f64) * h;

        let pos_prev: Vec<[f64; 3]> = bodies.iter().map(|b| b.pos).collect();
        let rot_prev: Vec<[[f64; 3]; 3]> = bodies.iter().map(|b| b.rot).collect();
        let vel_prev: Vec<[f64; 3]> = bodies.iter().map(|b| b.vel).collect();
        let omega_prev: Vec<[f64; 3]> = bodies.iter().map(|b| b.omega).collect();

        // Predictive inertial pose q_tilde = (x^n + h v^n, exp(h omega^n) R^n).
        let x_tilde: Vec<[f64; 3]> = bodies
            .iter()
            .map(|b| add3(b.pos, scale3(b.vel, h)))
            .collect();
        let r_tilde: Vec<[[f64; 3]; 3]> = bodies
            .iter()
            .map(|b| mul_mat3(&so3_exp(scale3(b.omega, h)), &b.rot))
            .collect();

        // Up to 2 lagged-friction passes so newly activated contacts engage friction immediately.
        let mut pos = pos_prev.clone();
        let mut rot = rot_prev.clone();
        let mut final_contacts: Vec<ActiveContact> = Vec::new();

        for friction_pass in 0..2 {
            if friction_pass == 1 {
                pos.clone_from(&pos_prev);
                rot.clone_from(&rot_prev);
            }

            for _iter in 0..config.max_newton_iters {
                total_newton_iters += 1;

                // Refresh candidate contact set with an envelope wide enough for the next step.
                let envelope = (config.d_hat_m * 4.0).max(1e-3);
                let step_contacts = build_candidate_contacts(
                    &bodies,
                    &pos,
                    &rot,
                    &statics,
                    envelope,
                    &prev_lambdas,
                );

                let (grad, hess) = assemble_grad_and_hess(
                    &bodies,
                    &pos,
                    &rot,
                    &pos_prev,
                    &rot_prev,
                    &x_tilde,
                    &r_tilde,
                    &step_contacts,
                    scene.gravity_m_s2,
                    config,
                );

                let dq = solve_damped_newton_direction(&hess, &grad, dim)?;
                let max_dq = dq.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                if max_dq < config.newton_tol {
                    break;
                }

                // Curved SE(3) Conservative Advancement CCD clamp.
                let alpha_toi = compute_global_step_toi(&bodies, &pos, &rot, &dq, &statics);
                let mut alpha = if alpha_toi < 1.0 {
                    total_ccd_clamps += 1;
                    config.ccd_safety_factor * alpha_toi
                } else {
                    1.0
                };

                // Build a union contact set covering the trial step endpoint for exact E(q_trial).
                let trial_pos_init: Vec<[f64; 3]> = (0..n_bodies)
                    .map(|i| {
                        let off = 6 * i;
                        add3(pos[i], scale3([dq[off], dq[off + 1], dq[off + 2]], alpha))
                    })
                    .collect();
                let trial_rot_init: Vec<[[f64; 3]; 3]> = (0..n_bodies)
                    .map(|i| {
                        let off = 6 * i;
                        mul_mat3(
                            &so3_exp(scale3([dq[off + 3], dq[off + 4], dq[off + 5]], alpha)),
                            &rot[i],
                        )
                    })
                    .collect();

                let ls_contacts = build_candidate_contacts(
                    &bodies,
                    &trial_pos_init,
                    &trial_rot_init,
                    &statics,
                    envelope,
                    &prev_lambdas,
                );

                let e0 = eval_incremental_potential(
                    &bodies,
                    &pos,
                    &rot,
                    &pos_prev,
                    &rot_prev,
                    &x_tilde,
                    &r_tilde,
                    &ls_contacts,
                    scene.gravity_m_s2,
                    config,
                );
                let dir_deriv: f64 = grad.iter().zip(dq.iter()).map(|(g, d)| g * d).sum();

                let mut accepted = false;
                let mut next_pos = pos.clone();
                let mut next_rot = rot.clone();
                for _ls in 0..config.max_line_search_iters {
                    for i in 0..n_bodies {
                        let off = 6 * i;
                        next_pos[i] =
                            add3(pos[i], scale3([dq[off], dq[off + 1], dq[off + 2]], alpha));
                        next_rot[i] = mul_mat3(
                            &so3_exp(scale3([dq[off + 3], dq[off + 4], dq[off + 5]], alpha)),
                            &rot[i],
                        );
                    }

                    // Strict non-tunneling verification against all static obstacles.
                    let mut strictly_separated = true;
                    for (bi, body) in bodies.iter().enumerate() {
                        for sc in &statics {
                            let (d_obs, _) = min_distance_to_obstacle(
                                body.shape,
                                next_pos[bi],
                                &next_rot[bi],
                                &sc.obstacle,
                            );
                            if d_obs <= 0.0 {
                                strictly_separated = false;
                                break;
                            }
                        }
                        if !strictly_separated {
                            break;
                        }
                    }

                    if strictly_separated {
                        let e_trial = eval_incremental_potential(
                            &bodies,
                            &next_pos,
                            &next_rot,
                            &pos_prev,
                            &rot_prev,
                            &x_tilde,
                            &r_tilde,
                            &ls_contacts,
                            scene.gravity_m_s2,
                            config,
                        );
                        if e_trial.is_finite() && e_trial <= e0 + 1e-4 * alpha * dir_deriv + 1e-15 {
                            accepted = true;
                            break;
                        }
                    }
                    alpha *= 0.5;
                }

                if !accepted {
                    break;
                }
                pos = next_pos;
                rot = next_rot;
                if alpha * max_dq < config.newton_tol {
                    break;
                }
            }

            // Update lagged normal barrier forces lambda_k = -kappa * b'(d_k, d_hat).
            let mut new_lambdas: BTreeMap<IpcContactId, f64> = BTreeMap::new();
            let mut max_lambda_delta = 0.0_f64;
            let mut max_lambda = 0.0_f64;
            let mut any_friction = false;

            let eval_contacts = build_candidate_contacts(
                &bodies,
                &pos,
                &rot,
                &statics,
                config.d_hat_m * 2.0,
                &prev_lambdas,
            );
            for c in &eval_contacts {
                let d = c.distance(&pos, &rot);
                if d > 0.0 && d < config.d_hat_m {
                    let lam =
                        (-config.barrier_stiffness * ipc_barrier_grad(d, config.d_hat_m)).max(0.0);
                    let old = prev_lambdas.get(&c.id).copied().unwrap_or(0.0);
                    max_lambda_delta = max_lambda_delta.max((lam - old).abs());
                    max_lambda = max_lambda.max(lam);
                    if c.mu > 0.0 {
                        any_friction = true;
                    }
                    new_lambdas.insert(c.id, lam);
                }
            }

            prev_lambdas = new_lambdas;
            final_contacts = eval_contacts;

            if !any_friction || max_lambda <= 1e-12 || max_lambda_delta <= 1e-2 * max_lambda {
                break;
            }
        }

        // Track minimum separation distance across all bodies and static obstacles.
        for (bi, body) in bodies.iter().enumerate() {
            for sc in &statics {
                let (d_obs, _) =
                    min_distance_to_obstacle(body.shape, pos[bi], &rot[bi], &sc.obstacle);
                if d_obs < min_distance_m {
                    min_distance_m = d_obs;
                }
            }
        }

        // Update body poses and Implicit Euler velocities.
        for (i, body) in bodies.iter_mut().enumerate() {
            body.pos = pos[i];
            body.rot = orthonormalize_rot(&rot[i])?;
            body.vel = scale3(sub3(body.pos, pos_prev[i]), h.recip());
            let r_delta = mul_mat3(&body.rot, &transpose3(&rot_prev[i]));
            body.omega = scale3(so3_log(&r_delta), h.recip());
        }

        // Apply post-impact restitution impulse at active impacting contacts so high-speed
        // collisions rebound cleanly without Backward Euler secant over-damping.
        let mut body_in_contact = vec![false; n_bodies];
        let mut active_impacts_by_body: Vec<Vec<usize>> = vec![Vec::new(); n_bodies];
        for (ci, c) in final_contacts.iter().enumerate() {
            let d = c.distance(&pos, &rot);
            if d > 0.0 && d < config.d_hat_m {
                body_in_contact[c.body_a] = true;
                if let Some(ib) = c.body_b {
                    body_in_contact[ib] = true;
                }
                active_impacts_by_body[c.body_a].push(ci);
            }
        }

        for (bi, contact_indices) in active_impacts_by_body.iter().enumerate() {
            if contact_indices.is_empty() {
                continue;
            }
            // Group by outward normal to avoid multi-rim over-impulsing on flat impacts.
            let first = &final_contacts[contact_indices[0]];
            if first.body_b.is_some() {
                continue;
            }
            let n = first.normal;
            let vn_pre = dot3(vel_prev[bi], n);
            let vn_post = dot3(bodies[bi].vel, n);
            if vn_pre < -config.restitution_velocity_threshold_m_s && vn_post < 0.0 {
                let target_vn = -first.restitution * vn_pre;
                let dv_n = (target_vn - vn_post).max(0.0);
                bodies[bi].vel = add3(bodies[bi].vel, scale3(n, dv_n));
                // Also damp any spurious secant angular velocity from the initial impact step.
                if norm3(omega_prev[bi]) < 1e-9 && norm3(bodies[bi].omega) < 1e-3 {
                    bodies[bi].omega = [0.0; 3];
                }
            } else if vn_post < -1e-6 && vn_pre < 0.0 {
                // Eliminate residual inward secant velocity on inelastic impact.
                bodies[bi].vel = add3(bodies[bi].vel, scale3(n, -vn_post));
            }
        }

        // Export exact barrier + friction reaction loads on recorded steps.
        let eps_u = config.eps_v_m_s * h;
        if step % config.record_stride == 0 || step == config.steps {
            for c in &final_contacts {
                let d = c.distance(&pos, &rot);
                if d > 0.0 && d < config.d_hat_m {
                    let f_n_mag =
                        (-config.barrier_stiffness * ipc_barrier_grad(d, config.d_hat_m)).max(0.0);
                    let mut force = scale3(c.normal, f_n_mag);
                    if c.mu > 0.0 && f_n_mag > 0.0 {
                        let u = c.tangential_slip(&pos, &rot, &pos_prev, &rot_prev);
                        let u_norm = u[0].hypot(u[1]);
                        if u_norm > 1e-15 {
                            let f_t_mag = c.mu * f_n_mag * f1(u_norm, eps_u);
                            let t_dir =
                                add3(scale3(c.t1, u[0] / u_norm), scale3(c.t2, u[1] / u_norm));
                            force = sub3(force, scale3(t_dir, f_t_mag));
                        }
                    }
                    reaction_loads.push(IpcReactionLoad {
                        body_id: bodies[c.body_a].id,
                        time_s,
                        contact_point_m: c.world_point_a(&pos, &rot),
                        normal: c.normal,
                        force_n: force,
                    });
                }
            }
            trajectory.push(record_snapshot(time_s, &bodies));
        }

        // Update self-locking jam diagnostics.
        for (bi, body) in bodies.iter().enumerate() {
            let in_bin = scene.catch_bins.iter().any(|bin| bin.contains(body.pos));
            let speed = norm3(body.vel) + norm3(body.omega) * body.shape.bounding_radius();
            if body_in_contact[bi] && !in_bin && speed < config.jam_speed_threshold_m_s {
                stall_accum[bi] += h;
                if stall_accum[bi] > max_stall[bi] {
                    max_stall[bi] = stall_accum[bi];
                }
            } else {
                stall_accum[bi] = 0.0;
            }
        }
    }

    let mut final_positions_m = BTreeMap::new();
    let mut final_bins = BTreeMap::new();
    let mut jammed_body_ids = BTreeSet::new();
    let mut stall_duration_s = BTreeMap::new();

    for (bi, body) in bodies.iter().enumerate() {
        final_positions_m.insert(body.id, body.pos);
        let bin_name = scene
            .catch_bins
            .iter()
            .find(|bin| bin.contains(body.pos))
            .map(|bin| bin.name.clone());
        final_bins.insert(body.id, bin_name);
        if max_stall[bi] >= config.jam_stall_duration_s {
            jammed_body_ids.insert(body.id);
            stall_duration_s.insert(body.id, max_stall[bi]);
        }
    }

    Ok(IpcSimResult {
        trajectory,
        final_positions_m,
        final_bins,
        reaction_loads,
        jammed_body_ids,
        stall_duration_s,
        min_distance_m,
        total_newton_iters,
        total_ccd_clamps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contact::ContactBodySpec;

    const IDENTITY_ROT: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    /// Builds a closed axis-aligned thin plate triangle mesh spanning `[-half_xy, +half_xy]^2 x [z_min, z_max]`.
    fn make_thin_plate_mesh(half_xy: f64, z_min: f64, z_max: f64) -> ContactShape {
        let positions_m = vec![
            [-half_xy, -half_xy, z_min], // 0
            [half_xy, -half_xy, z_min],  // 1
            [half_xy, half_xy, z_min],   // 2
            [-half_xy, half_xy, z_min],  // 3
            [-half_xy, -half_xy, z_max], // 4
            [half_xy, -half_xy, z_max],  // 5
            [half_xy, half_xy, z_max],   // 6
            [-half_xy, half_xy, z_max],  // 7
        ];
        let triangles = vec![
            // Top face (+z)
            [4, 5, 6],
            [4, 6, 7],
            // Bottom face (-z)
            [0, 2, 1],
            [0, 3, 2],
            // Side faces
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ];
        ContactShape::StaticTriMesh {
            positions_m,
            triangles,
        }
    }

    #[test]
    fn ipc_barrier_derivatives_match_finite_differences() {
        let d_hat = 1e-3;
        let eps = 1e-8;
        for &d in &[1e-5, 1e-4, 5e-4, 9e-4] {
            let b = ipc_barrier(d, d_hat);
            assert!(b > 0.0 && b.is_finite());

            let grad_num =
                (ipc_barrier(d + eps, d_hat) - ipc_barrier(d - eps, d_hat)) / (2.0 * eps);
            let grad_ana = ipc_barrier_grad(d, d_hat);
            assert!(
                (grad_num - grad_ana).abs() <= 1e-4 * grad_ana.abs().max(1.0),
                "grad mismatch at d={d}: num={grad_num} ana={grad_ana}"
            );

            let hess_num =
                (ipc_barrier_grad(d + eps, d_hat) - ipc_barrier_grad(d - eps, d_hat)) / (2.0 * eps);
            let hess_ana = ipc_barrier_hess(d, d_hat);
            assert!(hess_ana > 0.0);
            assert!(
                (hess_num - hess_ana).abs() <= 1e-3 * hess_ana.abs().max(1.0),
                "hess mismatch at d={d}: num={hess_num} ana={hess_ana}"
            );
        }
        assert_eq!(ipc_barrier(d_hat, d_hat), 0.0);
        assert_eq!(ipc_barrier_grad(d_hat, d_hat), 0.0);
        assert_eq!(ipc_barrier_hess(d_hat, d_hat), 0.0);
        assert!(ipc_barrier(0.0, d_hat).is_infinite());
    }

    #[test]
    fn ipc_c1_friction_mollifier_is_smooth_and_matches_fd() {
        let eps_v = 1e-4;
        let h = 1e-9;
        assert_eq!(f1(0.0, eps_v), 0.0);
        assert!((f1(eps_v, eps_v) - 1.0).abs() < 1e-15);
        assert_eq!(f1(2.0 * eps_v, eps_v), 1.0);
        assert_eq!(f1_deriv(eps_v, eps_v), 0.0);

        for &x in &[1e-5, 5e-5, 9e-5] {
            let f1_num = (f0_friction(x + h, eps_v) - f0_friction(x - h, eps_v)) / (2.0 * h);
            assert!((f1_num - f1(x, eps_v)).abs() < 1e-6);

            let f1p_num = (f1(x + h, eps_v) - f1(x - h, eps_v)) / (2.0 * h);
            assert!((f1p_num - f1_deriv(x, eps_v)).abs() < 1e-2);
        }
    }

    #[test]
    fn ipc_curved_se3_toi_accounts_for_rotational_excursion() -> Result<(), MbdError> {
        let coin = ContactShape::CylinderDisk {
            radius_m: 0.010,
            thickness_m: 0.0002,
        };
        let plane = ContactShape::StaticPlane {
            origin_m: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
        };
        // Flat coin 5 mm above plane, zero linear velocity, rotating 90 deg about X.
        // Its rim swings down by R = 10 mm > 5 mm, so TOI must be strictly < 1.0.
        let alpha_rot = compute_se3_toi(
            &coin,
            [0.0, 0.0, 0.0051],
            IDENTITY_ROT,
            [0.0, 0.0, 0.0],
            [0.5 * PI, 0.0, 0.0],
            &plane,
        )?;
        assert!(
            alpha_rot > 0.0 && alpha_rot < 0.7,
            "expected curved rotational TOI in (0, 0.7), got {alpha_rot}"
        );
        Ok(())
    }

    /// Mandatory analytical exit gate 1:
    /// Fires a 0.2 mm thick coin (R = 10 mm) at 50 m/s straight at a 1.0 mm thick static plate
    /// with dt = 1e-3 s (v * dt = 50 mm >> 1.0 mm) and verifies ZERO tunneling and clean rebound.
    #[test]
    fn ipc_thin_coin_50_m_s_zero_tunneling_against_thin_plate() -> Result<(), MbdError> {
        let radius_m = 0.010;
        let thickness_m = 0.0002; // 0.2 mm
        let mass_kg = 0.005;
        let i_xy = mass_kg * (3.0 * radius_m * radius_m + thickness_m * thickness_m) / 12.0;
        let i_z = 0.5 * mass_kg * radius_m * radius_m;

        // 1.0 mm thick static plate spanning z in [-0.001, 0.0].
        let plate_mesh = make_thin_plate_mesh(0.05, -0.001, 0.0);

        let scene = ContactSceneSpec {
            bodies: vec![ContactBodySpec {
                id: 1,
                name: "thin_coin".to_string(),
                shape: ContactShape::CylinderDisk {
                    radius_m,
                    thickness_m,
                },
                mass_kg,
                inertia_diag_kg_m2: [i_xy, i_xy, i_z],
                // Start 10 mm above the top face (z = 0.0) of the 1.0 mm plate.
                initial_pos_m: [0.0, 0.0, 0.010 + 0.5 * thickness_m],
                initial_rot: IDENTITY_ROT,
                initial_vel_m_s: [0.0, 0.0, -50.0],
                initial_omega_rad_s: [0.0, 0.0, 0.0],
                mu_static: 0.2,
                mu_kinetic: 0.2,
                mu_rolling: 0.0,
                restitution: 0.8,
            }],
            static_colliders: vec![StaticColliderSpec {
                name: "thin_plate_1mm".to_string(),
                shape: plate_mesh,
                mu_static: 0.2,
                mu_kinetic: 0.2,
                mu_rolling: 0.0,
                restitution: 0.8,
            }],
            catch_bins: Vec::new(),
            gravity_m_s2: [0.0, 0.0, 0.0],
        };

        let config = IpcConfig {
            dt_s: 1e-3, // v * dt = 50 mm >> 1.0 mm plate thickness
            steps: 10,
            d_hat_m: 1e-4,
            barrier_stiffness: 1e5,
            eps_v_m_s: 1e-4,
            ..IpcConfig::default()
        };

        let result = simulate_ipc_scene(&scene, &config)?;

        // 1. Zero tunneling: strictly positive separation at every step.
        assert!(
            result.min_distance_m > 0.0,
            "coin tunneled into thin plate: min_distance_m = {}",
            result.min_distance_m
        );
        for snap in &result.trajectory {
            let z = snap.poses_m[&1].trans[2];
            assert!(
                z > 0.5 * thickness_m,
                "coin crossed incident side at t={}: z={z}",
                snap.time_s
            );
        }

        // 2. Clean rebound: final normal velocity is strictly positive and coin moved back away.
        let final_vel = result
            .trajectory
            .last()
            .map_or([0.0; 3], |s| s.linear_velocities_m_s[&1]);
        assert!(
            final_vel[2] > 20.0,
            "expected clean elastic rebound > 20 m/s, got vz = {}",
            final_vel[2]
        );
        assert!(
            result.final_positions_m[&1][2] > 0.05,
            "expected coin to rebound away from plate, final z = {}",
            result.final_positions_m[&1][2]
        );
        assert!(
            result.total_ccd_clamps > 0,
            "expected CCD line-search clamping to engage for 50 m/s impact"
        );
        assert!(
            !result.reaction_loads.is_empty(),
            "expected non-empty IPC barrier reaction loads"
        );
        let nodal = result.reaction_loads[0].to_sim_nodal_load(0);
        assert!(nodal.force_n[2] > 0.0);

        Ok(())
    }

    /// Mandatory analytical exit gate 2:
    /// Places a rigid flat block on an inclined plane at alpha = 12 deg < atan(mu_s = 0.35)
    /// and asserts C^1 Coulomb friction holds it stationary (slip < 1e-3 m, flagged in
    /// `jammed_body_ids`), while at alpha = 30 deg > atan(0.35) the block slides freely.
    #[test]
    fn ipc_self_locking_taper_jam_detects_static_lock() -> Result<(), MbdError> {
        let build_slope_scene = |alpha_deg: f64| -> ContactSceneSpec {
            let alpha = alpha_deg.to_radians();
            let ca = alpha.cos();
            let sa = alpha.sin();
            // Plane tilted by `alpha` around Y: normal = (sin a, 0, cos a), downhill = (cos a, 0, -sin a).
            let normal = [sa, 0.0, ca];
            // Block orientation aligned with plane: local +Z = normal, local +X = downhill.
            let rot = [[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]];
            let radius_m = 0.020;
            let thickness_m = 0.010;
            let mass_kg = 0.5;
            let i_xy = mass_kg * (3.0 * radius_m * radius_m + thickness_m * thickness_m) / 12.0;
            let i_z = 0.5 * mass_kg * radius_m * radius_m;
            // Place block resting inside the barrier activation distance (d0 = 0.5 * d_hat).
            let initial_clearance = 0.5 * thickness_m + 5e-5;
            let initial_pos = scale3(normal, initial_clearance);

            ContactSceneSpec {
                bodies: vec![ContactBodySpec {
                    id: 7,
                    name: "taper_block".to_string(),
                    shape: ContactShape::CylinderDisk {
                        radius_m,
                        thickness_m,
                    },
                    mass_kg,
                    inertia_diag_kg_m2: [i_xy, i_xy, i_z],
                    initial_pos_m: initial_pos,
                    initial_rot: rot,
                    initial_vel_m_s: [0.0; 3],
                    initial_omega_rad_s: [0.0; 3],
                    mu_static: 0.35,
                    mu_kinetic: 0.35,
                    mu_rolling: 0.0,
                    restitution: 0.0,
                }],
                static_colliders: vec![StaticColliderSpec {
                    name: "inclined_plane".to_string(),
                    shape: ContactShape::StaticPlane {
                        origin_m: [0.0, 0.0, 0.0],
                        normal,
                    },
                    mu_static: 0.35,
                    mu_kinetic: 0.35,
                    mu_rolling: 0.0,
                    restitution: 0.0,
                }],
                catch_bins: Vec::new(),
                gravity_m_s2: [0.0, 0.0, -9.81],
            }
        };

        let config = IpcConfig {
            dt_s: 1e-3,
            steps: 400, // 0.4 s
            d_hat_m: 1e-4,
            barrier_stiffness: 1e5,
            eps_v_m_s: 1e-4,
            jam_speed_threshold_m_s: 1e-3,
            jam_stall_duration_s: 0.2,
            ..IpcConfig::default()
        };

        // Case A: alpha = 12 deg < atan(0.35) = 19.29 deg -> self-locked stationary jam.
        let scene_12 = build_slope_scene(12.0);
        let p0_12 = scene_12.bodies[0].initial_pos_m;
        let res_12 = simulate_ipc_scene(&scene_12, &config)?;
        let slip_12 = norm3(sub3(res_12.final_positions_m[&7], p0_12));
        assert!(
            slip_12 < 1e-3,
            "expected static lock at 12 deg (slip < 1e-3 m), got slip = {slip_12:.6e} m"
        );
        assert!(
            res_12.jammed_body_ids.contains(&7),
            "expected body 7 to be flagged in jammed_body_ids at 12 deg"
        );

        // Case B: alpha = 30 deg > atan(0.35) = 19.29 deg -> slides freely.
        let scene_30 = build_slope_scene(30.0);
        let p0_30 = scene_30.bodies[0].initial_pos_m;
        let res_30 = simulate_ipc_scene(&scene_30, &config)?;
        let slip_30 = norm3(sub3(res_30.final_positions_m[&7], p0_30));
        // Analytical displacement: 0.5 * g * (sin 30 - 0.35 cos 30) * 0.4^2 ~= 0.154 m.
        assert!(
            slip_30 > 0.10,
            "expected free sliding at 30 deg (> 0.10 m), got slip = {slip_30:.6e} m"
        );
        assert!(
            !res_30.jammed_body_ids.contains(&7),
            "body 7 must NOT be flagged as jammed at 30 deg"
        );

        Ok(())
    }
}
