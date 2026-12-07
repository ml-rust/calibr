//! Rigid-body contact dynamics with exact `SO(3)` Lie-group rotation integration,
//! Conservative Advancement CCD sub-stepping, warm-started Projected Gauss-Seidel (PGS-LCP)
//! contact resolution, Coulomb friction cones, rolling resistance, and jamming diagnostics.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{BvhAabb, TriangleBvh};
use calibr_assembly::Se3;
use serde::{Deserialize, Serialize};

use crate::error::{
    MbdError, add3, cross3, dot3, mul_mat3, mul_mat3_vec3, norm3, normalize3, orthonormal_basis,
    scale3, skew3, sub3, transpose3,
};

const MM_TO_M: f64 = 1e-3;
const M_TO_MM: f64 = 1e3;
const CONTACT_EPS_M: f64 = 1e-7;
const RAMP_DECK_THICKNESS_M: f64 = 0.004;
const RAMP_WALL_HEIGHT_M: f64 = 0.025;

/// Length unit convention for rigid-body `SE(3)` poses exchanged between `calibr-mbd` (`m`)
/// and `calibr-assembly` / `cadr` (`mm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PoseScale {
    /// Translations expressed in millimeters (`mm`), matching `calibr-assembly` and `cadr`.
    Millimeters,
    /// Translations expressed in meters (`m`), matching SI rigid-body dynamics in `calibr-mbd`.
    Meters,
}

impl PoseScale {
    /// Converts a scalar length from `self` into meters.
    #[inline]
    #[must_use]
    pub const fn to_meters(self, value: f64) -> f64 {
        match self {
            Self::Millimeters => value * MM_TO_M,
            Self::Meters => value,
        }
    }

    /// Converts a scalar length from meters into `self`.
    #[inline]
    #[must_use]
    pub const fn from_meters(self, value_m: f64) -> f64 {
        match self {
            Self::Millimeters => value_m * M_TO_MM,
            Self::Meters => value_m,
        }
    }

    /// Converts an [`Se3`] pose translation from `self` into `target`, preserving rotation.
    #[inline]
    #[must_use]
    pub const fn convert_pose(self, target: Self, pose: &Se3) -> Se3 {
        match (self, target) {
            (Self::Millimeters, Self::Meters) => pose_mm_to_m(pose),
            (Self::Meters, Self::Millimeters) => pose_m_to_mm(pose),
            (Self::Millimeters, Self::Millimeters) | (Self::Meters, Self::Meters) => *pose,
        }
    }
}

/// Converts a 3D vector from millimeters to meters (`* 1e-3`).
#[inline]
#[must_use]
pub const fn mm_to_m(v_mm: [f64; 3]) -> [f64; 3] {
    [v_mm[0] * MM_TO_M, v_mm[1] * MM_TO_M, v_mm[2] * MM_TO_M]
}

/// Converts a 3D vector from meters to millimeters (`* 1e3`).
#[inline]
#[must_use]
pub const fn m_to_mm(v_m: [f64; 3]) -> [f64; 3] {
    [v_m[0] * M_TO_MM, v_m[1] * M_TO_MM, v_m[2] * M_TO_MM]
}

/// Converts an [`Se3`] pose with millimeter translation into SI meters, preserving rotation.
#[inline]
#[must_use]
pub const fn pose_mm_to_m(pose: &Se3) -> Se3 {
    Se3 {
        rot: pose.rot,
        trans: mm_to_m(pose.trans),
    }
}

/// Converts an [`Se3`] pose with meter translation into millimeters, preserving rotation.
#[inline]
#[must_use]
pub const fn pose_m_to_mm(pose: &Se3) -> Se3 {
    Se3 {
        rot: pose.rot,
        trans: m_to_mm(pose.trans),
    }
}

/// Evaluates the exact `SO(3)` Rodrigues exponential map `exp([rotvec]_x)`.
///
/// Uses a fourth-order Taylor expansion near zero rotation angle for machine-precision
/// stability and drift-free rigid-body orientation updates `R_{k+1} = so3_exp(omega * dt) * R_k`.
#[must_use]
pub fn so3_exp(rotvec: [f64; 3]) -> [[f64; 3]; 3] {
    let theta_sq = dot3(rotvec, rotvec);
    let (a, b) = if theta_sq < 1e-12 {
        let a = 1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0;
        let b = 0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0;
        (a, b)
    } else {
        let theta = theta_sq.sqrt();
        (theta.sin() / theta, (1.0 - theta.cos()) / theta_sq)
    };
    let k = skew3(rotvec);
    let k2 = mul_mat3(&k, &k);
    let mut r = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let eye = if i == j { 1.0 } else { 0.0 };
            r[i][j] = eye + a * k[i][j] + b * k2[i][j];
        }
    }
    r
}

/// Graduated sorting slot cut into a [`ContactShape::StaticSlottedRamp`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RampSlot {
    /// Human-readable target bin identifier (for example `"10_sen"`).
    pub bin_name: String,
    /// Start coordinate along the ramp `tangent` axis from `origin_m`, in meters.
    pub start_m: f64,
    /// End coordinate along the ramp `tangent` axis from `origin_m`, in meters.
    pub end_m: f64,
    /// Clear lateral opening width in meters (`diameter < opening_width_m` drops through).
    pub opening_width_m: f64,
}

/// Collision geometry shape for dynamic bodies and static obstacles (all lengths in meters).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ContactShape {
    /// Dynamic solid sphere centered at body origin.
    Sphere {
        /// Sphere radius in meters (`> 0`).
        radius_m: f64,
    },
    /// Dynamic circular cylinder disk (coin/washer) with symmetry axis along local `+Z`.
    CylinderDisk {
        /// Outer disk radius in meters (`> 0`).
        radius_m: f64,
        /// Axial disk thickness in meters (`> 0`).
        thickness_m: f64,
    },
    /// Infinite static half-space plane with outward unit normal.
    StaticPlane {
        /// Point on the plane in world meters.
        origin_m: [f64; 3],
        /// Outward plane normal vector (normalized automatically).
        normal: [f64; 3],
    },
    /// Tilted static sorting ramp with side guide rails and graduated drop slots.
    StaticSlottedRamp {
        /// Ramp entry origin in world meters.
        origin_m: [f64; 3],
        /// Downhill unit tangent axis along the ramp deck.
        tangent: [f64; 3],
        /// Outward unit normal perpendicular to the ramp deck.
        normal: [f64; 3],
        /// Lateral unit axis across the ramp width (`normal x tangent` or orthogonal).
        lateral: [f64; 3],
        /// Total ramp length along `tangent` in meters (`> 0`).
        length_m: f64,
        /// Clear channel width between side guide rails along `lateral` in meters (`> 0`).
        width_m: f64,
        /// Graduated drop slots cut along the ramp deck.
        slots: Vec<RampSlot>,
    },
    /// Static triangle mesh accelerated by [`cadr::brep::TriangleBvh`].
    StaticTriMesh {
        /// Vertex positions in world meters.
        positions_m: Vec<[f64; 3]>,
        /// Triangle vertex index triples `[i0, i1, i2]` with outward CCW winding.
        triangles: Vec<[usize; 3]>,
    },
}

/// Dynamic rigid-body specification for contact simulation in SI units (`m`, `kg`, `s`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContactBodySpec {
    /// Unique numeric body identifier.
    pub id: usize,
    /// Human-readable body label.
    pub name: String,
    /// Dynamic collision shape (`Sphere` or `CylinderDisk`).
    pub shape: ContactShape,
    /// Body mass in kilograms (`> 0`).
    pub mass_kg: f64,
    /// Body-frame principal diagonal inertia `[Ixx, Iyy, Izz]` in `kg*m^2` (all `> 0`).
    pub inertia_diag_kg_m2: [f64; 3],
    /// Initial world center-of-mass position in meters.
    pub initial_pos_m: [f64; 3],
    /// Initial world orientation matrix in `SO(3)`.
    pub initial_rot: [[f64; 3]; 3],
    /// Initial world linear velocity in `m/s`.
    pub initial_vel_m_s: [f64; 3],
    /// Initial world angular velocity in `rad/s`.
    pub initial_omega_rad_s: [f64; 3],
    /// Static Coulomb friction coefficient (`>= 0`).
    pub mu_static: f64,
    /// Kinetic Coulomb friction coefficient (`>= 0`).
    pub mu_kinetic: f64,
    /// Rolling resistance coefficient (`>= 0`).
    pub mu_rolling: f64,
    /// Normal coefficient of restitution `e` in `[0, 1]`.
    pub restitution: f64,
}

/// Static (immovable) obstacle specification with surface friction and restitution parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StaticColliderSpec {
    /// Human-readable collider label.
    pub name: String,
    /// Static shape (`StaticPlane`, `StaticSlottedRamp`, or `StaticTriMesh`).
    pub shape: ContactShape,
    /// Static Coulomb friction coefficient (`>= 0`).
    pub mu_static: f64,
    /// Kinetic Coulomb friction coefficient (`>= 0`).
    pub mu_kinetic: f64,
    /// Rolling resistance coefficient (`>= 0`).
    pub mu_rolling: f64,
    /// Normal coefficient of restitution `e` in `[0, 1]`.
    pub restitution: f64,
}

/// Axis-aligned catch bin region in world meters used to classify settled bodies.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatchBinSpec {
    /// Human-readable bin identifier (for example `"10_sen"`).
    pub name: String,
    /// Minimum world corner `[x, y, z]` in meters.
    pub min_m: [f64; 3],
    /// Maximum world corner `[x, y, z]` in meters.
    pub max_m: [f64; 3],
}

impl CatchBinSpec {
    /// Returns `true` when world position `p` lies inside `[min_m, max_m]`.
    #[inline]
    #[must_use]
    pub fn contains(&self, p: [f64; 3]) -> bool {
        p[0] >= self.min_m[0]
            && p[0] <= self.max_m[0]
            && p[1] >= self.min_m[1]
            && p[1] <= self.max_m[1]
            && p[2] >= self.min_m[2]
            && p[2] <= self.max_m[2]
    }
}

/// Complete rigid-body contact scene specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContactSceneSpec {
    /// Dynamic rigid bodies.
    pub bodies: Vec<ContactBodySpec>,
    /// Static obstacles (planes, slotted ramps, BVH triangle meshes).
    pub static_colliders: Vec<StaticColliderSpec>,
    /// Optional catch bins for post-simulation classification.
    pub catch_bins: Vec<CatchBinSpec>,
    /// Uniform gravitational acceleration `[gx, gy, gz]` in `m/s^2`.
    pub gravity_m_s2: [f64; 3],
}

/// Solver parameters for [`simulate_contact_scene`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContactSimConfig {
    /// Nominal outer time step `dt` in seconds (`> 0`).
    pub dt_s: f64,
    /// Number of outer time steps (`> 0`).
    pub steps: usize,
    /// Projected Gauss-Seidel (PGS) iterations per sub-step (`>= 1`).
    pub pgs_iterations: usize,
    /// Maximum Conservative Advancement CCD sub-steps per outer step (`>= 1`).
    pub max_ccd_substeps: usize,
    /// Baumgarte positional stabilization factor in `[0, 1]`.
    pub baumgarte_beta: f64,
    /// Allowed penetration slop in meters before Baumgarte bias engages.
    pub penetration_slop_m: f64,
    /// Impact normal speed threshold (`m/s`) below which restitution is suppressed.
    pub restitution_velocity_threshold_m_s: f64,
    /// Speed threshold (`m/s`) below which a non-binned body in contact is counted as stalled.
    pub jam_speed_threshold_m_s: f64,
    /// Continuous stall duration (`s`) required to flag a body as jammed.
    pub jam_stall_duration_s: f64,
    /// Trajectory snapshot stride in outer steps (`>= 1`).
    pub record_stride: usize,
}

impl Default for ContactSimConfig {
    fn default() -> Self {
        Self {
            dt_s: 1e-3,
            steps: 1000,
            pgs_iterations: 20,
            max_ccd_substeps: 8,
            baumgarte_beta: 0.2,
            penetration_slop_m: 1e-5,
            restitution_velocity_threshold_m_s: 0.05,
            jam_speed_threshold_m_s: 0.01,
            jam_stall_duration_s: 0.5,
            record_stride: 1,
        }
    }
}

/// Jamming diagnostic report summarizing stalled bodies.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JamReport {
    /// Sorted body IDs that stalled for at least `jam_stall_duration_s` outside catch bins.
    pub jammed_body_ids: BTreeSet<usize>,
    /// Maximum continuous stall duration recorded per jammed body, in seconds.
    pub stall_duration_s: BTreeMap<usize, f64>,
}

/// Contact force summary sample for one body at one recorded outer step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContactForceSample {
    /// Simulation timestamp in seconds.
    pub time_s: f64,
    /// Body identifier.
    pub body_id: usize,
    /// Total normal contact force magnitude in Newtons.
    pub total_normal_force_n: f64,
    /// Total tangential friction force magnitude in Newtons.
    pub total_tangent_force_n: f64,
    /// Number of active contact points on this body.
    pub active_contacts: usize,
}

/// Trajectory snapshot of all dynamic body poses and velocities at one timestamp.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContactTrajectoryStep {
    /// Simulation time in seconds.
    pub time_s: f64,
    /// World `SE(3)` poses per body ID (translations in meters).
    pub poses_m: BTreeMap<usize, Se3>,
    /// World linear velocities per body ID in `m/s`.
    pub linear_velocities_m_s: BTreeMap<usize, [f64; 3]>,
    /// World angular velocities per body ID in `rad/s`.
    pub angular_velocities_rad_s: BTreeMap<usize, [f64; 3]>,
}

/// Complete contact dynamics simulation output returned by [`simulate_contact_scene`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContactSimResult {
    /// Recorded trajectory snapshots.
    pub trajectory: Vec<ContactTrajectoryStep>,
    /// Final world center-of-mass position in meters per body ID.
    pub final_positions_m: BTreeMap<usize, [f64; 3]>,
    /// Final catch bin name per body ID (`None` if outside all configured bins).
    pub final_bins: BTreeMap<usize, Option<String>>,
    /// Contact force history recorded at snapshot steps.
    pub contact_forces: Vec<ContactForceSample>,
    /// Jamming diagnostic report.
    pub jam_report: JamReport,
    /// Maximum penetration depth observed across the entire simulation in meters.
    pub max_penetration_m: f64,
    /// Total number of CCD sub-steps executed.
    pub total_ccd_substeps: usize,
}

#[derive(Clone, Copy)]
enum DynamicGeom {
    Sphere { radius_m: f64 },
    CylinderDisk { radius_m: f64, half_h_m: f64 },
}

impl DynamicGeom {
    #[inline]
    fn bounding_radius(self) -> f64 {
        match self {
            Self::Sphere { radius_m } => radius_m,
            Self::CylinderDisk { radius_m, half_h_m } => radius_m.hypot(half_h_m),
        }
    }

    #[inline]
    fn rolling_radius(self) -> f64 {
        match self {
            Self::Sphere { radius_m } | Self::CylinderDisk { radius_m, .. } => radius_m,
        }
    }
}

struct DynBody {
    id: usize,
    geom: DynamicGeom,
    inv_mass: f64,
    inv_inertia_body: [f64; 3],
    pos: [f64; 3],
    rot: [[f64; 3]; 3],
    vel: [f64; 3],
    omega: [f64; 3],
    mu_static: f64,
    mu_kinetic: f64,
    mu_rolling: f64,
    restitution: f64,
}

impl DynBody {
    #[inline]
    fn inv_inertia_world(&self) -> [[f64; 3]; 3] {
        let r = &self.rot;
        let rt = transpose3(r);
        let d = self.inv_inertia_body;
        let scaled = [
            [r[0][0] * d[0], r[0][1] * d[1], r[0][2] * d[2]],
            [r[1][0] * d[0], r[1][1] * d[1], r[1][2] * d[2]],
            [r[2][0] * d[0], r[2][1] * d[1], r[2][2] * d[2]],
        ];
        mul_mat3(&scaled, &rt)
    }

    #[inline]
    fn axis_z_world(&self) -> [f64; 3] {
        [self.rot[0][2], self.rot[1][2], self.rot[2][2]]
    }

    #[inline]
    fn aabb(&self) -> ([f64; 3], [f64; 3]) {
        let r = self.geom.bounding_radius();
        (
            [self.pos[0] - r, self.pos[1] - r, self.pos[2] - r],
            [self.pos[0] + r, self.pos[1] + r, self.pos[2] + r],
        )
    }
}

struct PreparedTriMesh {
    positions_m: Vec<[f64; 3]>,
    triangles: Vec<[usize; 3]>,
    normals: Vec<[f64; 3]>,
    bvh: TriangleBvh,
}

enum PreparedStaticGeom {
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
    TriMesh(PreparedTriMesh),
}

struct PreparedStatic {
    geom: PreparedStaticGeom,
    mu_static: f64,
    mu_kinetic: f64,
    mu_rolling: f64,
    restitution: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ContactKey {
    body_a: usize,
    other_is_static: bool,
    other_idx: usize,
    feature: u32,
}

struct ContactConstraint {
    key: ContactKey,
    body_a: usize,
    body_b: Option<usize>,
    point: [f64; 3],
    normal: [f64; 3],
    t1: [f64; 3],
    t2: [f64; 3],
    penetration: f64,
    mu_static: f64,
    mu_kinetic: f64,
    mu_rolling: f64,
    restitution: f64,
    j_n: f64,
    j_t1: f64,
    j_t2: f64,
}

fn validate_scene_and_config(
    scene: &ContactSceneSpec,
    config: &ContactSimConfig,
) -> Result<(Vec<DynBody>, Vec<PreparedStatic>), MbdError> {
    if !config.dt_s.is_finite() || config.dt_s <= 0.0 {
        return Err(MbdError::InvalidParameter(format!(
            "dt_s must be finite and > 0, got {}",
            config.dt_s
        )));
    }
    if config.steps == 0 {
        return Err(MbdError::InvalidParameter("steps must be >= 1".to_string()));
    }
    if config.pgs_iterations == 0 {
        return Err(MbdError::InvalidParameter(
            "pgs_iterations must be >= 1".to_string(),
        ));
    }
    if config.max_ccd_substeps == 0 {
        return Err(MbdError::InvalidParameter(
            "max_ccd_substeps must be >= 1".to_string(),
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
                "body {} ('{}') inertia_diag_kg_m2 entries must be finite and > 0",
                b.id, b.name
            )));
        }
        if !b.restitution.is_finite() || !(0.0..=1.0).contains(&b.restitution) {
            return Err(MbdError::InvalidParameter(format!(
                "body {} ('{}') restitution must be in [0, 1]",
                b.id, b.name
            )));
        }
        let geom = match b.shape {
            ContactShape::Sphere { radius_m } => {
                if !radius_m.is_finite() || radius_m <= 0.0 {
                    return Err(MbdError::InvalidParameter(format!(
                        "body {} sphere radius_m must be finite and > 0",
                        b.id
                    )));
                }
                DynamicGeom::Sphere { radius_m }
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
                        "body {} CylinderDisk radius_m and thickness_m must be finite and > 0",
                        b.id
                    )));
                }
                DynamicGeom::CylinderDisk {
                    radius_m,
                    half_h_m: 0.5 * thickness_m,
                }
            }
            _ => {
                return Err(MbdError::InvalidParameter(format!(
                    "body {} ('{}') must use a dynamic shape (Sphere or CylinderDisk)",
                    b.id, b.name
                )));
            }
        };
        bodies.push(DynBody {
            id: b.id,
            geom,
            inv_mass: b.mass_kg.recip(),
            inv_inertia_body: [
                b.inertia_diag_kg_m2[0].recip(),
                b.inertia_diag_kg_m2[1].recip(),
                b.inertia_diag_kg_m2[2].recip(),
            ],
            pos: b.initial_pos_m,
            rot: b.initial_rot,
            vel: b.initial_vel_m_s,
            omega: b.initial_omega_rad_s,
            mu_static: b.mu_static.max(0.0),
            mu_kinetic: b.mu_kinetic.max(0.0),
            mu_rolling: b.mu_rolling.max(0.0),
            restitution: b.restitution,
        });
    }

    let mut statics = Vec::with_capacity(scene.static_colliders.len());
    for sc in &scene.static_colliders {
        let geom = match &sc.shape {
            ContactShape::StaticPlane { origin_m, normal } => PreparedStaticGeom::Plane {
                origin_m: *origin_m,
                normal: normalize3(*normal, "StaticPlane normal")?,
            },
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
                        "StaticSlottedRamp '{}' length_m and width_m must be finite and > 0",
                        sc.name
                    )));
                }
                PreparedStaticGeom::SlottedRamp {
                    origin_m: *origin_m,
                    tangent: normalize3(*tangent, "StaticSlottedRamp tangent")?,
                    normal: normalize3(*normal, "StaticSlottedRamp normal")?,
                    lateral: normalize3(*lateral, "StaticSlottedRamp lateral")?,
                    length_m: *length_m,
                    width_m: *width_m,
                    slots: slots.clone(),
                }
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
                            "StaticTriMesh '{}' contains out-of-bounds triangle index",
                            sc.name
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
                PreparedStaticGeom::TriMesh(PreparedTriMesh {
                    positions_m: positions_m.clone(),
                    triangles: triangles.clone(),
                    normals,
                    bvh,
                })
            }
            _ => {
                return Err(MbdError::InvalidParameter(format!(
                    "static collider '{}' must use StaticPlane, StaticSlottedRamp, or StaticTriMesh",
                    sc.name
                )));
            }
        };
        statics.push(PreparedStatic {
            geom,
            mu_static: sc.mu_static.max(0.0),
            mu_kinetic: sc.mu_kinetic.max(0.0),
            mu_rolling: sc.mu_rolling.max(0.0),
            restitution: sc.restitution.clamp(0.0, 1.0),
        });
    }

    Ok((bodies, statics))
}

#[inline]
fn combine_friction(a: f64, b: f64) -> f64 {
    (a * b).sqrt()
}

#[inline]
fn combine_restitution(a: f64, b: f64) -> f64 {
    a.max(b)
}

#[inline]
fn body_support_along_neg_dir(body: &DynBody, dir: [f64; 3]) -> f64 {
    match body.geom {
        DynamicGeom::Sphere { radius_m } => radius_m,
        DynamicGeom::CylinderDisk { radius_m, half_h_m } => {
            let axis = body.axis_z_world();
            let c = dot3(axis, dir).abs().min(1.0);
            let s = (1.0 - c * c).max(0.0).sqrt();
            half_h_m * c + radius_m * s
        }
    }
}

fn solve_positive_quadratic_toi(d: f64, vn: f64, an: f64, max_dt: f64) -> Option<f64> {
    if d <= 0.0 {
        return None;
    }
    let end_d = d + vn * max_dt + 0.5 * an * max_dt * max_dt;
    if end_d > 0.0 && vn >= 0.0 {
        return None;
    }
    let tau = if an.abs() < 1e-12 {
        if vn >= -1e-12 {
            return None;
        }
        -d / vn
    } else {
        let disc = vn * vn - 2.0 * an * d;
        if disc < 0.0 {
            return None;
        }
        let sqrt_d = disc.sqrt();
        let t1 = (-vn - sqrt_d) / an;
        let t2 = (-vn + sqrt_d) / an;
        let mut best = f64::INFINITY;
        if t1 > 1e-12 && t1 < best {
            best = t1;
        }
        if t2 > 1e-12 && t2 < best {
            best = t2;
        }
        if !best.is_finite() {
            return None;
        }
        best
    };
    if tau > 1e-12 && tau < max_dt {
        Some(tau)
    } else {
        None
    }
}

fn estimate_ccd_substep(
    bodies: &[DynBody],
    statics: &[PreparedStatic],
    in_contact: &[bool],
    gravity: [f64; 3],
    rem_dt: f64,
) -> (f64, bool) {
    let mut best_dt = rem_dt;
    let mut hit_toi = false;

    for (bi, body) in bodies.iter().enumerate() {
        let speed = norm3(body.vel);
        let char_dim = body.geom.rolling_radius();
        if speed > 1e-9 {
            let safe_dt = 0.45 * char_dim / speed;
            if safe_dt < best_dt {
                best_dt = safe_dt.max(1e-5);
            }
        }

        if in_contact[bi] {
            continue;
        }
        for sc in statics {
            let (origin, normal, check_ramp) = match &sc.geom {
                PreparedStaticGeom::Plane { origin_m, normal } => (*origin_m, *normal, None),
                PreparedStaticGeom::SlottedRamp {
                    origin_m,
                    tangent,
                    normal,
                    lateral,
                    length_m,
                    width_m,
                    slots,
                } => (
                    *origin_m,
                    *normal,
                    Some((*tangent, *lateral, *length_m, *width_m, slots.as_slice())),
                ),
                PreparedStaticGeom::TriMesh(mesh) => {
                    if mesh.bvh.is_empty() {
                        continue;
                    }
                    let (mut mn, mut mx) = body.aabb();
                    let disp = add3(
                        scale3(body.vel, best_dt),
                        scale3(gravity, 0.5 * best_dt * best_dt),
                    );
                    for d in 0..3 {
                        if disp[d] < 0.0 {
                            mn[d] += disp[d];
                        } else {
                            mx[d] += disp[d];
                        }
                    }
                    let query = BvhAabb { min: mn, max: mx }.expanded(1e-4);
                    for tri_idx in mesh.bvh.aabb_query(&query) {
                        let [i0, i1, i2] = mesh.triangles[tri_idx];
                        let v0 = mesh.positions_m[i0];
                        let tri_n = mesh.normals[tri_idx];
                        let support = body_support_along_neg_dir(body, tri_n);
                        let d = dot3(sub3(body.pos, v0), tri_n) - support;
                        if d <= 1e-7 {
                            continue;
                        }
                        let vn = dot3(body.vel, tri_n);
                        let an = dot3(gravity, tri_n);
                        if let Some(tau) = solve_positive_quadratic_toi(d, vn, an, best_dt)
                            && tau < best_dt
                        {
                            let pred_pos = add3(
                                body.pos,
                                add3(scale3(body.vel, tau), scale3(gravity, 0.5 * tau * tau)),
                            );
                            let q = closest_point_on_triangle(
                                pred_pos,
                                v0,
                                mesh.positions_m[i1],
                                mesh.positions_m[i2],
                            );
                            if norm3(sub3(pred_pos, q)) <= body.geom.bounding_radius() + 1e-3 {
                                best_dt = tau;
                                hit_toi = true;
                            }
                        }
                    }
                    continue;
                }
            };
            let support = body_support_along_neg_dir(body, normal);
            let d = dot3(sub3(body.pos, origin), normal) - support;
            if d <= 1e-7 {
                continue;
            }
            if let Some((tangent, lateral, length_m, width_m, slots)) = check_ramp {
                let rel = sub3(body.pos, origin);
                let s = dot3(rel, tangent);
                let y = dot3(rel, lateral);
                let r = body.geom.bounding_radius();
                if s < -r || s > length_m + r || y.abs() > 0.5 * width_m + r {
                    continue;
                }
                let inside_slot = slots.iter().any(|sl| {
                    s > sl.start_m && s < sl.end_m && y.abs() + r < 0.5 * sl.opening_width_m
                });
                if inside_slot {
                    continue;
                }
            }
            let vn = dot3(body.vel, normal);
            let an = dot3(gravity, normal);
            if let Some(tau) = solve_positive_quadratic_toi(d, vn, an, best_dt)
                && tau < best_dt
            {
                best_dt = tau;
                hit_toi = true;
            }
        }
    }

    (best_dt, hit_toi)
}

#[allow(clippy::too_many_arguments)]
fn push_contact(
    out: &mut Vec<ContactConstraint>,
    key: ContactKey,
    body_a: usize,
    body_b: Option<usize>,
    point: [f64; 3],
    normal: [f64; 3],
    penetration: f64,
    mu_static: f64,
    mu_kinetic: f64,
    mu_rolling: f64,
    restitution: f64,
) {
    let (t1, t2) = orthonormal_basis(normal);
    out.push(ContactConstraint {
        key,
        body_a,
        body_b,
        point,
        normal,
        t1,
        t2,
        penetration: penetration.max(0.0),
        mu_static,
        mu_kinetic,
        mu_rolling,
        restitution,
        j_n: 0.0,
        j_t1: 0.0,
        j_t2: 0.0,
    });
}

fn generate_cylinder_plane_candidates(
    body: &DynBody,
    radius_m: f64,
    half_h_m: f64,
    plane_normal: [f64; 3],
    ref_tangent: Option<[f64; 3]>,
) -> Vec<(u32, [f64; 3])> {
    let axis = body.axis_z_world();
    let dot_an = dot3(axis, plane_normal);
    let n_proj = sub3(plane_normal, scale3(axis, dot_an));
    let n_proj_len = norm3(n_proj);

    if dot_an.abs() > 0.5 {
        // Disk is flat or moderately tilted on one of its circular faces: emit 8 rim points
        // aligned with `ref_tangent` so lateral rail extrema (+-R) are always sampled accurately.
        let sign = if dot_an >= 0.0 { -1.0 } else { 1.0 };
        let face_center = add3(body.pos, scale3(axis, sign * half_h_m));
        let (u, v) = if let Some(rt) = ref_tangent {
            let u_raw = sub3(rt, scale3(axis, dot3(rt, axis)));
            let u_len = norm3(u_raw);
            if u_len > 1e-9 {
                let u = scale3(u_raw, u_len.recip());
                let v = cross3(axis, u);
                (u, v)
            } else {
                orthonormal_basis(axis)
            }
        } else {
            orthonormal_basis(axis)
        };
        let mut pts = Vec::with_capacity(7);
        for (k, (cu, cv)) in [
            (0u32, (1.0, 0.0)),
            (1u32, (-1.0, 0.0)),
            (2u32, (0.10, 0.994_987_437_106_62)),
            (3u32, (0.10, -0.994_987_437_106_62)),
            (4u32, (-0.10, 0.994_987_437_106_62)),
            (5u32, (-0.10, -0.994_987_437_106_62)),
        ] {
            let offset = add3(scale3(u, radius_m * cu), scale3(v, radius_m * cv));
            pts.push((k, add3(face_center, offset)));
        }
        if n_proj_len >= 1e-4 {
            let radial_dir = scale3(n_proj, -n_proj_len.recip());
            pts.push((6, add3(face_center, scale3(radial_dir, radius_m))));
        }
        pts
    } else if dot_an.abs() < 1e-4 {
        // Disk is upright on its circular rim: emit the 2 endpoints of the contact line segment.
        let radial_down = scale3(n_proj, -radius_m / n_proj_len);
        let rim_mid = add3(body.pos, radial_down);
        vec![
            (10, add3(rim_mid, scale3(axis, -half_h_m))),
            (11, add3(rim_mid, scale3(axis, half_h_m))),
        ]
    } else {
        // Tilted disk: emit lowest rim point and opposite rim point on same face for smooth landing.
        let sign = if dot_an >= 0.0 { -1.0 } else { 1.0 };
        let face_center = add3(body.pos, scale3(axis, sign * half_h_m));
        let radial_dir = scale3(n_proj, -n_proj_len.recip());
        let p_low = add3(face_center, scale3(radial_dir, radius_m));
        let p_opp = add3(face_center, scale3(radial_dir, -radius_m));
        let side_dir = cross3(axis, radial_dir);
        let p_s1 = add3(face_center, scale3(side_dir, radius_m));
        let p_s2 = add3(face_center, scale3(side_dir, -radius_m));
        vec![(20, p_low), (21, p_opp), (22, p_s1), (23, p_s2)]
    }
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

fn detect_static_contacts(
    bi: usize,
    body: &DynBody,
    statics: &[PreparedStatic],
    out: &mut Vec<ContactConstraint>,
) {
    for (si, sc) in statics.iter().enumerate() {
        let mu_s = combine_friction(body.mu_static, sc.mu_static);
        let mu_k = combine_friction(body.mu_kinetic, sc.mu_kinetic);
        let mu_r = body.mu_rolling.max(sc.mu_rolling);
        let rest = combine_restitution(body.restitution, sc.restitution);

        match &sc.geom {
            PreparedStaticGeom::Plane { origin_m, normal } => match body.geom {
                DynamicGeom::Sphere { radius_m } => {
                    let dist = dot3(sub3(body.pos, *origin_m), *normal);
                    let pen = radius_m - dist;
                    if pen >= -CONTACT_EPS_M {
                        let pt = sub3(body.pos, scale3(*normal, radius_m));
                        push_contact(
                            out,
                            ContactKey {
                                body_a: bi,
                                other_is_static: true,
                                other_idx: si,
                                feature: 0,
                            },
                            bi,
                            None,
                            pt,
                            *normal,
                            pen,
                            mu_s,
                            mu_k,
                            mu_r,
                            rest,
                        );
                    }
                }
                DynamicGeom::CylinderDisk { radius_m, half_h_m } => {
                    let cands =
                        generate_cylinder_plane_candidates(body, radius_m, half_h_m, *normal, None);
                    for (feat, pt) in cands {
                        let dist = dot3(sub3(pt, *origin_m), *normal);
                        let pen = -dist;
                        if pen >= -CONTACT_EPS_M {
                            push_contact(
                                out,
                                ContactKey {
                                    body_a: bi,
                                    other_is_static: true,
                                    other_idx: si,
                                    feature: feat,
                                },
                                bi,
                                None,
                                pt,
                                *normal,
                                pen,
                                mu_s,
                                mu_k,
                                mu_r,
                                rest,
                            );
                        }
                    }
                }
            },
            PreparedStaticGeom::SlottedRamp {
                origin_m,
                tangent,
                normal,
                lateral,
                length_m,
                width_m,
                slots,
            } => {
                let rel = sub3(body.pos, *origin_m);
                let s_c = dot3(rel, *tangent);
                let y_c = dot3(rel, *lateral);
                let z_c = dot3(rel, *normal);
                let r_bound = body.geom.bounding_radius();
                if s_c < -r_bound
                    || s_c > *length_m + r_bound
                    || y_c.abs() > 0.5 * *width_m + r_bound
                    || z_c < -RAMP_DECK_THICKNESS_M
                {
                    continue;
                }

                // 1. Ramp deck support (skip points that fall inside an open slot).
                if z_c > -0.5 * RAMP_DECK_THICKNESS_M {
                    let candidates: Vec<(u32, [f64; 3])> = match body.geom {
                        DynamicGeom::Sphere { radius_m } => {
                            vec![(0, sub3(body.pos, scale3(*normal, radius_m)))]
                        }
                        DynamicGeom::CylinderDisk { radius_m, half_h_m } => {
                            let mut cands = generate_cylinder_plane_candidates(
                                body,
                                radius_m,
                                half_h_m,
                                *normal,
                                Some(*tangent),
                            );
                            // Exact analytical rail-chord support when a flat disk bridges a slot
                            // narrower than its diameter (eliminates polygon-sampling rim shrinkage).
                            let axis = body.axis_z_world();
                            let dot_an = dot3(axis, *normal);
                            if dot_an.abs() > 0.85 {
                                let sign = if dot_an >= 0.0 { -1.0 } else { 1.0 };
                                let face_center = add3(body.pos, scale3(axis, sign * half_h_m));
                                for (sl_idx, sl) in slots.iter().enumerate() {
                                    let half_sl = 0.5 * sl.opening_width_m;
                                    if s_c + radius_m > sl.start_m
                                        && s_c - radius_m < sl.end_m
                                        && y_c + radius_m > half_sl
                                        && y_c - radius_m < -half_sl
                                    {
                                        let dy_pos = (half_sl - y_c).max(0.0);
                                        let dy_neg = (half_sl + y_c).max(0.0);
                                        let chord_pos =
                                            (radius_m * radius_m - dy_pos * dy_pos).max(0.0).sqrt()
                                                * 0.5;
                                        let chord_neg =
                                            (radius_m * radius_m - dy_neg * dy_neg).max(0.0).sqrt()
                                                * 0.5;
                                        let base_feat = 40 + (sl_idx as u32) * 4;
                                        let y_pos_off = half_sl - y_c + 1e-4;
                                        let y_neg_off = -half_sl - y_c - 1e-4;
                                        cands.push((
                                            base_feat,
                                            add3(
                                                face_center,
                                                add3(
                                                    scale3(*tangent, chord_pos),
                                                    scale3(*lateral, y_pos_off),
                                                ),
                                            ),
                                        ));
                                        cands.push((
                                            base_feat + 1,
                                            add3(
                                                face_center,
                                                add3(
                                                    scale3(*tangent, -chord_pos),
                                                    scale3(*lateral, y_pos_off),
                                                ),
                                            ),
                                        ));
                                        cands.push((
                                            base_feat + 2,
                                            add3(
                                                face_center,
                                                add3(
                                                    scale3(*tangent, chord_neg),
                                                    scale3(*lateral, y_neg_off),
                                                ),
                                            ),
                                        ));
                                        cands.push((
                                            base_feat + 3,
                                            add3(
                                                face_center,
                                                add3(
                                                    scale3(*tangent, -chord_neg),
                                                    scale3(*lateral, y_neg_off),
                                                ),
                                            ),
                                        ));
                                    }
                                }
                            }
                            cands
                        }
                    };
                    for (feat, pt) in candidates {
                        let r_pt = sub3(pt, *origin_m);
                        let s_pt = dot3(r_pt, *tangent);
                        let y_pt = dot3(r_pt, *lateral);
                        let z_pt = dot3(r_pt, *normal);
                        if s_pt < 0.0 || s_pt > *length_m || y_pt.abs() > 0.5 * *width_m + 0.010 {
                            continue;
                        }
                        let in_slot = slots.iter().any(|sl| {
                            s_pt > sl.start_m
                                && s_pt < sl.end_m
                                && y_pt.abs() < 0.5 * sl.opening_width_m
                        });
                        if in_slot {
                            continue;
                        }
                        let pen = -z_pt;
                        if (-CONTACT_EPS_M..=RAMP_DECK_THICKNESS_M).contains(&pen) {
                            push_contact(
                                out,
                                ContactKey {
                                    body_a: bi,
                                    other_is_static: true,
                                    other_idx: si,
                                    feature: feat,
                                },
                                bi,
                                None,
                                pt,
                                *normal,
                                pen,
                                mu_s,
                                mu_k,
                                mu_r,
                                rest,
                            );
                        }
                    }
                }

                // 2. Ramp side guide rails at lateral = +-width_m / 2.
                if (0.0..=*length_m).contains(&s_c) && (-0.001..=RAMP_WALL_HEIGHT_M).contains(&z_c)
                {
                    let half_w = 0.5 * *width_m;
                    let r_lat = body.geom.rolling_radius();
                    let pen_pos = (y_c + r_lat) - half_w;
                    if pen_pos >= -CONTACT_EPS_M {
                        let pt = add3(body.pos, scale3(*lateral, r_lat));
                        push_contact(
                            out,
                            ContactKey {
                                body_a: bi,
                                other_is_static: true,
                                other_idx: si,
                                feature: 100,
                            },
                            bi,
                            None,
                            pt,
                            scale3(*lateral, -1.0),
                            pen_pos,
                            mu_s,
                            mu_k,
                            0.0,
                            rest,
                        );
                    }
                    let pen_neg = (-y_c + r_lat) - half_w;
                    if pen_neg >= -CONTACT_EPS_M {
                        let pt = sub3(body.pos, scale3(*lateral, r_lat));
                        push_contact(
                            out,
                            ContactKey {
                                body_a: bi,
                                other_is_static: true,
                                other_idx: si,
                                feature: 101,
                            },
                            bi,
                            None,
                            pt,
                            *lateral,
                            pen_neg,
                            mu_s,
                            mu_k,
                            0.0,
                            rest,
                        );
                    }
                }
            }
            PreparedStaticGeom::TriMesh(mesh) => {
                if mesh.bvh.is_empty() {
                    continue;
                }
                let (bmin, bmax) = body.aabb();
                let query = BvhAabb {
                    min: bmin,
                    max: bmax,
                }
                .expanded(1e-4);
                for tri_idx in mesh.bvh.aabb_query(&query) {
                    let [i0, i1, i2] = mesh.triangles[tri_idx];
                    let v0 = mesh.positions_m[i0];
                    let v1 = mesh.positions_m[i1];
                    let v2 = mesh.positions_m[i2];
                    let tri_n = mesh.normals[tri_idx];
                    match body.geom {
                        DynamicGeom::Sphere { radius_m } => {
                            let q = closest_point_on_triangle(body.pos, v0, v1, v2);
                            let diff = sub3(body.pos, q);
                            let dist = norm3(diff);
                            let pen = radius_m - dist;
                            if pen >= -CONTACT_EPS_M {
                                let n = if dist > 1e-12 {
                                    scale3(diff, dist.recip())
                                } else {
                                    tri_n
                                };
                                push_contact(
                                    out,
                                    ContactKey {
                                        body_a: bi,
                                        other_is_static: true,
                                        other_idx: si,
                                        feature: 1000 + tri_idx as u32,
                                    },
                                    bi,
                                    None,
                                    q,
                                    n,
                                    pen,
                                    mu_s,
                                    mu_k,
                                    mu_r,
                                    rest,
                                );
                            }
                        }
                        DynamicGeom::CylinderDisk { radius_m, half_h_m } => {
                            let signed_c = dot3(sub3(body.pos, v0), tri_n);
                            let support = body_support_along_neg_dir(body, tri_n);
                            if signed_c < -0.004 || signed_c > support + CONTACT_EPS_M {
                                continue;
                            }
                            let axis = body.axis_z_world();
                            let dot_an = dot3(axis, tri_n);
                            let sign_a = if dot_an >= 0.0 { -1.0 } else { 1.0 };
                            let n_proj = sub3(tri_n, scale3(axis, dot_an));
                            let n_proj_len = norm3(n_proj);
                            let radial_off = if n_proj_len > 1e-9 {
                                scale3(n_proj, -radius_m / n_proj_len)
                            } else {
                                [0.0; 3]
                            };
                            let p_support =
                                add3(body.pos, add3(scale3(axis, sign_a * half_h_m), radial_off));
                            let pen = -dot3(sub3(p_support, v0), tri_n);
                            if pen < -CONTACT_EPS_M {
                                continue;
                            }
                            let p_plane = add3(p_support, scale3(tri_n, pen));
                            let q = closest_point_on_triangle(p_plane, v0, v1, v2);
                            if norm3(sub3(q, p_plane)) <= radius_m * 0.25 + 1e-4 {
                                push_contact(
                                    out,
                                    ContactKey {
                                        body_a: bi,
                                        other_is_static: true,
                                        other_idx: si,
                                        feature: 1000 + tri_idx as u32,
                                    },
                                    bi,
                                    None,
                                    q,
                                    tri_n,
                                    pen,
                                    mu_s,
                                    mu_k,
                                    mu_r,
                                    rest,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

fn detect_dynamic_pair(
    ia: usize,
    ib: usize,
    a: &DynBody,
    b: &DynBody,
    out: &mut Vec<ContactConstraint>,
) {
    let dp = sub3(b.pos, a.pos);
    let dist_sq = dot3(dp, dp);
    let r_sum = a.geom.bounding_radius() + b.geom.bounding_radius();
    if dist_sq > (r_sum + CONTACT_EPS_M) * (r_sum + CONTACT_EPS_M) {
        return;
    }

    let mu_s = combine_friction(a.mu_static, b.mu_static);
    let mu_k = combine_friction(a.mu_kinetic, b.mu_kinetic);
    let mu_r = a.mu_rolling.max(b.mu_rolling);
    let rest = combine_restitution(a.restitution, b.restitution);

    match (a.geom, b.geom) {
        (DynamicGeom::Sphere { radius_m: ra }, DynamicGeom::Sphere { radius_m: rb }) => {
            let dist = dist_sq.sqrt();
            let pen = (ra + rb) - dist;
            if pen >= -CONTACT_EPS_M {
                // Normal points from B toward A (pushing A away from B).
                let n = if dist > 1e-12 {
                    scale3(dp, -dist.recip())
                } else {
                    [0.0, 0.0, 1.0]
                };
                let pt = sub3(a.pos, scale3(n, ra - 0.5 * pen.max(0.0)));
                push_contact(
                    out,
                    ContactKey {
                        body_a: ia,
                        other_is_static: false,
                        other_idx: ib,
                        feature: 0,
                    },
                    ia,
                    Some(ib),
                    pt,
                    n,
                    pen,
                    mu_s,
                    mu_k,
                    mu_r,
                    rest,
                );
            }
        }
        (
            DynamicGeom::CylinderDisk {
                radius_m: ra,
                half_h_m: ha,
            },
            DynamicGeom::CylinderDisk {
                radius_m: rb,
                half_h_m: hb,
            },
        ) => {
            let ax_a = a.axis_z_world();
            let axial = dot3(dp, ax_a);
            let radial_vec = sub3(dp, scale3(ax_a, axial));
            let radial = norm3(radial_vec);
            let pen_axial = (ha + hb) - axial.abs();
            let pen_radial = (ra + rb) - radial;
            if pen_axial < -CONTACT_EPS_M || pen_radial < -CONTACT_EPS_M {
                return;
            }
            let (n, pen, pt) = if pen_axial <= pen_radial {
                let sign = if axial >= 0.0 { -1.0 } else { 1.0 };
                let n = scale3(ax_a, sign);
                let pt = add3(a.pos, scale3(ax_a, -sign * ha));
                (n, pen_axial, pt)
            } else {
                let n = if radial > 1e-12 {
                    scale3(radial_vec, -radial.recip())
                } else {
                    [1.0, 0.0, 0.0]
                };
                let pt = sub3(a.pos, scale3(n, ra));
                (n, pen_radial, pt)
            };
            push_contact(
                out,
                ContactKey {
                    body_a: ia,
                    other_is_static: false,
                    other_idx: ib,
                    feature: 0,
                },
                ia,
                Some(ib),
                pt,
                n,
                pen,
                mu_s,
                mu_k,
                mu_r,
                rest,
            );
        }
        (
            DynamicGeom::Sphere { radius_m: rs },
            DynamicGeom::CylinderDisk {
                radius_m: rc,
                half_h_m: hc,
            },
        ) => {
            let ax_c = b.axis_z_world();
            let rel = sub3(a.pos, b.pos);
            let axial = dot3(rel, ax_c);
            let radial_vec = sub3(rel, scale3(ax_c, axial));
            let radial = norm3(radial_vec);
            let ax_clamped = axial.clamp(-hc, hc);
            let rad_clamped = radial.min(rc);
            let closest = add3(
                b.pos,
                add3(
                    scale3(ax_c, ax_clamped),
                    if radial > 1e-12 {
                        scale3(radial_vec, rad_clamped / radial)
                    } else {
                        [0.0; 3]
                    },
                ),
            );
            let diff = sub3(a.pos, closest);
            let dist = norm3(diff);
            let pen = rs - dist;
            if pen >= -CONTACT_EPS_M {
                let n = if dist > 1e-12 {
                    scale3(diff, dist.recip())
                } else {
                    ax_c
                };
                push_contact(
                    out,
                    ContactKey {
                        body_a: ia,
                        other_is_static: false,
                        other_idx: ib,
                        feature: 0,
                    },
                    ia,
                    Some(ib),
                    closest,
                    n,
                    pen,
                    mu_s,
                    mu_k,
                    mu_r,
                    rest,
                );
            }
        }
        (DynamicGeom::CylinderDisk { .. }, DynamicGeom::Sphere { .. }) => {
            detect_dynamic_pair(ib, ia, b, a, out);
        }
    }
}

fn detect_all_contacts(
    bodies: &[DynBody],
    statics: &[PreparedStatic],
    contacts: &mut Vec<ContactConstraint>,
) {
    contacts.clear();
    for (bi, body) in bodies.iter().enumerate() {
        detect_static_contacts(bi, body, statics, contacts);
    }

    if bodies.len() < 2 {
        return;
    }

    // Sweep-and-prune broad phase along world X for deterministic O(N log N) pair pruning.
    type BodyAabb = (usize, ([f64; 3], [f64; 3]));
    let mut order: Vec<BodyAabb> = bodies
        .iter()
        .enumerate()
        .map(|(i, b)| (i, b.aabb()))
        .collect();
    order.sort_by(|a, b| a.1.0[0].total_cmp(&b.1.0[0]).then_with(|| a.0.cmp(&b.0)));

    for i in 0..order.len() {
        let (ia, (min_a, max_a)) = order[i];
        for &(ib, (min_b, max_b)) in &order[(i + 1)..] {
            if min_b[0] > max_a[0] + CONTACT_EPS_M {
                break;
            }
            if max_a[1] + CONTACT_EPS_M < min_b[1]
                || max_b[1] + CONTACT_EPS_M < min_a[1]
                || max_a[2] + CONTACT_EPS_M < min_b[2]
                || max_b[2] + CONTACT_EPS_M < min_a[2]
            {
                continue;
            }
            let (lo, hi) = if ia < ib { (ia, ib) } else { (ib, ia) };
            detect_dynamic_pair(lo, hi, &bodies[lo], &bodies[hi], contacts);
        }
    }
}

#[inline]
fn apply_impulse(
    bodies: &mut [DynBody],
    inv_i_world: &[[[f64; 3]; 3]],
    body_a: usize,
    body_b: Option<usize>,
    point: [f64; 3],
    impulse: [f64; 3],
) {
    let ra = sub3(point, bodies[body_a].pos);
    bodies[body_a].vel = add3(bodies[body_a].vel, scale3(impulse, bodies[body_a].inv_mass));
    bodies[body_a].omega = add3(
        bodies[body_a].omega,
        mul_mat3_vec3(&inv_i_world[body_a], cross3(ra, impulse)),
    );
    if let Some(ib) = body_b {
        let rb = sub3(point, bodies[ib].pos);
        bodies[ib].vel = sub3(bodies[ib].vel, scale3(impulse, bodies[ib].inv_mass));
        bodies[ib].omega = sub3(
            bodies[ib].omega,
            mul_mat3_vec3(&inv_i_world[ib], cross3(rb, impulse)),
        );
    }
}

#[inline]
fn relative_point_velocity(
    bodies: &[DynBody],
    body_a: usize,
    body_b: Option<usize>,
    point: [f64; 3],
) -> [f64; 3] {
    let ra = sub3(point, bodies[body_a].pos);
    let va = add3(bodies[body_a].vel, cross3(bodies[body_a].omega, ra));
    if let Some(ib) = body_b {
        let rb = sub3(point, bodies[ib].pos);
        let vb = add3(bodies[ib].vel, cross3(bodies[ib].omega, rb));
        sub3(va, vb)
    } else {
        va
    }
}

#[inline]
fn effective_mass_inv(
    bodies: &[DynBody],
    inv_i_world: &[[[f64; 3]; 3]],
    body_a: usize,
    body_b: Option<usize>,
    point: [f64; 3],
    dir: [f64; 3],
) -> f64 {
    let ra = sub3(point, bodies[body_a].pos);
    let ra_x_d = cross3(ra, dir);
    let mut k = bodies[body_a].inv_mass + dot3(mul_mat3_vec3(&inv_i_world[body_a], ra_x_d), ra_x_d);
    if let Some(ib) = body_b {
        let rb = sub3(point, bodies[ib].pos);
        let rb_x_d = cross3(rb, dir);
        k += bodies[ib].inv_mass + dot3(mul_mat3_vec3(&inv_i_world[ib], rb_x_d), rb_x_d);
    }
    k
}

fn solve_pgs_contacts(
    bodies: &mut [DynBody],
    contacts: &mut [ContactConstraint],
    warm_cache: &mut BTreeMap<ContactKey, (f64, f64, f64, f64)>,
    config: &ContactSimConfig,
    dt_sub: f64,
    impact_only: bool,
    sweep_parity: usize,
) {
    if contacts.is_empty() {
        return;
    }
    let inv_i_world: Vec<[[f64; 3]; 3]> = bodies.iter().map(DynBody::inv_inertia_world).collect();

    // Precompute initial relative normal velocity and target bias per contact.
    let mut v_target = Vec::with_capacity(contacts.len());
    for c in contacts.iter_mut() {
        let v_rel = relative_point_velocity(bodies, c.body_a, c.body_b, c.point);
        let vn_init = dot3(v_rel, c.normal);
        let is_bounce = -vn_init > config.restitution_velocity_threshold_m_s && c.restitution > 0.0;
        let target = if is_bounce {
            -c.restitution * vn_init
        } else if !impact_only {
            let slop_pen = (c.penetration - config.penetration_slop_m).max(0.0);
            ((config.baumgarte_beta / config.dt_s) * slop_pen).min(0.5)
        } else {
            0.0
        };
        v_target.push(target);

        // Warm-start persistent non-bouncing contacts, never amplifying across smaller CCD substeps.
        if !is_bounce
            && !impact_only
            && let Some(&(jn_prev, jt1_prev, jt2_prev, dt_prev)) = warm_cache.get(&c.key)
        {
            let dt_scale = if dt_prev > 1e-12 {
                (dt_sub / dt_prev).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let jn = (jn_prev * dt_scale).max(0.0);
            let jt1 = jt1_prev * dt_scale;
            let jt2 = jt2_prev * dt_scale;
            let max_t = c.mu_static * jn;
            let t_norm = jt1.hypot(jt2);
            let (wt1, wt2) = if t_norm > max_t && t_norm > 1e-15 {
                let s = max_t / t_norm;
                (jt1 * s, jt2 * s)
            } else {
                (jt1, jt2)
            };
            c.j_n = jn;
            c.j_t1 = wt1;
            c.j_t2 = wt2;
            let imp = add3(
                scale3(c.normal, c.j_n),
                add3(scale3(c.t1, c.j_t1), scale3(c.t2, c.j_t2)),
            );
            apply_impulse(bodies, &inv_i_world, c.body_a, c.body_b, c.point, imp);
        }
    }

    // Symmetric Projected Gauss-Seidel iterations: solve normal impulses across all contacts
    // before friction cones in each iteration so transient normal-solve roll never leaks into
    // coupled 2D Coulomb friction.
    let n_contacts = contacts.len();
    for iter in 0..config.pgs_iterations {
        let forward = (iter + sweep_parity).is_multiple_of(2);
        // 1. Normal non-penetration pass.
        for step_idx in 0..n_contacts {
            let ci = if forward {
                step_idx
            } else {
                n_contacts - 1 - step_idx
            };
            let c = &mut contacts[ci];
            let v_rel = relative_point_velocity(bodies, c.body_a, c.body_b, c.point);
            let vn = dot3(v_rel, c.normal);
            let kn =
                effective_mass_inv(bodies, &inv_i_world, c.body_a, c.body_b, c.point, c.normal);
            if kn > 1e-15 {
                let djn = (v_target[ci] - vn) / kn;
                let jn_new = (c.j_n + djn).max(0.0);
                let delta_n = jn_new - c.j_n;
                if delta_n != 0.0 {
                    c.j_n = jn_new;
                    apply_impulse(
                        bodies,
                        &inv_i_world,
                        c.body_a,
                        c.body_b,
                        c.point,
                        scale3(c.normal, delta_n),
                    );
                }
            }
        }

        // 2. Coupled 2D Coulomb friction cone pass (static sticking vs kinetic sliding).
        for step_idx in 0..n_contacts {
            let ci = if forward {
                step_idx
            } else {
                n_contacts - 1 - step_idx
            };
            let c = &mut contacts[ci];
            if c.j_n > 0.0 && (c.mu_static > 0.0 || c.mu_kinetic > 0.0) {
                let v_rel_t = relative_point_velocity(bodies, c.body_a, c.body_b, c.point);
                let vt1 = dot3(v_rel_t, c.t1);
                let vt2 = dot3(v_rel_t, c.t2);
                let kt1 =
                    effective_mass_inv(bodies, &inv_i_world, c.body_a, c.body_b, c.point, c.t1);
                let kt2 =
                    effective_mass_inv(bodies, &inv_i_world, c.body_a, c.body_b, c.point, c.t2);
                let trial1 = if kt1 > 1e-15 {
                    c.j_t1 - vt1 / kt1
                } else {
                    c.j_t1
                };
                let trial2 = if kt2 > 1e-15 {
                    c.j_t2 - vt2 / kt2
                } else {
                    c.j_t2
                };
                let trial_norm = trial1.hypot(trial2);
                let max_static = c.mu_static * c.j_n;
                let (new_t1, new_t2) = if trial_norm <= max_static {
                    (trial1, trial2)
                } else {
                    let max_kinetic = c.mu_kinetic * c.j_n;
                    if trial_norm > 1e-15 {
                        let s = max_kinetic / trial_norm;
                        (trial1 * s, trial2 * s)
                    } else {
                        (0.0, 0.0)
                    }
                };
                let dt1 = new_t1 - c.j_t1;
                let dt2 = new_t2 - c.j_t2;
                if dt1 != 0.0 || dt2 != 0.0 {
                    c.j_t1 = new_t1;
                    c.j_t2 = new_t2;
                    let imp_t = add3(scale3(c.t1, dt1), scale3(c.t2, dt2));
                    apply_impulse(bodies, &inv_i_world, c.body_a, c.body_b, c.point, imp_t);
                }
            }
        }
    }

    // 3. Rolling resistance torque: tau_roll = -mu_r * R * f_n * dir(omega_roll).
    for c in contacts.iter() {
        if c.j_n <= 0.0 || c.mu_rolling <= 0.0 {
            continue;
        }
        let body = &mut bodies[c.body_a];
        let w_n = dot3(body.omega, c.normal);
        let w_roll = sub3(body.omega, scale3(c.normal, w_n));
        let w_mag = norm3(w_roll);
        if w_mag > 1e-12 {
            let dir = scale3(w_roll, w_mag.recip());
            let r_roll = body.geom.rolling_radius();
            let ang_imp_mag = c.mu_rolling * r_roll * c.j_n;
            let dw = mul_mat3_vec3(&inv_i_world[c.body_a], scale3(dir, -ang_imp_mag));
            let dw_along = dot3(dw, dir);
            let clamp_scale = if -dw_along > w_mag && dw_along.abs() > 1e-15 {
                w_mag / (-dw_along)
            } else {
                1.0
            };
            body.omega = add3(body.omega, scale3(dw, clamp_scale));
        }
    }

    // Update warm-start impulse cache only on full/near-full steps (never tiny CCD slivers).
    if !impact_only && dt_sub >= 0.25 * config.dt_s {
        warm_cache.clear();
        for c in contacts.iter() {
            warm_cache.insert(c.key, (c.j_n, c.j_t1, c.j_t2, dt_sub));
        }
    }
}

fn classify_bin(pos: [f64; 3], bins: &[CatchBinSpec]) -> Option<String> {
    bins.iter()
        .find(|b| b.contains(pos))
        .map(|b| b.name.clone())
}

fn record_trajectory_step(time_s: f64, bodies: &[DynBody]) -> ContactTrajectoryStep {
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

/// Simulates a 3D rigid-body contact scene with exact `SO(3)` rotation integration,
/// Conservative Advancement CCD sub-stepping, warm-started PGS-LCP contact resolution,
/// Coulomb friction cones, rolling resistance, and jamming diagnostics.
pub fn simulate_contact_scene(
    scene: &ContactSceneSpec,
    config: &ContactSimConfig,
) -> Result<ContactSimResult, MbdError> {
    let (mut bodies, statics) = validate_scene_and_config(scene, config)?;
    let n_bodies = bodies.len();
    let mut warm_cache: BTreeMap<ContactKey, (f64, f64, f64, f64)> = BTreeMap::new();
    let mut contacts: Vec<ContactConstraint> = Vec::new();
    let mut in_contact = vec![false; n_bodies];
    let mut stall_timer = vec![0.0_f64; n_bodies];
    let mut max_stall = vec![0.0_f64; n_bodies];

    let mut trajectory = Vec::with_capacity(config.steps / config.record_stride + 2);
    trajectory.push(record_trajectory_step(0.0, &bodies));
    let mut contact_forces = Vec::new();
    let mut max_penetration_m = 0.0_f64;
    let mut total_ccd_substeps = 0usize;

    for step in 1..=config.steps {
        let mut rem_dt = config.dt_s;
        let mut substeps_used = 0usize;

        while rem_dt > 1e-12 && substeps_used < config.max_ccd_substeps {
            substeps_used += 1;
            total_ccd_substeps += 1;

            detect_all_contacts(&bodies, &statics, &mut contacts);
            in_contact.fill(false);
            for c in &contacts {
                in_contact[c.body_a] = true;
                if let Some(ib) = c.body_b {
                    in_contact[ib] = true;
                }
                if c.penetration > max_penetration_m {
                    max_penetration_m = c.penetration;
                }
            }

            let (h_sub, hit_toi) = if substeps_used == config.max_ccd_substeps {
                (rem_dt, false)
            } else {
                estimate_ccd_substep(&bodies, &statics, &in_contact, scene.gravity_m_s2, rem_dt)
            };

            // 1. Update velocities for bodies currently in contact and resolve persistent contacts.
            if !contacts.is_empty() {
                for (bi, body) in bodies.iter_mut().enumerate() {
                    if in_contact[bi] {
                        body.vel = add3(body.vel, scale3(scene.gravity_m_s2, h_sub));
                    }
                }
                solve_pgs_contacts(
                    &mut bodies,
                    &mut contacts,
                    &mut warm_cache,
                    config,
                    h_sub,
                    false,
                    total_ccd_substeps,
                );
            }

            // 2. Advance positions and SO(3) orientations.
            //    Free bodies use exact second-order ballistic integration; contacting bodies use
            //    post-solve symplectic velocities.
            for (bi, body) in bodies.iter_mut().enumerate() {
                if in_contact[bi] {
                    body.pos = add3(body.pos, scale3(body.vel, h_sub));
                } else {
                    let half_g_dt2 = scale3(scene.gravity_m_s2, 0.5 * h_sub * h_sub);
                    body.pos = add3(body.pos, add3(scale3(body.vel, h_sub), half_g_dt2));
                    body.vel = add3(body.vel, scale3(scene.gravity_m_s2, h_sub));
                }
                let d_rot = so3_exp(scale3(body.omega, h_sub));
                body.rot = mul_mat3(&d_rot, &body.rot);
            }

            // 3. When a ballistic CCD TOI event occurred, immediately resolve the exact impact.
            if hit_toi {
                detect_all_contacts(&bodies, &statics, &mut contacts);
                if !contacts.is_empty() {
                    for c in &contacts {
                        if c.penetration > max_penetration_m {
                            max_penetration_m = c.penetration;
                        }
                    }
                    solve_pgs_contacts(
                        &mut bodies,
                        &mut contacts,
                        &mut warm_cache,
                        config,
                        h_sub,
                        true,
                        total_ccd_substeps,
                    );
                }
            }

            // 4. Update jamming diagnostic timers for bodies outside catch bins.
            for (bi, body) in bodies.iter().enumerate() {
                let in_bin = classify_bin(body.pos, &scene.catch_bins).is_some();
                if !in_bin && in_contact[bi] && norm3(body.vel) < config.jam_speed_threshold_m_s {
                    stall_timer[bi] += h_sub;
                    if stall_timer[bi] > max_stall[bi] {
                        max_stall[bi] = stall_timer[bi];
                    }
                } else {
                    stall_timer[bi] = 0.0;
                }
            }

            rem_dt -= h_sub;
        }

        let time_s = (step as f64) * config.dt_s;
        if step % config.record_stride == 0 || step == config.steps {
            trajectory.push(record_trajectory_step(time_s, &bodies));
            if !contacts.is_empty() {
                let mut per_body: BTreeMap<usize, (f64, f64, usize)> = BTreeMap::new();
                for c in &contacts {
                    let fn_mag = c.j_n / config.dt_s;
                    let ft_mag = c.j_t1.hypot(c.j_t2) / config.dt_s;
                    let entry = per_body.entry(bodies[c.body_a].id).or_insert((0.0, 0.0, 0));
                    entry.0 += fn_mag;
                    entry.1 += ft_mag;
                    entry.2 += 1;
                }
                for (body_id, (total_normal_force_n, total_tangent_force_n, active_contacts)) in
                    per_body
                {
                    contact_forces.push(ContactForceSample {
                        time_s,
                        body_id,
                        total_normal_force_n,
                        total_tangent_force_n,
                        active_contacts,
                    });
                }
            }
        }
    }

    let mut final_positions_m = BTreeMap::new();
    let mut final_bins = BTreeMap::new();
    let mut jammed_body_ids = BTreeSet::new();
    let mut stall_duration_s = BTreeMap::new();
    for (bi, body) in bodies.iter().enumerate() {
        final_positions_m.insert(body.id, body.pos);
        let bin = classify_bin(body.pos, &scene.catch_bins);
        if max_stall[bi] >= config.jam_stall_duration_s {
            jammed_body_ids.insert(body.id);
            stall_duration_s.insert(body.id, max_stall[bi]);
        }
        final_bins.insert(body.id, bin);
    }

    Ok(ContactSimResult {
        trajectory,
        final_positions_m,
        final_bins,
        contact_forces,
        jam_report: JamReport {
            jammed_body_ids,
            stall_duration_s,
        },
        max_penetration_m,
        total_ccd_substeps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity3() -> [[f64; 3]; 3] {
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    }

    #[test]
    fn pose_scale_and_so3_exp_preserve_orthogonality_and_units() {
        let pose_mm = Se3 {
            rot: so3_exp([0.2, -0.3, 0.5]),
            trans: [125.0, -40.0, 18.8],
        };
        let pose_m = PoseScale::Millimeters.convert_pose(PoseScale::Meters, &pose_mm);
        assert!((pose_m.trans[0] - 0.125).abs() < 1e-12);
        assert!((pose_m.trans[1] + 0.040).abs() < 1e-12);
        assert!((pose_m.trans[2] - 0.0188).abs() < 1e-12);
        let roundtrip = PoseScale::Meters.convert_pose(PoseScale::Millimeters, &pose_m);
        for d in 0..3 {
            assert!((roundtrip.trans[d] - pose_mm.trans[d]).abs() < 1e-12);
        }

        // Check R^T R == I for SO(3) exponential map.
        let rtr = mul_mat3(&transpose3(&pose_mm.rot), &pose_mm.rot);
        for (i, row) in rtr.iter().enumerate() {
            for (j, &val) in row.iter().enumerate() {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((val - target).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn bouncing_sphere_matches_analytical_apex_to_1e4() -> Result<(), Box<dyn std::error::Error>> {
        let h0 = 1.0_f64;
        let radius = 0.05_f64;
        let mass = 1.0_f64;
        let e = 0.8_f64;
        let i_sphere = 0.4 * mass * radius * radius;

        let scene = ContactSceneSpec {
            bodies: vec![ContactBodySpec {
                id: 1,
                name: "sphere".to_string(),
                shape: ContactShape::Sphere { radius_m: radius },
                mass_kg: mass,
                inertia_diag_kg_m2: [i_sphere; 3],
                initial_pos_m: [0.0, 0.0, h0 + radius],
                initial_rot: identity3(),
                initial_vel_m_s: [0.0, 0.0, 0.0],
                initial_omega_rad_s: [0.0, 0.0, 0.0],
                mu_static: 0.0,
                mu_kinetic: 0.0,
                mu_rolling: 0.0,
                restitution: e,
            }],
            static_colliders: vec![StaticColliderSpec {
                name: "floor".to_string(),
                shape: ContactShape::StaticPlane {
                    origin_m: [0.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                },
                mu_static: 0.0,
                mu_kinetic: 0.0,
                mu_rolling: 0.0,
                restitution: e,
            }],
            catch_bins: Vec::new(),
            gravity_m_s2: [0.0, 0.0, -9.81],
        };

        let cfg = ContactSimConfig {
            dt_s: 1e-3,
            steps: 2400,
            pgs_iterations: 16,
            max_ccd_substeps: 8,
            baumgarte_beta: 0.2,
            penetration_slop_m: 1e-6,
            restitution_velocity_threshold_m_s: 0.05,
            jam_speed_threshold_m_s: 0.01,
            jam_stall_duration_s: 10.0,
            record_stride: 1,
        };

        let res = simulate_contact_scene(&scene, &cfg)?;
        let mut apexes = Vec::new();
        for w in res.trajectory.windows(3) {
            let z0 = w[0].poses_m[&1].trans[2] - radius;
            let z1 = w[1].poses_m[&1].trans[2] - radius;
            let z2 = w[2].poses_m[&1].trans[2] - radius;
            if z1 > z0 && z1 >= z2 && z1 > 0.05 {
                apexes.push(z1);
            }
        }
        assert!(
            apexes.len() >= 3,
            "expected at least 3 bounce apexes, got {}",
            apexes.len()
        );
        for (k, &measured) in apexes.iter().take(3).enumerate() {
            let expected = h0 * e.powi(2 * (k as i32 + 1));
            let rel_err = (measured - expected).abs() / expected;
            assert!(
                rel_err < 1e-4,
                "bounce {} apex {measured:.8} vs analytical {expected:.8} (rel_err={rel_err:.3e})",
                k + 1
            );
        }
        Ok(())
    }

    #[test]
    fn rolling_cylinder_on_inclined_plane_matches_exact_acceleration()
    -> Result<(), Box<dyn std::error::Error>> {
        let theta = 20.0_f64.to_radians();
        let g = 9.81_f64;
        let radius = 0.05_f64;
        let thickness = 0.04_f64;
        let mass = 1.0_f64;
        let i_zz = 0.5 * mass * radius * radius;
        let i_xx = (1.0 / 12.0) * mass * (3.0 * radius * radius + thickness * thickness);

        // Plane tilted at 20 deg downhill along +tangent = [cos(theta), 0, -sin(theta)].
        let tangent = [theta.cos(), 0.0, -theta.sin()];
        let normal = [theta.sin(), 0.0, theta.cos()];

        // Rotate cylinder so its local Z axis aligns with world +Y (horizontal across slope).
        let rot_align_y = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]];

        let scene = ContactSceneSpec {
            bodies: vec![ContactBodySpec {
                id: 1,
                name: "solid_cylinder".to_string(),
                shape: ContactShape::CylinderDisk {
                    radius_m: radius,
                    thickness_m: thickness,
                },
                mass_kg: mass,
                inertia_diag_kg_m2: [i_xx, i_xx, i_zz],
                initial_pos_m: scale3(normal, radius),
                initial_rot: rot_align_y,
                initial_vel_m_s: [0.0, 0.0, 0.0],
                initial_omega_rad_s: [0.0, 0.0, 0.0],
                mu_static: 0.6,
                mu_kinetic: 0.5,
                mu_rolling: 0.0,
                restitution: 0.0,
            }],
            static_colliders: vec![StaticColliderSpec {
                name: "incline_20deg".to_string(),
                shape: ContactShape::StaticPlane {
                    origin_m: [0.0, 0.0, 0.0],
                    normal,
                },
                mu_static: 0.6,
                mu_kinetic: 0.5,
                mu_rolling: 0.0,
                restitution: 0.0,
            }],
            catch_bins: Vec::new(),
            gravity_m_s2: [0.0, 0.0, -g],
        };

        let dt = 1e-3;
        let steps = 500;
        let cfg = ContactSimConfig {
            dt_s: dt,
            steps,
            pgs_iterations: 24,
            max_ccd_substeps: 4,
            baumgarte_beta: 0.2,
            penetration_slop_m: 1e-6,
            restitution_velocity_threshold_m_s: 0.05,
            jam_speed_threshold_m_s: 0.001,
            jam_stall_duration_s: 10.0,
            record_stride: 10,
        };

        let res = simulate_contact_scene(&scene, &cfg)?;
        let last = res
            .trajectory
            .last()
            .ok_or("trajectory must contain final step")?;
        let t_total = last.time_s;
        let v_down = dot3(last.linear_velocities_m_s[&1], tangent);
        let a_measured = v_down / t_total;
        let a_exact = (2.0 / 3.0) * g * theta.sin();
        let rel_err = (a_measured - a_exact).abs() / a_exact;
        assert!(
            rel_err < 1e-3,
            "rolling acceleration {a_measured:.6} vs exact {a_exact:.6} (rel_err={rel_err:.3e})"
        );
        Ok(())
    }

    fn make_vertical_baffle_mesh(
        x_m: f64,
        y_half_m: f64,
        z_bottom_m: f64,
        z_top_m: f64,
    ) -> StaticColliderSpec {
        // Solid double-sided vertical divider wall (16 mm thick) separating adjacent catch bins.
        let half_t = 0.008_f64;
        let xm = x_m - half_t;
        let xp = x_m + half_t;
        let positions_m = vec![
            // -X face (stops +X motion)
            [xm, -y_half_m, z_bottom_m],
            [xm, y_half_m, z_bottom_m],
            [xm, y_half_m, z_top_m],
            [xm, -y_half_m, z_top_m],
            // +X face (stops -X rebound from downstream bin)
            [xp, -y_half_m, z_bottom_m],
            [xp, y_half_m, z_bottom_m],
            [xp, y_half_m, z_top_m],
            [xp, -y_half_m, z_top_m],
        ];
        let triangles = vec![[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]];
        StaticColliderSpec {
            name: format!("baffle_x_{x_m:.3}"),
            shape: ContactShape::StaticTriMesh {
                positions_m,
                triangles,
            },
            mu_static: 0.3,
            mu_kinetic: 0.3,
            mu_rolling: 0.0,
            restitution: 0.05,
        }
    }

    #[test]
    fn parametric_coin_sorter_sorts_100_mixed_coins_with_zero_jamming()
    -> Result<(), Box<dyn std::error::Error>> {
        // Tilted Malaysian coin sorter ramp: 15 deg slope, mu = 0.22.
        // Net downhill acceleration a = g*(sin(15 deg) - 0.22*cos(15 deg)) ~ 0.454 m/s^2.
        let theta = 15.0_f64.to_radians();
        let tangent = [theta.cos(), 0.0, -theta.sin()];
        let normal = [theta.sin(), 0.0, theta.cos()];
        let lateral = [0.0, 1.0, 0.0];

        // Ramp origin at upstream feed start; 100 coins queued along s in [0.04, 4.198].
        let origin_m = [0.0, 0.0, 1.40];
        let slot10 = RampSlot {
            bin_name: "10_sen".to_string(),
            start_m: 4.28,
            end_m: 4.46,
            opening_width_m: 0.0195, // 19.5 mm for 18.80 mm 10 sen
        };
        let slot20 = RampSlot {
            bin_name: "20_sen".to_string(),
            start_m: 4.50,
            end_m: 4.68,
            opening_width_m: 0.0214, // 21.4 mm for 20.60 mm 20 sen
        };
        let slot50 = RampSlot {
            bin_name: "50_sen".to_string(),
            start_m: 4.72,
            end_m: 4.90,
            opening_width_m: 0.0235, // 23.5 mm for 22.65 mm 50 sen
        };

        let ramp_point = |s: f64, y: f64, z_off: f64| -> [f64; 3] {
            add3(
                origin_m,
                add3(
                    scale3(tangent, s),
                    add3(scale3(lateral, y), scale3(normal, z_off)),
                ),
            )
        };

        // Rotation aligning coin local +Z with ramp outward normal.
        let coin_rot = [
            [tangent[0], lateral[0], normal[0]],
            [tangent[1], lateral[1], normal[1]],
            [tangent[2], lateral[2], normal[2]],
        ];

        // 34 x 10 sen (18.80 mm), 33 x 20 sen (20.60 mm), 33 x 50 sen (22.65 mm) interleaved.
        let mut coin_specs = Vec::with_capacity(100);
        let mut expected_bins: BTreeMap<usize, String> = BTreeMap::new();
        let mut count_10 = 0usize;
        let mut count_20 = 0usize;
        let mut count_50 = 0usize;
        for idx in 0..100usize {
            let (kind_name, diam_mm, thick_mm, mass_g) = match idx % 3 {
                0 if count_10 < 34 => {
                    count_10 += 1;
                    ("10_sen", 18.80, 1.50, 2.98)
                }
                1 if count_20 < 33 => {
                    count_20 += 1;
                    ("20_sen", 20.60, 1.75, 4.18)
                }
                _ => {
                    count_50 += 1;
                    ("50_sen", 22.65, 1.92, 5.66)
                }
            };
            let radius_m = 0.5 * diam_mm * MM_TO_M;
            let thickness_m = thick_mm * MM_TO_M;
            let mass_kg = mass_g * 1e-3;
            let i_zz = 0.5 * mass_kg * radius_m * radius_m;
            let i_xx =
                (1.0 / 12.0) * mass_kg * (3.0 * radius_m * radius_m + thickness_m * thickness_m);

            // Queue coins from downstream (s=4.198) back to upstream (s=0.040), 42 mm spacing.
            let s_pos = 4.198 - (idx as f64) * 0.042;
            let pos = ramp_point(s_pos, 0.0, 0.5 * thickness_m);
            let body_id = idx + 1;
            expected_bins.insert(body_id, kind_name.to_string());
            coin_specs.push(ContactBodySpec {
                id: body_id,
                name: format!("{kind_name}_{body_id:03}"),
                shape: ContactShape::CylinderDisk {
                    radius_m,
                    thickness_m,
                },
                mass_kg,
                inertia_diag_kg_m2: [i_xx, i_xx, i_zz],
                initial_pos_m: pos,
                initial_rot: coin_rot,
                initial_vel_m_s: scale3(tangent, 0.15),
                initial_omega_rad_s: [0.0; 3],
                mu_static: 0.22,
                mu_kinetic: 0.22,
                mu_rolling: 0.005,
                restitution: 0.08,
            });
        }
        assert_eq!((count_10, count_20, count_50), (34, 33, 33));

        // Catch bin floor below the lowest slot + BVH TriMesh vertical divider baffles.
        let floor_z = 0.05_f64;
        let x10_start = ramp_point(slot10.start_m, 0.0, 0.0)[0];
        let x10_end = ramp_point(slot10.end_m, 0.0, 0.0)[0];
        let z10_start_under = ramp_point(slot10.start_m, 0.0, -0.020)[2];
        let z10_under = ramp_point(slot10.end_m + 0.025, 0.0, -0.020)[2];

        let x20_end = ramp_point(slot20.end_m, 0.0, 0.0)[0];
        let z20_under = ramp_point(slot20.end_m + 0.025, 0.0, -0.020)[2];

        let x50_end = ramp_point(slot50.end_m, 0.0, 0.0)[0];
        let z50_under = ramp_point(slot50.end_m + 0.025, 0.0, -0.020)[2];

        let div_10_start = x10_start - 0.025;
        let div_10_20 = x10_end + 0.015;
        let div_20_50 = x20_end + 0.015;
        let div_50_end = x50_end + 0.025;
        let bin_y_half = 0.06_f64;

        let static_colliders = vec![
            StaticColliderSpec {
                name: "malaysian_coin_ramp".to_string(),
                shape: ContactShape::StaticSlottedRamp {
                    origin_m,
                    tangent,
                    normal,
                    lateral,
                    length_m: 5.05,
                    width_m: 0.024,
                    slots: vec![slot10, slot20, slot50],
                },
                mu_static: 0.22,
                mu_kinetic: 0.22,
                mu_rolling: 0.005,
                restitution: 0.05,
            },
            StaticColliderSpec {
                name: "bin_floor".to_string(),
                shape: ContactShape::StaticPlane {
                    origin_m: [0.0, 0.0, floor_z],
                    normal: [0.0, 0.0, 1.0],
                },
                mu_static: 0.5,
                mu_kinetic: 0.4,
                mu_rolling: 0.02,
                restitution: 0.05,
            },
            StaticColliderSpec {
                name: "bin_wall_neg_y".to_string(),
                shape: ContactShape::StaticPlane {
                    origin_m: [0.0, -bin_y_half, floor_z],
                    normal: [0.0, 1.0, 0.0],
                },
                mu_static: 0.3,
                mu_kinetic: 0.3,
                mu_rolling: 0.0,
                restitution: 0.05,
            },
            StaticColliderSpec {
                name: "bin_wall_pos_y".to_string(),
                shape: ContactShape::StaticPlane {
                    origin_m: [0.0, bin_y_half, floor_z],
                    normal: [0.0, -1.0, 0.0],
                },
                mu_static: 0.3,
                mu_kinetic: 0.3,
                mu_rolling: 0.0,
                restitution: 0.05,
            },
            make_vertical_baffle_mesh(div_10_start, bin_y_half, floor_z, z10_start_under),
            make_vertical_baffle_mesh(div_10_20, bin_y_half, floor_z, z10_under),
            make_vertical_baffle_mesh(div_20_50, bin_y_half, floor_z, z20_under),
            StaticColliderSpec {
                name: "bin_50_endstop".to_string(),
                shape: ContactShape::StaticPlane {
                    origin_m: [div_50_end, 0.0, floor_z],
                    normal: [-1.0, 0.0, 0.0],
                },
                mu_static: 0.3,
                mu_kinetic: 0.3,
                mu_rolling: 0.0,
                restitution: 0.05,
            },
        ];

        let catch_bins = vec![
            CatchBinSpec {
                name: "10_sen".to_string(),
                min_m: [div_10_start, -bin_y_half - 0.005, floor_z - 0.01],
                max_m: [div_10_20, bin_y_half + 0.005, z10_under + 0.01],
            },
            CatchBinSpec {
                name: "20_sen".to_string(),
                min_m: [div_10_20, -bin_y_half - 0.005, floor_z - 0.01],
                max_m: [div_20_50, bin_y_half + 0.005, z20_under + 0.01],
            },
            CatchBinSpec {
                name: "50_sen".to_string(),
                min_m: [div_20_50, -bin_y_half - 0.005, floor_z - 0.01],
                max_m: [div_50_end, bin_y_half + 0.005, z50_under + 0.01],
            },
        ];

        let scene = ContactSceneSpec {
            bodies: coin_specs,
            static_colliders,
            catch_bins,
            gravity_m_s2: [0.0, 0.0, -9.81],
        };

        let cfg = ContactSimConfig {
            dt_s: 2e-3,
            steps: 2700, // 5.4 seconds total
            pgs_iterations: 20,
            max_ccd_substeps: 6,
            baumgarte_beta: 0.2,
            penetration_slop_m: 1e-5,
            restitution_velocity_threshold_m_s: 0.05,
            jam_speed_threshold_m_s: 0.01,
            jam_stall_duration_s: 0.5,
            record_stride: 250,
        };

        let res = simulate_contact_scene(&scene, &cfg)?;
        assert!(
            res.jam_report.jammed_body_ids.is_empty(),
            "expected 0 jams, got jammed bodies: {:?}; positions: {:?}",
            res.jam_report,
            res.jam_report
                .jammed_body_ids
                .iter()
                .map(|id| (*id, res.final_positions_m[id], res.final_bins[id].clone()))
                .collect::<Vec<_>>()
        );

        let mut sorted_correct = 0usize;
        for (&body_id, expected_bin) in &expected_bins {
            let pos = res.final_positions_m[&body_id];
            assert!(
                pos[2] >= floor_z - 0.005,
                "coin {body_id} tunneled below catch bin floor (z={:.4})",
                pos[2]
            );
            let actual_bin = res.final_bins.get(&body_id).and_then(Option::as_deref);
            if actual_bin != Some(expected_bin.as_str()) {
                let trace: Vec<(f64, [f64; 3], [f64; 3])> = res
                    .trajectory
                    .iter()
                    .take(15)
                    .map(|st| {
                        (
                            st.time_s,
                            st.poses_m[&body_id].trans,
                            st.linear_velocities_m_s[&body_id],
                        )
                    })
                    .collect();
                assert_eq!(
                    actual_bin,
                    Some(expected_bin.as_str()),
                    "coin {body_id} landed in {actual_bin:?} instead of {expected_bin} (pos={pos:?}, trace={trace:?})"
                );
            }
            sorted_correct += 1;
        }
        assert_eq!(sorted_correct, 100);
        Ok(())
    }
}
