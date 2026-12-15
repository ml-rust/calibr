//! Simulation study kinds and setup state.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use calibr::model::BodyId;
use calibr::sim::{
    BearingProfile, ContactPairResult, ElementOrder, ForceDistribution, HAdaptiveStep,
    IsotropicMaterial, LoadCsys, RemoteCoupling, StaticFeaResult, StressProbeResult, TetMesh,
    TorqueCoupling,
};
use calibr::view::FeaPlotMode;
use matlr::{ElasticLaw, FailureCriterion, MaterialCategory, MaterialRegistry, SolidMaterial};
use serde::{Deserialize, Serialize};

/// Cached physical mass and volume properties for the current `geometry_revision`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MassPropsCache {
    pub(super) geometry_revision: u64,
    pub(super) summary: String,
}

/// Structural FEA study formulation selectable in `InspectorPanel::SimSetup`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum SimStudyKind {
    /// Isotropic linear-elastic static Von Mises stress study.
    #[default]
    Static,
    /// Undamped natural vibration modal frequency study.
    Modal,
    /// Linearized eigenvalue structural buckling study.
    Buckling,
    /// Automatic h-adaptive mesh convergence study.
    HAdaptive,
    /// Orthotropic 3D-printed / composite static study with Tsai-Wu failure evaluation.
    Orthotropic,
    /// Weakly coupled steady-state thermo-mechanical stress study.
    ThermoMech,
    /// Steady-state isotropic thermal conduction study.
    Thermal,
    /// SIMP density-based topology optimization study.
    Simp,
    /// Multi-body or surface contact static study with Coulomb friction.
    Contact,
    /// Two-step bolt preload and flange separation static study.
    BoltPreload,
    /// Incremental J2 von Mises bilinear elastoplasticity study.
    Elastoplastic,
}

impl SimStudyKind {
    /// All 11 FEA study kinds in canonical selector order.
    pub const ALL: [Self; 11] = [
        Self::Static,
        Self::Modal,
        Self::Buckling,
        Self::HAdaptive,
        Self::Orthotropic,
        Self::ThermoMech,
        Self::Thermal,
        Self::Simp,
        Self::Contact,
        Self::BoltPreload,
        Self::Elastoplastic,
    ];

    /// Compact selector chip label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Static => "Static",
            Self::Modal => "Modal",
            Self::Buckling => "Buckling",
            Self::HAdaptive => "h-Adaptive",
            Self::Orthotropic => "Orthotropic",
            Self::ThermoMech => "Thermo-Mech",
            Self::Thermal => "Thermal",
            Self::Simp => "SIMP Topology",
            Self::Contact => "Contact",
            Self::BoltPreload => "Bolt Preload",
            Self::Elastoplastic => "Elastoplastic",
        }
    }

    /// Canonical snake_case slug.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::Modal => "modal",
            Self::Buckling => "buckling",
            Self::HAdaptive => "h_adaptive",
            Self::Orthotropic => "orthotropic",
            Self::ThermoMech => "thermo_mech",
            Self::Thermal => "thermal",
            Self::Simp => "simp",
            Self::Contact => "contact",
            Self::BoltPreload => "bolt_preload",
            Self::Elastoplastic => "elastoplastic",
        }
    }
}

const fn default_fos_threshold() -> f64 {
    2.0
}

/// Structural load formulation applied on a load target in [`SimSetupState`].
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum SimLoadKind {
    /// Total force `[Fx, Fy, Fz]` distributed evenly across all nodes/triangles on the target.
    #[default]
    DistributedForce,
    /// Uniform normal surface pressure in `MPa` acting inward along `-face_normal`.
    Pressure,
    /// Concentrated `[Fx, Fy, Fz]` force applied to a 3D point or target face centroid.
    PointForce,
    /// Rotational torque/moment in `N·m` about `(axis_origin_mm, axis_dir)`.
    Torque,
    /// Hydrostatic normal pressure `p(x) = p0 + rho * g . (x - ref_point)`.
    Hydrostatic,
    /// Consistent compression-only bearing load on cylindrical bore/pin faces.
    Bearing,
    /// Remote force and moment applied at `ref_point_mm` and coupled via RBE2/RBE3.
    RemoteForce,
    /// Volumetric gravitational body load `rho * g`.
    Gravity,
    /// Volumetric centrifugal and Euler angular-acceleration body load.
    Centrifugal,
}

impl SimLoadKind {
    /// All 9 structural load types in canonical selector order.
    pub const ALL: [Self; 9] = [
        Self::DistributedForce,
        Self::Pressure,
        Self::PointForce,
        Self::Torque,
        Self::Hydrostatic,
        Self::Bearing,
        Self::RemoteForce,
        Self::Gravity,
        Self::Centrifugal,
    ];

    /// Human-readable dropdown label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::DistributedForce => "Distributed Force",
            Self::Pressure => "Normal Pressure",
            Self::PointForce => "Point Load",
            Self::Torque => "Torque / Moment",
            Self::Hydrostatic => "Hydrostatic Pressure",
            Self::Bearing => "Bearing Load",
            Self::RemoteForce => "Remote Force",
            Self::Gravity => "Gravity",
            Self::Centrifugal => "Centrifugal",
        }
    }

    /// Semantic option slug suffix (`sim.load_kind.<slug>`).
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::DistributedForce => "distributed",
            Self::Pressure => "pressure",
            Self::PointForce => "point",
            Self::Torque => "torque",
            Self::Hydrostatic => "hydrostatic",
            Self::Bearing => "bearing",
            Self::RemoteForce => "remote",
            Self::Gravity => "gravity",
            Self::Centrifugal => "centrifugal",
        }
    }

    /// Magnitude input row label in `SimSetup`.
    #[must_use]
    pub const fn field_label(self) -> &'static str {
        match self {
            Self::DistributedForce => "Force Fz",
            Self::Pressure => "Pressure",
            Self::PointForce => "Point Fz",
            Self::Torque => "Torque",
            Self::Hydrostatic => "Ref Pressure p0",
            Self::Bearing => "Bearing Force",
            Self::RemoteForce => "Remote Force",
            Self::Gravity => "Gravity g",
            Self::Centrifugal => "Angular Vel ω",
        }
    }

    /// Engineering unit badge for the active load magnitude input.
    #[must_use]
    pub const fn unit_label(self) -> &'static str {
        match self {
            Self::DistributedForce | Self::PointForce | Self::Bearing | Self::RemoteForce => "N",
            Self::Pressure | Self::Hydrostatic => "MPa",
            Self::Torque => "N·m",
            Self::Gravity => "m/s²",
            Self::Centrifugal => "rad/s",
        }
    }

    /// Compact suffix displayed on 3D viewport load callouts.
    #[must_use]
    pub const fn callout_tag(self) -> &'static str {
        match self {
            Self::DistributedForce => "Distributed",
            Self::Pressure => "Pressure",
            Self::PointForce => "Point",
            Self::Torque => "Torque",
            Self::Hydrostatic => "Hydrostatic",
            Self::Bearing => "Bearing",
            Self::RemoteForce => "Remote",
            Self::Gravity => "Gravity",
            Self::Centrifugal => "Centrifugal",
        }
    }
}

const fn default_pressure_mpa() -> f64 {
    1.0
}

const fn default_torque_nm() -> f64 {
    10.0
}

const fn default_true() -> bool {
    true
}

const fn default_fix_all() -> [bool; 3] {
    [true, true, true]
}

const fn default_axis_z() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}

const fn default_neg_z() -> [f64; 3] {
    [0.0, 0.0, -1.0]
}

const fn default_force_n() -> [f64; 3] {
    [0.0, 0.0, -1000.0]
}

const fn default_load_csys() -> LoadCsys {
    LoadCsys::Global
}

const fn default_winkler_kn() -> f64 {
    10.0
}

const fn default_fluid_density() -> f64 {
    1000.0
}

const fn default_gravity() -> [f64; 3] {
    [0.0, 0.0, -9.806_65]
}

const fn default_bearing_profile() -> BearingProfile {
    BearingProfile::Cosine
}

const fn default_bearing_force() -> f64 {
    1000.0
}

const fn default_growth_rate() -> f64 {
    1.35
}

const fn default_thermal_temp_c() -> f64 {
    65.0
}

const fn default_heat_flux_w_m2() -> f64 {
    5000.0
}

const fn default_convection_h() -> f64 {
    25.0
}

const fn default_friction_coeff() -> f64 {
    0.2
}

const fn default_contact_stiffness() -> f64 {
    10_000.0
}

const fn default_bolt_preload_n() -> f64 {
    5_000.0
}

const fn default_bolt_lock_stiffness() -> f64 {
    1_000_000.0
}

/// Thermal boundary condition formulation in [`SimSetupState`].
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum SimThermalBcKind {
    /// Prescribed nodal temperature in degrees Celsius.
    #[default]
    FixedTemp,
    /// Convective (Robin) film coefficient and ambient temperature.
    Convection,
    /// Normal surface heat flux in `W/m^2`.
    HeatFlux,
}

impl SimThermalBcKind {
    /// All 3 thermal BC kinds in canonical order.
    pub const ALL: [Self; 3] = [Self::FixedTemp, Self::Convection, Self::HeatFlux];

    /// Human-readable label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::FixedTemp => "Fixed Temp",
            Self::Convection => "Convection",
            Self::HeatFlux => "Heat Flux",
        }
    }

    /// Canonical snake_case slug.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::FixedTemp => "fixed_temp",
            Self::Convection => "convection",
            Self::HeatFlux => "heat_flux",
        }
    }
}

/// Single thermal boundary condition item for `Thermal` and `ThermoMech` studies.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimThermalBcItem {
    /// Unique thermal BC identifier.
    pub id: u64,
    /// Display name.
    pub name: String,
    /// Whether this BC participates in thermal solves.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Thermal BC formulation.
    #[serde(default)]
    pub kind: SimThermalBcKind,
    /// Target boundary region.
    #[serde(default)]
    pub target: SimTargetRegion,
    /// Prescribed temperature (`FixedTemp`) or ambient temperature (`Convection`) in `degC`.
    #[serde(default = "default_thermal_temp_c")]
    pub temperature_c: f64,
    /// Normal surface heat flux in `W/m^2` (`HeatFlux`).
    #[serde(default = "default_heat_flux_w_m2")]
    pub heat_flux_w_m2: f64,
    /// Convective film coefficient `h` in `W/(m^2*K)` (`Convection`).
    #[serde(default = "default_convection_h")]
    pub convection_h_w_m2k: f64,
}

impl Default for SimThermalBcItem {
    fn default() -> Self {
        Self {
            id: 1,
            name: "Thermal BC 1".to_owned(),
            enabled: true,
            kind: SimThermalBcKind::FixedTemp,
            target: SimTargetRegion::default(),
            temperature_c: default_thermal_temp_c(),
            heat_flux_w_m2: default_heat_flux_w_m2(),
            convection_h_w_m2k: default_convection_h(),
        }
    }
}

/// Configuration for SIMP density-based topology optimization in [`SimSetupState`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SimSimpConfig {
    /// Target material volume fraction in `(0.0, 1.0]`.
    pub volume_fraction: f64,
    /// SIMP penalization exponent `p >= 1.0`.
    pub penalty: f64,
    /// Sensitivity filter radius in millimeters (`>= 0.0`).
    pub filter_radius_mm: f64,
    /// Maximum OC iterations (`>= 1`).
    pub max_iterations: usize,
    /// Relative density visibility threshold in `[0.0, 1.0]` for retained 3D elements.
    pub density_threshold: f64,
}

impl Default for SimSimpConfig {
    fn default() -> Self {
        Self {
            volume_fraction: 0.4,
            penalty: 3.0,
            filter_radius_mm: 4.0,
            max_iterations: 20,
            density_threshold: 0.5,
        }
    }
}

impl SimSimpConfig {
    /// Converts into [`calibr::sim::SimpConfig`] clamped to valid solver bounds.
    #[must_use]
    pub fn to_solver_config(self) -> calibr::sim::SimpConfig {
        calibr::sim::SimpConfig {
            volume_fraction: if self.volume_fraction.is_finite() {
                self.volume_fraction.clamp(0.05, 1.0)
            } else {
                0.4
            },
            penalty: if self.penalty.is_finite() {
                self.penalty.clamp(1.0, 6.0)
            } else {
                3.0
            },
            filter_radius_mm: if self.filter_radius_mm.is_finite() {
                self.filter_radius_mm.max(0.0)
            } else {
                4.0
            },
            max_iterations: self.max_iterations.clamp(1, 200),
            tol: 1e-3,
        }
    }
}

/// Contact interface formulation in [`SimSetupState`].
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum SimContactMode {
    /// Coulomb frictional contact (`mu > 0`).
    #[default]
    Frictional,
    /// Frictionless unilateral contact (`mu = 0`).
    Frictionless,
    /// High-friction bonded penalty tie.
    Bonded,
}

impl SimContactMode {
    /// All 3 contact modes in canonical order.
    pub const ALL: [Self; 3] = [Self::Frictional, Self::Frictionless, Self::Bonded];

    /// Human-readable label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Frictional => "Frictional",
            Self::Frictionless => "Frictionless",
            Self::Bonded => "Bonded",
        }
    }

    /// Canonical snake_case slug.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Frictional => "frictional",
            Self::Frictionless => "frictionless",
            Self::Bonded => "bonded",
        }
    }
}

/// Master/slave surface contact pair specification in [`SimSetupState`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimContactItem {
    /// Unique contact item identifier.
    pub id: u64,
    /// Display name.
    pub name: String,
    /// Whether this contact pair participates in `Contact` solves.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Contact formulation (`Frictional`, `Frictionless`, `Bonded`).
    #[serde(default)]
    pub mode: SimContactMode,
    /// Master face collector target.
    #[serde(default)]
    pub master_target: SimTargetRegion,
    /// Slave face collector target.
    #[serde(default)]
    pub slave_target: SimTargetRegion,
    /// Coulomb friction coefficient (`mu >= 0`).
    #[serde(default = "default_friction_coeff")]
    pub friction_coeff: f64,
    /// Normal penalty stiffness `k_n` in `N/mm` (`> 0`).
    #[serde(default = "default_contact_stiffness")]
    pub normal_stiffness_n_per_mm: f64,
}

impl Default for SimContactItem {
    fn default() -> Self {
        Self {
            id: 1,
            name: "Contact 1".to_owned(),
            enabled: true,
            mode: SimContactMode::Frictional,
            master_target: SimTargetRegion::default(),
            slave_target: SimTargetRegion::default(),
            friction_coeff: default_friction_coeff(),
            normal_stiffness_n_per_mm: default_contact_stiffness(),
        }
    }
}

/// Pretension bolt specification in [`SimSetupState`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimBoltPreloadItem {
    /// Unique bolt preload identifier.
    pub id: u64,
    /// Display name.
    pub name: String,
    /// Whether this bolt participates in `BoltPreload` solves.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Target bolt face or cylindrical bore collector.
    #[serde(default)]
    pub target: SimTargetRegion,
    /// Axial bolt pretension force in Newtons (`> 0`).
    #[serde(default = "default_bolt_preload_n")]
    pub preload_force_n: f64,
    /// Optional explicit unit bolt axis (`None` infers from target face normal or cylinder axis).
    #[serde(default)]
    pub bolt_axis: Option<[f64; 3]>,
    /// Kinematic locking penalty stiffness in `N/mm` (`> 0`).
    #[serde(default = "default_bolt_lock_stiffness")]
    pub lock_stiffness_n_per_mm: f64,
}

impl Default for SimBoltPreloadItem {
    fn default() -> Self {
        Self {
            id: 1,
            name: "Bolt 1".to_owned(),
            enabled: true,
            target: SimTargetRegion::default(),
            preload_force_n: default_bolt_preload_n(),
            bolt_axis: None,
            lock_stiffness_n_per_mm: default_bolt_lock_stiffness(),
        }
    }
}

/// J2 von Mises bilinear elastoplastic material parameters in [`SimSetupState`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SimPlasticConfig {
    /// Post-yield uniaxial tangent modulus `E_t` in MPa (`0 <= E_t < E`).
    pub tangent_modulus_mpa: f64,
    /// Number of equal incremental Newton-Raphson load steps (`>= 1`).
    pub num_load_steps: usize,
}

impl Default for SimPlasticConfig {
    fn default() -> Self {
        Self {
            tangent_modulus_mpa: 1_500.0,
            num_load_steps: 6,
        }
    }
}

impl SimPlasticConfig {
    /// Computes isotropic linear plastic hardening modulus `H = E * E_t / (E - E_t)` in MPa.
    #[must_use]
    pub fn hardening_modulus_mpa(self, youngs_modulus_mpa: f64) -> f64 {
        let e = youngs_modulus_mpa.max(1.0);
        let et = if self.tangent_modulus_mpa.is_finite() {
            self.tangent_modulus_mpa.clamp(0.0, e * 0.99)
        } else {
            0.0
        };
        e * et / (e - et)
    }
}

/// Geometric target region for a structural support, load, or mesh control item.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SimTargetRegion {
    /// One or more boundary face labels (`"Face N (Body M)"`, `"X-min"`, `"X-max"`, etc.).
    Faces(Vec<String>),
    /// Circular patch of diameter `diameter_mm` centered at `center_mm` on `face`.
    CircularPatch {
        /// Host face label (`"Face N (Body M)"` or extremal face set).
        face: String,
        /// Patch center `[x, y, z]` in millimeters.
        center_mm: [f64; 3],
        /// Patch diameter in millimeters (`> 0`).
        diameter_mm: f64,
    },
    /// Oriented rectangular patch of dimensions `width_mm x height_mm` on `face`.
    RectPatch {
        /// Host face label (`"Face N (Body M)"` or extremal face set).
        face: String,
        /// Patch center `[x, y, z]` in millimeters.
        center_mm: [f64; 3],
        /// Full width along `tangent_u` in millimeters (`> 0`).
        width_mm: f64,
        /// Full height perpendicular to `tangent_u` in millimeters (`> 0`).
        height_mm: f64,
        /// Preferred in-plane U tangent direction vector.
        tangent_u: [f64; 3],
    },
    /// Concentrated 3D point coordinate `[x, y, z]` in millimeters.
    Point {
        /// 3D point coordinates in millimeters.
        pos_mm: [f64; 3],
    },
    /// Entire solid body domain (used by volumetric body loads such as `Gravity` and `Centrifugal`).
    AllBodies,
}

impl Default for SimTargetRegion {
    fn default() -> Self {
        Self::Faces(Vec::new())
    }
}

impl SimTargetRegion {
    /// Returns `true` when this target holds no selected faces or invalid empty host face.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Faces(faces) => faces.iter().all(|f| f.trim().is_empty()),
            Self::CircularPatch { face, .. } | Self::RectPatch { face, .. } => {
                face.trim().is_empty()
            }
            Self::Point { .. } | Self::AllBodies => false,
        }
    }

    /// Returns a compact legacy face-set label representing this target.
    #[must_use]
    pub fn primary_label(&self) -> String {
        match self {
            Self::Faces(faces) => faces
                .iter()
                .find(|f| !f.trim().is_empty())
                .cloned()
                .unwrap_or_default(),
            Self::CircularPatch { face, .. } | Self::RectPatch { face, .. } => face.clone(),
            Self::Point { pos_mm } => {
                format!(
                    "Point ({:.1}, {:.1}, {:.1})",
                    pos_mm[0], pos_mm[1], pos_mm[2]
                )
            }
            Self::AllBodies => "All Bodies".to_owned(),
        }
    }

    /// Assigns a face label onto this target, preserving patch geometry when already a patch.
    pub fn set_primary_face(&mut self, face_label: String) {
        match self {
            Self::Faces(faces) => {
                faces.clear();
                if !face_label.trim().is_empty() {
                    faces.push(face_label);
                }
            }
            Self::CircularPatch { face, .. } | Self::RectPatch { face, .. } => {
                *face = face_label;
            }
            Self::Point { .. } | Self::AllBodies => {
                *self = Self::Faces(if face_label.trim().is_empty() {
                    Vec::new()
                } else {
                    vec![face_label]
                });
            }
        }
    }
}

/// Structural restraint formulation for a [`SimSupportItem`].
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum SimSupportKind {
    /// Fully clamped (`ux = uy = uz = 0`).
    #[default]
    Fixed,
    /// Frictionless roller (`u . n = 0`) allowing tangential sliding.
    Roller,
    /// Cylindrical pin support with independent `[radial, axial, tangential]` restraint toggles.
    Pin,
    /// Prescribed displacement along selected axes in `csys`.
    PrescribedDisplacement,
    /// Planar symmetry restraint (`u . n = 0`).
    Symmetry,
    /// Elastic Winkler surface foundation with normal/tangential stiffness (`N/mm^3`).
    ElasticWinkler,
}

impl SimSupportKind {
    /// All 6 structural support formulations in canonical order.
    pub const ALL: [Self; 6] = [
        Self::Fixed,
        Self::Roller,
        Self::Pin,
        Self::PrescribedDisplacement,
        Self::Symmetry,
        Self::ElasticWinkler,
    ];

    /// Human-readable display label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Fixed => "Fixed",
            Self::Roller => "Roller",
            Self::Pin => "Pin",
            Self::PrescribedDisplacement => "Prescribed Disp.",
            Self::Symmetry => "Symmetry",
            Self::ElasticWinkler => "Elastic Winkler",
        }
    }

    /// Canonical snake_case slug.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Roller => "roller",
            Self::Pin => "pin",
            Self::PrescribedDisplacement => "prescribed_displacement",
            Self::Symmetry => "symmetry",
            Self::ElasticWinkler => "elastic_winkler",
        }
    }
}

/// Single configurable structural support boundary condition in [`SimSetupState`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimSupportItem {
    /// Unique support item identifier within the study.
    pub id: u64,
    /// Display name (for example `"Support 1"`).
    pub name: String,
    /// Whether this support participates in meshing, solving, and 3D glyph rendering.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Support formulation (`Fixed`, `Roller`, `Pin`, `PrescribedDisplacement`, `Symmetry`, `ElasticWinkler`).
    #[serde(default)]
    pub kind: SimSupportKind,
    /// Target geometric region for this support.
    #[serde(default)]
    pub target: SimTargetRegion,
    /// Optional explicit unit normal override for `Roller` and `Symmetry`.
    #[serde(default)]
    pub normal: Option<[f64; 3]>,
    /// Cylindrical `Pin` radial restraint (`u_r = 0`).
    #[serde(default = "default_true")]
    pub radial_fixed: bool,
    /// Cylindrical `Pin` axial restraint (`u_z = 0`).
    #[serde(default)]
    pub axial_fixed: bool,
    /// Cylindrical `Pin` circumferential restraint (`u_theta = 0`).
    #[serde(default)]
    pub tangential_fixed: bool,
    /// Axis origin `[x, y, z]` in millimeters for `Pin`.
    #[serde(default)]
    pub axis_origin_mm: [f64; 3],
    /// Axis direction vector for `Pin`.
    #[serde(default = "default_axis_z")]
    pub axis_dir: [f64; 3],
    /// Restrained axes `[X, Y, Z]` for `PrescribedDisplacement`.
    #[serde(default = "default_fix_all")]
    pub fix_xyz: [bool; 3],
    /// Prescribed displacement components `[ux, uy, uz]` in millimeters for `PrescribedDisplacement`.
    #[serde(default)]
    pub disp_mm: [f64; 3],
    /// Coordinate frame interpreting `fix_xyz` and `disp_mm` for `PrescribedDisplacement`.
    #[serde(default = "default_load_csys")]
    pub csys: LoadCsys,
    /// Normal elastic foundation stiffness `k_n` in `N/mm^3` for `ElasticWinkler`.
    #[serde(default = "default_winkler_kn")]
    pub k_n_n_mm3: f64,
    /// Tangential elastic foundation stiffness `k_t` in `N/mm^3` for `ElasticWinkler`.
    #[serde(default)]
    pub k_t_n_mm3: f64,
}

impl Default for SimSupportItem {
    fn default() -> Self {
        Self {
            id: 1,
            name: "Support 1".to_owned(),
            enabled: true,
            kind: SimSupportKind::Fixed,
            target: SimTargetRegion::default(),
            normal: None,
            radial_fixed: true,
            axial_fixed: false,
            tangential_fixed: false,
            axis_origin_mm: [0.0, 0.0, 0.0],
            axis_dir: default_axis_z(),
            fix_xyz: default_fix_all(),
            disp_mm: [0.0, 0.0, 0.0],
            csys: default_load_csys(),
            k_n_n_mm3: default_winkler_kn(),
            k_t_n_mm3: 0.0,
        }
    }
}

/// Single configurable structural load item in [`SimSetupState`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimLoadItem {
    /// Unique load item identifier within the study.
    pub id: u64,
    /// Display name (for example `"Load 1"`).
    pub name: String,
    /// Whether this load participates in meshing, solving, and 3D glyph rendering.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Structural load formulation.
    #[serde(default)]
    pub kind: SimLoadKind,
    /// Target geometric region for this load.
    #[serde(default)]
    pub target: SimTargetRegion,
    /// Directional preset for vector force loads.
    #[serde(default)]
    pub direction: SimLoadDirection,
    /// Force vector `[Fx, Fy, Fz]` in Newtons (or traction in MPa when `distribution == TractionMpa`).
    #[serde(default = "default_force_n")]
    pub force_n: [f64; 3],
    /// Coordinate frame interpreting `force_n`.
    #[serde(default = "default_load_csys")]
    pub csys: LoadCsys,
    /// Total resultant vs direct traction intensity for `DistributedForce`.
    #[serde(default)]
    pub distribution: ForceDistribution,
    /// Uniform normal surface pressure in `MPa` (`Pressure`), or reference pressure `p0` (`Hydrostatic`).
    #[serde(default = "default_pressure_mpa")]
    pub pressure_mpa: f64,
    /// Rotational torque/moment in `N·m` about `(axis_origin_mm, axis_dir)` for `Torque`.
    #[serde(default = "default_torque_nm")]
    pub torque_nm: f64,
    /// Coupling formulation for `Torque` (`ConsistentCouple`, `RigidRbe2`, `DistributingRbe3`).
    #[serde(default)]
    pub torque_coupling: TorqueCoupling,
    /// Reference/axis origin `[x, y, z]` in millimeters (`Hydrostatic`, `Bearing`, `RemoteForce`, `Centrifugal`).
    #[serde(default)]
    pub ref_point_mm: [f64; 3],
    /// Axis direction vector (`Bearing`, `Centrifugal`).
    #[serde(default = "default_axis_z")]
    pub axis_dir: [f64; 3],
    /// Optional explicit torque/bearing/centrifugal axis origin (`None` derives from target face centroid).
    #[serde(default)]
    pub axis_origin_mm: Option<[f64; 3]>,
    /// Optional explicit torque axis direction (`None` derives from target face outward normal).
    #[serde(default)]
    pub torque_axis_dir: Option<[f64; 3]>,
    /// Fluid mass density in `kg/m^3` for `Hydrostatic`.
    #[serde(default = "default_fluid_density")]
    pub fluid_density_kg_m3: f64,
    /// Gravitational acceleration `[gx, gy, gz]` in `m/s^2` (`Hydrostatic`, `Gravity`).
    #[serde(default = "default_gravity")]
    pub gravity_m_s2: [f64; 3],
    /// Clamps negative suction pressure to zero when `true` (`Hydrostatic`).
    #[serde(default = "default_true")]
    pub compressive_only: bool,
    /// Bearing radial load direction vector (`Bearing`).
    #[serde(default = "default_neg_z")]
    pub bearing_load_dir: [f64; 3],
    /// Bearing contact pressure profile (`Bearing`).
    #[serde(default = "default_bearing_profile")]
    pub bearing_profile: BearingProfile,
    /// Total bearing resultant force in Newtons (`Bearing`).
    #[serde(default = "default_bearing_force")]
    pub bearing_total_force_n: f64,
    /// Remote moment vector `[Mx, My, Mz]` in `N·m` (`RemoteForce`).
    #[serde(default)]
    pub remote_moment_nm: [f64; 3],
    /// Remote coupling formulation (`RemoteForce`).
    #[serde(default)]
    pub remote_coupling: RemoteCoupling,
    /// Angular velocity `omega` in `rad/s` (`Centrifugal`).
    #[serde(default)]
    pub omega_rad_s: f64,
    /// Angular acceleration `alpha` in `rad/s^2` (`Centrifugal`).
    #[serde(default)]
    pub alpha_rad_s2: f64,
}

impl Default for SimLoadItem {
    fn default() -> Self {
        Self {
            id: 1,
            name: "Load 1".to_owned(),
            enabled: true,
            kind: SimLoadKind::DistributedForce,
            target: SimTargetRegion::default(),
            direction: SimLoadDirection::GlobalNegZ,
            force_n: default_force_n(),
            csys: default_load_csys(),
            distribution: ForceDistribution::Total,
            pressure_mpa: default_pressure_mpa(),
            torque_nm: default_torque_nm(),
            torque_coupling: TorqueCoupling::ConsistentCouple,
            ref_point_mm: [0.0, 0.0, 0.0],
            axis_dir: default_axis_z(),
            axis_origin_mm: None,
            torque_axis_dir: None,
            fluid_density_kg_m3: default_fluid_density(),
            gravity_m_s2: default_gravity(),
            compressive_only: true,
            bearing_load_dir: default_neg_z(),
            bearing_profile: default_bearing_profile(),
            bearing_total_force_n: default_bearing_force(),
            remote_moment_nm: [0.0, 0.0, 0.0],
            remote_coupling: RemoteCoupling::DeformableRbe3,
            omega_rad_s: 0.0,
            alpha_rad_s2: 0.0,
        }
    }
}

/// Local mesh refinement control attached to a target face, patch, or 3D point in [`SimSetupState`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimMeshControlItem {
    /// Unique mesh control identifier within the study.
    pub id: u64,
    /// Display name (for example `"Control 1"`).
    pub name: String,
    /// Whether this mesh control is active during meshing and solving.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Target geometric region (`Faces`, `CircularPatch`, `RectPatch`, or `Point`).
    #[serde(default)]
    pub target: SimTargetRegion,
    /// Target local element edge length in millimeters (`> 0`).
    pub target_edge_mm: f64,
    /// Geometric Lipschitz gradation rate (`> 1.0`, default `1.35`).
    #[serde(default = "default_growth_rate")]
    pub growth_rate: f64,
    /// Optional explicit spherical refinement radius around a `Point` target in millimeters.
    #[serde(default)]
    pub radius_mm: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LegacySimSnapshot {
    fixed_set: String,
    load_set: String,
    load_kind: SimLoadKind,
    load_direction: SimLoadDirection,
    load_force_n: [f64; 3],
    load_pressure_mpa: f64,
    load_torque_nm: f64,
}

/// Explicit directional basis for structural force loads in `SimSetup`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum SimLoadDirection {
    /// Global `-Z` (`[0, 0, -1]`).
    #[default]
    GlobalNegZ,
    /// Global `+Z` (`[0, 0, 1]`).
    GlobalPosZ,
    /// Global `-X` (`[-1, 0, 0]`).
    GlobalNegX,
    /// Global `+X` (`[1, 0, 0]`).
    GlobalPosX,
    /// Global `-Y` (`[0, -1, 0]`).
    GlobalNegY,
    /// Global `+Y` (`[0, 1, 0]`).
    GlobalPosY,
    /// Inward normal to the selected load face (`-face_normal`).
    NormalToFace,
    /// Arbitrary user-specified `[Fx, Fy, Fz]` vector.
    CustomVector,
}

impl SimLoadDirection {
    /// All 8 force direction presets in canonical selector order.
    pub const ALL: [Self; 8] = [
        Self::GlobalNegZ,
        Self::GlobalPosZ,
        Self::GlobalNegX,
        Self::GlobalPosX,
        Self::GlobalNegY,
        Self::GlobalPosY,
        Self::NormalToFace,
        Self::CustomVector,
    ];

    /// Dropdown display label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::GlobalNegZ => "Global -Z",
            Self::GlobalPosZ => "Global +Z",
            Self::GlobalNegX => "Global -X",
            Self::GlobalPosX => "Global +X",
            Self::GlobalNegY => "Global -Y",
            Self::GlobalPosY => "Global +Y",
            Self::NormalToFace => "Normal to Face",
            Self::CustomVector => "Custom Vector",
        }
    }

    /// Semantic option slug suffix (`sim.load_direction.<slug>`).
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::GlobalNegZ => "neg_z",
            Self::GlobalPosZ => "pos_z",
            Self::GlobalNegX => "neg_x",
            Self::GlobalPosX => "pos_x",
            Self::GlobalNegY => "neg_y",
            Self::GlobalPosY => "pos_y",
            Self::NormalToFace => "normal",
            Self::CustomVector => "custom",
        }
    }

    /// Compact axis tag displayed on 3D viewport load callouts.
    #[must_use]
    pub const fn short_tag(self) -> &'static str {
        match self {
            Self::GlobalNegZ => "-Z",
            Self::GlobalPosZ => "+Z",
            Self::GlobalNegX => "-X",
            Self::GlobalPosX => "+X",
            Self::GlobalNegY => "-Y",
            Self::GlobalPosY => "+Y",
            Self::NormalToFace => "Normal",
            Self::CustomVector => "Vec",
        }
    }

    /// Unit vector for cardinal presets (`None` for `NormalToFace` and `CustomVector`).
    #[must_use]
    pub const fn cardinal_unit(self) -> Option<[f64; 3]> {
        match self {
            Self::GlobalNegZ => Some([0.0, 0.0, -1.0]),
            Self::GlobalPosZ => Some([0.0, 0.0, 1.0]),
            Self::GlobalNegX => Some([-1.0, 0.0, 0.0]),
            Self::GlobalPosX => Some([1.0, 0.0, 0.0]),
            Self::GlobalNegY => Some([0.0, -1.0, 0.0]),
            Self::GlobalPosY => Some([0.0, 1.0, 0.0]),
            Self::NormalToFace | Self::CustomVector => None,
        }
    }

    /// Infers the matching [`SimLoadDirection`] from a force vector `[fx, fy, fz]`.
    #[must_use]
    pub fn from_force_vector(f: [f64; 3]) -> Self {
        let mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
        if mag <= 1e-9 {
            return Self::GlobalNegZ;
        }
        let u = [f[0] / mag, f[1] / mag, f[2] / mag];
        for cand in [
            Self::GlobalNegZ,
            Self::GlobalPosZ,
            Self::GlobalNegX,
            Self::GlobalPosX,
            Self::GlobalNegY,
            Self::GlobalPosY,
        ] {
            if let Some(c) = cand.cardinal_unit()
                && (u[0] * c[0] + u[1] * c[1] + u[2] * c[2]) > 0.999
            {
                return cand;
            }
        }
        Self::CustomVector
    }
}

/// Transient modal state for the 2-pane Material Library picker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaterialLibraryModalState {
    /// Whether the 2-pane Material Library modal is open.
    pub open: bool,
    /// Active category filter slug (`"all"`, `"metals"`, `"polymers"`, `"composites"`, `"other"`).
    pub category: String,
    /// Case-insensitive substring query filtering material names and slugs.
    pub search: String,
    /// Currently highlighted/previewed `matlr` material slug in the modal.
    pub preview_slug: String,
}

impl Default for MaterialLibraryModalState {
    fn default() -> Self {
        Self {
            open: false,
            category: "all".to_owned(),
            search: String::new(),
            preview_slug: String::new(),
        }
    }
}

/// Transient modal state for the FamilyTable Design Table editor.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DesignTableModalState {
    /// Whether the Design Table modal overlay is open.
    pub open: bool,
    /// Draft name for adding a new FamilyTable configuration row.
    pub new_config_name: String,
    /// Currently selected configuration identifier in the grid (`ConfigId::0`), if any.
    pub selected_config_id: Option<u64>,
}

/// Structured engineering material entry populated from `matlr::MaterialRegistry::with_builtin_presets()`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialCatalogEntry {
    /// Canonical `matlr` slug (for example `"al_6061_t6"`).
    pub slug: String,
    /// Human-readable display name.
    pub name: String,
    /// UI category filter slug (`"metals"`, `"polymers"`, `"composites"`, `"other"`).
    pub category_group: &'static str,
    /// Human-readable category label (`"Metals"`, `"Polymers"`, `"Composites"`, `"Other"`).
    pub category_label: &'static str,
    /// Young's modulus in MPa (`> 0`).
    pub youngs_modulus_mpa: f64,
    /// Poisson's ratio in `(0.0, 0.5)`.
    pub poissons_ratio: f64,
    /// Material yield or tensile strength in MPa (`> 0`).
    pub yield_mpa: f64,
    /// Mass density in `kg/m^3`.
    pub density_kg_m3: f64,
    /// Thermal conductivity in `W/(m*K)`.
    pub thermal_conductivity_w_mk: f64,
    /// Linear coefficient of thermal expansion in `1/K`.
    pub cte_per_k: f64,
}

fn map_matlr_category(category: MaterialCategory) -> (&'static str, &'static str) {
    match category {
        MaterialCategory::Metal => ("metals", "Metals"),
        MaterialCategory::PolymerAdditive | MaterialCategory::Elastomer => ("polymers", "Polymers"),
        MaterialCategory::Composite => ("composites", "Composites"),
        MaterialCategory::AecBim | MaterialCategory::Ceramic | MaterialCategory::Other => {
            ("other", "Other")
        }
    }
}

fn matlr_elastic_and_yield(mat: &SolidMaterial) -> (f64, f64, f64, SimStudyKind) {
    let (e_mpa, nu) = match mat.elastic {
        ElasticLaw::Isotropic { e_pa, nu } => ((e_pa / 1e6).max(1.0), nu.clamp(0.01, 0.49)),
        ElasticLaw::Orthotropic { ex_pa, nu_xy, .. } => {
            ((ex_pa / 1e6).max(1.0), nu_xy.clamp(0.01, 0.49))
        }
    };
    let yield_mpa = match mat.failure {
        Some(FailureCriterion::VonMises {
            yield_strength_pa, ..
        }) => (yield_strength_pa / 1e6).max(1.0),
        Some(FailureCriterion::TsaiWu { xt_pa, .. })
        | Some(FailureCriterion::Hashin { xt_pa, .. }) => (xt_pa / 1e6).max(1.0),
        _ => (e_mpa * 0.004).max(10.0),
    };
    let study_kind = if matches!(mat.elastic, ElasticLaw::Orthotropic { .. }) {
        SimStudyKind::Orthotropic
    } else {
        SimStudyKind::Static
    };
    (e_mpa, nu, yield_mpa, study_kind)
}

/// Active tab inside the `SimSetup` right inspector panel.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum SimSetupTab {
    /// Study, material, supports, and loads configuration.
    #[default]
    Setup,
    /// Post-processing controls, contour readouts, and force/moment equilibrium summary.
    Results,
}

/// Target boundary-condition collector focused for interactive 3D face picking in `SimSetup`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SimCollectorTarget {
    /// Fixed Dirichlet support face collector (`sim_setup.fixed_set`).
    Fixed,
    /// Structural load application face collector (`sim_setup.load_set`).
    Load,
    /// Thermal boundary condition face collector (`sim_setup.thermal_bcs[active_thermal_bc_idx]`).
    ThermalBc,
    /// Contact master face collector (`sim_setup.contacts[active_contact_idx].master_target`).
    ContactMaster,
    /// Contact slave face collector (`sim_setup.contacts[active_contact_idx].slave_target`).
    ContactSlave,
    /// Bolt preload face collector (`sim_setup.bolt_preloads[active_bolt_idx].target`).
    BoltPreload,
}

/// Per-body engineering material assignment and property overrides in [`SimSetupState`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimBodyMaterial {
    /// Canonical `matlr` material slug (for example `"al_6061_t6"`).
    pub material_id: String,
    /// Human-readable material preset name.
    pub material_name: String,
    /// Young's modulus in MPa (`> 0`).
    pub youngs_modulus_mpa: f64,
    /// Poisson's ratio in `(0.0, 0.5)`.
    pub poissons_ratio: f64,
    /// Material yield strength in MPa (`> 0`).
    pub yield_strength_mpa: f64,
    /// Mass density in `kg/m^3`.
    pub density_kg_m3: f64,
    /// Thermal conductivity in `W/(m*K)`.
    pub thermal_conductivity: f64,
    /// Linear coefficient of thermal expansion in `1/K`.
    pub cte: f64,
}

impl SimBodyMaterial {
    /// Builds a [`SimBodyMaterial`] from a `matlr` [`SolidMaterial`] record.
    #[must_use]
    pub fn from_matlr_solid(mat: &SolidMaterial) -> Self {
        let (e_mpa, nu, yield_mpa, _) = matlr_elastic_and_yield(mat);
        Self {
            material_id: mat.id.as_str().to_string(),
            material_name: mat.name.clone(),
            youngs_modulus_mpa: e_mpa,
            poissons_ratio: nu,
            yield_strength_mpa: yield_mpa,
            density_kg_m3: mat.density_kg_m3,
            thermal_conductivity: mat.thermal.conductivity_w_mk,
            cte: mat.thermal.thermal_expansion_1_k,
        }
    }

    /// Builds a [`SimBodyMaterial`] from a built-in `matlr` slug.
    #[must_use]
    pub fn from_slug(slug: &str) -> Option<Self> {
        let reg = MaterialRegistry::with_builtin_presets();
        reg.solid_by_str(slug).map(Self::from_matlr_solid)
    }

    /// Captures the study default material fields from `setup`.
    #[must_use]
    pub fn from_setup_default(setup: &SimSetupState) -> Self {
        Self {
            material_id: setup.material_id.clone(),
            material_name: setup.material_name.clone(),
            youngs_modulus_mpa: setup.youngs_modulus_mpa,
            poissons_ratio: setup.poissons_ratio,
            yield_strength_mpa: setup.yield_mpa,
            density_kg_m3: setup.density_kg_m3,
            thermal_conductivity: setup.thermal_conductivity_w_mk,
            cte: setup.cte_per_k,
        }
    }

    /// Converts into [`IsotropicMaterial`] clamped to valid FEA solver bounds.
    #[must_use]
    pub fn to_isotropic_material(&self) -> IsotropicMaterial {
        IsotropicMaterial {
            youngs_modulus_mpa: self.youngs_modulus_mpa.max(1.0),
            poisson_ratio: self.poissons_ratio.clamp(0.01, 0.49),
            density_kg_m3: self.density_kg_m3.max(1.0),
            thermal_conductivity_w_mk: self.thermal_conductivity.max(0.01),
        }
    }
}

/// Selected node in the Simulation left browser tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SimBrowserSelection {
    /// Study settings node (`Study Settings`).
    #[default]
    StudySettings,
    /// Geometry body row identified by raw `BodyId`.
    GeometryBody(u64),
    /// Material row indexed by active body row.
    Material(usize),
    /// Support item indexed into `SimSetupState::supports`.
    Support(usize),
    /// Load item indexed into `SimSetupState::loads`.
    Load(usize),
    /// Thermal boundary condition item indexed into `SimSetupState::thermal_bcs`.
    ThermalBc(usize),
    /// Contact pair item indexed into `SimSetupState::contacts`.
    Contact(usize),
    /// Bolt preload item indexed into `SimSetupState::bolt_preloads`.
    BoltPreload(usize),
    /// Global tetrahedral mesh settings node (`Global Mesh`).
    GlobalMesh,
    /// Local mesh control indexed into `SimSetupState::mesh_controls`.
    MeshControl(usize),
    /// Parametric design studies and multi-objective optimization node (`Design Studies`).
    DesignStudies,
    /// Post-processing results node (`Results (N)`).
    Results,
}

/// Configurable structural simulation setup parameters and live post-processing state for FEA.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimSetupState {
    /// Active inspector sub-tab (`Setup` vs `Results`).
    #[serde(default)]
    pub active_tab: SimSetupTab,
    /// Active FEA study type (`Static`, `Modal`, `Buckling`, `HAdaptive`, `Orthotropic`, `ThermoMech`).
    pub study_kind: SimStudyKind,
    /// Tetrahedral finite element order (`Tet4` linear or `Tet10` quadratic).
    pub element_order: ElementOrder,
    /// Canonical `matlr` material slug (for example `"al_6061_t6"`).
    pub material_id: String,
    /// Human-readable material preset name.
    pub material_name: String,
    /// Young's modulus in MPa (`> 0`).
    pub youngs_modulus_mpa: f64,
    /// Poisson's ratio in `(0.0, 0.5)`.
    pub poissons_ratio: f64,
    /// Material yield strength in MPa (`> 0`) for safety factor calculation.
    pub yield_mpa: f64,
    /// Mass density in `kg/m^3`.
    pub density_kg_m3: f64,
    /// Thermal conductivity in `W/(m*K)`.
    pub thermal_conductivity_w_mk: f64,
    /// Linear coefficient of thermal expansion in `1/K`.
    pub cte_per_k: f64,
    /// Per-body material overrides keyed by [`BodyId`].
    #[serde(default)]
    pub body_materials: BTreeMap<BodyId, SimBodyMaterial>,
    /// Target [`BodyId`] when opening the 2-pane Material Library modal (`None` applies to study default / first body).
    #[serde(default)]
    pub material_modal_target_body: Option<BodyId>,
    /// Whether the collapsible `MATERIALS` section is expanded in `SimSetup`.
    #[serde(default = "default_true")]
    pub materials_section_open: bool,
    /// Whether the collapsible `SUPPORTS` section is expanded in `SimSetup`.
    #[serde(default = "default_true")]
    pub supports_section_open: bool,
    /// Whether the collapsible `LOADS` section is expanded in `SimSetup`.
    #[serde(default = "default_true")]
    pub loads_section_open: bool,
    /// Body row whose inline material properties/inputs are currently expanded in `MATERIALS`.
    #[serde(default)]
    pub expanded_material_body: Option<BodyId>,
    /// Support item ID whose inline editor is currently expanded in `SUPPORTS`.
    #[serde(default)]
    pub expanded_support_id: Option<u64>,
    /// Load item ID whose inline editor is currently expanded in `LOADS`.
    #[serde(default)]
    pub expanded_load_id: Option<u64>,
    /// Applied temperature rise `delta_T` in degrees Celsius for `ThermoMech` studies.
    pub delta_temp_c: f64,
    /// Named boundary region or selected face set for fixed Dirichlet support (`"X-min"`, `"Y-min"`, `"Z-min"`, or `"Face N (Body M)"`).
    pub fixed_set: String,
    /// Named boundary region or selected face set for structural load application (`"X-max"`, `"Y-max"`, `"Z-max"`, or `"Face N (Body M)"`).
    pub load_set: String,
    /// Active structural load formulation (`DistributedForce`, `Pressure`, `PointForce`, `Torque`).
    #[serde(default)]
    pub load_kind: SimLoadKind,
    /// Directional preset for force loads (`Global -Z`, `Normal to Face`, `Custom Vector`, etc.).
    #[serde(default)]
    pub load_direction: SimLoadDirection,
    /// Total applied force vector `[Fx, Fy, Fz]` in Newtons for `DistributedForce` and `PointForce`.
    pub load_force_n: [f64; 3],
    /// Uniform normal surface pressure in MPa (`N/mm^2`) for `Pressure`.
    #[serde(default = "default_pressure_mpa")]
    pub load_pressure_mpa: f64,
    /// Rotational torque/moment in `N·m` about the load face normal for `Torque`.
    #[serde(default = "default_torque_nm")]
    pub load_torque_nm: f64,
    /// Multi-item structural support boundary conditions.
    #[serde(default)]
    pub supports: Vec<SimSupportItem>,
    /// Multi-item structural load specifications.
    #[serde(default)]
    pub loads: Vec<SimLoadItem>,
    /// Local mesh refinement controls applied during tetrahedral meshing.
    #[serde(default)]
    pub mesh_controls: Vec<SimMeshControlItem>,
    /// Currently selected index into [`Self::supports`].
    #[serde(default)]
    pub active_support_idx: usize,
    /// Currently selected index into [`Self::loads`].
    #[serde(default)]
    pub active_load_idx: usize,
    /// Last reconciled snapshot of legacy fields to detect direct legacy mutations.
    #[serde(skip)]
    pub(crate) last_synced_legacy: Option<LegacySimSnapshot>,
    /// `true` while an asynchronous background FEA solve is currently executing.
    #[serde(skip)]
    pub is_solving: bool,
    /// Runtime-only cancellation token for the active background FEA solve.
    #[serde(skip)]
    pub active_cancel: Option<Arc<AtomicBool>>,
    /// Runtime-only job identifier of the currently active FEA mesh or solve job.
    #[serde(skip)]
    pub active_job_id: u64,
    /// Active FEA post-processing scalar plot mode (`VonMises`, `Displacement`, `FactorOfSafety`, `PrincipalMax`).
    #[serde(default)]
    pub plot_mode: FeaPlotMode,
    /// Factor-of-safety design limit separating unsafe (`< fos_threshold`) from marginal/safe regions.
    #[serde(default = "default_fos_threshold")]
    pub fos_threshold: f64,
    /// Minimum nodal Factor of Safety computed from the most recent static solve.
    #[serde(default)]
    pub min_fos: Option<f64>,
    /// When `true`, clips viewport contour triangles whose mean scalar falls below `iso_clip_min`.
    #[serde(default)]
    pub iso_clip_enabled: bool,
    /// Inclusive lower bound for ISO clipping in the active plot mode's engineering unit.
    #[serde(default)]
    pub iso_clip_min: f64,
    /// Sum of applied nodal and surface-traction loads `[Fx, Fy, Fz]` in Newtons from the last solve.
    #[serde(default)]
    pub total_applied_load_n: Option<[f64; 3]>,
    /// Sum of constrained nodal reaction forces `[Rx, Ry, Rz]` in Newtons from the last solve.
    #[serde(default)]
    pub total_reaction_n: Option<[f64; 3]>,
    /// Global force-balance residual `||ΣF + ΣR||_2` in Newtons from the last solve.
    #[serde(default)]
    pub reaction_balance_residual_n: Option<f64>,
    /// Net applied moment `[Mx, My, Mz]` about the origin in `N·m` from the last static study solve.
    #[serde(default)]
    pub net_applied_moment_nm: Option<[f64; 3]>,
    /// Net reaction moment `[MRx, MRy, MRz]` about the origin in `N·m` from the last static study solve.
    #[serde(default)]
    pub net_reaction_moment_nm: Option<[f64; 3]>,
    /// Global moment-balance residual `||ΣM_app + ΣM_react||_2` in `N·m` from the last static study solve.
    #[serde(default)]
    pub moment_balance_residual_n_m: Option<f64>,
    /// Lowest positive critical buckling load factor (`BLF`) from a `Buckling` study.
    #[serde(default)]
    pub buckling_load_factor: Option<f64>,
    /// Natural vibration frequencies in Hz from a `Modal` study.
    #[serde(default)]
    pub modal_frequencies_hz: Vec<f64>,
    /// Per-pass mesh convergence history recorded by an `HAdaptive` study.
    #[serde(default)]
    pub h_adaptive_steps: Vec<HAdaptiveStep>,
    /// `true` when an `HAdaptive` study flagged a potential geometric stress singularity.
    #[serde(default)]
    pub possible_singularity: bool,
    /// Cached tetrahedral mesh from the most recent solve for barycentric Stress Probe and instant plot switching.
    #[serde(skip)]
    pub last_fea_mesh: Option<Arc<TetMesh>>,
    /// Cached static FEA result from the most recent solve for Stress Probe and instant plot switching.
    #[serde(skip)]
    pub last_fea_result: Option<Arc<StaticFeaResult>>,
    /// Most recent interactive 3D barycentric stress probe readout.
    #[serde(default)]
    pub last_probe: Option<StressProbeResult>,
    /// When `true`, clicking a 3D body in the viewport probes exact stress, displacement, and FOS.
    #[serde(default)]
    pub probe_mode: bool,
    /// Thermal boundary condition items for `Thermal` and `ThermoMech` studies.
    #[serde(default)]
    pub thermal_bcs: Vec<SimThermalBcItem>,
    /// Currently selected index into [`Self::thermal_bcs`].
    #[serde(default)]
    pub active_thermal_bc_idx: usize,
    /// Minimum nodal temperature (`degC`) from the most recent thermal solve.
    #[serde(default)]
    pub thermal_min_temp_c: Option<f64>,
    /// Maximum nodal temperature (`degC`) from the most recent thermal solve.
    #[serde(default)]
    pub thermal_max_temp_c: Option<f64>,
    /// Cached nodal temperatures (`degC`) from the most recent thermal solve.
    #[serde(skip)]
    pub last_temperatures_c: Vec<f64>,
    /// SIMP topology optimization parameters.
    #[serde(default)]
    pub simp_config: SimSimpConfig,
    /// Final per-element relative densities from the most recent SIMP solve.
    #[serde(skip)]
    pub simp_densities: Vec<f64>,
    /// Initial compliance (`N*mm`) from the most recent SIMP solve.
    #[serde(default)]
    pub simp_initial_compliance: Option<f64>,
    /// Final compliance (`N*mm`) from the most recent SIMP solve.
    #[serde(default)]
    pub simp_final_compliance: Option<f64>,
    /// Iteration count from the most recent SIMP solve.
    #[serde(default)]
    pub simp_iterations: Option<usize>,
    /// Contact interface pairs for `Contact` studies.
    #[serde(default)]
    pub contacts: Vec<SimContactItem>,
    /// Currently selected index into [`Self::contacts`].
    #[serde(default)]
    pub active_contact_idx: usize,
    /// Per-pair contact status and forces from the most recent `Contact` or `BoltPreload` solve.
    #[serde(default)]
    pub contact_pair_results: Vec<ContactPairResult>,
    /// Active-set iteration count from the most recent `Contact` solve.
    #[serde(default)]
    pub contact_iterations: Option<usize>,
    /// Convergence flag from the most recent `Contact` solve.
    #[serde(default)]
    pub contact_converged: Option<bool>,
    /// Bolt preload specifications for `BoltPreload` studies.
    #[serde(default)]
    pub bolt_preloads: Vec<SimBoltPreloadItem>,
    /// Currently selected index into [`Self::bolt_preloads`].
    #[serde(default)]
    pub active_bolt_idx: usize,
    /// Axial pretension closure in mm per bolt from Step 1.
    #[serde(default)]
    pub bolt_closure_mm: Vec<f64>,
    /// Final axial bolt tension in Newtons per bolt after Step 2.
    #[serde(default)]
    pub bolt_final_axial_force_n: Vec<f64>,
    /// Residual flange clamping force in Newtons after Step 2.
    #[serde(default)]
    pub flange_clamping_force_n: Option<f64>,
    /// `true` when flange contact pairs separated under service loads.
    #[serde(default)]
    pub flange_separated: Option<bool>,
    /// Elastoplastic bilinear J2 hardening settings.
    #[serde(default)]
    pub plastic_config: SimPlasticConfig,
    /// Maximum accumulated equivalent plastic strain from the most recent `Elastoplastic` solve.
    #[serde(default)]
    pub max_plastic_strain: Option<f64>,
    /// Cached nodal equivalent plastic strain from the most recent `Elastoplastic` solve.
    #[serde(skip)]
    pub nodal_plastic_strain: Vec<f64>,
    /// Newton-Raphson convergence flag from the most recent `Elastoplastic` solve.
    #[serde(default)]
    pub elastoplastic_converged: Option<bool>,
    /// Selected node in the Simulation left browser tree.
    #[serde(default)]
    pub selected_node: SimBrowserSelection,
    /// Case-insensitive filter string for the Simulation left browser tree.
    #[serde(default)]
    pub browser_filter: String,
    /// Visibility toggle for 3D load glyphs in the Simulation viewport.
    #[serde(default = "default_true")]
    pub load_glyphs_visible: bool,
}

impl PartialEq for SimSetupState {
    fn eq(&self, other: &Self) -> bool {
        self.active_tab == other.active_tab
            && self.study_kind == other.study_kind
            && self.element_order == other.element_order
            && self.material_id == other.material_id
            && self.material_name == other.material_name
            && self.youngs_modulus_mpa == other.youngs_modulus_mpa
            && self.poissons_ratio == other.poissons_ratio
            && self.yield_mpa == other.yield_mpa
            && self.density_kg_m3 == other.density_kg_m3
            && self.thermal_conductivity_w_mk == other.thermal_conductivity_w_mk
            && self.cte_per_k == other.cte_per_k
            && self.body_materials == other.body_materials
            && self.material_modal_target_body == other.material_modal_target_body
            && self.materials_section_open == other.materials_section_open
            && self.supports_section_open == other.supports_section_open
            && self.loads_section_open == other.loads_section_open
            && self.expanded_material_body == other.expanded_material_body
            && self.expanded_support_id == other.expanded_support_id
            && self.expanded_load_id == other.expanded_load_id
            && self.delta_temp_c == other.delta_temp_c
            && self.fixed_set == other.fixed_set
            && self.load_set == other.load_set
            && self.load_kind == other.load_kind
            && self.load_direction == other.load_direction
            && self.load_force_n == other.load_force_n
            && self.load_pressure_mpa == other.load_pressure_mpa
            && self.load_torque_nm == other.load_torque_nm
            && self.supports == other.supports
            && self.loads == other.loads
            && self.mesh_controls == other.mesh_controls
            && self.active_support_idx == other.active_support_idx
            && self.active_load_idx == other.active_load_idx
            && self.is_solving == other.is_solving
            && self.plot_mode == other.plot_mode
            && self.fos_threshold == other.fos_threshold
            && self.min_fos == other.min_fos
            && self.iso_clip_enabled == other.iso_clip_enabled
            && self.iso_clip_min == other.iso_clip_min
            && self.total_applied_load_n == other.total_applied_load_n
            && self.total_reaction_n == other.total_reaction_n
            && self.reaction_balance_residual_n == other.reaction_balance_residual_n
            && self.net_applied_moment_nm == other.net_applied_moment_nm
            && self.net_reaction_moment_nm == other.net_reaction_moment_nm
            && self.moment_balance_residual_n_m == other.moment_balance_residual_n_m
            && self.buckling_load_factor == other.buckling_load_factor
            && self.modal_frequencies_hz == other.modal_frequencies_hz
            && self.h_adaptive_steps == other.h_adaptive_steps
            && self.possible_singularity == other.possible_singularity
            && self.last_probe == other.last_probe
            && self.probe_mode == other.probe_mode
            && self.thermal_bcs == other.thermal_bcs
            && self.active_thermal_bc_idx == other.active_thermal_bc_idx
            && self.thermal_min_temp_c == other.thermal_min_temp_c
            && self.thermal_max_temp_c == other.thermal_max_temp_c
            && self.simp_config == other.simp_config
            && self.simp_initial_compliance == other.simp_initial_compliance
            && self.simp_final_compliance == other.simp_final_compliance
            && self.simp_iterations == other.simp_iterations
            && self.contacts == other.contacts
            && self.active_contact_idx == other.active_contact_idx
            && self.contact_pair_results == other.contact_pair_results
            && self.contact_iterations == other.contact_iterations
            && self.contact_converged == other.contact_converged
            && self.bolt_preloads == other.bolt_preloads
            && self.active_bolt_idx == other.active_bolt_idx
            && self.bolt_closure_mm == other.bolt_closure_mm
            && self.bolt_final_axial_force_n == other.bolt_final_axial_force_n
            && self.flange_clamping_force_n == other.flange_clamping_force_n
            && self.flange_separated == other.flange_separated
            && self.plastic_config == other.plastic_config
            && self.max_plastic_strain == other.max_plastic_strain
            && self.elastoplastic_converged == other.elastoplastic_converged
            && self.selected_node == other.selected_node
            && self.browser_filter == other.browser_filter
            && self.load_glyphs_visible == other.load_glyphs_visible
    }
}

impl Default for SimSetupState {
    fn default() -> Self {
        Self::al_6061()
    }
}

impl SimSetupState {
    fn capture_legacy_snapshot(&self) -> LegacySimSnapshot {
        LegacySimSnapshot {
            fixed_set: self.fixed_set.clone(),
            load_set: self.load_set.clone(),
            load_kind: self.load_kind,
            load_direction: self.load_direction,
            load_force_n: self.load_force_n,
            load_pressure_mpa: self.load_pressure_mpa,
            load_torque_nm: self.load_torque_nm,
        }
    }

    /// Returns the next unused support item identifier (`>= 1`).
    #[must_use]
    pub fn next_support_id(&self) -> u64 {
        self.supports
            .iter()
            .map(|s| s.id)
            .max()
            .unwrap_or(0)
            .saturating_add(1)
    }

    /// Returns the next unused load item identifier (`>= 1`).
    #[must_use]
    pub fn next_load_id(&self) -> u64 {
        self.loads
            .iter()
            .map(|l| l.id)
            .max()
            .unwrap_or(0)
            .saturating_add(1)
    }

    /// Returns the next unused mesh control item identifier (`>= 1`).
    #[must_use]
    pub fn next_mesh_control_id(&self) -> u64 {
        self.mesh_controls
            .iter()
            .map(|m| m.id)
            .max()
            .unwrap_or(0)
            .saturating_add(1)
    }

    /// Returns the next unused thermal BC item identifier (`>= 1`).
    #[must_use]
    pub fn next_thermal_bc_id(&self) -> u64 {
        self.thermal_bcs
            .iter()
            .map(|t| t.id)
            .max()
            .unwrap_or(0)
            .saturating_add(1)
    }

    /// Returns the next unused contact item identifier (`>= 1`).
    #[must_use]
    pub fn next_contact_id(&self) -> u64 {
        self.contacts
            .iter()
            .map(|c| c.id)
            .max()
            .unwrap_or(0)
            .saturating_add(1)
    }

    /// Returns the next unused bolt preload item identifier (`>= 1`).
    #[must_use]
    pub fn next_bolt_id(&self) -> u64 {
        self.bolt_preloads
            .iter()
            .map(|b| b.id)
            .max()
            .unwrap_or(0)
            .saturating_add(1)
    }

    /// Synchronizes legacy single-item fields (`fixed_set`, `load_set`, `load_kind`,
    /// `load_direction`, `load_force_n`, `load_pressure_mpa`, `load_torque_nm`) into
    /// `supports[0]` and `loads[0]`.
    pub fn sync_legacy_to_items(&mut self) {
        if self.fixed_set.trim().is_empty() {
            if self.supports.len() == 1
                && self.supports[0].kind == SimSupportKind::Fixed
                && matches!(self.supports[0].target, SimTargetRegion::Faces(_))
            {
                self.supports.clear();
                self.active_support_idx = 0;
            }
        } else if self.supports.is_empty() {
            let id = self.next_support_id();
            self.supports.push(SimSupportItem {
                id,
                name: format!("Support {id}"),
                enabled: true,
                kind: SimSupportKind::Fixed,
                target: SimTargetRegion::Faces(vec![self.fixed_set.clone()]),
                ..SimSupportItem::default()
            });
            self.active_support_idx = 0;
        } else {
            self.supports[0]
                .target
                .set_primary_face(self.fixed_set.clone());
        }

        let needs_face = !matches!(
            self.load_kind,
            SimLoadKind::Gravity | SimLoadKind::Centrifugal
        );
        if self.load_set.trim().is_empty() && needs_face {
            if self.loads.len() == 1 && matches!(self.loads[0].target, SimTargetRegion::Faces(_)) {
                self.loads.clear();
                self.active_load_idx = 0;
            }
        } else if self.loads.is_empty() {
            let id = self.next_load_id();
            let target = if needs_face {
                SimTargetRegion::Faces(vec![self.load_set.clone()])
            } else {
                SimTargetRegion::AllBodies
            };
            self.loads.push(SimLoadItem {
                id,
                name: format!("Load {id}"),
                enabled: true,
                kind: self.load_kind,
                target,
                direction: self.load_direction,
                force_n: self.load_force_n,
                pressure_mpa: self.load_pressure_mpa,
                torque_nm: self.load_torque_nm,
                ..SimLoadItem::default()
            });
            self.active_load_idx = 0;
        } else {
            self.loads[0].kind = self.load_kind;
            self.loads[0].direction = self.load_direction;
            self.loads[0].force_n = self.load_force_n;
            self.loads[0].pressure_mpa = self.load_pressure_mpa;
            self.loads[0].torque_nm = self.load_torque_nm;
            if needs_face {
                self.loads[0].target.set_primary_face(self.load_set.clone());
            } else {
                self.loads[0].target = SimTargetRegion::AllBodies;
            }
        }
        self.last_synced_legacy = Some(self.capture_legacy_snapshot());
    }

    /// Synchronizes `supports[0]` and `loads[0]` back to the legacy single-item fields
    /// (`fixed_set`, `load_set`, `load_kind`, `load_direction`, `load_force_n`,
    /// `load_pressure_mpa`, `load_torque_nm`).
    pub fn sync_items_to_legacy(&mut self) {
        if let Some(sup) = self.supports.first() {
            self.fixed_set = sup.target.primary_label();
        } else {
            self.fixed_set.clear();
        }
        if let Some(load) = self.loads.first() {
            self.load_set = load.target.primary_label();
            self.load_kind = load.kind;
            self.load_direction = load.direction;
            self.load_force_n = load.force_n;
            self.load_pressure_mpa = load.pressure_mpa;
            self.load_torque_nm = load.torque_nm;
        } else {
            self.load_set.clear();
        }
        if self.supports.is_empty() {
            self.active_support_idx = 0;
            self.expanded_support_id = None;
        } else {
            if self.active_support_idx >= self.supports.len() {
                self.active_support_idx = self.supports.len() - 1;
            }
            if let Some(exp_id) = self.expanded_support_id
                && !self.supports.iter().any(|s| s.id == exp_id)
            {
                self.expanded_support_id = None;
            }
        }
        if self.loads.is_empty() {
            self.active_load_idx = 0;
            self.expanded_load_id = None;
        } else {
            if self.active_load_idx >= self.loads.len() {
                self.active_load_idx = self.loads.len() - 1;
            }
            if let Some(exp_id) = self.expanded_load_id
                && !self.loads.iter().any(|l| l.id == exp_id)
            {
                self.expanded_load_id = None;
            }
        }
        self.last_synced_legacy = Some(self.capture_legacy_snapshot());
    }

    /// Reconciles any direct mutations to legacy fields vs multi-item vectors without
    /// clobbering either side.
    pub fn reconcile_legacy_sync(&mut self) {
        let current = self.capture_legacy_snapshot();
        match &self.last_synced_legacy {
            Some(prev) if prev != &current => {
                self.sync_legacy_to_items();
            }
            Some(_) => {
                self.sync_items_to_legacy();
            }
            None => {
                if (self.supports.is_empty() && !self.fixed_set.trim().is_empty())
                    || (self.loads.is_empty() && !self.load_set.trim().is_empty())
                {
                    self.sync_legacy_to_items();
                } else {
                    self.sync_items_to_legacy();
                }
            }
        }
    }

    /// Returns all built-in solid material `(slug, display_name)` presets from `matlr::MaterialRegistry`.
    #[must_use]
    pub fn available_presets() -> Vec<(String, String)> {
        let reg = MaterialRegistry::with_builtin_presets();
        reg.solids()
            .iter()
            .map(|(id, mat)| (id.as_str().to_string(), mat.name.clone()))
            .collect()
    }

    /// Returns structured engineering catalog entries for all built-in solid materials in `matlr`.
    #[must_use]
    pub fn material_catalog() -> Vec<MaterialCatalogEntry> {
        let reg = MaterialRegistry::with_builtin_presets();
        reg.solids()
            .iter()
            .map(|(id, mat)| {
                let (e_mpa, nu, yield_mpa, _) = matlr_elastic_and_yield(mat);
                let (category_group, category_label) = map_matlr_category(mat.category);
                MaterialCatalogEntry {
                    slug: id.as_str().to_string(),
                    name: mat.name.clone(),
                    category_group,
                    category_label,
                    youngs_modulus_mpa: e_mpa,
                    poissons_ratio: nu,
                    yield_mpa,
                    density_kg_m3: mat.density_kg_m3,
                    thermal_conductivity_w_mk: mat.thermal.conductivity_w_mk,
                    cte_per_k: mat.thermal.thermal_expansion_1_k,
                }
            })
            .collect()
    }

    /// Filters `entries` by `category` (`"all"` matches all categories) and case-insensitive
    /// `search` substring over material name, slug, and category label.
    #[must_use]
    pub fn filter_material_catalog(
        entries: &[MaterialCatalogEntry],
        category: &str,
        search: &str,
    ) -> Vec<MaterialCatalogEntry> {
        let cat = category.trim().to_ascii_lowercase();
        let needle = search.trim().to_ascii_lowercase();
        entries
            .iter()
            .filter(|entry| {
                let cat_ok = cat.is_empty() || cat == "all" || entry.category_group == cat;
                if !cat_ok {
                    return false;
                }
                if needle.is_empty() {
                    return true;
                }
                entry.name.to_ascii_lowercase().contains(&needle)
                    || entry.slug.to_ascii_lowercase().contains(&needle)
                    || entry.category_label.to_ascii_lowercase().contains(&needle)
            })
            .cloned()
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn with_material(
        study_kind: SimStudyKind,
        material_id: String,
        material_name: String,
        youngs_modulus_mpa: f64,
        poissons_ratio: f64,
        yield_mpa: f64,
        density_kg_m3: f64,
        thermal_conductivity_w_mk: f64,
        cte_per_k: f64,
    ) -> Self {
        Self {
            active_tab: SimSetupTab::Setup,
            study_kind,
            element_order: ElementOrder::Tet4,
            material_id,
            material_name,
            youngs_modulus_mpa,
            poissons_ratio,
            yield_mpa,
            density_kg_m3,
            thermal_conductivity_w_mk,
            cte_per_k,
            body_materials: BTreeMap::new(),
            material_modal_target_body: None,
            materials_section_open: true,
            supports_section_open: true,
            loads_section_open: true,
            expanded_material_body: None,
            expanded_support_id: None,
            expanded_load_id: None,
            delta_temp_c: 45.0,
            fixed_set: String::new(),
            load_set: String::new(),
            load_kind: SimLoadKind::DistributedForce,
            load_direction: SimLoadDirection::GlobalNegZ,
            load_force_n: [0.0, 0.0, -1000.0],
            load_pressure_mpa: default_pressure_mpa(),
            load_torque_nm: default_torque_nm(),
            supports: Vec::new(),
            loads: Vec::new(),
            mesh_controls: Vec::new(),
            active_support_idx: 0,
            active_load_idx: 0,
            last_synced_legacy: None,
            is_solving: false,
            active_cancel: None,
            active_job_id: 0,
            plot_mode: FeaPlotMode::VonMises,
            fos_threshold: default_fos_threshold(),
            min_fos: None,
            iso_clip_enabled: false,
            iso_clip_min: 0.0,
            total_applied_load_n: None,
            total_reaction_n: None,
            reaction_balance_residual_n: None,
            net_applied_moment_nm: None,
            net_reaction_moment_nm: None,
            moment_balance_residual_n_m: None,
            buckling_load_factor: None,
            modal_frequencies_hz: Vec::new(),
            h_adaptive_steps: Vec::new(),
            possible_singularity: false,
            last_fea_mesh: None,
            last_fea_result: None,
            last_probe: None,
            probe_mode: false,
            thermal_bcs: Vec::new(),
            active_thermal_bc_idx: 0,
            thermal_min_temp_c: None,
            thermal_max_temp_c: None,
            last_temperatures_c: Vec::new(),
            simp_config: SimSimpConfig::default(),
            simp_densities: Vec::new(),
            simp_initial_compliance: None,
            simp_final_compliance: None,
            simp_iterations: None,
            contacts: Vec::new(),
            active_contact_idx: 0,
            contact_pair_results: Vec::new(),
            contact_iterations: None,
            contact_converged: None,
            bolt_preloads: Vec::new(),
            active_bolt_idx: 0,
            bolt_closure_mm: Vec::new(),
            bolt_final_axial_force_n: Vec::new(),
            flange_clamping_force_n: None,
            flange_separated: None,
            plastic_config: SimPlasticConfig::default(),
            max_plastic_strain: None,
            nodal_plastic_strain: Vec::new(),
            elastoplastic_converged: None,
            selected_node: SimBrowserSelection::StudySettings,
            browser_filter: String::new(),
            load_glyphs_visible: true,
        }
    }

    /// Builds a [`SimSetupState`] populated from a `matlr` [`SolidMaterial`] record.
    #[must_use]
    pub fn from_matlr_solid(mat: &SolidMaterial) -> Self {
        let (e_mpa, nu, yield_mpa, study_kind) = matlr_elastic_and_yield(mat);
        Self::with_material(
            study_kind,
            mat.id.as_str().to_string(),
            mat.name.clone(),
            e_mpa,
            nu,
            yield_mpa,
            mat.density_kg_m3,
            mat.thermal.conductivity_w_mk,
            mat.thermal.thermal_expansion_1_k,
        )
    }

    /// Applies a `matlr` built-in solid preset by canonical slug while preserving BCs and mesh order.
    pub fn apply_matlr_preset(&mut self, slug: &str) -> bool {
        self.apply_matlr_preset_for_body(None, None, slug)
    }

    /// Returns the effective material for `bid`, falling back to the study default material.
    #[must_use]
    pub fn effective_material_for_body(&self, bid: BodyId) -> SimBodyMaterial {
        self.body_materials
            .get(&bid)
            .cloned()
            .unwrap_or_else(|| SimBodyMaterial::from_setup_default(self))
    }

    /// Synchronizes the primary/default material fields from `mat`.
    pub fn sync_primary_material_from(&mut self, mat: &SimBodyMaterial) {
        self.material_id = mat.material_id.clone();
        self.material_name = mat.material_name.clone();
        self.youngs_modulus_mpa = mat.youngs_modulus_mpa;
        self.poissons_ratio = mat.poissons_ratio;
        self.yield_mpa = mat.yield_strength_mpa;
        self.density_kg_m3 = mat.density_kg_m3;
        self.thermal_conductivity_w_mk = mat.thermal_conductivity;
        self.cte_per_k = mat.cte;
    }

    /// Applies a `matlr` built-in solid preset to `target_body` (or to the primary material and
    /// `first_body` when `target_body` is `None`), keeping primary material fields synced with
    /// `first_body`.
    pub fn apply_matlr_preset_for_body(
        &mut self,
        target_body: Option<BodyId>,
        first_body: Option<BodyId>,
        slug: &str,
    ) -> bool {
        let Some(body_mat) = SimBodyMaterial::from_slug(slug) else {
            return false;
        };
        if let Some(bid) = target_body {
            self.body_materials.insert(bid, body_mat.clone());
            let is_primary = first_body.map_or_else(
                || self.body_materials.keys().next().copied() == Some(bid),
                |fb| fb == bid,
            );
            if is_primary {
                self.sync_primary_material_from(&body_mat);
            }
        } else {
            self.sync_primary_material_from(&body_mat);
            if let Some(fbid) = first_body {
                self.body_materials.insert(fbid, body_mat);
            }
        }
        true
    }

    /// Updates inline elastic/yield overrides for `bid`, syncing primary fields when `bid` is the
    /// primary/first body.
    pub fn update_body_material_props(
        &mut self,
        bid: BodyId,
        first_body: Option<BodyId>,
        e_mpa: Option<f64>,
        nu: Option<f64>,
        yield_mpa: Option<f64>,
    ) {
        let fallback = SimBodyMaterial::from_setup_default(self);
        let entry = self.body_materials.entry(bid).or_insert(fallback);
        if let Some(e) = e_mpa {
            entry.youngs_modulus_mpa = e;
        }
        if let Some(v) = nu {
            entry.poissons_ratio = v;
        }
        if let Some(y) = yield_mpa {
            entry.yield_strength_mpa = y;
        }
        let cloned = entry.clone();
        let is_primary = first_body.map_or_else(
            || self.body_materials.keys().next().copied() == Some(bid),
            |fb| fb == bid,
        );
        if is_primary {
            self.sync_primary_material_from(&cloned);
        }
    }

    /// Standard 6061-T6 aluminum alloy preset populated from `matlr`.
    #[must_use]
    pub fn al_6061() -> Self {
        let reg = MaterialRegistry::with_builtin_presets();
        if let Some(mat) = reg.solid_by_str("al_6061_t6") {
            let mut s = Self::from_matlr_solid(mat);
            s.material_name = "Aluminum 6061-T6".to_string();
            return s;
        }
        Self::with_material(
            SimStudyKind::Static,
            "al_6061_t6".to_string(),
            "Aluminum 6061-T6".to_string(),
            68_900.0,
            0.33,
            276.0,
            2_700.0,
            167.0,
            23.6e-6,
        )
    }

    /// Standard 1045 carbon steel preset populated from `matlr`.
    #[must_use]
    pub fn steel_1045() -> Self {
        let reg = MaterialRegistry::with_builtin_presets();
        if let Some(mat) = reg.solid_by_str("steel_1045") {
            let mut s = Self::from_matlr_solid(mat);
            s.material_name = "Steel 1045".to_string();
            return s;
        }
        Self::with_material(
            SimStudyKind::Static,
            "steel_1045".to_string(),
            "Steel 1045".to_string(),
            205_000.0,
            0.29,
            530.0,
            7_850.0,
            49.8,
            11.5e-6,
        )
    }

    /// Standard Ti-6Al-4V titanium alloy preset populated from `matlr`.
    #[must_use]
    pub fn ti_6al_4v() -> Self {
        let reg = MaterialRegistry::with_builtin_presets();
        if let Some(mat) = reg.solid_by_str("ti_6al_4v") {
            let mut s = Self::from_matlr_solid(mat);
            s.material_name = "Ti-6Al-4V".to_string();
            return s;
        }
        Self::with_material(
            SimStudyKind::Static,
            "ti_6al_4v".to_string(),
            "Ti-6Al-4V".to_string(),
            113_800.0,
            0.342,
            880.0,
            4_430.0,
            6.7,
            8.6e-6,
        )
    }
}
