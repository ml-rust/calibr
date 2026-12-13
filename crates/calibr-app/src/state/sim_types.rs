//! Simulation study kinds and setup state.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use calibr::sim::{ElementOrder, HAdaptiveStep, StaticFeaResult, StressProbeResult, TetMesh};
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
}

impl SimStudyKind {
    /// All 6 FEA study kinds in canonical selector order.
    pub const ALL: [Self; 6] = [
        Self::Static,
        Self::Modal,
        Self::Buckling,
        Self::HAdaptive,
        Self::Orthotropic,
        Self::ThermoMech,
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
        }
    }
}

const fn default_fos_threshold() -> f64 {
    2.0
}

/// Structural load formulation applied on `sim_setup.load_set`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum SimLoadKind {
    /// Total force `[Fx, Fy, Fz]` distributed evenly across all nodes on `load_set`.
    #[default]
    DistributedForce,
    /// Uniform normal surface pressure in `MPa` acting inward along `-face_normal`.
    Pressure,
    /// Concentrated `[Fx, Fy, Fz]` force applied to the single node nearest the face centroid.
    PointForce,
    /// Rotational torque/moment in `N·m` about `face_normal` assembled as tangential force couples.
    Torque,
}

impl SimLoadKind {
    /// All 4 structural load types in canonical selector order.
    pub const ALL: [Self; 4] = [
        Self::DistributedForce,
        Self::Pressure,
        Self::PointForce,
        Self::Torque,
    ];

    /// Human-readable dropdown label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::DistributedForce => "Distributed Force",
            Self::Pressure => "Normal Pressure",
            Self::PointForce => "Point Load",
            Self::Torque => "Torque / Moment",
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
        }
    }

    /// Engineering unit badge for the active load magnitude input.
    #[must_use]
    pub const fn unit_label(self) -> &'static str {
        match self {
            Self::DistributedForce | Self::PointForce => "N",
            Self::Pressure => "MPa",
            Self::Torque => "N·m",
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
        }
    }
}

const fn default_pressure_mpa() -> f64 {
    1.0
}

const fn default_torque_nm() -> f64 {
    10.0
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

/// Target boundary-condition collector focused for interactive 3D face picking in `SimSetup`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SimCollectorTarget {
    /// Fixed Dirichlet support face collector (`sim_setup.fixed_set`).
    Fixed,
    /// Structural load application face collector (`sim_setup.load_set`).
    Load,
}

/// Configurable structural simulation setup parameters and live post-processing state for FEA.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimSetupState {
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
}

impl PartialEq for SimSetupState {
    fn eq(&self, other: &Self) -> bool {
        self.study_kind == other.study_kind
            && self.element_order == other.element_order
            && self.material_id == other.material_id
            && self.material_name == other.material_name
            && self.youngs_modulus_mpa == other.youngs_modulus_mpa
            && self.poissons_ratio == other.poissons_ratio
            && self.yield_mpa == other.yield_mpa
            && self.density_kg_m3 == other.density_kg_m3
            && self.thermal_conductivity_w_mk == other.thermal_conductivity_w_mk
            && self.cte_per_k == other.cte_per_k
            && self.delta_temp_c == other.delta_temp_c
            && self.fixed_set == other.fixed_set
            && self.load_set == other.load_set
            && self.load_kind == other.load_kind
            && self.load_direction == other.load_direction
            && self.load_force_n == other.load_force_n
            && self.load_pressure_mpa == other.load_pressure_mpa
            && self.load_torque_nm == other.load_torque_nm
            && self.is_solving == other.is_solving
            && self.plot_mode == other.plot_mode
            && self.fos_threshold == other.fos_threshold
            && self.min_fos == other.min_fos
            && self.iso_clip_enabled == other.iso_clip_enabled
            && self.iso_clip_min == other.iso_clip_min
            && self.total_applied_load_n == other.total_applied_load_n
            && self.total_reaction_n == other.total_reaction_n
            && self.reaction_balance_residual_n == other.reaction_balance_residual_n
            && self.buckling_load_factor == other.buckling_load_factor
            && self.modal_frequencies_hz == other.modal_frequencies_hz
            && self.h_adaptive_steps == other.h_adaptive_steps
            && self.possible_singularity == other.possible_singularity
            && self.last_probe == other.last_probe
            && self.probe_mode == other.probe_mode
    }
}

impl Default for SimSetupState {
    fn default() -> Self {
        Self::al_6061()
    }
}

impl SimSetupState {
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
            delta_temp_c: 45.0,
            fixed_set: String::new(),
            load_set: String::new(),
            load_kind: SimLoadKind::DistributedForce,
            load_direction: SimLoadDirection::GlobalNegZ,
            load_force_n: [0.0, 0.0, -1000.0],
            load_pressure_mpa: default_pressure_mpa(),
            load_torque_nm: default_torque_nm(),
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
            buckling_load_factor: None,
            modal_frequencies_hz: Vec::new(),
            h_adaptive_steps: Vec::new(),
            possible_singularity: false,
            last_fea_mesh: None,
            last_fea_result: None,
            last_probe: None,
            probe_mode: false,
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
        let reg = MaterialRegistry::with_builtin_presets();
        let Some(mat) = reg.solid_by_str(slug) else {
            return false;
        };
        let next = Self::from_matlr_solid(mat);
        self.material_id = next.material_id;
        self.material_name = next.material_name;
        self.youngs_modulus_mpa = next.youngs_modulus_mpa;
        self.poissons_ratio = next.poissons_ratio;
        self.yield_mpa = next.yield_mpa;
        self.density_kg_m3 = next.density_kg_m3;
        self.thermal_conductivity_w_mk = next.thermal_conductivity_w_mk;
        self.cte_per_k = next.cte_per_k;
        true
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
