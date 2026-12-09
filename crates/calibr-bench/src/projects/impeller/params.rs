//! Parametric dimensions, engineering materials, and CAM tooling for the impeller benchmark.

use calibr::cam::ToolSpec;
use calibr::sim::IsotropicMaterial;
use serde::{Deserialize, Serialize};

/// Parametric geometry specification for the backward-curved centrifugal pump impeller.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ImpellerParams {
    /// Impeller outer backplate diameter in millimeters.
    pub od_mm: f64,
    /// Central hub outer diameter in millimeters.
    pub hub_od_mm: f64,
    /// Central shaft bore diameter in millimeters (`24.0 -> 26.0`).
    pub hub_bore_mm: f64,
    /// Axial hub length in millimeters (`z in [0, hub_len_mm]`).
    pub hub_len_mm: f64,
    /// Backplate axial thickness in millimeters (`z in [0, backplate_t_mm]`).
    pub backplate_t_mm: f64,
    /// Number of evenly spaced radial blades (`6 -> 7`).
    pub blade_count: usize,
    /// Blade height above backplate top surface at inlet in millimeters.
    pub blade_height_inlet_mm: f64,
    /// Blade height above backplate top surface at outlet in millimeters.
    pub blade_height_outlet_mm: f64,
    /// Normal blade wall thickness in millimeters (`3.0 -> 3.8`).
    pub blade_thickness_mm: f64,
    /// Concave root fillet radius at blade-to-backplate junction (`1.5 -> 2.5`).
    pub root_fillet_mm: f64,
    /// Total blade camber circumferential wrap angle in degrees.
    pub wrap_angle_deg: f64,
    /// Inlet blade metal angle relative to tangential direction in degrees.
    pub inlet_angle_deg: f64,
    /// Outlet blade metal angle relative to tangential direction in degrees.
    pub outlet_angle_deg: f64,
    /// DIN 6885 parallel keyway width in millimeters.
    pub keyway_w_mm: f64,
    /// DIN 6885 parallel keyway radial depth from bore wall in millimeters.
    pub keyway_d_mm: f64,
}

impl Default for ImpellerParams {
    fn default() -> Self {
        Self::baseline()
    }
}

impl ImpellerParams {
    /// Step 1 baseline impeller (`6` blades, `Ø24` bore, `3.0 mm` blade, `R1.5` root fillet).
    #[must_use]
    pub const fn baseline() -> Self {
        Self {
            od_mm: 140.0,
            hub_od_mm: 48.0,
            hub_bore_mm: 24.0,
            hub_len_mm: 32.0,
            backplate_t_mm: 8.0,
            blade_count: 6,
            blade_height_inlet_mm: 22.0,
            blade_height_outlet_mm: 14.0,
            blade_thickness_mm: 3.0,
            root_fillet_mm: 1.5,
            wrap_angle_deg: 45.0,
            inlet_angle_deg: 28.0,
            outlet_angle_deg: 22.0,
            keyway_w_mm: 8.0,
            keyway_d_mm: 3.3,
        }
    }

    /// Step 3 structural iteration (`blade_thickness_mm = 3.8`, `root_fillet_mm = 2.5`).
    #[must_use]
    pub const fn with_stress_upgrade(mut self) -> Self {
        self.blade_thickness_mm = 3.8;
        self.root_fillet_mm = 2.5;
        self
    }

    /// Step 4 associative regeneration (`blade_count = 7`, `hub_bore_mm = 26.0`).
    #[must_use]
    pub const fn with_assoc_regen(mut self) -> Self {
        self.blade_count = 7;
        self.hub_bore_mm = 26.0;
        self
    }
}

/// Parametric dimensions for the bolted rear bearing/volute housing and front cover plate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HousingParams {
    /// Outer mating flange diameter in millimeters.
    pub flange_od_mm: f64,
    /// Axial flange thickness in millimeters.
    pub flange_t_mm: f64,
    /// Volute inner bore diameter enclosing the impeller in millimeters.
    pub volute_id_mm: f64,
    /// Number of flange clamping bolts (`M8`).
    pub bolt_count: usize,
    /// Bolt circle diameter in millimeters.
    pub bolt_bcd_mm: f64,
    /// O-ring face groove outer diameter in millimeters.
    pub oring_od_mm: f64,
    /// O-ring face groove radial width in millimeters.
    pub oring_w_mm: f64,
    /// O-ring face groove axial depth in millimeters.
    pub oring_d_mm: f64,
    /// Rear bearing seat bore diameter (`Ø52 H7` for 6205 bearing) in millimeters.
    pub bearing_bore_mm: f64,
    /// Rear bearing bore axial depth in millimeters.
    pub bearing_depth_mm: f64,
    /// Axial clearance gap around the impeller inside the volute cavity in millimeters.
    pub impeller_clearance_mm: f64,
}

impl Default for HousingParams {
    fn default() -> Self {
        Self {
            flange_od_mm: 190.0,
            flange_t_mm: 14.0,
            volute_id_mm: 150.0,
            bolt_count: 8,
            bolt_bcd_mm: 170.0,
            oring_od_mm: 158.0,
            oring_w_mm: 3.6,
            oring_d_mm: 2.0,
            bearing_bore_mm: 52.0,
            bearing_depth_mm: 16.0,
            impeller_clearance_mm: 0.5,
        }
    }
}

/// Operating and load case constants shared between FEA and CAM checks.
pub mod operating {
    /// Rotational speed in revolutions per minute (`12,000 RPM`).
    pub const RPM: f64 = 12_000.0;
    /// Rotational angular speed in rad/s (`12,000 RPM * 2 pi / 60 = 1256.637...`).
    pub const OMEGA_RAD_S: f64 = 1_256.637_061_435_917_3;
    /// Differential hydraulic pressure across blade pressure surface in MPa.
    pub const BLADE_PRESSURE_MPA: f64 = 0.35;
    /// Applied shaft torque in N*m.
    pub const SHAFT_TORQUE_NM: f64 = 12.0;
    /// Internal housing volute hydrostatic proof pressure in MPa.
    pub const VOLUTE_PRESSURE_MPA: f64 = 0.60;
    /// Bolt axial pretension force per M8 Class 8.8 fastener in Newtons (`12 kN`).
    pub const BOLT_PRELOAD_N: f64 = 12_000.0;
    /// Tensile yield strength of Aluminum 6061-T6 in MPa.
    pub const AL_6061_T6_YIELD_MPA: f64 = 276.0;
    /// Tensile yield strength of Class 8.8 alloy steel fasteners in MPa.
    pub const STEEL_8_8_YIELD_MPA: f64 = 640.0;
}

/// Aluminum 6061-T6 isotropic elastic and density properties (`E = 68,900 MPa`, `nu = 0.33`, `rho = 2700 kg/m^3`).
#[must_use]
pub const fn al_6061_t6() -> IsotropicMaterial {
    IsotropicMaterial {
        youngs_modulus_mpa: 68_900.0,
        poisson_ratio: 0.33,
        density_kg_m3: 2_700.0,
        thermal_conductivity_w_mk: 167.0,
    }
}

/// Class 8.8 steel bolt material properties (`E = 210,000 MPa`, `nu = 0.30`, `rho = 7850 kg/m^3`).
#[must_use]
pub const fn steel_class_8_8() -> IsotropicMaterial {
    IsotropicMaterial {
        youngs_modulus_mpa: 210_000.0,
        poisson_ratio: 0.30,
        density_kg_m3: 7_850.0,
        thermal_conductivity_w_mk: 48.0,
    }
}

/// CNC tool magazine library (`T1..T4`) used in the impeller and housing CAM setups.
#[derive(Debug, Clone, PartialEq)]
pub struct ImpellerToolLibrary {
    /// `T1`: `Ø8` flat endmill for adaptive impeller channel and housing bore roughing.
    pub t1_flat_8mm: ToolSpec,
    /// `T2`: `Ø4` ball endmill for 3+2 channel and curved blade surface finishing.
    pub t2_ball_4mm: ToolSpec,
    /// `T3`: `Ø3` flat endmill for O-ring face groove contouring.
    pub t3_flat_3mm: ToolSpec,
    /// `T4`: `Ø6.8` twist drill for `8 x M8` bolt-circle tap-drill cycles.
    pub t4_drill_6_8mm: ToolSpec,
}

impl Default for ImpellerToolLibrary {
    fn default() -> Self {
        Self {
            t1_flat_8mm: ToolSpec::flat_endmill(1, 8.0, 26.0, 9_500.0, 1_400.0, 420.0)
                .with_shank_and_stickout(8.0, 44.0)
                .with_holder_diameter(20.0),
            t2_ball_4mm: ToolSpec::ball_endmill(2, 4.0, 28.0, 14_000.0, 1_100.0, 320.0)
                .with_shank_and_stickout(4.0, 46.0)
                .with_holder_diameter(16.0),
            t3_flat_3mm: ToolSpec::flat_endmill(3, 3.0, 12.0, 12_000.0, 750.0, 220.0)
                .with_shank_and_stickout(3.0, 24.0)
                .with_holder_diameter(16.0),
            t4_drill_6_8mm: ToolSpec::twist_drill(4, 6.8, 32.0, 3_600.0, 260.0)
                .with_shank_and_stickout(6.8, 46.0)
                .with_holder_diameter(18.0),
        }
    }
}
