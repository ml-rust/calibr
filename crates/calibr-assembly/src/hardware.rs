//! Parametric ISO/DIN/ASME standard hardware library with exact B-Rep solid generation.

use std::collections::BTreeSet;
use std::f64::consts::TAU;

use cadr::brep::{
    BooleanOp, BrepModel, ExtrudeConfig, FaceId, MassProperties, OriginFeature, Profile2d,
    ProfileLoop2d, RevolveConfig, SolidId, Surface, make_torus,
};
use calibr_features::{KernelSolid, kernel_boolean, kernel_extrude, kernel_revolve};
use serde::{Deserialize, Serialize};

use crate::error::AssemblyError;
use crate::ids::{InstanceId, MateId};
use crate::mate::{MateFrame, MateKind, MateSpec};
use crate::math::{add3, dot3, neg3, normalize3, orthonormal_complement, scale3, sub3};
use crate::scene::Se3;

const STEEL_DENSITY_KG_M3: f64 = 7850.0;
const KG_M3_TO_KG_MM3: f64 = 1e-9;
const MM_PER_INCH: f64 = 25.4;

struct IsoMetricDim {
    thread_d: f64,
    clear_close: f64,
    shcs_head_d: f64,
    shcs_head_h: f64,
    shcs_socket_af: f64,
    hex_af: f64,
    hex_head_h: f64,
    nut_h: f64,
    washer_id: f64,
    washer_od: f64,
    washer_h: f64,
}

const ISO_METRIC_TABLE: &[IsoMetricDim] = &[
    IsoMetricDim {
        thread_d: 3.0,
        clear_close: 3.2,
        shcs_head_d: 5.5,
        shcs_head_h: 3.0,
        shcs_socket_af: 2.5,
        hex_af: 5.5,
        hex_head_h: 2.0,
        nut_h: 2.4,
        washer_id: 3.2,
        washer_od: 7.0,
        washer_h: 0.5,
    },
    IsoMetricDim {
        thread_d: 4.0,
        clear_close: 4.3,
        shcs_head_d: 7.0,
        shcs_head_h: 4.0,
        shcs_socket_af: 3.0,
        hex_af: 7.0,
        hex_head_h: 2.8,
        nut_h: 3.2,
        washer_id: 4.3,
        washer_od: 9.0,
        washer_h: 0.8,
    },
    IsoMetricDim {
        thread_d: 5.0,
        clear_close: 5.3,
        shcs_head_d: 8.5,
        shcs_head_h: 5.0,
        shcs_socket_af: 4.0,
        hex_af: 8.0,
        hex_head_h: 3.5,
        nut_h: 4.7,
        washer_id: 5.3,
        washer_od: 10.0,
        washer_h: 1.0,
    },
    IsoMetricDim {
        thread_d: 6.0,
        clear_close: 6.4,
        shcs_head_d: 10.0,
        shcs_head_h: 6.0,
        shcs_socket_af: 5.0,
        hex_af: 10.0,
        hex_head_h: 4.0,
        nut_h: 5.2,
        washer_id: 6.4,
        washer_od: 12.0,
        washer_h: 1.6,
    },
    IsoMetricDim {
        thread_d: 8.0,
        clear_close: 8.4,
        shcs_head_d: 13.0,
        shcs_head_h: 8.0,
        shcs_socket_af: 6.0,
        hex_af: 13.0,
        hex_head_h: 5.3,
        nut_h: 6.8,
        washer_id: 8.4,
        washer_od: 16.0,
        washer_h: 1.6,
    },
    IsoMetricDim {
        thread_d: 10.0,
        clear_close: 10.5,
        shcs_head_d: 16.0,
        shcs_head_h: 10.0,
        shcs_socket_af: 8.0,
        hex_af: 16.0,
        hex_head_h: 6.4,
        nut_h: 8.4,
        washer_id: 10.5,
        washer_od: 20.0,
        washer_h: 2.0,
    },
    IsoMetricDim {
        thread_d: 12.0,
        clear_close: 13.0,
        shcs_head_d: 18.0,
        shcs_head_h: 12.0,
        shcs_socket_af: 10.0,
        hex_af: 18.0,
        hex_head_h: 7.5,
        nut_h: 10.8,
        washer_id: 13.0,
        washer_od: 24.0,
        washer_h: 2.5,
    },
    IsoMetricDim {
        thread_d: 16.0,
        clear_close: 17.0,
        shcs_head_d: 24.0,
        shcs_head_h: 16.0,
        shcs_socket_af: 14.0,
        hex_af: 24.0,
        hex_head_h: 10.0,
        nut_h: 14.8,
        washer_id: 17.0,
        washer_od: 30.0,
        washer_h: 3.0,
    },
    IsoMetricDim {
        thread_d: 20.0,
        clear_close: 21.0,
        shcs_head_d: 30.0,
        shcs_head_h: 20.0,
        shcs_socket_af: 17.0,
        hex_af: 30.0,
        hex_head_h: 12.5,
        nut_h: 18.0,
        washer_id: 21.0,
        washer_od: 37.0,
        washer_h: 3.0,
    },
];

const ISO_STANDARD_LENGTHS_MM: &[f64] = &[
    6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0, 70.0, 80.0, 90.0,
    100.0, 110.0, 120.0,
];

/// ANSI/ASME unified inch fastener nominal sizes (`#6` through `1/2"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ImperialFastenerSize {
    /// Unified `#6` (`0.138"` nominal major diameter).
    No6,
    /// Unified `#8` (`0.164"` nominal major diameter).
    No8,
    /// Unified `#10` (`0.190"` nominal major diameter).
    No10,
    /// Unified `1/4"` (`0.250"` nominal major diameter).
    Quarter,
    /// Unified `5/16"` (`0.3125"` nominal major diameter).
    FiveSixteenths,
    /// Unified `3/8"` (`0.375"` nominal major diameter).
    ThreeEighths,
    /// Unified `1/2"` (`0.500"` nominal major diameter).
    Half,
}

impl ImperialFastenerSize {
    /// Returns all supported ANSI/ASME imperial fastener sizes in ascending diameter order.
    #[must_use]
    pub const fn all() -> &'static [Self] {
        &[
            Self::No6,
            Self::No8,
            Self::No10,
            Self::Quarter,
            Self::FiveSixteenths,
            Self::ThreeEighths,
            Self::Half,
        ]
    }

    /// Returns the canonical ANSI/ASME size designation string (for example `"1/4-20"`).
    #[must_use]
    pub const fn designation(self) -> &'static str {
        match self {
            Self::No6 => "#6-32",
            Self::No8 => "#8-32",
            Self::No10 => "#10-24",
            Self::Quarter => "1/4-20",
            Self::FiveSixteenths => "5/16-18",
            Self::ThreeEighths => "3/8-16",
            Self::Half => "1/2-13",
        }
    }

    /// Returns the nominal major thread diameter in millimetres.
    #[must_use]
    pub fn thread_diameter_mm(self) -> f64 {
        asme_entry(self).thread_d
    }
}

const ASME_IMPERIAL_TABLE: &[IsoMetricDim] = &[
    // #6 (0.138")
    IsoMetricDim {
        thread_d: 0.138 * MM_PER_INCH,
        clear_close: 0.1495 * MM_PER_INCH,
        shcs_head_d: 0.226 * MM_PER_INCH,
        shcs_head_h: 0.138 * MM_PER_INCH,
        shcs_socket_af: (7.0 / 64.0) * MM_PER_INCH,
        hex_af: 0.250 * MM_PER_INCH,
        hex_head_h: 0.093 * MM_PER_INCH,
        nut_h: 0.109 * MM_PER_INCH,
        washer_id: 0.156 * MM_PER_INCH,
        washer_od: 0.375 * MM_PER_INCH,
        washer_h: 0.049 * MM_PER_INCH,
    },
    // #8 (0.164")
    IsoMetricDim {
        thread_d: 0.164 * MM_PER_INCH,
        clear_close: 0.177 * MM_PER_INCH,
        shcs_head_d: 0.270 * MM_PER_INCH,
        shcs_head_h: 0.164 * MM_PER_INCH,
        shcs_socket_af: (9.0 / 64.0) * MM_PER_INCH,
        hex_af: 0.3125 * MM_PER_INCH,
        hex_head_h: 0.110 * MM_PER_INCH,
        nut_h: 0.130 * MM_PER_INCH,
        washer_id: 0.188 * MM_PER_INCH,
        washer_od: 0.438 * MM_PER_INCH,
        washer_h: 0.049 * MM_PER_INCH,
    },
    // #10 (0.190")
    IsoMetricDim {
        thread_d: 0.190 * MM_PER_INCH,
        clear_close: 0.201 * MM_PER_INCH,
        shcs_head_d: 0.312 * MM_PER_INCH,
        shcs_head_h: 0.190 * MM_PER_INCH,
        shcs_socket_af: (5.0 / 32.0) * MM_PER_INCH,
        hex_af: 0.375 * MM_PER_INCH,
        hex_head_h: 0.120 * MM_PER_INCH,
        nut_h: 0.130 * MM_PER_INCH,
        washer_id: 0.219 * MM_PER_INCH,
        washer_od: 0.500 * MM_PER_INCH,
        washer_h: 0.049 * MM_PER_INCH,
    },
    // 1/4" (0.250")
    IsoMetricDim {
        thread_d: 0.250 * MM_PER_INCH,
        clear_close: 0.266 * MM_PER_INCH,
        shcs_head_d: 0.375 * MM_PER_INCH,
        shcs_head_h: 0.250 * MM_PER_INCH,
        shcs_socket_af: (3.0 / 16.0) * MM_PER_INCH,
        hex_af: 0.4375 * MM_PER_INCH,
        hex_head_h: 0.163 * MM_PER_INCH,
        nut_h: 0.219 * MM_PER_INCH,
        washer_id: 0.281 * MM_PER_INCH,
        washer_od: 0.625 * MM_PER_INCH,
        washer_h: 0.065 * MM_PER_INCH,
    },
    // 5/16" (0.3125")
    IsoMetricDim {
        thread_d: 0.3125 * MM_PER_INCH,
        clear_close: 0.332 * MM_PER_INCH,
        shcs_head_d: 0.469 * MM_PER_INCH,
        shcs_head_h: 0.3125 * MM_PER_INCH,
        shcs_socket_af: 0.250 * MM_PER_INCH,
        hex_af: 0.500 * MM_PER_INCH,
        hex_head_h: 0.211 * MM_PER_INCH,
        nut_h: 0.266 * MM_PER_INCH,
        washer_id: 0.344 * MM_PER_INCH,
        washer_od: 0.688 * MM_PER_INCH,
        washer_h: 0.065 * MM_PER_INCH,
    },
    // 3/8" (0.375")
    IsoMetricDim {
        thread_d: 0.375 * MM_PER_INCH,
        clear_close: 0.397 * MM_PER_INCH,
        shcs_head_d: 0.562 * MM_PER_INCH,
        shcs_head_h: 0.375 * MM_PER_INCH,
        shcs_socket_af: (5.0 / 16.0) * MM_PER_INCH,
        hex_af: 0.5625 * MM_PER_INCH,
        hex_head_h: 0.243 * MM_PER_INCH,
        nut_h: 0.328 * MM_PER_INCH,
        washer_id: 0.406 * MM_PER_INCH,
        washer_od: 0.812 * MM_PER_INCH,
        washer_h: 0.065 * MM_PER_INCH,
    },
    // 1/2" (0.500")
    IsoMetricDim {
        thread_d: 0.500 * MM_PER_INCH,
        clear_close: 0.531 * MM_PER_INCH,
        shcs_head_d: 0.750 * MM_PER_INCH,
        shcs_head_h: 0.500 * MM_PER_INCH,
        shcs_socket_af: 0.375 * MM_PER_INCH,
        hex_af: 0.750 * MM_PER_INCH,
        hex_head_h: 0.323 * MM_PER_INCH,
        nut_h: 0.438 * MM_PER_INCH,
        washer_id: 0.531 * MM_PER_INCH,
        washer_od: 1.062 * MM_PER_INCH,
        washer_h: 0.095 * MM_PER_INCH,
    },
];

const ASME_STANDARD_LENGTHS_IN: &[f64] = &[
    0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0,
];

fn asme_entry(size: ImperialFastenerSize) -> &'static IsoMetricDim {
    let idx = match size {
        ImperialFastenerSize::No6 => 0,
        ImperialFastenerSize::No8 => 1,
        ImperialFastenerSize::No10 => 2,
        ImperialFastenerSize::Quarter => 3,
        ImperialFastenerSize::FiveSixteenths => 4,
        ImperialFastenerSize::ThreeEighths => 5,
        ImperialFastenerSize::Half => 6,
    };
    &ASME_IMPERIAL_TABLE[idx]
}

/// Standard mechanical hardware component categories with ISO/ASME dimensional parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum HardwareKind {
    /// ISO 4762 socket head cap screw.
    SocketHeadCapScrew {
        /// Nominal thread diameter in millimetres.
        thread_d_mm: f64,
        /// Nominal under-head shank length in millimetres.
        length_mm: f64,
    },
    /// ISO 4017 hexagon head bolt.
    HexBolt {
        /// Nominal thread diameter in millimetres.
        thread_d_mm: f64,
        /// Nominal under-head shank length in millimetres.
        length_mm: f64,
    },
    /// ISO 4032 hexagon nut.
    HexNut {
        /// Nominal thread diameter in millimetres.
        thread_d_mm: f64,
    },
    /// ISO 7089 plain flat washer.
    PlainWasher {
        /// Nominal screw diameter in millimetres.
        nominal_d_mm: f64,
    },
    /// ISO 2338 parallel cylindrical dowel pin.
    DowelPin {
        /// Pin outer diameter in millimetres.
        diameter_mm: f64,
        /// Overall pin length in millimetres.
        length_mm: f64,
    },
    /// ISO 15 radial ball bearing envelope ring.
    BallBearing {
        /// Inner bore diameter in millimetres.
        bore_d_mm: f64,
        /// Outer race diameter in millimetres.
        outer_d_mm: f64,
        /// Axial width in millimetres.
        width_mm: f64,
    },
    /// AS568 elastomeric O-ring torus.
    ORing {
        /// Unstretched inner diameter in millimetres.
        inner_d_mm: f64,
        /// Circular cross-section diameter in millimetres.
        cross_section_mm: f64,
    },
    /// DIN 7991 / ISO 10642 flat-head countersunk socket screw.
    FlatHeadCountersunkScrew {
        /// Nominal thread diameter in millimetres.
        thread_d_mm: f64,
        /// Overall screw length from flush head top to tip in millimetres.
        length_mm: f64,
        /// Included countersink cone angle in degrees (typically `90.0` metric or `82.0` imperial).
        head_angle_deg: f64,
    },
    /// DIN 471 (external) or DIN 472 (internal) C-shaped retaining ring.
    Circlip {
        /// Nominal shaft diameter (external) or bore diameter (internal) in millimetres.
        shaft_or_bore_d_mm: f64,
        /// Axial ring thickness in millimetres.
        thickness_mm: f64,
        /// Radial section width in millimetres.
        radial_width_mm: f64,
        /// Angular gap opening in degrees (`1.0 < gap_angle_deg < 180.0`).
        gap_angle_deg: f64,
        /// When `true`, models an internal bore circlip (DIN 472); otherwise external shaft circlip (DIN 471).
        internal: bool,
    },
    /// ASME B16.5 / EN 1092-1 flanged pipe fitting with concentric bore and hub neck.
    FlangedPipeFitting {
        /// Pipe neck outer diameter in millimetres.
        pipe_od_mm: f64,
        /// Through-bore inner diameter in millimetres.
        pipe_id_mm: f64,
        /// Flange outer diameter in millimetres.
        flange_od_mm: f64,
        /// Flange plate axial thickness in millimetres.
        flange_thickness_mm: f64,
        /// Hub neck axial length beyond the flange face in millimetres.
        neck_length_mm: f64,
    },
    /// ISO 15 multi-ring radial ball bearing with stepped inner/outer races and recessed shield web.
    MultiRingBearing {
        /// Inner race bore diameter in millimetres.
        bore_d_mm: f64,
        /// Outer race outside diameter in millimetres.
        outer_d_mm: f64,
        /// Overall axial bearing width in millimetres.
        width_mm: f64,
        /// Radial wall thickness of each bearing race in millimetres.
        race_thickness_mm: f64,
        /// Axial inset of the recessed shield web on both faces in millimetres.
        shield_recess_mm: f64,
    },
}

/// Standardized hardware item descriptor paired with material and standard catalog coding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareSpec {
    /// Parametric hardware category and dimensions.
    pub kind: HardwareKind,
    /// Governing standard designation (e.g. `"ISO 4762"`).
    pub standard_code: String,
    /// Canonical part number string.
    pub part_number: String,
    /// Engineering material designation.
    pub material: String,
    /// Uniform material density in `kg/m^3`.
    pub density_kg_m3: f64,
}

/// Selects an ISO 4762 metric socket head cap screw (`M3..M20`) matching an ISO 273 clearance hole
/// and standard length providing full engagement past `stack_thickness_mm`.
#[must_use]
pub fn auto_size_shcs_for_hole(hole_diameter_mm: f64, stack_thickness_mm: f64) -> HardwareSpec {
    let hole_d = if hole_diameter_mm.is_finite() && hole_diameter_mm > 0.0 {
        hole_diameter_mm
    } else {
        3.4
    };
    let stack = if stack_thickness_mm.is_finite() && stack_thickness_mm > 0.0 {
        stack_thickness_mm
    } else {
        0.0
    };

    let mut chosen = &ISO_METRIC_TABLE[0];
    for entry in ISO_METRIC_TABLE {
        if entry.clear_close <= hole_d + 1e-6 {
            chosen = entry;
        } else {
            break;
        }
    }

    let min_length = stack + 1.25 * chosen.thread_d;
    let length_mm = ISO_STANDARD_LENGTHS_MM
        .iter()
        .copied()
        .find(|&len| len + 1e-9 >= min_length)
        .unwrap_or(120.0);

    HardwareSpec {
        kind: HardwareKind::SocketHeadCapScrew {
            thread_d_mm: chosen.thread_d,
            length_mm,
        },
        standard_code: "ISO 4762".to_string(),
        part_number: format!("ISO4762-M{}-{}", chosen.thread_d as u32, length_mm as u32),
        material: "Alloy Steel 12.9".to_string(),
        density_kg_m3: STEEL_DENSITY_KG_M3,
    }
}

/// Builds an ANSI/ASME B18.3 imperial socket head cap screw specification.
#[must_use]
pub fn asme_shcs_spec(size: ImperialFastenerSize, length_in: f64) -> HardwareSpec {
    let entry = asme_entry(size);
    let len_in = if length_in.is_finite() && length_in > 0.0 {
        length_in
    } else {
        0.5
    };
    HardwareSpec {
        kind: HardwareKind::SocketHeadCapScrew {
            thread_d_mm: entry.thread_d,
            length_mm: len_in * MM_PER_INCH,
        },
        standard_code: "ASME B18.3".to_string(),
        part_number: format!("ASMEB18.3-{}-{len_in:.3}IN", size.designation()),
        material: "Alloy Steel ASTM A574".to_string(),
        density_kg_m3: STEEL_DENSITY_KG_M3,
    }
}

/// Builds an ANSI/ASME B18.2.1 imperial hex head cap screw specification.
#[must_use]
pub fn asme_hex_bolt_spec(size: ImperialFastenerSize, length_in: f64) -> HardwareSpec {
    let entry = asme_entry(size);
    let len_in = if length_in.is_finite() && length_in > 0.0 {
        length_in
    } else {
        0.5
    };
    HardwareSpec {
        kind: HardwareKind::HexBolt {
            thread_d_mm: entry.thread_d,
            length_mm: len_in * MM_PER_INCH,
        },
        standard_code: "ASME B18.2.1".to_string(),
        part_number: format!("ASMEB18.2.1-{}-{len_in:.3}IN", size.designation()),
        material: "Alloy Steel Grade 8".to_string(),
        density_kg_m3: STEEL_DENSITY_KG_M3,
    }
}

/// Builds an ANSI/ASME B18.2.2 imperial hex nut specification.
#[must_use]
pub fn asme_hex_nut_spec(size: ImperialFastenerSize) -> HardwareSpec {
    let entry = asme_entry(size);
    HardwareSpec {
        kind: HardwareKind::HexNut {
            thread_d_mm: entry.thread_d,
        },
        standard_code: "ASME B18.2.2".to_string(),
        part_number: format!("ASMEB18.2.2-{}", size.designation()),
        material: "Alloy Steel Grade 8".to_string(),
        density_kg_m3: STEEL_DENSITY_KG_M3,
    }
}

/// Builds an ANSI/ASME B18.21.1 imperial plain flat washer specification.
#[must_use]
pub fn asme_plain_washer_spec(size: ImperialFastenerSize) -> HardwareSpec {
    let entry = asme_entry(size);
    HardwareSpec {
        kind: HardwareKind::PlainWasher {
            nominal_d_mm: entry.thread_d,
        },
        standard_code: "ASME B18.21.1".to_string(),
        part_number: format!("ASMEB18.21.1-{}", size.designation()),
        material: "Hardened Steel".to_string(),
        density_kg_m3: STEEL_DENSITY_KG_M3,
    }
}

/// Builds a DIN 7991 / ISO 10642 metric 90-degree flat-head countersunk socket screw specification.
#[must_use]
pub fn din_countersunk_screw_spec(thread_d_mm: f64, length_mm: f64) -> HardwareSpec {
    HardwareSpec {
        kind: HardwareKind::FlatHeadCountersunkScrew {
            thread_d_mm,
            length_mm,
            head_angle_deg: 90.0,
        },
        standard_code: "ISO 10642 / DIN 7991".to_string(),
        part_number: format!("DIN7991-M{}-{}", thread_d_mm as u32, length_mm as u32),
        material: "Alloy Steel 10.9".to_string(),
        density_kg_m3: STEEL_DENSITY_KG_M3,
    }
}

/// Builds a DIN 471 (external) or DIN 472 (internal) retaining ring (`Circlip`) specification.
#[must_use]
pub fn circlip_spec(
    shaft_or_bore_d_mm: f64,
    thickness_mm: f64,
    radial_width_mm: f64,
    internal: bool,
) -> HardwareSpec {
    let (std_code, prefix) = if internal {
        ("DIN 472", "DIN472-INT")
    } else {
        ("DIN 471", "DIN471-EXT")
    };
    HardwareSpec {
        kind: HardwareKind::Circlip {
            shaft_or_bore_d_mm,
            thickness_mm,
            radial_width_mm,
            gap_angle_deg: 28.0,
            internal,
        },
        standard_code: std_code.to_string(),
        part_number: format!("{prefix}-{}x{thickness_mm:.1}", shaft_or_bore_d_mm as u32),
        material: "Spring Steel C67S".to_string(),
        density_kg_m3: STEEL_DENSITY_KG_M3,
    }
}

/// Builds an ASME B16.5 flanged pipe fitting specification.
#[must_use]
pub fn flanged_pipe_fitting_spec(
    pipe_od_mm: f64,
    pipe_id_mm: f64,
    flange_od_mm: f64,
    flange_thickness_mm: f64,
    neck_length_mm: f64,
) -> HardwareSpec {
    HardwareSpec {
        kind: HardwareKind::FlangedPipeFitting {
            pipe_od_mm,
            pipe_id_mm,
            flange_od_mm,
            flange_thickness_mm,
            neck_length_mm,
        },
        standard_code: "ASME B16.5".to_string(),
        part_number: format!("ASMEB16.5-DN{}", pipe_id_mm as u32),
        material: "Carbon Steel ASTM A105".to_string(),
        density_kg_m3: STEEL_DENSITY_KG_M3,
    }
}

/// Builds an ISO 15 multi-ring radial ball bearing specification with stepped inner/outer races.
#[must_use]
pub fn multi_ring_bearing_spec(
    bore_d_mm: f64,
    outer_d_mm: f64,
    width_mm: f64,
    race_thickness_mm: f64,
    shield_recess_mm: f64,
) -> HardwareSpec {
    HardwareSpec {
        kind: HardwareKind::MultiRingBearing {
            bore_d_mm,
            outer_d_mm,
            width_mm,
            race_thickness_mm,
            shield_recess_mm,
        },
        standard_code: "ISO 15".to_string(),
        part_number: format!(
            "ISO15-MRB-{}x{}x{}",
            bore_d_mm as u32, outer_d_mm as u32, width_mm as u32
        ),
        material: "Bearing Steel 100Cr6".to_string(),
        density_kg_m3: STEEL_DENSITY_KG_M3,
    }
}

/// Options governing fastener stack auto-selection and mate/instance ID allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoDropConfig {
    /// Host plate instance identifier inside the target [`crate::AssemblyScene`].
    pub host_instance: InstanceId,
    /// Instance identifier assigned to the generated bolt or screw.
    pub bolt_instance: InstanceId,
    /// Instance identifier assigned to the generated plain flat washer.
    pub washer_instance: InstanceId,
    /// Instance identifier assigned to the generated hex nut.
    pub nut_instance: InstanceId,
    /// Starting [`MateId`] for emitted coaxial and seating mates (allocates 6 sequential IDs).
    pub first_mate_id: MateId,
    /// When `true`, selects from the ANSI/ASME imperial catalog instead of ISO metric.
    pub imperial: bool,
    /// When `true`, uses a hex bolt instead of a socket head cap screw.
    pub use_hex_bolt: bool,
    /// When `true`, reverses the insertion direction along the opposite hole axis.
    pub flip_direction: bool,
}

impl Default for AutoDropConfig {
    fn default() -> Self {
        Self {
            host_instance: InstanceId(1),
            bolt_instance: InstanceId(2),
            washer_instance: InstanceId(3),
            nut_instance: InstanceId(4),
            first_mate_id: MateId(1),
            imperial: false,
            use_hex_bolt: false,
            flip_direction: false,
        }
    }
}

/// Complete auto-sized and placed fastener stack (bolt + washer + nut) with exact `SE(3)` poses and mates.
#[derive(Debug, Clone)]
pub struct AutoDropStack {
    /// Detected cylindrical bore diameter in millimetres.
    pub hole_diameter_mm: f64,
    /// Detected cylindrical bore axial depth in millimetres.
    pub hole_depth_mm: f64,
    /// Hole entry center `[x, y, z]` in host-solid local coordinates (mm).
    pub hole_top_origin_mm: [f64; 3],
    /// Hole exit center `[x, y, z]` in host-solid local coordinates (mm).
    pub hole_bottom_origin_mm: [f64; 3],
    /// Unit bore axis pointing from the nut exit face toward the bolt head entry face.
    pub hole_axis: [f64; 3],
    /// Selected bolt/screw catalog specification.
    pub bolt_spec: HardwareSpec,
    /// Selected plain washer catalog specification.
    pub washer_spec: HardwareSpec,
    /// Selected hex nut catalog specification.
    pub nut_spec: HardwareSpec,
    /// Generated manifold B-Rep solid for the bolt/screw.
    pub bolt_solid: KernelSolid,
    /// Generated manifold B-Rep solid for the plain washer.
    pub washer_solid: KernelSolid,
    /// Generated manifold B-Rep solid for the hex nut.
    pub nut_solid: KernelSolid,
    /// Exact initial `SE(3)` placement of the bolt in host-solid coordinates.
    pub bolt_se3: Se3,
    /// Exact initial `SE(3)` placement of the washer in host-solid coordinates.
    pub washer_se3: Se3,
    /// Exact initial `SE(3)` placement of the nut in host-solid coordinates.
    pub nut_se3: Se3,
    /// Emitted coaxial (`Concentric`) and seating (`Coincident`) mates locking the stack to the host plate.
    pub mates: Vec<MateSpec>,
}

/// Inspects cylindrical `hole_face` on `(host_model, host_solid)` (`radius`, `axis`, `depth`),
/// selects the matching standard bolt + washer + nut from the catalog, computes exact `SE(3)`
/// placements, and emits coaxial + coincident [`MateSpec`] constraints automatically.
pub fn auto_drop_fastener_stack(
    host_model: &BrepModel,
    host_solid: SolidId,
    hole_face: FaceId,
    spec: AutoDropConfig,
) -> Result<AutoDropStack, AssemblyError> {
    let solid = host_model.solids.get(host_solid).ok_or_else(|| {
        AssemblyError::InvalidParameter(format!("host solid {host_solid:?} does not exist"))
    })?;
    let mut solid_faces = BTreeSet::new();
    if let Some(sh) = host_model.shells.get(solid.outer_shell) {
        solid_faces.extend(sh.faces.iter().copied());
    }
    for &sh_id in &solid.inner_shells {
        if let Some(sh) = host_model.shells.get(sh_id) {
            solid_faces.extend(sh.faces.iter().copied());
        }
    }
    if !solid_faces.contains(&hole_face) {
        return Err(AssemblyError::InvalidParameter(format!(
            "hole face {hole_face:?} does not belong to host solid {host_solid:?}"
        )));
    }

    let face = host_model.faces.get(hole_face).ok_or_else(|| {
        AssemblyError::InvalidParameter(format!("hole face {hole_face:?} does not exist"))
    })?;
    let Surface::Cylinder {
        origin,
        axis,
        radius,
        ..
    } = face.surface
    else {
        return Err(AssemblyError::InvalidParameter(format!(
            "auto_drop_fastener_stack requires a cylindrical hole face, got {:?}",
            face.surface
        )));
    };
    check_pos(radius, "hole cylinder radius")?;

    let mut hole_axis = normalize3(axis, "hole cylinder axis")?;
    if spec.flip_direction {
        hole_axis = neg3(hole_axis);
    }

    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    let mut loop_ids = Vec::with_capacity(1 + face.inner_loops.len());
    loop_ids.push(face.outer_loop);
    loop_ids.extend_from_slice(&face.inner_loops);
    for lid in loop_ids {
        for ce_id in host_model.loop_coedges(lid)? {
            let Some(ce) = host_model.coedges.get(ce_id) else {
                continue;
            };
            let Some(edge) = host_model.edges.get(ce.edge) else {
                continue;
            };
            for vid in [edge.start, edge.end] {
                if let Some(v) = host_model.vertices.get(vid) {
                    let t = dot3(sub3(v.point, origin), hole_axis);
                    t_min = t_min.min(t);
                    t_max = t_max.max(t);
                }
            }
        }
    }

    if !t_min.is_finite() || !t_max.is_finite() || (t_max - t_min) <= 1e-6 {
        return Err(AssemblyError::InvalidParameter(
            "unable to determine positive axial depth of cylindrical hole face".to_string(),
        ));
    }

    let hole_diameter_mm = 2.0 * radius;
    let hole_depth_mm = t_max - t_min;
    let hole_top_origin_mm = add3(origin, scale3(hole_axis, t_max));
    let hole_bottom_origin_mm = add3(origin, scale3(hole_axis, t_min));

    let (bolt_spec, washer_spec, nut_spec, washer_h, nut_h) = if spec.imperial {
        let mut chosen_idx = 0usize;
        for (i, entry) in ASME_IMPERIAL_TABLE.iter().enumerate() {
            if entry.clear_close <= hole_diameter_mm + 1e-6 {
                chosen_idx = i;
            } else {
                break;
            }
        }
        let imp_size = ImperialFastenerSize::all()[chosen_idx];
        let entry = &ASME_IMPERIAL_TABLE[chosen_idx];
        let min_len_mm = hole_depth_mm + entry.washer_h + 1.25 * entry.thread_d;
        let min_len_in = min_len_mm / MM_PER_INCH;
        let len_in = ASME_STANDARD_LENGTHS_IN
            .iter()
            .copied()
            .find(|&l| l + 1e-9 >= min_len_in)
            .unwrap_or(4.0);
        let bolt = if spec.use_hex_bolt {
            asme_hex_bolt_spec(imp_size, len_in)
        } else {
            asme_shcs_spec(imp_size, len_in)
        };
        let washer = asme_plain_washer_spec(imp_size);
        let nut = asme_hex_nut_spec(imp_size);
        (bolt, washer, nut, entry.washer_h, entry.nut_h)
    } else {
        let mut chosen = &ISO_METRIC_TABLE[0];
        for entry in ISO_METRIC_TABLE {
            if entry.clear_close <= hole_diameter_mm + 1e-6 {
                chosen = entry;
            } else {
                break;
            }
        }
        let min_len_mm = hole_depth_mm + chosen.washer_h + 1.25 * chosen.thread_d;
        let length_mm = ISO_STANDARD_LENGTHS_MM
            .iter()
            .copied()
            .find(|&l| l + 1e-9 >= min_len_mm)
            .unwrap_or(120.0);
        let bolt = if spec.use_hex_bolt {
            HardwareSpec {
                kind: HardwareKind::HexBolt {
                    thread_d_mm: chosen.thread_d,
                    length_mm,
                },
                standard_code: "ISO 4017".to_string(),
                part_number: format!("ISO4017-M{}-{}", chosen.thread_d as u32, length_mm as u32),
                material: "Alloy Steel 10.9".to_string(),
                density_kg_m3: STEEL_DENSITY_KG_M3,
            }
        } else {
            auto_size_shcs_for_hole(hole_diameter_mm, hole_depth_mm + chosen.washer_h)
        };
        let washer = HardwareSpec {
            kind: HardwareKind::PlainWasher {
                nominal_d_mm: chosen.thread_d,
            },
            standard_code: "ISO 7089".to_string(),
            part_number: format!("ISO7089-M{}", chosen.thread_d as u32),
            material: "Hardened Steel 300HV".to_string(),
            density_kg_m3: STEEL_DENSITY_KG_M3,
        };
        let nut = HardwareSpec {
            kind: HardwareKind::HexNut {
                thread_d_mm: chosen.thread_d,
            },
            standard_code: "ISO 4032".to_string(),
            part_number: format!("ISO4032-M{}", chosen.thread_d as u32),
            material: "Alloy Steel Class 10".to_string(),
            density_kg_m3: STEEL_DENSITY_KG_M3,
        };
        (bolt, washer, nut, chosen.washer_h, chosen.nut_h)
    };

    let (bolt_solid, _) =
        generate_hardware_solid(&bolt_spec, OriginFeature::new(spec.bolt_instance.0, 0))?;
    let (washer_solid, _) =
        generate_hardware_solid(&washer_spec, OriginFeature::new(spec.washer_instance.0, 0))?;
    let (nut_solid, _) =
        generate_hardware_solid(&nut_spec, OriginFeature::new(spec.nut_instance.0, 0))?;

    let (e1, e2) = orthonormal_complement(hole_axis)?;
    let rot = [
        [e1[0], e2[0], hole_axis[0]],
        [e1[1], e2[1], hole_axis[1]],
        [e1[2], e2[2], hole_axis[2]],
    ];

    let washer_se3 = Se3 {
        rot,
        trans: hole_top_origin_mm,
    };
    let bolt_se3 = Se3 {
        rot,
        trans: add3(hole_top_origin_mm, scale3(hole_axis, washer_h)),
    };
    let nut_se3 = Se3 {
        rot,
        trans: sub3(hole_bottom_origin_mm, scale3(hole_axis, nut_h)),
    };

    let top_frame = MateFrame::new(hole_top_origin_mm, hole_axis)?;
    let bottom_frame = MateFrame::new(hole_bottom_origin_mm, hole_axis)?;
    let z_origin_frame = MateFrame::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])?;
    let washer_top_frame = MateFrame::new([0.0, 0.0, washer_h], [0.0, 0.0, 1.0])?;
    let nut_top_frame = MateFrame::new([0.0, 0.0, nut_h], [0.0, 0.0, 1.0])?;

    let mid = spec.first_mate_id.0;
    let mates = vec![
        MateSpec {
            id: MateId(mid),
            name: "autodrop_washer_concentric".to_string(),
            instance_a: spec.host_instance,
            frame_a: top_frame,
            instance_b: spec.washer_instance,
            frame_b: z_origin_frame,
            kind: MateKind::Concentric { aligned: true },
            enabled: true,
        },
        MateSpec {
            id: MateId(mid + 1),
            name: "autodrop_washer_seat".to_string(),
            instance_a: spec.host_instance,
            frame_a: top_frame,
            instance_b: spec.washer_instance,
            frame_b: z_origin_frame,
            kind: MateKind::Coincident { flipped: false },
            enabled: true,
        },
        MateSpec {
            id: MateId(mid + 2),
            name: "autodrop_bolt_concentric".to_string(),
            instance_a: spec.host_instance,
            frame_a: top_frame,
            instance_b: spec.bolt_instance,
            frame_b: z_origin_frame,
            kind: MateKind::Concentric { aligned: true },
            enabled: true,
        },
        MateSpec {
            id: MateId(mid + 3),
            name: "autodrop_bolt_seat".to_string(),
            instance_a: spec.washer_instance,
            frame_a: washer_top_frame,
            instance_b: spec.bolt_instance,
            frame_b: z_origin_frame,
            kind: MateKind::Coincident { flipped: false },
            enabled: true,
        },
        MateSpec {
            id: MateId(mid + 4),
            name: "autodrop_nut_concentric".to_string(),
            instance_a: spec.host_instance,
            frame_a: bottom_frame,
            instance_b: spec.nut_instance,
            frame_b: nut_top_frame,
            kind: MateKind::Concentric { aligned: true },
            enabled: true,
        },
        MateSpec {
            id: MateId(mid + 5),
            name: "autodrop_nut_seat".to_string(),
            instance_a: spec.host_instance,
            frame_a: bottom_frame,
            instance_b: spec.nut_instance,
            frame_b: nut_top_frame,
            kind: MateKind::Coincident { flipped: false },
            enabled: true,
        },
    ];

    Ok(AutoDropStack {
        hole_diameter_mm,
        hole_depth_mm,
        hole_top_origin_mm,
        hole_bottom_origin_mm,
        hole_axis,
        bolt_spec,
        washer_spec,
        nut_spec,
        bolt_solid,
        washer_solid,
        nut_solid,
        bolt_se3,
        washer_se3,
        nut_se3,
        mates,
    })
}

/// Builds a validated manifold [`KernelSolid`] and exact [`MassProperties`] (`mass` in kg, coordinates in mm)
/// for `spec`.
pub fn generate_hardware_solid(
    spec: &HardwareSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, MassProperties), AssemblyError> {
    if !spec.density_kg_m3.is_finite() || spec.density_kg_m3 <= 0.0 {
        return Err(AssemblyError::InvalidParameter(format!(
            "hardware density_kg_m3 must be finite and positive, got {}",
            spec.density_kg_m3
        )));
    }

    let solid = match spec.kind {
        HardwareKind::SocketHeadCapScrew {
            thread_d_mm,
            length_mm,
        } => build_shcs_solid(thread_d_mm, length_mm, origin)?,
        HardwareKind::HexBolt {
            thread_d_mm,
            length_mm,
        } => build_hex_bolt_solid(thread_d_mm, length_mm, origin)?,
        HardwareKind::HexNut { thread_d_mm } => build_hex_nut_solid(thread_d_mm, origin)?,
        HardwareKind::PlainWasher { nominal_d_mm } => build_washer_solid(nominal_d_mm, origin)?,
        HardwareKind::DowelPin {
            diameter_mm,
            length_mm,
        } => build_dowel_pin_solid(diameter_mm, length_mm, origin)?,
        HardwareKind::BallBearing {
            bore_d_mm,
            outer_d_mm,
            width_mm,
        } => build_ball_bearing_solid(bore_d_mm, outer_d_mm, width_mm, origin)?,
        HardwareKind::ORing {
            inner_d_mm,
            cross_section_mm,
        } => build_oring_solid(inner_d_mm, cross_section_mm)?,
        HardwareKind::FlatHeadCountersunkScrew {
            thread_d_mm,
            length_mm,
            head_angle_deg,
        } => build_countersunk_screw_solid(thread_d_mm, length_mm, head_angle_deg, origin)?,
        HardwareKind::Circlip {
            shaft_or_bore_d_mm,
            thickness_mm,
            radial_width_mm,
            gap_angle_deg,
            internal,
        } => build_circlip_solid(
            shaft_or_bore_d_mm,
            thickness_mm,
            radial_width_mm,
            gap_angle_deg,
            internal,
            origin,
        )?,
        HardwareKind::FlangedPipeFitting {
            pipe_od_mm,
            pipe_id_mm,
            flange_od_mm,
            flange_thickness_mm,
            neck_length_mm,
        } => build_flanged_pipe_fitting_solid(
            pipe_od_mm,
            pipe_id_mm,
            flange_od_mm,
            flange_thickness_mm,
            neck_length_mm,
            origin,
        )?,
        HardwareKind::MultiRingBearing {
            bore_d_mm,
            outer_d_mm,
            width_mm,
            race_thickness_mm,
            shield_recess_mm,
        } => build_multi_ring_bearing_solid(
            bore_d_mm,
            outer_d_mm,
            width_mm,
            race_thickness_mm,
            shield_recess_mm,
            origin,
        )?,
    };

    solid.validate()?;
    let mass = solid.mass_properties(spec.density_kg_m3 * KG_M3_TO_KG_MM3)?;
    Ok((solid, mass))
}

fn check_pos(val: f64, label: &str) -> Result<(), AssemblyError> {
    if !val.is_finite() || val <= 0.0 {
        return Err(AssemblyError::InvalidParameter(format!(
            "{label} must be finite and positive, got {val}"
        )));
    }
    Ok(())
}

fn lookup_metric_entry(nominal_d: f64) -> Option<&'static IsoMetricDim> {
    ISO_METRIC_TABLE
        .iter()
        .chain(ASME_IMPERIAL_TABLE.iter())
        .find(|e| (e.thread_d - nominal_d).abs() <= 0.05)
}

fn shcs_dimensions(thread_d: f64) -> (f64, f64, f64) {
    if let Some(entry) = lookup_metric_entry(thread_d) {
        (entry.shcs_head_d, entry.shcs_head_h, entry.shcs_socket_af)
    } else {
        (1.65 * thread_d, thread_d, 0.8 * thread_d)
    }
}

fn hex_bolt_dimensions(thread_d: f64) -> (f64, f64) {
    if let Some(entry) = lookup_metric_entry(thread_d) {
        (entry.hex_af, entry.hex_head_h)
    } else {
        (1.65 * thread_d, 0.65 * thread_d)
    }
}

fn hex_nut_dimensions(thread_d: f64) -> (f64, f64) {
    if let Some(entry) = lookup_metric_entry(thread_d) {
        (entry.hex_af, entry.nut_h)
    } else {
        (1.65 * thread_d, 0.85 * thread_d)
    }
}

/// Exact resolved geometric dimensions in millimetres for a [`HardwareKind`],
/// derived directly from the ISO/ASME solid builder tables.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HardwareDimensions {
    /// Socket head cap screw (`ISO 4762` / `ASME B18.3`).
    SocketHeadCapScrew {
        /// Nominal thread diameter in millimetres.
        thread_d_mm: f64,
        /// Nominal under-head shank length in millimetres.
        length_mm: f64,
        /// Cylindrical head outer diameter in millimetres.
        head_d_mm: f64,
        /// Cylindrical head height in millimetres.
        head_h_mm: f64,
        /// Hex socket width across flats in millimetres.
        socket_af_mm: f64,
        /// Hex socket axial depth in millimetres.
        socket_depth_mm: f64,
        /// Close clearance hole diameter in millimetres, when in the standard table.
        clear_close_mm: Option<f64>,
    },
    /// Hexagon head bolt (`ISO 4017` / `ASME B18.2.1`).
    HexBolt {
        /// Nominal thread diameter in millimetres.
        thread_d_mm: f64,
        /// Nominal under-head shank length in millimetres.
        length_mm: f64,
        /// Hex head width across flats in millimetres.
        hex_af_mm: f64,
        /// Hex head width across corners in millimetres.
        hex_ac_mm: f64,
        /// Hex head height in millimetres.
        head_h_mm: f64,
        /// Close clearance hole diameter in millimetres, when in the standard table.
        clear_close_mm: Option<f64>,
    },
    /// Hexagon nut (`ISO 4032` / `ASME B18.2.2`).
    HexNut {
        /// Nominal thread diameter in millimetres.
        thread_d_mm: f64,
        /// Hex nut width across flats in millimetres.
        hex_af_mm: f64,
        /// Hex nut width across corners in millimetres.
        hex_ac_mm: f64,
        /// Hex nut thickness in millimetres.
        nut_h_mm: f64,
    },
    /// Plain flat washer (`ISO 7089` / `ASME B18.21.1`).
    PlainWasher {
        /// Nominal fastener diameter in millimetres.
        nominal_d_mm: f64,
        /// Washer inner bore diameter in millimetres.
        inner_d_mm: f64,
        /// Washer outer diameter in millimetres.
        outer_d_mm: f64,
        /// Washer thickness in millimetres.
        thickness_mm: f64,
    },
    /// Flat-head countersunk socket screw (`DIN 7991` / `ISO 10642`).
    FlatHeadCountersunkScrew {
        /// Nominal thread diameter in millimetres.
        thread_d_mm: f64,
        /// Overall screw length from flush head top to tip in millimetres.
        length_mm: f64,
        /// Conical head top outer diameter in millimetres.
        head_d_mm: f64,
        /// Conical head axial height in millimetres.
        head_h_mm: f64,
        /// Included countersink cone angle in degrees.
        head_angle_deg: f64,
        /// Socket bore diameter in millimetres.
        socket_d_mm: f64,
        /// Socket axial depth in millimetres.
        socket_depth_mm: f64,
        /// Close clearance hole diameter in millimetres, when in the standard table.
        clear_close_mm: Option<f64>,
    },
    /// Parallel cylindrical dowel pin (`ISO 2338`).
    DowelPin {
        /// Pin outer diameter in millimetres.
        diameter_mm: f64,
        /// Overall pin length in millimetres.
        length_mm: f64,
    },
    /// Radial ball bearing envelope (`ISO 15`).
    BallBearing {
        /// Inner bore diameter in millimetres.
        bore_d_mm: f64,
        /// Outer race diameter in millimetres.
        outer_d_mm: f64,
        /// Axial width in millimetres.
        width_mm: f64,
    },
    /// Elastomeric O-ring (`AS568`).
    ORing {
        /// Unstretched inner diameter in millimetres.
        inner_d_mm: f64,
        /// Cross-section cord diameter in millimetres.
        cross_section_mm: f64,
    },
    /// Retaining ring (`DIN 471` / `DIN 472`).
    Circlip {
        /// Shaft or bore diameter in millimetres.
        shaft_or_bore_d_mm: f64,
        /// Axial ring thickness in millimetres.
        thickness_mm: f64,
        /// Radial section width in millimetres.
        radial_width_mm: f64,
        /// Angular gap opening in degrees.
        gap_angle_deg: f64,
        /// Internal bore circlip flag.
        internal: bool,
    },
    /// Flanged pipe fitting (`ASME B16.5` / `EN 1092-1`).
    FlangedPipeFitting {
        /// Pipe neck outer diameter in millimetres.
        pipe_od_mm: f64,
        /// Through-bore inner diameter in millimetres.
        pipe_id_mm: f64,
        /// Flange outer diameter in millimetres.
        flange_od_mm: f64,
        /// Flange thickness in millimetres.
        flange_thickness_mm: f64,
        /// Hub neck axial length in millimetres.
        neck_length_mm: f64,
    },
    /// Multi-ring radial ball bearing (`ISO 15`).
    MultiRingBearing {
        /// Inner bore diameter in millimetres.
        bore_d_mm: f64,
        /// Outer race diameter in millimetres.
        outer_d_mm: f64,
        /// Overall bearing width in millimetres.
        width_mm: f64,
        /// Radial race wall thickness in millimetres.
        race_thickness_mm: f64,
        /// Axial shield inset in millimetres.
        shield_recess_mm: f64,
    },
}

/// Resolves exact geometric dimensions in millimetres for `kind` using the same ISO/ASME
/// tables and formulas used by [`generate_hardware_solid`].
#[must_use]
pub fn resolve_hardware_dimensions(kind: HardwareKind) -> HardwareDimensions {
    match kind {
        HardwareKind::SocketHeadCapScrew {
            thread_d_mm,
            length_mm,
        } => {
            let (head_d_mm, head_h_mm, socket_af_mm) = shcs_dimensions(thread_d_mm);
            HardwareDimensions::SocketHeadCapScrew {
                thread_d_mm,
                length_mm,
                head_d_mm,
                head_h_mm,
                socket_af_mm,
                socket_depth_mm: 0.5 * head_h_mm,
                clear_close_mm: lookup_metric_entry(thread_d_mm).map(|e| e.clear_close),
            }
        }
        HardwareKind::HexBolt {
            thread_d_mm,
            length_mm,
        } => {
            let (hex_af_mm, head_h_mm) = hex_bolt_dimensions(thread_d_mm);
            HardwareDimensions::HexBolt {
                thread_d_mm,
                length_mm,
                hex_af_mm,
                hex_ac_mm: 2.0 * hex_af_mm / 3.0_f64.sqrt(),
                head_h_mm,
                clear_close_mm: lookup_metric_entry(thread_d_mm).map(|e| e.clear_close),
            }
        }
        HardwareKind::HexNut { thread_d_mm } => {
            let (hex_af_mm, nut_h_mm) = hex_nut_dimensions(thread_d_mm);
            HardwareDimensions::HexNut {
                thread_d_mm,
                hex_af_mm,
                hex_ac_mm: 2.0 * hex_af_mm / 3.0_f64.sqrt(),
                nut_h_mm,
            }
        }
        HardwareKind::PlainWasher { nominal_d_mm } => {
            let (inner_d_mm, outer_d_mm, thickness_mm) = washer_dimensions(nominal_d_mm);
            HardwareDimensions::PlainWasher {
                nominal_d_mm,
                inner_d_mm,
                outer_d_mm,
                thickness_mm,
            }
        }
        HardwareKind::FlatHeadCountersunkScrew {
            thread_d_mm,
            length_mm,
            head_angle_deg,
        } => {
            let (head_d_mm, head_h_mm, socket_d_mm, socket_depth_mm) =
                countersunk_dimensions(thread_d_mm, length_mm, head_angle_deg);
            HardwareDimensions::FlatHeadCountersunkScrew {
                thread_d_mm,
                length_mm,
                head_d_mm,
                head_h_mm,
                head_angle_deg,
                socket_d_mm,
                socket_depth_mm,
                clear_close_mm: lookup_metric_entry(thread_d_mm).map(|e| e.clear_close),
            }
        }
        HardwareKind::DowelPin {
            diameter_mm,
            length_mm,
        } => HardwareDimensions::DowelPin {
            diameter_mm,
            length_mm,
        },
        HardwareKind::BallBearing {
            bore_d_mm,
            outer_d_mm,
            width_mm,
        } => HardwareDimensions::BallBearing {
            bore_d_mm,
            outer_d_mm,
            width_mm,
        },
        HardwareKind::ORing {
            inner_d_mm,
            cross_section_mm,
        } => HardwareDimensions::ORing {
            inner_d_mm,
            cross_section_mm,
        },
        HardwareKind::Circlip {
            shaft_or_bore_d_mm,
            thickness_mm,
            radial_width_mm,
            gap_angle_deg,
            internal,
        } => HardwareDimensions::Circlip {
            shaft_or_bore_d_mm,
            thickness_mm,
            radial_width_mm,
            gap_angle_deg,
            internal,
        },
        HardwareKind::FlangedPipeFitting {
            pipe_od_mm,
            pipe_id_mm,
            flange_od_mm,
            flange_thickness_mm,
            neck_length_mm,
        } => HardwareDimensions::FlangedPipeFitting {
            pipe_od_mm,
            pipe_id_mm,
            flange_od_mm,
            flange_thickness_mm,
            neck_length_mm,
        },
        HardwareKind::MultiRingBearing {
            bore_d_mm,
            outer_d_mm,
            width_mm,
            race_thickness_mm,
            shield_recess_mm,
        } => HardwareDimensions::MultiRingBearing {
            bore_d_mm,
            outer_d_mm,
            width_mm,
            race_thickness_mm,
            shield_recess_mm,
        },
    }
}

fn countersunk_dimensions(
    thread_d_mm: f64,
    length_mm: f64,
    head_angle_deg: f64,
) -> (f64, f64, f64, f64) {
    let r_shank = 0.5 * thread_d_mm;
    let r_head = thread_d_mm;
    let half_angle_rad = (0.5 * head_angle_deg).to_radians();
    let head_h = (r_head - r_shank) / half_angle_rad.tan();
    let r_socket = (0.3 * thread_d_mm).min(0.6 * r_shank);
    let socket_depth = (0.55 * head_h).min(0.5 * length_mm);
    (2.0 * r_head, head_h, 2.0 * r_socket, socket_depth)
}

fn washer_dimensions(nominal_d: f64) -> (f64, f64, f64) {
    if let Some(entry) = lookup_metric_entry(nominal_d) {
        (entry.washer_id, entry.washer_od, entry.washer_h)
    } else {
        (
            1.06 * nominal_d,
            2.0 * nominal_d,
            (0.25 * nominal_d).max(0.5),
        )
    }
}

fn build_shcs_solid(
    thread_d_mm: f64,
    length_mm: f64,
    origin: OriginFeature,
) -> Result<KernelSolid, AssemblyError> {
    check_pos(thread_d_mm, "SHCS thread_d_mm")?;
    check_pos(length_mm, "SHCS length_mm")?;
    let (head_d, head_h, socket_af) = shcs_dimensions(thread_d_mm);
    let r_shank = 0.5 * thread_d_mm;
    let r_head = 0.5 * head_d;
    let r_socket = (0.5 * socket_af).min(0.8 * r_head);
    let socket_depth = 0.5 * head_h;
    let z_socket_floor = head_h - socket_depth;

    let outer = ProfileLoop2d::polygon(&[
        [0.0, -length_mm],
        [r_shank, -length_mm],
        [r_shank, 0.0],
        [r_head, 0.0],
        [r_head, head_h],
        [r_socket, head_h],
        [r_socket, z_socket_floor],
        [0.0, z_socket_floor],
    ])?;
    let profile = Profile2d::new(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        outer,
        Vec::new(),
    )?;
    let (solid, _) = kernel_revolve(
        &profile,
        RevolveConfig::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], TAU, origin),
    )?;
    Ok(solid)
}

fn hex_polygon_vertices(across_flats_mm: f64) -> Vec<[f64; 2]> {
    let circum_r = across_flats_mm / 3.0_f64.sqrt();
    (0..6)
        .map(|i| {
            let ang = (i as f64) * (TAU / 6.0);
            let (s, c) = ang.sin_cos();
            [circum_r * c, circum_r * s]
        })
        .collect()
}

fn build_hex_bolt_solid(
    thread_d_mm: f64,
    length_mm: f64,
    origin: OriginFeature,
) -> Result<KernelSolid, AssemblyError> {
    check_pos(thread_d_mm, "HexBolt thread_d_mm")?;
    check_pos(length_mm, "HexBolt length_mm")?;
    let (hex_af, head_h) = hex_bolt_dimensions(thread_d_mm);

    let head_pts = hex_polygon_vertices(hex_af);
    let head_prof = Profile2d::xy(ProfileLoop2d::polygon(&head_pts)?, Vec::new())?;
    let (head_solid, _) = kernel_extrude(&head_prof, ExtrudeConfig::new(head_h, false, origin))?;

    let embed = 0.5 * head_h;
    let shank_loop = ProfileLoop2d::circle([0.0, 0.0], 0.5 * thread_d_mm)?;
    let shank_prof = Profile2d::new(
        [0.0, 0.0, -length_mm],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        shank_loop,
        Vec::new(),
    )?;
    let shank_origin = OriginFeature::new(origin.feature_id, origin.step.saturating_add(1));
    let (shank_solid, _) = kernel_extrude(
        &shank_prof,
        ExtrudeConfig::new(length_mm + embed, false, shank_origin),
    )?;

    let (united, _) = kernel_boolean(&head_solid, &shank_solid, BooleanOp::Union)?;
    Ok(united)
}

fn build_hex_nut_solid(
    thread_d_mm: f64,
    origin: OriginFeature,
) -> Result<KernelSolid, AssemblyError> {
    check_pos(thread_d_mm, "HexNut thread_d_mm")?;
    let (hex_af, nut_h) = hex_nut_dimensions(thread_d_mm);
    let outer_pts = hex_polygon_vertices(hex_af);
    let outer = ProfileLoop2d::polygon(&outer_pts)?;
    let bore = ProfileLoop2d::circle([0.0, 0.0], 0.5 * thread_d_mm)?;
    let prof = Profile2d::xy(outer, vec![bore])?;
    let (solid, _) = kernel_extrude(&prof, ExtrudeConfig::new(nut_h, false, origin))?;
    Ok(solid)
}

fn build_washer_solid(
    nominal_d_mm: f64,
    origin: OriginFeature,
) -> Result<KernelSolid, AssemblyError> {
    check_pos(nominal_d_mm, "PlainWasher nominal_d_mm")?;
    let (id, od, thickness) = washer_dimensions(nominal_d_mm);
    let outer = ProfileLoop2d::circle([0.0, 0.0], 0.5 * od)?;
    let hole = ProfileLoop2d::circle([0.0, 0.0], 0.5 * id)?;
    let prof = Profile2d::xy(outer, vec![hole])?;
    let (solid, _) = kernel_extrude(&prof, ExtrudeConfig::new(thickness, false, origin))?;
    Ok(solid)
}

fn build_dowel_pin_solid(
    diameter_mm: f64,
    length_mm: f64,
    origin: OriginFeature,
) -> Result<KernelSolid, AssemblyError> {
    check_pos(diameter_mm, "DowelPin diameter_mm")?;
    check_pos(length_mm, "DowelPin length_mm")?;
    let outer = ProfileLoop2d::circle([0.0, 0.0], 0.5 * diameter_mm)?;
    let prof = Profile2d::xy(outer, Vec::new())?;
    let (solid, _) = kernel_extrude(&prof, ExtrudeConfig::new(length_mm, false, origin))?;
    Ok(solid)
}

fn build_ball_bearing_solid(
    bore_d_mm: f64,
    outer_d_mm: f64,
    width_mm: f64,
    origin: OriginFeature,
) -> Result<KernelSolid, AssemblyError> {
    check_pos(bore_d_mm, "BallBearing bore_d_mm")?;
    check_pos(outer_d_mm, "BallBearing outer_d_mm")?;
    check_pos(width_mm, "BallBearing width_mm")?;
    if bore_d_mm >= outer_d_mm {
        return Err(AssemblyError::InvalidParameter(format!(
            "BallBearing bore_d_mm ({bore_d_mm}) must be strictly smaller than outer_d_mm ({outer_d_mm})"
        )));
    }
    let outer = ProfileLoop2d::circle([0.0, 0.0], 0.5 * outer_d_mm)?;
    let hole = ProfileLoop2d::circle([0.0, 0.0], 0.5 * bore_d_mm)?;
    let prof = Profile2d::xy(outer, vec![hole])?;
    let (solid, _) = kernel_extrude(&prof, ExtrudeConfig::new(width_mm, false, origin))?;
    Ok(solid)
}

fn build_oring_solid(inner_d_mm: f64, cross_section_mm: f64) -> Result<KernelSolid, AssemblyError> {
    check_pos(inner_d_mm, "ORing inner_d_mm")?;
    check_pos(cross_section_mm, "ORing cross_section_mm")?;
    let minor_r = 0.5 * cross_section_mm;
    let major_r = 0.5 * inner_d_mm + minor_r;
    let (model, solid_id) = make_torus(major_r, minor_r)?;
    Ok(KernelSolid::new(model, solid_id)?)
}

fn build_countersunk_screw_solid(
    thread_d_mm: f64,
    length_mm: f64,
    head_angle_deg: f64,
    origin: OriginFeature,
) -> Result<KernelSolid, AssemblyError> {
    check_pos(thread_d_mm, "FlatHeadCountersunkScrew thread_d_mm")?;
    check_pos(length_mm, "FlatHeadCountersunkScrew length_mm")?;
    if !head_angle_deg.is_finite() || head_angle_deg <= 30.0 || head_angle_deg >= 150.0 {
        return Err(AssemblyError::InvalidParameter(format!(
            "FlatHeadCountersunkScrew head_angle_deg must be in (30, 150), got {head_angle_deg}"
        )));
    }
    let (head_d, head_h, socket_d, socket_depth) =
        countersunk_dimensions(thread_d_mm, length_mm, head_angle_deg);
    let r_shank = 0.5 * thread_d_mm;
    let r_head = 0.5 * head_d;
    if length_mm <= head_h + 1e-3 {
        return Err(AssemblyError::InvalidParameter(format!(
            "FlatHeadCountersunkScrew length_mm ({length_mm}) must exceed head height ({head_h:.3})"
        )));
    }
    let r_socket = 0.5 * socket_d;

    let outer = ProfileLoop2d::polygon(&[
        [0.0, -length_mm],
        [r_shank, -length_mm],
        [r_shank, -head_h],
        [r_head, 0.0],
        [r_socket, 0.0],
        [r_socket, -socket_depth],
        [0.0, -socket_depth],
    ])?;
    let profile = Profile2d::new(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        outer,
        Vec::new(),
    )?;
    let (solid, _) = kernel_revolve(
        &profile,
        RevolveConfig::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], TAU, origin),
    )?;
    Ok(solid)
}

fn build_circlip_solid(
    shaft_or_bore_d_mm: f64,
    thickness_mm: f64,
    radial_width_mm: f64,
    gap_angle_deg: f64,
    internal: bool,
    origin: OriginFeature,
) -> Result<KernelSolid, AssemblyError> {
    check_pos(shaft_or_bore_d_mm, "Circlip shaft_or_bore_d_mm")?;
    check_pos(thickness_mm, "Circlip thickness_mm")?;
    check_pos(radial_width_mm, "Circlip radial_width_mm")?;
    if !gap_angle_deg.is_finite() || gap_angle_deg <= 1.0 || gap_angle_deg >= 180.0 {
        return Err(AssemblyError::InvalidParameter(format!(
            "Circlip gap_angle_deg must be in (1, 180), got {gap_angle_deg}"
        )));
    }
    let (r_inner, r_outer) = if internal {
        let ro = 0.5 * shaft_or_bore_d_mm;
        let ri = ro - radial_width_mm;
        if ri <= 0.0 {
            return Err(AssemblyError::InvalidParameter(format!(
                "internal Circlip radial_width_mm ({radial_width_mm}) must be smaller than bore radius ({ro})"
            )));
        }
        (ri, ro)
    } else {
        let ri = 0.5 * shaft_or_bore_d_mm;
        (ri, ri + radial_width_mm)
    };
    let sweep = TAU - gap_angle_deg.to_radians();
    let outer = ProfileLoop2d::polygon(&[
        [r_inner, 0.0],
        [r_outer, 0.0],
        [r_outer, thickness_mm],
        [r_inner, thickness_mm],
    ])?;
    let profile = Profile2d::new(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        outer,
        Vec::new(),
    )?;
    let (solid, _) = kernel_revolve(
        &profile,
        RevolveConfig::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], sweep, origin),
    )?;
    Ok(solid)
}

fn build_flanged_pipe_fitting_solid(
    pipe_od_mm: f64,
    pipe_id_mm: f64,
    flange_od_mm: f64,
    flange_thickness_mm: f64,
    neck_length_mm: f64,
    origin: OriginFeature,
) -> Result<KernelSolid, AssemblyError> {
    check_pos(pipe_od_mm, "FlangedPipeFitting pipe_od_mm")?;
    check_pos(pipe_id_mm, "FlangedPipeFitting pipe_id_mm")?;
    check_pos(flange_od_mm, "FlangedPipeFitting flange_od_mm")?;
    check_pos(
        flange_thickness_mm,
        "FlangedPipeFitting flange_thickness_mm",
    )?;
    check_pos(neck_length_mm, "FlangedPipeFitting neck_length_mm")?;
    if pipe_id_mm >= pipe_od_mm || pipe_od_mm >= flange_od_mm {
        return Err(AssemblyError::InvalidParameter(format!(
            "FlangedPipeFitting requires pipe_id_mm ({pipe_id_mm}) < pipe_od_mm ({pipe_od_mm}) < flange_od_mm ({flange_od_mm})"
        )));
    }
    let r_id = 0.5 * pipe_id_mm;
    let r_od = 0.5 * pipe_od_mm;
    let r_fl = 0.5 * flange_od_mm;
    let z_top = flange_thickness_mm + neck_length_mm;

    let outer = ProfileLoop2d::polygon(&[
        [r_id, 0.0],
        [r_fl, 0.0],
        [r_fl, flange_thickness_mm],
        [r_od, flange_thickness_mm],
        [r_od, z_top],
        [r_id, z_top],
    ])?;
    let profile = Profile2d::new(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        outer,
        Vec::new(),
    )?;
    let (solid, _) = kernel_revolve(
        &profile,
        RevolveConfig::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], TAU, origin),
    )?;
    Ok(solid)
}

fn build_multi_ring_bearing_solid(
    bore_d_mm: f64,
    outer_d_mm: f64,
    width_mm: f64,
    race_thickness_mm: f64,
    shield_recess_mm: f64,
    origin: OriginFeature,
) -> Result<KernelSolid, AssemblyError> {
    check_pos(bore_d_mm, "MultiRingBearing bore_d_mm")?;
    check_pos(outer_d_mm, "MultiRingBearing outer_d_mm")?;
    check_pos(width_mm, "MultiRingBearing width_mm")?;
    check_pos(race_thickness_mm, "MultiRingBearing race_thickness_mm")?;
    check_pos(shield_recess_mm, "MultiRingBearing shield_recess_mm")?;
    let r_in = 0.5 * bore_d_mm;
    let r_out = 0.5 * outer_d_mm;
    let r_in_out = r_in + race_thickness_mm;
    let r_out_in = r_out - race_thickness_mm;
    if r_in_out >= r_out_in {
        return Err(AssemblyError::InvalidParameter(format!(
            "MultiRingBearing race_thickness_mm ({race_thickness_mm}) too large for radial span ({:.3})",
            r_out - r_in
        )));
    }
    if 2.0 * shield_recess_mm >= width_mm {
        return Err(AssemblyError::InvalidParameter(format!(
            "MultiRingBearing 2 * shield_recess_mm ({:.3}) must be less than width_mm ({width_mm})",
            2.0 * shield_recess_mm
        )));
    }
    let z1 = shield_recess_mm;
    let z2 = width_mm - shield_recess_mm;
    let outer = ProfileLoop2d::polygon(&[
        [r_in, 0.0],
        [r_in_out, 0.0],
        [r_in_out, z1],
        [r_out_in, z1],
        [r_out_in, 0.0],
        [r_out, 0.0],
        [r_out, width_mm],
        [r_out_in, width_mm],
        [r_out_in, z2],
        [r_in_out, z2],
        [r_in_out, width_mm],
        [r_in, width_mm],
    ])?;
    let profile = Profile2d::new(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        outer,
        Vec::new(),
    )?;
    let (solid, _) = kernel_revolve(
        &profile,
        RevolveConfig::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], TAU, origin),
    )?;
    Ok(solid)
}
