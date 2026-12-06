//! Parametric ISO/DIN/ASME standard hardware library with exact B-Rep solid generation.

use std::f64::consts::TAU;

use cadr::brep::{
    BooleanOp, ExtrudeConfig, MassProperties, OriginFeature, Profile2d, ProfileLoop2d,
    RevolveConfig, make_torus,
};
use calibr_features::{KernelSolid, kernel_boolean, kernel_extrude, kernel_revolve};
use serde::{Deserialize, Serialize};

use crate::error::AssemblyError;

const STEEL_DENSITY_KG_M3: f64 = 7850.0;
const KG_M3_TO_KG_MM3: f64 = 1e-9;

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
