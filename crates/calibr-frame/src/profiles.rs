//! Standard structural steel profile catalog (EN/ISO/AISC sections) with exact 2D
//! [`Profile2d`] cross-section builders and analytical section properties.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use cadr::brep::{Profile2d, ProfileLoop2d};
use serde::{Deserialize, Serialize};

use crate::error::FrameError;

/// Standard structural carbon steel density in kg/m^3.
pub const STEEL_DENSITY_KG_M3: f64 = 7850.0;

/// Structural steel cross-section family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SteelProfileKind {
    /// Parallel-flange I-beam (e.g. EN 10365 IPE series).
    IBeam,
    /// Wide-flange H-beam (e.g. EN 10365 HEA series).
    HBeam,
    /// Taper/parallel-flange U-channel (e.g. EN 10365 UPN series).
    ChannelC,
    /// Equal or unequal leg L-angle (e.g. EN 10056 L series).
    AngleL,
    /// Rectangular hollow section (e.g. EN 10210/10219 RHS series).
    RectTubeRhs,
    /// Circular hollow section (e.g. EN 10210/10219 CHS series).
    RoundTubeChs,
}

/// Parametric cross-section dimensions in millimeters for a structural steel profile.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SteelProfileDims {
    /// Doubly symmetric I-beam or H-beam section (`h`, `b`, `t_w`, `t_f`, `r`).
    Beam {
        /// Overall section height `h` along local `v` (mm).
        height_mm: f64,
        /// Flange width `b` along local `u` (mm).
        width_mm: f64,
        /// Web thickness `t_w` (mm).
        web_thickness_mm: f64,
        /// Flange thickness `t_f` (mm).
        flange_thickness_mm: f64,
        /// Nominal catalog root fillet radius `r` (mm).
        root_radius_mm: f64,
    },
    /// C/U-channel section (`h`, `b`, `t_w`, `t_f`, `r`).
    Channel {
        /// Overall section height `h` along local `v` (mm).
        height_mm: f64,
        /// Flange width `b` along local `u` (mm).
        width_mm: f64,
        /// Web thickness `t_w` (mm).
        web_thickness_mm: f64,
        /// Flange thickness `t_f` (mm).
        flange_thickness_mm: f64,
        /// Nominal catalog root fillet radius `r` (mm).
        root_radius_mm: f64,
    },
    /// L-angle section (`a`, `b`, `t`, `r`).
    Angle {
        /// Vertical leg length `a` along local `v` (mm).
        leg_a_mm: f64,
        /// Horizontal leg length `b` along local `u` (mm).
        leg_b_mm: f64,
        /// Uniform leg thickness `t` (mm).
        thickness_mm: f64,
        /// Nominal catalog root fillet radius `r` (mm).
        root_radius_mm: f64,
    },
    /// Rectangular hollow section (`h`, `b`, `t`).
    RectTube {
        /// Outer height `h` along local `v` (mm).
        height_mm: f64,
        /// Outer width `b` along local `u` (mm).
        width_mm: f64,
        /// Wall thickness `t` (mm).
        wall_thickness_mm: f64,
    },
    /// Circular hollow section (`d`, `t`).
    RoundTube {
        /// Outer diameter `d` (mm).
        outer_diameter_mm: f64,
        /// Wall thickness `t` (mm).
        wall_thickness_mm: f64,
    },
}

/// Exact analytical cross-section properties for a profile centered at its centroid.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SectionProperties {
    /// Cross-sectional area `A` in mm^2.
    pub area_mm2: f64,
    /// Second moment of area `I_xx` about the centroidal `u` axis in mm^4.
    pub ixx_mm4: f64,
    /// Second moment of area `I_yy` about the centroidal `v` axis in mm^4.
    pub iyy_mm4: f64,
    /// Linear mass density in kg/m at [`STEEL_DENSITY_KG_M3`].
    pub mass_per_m_kg: f64,
}

/// Complete catalog entry for a standard structural steel section.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SteelProfileSpec {
    /// Standard designation code (e.g. `"IPE200"`, `"HEA160"`, `"RHS100x50x4"`).
    pub code: String,
    /// Structural profile family.
    pub kind: SteelProfileKind,
    /// Nominal dimensions in millimeters.
    pub dims: SteelProfileDims,
    /// Analytical centroidal section properties matching [`build_profile_2d`].
    pub properties: SectionProperties,
}

impl SteelProfileSpec {
    /// Constructs and validates a [`SteelProfileSpec`], computing exact section properties.
    pub fn new(
        code: impl Into<String>,
        kind: SteelProfileKind,
        dims: SteelProfileDims,
    ) -> Result<Self, FrameError> {
        let code = code.into();
        let properties = compute_section_properties(&code, dims)?;
        Ok(Self {
            code,
            kind,
            dims,
            properties,
        })
    }

    /// Maximum radial extent of the cross-section from the centroid `(0, 0)` in millimeters.
    pub fn max_extent_mm(&self) -> f64 {
        match self.dims {
            SteelProfileDims::Beam {
                height_mm,
                width_mm,
                ..
            }
            | SteelProfileDims::Channel {
                height_mm,
                width_mm,
                ..
            }
            | SteelProfileDims::RectTube {
                height_mm,
                width_mm,
                ..
            } => (0.5 * height_mm).hypot(width_mm),
            SteelProfileDims::Angle {
                leg_a_mm, leg_b_mm, ..
            } => leg_a_mm.hypot(leg_b_mm),
            SteelProfileDims::RoundTube {
                outer_diameter_mm, ..
            } => 0.5 * outer_diameter_mm,
        }
    }
}

fn validate_positive(code: &str, name: &str, v: f64) -> Result<(), FrameError> {
    if !v.is_finite() || v <= 0.0 {
        return Err(FrameError::InvalidProfile {
            code: code.to_string(),
            reason: format!("{name} must be finite and positive, got {v}"),
        });
    }
    Ok(())
}

/// Computes exact centroidal section properties for `dims`.
pub fn compute_section_properties(
    code: &str,
    dims: SteelProfileDims,
) -> Result<SectionProperties, FrameError> {
    let (area_mm2, ixx_mm4, iyy_mm4) = match dims {
        SteelProfileDims::Beam {
            height_mm: h,
            width_mm: b,
            web_thickness_mm: tw,
            flange_thickness_mm: tf,
            ..
        } => {
            validate_positive(code, "height_mm", h)?;
            validate_positive(code, "width_mm", b)?;
            validate_positive(code, "web_thickness_mm", tw)?;
            validate_positive(code, "flange_thickness_mm", tf)?;
            if 2.0 * tf >= h || tw >= b {
                return Err(FrameError::InvalidProfile {
                    code: code.to_string(),
                    reason: "beam thicknesses exceed section envelope".to_string(),
                });
            }
            let hw = h - 2.0 * tf;
            let area = 2.0 * b * tf + hw * tw;
            let ixx = (b * h.powi(3) - (b - tw) * hw.powi(3)) / 12.0;
            let iyy = (2.0 * tf * b.powi(3) + hw * tw.powi(3)) / 12.0;
            (area, ixx, iyy)
        }
        SteelProfileDims::Channel {
            height_mm: h,
            width_mm: b,
            web_thickness_mm: tw,
            flange_thickness_mm: tf,
            ..
        } => {
            validate_positive(code, "height_mm", h)?;
            validate_positive(code, "width_mm", b)?;
            validate_positive(code, "web_thickness_mm", tw)?;
            validate_positive(code, "flange_thickness_mm", tf)?;
            if 2.0 * tf >= h || tw >= b {
                return Err(FrameError::InvalidProfile {
                    code: code.to_string(),
                    reason: "channel thicknesses exceed section envelope".to_string(),
                });
            }
            let hw = h - 2.0 * tf;
            let a_flange = b * tf;
            let a_web = hw * tw;
            let area = 2.0 * a_flange + a_web;
            let cx = (2.0 * a_flange * (0.5 * b) + a_web * (0.5 * tw)) / area;
            let ixx = (b * h.powi(3) - (b - tw) * hw.powi(3)) / 12.0;
            let iyy = 2.0 * (tf * b.powi(3) / 12.0 + a_flange * (0.5 * b - cx).powi(2))
                + (hw * tw.powi(3) / 12.0 + a_web * (0.5 * tw - cx).powi(2));
            (area, ixx, iyy)
        }
        SteelProfileDims::Angle {
            leg_a_mm: a,
            leg_b_mm: b,
            thickness_mm: t,
            ..
        } => {
            validate_positive(code, "leg_a_mm", a)?;
            validate_positive(code, "leg_b_mm", b)?;
            validate_positive(code, "thickness_mm", t)?;
            if t >= a || t >= b {
                return Err(FrameError::InvalidProfile {
                    code: code.to_string(),
                    reason: "angle thickness exceeds leg length".to_string(),
                });
            }
            let a1 = t * a;
            let a2 = (b - t) * t;
            let area = a1 + a2;
            let x1 = 0.5 * t;
            let y1 = 0.5 * a;
            let x2 = t + 0.5 * (b - t);
            let y2 = 0.5 * t;
            let cx = (a1 * x1 + a2 * x2) / area;
            let cy = (a1 * y1 + a2 * y2) / area;
            let ixx = (t * a.powi(3) / 12.0 + a1 * (y1 - cy).powi(2))
                + ((b - t) * t.powi(3) / 12.0 + a2 * (y2 - cy).powi(2));
            let iyy = (a * t.powi(3) / 12.0 + a1 * (x1 - cx).powi(2))
                + (t * (b - t).powi(3) / 12.0 + a2 * (x2 - cx).powi(2));
            (area, ixx, iyy)
        }
        SteelProfileDims::RectTube {
            height_mm: h,
            width_mm: b,
            wall_thickness_mm: t,
        } => {
            validate_positive(code, "height_mm", h)?;
            validate_positive(code, "width_mm", b)?;
            validate_positive(code, "wall_thickness_mm", t)?;
            if 2.0 * t >= h || 2.0 * t >= b {
                return Err(FrameError::InvalidProfile {
                    code: code.to_string(),
                    reason: "RHS wall thickness exceeds section envelope".to_string(),
                });
            }
            let hi = h - 2.0 * t;
            let bi = b - 2.0 * t;
            let area = b * h - bi * hi;
            let ixx = (b * h.powi(3) - bi * hi.powi(3)) / 12.0;
            let iyy = (h * b.powi(3) - hi * bi.powi(3)) / 12.0;
            (area, ixx, iyy)
        }
        SteelProfileDims::RoundTube {
            outer_diameter_mm: d,
            wall_thickness_mm: t,
        } => {
            validate_positive(code, "outer_diameter_mm", d)?;
            validate_positive(code, "wall_thickness_mm", t)?;
            if 2.0 * t >= d {
                return Err(FrameError::InvalidProfile {
                    code: code.to_string(),
                    reason: "CHS wall thickness exceeds outer radius".to_string(),
                });
            }
            let r_out = 0.5 * d;
            let r_in = r_out - t;
            let area = PI * (r_out * r_out - r_in * r_in);
            let i_val = 0.25 * PI * (r_out.powi(4) - r_in.powi(4));
            (area, i_val, i_val)
        }
    };

    let mass_per_m_kg = area_mm2 * 1.0e-6 * STEEL_DENSITY_KG_M3;
    Ok(SectionProperties {
        area_mm2,
        ixx_mm4,
        iyy_mm4,
        mass_per_m_kg,
    })
}

/// Builds an exact 2D [`Profile2d`] cross-section centered at the section centroid on the
/// oriented sketch plane `(plane_origin, u_axis, v_axis)`.
pub fn build_profile_2d(
    spec: &SteelProfileSpec,
    plane_origin: [f64; 3],
    u_axis: [f64; 3],
    v_axis: [f64; 3],
) -> Result<Profile2d, FrameError> {
    let (outer, holes) = match spec.dims {
        SteelProfileDims::Beam {
            height_mm: h,
            width_mm: b,
            web_thickness_mm: tw,
            flange_thickness_mm: tf,
            ..
        } => {
            let hb = 0.5 * b;
            let hh = 0.5 * h;
            let htw = 0.5 * tw;
            let y_flange = hh - tf;
            let pts = vec![
                [-hb, -hh],
                [hb, -hh],
                [hb, -y_flange],
                [htw, -y_flange],
                [htw, y_flange],
                [hb, y_flange],
                [hb, hh],
                [-hb, hh],
                [-hb, y_flange],
                [-htw, y_flange],
                [-htw, -y_flange],
                [-hb, -y_flange],
            ];
            (ProfileLoop2d::polygon(&pts)?, Vec::new())
        }
        SteelProfileDims::Channel {
            height_mm: h,
            width_mm: b,
            web_thickness_mm: tw,
            flange_thickness_mm: tf,
            ..
        } => {
            let hw = h - 2.0 * tf;
            let a_flange = b * tf;
            let a_web = hw * tw;
            let cx = (2.0 * a_flange * (0.5 * b) + a_web * (0.5 * tw)) / (2.0 * a_flange + a_web);
            let hh = 0.5 * h;
            let y_flange = hh - tf;
            let pts = vec![
                [-cx, -hh],
                [b - cx, -hh],
                [b - cx, -y_flange],
                [tw - cx, -y_flange],
                [tw - cx, y_flange],
                [b - cx, y_flange],
                [b - cx, hh],
                [-cx, hh],
            ];
            (ProfileLoop2d::polygon(&pts)?, Vec::new())
        }
        SteelProfileDims::Angle {
            leg_a_mm: a,
            leg_b_mm: b,
            thickness_mm: t,
            ..
        } => {
            let a1 = t * a;
            let a2 = (b - t) * t;
            let cx = (a1 * 0.5 * t + a2 * (t + 0.5 * (b - t))) / (a1 + a2);
            let cy = (a1 * 0.5 * a + a2 * 0.5 * t) / (a1 + a2);
            let pts = vec![
                [-cx, -cy],
                [b - cx, -cy],
                [b - cx, t - cy],
                [t - cx, t - cy],
                [t - cx, a - cy],
                [-cx, a - cy],
            ];
            (ProfileLoop2d::polygon(&pts)?, Vec::new())
        }
        SteelProfileDims::RectTube {
            height_mm: h,
            width_mm: b,
            wall_thickness_mm: t,
        } => {
            let hb = 0.5 * b;
            let hh = 0.5 * h;
            let hbi = 0.5 * (b - 2.0 * t);
            let hhi = 0.5 * (h - 2.0 * t);
            let outer = ProfileLoop2d::polygon(&[[-hb, -hh], [hb, -hh], [hb, hh], [-hb, hh]])?;
            let inner =
                ProfileLoop2d::polygon(&[[-hbi, -hhi], [hbi, -hhi], [hbi, hhi], [-hbi, hhi]])?;
            (outer, vec![inner])
        }
        SteelProfileDims::RoundTube {
            outer_diameter_mm: d,
            wall_thickness_mm: t,
        } => {
            let r_out = 0.5 * d;
            let r_in = r_out - t;
            let outer = ProfileLoop2d::circle([0.0, 0.0], r_out)?;
            let inner = ProfileLoop2d::circle([0.0, 0.0], r_in)?;
            (outer, vec![inner])
        }
    };

    Ok(Profile2d::new(plane_origin, u_axis, v_axis, outer, holes)?)
}

fn insert_entry(
    map: &mut BTreeMap<String, SteelProfileSpec>,
    code: &str,
    kind: SteelProfileKind,
    dims: SteelProfileDims,
) {
    if let Ok(spec) = SteelProfileSpec::new(code, kind, dims) {
        map.insert(code.to_string(), spec);
    }
}

/// Returns the deterministic standard EN/ISO structural steel profile catalog keyed by code.
pub fn standard_profile_catalog() -> BTreeMap<String, SteelProfileSpec> {
    let mut map = BTreeMap::new();

    // EN 10365 IPE parallel-flange I-beams (h, b, tw, tf, r) in mm.
    let ipe_rows: [(&str, f64, f64, f64, f64, f64); 10] = [
        ("IPE100", 100.0, 55.0, 4.1, 5.7, 7.0),
        ("IPE120", 120.0, 64.0, 4.4, 6.3, 7.0),
        ("IPE140", 140.0, 73.0, 4.7, 6.9, 7.0),
        ("IPE160", 160.0, 82.0, 5.0, 7.4, 9.0),
        ("IPE180", 180.0, 91.0, 5.3, 8.0, 9.0),
        ("IPE200", 200.0, 100.0, 5.6, 8.5, 12.0),
        ("IPE220", 220.0, 110.0, 5.9, 9.2, 12.0),
        ("IPE240", 240.0, 120.0, 6.2, 9.8, 15.0),
        ("IPE270", 270.0, 135.0, 6.6, 10.2, 15.0),
        ("IPE300", 300.0, 150.0, 7.1, 10.7, 15.0),
    ];
    for (code, height_mm, width_mm, web_thickness_mm, flange_thickness_mm, root_radius_mm) in
        ipe_rows
    {
        insert_entry(
            &mut map,
            code,
            SteelProfileKind::IBeam,
            SteelProfileDims::Beam {
                height_mm,
                width_mm,
                web_thickness_mm,
                flange_thickness_mm,
                root_radius_mm,
            },
        );
    }

    // EN 10365 HEA wide-flange H-beams (h, b, tw, tf, r) in mm.
    let hea_rows: [(&str, f64, f64, f64, f64, f64); 6] = [
        ("HEA100", 96.0, 100.0, 5.0, 8.0, 12.0),
        ("HEA120", 114.0, 120.0, 5.0, 8.0, 12.0),
        ("HEA140", 133.0, 140.0, 5.5, 8.5, 12.0),
        ("HEA160", 152.0, 160.0, 6.0, 9.0, 15.0),
        ("HEA180", 171.0, 180.0, 6.0, 9.5, 15.0),
        ("HEA200", 190.0, 200.0, 6.5, 10.0, 18.0),
    ];
    for (code, height_mm, width_mm, web_thickness_mm, flange_thickness_mm, root_radius_mm) in
        hea_rows
    {
        insert_entry(
            &mut map,
            code,
            SteelProfileKind::HBeam,
            SteelProfileDims::Beam {
                height_mm,
                width_mm,
                web_thickness_mm,
                flange_thickness_mm,
                root_radius_mm,
            },
        );
    }

    // EN 10365 UPN U-channels (h, b, tw, tf, r) in mm.
    let upn_rows: [(&str, f64, f64, f64, f64, f64); 6] = [
        ("UPN100", 100.0, 50.0, 6.0, 8.5, 8.5),
        ("UPN120", 120.0, 55.0, 7.0, 9.0, 9.0),
        ("UPN140", 140.0, 60.0, 7.0, 10.0, 10.0),
        ("UPN160", 160.0, 65.0, 7.5, 10.5, 10.5),
        ("UPN180", 180.0, 70.0, 8.0, 11.0, 11.0),
        ("UPN200", 200.0, 75.0, 8.5, 11.5, 11.5),
    ];
    for (code, height_mm, width_mm, web_thickness_mm, flange_thickness_mm, root_radius_mm) in
        upn_rows
    {
        insert_entry(
            &mut map,
            code,
            SteelProfileKind::ChannelC,
            SteelProfileDims::Channel {
                height_mm,
                width_mm,
                web_thickness_mm,
                flange_thickness_mm,
                root_radius_mm,
            },
        );
    }

    // EN 10056 equal-leg L-angles (a, b, t, r) in mm.
    let angle_rows: [(&str, f64, f64, f64, f64); 6] = [
        ("L50x50x5", 50.0, 50.0, 5.0, 7.0),
        ("L60x60x6", 60.0, 60.0, 6.0, 8.0),
        ("L70x70x7", 70.0, 70.0, 7.0, 9.0),
        ("L80x80x8", 80.0, 80.0, 8.0, 10.0),
        ("L90x90x9", 90.0, 90.0, 9.0, 11.0),
        ("L100x100x10", 100.0, 100.0, 10.0, 12.0),
    ];
    for (code, leg_a_mm, leg_b_mm, thickness_mm, root_radius_mm) in angle_rows {
        insert_entry(
            &mut map,
            code,
            SteelProfileKind::AngleL,
            SteelProfileDims::Angle {
                leg_a_mm,
                leg_b_mm,
                thickness_mm,
                root_radius_mm,
            },
        );
    }

    // EN 10210/10219 rectangular hollow sections (h, b, t) in mm.
    let rhs_rows: [(&str, f64, f64, f64); 6] = [
        ("RHS60x40x3", 60.0, 40.0, 3.0),
        ("RHS80x40x3", 80.0, 40.0, 3.0),
        ("RHS80x50x4", 80.0, 50.0, 4.0),
        ("RHS100x50x4", 100.0, 50.0, 4.0),
        ("RHS100x60x4", 100.0, 60.0, 4.0),
        ("RHS120x80x5", 120.0, 80.0, 5.0),
    ];
    for (code, height_mm, width_mm, wall_thickness_mm) in rhs_rows {
        insert_entry(
            &mut map,
            code,
            SteelProfileKind::RectTubeRhs,
            SteelProfileDims::RectTube {
                height_mm,
                width_mm,
                wall_thickness_mm,
            },
        );
    }

    // EN 10210/10219 circular hollow sections (d, t) in mm.
    let chs_rows: [(&str, f64, f64); 6] = [
        ("CHS48.3x3.2", 48.3, 3.2),
        ("CHS60.3x3.2", 60.3, 3.2),
        ("CHS76.1x3.2", 76.1, 3.2),
        ("CHS88.9x3.2", 88.9, 3.2),
        ("CHS101.6x3.6", 101.6, 3.6),
        ("CHS114.3x4.0", 114.3, 4.0),
    ];
    for (code, outer_diameter_mm, wall_thickness_mm) in chs_rows {
        insert_entry(
            &mut map,
            code,
            SteelProfileKind::RoundTubeChs,
            SteelProfileDims::RoundTube {
                outer_diameter_mm,
                wall_thickness_mm,
            },
        );
    }

    map
}

/// Looks up a standard structural steel profile by designation code (case-insensitive).
pub fn lookup_profile(code: &str) -> Result<SteelProfileSpec, FrameError> {
    let catalog = standard_profile_catalog();
    if let Some(spec) = catalog.get(code) {
        return Ok(spec.clone());
    }
    let normalized = code.trim().to_ascii_uppercase();
    for (key, spec) in catalog {
        if key.to_ascii_uppercase() == normalized {
            return Ok(spec);
        }
    }
    Err(FrameError::UnknownProfileCode(code.to_string()))
}
