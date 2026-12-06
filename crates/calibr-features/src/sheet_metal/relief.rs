//! Sheet-metal corner and bend-transition relief validation.

use serde::{Deserialize, Serialize};

/// Corner or flange-endpoint relief cutout geometry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ReliefKind {
    /// Square-ended rectangular relief slot.
    Rectangular {
        /// Cutout slot width in millimeters (must be `>= thickness_mm`).
        width_mm: f64,
        /// Cutout depth past the outside mold line corner in millimeters (must be `>= inner_radius_mm + thickness_mm`).
        depth_mm: f64,
    },
    /// Round-ended obround relief slot using a semicircular end arc.
    Obround {
        /// Cutout slot width in millimeters (must be `>= thickness_mm`).
        width_mm: f64,
        /// Cutout depth past the outside mold line corner in millimeters (must be `>= inner_radius_mm + thickness_mm`).
        depth_mm: f64,
    },
    /// Zero-width tear relief slit along the bend transition.
    Tear,
    /// Circular corner relief hole tangent to the bend transition.
    RoundCorner {
        /// Corner relief hole radius in millimeters (`2 * radius_mm >= thickness_mm`).
        radius_mm: f64,
    },
    /// Mitered corner gap separating adjacent bent flanges.
    Mitered {
        /// Edge-to-edge clearance gap between adjacent flanges in millimeters (`> 0`).
        gap_mm: f64,
    },
}

/// Validation report for a [`ReliefKind`] against sheet thickness and inside bend radius.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReliefValidation {
    /// `true` when the relief satisfies minimum geometric bend-clearance rules.
    pub valid: bool,
    /// Minimum recommended slot width in millimeters (`thickness_mm`).
    pub min_width_mm: f64,
    /// Minimum recommended cutout depth in millimeters (`inner_radius_mm + thickness_mm`).
    pub min_depth_mm: f64,
    /// Human-readable validation warnings or shop notes.
    pub warnings: Vec<String>,
}

/// Validates `relief` against `thickness_mm` (`t`) and `inner_radius_mm` (`R`).
///
/// Checks `width >= t`, `depth >= R + t`, positive `Mitered` gaps, and positive circular radii.
pub fn validate_corner_relief(
    relief: &ReliefKind,
    thickness_mm: f64,
    inner_radius_mm: f64,
) -> ReliefValidation {
    let mut warnings = Vec::new();
    if !thickness_mm.is_finite() || thickness_mm <= 0.0 {
        warnings.push(format!(
            "sheet thickness_mm must be finite and positive, got {thickness_mm}"
        ));
        return ReliefValidation {
            valid: false,
            min_width_mm: 0.0,
            min_depth_mm: 0.0,
            warnings,
        };
    }
    if !inner_radius_mm.is_finite() || inner_radius_mm < 0.0 {
        warnings.push(format!(
            "inner_radius_mm must be finite and non-negative, got {inner_radius_mm}"
        ));
        return ReliefValidation {
            valid: false,
            min_width_mm: thickness_mm,
            min_depth_mm: thickness_mm,
            warnings,
        };
    }

    let min_width_mm = thickness_mm;
    let min_depth_mm = inner_radius_mm + thickness_mm;
    let mut valid = true;

    match *relief {
        ReliefKind::Rectangular { width_mm, depth_mm } => {
            if !width_mm.is_finite() || width_mm < min_width_mm {
                valid = false;
                warnings.push(format!(
                    "rectangular relief width_mm ({width_mm:.3}) is below minimum thickness_mm ({min_width_mm:.3})"
                ));
            }
            if !depth_mm.is_finite() || depth_mm < min_depth_mm {
                valid = false;
                warnings.push(format!(
                    "rectangular relief depth_mm ({depth_mm:.3}) is below minimum R + t ({min_depth_mm:.3})"
                ));
            }
        }
        ReliefKind::Obround { width_mm, depth_mm } => {
            if !width_mm.is_finite() || width_mm < min_width_mm {
                valid = false;
                warnings.push(format!(
                    "obround relief width_mm ({width_mm:.3}) is below minimum thickness_mm ({min_width_mm:.3})"
                ));
            }
            if !depth_mm.is_finite() || depth_mm < min_depth_mm {
                valid = false;
                warnings.push(format!(
                    "obround relief depth_mm ({depth_mm:.3}) is below minimum R + t ({min_depth_mm:.3})"
                ));
            }
            if width_mm.is_finite() && depth_mm.is_finite() && depth_mm < 0.5 * width_mm {
                valid = false;
                warnings.push(format!(
                    "obround relief depth_mm ({depth_mm:.3}) must accommodate end radius ({:.3})",
                    0.5 * width_mm
                ));
            }
        }
        ReliefKind::Tear => {
            if thickness_mm > 2.0 {
                warnings.push(format!(
                    "tear relief on {thickness_mm:.2} mm sheet may fracture near bend tangent"
                ));
            }
        }
        ReliefKind::RoundCorner { radius_mm } => {
            if !radius_mm.is_finite() || radius_mm <= 0.0 {
                valid = false;
                warnings.push(format!(
                    "round corner relief radius_mm must be finite and positive, got {radius_mm}"
                ));
            } else if 2.0 * radius_mm < min_width_mm {
                valid = false;
                warnings.push(format!(
                    "round corner relief diameter ({:.3}) is below minimum thickness_mm ({min_width_mm:.3})",
                    2.0 * radius_mm
                ));
            }
        }
        ReliefKind::Mitered { gap_mm } => {
            if !gap_mm.is_finite() || gap_mm <= 0.0 {
                valid = false;
                warnings.push(format!(
                    "mitered corner gap_mm must be finite and positive, got {gap_mm}"
                ));
            }
        }
    }

    ReliefValidation {
        valid,
        min_width_mm,
        min_depth_mm,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corner_relief_validation_enforces_thickness_and_setback_bounds() {
        let ok_rect = validate_corner_relief(
            &ReliefKind::Rectangular {
                width_mm: 2.0,
                depth_mm: 4.0,
            },
            2.0,
            2.0,
        );
        assert!(ok_rect.valid);
        assert!(ok_rect.warnings.is_empty());

        let narrow_obround = validate_corner_relief(
            &ReliefKind::Obround {
                width_mm: 1.0,
                depth_mm: 5.0,
            },
            2.0,
            2.0,
        );
        assert!(!narrow_obround.valid);
        assert_eq!(narrow_obround.warnings.len(), 1);

        let shallow_obround = validate_corner_relief(
            &ReliefKind::Obround {
                width_mm: 2.5,
                depth_mm: 3.0,
            },
            2.0,
            2.0,
        );
        assert!(!shallow_obround.valid);

        let bad_round =
            validate_corner_relief(&ReliefKind::RoundCorner { radius_mm: 0.5 }, 2.0, 2.0);
        assert!(!bad_round.valid);
        let ok_round =
            validate_corner_relief(&ReliefKind::RoundCorner { radius_mm: 1.5 }, 2.0, 2.0);
        assert!(ok_round.valid);

        let bad_miter = validate_corner_relief(&ReliefKind::Mitered { gap_mm: 0.0 }, 2.0, 2.0);
        assert!(!bad_miter.valid);
        let ok_miter = validate_corner_relief(&ReliefKind::Mitered { gap_mm: 0.5 }, 2.0, 2.0);
        assert!(ok_miter.valid);
    }
}
