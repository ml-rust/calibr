//! ISO Metric and ANSI Unified fastener hole standard lookup tables.
//!
//! Covers clearance (`Close`, `Normal`, `Loose`), tapped (`M3..M16` and `#4-40..1/2-13`
//! tap-drill tables), socket-head counterbore, and flat-head countersink geometries.

use serde::{Deserialize, Serialize};

use crate::spec::HoleKindSpec;

/// Fastener standard system for Hole Wizard lookups.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum HoleStandardSystem {
    /// ISO metric coarse series (`M3`..`M16`, ISO 273 / ISO 261 / ISO 4762 / ISO 10642).
    #[default]
    IsoMetric,
    /// ANSI Unified coarse series (`#4-40`..`1/2-13`, ASME B18.2.8 / B1.1 / B18.3).
    AnsiUnified,
}

impl HoleStandardSystem {
    /// Human-readable UI label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::IsoMetric => "ISO Metric",
            Self::AnsiUnified => "ANSI Unified",
        }
    }

    /// Parses a standard system string (`"iso"`, `"iso_metric"`, `"ansi"`, `"ansi_unified"`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "iso" | "iso_metric" | "iso metric" | "metric" => Some(Self::IsoMetric),
            "ansi" | "ansi_unified" | "ansi unified" | "unified" | "unc" => Some(Self::AnsiUnified),
            _ => None,
        }
    }
}

/// Clearance fit class for through-bolt clearance holes.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum HoleFitClass {
    /// Close / fine clearance fit.
    Close,
    /// Normal / medium clearance fit (default).
    #[default]
    Normal,
    /// Loose / coarse clearance fit.
    Loose,
}

impl HoleFitClass {
    /// Human-readable UI label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Close => "Close",
            Self::Normal => "Normal",
            Self::Loose => "Loose",
        }
    }

    /// Parses a fit class string (`"close"`, `"normal"`, `"loose"`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "close" | "fine" => Some(Self::Close),
            "normal" | "medium" | "standard" => Some(Self::Normal),
            "loose" | "coarse" => Some(Self::Loose),
            _ => None,
        }
    }
}

/// Hole Wizard feature family within a standard table.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum HoleStandardKind {
    /// Straight bolt clearance bore sized by [`HoleFitClass`].
    #[default]
    Clearance,
    /// Tapped thread hole drilled to the standard tap-drill minor diameter.
    Tapped,
    /// Socket-head cap screw cylindrical counterbore.
    Counterbore,
    /// Flat-head screw conical countersink.
    Countersink,
}

impl HoleStandardKind {
    /// Human-readable UI label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Clearance => "Clearance",
            Self::Tapped => "Tapped",
            Self::Counterbore => "Counterbore",
            Self::Countersink => "Countersink",
        }
    }

    /// Parses a standard hole kind string.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "clearance" | "thru" | "through" => Some(Self::Clearance),
            "tapped" | "tap" | "thread" | "threaded" => Some(Self::Tapped),
            "counterbore" | "cbore" => Some(Self::Counterbore),
            "countersink" | "csink" => Some(Self::Countersink),
            _ => None,
        }
    }
}

/// Complete standard hole record in millimeters and degrees for one fastener size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoleStandardRow {
    /// Standard system.
    pub system: HoleStandardSystem,
    /// Canonical designation (e.g., `"M6"`, `"1/4-20"`).
    pub size: &'static str,
    /// Nominal major diameter in millimeters.
    pub nominal_mm: f64,
    /// Coarse thread pitch in millimeters.
    pub pitch_mm: f64,
    /// Tap-drill minor diameter in millimeters.
    pub tap_drill_mm: f64,
    /// Close-fit clearance diameter in millimeters.
    pub close_mm: f64,
    /// Normal-fit clearance diameter in millimeters.
    pub normal_mm: f64,
    /// Loose-fit clearance diameter in millimeters.
    pub loose_mm: f64,
    /// Counterbore seat diameter in millimeters.
    pub cbore_diameter_mm: f64,
    /// Counterbore seat depth in millimeters.
    pub cbore_depth_mm: f64,
    /// Countersink entry diameter in millimeters.
    pub csink_diameter_mm: f64,
    /// Included countersink cone angle in degrees.
    pub csink_angle_deg: f64,
}

/// Reference stored on [`crate::spec::HoleOp`] recording the chosen standard callout.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HoleStandardRef {
    /// Fastener standard system.
    pub system: HoleStandardSystem,
    /// Fastener size designation (e.g., `"M6"`, `"1/4-20"`).
    pub size: String,
    /// Clearance fit class (used for clearance/seat bore diameters).
    pub fit: HoleFitClass,
    /// Hole Wizard family (`Clearance`, `Tapped`, `Counterbore`, `Countersink`).
    pub kind: HoleStandardKind,
}

/// ISO Metric coarse series fastener hole standard rows (`M3`..`M16`).
pub const ISO_METRIC_ROWS: &[HoleStandardRow] = &[
    HoleStandardRow {
        system: HoleStandardSystem::IsoMetric,
        size: "M3",
        nominal_mm: 3.0,
        pitch_mm: 0.5,
        tap_drill_mm: 2.5,
        close_mm: 3.2,
        normal_mm: 3.4,
        loose_mm: 3.6,
        cbore_diameter_mm: 6.5,
        cbore_depth_mm: 3.4,
        csink_diameter_mm: 6.7,
        csink_angle_deg: 90.0,
    },
    HoleStandardRow {
        system: HoleStandardSystem::IsoMetric,
        size: "M4",
        nominal_mm: 4.0,
        pitch_mm: 0.7,
        tap_drill_mm: 3.3,
        close_mm: 4.3,
        normal_mm: 4.5,
        loose_mm: 4.8,
        cbore_diameter_mm: 8.0,
        cbore_depth_mm: 4.4,
        csink_diameter_mm: 8.9,
        csink_angle_deg: 90.0,
    },
    HoleStandardRow {
        system: HoleStandardSystem::IsoMetric,
        size: "M5",
        nominal_mm: 5.0,
        pitch_mm: 0.8,
        tap_drill_mm: 4.2,
        close_mm: 5.3,
        normal_mm: 5.5,
        loose_mm: 5.8,
        cbore_diameter_mm: 9.5,
        cbore_depth_mm: 5.4,
        csink_diameter_mm: 11.2,
        csink_angle_deg: 90.0,
    },
    HoleStandardRow {
        system: HoleStandardSystem::IsoMetric,
        size: "M6",
        nominal_mm: 6.0,
        pitch_mm: 1.0,
        tap_drill_mm: 5.0,
        close_mm: 6.4,
        normal_mm: 6.6,
        loose_mm: 7.0,
        cbore_diameter_mm: 11.0,
        cbore_depth_mm: 6.4,
        csink_diameter_mm: 13.4,
        csink_angle_deg: 90.0,
    },
    HoleStandardRow {
        system: HoleStandardSystem::IsoMetric,
        size: "M8",
        nominal_mm: 8.0,
        pitch_mm: 1.25,
        tap_drill_mm: 6.8,
        close_mm: 8.4,
        normal_mm: 9.0,
        loose_mm: 10.0,
        cbore_diameter_mm: 14.5,
        cbore_depth_mm: 8.6,
        csink_diameter_mm: 17.9,
        csink_angle_deg: 90.0,
    },
    HoleStandardRow {
        system: HoleStandardSystem::IsoMetric,
        size: "M10",
        nominal_mm: 10.0,
        pitch_mm: 1.5,
        tap_drill_mm: 8.5,
        close_mm: 10.5,
        normal_mm: 11.0,
        loose_mm: 12.0,
        cbore_diameter_mm: 17.5,
        cbore_depth_mm: 10.6,
        csink_diameter_mm: 22.4,
        csink_angle_deg: 90.0,
    },
    HoleStandardRow {
        system: HoleStandardSystem::IsoMetric,
        size: "M12",
        nominal_mm: 12.0,
        pitch_mm: 1.75,
        tap_drill_mm: 10.2,
        close_mm: 13.0,
        normal_mm: 13.5,
        loose_mm: 14.5,
        cbore_diameter_mm: 20.0,
        cbore_depth_mm: 12.6,
        csink_diameter_mm: 26.8,
        csink_angle_deg: 90.0,
    },
    HoleStandardRow {
        system: HoleStandardSystem::IsoMetric,
        size: "M16",
        nominal_mm: 16.0,
        pitch_mm: 2.0,
        tap_drill_mm: 14.0,
        close_mm: 17.0,
        normal_mm: 17.5,
        loose_mm: 18.5,
        cbore_diameter_mm: 26.0,
        cbore_depth_mm: 16.6,
        csink_diameter_mm: 33.6,
        csink_angle_deg: 90.0,
    },
];

/// ANSI Unified coarse series fastener hole standard rows (`#4-40`..`1/2-13`), in millimeters.
pub const ANSI_UNIFIED_ROWS: &[HoleStandardRow] = &[
    HoleStandardRow {
        system: HoleStandardSystem::AnsiUnified,
        size: "#4-40",
        nominal_mm: 2.845,
        pitch_mm: 0.635,
        tap_drill_mm: 2.26,
        close_mm: 3.10,
        normal_mm: 3.26,
        loose_mm: 3.66,
        cbore_diameter_mm: 5.54,
        cbore_depth_mm: 2.84,
        csink_diameter_mm: 6.48,
        csink_angle_deg: 82.0,
    },
    HoleStandardRow {
        system: HoleStandardSystem::AnsiUnified,
        size: "#6-32",
        nominal_mm: 3.505,
        pitch_mm: 0.794,
        tap_drill_mm: 2.71,
        close_mm: 3.66,
        normal_mm: 3.80,
        loose_mm: 4.10,
        cbore_diameter_mm: 6.76,
        cbore_depth_mm: 3.51,
        csink_diameter_mm: 7.80,
        csink_angle_deg: 82.0,
    },
    HoleStandardRow {
        system: HoleStandardSystem::AnsiUnified,
        size: "#8-32",
        nominal_mm: 4.166,
        pitch_mm: 0.794,
        tap_drill_mm: 3.45,
        close_mm: 4.31,
        normal_mm: 4.50,
        loose_mm: 4.85,
        cbore_diameter_mm: 7.94,
        cbore_depth_mm: 4.17,
        csink_diameter_mm: 9.12,
        csink_angle_deg: 82.0,
    },
    HoleStandardRow {
        system: HoleStandardSystem::AnsiUnified,
        size: "#10-24",
        nominal_mm: 4.826,
        pitch_mm: 1.058,
        tap_drill_mm: 3.80,
        close_mm: 4.98,
        normal_mm: 5.11,
        loose_mm: 5.56,
        cbore_diameter_mm: 9.12,
        cbore_depth_mm: 4.83,
        csink_diameter_mm: 10.44,
        csink_angle_deg: 82.0,
    },
    HoleStandardRow {
        system: HoleStandardSystem::AnsiUnified,
        size: "1/4-20",
        nominal_mm: 6.350,
        pitch_mm: 1.270,
        tap_drill_mm: 5.11,
        close_mm: 6.53,
        normal_mm: 6.76,
        loose_mm: 7.14,
        cbore_diameter_mm: 11.11,
        cbore_depth_mm: 6.35,
        csink_diameter_mm: 13.50,
        csink_angle_deg: 82.0,
    },
    HoleStandardRow {
        system: HoleStandardSystem::AnsiUnified,
        size: "5/16-18",
        nominal_mm: 7.938,
        pitch_mm: 1.411,
        tap_drill_mm: 6.53,
        close_mm: 8.20,
        normal_mm: 8.43,
        loose_mm: 8.84,
        cbore_diameter_mm: 13.49,
        cbore_depth_mm: 7.94,
        csink_diameter_mm: 16.66,
        csink_angle_deg: 82.0,
    },
    HoleStandardRow {
        system: HoleStandardSystem::AnsiUnified,
        size: "3/8-16",
        nominal_mm: 9.525,
        pitch_mm: 1.588,
        tap_drill_mm: 7.94,
        close_mm: 9.80,
        normal_mm: 10.08,
        loose_mm: 10.72,
        cbore_diameter_mm: 15.88,
        cbore_depth_mm: 9.53,
        csink_diameter_mm: 19.84,
        csink_angle_deg: 82.0,
    },
    HoleStandardRow {
        system: HoleStandardSystem::AnsiUnified,
        size: "1/2-13",
        nominal_mm: 12.700,
        pitch_mm: 1.954,
        tap_drill_mm: 10.72,
        close_mm: 13.10,
        normal_mm: 13.49,
        loose_mm: 14.29,
        cbore_diameter_mm: 20.64,
        cbore_depth_mm: 12.70,
        csink_diameter_mm: 24.00,
        csink_angle_deg: 82.0,
    },
];

/// Returns all standard fastener size designations for `system`.
#[must_use]
pub fn standard_sizes(system: HoleStandardSystem) -> Vec<&'static str> {
    rows_for_system(system).iter().map(|r| r.size).collect()
}

/// Returns the static lookup slice for `system`.
#[must_use]
pub fn rows_for_system(system: HoleStandardSystem) -> &'static [HoleStandardRow] {
    match system {
        HoleStandardSystem::IsoMetric => ISO_METRIC_ROWS,
        HoleStandardSystem::AnsiUnified => ANSI_UNIFIED_ROWS,
    }
}

/// Looks up a standard row by `(system, size)` case-insensitively.
#[must_use]
pub fn lookup_row(system: HoleStandardSystem, size: &str) -> Option<&'static HoleStandardRow> {
    let target = size.trim();
    rows_for_system(system)
        .iter()
        .find(|row| row.size.eq_ignore_ascii_case(target))
}

/// Looks up a standard row by `size` across ISO Metric first, then ANSI Unified.
#[must_use]
pub fn lookup_row_any(size: &str) -> Option<&'static HoleStandardRow> {
    lookup_row(HoleStandardSystem::IsoMetric, size)
        .or_else(|| lookup_row(HoleStandardSystem::AnsiUnified, size))
}

impl HoleStandardRow {
    /// Returns the clearance bore diameter in millimeters for `fit`.
    #[must_use]
    pub const fn clearance_diameter_mm(&self, fit: HoleFitClass) -> f64 {
        match fit {
            HoleFitClass::Close => self.close_mm,
            HoleFitClass::Normal => self.normal_mm,
            HoleFitClass::Loose => self.loose_mm,
        }
    }

    /// Converts this standard row into a [`HoleKindSpec`] for `kind`, `fit`, and `depth_mm`.
    #[must_use]
    pub fn to_hole_kind_spec(
        &self,
        kind: HoleStandardKind,
        fit: HoleFitClass,
        depth_mm: Option<f64>,
    ) -> HoleKindSpec {
        let bore_d = self.clearance_diameter_mm(fit);
        match kind {
            HoleStandardKind::Clearance => HoleKindSpec::Simple {
                diameter_mm: bore_d,
                depth_mm,
                tip_angle_rad: None,
            },
            HoleStandardKind::Tapped => HoleKindSpec::Tapped {
                pitch_mm: self.pitch_mm,
                minor_diameter_mm: self.tap_drill_mm,
                depth_mm,
            },
            HoleStandardKind::Counterbore => HoleKindSpec::Counterbore {
                diameter_mm: bore_d,
                depth_mm,
                cbore_diameter_mm: self.cbore_diameter_mm,
                cbore_depth_mm: self.cbore_depth_mm,
            },
            HoleStandardKind::Countersink => HoleKindSpec::Countersink {
                diameter_mm: bore_d,
                depth_mm,
                csink_diameter_mm: self.csink_diameter_mm,
                csink_angle_rad: self.csink_angle_deg.to_radians(),
            },
        }
    }
}

/// Resolves `(system, kind, size, fit, depth_mm)` directly into a [`HoleKindSpec`].
#[must_use]
pub fn resolve_hole_standard_spec(
    system: HoleStandardSystem,
    kind: HoleStandardKind,
    size: &str,
    fit: HoleFitClass,
    depth_mm: Option<f64>,
) -> Option<HoleKindSpec> {
    lookup_row(system, size).map(|row| row.to_hole_kind_spec(kind, fit, depth_mm))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso_metric_and_ansi_tables_resolve_clearance_tapped_cbore_and_csink() {
        let m6 = lookup_row(HoleStandardSystem::IsoMetric, "m6");
        assert!(m6.is_some());
        if let Some(row) = m6 {
            assert!((row.clearance_diameter_mm(HoleFitClass::Close) - 6.4).abs() < 1e-9);
            assert!((row.clearance_diameter_mm(HoleFitClass::Normal) - 6.6).abs() < 1e-9);
            assert!((row.clearance_diameter_mm(HoleFitClass::Loose) - 7.0).abs() < 1e-9);
            assert_eq!(
                row.to_hole_kind_spec(HoleStandardKind::Tapped, HoleFitClass::Normal, Some(12.0)),
                HoleKindSpec::Tapped {
                    pitch_mm: 1.0,
                    minor_diameter_mm: 5.0,
                    depth_mm: Some(12.0),
                }
            );
            assert_eq!(
                row.to_hole_kind_spec(HoleStandardKind::Counterbore, HoleFitClass::Normal, None),
                HoleKindSpec::Counterbore {
                    diameter_mm: 6.6,
                    depth_mm: None,
                    cbore_diameter_mm: 11.0,
                    cbore_depth_mm: 6.4,
                }
            );
        }

        let qtr = resolve_hole_standard_spec(
            HoleStandardSystem::AnsiUnified,
            HoleStandardKind::Countersink,
            "1/4-20",
            HoleFitClass::Normal,
            None,
        );
        assert!(matches!(
            qtr,
            Some(HoleKindSpec::Countersink {
                diameter_mm,
                depth_mm: None,
                csink_diameter_mm,
                csink_angle_rad,
            }) if (diameter_mm - 6.76).abs() < 1e-9
                && (csink_diameter_mm - 13.50).abs() < 1e-9
                && (csink_angle_rad - 82.0_f64.to_radians()).abs() < 1e-9
        ));
    }
}
