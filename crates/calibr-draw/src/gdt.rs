//! Semantic ISO 1101 / ASME Y14.5-2018 Geometric Dimensioning and Tolerancing (GD&T) / MBD model.

use std::collections::BTreeSet;
use std::fmt;

use calibr_model::EntityAnchor;
use serde::{Deserialize, Serialize};

use crate::error::DrawError;

/// Fourteen geometric characteristics standardized by ISO 1101 and ASME Y14.5-2018.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum GdtCharacteristic {
    /// Form control of a line element or derived median line (`⏤`).
    Straightness,
    /// Form control of a planar surface (`⏥`).
    Flatness,
    /// Form control of a circular cross-section (`○`).
    Circularity,
    /// Form control of a cylindrical surface (`⌭`).
    Cylindricity,
    /// Two-dimensional boundary profile control (`⌒`).
    ProfileOfLine,
    /// Three-dimensional boundary surface profile control (`⌓`).
    ProfileOfSurface,
    /// Orientation control parallel to datum reference(s) (`∥`).
    Parallelism,
    /// Orientation control orthogonal to datum reference(s) (`⊥`).
    Perpendicularity,
    /// Orientation control at a basic angle to datum reference(s) (`∠`).
    Angularity,
    /// Location control of true position (`⌖`).
    Position,
    /// Location control of coaxial/concentric median points (`◎`).
    Concentricity,
    /// Location control of median plane symmetry (`⌯`).
    Symmetry,
    /// Composite circular surface runout control (`↗`).
    CircularRunout,
    /// Composite total cylindrical/planar runout control (`⌰`).
    TotalRunout,
}

impl GdtCharacteristic {
    /// Returns the Unicode geometric characteristic symbol.
    #[inline]
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Straightness => "⏤",
            Self::Flatness => "⏥",
            Self::Circularity => "○",
            Self::Cylindricity => "⌭",
            Self::ProfileOfLine => "⌒",
            Self::ProfileOfSurface => "⌓",
            Self::Parallelism => "∥",
            Self::Perpendicularity => "⊥",
            Self::Angularity => "∠",
            Self::Position => "⌖",
            Self::Concentricity => "◎",
            Self::Symmetry => "⌯",
            Self::CircularRunout => "↗",
            Self::TotalRunout => "⌰",
        }
    }

    /// Returns `true` for form controls (`Straightness`, `Flatness`, `Circularity`, `Cylindricity`)
    /// which never accept datum references.
    #[inline]
    pub const fn is_form_control(self) -> bool {
        matches!(
            self,
            Self::Straightness | Self::Flatness | Self::Circularity | Self::Cylindricity
        )
    }

    /// Returns `true` when at least one datum reference is mandatory.
    #[inline]
    pub const fn requires_datum(self) -> bool {
        matches!(
            self,
            Self::Parallelism
                | Self::Perpendicularity
                | Self::Angularity
                | Self::Position
                | Self::Concentricity
                | Self::Symmetry
                | Self::CircularRunout
                | Self::TotalRunout
        )
    }

    /// Returns `true` when a cylindrical (`Ø`) tolerance zone is semantically valid.
    #[inline]
    pub const fn allows_diameter_zone(self) -> bool {
        matches!(
            self,
            Self::Straightness
                | Self::Parallelism
                | Self::Perpendicularity
                | Self::Angularity
                | Self::Position
                | Self::Concentricity
        )
    }

    /// Returns `true` when material condition modifiers (`MMC` / `LMC`) are permitted.
    #[inline]
    pub const fn allows_material_modifier(self) -> bool {
        matches!(
            self,
            Self::Straightness
                | Self::Parallelism
                | Self::Perpendicularity
                | Self::Angularity
                | Self::Position
                | Self::Concentricity
                | Self::Symmetry
        )
    }

    /// Returns `true` when a projected tolerance zone (`Ⓟ`) modifier is permitted.
    #[inline]
    pub const fn allows_projected_zone(self) -> bool {
        matches!(
            self,
            Self::Parallelism | Self::Perpendicularity | Self::Angularity | Self::Position
        )
    }

    /// Returns `true` when a tangent plane (`Ⓣ`) modifier is permitted.
    #[inline]
    pub const fn allows_tangent_plane(self) -> bool {
        matches!(
            self,
            Self::Flatness
                | Self::ProfileOfSurface
                | Self::Parallelism
                | Self::Perpendicularity
                | Self::Angularity
        )
    }
}

impl fmt::Display for GdtCharacteristic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.symbol())
    }
}

/// Tolerance zone and datum material condition modifiers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ToleranceModifier {
    /// Maximum Material Condition (`Ⓜ`).
    Mmc,
    /// Least Material Condition (`Ⓛ`).
    Lmc,
    /// Regardless of Feature Size (`Ⓢ`).
    Rfs,
    /// Projected tolerance zone extending by `height_mm` (`Ⓟ`).
    ProjectedZone(f64),
    /// Free state non-rigid part modifier (`Ⓕ`).
    FreeState,
    /// Tangent plane contacting high points (`Ⓣ`).
    TangentPlane,
}

impl ToleranceModifier {
    /// Formats this modifier with its standard GD&T symbol.
    pub fn format_symbol(&self) -> String {
        match *self {
            Self::Mmc => "Ⓜ".to_string(),
            Self::Lmc => "Ⓛ".to_string(),
            Self::Rfs => "Ⓢ".to_string(),
            Self::ProjectedZone(height_mm) => format!("Ⓟ{}", format_tol(height_mm)),
            Self::FreeState => "Ⓕ".to_string(),
            Self::TangentPlane => "Ⓣ".to_string(),
        }
    }
}

/// Datum feature reference compartment entry inside a [`FeatureControlFrame`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatumRef {
    /// Datum identifier label such as `"A"`, `"B"`, or `"A-B"`.
    pub label: String,
    /// Optional material condition modifier applied to this datum feature.
    pub modifier: Option<ToleranceModifier>,
}

impl DatumRef {
    /// Constructs a plain [`DatumRef`] with no material modifier.
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            modifier: None,
        }
    }

    /// Attaches a material condition modifier to this datum reference.
    pub const fn with_modifier(mut self, modifier: ToleranceModifier) -> Self {
        self.modifier = Some(modifier);
        self
    }

    /// Formats the datum label and optional modifier cleanly.
    pub fn format_compartment(&self) -> String {
        match self.modifier {
            Some(m) => format!("{}{}", self.label.trim(), m.format_symbol()),
            None => self.label.trim().to_string(),
        }
    }
}

/// Semantic GD&T feature control frame anchored persistently to 3D B-Rep topology.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureControlFrame {
    /// Geometric characteristic control type.
    pub characteristic: GdtCharacteristic,
    /// Whether the tolerance zone is cylindrical (`Ø`).
    pub diameter_zone: bool,
    /// Tolerance zone width or diameter in millimeters (`> 0`).
    pub tolerance_mm: f64,
    /// Optional tolerance modifier applied to the tolerance value compartment.
    pub modifier: Option<ToleranceModifier>,
    /// Ordered primary, secondary, and tertiary datum references (`0..=3`).
    pub datums: Vec<DatumRef>,
    /// Persistent topological anchor of the toleranced feature.
    pub target: EntityAnchor,
}

impl FeatureControlFrame {
    /// Validates semantic ISO 1101 / ASME Y14.5-2018 conformance of this frame.
    pub fn validate(&self) -> Result<(), DrawError> {
        if !self.tolerance_mm.is_finite() || self.tolerance_mm <= 0.0 {
            return Err(DrawError::InvalidGdt(format!(
                "tolerance_mm must be finite and positive, got {}",
                self.tolerance_mm
            )));
        }

        if self.diameter_zone && !self.characteristic.allows_diameter_zone() {
            return Err(DrawError::InvalidGdt(format!(
                "characteristic {:?} does not permit a cylindrical Ø tolerance zone",
                self.characteristic
            )));
        }

        if self.characteristic.is_form_control() && !self.datums.is_empty() {
            return Err(DrawError::InvalidGdt(format!(
                "form control {:?} cannot reference datums",
                self.characteristic
            )));
        }

        if self.characteristic.requires_datum() && self.datums.is_empty() {
            return Err(DrawError::InvalidGdt(format!(
                "characteristic {:?} requires at least one datum reference",
                self.characteristic
            )));
        }

        if self.datums.len() > 3 {
            return Err(DrawError::InvalidGdt(format!(
                "feature control frame accepts at most 3 datums, got {}",
                self.datums.len()
            )));
        }

        if let Some(mod_val) = self.modifier {
            match mod_val {
                ToleranceModifier::Mmc | ToleranceModifier::Lmc | ToleranceModifier::Rfs => {
                    if !self.characteristic.allows_material_modifier() {
                        return Err(DrawError::InvalidGdt(format!(
                            "characteristic {:?} cannot carry material modifier {:?}",
                            self.characteristic, mod_val
                        )));
                    }
                }
                ToleranceModifier::ProjectedZone(h) => {
                    if !h.is_finite() || h <= 0.0 {
                        return Err(DrawError::InvalidGdt(format!(
                            "projected zone height must be finite and positive, got {h}"
                        )));
                    }
                    if !self.characteristic.allows_projected_zone() {
                        return Err(DrawError::InvalidGdt(format!(
                            "characteristic {:?} cannot carry projected tolerance zone",
                            self.characteristic
                        )));
                    }
                }
                ToleranceModifier::TangentPlane => {
                    if self.diameter_zone || !self.characteristic.allows_tangent_plane() {
                        return Err(DrawError::InvalidGdt(format!(
                            "tangent plane modifier invalid on {:?} with diameter_zone={}",
                            self.characteristic, self.diameter_zone
                        )));
                    }
                }
                ToleranceModifier::FreeState => {}
            }
        }

        let mut seen_labels = BTreeSet::new();
        for (idx, d) in self.datums.iter().enumerate() {
            let lbl = d.label.trim();
            if lbl.is_empty() || !lbl.is_ascii() {
                return Err(DrawError::InvalidGdt(format!(
                    "datum {idx} has invalid label `{}`",
                    d.label
                )));
            }
            if !lbl
                .chars()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '-')
            {
                return Err(DrawError::InvalidGdt(format!(
                    "datum label `{lbl}` must use uppercase ASCII letters, digits, or `-`"
                )));
            }
            if !seen_labels.insert(lbl) {
                return Err(DrawError::InvalidGdt(format!(
                    "duplicate datum reference `{lbl}`"
                )));
            }
            if let Some(dm) = d.modifier {
                match dm {
                    ToleranceModifier::Mmc | ToleranceModifier::Lmc | ToleranceModifier::Rfs => {}
                    other => {
                        return Err(DrawError::InvalidGdt(format!(
                            "datum `{lbl}` cannot carry zone modifier {other:?}"
                        )));
                    }
                }
            }
        }

        Ok(())
    }

    /// Formats the validated GD&T frame into compact compartment text such as `[⌖ | Ø0.05Ⓜ | A | B | C]`.
    pub fn format_frame(&self) -> String {
        let mut compartments = Vec::with_capacity(2 + self.datums.len());
        compartments.push(self.characteristic.symbol().to_string());

        let mut tol_str = String::new();
        if self.diameter_zone {
            tol_str.push('Ø');
        }
        tol_str.push_str(&format_tol(self.tolerance_mm));
        if let Some(m) = self.modifier {
            tol_str.push_str(&m.format_symbol());
        }
        compartments.push(tol_str);

        for datum in &self.datums {
            compartments.push(datum.format_compartment());
        }

        format!("[{}]", compartments.join(" | "))
    }
}

fn format_tol(val: f64) -> String {
    let clean = if val == 0.0 { 0.0 } else { val };
    let formatted = format!("{clean:.4}");
    let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
    trimmed.to_string()
}

#[cfg(test)]
mod tests {
    use calibr_model::{EntityAnchor, EntityKindDto};

    use super::*;

    #[test]
    fn validates_position_and_rejects_invalid_form_or_zone_frames() -> Result<(), DrawError> {
        let anchor = EntityAnchor::new(EntityKindDto::Face);
        let pos = FeatureControlFrame {
            characteristic: GdtCharacteristic::Position,
            diameter_zone: true,
            tolerance_mm: 0.05,
            modifier: Some(ToleranceModifier::Mmc),
            datums: vec![
                DatumRef::new("A"),
                DatumRef::new("B").with_modifier(ToleranceModifier::Mmc),
                DatumRef::new("C"),
            ],
            target: anchor.clone(),
        };
        pos.validate()?;
        assert_eq!(pos.format_frame(), "[⌖ | Ø0.05Ⓜ | A | BⓂ | C]");

        let bad_flatness_datum = FeatureControlFrame {
            characteristic: GdtCharacteristic::Flatness,
            diameter_zone: false,
            tolerance_mm: 0.02,
            modifier: None,
            datums: vec![DatumRef::new("A")],
            target: anchor.clone(),
        };
        assert!(bad_flatness_datum.validate().is_err());

        let bad_flatness_dia = FeatureControlFrame {
            characteristic: GdtCharacteristic::Flatness,
            diameter_zone: true,
            tolerance_mm: 0.02,
            modifier: None,
            datums: Vec::new(),
            target: anchor.clone(),
        };
        assert!(bad_flatness_dia.validate().is_err());

        let bad_tol = FeatureControlFrame {
            characteristic: GdtCharacteristic::Straightness,
            diameter_zone: false,
            tolerance_mm: 0.0,
            modifier: None,
            datums: Vec::new(),
            target: anchor,
        };
        assert!(bad_tol.validate().is_err());
        Ok(())
    }
}
