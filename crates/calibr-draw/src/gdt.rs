//! Semantic ISO 1101 / ASME Y14.5-2018 Geometric Dimensioning and Tolerancing (GD&T) / MBD model.

use std::collections::BTreeSet;
use std::fmt::{self, Write as _};

use calibr_model::EntityAnchor;
use serde::{Deserialize, Serialize};

use crate::error::DrawError;
use crate::util::{canon_f64, xml_escape};

/// Core ISO 1101 / ASME Y14.5-2018 GD&T geometric characteristic symbols.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum GdtSymbol {
    /// Planar flatness (`⏥`).
    Flatness,
    /// Line or derived median straightness (`⏤`).
    Straightness,
    /// Cross-sectional circularity / roundness (`○`).
    Circularity,
    /// Cylindrical surface cylindricity (`⌭`).
    Cylindricity,
    /// Orientation perpendicularity (`⊥`).
    Perpendicularity,
    /// Orientation parallelism (`∥`).
    Parallelism,
    /// Orientation angularity (`∠`).
    Angularity,
    /// Coaxial concentricity (`◎`).
    Concentricity,
    /// Location true position (`⌖`).
    TruePosition,
    /// 3D profile of a surface (`⌓`).
    ProfileSurface,
    /// Composite circular runout (`↗`).
    CircularRunout,
    /// Composite total runout (`⌰`).
    TotalRunout,
}

impl GdtSymbol {
    /// Returns the Unicode ISO/ASME geometric characteristic symbol.
    #[inline]
    #[must_use]
    pub const fn symbol(self) -> &'static str {
        self.to_characteristic().symbol()
    }

    /// Converts this symbol into the full [`GdtCharacteristic`] taxonomy.
    #[inline]
    #[must_use]
    pub const fn to_characteristic(self) -> GdtCharacteristic {
        match self {
            Self::Flatness => GdtCharacteristic::Flatness,
            Self::Straightness => GdtCharacteristic::Straightness,
            Self::Circularity => GdtCharacteristic::Circularity,
            Self::Cylindricity => GdtCharacteristic::Cylindricity,
            Self::Perpendicularity => GdtCharacteristic::Perpendicularity,
            Self::Parallelism => GdtCharacteristic::Parallelism,
            Self::Angularity => GdtCharacteristic::Angularity,
            Self::Concentricity => GdtCharacteristic::Concentricity,
            Self::TruePosition => GdtCharacteristic::Position,
            Self::ProfileSurface => GdtCharacteristic::ProfileOfSurface,
            Self::CircularRunout => GdtCharacteristic::CircularRunout,
            Self::TotalRunout => GdtCharacteristic::TotalRunout,
        }
    }
}

impl From<GdtSymbol> for GdtCharacteristic {
    #[inline]
    fn from(sym: GdtSymbol) -> Self {
        sym.to_characteristic()
    }
}

impl fmt::Display for GdtSymbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.symbol())
    }
}

/// Material condition modifier applied to a tolerance zone or datum feature of size.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum MaterialCondition {
    /// Regardless of Feature Size (default in ASME Y14.5).
    #[default]
    Rfs,
    /// Maximum Material Condition (`Ⓜ`).
    Mmc,
    /// Least Material Condition (`Ⓛ`).
    Lmc,
}

impl MaterialCondition {
    /// Returns the Unicode circled modifier symbol (`""` for RFS, `"Ⓜ"` for MMC, `"Ⓛ"` for LMC).
    #[inline]
    #[must_use]
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Rfs => "",
            Self::Mmc => "Ⓜ",
            Self::Lmc => "Ⓛ",
        }
    }

    /// Converts this material condition into a [`ToleranceModifier`].
    #[inline]
    #[must_use]
    pub const fn to_tolerance_modifier(self) -> ToleranceModifier {
        match self {
            Self::Rfs => ToleranceModifier::Rfs,
            Self::Mmc => ToleranceModifier::Mmc,
            Self::Lmc => ToleranceModifier::Lmc,
        }
    }
}

impl From<MaterialCondition> for ToleranceModifier {
    #[inline]
    fn from(cond: MaterialCondition) -> Self {
        cond.to_tolerance_modifier()
    }
}

/// ISO 5459 / ASME Y14.5 circular datum target callout (`Øarea / datum_label`) with leader and X target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatumTargetCallout {
    /// Datum target identifier such as `"A1"`, `"A2"`, or `"B1"`.
    pub datum_label: String,
    /// Optional circular target area diameter in millimetres displayed in the upper half.
    pub target_area_diameter_mm: Option<f64>,
    /// Center `[x_mm, y_mm]` of the divided callout circle in sheet coordinates.
    pub origin_mm: [f64; 2],
    /// Point `[x_mm, y_mm]` on the feature where the leader terminates with an `X` target symbol.
    pub target_point_mm: [f64; 2],
    /// Radius of the callout circle in millimetres (typically `4.5 mm`).
    pub radius_mm: f64,
    /// Optional persistent topological anchor binding this callout to a 3D B-Rep entity.
    #[serde(default)]
    pub topo_anchor: Option<EntityAnchor>,
}

impl DatumTargetCallout {
    /// Validates datum label, coordinates, radius, and optional target area diameter.
    pub fn validate(&self) -> Result<(), DrawError> {
        let lbl = self.datum_label.trim();
        if lbl.is_empty() || !lbl.is_ascii() {
            return Err(DrawError::InvalidGdt(format!(
                "datum target label `{}` must be non-empty ASCII",
                self.datum_label
            )));
        }
        if !self.origin_mm[0].is_finite()
            || !self.origin_mm[1].is_finite()
            || !self.target_point_mm[0].is_finite()
            || !self.target_point_mm[1].is_finite()
        {
            return Err(DrawError::InvalidGdt(format!(
                "datum target `{lbl}` has non-finite coordinates"
            )));
        }
        if !self.radius_mm.is_finite() || self.radius_mm <= 0.0 {
            return Err(DrawError::InvalidGdt(format!(
                "datum target `{lbl}` radius_mm must be finite and positive, got {}",
                self.radius_mm
            )));
        }
        if let Some(dia) = self.target_area_diameter_mm
            && (!dia.is_finite() || dia <= 0.0)
        {
            return Err(DrawError::InvalidGdt(format!(
                "datum target `{lbl}` target_area_diameter_mm must be finite and positive, got {dia}"
            )));
        }
        Ok(())
    }
}

/// Single segmented cell inside a rendered ISO/ASME feature control frame box.
#[derive(Debug, Clone, PartialEq)]
pub struct FcfCell {
    /// Bottom-left X coordinate in millimetres.
    pub x_mm: f64,
    /// Bottom-left Y coordinate in millimetres.
    pub y_mm: f64,
    /// Cell width in millimetres.
    pub width_mm: f64,
    /// Cell height in millimetres.
    pub height_mm: f64,
    /// Text content centered inside this compartment.
    pub text: String,
}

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

    /// Constructs a [`FeatureControlFrame`] from a [`GdtSymbol`] and [`MaterialCondition`].
    #[must_use]
    pub fn from_symbol(
        symbol: GdtSymbol,
        diameter_zone: bool,
        tolerance_mm: f64,
        condition: MaterialCondition,
        datums: Vec<DatumRef>,
        target: EntityAnchor,
    ) -> Self {
        let characteristic = symbol.to_characteristic();
        let modifier = match condition {
            MaterialCondition::Rfs => None,
            MaterialCondition::Mmc => Some(ToleranceModifier::Mmc),
            MaterialCondition::Lmc => Some(ToleranceModifier::Lmc),
        };
        Self {
            characteristic,
            diameter_zone,
            tolerance_mm,
            modifier,
            datums,
            target,
        }
    }

    /// Returns the ordered ISO/ASME compartment texts (`[symbol, tolerance, datum1, ...]`).
    #[must_use]
    pub fn compartments(&self) -> Vec<String> {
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

        compartments
    }

    /// Computes segmented ISO/ASME compartment cell geometry anchored at `origin_mm` (bottom-left).
    pub fn compartment_layout(
        &self,
        origin_mm: [f64; 2],
        box_height_mm: f64,
    ) -> Result<Vec<FcfCell>, DrawError> {
        self.validate()?;
        if !origin_mm[0].is_finite()
            || !origin_mm[1].is_finite()
            || !box_height_mm.is_finite()
            || box_height_mm <= 0.0
        {
            return Err(DrawError::InvalidGdt(
                "FCF origin_mm and box_height_mm must be finite and positive".to_string(),
            ));
        }
        let labels = self.compartments();
        let mut cells = Vec::with_capacity(labels.len());
        let mut cx = origin_mm[0];
        for (idx, text) in labels.into_iter().enumerate() {
            let width_mm = if idx == 0 {
                7.0_f64
            } else if idx == 1 {
                ((text.chars().count() as f64) * 2.1 + 4.0).max(12.0)
            } else {
                ((text.chars().count() as f64) * 2.1 + 3.5).max(7.0)
            };
            cells.push(FcfCell {
                x_mm: canon_f64(cx),
                y_mm: canon_f64(origin_mm[1]),
                width_mm: canon_f64(width_mm),
                height_mm: canon_f64(box_height_mm),
                text,
            });
            cx += width_mm;
        }
        Ok(cells)
    }

    /// Formats the validated GD&T frame into compact compartment text such as `[⌖ | Ø0.05Ⓜ | A | B | C]`.
    pub fn format_frame(&self) -> String {
        format!("[{}]", self.compartments().join(" | "))
    }
}

/// Renders an ISO/ASME segmented Feature Control Frame box (`| symbol | tolerance [M] | A | B | C |`)
/// as an SVG `<g class="gdt-fcf">` fragment using CAD-to-SVG Y flip (`y_svg = sheet_height_mm - y_cad`).
pub fn render_fcf_svg(
    frame: &FeatureControlFrame,
    origin_mm: [f64; 2],
    sheet_height_mm: f64,
    leader_target_mm: Option<[f64; 2]>,
) -> Result<String, DrawError> {
    if !sheet_height_mm.is_finite() || sheet_height_mm <= 0.0 {
        return Err(DrawError::Export(
            "sheet_height_mm must be finite and positive".to_string(),
        ));
    }
    let box_h = 6.5_f64;
    let cells = frame.compartment_layout(origin_mm, box_h)?;
    let total_w: f64 = cells.iter().map(|c| c.width_mm).sum();
    let x0 = origin_mm[0];
    let y0 = origin_mm[1];
    let x1 = x0 + total_w;
    let y1 = y0 + box_h;

    let mut out = String::with_capacity(512);
    out.push_str("<g class=\"gdt-fcf\" fill=\"none\" stroke=\"#7c3aed\" stroke-width=\"0.22\">\n");
    let _ = writeln!(
        out,
        "  <rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\"/>",
        fmt_coord(x0),
        fmt_coord(sheet_height_mm - y1),
        fmt_coord(total_w),
        fmt_coord(box_h),
    );
    for (idx, cell) in cells.iter().enumerate() {
        if idx + 1 < cells.len() {
            let div_x = cell.x_mm + cell.width_mm;
            let _ = writeln!(
                out,
                "  <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\"/>",
                fmt_coord(div_x),
                fmt_coord(sheet_height_mm - y0),
                fmt_coord(div_x),
                fmt_coord(sheet_height_mm - y1),
            );
        }
        let cx = cell.x_mm + 0.5 * cell.width_mm;
        let cy = y0 + 2.1;
        let _ = writeln!(
            out,
            "  <text x=\"{}\" y=\"{}\" font-size=\"2.6\" text-anchor=\"middle\" fill=\"#111827\" stroke=\"none\">{}</text>",
            fmt_coord(cx),
            fmt_coord(sheet_height_mm - cy),
            xml_escape(&cell.text),
        );
    }
    if let Some(target) = leader_target_mm {
        let start = if target[0] < x0 {
            [x0, 0.5 * (y0 + y1)]
        } else {
            [x1, 0.5 * (y0 + y1)]
        };
        let _ = writeln!(
            out,
            "  <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\"/>",
            fmt_coord(start[0]),
            fmt_coord(sheet_height_mm - start[1]),
            fmt_coord(target[0]),
            fmt_coord(sheet_height_mm - target[1]),
        );
    }
    out.push_str("</g>\n");
    Ok(out)
}

/// Renders an ISO/ASME segmented Feature Control Frame box as AC1015 ASCII DXF `LINE` and `TEXT` entities.
pub fn render_fcf_dxf(
    frame: &FeatureControlFrame,
    origin_mm: [f64; 2],
    leader_target_mm: Option<[f64; 2]>,
) -> Result<String, DrawError> {
    let box_h = 6.5_f64;
    let cells = frame.compartment_layout(origin_mm, box_h)?;
    let total_w: f64 = cells.iter().map(|c| c.width_mm).sum();
    let x0 = origin_mm[0];
    let y0 = origin_mm[1];
    let x1 = x0 + total_w;
    let y1 = y0 + box_h;

    let mut out = String::with_capacity(512);
    // Outer rectangle (4 LINE entities on GDT layer).
    write_dxf_line(&mut out, "GDT", [x0, y0], [x1, y0]);
    write_dxf_line(&mut out, "GDT", [x1, y0], [x1, y1]);
    write_dxf_line(&mut out, "GDT", [x1, y1], [x0, y1]);
    write_dxf_line(&mut out, "GDT", [x0, y1], [x0, y0]);

    for (idx, cell) in cells.iter().enumerate() {
        if idx + 1 < cells.len() {
            let div_x = cell.x_mm + cell.width_mm;
            write_dxf_line(&mut out, "GDT", [div_x, y0], [div_x, y1]);
        }
        let cx = cell.x_mm + 0.5 * cell.width_mm;
        let cy = y0 + 2.1;
        let _ = writeln!(
            out,
            "0\nTEXT\n8\nTEXT\n10\n{}\n20\n{}\n30\n0.0\n40\n2.6\n1\n{}",
            fmt_coord(cx),
            fmt_coord(cy),
            cell.text,
        );
    }
    if let Some(target) = leader_target_mm {
        let start = if target[0] < x0 {
            [x0, 0.5 * (y0 + y1)]
        } else {
            [x1, 0.5 * (y0 + y1)]
        };
        write_dxf_line(&mut out, "GDT", start, target);
    }
    Ok(out)
}

/// Renders an ISO/ASME [`DatumTargetCallout`] as an SVG `<g class="gdt-datum-target">` fragment.
pub fn render_datum_target_svg(
    callout: &DatumTargetCallout,
    sheet_height_mm: f64,
) -> Result<String, DrawError> {
    callout.validate()?;
    if !sheet_height_mm.is_finite() || sheet_height_mm <= 0.0 {
        return Err(DrawError::Export(
            "sheet_height_mm must be finite and positive".to_string(),
        ));
    }
    let [cx, cy] = callout.origin_mm;
    let r = callout.radius_mm;
    let [tx, ty] = callout.target_point_mm;
    let cross = (r * 0.35).max(1.2);

    let mut out = String::with_capacity(512);
    out.push_str(
        "<g class=\"gdt-datum-target\" fill=\"none\" stroke=\"#7c3aed\" stroke-width=\"0.22\">\n",
    );
    let _ = writeln!(
        out,
        "  <circle cx=\"{}\" cy=\"{}\" r=\"{}\"/>",
        fmt_coord(cx),
        fmt_coord(sheet_height_mm - cy),
        fmt_coord(r),
    );
    // Horizontal divider through circle center.
    let _ = writeln!(
        out,
        "  <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\"/>",
        fmt_coord(cx - r),
        fmt_coord(sheet_height_mm - cy),
        fmt_coord(cx + r),
        fmt_coord(sheet_height_mm - cy),
    );
    if let Some(dia) = callout.target_area_diameter_mm {
        let _ = writeln!(
            out,
            "  <text x=\"{}\" y=\"{}\" font-size=\"2.2\" text-anchor=\"middle\" fill=\"#111827\" stroke=\"none\">Ø{}</text>",
            fmt_coord(cx),
            fmt_coord(sheet_height_mm - (cy + 0.35 * r)),
            format_tol(dia),
        );
    }
    let _ = writeln!(
        out,
        "  <text x=\"{}\" y=\"{}\" font-size=\"2.4\" text-anchor=\"middle\" fill=\"#111827\" stroke=\"none\">{}</text>",
        fmt_coord(cx),
        fmt_coord(sheet_height_mm - (cy - 0.55 * r)),
        xml_escape(callout.datum_label.trim()),
    );
    // Leader line from circle perimeter to target point.
    let dx = tx - cx;
    let dy = ty - cy;
    let dist = dx.hypot(dy);
    let start = if dist > r {
        [cx + r * dx / dist, cy + r * dy / dist]
    } else {
        [cx, cy]
    };
    let _ = writeln!(
        out,
        "  <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\"/>",
        fmt_coord(start[0]),
        fmt_coord(sheet_height_mm - start[1]),
        fmt_coord(tx),
        fmt_coord(sheet_height_mm - ty),
    );
    // X target cross at target_point_mm.
    let _ = writeln!(
        out,
        "  <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\"/>",
        fmt_coord(tx - cross),
        fmt_coord(sheet_height_mm - (ty - cross)),
        fmt_coord(tx + cross),
        fmt_coord(sheet_height_mm - (ty + cross)),
    );
    let _ = writeln!(
        out,
        "  <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\"/>",
        fmt_coord(tx - cross),
        fmt_coord(sheet_height_mm - (ty + cross)),
        fmt_coord(tx + cross),
        fmt_coord(sheet_height_mm - (ty - cross)),
    );
    out.push_str("</g>\n");
    Ok(out)
}

/// Renders an ISO/ASME [`DatumTargetCallout`] as AC1015 ASCII DXF `CIRCLE`, `LINE`, and `TEXT` entities.
pub fn render_datum_target_dxf(callout: &DatumTargetCallout) -> Result<String, DrawError> {
    callout.validate()?;
    let [cx, cy] = callout.origin_mm;
    let r = callout.radius_mm;
    let [tx, ty] = callout.target_point_mm;
    let cross = (r * 0.35).max(1.2);

    let mut out = String::with_capacity(512);
    let _ = writeln!(
        out,
        "0\nCIRCLE\n8\nGDT\n10\n{}\n20\n{}\n30\n0.0\n40\n{}",
        fmt_coord(cx),
        fmt_coord(cy),
        fmt_coord(r),
    );
    write_dxf_line(&mut out, "GDT", [cx - r, cy], [cx + r, cy]);
    if let Some(dia) = callout.target_area_diameter_mm {
        let _ = writeln!(
            out,
            "0\nTEXT\n8\nTEXT\n10\n{}\n20\n{}\n30\n0.0\n40\n2.2\n1\nØ{}",
            fmt_coord(cx),
            fmt_coord(cy + 0.35 * r),
            format_tol(dia),
        );
    }
    let _ = writeln!(
        out,
        "0\nTEXT\n8\nTEXT\n10\n{}\n20\n{}\n30\n0.0\n40\n2.4\n1\n{}",
        fmt_coord(cx),
        fmt_coord(cy - 0.55 * r),
        callout.datum_label.trim(),
    );
    let dx = tx - cx;
    let dy = ty - cy;
    let dist = dx.hypot(dy);
    let start = if dist > r {
        [cx + r * dx / dist, cy + r * dy / dist]
    } else {
        [cx, cy]
    };
    write_dxf_line(&mut out, "GDT", start, [tx, ty]);
    write_dxf_line(
        &mut out,
        "GDT",
        [tx - cross, ty - cross],
        [tx + cross, ty + cross],
    );
    write_dxf_line(
        &mut out,
        "GDT",
        [tx - cross, ty + cross],
        [tx + cross, ty - cross],
    );
    Ok(out)
}

fn write_dxf_line(out: &mut String, layer: &str, a: [f64; 2], b: [f64; 2]) {
    let _ = writeln!(
        out,
        "0\nLINE\n8\n{layer}\n10\n{}\n20\n{}\n30\n0.0\n11\n{}\n21\n{}\n31\n0.0",
        fmt_coord(a[0]),
        fmt_coord(a[1]),
        fmt_coord(b[0]),
        fmt_coord(b[1]),
    );
}

fn fmt_coord(val: f64) -> String {
    let c = canon_f64(val);
    let s = format!("{c:.6}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" || trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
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
    use crate::annotations::{DrawingSheet, GdtAnnotation, PartMetadata, SheetSize};
    use crate::export_dxf::export_sheet_dxf;
    use crate::export_svg::export_sheet_svg;
    use crate::view::ProjectionStandard;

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

    #[test]
    fn renders_iso_asme_fcf_and_datum_target_to_svg_and_dxf() -> Result<(), DrawError> {
        let anchor = EntityAnchor::new(EntityKindDto::Face);
        let frame = FeatureControlFrame::from_symbol(
            GdtSymbol::TruePosition,
            true,
            0.05,
            MaterialCondition::Mmc,
            vec![DatumRef::new("A"), DatumRef::new("B"), DatumRef::new("C")],
            anchor,
        );
        let cells = frame.compartment_layout([40.0, 120.0], 6.5)?;
        assert_eq!(cells.len(), 5);
        assert_eq!(cells[0].text, "⌖");
        assert_eq!(cells[1].text, "Ø0.05Ⓜ");
        assert_eq!(cells[2].text, "A");
        assert_eq!(cells[3].text, "B");
        assert_eq!(cells[4].text, "C");

        let fcf_svg = render_fcf_svg(&frame, [40.0, 120.0], 297.0, Some([30.0, 110.0]))?;
        assert!(fcf_svg.contains("class=\"gdt-fcf\""));
        assert!(fcf_svg.contains("<rect "));
        assert!(fcf_svg.contains(">⌖</text>"));
        assert!(fcf_svg.contains(">Ø0.05Ⓜ</text>"));
        assert!(fcf_svg.contains(">A</text>"));
        assert!(fcf_svg.contains(">B</text>"));
        assert!(fcf_svg.contains(">C</text>"));
        // 4 internal divider lines + 1 leader line = 5 <line> elements.
        assert_eq!(fcf_svg.matches("<line ").count(), 5);

        let fcf_dxf = render_fcf_dxf(&frame, [40.0, 120.0], Some([30.0, 110.0]))?;
        assert!(fcf_dxf.contains("0\nLINE\n8\nGDT\n"));
        assert!(fcf_dxf.contains("1\n⌖\n"));
        assert!(fcf_dxf.contains("1\nØ0.05Ⓜ\n"));
        assert!(fcf_dxf.contains("1\nA\n"));
        assert!(fcf_dxf.contains("1\nB\n"));
        assert!(fcf_dxf.contains("1\nC\n"));
        // 4 border lines + 4 divider lines + 1 leader line = 9 LINE entities.
        assert_eq!(fcf_dxf.matches("0\nLINE\n").count(), 9);

        let target = DatumTargetCallout {
            datum_label: "A1".to_string(),
            target_area_diameter_mm: Some(6.0),
            origin_mm: [80.0, 90.0],
            target_point_mm: [65.0, 75.0],
            radius_mm: 4.5,
            topo_anchor: None,
        };
        let dt_svg = render_datum_target_svg(&target, 297.0)?;
        assert!(dt_svg.contains("class=\"gdt-datum-target\""));
        assert!(dt_svg.contains(">Ø6</text>"));
        assert!(dt_svg.contains(">A1</text>"));
        let dt_dxf = render_datum_target_dxf(&target)?;
        assert!(dt_dxf.contains("0\nCIRCLE\n8\nGDT\n"));
        assert!(dt_dxf.contains("1\nØ6\n"));
        assert!(dt_dxf.contains("1\nA1\n"));

        // Full DrawingSheet SVG + DXF export includes both FCF and DatumTargetCallout.
        let mut sheet = DrawingSheet::new(
            SheetSize::A3,
            ProjectionStandard::IsoFirstAngle,
            PartMetadata::default(),
        );
        sheet.gdt_frames.push(GdtAnnotation {
            view_id: 1,
            box_origin_mm: [50.0, 140.0],
            frame: frame.clone(),
            topo_anchor: None,
        });
        sheet.datum_targets.push(target.clone());

        let sheet_svg = export_sheet_svg(&sheet)?;
        assert!(sheet_svg.contains(">⌖</text>"));
        assert!(sheet_svg.contains(">Ø0.05Ⓜ</text>"));
        assert!(sheet_svg.contains(">A</text>"));
        assert!(sheet_svg.contains(">B</text>"));
        assert!(sheet_svg.contains(">C</text>"));
        assert!(sheet_svg.contains(">Ø6</text>"));
        assert!(sheet_svg.contains(">A1</text>"));

        let sheet_dxf = export_sheet_dxf(&sheet)?;
        assert!(sheet_dxf.contains("1\n⌖\n"));
        assert!(sheet_dxf.contains("1\nØ0.05Ⓜ\n"));
        assert!(sheet_dxf.contains("1\nA1\n"));

        // Verify optional persistent topological anchor survives JSON round-trip.
        let mut anchored_target = target;
        anchored_target.topo_anchor = Some(EntityAnchor::new(EntityKindDto::Face));
        let dt_json = serde_json::to_string(&anchored_target).map_err(|e| {
            DrawError::Export(format!("failed serializing DatumTargetCallout: {e}"))
        })?;
        let decoded_dt: DatumTargetCallout = serde_json::from_str(&dt_json).map_err(|e| {
            DrawError::Export(format!("failed deserializing DatumTargetCallout: {e}"))
        })?;
        assert_eq!(decoded_dt.topo_anchor, anchored_target.topo_anchor);

        let anchored_gdt = GdtAnnotation {
            view_id: 1,
            box_origin_mm: [50.0, 140.0],
            frame,
            topo_anchor: Some(EntityAnchor::new(EntityKindDto::Face)),
        };
        let gdt_json = serde_json::to_string(&anchored_gdt)
            .map_err(|e| DrawError::Export(format!("failed serializing GdtAnnotation: {e}")))?;
        let decoded_gdt: GdtAnnotation = serde_json::from_str(&gdt_json)
            .map_err(|e| DrawError::Export(format!("failed deserializing GdtAnnotation: {e}")))?;
        assert_eq!(decoded_gdt.topo_anchor, anchored_gdt.topo_anchor);

        Ok(())
    }
}
