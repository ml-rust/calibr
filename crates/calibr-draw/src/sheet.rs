//! Plot-style tables (`CtbPlotStyle`) and external sheet references (`XrefSheet`) for 2D drawings.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::DrawError;
use crate::view::DrawingLayer;

/// Pen override mapping a drawing layer or RGB color to a plotted lineweight and optional output color.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CtbPenStyle {
    /// Plotted stroke width in millimetres (must be finite and positive).
    pub lineweight_mm: f64,
    /// Optional RGB output color override (`[r, g, b]` in `0..=255`).
    ///
    /// When `None`, the plotter uses black in monochrome mode or the native layer color otherwise.
    pub color_rgb: Option<[u8; 3]>,
}

impl CtbPenStyle {
    /// Constructs a [`CtbPenStyle`] with `lineweight_mm` and optional `color_rgb`.
    #[inline]
    #[must_use]
    pub const fn new(lineweight_mm: f64, color_rgb: Option<[u8; 3]>) -> Self {
        Self {
            lineweight_mm,
            color_rgb,
        }
    }
}

/// Color- and layer-dependent plot style table controlling plotted lineweights and monochrome output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CtbPlotStyle {
    /// Human-readable plot style table name (for example `"ISO-Monochrome"`).
    pub name: String,
    /// When `true`, forces all un-overridden pen colors to black `[0, 0, 0]`.
    pub monochrome: bool,
    /// Per-[`DrawingLayer`] pen overrides.
    pub layer_styles: BTreeMap<DrawingLayer, CtbPenStyle>,
    /// Color-dependent pen overrides keyed by native RGB `[r, g, b]`.
    pub color_styles: BTreeMap<[u8; 3], CtbPenStyle>,
}

impl Default for CtbPlotStyle {
    fn default() -> Self {
        Self::color_default()
    }
}

impl CtbPlotStyle {
    /// Creates a standard color plot style with no overrides.
    #[must_use]
    pub fn color_default() -> Self {
        Self {
            name: "Standard-Color".to_string(),
            monochrome: false,
            layer_styles: BTreeMap::new(),
            color_styles: BTreeMap::new(),
        }
    }

    /// Creates a standard monochrome plot style mapping all layers to black ink.
    #[must_use]
    pub fn monochrome_default() -> Self {
        Self {
            name: "Standard-Monochrome".to_string(),
            monochrome: true,
            layer_styles: BTreeMap::new(),
            color_styles: BTreeMap::new(),
        }
    }

    /// Resolves plotted `(rgb, lineweight_mm)` for `layer` given its native `default_rgb` and
    /// `default_weight_mm`.
    ///
    /// Lookup precedence: `layer_styles` -> `color_styles` -> monochrome/native defaults.
    #[must_use]
    pub fn resolve_layer(
        &self,
        layer: DrawingLayer,
        default_rgb: [u8; 3],
        default_weight_mm: f64,
    ) -> ([u8; 3], f64) {
        let pen = self
            .layer_styles
            .get(&layer)
            .or_else(|| self.color_styles.get(&default_rgb))
            .copied();

        let weight = pen
            .map(|p| p.lineweight_mm)
            .filter(|w| w.is_finite() && *w > 0.0)
            .unwrap_or(default_weight_mm);

        let rgb = if let Some(override_rgb) = pen.and_then(|p| p.color_rgb) {
            override_rgb
        } else if self.monochrome {
            [0, 0, 0]
        } else {
            default_rgb
        };

        (rgb, weight)
    }

    /// Validates that all configured pen lineweights are finite and positive.
    pub fn validate(&self) -> Result<(), DrawError> {
        for (layer, pen) in &self.layer_styles {
            if !pen.lineweight_mm.is_finite() || pen.lineweight_mm <= 0.0 {
                return Err(DrawError::Export(format!(
                    "plot style '{}' layer {} has invalid lineweight_mm {}",
                    self.name,
                    layer.as_str(),
                    pen.lineweight_mm
                )));
            }
        }
        for (rgb, pen) in &self.color_styles {
            if !pen.lineweight_mm.is_finite() || pen.lineweight_mm <= 0.0 {
                return Err(DrawError::Export(format!(
                    "plot style '{}' color {:?} has invalid lineweight_mm {}",
                    self.name, rgb, pen.lineweight_mm
                )));
            }
        }
        Ok(())
    }
}

/// External reference (XREF) underlay attached to a [`crate::annotations::DrawingSheet`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XrefSheet {
    /// Logical reference name displayed on the sheet.
    pub name: String,
    /// Relative or canonical path to the referenced drawing file.
    pub path: String,
    /// Hex-encoded BLAKE3 digest of the referenced content for change detection.
    pub content_blake3: String,
    /// Sheet placement offset `[x_mm, y_mm]` in millimetres.
    pub offset_mm: [f64; 2],
    /// Uniform scale factor applied to the referenced sheet geometry.
    pub scale: f64,
    /// Optional closed clip boundary polygon in sheet coordinates (`mm`).
    pub clip_polygon: Vec<[f64; 2]>,
    /// Whether the external reference is currently loaded and active.
    pub loaded: bool,
}

impl XrefSheet {
    /// Validates coordinates, scale, name, and clip polygon finiteness.
    pub fn validate(&self) -> Result<(), DrawError> {
        if self.name.trim().is_empty() {
            return Err(DrawError::Export(
                "external reference name must not be empty".to_string(),
            ));
        }
        if !self.offset_mm[0].is_finite() || !self.offset_mm[1].is_finite() {
            return Err(DrawError::Export(format!(
                "external reference '{}' has non-finite offset_mm",
                self.name
            )));
        }
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return Err(DrawError::Export(format!(
                "external reference '{}' scale must be finite and positive, got {}",
                self.name, self.scale
            )));
        }
        for (idx, pt) in self.clip_polygon.iter().enumerate() {
            if !pt[0].is_finite() || !pt[1].is_finite() {
                return Err(DrawError::Export(format!(
                    "external reference '{}' clip_polygon[{idx}] has non-finite coordinates",
                    self.name
                )));
            }
        }
        Ok(())
    }

    /// Loads this external reference from disk using [`crate::xref::load_xref_from_path`],
    /// updating `content_blake3` and `loaded` status from the resolved attachment.
    pub fn load_from_disk(&mut self) -> Result<crate::xref::XrefAttachment, DrawError> {
        let mut att = crate::xref::XrefAttachment::from_xref_sheet(self);
        crate::xref::load_xref_from_path(&mut att)?;
        self.loaded = att.status == crate::xref::XrefStatus::Loaded;
        if let Some(ref hash) = att.content_hash {
            self.content_blake3 = hash.clone();
        }
        Ok(att)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annotations::{
        ChainDimension, DrawingSheet, MultiLeader, OrdinateAxis, OrdinateDimension, PartMetadata,
        SheetSize, TextAlignment, TextNote,
    };
    use crate::export_pdfa::export_sheet_pdfa2b;
    use crate::export_svg::export_sheet_svg;
    use crate::view::ProjectionStandard;

    #[test]
    fn notes_leaders_ordinate_chain_ctb_and_xref_render_to_svg_and_pdfa2b() -> Result<(), DrawError>
    {
        let mut sheet = DrawingSheet::new(
            SheetSize::A3,
            ProjectionStandard::AsmeThirdAngle,
            PartMetadata::default(),
        );

        sheet.text_notes.push(TextNote {
            position_mm: [40.0, 220.0],
            lines: vec![
                "NOTES:".to_string(),
                "1. BREAK ALL SHARP EDGES 0.5 MAX.".to_string(),
                "2. ANODIZE BLACK PER MIL-A-8625.".to_string(),
            ],
            height_mm: 3.0,
            rotation_deg: 0.0,
            alignment: TextAlignment::Left,
        });

        sheet.text_notes.push(TextNote {
            position_mm: [360.0, 150.0],
            lines: vec!["ROTATED CALLOUT".to_string()],
            height_mm: 2.5,
            rotation_deg: 90.0,
            alignment: TextAlignment::Center,
        });

        sheet.multi_leaders.push(MultiLeader {
            arrow_point_mm: [120.0, 140.0],
            elbow_mm: [145.0, 165.0],
            landing_mm: [165.0, 165.0],
            note_lines: vec!["4X M6x1.0 THRU".to_string(), "CSK 90 DEG".to_string()],
            text_height_mm: 2.6,
        });

        sheet.ordinate_dimensions.push(OrdinateDimension {
            datum_origin_mm: [60.0, 80.0],
            feature_point_mm: [105.0, 80.0],
            leader_end_mm: [105.0, 62.0],
            axis: OrdinateAxis::X,
            label_override: None,
        });

        sheet.chain_dimensions.push(ChainDimension {
            points_mm: vec![[60.0, 100.0], [85.0, 100.0], [125.0, 100.0]],
            offset_mm: 15.0,
            horizontal: true,
            text_height_mm: 2.5,
        });

        let mut ctb = CtbPlotStyle::monochrome_default();
        ctb.layer_styles
            .insert(DrawingLayer::Visible, CtbPenStyle::new(0.50, None));
        sheet.plot_style = Some(ctb);

        sheet.xrefs.push(XrefSheet {
            name: "SITE-PLAN".to_string(),
            path: "refs/site_plan.dxf".to_string(),
            content_blake3: "deadbeef0123456789abcdef".to_string(),
            offset_mm: [200.0, 90.0],
            scale: 1.0,
            clip_polygon: vec![[200.0, 90.0], [300.0, 90.0], [300.0, 170.0], [200.0, 170.0]],
            loaded: true,
        });

        let svg = export_sheet_svg(&sheet)?;
        assert!(svg.contains("1. BREAK ALL SHARP EDGES 0.5 MAX."));
        assert!(svg.contains("ROTATED CALLOUT"));
        assert!(svg.contains("transform=\"rotate(-90"));
        assert!(svg.contains("4X M6x1.0 THRU"));
        assert!(svg.contains(">45</text>"));
        assert!(svg.contains(">25</text>"));
        assert!(svg.contains(">40</text>"));
        assert!(svg.contains("XREF: SITE-PLAN"));
        // Monochrome CTB applied: Visible layer gets black stroke #000000 and 0.5mm width.
        assert!(
            svg.contains("id=\"VISIBLE\" fill=\"none\" stroke=\"#000000\" stroke-width=\"0.5\"")
        );

        let pdf = export_sheet_pdfa2b(&sheet)?;
        assert!(pdf.starts_with(b"%PDF-1.7\n"));
        assert!(pdf.len() > 2000);
        // Deterministic export check.
        let pdf2 = export_sheet_pdfa2b(&sheet)?;
        assert_eq!(pdf, pdf2);

        Ok(())
    }
}
