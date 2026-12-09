//! Associative dimensions, CNC hole tables, ISO 6410-1 cosmetic threads, BOM balloons,
//! revision clouds/tables, ECO triangles, and shop drawing sheet management.

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_4, PI};

use cadr::brep::{BrepModel, EvolutionHistory};
use calibr_model::EntityAnchor;
use serde::{Deserialize, Serialize};

use crate::anchor::{DrawingAnchor, ResolvedAnchor2d, resolve_anchor};
use crate::error::DrawError;
use crate::gdt::{DatumTargetCallout, FeatureControlFrame};
use crate::iso286::{FitClass, lookup_iso286_fit};
use crate::sheet::{CtbPlotStyle, XrefSheet};
use crate::util::{canon_f64, canon_pt2};
use crate::view::{DrawingCurve, DrawingLayer, ProjectedView, ProjectionStandard, ViewCurve2d};
use crate::xref::DraftingEntity;

/// Dimension measurement mode evaluated from persistent drawing anchors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DimensionKind {
    /// Horizontal projected distance `|x2 - x1|` in model units.
    LinearHorizontal,
    /// Vertical projected distance `|y2 - y1|` in model units.
    LinearVertical,
    /// True projected in-plane distance between two anchors in model units.
    Aligned,
    /// Circular or cylindrical fillet/feature radius (`R...`).
    Radius,
    /// Circular or cylindrical bore/boss diameter (`Ø...`).
    Diameter,
    /// Included angle in degrees between two anchor directions.
    Angular,
}

/// Associative dimension driven strictly by PTN [`DrawingAnchor`] handles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssociativeDimension {
    /// Unique dimension identifier on the owning [`DrawingSheet`].
    pub id: u32,
    /// Measurement kind.
    pub kind: DimensionKind,
    /// Primary persistent anchor.
    pub primary: DrawingAnchor,
    /// Secondary persistent anchor (required for linear, aligned, and angular dimensions).
    pub secondary: Option<DrawingAnchor>,
    /// Signed offset in sheet millimeters placing the dimension line or leader elbow.
    pub offset_mm: f64,
    /// Optional ISO 286 `(hole, shaft)` fit classes applied to `Diameter` callouts.
    pub iso286_fit: Option<(FitClass, FitClass)>,
    /// Last resolved nominal dimension magnitude (`None` prior to evaluation).
    pub resolved_value: Option<f64>,
    /// Shop dimension callout text formatted by [`Self::update_dimension`].
    pub callout_text: String,
}

impl AssociativeDimension {
    /// Re-evaluates [`Self::resolved_value`] and [`Self::callout_text`] against `model` and
    /// `history` within `view`, failing cleanly if any anchor is dangling.
    pub fn update_dimension(
        &mut self,
        model: &BrepModel,
        history: &[EvolutionHistory],
        view: &ProjectedView,
    ) -> Result<(), DrawError> {
        let _ = self.resolve_with_graphic(model, history, view)?;
        Ok(())
    }

    pub(crate) fn resolve_with_graphic(
        &mut self,
        model: &BrepModel,
        history: &[EvolutionHistory],
        view: &ProjectedView,
    ) -> Result<ResolvedDimGraphic, DrawError> {
        if !self.offset_mm.is_finite() {
            return Err(DrawError::InvalidDimension(format!(
                "dimension {} has non-finite offset_mm",
                self.id
            )));
        }
        let r1 = resolve_anchor(&self.primary, model, history, view)?;
        let scale = view.scale;

        let (val, text, graphic) = match self.kind {
            DimensionKind::LinearHorizontal => {
                let r2 = resolve_secondary_same_view(
                    self.id,
                    self.secondary.as_ref(),
                    model,
                    history,
                    view,
                )?;
                let dx_sheet = (r2.point_2d[0] - r1.point_2d[0]).abs();
                let val = canon_f64(dx_sheet / scale);
                let text = fmt_dim_value(val);
                let y_dim = if self.offset_mm >= 0.0 {
                    r1.point_2d[1].max(r2.point_2d[1]) + self.offset_mm
                } else {
                    r1.point_2d[1].min(r2.point_2d[1]) + self.offset_mm
                };
                let g = build_linear_graphic(
                    r1.point_2d,
                    r2.point_2d,
                    [r1.point_2d[0], y_dim],
                    [r2.point_2d[0], y_dim],
                    &text,
                );
                (val, text, g)
            }
            DimensionKind::LinearVertical => {
                let r2 = resolve_secondary_same_view(
                    self.id,
                    self.secondary.as_ref(),
                    model,
                    history,
                    view,
                )?;
                let dy_sheet = (r2.point_2d[1] - r1.point_2d[1]).abs();
                let val = canon_f64(dy_sheet / scale);
                let text = fmt_dim_value(val);
                let x_dim = if self.offset_mm >= 0.0 {
                    r1.point_2d[0].max(r2.point_2d[0]) + self.offset_mm
                } else {
                    r1.point_2d[0].min(r2.point_2d[0]) + self.offset_mm
                };
                let g = build_linear_graphic(
                    r1.point_2d,
                    r2.point_2d,
                    [x_dim, r1.point_2d[1]],
                    [x_dim, r2.point_2d[1]],
                    &text,
                );
                (val, text, g)
            }
            DimensionKind::Aligned => {
                let r2 = resolve_secondary_same_view(
                    self.id,
                    self.secondary.as_ref(),
                    model,
                    history,
                    view,
                )?;
                let dx = r2.point_2d[0] - r1.point_2d[0];
                let dy = r2.point_2d[1] - r1.point_2d[1];
                let dist_sheet = dx.hypot(dy);
                let val = canon_f64(dist_sheet / scale);
                let text = fmt_dim_value(val);
                let (nx, ny) = if dist_sheet > 1e-9 {
                    (-dy / dist_sheet, dx / dist_sheet)
                } else {
                    (0.0, 1.0)
                };
                let d1 = [
                    r1.point_2d[0] + self.offset_mm * nx,
                    r1.point_2d[1] + self.offset_mm * ny,
                ];
                let d2 = [
                    r2.point_2d[0] + self.offset_mm * nx,
                    r2.point_2d[1] + self.offset_mm * ny,
                ];
                let g = build_linear_graphic(r1.point_2d, r2.point_2d, d1, d2, &text);
                (val, text, g)
            }
            DimensionKind::Radius => {
                let radius = r1.radius_mm.ok_or_else(|| {
                    DrawError::InvalidDimension(format!(
                        "radius dimension {} target resolved without radius_mm",
                        self.id
                    ))
                })?;
                let text = format!("R{}", fmt_dim_value(radius));
                let g = build_leader_graphic(r1.point_2d, radius * scale, self.offset_mm, &text);
                (canon_f64(radius), text, g)
            }
            DimensionKind::Diameter => {
                let radius = r1.radius_mm.ok_or_else(|| {
                    DrawError::InvalidDimension(format!(
                        "diameter dimension {} target resolved without radius_mm",
                        self.id
                    ))
                })?;
                let dia = 2.0 * radius;
                let text = if let Some((hole, shaft)) = &self.iso286_fit {
                    lookup_iso286_fit(dia, hole, shaft)?.format_callout()
                } else {
                    format!("Ø{}", fmt_dim_value(dia))
                };
                let g = build_leader_graphic(r1.point_2d, radius * scale, self.offset_mm, &text);
                (canon_f64(dia), text, g)
            }
            DimensionKind::Angular => {
                let r2 = resolve_secondary_same_view(
                    self.id,
                    self.secondary.as_ref(),
                    model,
                    history,
                    view,
                )?;
                let d1 = r1.direction_2d.ok_or_else(|| {
                    DrawError::InvalidDimension(format!(
                        "angular dimension {} primary anchor lacks 2D direction",
                        self.id
                    ))
                })?;
                let d2 = r2.direction_2d.ok_or_else(|| {
                    DrawError::InvalidDimension(format!(
                        "angular dimension {} secondary anchor lacks 2D direction",
                        self.id
                    ))
                })?;
                let dot = (d1[0] * d2[0] + d1[1] * d2[1]).clamp(-1.0, 1.0);
                let deg = dot.acos().to_degrees();
                let text = format!("{}°", fmt_dim_value(deg));
                let g = build_leader_graphic(r1.point_2d, 0.0, self.offset_mm, &text);
                (canon_f64(deg), text, g)
            }
        };

        if !val.is_finite() {
            return Err(DrawError::InvalidDimension(format!(
                "dimension {} evaluated to non-finite value {val}",
                self.id
            )));
        }
        self.resolved_value = Some(val);
        self.callout_text = text;
        Ok(graphic)
    }
}

fn resolve_secondary_same_view(
    dim_id: u32,
    secondary: Option<&DrawingAnchor>,
    model: &BrepModel,
    history: &[EvolutionHistory],
    view: &ProjectedView,
) -> Result<ResolvedAnchor2d, DrawError> {
    let sec = secondary.ok_or_else(|| {
        DrawError::InvalidDimension(format!(
            "dimension {dim_id} requires a secondary DrawingAnchor"
        ))
    })?;
    resolve_anchor(sec, model, history, view)
}

/// Single evaluated row in a CNC coordinate hole table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HoleTableEntry {
    /// Alphanumeric hole tag identifier (for example `"A1"`, `"B1"`).
    pub tag: String,
    /// X center coordinate relative to datum origin in model millimeters.
    pub x_mm: f64,
    /// Y center coordinate relative to datum origin in model millimeters.
    pub y_mm: f64,
    /// Nominal hole diameter in model millimeters.
    pub diameter_mm: f64,
    /// Shop drill/tap callout string.
    pub callout: String,
}

/// Associative hole table binding datum origin and persistent hole anchors inside a view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HoleTable {
    /// Identifier of the owning [`ProjectedView`].
    pub view_id: u32,
    /// Datum `(0, 0)` reference point in sheet millimeter coordinates.
    pub datum_origin_2d: [f64; 2],
    /// Hole specification tuples `(tag, anchor, callout)`.
    pub specs: Vec<(String, DrawingAnchor, String)>,
    /// Evaluated hole table rows populated by [`build_hole_table`].
    pub entries: Vec<HoleTableEntry>,
    /// Top-left corner `[x_mm, y_mm]` for table placement on the drawing sheet.
    pub table_origin_mm: [f64; 2],
}

/// Builds associative CNC [`HoleTableEntry`] rows from `(tag, anchor, callout)` tuples relative
/// to `datum_origin_2d` in `view`.
pub fn build_hole_table(
    datum_origin_2d: [f64; 2],
    holes: &[(String, DrawingAnchor, String)],
    model: &BrepModel,
    history: &[EvolutionHistory],
    view: &ProjectedView,
) -> Result<Vec<HoleTableEntry>, DrawError> {
    if !datum_origin_2d[0].is_finite() || !datum_origin_2d[1].is_finite() {
        return Err(DrawError::InvalidDimension(
            "hole table datum_origin_2d must be finite".to_string(),
        ));
    }
    let mut entries = Vec::with_capacity(holes.len());
    for (tag, anchor, callout) in holes {
        let resolved = resolve_anchor(anchor, model, history, view)?;
        let radius = resolved.radius_mm.ok_or_else(|| {
            DrawError::InvalidDimension(format!(
                "hole table entry `{tag}` anchor lacks circular/cylindrical radius"
            ))
        })?;
        entries.push(HoleTableEntry {
            tag: tag.clone(),
            x_mm: canon_f64((resolved.point_2d[0] - datum_origin_2d[0]) / view.scale),
            y_mm: canon_f64((resolved.point_2d[1] - datum_origin_2d[1]) / view.scale),
            diameter_mm: canon_f64(2.0 * radius),
            callout: callout.clone(),
        });
    }
    Ok(entries)
}

/// Side classification for ISO 6410-1 cosmetic thread representations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ThreadSide {
    /// Internal tapped thread drawn with thin 270-degree major arc around minor bore.
    Internal,
    /// External shaft thread drawn with thin 270-degree minor root arc inside major circle.
    External,
}

/// ISO 6410-1 associative cosmetic thread callout and 270-degree thin-arc geometry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CosmeticThread {
    /// Persistent anchor attached to the cylindrical thread barrel or circular end edge.
    pub anchor: DrawingAnchor,
    /// Standardized thread callout (for example `"M8x1.25-6H"`).
    pub callout: String,
    /// Nominal thread major diameter in millimeters (`> 0`).
    pub nominal_diameter_mm: f64,
    /// Thread pitch in millimeters (`> 0`).
    pub pitch_mm: f64,
    /// Internal bore vs external shaft thread representation.
    pub side: ThreadSide,
}

impl CosmeticThread {
    /// Generates ISO 6410-1 270-degree (`1.5 * PI`) thin-arc curves (or parallel thin lines in side
    /// views) positioned at the resolved anchor sheet coordinates for `view`.
    pub fn to_drawing_curves(
        &self,
        model: &BrepModel,
        history: &[EvolutionHistory],
        view: &ProjectedView,
    ) -> Result<Vec<DrawingCurve>, DrawError> {
        let (curves, _) = self.to_drawing_curves_with_resolved(model, history, view)?;
        Ok(curves)
    }

    pub(crate) fn to_drawing_curves_with_resolved(
        &self,
        model: &BrepModel,
        history: &[EvolutionHistory],
        view: &ProjectedView,
    ) -> Result<(Vec<DrawingCurve>, ResolvedAnchor2d), DrawError> {
        if !self.nominal_diameter_mm.is_finite()
            || !self.pitch_mm.is_finite()
            || self.nominal_diameter_mm <= 0.0
            || self.pitch_mm <= 0.0
            || self.pitch_mm >= self.nominal_diameter_mm
        {
            return Err(DrawError::InvalidDimension(format!(
                "cosmetic thread `{}` requires valid positive diameter and pitch < diameter",
                self.callout
            )));
        }

        let resolved = resolve_anchor(&self.anchor, model, history, view)?;
        let anchor_radius = resolved.radius_mm.unwrap_or(0.5 * self.nominal_diameter_mm);
        let cos_radius_model = match self.side {
            ThreadSide::Internal => {
                let nominal_r = 0.5 * self.nominal_diameter_mm;
                if nominal_r > anchor_radius + 0.05 {
                    nominal_r
                } else {
                    nominal_r + 0.541_3 * self.pitch_mm
                }
            }
            ThreadSide::External => (0.5 * self.nominal_diameter_mm - 0.541_3 * self.pitch_mm)
                .max(0.25 * self.nominal_diameter_mm),
        };
        let r_sheet = cos_radius_model * view.scale;

        let curves = if let Some(dir_2d) = resolved.direction_2d {
            // Side view: draw thin parallel thread crest/root lines offset along normal to axis.
            let perp = [-dir_2d[1], dir_2d[0]];
            let half_len = (0.5 * self.nominal_diameter_mm).max(4.0) * view.scale;
            let mut out = Vec::with_capacity(2);
            for sign in [-1.0_f64, 1.0_f64] {
                let off_x = sign * r_sheet * perp[0];
                let off_y = sign * r_sheet * perp[1];
                out.push(DrawingCurve {
                    layer: DrawingLayer::Dim,
                    curve: ViewCurve2d::Line {
                        a: [
                            canon_f64(resolved.point_2d[0] + off_x - half_len * dir_2d[0]),
                            canon_f64(resolved.point_2d[1] + off_y - half_len * dir_2d[1]),
                        ],
                        b: [
                            canon_f64(resolved.point_2d[0] + off_x + half_len * dir_2d[0]),
                            canon_f64(resolved.point_2d[1] + off_y + half_len * dir_2d[1]),
                        ],
                    },
                    source_edge: None,
                });
            }
            out
        } else {
            // End view: emit standard ISO 6410-1 three-quarter (270-degree) thin arc.
            vec![DrawingCurve {
                layer: DrawingLayer::Dim,
                curve: ViewCurve2d::Arc {
                    center: resolved.point_2d,
                    radius: canon_f64(r_sheet),
                    start_angle: FRAC_PI_4,
                    sweep: 1.5 * PI,
                },
                source_edge: None,
            }]
        };
        Ok((curves, resolved))
    }
}

/// Engineering change history row in the sheet revision table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevisionRow {
    /// Revision code (for example `"A"`, `"B"`, `"01"`).
    pub rev: String,
    /// Change summary description.
    pub description: String,
    /// Engineer author name or initials.
    pub author: String,
    /// Release or change ISO date string.
    pub date: String,
}

/// Circular scalloped revision cloud marking modified regions on a drawing sheet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RevisionCloud {
    /// Cloud center `[x_mm, y_mm]` in sheet coordinates.
    pub center_mm: [f64; 2],
    /// Cloud radius in sheet millimeters (`> 0`).
    pub radius_mm: f64,
    /// Revision identifier associated with this cloud.
    pub rev: String,
}

/// Equilateral Engineering Change Order (ECO) delta triangle marker on a drawing sheet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EcoTriangle {
    /// Marker center `[x_mm, y_mm]` in sheet coordinates.
    pub pos_mm: [f64; 2],
    /// Revision identifier displayed inside the triangle.
    pub rev: String,
}

/// Bill-of-Materials item balloon with leader anchored to an entity in a view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BomBalloon {
    /// Sequential BOM item find number.
    pub item_no: u32,
    /// Part number string.
    pub part_number: String,
    /// Bill-of-Materials quantity.
    pub qty: u32,
    /// Persistent topological attachment point in the view.
    pub anchor: DrawingAnchor,
    /// Balloon circle center `[x_mm, y_mm]` in sheet coordinates.
    pub elbow_mm: [f64; 2],
}

/// Single row in a structured Bill-of-Materials table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BomTableRow {
    /// Sequential item find number.
    pub item_no: u32,
    /// Engineering part number.
    pub part_number: String,
    /// Component description.
    pub description: String,
    /// Material specification.
    pub material: String,
    /// Required assembly quantity.
    pub qty: u32,
}

/// Structured Bill-of-Materials table placed on a [`DrawingSheet`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BomTable {
    /// Top-left corner `[x_mm, y_mm]` for table placement in sheet coordinates.
    pub origin_mm: [f64; 2],
    /// Ordered Bill-of-Materials rows.
    pub rows: Vec<BomTableRow>,
}

/// Weld joint geometry classification per ISO 2553 / AWS A2.4.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum WeldKind {
    /// Triangular fillet weld.
    Fillet,
    /// Symmetric V-groove weld.
    Groove,
    /// Single-bevel half-V weld.
    Bevel,
    /// Plug or slot weld.
    Plug,
}

/// Placement side of a weld relative to the leader arrow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum WeldSide {
    /// Weld on the arrow side (symbol drawn below the reference line).
    ArrowSide,
    /// Weld on the other side (symbol drawn above the reference line).
    OtherSide,
    /// Symmetric weld on both arrow and other sides.
    BothSides,
}

/// ISO 2553 / AWS A2.4 weld callout symbol placed on a [`DrawingSheet`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeldSymbol {
    /// Weld joint geometry kind.
    pub kind: WeldKind,
    /// Arrow side, other side, or both sides of the reference line.
    pub side: WeldSide,
    /// Nominal weld leg or throat size in millimetres (`> 0`).
    pub size_mm: f64,
    /// Optional weld bead length in millimetres (`> 0`).
    pub length_mm: Option<f64>,
    /// Draws an all-around circle at the leader/reference junction when `true`.
    pub all_around: bool,
    /// Leader arrow tip `[x_mm, y_mm]` touching the weld joint in sheet coordinates.
    pub leader_target_mm: [f64; 2],
    /// Elbow `[x_mm, y_mm]` where the leader meets the horizontal reference line.
    pub reference_origin_mm: [f64; 2],
    /// Optional welding process or specification note displayed in the tail fork.
    pub tail_note: Option<String>,
}

/// ISO 1302 surface texture lay direction designation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum LayDirection {
    /// Parallel to the plane of projection (`=`).
    Parallel,
    /// Perpendicular to the plane of projection (`⊥`).
    Perpendicular,
    /// Crossed in two oblique directions (`X`).
    Crossed,
    /// Multi-directional (`M`).
    Multidirectional,
    /// Approximately circular relative to center (`C`).
    Circular,
    /// Approximately radial relative to center (`R`).
    Radial,
    /// Particulate, non-directional, or protuberant (`P`).
    Particulate,
}

impl LayDirection {
    /// Returns the standardized ISO 1302 single-character lay symbol.
    #[inline]
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Parallel => "=",
            Self::Perpendicular => "⊥",
            Self::Crossed => "X",
            Self::Multidirectional => "M",
            Self::Circular => "C",
            Self::Radial => "R",
            Self::Particulate => "P",
        }
    }
}

/// ISO 1302 surface finish / roughness callout placed on a [`DrawingSheet`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceFinishCallout {
    /// Checkmark tip position `[x_mm, y_mm]` touching the target surface in sheet coordinates.
    pub pos_mm: [f64; 2],
    /// Arithmetic mean roughness `Ra` in micrometres (`> 0`).
    pub ra_um: f64,
    /// Optional ISO 1302 surface lay direction symbol.
    pub lay: Option<LayDirection>,
    /// Optional machining stock allowance in millimetres (`>= 0`).
    pub machining_allowance_mm: Option<f64>,
    /// Draws the closed material-removal-required bar when `true`.
    pub removal_required: bool,
}

/// Horizontal text alignment for multi-line [`TextNote`] annotations.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum TextAlignment {
    /// Left-aligned to the anchor point.
    #[default]
    Left,
    /// Horizontally centered on the anchor point.
    Center,
    /// Right-aligned to the anchor point.
    Right,
}

/// Multi-line engineering text note placed on a [`DrawingSheet`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextNote {
    /// Anchor position `[x_mm, y_mm]` in sheet coordinates.
    pub position_mm: [f64; 2],
    /// Ordered text lines rendered top-to-bottom from `position_mm`.
    pub lines: Vec<String>,
    /// Character height in millimetres.
    pub height_mm: f64,
    /// Counter-clockwise text baseline rotation in degrees.
    pub rotation_deg: f64,
    /// Horizontal alignment relative to `position_mm`.
    pub alignment: TextAlignment,
}

/// Multi-line leader callout with arrowhead, elbow, horizontal landing, and note lines.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiLeader {
    /// Arrow tip coordinates `[x_mm, y_mm]` pointing to the target feature.
    pub arrow_point_mm: [f64; 2],
    /// Leader elbow bend coordinates `[x_mm, y_mm]`.
    pub elbow_mm: [f64; 2],
    /// Horizontal landing end coordinates `[x_mm, y_mm]` where note lines attach.
    pub landing_mm: [f64; 2],
    /// Ordered note lines placed adjacent to `landing_mm`.
    pub note_lines: Vec<String>,
    /// Character height in millimetres.
    pub text_height_mm: f64,
}

/// Measurement axis for an [`OrdinateDimension`].
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum OrdinateAxis {
    /// Measures horizontal X offset `feature_point_mm[0] - datum_origin_mm[0]`.
    #[default]
    X,
    /// Measures vertical Y offset `feature_point_mm[1] - datum_origin_mm[1]`.
    Y,
}

/// Ordinate dimension reporting a feature coordinate relative to a sheet datum origin.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrdinateDimension {
    /// Datum origin `[x_mm, y_mm]` from which the coordinate is measured.
    pub datum_origin_mm: [f64; 2],
    /// Feature point `[x_mm, y_mm]` being measured.
    pub feature_point_mm: [f64; 2],
    /// Leader end coordinates `[x_mm, y_mm]` where the coordinate value is placed.
    pub leader_end_mm: [f64; 2],
    /// Coordinate axis measured by this ordinate dimension.
    pub axis: OrdinateAxis,
    /// Optional explicit text override replacing the computed coordinate value.
    pub label_override: Option<String>,
}

/// Consecutive end-to-end linear chain dimension sharing a common dimension line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChainDimension {
    /// Ordered feature points `[x_mm, y_mm]` (requires at least 2 points).
    pub points_mm: Vec<[f64; 2]>,
    /// Signed offset of the shared dimension line in millimetres perpendicular to the chain axis.
    pub offset_mm: f64,
    /// When `true`, measures horizontal X spans; when `false`, measures vertical Y spans.
    pub horizontal: bool,
    /// Character height in millimetres.
    pub text_height_mm: f64,
}

/// GD&T feature control frame annotation placed on a [`DrawingSheet`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GdtAnnotation {
    /// Identifier of the owning [`ProjectedView`] used to resolve `frame.target`.
    pub view_id: u32,
    /// Bottom-left corner `[x_mm, y_mm]` of the frame rectangle in sheet coordinates.
    pub box_origin_mm: [f64; 2],
    /// Validated semantic feature control frame.
    pub frame: FeatureControlFrame,
    /// Optional persistent topological anchor binding this annotation to a 3D B-Rep entity.
    #[serde(default)]
    pub topo_anchor: Option<EntityAnchor>,
}

/// Standard ISO and ASME drafting sheet sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SheetSize {
    /// ISO A4 landscape (`297 x 210 mm`).
    A4,
    /// ISO A3 landscape (`420 x 297 mm`).
    A3,
    /// ISO A2 landscape (`594 x 420 mm`).
    A2,
    /// ISO A1 landscape (`841 x 594 mm`).
    A1,
    /// ISO A0 landscape (`1189 x 841 mm`).
    A0,
    /// ASME/ANSI A landscape (`279.4 x 215.9 mm`).
    AnsiA,
    /// ASME/ANSI B landscape (`431.8 x 279.4 mm`).
    AnsiB,
    /// ASME/ANSI C landscape (`558.8 x 431.8 mm`).
    AnsiC,
    /// ASME/ANSI D landscape (`863.6 x 558.8 mm`).
    AnsiD,
}

impl SheetSize {
    /// Returns `[width_mm, height_mm]` in landscape orientation.
    #[inline]
    pub const fn dimensions_mm(self) -> [f64; 2] {
        match self {
            Self::A4 => [297.0, 210.0],
            Self::A3 => [420.0, 297.0],
            Self::A2 => [594.0, 420.0],
            Self::A1 => [841.0, 594.0],
            Self::A0 => [1189.0, 841.0],
            Self::AnsiA => [279.4, 215.9],
            Self::AnsiB => [431.8, 279.4],
            Self::AnsiC => [558.8, 431.8],
            Self::AnsiD => [863.6, 558.8],
        }
    }

    /// Returns the short sheet format designation for title blocks.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::A4 => "A4",
            Self::A3 => "A3",
            Self::A2 => "A2",
            Self::A1 => "A1",
            Self::A0 => "A0",
            Self::AnsiA => "ANSI A",
            Self::AnsiB => "ANSI B",
            Self::AnsiC => "ANSI C",
            Self::AnsiD => "ANSI D",
        }
    }
}

/// Title-block part and manufacturing metadata displayed on a [`DrawingSheet`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartMetadata {
    /// Engineering part number.
    pub part_number: String,
    /// Drawing title description.
    pub title: String,
    /// Raw stock material specification.
    pub material: String,
    /// Surface finish / coating note.
    pub finish: String,
    /// Drafter name or initials.
    pub drawn_by: String,
    /// Approver/checker name or initials.
    pub checked_by: String,
    /// Primary drawing scale string (for example `"1:1"`).
    pub scale_label: String,
    /// Dimensional units note (for example `"MM"`).
    pub units_label: String,
}

impl Default for PartMetadata {
    fn default() -> Self {
        Self {
            part_number: "CAL-0001".to_string(),
            title: "UNTITLED PART".to_string(),
            material: "AL 6061-T6".to_string(),
            finish: "AS MACHINED".to_string(),
            drawn_by: "CALIBR".to_string(),
            checked_by: "QA".to_string(),
            scale_label: "1:1".to_string(),
            units_label: "MM".to_string(),
        }
    }
}

/// Cached resolved annotation sheet geometry populated by [`DrawingSheet::update_all_annotations`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ResolvedDimGraphic {
    /// Line segments in sheet coordinates (`extension lines + dimension line`).
    pub lines: Vec<([f64; 2], [f64; 2])>,
    /// Label anchor position `[x_mm, y_mm]` in sheet coordinates.
    pub label_pos_mm: [f64; 2],
    /// Rendered callout string.
    pub text: String,
}

/// Cached resolved sheet overlay geometry for exporters.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ResolvedSheetCache {
    /// Dimension graphics keyed by [`AssociativeDimension::id`].
    pub dims: BTreeMap<u32, ResolvedDimGraphic>,
    /// Generated ISO 6410-1 cosmetic thread curves and callout text locations in sheet coords.
    pub threads: Vec<(Vec<DrawingCurve>, [f64; 2], String)>,
    /// Resolved target points `[x_mm, y_mm]` for each GD&T frame in sheet order.
    pub gdt_targets: Vec<[f64; 2]>,
    /// Resolved attachment points `[x_mm, y_mm]` for each BOM balloon in sheet order.
    pub balloon_targets: Vec<[f64; 2]>,
}

/// Complete shop-ready 2D manufacturing drawing sheet combining projected views, associative
/// annotations, tolerances, revision history, and title-block metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct DrawingSheet {
    /// Physical sheet dimensions.
    pub size: SheetSize,
    /// Projection convention reflected in orthographic views and title-block symbol.
    pub projection_standard: ProjectionStandard,
    /// Title-block engineering metadata.
    pub metadata: PartMetadata,
    /// Ordered projected views placed on the sheet.
    pub views: Vec<ProjectedView>,
    /// Associative linear, radial, diameter, ISO 286, and angular dimensions.
    pub dimensions: Vec<AssociativeDimension>,
    /// CNC coordinate hole tables.
    pub hole_tables: Vec<HoleTable>,
    /// ISO 6410-1 cosmetic thread annotations.
    pub cosmetic_threads: Vec<CosmeticThread>,
    /// Semantic GD&T feature control frame annotations.
    pub gdt_frames: Vec<GdtAnnotation>,
    /// ISO/ASME circular datum target callouts.
    pub datum_targets: Vec<DatumTargetCallout>,
    /// Bill-of-Materials balloons with persistent anchor leaders.
    pub bom_balloons: Vec<BomBalloon>,
    /// Structured Bill-of-Materials tables.
    pub bom_tables: Vec<BomTable>,
    /// ISO 2553 / AWS A2.4 weld callout symbols.
    pub weld_symbols: Vec<WeldSymbol>,
    /// ISO 1302 surface finish / roughness callouts.
    pub surface_finishes: Vec<SurfaceFinishCallout>,
    /// Engineering revision table rows.
    pub revisions: Vec<RevisionRow>,
    /// Revision highlight clouds.
    pub revision_clouds: Vec<RevisionCloud>,
    /// Engineering Change Order revision delta triangles.
    pub eco_triangles: Vec<EcoTriangle>,
    /// Multi-line engineering text notes.
    pub text_notes: Vec<TextNote>,
    /// Multi-line leader callouts.
    pub multi_leaders: Vec<MultiLeader>,
    /// Datum-referenced ordinate dimensions.
    pub ordinate_dimensions: Vec<OrdinateDimension>,
    /// Consecutive end-to-end chain dimensions.
    pub chain_dimensions: Vec<ChainDimension>,
    /// Optional color/layer plot style table applied during SVG and PDF/A-2b export.
    pub plot_style: Option<CtbPlotStyle>,
    /// External reference underlay sheets attached to this drawing.
    pub xrefs: Vec<XrefSheet>,
    /// Cached resolved annotation geometry refreshed by [`Self::update_all_annotations`].
    pub resolved_cache: ResolvedSheetCache,
}

impl DrawingSheet {
    /// Creates an empty [`DrawingSheet`] with `size`, `projection_standard`, and `metadata`.
    pub fn new(
        size: SheetSize,
        projection_standard: ProjectionStandard,
        metadata: PartMetadata,
    ) -> Self {
        Self {
            size,
            projection_standard,
            metadata,
            views: Vec::new(),
            dimensions: Vec::new(),
            hole_tables: Vec::new(),
            cosmetic_threads: Vec::new(),
            gdt_frames: Vec::new(),
            datum_targets: Vec::new(),
            bom_balloons: Vec::new(),
            bom_tables: Vec::new(),
            weld_symbols: Vec::new(),
            surface_finishes: Vec::new(),
            revisions: Vec::new(),
            revision_clouds: Vec::new(),
            eco_triangles: Vec::new(),
            text_notes: Vec::new(),
            multi_leaders: Vec::new(),
            ordinate_dimensions: Vec::new(),
            chain_dimensions: Vec::new(),
            plot_style: None,
            xrefs: Vec::new(),
            resolved_cache: ResolvedSheetCache::default(),
        }
    }

    /// Appends a [`ProjectedView`] to the sheet.
    pub fn add_view(&mut self, view: ProjectedView) {
        self.views.push(view);
    }

    /// Looks up a projected view by its identifier.
    pub fn view_by_id(&self, id: u32) -> Option<&ProjectedView> {
        self.views.iter().find(|v| v.id == id)
    }

    /// Looks up a mutable projected view by its identifier.
    pub fn view_by_id_mut(&mut self, id: u32) -> Option<&mut ProjectedView> {
        self.views.iter_mut().find(|v| v.id == id)
    }

    /// Replaces the geometry of an existing view sharing `updated.id`, or appends it if absent.
    pub fn upsert_view(&mut self, updated: ProjectedView) {
        if let Some(slot) = self.view_by_id_mut(updated.id) {
            *slot = updated;
        } else {
            self.views.push(updated);
        }
    }

    /// Re-evaluates every associative dimension, hole table, cosmetic thread, GD&T frame,
    /// datum target, and BOM balloon on this sheet strictly against `model` and `history`.
    ///
    /// Fails immediately with [`DrawError::DanglingAnchor`] or [`DrawError::InvalidGdt`] on any
    /// deleted, missing-history, or semantically invalid annotation.
    pub fn update_all_annotations(
        &mut self,
        model: &BrepModel,
        history: &[EvolutionHistory],
    ) -> Result<(), DrawError> {
        let mut new_cache = ResolvedSheetCache::default();

        for dim in &mut self.dimensions {
            let view = find_view(&self.views, dim.primary.view_id)?;
            let g = dim.resolve_with_graphic(model, history, view)?;
            new_cache.dims.insert(dim.id, g);
        }

        for ht in &mut self.hole_tables {
            let view = find_view(&self.views, ht.view_id)?;
            ht.entries = build_hole_table(ht.datum_origin_2d, &ht.specs, model, history, view)?;
        }

        for thread in &self.cosmetic_threads {
            let view = find_view(&self.views, thread.anchor.view_id)?;
            let (curves, resolved) =
                thread.to_drawing_curves_with_resolved(model, history, view)?;
            let offset = resolved
                .radius_mm
                .unwrap_or(0.5 * thread.nominal_diameter_mm)
                * view.scale
                + 4.0;
            let text_pos = [resolved.point_2d[0] + offset, resolved.point_2d[1] + offset];
            new_cache
                .threads
                .push((curves, text_pos, thread.callout.clone()));
        }

        for gdt in &self.gdt_frames {
            gdt.frame.validate()?;
            let view = find_view(&self.views, gdt.view_id)?;
            let target_anchor = gdt
                .topo_anchor
                .as_ref()
                .unwrap_or(&gdt.frame.target)
                .clone();
            let d_anchor = DrawingAnchor::new(gdt.view_id, target_anchor);
            let resolved = resolve_anchor(&d_anchor, model, history, view)?;
            new_cache.gdt_targets.push(resolved.point_2d);
        }

        for balloon in &self.bom_balloons {
            if !balloon.elbow_mm[0].is_finite() || !balloon.elbow_mm[1].is_finite() {
                return Err(DrawError::InvalidDimension(format!(
                    "BOM balloon item {} has non-finite elbow_mm",
                    balloon.item_no
                )));
            }
            let view = find_view(&self.views, balloon.anchor.view_id)?;
            let resolved = resolve_anchor(&balloon.anchor, model, history, view)?;
            new_cache.balloon_targets.push(resolved.point_2d);
        }

        for dt in &mut self.datum_targets {
            dt.validate()?;
            if let Some(entity_anchor) = &dt.topo_anchor {
                let view = select_datum_target_view(&self.views, dt.target_point_mm)?;
                let d_anchor = DrawingAnchor::new(view.id, entity_anchor.clone());
                let resolved = resolve_anchor(&d_anchor, model, history, view)?;
                dt.target_point_mm = resolved.point_2d;
            }
        }

        self.resolved_cache = new_cache;
        Ok(())
    }

    pub(crate) fn collect_sheet_overlay(&self) -> Result<SheetOverlay, DrawError> {
        let [w, h] = self.size.dimensions_mm();
        let margin = 10.0_f64;
        let mut curves = Vec::new();
        let mut texts = Vec::new();
        let mut styled_texts = Vec::new();

        if let Some(style) = &self.plot_style {
            style.validate()?;
        }

        append_rect_outline(&mut curves, DrawingLayer::Border, 0.0, 0.0, w, h);
        append_rect_outline(
            &mut curves,
            DrawingLayer::Border,
            margin,
            margin,
            w - margin,
            h - margin,
        );

        append_title_block(
            &mut curves,
            &mut texts,
            w,
            margin,
            self.size,
            self.projection_standard,
            &self.metadata,
        );

        if !self.revisions.is_empty() {
            append_revision_table(&mut curves, &mut texts, w, h, margin, &self.revisions);
        }

        for ht in &self.hole_tables {
            if !ht.entries.is_empty() {
                append_hole_table(&mut curves, &mut texts, ht);
            }
        }

        for v in &self.views {
            if !v.name.is_empty() {
                let cx = v.origin_sheet_mm[0] + 0.5 * (v.bounds_2d.0[0] + v.bounds_2d.1[0]);
                let by = v.origin_sheet_mm[1] + v.bounds_2d.0[1] - 4.5;
                let caption = if (v.scale - 1.0).abs() <= 1e-6 {
                    v.name.clone()
                } else {
                    format!("{} ({}:1)", v.name, fmt_dim_value(v.scale))
                };
                texts.push(SheetText {
                    layer: DrawingLayer::Text,
                    pos: [canon_f64(cx), canon_f64(by)],
                    height_mm: 2.8,
                    align_center: true,
                    text: caption,
                });
            }
        }

        for dim in &self.dimensions {
            if let Some(g) = self.resolved_cache.dims.get(&dim.id) {
                for &(a, b) in &g.lines {
                    curves.push(DrawingCurve {
                        layer: DrawingLayer::Dim,
                        curve: ViewCurve2d::Line { a, b },
                        source_edge: None,
                    });
                }
                if !g.text.is_empty() {
                    texts.push(SheetText {
                        layer: DrawingLayer::Text,
                        pos: g.label_pos_mm,
                        height_mm: 2.6,
                        align_center: true,
                        text: g.text.clone(),
                    });
                }
            }
        }

        for (t_curves, t_pos, callout) in &self.resolved_cache.threads {
            curves.extend(t_curves.iter().cloned());
            if !callout.is_empty() {
                texts.push(SheetText {
                    layer: DrawingLayer::Text,
                    pos: *t_pos,
                    height_mm: 2.5,
                    align_center: false,
                    text: callout.clone(),
                });
            }
        }

        for (idx, gdt) in self.gdt_frames.iter().enumerate() {
            append_gdt_annotation(
                &mut curves,
                &mut texts,
                gdt,
                self.resolved_cache.gdt_targets.get(idx).copied(),
            )?;
        }

        for (idx, balloon) in self.bom_balloons.iter().enumerate() {
            append_bom_balloon(
                &mut curves,
                &mut texts,
                balloon,
                self.resolved_cache.balloon_targets.get(idx).copied(),
            );
        }

        for cloud in &self.revision_clouds {
            append_revision_cloud(&mut curves, &mut texts, cloud)?;
        }

        for eco in &self.eco_triangles {
            append_eco_triangle(&mut curves, &mut texts, eco);
        }

        for bom in &self.bom_tables {
            if !bom.rows.is_empty() {
                append_bom_table(&mut curves, &mut texts, bom)?;
            }
        }

        for weld in &self.weld_symbols {
            append_weld_symbol(&mut curves, &mut texts, weld)?;
        }

        for finish in &self.surface_finishes {
            append_surface_finish(&mut curves, &mut texts, finish)?;
        }

        for note in &self.text_notes {
            append_text_note(&mut styled_texts, note)?;
        }

        for leader in &self.multi_leaders {
            append_multi_leader(&mut curves, &mut styled_texts, leader)?;
        }

        for ord in &self.ordinate_dimensions {
            append_ordinate_dimension(&mut curves, &mut styled_texts, ord)?;
        }

        for chain in &self.chain_dimensions {
            append_chain_dimension(&mut curves, &mut styled_texts, chain)?;
        }

        for dt in &self.datum_targets {
            append_datum_target_callout(&mut curves, &mut texts, dt)?;
        }

        for xref in &self.xrefs {
            append_xref_sheet(&mut curves, &mut styled_texts, xref)?;
        }

        Ok(SheetOverlay {
            curves,
            texts,
            styled_texts,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SheetText {
    pub(crate) layer: DrawingLayer,
    pub(crate) pos: [f64; 2],
    pub(crate) height_mm: f64,
    pub(crate) align_center: bool,
    pub(crate) text: String,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StyledSheetText {
    pub(crate) layer: DrawingLayer,
    pub(crate) pos: [f64; 2],
    pub(crate) height_mm: f64,
    pub(crate) rotation_deg: f64,
    pub(crate) alignment: TextAlignment,
    pub(crate) text: String,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct SheetOverlay {
    pub(crate) curves: Vec<DrawingCurve>,
    pub(crate) texts: Vec<SheetText>,
    pub(crate) styled_texts: Vec<StyledSheetText>,
}

fn push_sheet_line(curves: &mut Vec<DrawingCurve>, layer: DrawingLayer, a: [f64; 2], b: [f64; 2]) {
    curves.push(DrawingCurve {
        layer,
        curve: ViewCurve2d::Line {
            a: canon_pt2(a),
            b: canon_pt2(b),
        },
        source_edge: None,
    });
}

fn append_rect_outline(
    curves: &mut Vec<DrawingCurve>,
    layer: DrawingLayer,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
) {
    push_sheet_line(curves, layer, [x0, y0], [x1, y0]);
    push_sheet_line(curves, layer, [x1, y0], [x1, y1]);
    push_sheet_line(curves, layer, [x1, y1], [x0, y1]);
    push_sheet_line(curves, layer, [x0, y1], [x0, y0]);
}

fn append_title_block(
    curves: &mut Vec<DrawingCurve>,
    texts: &mut Vec<SheetText>,
    sheet_w: f64,
    margin: f64,
    size: SheetSize,
    standard: ProjectionStandard,
    meta: &PartMetadata,
) {
    let tb_w = 140.0_f64.min(sheet_w - 2.0 * margin);
    let tb_h = 36.0_f64;
    let x1 = sheet_w - margin;
    let x0 = x1 - tb_w;
    let y0 = margin;
    let y1 = y0 + tb_h;

    append_rect_outline(curves, DrawingLayer::Border, x0, y0, x1, y1);
    let row1_y = y0 + 12.0;
    let row2_y = y0 + 24.0;
    push_sheet_line(curves, DrawingLayer::Border, [x0, row1_y], [x1, row1_y]);
    push_sheet_line(curves, DrawingLayer::Border, [x0, row2_y], [x1, row2_y]);

    let col_mid = x0 + 0.55 * tb_w;
    let col_proj = x0 + 0.25 * tb_w;
    push_sheet_line(curves, DrawingLayer::Border, [col_mid, y0], [col_mid, y1]);
    push_sheet_line(
        curves,
        DrawingLayer::Border,
        [col_proj, y0],
        [col_proj, row1_y],
    );

    let mut add_text = |x: f64, y: f64, h_mm: f64, center: bool, s: String| {
        texts.push(SheetText {
            layer: DrawingLayer::Text,
            pos: [canon_f64(x), canon_f64(y)],
            height_mm: h_mm,
            align_center: center,
            text: s,
        });
    };

    add_text(x0 + 2.0, row2_y + 7.5, 2.0, false, "TITLE".to_string());
    add_text(x0 + 2.0, row2_y + 2.5, 3.0, false, meta.title.clone());
    add_text(
        col_mid + 2.0,
        row2_y + 7.5,
        2.0,
        false,
        "PART NO.".to_string(),
    );
    add_text(
        col_mid + 2.0,
        row2_y + 2.5,
        2.8,
        false,
        meta.part_number.clone(),
    );

    add_text(
        x0 + 2.0,
        row1_y + 7.5,
        2.0,
        false,
        format!("MATERIAL: {}", meta.material),
    );
    add_text(
        x0 + 2.0,
        row1_y + 2.5,
        2.0,
        false,
        format!("FINISH: {}", meta.finish),
    );
    add_text(
        col_mid + 2.0,
        row1_y + 7.5,
        2.0,
        false,
        format!("DRAWN: {}  CHK: {}", meta.drawn_by, meta.checked_by),
    );
    add_text(
        col_mid + 2.0,
        row1_y + 2.5,
        2.0,
        false,
        format!(
            "SCALE: {}  UNITS: {}  SIZE: {}",
            meta.scale_label,
            meta.units_label,
            size.label()
        ),
    );

    add_text(
        col_proj + 2.0,
        y0 + 5.0,
        2.0,
        false,
        match standard {
            ProjectionStandard::IsoFirstAngle => "ISO 1ST ANGLE".to_string(),
            ProjectionStandard::AsmeThirdAngle => "ASME 3RD ANGLE".to_string(),
        },
    );
    add_text(
        col_mid + 2.0,
        y0 + 5.0,
        2.0,
        false,
        "PROPRIETARY MANUFACTURING RELEASE".to_string(),
    );

    // Draw standard projection angle cone + concentric circles inside bottom-left cell.
    let sym_cx = 0.5 * (x0 + col_proj);
    let sym_cy = 0.5 * (y0 + row1_y);
    let (circle_cx, cone_cx) = match standard {
        ProjectionStandard::AsmeThirdAngle => (sym_cx - 6.0, sym_cx + 6.0),
        ProjectionStandard::IsoFirstAngle => (sym_cx + 6.0, sym_cx - 6.0),
    };
    curves.push(DrawingCurve {
        layer: DrawingLayer::Border,
        curve: ViewCurve2d::Circle {
            center: [canon_f64(circle_cx), canon_f64(sym_cy)],
            radius: 1.6,
        },
        source_edge: None,
    });
    curves.push(DrawingCurve {
        layer: DrawingLayer::Border,
        curve: ViewCurve2d::Circle {
            center: [canon_f64(circle_cx), canon_f64(sym_cy)],
            radius: 3.2,
        },
        source_edge: None,
    });
    let cw = 3.2_f64;
    push_sheet_line(
        curves,
        DrawingLayer::Border,
        [cone_cx - cw, sym_cy - 1.6],
        [cone_cx - cw, sym_cy + 1.6],
    );
    push_sheet_line(
        curves,
        DrawingLayer::Border,
        [cone_cx + cw, sym_cy - 3.2],
        [cone_cx + cw, sym_cy + 3.2],
    );
    push_sheet_line(
        curves,
        DrawingLayer::Border,
        [cone_cx - cw, sym_cy - 1.6],
        [cone_cx + cw, sym_cy - 3.2],
    );
    push_sheet_line(
        curves,
        DrawingLayer::Border,
        [cone_cx - cw, sym_cy + 1.6],
        [cone_cx + cw, sym_cy + 3.2],
    );
    push_sheet_line(
        curves,
        DrawingLayer::Center,
        [sym_cx - 11.5, sym_cy],
        [sym_cx + 11.5, sym_cy],
    );
    push_sheet_line(
        curves,
        DrawingLayer::Center,
        [circle_cx, sym_cy - 4.2],
        [circle_cx, sym_cy + 4.2],
    );
}

fn append_revision_table(
    curves: &mut Vec<DrawingCurve>,
    texts: &mut Vec<SheetText>,
    sheet_w: f64,
    sheet_h: f64,
    margin: f64,
    revs: &[RevisionRow],
) {
    let col_widths = [14.0, 56.0, 26.0, 24.0];
    let total_w: f64 = col_widths.iter().sum();
    let row_h = 6.0_f64;
    let total_h = row_h * ((revs.len() + 1) as f64);
    let x1 = sheet_w - margin;
    let x0 = x1 - total_w;
    let y1 = sheet_h - margin;
    let y0 = y1 - total_h;

    append_rect_outline(curves, DrawingLayer::Border, x0, y0, x1, y1);
    let mut cx = x0;
    for w in &col_widths[..col_widths.len() - 1] {
        cx += w;
        push_sheet_line(curves, DrawingLayer::Border, [cx, y0], [cx, y1]);
    }
    for row_idx in 1..=revs.len() {
        let ry = y1 - row_h * (row_idx as f64);
        push_sheet_line(curves, DrawingLayer::Border, [x0, ry], [x1, ry]);
    }

    let headers = ["REV", "DESCRIPTION", "AUTHOR", "DATE"];
    let mut hx = x0;
    for (&col_w, &h_str) in col_widths.iter().zip(headers.iter()) {
        texts.push(SheetText {
            layer: DrawingLayer::Text,
            pos: [canon_f64(hx + 1.5), canon_f64(y1 - 4.2)],
            height_mm: 2.2,
            align_center: false,
            text: h_str.to_string(),
        });
        hx += col_w;
    }

    for (idx, row) in revs.iter().enumerate() {
        let ty = y1 - row_h * ((idx + 2) as f64) + 1.8;
        let vals = [&row.rev, &row.description, &row.author, &row.date];
        let mut rx = x0;
        for (&col_w, v) in col_widths.iter().zip(vals) {
            texts.push(SheetText {
                layer: DrawingLayer::Text,
                pos: [canon_f64(rx + 1.5), canon_f64(ty)],
                height_mm: 2.0,
                align_center: false,
                text: v.clone(),
            });
            rx += col_w;
        }
    }
}

fn append_hole_table(curves: &mut Vec<DrawingCurve>, texts: &mut Vec<SheetText>, ht: &HoleTable) {
    let col_widths = [14.0, 18.0, 18.0, 18.0, 38.0];
    let total_w: f64 = col_widths.iter().sum();
    let row_h = 6.0_f64;
    let total_h = row_h * ((ht.entries.len() + 1) as f64);
    let x0 = ht.table_origin_mm[0];
    let y1 = ht.table_origin_mm[1];
    let x1 = x0 + total_w;
    let y0 = y1 - total_h;

    append_rect_outline(curves, DrawingLayer::Border, x0, y0, x1, y1);
    let mut cx = x0;
    for w in &col_widths[..col_widths.len() - 1] {
        cx += w;
        push_sheet_line(curves, DrawingLayer::Border, [cx, y0], [cx, y1]);
    }
    for row_idx in 1..=ht.entries.len() {
        let ry = y1 - row_h * (row_idx as f64);
        push_sheet_line(curves, DrawingLayer::Border, [x0, ry], [x1, ry]);
    }

    let headers = ["TAG", "X (mm)", "Y (mm)", "DIA", "CALLOUT"];
    let mut hx = x0;
    for (&col_w, &h_str) in col_widths.iter().zip(headers.iter()) {
        texts.push(SheetText {
            layer: DrawingLayer::Text,
            pos: [canon_f64(hx + 1.5), canon_f64(y1 - 4.2)],
            height_mm: 2.1,
            align_center: false,
            text: h_str.to_string(),
        });
        hx += col_w;
    }

    for (idx, entry) in ht.entries.iter().enumerate() {
        let ty = y1 - row_h * ((idx + 2) as f64) + 1.8;
        let vals = [
            entry.tag.clone(),
            format!("{:.2}", entry.x_mm),
            format!("{:.2}", entry.y_mm),
            format!("Ø{}", fmt_dim_value(entry.diameter_mm)),
            entry.callout.clone(),
        ];
        let mut rx = x0;
        for (&col_w, v) in col_widths.iter().zip(vals) {
            texts.push(SheetText {
                layer: DrawingLayer::Text,
                pos: [canon_f64(rx + 1.5), canon_f64(ty)],
                height_mm: 2.0,
                align_center: false,
                text: v,
            });
            rx += col_w;
        }
    }
}

fn append_gdt_annotation(
    curves: &mut Vec<DrawingCurve>,
    texts: &mut Vec<SheetText>,
    gdt: &GdtAnnotation,
    target_opt: Option<[f64; 2]>,
) -> Result<(), DrawError> {
    gdt.frame.validate()?;
    let box_h = 6.5_f64;
    let [x0, y0] = gdt.box_origin_mm;
    let sym_w = 7.0_f64;

    let mut tol_label = String::new();
    if gdt.frame.diameter_zone {
        tol_label.push('Ø');
    }
    tol_label.push_str(&fmt_dim_value(gdt.frame.tolerance_mm));
    if let Some(m) = gdt.frame.modifier {
        tol_label.push_str(&m.format_symbol());
    }

    let mut widths = Vec::with_capacity(2 + gdt.frame.datums.len());
    widths.push(sym_w);
    widths.push(((tol_label.chars().count() as f64) * 2.1 + 4.0).max(12.0));
    let mut labels = Vec::with_capacity(2 + gdt.frame.datums.len());
    labels.push(gdt.frame.characteristic.symbol().to_string());
    labels.push(tol_label);
    for d in &gdt.frame.datums {
        let dl = d.format_compartment();
        widths.push(((dl.chars().count() as f64) * 2.1 + 3.5).max(7.0));
        labels.push(dl);
    }

    let total_w: f64 = widths.iter().sum();
    let x1 = x0 + total_w;
    let y1 = y0 + box_h;
    append_rect_outline(curves, DrawingLayer::Gdt, x0, y0, x1, y1);

    let n_comp = widths.len();
    let mut cx = x0;
    for (idx, (w, text)) in widths.into_iter().zip(labels).enumerate() {
        texts.push(SheetText {
            layer: DrawingLayer::Text,
            pos: [canon_f64(cx + 0.5 * w), canon_f64(y0 + 2.1)],
            height_mm: 2.6,
            align_center: true,
            text,
        });
        cx += w;
        if idx + 1 < n_comp {
            push_sheet_line(curves, DrawingLayer::Gdt, [cx, y0], [cx, y1]);
        }
    }

    if let Some(target) = target_opt {
        let start = if target[0] < x0 {
            [x0, 0.5 * (y0 + y1)]
        } else {
            [x1, 0.5 * (y0 + y1)]
        };
        push_sheet_line(curves, DrawingLayer::Gdt, start, target);
    }

    Ok(())
}

fn append_datum_target_callout(
    curves: &mut Vec<DrawingCurve>,
    texts: &mut Vec<SheetText>,
    callout: &DatumTargetCallout,
) -> Result<(), DrawError> {
    callout.validate()?;
    let [cx, cy] = callout.origin_mm;
    let r = callout.radius_mm;
    let [tx, ty] = callout.target_point_mm;
    let cross = (r * 0.35).max(1.2);

    curves.push(DrawingCurve {
        layer: DrawingLayer::Gdt,
        curve: ViewCurve2d::Circle {
            center: [canon_f64(cx), canon_f64(cy)],
            radius: canon_f64(r),
        },
        source_edge: None,
    });
    push_sheet_line(curves, DrawingLayer::Gdt, [cx - r, cy], [cx + r, cy]);

    if let Some(dia) = callout.target_area_diameter_mm {
        texts.push(SheetText {
            layer: DrawingLayer::Text,
            pos: [canon_f64(cx), canon_f64(cy + 0.35 * r)],
            height_mm: 2.2,
            align_center: true,
            text: format!("Ø{}", fmt_dim_value(dia)),
        });
    }
    texts.push(SheetText {
        layer: DrawingLayer::Text,
        pos: [canon_f64(cx), canon_f64(cy - 0.55 * r)],
        height_mm: 2.4,
        align_center: true,
        text: callout.datum_label.trim().to_string(),
    });

    let dx = tx - cx;
    let dy = ty - cy;
    let dist = dx.hypot(dy);
    let start = if dist > r {
        [cx + r * dx / dist, cy + r * dy / dist]
    } else {
        [cx, cy]
    };
    push_sheet_line(curves, DrawingLayer::Gdt, start, [tx, ty]);
    push_sheet_line(
        curves,
        DrawingLayer::Gdt,
        [tx - cross, ty - cross],
        [tx + cross, ty + cross],
    );
    push_sheet_line(
        curves,
        DrawingLayer::Gdt,
        [tx - cross, ty + cross],
        [tx + cross, ty - cross],
    );
    Ok(())
}

fn append_bom_balloon(
    curves: &mut Vec<DrawingCurve>,
    texts: &mut Vec<SheetText>,
    balloon: &BomBalloon,
    target_opt: Option<[f64; 2]>,
) {
    let r = 4.5_f64;
    let center = canon_pt2(balloon.elbow_mm);
    curves.push(DrawingCurve {
        layer: DrawingLayer::Dim,
        curve: ViewCurve2d::Circle { center, radius: r },
        source_edge: None,
    });
    texts.push(SheetText {
        layer: DrawingLayer::Text,
        pos: [center[0], canon_f64(center[1] - 1.1)],
        height_mm: 2.8,
        align_center: true,
        text: format!("{}", balloon.item_no),
    });
    texts.push(SheetText {
        layer: DrawingLayer::Text,
        pos: [canon_f64(center[0] + r + 1.5), canon_f64(center[1] - 1.0)],
        height_mm: 2.0,
        align_center: false,
        text: format!("{} (x{})", balloon.part_number, balloon.qty),
    });
    if let Some(target) = target_opt {
        let dx = center[0] - target[0];
        let dy = center[1] - target[1];
        let dist = dx.hypot(dy);
        if dist > r + 1e-6 {
            let rim = [center[0] - (dx / dist) * r, center[1] - (dy / dist) * r];
            push_sheet_line(curves, DrawingLayer::Dim, target, rim);
        }
    }
}

fn append_revision_cloud(
    curves: &mut Vec<DrawingCurve>,
    texts: &mut Vec<SheetText>,
    cloud: &RevisionCloud,
) -> Result<(), DrawError> {
    if !cloud.center_mm[0].is_finite()
        || !cloud.center_mm[1].is_finite()
        || !cloud.radius_mm.is_finite()
        || cloud.radius_mm <= 0.0
    {
        return Err(DrawError::InvalidDimension(format!(
            "revision cloud `{}` requires finite center and positive radius",
            cloud.rev
        )));
    }
    let n_lobes = 10usize;
    let step = std::f64::consts::TAU / (n_lobes as f64);
    let chord_half = cloud.radius_mm * (0.5 * step).sin();
    let lobe_r = chord_half * 1.15;

    for k in 0..n_lobes {
        let a0 = (k as f64) * step;
        let a1 = ((k + 1) as f64) * step;
        let mid_ang = 0.5 * (a0 + a1);
        let mid_r = cloud.radius_mm * (0.5 * step).cos();
        let lobe_center = [
            canon_f64(cloud.center_mm[0] + mid_r * mid_ang.cos()),
            canon_f64(cloud.center_mm[1] + mid_r * mid_ang.sin()),
        ];
        let start_ang = mid_ang - std::f64::consts::FRAC_PI_2;
        curves.push(DrawingCurve {
            layer: DrawingLayer::Gdt,
            curve: ViewCurve2d::Arc {
                center: lobe_center,
                radius: canon_f64(lobe_r),
                start_angle: canon_f64(start_ang),
                sweep: PI,
            },
            source_edge: None,
        });
    }

    if !cloud.rev.is_empty() {
        texts.push(SheetText {
            layer: DrawingLayer::Text,
            pos: [
                canon_f64(cloud.center_mm[0] + cloud.radius_mm + 2.0),
                canon_f64(cloud.center_mm[1] + cloud.radius_mm + 1.0),
            ],
            height_mm: 2.4,
            align_center: false,
            text: format!("REV {}", cloud.rev),
        });
    }
    Ok(())
}

fn append_eco_triangle(
    curves: &mut Vec<DrawingCurve>,
    texts: &mut Vec<SheetText>,
    eco: &EcoTriangle,
) {
    let r = 4.5_f64;
    let mut pts = [[0.0_f64; 2]; 3];
    for (idx, pt) in pts.iter_mut().enumerate() {
        let ang = std::f64::consts::FRAC_PI_2 + (idx as f64) * (std::f64::consts::TAU / 3.0);
        *pt = [
            canon_f64(eco.pos_mm[0] + r * ang.cos()),
            canon_f64(eco.pos_mm[1] + r * ang.sin()),
        ];
    }
    for i in 0..3 {
        push_sheet_line(curves, DrawingLayer::Gdt, pts[i], pts[(i + 1) % 3]);
    }
    texts.push(SheetText {
        layer: DrawingLayer::Text,
        pos: [canon_f64(eco.pos_mm[0]), canon_f64(eco.pos_mm[1] - 1.0)],
        height_mm: 2.3,
        align_center: true,
        text: eco.rev.clone(),
    });
}

fn append_bom_table(
    curves: &mut Vec<DrawingCurve>,
    texts: &mut Vec<SheetText>,
    bom: &BomTable,
) -> Result<(), DrawError> {
    if !bom.origin_mm[0].is_finite() || !bom.origin_mm[1].is_finite() {
        return Err(DrawError::InvalidDimension(
            "BOM table origin_mm must be finite".to_string(),
        ));
    }
    let col_widths = [12.0, 32.0, 48.0, 28.0, 14.0];
    let total_w: f64 = col_widths.iter().sum();
    let row_h = 6.0_f64;
    let total_h = row_h * ((bom.rows.len() + 1) as f64);
    let x0 = bom.origin_mm[0];
    let y1 = bom.origin_mm[1];
    let x1 = x0 + total_w;
    let y0 = y1 - total_h;

    append_rect_outline(curves, DrawingLayer::Border, x0, y0, x1, y1);
    let mut cx = x0;
    for w in &col_widths[..col_widths.len() - 1] {
        cx += w;
        push_sheet_line(curves, DrawingLayer::Border, [cx, y0], [cx, y1]);
    }
    for row_idx in 1..=bom.rows.len() {
        let ry = y1 - row_h * (row_idx as f64);
        push_sheet_line(curves, DrawingLayer::Border, [x0, ry], [x1, ry]);
    }

    let headers = ["ITEM", "PART NO.", "DESCRIPTION", "MATERIAL", "QTY"];
    let mut hx = x0;
    for (&col_w, &h_str) in col_widths.iter().zip(headers.iter()) {
        texts.push(SheetText {
            layer: DrawingLayer::Text,
            pos: [canon_f64(hx + 1.5), canon_f64(y1 - 4.2)],
            height_mm: 2.1,
            align_center: false,
            text: h_str.to_string(),
        });
        hx += col_w;
    }

    for (idx, row) in bom.rows.iter().enumerate() {
        let ty = y1 - row_h * ((idx + 2) as f64) + 1.8;
        let vals = [
            row.item_no.to_string(),
            row.part_number.clone(),
            row.description.clone(),
            row.material.clone(),
            row.qty.to_string(),
        ];
        let mut rx = x0;
        for (&col_w, v) in col_widths.iter().zip(vals) {
            texts.push(SheetText {
                layer: DrawingLayer::Text,
                pos: [canon_f64(rx + 1.5), canon_f64(ty)],
                height_mm: 2.0,
                align_center: false,
                text: v,
            });
            rx += col_w;
        }
    }
    Ok(())
}

fn append_weld_symbol(
    curves: &mut Vec<DrawingCurve>,
    texts: &mut Vec<SheetText>,
    weld: &WeldSymbol,
) -> Result<(), DrawError> {
    if !weld.leader_target_mm[0].is_finite()
        || !weld.leader_target_mm[1].is_finite()
        || !weld.reference_origin_mm[0].is_finite()
        || !weld.reference_origin_mm[1].is_finite()
        || !weld.size_mm.is_finite()
        || weld.size_mm <= 0.0
    {
        return Err(DrawError::InvalidDimension(
            "weld symbol requires finite coordinates and positive size_mm".to_string(),
        ));
    }
    if let Some(len) = weld.length_mm
        && (!len.is_finite() || len <= 0.0)
    {
        return Err(DrawError::InvalidDimension(
            "weld symbol length_mm must be finite and positive".to_string(),
        ));
    }

    let tgt = weld.leader_target_mm;
    let elbow = weld.reference_origin_mm;
    let ref_len = 22.0_f64;
    let ref_end = [elbow[0] + ref_len, elbow[1]];

    // Leader line + horizontal reference line.
    push_sheet_line(curves, DrawingLayer::Dim, tgt, elbow);
    push_sheet_line(curves, DrawingLayer::Dim, elbow, ref_end);

    // Arrowhead at leader_target_mm.
    let dx = elbow[0] - tgt[0];
    let dy = elbow[1] - tgt[1];
    let dist = dx.hypot(dy);
    if dist > 1e-6 {
        let ux = dx / dist;
        let uy = dy / dist;
        let px = -uy;
        let py = ux;
        let a_len = 2.6_f64;
        let a_half = 0.9_f64;
        let wing_a = [
            tgt[0] + a_len * ux + a_half * px,
            tgt[1] + a_len * uy + a_half * py,
        ];
        let wing_b = [
            tgt[0] + a_len * ux - a_half * px,
            tgt[1] + a_len * uy - a_half * py,
        ];
        push_sheet_line(curves, DrawingLayer::Dim, tgt, wing_a);
        push_sheet_line(curves, DrawingLayer::Dim, tgt, wing_b);
    }

    // All-around circle at leader/reference elbow.
    if weld.all_around {
        curves.push(DrawingCurve {
            layer: DrawingLayer::Dim,
            curve: ViewCurve2d::Circle {
                center: canon_pt2(elbow),
                radius: 1.6,
            },
            source_edge: None,
        });
    }

    // Weld geometric glyph on arrow side (-1), other side (+1), or both.
    let sides: &[f64] = match weld.side {
        WeldSide::ArrowSide => &[-1.0],
        WeldSide::OtherSide => &[1.0],
        WeldSide::BothSides => &[-1.0, 1.0],
    };
    let sym_x = elbow[0] + 10.0;
    let sym_h = 3.5_f64;
    for &sign in sides {
        let y0 = elbow[1];
        let y1 = elbow[1] + sign * sym_h;
        match weld.kind {
            WeldKind::Fillet => {
                // Right triangle: vertical leg at sym_x, hypotenuse to sym_x + sym_h.
                push_sheet_line(curves, DrawingLayer::Dim, [sym_x, y0], [sym_x, y1]);
                push_sheet_line(curves, DrawingLayer::Dim, [sym_x, y1], [sym_x + sym_h, y0]);
            }
            WeldKind::Groove => {
                // Symmetric V-groove centered at sym_x + 0.5*sym_h.
                let cx = sym_x + 0.5 * sym_h;
                push_sheet_line(curves, DrawingLayer::Dim, [cx, y0], [cx - 0.6 * sym_h, y1]);
                push_sheet_line(curves, DrawingLayer::Dim, [cx, y0], [cx + 0.6 * sym_h, y1]);
            }
            WeldKind::Bevel => {
                // Half-V bevel: vertical leg + angled leg.
                push_sheet_line(curves, DrawingLayer::Dim, [sym_x, y0], [sym_x, y1]);
                push_sheet_line(curves, DrawingLayer::Dim, [sym_x, y0], [sym_x + sym_h, y1]);
            }
            WeldKind::Plug => {
                // Open plug/slot rectangle.
                let w = 4.0_f64;
                push_sheet_line(curves, DrawingLayer::Dim, [sym_x, y0], [sym_x, y1]);
                push_sheet_line(curves, DrawingLayer::Dim, [sym_x, y1], [sym_x + w, y1]);
                push_sheet_line(curves, DrawingLayer::Dim, [sym_x + w, y1], [sym_x + w, y0]);
            }
        }
        let size_str = fmt_dim_value(weld.size_mm);
        let text_y = if sign > 0.0 {
            y0 + 1.0
        } else {
            y0 - sym_h + 0.4
        };
        texts.push(SheetText {
            layer: DrawingLayer::Text,
            pos: [canon_f64(sym_x - 4.5), canon_f64(text_y)],
            height_mm: 2.2,
            align_center: false,
            text: size_str,
        });
        if let Some(len_mm) = weld.length_mm {
            texts.push(SheetText {
                layer: DrawingLayer::Text,
                pos: [canon_f64(sym_x + 5.2), canon_f64(text_y)],
                height_mm: 2.2,
                align_center: false,
                text: fmt_dim_value(len_mm),
            });
        }
    }

    if let Some(note) = &weld.tail_note
        && !note.is_empty()
    {
        push_sheet_line(
            curves,
            DrawingLayer::Dim,
            ref_end,
            [ref_end[0] + 3.0, ref_end[1] + 2.5],
        );
        push_sheet_line(
            curves,
            DrawingLayer::Dim,
            ref_end,
            [ref_end[0] + 3.0, ref_end[1] - 2.5],
        );
        texts.push(SheetText {
            layer: DrawingLayer::Text,
            pos: [canon_f64(ref_end[0] + 3.5), canon_f64(ref_end[1] - 1.0)],
            height_mm: 2.0,
            align_center: false,
            text: note.clone(),
        });
    }
    Ok(())
}

fn append_surface_finish(
    curves: &mut Vec<DrawingCurve>,
    texts: &mut Vec<SheetText>,
    finish: &SurfaceFinishCallout,
) -> Result<(), DrawError> {
    if !finish.pos_mm[0].is_finite()
        || !finish.pos_mm[1].is_finite()
        || !finish.ra_um.is_finite()
        || finish.ra_um <= 0.0
    {
        return Err(DrawError::InvalidDimension(
            "surface finish callout requires finite pos_mm and positive ra_um".to_string(),
        ));
    }
    if let Some(allow) = finish.machining_allowance_mm
        && (!allow.is_finite() || allow < 0.0)
    {
        return Err(DrawError::InvalidDimension(
            "surface finish machining_allowance_mm must be finite and non-negative".to_string(),
        ));
    }

    let [x, y] = finish.pos_mm;
    let left_top = [x - 2.5, y + 4.33];
    let right_mid = [x + 2.5, y + 4.33];
    let right_top = [x + 5.0, y + 8.66];
    let shelf_end = [x + 15.0, y + 8.66];

    // ISO 1302 60-degree checkmark + horizontal shelf.
    push_sheet_line(curves, DrawingLayer::Gdt, [x, y], left_top);
    push_sheet_line(curves, DrawingLayer::Gdt, [x, y], right_top);
    push_sheet_line(curves, DrawingLayer::Gdt, right_top, shelf_end);
    if finish.removal_required {
        push_sheet_line(curves, DrawingLayer::Gdt, left_top, right_mid);
    }

    // Roughness Ra label above horizontal shelf.
    texts.push(SheetText {
        layer: DrawingLayer::Text,
        pos: [canon_f64(x + 5.5), canon_f64(y + 9.4)],
        height_mm: 2.2,
        align_center: false,
        text: format!("Ra {}", fmt_dim_value(finish.ra_um)),
    });

    // Optional lay direction symbol below the right leg.
    if let Some(lay) = finish.lay {
        texts.push(SheetText {
            layer: DrawingLayer::Text,
            pos: [canon_f64(x + 6.0), canon_f64(y + 1.8)],
            height_mm: 2.2,
            align_center: false,
            text: lay.symbol().to_string(),
        });
    }

    // Optional machining stock allowance left of the checkmark tip.
    if let Some(allow) = finish.machining_allowance_mm {
        texts.push(SheetText {
            layer: DrawingLayer::Text,
            pos: [canon_f64(x - 6.0), canon_f64(y + 1.2)],
            height_mm: 2.0,
            align_center: false,
            text: fmt_dim_value(allow),
        });
    }
    Ok(())
}

fn append_text_note(
    styled_texts: &mut Vec<StyledSheetText>,
    note: &TextNote,
) -> Result<(), DrawError> {
    if !note.position_mm[0].is_finite()
        || !note.position_mm[1].is_finite()
        || !note.height_mm.is_finite()
        || note.height_mm <= 0.0
        || !note.rotation_deg.is_finite()
    {
        return Err(DrawError::InvalidDimension(
            "text note position, height_mm, and rotation_deg must be finite with height_mm > 0"
                .to_string(),
        ));
    }
    let rad = note.rotation_deg.to_radians();
    let (sin_r, cos_r) = rad.sin_cos();
    let line_step = 1.4 * note.height_mm;
    // Downward step perpendicular to rotated baseline: (sin_r, -cos_r).
    for (idx, line) in note.lines.iter().enumerate() {
        let offset = (idx as f64) * line_step;
        let pos = [
            canon_f64(note.position_mm[0] + offset * sin_r),
            canon_f64(note.position_mm[1] - offset * cos_r),
        ];
        styled_texts.push(StyledSheetText {
            layer: DrawingLayer::Text,
            pos,
            height_mm: note.height_mm,
            rotation_deg: canon_f64(note.rotation_deg),
            alignment: note.alignment,
            text: line.clone(),
        });
    }
    Ok(())
}

fn append_multi_leader(
    curves: &mut Vec<DrawingCurve>,
    styled_texts: &mut Vec<StyledSheetText>,
    leader: &MultiLeader,
) -> Result<(), DrawError> {
    for (label, pt) in [
        ("arrow_point_mm", leader.arrow_point_mm),
        ("elbow_mm", leader.elbow_mm),
        ("landing_mm", leader.landing_mm),
    ] {
        if !pt[0].is_finite() || !pt[1].is_finite() {
            return Err(DrawError::InvalidDimension(format!(
                "multi-leader {label} has non-finite coordinates"
            )));
        }
    }
    if !leader.text_height_mm.is_finite() || leader.text_height_mm <= 0.0 {
        return Err(DrawError::InvalidDimension(
            "multi-leader text_height_mm must be finite and positive".to_string(),
        ));
    }

    push_sheet_line(
        curves,
        DrawingLayer::Dim,
        leader.arrow_point_mm,
        leader.elbow_mm,
    );
    push_sheet_line(
        curves,
        DrawingLayer::Dim,
        leader.elbow_mm,
        leader.landing_mm,
    );

    // Arrowhead at arrow_point_mm pointing from elbow_mm.
    let dx = leader.elbow_mm[0] - leader.arrow_point_mm[0];
    let dy = leader.elbow_mm[1] - leader.arrow_point_mm[1];
    let len = dx.hypot(dy);
    if len > 1e-6 {
        let ux = dx / len;
        let uy = dy / len;
        let nx = -uy;
        let ny = ux;
        let arrow_len = 2.5_f64.min(0.4 * len);
        let arrow_half_w = 0.7_f64;
        let base = [
            leader.arrow_point_mm[0] + arrow_len * ux,
            leader.arrow_point_mm[1] + arrow_len * uy,
        ];
        let wing_a = [base[0] + arrow_half_w * nx, base[1] + arrow_half_w * ny];
        let wing_b = [base[0] - arrow_half_w * nx, base[1] - arrow_half_w * ny];
        push_sheet_line(curves, DrawingLayer::Dim, leader.arrow_point_mm, wing_a);
        push_sheet_line(curves, DrawingLayer::Dim, leader.arrow_point_mm, wing_b);
        push_sheet_line(curves, DrawingLayer::Dim, wing_a, wing_b);
    }

    let right_side = leader.landing_mm[0] >= leader.elbow_mm[0];
    let alignment = if right_side {
        TextAlignment::Left
    } else {
        TextAlignment::Right
    };
    let text_x = if right_side {
        leader.landing_mm[0] + 1.5
    } else {
        leader.landing_mm[0] - 1.5
    };
    let line_step = 1.4 * leader.text_height_mm;
    for (idx, line) in leader.note_lines.iter().enumerate() {
        let y = leader.landing_mm[1] - (idx as f64) * line_step;
        styled_texts.push(StyledSheetText {
            layer: DrawingLayer::Text,
            pos: [canon_f64(text_x), canon_f64(y)],
            height_mm: leader.text_height_mm,
            rotation_deg: 0.0,
            alignment,
            text: line.clone(),
        });
    }
    Ok(())
}

fn append_ordinate_dimension(
    curves: &mut Vec<DrawingCurve>,
    styled_texts: &mut Vec<StyledSheetText>,
    ord: &OrdinateDimension,
) -> Result<(), DrawError> {
    for (label, pt) in [
        ("datum_origin_mm", ord.datum_origin_mm),
        ("feature_point_mm", ord.feature_point_mm),
        ("leader_end_mm", ord.leader_end_mm),
    ] {
        if !pt[0].is_finite() || !pt[1].is_finite() {
            return Err(DrawError::InvalidDimension(format!(
                "ordinate dimension {label} has non-finite coordinates"
            )));
        }
    }

    let dx = ord.leader_end_mm[0] - ord.feature_point_mm[0];
    let dy = ord.leader_end_mm[1] - ord.feature_point_mm[1];
    let len = dx.hypot(dy);
    if len > 1e-6 {
        let gap = 0.8_f64.min(0.2 * len);
        let start = [
            ord.feature_point_mm[0] + gap * (dx / len),
            ord.feature_point_mm[1] + gap * (dy / len),
        ];
        push_sheet_line(curves, DrawingLayer::Dim, start, ord.leader_end_mm);
    }

    let value = match ord.axis {
        OrdinateAxis::X => ord.feature_point_mm[0] - ord.datum_origin_mm[0],
        OrdinateAxis::Y => ord.feature_point_mm[1] - ord.datum_origin_mm[1],
    };
    let label = ord
        .label_override
        .clone()
        .unwrap_or_else(|| fmt_dim_value(value.abs()));
    let (pos, rotation_deg, alignment) = match ord.axis {
        OrdinateAxis::X => (
            [
                canon_f64(ord.leader_end_mm[0]),
                canon_f64(ord.leader_end_mm[1] + 1.5),
            ],
            90.0,
            TextAlignment::Left,
        ),
        OrdinateAxis::Y => (
            [
                canon_f64(ord.leader_end_mm[0] + 1.5),
                canon_f64(ord.leader_end_mm[1]),
            ],
            0.0,
            TextAlignment::Left,
        ),
    };
    styled_texts.push(StyledSheetText {
        layer: DrawingLayer::Text,
        pos,
        height_mm: 2.5,
        rotation_deg,
        alignment,
        text: label,
    });
    Ok(())
}

fn append_chain_dimension(
    curves: &mut Vec<DrawingCurve>,
    styled_texts: &mut Vec<StyledSheetText>,
    chain: &ChainDimension,
) -> Result<(), DrawError> {
    if chain.points_mm.len() < 2 {
        return Err(DrawError::InvalidDimension(
            "chain dimension requires at least 2 points".to_string(),
        ));
    }
    if !chain.offset_mm.is_finite()
        || !chain.text_height_mm.is_finite()
        || chain.text_height_mm <= 0.0
    {
        return Err(DrawError::InvalidDimension(
            "chain dimension offset_mm and text_height_mm must be finite with text_height_mm > 0"
                .to_string(),
        ));
    }
    for (idx, pt) in chain.points_mm.iter().enumerate() {
        if !pt[0].is_finite() || !pt[1].is_finite() {
            return Err(DrawError::InvalidDimension(format!(
                "chain dimension points_mm[{idx}] has non-finite coordinates"
            )));
        }
    }

    let ref_coord = if chain.horizontal {
        chain.points_mm[0][1] + chain.offset_mm
    } else {
        chain.points_mm[0][0] + chain.offset_mm
    };

    for pair in chain.points_mm.windows(2) {
        let p1 = pair[0];
        let p2 = pair[1];
        let (d1, d2, span) = if chain.horizontal {
            (
                [p1[0], ref_coord],
                [p2[0], ref_coord],
                (p2[0] - p1[0]).abs(),
            )
        } else {
            (
                [ref_coord, p1[1]],
                [ref_coord, p2[1]],
                (p2[1] - p1[1]).abs(),
            )
        };
        let label = fmt_dim_value(span);
        let graphic = build_linear_graphic(p1, p2, d1, d2, &label);
        for &(a, b) in &graphic.lines {
            push_sheet_line(curves, DrawingLayer::Dim, a, b);
        }
        styled_texts.push(StyledSheetText {
            layer: DrawingLayer::Text,
            pos: graphic.label_pos_mm,
            height_mm: chain.text_height_mm,
            rotation_deg: 0.0,
            alignment: TextAlignment::Center,
            text: graphic.text,
        });
    }
    Ok(())
}

fn append_xref_sheet(
    curves: &mut Vec<DrawingCurve>,
    styled_texts: &mut Vec<StyledSheetText>,
    xref: &XrefSheet,
) -> Result<(), DrawError> {
    xref.validate()?;
    if !xref.loaded {
        return Ok(());
    }
    let has_clip = xref.clip_polygon.len() >= 3;
    if has_clip {
        let n = xref.clip_polygon.len();
        for i in 0..n {
            let a = xref.clip_polygon[i];
            let b = xref.clip_polygon[(i + 1) % n];
            push_sheet_line(curves, DrawingLayer::Hidden, a, b);
        }
        let anchor = xref.clip_polygon[0];
        styled_texts.push(StyledSheetText {
            layer: DrawingLayer::Text,
            pos: [canon_f64(anchor[0] + 1.5), canon_f64(anchor[1] + 1.5)],
            height_mm: 2.2,
            rotation_deg: 0.0,
            alignment: TextAlignment::Left,
            text: format!("XREF: {}", xref.name),
        });
    }

    for raw_ent in &xref.entities {
        let mut ent = raw_ent.clone();
        ent.apply_transform(xref.offset_mm, 0.0, xref.scale, "");
        let layer = xref_layer_to_drawing_layer(ent.layer());

        match ent {
            DraftingEntity::Line { start, end, .. } => {
                if has_clip {
                    for (a, b) in clip_segment_to_polygon(start, end, &xref.clip_polygon) {
                        push_sheet_line(curves, layer, a, b);
                    }
                } else {
                    push_sheet_line(curves, layer, start, end);
                }
            }
            DraftingEntity::Circle { center, radius, .. } => {
                if !radius.is_finite() || radius <= 0.0 {
                    continue;
                }
                if has_clip {
                    for c in clip_circle_to_polygon(center, radius, &xref.clip_polygon) {
                        curves.push(DrawingCurve {
                            layer,
                            curve: c,
                            source_edge: None,
                        });
                    }
                } else {
                    curves.push(DrawingCurve {
                        layer,
                        curve: ViewCurve2d::Circle {
                            center: canon_pt2(center),
                            radius: canon_f64(radius),
                        },
                        source_edge: None,
                    });
                }
            }
            DraftingEntity::Arc {
                center,
                radius,
                start_angle_rad,
                sweep_rad,
                ..
            } => {
                if !radius.is_finite() || radius <= 0.0 || !sweep_rad.is_finite() {
                    continue;
                }
                if has_clip {
                    for c in clip_arc_to_polygon(
                        center,
                        radius,
                        start_angle_rad,
                        sweep_rad,
                        &xref.clip_polygon,
                    ) {
                        curves.push(DrawingCurve {
                            layer,
                            curve: c,
                            source_edge: None,
                        });
                    }
                } else {
                    curves.push(DrawingCurve {
                        layer,
                        curve: ViewCurve2d::Arc {
                            center: canon_pt2(center),
                            radius: canon_f64(radius),
                            start_angle: canon_f64(start_angle_rad),
                            sweep: canon_f64(sweep_rad),
                        },
                        source_edge: None,
                    });
                }
            }
            DraftingEntity::Polyline { points, closed, .. } => {
                for pair in points.windows(2) {
                    if has_clip {
                        for (a, b) in clip_segment_to_polygon(pair[0], pair[1], &xref.clip_polygon)
                        {
                            push_sheet_line(curves, layer, a, b);
                        }
                    } else {
                        push_sheet_line(curves, layer, pair[0], pair[1]);
                    }
                }
                if closed
                    && points.len() >= 3
                    && let (Some(&first), Some(&last)) = (points.first(), points.last())
                {
                    if has_clip {
                        for (a, b) in clip_segment_to_polygon(last, first, &xref.clip_polygon) {
                            push_sheet_line(curves, layer, a, b);
                        }
                    } else {
                        push_sheet_line(curves, layer, last, first);
                    }
                }
            }
            DraftingEntity::Text {
                position,
                height_mm,
                rotation_deg,
                content,
                ..
            } => {
                if content.is_empty() || !height_mm.is_finite() || height_mm <= 0.0 {
                    continue;
                }
                if !has_clip || point_in_or_on_polygon(position, &xref.clip_polygon) {
                    styled_texts.push(StyledSheetText {
                        layer: DrawingLayer::Text,
                        pos: canon_pt2(position),
                        height_mm: canon_f64(height_mm),
                        rotation_deg: canon_f64(rotation_deg),
                        alignment: TextAlignment::Left,
                        text: content,
                    });
                }
            }
        }
    }
    Ok(())
}

fn xref_layer_to_drawing_layer(layer: &str) -> DrawingLayer {
    let upper = layer.to_ascii_uppercase();
    if upper.contains("HIDDEN") {
        DrawingLayer::Hidden
    } else if upper.contains("CENTER") {
        DrawingLayer::Center
    } else if upper.contains("DIM") {
        DrawingLayer::Dim
    } else if upper.contains("GDT") {
        DrawingLayer::Gdt
    } else if upper.contains("HATCH") {
        DrawingLayer::Hatch
    } else if upper.contains("BORDER") {
        DrawingLayer::Border
    } else {
        DrawingLayer::Visible
    }
}

fn point_on_segment(pt: [f64; 2], a: [f64; 2], b: [f64; 2]) -> bool {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len_sq = dx * dx + dy * dy;
    if len_sq <= 1e-18 {
        return (pt[0] - a[0]).hypot(pt[1] - a[1]) <= 1e-7;
    }
    let t = (((pt[0] - a[0]) * dx + (pt[1] - a[1]) * dy) / len_sq).clamp(0.0, 1.0);
    let proj_x = a[0] + t * dx;
    let proj_y = a[1] + t * dy;
    (pt[0] - proj_x).hypot(pt[1] - proj_y) <= 1e-7
}

fn point_in_or_on_polygon(pt: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    if n < 3 {
        return true;
    }
    let mut inside = false;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if point_on_segment(pt, a, b) {
            return true;
        }
        let crosses = (a[1] > pt[1]) != (b[1] > pt[1]);
        if crosses {
            let x_int = a[0] + (pt[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if pt[0] < x_int {
                inside = !inside;
            }
        }
    }
    inside
}

fn clip_segment_to_polygon(
    a: [f64; 2],
    b: [f64; 2],
    poly: &[[f64; 2]],
) -> Vec<([f64; 2], [f64; 2])> {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    if dx.hypot(dy) <= 1e-9 {
        return Vec::new();
    }
    let mut ts = vec![0.0_f64, 1.0_f64];
    let n = poly.len();
    for i in 0..n {
        let p0 = poly[i];
        let p1 = poly[(i + 1) % n];
        let ex = p1[0] - p0[0];
        let ey = p1[1] - p0[1];
        let denom = dx * ey - dy * ex;
        if denom.abs() > 1e-12 {
            let rx = p0[0] - a[0];
            let ry = p0[1] - a[1];
            let t = (rx * ey - ry * ex) / denom;
            let u = (rx * dy - ry * dx) / denom;
            if t > 1e-9 && t < 1.0 - 1e-9 && (-1e-9..=1.0 + 1e-9).contains(&u) {
                ts.push(t);
            }
        }
    }
    ts.sort_by(f64::total_cmp);
    ts.dedup_by(|x, y| (*x - *y).abs() <= 1e-9);

    let mut out = Vec::new();
    for pair in ts.windows(2) {
        let t0 = pair[0];
        let t1 = pair[1];
        let tm = 0.5 * (t0 + t1);
        let mid = [a[0] + tm * dx, a[1] + tm * dy];
        if point_in_or_on_polygon(mid, poly) {
            let p0 = [a[0] + t0 * dx, a[1] + t0 * dy];
            let p1 = [a[0] + t1 * dx, a[1] + t1 * dy];
            if (p1[0] - p0[0]).hypot(p1[1] - p0[1]) > 1e-7 {
                out.push((canon_pt2(p0), canon_pt2(p1)));
            }
        }
    }
    out
}

fn circle_segment_intersection_angles(
    center: [f64; 2],
    radius: f64,
    p0: [f64; 2],
    p1: [f64; 2],
) -> Vec<f64> {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let fx = p0[0] - center[0];
    let fy = p0[1] - center[1];
    let qa = dx * dx + dy * dy;
    if qa <= 1e-18 {
        return Vec::new();
    }
    let qb = 2.0 * (fx * dx + fy * dy);
    let qc = fx * fx + fy * fy - radius * radius;
    let disc = qb * qb - 4.0 * qa * qc;
    if disc < -1e-12 {
        return Vec::new();
    }
    let sqrt_d = disc.max(0.0).sqrt();
    let tau = std::f64::consts::TAU;
    let mut angles = Vec::with_capacity(2);
    for u in [(-qb - sqrt_d) / (2.0 * qa), (-qb + sqrt_d) / (2.0 * qa)] {
        if (-1e-9..=1.0 + 1e-9).contains(&u) {
            let uc = u.clamp(0.0, 1.0);
            let ix = p0[0] + uc * dx - center[0];
            let iy = p0[1] + uc * dy - center[1];
            angles.push(iy.atan2(ix).rem_euclid(tau));
        }
    }
    angles
}

fn clip_circle_to_polygon(center: [f64; 2], radius: f64, poly: &[[f64; 2]]) -> Vec<ViewCurve2d> {
    let tau = std::f64::consts::TAU;
    let mut angles = Vec::new();
    let n = poly.len();
    for i in 0..n {
        let p0 = poly[i];
        let p1 = poly[(i + 1) % n];
        angles.extend(circle_segment_intersection_angles(center, radius, p0, p1));
    }
    angles.sort_by(f64::total_cmp);
    angles.dedup_by(|x, y| (*x - *y).abs() <= 1e-7);
    if angles.len() >= 2 && (angles[0] + tau - angles[angles.len() - 1]).abs() <= 1e-7 {
        angles.pop();
    }

    if angles.is_empty() {
        let sample = [center[0] + radius, center[1]];
        if point_in_or_on_polygon(sample, poly) {
            return vec![ViewCurve2d::Circle {
                center: canon_pt2(center),
                radius: canon_f64(radius),
            }];
        }
        return Vec::new();
    }

    let mut out = Vec::new();
    for i in 0..angles.len() {
        let a0 = angles[i];
        let a1 = if i + 1 < angles.len() {
            angles[i + 1]
        } else {
            angles[0] + tau
        };
        let sweep = a1 - a0;
        if sweep <= 1e-7 {
            continue;
        }
        let am = a0 + 0.5 * sweep;
        let pm = [center[0] + radius * am.cos(), center[1] + radius * am.sin()];
        if point_in_or_on_polygon(pm, poly) {
            out.push(ViewCurve2d::Arc {
                center: canon_pt2(center),
                radius: canon_f64(radius),
                start_angle: canon_f64(a0),
                sweep: canon_f64(sweep),
            });
        }
    }
    out
}

fn clip_arc_to_polygon(
    center: [f64; 2],
    radius: f64,
    start_angle: f64,
    sweep: f64,
    poly: &[[f64; 2]],
) -> Vec<ViewCurve2d> {
    let tau = std::f64::consts::TAU;
    if sweep.abs() <= 1e-9 {
        return Vec::new();
    }
    if (sweep.abs() - tau).abs() <= 1e-6 {
        return clip_circle_to_polygon(center, radius, poly);
    }

    let mut params = vec![0.0_f64, 1.0_f64];
    let n = poly.len();
    for i in 0..n {
        let p0 = poly[i];
        let p1 = poly[(i + 1) % n];
        for ang in circle_segment_intersection_angles(center, radius, p0, p1) {
            let s = if sweep > 0.0 {
                (ang - start_angle).rem_euclid(tau) / sweep
            } else {
                (start_angle - ang).rem_euclid(tau) / (-sweep)
            };
            if s > 1e-7 && s < 1.0 - 1e-7 {
                params.push(s);
            }
        }
    }
    params.sort_by(f64::total_cmp);
    params.dedup_by(|x, y| (*x - *y).abs() <= 1e-7);

    let mut out = Vec::new();
    for pair in params.windows(2) {
        let s0 = pair[0];
        let s1 = pair[1];
        let sm = 0.5 * (s0 + s1);
        let am = start_angle + sm * sweep;
        let pm = [center[0] + radius * am.cos(), center[1] + radius * am.sin()];
        if point_in_or_on_polygon(pm, poly) {
            out.push(ViewCurve2d::Arc {
                center: canon_pt2(center),
                radius: canon_f64(radius),
                start_angle: canon_f64(start_angle + s0 * sweep),
                sweep: canon_f64((s1 - s0) * sweep),
            });
        }
    }
    out
}

fn find_view(views: &[ProjectedView], view_id: u32) -> Result<&ProjectedView, DrawError> {
    views.iter().find(|v| v.id == view_id).ok_or_else(|| {
        DrawError::DanglingAnchor(format!(
            "referenced view {view_id} missing from DrawingSheet"
        ))
    })
}

fn select_datum_target_view<'a>(
    views: &'a [ProjectedView],
    target_pt: [f64; 2],
) -> Result<&'a ProjectedView, DrawError> {
    let mut best_view: Option<&'a ProjectedView> = None;
    let mut best_dist_sq = f64::INFINITY;

    for view in views {
        let min_x = view.origin_sheet_mm[0] + view.bounds_2d.0[0];
        let min_y = view.origin_sheet_mm[1] + view.bounds_2d.0[1];
        let max_x = view.origin_sheet_mm[0] + view.bounds_2d.1[0];
        let max_y = view.origin_sheet_mm[1] + view.bounds_2d.1[1];
        let (lo_x, hi_x) = if min_x <= max_x {
            (min_x, max_x)
        } else {
            (max_x, min_x)
        };
        let (lo_y, hi_y) = if min_y <= max_y {
            (min_y, max_y)
        } else {
            (max_y, min_y)
        };

        if target_pt[0] >= lo_x
            && target_pt[0] <= hi_x
            && target_pt[1] >= lo_y
            && target_pt[1] <= hi_y
        {
            return Ok(view);
        }

        let dx = if target_pt[0] < lo_x {
            lo_x - target_pt[0]
        } else if target_pt[0] > hi_x {
            target_pt[0] - hi_x
        } else {
            0.0
        };
        let dy = if target_pt[1] < lo_y {
            lo_y - target_pt[1]
        } else if target_pt[1] > hi_y {
            target_pt[1] - hi_y
        } else {
            0.0
        };
        let dist_sq = dx * dx + dy * dy;
        if best_view.is_none() || dist_sq < best_dist_sq {
            best_dist_sq = dist_sq;
            best_view = Some(view);
        }
    }

    best_view.ok_or_else(|| {
        DrawError::DanglingAnchor(
            "datum target has topo_anchor but DrawingSheet has no views".to_string(),
        )
    })
}

fn build_linear_graphic(
    p1: [f64; 2],
    p2: [f64; 2],
    d1: [f64; 2],
    d2: [f64; 2],
    text: &str,
) -> ResolvedDimGraphic {
    let mut lines = Vec::with_capacity(9);
    for (p, d) in [(p1, d1), (p2, d2)] {
        let vx = d[0] - p[0];
        let vy = d[1] - p[1];
        let vlen = vx.hypot(vy);
        if vlen > 1e-6 {
            let ux = vx / vlen;
            let uy = vy / vlen;
            let gap = (0.8_f64).min(0.25 * vlen);
            let ext_start = [p[0] + gap * ux, p[1] + gap * uy];
            let ext_end = [d[0] + 1.5 * ux, d[1] + 1.5 * uy];
            lines.push((canon_pt2(ext_start), canon_pt2(ext_end)));
        }
    }
    let d1c = canon_pt2(d1);
    let d2c = canon_pt2(d2);
    lines.push((d1c, d2c));

    let dx = d2[0] - d1[0];
    let dy = d2[1] - d1[1];
    let dim_len = dx.hypot(dy);
    if dim_len > 1e-6 {
        let ux = dx / dim_len;
        let uy = dy / dim_len;
        let px = -uy;
        let py = ux;
        let arrow_len = (2.6_f64).min(0.25 * dim_len);
        let arrow_half = arrow_len * 0.35;

        // Closed triangular arrowhead at d1 pointing along (-ux, -uy).
        let w1a = canon_pt2([
            d1[0] + arrow_len * ux + arrow_half * px,
            d1[1] + arrow_len * uy + arrow_half * py,
        ]);
        let w1b = canon_pt2([
            d1[0] + arrow_len * ux - arrow_half * px,
            d1[1] + arrow_len * uy - arrow_half * py,
        ]);
        lines.push((d1c, w1a));
        lines.push((d1c, w1b));
        lines.push((w1a, w1b));

        // Closed triangular arrowhead at d2 pointing along (+ux, +uy).
        let w2a = canon_pt2([
            d2[0] - arrow_len * ux + arrow_half * px,
            d2[1] - arrow_len * uy + arrow_half * py,
        ]);
        let w2b = canon_pt2([
            d2[0] - arrow_len * ux - arrow_half * px,
            d2[1] - arrow_len * uy - arrow_half * py,
        ]);
        lines.push((d2c, w2a));
        lines.push((d2c, w2b));
        lines.push((w2a, w2b));
    }

    let mid = [0.5 * (d1[0] + d2[0]), 0.5 * (d1[1] + d2[1])];
    let label_pos_mm = if dy.abs() > dx.abs() {
        [canon_f64(mid[0] + 2.0), canon_f64(mid[1])]
    } else {
        [canon_f64(mid[0]), canon_f64(mid[1] + 2.0)]
    };
    ResolvedDimGraphic {
        lines,
        label_pos_mm,
        text: text.to_string(),
    }
}

fn build_leader_graphic(
    center: [f64; 2],
    r_paper: f64,
    offset_mm: f64,
    text: &str,
) -> ResolvedDimGraphic {
    let sign = if offset_mm >= 0.0 { 1.0 } else { -1.0 };
    let dist = offset_mm.abs().max(6.0);
    let edge_pt = [
        center[0] + sign * r_paper * std::f64::consts::FRAC_1_SQRT_2,
        center[1] + sign * r_paper * std::f64::consts::FRAC_1_SQRT_2,
    ];
    let elbow = [edge_pt[0] + sign * dist, edge_pt[1] + sign * dist];
    let shelf_end = [elbow[0] + sign * 14.0, elbow[1]];
    let label_pos_mm = [
        canon_f64(0.5 * (elbow[0] + shelf_end[0])),
        canon_f64(elbow[1] + 1.5),
    ];
    ResolvedDimGraphic {
        lines: vec![
            (canon_pt2(edge_pt), canon_pt2(elbow)),
            (canon_pt2(elbow), canon_pt2(shelf_end)),
        ],
        label_pos_mm,
        text: text.to_string(),
    }
}

fn fmt_dim_value(val: f64) -> String {
    let clean = canon_f64(val);
    if (clean - clean.round()).abs() <= 1e-6 {
        format!("{}", clean.round() as i64)
    } else {
        let s = format!("{clean:.3}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

#[cfg(test)]
mod tests {
    use cadr::brep::{
        EntityKind, ExtrudeConfig, LocalRole, OriginFeature, PersistentRef, Profile2d,
        ProfileLoop2d, extrude_profile,
    };
    use cadr::hlr::HlrConfig;
    use calibr_model::EntityAnchor;

    use super::*;
    use crate::view::{HlrFilter, OrthoDirection, project_view};

    #[test]
    fn annotations_evaluate_iso286_threads_tables_and_json_roundtrip()
    -> Result<(), Box<dyn std::error::Error>> {
        let outer = ProfileLoop2d::polygon(&[[0.0, 0.0], [50.0, 0.0], [50.0, 30.0], [0.0, 30.0]])?;
        let hole = ProfileLoop2d::circle([20.0, 15.0], 10.0)?.with_segment_ids(vec![10])?;
        let prof = Profile2d::xy(outer, vec![hole])?;
        let mut model = BrepModel::new();
        let orig = OriginFeature::new(1, 0);
        let (solid, hist) =
            extrude_profile(&mut model, &prof, ExtrudeConfig::new(10.0, false, orig))?;
        let history = [hist];

        let cfg = HlrConfig::default();
        let top = project_view(
            2,
            "TOP",
            &model,
            &[solid],
            crate::view::ViewSpec::Orthographic {
                dir: OrthoDirection::Top,
                standard: ProjectionStandard::AsmeThirdAngle,
            },
            &HlrFilter::default(),
            [100.0, 120.0],
            1.0,
            &cfg,
        )?;
        let front = project_view(
            1,
            "FRONT",
            &model,
            &[solid],
            crate::view::ViewSpec::Orthographic {
                dir: OrthoDirection::Front,
                standard: ProjectionStandard::AsmeThirdAngle,
            },
            &HlrFilter::default(),
            [100.0, 50.0],
            1.0,
            &cfg,
        )?;

        let hole_pref = PersistentRef::root(orig, EntityKind::Face, LocalRole::Side { index: 10 });
        let hole_anchor_top = DrawingAnchor::new(2, EntityAnchor::from_persistent_ref(hole_pref));
        let hole_anchor_front = DrawingAnchor::new(1, EntityAnchor::from_persistent_ref(hole_pref));

        let thread_end = CosmeticThread {
            anchor: hole_anchor_top.clone(),
            callout: "M20x2.5-6H".to_string(),
            nominal_diameter_mm: 20.0,
            pitch_mm: 2.5,
            side: ThreadSide::Internal,
        };
        let end_curves = thread_end.to_drawing_curves(&model, &history, &top)?;
        assert_eq!(end_curves.len(), 1);
        assert!(matches!(
            end_curves[0].curve,
            ViewCurve2d::Arc { sweep, .. } if (sweep - 1.5 * PI).abs() < 1e-9
        ));

        let thread_side = CosmeticThread {
            anchor: hole_anchor_front,
            callout: "M20x2.5-6H".to_string(),
            nominal_diameter_mm: 20.0,
            pitch_mm: 2.5,
            side: ThreadSide::Internal,
        };
        let side_curves = thread_side.to_drawing_curves(&model, &history, &front)?;
        assert_eq!(side_curves.len(), 2);

        let dim = AssociativeDimension {
            id: 10,
            kind: DimensionKind::Diameter,
            primary: hole_anchor_top.clone(),
            secondary: None,
            offset_mm: 15.0,
            iso286_fit: Some((FitClass::parse("H7")?, FitClass::parse("g6")?)),
            resolved_value: None,
            callout_text: String::new(),
        };
        let dim_json = serde_json::to_string(&dim)?;
        let mut decoded_dim: AssociativeDimension = serde_json::from_str(&dim_json)?;
        decoded_dim.update_dimension(&model, &history, &top)?;
        assert_eq!(
            decoded_dim.callout_text,
            "Ø20 H7/g6 (+0.021/0 | -0.007/-0.020)"
        );

        let plate_origin = top.projected_to_sheet(top.projection.project_point([0.0, 0.0, 0.0])?.0);
        let entries = build_hole_table(
            plate_origin,
            &[("A1".to_string(), hole_anchor_top, "Ø20 THRU".to_string())],
            &model,
            &history,
            &top,
        )?;
        assert_eq!(entries.len(), 1);
        assert!((entries[0].x_mm - 20.0).abs() < 1e-6);
        assert!((entries[0].y_mm - 15.0).abs() < 1e-6);
        assert!((entries[0].diameter_mm - 20.0).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn update_all_annotations_updates_anchored_datum_target_point()
    -> Result<(), Box<dyn std::error::Error>> {
        let outer = ProfileLoop2d::polygon(&[[0.0, 0.0], [50.0, 0.0], [50.0, 30.0], [0.0, 30.0]])?;
        let hole = ProfileLoop2d::circle([20.0, 15.0], 10.0)?.with_segment_ids(vec![10])?;
        let prof = Profile2d::xy(outer, vec![hole])?;
        let mut model = BrepModel::new();
        let orig = OriginFeature::new(1, 0);
        let (solid, hist) =
            extrude_profile(&mut model, &prof, ExtrudeConfig::new(10.0, false, orig))?;
        let history = [hist];

        let cfg = HlrConfig::default();
        let front = project_view(
            1,
            "FRONT",
            &model,
            &[solid],
            crate::view::ViewSpec::Orthographic {
                dir: OrthoDirection::Front,
                standard: ProjectionStandard::AsmeThirdAngle,
            },
            &HlrFilter::default(),
            [100.0, 30.0],
            1.0,
            &cfg,
        )?;
        let top = project_view(
            2,
            "TOP",
            &model,
            &[solid],
            crate::view::ViewSpec::Orthographic {
                dir: OrthoDirection::Top,
                standard: ProjectionStandard::AsmeThirdAngle,
            },
            &HlrFilter::default(),
            [100.0, 120.0],
            1.0,
            &cfg,
        )?;

        let hole_pref = PersistentRef::root(orig, EntityKind::Face, LocalRole::Side { index: 10 });
        let hole_entity = EntityAnchor::from_persistent_ref(hole_pref);
        let expected_pt = resolve_anchor(
            &DrawingAnchor::new(top.id, hole_entity.clone()),
            &model,
            &history,
            &top,
        )?
        .point_2d;

        let stale_pt = [
            top.origin_sheet_mm[0] + top.bounds_2d.0[0] + 1.0,
            top.origin_sheet_mm[1] + top.bounds_2d.0[1] + 1.0,
        ];
        assert!((stale_pt[0] - expected_pt[0]).hypot(stale_pt[1] - expected_pt[1]) > 1.0);

        let fixed_origin = [80.0, 160.0];
        let mut sheet = DrawingSheet::new(
            SheetSize::A4,
            ProjectionStandard::AsmeThirdAngle,
            PartMetadata::default(),
        );
        sheet.add_view(front);
        sheet.add_view(top);
        sheet.datum_targets.push(DatumTargetCallout {
            datum_label: "A1".to_string(),
            target_area_diameter_mm: Some(6.0),
            origin_mm: fixed_origin,
            target_point_mm: stale_pt,
            radius_mm: 4.5,
            topo_anchor: Some(hole_entity),
        });

        sheet.update_all_annotations(&model, &history)?;

        assert_eq!(sheet.datum_targets[0].origin_mm, fixed_origin);
        assert!((sheet.datum_targets[0].target_point_mm[0] - expected_pt[0]).abs() < 1e-9);
        assert!((sheet.datum_targets[0].target_point_mm[1] - expected_pt[1]).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn update_all_annotations_fails_on_dangling_datum_target_anchor()
    -> Result<(), Box<dyn std::error::Error>> {
        let outer = ProfileLoop2d::polygon(&[[0.0, 0.0], [50.0, 0.0], [50.0, 30.0], [0.0, 30.0]])?;
        let prof = Profile2d::xy(outer, Vec::new())?;
        let mut model = BrepModel::new();
        let orig = OriginFeature::new(1, 0);
        let (solid, hist) =
            extrude_profile(&mut model, &prof, ExtrudeConfig::new(10.0, false, orig))?;
        let history = [hist];

        let cfg = HlrConfig::default();
        let top = project_view(
            1,
            "TOP",
            &model,
            &[solid],
            crate::view::ViewSpec::Orthographic {
                dir: OrthoDirection::Top,
                standard: ProjectionStandard::AsmeThirdAngle,
            },
            &HlrFilter::default(),
            [100.0, 120.0],
            1.0,
            &cfg,
        )?;

        let valid_pref =
            PersistentRef::root(orig, EntityKind::Face, LocalRole::CapEnd { index: 0 });
        let valid_anchor = EntityAnchor::from_persistent_ref(valid_pref);

        // 1. Empty views on sheet returns DanglingAnchor.
        let mut empty_sheet = DrawingSheet::new(
            SheetSize::A4,
            ProjectionStandard::AsmeThirdAngle,
            PartMetadata::default(),
        );
        empty_sheet.datum_targets.push(DatumTargetCallout {
            datum_label: "A1".to_string(),
            target_area_diameter_mm: None,
            origin_mm: [40.0, 40.0],
            target_point_mm: [110.0, 130.0],
            radius_mm: 4.5,
            topo_anchor: Some(valid_anchor.clone()),
        });
        assert!(matches!(
            empty_sheet.update_all_annotations(&model, &history),
            Err(DrawError::DanglingAnchor(_))
        ));

        // 2. Missing history returns DanglingAnchor.
        let mut sheet_with_view = DrawingSheet::new(
            SheetSize::A4,
            ProjectionStandard::AsmeThirdAngle,
            PartMetadata::default(),
        );
        sheet_with_view.add_view(top);
        sheet_with_view.datum_targets.push(DatumTargetCallout {
            datum_label: "A1".to_string(),
            target_area_diameter_mm: None,
            origin_mm: [40.0, 40.0],
            target_point_mm: [110.0, 130.0],
            radius_mm: 4.5,
            topo_anchor: Some(valid_anchor),
        });
        assert!(matches!(
            sheet_with_view.update_all_annotations(&model, &[]),
            Err(DrawError::DanglingAnchor(_))
        ));

        // 3. Deleted / non-existent topological entity returns DanglingAnchor.
        let missing_pref = PersistentRef::root(
            OriginFeature::new(999, 0),
            EntityKind::Face,
            LocalRole::CapEnd { index: 0 },
        );
        sheet_with_view.datum_targets[0].topo_anchor =
            Some(EntityAnchor::from_persistent_ref(missing_pref));
        assert!(matches!(
            sheet_with_view.update_all_annotations(&model, &history),
            Err(DrawError::DanglingAnchor(_))
        ));
        Ok(())
    }

    #[test]
    fn update_all_annotations_leaves_unanchored_datum_target_unchanged()
    -> Result<(), Box<dyn std::error::Error>> {
        let model = BrepModel::new();
        let mut sheet = DrawingSheet::new(
            SheetSize::A4,
            ProjectionStandard::AsmeThirdAngle,
            PartMetadata::default(),
        );
        let origin_mm = [42.0, 84.0];
        let target_point_mm = [96.0, 118.0];
        sheet.datum_targets.push(DatumTargetCallout {
            datum_label: "B2".to_string(),
            target_area_diameter_mm: Some(8.0),
            origin_mm,
            target_point_mm,
            radius_mm: 4.5,
            topo_anchor: None,
        });

        sheet.update_all_annotations(&model, &[])?;

        assert_eq!(sheet.datum_targets[0].origin_mm, origin_mm);
        assert_eq!(sheet.datum_targets[0].target_point_mm, target_point_mm);
        Ok(())
    }
}
