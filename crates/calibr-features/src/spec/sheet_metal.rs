//! Sheet-metal feature specifications and CST sheet-metal parsers.

use std::f64::consts::FRAC_PI_2;

use calibr_model::{BodyId, Dimension, EntityKindDto, FeatureDecl, ParameterTable};
use serde::{Deserialize, Serialize};

use crate::error::FeatureError;
use crate::sheet_metal::{BendAllowanceModel, BendDirection, FlangeEdge, HemKind, ReliefKind};

use super::parse_helpers::{
    eval_len_expr, missing_param, opt_angle, opt_body_id, opt_len, opt_len_vec2, opt_string,
    opt_usize, parse_bracket_items, parse_entity_anchor, parse_len_points2, parse_len_vec3_str,
    req_len, req_string, split_top_level_items, strip_quotes,
};
use super::solid::{FaceSelector, FeatureOp};

/// CST parametric sheet-metal base tab feature specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SheetBaseFlangeSpec {
    /// Target body created for the sheet-metal part.
    pub body: BodyId,
    /// Human-readable sheet-metal part name.
    pub name: String,
    /// Base tab width along `+X` in millimeters (`> 0`).
    pub width_mm: f64,
    /// Base tab depth along `+Y` in millimeters (`> 0`).
    pub depth_mm: f64,
    /// Uniform sheet thickness in millimeters (`> 0`).
    pub thickness_mm: f64,
    /// Bend allowance / bend deduction calculation model.
    pub allowance: BendAllowanceModel,
    /// Optional circular through-holes `(center_xy_mm, radius_mm)` on the base tab.
    pub base_holes: Vec<([f64; 2], f64)>,
}

/// CST parametric sheet-metal edge flange feature specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SheetEdgeFlangeSpec {
    /// Existing sheet-metal body to bend.
    pub target_body: BodyId,
    /// Stable flange identifier.
    pub flange_id: u32,
    /// Base perimeter edge where the flange attaches.
    pub edge: FlangeEdge,
    /// Outside mold line leg length in millimeters (`> 0`).
    pub length_mm: f64,
    /// Bend sweep angle in radians (`0 < angle_rad < PI`).
    pub angle_rad: f64,
    /// Inside bend radius in millimeters (`>= 0`).
    pub inner_radius_mm: f64,
    /// Fold direction (`Up` or `Down`).
    pub direction: BendDirection,
    /// Corner or transition relief cutout.
    pub relief: ReliefKind,
    /// Optional partial-edge span `[s_start, s_end]` in millimeters along the edge.
    pub span_mm: Option<[f64; 2]>,
}

/// CST parametric sheet-metal 180-degree hem feature specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SheetHemSpec {
    /// Existing sheet-metal body to hem.
    pub target_body: BodyId,
    /// Stable hem identifier.
    pub hem_id: u32,
    /// Base perimeter edge where the hem attaches.
    pub edge: FlangeEdge,
    /// Straight return leg length in millimeters (`> 0`).
    pub length_mm: f64,
    /// Nominal inside bend radius in millimeters (`>= 0`).
    pub inner_radius_mm: f64,
    /// Fold direction (`Up` or `Down`).
    pub direction: BendDirection,
    /// Closed or teardrop hem profile.
    pub kind: HemKind,
}

/// CST parametric sheet-metal stepped offset jog feature specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SheetJogSpec {
    /// Existing sheet-metal body to jog.
    pub target_body: BodyId,
    /// Stable jog identifier.
    pub jog_id: u32,
    /// Base perimeter edge where the jog attaches.
    pub edge: FlangeEdge,
    /// Vertical step offset in millimeters (`> 0`).
    pub offset_mm: f64,
    /// Flat run length beyond the second bend in millimeters (`> 0`).
    pub run_mm: f64,
    /// Bend angle of each jog bend in radians (`0 < angle_rad <= PI/2`).
    pub angle_rad: f64,
    /// Inside bend radius in millimeters (`>= 0`).
    pub inner_radius_mm: f64,
    /// Step direction (`Up` or `Down`).
    pub direction: BendDirection,
}

/// CST parametric sheet-metal contour flange feature specification (`sheet_metal::v2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SheetContourFlangeSpec {
    /// Target body created for the sheet-metal contour flange.
    pub body: BodyId,
    /// Human-readable sheet-metal part name.
    pub name: String,
    /// Ordered 2D outside-mold-line polyline vertices `[x, z]` in millimeters (`>= 2` points).
    #[serde(default)]
    pub profile_points_mm: Vec<[f64; 2]>,
    /// Optional named 2D [`calibr_sketch::Sketch2d`] profile overriding [`Self::profile_points_mm`] when present.
    #[serde(default)]
    pub profile_sketch: Option<String>,
    /// Uniform sheet thickness in millimeters (`> 0`).
    pub thickness_mm: f64,
    /// Automatic inside bend radius at interior corners in millimeters (`>= 0`).
    pub inner_radius_mm: f64,
    /// Extruded flange width perpendicular to the 2D profile plane in millimeters (`> 0`).
    pub extrude_width_mm: f64,
    /// Bend allowance / bend deduction calculation model.
    pub allowance: BendAllowanceModel,
}

/// CST parametric sheet-metal multi-stage chained flange feature specification (`sheet_metal::v2`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SheetChainedFlangeSpec {
    /// Existing sheet-metal body to extend.
    pub target_body: BodyId,
    /// Stable flange identifier (`> 0`).
    pub flange_id: u32,
    /// Parent flange identifier (`0` attaches to base tab, or an earlier flange's `id`).
    pub parent_flange_id: u32,
    /// Outside mold line leg length in millimeters (`> 0`).
    pub length_mm: f64,
    /// Bend sweep angle in radians (`0 < angle_rad < PI`).
    pub angle_rad: f64,
    /// Inside bend radius in millimeters (`>= 0`).
    pub inner_radius_mm: f64,
    /// Fold direction (`Up` or `Down`).
    pub direction: BendDirection,
    /// Corner or transition relief cutout.
    pub relief: ReliefKind,
}

pub(super) fn parse_sheet_base_flange_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let name = opt_string(decl, "name").unwrap_or_else(|| decl.name.clone());
    let width_mm = req_len(decl, params, &["width", "base_width", "w"])?;
    let depth_mm = req_len(decl, params, &["depth", "base_depth", "d", "length"])?;
    let thickness_mm = req_len(decl, params, &["thickness", "t"])?;
    let allowance = parse_bend_allowance_model(decl, params)?;
    let base_holes = if let Some(raw_holes) = opt_string(decl, "holes") {
        parse_sheet_holes(&raw_holes, params)?
    } else {
        Vec::new()
    };

    Ok(FeatureOp::SheetBaseFlange(SheetBaseFlangeSpec {
        body,
        name,
        width_mm,
        depth_mm,
        thickness_mm,
        allowance,
        base_holes,
    }))
}

pub(super) fn parse_sheet_edge_flange_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let target_body =
        opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let flange_id = u32::try_from(decl.id.0).unwrap_or(u32::MAX);
    let edge = parse_flange_edge(&req_string(decl, &["edge"])?)?;
    let length_mm = req_len(decl, params, &["length", "height", "leg"])?;
    let angle_rad = opt_angle(decl, params, &["angle"])?.unwrap_or(FRAC_PI_2);
    let inner_radius_mm = req_len(decl, params, &["radius", "inner_radius", "r"])?;
    let direction = parse_bend_direction(opt_string(decl, "direction").as_deref())?;
    let relief = parse_relief_kind(decl, params)?;
    let span_mm = opt_len_vec2(decl, params, &["span"])?;

    Ok(FeatureOp::SheetEdgeFlange(SheetEdgeFlangeSpec {
        target_body,
        flange_id,
        edge,
        length_mm,
        angle_rad,
        inner_radius_mm,
        direction,
        relief,
        span_mm,
    }))
}

pub(super) fn parse_sheet_hem_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let target_body =
        opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let hem_id = u32::try_from(decl.id.0).unwrap_or(u32::MAX);
    let edge = parse_flange_edge(&req_string(decl, &["edge"])?)?;
    let length_mm = req_len(decl, params, &["length", "leg"])?;
    let inner_radius_mm = opt_len(decl, params, &["radius", "inner_radius", "r"])?.unwrap_or(0.0);
    let direction = parse_bend_direction(opt_string(decl, "direction").as_deref())?;
    let kind = match opt_string(decl, "kind")
        .or_else(|| opt_string(decl, "hem_kind"))
        .as_deref()
    {
        Some(raw) if raw.trim().eq_ignore_ascii_case("teardrop") => {
            let gap_mm = req_len(decl, params, &["gap", "gap_mm"])?;
            HemKind::Teardrop { gap_mm }
        }
        Some(raw) if raw.trim().eq_ignore_ascii_case("closed") => HemKind::Closed,
        None => {
            if let Some(gap_mm) = opt_len(decl, params, &["gap", "gap_mm"])? {
                HemKind::Teardrop { gap_mm }
            } else {
                HemKind::Closed
            }
        }
        Some(other) => {
            return Err(FeatureError::InvalidParameter(format!(
                "unknown sheet hem kind `{other}` in feature {}",
                decl.id
            )));
        }
    };

    Ok(FeatureOp::SheetHem(SheetHemSpec {
        target_body,
        hem_id,
        edge,
        length_mm,
        inner_radius_mm,
        direction,
        kind,
    }))
}

pub(super) fn parse_sheet_jog_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let target_body =
        opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let jog_id = u32::try_from(decl.id.0).unwrap_or(u32::MAX);
    let edge = parse_flange_edge(&req_string(decl, &["edge"])?)?;
    let offset_mm = req_len(decl, params, &["offset", "step", "height"])?;
    let run_mm = req_len(decl, params, &["run", "length", "flange_length"])?;
    let angle_rad = opt_angle(decl, params, &["angle"])?.unwrap_or(FRAC_PI_2);
    let inner_radius_mm = req_len(decl, params, &["radius", "inner_radius", "r"])?;
    let direction = parse_bend_direction(opt_string(decl, "direction").as_deref())?;

    Ok(FeatureOp::SheetJog(SheetJogSpec {
        target_body,
        jog_id,
        edge,
        offset_mm,
        run_mm,
        angle_rad,
        inner_radius_mm,
        direction,
    }))
}

pub(super) fn parse_sheet_contour_flange_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let name = opt_string(decl, "name").unwrap_or_else(|| decl.name.clone());
    let profile_sketch = opt_string(decl, "profile_sketch").or_else(|| opt_string(decl, "sketch"));
    let profile_points_mm = match opt_string(decl, "profile_points")
        .or_else(|| opt_string(decl, "points"))
        .or_else(|| opt_string(decl, "profile"))
    {
        Some(raw) => parse_len_points2(&raw, params)?,
        None if profile_sketch.is_some() => Vec::new(),
        None => {
            return Err(missing_param(
                decl,
                "profile_points",
                &[
                    "profile_points",
                    "points",
                    "profile",
                    "profile_sketch",
                    "sketch",
                ],
            ));
        }
    };
    let thickness_mm = req_len(decl, params, &["thickness", "t"])?;
    let inner_radius_mm =
        opt_len(decl, params, &["radius", "inner_radius", "r"])?.unwrap_or(thickness_mm);
    let extrude_width_mm = req_len(decl, params, &["width", "extrude_width", "w"])?;
    let allowance = parse_bend_allowance_model(decl, params)?;
    Ok(FeatureOp::SheetContourFlange(SheetContourFlangeSpec {
        body,
        name,
        profile_points_mm,
        profile_sketch,
        thickness_mm,
        inner_radius_mm,
        extrude_width_mm,
        allowance,
    }))
}

pub(super) fn parse_sheet_chained_flange_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let target_body =
        opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let flange_id = opt_usize(decl, params, &["flange_id", "id"])?
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or_else(|| u32::try_from(decl.id.0).unwrap_or(u32::MAX));
    let parent_flange_id = opt_usize(decl, params, &["parent_flange_id", "parent"])?
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(0);
    let length_mm = req_len(decl, params, &["length", "height", "leg"])?;
    let angle_rad = opt_angle(decl, params, &["angle"])?.unwrap_or(FRAC_PI_2);
    let inner_radius_mm = req_len(decl, params, &["radius", "inner_radius", "r"])?;
    let direction = parse_bend_direction(opt_string(decl, "direction").as_deref())?;
    let relief = parse_relief_kind(decl, params)?;
    Ok(FeatureOp::SheetChainedFlange(SheetChainedFlangeSpec {
        target_body,
        flange_id,
        parent_flange_id,
        length_mm,
        angle_rad,
        inner_radius_mm,
        direction,
        relief,
    }))
}

pub(super) fn parse_single_face_selector(
    raw: &str,
    params: &ParameterTable,
    tol_mm: f64,
) -> Result<FaceSelector, FeatureError> {
    let t = strip_quotes(raw.trim());
    if let Some(pt_raw) = t.strip_prefix("near:") {
        Ok(FaceSelector::NearPoint {
            point_mm: parse_len_vec3_str(pt_raw, params)?,
            tolerance_mm: tol_mm,
        })
    } else {
        Ok(FaceSelector::Anchor(Box::new(parse_entity_anchor(
            t,
            EntityKindDto::Face,
        )?)))
    }
}

fn parse_bend_allowance_model(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<BendAllowanceModel, FeatureError> {
    if let Some(raw_json) =
        opt_string(decl, "bend_table_json").or_else(|| opt_string(decl, "bend_table"))
    {
        let table = crate::sheet_metal::BendTable::from_json(strip_quotes(raw_json.trim()))?;
        return Ok(BendAllowanceModel::Table(table));
    }
    if let Some(raw_model) =
        opt_string(decl, "allowance").or_else(|| opt_string(decl, "bend_model"))
    {
        match strip_quotes(raw_model.trim()).to_ascii_lowercase().as_str() {
            "din6935" | "din_6935" | "din 6935" => return Ok(BendAllowanceModel::Din6935),
            "v_die" | "table" | "bend_table" | "bend table" | "standard_v_die" => {
                return Ok(BendAllowanceModel::Table(
                    crate::sheet_metal::BendTable::standard_mild_steel_v_die(),
                ));
            }
            "k_factor" | "k" | "k-factor" => {}
            other => {
                return Err(FeatureError::InvalidParameter(format!(
                    "unknown sheet bend allowance model `{other}` in feature {}",
                    decl.id
                )));
            }
        }
    }
    if let Some(raw_k) = decl.params.get("k_factor").or_else(|| decl.params.get("k")) {
        let qty = params.eval_expr(strip_quotes(raw_k.trim()))?;
        if qty.dim != Dimension::DIMENSIONLESS {
            return Err(FeatureError::InvalidParameter(format!(
                "k_factor must be dimensionless, got {}",
                qty.dim
            )));
        }
        return Ok(BendAllowanceModel::KFactor { k: qty.value });
    }
    Ok(BendAllowanceModel::KFactor { k: 0.4 })
}

fn parse_flange_edge(raw: &str) -> Result<FlangeEdge, FeatureError> {
    match strip_quotes(raw.trim()).to_ascii_lowercase().as_str() {
        "left" | "-x" => Ok(FlangeEdge::Left),
        "right" | "+x" | "x" => Ok(FlangeEdge::Right),
        "front" | "-y" => Ok(FlangeEdge::Front),
        "back" | "+y" | "y" => Ok(FlangeEdge::Back),
        other => Err(FeatureError::InvalidParameter(format!(
            "unknown sheet flange edge `{other}` (expected `left`, `right`, `front`, or `back`)"
        ))),
    }
}

fn parse_bend_direction(raw: Option<&str>) -> Result<BendDirection, FeatureError> {
    match raw {
        None => Ok(BendDirection::Up),
        Some(s) => match strip_quotes(s.trim()).to_ascii_lowercase().as_str() {
            "up" | "+z" | "z" => Ok(BendDirection::Up),
            "down" | "-z" => Ok(BendDirection::Down),
            other => Err(FeatureError::InvalidParameter(format!(
                "unknown sheet bend direction `{other}` (expected `up` or `down`)"
            ))),
        },
    }
}

fn parse_relief_kind(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<ReliefKind, FeatureError> {
    let Some(raw) = opt_string(decl, "relief") else {
        return Ok(ReliefKind::Tear);
    };
    let clean = strip_quotes(raw.trim()).to_ascii_lowercase();
    match clean.as_str() {
        "tear" => Ok(ReliefKind::Tear),
        "mitered" => Ok(ReliefKind::Mitered {
            gap_mm: opt_len(decl, params, &["relief_gap", "gap"])?.unwrap_or(1.0),
        }),
        "round" | "round_corner" => Ok(ReliefKind::RoundCorner {
            radius_mm: opt_len(decl, params, &["relief_radius"])?.unwrap_or(2.0),
        }),
        "obround" => Ok(ReliefKind::Obround {
            width_mm: opt_len(decl, params, &["relief_width"])?.unwrap_or(2.0),
            depth_mm: opt_len(decl, params, &["relief_depth"])?.unwrap_or(4.0),
        }),
        "rectangular" | "rect" => Ok(ReliefKind::Rectangular {
            width_mm: opt_len(decl, params, &["relief_width"])?.unwrap_or(2.0),
            depth_mm: opt_len(decl, params, &["relief_depth"])?.unwrap_or(4.0),
        }),
        other => Err(FeatureError::InvalidParameter(format!(
            "unknown corner relief `{other}` in feature {}",
            decl.id
        ))),
    }
}

fn parse_sheet_holes(
    raw: &str,
    params: &ParameterTable,
) -> Result<Vec<([f64; 2], f64)>, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let inner = clean
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(clean);
    if inner.trim().is_empty() {
        return Ok(Vec::new());
    }
    let items = split_top_level_items(inner, ';');
    let items = if items.len() == 1 {
        split_top_level_items(inner, '|')
    } else {
        items
    };
    let mut holes = Vec::with_capacity(items.len());
    for item in items {
        let parts = parse_bracket_items(item);
        if parts.len() != 3 {
            return Err(FeatureError::InvalidParameter(format!(
                "sheet hole expects `[x, y, radius]`, got `{item}`"
            )));
        }
        holes.push((
            [
                eval_len_expr(parts[0], params)?,
                eval_len_expr(parts[1], params)?,
            ],
            eval_len_expr(parts[2], params)?,
        ));
    }
    Ok(holes)
}

pub(super) fn opt_dir_vec2(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<Option<[f64; 2]>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            let parts = parse_bracket_items(raw);
            if parts.len() != 2 {
                return Err(FeatureError::InvalidParameter(format!(
                    "expected 2D direction vector `[du, dv]`, got `{raw}`"
                )));
            }
            let mut out = [0.0_f64; 2];
            for (idx, p) in parts.iter().enumerate() {
                let qty = params.eval_expr(p.trim())?;
                if qty.dim != Dimension::DIMENSIONLESS {
                    return Err(FeatureError::InvalidParameter(format!(
                        "direction component `{p}` must be dimensionless, got {}",
                        qty.dim
                    )));
                }
                out[idx] = qty.value;
            }
            return Ok(Some(out));
        }
    }
    Ok(None)
}
