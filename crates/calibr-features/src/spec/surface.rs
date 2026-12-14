//! Surface modeling feature specifications and CST surface parsers.

use calibr_model::{BodyId, EntityKindDto, FeatureDecl, FeatureId, ParameterTable};
use serde::{Deserialize, Serialize};

use crate::error::FeatureError;

use super::parse::req_body_ids;
use super::parse_helpers::{
    missing_param, opt_body_id, opt_bool, opt_len, opt_string, opt_usize, parse_entity_anchor,
    parse_len_points3, parse_len_vec3_str, parse_loft_end_condition, parse_origin_edge_spec,
    req_body_id, req_len, req_string, split_top_level_items, strip_quotes,
};
use super::sheet_metal::parse_single_face_selector;
use super::solid::{EdgeSelector, FaceSelector, FeatureOp, NurbsLoftEndCondition};

/// Parametric boundary side along which [`SurfaceExtendSpec`] extends a surface face.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SurfaceExtendSideSpec {
    /// Extend at the minimum `u` parameter boundary (`u_min`).
    UMin,
    /// Extend at the maximum `u` parameter boundary (`u_max`).
    UMax,
    /// Extend at the minimum `v` parameter boundary (`v_min`).
    VMin,
    /// Extend at the maximum `v` parameter boundary (`v_max`).
    VMax,
}

/// Parametric open NURBS loft surface feature specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoftSurfaceSpec {
    /// Target surface body identifier.
    pub body: BodyId,
    /// Ordered open or closed 3D cross-section point sequences (`>= 2` sections, each `>= 2` points).
    #[serde(default)]
    pub sections: Vec<Vec<[f64; 3]>>,
    /// Optional named 2D [`calibr_sketch::Sketch2d`] section profiles lifted into 3D cross-section curves.
    #[serde(default)]
    pub section_sketches: Vec<String>,
    /// Optional B-Rep edge selectors `(body, edge_selector)` lifted into 3D cross-section curves.
    #[serde(default)]
    pub section_edges: Vec<(BodyId, EdgeSelector)>,
    /// Continuity condition at the start section (`v = 0`).
    #[serde(default)]
    pub start_condition: NurbsLoftEndCondition,
    /// Continuity condition at the end section (`v = 1`).
    #[serde(default)]
    pub end_condition: NurbsLoftEndCondition,
    /// Optional 3D guide rail point sequences for Gordon surface skinning.
    #[serde(default)]
    pub guides: Vec<Vec<[f64; 3]>>,
    /// Optional named 2D [`calibr_sketch::Sketch2d`] guide paths lifted into 3D guide rails.
    #[serde(default)]
    pub guide_sketches: Vec<String>,
    /// Optional B-Rep edge selectors `(body, edge_selector)` lifted into 3D guide rails.
    #[serde(default)]
    pub guide_edges: Vec<(BodyId, EdgeSelector)>,
    /// Geometric continuity order enforced across boundary seams (`G0`, `G1`, or `G2`).
    #[serde(default)]
    pub continuity: BoundaryContinuitySpec,
}

/// Parametric open 1-rail or 2-rail NURBS sweep surface feature specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepSurfaceSpec {
    /// Target surface body identifier.
    pub body: BodyId,
    /// Ordered 3D profile interpolation points (`>= 2` points).
    #[serde(default)]
    pub profile_points: Vec<[f64; 3]>,
    /// Optional named 2D [`calibr_sketch::Sketch2d`] profile curve lifted into 3D.
    #[serde(default)]
    pub profile_sketch: Option<String>,
    /// Optional B-Rep edge selector `(body, edge_selector)` used as the sweep profile.
    #[serde(default)]
    pub profile_edge: Option<(BodyId, EdgeSelector)>,
    /// Primary 3D guide rail / spine interpolation points (`>= 2` points).
    #[serde(default)]
    pub rail_points: Vec<[f64; 3]>,
    /// Optional named 2D [`calibr_sketch::Sketch2d`] primary rail path lifted into 3D.
    #[serde(default)]
    pub rail_sketch: Option<String>,
    /// Optional B-Rep edge selector `(body, edge_selector)` used as the primary guide rail.
    #[serde(default)]
    pub rail_edge: Option<(BodyId, EdgeSelector)>,
    /// Optional second 3D guide rail points for two-rail surface sweep (`>= 2` points).
    #[serde(default)]
    pub rail2_points: Option<Vec<[f64; 3]>>,
    /// Optional named 2D [`calibr_sketch::Sketch2d`] second rail path lifted into 3D.
    #[serde(default)]
    pub rail2_sketch: Option<String>,
    /// Optional B-Rep edge selector `(body, edge_selector)` used as the second guide rail.
    #[serde(default)]
    pub rail2_edge: Option<(BodyId, EdgeSelector)>,
    /// Number of RMF frame samples for single-rail sweep (`0` selects automatic default).
    #[serde(default)]
    pub spine_samples: usize,
    /// Endpoint matching tolerance in millimeters for two-rail sweeps (`> 0`).
    #[serde(default = "default_surface_tol_mm")]
    pub tolerance_mm: f64,
    /// Geometric continuity order enforced along sweep boundaries (`G0`, `G1`, or `G2`).
    #[serde(default)]
    pub continuity: BoundaryContinuitySpec,
}

/// Geometric continuity order enforced across boundary edges adjacent to existing faces.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum BoundaryContinuitySpec {
    /// Positional continuity (G0).
    G0,
    /// Tangent-plane / unit-normal continuity (G1).
    G1,
    /// Curvature continuity (G2).
    #[default]
    G2,
}

/// Parametric G2-blended boundary fill surface feature specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundarySurfaceSpec {
    /// Target surface body identifier.
    pub body: BodyId,
    /// Ordered boundary curve point sequences forming a closed loop (`>= 2` curves, each `>= 2` points).
    #[serde(default)]
    pub boundary_curves: Vec<Vec<[f64; 3]>>,
    /// Optional named 2D [`calibr_sketch::Sketch2d`] boundary curves lifted into 3D.
    #[serde(default)]
    pub boundary_sketches: Vec<String>,
    /// Optional B-Rep edge selectors `(body, edge_selector)` forming the fill boundary loop.
    #[serde(default)]
    pub boundary_edges: Vec<(BodyId, EdgeSelector)>,
    /// Endpoint chaining and coplanarity tolerance in millimeters (`> 0`).
    #[serde(default = "default_surface_tol_mm")]
    pub tolerance_mm: f64,
    /// Continuity order enforced against existing neighbor faces sharing boundary edges.
    #[serde(default)]
    pub continuity: BoundaryContinuitySpec,
}

/// Mutual surface-surface trim specification cutting `target_body` against `tool_body`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceTrimSpec {
    /// Target open surface body to trim.
    pub target_body: BodyId,
    /// Intersecting tool surface body.
    pub tool_body: BodyId,
    /// Keep target regions on the positive (`true`) or negative (`false`) normal side of the tool.
    #[serde(default = "default_true")]
    pub keep_target_positive: bool,
    /// Keep tool regions on the positive (`true`) or negative (`false`) normal side of the target.
    #[serde(default = "default_true")]
    pub keep_tool_positive: bool,
    /// When `true`, appends kept trimmed tool faces into `target_body`.
    #[serde(default)]
    pub keep_tool: bool,
    /// When `true`, removes `tool_body` from active bodies after trimming.
    #[serde(default = "default_true")]
    pub consume_tool: bool,
    /// Intersection and trimming tolerance in millimeters (`> 0`).
    #[serde(default = "default_trim_tol_mm")]
    pub tolerance_mm: f64,
}

/// Tangential or linear open surface extension specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceExtendSpec {
    /// Target open surface body to extend.
    pub body: BodyId,
    /// Optional face selector on `body` (`None` selects the first face in the open shell).
    #[serde(default)]
    pub face: Option<FaceSelector>,
    /// Parametric boundary side along which to extend.
    pub side: SurfaceExtendSideSpec,
    /// Positive extension distance in millimeters (`> 0`).
    pub distance_mm: f64,
}

/// Open surface knitting specification that sews faces and upgrades to a closed solid when
/// `free_edges == 0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceKnitSpec {
    /// Output body identifier receiving the knitted surface or upgraded closed solid.
    pub body: BodyId,
    /// Ordered source bodies whose faces are knitted together (`>= 1`).
    pub source_bodies: Vec<BodyId>,
    /// Maximum sewing gap tolerance in millimeters (`> 0`).
    #[serde(default = "default_surface_tol_mm")]
    pub tolerance_mm: f64,
    /// When `true`, fills closed free-edge loops before final sewing.
    #[serde(default)]
    pub fill_holes: bool,
    /// When `true`, removes consumed source bodies whose IDs differ from `body`.
    #[serde(default = "default_true")]
    pub consume_sources: bool,
}

/// Open surface shell thickening specification producing a watertight closed solid.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThickenSpec {
    /// Open surface body to thicken into a watertight closed solid.
    pub body: BodyId,
    /// Wall thickness in millimeters (non-zero; positive along face normal when `symmetric == false`).
    pub thickness_mm: f64,
    /// When `true`, thickens symmetrically by `+/- 0.5 * |thickness_mm|`.
    #[serde(default)]
    pub symmetric: bool,
    /// Sewing tolerance in millimeters (`> 0`).
    #[serde(default = "default_surface_tol_mm")]
    pub tolerance_mm: f64,
}

const fn default_surface_tol_mm() -> f64 {
    1e-2
}

const fn default_trim_tol_mm() -> f64 {
    1e-4
}

const fn default_true() -> bool {
    true
}

fn parse_curve_point_lists(
    raw: &str,
    params: &ParameterTable,
) -> Result<Vec<Vec<[f64; 3]>>, FeatureError> {
    let trimmed = strip_quotes(raw.trim());
    if trimmed.is_empty() || trimmed == "[]" {
        return Ok(Vec::new());
    }
    let parts = split_top_level_items(trimmed, '|');
    let parts = if parts.len() == 1 {
        split_top_level_items(trimmed, ';')
    } else {
        parts
    };
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        let p = part.trim();
        if !p.is_empty() {
            out.push(parse_len_points3(p, params)?);
        }
    }
    Ok(out)
}

fn parse_surface_continuity(decl: &FeatureDecl) -> Result<BoundaryContinuitySpec, FeatureError> {
    match opt_string(decl, "continuity") {
        Some(raw) => match strip_quotes(raw.trim()).to_ascii_lowercase().as_str() {
            "g0" | "position" => Ok(BoundaryContinuitySpec::G0),
            "g1" | "tangent" => Ok(BoundaryContinuitySpec::G1),
            "g2" | "curvature" => Ok(BoundaryContinuitySpec::G2),
            other => Err(FeatureError::InvalidParameter(format!(
                "invalid continuity `{other}` in feature {} (expected `g0`, `g1`, or `g2`)",
                decl.id
            ))),
        },
        None => Ok(BoundaryContinuitySpec::G2),
    }
}

fn parse_body_edge_selector_item(
    raw: &str,
    params: &ParameterTable,
    default_body: BodyId,
    tol_mm: f64,
    fid: FeatureId,
) -> Result<(BodyId, EdgeSelector), FeatureError> {
    let clean = strip_quotes(raw.trim());
    let (body, sel_str) = if let Some((prefix, rest)) = clean.split_once(':')
        && let Ok(bid_num) = prefix.trim().parse::<u64>()
        && (rest.starts_with("near:")
            || rest.starts_with("edge:")
            || rest.starts_with("face:")
            || rest.starts_with("vertex:")
            || rest.eq_ignore_ascii_case("all")
            || rest.starts_with("origin:")
            || rest.split(':').count() >= 3)
    {
        (BodyId(bid_num), rest.trim())
    } else {
        (default_body, clean)
    };
    let selector = if sel_str.eq_ignore_ascii_case("all") {
        EdgeSelector::AllEdges
    } else if let Some(pt_raw) = sel_str.strip_prefix("near:") {
        EdgeSelector::NearPoint {
            point_mm: parse_len_vec3_str(pt_raw, params)?,
            tolerance_mm: tol_mm,
        }
    } else if let Some(origin_body) = sel_str.strip_prefix("origin:") {
        let (feature_id, concave_only) = parse_origin_edge_spec(origin_body, None, fid)?;
        EdgeSelector::ByFeatureOrigin {
            feature_id,
            concave_only,
        }
    } else {
        EdgeSelector::Anchor(Box::new(parse_entity_anchor(sel_str, EntityKindDto::Edge)?))
    };
    Ok((body, selector))
}

fn parse_body_edge_selector_list(
    raw: &str,
    params: &ParameterTable,
    default_body: BodyId,
    tol_mm: f64,
    fid: FeatureId,
) -> Result<Vec<(BodyId, EdgeSelector)>, FeatureError> {
    let trimmed = strip_quotes(raw.trim());
    if trimmed.is_empty() || trimmed == "[]" {
        return Ok(Vec::new());
    }
    let parts = split_top_level_items(trimmed, '|');
    let parts = if parts.len() == 1 {
        split_top_level_items(trimmed, ';')
    } else {
        parts
    };
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        let p = part.trim();
        if !p.is_empty() {
            out.push(parse_body_edge_selector_item(
                p,
                params,
                default_body,
                tol_mm,
                fid,
            )?);
        }
    }
    Ok(out)
}

fn parse_string_list(decl: &FeatureDecl, keys: &[&str]) -> Result<Vec<String>, FeatureError> {
    for &k in keys {
        if let Some(raw) = opt_string(decl, k) {
            let trimmed = strip_quotes(raw.trim());
            if trimmed.is_empty() || trimmed == "[]" {
                return Ok(Vec::new());
            }
            let inner = trimmed
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .unwrap_or(trimmed);
            let sep = if inner.contains('|') { '|' } else { ',' };
            let out: Vec<String> = split_top_level_items(inner, sep)
                .into_iter()
                .map(|item| strip_quotes(item.trim()).to_string())
                .filter(|item| !item.is_empty())
                .collect();
            return Ok(out);
        }
    }
    Ok(Vec::new())
}

pub(super) fn parse_loft_surface_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let tol_mm = opt_len(decl, params, &["edge_tol", "tolerance"])?.unwrap_or(1e-2);
    let sections = match opt_string(decl, "sections") {
        Some(raw_sections) => parse_curve_point_lists(&raw_sections, params)?,
        None => Vec::new(),
    };
    let section_sketches = parse_string_list(decl, &["section_sketches", "sketches"])?;
    let section_edges = match opt_string(decl, "section_edges") {
        Some(raw) => parse_body_edge_selector_list(&raw, params, body, tol_mm, decl.id)?,
        None => Vec::new(),
    };
    if sections.len() + section_sketches.len() + section_edges.len() < 2 {
        return Err(FeatureError::InvalidParameter(format!(
            "loft_surface feature {} `{}` requires at least 2 sections, sketches, or edges",
            decl.id, decl.name
        )));
    }
    let start_condition = match opt_string(decl, "start_condition") {
        Some(raw) => parse_loft_end_condition(&raw, params)?,
        None => NurbsLoftEndCondition::Free,
    };
    let end_condition = match opt_string(decl, "end_condition") {
        Some(raw) => parse_loft_end_condition(&raw, params)?,
        None => NurbsLoftEndCondition::Free,
    };
    let guides = match opt_string(decl, "guides") {
        Some(raw) => parse_curve_point_lists(&raw, params)?,
        None => Vec::new(),
    };
    let guide_sketches = parse_string_list(decl, &["guide_sketches"])?;
    let guide_edges = match opt_string(decl, "guide_edges") {
        Some(raw) => parse_body_edge_selector_list(&raw, params, body, tol_mm, decl.id)?,
        None => Vec::new(),
    };
    let continuity = parse_surface_continuity(decl)?;
    Ok(FeatureOp::LoftSurface(LoftSurfaceSpec {
        body,
        sections,
        section_sketches,
        section_edges,
        start_condition,
        end_condition,
        guides,
        guide_sketches,
        guide_edges,
        continuity,
    }))
}

pub(super) fn parse_sweep_surface_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let tolerance_mm = opt_len(decl, params, &["tolerance", "tol"])?.unwrap_or(1e-2);
    let profile_sketch = opt_string(decl, "profile_sketch");
    let profile_edge = match opt_string(decl, "profile_edge") {
        Some(raw) => Some(parse_body_edge_selector_item(
            &raw,
            params,
            body,
            tolerance_mm,
            decl.id,
        )?),
        None => None,
    };
    let profile_points =
        match opt_string(decl, "profile_points").or_else(|| opt_string(decl, "profile")) {
            Some(raw) => parse_len_points3(&raw, params)?,
            None if profile_sketch.is_some() || profile_edge.is_some() => Vec::new(),
            None => {
                return Err(missing_param(
                    decl,
                    "profile_points",
                    &[
                        "profile_points",
                        "profile",
                        "profile_sketch",
                        "profile_edge",
                    ],
                ));
            }
        };
    let rail_sketch = opt_string(decl, "rail_sketch");
    let rail_edge = match opt_string(decl, "rail_edge") {
        Some(raw) => Some(parse_body_edge_selector_item(
            &raw,
            params,
            body,
            tolerance_mm,
            decl.id,
        )?),
        None => None,
    };
    let rail_points = match opt_string(decl, "rail_points")
        .or_else(|| opt_string(decl, "rail1"))
        .or_else(|| opt_string(decl, "rail"))
        .or_else(|| opt_string(decl, "spine_points"))
        .or_else(|| opt_string(decl, "spine"))
    {
        Some(raw) => parse_len_points3(&raw, params)?,
        None if rail_sketch.is_some() || rail_edge.is_some() => Vec::new(),
        None => {
            return Err(missing_param(
                decl,
                "rail_points",
                &["rail_points", "rail", "rail_sketch", "rail_edge"],
            ));
        }
    };
    let rail2_points = match opt_string(decl, "rail2_points").or_else(|| opt_string(decl, "rail2"))
    {
        Some(raw) => Some(parse_len_points3(&raw, params)?),
        None => None,
    };
    let rail2_sketch = opt_string(decl, "rail2_sketch");
    let rail2_edge = match opt_string(decl, "rail2_edge") {
        Some(raw) => Some(parse_body_edge_selector_item(
            &raw,
            params,
            body,
            tolerance_mm,
            decl.id,
        )?),
        None => None,
    };
    let spine_samples = opt_usize(decl, params, &["spine_samples", "samples"])?.unwrap_or(0);
    let continuity = parse_surface_continuity(decl)?;
    Ok(FeatureOp::SweepSurface(SweepSurfaceSpec {
        body,
        profile_points,
        profile_sketch,
        profile_edge,
        rail_points,
        rail_sketch,
        rail_edge,
        rail2_points,
        rail2_sketch,
        rail2_edge,
        spine_samples,
        tolerance_mm,
        continuity,
    }))
}

pub(super) fn parse_boundary_surface_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let tolerance_mm = opt_len(decl, params, &["tolerance", "tol"])?.unwrap_or(1e-2);
    let boundary_curves = match opt_string(decl, "boundary_curves")
        .or_else(|| opt_string(decl, "curves"))
        .or_else(|| opt_string(decl, "boundaries"))
    {
        Some(raw_curves) => parse_curve_point_lists(&raw_curves, params)?,
        None => Vec::new(),
    };
    let boundary_sketches = parse_string_list(decl, &["boundary_sketches", "sketches"])?;
    let boundary_edges =
        match opt_string(decl, "boundary_edges").or_else(|| opt_string(decl, "edges")) {
            Some(raw) => parse_body_edge_selector_list(&raw, params, body, tolerance_mm, decl.id)?,
            None => Vec::new(),
        };
    if boundary_curves.len() + boundary_sketches.len() + boundary_edges.len() < 2 {
        return Err(FeatureError::InvalidParameter(format!(
            "boundary_surface feature {} `{}` requires at least 2 boundary curves, sketches, or edges",
            decl.id, decl.name
        )));
    }
    let continuity = parse_surface_continuity(decl)?;
    Ok(FeatureOp::BoundarySurface(BoundarySurfaceSpec {
        body,
        boundary_curves,
        boundary_sketches,
        boundary_edges,
        tolerance_mm,
        continuity,
    }))
}

pub(super) fn parse_surface_trim_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let target_body =
        opt_body_id(decl, &["target", "target_body", "body"])?.unwrap_or(default_body);
    let tool_body = req_body_id(decl, &["tool", "tool_body"])?;
    let keep_target_positive = opt_bool(decl, "keep_target_positive")?
        .or(opt_bool(decl, "keep_a")?)
        .unwrap_or(true);
    let keep_tool_positive = opt_bool(decl, "keep_tool_positive")?
        .or(opt_bool(decl, "keep_b")?)
        .unwrap_or(true);
    let keep_tool = opt_bool(decl, "keep_tool")?.unwrap_or(false);
    let consume_tool = opt_bool(decl, "consume_tool")?.unwrap_or(true);
    let tolerance_mm = opt_len(decl, params, &["tolerance", "tol"])?.unwrap_or(1e-4);
    Ok(FeatureOp::SurfaceTrim(SurfaceTrimSpec {
        target_body,
        tool_body,
        keep_target_positive,
        keep_tool_positive,
        keep_tool,
        consume_tool,
        tolerance_mm,
    }))
}

pub(super) fn parse_surface_extend_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let tol_mm = opt_len(decl, params, &["face_tol", "tolerance"])?.unwrap_or(1e-3);
    let face = match opt_string(decl, "face") {
        Some(raw) => Some(parse_single_face_selector(&raw, params, tol_mm)?),
        None => None,
    };
    let raw_side = req_string(decl, &["side", "edge", "boundary"])?;
    let side = match strip_quotes(raw_side.trim()).to_ascii_lowercase().as_str() {
        "u_min" | "umin" | "-u" => SurfaceExtendSideSpec::UMin,
        "u_max" | "umax" | "+u" | "u" => SurfaceExtendSideSpec::UMax,
        "v_min" | "vmin" | "-v" => SurfaceExtendSideSpec::VMin,
        "v_max" | "vmax" | "+v" | "v" => SurfaceExtendSideSpec::VMax,
        other => {
            return Err(FeatureError::InvalidParameter(format!(
                "invalid surface_extend side `{other}` in feature {} (expected `u_min`, `u_max`, `v_min`, or `v_max`)",
                decl.id
            )));
        }
    };
    let distance_mm = req_len(decl, params, &["distance", "distance_mm", "length"])?;
    if !distance_mm.is_finite() || distance_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "surface_extend feature {} distance must be positive, got {distance_mm}",
            decl.id
        )));
    }
    Ok(FeatureOp::SurfaceExtend(SurfaceExtendSpec {
        body,
        face,
        side,
        distance_mm,
    }))
}

pub(super) fn parse_surface_knit_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let source_bodies = req_body_ids(decl, &["source_bodies", "bodies", "target_bodies"])?;
    let body = opt_body_id(decl, &["body", "output", "output_body"])?
        .or(decl.body)
        .unwrap_or_else(|| source_bodies.first().copied().unwrap_or(default_body));
    let tolerance_mm = opt_len(decl, params, &["tolerance", "tol"])?.unwrap_or(1e-2);
    let fill_holes = opt_bool(decl, "fill_holes")?.unwrap_or(false);
    let consume_sources = opt_bool(decl, "consume_sources")?.unwrap_or(true);
    Ok(FeatureOp::SurfaceKnit(SurfaceKnitSpec {
        body,
        source_bodies,
        tolerance_mm,
        fill_holes,
        consume_sources,
    }))
}

pub(super) fn parse_thicken_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let thickness_mm = req_len(decl, params, &["thickness", "thickness_mm", "t"])?;
    if !thickness_mm.is_finite() || thickness_mm.abs() <= 1e-12 {
        return Err(FeatureError::InvalidParameter(format!(
            "thicken feature {} thickness must be finite and non-zero, got {thickness_mm}",
            decl.id
        )));
    }
    let symmetric = opt_bool(decl, "symmetric")?.unwrap_or(false);
    let tolerance_mm = opt_len(decl, params, &["tolerance", "tol"])?.unwrap_or(1e-2);
    Ok(FeatureOp::Thicken(ThickenSpec {
        body,
        thickness_mm,
        symmetric,
        tolerance_mm,
    }))
}
