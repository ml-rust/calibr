//! Hole, selector, anchor, expression, and vector parsing helpers.

use cadr::brep::{EntityKind, LocalRole, OriginFeature, PersistentRef};
use calibr_model::{
    BodyId, Dimension, EntityAnchor, EntityKindDto, FeatureDecl, FeatureId, ParameterTable,
    Quantity, Unit, to_unit,
};

use crate::error::FeatureError;
use crate::hole_standards::{
    HoleFitClass, HoleStandardKind, HoleStandardRef, HoleStandardSystem, lookup_row, lookup_row_any,
};

use super::sheet_metal::parse_single_face_selector;
use super::solid::{
    EdgeSelector, ExtrudeDirection2, ExtrudeEndCondition, FaceSelector, FarSideSeatSpec, FeatureOp,
    FilletRadiusLaw, HoleKindSpec, HoleOp, NurbsLoftEndCondition, NurbsSectionSpec, VertexSelector,
};

pub(super) fn parse_face_selectors(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<Vec<FaceSelector>, FeatureError> {
    let Some(raw) = opt_string(decl, "open_faces").or_else(|| opt_string(decl, "faces")) else {
        return Ok(Vec::new());
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "[]" {
        return Ok(Vec::new());
    }
    let tol_mm = opt_len(decl, params, &["face_tol", "tolerance"])?.unwrap_or(1e-3);
    if let Some(near_body) = trimmed.strip_prefix("near:") {
        return split_top_level_items(near_body, '|')
            .into_iter()
            .filter(|s| !s.trim().is_empty())
            .map(|p| {
                Ok(FaceSelector::NearPoint {
                    point_mm: parse_len_vec3_str(p, params)?,
                    tolerance_mm: tol_mm,
                })
            })
            .collect();
    }
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    let mut out = Vec::new();
    for tok in split_top_level_items(inner, ',') {
        let t = strip_quotes(tok.trim());
        if t.is_empty() {
            continue;
        }
        if let Some(pt_raw) = t.strip_prefix("near:") {
            out.push(FaceSelector::NearPoint {
                point_mm: parse_len_vec3_str(pt_raw, params)?,
                tolerance_mm: tol_mm,
            });
        } else {
            out.push(FaceSelector::Anchor(Box::new(parse_entity_anchor(
                t,
                EntityKindDto::Face,
            )?)));
        }
    }
    Ok(out)
}

pub(super) fn parse_edge_selectors(
    decl: &FeatureDecl,
    params: &ParameterTable,
    tol_mm: f64,
) -> Result<Vec<EdgeSelector>, FeatureError> {
    let raw = req_string(decl, &["edges"])?;
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("all") {
        return Ok(vec![EdgeSelector::AllEdges]);
    }
    if let Some(near_body) = trimmed.strip_prefix("near:") {
        let out: Vec<EdgeSelector> = split_top_level_items(near_body, '|')
            .into_iter()
            .filter(|s| !s.trim().is_empty())
            .map(|p| {
                Ok(EdgeSelector::NearPoint {
                    point_mm: parse_len_vec3_str(p, params)?,
                    tolerance_mm: tol_mm,
                })
            })
            .collect::<Result<Vec<_>, FeatureError>>()?;
        if out.is_empty() {
            return Err(FeatureError::InvalidParameter(
                "edge selection `near:` requires at least one 3D point".to_string(),
            ));
        }
        return Ok(out);
    }
    let param_concave = opt_bool(decl, "concave_only")?;
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    let mut out = Vec::new();
    for tok in split_top_level_items(inner, ',') {
        let t = strip_quotes(tok.trim());
        if !t.is_empty() {
            out.push(parse_single_edge_selector_with_concave(
                t,
                params,
                tol_mm,
                param_concave,
                decl.id,
            )?);
        }
    }
    if out.is_empty() {
        return Err(FeatureError::InvalidParameter(format!(
            "feature {} edge selection produced empty list",
            decl.id
        )));
    }
    Ok(out)
}

pub(super) fn parse_single_edge_selector(
    raw: &str,
    params: &ParameterTable,
    tol_mm: f64,
) -> Result<EdgeSelector, FeatureError> {
    parse_single_edge_selector_with_concave(raw, params, tol_mm, None, FeatureId(0))
}

fn parse_single_edge_selector_with_concave(
    raw: &str,
    params: &ParameterTable,
    tol_mm: f64,
    param_concave: Option<bool>,
    owner_fid: FeatureId,
) -> Result<EdgeSelector, FeatureError> {
    let t = strip_quotes(raw.trim());
    if t.eq_ignore_ascii_case("all") {
        return Ok(EdgeSelector::AllEdges);
    }
    if let Some(origin_body) = t.strip_prefix("origin:") {
        let (feature_id, concave_only) =
            parse_origin_edge_spec(origin_body, param_concave, owner_fid)?;
        return Ok(EdgeSelector::ByFeatureOrigin {
            feature_id,
            concave_only,
        });
    }
    if let Some(pt_raw) = t.strip_prefix("near:") {
        return Ok(EdgeSelector::NearPoint {
            point_mm: parse_len_vec3_str(pt_raw, params)?,
            tolerance_mm: tol_mm,
        });
    }
    Ok(EdgeSelector::Anchor(Box::new(parse_entity_anchor(
        t,
        EntityKindDto::Edge,
    )?)))
}

pub(super) fn parse_origin_edge_spec(
    origin_body: &str,
    param_concave: Option<bool>,
    owner_fid: FeatureId,
) -> Result<(FeatureId, bool), FeatureError> {
    let mut parts = origin_body.split(':');
    let id_str = parts.next().unwrap_or("");
    let target_id = id_str.trim().parse::<u64>().map(FeatureId).map_err(|_| {
        FeatureError::InvalidParameter(format!(
            "invalid origin feature id `{id_str}` in `origin:{origin_body}`"
        ))
    })?;
    let explicit_concave = match parts.next() {
        None => None,
        Some(mod_str) => match mod_str.trim().to_ascii_lowercase().as_str() {
            "concave" => Some(true),
            "all" => Some(false),
            other => {
                return Err(FeatureError::InvalidParameter(format!(
                    "invalid origin edge modifier `{other}` in `origin:{origin_body}` (expected `concave` or `all`)"
                )));
            }
        },
    };
    if parts.next().is_some() {
        return Err(FeatureError::InvalidParameter(format!(
            "invalid origin edge selector `origin:{origin_body}` (expected `origin:<feature_id>[:concave|:all]`)"
        )));
    }
    let concave_only = match (explicit_concave, param_concave) {
        (Some(true), Some(false)) | (Some(false), Some(true)) => {
            return Err(FeatureError::InvalidParameter(format!(
                "feature {owner_fid} has conflicting `origin:` edge modifier and `concave_only` parameter"
            )));
        }
        (Some(c), _) => c,
        (None, Some(c)) => c,
        (None, None) => false,
    };
    Ok((target_id, concave_only))
}

pub(super) fn parse_radius_law_from_decl(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<FilletRadiusLaw, FeatureError> {
    if let Some(law_expr) = opt_string(decl, "law") {
        let lower = law_expr.trim().to_ascii_lowercase();
        if lower.contains('(') {
            return parse_radius_law_expr(&law_expr, params);
        }
        return match lower.as_str() {
            "constant" => Ok(FilletRadiusLaw::Constant(req_len(
                decl,
                params,
                &["radius", "r"],
            )?)),
            "linear" => Ok(FilletRadiusLaw::Linear {
                start: req_len(decl, params, &["start_radius", "start", "r0"])?,
                end: req_len(decl, params, &["end_radius", "end", "r1"])?,
            }),
            "cubic_hermite" | "hermite" => Ok(FilletRadiusLaw::CubicHermite {
                start: req_len(decl, params, &["start_radius", "start", "r0"])?,
                end: req_len(decl, params, &["end_radius", "end", "r1"])?,
                start_slope: req_len(decl, params, &["start_slope", "s0"])?,
                end_slope: req_len(decl, params, &["end_slope", "s1"])?,
            }),
            "samples" => {
                let raw = req_string(decl, &["samples"])?;
                Ok(FilletRadiusLaw::Samples(parse_radius_samples(
                    &raw, params,
                )?))
            }
            other => Err(FeatureError::InvalidParameter(format!(
                "unknown radius law `{other}` in feature {}",
                decl.id
            ))),
        };
    }
    if let Some(raw_samples) = opt_string(decl, "samples") {
        return Ok(FilletRadiusLaw::Samples(parse_radius_samples(
            &raw_samples,
            params,
        )?));
    }
    if decl.params.contains_key("start_slope") || decl.params.contains_key("end_slope") {
        return Ok(FilletRadiusLaw::CubicHermite {
            start: req_len(decl, params, &["start_radius", "start", "r0"])?,
            end: req_len(decl, params, &["end_radius", "end", "r1"])?,
            start_slope: req_len(decl, params, &["start_slope", "s0"])?,
            end_slope: req_len(decl, params, &["end_slope", "s1"])?,
        });
    }
    if decl.params.contains_key("start_radius")
        || decl.params.contains_key("end_radius")
        || decl.params.contains_key("r0")
        || decl.params.contains_key("r1")
    {
        return Ok(FilletRadiusLaw::Linear {
            start: req_len(decl, params, &["start_radius", "start", "r0"])?,
            end: req_len(decl, params, &["end_radius", "end", "r1"])?,
        });
    }
    Ok(FilletRadiusLaw::Constant(req_len(
        decl,
        params,
        &["radius", "r"],
    )?))
}

pub(super) fn parse_radius_law_expr(
    raw: &str,
    params: &ParameterTable,
) -> Result<FilletRadiusLaw, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let (head, tail) = clean.split_once('(').ok_or_else(|| {
        FeatureError::InvalidParameter(format!("invalid radius law expression `{raw}`"))
    })?;
    let body = tail.strip_suffix(')').ok_or_else(|| {
        FeatureError::InvalidParameter(format!("unclosed radius law expression `{raw}`"))
    })?;
    let args = split_top_level_items(body, ',');
    match head.trim().to_ascii_lowercase().as_str() {
        "constant" => {
            if args.len() != 1 {
                return Err(FeatureError::InvalidParameter(format!(
                    "constant(...) expects 1 argument, got `{raw}`"
                )));
            }
            Ok(FilletRadiusLaw::Constant(eval_len_expr(args[0], params)?))
        }
        "linear" => {
            if args.len() != 2 {
                return Err(FeatureError::InvalidParameter(format!(
                    "linear(...) expects 2 arguments, got `{raw}`"
                )));
            }
            Ok(FilletRadiusLaw::Linear {
                start: eval_len_expr(args[0], params)?,
                end: eval_len_expr(args[1], params)?,
            })
        }
        "cubic_hermite" | "hermite" => {
            if args.len() != 4 {
                return Err(FeatureError::InvalidParameter(format!(
                    "cubic_hermite(...) expects 4 arguments, got `{raw}`"
                )));
            }
            Ok(FilletRadiusLaw::CubicHermite {
                start: eval_len_expr(args[0], params)?,
                end: eval_len_expr(args[1], params)?,
                start_slope: eval_len_expr(args[2], params)?,
                end_slope: eval_len_expr(args[3], params)?,
            })
        }
        "samples" => Ok(FilletRadiusLaw::Samples(parse_radius_samples(
            body, params,
        )?)),
        other => Err(FeatureError::InvalidParameter(format!(
            "unknown radius law `{other}` in `{raw}`"
        ))),
    }
}

fn parse_radius_samples(
    raw: &str,
    params: &ParameterTable,
) -> Result<Vec<(f64, f64)>, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let inner = clean
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(clean);
    let items = split_top_level_items(inner, ',');
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let pair = parse_bracket_items(item);
        if pair.len() != 2 {
            return Err(FeatureError::InvalidParameter(format!(
                "expected `(t, radius)` sample knot, got `{item}`"
            )));
        }
        let t_qty = params.eval_expr(pair[0].trim())?;
        if t_qty.dim != Dimension::DIMENSIONLESS {
            return Err(FeatureError::InvalidParameter(format!(
                "radius sample parameter t must be dimensionless, got {}",
                t_qty.dim
            )));
        }
        let r_mm = eval_len_expr(pair[1].trim(), params)?;
        out.push((t_qty.value, r_mm));
    }
    if out.len() < 2 {
        return Err(FeatureError::InvalidParameter(
            "radius samples law requires at least 2 (t, radius) knots".to_string(),
        ));
    }
    Ok(out)
}

pub(super) fn parse_nurbs_section_expr(
    raw: &str,
    params: &ParameterTable,
    degree: usize,
) -> Result<NurbsSectionSpec, FeatureError> {
    let clean = strip_quotes(raw.trim());
    if let Some(rest) = clean
        .strip_prefix("circle(")
        .and_then(|s| s.strip_suffix(')'))
    {
        let args = split_top_level_items(rest, ',');
        return match args.len() {
            2 => Ok(NurbsSectionSpec::Circle {
                center_mm: parse_len_vec3_str(args[0], params)?,
                u_axis: [1.0, 0.0, 0.0],
                v_axis: [0.0, 1.0, 0.0],
                radius_mm: eval_len_expr(args[1], params)?,
            }),
            4 => Ok(NurbsSectionSpec::Circle {
                center_mm: parse_len_vec3_str(args[0], params)?,
                u_axis: parse_dir_vec3_str(args[1], params)?,
                v_axis: parse_dir_vec3_str(args[2], params)?,
                radius_mm: eval_len_expr(args[3], params)?,
            }),
            _ => Err(FeatureError::InvalidParameter(format!(
                "circle(...) expects 2 or 4 arguments, got `{raw}`"
            ))),
        };
    }
    let points_mm = parse_len_points3(clean, params)?;
    Ok(NurbsSectionSpec::Points { points_mm, degree })
}

pub(super) fn parse_loft_end_condition(
    raw: &str,
    params: &ParameterTable,
) -> Result<NurbsLoftEndCondition, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let lower = clean.to_ascii_lowercase();
    if lower == "free" {
        return Ok(NurbsLoftEndCondition::Free);
    }
    if let Some(rest) = clean
        .strip_prefix("tangent(")
        .and_then(|s| s.strip_suffix(')'))
    {
        return Ok(NurbsLoftEndCondition::Tangent(parse_len_vec3_str(
            rest, params,
        )?));
    }
    if let Some(rest) = clean
        .strip_prefix("curvature(")
        .and_then(|s| s.strip_suffix(')'))
    {
        let args = split_top_level_items(rest, ',');
        if args.len() != 2 {
            return Err(FeatureError::InvalidParameter(format!(
                "curvature(...) expects 2 vectors `(d1, d2)`, got `{raw}`"
            )));
        }
        return Ok(NurbsLoftEndCondition::Curvature {
            d1: parse_len_vec3_str(args[0], params)?,
            d2: parse_len_vec3_str(args[1], params)?,
        });
    }
    Err(FeatureError::InvalidParameter(format!(
        "unknown loft end condition `{raw}` (expected `free`, `tangent([..])`, or `curvature([..], [..])`)"
    )))
}

pub(super) fn parse_len_points3(
    raw: &str,
    params: &ParameterTable,
) -> Result<Vec<[f64; 3]>, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let inner = clean
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(clean);
    let items = split_top_level_items(inner, ',');
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        if !item.trim().is_empty() {
            out.push(parse_len_vec3_str(item, params)?);
        }
    }
    Ok(out)
}

pub(super) fn parse_len_points_2d_or_3d(
    raw: &str,
    params: &ParameterTable,
) -> Result<Vec<[f64; 3]>, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let inner = clean
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(clean);
    let items = split_top_level_items(inner, ',');
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        if item.trim().is_empty() {
            continue;
        }
        let coords = parse_bracket_items(item);
        match coords.len() {
            2 => out.push([
                eval_len_expr(coords[0], params)?,
                eval_len_expr(coords[1], params)?,
                0.0,
            ]),
            3 => out.push([
                eval_len_expr(coords[0], params)?,
                eval_len_expr(coords[1], params)?,
                eval_len_expr(coords[2], params)?,
            ]),
            _ => {
                return Err(FeatureError::InvalidParameter(format!(
                    "expected 2D or 3D length point, got `{item}`"
                )));
            }
        }
    }
    Ok(out)
}

pub(super) fn parse_hole_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let depth_mm = match opt_string(decl, "depth") {
        Some(raw) if raw.eq_ignore_ascii_case("through") || raw.eq_ignore_ascii_case("none") => {
            None
        }
        Some(_) => Some(req_len(decl, params, &["depth"])?),
        None => None,
    };

    let kind_kw = opt_string(decl, "kind")
        .or_else(|| opt_string(decl, "type"))
        .or_else(|| opt_string(decl, "shape"));
    let standard_ref = parse_hole_standard_ref(decl, kind_kw.as_deref())?;
    let is_teardrop = opt_bool(decl, "teardrop")?.unwrap_or(false)
        || kind_kw
            .as_deref()
            .is_some_and(|k| k.eq_ignore_ascii_case("teardrop"))
        || decl.params.contains_key("overhang_angle")
        || decl.params.contains_key("overhang_angle_deg");

    let (kind, bore_diameter_mm) = if is_teardrop {
        if decl.params.contains_key("cbore_diameter")
            || decl.params.contains_key("csink_diameter")
            || decl.params.contains_key("pitch")
            || decl.params.contains_key("pitch_mm")
            || decl.params.contains_key("thread_pitch")
            || decl.params.contains_key("tip_angle")
        {
            return Err(FeatureError::InvalidParameter(format!(
                "teardrop hole {} `{}` cannot combine counterbore/countersink/tapped/tip_angle parameters",
                decl.id, decl.name
            )));
        }
        let diameter_mm = req_len(decl, params, &["diameter", "d"])?;
        let overhang_angle_deg =
            opt_deg(decl, params, &["overhang_angle_deg", "overhang_angle"])?.unwrap_or(45.0);
        if !overhang_angle_deg.is_finite()
            || overhang_angle_deg <= 0.0
            || overhang_angle_deg >= 90.0
        {
            return Err(FeatureError::InvalidParameter(format!(
                "teardrop overhang_angle_deg must be finite in (0, 90), got {overhang_angle_deg}"
            )));
        }
        let up_axis = opt_dir_vec3(decl, params, &["up_axis", "up"])?.unwrap_or([0.0, 0.0, 1.0]);
        (
            HoleKindSpec::Teardrop {
                diameter_mm,
                depth_mm,
                overhang_angle_deg,
                up_axis,
            },
            diameter_mm,
        )
    } else if let Some(ref std_ref) = standard_ref {
        let row = lookup_row(std_ref.system, &std_ref.size).ok_or_else(|| {
            FeatureError::InvalidParameter(format!(
                "unknown hole standard size `{}` in feature {} `{}`",
                std_ref.size, decl.id, decl.name
            ))
        })?;
        let mut h_kind = row.to_hole_kind_spec(std_ref.kind, std_ref.fit, depth_mm);
        if let Some(d_override) = opt_len(decl, params, &["diameter", "d"])? {
            match &mut h_kind {
                HoleKindSpec::Simple { diameter_mm, .. }
                | HoleKindSpec::Counterbore { diameter_mm, .. }
                | HoleKindSpec::Countersink { diameter_mm, .. } => *diameter_mm = d_override,
                HoleKindSpec::Tapped {
                    minor_diameter_mm, ..
                } => *minor_diameter_mm = d_override,
                HoleKindSpec::Teardrop { diameter_mm, .. } => *diameter_mm = d_override,
            }
        }
        let bore_d = match h_kind {
            HoleKindSpec::Simple { diameter_mm, .. }
            | HoleKindSpec::Counterbore { diameter_mm, .. }
            | HoleKindSpec::Countersink { diameter_mm, .. }
            | HoleKindSpec::Teardrop { diameter_mm, .. } => diameter_mm,
            HoleKindSpec::Tapped {
                minor_diameter_mm, ..
            } => minor_diameter_mm,
        };
        (h_kind, bore_d)
    } else if let Some(pitch_mm) = opt_len(decl, params, &["pitch", "pitch_mm", "thread_pitch"])? {
        let minor_diameter_mm = req_len(
            decl,
            params,
            &["minor_diameter", "minor_diameter_mm", "diameter", "d"],
        )?;
        (
            HoleKindSpec::Tapped {
                pitch_mm,
                minor_diameter_mm,
                depth_mm,
            },
            minor_diameter_mm,
        )
    } else {
        let diameter_mm = req_len(decl, params, &["diameter", "d"])?;
        let h_kind = if decl.params.contains_key("cbore_diameter") {
            HoleKindSpec::Counterbore {
                diameter_mm,
                depth_mm,
                cbore_diameter_mm: req_len(decl, params, &["cbore_diameter"])?,
                cbore_depth_mm: req_len(decl, params, &["cbore_depth"])?,
            }
        } else if decl.params.contains_key("csink_diameter") {
            HoleKindSpec::Countersink {
                diameter_mm,
                depth_mm,
                csink_diameter_mm: req_len(decl, params, &["csink_diameter"])?,
                csink_angle_rad: req_angle(decl, params, &["csink_angle"])?,
            }
        } else {
            let tip_angle_rad = opt_angle(decl, params, &["tip_angle"])?;
            HoleKindSpec::Simple {
                diameter_mm,
                depth_mm,
                tip_angle_rad,
            }
        };
        (h_kind, diameter_mm)
    };

    let far_side_seat = parse_far_side_seat(decl, params, bore_diameter_mm)?;
    if far_side_seat.is_some() && depth_mm.is_some() {
        return Err(FeatureError::InvalidParameter(format!(
            "hole feature {} `{}` far_side_seat requires a through-hole (depth must be none/`through`)",
            decl.id, decl.name
        )));
    }

    let on_face = match opt_string(decl, "on_face") {
        Some(raw) => Some(parse_entity_anchor(&raw, EntityKindDto::Face)?),
        None => None,
    };
    let entry_point_mm = opt_len_vec3(decl, params, &["entry_point", "center", "origin"])?;
    let extra_entry_points_mm = if let Some(raw_pts) =
        opt_string(decl, "extra_entry_points").or_else(|| opt_string(decl, "extra_points"))
    {
        parse_len_points3(&raw_pts, params)?
    } else {
        Vec::new()
    };
    let face_offset_uv_mm = opt_len_vec2(decl, params, &["face_offset_uv", "uv_offset"])?;
    let direction = opt_dir_vec3(decl, params, &["direction", "dir"])?;

    if on_face.is_none() && (entry_point_mm.is_none() || direction.is_none()) {
        return Err(FeatureError::InvalidParameter(format!(
            "hole feature {} `{}` requires either `on_face` or both `entry_point` and `direction`",
            decl.id, decl.name
        )));
    }

    Ok(FeatureOp::Hole(HoleOp {
        target_body: default_body,
        on_face,
        entry_point_mm,
        face_offset_uv_mm,
        direction,
        kind,
        far_side_seat,
        standard: standard_ref,
        extra_entry_points_mm,
    }))
}

fn parse_hole_standard_ref(
    decl: &FeatureDecl,
    kind_kw: Option<&str>,
) -> Result<Option<HoleStandardRef>, FeatureError> {
    let std_raw = opt_string(decl, "standard").or_else(|| opt_string(decl, "hole_standard"));
    let size_raw = opt_string(decl, "size")
        .or_else(|| opt_string(decl, "thread_size"))
        .or_else(|| opt_string(decl, "fastener"));
    if std_raw.is_none() && size_raw.is_none() {
        return Ok(None);
    }
    let size = size_raw.ok_or_else(|| {
        FeatureError::InvalidParameter(format!(
            "hole feature {} `{}` specifies `standard` without `size`",
            decl.id, decl.name
        ))
    })?;
    let system = if let Some(raw) = std_raw {
        HoleStandardSystem::parse(&raw).ok_or_else(|| {
            FeatureError::InvalidParameter(format!(
                "unknown hole standard `{raw}` in feature {} `{}`",
                decl.id, decl.name
            ))
        })?
    } else if let Some(row) = lookup_row_any(&size) {
        row.system
    } else {
        return Err(FeatureError::InvalidParameter(format!(
            "unknown hole standard size `{size}` in feature {} `{}`",
            decl.id, decl.name
        )));
    };
    let fit = match opt_string(decl, "fit").or_else(|| opt_string(decl, "clearance_fit")) {
        Some(raw) => HoleFitClass::parse(&raw).ok_or_else(|| {
            FeatureError::InvalidParameter(format!(
                "unknown hole fit class `{raw}` in feature {} `{}`",
                decl.id, decl.name
            ))
        })?,
        None => HoleFitClass::Normal,
    };
    let raw_kind = kind_kw
        .map(str::to_string)
        .or_else(|| opt_string(decl, "hole_kind"));
    let kind = match raw_kind {
        Some(raw) => HoleStandardKind::parse(&raw).ok_or_else(|| {
            FeatureError::InvalidParameter(format!(
                "unknown standard hole kind `{raw}` in feature {} `{}`",
                decl.id, decl.name
            ))
        })?,
        None if decl.params.contains_key("cbore_diameter") => HoleStandardKind::Counterbore,
        None if decl.params.contains_key("csink_diameter") => HoleStandardKind::Countersink,
        None if decl.params.contains_key("pitch") || decl.params.contains_key("tapped") => {
            HoleStandardKind::Tapped
        }
        None => HoleStandardKind::Clearance,
    };
    Ok(Some(HoleStandardRef {
        system,
        size,
        fit,
        kind,
    }))
}

fn parse_far_side_seat(
    decl: &FeatureDecl,
    params: &ParameterTable,
    bore_diameter_mm: f64,
) -> Result<Option<FarSideSeatSpec>, FeatureError> {
    let mut cbore: Option<FarSideSeatSpec> = None;
    let mut csink: Option<FarSideSeatSpec> = None;

    if let Some(raw_cb) = opt_string(decl, "far_side_counterbore") {
        let clean = strip_quotes(raw_cb.trim());
        match clean.to_ascii_lowercase().as_str() {
            "false" | "0" | "no" => {}
            "true" | "1" | "yes" => {
                let d = req_mm_expr(
                    decl,
                    params,
                    &[
                        "far_side_cbore_diameter",
                        "far_side_counterbore_diameter",
                        "far_side_diameter",
                        "far_side_d",
                    ],
                )?;
                let depth = req_mm_expr(
                    decl,
                    params,
                    &[
                        "far_side_cbore_depth",
                        "far_side_counterbore_depth",
                        "far_side_depth",
                    ],
                )?;
                cbore = Some(FarSideSeatSpec::Counterbore {
                    diameter_mm: d,
                    depth_mm: depth,
                });
            }
            _ => {
                let unwrapped = clean
                    .strip_prefix("counterbore")
                    .or_else(|| clean.strip_prefix("cbore"))
                    .map(str::trim)
                    .unwrap_or(clean);
                let items = parse_bracket_items(unwrapped);
                if items.len() != 2 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "far_side_counterbore in feature {} `{}` expects `[diameter, depth]`, got `{clean}`",
                        decl.id, decl.name
                    )));
                }
                let d = eval_mm_expr(items[0], params)?;
                let depth = eval_mm_expr(items[1], params)?;
                cbore = Some(FarSideSeatSpec::Counterbore {
                    diameter_mm: d,
                    depth_mm: depth,
                });
            }
        }
    } else if decl.params.contains_key("far_side_cbore_diameter")
        || decl.params.contains_key("far_side_counterbore_diameter")
    {
        let d = req_mm_expr(
            decl,
            params,
            &["far_side_cbore_diameter", "far_side_counterbore_diameter"],
        )?;
        let depth = req_mm_expr(
            decl,
            params,
            &[
                "far_side_cbore_depth",
                "far_side_counterbore_depth",
                "far_side_depth",
            ],
        )?;
        cbore = Some(FarSideSeatSpec::Counterbore {
            diameter_mm: d,
            depth_mm: depth,
        });
    }

    if let Some(raw_cs) = opt_string(decl, "far_side_countersink") {
        let clean = strip_quotes(raw_cs.trim());
        match clean.to_ascii_lowercase().as_str() {
            "false" | "0" | "no" => {}
            "true" | "1" | "yes" => {
                let d = req_mm_expr(
                    decl,
                    params,
                    &[
                        "far_side_csink_diameter",
                        "far_side_countersink_diameter",
                        "far_side_diameter",
                        "far_side_d",
                    ],
                )?;
                let angle_deg = opt_deg(
                    decl,
                    params,
                    &[
                        "far_side_csink_angle",
                        "far_side_countersink_angle",
                        "far_side_angle_deg",
                        "far_side_angle",
                    ],
                )?
                .ok_or_else(|| {
                    missing_param(
                        decl,
                        "angle",
                        &["far_side_csink_angle", "far_side_angle_deg"],
                    )
                })?;
                csink = Some(FarSideSeatSpec::Countersink {
                    diameter_mm: d,
                    angle_deg,
                });
            }
            _ => {
                let unwrapped = clean
                    .strip_prefix("countersink")
                    .or_else(|| clean.strip_prefix("csink"))
                    .map(str::trim)
                    .unwrap_or(clean);
                let items = parse_bracket_items(unwrapped);
                if items.len() != 2 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "far_side_countersink in feature {} `{}` expects `[diameter, angle]`, got `{clean}`",
                        decl.id, decl.name
                    )));
                }
                let d = eval_mm_expr(items[0], params)?;
                let angle_deg = eval_deg_expr(items[1], params)?;
                csink = Some(FarSideSeatSpec::Countersink {
                    diameter_mm: d,
                    angle_deg,
                });
            }
        }
    } else if decl.params.contains_key("far_side_csink_diameter")
        || decl.params.contains_key("far_side_countersink_diameter")
    {
        let d = req_mm_expr(
            decl,
            params,
            &["far_side_csink_diameter", "far_side_countersink_diameter"],
        )?;
        let angle_deg = opt_deg(
            decl,
            params,
            &[
                "far_side_csink_angle",
                "far_side_countersink_angle",
                "far_side_angle_deg",
                "far_side_angle",
            ],
        )?
        .ok_or_else(|| {
            missing_param(
                decl,
                "angle",
                &["far_side_csink_angle", "far_side_angle_deg"],
            )
        })?;
        csink = Some(FarSideSeatSpec::Countersink {
            diameter_mm: d,
            angle_deg,
        });
    }

    let seat = match (cbore, csink) {
        (Some(_), Some(_)) => {
            return Err(FeatureError::InvalidParameter(format!(
                "hole feature {} `{}` cannot specify both far_side_counterbore and far_side_countersink",
                decl.id, decl.name
            )));
        }
        (Some(s), None) | (None, Some(s)) => s,
        (None, None) => return Ok(None),
    };
    match seat {
        FarSideSeatSpec::Counterbore {
            diameter_mm,
            depth_mm,
        } => {
            if !diameter_mm.is_finite() || diameter_mm <= bore_diameter_mm + 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "far_side_counterbore diameter ({diameter_mm}) must exceed main bore diameter ({bore_diameter_mm})"
                )));
            }
            if !depth_mm.is_finite() || depth_mm <= 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "far_side_counterbore depth ({depth_mm}) must be positive"
                )));
            }
            Ok(Some(seat))
        }
        FarSideSeatSpec::Countersink {
            diameter_mm,
            angle_deg,
        } => {
            if !diameter_mm.is_finite() || diameter_mm <= bore_diameter_mm + 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "far_side_countersink diameter ({diameter_mm}) must exceed main bore diameter ({bore_diameter_mm})"
                )));
            }
            if !angle_deg.is_finite() || angle_deg <= 0.0 || angle_deg >= 180.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "far_side_countersink angle_deg must be finite in (0, 180), got {angle_deg}"
                )));
            }
            Ok(Some(seat))
        }
    }
}

/// Parses a compact colon-delimited PTN anchor string (`[kind:]<feat_id>:<step>:<role>[:<index>]`).
pub fn parse_entity_anchor(
    raw: &str,
    default_kind: EntityKindDto,
) -> Result<EntityAnchor, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let parts: Vec<&str> = clean.split(':').collect();
    let (kind, rest): (EntityKindDto, &[&str]) = match parts.first().copied() {
        Some("face") => (EntityKindDto::Face, &parts[1..]),
        Some("edge") => (EntityKindDto::Edge, &parts[1..]),
        Some("vertex") => (EntityKindDto::Vertex, &parts[1..]),
        _ => (default_kind, &parts[..]),
    };

    if rest.len() < 3 {
        return Err(FeatureError::InvalidParameter(format!(
            "invalid PTN anchor `{raw}` (expected `[kind:]feature_id:step:role[:index]`)"
        )));
    }

    let feature_id = rest[0].parse::<u64>().map_err(|_| {
        FeatureError::InvalidParameter(format!("invalid PTN anchor feature_id in `{raw}`"))
    })?;
    let step = rest[1].parse::<u32>().map_err(|_| {
        FeatureError::InvalidParameter(format!("invalid PTN anchor step in `{raw}`"))
    })?;
    let role_kw = rest[2].to_ascii_lowercase();
    let role = match role_kw.as_str() {
        "cap_start" => LocalRole::CapStart {
            index: parse_opt_u32(rest.get(3).copied(), 0, raw)?,
        },
        "cap_end" => LocalRole::CapEnd {
            index: parse_opt_u32(rest.get(3).copied(), 0, raw)?,
        },
        "side" => LocalRole::Side {
            index: parse_opt_u32(rest.get(3).copied(), 0, raw)?,
        },
        "body" => LocalRole::Body {
            index: parse_opt_u32(rest.get(3).copied(), 0, raw)?,
        },
        "seam" => LocalRole::Seam {
            index: parse_opt_u32(rest.get(3).copied(), 0, raw)?,
        },
        "apex" => LocalRole::Apex {
            index: parse_opt_u32(rest.get(3).copied(), 0, raw)?,
        },
        "blend" => LocalRole::Blend {
            index: parse_opt_u32(rest.get(3).copied(), 0, raw)?,
        },
        "corner" => LocalRole::Corner {
            index: parse_opt_u32(rest.get(3).copied(), 0, raw)?,
        },
        "hole_wall" => LocalRole::Semantic {
            namespace: 1,
            code: 1,
        },
        "hole_cbore_wall" => LocalRole::Semantic {
            namespace: 1,
            code: 2,
        },
        "hole_seat" => LocalRole::Semantic {
            namespace: 1,
            code: 3,
        },
        "hole_bottom" => LocalRole::Semantic {
            namespace: 1,
            code: 4,
        },
        "hole_tip" => LocalRole::Semantic {
            namespace: 1,
            code: 5,
        },
        "semantic" => {
            let ns = rest
                .get(3)
                .ok_or_else(|| {
                    FeatureError::InvalidParameter(format!("missing namespace in `{raw}`"))
                })?
                .parse::<u16>()
                .map_err(|_| {
                    FeatureError::InvalidParameter(format!("invalid namespace in `{raw}`"))
                })?;
            let code = rest
                .get(4)
                .ok_or_else(|| FeatureError::InvalidParameter(format!("missing code in `{raw}`")))?
                .parse::<u32>()
                .map_err(|_| {
                    FeatureError::InvalidParameter(format!("invalid semantic code in `{raw}`"))
                })?;
            LocalRole::Semantic {
                namespace: ns,
                code,
            }
        }
        "intersection" => {
            let a_slot = parse_opt_u32(rest.get(3).copied(), 0, raw)?;
            let b_slot = parse_opt_u32(rest.get(4).copied(), 0, raw)?;
            let branch = parse_opt_u32(rest.get(5).copied(), 0, raw)?;
            LocalRole::Intersection {
                a_slot,
                b_slot,
                branch,
            }
        }
        other => {
            return Err(FeatureError::InvalidParameter(format!(
                "unknown PTN role `{other}` in `{raw}`"
            )));
        }
    };

    let c_kind = match kind {
        EntityKindDto::Face => EntityKind::Face,
        EntityKindDto::Edge => EntityKind::Edge,
        EntityKindDto::Vertex => EntityKind::Vertex,
    };
    let pref = PersistentRef::root(OriginFeature::new(feature_id, step), c_kind, role);
    Ok(EntityAnchor::from_persistent_ref(pref))
}

fn parse_opt_u32(tok: Option<&str>, default: u32, ctx: &str) -> Result<u32, FeatureError> {
    match tok {
        Some(s) => s.parse::<u32>().map_err(|_| {
            FeatureError::InvalidParameter(format!("invalid role index `{s}` in `{ctx}`"))
        }),
        None => Ok(default),
    }
}

pub(super) fn target_merge_preference(decl: &FeatureDecl) -> Result<Option<bool>, FeatureError> {
    if let Some(m) = opt_bool(decl, "merge")? {
        return Ok(Some(m));
    }
    if let Some(mode) = opt_string(decl, "mode") {
        match mode.trim().to_ascii_lowercase().as_str() {
            "merge" | "add" | "union" | "cut" => return Ok(Some(true)),
            "new" | "new_body" => return Ok(Some(false)),
            other => {
                return Err(FeatureError::InvalidParameter(format!(
                    "feature {} `{}` has unknown target mode `{other}`; expected `merge`, `add`, `union`, `cut`, `new`, or `new_body`",
                    decl.id, decl.name
                )));
            }
        }
    }
    Ok(None)
}

pub(super) fn missing_param(decl: &FeatureDecl, label: &str, keys: &[&str]) -> FeatureError {
    FeatureError::InvalidParameter(format!(
        "feature {} `{}` (kind `{}`) missing required {label} parameter `{}`",
        decl.id,
        decl.name,
        decl.kind,
        keys.join("`|`")
    ))
}

pub(super) fn opt_string(decl: &FeatureDecl, key: &str) -> Option<String> {
    decl.params
        .get(key)
        .map(|v| strip_quotes(v.trim()).to_string())
}

pub(super) fn req_string(decl: &FeatureDecl, keys: &[&str]) -> Result<String, FeatureError> {
    for k in keys {
        if let Some(v) = decl.params.get(*k) {
            return Ok(strip_quotes(v.trim()).to_string());
        }
    }
    Err(missing_param(decl, "parameter", keys))
}

pub(super) fn opt_bool(decl: &FeatureDecl, key: &str) -> Result<Option<bool>, FeatureError> {
    let Some(raw) = decl.params.get(key) else {
        return Ok(None);
    };
    match strip_quotes(raw.trim()).to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Ok(Some(true)),
        "false" | "0" | "no" => Ok(Some(false)),
        other => Err(FeatureError::InvalidParameter(format!(
            "invalid boolean `{other}` for `{key}` in feature {}",
            decl.id
        ))),
    }
}

pub(super) fn opt_body_id(
    decl: &FeatureDecl,
    keys: &[&str],
) -> Result<Option<BodyId>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            let id = strip_quotes(raw.trim())
                .parse::<u64>()
                .map(BodyId)
                .map_err(|_| {
                    FeatureError::InvalidParameter(format!(
                        "invalid body id `{raw}` for `{k}` in feature {}",
                        decl.id
                    ))
                })?;
            return Ok(Some(id));
        }
    }
    Ok(None)
}

pub(super) fn req_body_id(decl: &FeatureDecl, keys: &[&str]) -> Result<BodyId, FeatureError> {
    opt_body_id(decl, keys)?.ok_or_else(|| missing_param(decl, "body id", keys))
}

pub(super) fn opt_usize(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<Option<usize>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            let qty = params.eval_expr(strip_quotes(raw.trim()))?;
            if qty.dim != Dimension::DIMENSIONLESS {
                return Err(FeatureError::InvalidParameter(format!(
                    "integer parameter `{k}` must be dimensionless, got {}",
                    qty.dim
                )));
            }
            let rounded = qty.value.round();
            if rounded < 0.0 || (qty.value - rounded).abs() > 1e-9 {
                return Err(FeatureError::InvalidParameter(format!(
                    "parameter `{k}` must be a non-negative integer, got {}",
                    qty.value
                )));
            }
            return Ok(Some(rounded as usize));
        }
    }
    Ok(None)
}

pub(super) fn req_usize(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<usize, FeatureError> {
    opt_usize(decl, params, keys)?.ok_or_else(|| missing_param(decl, "count", keys))
}

pub(super) fn opt_len(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<Option<f64>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            let val = eval_len_expr(strip_quotes(raw.trim()), params).map_err(|err| match err {
                FeatureError::Model(_) => err,
                other => FeatureError::InvalidParameter(format!(
                    "feature {} `{}` invalid length `{raw}` for `{k}`: {other}",
                    decl.id, decl.name
                )),
            })?;
            return Ok(Some(val));
        }
    }
    Ok(None)
}

pub(super) fn req_len(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<f64, FeatureError> {
    opt_len(decl, params, keys)?.ok_or_else(|| missing_param(decl, "length", keys))
}

pub(super) fn opt_angle(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<Option<f64>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            return Ok(Some(eval_angle_expr(strip_quotes(raw.trim()), params)?));
        }
    }
    Ok(None)
}

pub(super) fn opt_deg(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<Option<f64>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            return Ok(Some(eval_deg_expr(raw, params)?));
        }
    }
    Ok(None)
}

fn eval_deg_expr(expr_text: &str, params: &ParameterTable) -> Result<f64, FeatureError> {
    let qty = params.eval_expr(strip_quotes(expr_text.trim()))?;
    if qty.dim == Dimension::DIMENSIONLESS {
        Ok(qty.value)
    } else {
        Ok(to_unit(qty, Unit::Deg)?)
    }
}

fn eval_mm_expr(expr_text: &str, params: &ParameterTable) -> Result<f64, FeatureError> {
    let qty = params.eval_expr(strip_quotes(expr_text.trim()))?;
    if qty.dim == Dimension::DIMENSIONLESS {
        Ok(qty.value)
    } else {
        Ok(to_unit(qty, Unit::Mm)?)
    }
}

pub(super) fn opt_mm_expr(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<Option<f64>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            return Ok(Some(eval_mm_expr(raw, params)?));
        }
    }
    Ok(None)
}

fn req_mm_expr(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<f64, FeatureError> {
    opt_mm_expr(decl, params, keys)?.ok_or_else(|| missing_param(decl, "length", keys))
}

fn parse_single_vertex_selector(
    raw: &str,
    params: &ParameterTable,
    tol_mm: f64,
) -> Result<VertexSelector, FeatureError> {
    let t = strip_quotes(raw.trim());
    if let Some(pt_raw) = t.strip_prefix("near:") {
        Ok(VertexSelector::NearPoint {
            point_mm: parse_len_vec3_str(pt_raw, params)?,
            tolerance_mm: tol_mm,
        })
    } else if t.starts_with('[') || t.starts_with('(') {
        Ok(VertexSelector::NearPoint {
            point_mm: parse_len_vec3_str(t, params)?,
            tolerance_mm: tol_mm,
        })
    } else {
        Ok(VertexSelector::Anchor(Box::new(parse_entity_anchor(
            t,
            EntityKindDto::Vertex,
        )?)))
    }
}

pub(super) fn parse_feature_id_list(
    decl: &FeatureDecl,
    keys: &[&str],
) -> Result<Vec<FeatureId>, FeatureError> {
    for k in keys {
        if let Some(raw) = opt_string(decl, k) {
            let inner = raw.trim().trim_start_matches('[').trim_end_matches(']');
            let mut out = Vec::new();
            for tok in inner.split([',', ';']) {
                let clean = strip_quotes(tok.trim());
                if clean.is_empty() {
                    continue;
                }
                let id = clean.parse::<u64>().map(FeatureId).map_err(|_| {
                    FeatureError::InvalidParameter(format!(
                        "invalid feature id `{clean}` in `{k}` of feature {}",
                        decl.id
                    ))
                })?;
                out.push(id);
            }
            return Ok(out);
        }
    }
    Ok(Vec::new())
}

pub(super) fn parse_body_id_list(
    decl: &FeatureDecl,
    keys: &[&str],
) -> Result<Vec<BodyId>, FeatureError> {
    for k in keys {
        if let Some(raw) = opt_string(decl, k) {
            let inner = raw.trim().trim_start_matches('[').trim_end_matches(']');
            let mut out = Vec::new();
            for tok in inner.split([',', ';']) {
                let clean = strip_quotes(tok.trim());
                if clean.is_empty() {
                    continue;
                }
                let id = clean.parse::<u64>().map(BodyId).map_err(|_| {
                    FeatureError::InvalidParameter(format!(
                        "invalid body id `{clean}` in `{k}` of feature {}",
                        decl.id
                    ))
                })?;
                out.push(id);
            }
            return Ok(out);
        }
    }
    Ok(Vec::new())
}

pub(super) fn parse_skip_linear_indices(decl: &FeatureDecl) -> Result<Vec<usize>, FeatureError> {
    let Some(raw) = opt_string(decl, "skip_instances").or_else(|| opt_string(decl, "skip")) else {
        return Ok(Vec::new());
    };
    let inner = raw.trim().trim_start_matches('[').trim_end_matches(']');
    let mut out = Vec::new();
    for tok in inner.split([',', ';']) {
        let clean = strip_quotes(tok.trim());
        if clean.is_empty() {
            continue;
        }
        let idx = clean.parse::<usize>().map_err(|_| {
            FeatureError::InvalidParameter(format!(
                "invalid skip index `{clean}` in feature {}",
                decl.id
            ))
        })?;
        out.push(idx);
    }
    Ok(out)
}

pub(super) fn parse_skip_grid_indices(
    decl: &FeatureDecl,
) -> Result<Vec<(usize, usize)>, FeatureError> {
    let Some(raw) = opt_string(decl, "skip_instances").or_else(|| opt_string(decl, "skip")) else {
        return Ok(Vec::new());
    };
    let inner = raw.trim().trim_start_matches('[').trim_end_matches(']');
    let mut out = Vec::new();
    for tok in inner.split([',', ';']) {
        let clean = strip_quotes(tok.trim());
        if clean.is_empty() {
            continue;
        }
        if let Some((a, b)) = clean.split_once(':') {
            let i = a.trim().parse::<usize>().map_err(|_| {
                FeatureError::InvalidParameter(format!(
                    "invalid skip grid index `{clean}` in feature {}",
                    decl.id
                ))
            })?;
            let j = b.trim().parse::<usize>().map_err(|_| {
                FeatureError::InvalidParameter(format!(
                    "invalid skip grid index `{clean}` in feature {}",
                    decl.id
                ))
            })?;
            out.push((i, j));
        } else {
            let i = clean.parse::<usize>().map_err(|_| {
                FeatureError::InvalidParameter(format!(
                    "invalid skip index `{clean}` in feature {}",
                    decl.id
                ))
            })?;
            out.push((i, 0));
        }
    }
    Ok(out)
}

pub(super) fn parse_extrude_direction2(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<Option<ExtrudeDirection2>, FeatureError> {
    let dist2 = opt_len(
        decl,
        params,
        &["direction2_distance", "dir2_distance", "distance2"],
    )?;
    let cond2_raw = opt_string(decl, "direction2_end_condition")
        .or_else(|| opt_string(decl, "dir2_end_condition"));
    let face2_raw = opt_string(decl, "direction2_up_to_face");
    if dist2.is_none() && cond2_raw.is_none() && face2_raw.is_none() {
        return Ok(None);
    }
    let tol_mm = opt_len(decl, params, &["face_tol", "tolerance"])?.unwrap_or(1e-3);
    let end_condition = if let Some(raw_f) = face2_raw {
        ExtrudeEndCondition::UpToFace(parse_single_face_selector(&raw_f, params, tol_mm)?)
    } else if let Some(raw_c) = cond2_raw {
        parse_end_condition_string(
            &raw_c,
            decl,
            params,
            tol_mm,
            &["direction2_surface_offset", "dir2_offset"],
        )?
    } else {
        ExtrudeEndCondition::Blind
    };
    let draft_deg = opt_deg(
        decl,
        params,
        &[
            "direction2_draft_deg",
            "direction2_draft",
            "direction2_draft_angle",
            "dir2_draft",
            "dir2_draft_deg",
            "dir2_draft_angle",
        ],
    )?;
    Ok(Some(ExtrudeDirection2 {
        end_condition,
        distance_mm: dist2.unwrap_or(0.0),
        draft_deg,
    }))
}

fn parse_end_condition_string(
    raw: &str,
    decl: &FeatureDecl,
    params: &ParameterTable,
    tol_mm: f64,
    offset_keys: &[&str],
) -> Result<ExtrudeEndCondition, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let lower = clean.to_ascii_lowercase();
    if lower == "blind" {
        return Ok(ExtrudeEndCondition::Blind);
    }
    if lower == "through_all" || lower == "through" {
        return Ok(ExtrudeEndCondition::ThroughAll);
    }
    if lower == "up_to_next" || lower == "next" {
        return Ok(ExtrudeEndCondition::UpToNext);
    }
    if let Some(rest) = clean
        .strip_prefix("up_to_vertex:")
        .or_else(|| clean.strip_prefix("vertex:"))
    {
        let sel = parse_single_vertex_selector(rest.trim(), params, tol_mm)?;
        return Ok(ExtrudeEndCondition::UpToVertex(sel));
    }
    if let Some(rest) = clean
        .strip_prefix("offset_from_surface:")
        .or_else(|| clean.strip_prefix("offset:"))
    {
        let face = parse_single_face_selector(rest.trim(), params, tol_mm)?;
        let offset_mm = opt_len(decl, params, offset_keys)?.unwrap_or(0.0);
        return Ok(ExtrudeEndCondition::OffsetFromSurface { face, offset_mm });
    }
    if lower == "offset_from_surface" {
        let raw_face = req_string(decl, &["up_to_face", "offset_face", "surface"])?;
        let face = parse_single_face_selector(&raw_face, params, tol_mm)?;
        let offset_mm = req_len(decl, params, offset_keys)?;
        return Ok(ExtrudeEndCondition::OffsetFromSurface { face, offset_mm });
    }
    if let Some(rest) = clean
        .strip_prefix("up_to_face:")
        .or_else(|| clean.strip_prefix("up_to:"))
    {
        let sel = parse_single_face_selector(rest.trim(), params, tol_mm)?;
        return Ok(ExtrudeEndCondition::UpToFace(sel));
    }
    Err(FeatureError::InvalidParameter(format!(
        "invalid end_condition `{clean}` in feature {} `{}`",
        decl.id, decl.name
    )))
}

pub(super) fn parse_extrude_end_condition(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<ExtrudeEndCondition, FeatureError> {
    let tol_mm = opt_len(decl, params, &["face_tol", "tolerance"])?.unwrap_or(1e-3);
    if let Some(raw_vtx) = opt_string(decl, "up_to_vertex") {
        let sel = parse_single_vertex_selector(&raw_vtx, params, tol_mm)?;
        return Ok(ExtrudeEndCondition::UpToVertex(sel));
    }
    if opt_bool(decl, "up_to_next")?.unwrap_or(false) {
        return Ok(ExtrudeEndCondition::UpToNext);
    }
    if let Some(offset_mm) = opt_len(
        decl,
        params,
        &["surface_offset", "offset_from_surface_mm", "face_offset"],
    )? {
        let raw_face = req_string(decl, &["up_to_face", "offset_face", "surface"])?;
        let face = parse_single_face_selector(&raw_face, params, tol_mm)?;
        return Ok(ExtrudeEndCondition::OffsetFromSurface { face, offset_mm });
    }
    if let Some(raw_face) = opt_string(decl, "up_to_face") {
        let sel = parse_single_face_selector(&raw_face, params, tol_mm)?;
        return Ok(ExtrudeEndCondition::UpToFace(sel));
    }
    if opt_bool(decl, "through_all")?.unwrap_or(false) {
        return Ok(ExtrudeEndCondition::ThroughAll);
    }
    if let Some(raw) = opt_string(decl, "end_condition") {
        return parse_end_condition_string(
            &raw,
            decl,
            params,
            tol_mm,
            &["surface_offset", "offset_from_surface_mm", "face_offset"],
        );
    }
    Ok(ExtrudeEndCondition::Blind)
}

fn req_angle(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<f64, FeatureError> {
    opt_angle(decl, params, keys)?.ok_or_else(|| missing_param(decl, "angle", keys))
}

pub(super) fn opt_len_vec2(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<Option<[f64; 2]>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            return Ok(Some(parse_len_vec2_str(raw, params)?));
        }
    }
    Ok(None)
}

pub(super) fn opt_len_vec3(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<Option<[f64; 3]>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            return Ok(Some(parse_len_vec3_str(raw, params)?));
        }
    }
    Ok(None)
}

pub(super) fn req_len_vec3(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<[f64; 3], FeatureError> {
    opt_len_vec3(decl, params, keys)?.ok_or_else(|| missing_param(decl, "3D point", keys))
}

pub(super) fn opt_dir_vec3(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<Option<[f64; 3]>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            return Ok(Some(parse_dir_vec3_str(raw, params)?));
        }
    }
    Ok(None)
}

pub(super) fn req_dir_vec3(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<[f64; 3], FeatureError> {
    opt_dir_vec3(decl, params, keys)?.ok_or_else(|| missing_param(decl, "direction", keys))
}

pub(super) fn eval_len_expr(expr_text: &str, params: &ParameterTable) -> Result<f64, FeatureError> {
    let qty = params.eval_expr(expr_text)?;
    if qty.dim == Dimension::DIMENSIONLESS {
        let with_default = Quantity::from_unit(qty.value, params.default_unit())?;
        return Ok(to_unit(with_default, Unit::Mm)?);
    }
    Ok(to_unit(qty, Unit::Mm)?)
}

fn eval_angle_expr(expr_text: &str, params: &ParameterTable) -> Result<f64, FeatureError> {
    let qty = params.eval_expr(expr_text)?;
    if qty.dim == Dimension::DIMENSIONLESS {
        return Ok(qty.value);
    }
    Ok(to_unit(qty, Unit::Rad)?)
}

fn parse_len_vec2_str(raw: &str, params: &ParameterTable) -> Result<[f64; 2], FeatureError> {
    let parts = parse_bracket_items(raw);
    if parts.len() != 2 {
        return Err(FeatureError::InvalidParameter(format!(
            "expected 2D length vector `(u, v)` or `[u, v]` (for example `(10, 20)`), got `{raw}`"
        )));
    }
    Ok([
        eval_len_expr(parts[0], params)?,
        eval_len_expr(parts[1], params)?,
    ])
}

pub(super) fn parse_len_vec3_str(
    raw: &str,
    params: &ParameterTable,
) -> Result<[f64; 3], FeatureError> {
    let parts = parse_bracket_items(raw);
    if parts.len() != 3 {
        return Err(FeatureError::InvalidParameter(format!(
            "expected 3D length vector `(x, y, z)` or `[x, y, z]` (for example `(0, 0, 0)`), got `{raw}`"
        )));
    }
    Ok([
        eval_len_expr(parts[0], params)?,
        eval_len_expr(parts[1], params)?,
        eval_len_expr(parts[2], params)?,
    ])
}

fn parse_dir_vec3_str(raw: &str, params: &ParameterTable) -> Result<[f64; 3], FeatureError> {
    let clean = strip_quotes(raw.trim());
    match clean.to_ascii_lowercase().as_str() {
        "x" | "+x" => return Ok([1.0, 0.0, 0.0]),
        "-x" => return Ok([-1.0, 0.0, 0.0]),
        "y" | "+y" => return Ok([0.0, 1.0, 0.0]),
        "-y" => return Ok([0.0, -1.0, 0.0]),
        "z" | "+z" => return Ok([0.0, 0.0, 1.0]),
        "-z" => return Ok([0.0, 0.0, -1.0]),
        _ => {}
    }
    let parts = parse_bracket_items(raw);
    if parts.len() != 3 {
        return Err(FeatureError::InvalidParameter(format!(
            "expected 3D direction vector `(dx, dy, dz)`, `[dx, dy, dz]`, or axis name (`+x`/`-x`/`+y`/`-y`/`+z`/`-z`), got `{raw}`"
        )));
    }
    let mut out = [0.0_f64; 3];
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
    Ok(out)
}

pub(super) fn parse_len_points2(
    raw: &str,
    params: &ParameterTable,
) -> Result<Vec<[f64; 2]>, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let inner = clean
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(clean);
    let items = split_top_level_items(inner, ',');
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(parse_len_vec2_str(item, params)?);
    }
    Ok(out)
}

pub(super) fn parse_bracket_items(raw: &str) -> Vec<&str> {
    let clean = strip_quotes(raw.trim());
    let inner = clean
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .or_else(|| clean.strip_prefix('(').and_then(|s| s.strip_suffix(')')))
        .unwrap_or(clean);
    split_top_level_items(inner, ',')
}

pub(super) fn split_top_level_items(s: &str, sep: char) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth_paren = 0usize;
    let mut depth_bracket = 0usize;
    let mut start = 0usize;

    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => depth_paren += 1,
            ')' => depth_paren = depth_paren.saturating_sub(1),
            '[' => depth_bracket += 1,
            ']' => depth_bracket = depth_bracket.saturating_sub(1),
            c if c == sep && depth_paren == 0 && depth_bracket == 0 => {
                out.push(s[start..idx].trim());
                start = idx + ch.len_utf8();
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() || !out.is_empty() {
        out.push(tail);
    }
    out
}

pub(super) fn strip_quotes(s: &str) -> &str {
    s.strip_prefix('"')
        .and_then(|inner| inner.strip_suffix('"'))
        .unwrap_or(s)
}
