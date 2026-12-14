//! Top-level CST feature dispatcher and solid/primitive/pattern parsers.

use std::f64::consts::TAU;

use calibr_model::{
    BodyId, Dimension, EntityKindDto, FeatureDecl, FeatureId, ParameterTable, Unit, to_unit,
};

use crate::direct_edit::DirectEditOp;
use crate::error::FeatureError;

use super::parse_helpers::{
    eval_len_expr, missing_param, opt_angle, opt_body_id, opt_bool, opt_deg, opt_dir_vec3, opt_len,
    opt_len_vec2, opt_len_vec3, opt_mm_expr, opt_string, opt_usize, parse_body_id_list,
    parse_bracket_items, parse_edge_selectors, parse_entity_anchor, parse_extrude_direction2,
    parse_extrude_end_condition, parse_face_selectors, parse_feature_id_list, parse_hole_op,
    parse_len_points_2d_or_3d, parse_len_points2, parse_len_points3, parse_len_vec3_str,
    parse_loft_end_condition, parse_nurbs_section_expr, parse_origin_edge_spec,
    parse_radius_law_expr, parse_radius_law_from_decl, parse_single_edge_selector,
    parse_skip_grid_indices, parse_skip_linear_indices, req_body_id, req_dir_vec3, req_len,
    req_len_vec3, req_string, req_usize, split_top_level_items, strip_quotes,
    target_merge_preference,
};
use super::sheet_metal::{
    opt_dir_vec2, parse_sheet_base_flange_op, parse_sheet_chained_flange_op,
    parse_sheet_contour_flange_op, parse_sheet_edge_flange_op, parse_sheet_hem_op,
    parse_sheet_jog_op, parse_single_face_selector,
};
use super::solid::{
    AlignMode, AlignSpec, BodyRole, BooleanKind, BooleanOpSpec, ChamferMode, ChamferOp,
    CircularPatternOp, ConeSpec, DatumAxisSource, DatumAxisSpec, DatumPlaneRef, DatumPlaneSpec,
    DatumPointSource, DatumPointSpec, DraftSpec, DropToWorkplaneSpec, EdgeSelection, EdgeSelector,
    ExtrudeEndCondition, ExtrudeOp, FeatureOp, FeatureTargetBody, FilletOp, FilletRadiusLaw,
    GroupSpec, HelixThreadSpec, LinearPatternOp, MirrorOp, NurbsLoftEndCondition,
    NurbsLoftFeatureSpec, NurbsSectionSpec, NurbsSweepFeatureSpec, OffsetSolidSpec, PrismSpec,
    ProfileHoleSpec, ProfileSource, RevolveOp, RibSide, RibSpec, ShellSpec, SketchFeatureOp,
    SketchPlaneSpec, SphereSpec, Text3dSpec, ThreadClearancePreset, TorusSpec, VariableFilletSpec,
    WedgeSpec, default_tangent_angle_tol_deg,
};
use super::surface::{
    parse_boundary_surface_op, parse_loft_surface_op, parse_surface_extend_op,
    parse_surface_knit_op, parse_surface_trim_op, parse_sweep_surface_op, parse_thicken_op,
};

/// Parses a CST [`FeatureDecl`] and resolved [`ParameterTable`] into a typed [`FeatureOp`].
pub fn parse_feature_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<FeatureOp, FeatureError> {
    let default_body = decl.body.unwrap_or(BodyId(1));
    let kind = decl.kind.trim().to_ascii_lowercase();

    match kind.as_str() {
        "sketch" => {
            let inline_profile = if decl.params.contains_key("width")
                || decl.params.contains_key("radius")
                || decl.params.contains_key("diameter")
                || decl.params.contains_key("points")
            {
                Some(parse_profile_source(decl, params, None)?)
            } else {
                None
            };
            let name = opt_string(decl, "name").unwrap_or_else(|| decl.name.clone());
            Ok(FeatureOp::Sketch(SketchFeatureOp {
                name,
                inline_profile,
            }))
        }
        "box" => parse_box_op(decl, params, default_body),
        "cylinder" => parse_cylinder_op(decl, params, default_body),
        "extrude_rect" => parse_extrude_rect_op(decl, params, default_body),
        "extrude" | "cut" => {
            let cut = kind == "cut" || opt_bool(decl, "cut")?.unwrap_or(false);
            let end_condition = parse_extrude_end_condition(decl, params)?;
            let distance_mm = match end_condition {
                ExtrudeEndCondition::Blind => {
                    let d = req_len(decl, params, &["distance", "depth", "thickness", "height"])?;
                    if d <= 0.0 {
                        return Err(FeatureError::InvalidParameter(format!(
                            "feature {} `{}` distance must be positive, got {d}",
                            decl.id, decl.name
                        )));
                    }
                    d
                }
                ExtrudeEndCondition::ThroughAll
                | ExtrudeEndCondition::UpToFace(_)
                | ExtrudeEndCondition::UpToNext
                | ExtrudeEndCondition::UpToVertex(_)
                | ExtrudeEndCondition::OffsetFromSurface { .. } => {
                    opt_len(decl, params, &["distance", "depth", "thickness", "height"])?
                        .unwrap_or(0.0)
                }
            };
            let symmetric = opt_bool(decl, "symmetric")?.unwrap_or(false);
            let draft_deg = opt_deg(decl, params, &["draft_deg", "draft", "draft_angle"])?;
            let thin_wall_mm = opt_len(decl, params, &["thin_wall_mm", "thin_wall", "wall"])?;
            let neg_depth = opt_len(decl, params, &["neg_depth", "depth_neg", "back_depth"])?;
            let direction2 = parse_extrude_direction2(decl, params)?;
            let profile = parse_profile_source(decl, params, Some(decl.name.clone()))?;
            let target = resolve_generative_target(decl, default_body, cut)?;
            let role = opt_body_role(decl)?;
            Ok(FeatureOp::Extrude(ExtrudeOp {
                profile,
                distance_mm,
                symmetric,
                cut,
                target,
                role,
                draft_deg,
                thin_wall_mm,
                neg_depth,
                end_condition,
                direction2,
            }))
        }
        "revolve" => {
            let cut = opt_bool(decl, "cut")?.unwrap_or(false);
            let profile = parse_profile_source(decl, params, Some(decl.name.clone()))?;
            let axis_origin_mm =
                opt_len_vec3(decl, params, &["axis_origin", "origin"])?.unwrap_or([0.0, 0.0, 0.0]);
            let axis_dir =
                opt_dir_vec3(decl, params, &["axis_dir", "axis"])?.unwrap_or([0.0, 1.0, 0.0]);
            let angle_rad = opt_angle(decl, params, &["angle", "sweep"])?.unwrap_or(TAU);
            let symmetric = opt_bool(decl, "symmetric")?.unwrap_or(false);
            let thin_wall_mm = opt_len(decl, params, &["thin_wall_mm", "thin_wall", "wall"])?;
            let end_condition = if decl.params.contains_key("up_to_face")
                || decl.params.contains_key("end_condition")
            {
                Some(parse_extrude_end_condition(decl, params)?)
            } else {
                None
            };
            let target = resolve_generative_target(decl, default_body, cut)?;
            let role = opt_body_role(decl)?;
            Ok(FeatureOp::Revolve(RevolveOp {
                profile,
                axis_origin_mm,
                axis_dir,
                angle_rad,
                cut,
                target,
                role,
                symmetric,
                thin_wall_mm,
                end_condition,
            }))
        }
        "sphere" => parse_sphere_op(decl, params, default_body),
        "cone" | "frustum" => parse_cone_op(decl, params, default_body),
        "torus" => parse_torus_op(decl, params, default_body),
        "wedge" => parse_wedge_op(decl, params, default_body),
        "prism" | "polygon_prism" => parse_prism_op(decl, params, default_body),
        "text3d" | "text_3d" | "text" => parse_text3d_op(decl, params, default_body),
        "group" => parse_group_op(decl, default_body),
        "align" => parse_align_op(decl),
        "drop_to_workplane" | "drop" => parse_drop_to_workplane_op(decl, params, default_body),
        "hole" => parse_hole_op(decl, params, default_body),
        "fillet" => {
            let tol_mm = opt_len(decl, params, &["edge_tol", "tolerance"])?.unwrap_or(1e-3);
            let tangent_chain = opt_bool(decl, "tangent_chain")?.unwrap_or(false);
            let tangent_angle_tol_deg =
                opt_deg(decl, params, &["tangent_angle_tol_deg", "tangent_tol"])?
                    .unwrap_or_else(default_tangent_angle_tol_deg);
            let variable_radii = if let Some(raw_laws) =
                opt_string(decl, "variable_radii").or_else(|| opt_string(decl, "edge_laws"))
            {
                parse_edge_laws_list(&raw_laws, params, tol_mm, decl.id)?
            } else {
                Vec::new()
            };
            let radius_mm = if variable_radii.is_empty() {
                req_len(decl, params, &["radius", "r"])?
            } else {
                opt_len(decl, params, &["radius", "r"])?.unwrap_or(1.0)
            };
            let edges = if decl.params.contains_key("edges") {
                parse_edge_selection(decl, params)?
            } else if !variable_radii.is_empty() {
                EdgeSelection::AllEdges
            } else {
                parse_edge_selection(decl, params)?
            };
            Ok(FeatureOp::Fillet(FilletOp {
                target_body: default_body,
                edges,
                radius_mm,
                tangent_chain,
                tangent_angle_tol_deg,
                variable_radii,
            }))
        }
        "chamfer" => {
            let tangent_chain = opt_bool(decl, "tangent_chain")?.unwrap_or(false);
            let tangent_angle_tol_deg =
                opt_deg(decl, params, &["tangent_angle_tol_deg", "tangent_tol"])?
                    .unwrap_or_else(default_tangent_angle_tol_deg);
            let (d1_mm, d2_mm, mode) = if let Some(angle_deg) =
                opt_deg(decl, params, &["angle", "angle_deg", "chamfer_angle"])?
            {
                if !angle_deg.is_finite() || angle_deg <= 0.0 || angle_deg >= 90.0 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "chamfer feature {} angle_deg must be in (0, 90), got {angle_deg}",
                        decl.id
                    )));
                }
                let dist = req_len(decl, params, &["distance", "setback", "d", "d1"])?;
                let d2 = dist * angle_deg.to_radians().tan();
                (
                    dist,
                    d2,
                    ChamferMode::DistanceAngle {
                        distance_mm: dist,
                        angle_deg,
                    },
                )
            } else if decl.params.contains_key("d1") || decl.params.contains_key("d2") {
                let d1 = req_len(decl, params, &["d1"])?;
                let d2 = opt_len(decl, params, &["d2"])?.unwrap_or(d1);
                (d1, d2, ChamferMode::TwoDistances)
            } else {
                let d = req_len(decl, params, &["distance", "setback", "d"])?;
                (d, d, ChamferMode::TwoDistances)
            };
            let edges = parse_edge_selection(decl, params)?;
            Ok(FeatureOp::Chamfer(ChamferOp {
                target_body: default_body,
                edges,
                d1_mm,
                d2_mm,
                mode,
                tangent_chain,
                tangent_angle_tol_deg,
            }))
        }
        "boolean" => {
            let op_raw = req_string(decl, &["op", "kind", "operation"])?.to_ascii_lowercase();
            let op = match op_raw.as_str() {
                "union" | "add" | "fuse" => BooleanKind::Union,
                "difference" | "diff" | "cut" | "subtract" => BooleanKind::Difference,
                "intersection" | "intersect" | "common" => BooleanKind::Intersection,
                other => {
                    return Err(FeatureError::InvalidParameter(format!(
                        "unknown boolean operation `{other}` in feature {}",
                        decl.id
                    )));
                }
            };
            let target_body =
                opt_body_id(decl, &["target", "target_body"])?.unwrap_or(default_body);
            let tool_body = req_body_id(decl, &["tool", "tool_body"])?;
            let consume_tool = opt_bool(decl, "consume_tool")?.unwrap_or(true);
            Ok(FeatureOp::Boolean(BooleanOpSpec {
                target_body,
                tool_body,
                op,
                consume_tool,
            }))
        }
        "linear_pattern" => parse_linear_pattern_op(decl, params, default_body),
        "circular_pattern" => parse_circular_pattern_op(decl, params, default_body),
        "mirror" => {
            let source_body =
                opt_body_id(decl, &["source", "source_body"])?.unwrap_or(default_body);
            let merge = target_merge_preference(decl)?.unwrap_or(true);
            let keep_original = opt_bool(decl, "keep_original")?.unwrap_or(true);
            let plane_origin_mm =
                opt_len_vec3(decl, params, &["plane_origin", "origin"])?.unwrap_or([0.0, 0.0, 0.0]);
            let plane_normal = parse_mirror_normal(decl, params)?;
            let target = match opt_body_id(decl, &["target", "target_body"])? {
                Some(tid) if merge => FeatureTargetBody::MergeInto(tid),
                Some(tid) => FeatureTargetBody::NewBody(tid),
                None if merge && keep_original => FeatureTargetBody::MergeInto(source_body),
                None => FeatureTargetBody::NewBody(default_body),
            };
            let source_features = parse_feature_id_list(decl, &["source_features", "features"])?;
            let extra_bodies = parse_body_id_list(decl, &["extra_bodies", "bodies"])?;
            Ok(FeatureOp::Mirror(MirrorOp {
                source_body,
                target,
                plane_origin_mm,
                plane_normal,
                keep_original,
                merge,
                source_features,
                extra_bodies,
            }))
        }
        "offset_face" => {
            let target_str = req_string(decl, &["target", "face"])?;
            let target = parse_entity_anchor(&target_str, EntityKindDto::Face)?;
            let distance_mm = req_len(decl, params, &["distance", "offset"])?;
            Ok(FeatureOp::DirectEdit {
                target_body: default_body,
                op: DirectEditOp::OffsetFace {
                    target,
                    distance_mm,
                },
            })
        }
        "move_face" => {
            let target_str = req_string(decl, &["target", "face"])?;
            let target = parse_entity_anchor(&target_str, EntityKindDto::Face)?;
            let delta_mm = req_len_vec3(decl, params, &["delta", "translation"])?;
            Ok(FeatureOp::DirectEdit {
                target_body: default_body,
                op: DirectEditOp::MoveFace { target, delta_mm },
            })
        }
        "delete_face" => {
            let target_str = req_string(decl, &["target", "face"])?;
            let target = parse_entity_anchor(&target_str, EntityKindDto::Face)?;
            Ok(FeatureOp::DirectEdit {
                target_body: default_body,
                op: DirectEditOp::DeleteFace { target },
            })
        }
        "draft_face" => {
            let target_str = req_string(decl, &["face_ref", "target", "face"])?;
            let face_ref = parse_entity_anchor(&target_str, EntityKindDto::Face)?;
            let pull_direction = opt_dir_vec3(
                decl,
                params,
                &["pull_direction", "pull", "direction", "dir"],
            )?
            .unwrap_or([0.0, 0.0, 1.0]);
            let neutral_plane_origin = opt_len_vec3(
                decl,
                params,
                &["neutral_plane_origin", "neutral_origin", "origin"],
            )?
            .unwrap_or([0.0, 0.0, 0.0]);
            let angle_deg = if let Some(raw_ang) = decl.params.get("angle") {
                let qty = params.eval_expr(strip_quotes(raw_ang.trim()))?;
                if qty.dim == Dimension::DIMENSIONLESS {
                    qty.value
                } else {
                    to_unit(qty, Unit::Deg)?
                }
            } else {
                let qty = params.eval_expr(&req_string(decl, &["angle_deg", "draft_angle"])?)?;
                if qty.dim == Dimension::DIMENSIONLESS {
                    qty.value
                } else {
                    to_unit(qty, Unit::Deg)?
                }
            };
            Ok(FeatureOp::DirectEdit {
                target_body: default_body,
                op: DirectEditOp::DraftFace {
                    face_ref,
                    pull_direction,
                    neutral_plane_origin,
                    angle_deg,
                },
            })
        }
        "replace_face" => {
            let target_str = req_string(decl, &["face", "target"])?;
            let target = parse_entity_anchor(&target_str, EntityKindDto::Face)?;
            let plane_origin_mm = req_len_vec3(decl, params, &["plane_origin", "origin"])?;
            let plane_normal = req_dir_vec3(decl, params, &["plane_normal", "normal"])?;
            Ok(FeatureOp::DirectEdit {
                target_body: default_body,
                op: DirectEditOp::ReplaceFace {
                    target,
                    plane_origin_mm,
                    plane_normal,
                },
            })
        }
        "knife_imprint" | "imprint" => {
            let target_str = req_string(decl, &["face", "target"])?;
            let target = parse_entity_anchor(&target_str, EntityKindDto::Face)?;
            let start_mm = req_len_vec3(decl, params, &["start", "p0"])?;
            let end_mm = req_len_vec3(decl, params, &["end", "p1"])?;
            Ok(FeatureOp::DirectEdit {
                target_body: default_body,
                op: DirectEditOp::KnifeImprint {
                    target,
                    start_mm,
                    end_mm,
                },
            })
        }
        "loft_surface" | "surface_loft" => parse_loft_surface_op(decl, params, default_body),
        "sweep_surface" | "surface_sweep" => parse_sweep_surface_op(decl, params, default_body),
        "boundary_surface" | "fill_surface" => {
            parse_boundary_surface_op(decl, params, default_body)
        }
        "surface_trim" | "trim_surface" => parse_surface_trim_op(decl, params, default_body),
        "surface_extend" | "extend_surface" => parse_surface_extend_op(decl, params, default_body),
        "surface_knit" | "knit_surface" | "knit" => {
            parse_surface_knit_op(decl, params, default_body)
        }
        "thicken" => parse_thicken_op(decl, params, default_body),
        "shell" => parse_shell_op(decl, params, default_body),
        "offset_solid" => parse_offset_solid_op(decl, params, default_body),
        "variable_fillet" => parse_variable_fillet_op(decl, params, default_body),
        "nurbs_sweep" => parse_nurbs_sweep_op(decl, params, default_body),
        "nurbs_loft" => parse_nurbs_loft_op(decl, params, default_body),
        "datum_plane" => parse_datum_plane_op(decl, params, default_body),
        "datum_axis" => parse_datum_axis_op(decl, params, default_body),
        "datum_point" => parse_datum_point_op(decl, params, default_body),
        "draft" => parse_draft_op(decl, params, default_body),
        "rib" => parse_rib_op(decl, params, default_body),
        "helix_thread" | "helix" | "thread" => parse_helix_thread_op(decl, params, default_body),
        "sheet_base_flange" => parse_sheet_base_flange_op(decl, params, default_body),
        "sheet_edge_flange" => parse_sheet_edge_flange_op(decl, params, default_body),
        "sheet_hem" => parse_sheet_hem_op(decl, params, default_body),
        "sheet_jog" => parse_sheet_jog_op(decl, params, default_body),
        "sheet_contour_flange" | "contour_flange" => {
            parse_sheet_contour_flange_op(decl, params, default_body)
        }
        "sheet_chained_flange" | "chained_flange" => {
            parse_sheet_chained_flange_op(decl, params, default_body)
        }
        other => Err(FeatureError::UnsupportedFeature(format!(
            "unsupported feature kind `{other}` in feature {} `{}`",
            decl.id, decl.name
        ))),
    }
}

fn parse_shell_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let thickness = req_len(decl, params, &["thickness", "wall_thickness", "t"])?;
    if !thickness.is_finite() || thickness == 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "shell feature {} `{}` thickness must be finite and non-zero, got {thickness}",
            decl.id, decl.name
        )));
    }
    let open_faces = parse_face_selectors(decl, params)?;
    Ok(FeatureOp::Shell(ShellSpec {
        body,
        thickness,
        open_faces,
    }))
}

fn parse_offset_solid_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let distance = req_len(decl, params, &["distance", "offset", "d"])?;
    if !distance.is_finite() {
        return Err(FeatureError::InvalidParameter(format!(
            "offset_solid feature {} `{}` distance must be finite, got {distance}",
            decl.id, decl.name
        )));
    }
    Ok(FeatureOp::OffsetSolid(OffsetSolidSpec { body, distance }))
}

fn parse_edge_laws_list(
    raw_laws: &str,
    params: &ParameterTable,
    tol_mm: f64,
    fid: FeatureId,
) -> Result<Vec<(EdgeSelector, FilletRadiusLaw)>, FeatureError> {
    let trimmed = raw_laws.trim();
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    let entries = split_top_level_items(inner, ';');
    let entries = if entries.len() == 1 {
        split_top_level_items(inner, ',')
    } else {
        entries
    };
    let mut edge_laws = Vec::with_capacity(entries.len());
    for entry in entries {
        let item = strip_quotes(entry.trim());
        if item.is_empty() {
            continue;
        }
        let (sel_raw, law_raw) = item.split_once('=').ok_or_else(|| {
            FeatureError::InvalidParameter(format!(
                "variable_fillet feature {fid} edge_laws entry `{item}` must have `<edge> = <law>` form"
            ))
        })?;
        let sel = parse_single_edge_selector(sel_raw.trim(), params, tol_mm)?;
        let law = parse_radius_law_expr(law_raw.trim(), params)?;
        edge_laws.push((sel, law));
    }
    if edge_laws.is_empty() {
        return Err(FeatureError::InvalidParameter(format!(
            "variable_fillet feature {fid} requires at least one edge law"
        )));
    }
    Ok(edge_laws)
}

fn parse_variable_fillet_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let tol_mm = opt_len(decl, params, &["edge_tol", "tolerance"])?.unwrap_or(1e-3);
    let tangent_chain = opt_bool(decl, "tangent_chain")?.unwrap_or(false);
    let tangent_angle_tol_deg = opt_deg(decl, params, &["tangent_angle_tol_deg", "tangent_tol"])?
        .unwrap_or_else(default_tangent_angle_tol_deg);

    if let Some(raw_laws) = opt_string(decl, "edge_laws") {
        let edge_laws = parse_edge_laws_list(&raw_laws, params, tol_mm, decl.id)?;
        return Ok(FeatureOp::VariableFillet(VariableFilletSpec {
            body,
            edge_laws,
            tangent_chain,
            tangent_angle_tol_deg,
        }));
    }

    let selectors = parse_edge_selectors(decl, params, tol_mm)?;
    let law = parse_radius_law_from_decl(decl, params)?;
    let edge_laws = selectors.into_iter().map(|s| (s, law.clone())).collect();
    Ok(FeatureOp::VariableFillet(VariableFilletSpec {
        body,
        edge_laws,
        tangent_chain,
        tangent_angle_tol_deg,
    }))
}

fn parse_sketch_name_list(decl: &FeatureDecl, keys: &[&str]) -> Vec<String> {
    for k in keys {
        if let Some(raw_sketches) = opt_string(decl, k) {
            let trimmed = strip_quotes(raw_sketches.trim())
                .trim_start_matches('[')
                .trim_end_matches(']');
            return trimmed
                .split([',', ';', '|'])
                .map(|s| strip_quotes(s.trim()).to_string())
                .filter(|s| !s.is_empty())
                .collect();
        }
    }
    Vec::new()
}

fn parse_nurbs_sweep_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let profile_sketch = opt_string(decl, "profile_sketch");
    let path_sketches = parse_sketch_name_list(
        decl,
        &["path_sketches", "path_sketch", "paths", "spine_sketches"],
    );
    let profile = if let Some(radius_mm) = opt_len(decl, params, &["profile_radius", "radius"])? {
        let center_mm = opt_len_vec3(decl, params, &["profile_center"])?.unwrap_or([0.0, 0.0, 0.0]);
        let u_axis = opt_dir_vec3(decl, params, &["profile_u_axis"])?.unwrap_or([1.0, 0.0, 0.0]);
        let v_axis = opt_dir_vec3(decl, params, &["profile_v_axis"])?.unwrap_or([0.0, 1.0, 0.0]);
        NurbsSectionSpec::Circle {
            center_mm,
            u_axis,
            v_axis,
            radius_mm,
        }
    } else if let Some(raw_prof) = opt_string(decl, "profile") {
        let degree = opt_usize(decl, params, &["profile_degree", "degree"])?.unwrap_or(3);
        parse_nurbs_section_expr(&raw_prof, params, degree)?
    } else if let Some(raw_pts) = opt_string(decl, "profile_points") {
        let points_mm = parse_len_points_2d_or_3d(&raw_pts, params)?;
        let degree = opt_usize(decl, params, &["profile_degree", "degree"])?.unwrap_or(3);
        NurbsSectionSpec::Points { points_mm, degree }
    } else if profile_sketch.is_some() {
        NurbsSectionSpec::Circle {
            center_mm: [0.0, 0.0, 0.0],
            u_axis: [1.0, 0.0, 0.0],
            v_axis: [0.0, 1.0, 0.0],
            radius_mm: 1.0,
        }
    } else {
        let raw_pts = req_string(decl, &["profile_points"])?;
        let points_mm = parse_len_points_2d_or_3d(&raw_pts, params)?;
        let degree = opt_usize(decl, params, &["profile_degree", "degree"])?.unwrap_or(3);
        NurbsSectionSpec::Points { points_mm, degree }
    };

    let spine_points = if let Some(raw_spine) =
        opt_string(decl, "spine_points").or_else(|| opt_string(decl, "spine"))
    {
        parse_len_points3(&raw_spine, params)?
    } else if !path_sketches.is_empty() {
        Vec::new()
    } else {
        return Err(missing_param(
            decl,
            "parameter",
            &["spine_points", "spine", "path_sketches"],
        ));
    };
    let closed_spine = opt_bool(decl, "closed_spine")?.unwrap_or(false);
    let spine_samples = opt_usize(decl, params, &["spine_samples", "samples"])?.unwrap_or(0);
    let cut = opt_bool(decl, "cut")?.unwrap_or(false);
    let target = resolve_generative_target(decl, default_body, cut)?;

    Ok(FeatureOp::NurbsSweep(NurbsSweepFeatureSpec {
        profile,
        profile_sketch,
        spine_points,
        path_sketches,
        closed_spine,
        spine_samples,
        cut,
        target,
    }))
}

fn parse_nurbs_loft_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let section_sketches = parse_sketch_name_list(decl, &["section_sketches"]);

    let sections = if let Some(raw_sections) = opt_string(decl, "sections") {
        let degree = opt_usize(decl, params, &["section_degree", "degree"])?.unwrap_or(3);
        let trimmed = strip_quotes(raw_sections.trim());
        let parts = split_top_level_items(trimmed, '|');
        let parts = if parts.len() == 1 {
            split_top_level_items(trimmed, ';')
        } else {
            parts
        };
        let mut secs = Vec::with_capacity(parts.len());
        for part in parts {
            let p = part.trim();
            if !p.is_empty() {
                secs.push(parse_nurbs_section_expr(p, params, degree)?);
            }
        }
        secs
    } else {
        Vec::new()
    };
    if sections.len() < 2 && section_sketches.len() < 2 {
        return Err(FeatureError::InvalidParameter(format!(
            "nurbs_loft feature {} `{}` requires at least 2 sections or section_sketches",
            decl.id, decl.name,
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
    let guides = if let Some(raw_guides) = opt_string(decl, "guides") {
        let g_trim = strip_quotes(raw_guides.trim());
        if g_trim.is_empty() || g_trim == "[]" {
            Vec::new()
        } else {
            let g_parts = split_top_level_items(g_trim, '|');
            let g_parts = if g_parts.len() == 1 {
                split_top_level_items(g_trim, ';')
            } else {
                g_parts
            };
            let mut out = Vec::with_capacity(g_parts.len());
            for gp in g_parts {
                let p = gp.trim();
                if !p.is_empty() {
                    out.push(parse_len_points3(p, params)?);
                }
            }
            out
        }
    } else {
        Vec::new()
    };
    let cut = opt_bool(decl, "cut")?.unwrap_or(false);
    let target = resolve_generative_target(decl, default_body, cut)?;

    Ok(FeatureOp::NurbsLoft(NurbsLoftFeatureSpec {
        sections,
        section_sketches,
        start_condition,
        end_condition,
        guides,
        cut,
        target,
    }))
}

fn parse_datum_plane_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let name = opt_string(decl, "name").unwrap_or_else(|| decl.name.clone());
    let offset_mm = opt_len(decl, params, &["offset", "distance"])?.unwrap_or(0.0);
    let flip_normal = opt_bool(decl, "flip_normal")?
        .or(opt_bool(decl, "flip")?)
        .unwrap_or(false);
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let tol_mm = opt_len(decl, params, &["face_tol", "tolerance"])?.unwrap_or(1e-3);

    let reference = if let Some(raw_face) = opt_string(decl, "face") {
        DatumPlaneRef::Face {
            body,
            face: parse_single_face_selector(&raw_face, params, tol_mm)?,
        }
    } else if let Some(datum_name) = opt_string(decl, "datum") {
        DatumPlaneRef::Datum(datum_name)
    } else if let Some(raw_ref) = opt_string(decl, "plane")
        .or_else(|| opt_string(decl, "base"))
        .or_else(|| opt_string(decl, "reference"))
    {
        let clean = strip_quotes(raw_ref.trim());
        if let Some(dname) = clean.strip_prefix("datum:") {
            DatumPlaneRef::Datum(dname.trim().to_string())
        } else if clean.starts_with("near:") || clean.starts_with("face:") {
            DatumPlaneRef::Face {
                body,
                face: parse_single_face_selector(clean, params, tol_mm)?,
            }
        } else {
            match clean.to_ascii_lowercase().as_str() {
                "xy" => DatumPlaneRef::Xy,
                "xz" => DatumPlaneRef::Xz,
                "yz" => DatumPlaneRef::Yz,
                other => DatumPlaneRef::Datum(other.to_string()),
            }
        }
    } else if let Some(origin_mm) = opt_len_vec3(decl, params, &["origin", "plane_origin"])? {
        let u_axis = opt_dir_vec3(decl, params, &["u_axis"])?.unwrap_or([1.0, 0.0, 0.0]);
        let v_axis = opt_dir_vec3(decl, params, &["v_axis"])?.unwrap_or([0.0, 1.0, 0.0]);
        DatumPlaneRef::Custom {
            origin_mm,
            u_axis,
            v_axis,
        }
    } else {
        DatumPlaneRef::Xy
    };

    Ok(FeatureOp::DatumPlane(DatumPlaneSpec {
        name,
        reference,
        offset_mm,
        flip_normal,
    }))
}

fn parse_datum_axis_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let name = opt_string(decl, "name").unwrap_or_else(|| decl.name.clone());
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let tol_mm = opt_len(decl, params, &["face_tol", "tolerance"])?.unwrap_or(1e-3);

    let source = if let Some(raw_face) = opt_string(decl, "face") {
        DatumAxisSource::CylindricalFace {
            body,
            face: parse_single_face_selector(&raw_face, params, tol_mm)?,
        }
    } else if decl.params.contains_key("p1")
        || decl.params.contains_key("start")
        || decl.params.contains_key("p2")
        || decl.params.contains_key("end")
    {
        let start_mm = req_len_vec3(decl, params, &["p1", "start"])?;
        let end_mm = req_len_vec3(decl, params, &["p2", "end"])?;
        DatumAxisSource::TwoPoints { start_mm, end_mm }
    } else {
        let origin_mm = opt_len_vec3(decl, params, &["origin"])?.unwrap_or([0.0, 0.0, 0.0]);
        let direction = req_dir_vec3(decl, params, &["direction", "dir", "axis"])?;
        DatumAxisSource::PointDirection {
            origin_mm,
            direction,
        }
    };

    Ok(FeatureOp::DatumAxis(DatumAxisSpec { name, source }))
}

fn parse_datum_point_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let name = opt_string(decl, "name").unwrap_or_else(|| decl.name.clone());
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let tol_mm = opt_len(decl, params, &["face_tol", "tolerance"])?.unwrap_or(1e-3);

    let source = if let Some(raw_face) = opt_string(decl, "face") {
        DatumPointSource::FaceCentroid {
            body,
            face: parse_single_face_selector(&raw_face, params, tol_mm)?,
        }
    } else if let Some(datum_plane) = opt_string(decl, "datum_plane") {
        let uv_mm = opt_len_vec2(decl, params, &["uv", "point_uv"])?.unwrap_or([0.0, 0.0]);
        DatumPointSource::PlaneUv { datum_plane, uv_mm }
    } else {
        let coords = req_len_vec3(decl, params, &["point", "coords", "origin"])?;
        DatumPointSource::Coords(coords)
    };

    Ok(FeatureOp::DatumPoint(DatumPointSpec { name, source }))
}

fn parse_draft_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let pull_direction = opt_dir_vec3(
        decl,
        params,
        &["pull_direction", "pull", "direction", "dir"],
    )?
    .unwrap_or([0.0, 0.0, 1.0]);
    let neutral_plane_origin_mm = opt_len_vec3(
        decl,
        params,
        &["neutral_origin", "neutral_plane_origin", "origin"],
    )?
    .unwrap_or([0.0, 0.0, 0.0]);
    let tol_mm = opt_len(decl, params, &["face_tol", "tolerance"])?.unwrap_or(1e-3);
    let neutral_face = match opt_string(decl, "neutral_face") {
        Some(raw) => Some(parse_single_face_selector(&raw, params, tol_mm)?),
        None => None,
    };
    let angle_deg = if let Some(raw_ang) = decl.params.get("angle") {
        let qty = params.eval_expr(strip_quotes(raw_ang.trim()))?;
        if qty.dim == Dimension::DIMENSIONLESS {
            qty.value
        } else {
            to_unit(qty, Unit::Deg)?
        }
    } else {
        let qty = params.eval_expr(&req_string(decl, &["angle_deg", "draft_angle"])?)?;
        if qty.dim == Dimension::DIMENSIONLESS {
            qty.value
        } else {
            to_unit(qty, Unit::Deg)?
        }
    };
    let faces = parse_face_selectors(decl, params)?;

    Ok(FeatureOp::Draft(DraftSpec {
        body,
        pull_direction,
        neutral_plane_origin_mm,
        neutral_face,
        angle_deg,
        faces,
    }))
}

fn parse_rib_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let target_body =
        opt_body_id(decl, &["target", "target_body", "body"])?.unwrap_or(default_body);
    let plane = parse_plane_spec(decl, params)?;
    let raw_pts = req_string(decl, &["points", "profile", "profile_points"])?;
    let profile_points_uv_mm = parse_len_points2(&raw_pts, params)?;
    let thickness_mm = req_len(decl, params, &["thickness", "t", "width"])?;
    let side = match opt_string(decl, "side").as_deref() {
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "mid" | "midplane" | "mid_plane" | "symmetric" | "both" => RibSide::MidPlane,
            "positive" | "pos" | "plus" | "+1" => RibSide::Positive,
            "negative" | "neg" | "minus" | "-1" => RibSide::Negative,
            other => {
                return Err(FeatureError::InvalidParameter(format!(
                    "unknown rib side `{other}` in feature {}",
                    decl.id
                )));
            }
        },
        None => RibSide::MidPlane,
    };
    let extrude_dir_uv = opt_dir_vec2(decl, params, &["extrude_dir", "dir_uv", "towards"])?;

    Ok(FeatureOp::Rib(RibSpec {
        target_body,
        plane,
        profile_points_uv_mm,
        thickness_mm,
        side,
        extrude_dir_uv,
    }))
}

fn parse_helix_thread_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let axis_origin_mm =
        opt_len_vec3(decl, params, &["axis_origin", "origin"])?.unwrap_or([0.0, 0.0, 0.0]);
    let axis_dir = opt_dir_vec3(decl, params, &["axis_dir", "axis"])?.unwrap_or([0.0, 0.0, 1.0]);
    let pitch_mm = req_len(decl, params, &["pitch"])?;
    let turns_raw = req_string(decl, &["turns"])?;
    let turns_qty = params.eval_expr(&turns_raw)?;
    if turns_qty.dim != Dimension::DIMENSIONLESS {
        return Err(FeatureError::InvalidParameter(format!(
            "helix_thread turns must be dimensionless, got {}",
            turns_qty.dim
        )));
    }
    let major_radius_mm = if let Some(r) = opt_len(decl, params, &["major_radius"])? {
        r
    } else {
        0.5 * req_len(decl, params, &["major_diameter"])?
    };
    let minor_radius_mm = if let Some(r) = opt_len(decl, params, &["minor_radius"])? {
        r
    } else {
        0.5 * req_len(decl, params, &["minor_diameter"])?
    };
    let right_handed = opt_bool(decl, "right_handed")?.unwrap_or(true);
    let spine_samples = opt_usize(decl, params, &["spine_samples", "samples"])?.unwrap_or(0);
    let cut = opt_bool(decl, "cut")?.unwrap_or(false);
    let target = resolve_generative_target(decl, default_body, cut)?;
    let clearance = parse_thread_clearance(decl, params)?;

    Ok(FeatureOp::HelixThread(HelixThreadSpec {
        axis_origin_mm,
        axis_dir,
        pitch_mm,
        turns: turns_qty.value,
        major_radius_mm,
        minor_radius_mm,
        right_handed,
        spine_samples,
        cut,
        target,
        clearance,
    }))
}

fn parse_thread_clearance(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<ThreadClearancePreset, FeatureError> {
    let base = match opt_string(decl, "clearance") {
        Some(raw) => match strip_quotes(raw.trim()).to_ascii_lowercase().as_str() {
            "none" | "nominal" => ThreadClearancePreset::None,
            "fdm" | "fdm_standard" | "fdm-standard" => ThreadClearancePreset::FdmStandard,
            "fdm_tight" | "fdm-tight" => ThreadClearancePreset::FdmTight,
            "sla" | "sla_resin" | "sla-resin" => ThreadClearancePreset::SlaResin,
            other => {
                return Err(FeatureError::InvalidParameter(format!(
                    "unknown thread clearance preset `{other}` in feature {} `{}`",
                    decl.id, decl.name
                )));
            }
        },
        None => ThreadClearancePreset::None,
    };

    let radial_opt = opt_mm_expr(decl, params, &["radial_clearance_mm", "radial_clearance"])?;
    let axial_opt = opt_mm_expr(decl, params, &["axial_clearance_mm", "axial_clearance"])?;

    if let Some(r) = radial_opt
        && (!r.is_finite() || r < 0.0)
    {
        return Err(FeatureError::InvalidParameter(format!(
            "thread radial_clearance_mm must be finite and non-negative, got {r}"
        )));
    }
    if let Some(a) = axial_opt
        && (!a.is_finite() || a < 0.0)
    {
        return Err(FeatureError::InvalidParameter(format!(
            "thread axial_clearance_mm must be finite and non-negative, got {a}"
        )));
    }

    if radial_opt.is_some() || axial_opt.is_some() {
        let (base_r, base_a) = base.clearances_mm();
        Ok(ThreadClearancePreset::Custom {
            radial_mm: radial_opt.unwrap_or(base_r),
            axial_mm: axial_opt.unwrap_or(base_a),
        })
    } else {
        Ok(base)
    }
}

fn parse_box_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let origin = opt_len_vec3(decl, params, &["origin", "min"])?.unwrap_or([0.0, 0.0, 0.0]);
    let (dx, dy, dz) = if decl.params.contains_key("dx")
        || decl.params.contains_key("dy")
        || decl.params.contains_key("dz")
    {
        (
            req_len(decl, params, &["dx", "width", "w"])?,
            req_len(decl, params, &["dy", "depth", "d"])?,
            req_len(decl, params, &["dz", "height", "h"])?,
        )
    } else if decl.params.contains_key("distance") || decl.params.contains_key("thickness") {
        (
            req_len(decl, params, &["width", "w"])?,
            req_len(decl, params, &["height", "h", "depth", "d"])?,
            req_len(decl, params, &["distance", "thickness"])?,
        )
    } else {
        (
            req_len(decl, params, &["width", "w"])?,
            req_len(decl, params, &["depth", "d", "length"])?,
            req_len(decl, params, &["height", "h"])?,
        )
    };

    let cut = opt_bool(decl, "cut")?.unwrap_or(false);
    let symmetric = opt_bool(decl, "symmetric")?.unwrap_or(false);
    let plane = SketchPlaneSpec::Custom {
        origin_mm: origin,
        u_axis: [1.0, 0.0, 0.0],
        v_axis: [0.0, 1.0, 0.0],
    };
    let target = resolve_generative_target(decl, default_body, cut)?;
    let role = opt_body_role(decl)?;

    Ok(FeatureOp::Extrude(ExtrudeOp {
        profile: ProfileSource::Rect {
            plane,
            origin_uv_mm: [0.0, 0.0],
            width_mm: dx,
            height_mm: dy,
        },
        distance_mm: dz,
        symmetric,
        cut,
        target,
        role,
        draft_deg: None,
        thin_wall_mm: None,
        neg_depth: None,
        end_condition: ExtrudeEndCondition::Blind,
        direction2: None,
    }))
}

fn parse_cylinder_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let radius_mm = if let Some(r) = opt_len(decl, params, &["radius", "r"])? {
        r
    } else {
        0.5 * req_len(decl, params, &["diameter", "d"])?
    };
    let distance_mm = req_len(decl, params, &["height", "distance", "length"])?;
    let plane = parse_plane_spec(decl, params)?;
    let center_uv_mm = opt_len_vec2(decl, params, &["center", "center_uv"])?.unwrap_or([0.0, 0.0]);
    let symmetric = opt_bool(decl, "symmetric")?.unwrap_or(false);
    let cut = opt_bool(decl, "cut")?.unwrap_or(false);
    let target = resolve_generative_target(decl, default_body, cut)?;
    let role = opt_body_role(decl)?;

    Ok(FeatureOp::Extrude(ExtrudeOp {
        profile: ProfileSource::Circle {
            plane,
            center_uv_mm,
            radius_mm,
        },
        distance_mm,
        symmetric,
        cut,
        target,
        role,
        draft_deg: None,
        thin_wall_mm: None,
        neg_depth: None,
        end_condition: ExtrudeEndCondition::Blind,
        direction2: None,
    }))
}

fn parse_extrude_rect_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let plane = parse_plane_spec(decl, params)?;
    let width_mm = req_len(decl, params, &["width", "dx"])?;
    let height_mm = req_len(decl, params, &["height", "dy"])?;
    let origin_uv_mm = if let Some(uv) = opt_len_vec2(decl, params, &["origin_uv", "uv0"])? {
        uv
    } else if let Some(c) = opt_len_vec2(decl, params, &["center"])? {
        [c[0] - 0.5 * width_mm, c[1] - 0.5 * height_mm]
    } else {
        [0.0, 0.0]
    };
    let distance_mm = req_len(decl, params, &["distance", "depth", "thickness"])?;
    let symmetric = opt_bool(decl, "symmetric")?.unwrap_or(false);
    let cut = opt_bool(decl, "cut")?.unwrap_or(false);
    let target = resolve_generative_target(decl, default_body, cut)?;
    let role = opt_body_role(decl)?;

    let draft_deg = opt_deg(decl, params, &["draft_deg", "draft", "draft_angle"])?;
    let thin_wall_mm = opt_len(decl, params, &["thin_wall_mm", "thin_wall", "wall"])?;
    let neg_depth = opt_len(decl, params, &["neg_depth", "depth_neg", "back_depth"])?;
    let end_condition = parse_extrude_end_condition(decl, params)?;
    let direction2 = parse_extrude_direction2(decl, params)?;

    Ok(FeatureOp::Extrude(ExtrudeOp {
        profile: ProfileSource::Rect {
            plane,
            origin_uv_mm,
            width_mm,
            height_mm,
        },
        distance_mm,
        symmetric,
        cut,
        target,
        role,
        draft_deg,
        thin_wall_mm,
        neg_depth,
        end_condition,
        direction2,
    }))
}

fn parse_sphere_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let center = opt_len_vec3(decl, params, &["center", "origin"])?.unwrap_or([0.0, 0.0, 0.0]);
    let radius = if let Some(r) = opt_len(decl, params, &["radius", "r"])? {
        r
    } else {
        0.5 * req_len(decl, params, &["diameter", "d"])?
    };
    if !radius.is_finite() || radius <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "sphere feature {} `{}` radius must be finite and positive, got {radius}",
            decl.id, decl.name
        )));
    }
    let role = opt_body_role(decl)?;
    Ok(FeatureOp::Sphere(SphereSpec {
        body,
        center,
        radius,
        role,
    }))
}

fn parse_cone_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let base_center = opt_len_vec3(decl, params, &["base_center", "center", "origin"])?
        .unwrap_or([0.0, 0.0, 0.0]);
    let axis = opt_dir_vec3(decl, params, &["axis", "axis_dir"])?.unwrap_or([0.0, 0.0, 1.0]);
    let bottom_radius = opt_len(decl, params, &["bottom_radius", "r1", "radius", "r"])?;
    let top_radius = opt_len(decl, params, &["top_radius", "r2"])?.unwrap_or(0.0);
    let bottom_radius = match bottom_radius {
        Some(r) => r,
        None if top_radius > 0.0 => 0.0,
        None => {
            return Err(missing_param(
                decl,
                "length",
                &["bottom_radius", "r1", "radius", "r"],
            ));
        }
    };
    let height = req_len(decl, params, &["height", "h"])?;
    if !bottom_radius.is_finite()
        || !top_radius.is_finite()
        || !height.is_finite()
        || bottom_radius < 0.0
        || top_radius < 0.0
        || (bottom_radius == 0.0 && top_radius == 0.0)
        || height <= 0.0
    {
        return Err(FeatureError::InvalidParameter(format!(
            "cone feature {} `{}` requires finite height > 0 and non-negative radii with at least one positive",
            decl.id, decl.name
        )));
    }
    let role = opt_body_role(decl)?;
    Ok(FeatureOp::Cone(ConeSpec {
        body,
        base_center,
        axis,
        bottom_radius,
        top_radius,
        height,
        role,
    }))
}

fn parse_torus_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let center = opt_len_vec3(decl, params, &["center", "origin"])?.unwrap_or([0.0, 0.0, 0.0]);
    let axis = opt_dir_vec3(decl, params, &["axis", "axis_dir"])?.unwrap_or([0.0, 0.0, 1.0]);
    let major_radius = req_len(decl, params, &["major_radius", "major_r"])?;
    let minor_radius = req_len(decl, params, &["minor_radius", "minor_r", "tube_radius"])?;
    if !major_radius.is_finite()
        || !minor_radius.is_finite()
        || minor_radius <= 0.0
        || major_radius <= minor_radius
    {
        return Err(FeatureError::InvalidParameter(format!(
            "torus feature {} `{}` requires 0 < minor_radius < major_radius, got R={major_radius}, r={minor_radius}",
            decl.id, decl.name
        )));
    }
    let role = opt_body_role(decl)?;
    Ok(FeatureOp::Torus(TorusSpec {
        body,
        center,
        axis,
        major_radius,
        minor_radius,
        role,
    }))
}

fn parse_wedge_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let origin = opt_len_vec3(decl, params, &["origin", "min"])?.unwrap_or([0.0, 0.0, 0.0]);
    let size_x = req_len(decl, params, &["size_x", "dx", "width", "w"])?;
    let size_y = req_len(decl, params, &["size_y", "dy", "depth", "d"])?;
    let size_z = req_len(decl, params, &["size_z", "dz", "height", "h"])?;
    if !size_x.is_finite()
        || !size_y.is_finite()
        || !size_z.is_finite()
        || size_x <= 0.0
        || size_y <= 0.0
        || size_z <= 0.0
    {
        return Err(FeatureError::InvalidParameter(format!(
            "wedge feature {} `{}` requires finite positive dimensions, got ({size_x}, {size_y}, {size_z})",
            decl.id, decl.name
        )));
    }
    let role = opt_body_role(decl)?;
    Ok(FeatureOp::Wedge(WedgeSpec {
        body,
        origin,
        size_x,
        size_y,
        size_z,
        role,
    }))
}

fn parse_prism_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let center = opt_len_vec3(decl, params, &["center", "origin"])?.unwrap_or([0.0, 0.0, 0.0]);
    let radius = if let Some(r) = opt_len(decl, params, &["radius", "r"])? {
        r
    } else {
        0.5 * req_len(decl, params, &["diameter", "d"])?
    };
    let sides = req_usize(decl, params, &["sides", "n"])?;
    let height = req_len(decl, params, &["height", "h"])?;
    if sides < 3 || !radius.is_finite() || radius <= 0.0 || !height.is_finite() || height <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "prism feature {} `{}` requires sides >= 3, radius > 0, height > 0",
            decl.id, decl.name
        )));
    }
    let role = opt_body_role(decl)?;
    Ok(FeatureOp::Prism(PrismSpec {
        body,
        center,
        radius,
        sides,
        height,
        role,
    }))
}

fn parse_text3d_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let text = req_string(decl, &["text", "label", "content"])?;
    let origin = opt_len_vec3(decl, params, &["origin", "position"])?.unwrap_or([0.0, 0.0, 0.0]);
    let height_mm = req_len(decl, params, &["height_mm", "height", "size"])?;
    let depth_mm = req_len(decl, params, &["depth_mm", "depth", "thickness", "extrude"])?;
    if !height_mm.is_finite() || height_mm <= 0.0 || !depth_mm.is_finite() || depth_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "text3d feature {} `{}` requires positive height_mm and depth_mm",
            decl.id, decl.name
        )));
    }
    let role = opt_body_role(decl)?;
    Ok(FeatureOp::Text3d(Text3dSpec {
        body,
        text,
        origin,
        height_mm,
        depth_mm,
        role,
    }))
}

fn parse_group_op(decl: &FeatureDecl, default_body: BodyId) -> Result<FeatureOp, FeatureError> {
    let target_bodies = req_body_ids(decl, &["target_bodies", "bodies"])?;
    let body = opt_body_id(decl, &["body", "output", "output_body"])?
        .or(decl.body)
        .unwrap_or_else(|| target_bodies.first().copied().unwrap_or(default_body));
    let name = opt_string(decl, "name").unwrap_or_else(|| decl.name.clone());
    Ok(FeatureOp::Group(GroupSpec {
        body,
        target_bodies,
        name,
    }))
}

fn parse_align_op(decl: &FeatureDecl) -> Result<FeatureOp, FeatureError> {
    let bodies = req_body_ids(decl, &["bodies", "target_bodies"])?;
    let axis_x = opt_align_mode(decl, &["axis_x", "x"])?;
    let axis_y = opt_align_mode(decl, &["axis_y", "y"])?;
    let axis_z = opt_align_mode(decl, &["axis_z", "z"])?;
    Ok(FeatureOp::Align(AlignSpec {
        bodies,
        axis_x,
        axis_y,
        axis_z,
    }))
}

fn parse_drop_to_workplane_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let plane_z = opt_len(decl, params, &["plane_z", "z"])?.unwrap_or(0.0);
    if !plane_z.is_finite() {
        return Err(FeatureError::InvalidParameter(format!(
            "drop_to_workplane feature {} `{}` plane_z must be finite, got {plane_z}",
            decl.id, decl.name
        )));
    }
    Ok(FeatureOp::DropToWorkplane(DropToWorkplaneSpec {
        body,
        plane_z,
    }))
}

fn opt_body_role(decl: &FeatureDecl) -> Result<BodyRole, FeatureError> {
    let Some(raw) = opt_string(decl, "role") else {
        return Ok(BodyRole::Solid);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "solid" => Ok(BodyRole::Solid),
        "hole" => Ok(BodyRole::Hole),
        "surface" | "sheet" | "open_shell" => Ok(BodyRole::Surface),
        other => Err(FeatureError::InvalidParameter(format!(
            "invalid body role `{other}` in feature {} `{}` (expected `solid`, `hole`, or `surface`)",
            decl.id, decl.name
        ))),
    }
}

pub(super) fn req_body_ids(decl: &FeatureDecl, keys: &[&str]) -> Result<Vec<BodyId>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            let items = parse_bracket_items(raw);
            if items.is_empty() {
                return Err(FeatureError::InvalidParameter(format!(
                    "parameter `{k}` in feature {} `{}` requires at least one body id",
                    decl.id, decl.name
                )));
            }
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let clean = strip_quotes(item.trim());
                let clean = clean.strip_prefix("body:").unwrap_or(clean);
                let id = clean.parse::<u64>().map(BodyId).map_err(|_| {
                    FeatureError::InvalidParameter(format!(
                        "invalid body id `{item}` in `{k}` for feature {}",
                        decl.id
                    ))
                })?;
                out.push(id);
            }
            return Ok(out);
        }
    }
    Err(missing_param(decl, "body list", keys))
}

fn opt_align_mode(decl: &FeatureDecl, keys: &[&str]) -> Result<Option<AlignMode>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            let clean = strip_quotes(raw.trim()).to_ascii_lowercase();
            let mode = match clean.as_str() {
                "min" | "left" | "bottom" | "front" => AlignMode::Min,
                "center" | "centre" | "mid" | "middle" => AlignMode::Center,
                "max" | "right" | "top" | "back" => AlignMode::Max,
                "none" => return Ok(None),
                other => {
                    return Err(FeatureError::InvalidParameter(format!(
                        "invalid align mode `{other}` for `{k}` in feature {} `{}`",
                        decl.id, decl.name
                    )));
                }
            };
            return Ok(Some(mode));
        }
    }
    Ok(None)
}

struct PatternCommon {
    target: FeatureTargetBody,
    separate_bodies: bool,
    subtract: bool,
    consume_source: bool,
}

fn parse_pattern_common(
    decl: &FeatureDecl,
    default_body: BodyId,
    source_body: BodyId,
) -> Result<PatternCommon, FeatureError> {
    let separate_bodies = opt_bool(decl, "separate_bodies")?.unwrap_or(false);
    let subtract = opt_bool(decl, "subtract")?.unwrap_or(false);
    let consume_source = opt_bool(decl, "consume_source")?.unwrap_or(false);
    let merge = target_merge_preference(decl)?.unwrap_or(false) || subtract;
    let target = match opt_body_id(decl, &["target", "target_body"])? {
        Some(tid) if merge || tid != source_body => FeatureTargetBody::MergeInto(tid),
        Some(tid) => FeatureTargetBody::NewBody(tid),
        None if merge => FeatureTargetBody::MergeInto(default_body),
        None => FeatureTargetBody::NewBody(default_body),
    };
    Ok(PatternCommon {
        target,
        separate_bodies,
        subtract,
        consume_source,
    })
}

fn resolve_generative_target(
    decl: &FeatureDecl,
    default_body: BodyId,
    cut: bool,
) -> Result<FeatureTargetBody, FeatureError> {
    if cut {
        return Ok(FeatureTargetBody::MergeInto(default_body));
    }
    Ok(match target_merge_preference(decl)? {
        Some(true) => FeatureTargetBody::MergeInto(default_body),
        Some(false) => FeatureTargetBody::NewBody(default_body),
        None => FeatureTargetBody::Auto(default_body),
    })
}

fn parse_linear_pattern_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let source_body = opt_body_id(decl, &["source", "source_body"])?.unwrap_or(default_body);
    let direction = req_dir_vec3(decl, params, &["direction", "dir"])?;
    let spacing_mm = req_len(decl, params, &["spacing", "pitch"])?;
    let count = req_usize(decl, params, &["count"])?;
    let direction2 = opt_dir_vec3(decl, params, &["direction2", "dir2"])?;
    let spacing2_mm = opt_len(decl, params, &["spacing2", "pitch2"])?;
    let count2 = opt_usize(decl, params, &["count2"])?;
    let skip_instances = parse_skip_grid_indices(decl)?;
    let source_features = parse_feature_id_list(decl, &["source_features", "features"])?;
    let extra_bodies = parse_body_id_list(decl, &["extra_bodies", "bodies"])?;
    let common = parse_pattern_common(decl, default_body, source_body)?;

    Ok(FeatureOp::LinearPattern(LinearPatternOp {
        source_body,
        target: common.target,
        direction,
        spacing_mm,
        count,
        separate_bodies: common.separate_bodies,
        subtract: common.subtract,
        consume_source: common.consume_source,
        direction2,
        spacing2_mm,
        count2,
        skip_instances,
        source_features,
        extra_bodies,
    }))
}

fn parse_circular_pattern_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let source_body = opt_body_id(decl, &["source", "source_body"])?.unwrap_or(default_body);
    let axis_origin_mm =
        opt_len_vec3(decl, params, &["axis_origin", "origin"])?.unwrap_or([0.0, 0.0, 0.0]);
    let axis_dir = opt_dir_vec3(decl, params, &["axis_dir", "axis"])?.unwrap_or([0.0, 0.0, 1.0]);
    let count = req_usize(decl, params, &["count"])?;
    if count == 0 {
        return Err(FeatureError::InvalidParameter(
            "circular pattern count must be at least 1".to_string(),
        ));
    }

    let step_angle_rad = if let Some(step) = opt_angle(decl, params, &["step_angle"])? {
        step
    } else {
        let total = opt_angle(decl, params, &["angle", "total_angle"])?.unwrap_or(TAU);
        if count <= 1 {
            total
        } else if (total.abs() - TAU).abs() <= 1e-6 {
            total / (count as f64)
        } else {
            total / ((count - 1) as f64)
        }
    };

    let skip_instances = parse_skip_linear_indices(decl)?;
    let source_features = parse_feature_id_list(decl, &["source_features", "features"])?;
    let extra_bodies = parse_body_id_list(decl, &["extra_bodies", "bodies"])?;
    let common = parse_pattern_common(decl, default_body, source_body)?;

    Ok(FeatureOp::CircularPattern(CircularPatternOp {
        source_body,
        target: common.target,
        axis_origin_mm,
        axis_dir,
        step_angle_rad,
        count,
        separate_bodies: common.separate_bodies,
        subtract: common.subtract,
        consume_source: common.consume_source,
        skip_instances,
        source_features,
        extra_bodies,
    }))
}

fn parse_profile_source(
    decl: &FeatureDecl,
    params: &ParameterTable,
    fallback_sketch_name: Option<String>,
) -> Result<ProfileSource, FeatureError> {
    if let Some(name) = opt_string(decl, "sketch").or_else(|| opt_string(decl, "profile")) {
        let region_index = opt_usize(decl, params, &["region", "region_index"])?.unwrap_or(0);
        return Ok(ProfileSource::Sketch { name, region_index });
    }
    let holes = parse_profile_holes(decl, params)?;
    let wrap_holes = |base: ProfileSource| -> ProfileSource {
        if holes.is_empty() {
            base
        } else {
            ProfileSource::WithHoles {
                outer: Box::new(base),
                holes,
            }
        }
    };
    if let Some(raw_pts) = opt_string(decl, "points") {
        let plane = parse_plane_spec(decl, params)?;
        let points_uv_mm = parse_len_points2(&raw_pts, params)?;
        return Ok(wrap_holes(ProfileSource::Polygon {
            plane,
            points_uv_mm,
        }));
    }
    if decl.params.contains_key("radius") || decl.params.contains_key("diameter") {
        let plane = parse_plane_spec(decl, params)?;
        let radius_mm = if let Some(r) = opt_len(decl, params, &["radius"])? {
            r
        } else {
            0.5 * req_len(decl, params, &["diameter"])?
        };
        let center_uv_mm =
            opt_len_vec2(decl, params, &["center", "center_uv"])?.unwrap_or([0.0, 0.0]);
        return Ok(wrap_holes(ProfileSource::Circle {
            plane,
            center_uv_mm,
            radius_mm,
        }));
    }
    if decl.params.contains_key("width") && decl.params.contains_key("height") {
        let plane = parse_plane_spec(decl, params)?;
        let width_mm = req_len(decl, params, &["width"])?;
        let height_mm = req_len(decl, params, &["height"])?;
        let origin_uv_mm = opt_len_vec2(decl, params, &["origin_uv", "uv0"])?.unwrap_or([0.0, 0.0]);
        return Ok(wrap_holes(ProfileSource::Rect {
            plane,
            origin_uv_mm,
            width_mm,
            height_mm,
        }));
    }
    if let Some(name) = fallback_sketch_name {
        let region_index = opt_usize(decl, params, &["region", "region_index"])?.unwrap_or(0);
        return Ok(ProfileSource::Sketch { name, region_index });
    }
    Err(FeatureError::InvalidParameter(format!(
        "feature {} `{}` missing profile source (`sketch`, `points`, `radius`, or `width`/`height`)",
        decl.id, decl.name
    )))
}

fn parse_profile_holes(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<Vec<ProfileHoleSpec>, FeatureError> {
    let mut out = Vec::new();
    if let Some(raw_circles) =
        opt_string(decl, "hole_circles").or_else(|| opt_string(decl, "holes"))
    {
        out.extend(parse_hole_circles(&raw_circles, params)?);
    }
    if let Some(raw_polys) =
        opt_string(decl, "hole_polygons").or_else(|| opt_string(decl, "inner_loops"))
    {
        out.extend(parse_hole_polygons(&raw_polys, params)?);
    }
    Ok(out)
}

fn parse_hole_circles(
    raw: &str,
    params: &ParameterTable,
) -> Result<Vec<ProfileHoleSpec>, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let inner = clean
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(clean)
        .trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let items: Vec<&str> = if !inner.starts_with('[') && !inner.starts_with('(') {
        vec![clean]
    } else {
        let by_semi = split_top_level_items(inner, ';');
        if by_semi.len() > 1 {
            by_semi
        } else {
            let by_pipe = split_top_level_items(inner, '|');
            if by_pipe.len() > 1 {
                by_pipe
            } else {
                split_top_level_items(inner, ',')
            }
        }
    };
    let mut holes = Vec::with_capacity(items.len());
    for item in items {
        if item.trim().is_empty() {
            continue;
        }
        let parts = parse_bracket_items(item);
        if parts.len() != 3 {
            return Err(FeatureError::InvalidParameter(format!(
                "extrude hole circle expects `[x, y, radius]`, got `{item}`"
            )));
        }
        let cx = eval_len_expr(parts[0], params)?;
        let cy = eval_len_expr(parts[1], params)?;
        let r = eval_len_expr(parts[2], params)?;
        if !r.is_finite() || r <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "extrude hole circle radius must be positive, got {r}"
            )));
        }
        holes.push(ProfileHoleSpec::Circle {
            center_uv_mm: [cx, cy],
            radius_mm: r,
        });
    }
    Ok(holes)
}

fn parse_hole_polygons(
    raw: &str,
    params: &ParameterTable,
) -> Result<Vec<ProfileHoleSpec>, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let inner = clean
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(clean)
        .trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let by_semi = split_top_level_items(inner, ';');
    let items = if by_semi.len() > 1 {
        by_semi
    } else {
        let by_pipe = split_top_level_items(inner, '|');
        if by_pipe.len() > 1 {
            by_pipe
        } else {
            split_top_level_items(inner, ',')
        }
    };
    let mut holes = Vec::with_capacity(items.len());
    for item in items {
        if item.trim().is_empty() {
            continue;
        }
        let points_uv_mm = parse_len_points2(item, params)?;
        if points_uv_mm.len() < 3 {
            return Err(FeatureError::InvalidParameter(format!(
                "extrude hole polygon requires at least 3 vertices, got {}",
                points_uv_mm.len()
            )));
        }
        holes.push(ProfileHoleSpec::Polygon { points_uv_mm });
    }
    Ok(holes)
}

fn parse_plane_spec(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<SketchPlaneSpec, FeatureError> {
    let offset_z = opt_len(decl, params, &["plane_offset", "z", "offset"])?.unwrap_or(0.0);
    let Some(raw) = opt_string(decl, "plane") else {
        if let Some(origin_mm) = opt_len_vec3(decl, params, &["plane_origin"])? {
            let u_axis = opt_dir_vec3(decl, params, &["u_axis"])?.unwrap_or([1.0, 0.0, 0.0]);
            let v_axis = opt_dir_vec3(decl, params, &["v_axis"])?.unwrap_or([0.0, 1.0, 0.0]);
            return Ok(SketchPlaneSpec::Custom {
                origin_mm,
                u_axis,
                v_axis,
            });
        }
        return Ok(SketchPlaneSpec::Xy { z_mm: offset_z });
    };

    let lower = raw.trim().to_ascii_lowercase();
    if let Some(datum_name) = raw.trim().strip_prefix("datum:") {
        return Ok(SketchPlaneSpec::Datum {
            name: datum_name.trim().to_string(),
        });
    }
    if let Some(off_expr) = lower.strip_prefix("xy@") {
        let z_mm = eval_len_expr(off_expr, params)?;
        return Ok(SketchPlaneSpec::Xy { z_mm });
    }
    if let Some(off_expr) = lower.strip_prefix("xz@") {
        let y_mm = eval_len_expr(off_expr, params)?;
        return Ok(SketchPlaneSpec::Xz { y_mm });
    }
    if let Some(off_expr) = lower.strip_prefix("yz@") {
        let x_mm = eval_len_expr(off_expr, params)?;
        return Ok(SketchPlaneSpec::Yz { x_mm });
    }
    match lower.as_str() {
        "xy" => Ok(SketchPlaneSpec::Xy { z_mm: offset_z }),
        "xz" => Ok(SketchPlaneSpec::Xz { y_mm: offset_z }),
        "yz" => Ok(SketchPlaneSpec::Yz { x_mm: offset_z }),
        _ => Ok(SketchPlaneSpec::Datum {
            name: raw.trim().to_string(),
        }),
    }
}

fn parse_mirror_normal(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<[f64; 3], FeatureError> {
    if let Some(n) = opt_dir_vec3(decl, params, &["plane_normal", "normal"])? {
        return Ok(n);
    }
    if let Some(plane) = opt_string(decl, "plane") {
        match plane.trim().to_ascii_lowercase().as_str() {
            "yz" | "x" => return Ok([1.0, 0.0, 0.0]),
            "xz" | "y" => return Ok([0.0, 1.0, 0.0]),
            "xy" | "z" => return Ok([0.0, 0.0, 1.0]),
            other => {
                return Err(FeatureError::InvalidParameter(format!(
                    "unsupported mirror plane `{other}`"
                )));
            }
        }
    }
    Err(FeatureError::InvalidParameter(format!(
        "mirror feature {} missing `plane_normal` or `plane`",
        decl.id
    )))
}

fn parse_edge_selection(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<EdgeSelection, FeatureError> {
    let raw = req_string(decl, &["edges"])?;
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("all") {
        return Ok(EdgeSelection::AllEdges);
    }
    if trimmed.eq_ignore_ascii_case("sharp") {
        return Ok(EdgeSelection::SharpEdges);
    }

    if let Some(origin_body) = trimmed.strip_prefix("origin:") {
        let param_concave = opt_bool(decl, "concave_only")?;
        let (feature_id, concave_only) =
            parse_origin_edge_spec(origin_body, param_concave, decl.id)?;
        return Ok(EdgeSelection::ByFeatureOrigin {
            feature_id,
            concave_only,
        });
    }

    if let Some(near_body) = trimmed.strip_prefix("near:") {
        let tol_mm = opt_len(decl, params, &["edge_tol", "tolerance"])?.unwrap_or(1e-3);
        let pts = split_top_level_items(near_body, '|')
            .into_iter()
            .map(|p| Ok((parse_len_vec3_str(p, params)?, tol_mm)))
            .collect::<Result<Vec<_>, FeatureError>>()?;
        if pts.is_empty() {
            return Err(FeatureError::InvalidParameter(
                "edge selection `near:` requires at least one 3D point".to_string(),
            ));
        }
        return Ok(EdgeSelection::NearPoints(pts));
    }

    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    let tokens = split_top_level_items(inner, ',');
    let mut anchors = Vec::with_capacity(tokens.len());
    for tok in tokens {
        let t = strip_quotes(tok.trim());
        if !t.is_empty() {
            anchors.push(parse_entity_anchor(t, EntityKindDto::Edge)?);
        }
    }
    if anchors.is_empty() {
        return Err(FeatureError::InvalidParameter(format!(
            "feature {} edge selection produced empty anchor list",
            decl.id
        )));
    }
    Ok(EdgeSelection::Anchors(anchors))
}
