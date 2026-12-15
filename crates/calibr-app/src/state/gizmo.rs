//! `StudioState` gizmo handles, direct edit, and drag actions.

use std::collections::BTreeMap;

use cadr::brep::{EdgeId, FaceId, Profile2d, ProfileLoop2d, ProfileSegment2d, TessellationLod};
use calibr::features::EvaluatorConfig;
use calibr::model::{
    BodyId, CstDocument, CstPatch, FeatureDecl, FeatureId, PatchOp, Quantity, Unit, parse_unit,
};
use calibr::sketch::extract_profiles;
use calibr::view::{DisplayMaterial, GizmoHandle, GizmoKind, OrbitCamera, pick_gizmo_handle};

use super::fea_solve::mesh_aabb;
use super::inspector::format_persistent_ref_anchor;
use super::{
    ActiveGizmoDrag, DimHudState, FeatureBuilderDragTarget, FeatureBuilderKind, InspectorPanel,
    StudioState, explode_axis_label,
};
use crate::document::upsert_param_patch;
use crate::error::AppError;

pub(crate) const FB_HANDLE_PRIMARY: u32 = 101;
pub(crate) const FB_HANDLE_DIRECTION2: u32 = 102;

const EDGE_BISECTOR_FALLBACK: [f64; 3] = [
    0.0,
    -std::f64::consts::FRAC_1_SQRT_2,
    std::f64::consts::FRAC_1_SQRT_2,
];

pub(super) fn format_length_mm_in_unit(val_mm: f64, unit_label: &str) -> String {
    let unit = parse_unit(unit_label)
        .ok()
        .filter(|u| u.is_length())
        .unwrap_or(Unit::Mm);
    let converted = Quantity::from_unit(val_mm, Unit::Mm)
        .and_then(|q| q.to_unit(unit))
        .unwrap_or(val_mm);
    let decimals = match unit {
        Unit::M | Unit::Ft => 4,
        Unit::Cm | Unit::In => 3,
        _ => 2,
    };
    format!("{converted:.decimals$} {}", unit.as_str())
}

fn feature_builder_default_value(
    kind: FeatureBuilderKind,
    target: FeatureBuilderDragTarget,
) -> f64 {
    match (kind, target) {
        (_, FeatureBuilderDragTarget::Direction2) | (FeatureBuilderKind::Cut, _) => 10.0,
        (FeatureBuilderKind::Extrude, _) => 20.0,
        (FeatureBuilderKind::Fillet, _) => 2.0,
        (FeatureBuilderKind::Chamfer, _) => 1.5,
        _ => 10.0,
    }
}

pub(crate) fn step_feature_builder_gizmo_drag(
    drag: &mut ActiveGizmoDrag,
    handles: &mut [GizmoHandle],
    camera: &OrbitCamera,
    viewport_size: (u32, u32),
    screen_x: f64,
    screen_y: f64,
    mm_per_px: f64,
) -> f64 {
    let delta = compute_feature_builder_gizmo_delta(
        drag,
        camera,
        viewport_size,
        screen_x,
        screen_y,
        mm_per_px,
    );
    let next_val = (drag.feature_builder_base_value + delta).clamp(0.1, 1000.0);
    drag.current_delta_mm = next_val - drag.feature_builder_base_value;
    for h in handles {
        if h.id == drag.handle_id {
            update_feature_builder_handle_visual(h, drag, next_val);
        }
    }
    next_val
}

pub(crate) fn resolve_explode_drag_axis(
    kind: GizmoKind,
    base_offset: [f64; 3],
    delta_mm: f64,
) -> ([f64; 3], f64) {
    let (axis_idx, pos_axis, neg_axis) = match kind {
        GizmoKind::TranslateAxisX => (0usize, [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]),
        GizmoKind::TranslateAxisY => (1usize, [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]),
        _ => (2usize, [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]),
    };
    let signed_dist = base_offset[axis_idx] + delta_mm;
    if signed_dist >= 0.0 {
        (pos_axis, signed_dist)
    } else {
        (neg_axis, -signed_dist)
    }
}

fn insert_edge_selection_params(
    params: &mut BTreeMap<String, String>,
    resolved_edge_midpoint: Option<[f64; 3]>,
) {
    if let Some(mid) = resolved_edge_midpoint {
        params.insert(
            "edges".to_string(),
            format!(
                "near:[{:.3} mm, {:.3} mm, {:.3} mm]",
                mid[0], mid[1], mid[2]
            ),
        );
        params.insert("edge_tol".to_string(), "2 mm".to_string());
    } else {
        params.insert("edges".to_string(), "all".to_string());
    }
}

fn normalize_nonzero3(v: [f64; 3]) -> Option<[f64; 3]> {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len.is_finite() && len > 1e-6 {
        Some([v[0] / len, v[1] / len, v[2] / len])
    } else {
        None
    }
}

fn loop_signed_area_and_centroid(lp: &ProfileLoop2d) -> (f64, [f64; 2]) {
    let mut pts: Vec<[f64; 2]> = Vec::new();
    for seg in &lp.segments {
        let (t0, t1) = seg.domain();
        let steps = match seg {
            ProfileSegment2d::Line { .. } => 1_usize,
            ProfileSegment2d::Arc { sweep, .. } => {
                ((sweep.abs() / (std::f64::consts::PI / 16.0)).ceil() as usize).clamp(8, 64)
            }
            ProfileSegment2d::Circle { .. } => 64,
            ProfileSegment2d::Nurbs(_) => 24,
        };
        for k in 0..steps {
            let t = t0 + (t1 - t0) * (k as f64) / (steps as f64);
            if let Ok(uv) = seg.eval(t)
                && uv[0].is_finite()
                && uv[1].is_finite()
            {
                pts.push(uv);
            }
        }
    }
    if pts.is_empty() {
        return (0.0, [0.0, 0.0]);
    }
    if pts.len() >= 3 {
        let mut area2 = 0.0_f64;
        let mut cx = 0.0_f64;
        let mut cy = 0.0_f64;
        for i in 0..pts.len() {
            let p0 = pts[i];
            let p1 = pts[(i + 1) % pts.len()];
            let cross = p0[0] * p1[1] - p1[0] * p0[1];
            area2 += cross;
            cx += (p0[0] + p1[0]) * cross;
            cy += (p0[1] + p1[1]) * cross;
        }
        if area2.abs() > 1e-9 {
            return (0.5 * area2, [cx / (3.0 * area2), cy / (3.0 * area2)]);
        }
    }
    let inv = 1.0 / (pts.len() as f64);
    let [sx, sy] = pts
        .iter()
        .fold([0.0_f64; 2], |[ax, ay], p| [ax + p[0], ay + p[1]]);
    (0.0, [sx * inv, sy * inv])
}

fn profile_centroid_2d(profile: &Profile2d) -> [f64; 2] {
    let (outer_area, outer_c) = loop_signed_area_and_centroid(&profile.outer);
    let outer_abs = outer_area.abs();
    if outer_abs <= 1e-9 || profile.holes.is_empty() {
        return outer_c;
    }
    let mut net_area = outer_abs;
    let mut mx = outer_c[0] * outer_abs;
    let mut my = outer_c[1] * outer_abs;
    for hole in &profile.holes {
        let (ha, hc) = loop_signed_area_and_centroid(hole);
        let ha_abs = ha.abs();
        net_area -= ha_abs;
        mx -= hc[0] * ha_abs;
        my -= hc[1] * ha_abs;
    }
    if net_area > 1e-9 {
        [mx / net_area, my / net_area]
    } else {
        outer_c
    }
}

pub(crate) fn compute_feature_builder_gizmo_delta(
    drag: &ActiveGizmoDrag,
    camera: &OrbitCamera,
    viewport_size: (u32, u32),
    screen_x: f64,
    screen_y: f64,
    mm_per_px: f64,
) -> f64 {
    let p0 = drag.feature_builder_base_origin;
    let p1 = [
        p0[0] + drag.feature_builder_axis[0] * 5.0,
        p0[1] + drag.feature_builder_axis[1] * 5.0,
        p0[2] + drag.feature_builder_axis[2] * 5.0,
    ];
    if let (Some(s0), Some(s1)) = (
        camera.project_point(p0, viewport_size.0, viewport_size.1),
        camera.project_point(p1, viewport_size.0, viewport_size.1),
    ) {
        let sx = f64::from(s1[0] - s0[0]);
        let sy = f64::from(s1[1] - s0[1]);
        let len = sx.hypot(sy);
        if len > 2.0 {
            let dx = screen_x - drag.start_screen[0];
            let dy = screen_y - drag.start_screen[1];
            return ((dx * sx + dy * sy) / len) * (5.0 / len);
        }
    }
    (drag.start_screen[1] - screen_y) * mm_per_px
}

pub(crate) fn update_feature_builder_handle_visual(
    handle: &mut GizmoHandle,
    drag: &ActiveGizmoDrag,
    next_val: f64,
) {
    match handle.kind {
        GizmoKind::PushPullArrow => {
            let delta_offset = next_val.max(1.0) - drag.feature_builder_base_value.max(1.0);
            handle.origin = [
                drag.feature_builder_base_origin[0] + drag.feature_builder_axis[0] * delta_offset,
                drag.feature_builder_base_origin[1] + drag.feature_builder_axis[1] * delta_offset,
                drag.feature_builder_base_origin[2] + drag.feature_builder_axis[2] * delta_offset,
            ];
        }
        GizmoKind::FilletRadiusHandle | GizmoKind::ChamferDistanceHandle => {
            let delta_len = next_val - drag.feature_builder_base_value;
            handle.length_mm = (drag.feature_builder_base_length_mm + delta_len).clamp(6.0, 120.0);
        }
        GizmoKind::DraftAngleRing
        | GizmoKind::TranslateAxisX
        | GizmoKind::TranslateAxisY
        | GizmoKind::TranslateAxisZ => {}
    }
}

pub(crate) fn compute_gizmo_delta(
    kind: GizmoKind,
    start_screen: [f64; 2],
    screen_x: f64,
    screen_y: f64,
    mm_per_px: f64,
) -> f64 {
    let dx = screen_x - start_screen[0];
    let dy = start_screen[1] - screen_y;
    match kind {
        GizmoKind::TranslateAxisX => dx * mm_per_px,
        GizmoKind::DraftAngleRing => (dx * 0.25).clamp(-30.0, 30.0),
        GizmoKind::FilletRadiusHandle => (dx.hypot(dy) * mm_per_px * 0.5).clamp(0.2, 12.0),
        _ => dy * mm_per_px,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_gizmo_patch_with(
    drag: &ActiveGizmoDrag,
    doc: &CstDocument,
    fid: FeatureId,
    deps: Vec<FeatureId>,
    before: Option<FeatureId>,
    resolved_face_anchor: Option<&str>,
    resolved_edge_midpoint: Option<[f64; 3]>,
    pull_direction: [f32; 3],
) -> Option<(CstPatch, String)> {
    let delta = drag.current_delta_mm;
    if !delta.is_finite() || delta.abs() < 1e-3 {
        return None;
    }
    match drag.kind {
        GizmoKind::PushPullArrow => {
            if let Some(anchor) = resolved_face_anchor {
                let mut params = BTreeMap::new();
                params.insert("target".to_string(), anchor.to_string());
                params.insert("distance".to_string(), format!("{delta:.2} mm"));
                let mut decl =
                    FeatureDecl::new(fid, "offset_face", format!("OffsetFace {}", fid.0))
                        .with_deps(deps)
                        .with_params(params);
                decl.body = Some(drag.target_body);
                return Some((
                    CstPatch::single(PatchOp::InsertFeature {
                        before,
                        feature: Box::new(decl),
                    }),
                    format!("OffsetFace {delta:+.2} mm"),
                ));
            }
            if let Some(p) = doc
                .params()
                .into_iter()
                .find(|p| p.name.eq_ignore_ascii_case("height"))
                && let Some(cur) = p
                    .expr
                    .split_whitespace()
                    .next()
                    .and_then(|t| t.parse::<f64>().ok())
            {
                let next_h = (cur + delta).max(1.0);
                return Some((
                    upsert_param_patch("height", format!("{next_h:.2} mm")),
                    format!("Push/Pull height {delta:+.2} mm"),
                ));
            }
            let cut = delta < 0.0;
            let mut params = BTreeMap::new();
            params.insert("origin".to_string(), "[0 mm, 0 mm, 0 mm]".to_string());
            params.insert("width".to_string(), "40 mm".to_string());
            params.insert("depth".to_string(), "30 mm".to_string());
            params.insert(
                "height".to_string(),
                format!("{:.2} mm", delta.abs().max(0.5)),
            );
            if cut {
                params.insert("cut".to_string(), "true".to_string());
            }
            let mut decl = FeatureDecl::new(fid, "box", format!("PushPull {}", fid.0))
                .with_deps(deps)
                .with_params(params);
            decl.body = Some(drag.target_body);
            Some((
                CstPatch::single(PatchOp::InsertFeature {
                    before,
                    feature: Box::new(decl),
                }),
                format!("Push/Pull {delta:+.2} mm"),
            ))
        }
        GizmoKind::FilletRadiusHandle => {
            let rad = delta.abs().clamp(0.5, 12.0);
            let mut params = BTreeMap::new();
            params.insert("radius".to_string(), format!("{rad:.2} mm"));
            insert_edge_selection_params(&mut params, resolved_edge_midpoint);
            let mut decl = FeatureDecl::new(fid, "fillet", format!("Fillet R{rad:.1}"))
                .with_deps(deps)
                .with_params(params);
            decl.body = Some(drag.target_body);
            Some((
                CstPatch::single(PatchOp::InsertFeature {
                    before,
                    feature: Box::new(decl),
                }),
                format!("Fillet R{rad:.2} mm"),
            ))
        }
        GizmoKind::ChamferDistanceHandle => {
            let dist = delta.abs().clamp(0.2, 12.0);
            let mut params = BTreeMap::new();
            params.insert("distance".to_string(), format!("{dist:.2} mm"));
            insert_edge_selection_params(&mut params, resolved_edge_midpoint);
            let mut decl = FeatureDecl::new(fid, "chamfer", format!("Chamfer C{dist:.1}"))
                .with_deps(deps)
                .with_params(params);
            decl.body = Some(drag.target_body);
            Some((
                CstPatch::single(PatchOp::InsertFeature {
                    before,
                    feature: Box::new(decl),
                }),
                format!("Chamfer C{dist:.2} mm"),
            ))
        }
        GizmoKind::DraftAngleRing => {
            let ang = delta.clamp(-30.0, 30.0);
            let pull_str = format!(
                "[{:.3}, {:.3}, {:.3}]",
                pull_direction[0], pull_direction[1], pull_direction[2]
            );
            if let Some(anchor) = resolved_face_anchor {
                let mut params = BTreeMap::new();
                params.insert("face_ref".to_string(), anchor.to_string());
                params.insert("angle_deg".to_string(), format!("{ang:.2}"));
                params.insert("pull_direction".to_string(), pull_str);
                let mut decl =
                    FeatureDecl::new(fid, "draft_face", format!("DraftFace {ang:.1}deg"))
                        .with_deps(deps)
                        .with_params(params);
                decl.body = Some(drag.target_body);
                return Some((
                    CstPatch::single(PatchOp::InsertFeature {
                        before,
                        feature: Box::new(decl),
                    }),
                    format!("DraftFace {ang:+.1}°"),
                ));
            }
            let mut params = BTreeMap::new();
            params.insert("angle_deg".to_string(), format!("{ang:.2}"));
            params.insert("pull_direction".to_string(), pull_str);
            let mut decl = FeatureDecl::new(fid, "draft", format!("Draft {ang:.1}deg"))
                .with_deps(deps)
                .with_params(params);
            decl.body = Some(drag.target_body);
            Some((
                CstPatch::single(PatchOp::InsertFeature {
                    before,
                    feature: Box::new(decl),
                }),
                format!("Draft {ang:+.1}°"),
            ))
        }
        GizmoKind::TranslateAxisX | GizmoKind::TranslateAxisY | GizmoKind::TranslateAxisZ => {
            if let Some(anchor) = resolved_face_anchor {
                let (dx, dy, dz) = match drag.kind {
                    GizmoKind::TranslateAxisX => (delta, 0.0, 0.0),
                    GizmoKind::TranslateAxisY => (0.0, delta, 0.0),
                    _ => (0.0, 0.0, delta),
                };
                let mut params = BTreeMap::new();
                params.insert("target".to_string(), anchor.to_string());
                params.insert(
                    "delta".to_string(),
                    format!("[{dx:.2} mm, {dy:.2} mm, {dz:.2} mm]"),
                );
                let mut decl = FeatureDecl::new(fid, "move_face", format!("MoveFace {}", fid.0))
                    .with_deps(deps)
                    .with_params(params);
                decl.body = Some(drag.target_body);
                return Some((
                    CstPatch::single(PatchOp::InsertFeature {
                        before,
                        feature: Box::new(decl),
                    }),
                    format!("MoveFace [{dx:+.2}, {dy:+.2}, {dz:+.2}] mm"),
                ));
            }
            let target_param = match drag.kind {
                GizmoKind::TranslateAxisX => "width",
                GizmoKind::TranslateAxisY => "depth",
                _ => "height",
            };
            if let Some(p) = doc
                .params()
                .into_iter()
                .find(|p| p.name.eq_ignore_ascii_case(target_param))
                && let Some(cur) = p
                    .expr
                    .split_whitespace()
                    .next()
                    .and_then(|t| t.parse::<f64>().ok())
            {
                let next_v = (cur + delta).max(1.0);
                return Some((
                    upsert_param_patch(target_param, format!("{next_v:.2} mm")),
                    format!("Direct {target_param} {delta:+.2} mm"),
                ));
            }
            None
        }
    }
}

impl StudioState {
    /// Activates Direct Edit mode with a world-space triad anchor and `DirectEdit` inspector panel.
    pub fn start_direct_edit(&mut self) {
        self.activate_direct_edit(
            "Direct Face Edit".to_string(),
            "OffsetFace",
            "+2.00 mm (Normal)",
            "Direct Edit triad active on top face".to_string(),
        );
    }

    /// Activates Direct Edit mode for a named operation (`OffsetFace`, `KnifeImprint`,
    /// `ReplaceFace`, `DeleteFace`, `MoveFace`) with a world-space triad anchor and inspector.
    pub fn start_direct_edit_op(&mut self, op_name: &str, delta_label: &str) {
        self.activate_direct_edit(
            format!("Direct Edit · {op_name}"),
            op_name,
            delta_label,
            format!("Direct Edit active: {op_name}"),
        );
    }

    fn activate_direct_edit(
        &mut self,
        title: String,
        op_name: &str,
        delta_label: &str,
        toast: String,
    ) {
        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let fallback_top_center = [
            0.5 * (bmin[0] + bmax[0]),
            0.5 * (bmin[1] + bmax[1]),
            bmax[2],
        ];
        self.world_triad_anchor = Some(fallback_top_center);
        self.inspector = InspectorPanel::DirectEdit {
            title,
            op_name: op_name.to_string(),
            delta_label: delta_label.to_string(),
            ptn_status: "All downstream PTN anchors preserved".to_string(),
        };
        self.toast = Some((false, toast));
        self.bump_sketch_revision();
    }

    /// Rebuilds [`Self::active_gizmo_handles`] for the current face, edge, or body selection.
    pub fn refresh_gizmo_handles(&mut self) {
        self.active_gizmo_handles.clear();
        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let fallback_top_center = [
            0.5 * (bmin[0] + bmax[0]),
            0.5 * (bmin[1] + bmax[1]),
            bmax[2],
        ];
        let diag = ((bmax[0] - bmin[0]).powi(2)
            + (bmax[1] - bmin[1]).powi(2)
            + (bmax[2] - bmin[2]).powi(2))
        .sqrt()
        .max(20.0);
        let arrow_len = (diag * 0.25).clamp(10.0, 40.0);

        if self.inspector == InspectorPanel::ExplodedView {
            self.world_triad_anchor = None;
            let target_bid = self
                .explode_draft_body_id
                .map(BodyId)
                .filter(|bid| self.scene.bodies.contains_key(bid))
                .or_else(|| self.scene.selection.selected_bodies.iter().next().copied())
                .or_else(|| self.scene.bodies.keys().nth(1).copied())
                .or_else(|| self.scene.bodies.keys().next().copied());
            if let Some(bid) = target_bid {
                let anchor = self.scene_body_centroid(bid);
                self.active_gizmo_handles.push(GizmoHandle {
                    id: 10,
                    kind: GizmoKind::TranslateAxisX,
                    origin: anchor,
                    axis: [1.0, 0.0, 0.0],
                    length_mm: arrow_len,
                    hit_radius_px: 14.0,
                    active: false,
                });
                self.active_gizmo_handles.push(GizmoHandle {
                    id: 11,
                    kind: GizmoKind::TranslateAxisY,
                    origin: anchor,
                    axis: [0.0, 1.0, 0.0],
                    length_mm: arrow_len,
                    hit_radius_px: 14.0,
                    active: false,
                });
                self.active_gizmo_handles.push(GizmoHandle {
                    id: 12,
                    kind: GizmoKind::TranslateAxisZ,
                    origin: anchor,
                    axis: [0.0, 0.0, 1.0],
                    length_mm: arrow_len,
                    hit_radius_px: 14.0,
                    active: false,
                });
            }
            return;
        }

        if let InspectorPanel::FeatureBuilder(ref fb) = self.inspector {
            match fb.kind {
                FeatureBuilderKind::Extrude | FeatureBuilderKind::Cut => {
                    if (fb.kind == FeatureBuilderKind::Cut && self.scene.bodies.is_empty())
                        || !matches!(
                            fb.end_condition.trim().to_ascii_lowercase().as_str(),
                            "" | "blind"
                        )
                    {
                        return;
                    }
                    let default_depth =
                        feature_builder_default_value(fb.kind, FeatureBuilderDragTarget::Primary);
                    let primary_dist = self
                        .eval_inline_length_mm(&fb.primary_value)
                        .unwrap_or(default_depth)
                        .clamp(0.1, 1000.0);
                    let sketch_anchor = self.active_sketch.as_ref().and_then(|(sk, _)| {
                        extract_profiles(sk).ok().and_then(|profiles| {
                            profiles
                                .into_iter()
                                .max_by(|a, b| a.area.total_cmp(&b.area))
                                .map(|ep| {
                                    (
                                        sk.plane.lift_point(profile_centroid_2d(&ep.profile)),
                                        sk.plane.normal(),
                                    )
                                })
                        })
                    });
                    let (base_anchor, plane_normal) = sketch_anchor.unwrap_or_else(|| {
                        let fallback_normal = self
                            .active_sketch
                            .as_ref()
                            .map_or([0.0, 0.0, 1.0], |(sk, _)| sk.plane.normal());
                        (fallback_top_center, fallback_normal)
                    });
                    let plane_n = normalize_nonzero3(plane_normal).unwrap_or([0.0, 0.0, 1.0]);
                    let dir1 = if fb.kind == FeatureBuilderKind::Cut {
                        [-plane_n[0], -plane_n[1], -plane_n[2]]
                    } else {
                        plane_n
                    };
                    let make_push_pull = |id: u32, dir: [f64; 3], dist: f64| {
                        let offset = dist.max(1.0);
                        GizmoHandle {
                            id,
                            kind: GizmoKind::PushPullArrow,
                            origin: [
                                base_anchor[0] + dir[0] * offset,
                                base_anchor[1] + dir[1] * offset,
                                base_anchor[2] + dir[2] * offset,
                            ],
                            axis: dir,
                            length_mm: arrow_len,
                            hit_radius_px: 14.0,
                            active: false,
                        }
                    };
                    self.active_gizmo_handles.push(make_push_pull(
                        FB_HANDLE_PRIMARY,
                        dir1,
                        primary_dist,
                    ));
                    if fb.direction2_enabled {
                        let dir2_dist = self
                            .eval_inline_length_mm(&fb.direction2_distance)
                            .unwrap_or_else(|_| {
                                feature_builder_default_value(
                                    fb.kind,
                                    FeatureBuilderDragTarget::Direction2,
                                )
                            })
                            .clamp(0.1, 1000.0);
                        let dir2 = [-dir1[0], -dir1[1], -dir1[2]];
                        self.active_gizmo_handles.push(make_push_pull(
                            FB_HANDLE_DIRECTION2,
                            dir2,
                            dir2_dist,
                        ));
                    }
                }
                FeatureBuilderKind::Fillet | FeatureBuilderKind::Chamfer => {
                    if self.scene.bodies.is_empty() {
                        return;
                    }
                    let target_body = fb
                        .target_body_id
                        .map(BodyId)
                        .unwrap_or_else(|| self.active_body_id());
                    let selected_edge = self
                        .scene
                        .selection
                        .selected_edges
                        .iter()
                        .find(|&&(bid, _)| bid == target_body)
                        .or_else(|| self.scene.selection.selected_edges.iter().next())
                        .copied();
                    let (mn, mx) = self
                        .scene
                        .bodies
                        .get(&target_body)
                        .and_then(|b| mesh_aabb(&b.mesh.welded_positions))
                        .unwrap_or((bmin, bmax));
                    let fallback_mid = [0.5 * (mn[0] + mx[0]), mn[1], mx[2]];
                    let (edge_mid, edge_bisector) = if let Some((bid, eid)) = selected_edge {
                        let mid = self.resolve_edge_midpoint(bid, eid).unwrap_or(fallback_mid);
                        let bisector = self.resolve_edge_outward_bisector(bid, eid);
                        (mid, bisector)
                    } else {
                        (fallback_mid, EDGE_BISECTOR_FALLBACK)
                    };
                    let handle_kind = if fb.kind == FeatureBuilderKind::Fillet {
                        GizmoKind::FilletRadiusHandle
                    } else {
                        GizmoKind::ChamferDistanceHandle
                    };
                    let default_val =
                        feature_builder_default_value(fb.kind, FeatureBuilderDragTarget::Primary);
                    let val = self
                        .eval_inline_length_mm(&fb.primary_value)
                        .unwrap_or(default_val)
                        .clamp(0.1, 1000.0);
                    self.active_gizmo_handles.push(GizmoHandle {
                        id: FB_HANDLE_PRIMARY,
                        kind: handle_kind,
                        origin: edge_mid,
                        axis: edge_bisector,
                        length_mm: (arrow_len * 0.55 + val).clamp(6.0, 120.0),
                        hit_radius_px: 14.0,
                        active: false,
                    });
                }
                FeatureBuilderKind::Revolve
                | FeatureBuilderKind::Hole
                | FeatureBuilderKind::Shell
                | FeatureBuilderKind::Draft => {}
            }
            return;
        }

        if let Some(&(bid, fid)) = self.scene.selection.selected_faces.iter().next() {
            let (origin, normal) = self
                .last_eval
                .as_ref()
                .and_then(|ev| ev.bodies.get(&bid))
                .and_then(|b| b.solid.face_plane_info(fid).ok())
                .unwrap_or((fallback_top_center, [0.0, 0.0, 1.0]));
            self.active_gizmo_handles.push(GizmoHandle {
                id: 1,
                kind: GizmoKind::PushPullArrow,
                origin,
                axis: normal,
                length_mm: arrow_len,
                hit_radius_px: 14.0,
                active: false,
            });
            self.active_gizmo_handles.push(GizmoHandle {
                id: 2,
                kind: GizmoKind::DraftAngleRing,
                origin,
                axis: normal,
                length_mm: arrow_len * 0.65,
                hit_radius_px: 12.0,
                active: false,
            });
            return;
        }

        if let Some(&(bid, _eid)) = self.scene.selection.selected_edges.iter().next() {
            let mid = self
                .scene
                .bodies
                .get(&bid)
                .and_then(|b| mesh_aabb(&b.mesh.welded_positions))
                .map_or([bmax[0], 0.5 * (bmin[1] + bmax[1]), bmax[2]], |(mn, mx)| {
                    [mx[0], 0.5 * (mn[1] + mx[1]), mx[2]]
                });
            self.active_gizmo_handles.push(GizmoHandle {
                id: 3,
                kind: GizmoKind::FilletRadiusHandle,
                origin: mid,
                axis: [0.577_35, 0.577_35, 0.577_35],
                length_mm: arrow_len * 0.75,
                hit_radius_px: 14.0,
                active: false,
            });
            return;
        }

        if self.world_triad_anchor.is_some() || !self.scene.selection.selected_bodies.is_empty() {
            let anchor = self.world_triad_anchor.unwrap_or([
                0.5 * (bmin[0] + bmax[0]),
                0.5 * (bmin[1] + bmax[1]),
                bmax[2],
            ]);
            self.active_gizmo_handles.push(GizmoHandle {
                id: 10,
                kind: GizmoKind::TranslateAxisX,
                origin: anchor,
                axis: [1.0, 0.0, 0.0],
                length_mm: arrow_len,
                hit_radius_px: 12.0,
                active: false,
            });
            self.active_gizmo_handles.push(GizmoHandle {
                id: 11,
                kind: GizmoKind::TranslateAxisY,
                origin: anchor,
                axis: [0.0, 1.0, 0.0],
                length_mm: arrow_len,
                hit_radius_px: 12.0,
                active: false,
            });
            self.active_gizmo_handles.push(GizmoHandle {
                id: 12,
                kind: GizmoKind::PushPullArrow,
                origin: anchor,
                axis: [0.0, 0.0, 1.0],
                length_mm: arrow_len,
                hit_radius_px: 14.0,
                active: false,
            });
        }
    }

    /// Tests [`pick_gizmo_handle`] at viewport pixel `(screen_x, screen_y)` and begins a live
    /// [`ActiveGizmoDrag`] session if a handle is hit.
    pub fn begin_gizmo_drag(&mut self, screen_x: f64, screen_y: f64) -> bool {
        if self.active_gizmo_handles.is_empty() {
            return false;
        }
        let (origin, dir) = self.ray_for_pixel(screen_x, screen_y);
        let tol = self.pixel_pick_tolerance(1.0);
        let Some(handle_id) = pick_gizmo_handle(&self.active_gizmo_handles, origin, dir, tol)
        else {
            return false;
        };
        let Some(kind) = self
            .active_gizmo_handles
            .iter()
            .find(|h| h.id == handle_id)
            .map(|h| h.kind)
        else {
            return false;
        };
        self.start_gizmo_drag_for_handle(handle_id, kind, [screen_x, screen_y]);
        true
    }

    /// Starts an explicit [`ActiveGizmoDrag`] for `handle_id` and `kind` at `start_screen`.
    pub fn start_gizmo_drag_for_handle(
        &mut self,
        handle_id: u32,
        kind: GizmoKind,
        start_screen: [f64; 2],
    ) {
        for h in &mut self.active_gizmo_handles {
            h.active = h.id == handle_id;
        }
        let is_explode = self.inspector == InspectorPanel::ExplodedView;
        let fb_target = if let InspectorPanel::FeatureBuilder(ref fb) = self.inspector {
            match fb.kind {
                FeatureBuilderKind::Extrude | FeatureBuilderKind::Cut
                    if kind == GizmoKind::PushPullArrow =>
                {
                    if handle_id == FB_HANDLE_DIRECTION2 && fb.direction2_enabled {
                        Some(FeatureBuilderDragTarget::Direction2)
                    } else {
                        Some(FeatureBuilderDragTarget::Primary)
                    }
                }
                FeatureBuilderKind::Fillet if kind == GizmoKind::FilletRadiusHandle => {
                    Some(FeatureBuilderDragTarget::Primary)
                }
                FeatureBuilderKind::Chamfer if kind == GizmoKind::ChamferDistanceHandle => {
                    Some(FeatureBuilderDragTarget::Primary)
                }
                _ => None,
            }
        } else {
            None
        };
        let (fb_base_value, fb_base_origin, fb_axis, fb_base_length_mm) = if let (
            Some(target),
            InspectorPanel::FeatureBuilder(fb),
        ) =
            (fb_target, &self.inspector)
        {
            let raw = match target {
                FeatureBuilderDragTarget::Primary => fb.primary_value.as_str(),
                FeatureBuilderDragTarget::Direction2 => fb.direction2_distance.as_str(),
            };
            let default_val = feature_builder_default_value(fb.kind, target);
            let base_val = self
                .eval_inline_length_mm(raw)
                .unwrap_or(default_val)
                .clamp(0.1, 1000.0);
            let matched = self
                .active_gizmo_handles
                .iter()
                .find(|h| h.id == handle_id)
                .or_else(|| self.active_gizmo_handles.iter().find(|h| h.kind == kind));
            (
                base_val,
                matched.map_or([0.0, 0.0, 0.0], |h| h.origin),
                matched.map_or([0.0, 0.0, 1.0], |h| h.axis),
                matched.map_or(15.0, |h| h.length_mm),
            )
        } else {
            (0.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0)
        };
        let target_body = if is_explode {
            self.explode_draft_body_id
                .map(BodyId)
                .filter(|bid| self.scene.bodies.contains_key(bid))
                .unwrap_or_else(|| self.active_body_id())
        } else {
            self.active_body_id()
        };
        let target_face = self
            .scene
            .selection
            .selected_faces
            .iter()
            .next()
            .map(|&(_, f)| f);
        let target_edge = self
            .scene
            .selection
            .selected_edges
            .iter()
            .next()
            .map(|&(_, e)| e);
        let explode_base_steps = is_explode.then(|| self.explode_steps.clone());
        let explode_base_factor = self.explode_factor;
        let explode_base_offset = self
            .exploded_offsets
            .get(&target_body)
            .copied()
            .unwrap_or([0.0, 0.0, 0.0]);
        let explode_base_selected_step = self.explode_selected_step;
        let explode_base_draft_body_id = self.explode_draft_body_id;
        let explode_base_draft_axis = self.explode_draft_axis.clone();
        let explode_base_draft_distance_mm = self.explode_draft_distance_mm;
        let explode_base_draft_distance_text = self.explode_draft_distance_text.clone();
        self.active_gizmo_drag = Some(ActiveGizmoDrag {
            handle_id,
            kind,
            start_screen,
            current_delta_mm: 0.0,
            base_cst: self.history.doc.clone(),
            target_body,
            target_face,
            target_edge,
            feature_builder_target: fb_target,
            feature_builder_base_value: fb_base_value,
            feature_builder_base_origin: fb_base_origin,
            feature_builder_axis: fb_axis,
            feature_builder_base_length_mm: fb_base_length_mm,
            explode_base_steps,
            explode_base_factor,
            explode_base_offset,
            explode_base_selected_step,
            explode_base_draft_body_id,
            explode_base_draft_axis,
            explode_base_draft_distance_mm,
            explode_base_draft_distance_text,
        });
        let (title, field_name) = if is_explode {
            ("Explode Step", "distance")
        } else if let Some(target) = fb_target {
            match (kind, target) {
                (GizmoKind::PushPullArrow, FeatureBuilderDragTarget::Direction2) => {
                    ("Direction 2 Depth", "depth2")
                }
                (GizmoKind::PushPullArrow, _) => ("Extrude Depth", "depth"),
                (GizmoKind::FilletRadiusHandle, _) => ("Fillet Radius", "radius"),
                (GizmoKind::ChamferDistanceHandle, _) => ("Chamfer Distance", "distance"),
                _ => ("Feature Parameter", "value"),
            }
        } else {
            match kind {
                GizmoKind::PushPullArrow => ("Push / Pull Face", "delta"),
                GizmoKind::FilletRadiusHandle => ("Fillet Radius", "radius"),
                GizmoKind::ChamferDistanceHandle => ("Chamfer Distance", "distance"),
                GizmoKind::DraftAngleRing => ("Draft Angle", "angle"),
                GizmoKind::TranslateAxisX
                | GizmoKind::TranslateAxisY
                | GizmoKind::TranslateAxisZ => ("Move / Extrude", "distance"),
            }
        };
        let initial_hud_val = if fb_target.is_some() {
            format_length_mm_in_unit(fb_base_value, &self.unit_label)
        } else {
            "0.00 mm".to_string()
        };
        self.dim_hud = Some(DimHudState {
            title: title.to_string(),
            fields: vec![(field_name.to_string(), initial_hud_val)],
            active_idx: 0,
        });
        self.bump_sketch_revision();
    }

    pub(super) fn resolve_face_ptn_anchor(&self, bid: BodyId, fid: FaceId) -> Option<String> {
        if let Some(eval) = self.last_eval.as_ref()
            && let Some(body_state) = eval.bodies.get(&bid)
            && let Some(pref) = body_state
                .history
                .iter()
                .rev()
                .find_map(|h| h.face_result_ref(fid))
        {
            return Some(format_persistent_ref_anchor(&pref));
        }
        if let Some(comp) = self.assembly_components.get(&bid)
            && let Some(pref) = comp
                .history
                .iter()
                .rev()
                .find_map(|h| h.face_result_ref(fid))
        {
            return Some(format_persistent_ref_anchor(&pref));
        }
        None
    }

    pub(super) fn resolve_edge_midpoint(&self, bid: BodyId, eid: EdgeId) -> Option<[f64; 3]> {
        if let Some(body) = self.scene.bodies.get(&bid)
            && let Some(edge) = body.mesh.edges.iter().find(|e| e.edge == eid)
            && !edge.vertex_indices.is_empty()
        {
            let n = edge.vertex_indices.len();
            if n == 1 {
                return body
                    .mesh
                    .welded_positions
                    .get(edge.vertex_indices[0])
                    .copied();
            }
            if n % 2 == 1 {
                let mid_vi = edge.vertex_indices[n / 2];
                return body.mesh.welded_positions.get(mid_vi).copied();
            }
            let vi_a = edge.vertex_indices[n / 2 - 1];
            let vi_b = edge.vertex_indices[n / 2];
            if let (Some(pa), Some(pb)) = (
                body.mesh.welded_positions.get(vi_a),
                body.mesh.welded_positions.get(vi_b),
            ) {
                return Some([
                    0.5 * (pa[0] + pb[0]),
                    0.5 * (pa[1] + pb[1]),
                    0.5 * (pa[2] + pb[2]),
                ]);
            }
        }
        let (solid, _) = self.body_solid_and_history(bid)?;
        let edge = solid.model.edges.get(eid)?;
        let t_mid = 0.5 * (edge.t_range.0 + edge.t_range.1);
        edge.curve.try_eval(t_mid).ok()
    }

    pub(super) fn resolve_edge_outward_bisector(&self, bid: BodyId, eid: EdgeId) -> [f64; 3] {
        if let Some(body) = self.scene.bodies.get(&bid)
            && let Some(edge) = body.mesh.edges.iter().find(|e| e.edge == eid)
            && edge.vertex_indices.len() >= 2
        {
            let seg_idx = (edge.vertex_indices.len() - 1) / 2;
            let va = edge.vertex_indices[seg_idx];
            let vb = edge.vertex_indices[seg_idx + 1];
            let mut per_face: BTreeMap<FaceId, [f64; 3]> = BTreeMap::new();
            for (tri_idx, tri) in body.mesh.welded_triangles.iter().enumerate() {
                if tri.contains(&va)
                    && tri.contains(&vb)
                    && let (Some(&fid), Some(tri_n)) = (
                        body.mesh.triangle_faces.get(tri_idx),
                        body.mesh.face_normals.get(tri_idx),
                    )
                {
                    let avg_n = [
                        (tri_n[0][0] + tri_n[1][0] + tri_n[2][0]) / 3.0,
                        (tri_n[0][1] + tri_n[1][1] + tri_n[2][1]) / 3.0,
                        (tri_n[0][2] + tri_n[1][2] + tri_n[2][2]) / 3.0,
                    ];
                    let entry = per_face.entry(fid).or_insert([0.0, 0.0, 0.0]);
                    entry[0] += avg_n[0];
                    entry[1] += avg_n[1];
                    entry[2] += avg_n[2];
                }
            }
            if !per_face.is_empty() {
                let mut sum = [0.0_f64; 3];
                for fn_raw in per_face.into_values() {
                    if let Some(unit_n) = normalize_nonzero3(fn_raw) {
                        sum[0] += unit_n[0];
                        sum[1] += unit_n[1];
                        sum[2] += unit_n[2];
                    }
                }
                if let Some(bisector) = normalize_nonzero3(sum) {
                    return bisector;
                }
            }
        }
        if let Some((solid, _)) = self.body_solid_and_history(bid) {
            let mut sum = [0.0_f64; 3];
            for fid in solid.face_ids() {
                if solid
                    .face_edge_ids(fid)
                    .is_ok_and(|eids| eids.contains(&eid))
                {
                    let n_opt = solid
                        .face_plane_info(fid)
                        .map(|(_, n)| n)
                        .ok()
                        .or_else(|| solid.face_signature(fid).ok().map(|s| s.normal))
                        .or_else(|| {
                            solid
                                .model
                                .faces
                                .get(fid)
                                .map(|f| f.face_normal_at(0.0, 0.0))
                        });
                    if let Some(n) = n_opt.and_then(normalize_nonzero3) {
                        sum[0] += n[0];
                        sum[1] += n[1];
                        sum[2] += n[2];
                    }
                }
            }
            if let Some(bisector) = normalize_nonzero3(sum) {
                return bisector;
            }
        }
        EDGE_BISECTOR_FALLBACK
    }

    pub(super) fn build_gizmo_patch(&self, drag: &ActiveGizmoDrag) -> Option<(CstPatch, String)> {
        let fid = self.next_feature_id();
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(drag.target_body)
            .into_iter()
            .collect();
        let face_anchor = drag
            .target_face
            .and_then(|fid_ref| self.resolve_face_ptn_anchor(drag.target_body, fid_ref));
        let edge_mid = drag
            .target_edge
            .and_then(|eid_ref| self.resolve_edge_midpoint(drag.target_body, eid_ref));
        build_gizmo_patch_with(
            drag,
            &self.history.doc,
            fid,
            deps,
            self.insert_before_feature(),
            face_anchor.as_deref(),
            edge_mid,
            self.scene.pull_direction,
        )
    }

    /// Updates the active gizmo drag delta from `(screen_x, screen_y)`, refreshes the live
    /// `dim_hud` readout, and previews the staged geometry without mutating `self.history.doc`.
    pub fn update_gizmo_drag(&mut self, screen_x: f64, screen_y: f64) {
        let mm_per_px = self.pixel_pick_tolerance(1.0).max(0.15);
        let camera = self.scene.camera;
        let viewport_size = self.viewport_size;
        let Some(ref mut drag) = self.active_gizmo_drag else {
            return;
        };
        if drag.feature_builder_target.is_some() {
            let next_val = step_feature_builder_gizmo_drag(
                drag,
                &mut self.active_gizmo_handles,
                &camera,
                viewport_size,
                screen_x,
                screen_y,
                mm_per_px,
            );
            if let Some(ref mut hud) = self.dim_hud
                && let Some(slot) = hud.fields.first_mut()
            {
                slot.1 = format_length_mm_in_unit(next_val, &self.unit_label);
            }
            self.bump_sketch_revision();
            return;
        }
        let delta =
            compute_gizmo_delta(drag.kind, drag.start_screen, screen_x, screen_y, mm_per_px);
        drag.current_delta_mm = delta;
        let unit = if drag.kind == GizmoKind::DraftAngleRing {
            "deg"
        } else {
            "mm"
        };
        let explode_step = drag.explode_base_steps.as_ref().map(|_| {
            (
                drag.kind,
                drag.explode_base_offset,
                drag.explode_base_factor,
                drag.target_body,
            )
        });
        if let Some(ref mut hud) = self.dim_hud
            && let Some(slot) = hud.fields.first_mut()
        {
            slot.1 = format!("{delta:+.2} {unit}");
        }
        if let Some((kind, base_offset, base_factor, target_body)) = explode_step {
            let (unit_axis, abs_dist) = resolve_explode_drag_axis(kind, base_offset, delta);
            if base_factor <= 1e-6 {
                self.explode_steps.clear();
                self.explode_factor = 1.0;
            } else if self.explode_factor <= 1e-6 {
                self.explode_factor = 1.0;
            }
            let full_dist = abs_dist / self.explode_factor.max(1e-6);
            self.add_or_update_explode_step(target_body.0, unit_axis, full_dist);
            if let Some(ref mut hud) = self.dim_hud
                && let Some(slot) = hud.fields.first_mut()
            {
                slot.1 = format!("{:.1} mm ({})", full_dist, explode_axis_label(unit_axis));
            }
            return;
        }
        let Some(drag_ref) = self.active_gizmo_drag.as_ref() else {
            return;
        };
        if let Some((patch, _)) = self.build_gizmo_patch(drag_ref) {
            let mut preview_doc = drag_ref.base_cst.clone();
            if preview_doc.apply_patch(&patch).is_ok() {
                let active_sketches = self.active_sketches_map();
                if let Ok(eval) = calibr::features::evaluate_document(
                    &preview_doc,
                    self.active_config_id,
                    &active_sketches,
                    &EvaluatorConfig::default(),
                ) {
                    for (&bid, body_state) in &eval.bodies {
                        let mat = self
                            .scene
                            .bodies
                            .get(&bid)
                            .map_or(DisplayMaterial::aluminum(), |b| b.material);
                        let _ = self.scene.add_solid(
                            bid,
                            body_state.name.clone(),
                            &body_state.solid.model,
                            body_state.solid.solid,
                            TessellationLod::Drag,
                            mat,
                        );
                    }
                    self.bump_scene_revision();
                }
            }
        }
    }

    /// Cancels an active gizmo drag (`Esc`), restoring `base_cst` with ZERO CST mutation
    /// and zero entries pushed onto [`CommandHistory`](crate::document::CommandHistory).
    pub fn cancel_gizmo_drag(&mut self) -> bool {
        let Some(drag) = self.active_gizmo_drag.take() else {
            return false;
        };
        for h in &mut self.active_gizmo_handles {
            h.active = false;
        }
        self.dim_hud = None;
        if let Some(base_steps) = drag.explode_base_steps {
            self.explode_steps = base_steps;
            self.explode_factor = drag.explode_base_factor;
            self.explode_selected_step = drag.explode_base_selected_step;
            self.explode_draft_body_id = drag.explode_base_draft_body_id;
            self.explode_draft_axis = drag.explode_base_draft_axis;
            self.explode_draft_distance_mm = drag.explode_base_draft_distance_mm;
            self.explode_draft_distance_text = drag.explode_base_draft_distance_text;
            self.apply_explode_state();
            self.refresh_gizmo_handles();
            self.toast = Some((false, "Explode gizmo drag canceled".to_string()));
            self.bump_sketch_revision();
            return true;
        }
        if drag.feature_builder_target.is_some() {
            self.refresh_gizmo_handles();
            self.toast = Some((false, "Feature Builder gizmo drag canceled".to_string()));
            self.bump_sketch_revision();
            return true;
        }
        self.history.doc = drag.base_cst;
        self.last_eval_digest = None;
        if !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene();
        }
        self.toast = Some((false, "Gizmo drag canceled (no CST changes)".to_string()));
        self.bump_sketch_revision();
        true
    }

    /// Commits an active gizmo drag as a single atomic [`CstPatch`] so one `Ctrl+Z` reverts it.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if applying the atomic CST patch or re-evaluating fails.
    pub fn commit_gizmo_drag(&mut self) -> Result<bool, AppError> {
        let Some(drag) = self.active_gizmo_drag.take() else {
            return Ok(false);
        };
        for h in &mut self.active_gizmo_handles {
            h.active = false;
        }
        self.dim_hud = None;
        if let Some(target) = drag.feature_builder_target {
            let next_val =
                (drag.feature_builder_base_value + drag.current_delta_mm).clamp(0.1, 1000.0);
            let formatted = format_length_mm_in_unit(next_val, &self.unit_label);
            let mut updated = false;
            let param_label = match target {
                FeatureBuilderDragTarget::Primary => "parameter",
                FeatureBuilderDragTarget::Direction2 => "Direction 2 depth",
            };
            if let InspectorPanel::FeatureBuilder(ref mut fb) = self.inspector {
                match target {
                    FeatureBuilderDragTarget::Primary => fb.primary_value = formatted.clone(),
                    FeatureBuilderDragTarget::Direction2 => {
                        fb.direction2_distance = formatted.clone();
                    }
                }
                updated = true;
            }
            self.refresh_gizmo_handles();
            self.bump_sketch_revision();
            if updated {
                self.toast = Some((false, format!("Updated {param_label}: {formatted}")));
            }
            return Ok(updated);
        }
        if drag.explode_base_steps.is_some() {
            self.refresh_gizmo_handles();
            self.toast = Some((
                false,
                format!(
                    "Explode step updated: Body {} ({:.1} mm)",
                    drag.target_body.0, self.explode_draft_distance_mm
                ),
            ));
            return Ok(true);
        }
        self.history.doc = drag.base_cst.clone();
        let Some((patch, label)) = self.build_gizmo_patch(&drag) else {
            self.last_eval_digest = None;
            if !self.history.doc.features().is_empty() {
                let _ = self.evaluate_and_sync_scene()?;
            }
            return Ok(false);
        };
        self.apply_cst_patch(patch, label.clone())?;
        self.refresh_gizmo_handles();
        self.toast = Some((false, format!("Committed {label}")));
        Ok(true)
    }

    /// Applies the active `InspectorPanel::DirectEdit` via a real `CstPatch` (`InsertFeature`)
    /// or returns an explicit error if no active direct edit or valid target face exists.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no active direct edit exists, no target face anchor can be resolved,
    /// or CST patching/evaluation fails.
    pub fn apply_pending_direct_edit(&mut self) -> Result<(String, bool), AppError> {
        if self.commit_gizmo_drag()? {
            let op_name = match &self.inspector {
                InspectorPanel::DirectEdit { op_name, .. } => op_name.clone(),
                _ => "DirectEdit".to_owned(),
            };
            self.world_triad_anchor = None;
            self.inspector = InspectorPanel::Hidden;
            return Ok((op_name, true));
        }

        let (op_name, delta_label) = match &self.inspector {
            InspectorPanel::DirectEdit {
                op_name,
                delta_label,
                ..
            } => (op_name.clone(), delta_label.clone()),
            _ => {
                return Err(AppError::Cli(
                    "no active direct edit to apply (open Direct Edit or drag a gizmo first)"
                        .to_owned(),
                ));
            }
        };

        let (target_body, target_face) = self
            .scene
            .selection
            .selected_faces
            .iter()
            .next()
            .copied()
            .or_else(|| {
                let eval = self.last_eval.as_ref()?;
                let bid = self.active_body_id();
                let body = eval
                    .bodies
                    .get(&bid)
                    .or_else(|| eval.bodies.values().next())?;
                let actual_bid = if eval.bodies.contains_key(&bid) {
                    bid
                } else {
                    *eval.bodies.keys().next()?
                };
                let fid = body
                    .solid
                    .face_ids()
                    .into_iter()
                    .find_map(|f| {
                        let sig = body.solid.face_signature(f).ok()?;
                        (sig.kind == cadr::brep::SurfaceKind::Plane && sig.normal[2] > 0.7)
                            .then_some(f)
                    })
                    .or_else(|| body.solid.face_ids().into_iter().next())?;
                Some((actual_bid, fid))
            })
            .ok_or_else(|| {
                AppError::Cli(format!(
                    "DirectEdit '{op_name}' requires an evaluated body face target"
                ))
            })?;

        let anchor = self
            .resolve_face_ptn_anchor(target_body, target_face)
            .ok_or_else(|| {
                AppError::Cli(format!(
                    "DirectEdit '{op_name}' could not resolve persistent face anchor"
                ))
            })?;
        let fid = self.next_feature_id();
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let delta_mm = delta_label
            .split_whitespace()
            .find_map(|tok| tok.parse::<f64>().ok())
            .filter(|v| v.is_finite() && v.abs() > 1e-6)
            .unwrap_or(2.0);

        let mut params = BTreeMap::new();
        let (cst_kind, feat_label) = match op_name.as_str() {
            "DeleteFace" => {
                params.insert("target".to_string(), anchor);
                ("delete_face", format!("DeleteFace {}", fid.0))
            }
            "MoveFace" => {
                params.insert("target".to_string(), anchor);
                params.insert(
                    "delta".to_string(),
                    format!("[0 mm, 0 mm, {delta_mm:.2} mm]"),
                );
                ("move_face", format!("MoveFace {}", fid.0))
            }
            "ReplaceFace" => {
                let (origin, normal) = self
                    .last_eval
                    .as_ref()
                    .and_then(|ev| ev.bodies.get(&target_body))
                    .and_then(|b| b.solid.face_plane_info(target_face).ok())
                    .unwrap_or(([0.0, 0.0, 16.0], [0.0, 0.0, 1.0]));
                params.insert("target".to_string(), anchor);
                params.insert(
                    "plane_origin".to_string(),
                    format!(
                        "[{:.2} mm, {:.2} mm, {:.2} mm]",
                        origin[0] + normal[0] * delta_mm,
                        origin[1] + normal[1] * delta_mm,
                        origin[2] + normal[2] * delta_mm
                    ),
                );
                params.insert(
                    "plane_normal".to_string(),
                    format!("[{:.4}, {:.4}, {:.4}]", normal[0], normal[1], normal[2]),
                );
                ("replace_face", format!("ReplaceFace {}", fid.0))
            }
            "KnifeImprint" => {
                let (origin, _) = self
                    .last_eval
                    .as_ref()
                    .and_then(|ev| ev.bodies.get(&target_body))
                    .and_then(|b| b.solid.face_plane_info(target_face).ok())
                    .unwrap_or(([0.0, 0.0, 16.0], [0.0, 0.0, 1.0]));
                params.insert("target".to_string(), anchor);
                params.insert(
                    "start".to_string(),
                    format!(
                        "[{:.2} mm, {:.2} mm, {:.2} mm]",
                        origin[0] - 5.0,
                        origin[1],
                        origin[2]
                    ),
                );
                params.insert(
                    "end".to_string(),
                    format!(
                        "[{:.2} mm, {:.2} mm, {:.2} mm]",
                        origin[0] + 5.0,
                        origin[1],
                        origin[2]
                    ),
                );
                ("knife_imprint", format!("KnifeImprint {}", fid.0))
            }
            _ => {
                params.insert("target".to_string(), anchor);
                params.insert("distance".to_string(), format!("{delta_mm:.2} mm"));
                ("offset_face", format!("OffsetFace {}", fid.0))
            }
        };

        let mut decl = FeatureDecl::new(fid, cst_kind, feat_label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Direct Edit {feat_label}"))?;
        self.world_triad_anchor = None;
        self.inspector = InspectorPanel::Hidden;
        self.toast = Some((false, format!("Applied Direct Edit: {feat_label}")));
        Ok((op_name, false))
    }
}
