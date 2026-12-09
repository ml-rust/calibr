//! `StudioState` gizmo handles, direct edit, and drag actions.

use std::collections::BTreeMap;

use cadr::brep::{EdgeId, FaceId, TessellationLod};
use calibr::features::EvaluatorConfig;
use calibr::model::{BodyId, CstPatch, FeatureDecl, FeatureId, PatchOp};
use calibr::view::{DisplayMaterial, GizmoHandle, GizmoKind, pick_gizmo_handle};

use super::fea_solve::mesh_aabb;
use super::inspector::format_persistent_ref_anchor;
use super::{ActiveGizmoDrag, DimHudState, InspectorPanel, StudioState, explode_axis_label};
use crate::document::upsert_param_patch;
use crate::error::AppError;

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
        self.world_triad_anchor = Some([
            0.5 * (bmin[0] + bmax[0]),
            0.5 * (bmin[1] + bmax[1]),
            bmax[2],
        ]);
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

        if let Some(&(bid, fid)) = self.scene.selection.selected_faces.iter().next() {
            let (origin, normal) = self
                .last_eval
                .as_ref()
                .and_then(|ev| ev.bodies.get(&bid))
                .and_then(|b| b.solid.face_plane_info(fid).ok())
                .unwrap_or((
                    [
                        0.5 * (bmin[0] + bmax[0]),
                        0.5 * (bmin[1] + bmax[1]),
                        bmax[2],
                    ],
                    [0.0, 0.0, 1.0],
                ));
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
        } else {
            match kind {
                GizmoKind::PushPullArrow => ("Push / Pull Face", "delta"),
                GizmoKind::FilletRadiusHandle => ("Fillet Radius", "radius"),
                GizmoKind::DraftAngleRing => ("Draft Angle", "angle"),
                GizmoKind::TranslateAxisX
                | GizmoKind::TranslateAxisY
                | GizmoKind::TranslateAxisZ => ("Move / Extrude", "distance"),
            }
        };
        self.dim_hud = Some(DimHudState {
            title: title.to_string(),
            fields: vec![(field_name.to_string(), "0.00 mm".to_string())],
            active_idx: 0,
        });
        self.bump_sketch_revision();
    }

    pub(super) fn resolve_face_ptn_anchor(&self, bid: BodyId, fid: FaceId) -> Option<String> {
        let eval = self.last_eval.as_ref()?;
        let body_state = eval.bodies.get(&bid)?;
        let pref = body_state
            .history
            .iter()
            .rev()
            .find_map(|h| h.face_result_ref(fid))?;
        Some(format_persistent_ref_anchor(&pref))
    }

    fn resolve_edge_midpoint(&self, bid: BodyId, eid: EdgeId) -> Option<[f64; 3]> {
        let body = self.scene.bodies.get(&bid)?;
        let edge = body.mesh.edges.iter().find(|e| e.edge == eid)?;
        if edge.vertex_indices.is_empty() {
            return None;
        }
        let mid_vi = edge.vertex_indices[edge.vertex_indices.len() / 2];
        body.mesh.welded_positions.get(mid_vi).copied()
    }

    pub(super) fn build_gizmo_patch(&self, drag: &ActiveGizmoDrag) -> Option<(CstPatch, String)> {
        let delta = drag.current_delta_mm;
        if !delta.is_finite() || delta.abs() < 1e-3 {
            return None;
        }
        let fid = self.next_feature_id();
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(drag.target_body)
            .into_iter()
            .collect();
        match drag.kind {
            GizmoKind::PushPullArrow => {
                // When an explicit face is picked and has a live PTN anchor, bind `offset_face`
                // directly to that PTN ref instead of appending a hardcoded box.
                if let Some(target_face) = drag.target_face
                    && let Some(anchor) =
                        self.resolve_face_ptn_anchor(drag.target_body, target_face)
                {
                    let mut params = BTreeMap::new();
                    params.insert("target".to_string(), anchor);
                    params.insert("distance".to_string(), format!("{delta:.2} mm"));
                    let mut decl =
                        FeatureDecl::new(fid, "offset_face", format!("OffsetFace {}", fid.0))
                            .with_deps(deps)
                            .with_params(params);
                    decl.body = Some(drag.target_body);
                    return Some((
                        CstPatch::single(PatchOp::InsertFeature {
                            before: None,
                            feature: Box::new(decl),
                        }),
                        format!("OffsetFace {delta:+.2} mm"),
                    ));
                }
                // Otherwise update top-level `height` param if present for smooth parametric drag.
                if let Some(p) = self
                    .history
                    .doc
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
                        before: None,
                        feature: Box::new(decl),
                    }),
                    format!("Push/Pull {delta:+.2} mm"),
                ))
            }
            GizmoKind::FilletRadiusHandle => {
                let rad = delta.abs().clamp(0.5, 12.0);
                let mut params = BTreeMap::new();
                params.insert("radius".to_string(), format!("{rad:.2} mm"));
                if let Some(target_edge) = drag.target_edge
                    && let Some(mid) = self.resolve_edge_midpoint(drag.target_body, target_edge)
                {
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
                let mut decl = FeatureDecl::new(fid, "fillet", format!("Fillet R{rad:.1}"))
                    .with_deps(deps)
                    .with_params(params);
                decl.body = Some(drag.target_body);
                Some((
                    CstPatch::single(PatchOp::InsertFeature {
                        before: None,
                        feature: Box::new(decl),
                    }),
                    format!("Fillet R{rad:.2} mm"),
                ))
            }
            GizmoKind::DraftAngleRing => {
                let ang = delta.clamp(-30.0, 30.0);
                let pull = self.scene.pull_direction;
                let pull_str = format!("[{:.3}, {:.3}, {:.3}]", pull[0], pull[1], pull[2]);
                if let Some(target_face) = drag.target_face
                    && let Some(anchor) =
                        self.resolve_face_ptn_anchor(drag.target_body, target_face)
                {
                    let mut params = BTreeMap::new();
                    params.insert("face_ref".to_string(), anchor);
                    params.insert("angle_deg".to_string(), format!("{ang:.2}"));
                    params.insert("pull_direction".to_string(), pull_str);
                    let mut decl =
                        FeatureDecl::new(fid, "draft_face", format!("DraftFace {ang:.1}deg"))
                            .with_deps(deps)
                            .with_params(params);
                    decl.body = Some(drag.target_body);
                    return Some((
                        CstPatch::single(PatchOp::InsertFeature {
                            before: None,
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
                        before: None,
                        feature: Box::new(decl),
                    }),
                    format!("Draft {ang:+.1}°"),
                ))
            }
            GizmoKind::TranslateAxisX | GizmoKind::TranslateAxisY | GizmoKind::TranslateAxisZ => {
                if let Some(target_face) = drag.target_face
                    && let Some(anchor) =
                        self.resolve_face_ptn_anchor(drag.target_body, target_face)
                {
                    let (dx, dy, dz) = match drag.kind {
                        GizmoKind::TranslateAxisX => (delta, 0.0, 0.0),
                        GizmoKind::TranslateAxisY => (0.0, delta, 0.0),
                        _ => (0.0, 0.0, delta),
                    };
                    let mut params = BTreeMap::new();
                    params.insert("target".to_string(), anchor);
                    params.insert(
                        "delta".to_string(),
                        format!("[{dx:.2} mm, {dy:.2} mm, {dz:.2} mm]"),
                    );
                    let mut decl =
                        FeatureDecl::new(fid, "move_face", format!("MoveFace {}", fid.0))
                            .with_deps(deps)
                            .with_params(params);
                    decl.body = Some(drag.target_body);
                    return Some((
                        CstPatch::single(PatchOp::InsertFeature {
                            before: None,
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
                if let Some(p) = self
                    .history
                    .doc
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

    /// Updates the active gizmo drag delta from `(screen_x, screen_y)`, refreshes the live
    /// `dim_hud` readout, and previews the staged geometry without mutating `self.history.doc`.
    pub fn update_gizmo_drag(&mut self, screen_x: f64, screen_y: f64) {
        let mm_per_px = self.pixel_pick_tolerance(1.0).max(0.15);
        let Some(ref mut drag) = self.active_gizmo_drag else {
            return;
        };
        let dx = screen_x - drag.start_screen[0];
        let dy = drag.start_screen[1] - screen_y;
        let delta = match drag.kind {
            GizmoKind::TranslateAxisX => dx * mm_per_px,
            GizmoKind::DraftAngleRing => (dx * 0.25).clamp(-30.0, 30.0),
            GizmoKind::FilletRadiusHandle => (dx.hypot(dy) * mm_per_px * 0.5).clamp(0.2, 12.0),
            _ => dy * mm_per_px,
        };
        drag.current_delta_mm = delta;
        let unit = if drag.kind == GizmoKind::DraftAngleRing {
            "deg"
        } else {
            "mm"
        };
        if let Some(ref mut hud) = self.dim_hud
            && let Some(slot) = hud.fields.first_mut()
        {
            slot.1 = format!("{delta:+.2} {unit}");
        }
        let drag_snapshot = drag.clone();
        if drag_snapshot.explode_base_steps.is_some() {
            let (axis_idx, pos_axis, neg_axis) = match drag_snapshot.kind {
                GizmoKind::TranslateAxisX => (0usize, [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]),
                GizmoKind::TranslateAxisY => (1usize, [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]),
                _ => (2usize, [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]),
            };
            let base_along = drag_snapshot.explode_base_offset[axis_idx];
            let signed_dist = base_along + delta;
            let (unit_axis, abs_dist) = if signed_dist >= 0.0 {
                (pos_axis, signed_dist)
            } else {
                (neg_axis, -signed_dist)
            };
            if drag_snapshot.explode_base_factor <= 1e-6 {
                self.explode_steps.clear();
                self.explode_factor = 1.0;
            } else if self.explode_factor <= 1e-6 {
                self.explode_factor = 1.0;
            }
            let full_dist = abs_dist / self.explode_factor.max(1e-6);
            self.add_or_update_explode_step(drag_snapshot.target_body.0, unit_axis, full_dist);
            if let Some(ref mut hud) = self.dim_hud
                && let Some(slot) = hud.fields.first_mut()
            {
                slot.1 = format!("{:.1} mm ({})", full_dist, explode_axis_label(unit_axis));
            }
            return;
        }
        if let Some((patch, _)) = self.build_gizmo_patch(&drag_snapshot) {
            let mut preview_doc = drag_snapshot.base_cst.clone();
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
}
