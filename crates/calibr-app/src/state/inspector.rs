//! `StudioState` inspector panel actions and anchor formatting helpers.

use std::collections::BTreeMap;

use cadr::brep::{LocalRole, Profile2d, ProfileSegment2d, Surface};
use calibr::assembly::InstanceId;
use calibr::model::{
    BodyId, CstItem, CstPatch, Dimension, Expr, FeatureDecl, FeatureId, ModelError, ParameterTable,
    PatchOp, Quantity, Unit, to_unit,
};
use calibr::sketch::{Sketch2d, extract_profiles};

use super::evaluate::quote_cst_string;
use super::{
    DimHudState, FeatureBuilderKind, FeatureBuilderState, InspectorPanel, StudioState,
    WorkspaceMode, explode_axis_from_label,
};
use crate::error::AppError;

impl StudioState {
    /// Toggles or opens `InspectorPanel::FeatureEdit` (`Ctrl+1` and RMB `Edit Feature`).
    pub fn toggle_feature_inspector(&mut self) {
        self.text_input_focused = false;
        if self.inspector == InspectorPanel::ExplodedView {
            self.close_explode_panel();
            return;
        }
        if self.inspector.is_docked() {
            self.inspector = InspectorPanel::Hidden;
            return;
        }
        self.open_feature_inspector();
    }

    /// Opens `InspectorPanel::FeatureEdit` populated from the selected feature or document parameters.
    pub fn open_feature_inspector(&mut self) {
        self.ensure_history_seeded();
        let target_decl = self
            .features
            .iter()
            .find(|f| f.is_selected)
            .map(|f| FeatureId(f.id))
            .and_then(|fid| {
                self.history
                    .doc
                    .features()
                    .into_iter()
                    .find(|d| d.id == fid)
            })
            .or_else(|| self.history.doc.features().into_iter().next_back());
        let title = self.features.iter().find(|f| f.is_selected).map_or_else(
            || "Edit Parameters".to_string(),
            |f| format!("Edit {}", f.label),
        );
        let fields: Vec<(String, String)> = if !self.params.is_empty() {
            self.params
                .iter()
                .map(|p| (p.name.clone(), p.expr.clone()))
                .collect()
        } else {
            self.history
                .extract_param_rows()
                .into_iter()
                .map(|p| (p.name, p.expr))
                .collect()
        };
        let flag_on = |key: &str, default_val: bool| -> bool {
            target_decl
                .as_ref()
                .and_then(|d| d.params.get(key))
                .map_or(default_val, |v| v.trim().eq_ignore_ascii_case("true"))
        };
        let cut_default = target_decl
            .as_ref()
            .is_some_and(|d| d.kind.eq_ignore_ascii_case("cut"));
        self.inspector_dismissed = false;
        self.inspector = InspectorPanel::FeatureEdit {
            title,
            fields,
            mode_chips: vec![
                ("Symmetric".to_string(), flag_on("symmetric", false)),
                ("Cut".to_string(), flag_on("cut", cut_default)),
                ("Merge".to_string(), flag_on("merge", true)),
            ],
        };
    }

    /// Toggles a boolean feature flag (`Symmetric`, `Cut`, `Merge`, or `3D Bend Overlay`) on the
    /// selected/active feature or sheet-metal flat-pattern inspector and re-evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no target feature exists or CST patching/evaluation fails.
    pub fn toggle_feature_edit_flag(&mut self, flag_label: &str) -> Result<bool, AppError> {
        self.ensure_history_seeded();
        if flag_label.trim().eq_ignore_ascii_case("3d bend overlay") {
            let currently_on = match &self.inspector {
                InspectorPanel::FeatureEdit { mode_chips, .. } => mode_chips
                    .iter()
                    .find(|(lbl, _)| lbl.eq_ignore_ascii_case("3d bend overlay"))
                    .map_or(!self.overlay_3d_lines.is_empty(), |(_, active)| *active),
                _ => !self.overlay_3d_lines.is_empty(),
            };
            let next = !currently_on;
            let _ = self.sheet_unfold_flat_pattern_with(None, next)?;
            return Ok(next);
        }
        let key = match flag_label.trim().to_ascii_lowercase().as_str() {
            "symmetric" => "symmetric",
            "cut" => "cut",
            "merge" => "merge",
            other => {
                return Err(AppError::Cli(format!(
                    "unsupported feature flag '{other}' (expected Symmetric, Cut, Merge, or 3D Bend Overlay)"
                )));
            }
        };
        let target_decl = self
            .features
            .iter()
            .find(|f| f.is_selected)
            .map(|f| FeatureId(f.id))
            .and_then(|fid| {
                self.history
                    .doc
                    .features()
                    .into_iter()
                    .find(|d| d.id == fid)
                    .cloned()
            })
            .or_else(|| self.history.doc.features().into_iter().next_back().cloned())
            .ok_or_else(|| AppError::Cli("no feature in document to update".to_owned()))?;
        let default_val = match key {
            "cut" => target_decl.kind.eq_ignore_ascii_case("cut"),
            "merge" => true,
            _ => false,
        };
        let current = target_decl
            .params
            .get(key)
            .map_or(default_val, |v| v.trim().eq_ignore_ascii_case("true"));
        let next = !current;
        let patch = CstPatch::single(PatchOp::UpdateFeatureParam {
            feature_id: target_decl.id,
            key: key.to_owned(),
            value: Some(if next { "true" } else { "false" }.to_owned()),
        });
        self.apply_cst_patch(patch, format!("Set {} {key}={next}", target_decl.name))?;
        if let InspectorPanel::FeatureEdit {
            ref mut mode_chips, ..
        } = self.inspector
            && let Some(slot) = mode_chips
                .iter_mut()
                .find(|(lbl, _)| lbl.eq_ignore_ascii_case(flag_label.trim()))
        {
            slot.1 = next;
        }
        self.toast = Some((
            false,
            format!(
                "{} {key}: {}",
                target_decl.name,
                if next { "ON" } else { "OFF" }
            ),
        ));
        Ok(next)
    }

    /// Opens `InspectorPanel::FeatureBuilder` pre-populated with sensible defaults and a live
    /// target summary for `kind`.
    pub fn open_feature_builder(&mut self, kind: FeatureBuilderKind) {
        self.text_input_focused = false;
        if self.exploded_view || self.inspector == InspectorPanel::ExplodedView {
            self.close_explode_panel();
        }
        let has_body = !self.scene.bodies.is_empty()
            || !self.bodies.is_empty()
            || !self.history.doc.features().is_empty();
        let target_body = self.active_body_id();
        let (sketch_profile_count, sketch_hole_count) = self
            .active_sketch
            .as_ref()
            .and_then(|(sk, _)| extract_profiles(sk).ok())
            .map_or((0, 0), |profiles| {
                let holes: usize = profiles.iter().map(|ep| ep.profile.holes.len()).sum();
                (profiles.len(), holes)
            });
        let sketch_profile_desc = if sketch_hole_count > 0 {
            format!(
                "{sketch_profile_count} profile{}, {sketch_hole_count} hole{}",
                if sketch_profile_count == 1 { "" } else { "s" },
                if sketch_hole_count == 1 { "" } else { "s" }
            )
        } else {
            format!(
                "{sketch_profile_count} closed profile{}",
                if sketch_profile_count == 1 { "" } else { "s" }
            )
        };
        let selected_edges = self.scene.selection.selected_edges.len();

        let target_summary = match kind {
            FeatureBuilderKind::Extrude => {
                if sketch_profile_count > 0 {
                    format!("Target: Active sketch ({sketch_profile_desc})")
                } else if has_body {
                    format!("Target: Body #{} (boss extrusion)", target_body.0)
                } else {
                    "Blank document — creates starter block (or sketch a profile first)".to_string()
                }
            }
            FeatureBuilderKind::Cut => {
                if !has_body {
                    "No body yet — sketch & extrude a solid first".to_string()
                } else if sketch_profile_count > 0 {
                    format!(
                        "Target: Body #{} · Active sketch ({sketch_profile_desc})",
                        target_body.0
                    )
                } else {
                    format!("Target: Body #{} (pocket cut)", target_body.0)
                }
            }
            FeatureBuilderKind::Revolve => {
                if sketch_profile_count > 0 {
                    format!("Target: Active sketch ({sketch_profile_desc})")
                } else {
                    "Target: New revolved solid".to_string()
                }
            }
            FeatureBuilderKind::Hole => {
                if !has_body {
                    "No body yet — sketch & extrude a solid first".to_string()
                } else {
                    format!("Target: Body #{} · Top face center", target_body.0)
                }
            }
            FeatureBuilderKind::Fillet | FeatureBuilderKind::Chamfer => {
                if !has_body {
                    "No body yet — sketch & extrude a solid first".to_string()
                } else if selected_edges > 0 {
                    format!(
                        "Target: Body #{} · {selected_edges} selected edge{}",
                        target_body.0,
                        if selected_edges == 1 { "" } else { "s" }
                    )
                } else {
                    format!("Target: Body #{} · Sharp edges", target_body.0)
                }
            }
            FeatureBuilderKind::Shell => {
                if !has_body {
                    "No body yet — sketch & extrude a solid first".to_string()
                } else {
                    format!("Target: Body #{} · Top open face", target_body.0)
                }
            }
            FeatureBuilderKind::Draft => {
                if !has_body {
                    "No body yet — sketch & extrude a solid first".to_string()
                } else {
                    format!("Target: Body #{} · Pull +Z", target_body.0)
                }
            }
        };

        let default_edge_mode = if selected_edges > 0 {
            "selected".to_string()
        } else {
            "sharp".to_string()
        };

        let (primary_value, secondary_value, tertiary_value, symmetric) = match kind {
            FeatureBuilderKind::Extrude => (
                "20.0 mm".to_string(),
                "40.0 mm".to_string(),
                "30.0 mm".to_string(),
                false,
            ),
            FeatureBuilderKind::Cut => ("10.0 mm".to_string(), String::new(), String::new(), false),
            FeatureBuilderKind::Revolve => (
                "360.0 deg".to_string(),
                "12.0 mm".to_string(),
                "24.0 mm".to_string(),
                false,
            ),
            FeatureBuilderKind::Hole => (
                "8.0 mm".to_string(),
                "through".to_string(),
                String::new(),
                true,
            ),
            FeatureBuilderKind::Fillet => {
                let r = self.safe_default_edge_blend_mm(target_body, 2.0);
                (format!("{r:.1} mm"), String::new(), String::new(), false)
            }
            FeatureBuilderKind::Chamfer => {
                let d = self.safe_default_edge_blend_mm(target_body, 1.5);
                (format!("{d:.1} mm"), String::new(), String::new(), false)
            }
            FeatureBuilderKind::Shell => {
                ("2.0 mm".to_string(), String::new(), String::new(), false)
            }
            FeatureBuilderKind::Draft => {
                ("2.0 deg".to_string(), String::new(), String::new(), false)
            }
        };

        self.active_tool = Some(kind.icon());
        self.active_part_collector = None;
        let merge = kind == FeatureBuilderKind::Extrude && has_body;
        let pre_body = self
            .scene
            .selection
            .selected_bodies
            .iter()
            .next()
            .map(|b| b.0);
        let pre_edges = self.selected_edge_collector_entries(target_body);
        let pre_faces = self.selected_face_collector_entries(target_body);
        let (target_face_anchor, target_face_label) = pre_faces
            .first()
            .cloned()
            .map_or((None, String::new()), |(a, l)| (Some(a), l));
        self.active_gizmo_drag = None;
        self.dim_hud = None;
        self.inspector_dismissed = false;
        self.inspector = InspectorPanel::FeatureBuilder(Box::new(FeatureBuilderState {
            kind,
            primary_value,
            secondary_value,
            tertiary_value,
            symmetric,
            merge,
            edge_mode: default_edge_mode,
            target_summary,
            target_body_id: pre_body,
            end_condition: "Blind".to_string(),
            target_face_anchor,
            target_face_label,
            target_faces: pre_faces,
            target_vertex_point: None,
            target_vertex_label: String::new(),
            target_edges: pre_edges,
            axis_ref: None,
            offset_from_surface_mm: "2.0 mm".to_string(),
            draft_angle_deg: "0.0 deg".to_string(),
            thin_feature: false,
            thin_wall_mm: "1.5 mm".to_string(),
            direction2_enabled: false,
            direction2_distance: "10.0 mm".to_string(),
            tangent_chain: false,
            chamfer_mode: "Two Distances".to_string(),
            chamfer_angle_deg: "45.0 deg".to_string(),
            variable_radius_enabled: false,
            variable_radius_end: "3.0 mm".to_string(),
            hole_standard: "Custom".to_string(),
            hole_kind: "Clearance".to_string(),
            hole_size: "M6".to_string(),
            hole_fit: "Normal".to_string(),
        }));
        self.toast = Some((
            false,
            format!(
                "{} builder open — adjust parameters and click Apply",
                kind.title()
            ),
        ));
        self.refresh_gizmo_handles();
        self.bump_sketch_revision();
    }

    /// Closes `InspectorPanel::FeatureBuilder` and resets focus/tool state without mutating the CST.
    pub fn close_feature_builder(&mut self) {
        if matches!(self.inspector, InspectorPanel::FeatureBuilder(_)) {
            self.inspector = InspectorPanel::Hidden;
        }
        self.active_tool = None;
        self.active_part_collector = None;
        self.text_input_focused = false;
        self.focused_semantic_id = None;
        if self
            .active_gizmo_drag
            .as_ref()
            .is_some_and(|d| d.feature_builder_target.is_some())
        {
            self.active_gizmo_drag = None;
            self.dim_hud = None;
        }
        self.refresh_gizmo_handles();
        self.bump_sketch_revision();
    }

    /// Evaluates and commits the currently open [`InspectorPanel::FeatureBuilder`] into the live
    /// CST document, updating the 3D B-Rep scene and closing the builder on success.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no feature builder is open, an input expression is invalid, a
    /// required target body is missing, or parametric B-Rep evaluation fails.
    pub fn apply_feature_builder(&mut self) -> Result<FeatureId, AppError> {
        if self
            .active_gizmo_drag
            .as_ref()
            .is_some_and(|d| d.feature_builder_target.is_some())
        {
            let _ = self.commit_gizmo_drag()?;
        }
        let builder = match &self.inspector {
            InspectorPanel::FeatureBuilder(fb) => fb.as_ref().clone(),
            _ => {
                return Err(AppError::Cli(
                    "No active Feature Builder inspector is open".to_string(),
                ));
            }
        };

        let from_sketch = self.workspace == WorkspaceMode::Sketch;
        let has_body = !self.scene.bodies.is_empty()
            || !self.bodies.is_empty()
            || !self.history.doc.features().is_empty();
        let target_body = builder
            .target_body_id
            .map(BodyId)
            .unwrap_or_else(|| self.active_body_id());
        let fid = match builder.kind {
            FeatureBuilderKind::Extrude | FeatureBuilderKind::Cut => {
                let cut = builder.kind == FeatureBuilderKind::Cut;
                let end_cond_lower = builder.end_condition.trim().to_ascii_lowercase();
                let needs_depth = matches!(end_cond_lower.as_str(), "" | "blind");
                let depth_mm = if needs_depth {
                    let d = self.eval_inline_length_mm(&builder.primary_value)?;
                    if !d.is_finite() || d <= 0.0 {
                        return Err(AppError::Cli(format!(
                            "Extrude depth must be positive, got {d}"
                        )));
                    }
                    d
                } else {
                    self.eval_inline_length_mm(&builder.primary_value)
                        .unwrap_or(20.0)
                        .max(0.1)
                };
                if cut && !has_body {
                    let msg = "Cut Extrude requires an existing solid body — sketch & extrude a solid first".to_string();
                    self.toast = Some((true, msg.clone()));
                    return Err(AppError::Cli(msg));
                }

                let sketch_data = self.active_sketch.as_ref().and_then(|(sk, _)| {
                    extract_profiles(sk).ok().and_then(|profiles| {
                        profiles
                            .into_iter()
                            .enumerate()
                            .max_by(|(_, a), (_, b)| a.area.total_cmp(&b.area))
                            .map(|(region_idx, ep)| (sk.clone(), region_idx, ep.profile))
                    })
                });

                if let Some((sketch, region_idx, _profile)) = sketch_data {
                    let sk_fid = self.next_feature_id();
                    let fid = FeatureId(sk_fid.0 + 1);
                    let sk_name = self.next_numbered_feature_name("Sketch");
                    let sk_decl = build_sketch_feature_decl(sk_fid, &sk_name, &sketch)?;
                    let mut params = BTreeMap::new();
                    params.insert("sketch".to_string(), quote_cst_string(&sk_name));
                    params.insert("region".to_string(), region_idx.to_string());
                    params.insert("distance".to_string(), format!("{depth_mm:.3} mm"));
                    match end_cond_lower.as_str() {
                        "through all" | "through_all" | "through" => {
                            params.insert("end_condition".to_string(), "through_all".to_string());
                        }
                        "up to next" | "up_to_next" | "next" => {
                            params.insert("end_condition".to_string(), "up_to_next".to_string());
                        }
                        "up to face" | "up_to_face" => {
                            let face_sel = builder
                                .target_face_anchor
                                .clone()
                                .or_else(|| self.resolve_top_planar_face_anchor(target_body))
                                .ok_or_else(|| {
                                    AppError::Cli(
                                        "Up to Face requires selecting a target B-Rep face"
                                            .to_string(),
                                    )
                                })?;
                            params.insert("up_to_face".to_string(), quote_cst_string(&face_sel));
                        }
                        "up to vertex" | "up_to_vertex" => {
                            let pt = builder.target_vertex_point.ok_or_else(|| {
                                AppError::Cli(
                                    "Up to Vertex requires selecting a target vertex".to_string(),
                                )
                            })?;
                            params.insert(
                                "up_to_vertex".to_string(),
                                quote_cst_string(&format!(
                                    "near:[{:.4} mm, {:.4} mm, {:.4} mm]",
                                    pt[0], pt[1], pt[2]
                                )),
                            );
                            params.insert("face_tol".to_string(), "0.5 mm".to_string());
                        }
                        "offset from surface" | "offset_from_surface" => {
                            let face_sel = builder
                                .target_face_anchor
                                .clone()
                                .or_else(|| self.resolve_top_planar_face_anchor(target_body))
                                .ok_or_else(|| {
                                    AppError::Cli(
                                        "Offset from Surface requires selecting a target B-Rep face"
                                            .to_string(),
                                    )
                                })?;
                            let offset_mm = self
                                .eval_inline_length_mm(&builder.offset_from_surface_mm)
                                .unwrap_or(2.0);
                            params.insert("up_to_face".to_string(), quote_cst_string(&face_sel));
                            params
                                .insert("surface_offset".to_string(), format!("{offset_mm:.3} mm"));
                        }
                        _ => {}
                    }
                    if builder.direction2_enabled {
                        let d2_mm = self
                            .eval_inline_length_mm(&builder.direction2_distance)
                            .unwrap_or(10.0)
                            .max(0.1);
                        params.insert("direction2_distance".to_string(), format!("{d2_mm:.3} mm"));
                    }
                    if let Ok(draft_deg) = self.eval_inline_angle_deg(&builder.draft_angle_deg, 0.0)
                        && draft_deg.abs() > 1e-4
                    {
                        params.insert("draft_deg".to_string(), format!("{draft_deg:.2} deg"));
                    }
                    if builder.thin_feature
                        && let Ok(wall_mm) = self.eval_inline_length_mm(&builder.thin_wall_mm)
                        && wall_mm > 0.0
                    {
                        params.insert("thin_wall_mm".to_string(), format!("{wall_mm:.3} mm"));
                    }
                    if builder.symmetric {
                        params.insert("symmetric".to_string(), "true".to_string());
                    }
                    if cut {
                        params.insert("cut".to_string(), "true".to_string());
                    }

                    let label = if cut {
                        self.next_numbered_feature_name("Cut")
                    } else {
                        self.next_numbered_feature_name("Extrude")
                    };
                    let before = self.insert_before_feature();

                    let (patch_ops, bid) = if cut {
                        let mut deps: Vec<FeatureId> = self
                            .latest_feature_id_for_body(target_body)
                            .into_iter()
                            .collect();
                        deps.push(sk_fid);
                        let mut decl = FeatureDecl::new(fid, "extrude", label.clone())
                            .with_deps(deps)
                            .with_params(params);
                        decl.body = Some(target_body);
                        (
                            vec![
                                PatchOp::InsertFeature {
                                    before,
                                    feature: Box::new(sk_decl),
                                },
                                PatchOp::InsertFeature {
                                    before,
                                    feature: Box::new(decl),
                                },
                            ],
                            target_body,
                        )
                    } else if builder.merge && has_body {
                        params.insert("merge".to_string(), "true".to_string());
                        let mut deps: Vec<FeatureId> = self
                            .latest_feature_id_for_body(target_body)
                            .into_iter()
                            .collect();
                        deps.push(sk_fid);
                        let mut decl = FeatureDecl::new(fid, "extrude", label.clone())
                            .with_deps(deps)
                            .with_params(params);
                        decl.body = Some(target_body);
                        (
                            vec![
                                PatchOp::InsertFeature {
                                    before,
                                    feature: Box::new(sk_decl),
                                },
                                PatchOp::InsertFeature {
                                    before,
                                    feature: Box::new(decl),
                                },
                            ],
                            target_body,
                        )
                    } else {
                        let bid = if has_body {
                            self.next_body_id()
                        } else {
                            BodyId(1)
                        };
                        let mut decl = FeatureDecl::new(fid, "extrude", label.clone())
                            .with_deps(vec![sk_fid])
                            .with_params(params);
                        decl.body = Some(bid);
                        (
                            vec![
                                PatchOp::UpsertBody {
                                    id: bid,
                                    name: format!("Body {}", bid.0),
                                },
                                PatchOp::InsertFeature {
                                    before,
                                    feature: Box::new(sk_decl),
                                },
                                PatchOp::InsertFeature {
                                    before,
                                    feature: Box::new(decl),
                                },
                            ],
                            bid,
                        )
                    };

                    self.apply_cst_patch(CstPatch::new(patch_ops), format!("Add {label}"))?;
                    self.active_sketch = None;
                    self.sketch_draw_anchor = None;
                    self.sketch_hover_point = None;
                    self.sketch_scribble_points.clear();
                    self.workspace = WorkspaceMode::Part;
                    self.bump_sketch_revision();
                    self.restore_3d_camera();
                    self.toast = Some((
                        false,
                        format!(
                            "{} Body #{} ({depth_mm:.1} mm)",
                            if cut { "Cut" } else { "Extruded" },
                            bid.0
                        ),
                    ));
                    fid
                } else if !cut && !has_body {
                    let width_mm = self
                        .eval_inline_length_mm(&builder.secondary_value)
                        .unwrap_or(40.0)
                        .max(1.0);
                    let length_mm = self
                        .eval_inline_length_mm(&builder.tertiary_value)
                        .unwrap_or(30.0)
                        .max(1.0);
                    let fid = self.next_feature_id();
                    let bid = BodyId(1);
                    let label = self.next_numbered_feature_name("Extrude");
                    let mut params = BTreeMap::new();
                    let z0 = if builder.symmetric {
                        -0.5 * depth_mm
                    } else {
                        0.0
                    };
                    params.insert("origin".to_string(), format!("[0 mm, 0 mm, {z0:.3} mm]"));
                    params.insert("width".to_string(), format!("{width_mm:.3} mm"));
                    params.insert("depth".to_string(), format!("{length_mm:.3} mm"));
                    params.insert("height".to_string(), format!("{depth_mm:.3} mm"));
                    let mut decl = FeatureDecl::new(fid, "box", label.clone()).with_params(params);
                    decl.body = Some(bid);
                    let patch = CstPatch::new(vec![
                        PatchOp::UpsertBody {
                            id: bid,
                            name: "Body 1".to_string(),
                        },
                        PatchOp::InsertFeature {
                            before: self.insert_before_feature(),
                            feature: Box::new(decl),
                        },
                    ]);
                    self.apply_cst_patch(patch, format!("Add {label}"))?;
                    self.workspace = WorkspaceMode::Part;
                    self.restore_3d_camera();
                    self.toast = Some((
                        false,
                        format!("Created {width_mm:.1}×{length_mm:.1}×{depth_mm:.1} mm solid"),
                    ));
                    fid
                } else {
                    let fid = self.next_feature_id();
                    let (bmin, bmax) = self
                        .body_bounding_box(target_body)
                        .or_else(|| self.scene.bounding_box())
                        .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
                    let cx = 0.5 * (bmin[0] + bmax[0]);
                    let cy = 0.5 * (bmin[1] + bmax[1]);
                    let sx = ((bmax[0] - bmin[0]) * 0.35).clamp(8.0, 30.0);
                    let sy = ((bmax[1] - bmin[1]) * 0.35).clamp(8.0, 24.0);
                    let z0 = if cut {
                        bmax[2] - depth_mm + 0.5
                    } else {
                        bmax[2]
                    };
                    let label = if cut {
                        self.next_numbered_feature_name("Cut")
                    } else {
                        self.next_numbered_feature_name("Extrude")
                    };
                    let deps: Vec<FeatureId> = self
                        .latest_feature_id_for_body(target_body)
                        .into_iter()
                        .collect();
                    let mut params = BTreeMap::new();
                    params.insert(
                        "origin".to_string(),
                        format!(
                            "[{:.2} mm, {:.2} mm, {:.2} mm]",
                            cx - 0.5 * sx,
                            cy - 0.5 * sy,
                            z0
                        ),
                    );
                    params.insert("width".to_string(), format!("{sx:.2} mm"));
                    params.insert("depth".to_string(), format!("{sy:.2} mm"));
                    params.insert("height".to_string(), format!("{depth_mm:.2} mm"));
                    if cut {
                        params.insert("cut".to_string(), "true".to_string());
                    }
                    let mut decl = FeatureDecl::new(fid, "box", label.clone())
                        .with_deps(deps)
                        .with_params(params);
                    decl.body = Some(target_body);
                    let patch = CstPatch::single(PatchOp::InsertFeature {
                        before: self.insert_before_feature(),
                        feature: Box::new(decl),
                    });
                    self.apply_cst_patch(patch, format!("Add {label}"))?;
                    self.workspace = WorkspaceMode::Part;
                    if from_sketch {
                        self.restore_3d_camera();
                    }
                    self.toast = Some((false, format!("Added {label} ({depth_mm:.1} mm)")));
                    fid
                }
            }
            FeatureBuilderKind::Revolve => {
                let angle_deg = self.eval_inline_angle_deg(&builder.primary_value, 360.0)?;
                let sketch_data = self.active_sketch.as_ref().and_then(|(sk, _)| {
                    extract_profiles(sk).ok().and_then(|profiles| {
                        profiles
                            .into_iter()
                            .enumerate()
                            .max_by(|(_, a), (_, b)| a.area.total_cmp(&b.area))
                            .map(|(region_idx, ep)| (sk.clone(), region_idx, ep.profile))
                    })
                });

                if let Some((sketch, region_idx, profile)) = sketch_data {
                    let sk_fid = self.next_feature_id();
                    let fid = FeatureId(sk_fid.0 + 1);
                    let sk_name = self.next_numbered_feature_name("Sketch");
                    let sk_decl = build_sketch_feature_decl(sk_fid, &sk_name, &sketch)?;
                    let bid = if has_body {
                        self.next_body_id()
                    } else {
                        BodyId(1)
                    };
                    let label = self.next_numbered_feature_name("Revolve");
                    let mut params = BTreeMap::new();
                    params.insert("sketch".to_string(), quote_cst_string(&sk_name));
                    params.insert("region".to_string(), region_idx.to_string());
                    let (axis_origin, axis_dir) = if let Some((orig, dir, _)) = &builder.axis_ref {
                        (*orig, *dir)
                    } else {
                        let min_u = profile_min_u(&profile);
                        let axis_u = if min_u > 0.5 { 0.0 } else { min_u - 1.0 };
                        (
                            [
                                profile.plane_origin[0] + profile.u_axis[0] * axis_u,
                                profile.plane_origin[1] + profile.u_axis[1] * axis_u,
                                profile.plane_origin[2] + profile.u_axis[2] * axis_u,
                            ],
                            profile.v_axis,
                        )
                    };
                    params.insert("angle".to_string(), format!("{angle_deg:.2} deg"));
                    params.insert(
                        "axis_origin".to_string(),
                        format!(
                            "[{:.3} mm, {:.3} mm, {:.3} mm]",
                            axis_origin[0], axis_origin[1], axis_origin[2]
                        ),
                    );
                    params.insert(
                        "axis_dir".to_string(),
                        format!(
                            "[{:.6}, {:.6}, {:.6}]",
                            axis_dir[0], axis_dir[1], axis_dir[2]
                        ),
                    );
                    if builder.symmetric {
                        params.insert("symmetric".to_string(), "true".to_string());
                    }
                    if builder.thin_feature
                        && let Ok(wall_mm) = self.eval_inline_length_mm(&builder.thin_wall_mm)
                        && wall_mm > 0.0
                    {
                        params.insert("thin_wall_mm".to_string(), format!("{wall_mm:.3} mm"));
                    }
                    let mut decl = FeatureDecl::new(fid, "revolve", label.clone())
                        .with_deps(vec![sk_fid])
                        .with_params(params);
                    decl.body = Some(bid);
                    let before = self.insert_before_feature();
                    self.apply_cst_patch(
                        CstPatch::new(vec![
                            PatchOp::UpsertBody {
                                id: bid,
                                name: label.clone(),
                            },
                            PatchOp::InsertFeature {
                                before,
                                feature: Box::new(sk_decl),
                            },
                            PatchOp::InsertFeature {
                                before,
                                feature: Box::new(decl),
                            },
                        ]),
                        format!("Add {label}"),
                    )?;
                    self.active_sketch = None;
                    self.sketch_draw_anchor = None;
                    self.sketch_hover_point = None;
                    self.sketch_scribble_points.clear();
                    self.workspace = WorkspaceMode::Part;
                    self.bump_sketch_revision();
                    self.restore_3d_camera();
                    self.toast = Some((false, format!("Revolved sketch ({angle_deg:.1}°)")));
                    fid
                } else {
                    let radius_mm = self
                        .eval_inline_length_mm(&builder.secondary_value)
                        .unwrap_or(12.0)
                        .max(1.0);
                    let height_mm = self
                        .eval_inline_length_mm(&builder.tertiary_value)
                        .unwrap_or(24.0)
                        .max(1.0);
                    let fid = self.next_feature_id();
                    let bid = if has_body {
                        self.next_body_id()
                    } else {
                        BodyId(1)
                    };
                    let label = self.next_numbered_feature_name("Revolve");
                    let origin = if has_body {
                        let (bmin, bmax) = self
                            .scene
                            .bounding_box()
                            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
                        [
                            bmax[0] + radius_mm + 4.0,
                            0.5 * (bmin[1] + bmax[1]),
                            bmin[2],
                        ]
                    } else {
                        [0.0, 0.0, 0.0]
                    };
                    let mut params = BTreeMap::new();
                    params.insert(
                        "plane_origin".to_string(),
                        format!(
                            "[{:.2} mm, {:.2} mm, {:.2} mm]",
                            origin[0], origin[1], origin[2]
                        ),
                    );
                    params.insert("center".to_string(), "[0 mm, 0 mm]".to_string());
                    params.insert("radius".to_string(), format!("{radius_mm:.2} mm"));
                    params.insert("height".to_string(), format!("{height_mm:.2} mm"));
                    let mut decl =
                        FeatureDecl::new(fid, "cylinder", label.clone()).with_params(params);
                    decl.body = Some(bid);
                    let before = self.insert_before_feature();
                    self.apply_cst_patch(
                        CstPatch::new(vec![
                            PatchOp::UpsertBody {
                                id: bid,
                                name: label.clone(),
                            },
                            PatchOp::InsertFeature {
                                before,
                                feature: Box::new(decl),
                            },
                        ]),
                        format!("Add {label}"),
                    )?;
                    self.workspace = WorkspaceMode::Part;
                    if from_sketch || !has_body {
                        self.restore_3d_camera();
                    }
                    self.toast = Some((
                        false,
                        format!("Added {label} (R{radius_mm:.1} × {height_mm:.1} mm)"),
                    ));
                    fid
                }
            }
            FeatureBuilderKind::Hole => {
                if !has_body {
                    let msg =
                        "Hole requires an existing solid body — create or extrude a solid first"
                            .to_string();
                    self.toast = Some((true, msg.clone()));
                    return Err(AppError::Cli(msg));
                }
                let diameter_mm = self
                    .eval_inline_length_mm(&builder.primary_value)
                    .unwrap_or(8.0);
                if builder.hole_standard.eq_ignore_ascii_case("Custom")
                    && (!diameter_mm.is_finite() || diameter_mm <= 0.0)
                {
                    return Err(AppError::Cli(format!(
                        "Hole diameter must be positive, got {diameter_mm}"
                    )));
                }
                let depth_opt = if builder.symmetric
                    || builder.secondary_value.trim().is_empty()
                    || builder
                        .secondary_value
                        .trim()
                        .eq_ignore_ascii_case("through")
                {
                    None
                } else {
                    Some(self.eval_inline_length_mm(&builder.secondary_value)?)
                };
                self.append_standard_hole_feature(
                    Some(target_body),
                    builder.target_face_anchor.as_deref(),
                    builder.target_vertex_point,
                    &builder.hole_standard,
                    &builder.hole_kind,
                    &builder.hole_size,
                    &builder.hole_fit,
                    diameter_mm,
                    depth_opt,
                )?
            }
            FeatureBuilderKind::Fillet => {
                if !has_body {
                    let msg =
                        "Fillet requires an existing solid body — create or extrude a solid first"
                            .to_string();
                    self.toast = Some((true, msg.clone()));
                    return Err(AppError::Cli(msg));
                }
                let radius_mm = self.eval_inline_length_mm(&builder.primary_value)?;
                if !radius_mm.is_finite() || radius_mm <= 0.0 {
                    return Err(AppError::Cli(format!(
                        "Fillet radius must be positive, got {radius_mm}"
                    )));
                }
                let edges_param = self.resolve_builder_edges_param(
                    target_body,
                    &builder.edge_mode,
                    &builder.target_edges,
                );
                let fid = self.next_feature_id();
                let label = format!("Fillet R{radius_mm:.1} #{}", fid.0);
                let deps: Vec<FeatureId> = self
                    .latest_feature_id_for_body(target_body)
                    .into_iter()
                    .collect();
                let mut params = BTreeMap::new();
                if builder.variable_radius_enabled
                    && let Some(first_edge) = builder
                        .target_edges
                        .first()
                        .map(|(a, _)| a.clone())
                        .or_else(|| {
                            self.selected_edge_anchors_for_body(target_body)
                                .into_iter()
                                .next()
                        })
                {
                    let end_r = self
                        .eval_inline_length_mm(&builder.variable_radius_end)
                        .unwrap_or(radius_mm)
                        .max(0.1);
                    params.insert(
                        "variable_radii".to_string(),
                        quote_cst_string(&format!(
                            "{first_edge} = linear({radius_mm:.3} mm, {end_r:.3} mm)"
                        )),
                    );
                } else {
                    params.insert("radius".to_string(), format!("{radius_mm:.3} mm"));
                    params.insert("edges".to_string(), edges_param);
                }
                if builder.tangent_chain {
                    params.insert("tangent_chain".to_string(), "true".to_string());
                }
                let mut decl = FeatureDecl::new(fid, "fillet", label.clone())
                    .with_deps(deps)
                    .with_params(params);
                decl.body = Some(target_body);
                let patch = CstPatch::single(PatchOp::InsertFeature {
                    before: self.insert_before_feature(),
                    feature: Box::new(decl),
                });
                self.apply_cst_patch(patch, format!("Add {label}"))?;
                self.toast = Some((false, format!("Added {label}")));
                fid
            }
            FeatureBuilderKind::Chamfer => {
                if !has_body {
                    let msg =
                        "Chamfer requires an existing solid body — create or extrude a solid first"
                            .to_string();
                    self.toast = Some((true, msg.clone()));
                    return Err(AppError::Cli(msg));
                }
                let d1_mm = self.eval_inline_length_mm(&builder.primary_value)?;
                if !d1_mm.is_finite() || d1_mm <= 0.0 {
                    return Err(AppError::Cli(format!(
                        "Chamfer distance must be positive, got {d1_mm}"
                    )));
                }
                let edges_param = self.resolve_builder_edges_param(
                    target_body,
                    &builder.edge_mode,
                    &builder.target_edges,
                );
                let fid = self.next_feature_id();
                let label = format!("Chamfer C{d1_mm:.1} #{}", fid.0);
                let deps: Vec<FeatureId> = self
                    .latest_feature_id_for_body(target_body)
                    .into_iter()
                    .collect();
                let mut params = BTreeMap::new();
                if builder
                    .chamfer_mode
                    .eq_ignore_ascii_case("Distance & Angle")
                {
                    let angle_deg = self
                        .eval_inline_angle_deg(&builder.chamfer_angle_deg, 45.0)?
                        .clamp(1.0, 89.0);
                    params.insert("distance".to_string(), format!("{d1_mm:.3} mm"));
                    params.insert("angle".to_string(), format!("{angle_deg:.2} deg"));
                } else if !builder.secondary_value.trim().is_empty() {
                    let d2_mm = self.eval_inline_length_mm(&builder.secondary_value)?;
                    params.insert("d1".to_string(), format!("{d1_mm:.3} mm"));
                    params.insert("d2".to_string(), format!("{d2_mm:.3} mm"));
                } else {
                    params.insert("distance".to_string(), format!("{d1_mm:.3} mm"));
                }
                if builder.tangent_chain {
                    params.insert("tangent_chain".to_string(), "true".to_string());
                }
                params.insert("edges".to_string(), edges_param);
                let mut decl = FeatureDecl::new(fid, "chamfer", label.clone())
                    .with_deps(deps)
                    .with_params(params);
                decl.body = Some(target_body);
                let patch = CstPatch::single(PatchOp::InsertFeature {
                    before: self.insert_before_feature(),
                    feature: Box::new(decl),
                });
                self.apply_cst_patch(patch, format!("Add {label}"))?;
                self.toast = Some((false, format!("Added {label}")));
                fid
            }
            FeatureBuilderKind::Shell => {
                if !has_body {
                    let msg =
                        "Shell requires an existing solid body — create or extrude a solid first"
                            .to_string();
                    self.toast = Some((true, msg.clone()));
                    return Err(AppError::Cli(msg));
                }
                let thickness_mm = self.eval_inline_length_mm(&builder.primary_value)?;
                let mut face_anchors: Vec<String> = builder
                    .target_faces
                    .iter()
                    .map(|(anchor, _)| anchor.clone())
                    .collect();
                if face_anchors.is_empty()
                    && let Some(single) = &builder.target_face_anchor
                {
                    face_anchors.push(single.clone());
                }
                self.append_shell_feature_on(Some(target_body), thickness_mm, &face_anchors)?
            }
            FeatureBuilderKind::Draft => {
                if !has_body {
                    let msg =
                        "Draft requires an existing solid body — create or extrude a solid first"
                            .to_string();
                    self.toast = Some((true, msg.clone()));
                    return Err(AppError::Cli(msg));
                }
                let angle_deg = self.eval_inline_angle_deg(&builder.primary_value, 2.0)?;
                let pull_dir = builder
                    .axis_ref
                    .as_ref()
                    .map_or([0.0, 0.0, 1.0], |(_, d, _)| *d);
                self.append_draft_feature_on(
                    Some(target_body),
                    angle_deg,
                    pull_dir,
                    builder.target_face_anchor.as_deref(),
                )?
            }
        };

        self.close_feature_builder();
        Ok(fid)
    }

    /// Returns the next unique `"{prefix} N"` feature name in `1..` order.
    pub(crate) fn next_numbered_feature_name(&self, prefix: &str) -> String {
        let existing: std::collections::BTreeSet<String> = self
            .history
            .doc
            .features()
            .into_iter()
            .map(|f| f.name.clone())
            .collect();
        let mut n = 1_usize;
        loop {
            let cand = format!("{prefix} {n}");
            if !existing.contains(&cand) {
                return cand;
            }
            n += 1;
        }
    }

    fn safe_default_edge_blend_mm(&self, target_body: BodyId, nominal_mm: f64) -> f64 {
        let Some(eval) = self.last_eval.as_ref() else {
            return nominal_mm;
        };
        let Some(body_state) = eval.bodies.get(&target_body) else {
            return nominal_mm;
        };
        let mut min_cyl_r = f64::INFINITY;
        for fid in body_state.solid.face_ids() {
            if let Some(face) = body_state.solid.model.faces.get(fid)
                && let Surface::Cylinder { radius, .. } = face.surface
                && radius.is_finite()
                && radius > 0.0
            {
                min_cyl_r = min_cyl_r.min(radius);
            }
        }
        if min_cyl_r.is_finite() && min_cyl_r * 0.25 < nominal_mm {
            let safe = (min_cyl_r * 0.25).clamp(0.4, nominal_mm);
            (safe * 10.0).floor() / 10.0
        } else {
            nominal_mm
        }
    }

    fn resolve_builder_edges_param(
        &self,
        target_body: BodyId,
        edge_mode: &str,
        picked_edges: &[(String, String)],
    ) -> String {
        if !picked_edges.is_empty() {
            let list: Vec<&str> = picked_edges.iter().map(|(a, _)| a.as_str()).collect();
            return format!("[{}]", list.join(", "));
        }
        let mode = edge_mode.trim().to_ascii_lowercase();
        if mode == "selected" {
            let anchors = self.selected_edge_anchors_for_body(target_body);
            if !anchors.is_empty() {
                return format!("[{}]", anchors.join(", "));
            }
            return "sharp".to_string();
        }
        if mode == "all" {
            return "all".to_string();
        }
        "sharp".to_string()
    }

    fn selected_edge_collector_entries(&self, target_body: BodyId) -> Vec<(String, String)> {
        let Some(eval) = self.last_eval.as_ref() else {
            return Vec::new();
        };
        let Some(body_state) = eval.bodies.get(&target_body) else {
            return Vec::new();
        };
        let mut entries = Vec::new();
        for &(bid, eid) in &self.scene.selection.selected_edges {
            if bid != target_body {
                continue;
            }
            if let Some(pref) = body_state
                .history
                .iter()
                .rev()
                .find_map(|h| h.edge_result_ref(eid))
            {
                let anchor = format_persistent_ref_anchor(&pref);
                let label = format!("Body {} Edge #{}", bid.0, eid.index());
                entries.push((anchor, label));
            }
        }
        entries
    }

    fn selected_face_collector_entries(&self, target_body: BodyId) -> Vec<(String, String)> {
        let Some(eval) = self.last_eval.as_ref() else {
            return Vec::new();
        };
        let Some(body_state) = eval.bodies.get(&target_body) else {
            return Vec::new();
        };
        let mut entries = Vec::new();
        for &(bid, fid) in &self.scene.selection.selected_faces {
            if bid != target_body {
                continue;
            }
            if let Some(pref) = body_state
                .history
                .iter()
                .rev()
                .find_map(|h| h.face_result_ref(fid))
            {
                let anchor = format_persistent_ref_anchor(&pref);
                let label = format!("Body {} Face #{}", bid.0, fid.index());
                entries.push((anchor, label));
            }
        }
        entries
    }

    fn selected_edge_anchors_for_body(&self, target_body: BodyId) -> Vec<String> {
        let Some(eval) = self.last_eval.as_ref() else {
            return Vec::new();
        };
        let Some(body_state) = eval.bodies.get(&target_body) else {
            return Vec::new();
        };
        let mut anchors = Vec::new();
        for &(bid, eid) in &self.scene.selection.selected_edges {
            if bid != target_body {
                continue;
            }
            if let Some(pref) = body_state
                .history
                .iter()
                .rev()
                .find_map(|h| h.edge_result_ref(eid))
            {
                anchors.push(format_persistent_ref_anchor(&pref));
            }
        }
        anchors
    }

    /// Opens the floating viewport numeric/expression HUD from active inspector or parameter rows.
    pub fn open_dim_hud(&mut self) {
        let (title, fields) = match &self.inspector {
            InspectorPanel::FeatureEdit { title, fields, .. } if !fields.is_empty() => {
                (title.clone(), fields.clone())
            }
            _ => {
                self.ensure_history_seeded();
                let rows = if !self.params.is_empty() {
                    self.params
                        .iter()
                        .take(4)
                        .map(|p| (p.name.clone(), p.expr.clone()))
                        .collect()
                } else {
                    self.history
                        .extract_param_rows()
                        .into_iter()
                        .take(4)
                        .map(|p| (p.name, p.expr))
                        .collect()
                };
                ("Quick Dimensions".to_string(), rows)
            }
        };
        if !fields.is_empty() {
            self.dim_hud = Some(DimHudState {
                title,
                fields,
                active_idx: 0,
            });
        }
    }

    /// Commits all fields in `self.dim_hud` through [`CommandHistory`](crate::document::CommandHistory) and closes the HUD.
    pub fn commit_dim_hud(&mut self) {
        let Some(hud) = self.dim_hud.take() else {
            return;
        };
        if self.inspector == InspectorPanel::ExplodedView {
            for (name, expr) in hud.fields {
                if name.eq_ignore_ascii_case("distance") {
                    let trimmed = expr.trim();
                    let mut expr_slice = trimmed.to_string();
                    let mut axis_found: Option<&'static str> = None;
                    for lbl in ["+X", "-X", "+Y", "-Y", "+Z", "-Z"] {
                        let paren = format!("({lbl})");
                        if trimmed.contains(&paren) {
                            axis_found = Some(lbl);
                            expr_slice = trimmed.replace(&paren, "");
                            break;
                        }
                        if let Some(stripped) = trimmed.strip_suffix(lbl)
                            && stripped.chars().last().is_some_and(char::is_whitespace)
                        {
                            axis_found = Some(lbl);
                            expr_slice = stripped.to_string();
                            break;
                        }
                    }
                    if let Ok(dist) = self.eval_inline_length_mm(&expr_slice)
                        && dist.is_finite()
                        && dist >= 0.0
                    {
                        let axis_str = axis_found.unwrap_or(self.explode_draft_axis.as_str());
                        let axis = explode_axis_from_label(axis_str);
                        let bid = self
                            .explode_draft_body_id
                            .unwrap_or_else(|| self.active_body_id().0);
                        self.add_or_update_explode_step(bid, axis, dist);
                        self.toast = Some((
                            false,
                            format!("Explode step updated: Body {bid} ({dist:.1} mm)"),
                        ));
                    }
                }
            }
            return;
        }
        let env = self.active_param_env();
        let mut applied = 0_usize;
        let mut last_err: Option<AppError> = None;
        for (name, expr) in hud.fields {
            let trimmed_name = name.trim();
            let resolved_expr = self.resolve_dim_hud_param_expr(trimmed_name, &expr, &env);
            match self.apply_param_edit(trimmed_name, &resolved_expr) {
                Ok(()) => applied += 1,
                Err(err) => last_err = Some(err),
            }
        }
        if applied > 0 {
            self.toast = Some((false, format!("Applied {applied} dimension edits")));
        } else if let Some(err) = last_err {
            self.toast = Some((true, format!("{err}")));
        }
    }

    fn active_param_env(&self) -> BTreeMap<String, Quantity> {
        let mut raw_map = BTreeMap::new();
        for item in self.history.doc.items() {
            if let CstItem::Param(p) = item {
                raw_map.insert(p.name.clone(), p.expr.clone());
            }
        }
        for row in &self.params {
            if !row.name.is_empty() && !row.expr.is_empty() {
                raw_map.insert(row.name.clone(), row.expr.clone());
            }
        }
        if let Ok(table) = ParameterTable::from_exprs(&raw_map) {
            return table.values().clone();
        }
        let mut fallback = BTreeMap::new();
        for (name, expr_text) in raw_map {
            if let Ok(parsed) = Expr::parse(&expr_text)
                && let Ok(qty) = parsed.eval(&fallback)
            {
                fallback.insert(name, qty);
            }
        }
        fallback
    }

    /// Evaluates an inline math and unit expression (for example `"1000 N"`, `"70 GPa"`,
    /// or `"width * 0.5"`) against the active [`ParameterTable`] environment and converts the
    /// result into `target_unit`.
    ///
    /// Dimensionless scalars (such as `"20.0"` or `"70000"`) are interpreted in `target_unit`,
    /// while dimensioned expressions are checked against `expected_dim` (or
    /// `target_unit.dimension()` when `expected_dim` is `None`).
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `raw` is empty, fails parsing, has an incompatible physical
    /// dimension, or evaluates to a non-finite value.
    pub fn eval_inline_expr(
        &self,
        raw: &str,
        expected_dim: Option<Dimension>,
        target_unit: Unit,
    ) -> Result<f64, AppError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(AppError::Cli("empty numeric expression".to_string()));
        }
        let env = self.active_param_env();
        let req_dim = expected_dim.unwrap_or_else(|| target_unit.dimension());
        match Expr::parse(trimmed).and_then(|expr| expr.eval(&env)) {
            Ok(qty) => {
                let val = if qty.dim == req_dim {
                    if req_dim == Dimension::DIMENSIONLESS && target_unit == Unit::Dimensionless {
                        qty.value
                    } else {
                        to_unit(qty, target_unit)?
                    }
                } else if qty.dim == Dimension::DIMENSIONLESS {
                    qty.value
                } else {
                    return Err(AppError::Model(ModelError::DimensionMismatch {
                        expected: req_dim.to_string(),
                        actual: qty.dim.to_string(),
                    }));
                };
                if val.is_finite() {
                    Ok(val)
                } else {
                    Err(AppError::Model(ModelError::NonFiniteValue))
                }
            }
            Err(expr_err) => {
                if let Ok(plain) = trimmed.parse::<f64>()
                    && plain.is_finite()
                {
                    return Ok(plain);
                }
                Err(expr_err.into())
            }
        }
    }

    /// Evaluates an inline math and unit expression (for example `"1in + 4.6mm"` or `"width * 0.5"`)
    /// against the active [`ParameterTable`] environment in millimeters, falling back to plain `f64`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `raw` is empty, has incompatible dimensions, or fails parsing.
    pub fn eval_inline_length_mm(&self, raw: &str) -> Result<f64, AppError> {
        self.eval_inline_expr(raw, Some(Dimension::LENGTH), Unit::Mm)
    }

    pub(crate) fn eval_fastener_length_mm(
        &self,
        is_asme: bool,
        raw: &str,
    ) -> Result<f64, AppError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(if is_asme { 0.75 * 25.4 } else { 20.0 });
        }
        if is_asme {
            Ok(self.eval_inline_expr(trimmed, Some(Dimension::LENGTH), Unit::In)? * 25.4)
        } else {
            self.eval_inline_length_mm(trimmed)
        }
    }

    fn eval_inline_angle_deg(&self, raw: &str, default_deg: f64) -> Result<f64, AppError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(default_deg);
        }
        let normalized = trimmed.replace('°', " deg");
        let val = self.eval_inline_expr(&normalized, Some(Dimension::ANGLE), Unit::Deg)?;
        if !val.is_finite() || val <= 0.0 {
            return Err(AppError::Cli(format!(
                "angle must be finite and positive, got {val}"
            )));
        }
        Ok(val)
    }

    fn resolve_dim_hud_param_expr(
        &self,
        name: &str,
        raw: &str,
        env: &BTreeMap<String, Quantity>,
    ) -> String {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return raw.to_string();
        }
        let target_dim = env.get(name).map(|q| q.dim);
        if let Ok(parsed) = Expr::parse(trimmed) {
            let refs = parsed.referenced_params();
            let self_ref = refs.contains(name);
            if let Ok(qty) = parsed.eval(env) {
                if qty.dim == Dimension::LENGTH {
                    if !self_ref {
                        return trimmed.to_string();
                    }
                    if let Ok(mm) = to_unit(qty, Unit::Mm) {
                        return format_unit_scalar(mm, "mm");
                    }
                } else if qty.dim == Dimension::ANGLE {
                    if !self_ref {
                        return trimmed.to_string();
                    }
                    if let Ok(deg) = to_unit(qty, Unit::Deg) {
                        return format_unit_scalar(deg, "deg");
                    }
                } else if qty.dim == Dimension::DIMENSIONLESS {
                    if target_dim == Some(Dimension::LENGTH) {
                        return format_unit_scalar(qty.value, "mm");
                    }
                    if target_dim == Some(Dimension::ANGLE) {
                        return format_unit_scalar(qty.value, "deg");
                    }
                    if !self_ref {
                        return trimmed.to_string();
                    }
                    return format_plain_scalar(qty.value);
                } else if !self_ref {
                    return trimmed.to_string();
                }
            }
        } else if let Ok(plain) = trimmed.parse::<f64>()
            && plain.is_finite()
        {
            if target_dim == Some(Dimension::LENGTH) {
                return format_unit_scalar(plain, "mm");
            }
            if target_dim == Some(Dimension::ANGLE) {
                return format_unit_scalar(plain, "deg");
            }
            return format_plain_scalar(plain);
        }
        trimmed.to_string()
    }

    /// Toggles isolating `body_id` (hiding all other bodies) or restores pre-isolation visibility
    /// for all bodies without clobbering previously hidden bodies.
    pub fn toggle_isolate_body(&mut self, body_id: BodyId) {
        if self.isolated_body == Some(body_id) {
            self.isolated_body = None;
            self.isolated_instance = None;
            for (&bid, b) in &mut self.scene.bodies {
                b.visible = self
                    .pre_isolation_visibility
                    .get(&bid)
                    .copied()
                    .unwrap_or(true);
            }
            for row in &mut self.bodies {
                let bid = BodyId(row.id);
                row.visible = self
                    .pre_isolation_visibility
                    .get(&bid)
                    .copied()
                    .unwrap_or(true);
            }
            self.pre_isolation_visibility.clear();
            self.toast = Some((false, "Exited isolate mode".to_string()));
            self.bump_geometry_revision();
        } else {
            self.set_isolated_body_internal(body_id, None, format!("Isolated Body {}", body_id.0));
        }
    }

    /// Isolates assembly `instance_id` (`BodyId(instance_id.0)`), preserving prior per-body
    /// visibility flags for restoration when exiting isolate mode.
    pub fn isolate_assembly_instance(&mut self, instance_id: InstanceId) {
        let body_id = BodyId(instance_id.0);
        if !self.scene.bodies.contains_key(&body_id)
            && !self.bodies.iter().any(|row| BodyId(row.id) == body_id)
        {
            self.toast = Some((
                true,
                format!("Assembly instance {} not found in scene", instance_id.0),
            ));
            return;
        }
        self.set_isolated_body_internal(
            body_id,
            Some(instance_id),
            format!("Isolated Instance {}", instance_id.0),
        );
    }

    fn set_isolated_body_internal(
        &mut self,
        body_id: BodyId,
        instance_id: Option<InstanceId>,
        toast_msg: String,
    ) {
        if self.isolated_body.is_none() {
            self.pre_isolation_visibility.clear();
            for (&bid, body) in &self.scene.bodies {
                self.pre_isolation_visibility.insert(bid, body.visible);
            }
            for row in &self.bodies {
                self.pre_isolation_visibility
                    .entry(BodyId(row.id))
                    .or_insert(row.visible);
            }
        }
        self.isolated_body = Some(body_id);
        self.isolated_instance = instance_id;
        for (&bid, b) in &mut self.scene.bodies {
            b.visible = bid == body_id;
        }
        for row in &mut self.bodies {
            row.visible = BodyId(row.id) == body_id;
        }
        self.toast = Some((false, toast_msg));
        self.bump_geometry_revision();
    }
}

fn format_plain_scalar(value: f64) -> String {
    if !value.is_finite() || value == 0.0 {
        return "0".to_string();
    }
    if value.abs() < 1e-7 || value.abs() >= 1e12 {
        return format!("{value}");
    }
    let mut out = format!("{value:.9}");
    if out.contains('.') {
        while out.ends_with('0') {
            out.pop();
        }
        if out.ends_with('.') {
            out.pop();
        }
    }
    if out == "-0" { "0".to_string() } else { out }
}

fn format_unit_scalar(value: f64, unit: &str) -> String {
    format!("{} {unit}", format_plain_scalar(value))
}

pub(super) fn format_persistent_ref_anchor(pref: &cadr::brep::PersistentRef) -> String {
    let kind_str = match pref.kind {
        cadr::brep::EntityKind::Face => "face",
        cadr::brep::EntityKind::Edge => "edge",
        cadr::brep::EntityKind::Vertex => "vertex",
    };
    let role_str = match pref.role {
        LocalRole::CapStart { index } => format!("cap_start:{index}"),
        LocalRole::CapEnd { index } => format!("cap_end:{index}"),
        LocalRole::Side { index } => format!("side:{index}"),
        LocalRole::Body { index } => format!("body:{index}"),
        LocalRole::Seam { index } => format!("seam:{index}"),
        LocalRole::Apex { index } => format!("apex:{index}"),
        LocalRole::Blend { index } => format!("blend:{index}"),
        LocalRole::Corner { index } => format!("corner:{index}"),
        LocalRole::Intersection {
            a_slot,
            b_slot,
            branch,
        } => format!("intersection:{a_slot}:{b_slot}:{branch}"),
        LocalRole::Semantic { namespace, code } => format!("semantic:{namespace}:{code}"),
    };
    format!(
        "{kind_str}:{}:{}:{role_str}",
        pref.origin.feature_id, pref.origin.step
    )
}

fn build_sketch_feature_decl(
    sk_fid: FeatureId,
    sk_name: &str,
    sketch: &Sketch2d,
) -> Result<FeatureDecl, AppError> {
    let json = serde_json::to_string(sketch)
        .map_err(|err| AppError::Cli(format!("serialize sketch CST: {err}")))?;
    let mut sk_params = BTreeMap::new();
    sk_params.insert("sketch_json".to_string(), quote_cst_string(&json));
    Ok(FeatureDecl::new(sk_fid, "sketch", sk_name.to_owned()).with_params(sk_params))
}

fn profile_min_u(profile: &Profile2d) -> f64 {
    let mut min_u = f64::INFINITY;
    for seg in &profile.outer.segments {
        match seg {
            ProfileSegment2d::Line { start, end } => {
                min_u = min_u.min(start[0]).min(end[0]);
            }
            ProfileSegment2d::Circle { center, radius, .. }
            | ProfileSegment2d::Arc { center, radius, .. } => {
                min_u = min_u.min(center[0] - radius);
            }
            ProfileSegment2d::Nurbs(nc) => {
                let (t0, t1) = nc.domain();
                for i in 0..=8 {
                    let t = t0 + (t1 - t0) * (i as f64) / 8.0;
                    if let Ok(p) = seg.eval(t) {
                        min_u = min_u.min(p[0]);
                    }
                }
            }
        }
    }
    if min_u.is_finite() { min_u } else { 0.0 }
}
