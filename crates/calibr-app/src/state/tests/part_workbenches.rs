//! Feature-tree, assembly, drawing, surface, sheet-metal, CAM, and Motion workbench state tests.

use calibr::model::{BodyId, FeatureId};
use calibr::sketch::{IconCullConfig, Sketch2d, SketchSegmentKind};
use calibr::view::{ProjectionMode, StandardView};
use calibr_axp::StudioAction;

use crate::components::icons::CadIcon;
use crate::components::tool_strip::execute_toolbar_action;
use crate::error::AppError;
use crate::state::{
    FeatureBuilderKind, InspectorPanel, PartCollectorTarget, StudioState, ToolSetupKind,
    WorkspaceMode,
};
use crate::viewport_bridge::{
    ViewportSnapshot, build_overlay_3d_lines, build_sketch_preview_3d_lines,
};

use super::support::sample_box_state;

type EdgePick = (cadr::brep::EdgeId, [f64; 3]);

fn pick_parallel_loft_edges(state: &StudioState) -> Result<(BodyId, Vec<EdgePick>), AppError> {
    let eval = state
        .last_eval
        .as_ref()
        .ok_or_else(|| AppError::Render("missing eval".to_string()))?;
    let (&bid, b) = eval
        .bodies
        .iter()
        .next()
        .ok_or_else(|| AppError::Render("missing default body".to_string()))?;
    let mut candidates = Vec::new();
    for eid in b.solid.edge_ids() {
        let e = b
            .solid
            .model
            .edges
            .get(eid)
            .ok_or_else(|| AppError::Render("missing edge".to_string()))?;
        let p0 = e
            .curve
            .try_eval(e.t_range.0)
            .map_err(|err| AppError::Render(err.to_string()))?;
        let p1 = e
            .curve
            .try_eval(e.t_range.1)
            .map_err(|err| AppError::Render(err.to_string()))?;
        let pm = e
            .curve
            .try_eval(0.5 * (e.t_range.0 + e.t_range.1))
            .map_err(|err| AppError::Render(err.to_string()))?;
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let dz = p1[2] - p0[2];
        let len = (dx * dx + dy * dy + dz * dz).sqrt();
        if len > 1e-6 {
            candidates.push((eid, pm, [dx / len, dy / len, dz / len]));
        }
    }
    let mut pts = Vec::new();
    'pair: for (i, &(eid_a, pm_a, dir_a)) in candidates.iter().enumerate() {
        for &(eid_b, pm_b, dir_b) in candidates.iter().skip(i + 1) {
            let dot = dir_a[0] * dir_b[0] + dir_a[1] * dir_b[1] + dir_a[2] * dir_b[2];
            let dpx = pm_b[0] - pm_a[0];
            let dpy = pm_b[1] - pm_a[1];
            let dpz = pm_b[2] - pm_a[2];
            let sep = (dpx * dpx + dpy * dpy + dpz * dpz).sqrt();
            if dot > 0.99 && sep > 1.0 {
                pts.push((eid_a, pm_a));
                pts.push((eid_b, pm_b));
                break 'pair;
            }
        }
    }
    Ok((bid, pts))
}

#[test]
fn g0d5_revolve_feature_uses_plane_origin_and_center() -> Result<(), AppError> {
    let mut state = StudioState::blank();
    let fid = state.append_revolve_feature()?;
    let feats = state.history.doc.features();
    let rev = feats
        .iter()
        .find(|f| f.id == fid)
        .ok_or_else(|| AppError::Render("missing revolve feature".to_owned()))?;
    assert_eq!(rev.kind, "cylinder");
    assert!(rev.params.contains_key("plane_origin"));
    assert!(rev.params.contains_key("center"));
    assert!(!rev.params.contains_key("origin"));
    Ok(())
}

#[test]
fn g0d5_feature_edit_checkboxes_patch_cst_flags() -> Result<(), AppError> {
    let mut state = sample_box_state()?;
    let _ = state.evaluate_and_sync_scene()?;
    let first_fid = state
        .features
        .first()
        .map(|f| f.id)
        .ok_or_else(|| AppError::Render("missing feature row".to_owned()))?;
    for row in &mut state.features {
        row.is_selected = row.id == first_fid;
    }
    state.open_feature_inspector();

    let sym = state.toggle_feature_edit_flag("Symmetric")?;
    assert!(sym);
    let merge = state.toggle_feature_edit_flag("Merge")?;
    assert!(!merge);
    let feats = state.history.doc.features();
    let f = feats
        .iter()
        .find(|d| d.id.0 == first_fid)
        .ok_or_else(|| AppError::Render("missing decl".to_owned()))?;
    assert_eq!(f.params.get("symmetric").map(String::as_str), Some("true"));
    assert_eq!(f.params.get("merge").map(String::as_str), Some("false"));

    assert!(state.undo()?);
    let feats_after = state.history.doc.features();
    let f_after = feats_after
        .iter()
        .find(|d| d.id.0 == first_fid)
        .ok_or_else(|| AppError::Render("missing decl after undo".to_owned()))?;
    assert_eq!(f_after.params.get("merge").map(String::as_str), None);
    Ok(())
}

#[test]
fn g0d5_direct_edit_apply_requires_active_target_and_emits_cst_patch() -> Result<(), AppError> {
    let mut state = sample_box_state()?;
    let _ = state.evaluate_and_sync_scene()?;
    let err = state.dispatch_action(&calibr_axp::StudioAction::DirectEditApply);
    assert!(
        err.is_err(),
        "DirectEditApply must error when no direct edit is active"
    );

    let (bid, fid) = state
        .last_eval
        .as_ref()
        .and_then(|ev| {
            ev.bodies
                .iter()
                .next()
                .and_then(|(bid, b)| b.solid.face_ids().into_iter().next().map(|fid| (*bid, fid)))
        })
        .ok_or_else(|| AppError::Render("missing solid face".to_owned()))?;
    state.scene.selection.selected_faces.insert((bid, fid));
    state.start_direct_edit_op("OffsetFace", "+3.0 mm");
    let before = state.history.doc.features().len();
    let res = state.dispatch_action(&calibr_axp::StudioAction::DirectEditApply)?;
    assert!(res.ok);
    assert_eq!(state.history.doc.features().len(), before + 1);
    assert_eq!(
        state.history.doc.features().last().map(|f| f.kind.as_str()),
        Some("offset_face")
    );
    Ok(())
}

#[test]
fn g0d5_sketch_add_spline_creates_real_nurbs_segment() -> Result<(), AppError> {
    let mut state = StudioState::blank();
    state.sketch_add_spline()?;
    let (sk, _) = state
        .active_sketch
        .as_ref()
        .ok_or_else(|| AppError::Render("missing active sketch".to_owned()))?;
    assert_eq!(sk.segments.len(), 1);
    let first_seg = sk
        .segments
        .values()
        .next()
        .ok_or_else(|| AppError::Render("missing spline segment".to_owned()))?;
    assert!(matches!(first_seg.kind, SketchSegmentKind::Nurbs { .. }));
    Ok(())
}

#[test]
fn g0d5_lossless_arc_and_circle_extrude_persists_sketch_feature() -> Result<(), AppError> {
    let mut state = StudioState::blank();
    state.sketch_add_circle(12.0)?;
    state.open_feature_builder(FeatureBuilderKind::Extrude);
    state.apply_feature_builder()?;

    let feats = state.history.doc.features();
    assert!(
        feats
            .iter()
            .any(|f| f.kind == "sketch" && f.params.contains_key("sketch_json")),
        "expected persisted sketch CST feature with sketch_json"
    );
    let ext = feats
        .iter()
        .find(|f| f.kind == "extrude")
        .ok_or_else(|| AppError::Render("missing extrude feature".to_owned()))?;
    assert!(ext.params.contains_key("sketch"));
    assert!(ext.params.contains_key("region"));
    assert!(!ext.params.contains_key("points"));
    assert_eq!(state.bodies.len(), 1);
    Ok(())
}

#[test]
fn g0d5_configs_never_inject_fake_three_configs_into_blank_document() {
    let mut blank = StudioState::blank();
    assert_eq!(blank.configs, vec!["Default".to_owned()]);
    assert_eq!(blank.active_config, "Default");
    let err = blank.apply_config("Heavy-Duty");
    assert!(err.is_err());
    assert!(blank.history.doc.configs().is_empty());
    assert_eq!(blank.configs, vec!["Default".to_owned()]);
}

#[test]
fn g0d5_drop_body_to_build_plate_records_undoable_cst_feature() -> Result<(), AppError> {
    let mut state = StudioState::blank();
    let cst = "calibr 1\nunits mm\nlifecycle in_work\nbody 1 \"FloatingBox\"\nfeature 1 box \"Box\" body=1 {\n    origin = [0 mm, 0 mm, 15 mm]\n    width = 20 mm\n    depth = 20 mm\n    height = 10 mm\n}\n";
    let _ = state.dispatch_action(&calibr_axp::StudioAction::DocApplyCst {
        cst_source: cst.to_owned(),
    })?;
    let (_, bmin_before) = (
        0.0_f64,
        state
            .scene
            .bounding_box()
            .ok_or_else(|| AppError::Render("missing scene bbox".to_owned()))?
            .0[2],
    );
    assert!((bmin_before - 15.0).abs() < 0.1);

    assert!(state.drop_body_to_build_plate(BodyId(1)));
    assert_eq!(
        state.history.doc.features().last().map(|f| f.kind.as_str()),
        Some("drop_to_workplane")
    );
    let (bmin_dropped, _) = state
        .scene
        .bounding_box()
        .ok_or_else(|| AppError::Render("missing dropped bbox".to_owned()))?;
    assert!(bmin_dropped[2].abs() < 0.1);

    // Survives full re-eval and reverts cleanly on undo
    let _ = state.evaluate_and_sync_scene()?;
    let (bmin_reeval, _) = state
        .scene
        .bounding_box()
        .ok_or_else(|| AppError::Render("missing reeval bbox".to_owned()))?;
    assert!(bmin_reeval[2].abs() < 0.1);

    assert!(state.undo()?);
    let (bmin_undo, _) = state
        .scene
        .bounding_box()
        .ok_or_else(|| AppError::Render("missing undo bbox".to_owned()))?;
    assert!((bmin_undo[2] - 15.0).abs() < 0.1);
    Ok(())
}

#[test]
fn g0d5_insert_before_feature_respects_active_rollback_cursor() -> Result<(), AppError> {
    let mut state = StudioState::blank();
    let cst = "calibr 1\nunits mm\nlifecycle in_work\nbody 1 \"B\"\nfeature 1 box \"F1\" body=1 {\n    width = 30 mm\n    depth = 30 mm\n    height = 10 mm\n}\nfeature 2 hole \"F2\" body=1 deps=1 {\n    diameter = 4 mm\n    depth = through\n    entry_point = [15 mm, 15 mm, 10 mm]\n    direction = [0, 0, -1]\n}\nfeature 3 chamfer \"F3\" body=1 deps=2 {\n    distance = 1 mm\n    edges = sharp\n}\n";
    let _ = state.dispatch_action(&calibr_axp::StudioAction::DocApplyCst {
        cst_source: cst.to_owned(),
    })?;
    state.set_rollback_cursor(Some(calibr::model::FeatureId(1)))?;
    assert_eq!(
        state.insert_before_feature(),
        Some(calibr::model::FeatureId(2))
    );

    let inserted_fid = state.append_fillet_feature(2.0)?;
    let order: Vec<u64> = state
        .history
        .doc
        .features()
        .iter()
        .map(|f| f.id.0)
        .collect();
    assert_eq!(order, vec![1, inserted_fid.0, 2, 3]);
    assert_eq!(state.history.doc.header().rollback, Some(inserted_fid));

    assert!(state.undo()?);
    let reverted_order: Vec<u64> = state
        .history
        .doc
        .features()
        .iter()
        .map(|f| f.id.0)
        .collect();
    assert_eq!(reverted_order, vec![1, 2, 3]);
    assert_eq!(
        state.history.doc.header().rollback,
        Some(calibr::model::FeatureId(1))
    );
    Ok(())
}

#[test]
fn g0d5_apply_param_edit_preserves_units_and_rejects_dim_mismatch() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;

    state.apply_param_edit("width", "100")?;
    let width_expr = state
        .history
        .doc
        .params()
        .into_iter()
        .find(|p| p.name == "width")
        .map(|p| p.expr.clone())
        .ok_or_else(|| AppError::Render("missing width param".to_owned()))?;
    assert_eq!(width_expr, "100 mm");

    state.apply_param_edit("width", "80 * 1.5")?;
    let scaled_expr = state
        .history
        .doc
        .params()
        .into_iter()
        .find(|p| p.name == "width")
        .map(|p| p.expr.clone())
        .ok_or_else(|| AppError::Render("missing scaled width param".to_owned()))?;
    assert_eq!(scaled_expr, "(80 * 1.5) * 1 mm");

    let mismatch = state.apply_param_edit("width", "45 deg");
    assert!(mismatch.is_err());
    Ok(())
}

#[test]
fn g0d5_toolbar_and_palette_open_setup_without_silent_mutation() -> Result<(), AppError> {
    use crate::components::tool_strip::execute_toolbar_action;

    let mut state = sample_box_state()?;
    let _ = state.evaluate_and_sync_scene()?;
    let base_hash = state.history.doc.content_hash();

    state.set_workspace(WorkspaceMode::Part);
    for (label, icon, expected_kind) in [
        (
            "Pattern",
            CadIcon::PatternLinear,
            ToolSetupKind::LinearPattern,
        ),
        ("Mirror", CadIcon::Mirror, ToolSetupKind::Mirror),
        ("Boolean", CadIcon::Layers, ToolSetupKind::Boolean),
    ] {
        execute_toolbar_action(&mut state, label, icon)?;
        assert_eq!(state.history.doc.content_hash(), base_hash);
        assert!(matches!(
            &state.inspector,
            InspectorPanel::ToolSetup(ts) if ts.kind == expected_kind
        ));
    }

    state.set_workspace(WorkspaceMode::Surface);
    execute_toolbar_action(&mut state, "Loft Surface", CadIcon::Part)?;
    assert_eq!(state.history.doc.content_hash(), base_hash);
    assert!(matches!(
        &state.inspector,
        InspectorPanel::ToolSetup(ts) if ts.kind == ToolSetupKind::SurfaceLoft
    ));
    let (loft_bid, loft_edges) = pick_parallel_loft_edges(&state)?;
    assert_eq!(loft_edges.len(), 2);
    for (eid, pt) in loft_edges {
        let hit = calibr::view::PickHit {
            body_id: loft_bid,
            entity: calibr::view::PickEntity::Edge(eid),
            point: pt,
            normal: [0.0, 0.0, 1.0],
            shading_normal: [0.0, 0.0, 1.0],
            distance: 1.0,
        };
        assert!(
            state.apply_part_collector_hits(crate::state::PartCollectorTarget::ToolEdges, &[hit])
        );
    }
    state.apply_tool_setup()?;
    assert_ne!(state.history.doc.content_hash(), base_hash);
    assert!(state.bodies.iter().any(|b| b.is_open_surface));

    let after_loft = state.history.doc.content_hash();
    for cmd in [
        "Add Box Primitive",
        "2D Offset",
        "2D Line",
        "Move / Draft Face",
    ] {
        let _ = state.execute_palette_command(cmd)?;
        assert_eq!(state.history.doc.content_hash(), after_loft);
    }
    Ok(())
}

#[test]
fn interactive_slot_polygon_ellipse_draw_and_preview_lines() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    state.set_workspace(WorkspaceMode::Sketch);
    state.scene.camera.projection = ProjectionMode::Orthographic;
    state.snap_view(StandardView::Top);
    execute_toolbar_action(&mut state, "Line", CadIcon::Line)?;
    assert!(state.active_sketch.is_some());

    // Slot: click start, move for preview, click end.
    execute_toolbar_action(&mut state, "Slot", CadIcon::Slot)?;
    assert!(state.sketch_pointer_down(400.0, 300.0));
    assert!(state.sketch_pointer_move(560.0, 340.0));
    let slot_preview = build_sketch_preview_3d_lines(&ViewportSnapshot::from_state(&state));
    assert!(!slot_preview.is_empty());
    assert!(state.sketch_pointer_down(560.0, 340.0));

    // Polygon: click center, move for preview, click perimeter (2 crosshair + 6 sides = 8).
    state.sketch_polygon_sides = 6;
    execute_toolbar_action(&mut state, "Polygon", CadIcon::Polygon)?;
    assert!(state.sketch_pointer_down(420.0, 420.0));
    assert!(state.sketch_pointer_move(500.0, 460.0));
    let poly_preview = build_sketch_preview_3d_lines(&ViewportSnapshot::from_state(&state));
    assert_eq!(poly_preview.len(), 8);
    assert!(state.sketch_pointer_down(500.0, 460.0));

    // Ellipse: click center, move for preview, click extent (2 crosshair + 48 segments = 50).
    execute_toolbar_action(&mut state, "Ellipse", CadIcon::Ellipse)?;
    assert!(state.sketch_pointer_down(640.0, 360.0));
    assert!(state.sketch_pointer_move(760.0, 430.0));
    let ell_preview = build_sketch_preview_3d_lines(&ViewportSnapshot::from_state(&state));
    assert_eq!(ell_preview.len(), 50);
    assert!(state.sketch_pointer_down(760.0, 430.0));

    let (sk, _) = state
        .active_sketch
        .as_ref()
        .ok_or_else(|| AppError::Render("missing active_sketch".to_string()))?;
    assert!(
        sk.segments
            .values()
            .any(|s| matches!(s.kind, SketchSegmentKind::Slot { .. }))
    );
    assert!(
        sk.segments
            .values()
            .any(|s| matches!(s.kind, SketchSegmentKind::Polygon { sides: 6, .. }))
    );
    assert!(
        sk.segments
            .values()
            .any(|s| matches!(s.kind, SketchSegmentKind::Ellipse { .. }))
    );
    Ok(())
}

#[test]
fn sketch_drag_solve_updates_point_live_and_commits_undo() -> Result<(), AppError> {
    use calibr::sketch::{PointHandle, SketchConstraint, SketchConstraintId};

    let mut state = sample_box_state()?;
    state.set_workspace(WorkspaceMode::Sketch);
    state.scene.camera.projection = ProjectionMode::Orthographic;
    state.snap_view(StandardView::Top);
    execute_toolbar_action(&mut state, "Line", CadIcon::Line)?;
    let (p0, p1) = {
        let (sk, _) = state
            .active_sketch
            .as_mut()
            .ok_or_else(|| AppError::Render("missing active_sketch".to_string()))?;
        let p0 = sk.add_point([0.0, 0.0], true, false)?;
        let p1 = sk.add_point([4.0, 3.0], false, false)?;
        sk.add_constraint(SketchConstraint::Distance(
            PointHandle::Point(p0),
            PointHandle::Point(p1),
            5.0,
        ))?;
        let _ = sk.add_line([0.0, 0.0], [4.0, 3.0], false, false)?;
        (p0, p1)
    };
    let _ = SketchConstraintId(0);
    state.active_tool = None;

    let (vp_w, vp_h) = (state.viewport_size.0.max(1), state.viewport_size.1.max(1));
    let world = state
        .active_sketch
        .as_ref()
        .ok_or_else(|| AppError::Render("missing active_sketch".to_string()))?
        .0
        .plane
        .lift_point([4.0, 3.0]);
    let px = state
        .scene
        .camera
        .project_point(world, vp_w, vp_h)
        .ok_or_else(|| AppError::Render("failed to project point".to_string()))?;

    assert!(state.sketch_pointer_down(f64::from(px[0]), f64::from(px[1])));
    assert!(state.active_sketch_drag.is_some());

    let live = crate::state::viewport_live::ViewportLiveSlice::new(&state);
    assert!(live.sketch_pointer_move_live(f64::from(px[0]) + 45.0, f64::from(px[1]) - 35.0));
    live.flush_to_state(&mut state);

    let moved_xy = state
        .active_sketch
        .as_ref()
        .ok_or_else(|| AppError::Render("missing active_sketch".to_string()))?
        .0
        .get_point(p1)?
        .xy;
    let dist_from_origin = moved_xy[0].hypot(moved_xy[1]);
    assert!(
        (dist_from_origin - 5.0).abs() < 1e-4,
        "drag_solve must preserve distance 5.0, got {dist_from_origin}"
    );
    assert!(
        (moved_xy[0] - 4.0).abs() > 1e-3 || (moved_xy[1] - 3.0).abs() > 1e-3,
        "point did not move during drag_solve: {moved_xy:?}"
    );

    assert!(state.sketch_pointer_up());
    assert!(state.active_sketch_drag.is_none());
    assert!(!state.sketch_undo_stack.is_empty());

    assert!(state.undo()?);
    let reverted_xy = state
        .active_sketch
        .as_ref()
        .ok_or_else(|| AppError::Render("missing active_sketch".to_string()))?
        .0
        .get_point(p1)?
        .xy;
    assert!((reverted_xy[0] - 4.0).abs() < 1e-8);
    assert!((reverted_xy[1] - 3.0).abs() < 1e-8);
    let _ = p0;
    Ok(())
}

#[test]
fn convert_brep_edge_projects_with_real_ptn_provenance() -> Result<(), AppError> {
    use calibr::model::PersistentRefDto;

    let mut state = sample_box_state()?;
    let _ = state.evaluate_and_sync_scene()?;
    state.set_workspace(WorkspaceMode::Sketch);
    execute_toolbar_action(&mut state, "Line", CadIcon::Line)?;
    let edge_ids = state
        .last_eval
        .as_ref()
        .and_then(|ev| ev.bodies.get(&BodyId(1)))
        .map(|b| b.solid.edge_ids())
        .ok_or_else(|| AppError::Render("missing body 1 in last_eval".to_string()))?;

    let mut chosen = None;
    for eid in edge_ids {
        if let Ok(seg_id) = state.convert_brep_edge_to_sketch(1, eid.index()) {
            chosen = Some((eid, seg_id));
            break;
        }
    }
    let (eid, seg_id) =
        chosen.ok_or_else(|| AppError::Render("no non-perpendicular box edge projected".into()))?;

    let (sk, _) = state
        .active_sketch
        .as_ref()
        .ok_or_else(|| AppError::Render("missing active_sketch".to_string()))?;
    assert!(sk.get_segment(seg_id)?.fixed);
    assert_eq!(sk.projected_edges.len(), 1);
    let proj = sk
        .projected_edges
        .get(&seg_id)
        .ok_or_else(|| AppError::Render("missing projected_edges entry".to_string()))?;
    assert_eq!(proj.target_segment, seg_id);
    assert!(!proj.is_broken);

    let eval = state
        .last_eval
        .as_ref()
        .ok_or_else(|| AppError::Render("missing last_eval".to_string()))?;
    let body_state = eval
        .bodies
        .get(&BodyId(1))
        .ok_or_else(|| AppError::Render("missing body 1 in last_eval".to_string()))?;
    let expected = body_state
        .history
        .iter()
        .find_map(|h| h.edge_result_ref(eid))
        .map(PersistentRefDto::from)
        .ok_or_else(|| AppError::Render("missing edge_result_ref in body history".to_string()))?;
    assert_eq!(proj.source, expected);
    assert_ne!(proj.source.origin.feature_id, 0);
    Ok(())
}

#[test]
fn sketch_construction_toggle_and_overlay_3d_lines_nurbs_ellipse_slot_polygon()
-> Result<(), AppError> {
    use cadr::nurbs::NurbsCurve2d;
    use calibr::sketch::{PointHandle, SketchConstraint};
    use calibr::view::{ThemeMode, ThemePalette};

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    state.set_workspace(WorkspaceMode::Sketch);
    execute_toolbar_action(&mut state, "Line", CadIcon::Line)?;

    let construction_seg = {
        let (sk, _) = state
            .active_sketch
            .as_mut()
            .ok_or_else(|| AppError::Render("missing active_sketch".to_string()))?;
        let line = sk.add_line([0.0, 0.0], [10.0, 0.0], false, false)?;
        let _ell = sk.add_ellipse([20.0, 0.0], [24.0, 0.0], 2.0, false, false)?;
        let _slot = sk.add_slot([0.0, 10.0], [8.0, 10.0], 1.5, false, false)?;
        let _poly = sk.add_polygon([20.0, 12.0], 3.0, 6, 0.0, false, false)?;
        let nc = NurbsCurve2d::from_cartesian_weights(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            &[[0.0, 20.0], [5.0, 25.0], [10.0, 20.0]],
            &[1.0, 1.0, 1.0],
        )
        .map_err(|e| AppError::Render(e.to_string()))?;
        let _nurbs = sk.add_nurbs(nc, false, false)?;

        // Also include an overconstrained fixed+contradictory pair to exercise DOF colors.
        let p0 = sk.add_point([30.0, 0.0], true, false)?;
        let p1 = sk.add_point([35.0, 0.0], true, false)?;
        sk.add_constraint(SketchConstraint::Distance(
            PointHandle::Point(p0),
            PointHandle::Point(p1),
            12.0,
        ))?;
        let _ = sk.add_line([30.0, 0.0], [35.0, 0.0], false, false)?;
        line
    };

    state.select_sketch_segment(construction_seg, false);
    state.toggle_sketch_construction()?;
    state.selected_sketch_segments.clear();
    assert!(
        state
            .active_sketch
            .as_ref()
            .ok_or_else(|| AppError::Render("missing active_sketch".to_string()))?
            .0
            .get_segment(construction_seg)?
            .is_construction
    );

    let lines = build_overlay_3d_lines(&ViewportSnapshot::from_state(&state));
    let palette = ThemePalette::for_mode(ThemeMode::Dark);
    let construction_count = lines
        .iter()
        .filter(|l| l.color == palette.sketch_construction)
        .count();
    // Dashed construction segment splits into multiple sub-dashes.
    assert!(
        construction_count >= 2,
        "expected dashed construction segments"
    );
    // Ellipse + Slot + Polygon + NURBS + overconstrained line yield > 60 3D overlay segments.
    assert!(
        lines.len() > 60,
        "expected full curve discretization, got {}",
        lines.len()
    );
    Ok(())
}

#[test]
fn sketch_inline_dim_edit_driven_toggle_and_constraint_glyph_delete() -> Result<(), AppError> {
    use calibr::sketch::{PointHandle, SketchConstraint, SketchConstraintEntry};

    // Verify backward-compatible deserialization of legacy SketchConstraintEntry JSON.
    let legacy_json = r#"{"id":0,"constraint":{"Horizontal":0},"enabled":true}"#;
    let legacy_entry: SketchConstraintEntry =
        serde_json::from_str(legacy_json).map_err(|e| AppError::Render(e.to_string()))?;
    assert!(!legacy_entry.driven);
    assert!(legacy_entry.expr.is_none());

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    state.set_workspace(WorkspaceMode::Sketch);
    state.scene.camera.projection = ProjectionMode::Orthographic;
    state.snap_view(StandardView::Top);
    execute_toolbar_action(&mut state, "Line", CadIcon::Line)?;
    let (p1, dim_cid, glyph_cid) = {
        let (sk, _) = state
            .active_sketch
            .as_mut()
            .ok_or_else(|| AppError::Render("missing active_sketch".to_string()))?;
        let p0 = sk.add_point([0.0, 0.0], true, false)?;
        let p1 = sk.add_point([10.0, 0.0], false, false)?;
        let seg = sk.add_line([0.0, 0.0], [10.0, 0.0], false, false)?;
        let dim_cid = sk.add_constraint(SketchConstraint::HorizontalDistance(
            PointHandle::Point(p0),
            PointHandle::Point(p1),
            10.0,
        ))?;
        let glyph_cid = sk.add_constraint(SketchConstraint::Horizontal(seg))?;
        (p1, dim_cid, glyph_cid)
    };

    // Click dimension callout on canvas -> opens inline dim edit popover.
    let callouts = state.sketch_dim_callout_hits();
    let (_, bounds, _) = callouts
        .into_iter()
        .find(|(cid, _, _)| *cid == dim_cid)
        .ok_or_else(|| AppError::Render("missing dim callout hit".to_string()))?;
    let cx = 0.5 * (bounds[0] + bounds[2]);
    let cy = 0.5 * (bounds[1] + bounds[3]);
    state.active_tool = None;
    assert!(state.sketch_pointer_down(cx, cy));
    assert_eq!(
        state.sketch_dim_edit.as_ref().map(|d| d.constraint_id),
        Some(dim_cid)
    );

    // Commit expression edit and check solved point + stored expr.
    state.commit_sketch_dim_edit(dim_cid, "20 * 0.5 + 2", false)?;
    assert!(state.sketch_dim_edit.is_none());
    let sk_after = &state
        .active_sketch
        .as_ref()
        .ok_or_else(|| AppError::Render("missing active_sketch".to_string()))?
        .0;
    assert!((sk_after.get_point(p1)?.xy[0] - 12.0).abs() < 1e-6);
    assert_eq!(
        sk_after.get_constraint(dim_cid)?.expr.as_deref(),
        Some("20 * 0.5 + 2")
    );

    // Toggle driving <-> driven.
    state.toggle_sketch_constraint_driven(dim_cid)?;
    assert!(
        state
            .active_sketch
            .as_ref()
            .ok_or_else(|| AppError::Render("missing active_sketch".to_string()))?
            .0
            .get_constraint(dim_cid)?
            .driven
    );

    // Click constraint glyph -> select it -> Delete removes it cleanly.
    let glyphs = state.sketch_constraint_glyph_hits();
    let (_, g_pos) = glyphs
        .into_iter()
        .find(|(cid, _)| *cid == glyph_cid)
        .ok_or_else(|| AppError::Render("missing constraint glyph hit".to_string()))?;
    assert!(state.sketch_pointer_down(g_pos[0], g_pos[1]));
    assert_eq!(state.selected_sketch_constraint, Some(glyph_cid));
    assert!(state.delete_selected_sketch_items());
    assert!(state.selected_sketch_constraint.is_none());
    assert!(
        state
            .active_sketch
            .as_ref()
            .ok_or_else(|| AppError::Render("missing active_sketch".to_string()))?
            .0
            .get_constraint(glyph_cid)
            .is_err()
    );
    Ok(())
}

#[test]
fn g1d2_feature_tree_rename_undo_suppress_cascade_reorder_and_rollback() -> Result<(), AppError> {
    let mut state = sample_box_state()?;
    let _ = state.evaluate_and_sync_scene()?;

    // Add dependent feature #2 (Hole on Body 1) and independent feature #3 (Body 2 box).
    let hole_fid = state.append_standard_hole_feature(
        Some(BodyId(1)),
        None,
        None,
        "ISO Metric",
        "Clearance",
        "M6",
        "Normal",
        6.6,
        None,
    )?;
    state.append_maker_box_with(12.0, 12.0, 12.0)?;
    assert!(state.features.len() >= 3);

    // 1) Rename feature 1 + undo + redo.
    let orig_name = state.features[0].label.clone();
    let _ = state.dispatch_human_action(&StudioAction::SidebarRenameFeature {
        feature_id: 1,
        name: "Base Plate".to_string(),
    })?;
    assert_eq!(state.features[0].label, "Base Plate");
    assert!(state.undo()?);
    assert_eq!(state.features[0].label, orig_name);
    assert!(state.redo()?);
    assert_eq!(state.features[0].label, "Base Plate");

    // 2) Suppress feature 1 without cascade -> triggers cascade_dialog + blocked dependents.
    let _ = state.dispatch_human_action(&StudioAction::SidebarSetFeatureSuppressed {
        feature_id: 1,
        suppressed: true,
        cascade: false,
    })?;
    assert!(state.cascade_dialog.is_some());
    assert!(
        state
            .cascade_blocked_feature
            .as_ref()
            .is_some_and(|(id, deps)| *id == 1 && deps.contains(&hole_fid.0))
    );

    // 3) Confirm Suppress Dependents -> clears modal and suppresses feature 1 + hole_fid.
    let _ = state.dispatch_human_action(&StudioAction::SidebarSuppressBlockedDependents)?;
    assert!(state.cascade_dialog.is_none());
    assert!(
        state
            .features
            .iter()
            .find(|f| f.id == 1)
            .is_some_and(|f| f.suppressed)
    );
    assert!(
        state
            .features
            .iter()
            .find(|f| f.id == hole_fid.0)
            .is_some_and(|f| f.suppressed)
    );

    // Unsuppress dependent with cascade=true restores both.
    let _ = state.dispatch_human_action(&StudioAction::SidebarSetFeatureSuppressed {
        feature_id: hole_fid.0,
        suppressed: false,
        cascade: true,
    })?;
    assert!(
        state
            .features
            .iter()
            .find(|f| f.id == hole_fid.0)
            .is_some_and(|f| !f.suppressed)
    );

    // 4) Rollback to feature 1 marks downstream features rolled_back, then clear restores them.
    let _ = state.dispatch_human_action(&StudioAction::SidebarSetRollback {
        feature_id: Some(1),
    })?;
    assert_eq!(state.rollback_index, Some(0));
    assert!(state.features.iter().skip(1).all(|f| f.rolled_back));
    let _ = state.dispatch_human_action(&StudioAction::SidebarSetRollback { feature_id: None })?;
    assert_eq!(state.rollback_index, None);
    assert!(state.features.iter().all(|f| !f.rolled_back));

    // 5) Reorder independent feature 3 before feature 1 via PatchOp::MoveFeatureBefore.
    let third_fid = state
        .features
        .last()
        .map(|f| f.id)
        .ok_or_else(|| AppError::Cli("missing third feature".to_string()))?;
    let _ = state.dispatch_human_action(&StudioAction::SidebarMoveFeatureBefore {
        feature_id: third_fid,
        before_feature_id: Some(1),
    })?;
    assert_eq!(state.features[0].id, third_fid);
    Ok(())
}

#[test]
fn g1d2_part_collectors_hole_wizard_extrude_end_conditions_and_patterns() -> Result<(), AppError> {
    let mut state = sample_box_state()?;
    let _ = state.evaluate_and_sync_scene()?;

    // 1) Open FeatureBuilder(Hole), activate Face collector, pick top face via viewport center, apply ISO M6 Counterbore.
    state.open_feature_builder(FeatureBuilderKind::Hole);
    state.active_part_collector = Some(PartCollectorTarget::BuilderFace);
    state.pick_at(640.0, 360.0);
    if let InspectorPanel::FeatureBuilder(ref fb) = state.inspector {
        assert!(
            fb.target_face_anchor.is_some(),
            "viewport pick with active BuilderFace collector must populate PTN face anchor"
        );
    }
    let _ = state.dispatch_human_action(&StudioAction::FeatureBuilderSetParam {
        key: "hole_standard".to_string(),
        value: "ISO Metric".to_string(),
    })?;
    let _ = state.dispatch_human_action(&StudioAction::FeatureBuilderSetParam {
        key: "hole_kind".to_string(),
        value: "Counterbore".to_string(),
    })?;
    let _ = state.dispatch_human_action(&StudioAction::FeatureBuilderSetParam {
        key: "hole_size".to_string(),
        value: "M6".to_string(),
    })?;
    let hole_fid = state.apply_feature_builder()?;
    assert!(
        state
            .history
            .doc
            .features()
            .iter()
            .any(|d| d.id == hole_fid && d.kind == "hole")
    );

    // 2) Active sketch + Extrude with OffsetFromSurface + Direction 2 + Thin Feature.
    let mut sk = Sketch2d::default();
    let _ = sk.add_line([5.0, 5.0], [15.0, 5.0], false, false)?;
    let _ = sk.add_line([15.0, 5.0], [15.0, 15.0], false, false)?;
    let _ = sk.add_line([15.0, 15.0], [5.0, 15.0], false, false)?;
    let _ = sk.add_line([5.0, 15.0], [5.0, 5.0], false, false)?;
    state.active_sketch = Some((sk, IconCullConfig::default()));
    state.open_feature_builder(FeatureBuilderKind::Extrude);
    let _ = state.dispatch_human_action(&StudioAction::FeatureBuilderSetParam {
        key: "end_condition".to_string(),
        value: "Offset from Surface".to_string(),
    })?;
    let _ = state.dispatch_human_action(&StudioAction::FeatureBuilderSetParam {
        key: "offset_from_surface".to_string(),
        value: "2.0 mm".to_string(),
    })?;
    let _ = state.dispatch_human_action(&StudioAction::FeatureBuilderSetParam {
        key: "direction2".to_string(),
        value: "true".to_string(),
    })?;
    let _ = state.dispatch_human_action(&StudioAction::FeatureBuilderSetParam {
        key: "direction2_distance".to_string(),
        value: "4.0 mm".to_string(),
    })?;
    let _ = state.dispatch_human_action(&StudioAction::FeatureBuilderSetParam {
        key: "thin_feature".to_string(),
        value: "true".to_string(),
    })?;
    let _ = state.dispatch_human_action(&StudioAction::FeatureBuilderSetParam {
        key: "thin_wall".to_string(),
        value: "1.5 mm".to_string(),
    })?;
    let ext_fid = state.apply_feature_builder()?;
    let ext_decl = state
        .history
        .doc
        .features()
        .into_iter()
        .find(|d| d.id == ext_fid)
        .ok_or_else(|| AppError::Cli("missing extrude decl".to_string()))?;
    assert!(ext_decl.params.contains_key("surface_offset"));
    assert!(ext_decl.params.contains_key("direction2_distance"));
    assert!(ext_decl.params.contains_key("thin_wall_mm"));

    // 3) ToolSetup CircularPattern (equal_spacing true + false) + LinearPattern (Direction 2 + skip_instances).
    // Use disjoint axes/spacings and undo between patterns so instances do not compound into overlapping booleans.
    execute_toolbar_action(&mut state, "Circular Pattern", CadIcon::PatternCircular)?;
    assert!(matches!(
        state.inspector,
        InspectorPanel::ToolSetup(ref ts) if ts.kind == ToolSetupKind::CircularPattern && ts.equal_spacing
    ));
    if let InspectorPanel::ToolSetup(ref mut ts) = state.inspector {
        ts.axis_ref = Some(([-100.0, 0.0, 0.0], [0.0, 0.0, 1.0], "Offset Z".to_string()));
        ts.primary_value = "4".to_string();
        ts.secondary_value = "360 deg".to_string();
        ts.skip_instances = "2".to_string();
    }
    state.apply_tool_setup()?;
    let _ = state.undo()?;

    execute_toolbar_action(&mut state, "Circular Pattern", CadIcon::PatternCircular)?;
    if let InspectorPanel::ToolSetup(ref mut ts) = state.inspector {
        ts.equal_spacing = false;
        ts.axis_ref = Some(([-120.0, 0.0, 0.0], [0.0, 0.0, 1.0], "Offset Z".to_string()));
        ts.primary_value = "3".to_string();
        ts.secondary_value = "45 deg".to_string();
    }
    state.apply_tool_setup()?;
    let cp_manual_decl = state
        .history
        .doc
        .features()
        .into_iter()
        .rfind(|d| d.kind == "circular_pattern")
        .ok_or_else(|| AppError::Cli("missing circular_pattern decl".to_string()))?;
    assert_eq!(
        cp_manual_decl.params.get("step_angle").map(String::as_str),
        Some("45.000000 deg")
    );
    let _ = state.undo()?;

    execute_toolbar_action(&mut state, "Pattern", CadIcon::PatternLinear)?;
    if let InspectorPanel::ToolSetup(ref mut ts) = state.inspector {
        ts.primary_value = "2".to_string();
        ts.secondary_value = "120 mm".to_string();
        ts.dir2_enabled = true;
        ts.dir2_count = "2".to_string();
        ts.dir2_spacing = "80 mm".to_string();
        ts.skip_instances = "1:1".to_string();
    }
    state.apply_tool_setup()?;
    assert!(!state.bodies.is_empty());
    let _ = FeatureId(1);
    Ok(())
}

#[test]
fn g2_1_assembly_insert_fastener_catalog_and_calibr_file_import() -> Result<(), AppError> {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;

    // 1) ToolSetupKind::AssemblyInsert generates real ISO 4762 SHCS geometry & component metadata.
    execute_toolbar_action(&mut state, "Insert Part", CadIcon::Assembly)?;
    assert!(matches!(
        &state.inspector,
        InspectorPanel::ToolSetup(ts) if ts.kind == ToolSetupKind::AssemblyInsert
    ));
    if let InspectorPanel::ToolSetup(ref mut ts) = state.inspector {
        ts.assembly_insert_kind = "ISO 4762 SHCS".to_string();
        ts.assembly_fastener_size = "M6".to_string();
        ts.assembly_fastener_length = "25 mm".to_string();
    }
    state.apply_tool_setup()?;
    let shcs_id = BodyId(2);
    let shcs_comp = state
        .assembly_components
        .get(&shcs_id)
        .ok_or_else(|| AppError::Render("missing ISO 4762 SHCS component".to_string()))?;
    assert!(shcs_comp.is_fastener);
    assert!(shcs_comp.is_buy_cots);
    assert_eq!(shcs_comp.part_number, "ISO4762-M6-25");
    assert!(!shcs_comp.history.is_empty());
    assert!(state.scene.bodies.contains_key(&shcs_id));

    // 2) ASME Hex Bolt & DIN Countersunk Screw via hardware catalog API.
    let bolt_id = state.insert_hardware_fastener("ASME B18.2.1 Hex Bolt", "1/4-20", 19.05)?;
    let bolt_comp = state
        .assembly_components
        .get(&bolt_id)
        .ok_or_else(|| AppError::Render("missing ASME bolt component".to_string()))?;
    assert!(bolt_comp.is_fastener);
    assert!(bolt_comp.part_number.contains("ASMEB18.2.1"));

    let csk_id = state.insert_hardware_fastener("DIN 7991 CSK Screw", "M5", 16.0)?;
    assert!(state.scene.bodies.contains_key(&csk_id));

    // 3) External .calibr part file import into assembly_components & scene.
    let dir = TempDirGuard(
        std::env::temp_dir().join(format!("calibr_g2_1_insert_test_{}", std::process::id())),
    );
    let _ = std::fs::remove_dir_all(&dir.0);
    std::fs::create_dir_all(&dir.0)
        .map_err(|e| AppError::Cli(format!("failed to create test dir: {e}")))?;
    let part_path = dir.0.join("imported_spacer.calibr");
    let spacer_cst = "calibr 1\nunits mm\nlifecycle in_work\nbody 1 \"Spacer\"\nfeature 1 box \"Spacer\" body=1 {\n    width = 20 mm\n    depth = 20 mm\n    height = 10 mm\n}\n";
    std::fs::write(&part_path, spacer_cst)
        .map_err(|e| AppError::Cli(format!("failed to write spacer calibr: {e}")))?;

    let imported_ids = state.assembly_insert_file(&part_path)?;
    assert_eq!(imported_ids.len(), 1);
    let imported = state
        .assembly_components
        .get(&imported_ids[0])
        .ok_or_else(|| AppError::Render("missing imported .calibr component".to_string()))?;
    assert!(!imported.is_fastener);
    assert!(!imported.is_buy_cots);
    assert!(state.scene.bodies.contains_key(&imported_ids[0]));
    Ok(())
}

#[test]
fn g2_1_assembly_mate_dual_collector_and_persistent_se3() -> Result<(), AppError> {
    use crate::state::PartCollectorTarget;
    use calibr::view::{PickEntity, PickHit};

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    let body2 = state.assembly_insert_part()?;
    assert_eq!(body2, FeatureId(2));

    let eval = state
        .last_eval
        .as_ref()
        .ok_or_else(|| AppError::Render("missing last_eval".to_string()))?;
    let body1_face = eval
        .bodies
        .get(&BodyId(1))
        .and_then(|eb| eb.solid.face_ids().first().copied())
        .ok_or_else(|| AppError::Render("missing face on Body 1".to_string()))?;
    let body2_face = state
        .assembly_components
        .get(&BodyId(2))
        .and_then(|c| c.solid.face_ids().first().copied())
        .ok_or_else(|| AppError::Render("missing face on Body 2".to_string()))?;

    execute_toolbar_action(&mut state, "Mate", CadIcon::Constraint)?;
    let hit_a = PickHit {
        body_id: BodyId(1),
        entity: PickEntity::Face(body1_face),
        point: [0.0, 0.0, 0.0],
        normal: [1.0, 0.0, 0.0],
        shading_normal: [1.0, 0.0, 0.0],
        distance: 1.0,
    };
    let hit_b = PickHit {
        body_id: BodyId(2),
        entity: PickEntity::Face(body2_face),
        point: [0.0, 0.0, 0.0],
        normal: [-1.0, 0.0, 0.0],
        shading_normal: [-1.0, 0.0, 0.0],
        distance: 1.0,
    };
    assert!(state.apply_part_collector_hits(PartCollectorTarget::MateFrameA, &[hit_a]));
    assert!(state.apply_part_collector_hits(PartCollectorTarget::MateFrameB, &[hit_b]));

    if let InspectorPanel::ToolSetup(ref mut ts) = state.inspector {
        assert_eq!(ts.mate_body_a, Some(1));
        assert_eq!(ts.mate_body_b, Some(2));
        assert!(ts.mate_anchor_a.is_some());
        assert!(ts.mate_anchor_b.is_some());
        assert!(ts.mate_frame_a.is_some());
        assert!(ts.mate_frame_b.is_some());
        ts.mode = "Distance".to_string();
        ts.primary_value = "12 mm".to_string();
        ts.mate_flipped = true;
    } else {
        return Err(AppError::Render(
            "expected ToolSetup AssemblyMate".to_string(),
        ));
    }
    state.apply_tool_setup()?;
    assert!(!state.assembly_mates.is_empty());
    let persisted_se3 = state
        .assembly_instance_transforms
        .get(&BodyId(2))
        .copied()
        .ok_or_else(|| AppError::Render("missing persisted Se3 for Body 2".to_string()))?;
    assert!(state.sketch_dof_label.contains("DOF"));

    // Persisted Se3 transform & component must survive full CST re-evaluation.
    let _ = state.evaluate_and_sync_scene()?;
    assert!(state.scene.bodies.contains_key(&BodyId(2)));
    assert_eq!(
        state.assembly_instance_transforms.get(&BodyId(2)).copied(),
        Some(persisted_se3)
    );

    // Removing the mate updates assembly_mates & keeps solved assembly consistent.
    let mate_id = state.assembly_mates[0].id;
    state.assembly_remove_mate(mate_id)?;
    assert!(state.assembly_mates.is_empty());
    Ok(())
}

#[test]
fn g2_1_explode_trails_bom_and_interference_panels() -> Result<(), AppError> {
    use calibr::assembly::BomKind;

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    let _ = state.assembly_insert_part()?;

    // 1) BOM panel (Engineering + Manufacturing).
    execute_toolbar_action(&mut state, "BOM", CadIcon::Layers)?;
    assert_eq!(state.inspector, InspectorPanel::AssemblyBom);
    let ebom = state
        .assembly_last_bom
        .as_ref()
        .ok_or_else(|| AppError::Render("missing eBOM table".to_string()))?;
    assert_eq!(ebom.kind, BomKind::Engineering);
    assert!(ebom.lines.len() >= 2);
    assert!(ebom.lines.iter().any(|l| l.is_buy_cots));

    state.assembly_bom_kind = BomKind::Manufacturing;
    let mbom = state.refresh_assembly_bom()?;
    assert_eq!(mbom.kind, BomKind::Manufacturing);

    // 2) Interference inspector panel.
    execute_toolbar_action(&mut state, "Interference", CadIcon::Measure)?;
    assert_eq!(state.inspector, InspectorPanel::AssemblyInterference);
    assert!(state.assembly_last_interference.is_some());

    // 3) Auto-explode computes solver steps and populates witness trail lines.
    state.open_explode_panel();
    state.auto_explode_assembly();
    assert!(state.exploded_view);
    assert!(!state.explode_steps.is_empty());
    assert!(!state.witness_lines.is_empty());
    state.close_explode_panel();
    assert!(!state.exploded_view);
    assert!(state.witness_lines.is_empty());
    Ok(())
}

#[test]
fn g2_1_multi_sheet_drawing_iso_first_angle_title_block_and_pdfa2b() -> Result<(), AppError> {
    use calibr::draw::{ProjectionStandard, SheetSize};
    use calibr_axp::StudioAction;

    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    let _ = state.assembly_insert_part()?;

    state.set_workspace(WorkspaceMode::Drawing);
    let sheet1 = state
        .scene
        .drawing_sheet
        .as_ref()
        .ok_or_else(|| AppError::Render("missing Sheet 1 render".to_string()))?;
    assert!(sheet1.title_block.third_angle);
    assert_eq!(sheet1.sheet_size_label, "A3");
    assert_eq!(sheet1.views.len(), 4);

    // Add a new independent sheet configured with A4 + ISO First-Angle + Section hatch + Title Block.
    let initial_sheets = state.paper_sheets.len();
    let _ = state.dispatch_human_action(&StudioAction::PaperSheetAdd)?;
    assert_eq!(state.paper_sheets.len(), initial_sheets + 1);
    let new_idx = state.paper_sheets.len() - 1;
    assert_eq!(state.active_sheet_index, new_idx);

    execute_toolbar_action(&mut state, "Title Block", CadIcon::Drawing)?;
    assert_eq!(state.inspector, InspectorPanel::DrawingSetup);
    assert_eq!(state.drawing_setup_tab, "Title Block");

    if let Some(cfg2) = state.paper_sheets.get_mut(new_idx) {
        cfg2.size = SheetSize::A4;
        cfg2.projection_standard = ProjectionStandard::IsoFirstAngle;
        cfg2.scale = 0.5;
        cfg2.include_section = true;
        cfg2.title_block.title = "Housing Assy".to_string();
        cfg2.title_block.part_number = "DWG-002".to_string();
        cfg2.revision = "B".to_string();
    }
    let _ = state.rebuild_active_drawing_sheet()?;
    let sheet2 = state
        .scene
        .drawing_sheet
        .as_ref()
        .ok_or_else(|| AppError::Render("missing Sheet 2 render".to_string()))?;
    assert!(!sheet2.title_block.third_angle);
    assert_eq!(sheet2.sheet_size_label, "A4");
    assert_eq!(sheet2.title_block.title, "Housing Assy");
    assert_eq!(sheet2.title_block.scale, "1:2");
    assert!(sheet2.views.iter().any(|v| !v.hatch_segments.is_empty()));

    // Switching back to Sheet 1 preserves Sheet 1's independent A3 Third-Angle configuration.
    let _ = state.dispatch_human_action(&StudioAction::PaperSheetSelect { index: 0 })?;
    let back_to_1 = state
        .scene
        .drawing_sheet
        .as_ref()
        .ok_or_else(|| AppError::Render("missing restored Sheet 1".to_string()))?;
    assert!(back_to_1.title_block.third_angle);
    assert_eq!(back_to_1.sheet_size_label, "A3");

    // Multi-sheet PDF/A-2b export writes a valid PDF file.
    let dir = TempDirGuard(
        std::env::temp_dir().join(format!("calibr_g2_1_pdf_test_{}", std::process::id())),
    );
    let _ = std::fs::remove_dir_all(&dir.0);
    std::fs::create_dir_all(&dir.0)
        .map_err(|e| AppError::Cli(format!("failed to create pdf test dir: {e}")))?;
    let pdf_path = dir.0.join("drawing_pack.pdf");
    let _ = state.dispatch_human_action(&StudioAction::ExportExecute {
        format: "PDF/A-2b".to_string(),
        path: pdf_path.display().to_string(),
    })?;
    let pdf_bytes = std::fs::read(&pdf_path)
        .map_err(|e| AppError::Cli(format!("failed to read exported pdf: {e}")))?;
    assert!(pdf_bytes.starts_with(b"%PDF-"));
    Ok(())
}

#[test]
fn g2_2_surface_collectors_curvature_combs_zebra_and_user_thicken() -> Result<(), AppError> {
    use crate::state::{PartCollectorTarget, ToolSetupKind};
    use calibr::view::{PickEntity, PickHit, ShadingMode};

    // Blank document without edges or sketches must reject surface_loft cleanly (no synthetic stub).
    let mut blank = StudioState::blank();
    assert!(blank.surface_loft().is_err());

    // Pick 2 distinct B-Rep edges on default box via SurfaceLoft ToolSetup collector.
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    state.set_workspace(WorkspaceMode::Surface);
    let (bid, edges_vec) = pick_parallel_loft_edges(&state)?;
    assert_eq!(edges_vec.len(), 2);

    state.open_tool_setup(ToolSetupKind::SurfaceLoft);
    for (eid, pt) in edges_vec {
        let hit = PickHit {
            body_id: bid,
            entity: PickEntity::Edge(eid),
            point: pt,
            normal: [0.0, 0.0, 1.0],
            shading_normal: [0.0, 0.0, 1.0],
            distance: 1.0,
        };
        assert!(state.apply_part_collector_hits(PartCollectorTarget::ToolEdges, &[hit]));
    }
    state.apply_tool_setup()?;
    assert!(
        state.bodies.iter().any(|b| b.is_open_surface),
        "expected SurfaceLoft from picked B-Rep edges to produce an open surface body"
    );

    // Offset and Thicken via ToolSetup and InspectorPanel::SurfaceKnit (with user thicken_mm != 2.0).
    let open_bid = state
        .bodies
        .iter()
        .find(|b| b.is_open_surface)
        .map(|b| b.id)
        .ok_or_else(|| AppError::Render("missing open surface body".to_string()))?;
    state.scene.selection.selected_bodies.clear();
    state
        .scene
        .selection
        .selected_bodies
        .insert(calibr::model::BodyId(open_bid));
    state.open_tool_setup(ToolSetupKind::SurfaceOffset);
    state.apply_tool_setup()?;

    state.open_surface_knit_inspector(0.02);
    if let InspectorPanel::SurfaceKnit {
        ref mut thicken_mm, ..
    } = state.inspector
    {
        *thicken_mm = 3.5;
    }
    let user_thicken = match state.inspector {
        InspectorPanel::SurfaceKnit { thicken_mm, .. } => thicken_mm,
        _ => 0.0,
    };
    assert!((user_thicken - 3.5).abs() < 1e-9);
    let thicken_res =
        state.dispatch_human_action(&StudioAction::SurfaceThickenApply { thickness_mm: None })?;
    assert!(
        (thicken_res.data["thickness_mm"].as_f64().unwrap_or(0.0) - 3.5).abs() < 1e-9,
        "expected SurfaceThickenApply to inherit SurfaceKnit::thicken_mm=3.5"
    );

    // Exact B-Rep surface curvature combs & Zebra reflection shading on cylindrical faces.
    let mut curv_state = StudioState::blank();
    curv_state.open_sample("mounting-bracket")?;
    let on = curv_state.toggle_curvature_combs();
    assert!(on);
    assert!(curv_state.show_curvature_combs);
    assert!(!curv_state.overlay_3d_lines.is_empty());
    assert!(
        curv_state.sketch_dof_label.contains("K=") && curv_state.sketch_dof_label.contains("H="),
        "expected exact B-Rep K and H curvature summary, got {}",
        curv_state.sketch_dof_label
    );
    let off = curv_state.toggle_curvature_combs();
    assert!(!off);
    assert!(curv_state.overlay_3d_lines.is_empty());

    assert_ne!(curv_state.scene.shading, ShadingMode::Zebra);
    curv_state.toggle_zebra_shading();
    assert_eq!(curv_state.scene.shading, ShadingMode::Zebra);
    curv_state.toggle_zebra_shading();
    assert_ne!(curv_state.scene.shading, ShadingMode::Zebra);
    Ok(())
}

#[test]
fn g2_2_sheet_metal_v2_workflows_bend_overlay_and_flat_dxf() -> Result<(), AppError> {
    use crate::state::ToolSetupKind;
    use calibr::model::{CstPatch, FeatureDecl, PatchOp};
    use calibr::sketch::{Sketch2d, SketchPlane};

    let mut state = StudioState::blank();
    state.set_workspace(WorkspaceMode::SheetMetal);

    // Base flange with DIN 6935 allowance model.
    state.open_tool_setup(ToolSetupKind::SheetBaseFlange);
    if let InspectorPanel::ToolSetup(ref mut ts) = state.inspector {
        ts.sheet_allowance_model = "DIN6935".to_string();
    }
    state.apply_tool_setup()?;

    // Edge flange, Hem, and Jog on distinct edges via ToolSetup.
    state.open_tool_setup(ToolSetupKind::SheetEdgeFlange);
    if let InspectorPanel::ToolSetup(ref mut ts) = state.inspector {
        ts.mode = "Right".to_string();
    }
    state.apply_tool_setup()?;
    state.open_tool_setup(ToolSetupKind::SheetHem);
    if let InspectorPanel::ToolSetup(ref mut ts) = state.inspector {
        ts.mode = "Left".to_string();
    }
    state.apply_tool_setup()?;
    state.open_tool_setup(ToolSetupKind::SheetJog);
    if let InspectorPanel::ToolSetup(ref mut ts) = state.inspector {
        ts.mode = "Front".to_string();
    }
    state.apply_tool_setup()?;

    // Unfold via SheetUnfold with 3D bend-line overlay active.
    state.open_tool_setup(ToolSetupKind::SheetUnfold);
    if let InspectorPanel::ToolSetup(ref mut ts) = state.inspector {
        ts.show_bend_lines = true;
    }
    state.apply_tool_setup()?;
    assert!(
        !state.overlay_3d_lines.is_empty(),
        "expected 3D bend-line overlay segments after SheetUnfold"
    );
    let overlay_off = state.toggle_feature_edit_flag("3D Bend Overlay")?;
    assert!(!overlay_off);
    assert!(state.overlay_3d_lines.is_empty());
    let overlay_on = state.toggle_feature_edit_flag("3D Bend Overlay")?;
    assert!(overlay_on);
    assert!(!state.overlay_3d_lines.is_empty());

    // Export AC1015 flat-pattern DXF with BEND_UP / BEND_DOWN layers.
    struct LocalTempDir(std::path::PathBuf);
    impl Drop for LocalTempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir = LocalTempDir(
        std::env::temp_dir().join(format!("calibr_g2_2_sheet_dxf_{}", std::process::id())),
    );
    let _ = std::fs::remove_dir_all(&dir.0);
    std::fs::create_dir_all(&dir.0)?;
    let dxf_path = dir.0.join("bracket_flat.dxf");
    let written = state.sheet_export_flat_pattern_dxf(&dxf_path)?;
    assert!(written > 0);
    let dxf_txt = std::fs::read_to_string(&dxf_path)?;
    assert!(dxf_txt.contains("AC1015"));
    assert!(dxf_txt.contains("BEND_UP") || dxf_txt.contains("BEND_DOWN"));

    // Contour flange from a real 2D open-polyline sketch via ToolSetupKind::SheetContourFlange.
    let mut sk = Sketch2d::new(SketchPlane::xy());
    sk.add_line([0.0, 0.0], [30.0, 0.0], false, false)
        .map_err(|e| AppError::Render(e.to_string()))?;
    sk.add_line([30.0, 0.0], [30.0, 20.0], false, false)
        .map_err(|e| AppError::Render(e.to_string()))?;
    let sk_json = serde_json::to_string(&sk).map_err(|e| AppError::Render(e.to_string()))?;
    let sk_fid = state.next_feature_id();
    let mut sk_params = std::collections::BTreeMap::new();
    sk_params.insert(
        "sketch_json".to_string(),
        crate::state::evaluate::quote_cst_string(&sk_json),
    );
    let sk_name = "ContourProfile".to_string();
    state.apply_cst_patch(
        CstPatch::new(vec![PatchOp::InsertFeature {
            before: state.insert_before_feature(),
            feature: Box::new(
                FeatureDecl::new(sk_fid, "sketch", sk_name.clone()).with_params(sk_params),
            ),
        }]),
        "Add contour flange profile sketch",
    )?;
    state.open_tool_setup(ToolSetupKind::SheetContourFlange);
    if let InspectorPanel::ToolSetup(ref mut ts) = state.inspector {
        ts.sheet_sketch = sk_name;
        ts.sheet_allowance_model = "BendTable".to_string();
    }
    state.apply_tool_setup()?;
    assert!(state.bodies.len() >= 2);
    Ok(())
}

#[test]
fn g2_2_exact_brep_measure_and_inertia_tensor_readout() -> Result<(), AppError> {
    use cadr::brep::Surface;

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;

    // 1. Face-face min distance between +Z and -Z faces of default box -> exact plane separation.
    let (bid, face_pos_z, face_neg_z, expected_z_dist, edge_a, edge_b) = {
        let eval = state
            .last_eval
            .as_ref()
            .ok_or_else(|| AppError::Render("missing eval".to_string()))?;
        let (&bid, body) = eval
            .bodies
            .iter()
            .next()
            .ok_or_else(|| AppError::Render("missing body".to_string()))?;
        let mut f_top = None;
        let mut f_bot = None;
        for fid in body.solid.face_ids() {
            if let Some(f) = body.solid.model.faces.get(fid)
                && let Surface::Plane { origin, normal, .. } = f.surface
            {
                if normal[2] > 0.9 {
                    f_top = Some((fid, origin[2]));
                } else if normal[2] < -0.9 {
                    f_bot = Some((fid, origin[2]));
                }
            }
        }
        let edges = body.solid.edge_ids();
        let (ft, zt) = f_top.ok_or_else(|| AppError::Render("missing +Z face".to_string()))?;
        let (fb, zb) = f_bot.ok_or_else(|| AppError::Render("missing -Z face".to_string()))?;
        (bid, ft, fb, (zt - zb).abs(), edges[0], edges[2])
    };
    assert!(expected_z_dist > 1.0);
    state.scene.selection.selected_faces.clear();
    state.scene.selection.selected_edges.clear();
    state
        .scene
        .selection
        .selected_faces
        .insert((bid, face_pos_z));
    state
        .scene
        .selection
        .selected_faces
        .insert((bid, face_neg_z));
    let ff = state.run_live_measure();
    assert!(
        (ff.min_distance_mm - expected_z_dist).abs() < 1e-6,
        "expected exact {expected_z_dist} mm separation between +Z and -Z faces, got {}",
        ff.min_distance_mm
    );

    // 2. Two edges exact B-Rep measure.
    state.scene.selection.selected_faces.clear();
    state.scene.selection.selected_edges.insert((bid, edge_a));
    state.scene.selection.selected_edges.insert((bid, edge_b));
    let ee = state.run_live_measure();
    assert!(ee.length_a_mm.is_some() && ee.length_b_mm.is_some());
    assert!(ee.min_distance_mm.is_finite());

    // 3. Exact B-Rep mass properties & inertia tensor.
    let mp = state
        .active_measure_mass_properties()
        .ok_or_else(|| AppError::Render("missing exact B-Rep mass properties".to_string()))?;
    assert!(mp.volume > 0.0 && mp.surface_area > 0.0 && mp.mass > 0.0);
    assert!(
        mp.principal_moments[0] > 0.0
            && mp.principal_moments[1] > 0.0
            && mp.principal_moments[2] > 0.0
    );
    assert!(mp.inertia_centroid[0][0] > 0.0);

    state.active_measures.clear();
    let label = state.live_mass_props_label();
    assert!(label.starts_with("Vol ") && label.contains("cm³"));

    // 4. Cylindrical face single-target measure exposes exact radius on mounting-bracket bore.
    state.open_sample("mounting-bracket")?;
    let cyl_pick = {
        let eval = state
            .last_eval
            .as_ref()
            .ok_or_else(|| AppError::Render("missing bracket eval".to_string()))?;
        let (&b_bid, b_body) = eval
            .bodies
            .iter()
            .next()
            .ok_or_else(|| AppError::Render("missing bracket body".to_string()))?;
        let mut found = None;
        for fid in b_body.solid.face_ids() {
            if let Some(f) = b_body.solid.model.faces.get(fid)
                && matches!(f.surface, Surface::Cylinder { .. })
            {
                found = Some((b_bid, fid));
                break;
            }
        }
        found.ok_or_else(|| {
            AppError::Render("missing cylinder face on mounting-bracket".to_string())
        })?
    };
    state.scene.selection.selected_faces.clear();
    state.scene.selection.selected_edges.clear();
    state.scene.selection.selected_faces.insert(cyl_pick);
    let cyl_res = state.run_live_measure();
    assert!(cyl_res.radius_a_mm.unwrap_or(0.0) > 0.0);
    Ok(())
}

#[test]
fn g3_params_3col_add_edit_remove_undo_redo_and_design_table()
-> Result<(), Box<dyn std::error::Error>> {
    use std::collections::BTreeMap;

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;

    // 1. Switch to Heavy-Duty (height overridden to 24 mm), edit another param, undo/redo,
    //    and confirm extract_param_rows_for_config preserves active config overrides + units.
    state.apply_config("Heavy-Duty")?;
    let height_row = state
        .params
        .iter()
        .find(|p| p.name == "height")
        .ok_or("missing height param")?;
    assert_eq!(height_row.expr, "24 mm");
    assert_eq!(height_row.value, "24.000 mm");

    state.apply_param_edit("width", "96 mm")?;
    let height_after_edit = state
        .params
        .iter()
        .find(|p| p.name == "height")
        .ok_or("missing height param after edit")?;
    assert_eq!(height_after_edit.expr, "24 mm");
    assert_eq!(height_after_edit.value, "24.000 mm");

    assert!(state.undo()?);
    let height_after_undo = state
        .params
        .iter()
        .find(|p| p.name == "height")
        .ok_or("missing height param after undo")?;
    assert_eq!(height_after_undo.expr, "24 mm");
    assert_eq!(height_after_undo.value, "24.000 mm");

    assert!(state.redo()?);
    let width_after_redo = state
        .params
        .iter()
        .find(|p| p.name == "width")
        .ok_or("missing width param after redo")?;
    assert_eq!(width_after_redo.expr, "96 mm");
    assert_eq!(width_after_redo.value, "96.000 mm");

    // 2. Add + Remove Parameter with full undo/redo and reference guard.
    state.add_param("rib_thick", "6 mm")?;
    assert!(
        state
            .params
            .iter()
            .any(|p| p.name == "rib_thick" && p.expr == "6 mm" && p.value == "6.000 mm")
    );
    assert!(state.remove_param("width").is_err());

    state.dispatch_action(&StudioAction::ParamRemove {
        name: "rib_thick".to_owned(),
    })?;
    assert!(!state.params.iter().any(|p| p.name == "rib_thick"));

    assert!(state.undo()?);
    assert!(state.params.iter().any(|p| p.name == "rib_thick"));
    assert!(state.redo()?);
    assert!(!state.params.iter().any(|p| p.name == "rib_thick"));

    // 3. Design Table modal open + FamilyTable upsert + config switch + undo/redo.
    let open_res = state.dispatch_action(&StudioAction::DesignTableOpen)?;
    assert_eq!(open_res.data["open"], serde_json::json!(true));
    assert!(state.design_table_modal.open);

    let mut overrides = BTreeMap::new();
    overrides.insert("height".to_owned(), "32 mm".to_owned());
    let upsert_res = state.dispatch_action(&StudioAction::DesignTableUpsertConfig {
        name: "Extra-Tall".to_owned(),
        param_overrides: overrides,
        material: Some("Al 7075-T6".to_owned()),
        part_number: Some("BRK-XL".to_owned()),
        activate: true,
    })?;
    assert_eq!(
        upsert_res.data["active_config"],
        serde_json::json!("Extra-Tall")
    );
    assert_eq!(state.active_config, "Extra-Tall");
    let xl_height = state
        .params
        .iter()
        .find(|p| p.name == "height")
        .ok_or("missing Extra-Tall height")?;
    assert_eq!(xl_height.expr, "32 mm");
    assert_eq!(xl_height.value, "32.000 mm");

    assert!(state.undo()?);
    assert_eq!(state.active_config, "Heavy-Duty");
    assert!(state.redo()?);
    assert_eq!(state.active_config, "Extra-Tall");
    Ok(())
}

#[test]
fn g3_2_cam_workbench_extracts_brep_generates_backplot_dexel_and_gcode() -> Result<(), AppError> {
    let mut state = StudioState::blank();
    let cyl_cst = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"FlangePlate\"\n",
        "feature 1 cylinder \"Blank\" body=1 {\n",
        "    radius = 20 mm\n",
        "    height = 10 mm\n",
        "}\n",
        "feature 2 hole \"CenterBore\" body=1 deps=1 {\n",
        "    diameter = 8 mm\n",
        "    entry_point = (0 mm, 0 mm, 10 mm)\n",
        "    direction = (0, 0, -1)\n",
        "}\n",
    );
    state.dispatch_action(&StudioAction::DocApplyCst {
        cst_source: cyl_cst.to_owned(),
    })?;
    state.dispatch_action(&StudioAction::WorkspaceSet {
        workspace: "cam".to_owned(),
    })?;
    assert_eq!(state.workspace, WorkspaceMode::Cam);
    assert_eq!(state.inspector, InspectorPanel::CamSetup);

    let features =
        state.cam.extracted_features.as_ref().ok_or_else(|| {
            AppError::Cli("expected extracted B-Rep machining features".to_owned())
        })?;
    assert!(
        features.outer_profile_xy.len() > 4,
        "expected non-AABB circular contour, got {} vertices",
        features.outer_profile_xy.len()
    );
    assert!(
        !features.holes.is_empty(),
        "expected vertical cylindrical hole extracted from B-Rep"
    );

    state.generate_cam_workbench_program()?;
    assert!(state.cam.program.is_some());
    assert!(
        !state.overlay_3d_lines.is_empty(),
        "expected 3D toolpath backplot overlay lines"
    );
    assert!(state.cam.gcode_text.contains("G00") || state.cam.gcode_text.contains("G01"));

    let sim_res = state.dispatch_action(&StudioAction::CamSimulateStock)?;
    assert!(sim_res.ok);
    assert!(state.cam.dexel_grid.is_some());
    assert!(
        !state.scene.overlay_meshes.is_empty(),
        "expected dexel stock preview overlay mesh"
    );
    assert!(
        state
            .cam
            .gouge_report
            .as_ref()
            .is_some_and(|g| g.removed_volume_mm3 > 0.0)
    );

    let post_res = state.dispatch_action(&StudioAction::CamSetDialect {
        dialect: "haas".to_owned(),
    })?;
    assert!(post_res.ok);
    assert_eq!(state.cam.dialect, calibr::cam::PostDialect::Haas);
    assert!(state.cam.gcode_text.contains("G53"));

    state.dispatch_action(&StudioAction::WorkspaceSet {
        workspace: "part".to_owned(),
    })?;
    assert!(state.overlay_3d_lines.is_empty());
    assert!(state.scene.overlay_meshes.is_empty());
    Ok(())
}

#[test]
fn g3_2_motion_workbench_exact_inertia_joints_scrub_and_baseline_restore() -> Result<(), AppError> {
    let mut state = StudioState::blank();
    state.dispatch_action(&StudioAction::DocOpenSample {
        sample_id: "mounting-bracket".to_owned(),
    })?;
    let (&bid, body_before) = state
        .scene
        .bodies
        .iter()
        .next()
        .ok_or_else(|| AppError::Cli("missing body in mounting-bracket".to_owned()))?;
    let baseline_pos = body_before.mesh.welded_positions.clone();

    state.dispatch_action(&StudioAction::WorkspaceSet {
        workspace: "motion".to_owned(),
    })?;
    assert_eq!(state.workspace, WorkspaceMode::Motion);
    assert_eq!(state.inspector, InspectorPanel::MotionSetup);

    let add_res = state.dispatch_action(&StudioAction::MotionAddJoint {
        name: Some("DrivePin".to_owned()),
        kind: "revolute".to_owned(),
        parent_body: None,
        child_body: bid.0,
        axis: Some([0.0, 0.0, 1.0]),
        torque_nm: Some(4.0),
        force_n: None,
        stiffness_n_per_m: None,
    })?;
    assert!(add_res.ok);
    assert_eq!(state.motion.joints.len(), 1);

    let sim_res = state.dispatch_action(&StudioAction::MotionSimulate {
        duration_s: Some(0.4),
        time_step_s: Some(0.02),
        gravity_m_s2: Some(9.806_65),
    })?;
    assert!(sim_res.ok);
    let step_count = state.motion.result.as_ref().map_or(0, |r| r.steps.len());
    assert!(step_count > 10);

    let scrub_res = state.dispatch_action(&StudioAction::MotionScrub {
        step: step_count - 1,
    })?;
    assert!(scrub_res.ok);
    let moved_pos = &state
        .scene
        .bodies
        .get(&bid)
        .ok_or_else(|| AppError::Cli("missing body after scrub".to_owned()))?
        .mesh
        .welded_positions;
    assert_ne!(
        moved_pos, &baseline_pos,
        "scrubbing Motion timeline must update scene body transforms"
    );

    let reset_res = state.dispatch_action(&StudioAction::MotionReset)?;
    assert!(reset_res.ok);
    let restored_pos = &state
        .scene
        .bodies
        .get(&bid)
        .ok_or_else(|| AppError::Cli("missing body after reset".to_owned()))?
        .mesh
        .welded_positions;
    assert_eq!(
        restored_pos, &baseline_pos,
        "Motion reset must restore exact baseline mesh positions without drift"
    );

    // Scrub again and verify leaving Motion workspace also restores baseline cleanly.
    state.dispatch_action(&StudioAction::MotionScrub {
        step: step_count / 2,
    })?;
    state.dispatch_action(&StudioAction::WorkspaceSet {
        workspace: "part".to_owned(),
    })?;
    let after_exit_pos = &state
        .scene
        .bodies
        .get(&bid)
        .ok_or_else(|| AppError::Cli("missing body after workspace exit".to_owned()))?
        .mesh
        .welded_positions;
    assert_eq!(
        after_exit_pos, &baseline_pos,
        "exiting Motion workspace must restore baseline transforms cleanly"
    );
    Ok(())
}

#[test]
fn motion_set_body_fixed_grounds_base_while_driven_revolute_child_rotates() -> Result<(), AppError>
{
    let mut state = StudioState::blank();
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Base Frame\"\n",
        "body 2 \"Rotor Arm\"\n",
        "feature 1 box \"Base\" body=1 {\n",
        "    origin = [0 mm, 0 mm, 0 mm]\n",
        "    width = 40 mm\n",
        "    depth = 20 mm\n",
        "    height = 10 mm\n",
        "}\n",
        "feature 2 box \"Arm\" body=2 {\n",
        "    origin = [40 mm, 0 mm, 0 mm]\n",
        "    width = 30 mm\n",
        "    depth = 10 mm\n",
        "    height = 10 mm\n",
        "}\n",
    );
    state.dispatch_action(&StudioAction::DocApplyCst {
        cst_source: src.to_owned(),
    })?;

    let base_bid = BodyId(1);
    let child_bid = BodyId(2);
    let base_baseline = state
        .scene
        .bodies
        .get(&base_bid)
        .ok_or_else(|| AppError::Cli("missing base body 1".to_owned()))?
        .mesh
        .welded_positions
        .clone();
    let child_baseline = state
        .scene
        .bodies
        .get(&child_bid)
        .ok_or_else(|| AppError::Cli("missing child body 2".to_owned()))?
        .mesh
        .welded_positions
        .clone();

    state.dispatch_action(&StudioAction::WorkspaceSet {
        workspace: "motion".to_owned(),
    })?;
    assert!(
        state.motion.fixed_bodies.contains(&base_bid),
        "entering Motion must auto-ground Body 1 when fixed_bodies is empty"
    );

    // Explicitly unpin then re-pin via MotionSetBodyFixed.
    state.dispatch_action(&StudioAction::MotionSetBodyFixed {
        body_id: base_bid.0,
        fixed: false,
    })?;
    assert!(!state.motion.fixed_bodies.contains(&base_bid));
    state.dispatch_action(&StudioAction::MotionSetBodyFixed {
        body_id: base_bid.0,
        fixed: true,
    })?;
    assert!(state.motion.fixed_bodies.contains(&base_bid));

    state.dispatch_action(&StudioAction::MotionAddJoint {
        name: Some("ArmHinge".to_owned()),
        kind: "revolute".to_owned(),
        parent_body: Some(base_bid.0),
        child_body: child_bid.0,
        axis: Some([0.0, 0.0, 1.0]),
        torque_nm: Some(4.0),
        force_n: None,
        stiffness_n_per_m: None,
    })?;

    state.dispatch_action(&StudioAction::MotionSimulate {
        duration_s: Some(0.4),
        time_step_s: Some(0.02),
        gravity_m_s2: Some(9.806_65),
    })?;
    let res = state
        .motion
        .result
        .as_ref()
        .ok_or_else(|| AppError::Cli("missing MBD simulation result".to_owned()))?
        .clone();
    assert!(res.steps.len() > 10);
    assert!(
        res.max_constraint_violation < 1e-4,
        "expected tight initial/runtime joint alignment, got constraint err {}",
        res.max_constraint_violation
    );

    let last_step = res
        .steps
        .last()
        .ok_or_else(|| AppError::Cli("empty MBD step trajectory".to_owned()))?;
    let base_idx = state
        .motion
        .simulated_body_ids
        .iter()
        .position(|&b| b == base_bid)
        .ok_or_else(|| AppError::Cli("base body missing from simulated_body_ids".to_owned()))?;
    let base_pos_0 = res.steps[0].poses[base_idx].trans;
    let base_pos_n = last_step.poses[base_idx].trans;
    let base_disp = ((base_pos_n[0] - base_pos_0[0]).powi(2)
        + (base_pos_n[1] - base_pos_0[1]).powi(2)
        + (base_pos_n[2] - base_pos_0[2]).powi(2))
    .sqrt();
    assert!(
        base_disp == 0.0 || base_disp < 1e-12,
        "grounded base body must stay stationary under gravity, moved {base_disp} m"
    );

    state.dispatch_action(&StudioAction::MotionScrub {
        step: res.steps.len() - 1,
    })?;
    let base_after = &state
        .scene
        .bodies
        .get(&base_bid)
        .ok_or_else(|| AppError::Cli("missing base body after scrub".to_owned()))?
        .mesh
        .welded_positions;
    let child_after = &state
        .scene
        .bodies
        .get(&child_bid)
        .ok_or_else(|| AppError::Cli("missing child body after scrub".to_owned()))?
        .mesh
        .welded_positions;
    assert_eq!(base_after, &base_baseline);
    assert_ne!(
        child_after, &child_baseline,
        "driven revolute child body must rotate away from baseline"
    );
    Ok(())
}
