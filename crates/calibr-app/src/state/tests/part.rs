//! Part, sketch, assembly, drawing, and document state tests.

use std::collections::BTreeMap;

use cadr::brep::{BrepModel, TessellationLod};
use calibr::assembly::{InstanceId, JointId, KinematicJoint};
use calibr::model::{BodyId, ConfigId, FeatureId, PatchOp};
use calibr::sketch::{IconCullConfig, Sketch2d, SketchSegmentKind, extract_profiles};
use calibr::view::{DisplayMaterial, GizmoKind, NavPreset, ProjectionMode, StandardView};
use calibr_axp::StudioAction;

use crate::components::icons::CadIcon;
use crate::components::tool_strip::execute_toolbar_action;
use crate::document::compute_scene_mass_props;
use crate::error::AppError;
use crate::state::fea_solve::mesh_aabb;
use crate::state::part_types::explode_axis_index;
use crate::state::{
    BodyTreeRow, DimHudState, DraftingCommand, FeatureBuilderKind, InspectorPanel, MakerShapeKind,
    PartCollectorTarget, StudioState, ToolSetupKind, WorkspaceMode, WorkspaceProfile,
    palette_items_for_profile,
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
fn orbit_by_performs_zero_mesh_rebuilds() -> Result<(), AppError> {
    let mut state = sample_box_state()?;
    let initial_eye = state.scene.camera.eye;
    let before_mesh = state
        .scene
        .bodies
        .get(&BodyId(1))
        .ok_or_else(|| AppError::Render("missing body".to_string()))?
        .render_mesh
        .clone();

    for _ in 0..10 {
        state.orbit_by(12.0, -5.0);
    }

    assert_ne!(state.scene.camera.eye, initial_eye);
    assert_eq!(state.mesh_rebuild_count(), 0);
    let after_mesh = state
        .scene
        .bodies
        .get(&BodyId(1))
        .ok_or_else(|| AppError::Render("missing body".to_string()))?
        .render_mesh
        .clone();
    assert_eq!(before_mesh, after_mesh);
    Ok(())
}

#[test]
fn cached_bvh_performs_zero_rebuilds_across_repeated_picks() -> Result<(), AppError> {
    let mut state = sample_box_state()?;
    assert_eq!(state.bvh_build_count(), 0);

    state.pick_at(600.0, 400.0);
    assert_eq!(state.bvh_build_count(), 1);

    for i in 0..8 {
        state.hover_at(580.0 + f64::from(i) * 5.0, 390.0 + f64::from(i) * 3.0);
        state.pick_at(580.0 + f64::from(i) * 5.0, 390.0 + f64::from(i) * 3.0);
    }
    assert_eq!(state.bvh_build_count(), 1);

    state.bump_geometry_revision();
    state.pick_at(600.0, 400.0);
    assert_eq!(state.bvh_build_count(), 2);
    Ok(())
}

#[test]
fn undo_redo_mutates_and_restores_cst_document_state() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let initial_src = state.history.doc.to_text();
    assert!(!state.history.can_undo());
    assert!(!state.history.can_redo());

    state.apply_param_edit("width", "120 mm")?;
    let edited_src = state.history.doc.to_text();
    assert_ne!(edited_src, initial_src);
    assert!(edited_src.contains("120 mm"));
    assert!(state.history.can_undo());
    assert!(state.is_dirty());

    assert!(state.undo()?);
    assert_eq!(state.history.doc.to_text(), initial_src);
    assert!(state.history.can_redo());

    assert!(state.redo()?);
    assert_eq!(state.history.doc.to_text(), edited_src);
    Ok(())
}

#[test]
fn profile_switch_preserves_nav_preset_and_prioritizes_palette_commands() {
    let mut state = StudioState::default();
    assert_eq!(state.active_profile, WorkspaceProfile::Mcad);
    assert_eq!(state.nav_preset, NavPreset::Calibr);

    state.toggle_command_palette();
    for profile in WorkspaceProfile::ALL {
        state.set_profile(profile);
        assert_eq!(state.active_profile, profile);
        assert_eq!(state.nav_preset, NavPreset::Calibr);
        let ranked = palette_items_for_profile(profile);
        assert!(!ranked.is_empty());
        if let Some((_, ref live_items)) = state.command_palette {
            assert_eq!(
                live_items.first().map(|i| &i.0),
                ranked.first().map(|i| &i.0)
            );
        }
    }

    state.set_nav_preset(NavPreset::ClassicCad);
    assert_eq!(state.nav_preset, NavPreset::ClassicCad);
    assert_eq!(state.copilot.settings.studio.nav_preset, "classic_cad");

    let maker_top = palette_items_for_profile(WorkspaceProfile::Maker);
    assert!(
        maker_top
            .iter()
            .take(4)
            .any(|(l, _, _)| l.contains("Solid / Hole"))
    );
    let draft_top = palette_items_for_profile(WorkspaceProfile::Drafting2d);
    assert!(
        draft_top
            .iter()
            .take(4)
            .any(|(l, _, _)| l.contains("2D Line"))
    );
}

#[test]
fn f3_f8_toggle_osnap_ortho_and_drafting_command_bar_dispatches_cleanly() -> Result<(), AppError> {
    let mut state = StudioState::default();
    assert!(state.osnap_enabled);
    assert!(!state.ortho_enabled);
    assert!(!state.is_drafting_bar_visible());

    assert!(!state.toggle_osnap());
    assert!(!state.osnap_enabled);
    assert!(state.toggle_osnap());
    assert!(state.osnap_enabled);

    assert!(state.toggle_ortho());
    assert!(state.ortho_enabled);
    assert!(!state.toggle_ortho());
    assert!(!state.ortho_enabled);

    state.set_profile(WorkspaceProfile::Drafting2d);
    assert!(state.is_drafting_bar_visible());

    for cmd in DraftingCommand::ALL {
        let dispatched = state.dispatch_drafting_command(cmd.keyword())?;
        assert_eq!(dispatched, cmd.keyword());
        assert_eq!(state.active_tool, Some(cmd.icon()));
    }

    let alias_out = state.dispatch_drafting_command("  c 25 ")?;
    assert_eq!(alias_out, "CIRCLE 25");
    assert_eq!(state.active_tool, Some(CadIcon::Circle));
    assert_eq!(
        state.drafting_command_log.len(),
        DraftingCommand::ALL.len() + 1
    );

    let err = state.dispatch_drafting_command("UNKNOWN_CMD");
    assert!(err.is_err());
    Ok(())
}

#[test]
fn maker_shape_bin_and_actions_append_undoable_cst_features() -> Result<(), AppError> {
    let mut state = StudioState::default();
    state.set_profile(WorkspaceProfile::Maker);
    let initial_text = state.history.doc.to_text();

    let box_id = state.append_maker_shape(MakerShapeKind::Box)?;
    assert!(state.history.doc.to_text().contains("box"));
    assert_eq!(state.features.last().map(|f| f.id), Some(box_id.0));
    assert!(state.last_eval.is_some());

    assert!(state.toggle_active_body_hole_role()?);
    assert!(state.history.doc.to_text().contains("hole"));

    let _grp = state.group_maker_selection()?;
    assert!(state.history.doc.to_text().contains("group"));

    let _align = state.align_maker_selection()?;
    assert!(state.history.doc.to_text().contains("align"));

    let _drop = state.drop_to_workplane()?;
    assert!(state.history.doc.to_text().contains("drop_to_workplane"));

    // Undo all 5 edits back to initial CST text
    for _ in 0..5 {
        assert!(state.undo()?);
    }
    assert_eq!(state.history.doc.to_text(), initial_text);
    Ok(())
}

#[test]
fn live_param_edit_undo_redo_updates_brep_volume_and_hits_cache_store() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let initial_stats = state.evaluate_and_sync_scene()?;
    assert!(initial_stats.cache_misses > 0);
    assert!(state.last_regen_ms.is_some());

    let initial_eye = state.scene.camera.eye;
    let (vol_before, _, _) = compute_scene_mass_props(&state.scene);
    // 80 mm * 40 mm * 16 mm = 51.2 cm³.
    assert!(
        (vol_before - 51.2).abs() < 0.5,
        "expected ~51.2 cm³, got {vol_before}"
    );
    let (_, bmax_before) = state
        .scene
        .bounding_box()
        .ok_or_else(|| AppError::Render("missing bbox before edit".to_string()))?;
    assert!((bmax_before[0] - 80.0).abs() < 1e-3);

    // Edit width -> 120 mm: volume becomes 120 * 40 * 16 = 76.8 cm³, camera stays preserved.
    state.apply_param_edit("width", "120 mm")?;
    assert_eq!(state.scene.camera.eye, initial_eye);
    let (vol_after, _, _) = compute_scene_mass_props(&state.scene);
    assert!(
        (vol_after - 76.8).abs() < 0.5,
        "expected ~76.8 cm³, got {vol_after}"
    );
    let (_, bmax_after) = state
        .scene
        .bounding_box()
        .ok_or_else(|| AppError::Render("missing bbox after edit".to_string()))?;
    assert!((bmax_after[0] - 120.0).abs() < 1e-3);

    // Undo restores exact previous volume and hits ModelStore checkpoint cache.
    assert!(state.undo()?);
    let (vol_undo, _, _) = compute_scene_mass_props(&state.scene);
    assert!(
        (vol_undo - vol_before).abs() < 1e-3,
        "undo volume {vol_undo} != {vol_before}"
    );
    let undo_hits = state.last_cache_stats.as_ref().map_or(0, |s| s.cache_hits);
    assert!(
        undo_hits > 0,
        "expected ModelStore cache hit on undo, got {undo_hits}"
    );

    // Redo reapplies edited volume and hits ModelStore checkpoint cache.
    assert!(state.redo()?);
    let (vol_redo, _, _) = compute_scene_mass_props(&state.scene);
    assert!(
        (vol_redo - vol_after).abs() < 1e-3,
        "redo volume {vol_redo} != {vol_after}"
    );
    let redo_hits = state.last_cache_stats.as_ref().map_or(0, |s| s.cache_hits);
    assert!(
        redo_hits > 0,
        "expected ModelStore cache hit on redo, got {redo_hits}"
    );
    Ok(())
}

#[test]
fn paper_space_sheet_tabs_add_and_select_cleanly() {
    let mut state = StudioState::default();
    state.set_workspace(WorkspaceMode::Drawing);
    assert!(!state.is_drafting_bar_visible());
    assert_eq!(state.active_sheet_name(), "Sheet 1");

    state.select_paper_sheet(1);
    assert_eq!(state.active_sheet_name(), "Sheet 2");

    let idx = state.add_paper_sheet();
    assert_eq!(idx, 2);
    assert_eq!(state.active_sheet_name(), "Sheet 3");
}

#[test]
fn toolbar_actions_sketch_assembly_drawing_sheetmetal_inspect_and_sim_execute_real_ops()
-> Result<(), AppError> {
    use crate::components::tool_strip::execute_toolbar_action;

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;

    // Sketch toolbar actions enter interactive draw mode and commit segments via canvas clicks
    state.set_workspace(WorkspaceMode::Sketch);
    state.scene.camera.projection = ProjectionMode::Orthographic;
    state.snap_view(StandardView::Top);
    execute_toolbar_action(&mut state, "Line", CadIcon::Line)?;
    assert!(state.sketch_pointer_down(320.0, 260.0));
    assert!(state.sketch_pointer_down(480.0, 260.0));
    execute_toolbar_action(&mut state, "Rect", CadIcon::Rectangle)?;
    assert!(state.sketch_pointer_down(340.0, 300.0));
    assert!(state.sketch_pointer_down(500.0, 420.0));
    execute_toolbar_action(&mut state, "Circle", CadIcon::Circle)?;
    assert!(state.sketch_pointer_down(620.0, 320.0));
    assert!(state.sketch_pointer_down(700.0, 320.0));
    execute_toolbar_action(&mut state, "Arc", CadIcon::Arc)?;
    assert!(state.sketch_pointer_down(760.0, 320.0));
    assert!(state.sketch_pointer_down(820.0, 320.0));
    execute_toolbar_action(&mut state, "Dimension", CadIcon::Measure)?;
    execute_toolbar_action(&mut state, "Constraint", CadIcon::Constraint)?;
    let (sk, _) = state
        .active_sketch
        .as_ref()
        .ok_or_else(|| AppError::Render("missing active_sketch".to_string()))?;
    assert!(sk.segments.len() >= 7);
    assert!(!sk.constraints.is_empty());
    assert!(state.sketch_dof_label.contains("Sketch DOF"));

    // Assembly toolbar actions: Insert, Mate, Interference, Explode (setup-first then Apply)
    state.set_workspace(WorkspaceMode::Assembly);
    let before_bodies = state.scene.bodies.len();
    execute_toolbar_action(&mut state, "Insert Part", CadIcon::Assembly)?;
    assert_eq!(state.scene.bodies.len(), before_bodies);
    assert!(matches!(
        &state.inspector,
        InspectorPanel::ToolSetup(ts) if ts.kind == ToolSetupKind::AssemblyInsert
    ));
    state.apply_tool_setup()?;
    assert!(state.scene.bodies.len() > before_bodies);

    execute_toolbar_action(&mut state, "Mate", CadIcon::Constraint)?;
    assert!(matches!(
        &state.inspector,
        InspectorPanel::ToolSetup(ts) if ts.kind == ToolSetupKind::AssemblyMate
    ));
    state.apply_tool_setup()?;
    assert!(state.sketch_dof_label.contains("Mate solved"));
    let report = state.assembly_check_interference()?;
    assert!(state.sketch_dof_label.contains("Interference:"));
    assert_eq!(report.interferences.len(), 0);
    let (_, bmax_before_explode) = state
        .scene
        .bounding_box()
        .ok_or_else(|| AppError::Render("missing bbox before explode".to_string()))?;
    execute_toolbar_action(&mut state, "Explode", CadIcon::MoveFace)?;
    assert_eq!(state.inspector, InspectorPanel::ExplodedView);
    assert_eq!(state.active_tool, Some(CadIcon::MoveFace));
    assert!(!state.exploded_view);
    assert!(state.toggle_exploded_view());
    assert!(state.exploded_view);
    let (_, bmax_after_explode) = state
        .scene
        .bounding_box()
        .ok_or_else(|| AppError::Render("missing bbox after explode".to_string()))?;
    assert!(bmax_after_explode[0] > bmax_before_explode[0] + 1.0);
    assert!(!state.toggle_exploded_view());
    assert!(!state.exploded_view);

    // Drawing toolbar actions rebuild live DrawingSheetRender via project_view
    state.set_workspace(WorkspaceMode::Drawing);
    execute_toolbar_action(&mut state, "Base View", CadIcon::Drawing)?;
    let sheet = state
        .scene
        .drawing_sheet
        .as_ref()
        .ok_or_else(|| AppError::Render("missing drawing_sheet".to_string()))?;
    assert_eq!(sheet.views.len(), 4);
    assert!(sheet.views.iter().all(|v| !v.visible_segments.is_empty()));

    // Inspect toolbar actions: Measure, Section, DFM
    state.set_workspace(WorkspaceMode::Inspect);
    execute_toolbar_action(&mut state, "Measure", CadIcon::Measure)?;
    assert!(!state.active_measures.is_empty());
    execute_toolbar_action(&mut state, "Section", CadIcon::Section)?;
    assert!(!state.scene.section.planes.is_empty());
    execute_toolbar_action(&mut state, "Section", CadIcon::Section)?;
    assert!(state.scene.section.planes.is_empty());
    let dfm = state.run_live_dfm()?;
    assert!(dfm.faces_checked >= 6);
    assert!(state.sketch_dof_label.contains("DFM"));

    // SheetMetal toolbar actions: Base Flange, Edge Flange, Unfold (setup-first then Apply)
    state.set_workspace(WorkspaceMode::SheetMetal);
    execute_toolbar_action(&mut state, "Base Flange", CadIcon::SheetMetal)?;
    assert!(matches!(
        &state.inspector,
        InspectorPanel::ToolSetup(ts) if ts.kind == ToolSetupKind::SheetBaseFlange
    ));
    state.apply_tool_setup()?;
    execute_toolbar_action(&mut state, "Edge Flange", CadIcon::Fillet)?;
    assert!(matches!(
        &state.inspector,
        InspectorPanel::ToolSetup(ts) if ts.kind == ToolSetupKind::SheetEdgeFlange
    ));
    state.apply_tool_setup()?;
    let flat = state.sheet_unfold_flat_pattern()?;
    assert!(flat.bounding_rect_mm[0] > 0.0 && flat.bounding_rect_mm[1] > 0.0);
    assert_eq!(flat.bend_lines.len(), 1);

    // Drafting2d toolbar actions: Layers, Block, XREF
    state.set_profile(WorkspaceProfile::Drafting2d);
    let before_layers = state.drafting_layers.len();
    execute_toolbar_action(&mut state, "Layers", CadIcon::Layers)?;
    assert_eq!(state.drafting_layers.len(), before_layers + 1);
    execute_toolbar_action(&mut state, "Block", CadIcon::Folder)?;
    assert_eq!(state.drafting_blocks.len(), 1);
    execute_toolbar_action(&mut state, "XREF", CadIcon::Diff)?;
    assert_eq!(state.drafting_xrefs.len(), 1);

    Ok(())
}

#[test]
fn palette_execution_drafting_commands_and_active_config_cycling_mutate_live_brep()
-> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;

    // Ctrl+K palette execution opens FeatureBuilder without silent geometry mutation
    state.toggle_command_palette();
    state.filter_command_palette("extrude");
    let before_palette_feats = state.history.doc.features().len();
    let executed = state.execute_palette_command("Extrude Boss")?;
    assert_eq!(executed, "Extrude Boss");
    assert!(state.command_palette.is_none());
    assert_eq!(state.history.doc.features().len(), before_palette_feats);
    assert!(matches!(
        &state.inspector,
        InspectorPanel::FeatureBuilder(fb) if fb.kind == FeatureBuilderKind::Extrude
    ));

    // dispatch_drafting_command for 3D commands (HOLE, FILLET, UNDO, REDO)
    let before_feats = state.history.doc.features().len();
    assert_eq!(state.dispatch_drafting_command("HOLE 6")?, "HOLE 6");
    assert_eq!(state.history.doc.features().len(), before_feats + 1);
    assert_eq!(state.dispatch_drafting_command("FILLET 1.5")?, "FILLET 1.5");
    assert_eq!(state.history.doc.features().len(), before_feats + 2);
    assert_eq!(state.dispatch_drafting_command("UNDO")?, "UNDO");
    assert_eq!(state.history.doc.features().len(), before_feats + 1);
    assert_eq!(state.dispatch_drafting_command("REDO")?, "REDO");
    assert_eq!(state.history.doc.features().len(), before_feats + 2);

    // active_config cycling updates evaluated B-Rep volume cleanly
    let mut cfg_state = StudioState::default();
    let _ = cfg_state.evaluate_and_sync_scene()?;
    let (vol_std, _, _) = compute_scene_mass_props(&cfg_state.scene);
    assert_eq!(cfg_state.active_config, "Standard");

    let cfg_heavy = cfg_state.cycle_active_config()?;
    assert_eq!(cfg_heavy, "Heavy-Duty");
    let (vol_heavy, _, _) = compute_scene_mass_props(&cfg_state.scene);
    assert!(
        vol_heavy > vol_std * 1.3,
        "expected Heavy-Duty config volume ({vol_heavy}) > Standard ({vol_std})"
    );

    let cfg_light = cfg_state.cycle_active_config()?;
    assert_eq!(cfg_light, "Lightweight");
    let (vol_light, _, _) = compute_scene_mass_props(&cfg_state.scene);
    assert!(
        vol_light < vol_std * 0.8,
        "expected Lightweight config volume ({vol_light}) < Standard ({vol_std})"
    );

    let cfg_back = cfg_state.cycle_active_config()?;
    assert_eq!(cfg_back, "Standard");
    let (vol_back, _, _) = compute_scene_mass_props(&cfg_state.scene);
    assert!(
        (vol_back - vol_std).abs() < 0.1,
        "expected cycling back to Standard to restore volume ({vol_back} vs {vol_std})"
    );
    Ok(())
}

#[test]
fn gizmo_drag_preview_esc_abort_zero_mutation_and_single_ctrl_z_revert() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    let base_hash = state.history.doc.content_hash();
    let base_undo_len = state.history.undo_stack.undo_len();
    let (base_vol, _, _) = compute_scene_mass_props(&state.scene);

    // Start Push/Pull drag, preview live delta, then abort with Esc (dismiss_overlays).
    state.start_gizmo_drag_for_handle(1, GizmoKind::PushPullArrow, [400.0, 400.0]);
    assert!(state.active_gizmo_drag.is_some());
    assert!(state.dim_hud.is_some());
    state.update_gizmo_drag(400.0, 320.0);
    assert!(
        state
            .active_gizmo_drag
            .as_ref()
            .is_some_and(|d| d.current_delta_mm > 1.0)
    );
    state.dismiss_overlays();
    assert!(state.active_gizmo_drag.is_none());
    assert_eq!(state.history.doc.content_hash(), base_hash);
    assert_eq!(state.history.undo_stack.undo_len(), base_undo_len);

    // Now drag again and commit -> single atomic CST patch, reverted in 1 Ctrl+Z.
    state.start_gizmo_drag_for_handle(1, GizmoKind::PushPullArrow, [400.0, 400.0]);
    state.update_gizmo_drag(400.0, 300.0);
    let committed = state.commit_gizmo_drag()?;
    assert!(committed);
    assert_ne!(state.history.doc.content_hash(), base_hash);
    assert_eq!(state.history.undo_stack.undo_len(), base_undo_len + 1);
    let (grown_vol, _, _) = compute_scene_mass_props(&state.scene);
    assert!(grown_vol > base_vol * 1.05);

    // Single undo reverts the full drag cleanly.
    assert!(state.undo()?);
    assert_eq!(state.history.doc.content_hash(), base_hash);
    let (reverted_vol, _, _) = compute_scene_mass_props(&state.scene);
    assert!((reverted_vol - base_vol).abs() < 0.1);
    Ok(())
}

#[test]
fn family_table_resolve_config_switching_and_cst_diff_use_real_baseline() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    let (std_vol, _, _) = compute_scene_mass_props(&state.scene);

    let heavy = state.apply_config("Heavy-Duty")?;
    assert_eq!(heavy, "Heavy-Duty");
    assert_eq!(state.active_config_id, Some(ConfigId(2)));
    let (heavy_vol, _, _) = compute_scene_mass_props(&state.scene);
    assert!(heavy_vol > std_vol * 1.4);

    // Verify real calibr::ai::diff_documents baseline delta (not hardcoded 51.2).
    state.apply_param_edit("width", "100 mm")?;
    state.open_cst_diff_inspector();
    match &state.inspector {
        InspectorPanel::CstDiff {
            volume_delta_mm3,
            mass_delta_g,
            ..
        } => {
            assert!(
                *volume_delta_mm3 > 1000.0,
                "expected positive real volume delta, got {volume_delta_mm3}"
            );
            assert!(
                *mass_delta_g > 1.0,
                "expected positive real mass delta, got {mass_delta_g}"
            );
        }
        other => {
            return Err(AppError::Render(format!(
                "expected InspectorPanel::CstDiff, got {other:?}"
            )));
        }
    }
    Ok(())
}

#[test]
fn assembly_add_mate_commits_solved_se3_poses_into_scene_bodies() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    let _ = state.assembly_insert_part()?;
    assert_eq!(state.scene.bodies.len(), 2);

    let b2_before = state
        .scene
        .bodies
        .get(&BodyId(2))
        .and_then(|b| mesh_aabb(&b.mesh.welded_positions))
        .ok_or_else(|| AppError::Render("missing Body 2 bbox before mate".to_string()))?;
    // Inserted part starts with a +15 mm gap from Body 1's max X (80 -> 95 mm).
    assert!(b2_before.0[0] > 90.0);

    state.assembly_add_mate()?;
    let b2_after = state
        .scene
        .bodies
        .get(&BodyId(2))
        .and_then(|b| mesh_aabb(&b.mesh.welded_positions))
        .ok_or_else(|| AppError::Render("missing Body 2 bbox after mate".to_string()))?;
    assert!(
        (b2_after.0[0] - 80.0).abs() < 1.0,
        "expected mated Body 2 min X to move flush to 80.0 mm, got {}",
        b2_after.0[0]
    );
    Ok(())
}

#[test]
fn toggle_body_expanded_and_feature_body_id_mapping() -> Result<(), AppError> {
    let mut state = StudioState::default();
    assert!(state.collapsed_bodies.is_empty());

    let _ = state.evaluate_and_sync_scene()?;
    assert!(!state.features.is_empty());
    assert!(
        state.features.iter().all(|f| f.body_id.is_some()),
        "evaluated CST features should map to their owning body_id"
    );
    let first_body_id = state
        .features
        .first()
        .and_then(|f| f.body_id)
        .ok_or_else(|| AppError::Render("missing owning body_id".to_string()))?;

    state.toggle_body_expanded(first_body_id);
    assert!(state.collapsed_bodies.contains(&first_body_id));

    state.toggle_body_expanded(first_body_id);
    assert!(!state.collapsed_bodies.contains(&first_body_id));
    Ok(())
}

#[test]
fn exploded_view_panel_auto_explode_slider_manual_and_gizmo() -> Result<(), AppError> {
    let shots = crate::scenes::all_shots()?;
    let asm = shots
        .into_iter()
        .find(|s| s.id == "A10_dark_assembly")
        .ok_or_else(|| AppError::Render("missing A10_dark_assembly".to_string()))?;
    let mut state = asm.state;
    assert_eq!(state.scene.bodies.len(), 5);

    let initial_centroids: BTreeMap<BodyId, [f64; 3]> = state
        .scene
        .bodies
        .keys()
        .map(|&bid| (bid, state.scene_body_centroid(bid)))
        .collect();

    // 1. Clicking Explode opens the Inspector panel without auto-exploding or showing a 2D triad.
    state.open_explode_panel();
    assert_eq!(state.inspector, InspectorPanel::ExplodedView);
    assert_eq!(state.active_tool, Some(CadIcon::MoveFace));
    assert!(!state.exploded_view);
    assert!((state.explode_factor - 0.0).abs() < 1e-9);
    assert!(state.exploded_offsets.is_empty());
    assert!(state.world_triad_anchor.is_none());
    assert_eq!(state.active_gizmo_handles.len(), 3);

    // 2. Auto Explode computes zero-overlap bounding-box-aware spacing.
    state.auto_explode_assembly();
    assert!(state.exploded_view);
    assert!((state.explode_factor - 1.0).abs() < 1e-9);
    assert_eq!(state.explode_steps.len(), 4);
    assert!(state.world_callouts.is_empty());
    assert!(state.colored_callouts.is_empty());
    assert!(state.world_triad_anchor.is_none());
    assert_eq!(state.witness_lines.len(), 4);

    // Anchor body stays fixed; fasteners lift along +Z >= 56 mm; all 5 AABBs are strictly disjoint.
    let aabbs: Vec<(BodyId, [f64; 3], [f64; 3])> = state
        .scene
        .bodies
        .iter()
        .map(|(&bid, b)| {
            let (mn, mx) = mesh_aabb(&b.mesh.welded_positions).unwrap_or(([0.0; 3], [0.0; 3]));
            (bid, mn, mx)
        })
        .collect();
    for i in 0..aabbs.len() {
        for j in (i + 1)..aabbs.len() {
            let (_, mn_a, mx_a) = aabbs[i];
            let (_, mn_b, mx_b) = aabbs[j];
            let sep_x = mx_a[0] <= mn_b[0] - 1.0 || mx_b[0] <= mn_a[0] - 1.0;
            let sep_y = mx_a[1] <= mn_b[1] - 1.0 || mx_b[1] <= mn_a[1] - 1.0;
            let sep_z = mx_a[2] <= mn_b[2] - 1.0 || mx_b[2] <= mn_a[2] - 1.0;
            assert!(
                sep_x || sep_y || sep_z,
                "bodies {:?} and {:?} AABBs must not overlap after auto_explode_assembly",
                aabbs[i].0,
                aabbs[j].0
            );
        }
    }
    for step in &state.explode_steps {
        let is_fastener = state
            .scene
            .bodies
            .get(&BodyId(step.body_id))
            .is_some_and(|b| b.is_fastener);
        if is_fastener {
            assert!((step.axis[2] - 1.0).abs() < 1e-6);
            assert!(step.distance_mm >= 56.0);
        }
    }

    // 3. Slider at 50% scales all offsets smoothly to half.
    let full_offset_b2 = state
        .exploded_offsets
        .get(&BodyId(2))
        .copied()
        .ok_or_else(|| AppError::Render("missing offset for body 2".to_string()))?;
    state.set_explode_factor(0.5);
    assert!(state.exploded_view);
    assert!((state.explode_factor - 0.5).abs() < 1e-9);
    let half_offset_b2 = state
        .exploded_offsets
        .get(&BodyId(2))
        .copied()
        .ok_or_else(|| AppError::Render("missing half offset for body 2".to_string()))?;
    for axis_i in 0..3 {
        assert!((half_offset_b2[axis_i] - full_offset_b2[axis_i] * 0.5).abs() < 1e-6);
    }

    // 4. Collapse returns bodies to exact assembled centroids and clears trail lines while keeping steps.
    state.collapse_exploded_view();
    assert!(!state.exploded_view);
    assert!((state.explode_factor - 0.0).abs() < 1e-9);
    assert!(state.witness_lines.is_empty());
    assert_eq!(state.explode_steps.len(), 4);
    for (&bid, &orig) in &initial_centroids {
        let cur = state.scene_body_centroid(bid);
        assert!((cur[0] - orig[0]).abs() < 1e-6);
        assert!((cur[1] - orig[1]).abs() < 1e-6);
        assert!((cur[2] - orig[2]).abs() < 1e-6);
    }

    // 5. Multi-axis manual step adds a second step on +Y without overwriting body 2's auto-exploded axis,
    //    and delete refreshes draft + gizmos.
    let orig_b2_step = state
        .explode_steps
        .iter()
        .find(|s| s.body_id == 2)
        .cloned()
        .ok_or_else(|| AppError::Render("missing auto step for body 2".to_string()))?;
    let extra_axis = if orig_b2_step.axis[1].abs() < 0.5 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let extra_axis_idx = explode_axis_index(extra_axis);
    let before_add = state.explode_steps.len();
    state.add_or_update_explode_step(2, extra_axis, 35.0);
    assert!(state.exploded_view);
    assert_eq!(state.explode_steps.len(), before_add + 1);
    let step_b2_extra = state
        .explode_steps
        .iter()
        .find(|s| s.body_id == 2 && explode_axis_index(s.axis) == extra_axis_idx)
        .cloned()
        .ok_or_else(|| AppError::Render("missing added axis step for body 2".to_string()))?;
    assert!((step_b2_extra.distance_mm - 35.0).abs() < 1e-6);
    let step_b2_orig = state
        .explode_steps
        .iter()
        .find(|s| s.id == orig_b2_step.id)
        .cloned()
        .ok_or_else(|| {
            AppError::Render("missing preserved original step for body 2".to_string())
        })?;
    state.delete_explode_step(step_b2_extra.id);
    state.delete_explode_step(step_b2_orig.id);
    assert!(!state.exploded_offsets.contains_key(&BodyId(2)));
    assert_eq!(state.active_gizmo_handles.len(), 3);
    if let Some(sel_id) = state.explode_selected_step {
        let sel_step = state
            .explode_steps
            .iter()
            .find(|s| s.id == sel_id)
            .ok_or_else(|| AppError::Render("missing selected step after delete".to_string()))?;
        assert_eq!(state.explode_draft_body_id, Some(sel_step.body_id));
        assert_eq!(
            state.explode_draft_distance_text,
            format!("{:.1}", sel_step.distance_mm)
        );
    }

    // 6. 3D Gizmo drag while ExplodedView panel is open updates step live and commits cleanly.
    state.select_explode_body(2);
    state.start_gizmo_drag_for_handle(10, GizmoKind::TranslateAxisX, [200.0, 200.0]);
    state.update_gizmo_drag(260.0, 200.0);
    assert!(state.explode_steps.iter().any(|s| s.body_id == 2));
    assert!(state.commit_gizmo_drag()?);
    assert!(state.exploded_offsets.contains_key(&BodyId(2)));
    Ok(())
}

#[test]
fn exploded_view_close_workspace_rebuild_drift_and_cancel() -> Result<(), AppError> {
    let shots = crate::scenes::all_shots()?;
    let asm = shots
        .into_iter()
        .find(|s| s.id == "A10_dark_assembly")
        .ok_or_else(|| AppError::Render("missing A10_dark_assembly".to_string()))?;
    let mut state = asm.state;

    // Capture exact initial vertex positions and attach synthetic scalar/diff metadata on body 2.
    let orig_b2_positions = state
        .scene
        .bodies
        .get(&BodyId(2))
        .ok_or_else(|| AppError::Render("missing body 2".to_string()))?
        .mesh
        .welded_positions
        .clone();
    if let Some(b2) = state.scene.bodies.get_mut(&BodyId(2)) {
        b2.vertex_scalars = Some(vec![42.0_f32; b2.mesh.welded_positions.len()]);
        b2.diff_tag = calibr::view::DiffTag::Modified;
    }

    // 1. Repeated 0.0 <-> 1.0 cycling has zero float drift and preserves body metadata.
    state.open_explode_panel();
    state.auto_explode_assembly();
    for _ in 0..8 {
        state.set_explode_factor(0.37);
        state.set_explode_factor(1.0);
        state.set_explode_factor(0.0);
    }
    let b2_after = state
        .scene
        .bodies
        .get(&BodyId(2))
        .ok_or_else(|| AppError::Render("missing body 2 after cycling".to_string()))?;
    assert_eq!(b2_after.mesh.welded_positions, orig_b2_positions);
    assert!(b2_after.vertex_scalars.is_some());
    assert_eq!(b2_after.diff_tag, calibr::view::DiffTag::Modified);

    // 2. Dragging gizmo from collapsed state (factor == 0) does NOT snap other collapsed steps open,
    //    and Esc restores pre-drag steps and draft fields cleanly.
    assert!(!state.exploded_view);
    assert_eq!(state.explode_steps.len(), 4);
    state.select_explode_body(2);
    let pre_draft_axis = state.explode_draft_axis.clone();
    let pre_draft_text = state.explode_draft_distance_text.clone();
    state.start_gizmo_drag_for_handle(11, GizmoKind::TranslateAxisY, [200.0, 200.0]);
    state.update_gizmo_drag(200.0, 140.0);
    assert_eq!(state.exploded_offsets.len(), 1);
    assert!(state.exploded_offsets.contains_key(&BodyId(2)));
    assert!(state.cancel_gizmo_drag());
    assert!(!state.exploded_view);
    assert_eq!(state.explode_steps.len(), 4);
    assert_eq!(state.explode_draft_axis, pre_draft_axis);
    assert_eq!(state.explode_draft_distance_text, pre_draft_text);

    // 3. commit_dim_hud in ExplodedView routes "distance" to add_or_update_explode_step.
    state.dim_hud = Some(DimHudState {
        title: "Explode Step".to_string(),
        fields: vec![("distance".to_string(), "55.0 mm (+Z)".to_string())],
        active_idx: 0,
    });
    state.commit_dim_hud();
    assert!(
        state
            .explode_steps
            .iter()
            .any(|s| s.body_id == 2 && s.axis[2] > 0.5 && (s.distance_mm - 55.0).abs() < 1e-6)
    );

    // 4. close_explode_panel cleans up all exploded state, gizmos, trail lines, and focus guard.
    state.text_input_focused = true;
    state.close_explode_panel();
    assert!(!state.exploded_view);
    assert!(state.exploded_offsets.is_empty());
    assert!(state.world_triad_anchor.is_none());
    assert!(state.active_gizmo_handles.is_empty());
    assert!(state.active_gizmo_drag.is_none());
    assert!(state.witness_lines.is_empty());
    assert_eq!(state.inspector, InspectorPanel::Hidden);
    assert!(state.active_tool.is_none());
    assert!(!state.text_input_focused);

    // 5. Leaving Assembly workspace cleans up ExplodedView automatically.
    state.workspace = WorkspaceMode::Assembly;
    state.open_explode_panel();
    state.auto_explode_assembly();
    assert!(state.exploded_view);
    state.set_workspace(WorkspaceMode::Part);
    assert!(!state.exploded_view);
    assert_eq!(state.inspector, InspectorPanel::Hidden);
    assert!(state.active_gizmo_handles.is_empty());
    assert!(state.witness_lines.is_empty());

    // 6. CST rebuild via evaluate_and_sync_scene while exploded has zero negative double-unexplosion drift.
    let mut cst_state = StudioState::default();
    let _ = cst_state.evaluate_and_sync_scene()?;
    let bid = *cst_state
        .scene
        .bodies
        .keys()
        .next()
        .ok_or_else(|| AppError::Render("missing CST body".to_string()))?;
    let base_centroid = cst_state.scene_body_centroid(bid);
    cst_state.open_explode_panel();
    cst_state.add_or_update_explode_step(bid.0, [1.0, 0.0, 0.0], 40.0);
    let exploded_centroid = cst_state.scene_body_centroid(bid);
    assert!((exploded_centroid[0] - (base_centroid[0] + 40.0)).abs() < 1e-6);
    cst_state.last_eval_digest = None;
    let _ = cst_state.evaluate_and_sync_scene()?;
    let rebuilt_centroid = cst_state.scene_body_centroid(bid);
    assert!((rebuilt_centroid[0] - (base_centroid[0] + 40.0)).abs() < 1e-6);
    cst_state.collapse_exploded_view();
    let collapsed_centroid = cst_state.scene_body_centroid(bid);
    assert!((collapsed_centroid[0] - base_centroid[0]).abs() < 1e-6);
    assert!((collapsed_centroid[1] - base_centroid[1]).abs() < 1e-6);
    assert!((collapsed_centroid[2] - base_centroid[2]).abs() < 1e-6);
    Ok(())
}

#[test]
fn direct_workspace_profile_defaults_palette_and_move_face_gizmo_patch() -> Result<(), AppError> {
    assert_eq!(WorkspaceProfile::Direct.label(), "Direct");
    assert_eq!(
        WorkspaceProfile::Direct.default_nav_preset(),
        NavPreset::RightDrag
    );
    assert_eq!(WorkspaceProfile::ALL.len(), 6);
    assert!(WorkspaceProfile::ALL.contains(&WorkspaceProfile::Direct));

    let palette = palette_items_for_profile(WorkspaceProfile::Direct);
    assert!(!palette.is_empty());
    assert!(palette.iter().any(|(l, k, _)| l == "Extrude" && k == "E"));
    assert!(
        palette
            .iter()
            .any(|(l, k, _)| l == "Bevel / Fillet" && k == "B")
    );
    assert!(
        palette
            .iter()
            .any(|(l, k, _)| l == "Knife Imprint" && k == "K")
    );
    assert!(
        palette
            .iter()
            .any(|(l, k, _)| l == "Delete Face + Heal" && k == "X")
    );

    let mut state = StudioState::default();
    state.set_profile(WorkspaceProfile::Direct);
    assert_eq!(state.active_profile, WorkspaceProfile::Direct);
    // NavPreset remains decoupled from WorkspaceProfile switches.
    assert_eq!(state.nav_preset, NavPreset::Calibr);

    let _ = state.evaluate_and_sync_scene()?;
    let (bid, fid) = {
        let (&bid, body) = state
            .scene
            .bodies
            .iter()
            .next()
            .ok_or_else(|| AppError::Render("missing evaluated body".to_string()))?;
        let fid = body
            .mesh
            .triangle_faces
            .iter()
            .copied()
            .find(|&f| state.resolve_face_ptn_anchor(bid, f).is_some())
            .ok_or_else(|| AppError::Render("missing PTN face anchor".to_string()))?;
        (bid, fid)
    };
    state.scene.selection.selected_faces.insert((bid, fid));
    state.start_gizmo_drag_for_handle(10, GizmoKind::TranslateAxisX, [200.0, 200.0]);
    if let Some(ref mut drag) = state.active_gizmo_drag {
        drag.current_delta_mm = 6.5;
    }
    let drag = state
        .active_gizmo_drag
        .clone()
        .ok_or_else(|| AppError::Render("missing active gizmo drag".to_string()))?;
    let (patch, label) = state
        .build_gizmo_patch(&drag)
        .ok_or_else(|| AppError::Render("build_gizmo_patch returned None".to_string()))?;
    assert!(label.contains("MoveFace"));
    match patch.ops.first() {
        Some(PatchOp::InsertFeature { feature, .. }) => {
            assert_eq!(feature.kind, "move_face");
            assert!(feature.params.contains_key("target"));
            assert_eq!(
                feature.params.get("delta").map(String::as_str),
                Some("[6.50 mm, 0.00 mm, 0.00 mm]")
            );
        }
        other => {
            return Err(AppError::Render(format!(
                "expected InsertFeature(move_face), got {other:?}"
            )));
        }
    }
    Ok(())
}

#[test]
fn sketch_ribbon_region_boolean_and_inline_unit_expressions() -> Result<(), AppError> {
    use crate::components::tool_strip::execute_toolbar_action;

    // 1. Inline unit and math+parameter expression evaluation (`"1in + 4.6mm"` -> `30.0 mm`).
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    assert!((state.eval_inline_length_mm("1in + 4.6mm")? - 30.0).abs() < 1e-9);
    assert!((state.eval_inline_length_mm("20mm + 1in / 2")? - 32.7).abs() < 1e-9);
    assert!((state.eval_inline_length_mm("width * 0.5")? - 40.0).abs() < 1e-9);

    // dispatch_drafting_command evaluates inline unit and param math expressions cleanly.
    state.set_workspace(WorkspaceMode::Sketch);
    let _ = state.dispatch_drafting_command("LINE 1in + 4.6mm")?;
    let _ = state.dispatch_drafting_command("CIRCLE width * 0.5")?;
    let (sk_cmd, _) = state
        .active_sketch
        .as_ref()
        .ok_or_else(|| AppError::Render("missing active_sketch after command".to_string()))?;
    let segs_cmd: Vec<_> = sk_cmd.segments.values().collect();
    let SketchSegmentKind::Line { start, end } = segs_cmd[0].kind else {
        return Err(AppError::Render(
            "expected line from LINE command".to_string(),
        ));
    };
    assert!(((end[0] - start[0]).hypot(end[1] - start[1]) - 30.0).abs() < 1e-9);
    let SketchSegmentKind::Circle { radius, .. } = segs_cmd[1].kind else {
        return Err(AppError::Render(
            "expected circle from CIRCLE command".to_string(),
        ));
    };
    assert!((radius - 40.0).abs() < 1e-9);

    // commit_dim_hud evaluates both parametric unit expressions and ExplodedView distances.
    state.dim_hud = Some(DimHudState {
        title: "Quick Dimensions".to_string(),
        fields: vec![("width".to_string(), "1in + 4.6mm".to_string())],
        active_idx: 0,
    });
    state.commit_dim_hud();
    let (_, bmax) = state
        .scene
        .bounding_box()
        .ok_or_else(|| AppError::Render("missing bbox after dim_hud commit".to_string()))?;
    assert!((bmax[0] - 30.0).abs() < 1e-6);

    state.workspace = WorkspaceMode::Assembly;
    state.open_explode_panel();
    state.dim_hud = Some(DimHudState {
        title: "Explode Step".to_string(),
        fields: vec![("distance".to_string(), "1in + 4.6mm (+Z)".to_string())],
        active_idx: 0,
    });
    state.commit_dim_hud();
    assert!(
        state
            .explode_steps
            .iter()
            .any(|s| (s.distance_mm - 30.0).abs() < 1e-6 && s.axis[2] > 0.5)
    );

    // 2. Sketch ribbon 1-click Region Union / Cut / Intersect actions.
    state.set_workspace(WorkspaceMode::Sketch);
    let mut sk = Sketch2d::xy();
    let add_rect =
        |sketch: &mut Sketch2d, x0: f64, y0: f64, w: f64, h: f64| -> Result<(), AppError> {
            sketch.add_line([x0, y0], [x0 + w, y0], false, false)?;
            sketch.add_line([x0 + w, y0], [x0 + w, y0 + h], false, false)?;
            sketch.add_line([x0 + w, y0 + h], [x0, y0 + h], false, false)?;
            sketch.add_line([x0, y0 + h], [x0, y0], false, false)?;
            Ok(())
        };
    // Two edge-touching 20x20 squares -> Region Union merges into a single 40x20 rectangle (800 mm^2).
    add_rect(&mut sk, 0.0, 0.0, 20.0, 20.0)?;
    add_rect(&mut sk, 20.0, 0.0, 20.0, 20.0)?;
    state.active_sketch = Some((sk, IconCullConfig::default()));

    execute_toolbar_action(&mut state, "Region Union", CadIcon::Extrude)?;
    let (sk_after_union, _) = state
        .active_sketch
        .as_ref()
        .ok_or_else(|| AppError::Render("missing sketch after Region Union".to_string()))?;
    let union_profiles = extract_profiles(sk_after_union)?;
    assert_eq!(union_profiles.len(), 1);
    assert!((union_profiles[0].area - 800.0).abs() < 1e-6);
    assert!(state.sketch_dof_label.contains("Sketch Region Union"));

    // Second region cut: keep primary [0..40]x[0..20] and cut away disjoint [50..60]x[0..10] -> Region Cut.
    if let Some((ref mut s, _)) = state.active_sketch {
        add_rect(s, 50.0, 0.0, 10.0, 10.0)?;
    }
    execute_toolbar_action(&mut state, "Region Cut", CadIcon::CutExtrude)?;
    let (sk_after_cut, _) = state
        .active_sketch
        .as_ref()
        .ok_or_else(|| AppError::Render("missing sketch after Region Cut".to_string()))?;
    let cut_profiles = extract_profiles(sk_after_cut)?;
    assert_eq!(cut_profiles.len(), 1);
    assert!((cut_profiles[0].area - 800.0).abs() < 1e-6);
    assert!(state.sketch_dof_label.contains("Sketch Region Cut"));

    // Region Intersect on two disjoint rectangles yields 0 resulting profiles and clear feedback.
    let mut sk_disjoint = Sketch2d::xy();
    add_rect(&mut sk_disjoint, 0.0, 0.0, 10.0, 10.0)?;
    add_rect(&mut sk_disjoint, 30.0, 0.0, 10.0, 10.0)?;
    state.active_sketch = Some((sk_disjoint, IconCullConfig::default()));
    execute_toolbar_action(&mut state, "Region Intersect", CadIcon::Diff)?;
    assert!(
        state
            .sketch_dof_label
            .contains("Sketch Region Intersect: 0 profile(s)")
    );
    Ok(())
}

#[test]
fn toggle_isolate_body_preserves_hidden_bodies_and_isolates_instance() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let mut model = BrepModel::new();
    let make_box_mesh = |m: &mut BrepModel,
                         min: [f64; 3],
                         size: [f64; 3]|
     -> Result<cadr::brep::TessellatedMesh, AppError> {
        let s = m.make_box(min, size)?;
        Ok(m.tessellate_solid(s, TessellationLod::Fine)?)
    };
    let m1 = make_box_mesh(&mut model, [0.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
    let m2 = make_box_mesh(&mut model, [20.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
    let m3 = make_box_mesh(&mut model, [40.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;

    state
        .scene
        .add_mesh(BodyId(1), "Frame", m1, DisplayMaterial::aluminum(), false)?;
    state.scene.add_mesh(
        BodyId(2),
        "Arm",
        m2,
        DisplayMaterial::anodized_blue(),
        false,
    )?;
    state
        .scene
        .add_mesh(BodyId(3), "Cover", m3, DisplayMaterial::brass(), false)?;
    if let Some(cover) = state.scene.bodies.get_mut(&BodyId(3)) {
        cover.visible = false;
    }
    state.bodies = vec![
        BodyTreeRow {
            id: 1,
            label: "Frame".to_string(),
            is_open_surface: false,
            visible: true,
            color_hex: [180, 180, 180],
        },
        BodyTreeRow {
            id: 2,
            label: "Arm".to_string(),
            is_open_surface: false,
            visible: true,
            color_hex: [80, 120, 220],
        },
        BodyTreeRow {
            id: 3,
            label: "Cover".to_string(),
            is_open_surface: false,
            visible: false,
            color_hex: [200, 160, 60],
        },
    ];

    // Isolate Body 1 -> only Body 1 is visible.
    state.toggle_isolate_body(BodyId(1));
    assert_eq!(state.isolated_body, Some(BodyId(1)));
    assert!(state.scene.bodies[&BodyId(1)].visible);
    assert!(!state.scene.bodies[&BodyId(2)].visible);
    assert!(!state.scene.bodies[&BodyId(3)].visible);

    // Switch directly to isolating Instance 2 without losing pre-isolation hidden state of Body 3.
    state.isolate_assembly_instance(InstanceId(2));
    assert_eq!(state.isolated_body, Some(BodyId(2)));
    assert_eq!(state.isolated_instance, Some(InstanceId(2)));
    assert!(!state.scene.bodies[&BodyId(1)].visible);
    assert!(state.scene.bodies[&BodyId(2)].visible);
    assert!(!state.scene.bodies[&BodyId(3)].visible);

    // Exiting isolate restores Body 1 & 2 to visible and leaves Body 3 hidden.
    state.toggle_isolate_body(BodyId(2));
    assert_eq!(state.isolated_body, None);
    assert_eq!(state.isolated_instance, None);
    assert!(state.scene.bodies[&BodyId(1)].visible);
    assert!(state.scene.bodies[&BodyId(2)].visible);
    assert!(!state.scene.bodies[&BodyId(3)].visible);
    assert!(state.bodies[0].visible);
    assert!(state.bodies[1].visible);
    assert!(!state.bodies[2].visible);
    Ok(())
}

#[test]
fn step_kinematic_joint_rotates_and_resets_child_scene_body() -> Result<(), AppError> {
    use calibr::assembly::KinematicJointKind;
    use std::f64::consts::{FRAC_PI_2, PI};

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    let _ = state.assembly_insert_part()?;

    let body_ids: Vec<BodyId> = state.scene.bodies.keys().copied().collect();
    assert_eq!(body_ids.len(), 2);
    let parent_id = InstanceId(body_ids[0].0);
    let child_id = InstanceId(body_ids[1].0);

    let child_pose = state
        .assembly_instance_transforms
        .get(&body_ids[1])
        .copied()
        .unwrap_or_else(calibr::assembly::Se3::identity);
    let pivot_in_child = child_pose.inverse().apply_point([0.0, 0.0, 0.0]);

    state.assembly_joints.push(KinematicJoint {
        id: JointId(1),
        name: "PivotZ".to_string(),
        parent: parent_id,
        child: child_id,
        origin_local_mm: pivot_in_child,
        axis_local: [0.0, 0.0, 1.0],
        kind: KinematicJointKind::Revolute {
            lower: -PI,
            upper: PI,
            effort: 25.0,
            velocity: 4.0,
        },
    });

    let initial_centroid = state.scene_body_centroid(body_ids[1]);
    state.step_kinematic_joint(JointId(1), FRAC_PI_2)?;
    let rotated_centroid = state.scene_body_centroid(body_ids[1]);
    assert!(
        (rotated_centroid[0] + initial_centroid[1]).abs() < 1e-4
            && (rotated_centroid[1] - initial_centroid[0]).abs() < 1e-4
            && (rotated_centroid[2] - initial_centroid[2]).abs() < 1e-4,
        "expected +90 deg Z rotation: initial={initial_centroid:?}, rotated={rotated_centroid:?}"
    );

    // Stepping to 0.0 must restore the exact baseline centroid without drift.
    state.step_kinematic_joint(JointId(1), 0.0)?;
    let reset_centroid = state.scene_body_centroid(body_ids[1]);
    assert!(
        (reset_centroid[0] - initial_centroid[0]).abs() < 1e-4
            && (reset_centroid[1] - initial_centroid[1]).abs() < 1e-4
            && (reset_centroid[2] - initial_centroid[2]).abs() < 1e-4
    );
    Ok(())
}

#[test]
fn interactive_sketch_click_click_and_rubber_band_preview_lines() -> Result<(), AppError> {
    use crate::components::tool_strip::execute_toolbar_action;

    let mut state = StudioState::blank();
    state.scene.camera.projection = ProjectionMode::Orthographic;
    state.snap_view(StandardView::Top);

    // Clicking Line enters interactive mode without dumping hardcoded geometry.
    execute_toolbar_action(&mut state, "Line", CadIcon::Line)?;
    assert_eq!(state.workspace, WorkspaceMode::Sketch);
    assert_eq!(state.active_tool, Some(CadIcon::Line));
    assert!(
        state
            .active_sketch
            .as_ref()
            .is_some_and(|(sk, _)| sk.segments.is_empty())
    );

    // Moving pointer before first click updates hover point and emits 2 crosshair lines.
    assert!(state.sketch_pointer_move(400.0, 300.0));
    assert!(state.sketch_hover_point.is_some());
    let hover_snap = ViewportSnapshot::from_state(&state);
    let hover_lines = build_overlay_3d_lines(&hover_snap);
    let crosshair_col = [0.65_f32, 0.88, 1.0, 0.85];
    assert_eq!(
        hover_lines
            .iter()
            .filter(|l| l.color == crosshair_col)
            .count(),
        2,
        "expected 2 hover crosshair lines alongside the sketch plane grid"
    );

    // Click 1 sets anchor; moving emits amber rubber-band preview line; Click 2 commits Line.
    assert!(state.sketch_pointer_down(400.0, 300.0));
    assert!(state.sketch_draw_anchor.is_some());
    assert!(state.sketch_pointer_move(600.0, 300.0));
    let preview_lines = build_overlay_3d_lines(&ViewportSnapshot::from_state(&state));
    let amber = [1.0_f32, 0.62, 0.18, 1.0];
    assert_eq!(
        preview_lines.iter().filter(|l| l.color == amber).count(),
        1,
        "expected 1 amber rubber-band line preview"
    );
    assert!(state.sketch_pointer_down(600.0, 300.0));
    assert!(state.sketch_draw_anchor.is_none());
    assert_eq!(
        state
            .active_sketch
            .as_ref()
            .map_or(0, |(sk, _)| sk.segments.len()),
        1
    );

    // Rect tool emits 4 amber rubber-band sides and commits 4 segments on second click.
    execute_toolbar_action(&mut state, "Rect", CadIcon::Rectangle)?;
    assert!(state.sketch_pointer_down(300.0, 220.0));
    assert!(state.sketch_pointer_move(520.0, 380.0));
    let rect_preview = build_overlay_3d_lines(&ViewportSnapshot::from_state(&state));
    assert_eq!(
        rect_preview.iter().filter(|l| l.color == amber).count(),
        4,
        "expected 4 amber rubber-band lines for rectangle preview"
    );
    assert!(state.sketch_pointer_down(520.0, 380.0));
    assert_eq!(
        state
            .active_sketch
            .as_ref()
            .map_or(0, |(sk, _)| sk.segments.len()),
        5
    );

    // Circle tool emits 32-seg ring + 1 radius line in amber and commits circle on second click.
    execute_toolbar_action(&mut state, "Circle", CadIcon::Circle)?;
    assert!(state.sketch_pointer_down(650.0, 300.0));
    assert!(state.sketch_pointer_move(730.0, 300.0));
    let circle_preview = build_overlay_3d_lines(&ViewportSnapshot::from_state(&state));
    assert_eq!(
        circle_preview.iter().filter(|l| l.color == amber).count(),
        33,
        "expected 32 ring + 1 radius amber preview lines for circle"
    );
    assert!(state.sketch_pointer_down(730.0, 300.0));
    assert_eq!(
        state
            .active_sketch
            .as_ref()
            .map_or(0, |(sk, _)| sk.segments.len()),
        6
    );

    // First Esc cancels anchor; second Esc exits draw tool.
    assert!(state.sketch_pointer_down(650.0, 300.0));
    assert!(state.sketch_draw_anchor.is_some());
    assert!(state.cancel_sketch_draw_or_tool());
    assert!(state.sketch_draw_anchor.is_none());
    assert_eq!(state.active_tool, Some(CadIcon::Circle));
    assert!(state.cancel_sketch_draw_or_tool());
    assert_eq!(state.active_tool, None);
    Ok(())
}

#[test]
fn blank_doc_sketch_rect_extrude_feature_builder_creates_solid_body() -> Result<(), AppError> {
    use crate::components::tool_strip::execute_toolbar_action;

    let mut state = StudioState::blank();
    assert!(state.scene.bodies.is_empty());
    state.scene.camera.projection = ProjectionMode::Orthographic;
    state.snap_view(StandardView::Top);

    // Draw a closed rectangle interactively on XY.
    execute_toolbar_action(&mut state, "Rect", CadIcon::Rectangle)?;
    assert!(state.sketch_pointer_down(340.0, 260.0));
    assert!(state.sketch_pointer_down(640.0, 460.0));
    let profiles = state
        .active_sketch
        .as_ref()
        .ok_or_else(|| AppError::Render("missing active sketch".to_string()))
        .and_then(|(sk, _)| extract_profiles(sk).map_err(AppError::from))?;
    assert_eq!(profiles.len(), 1);

    // Open Extrude FeatureBuilder -> target summary detects closed sketch profile.
    execute_toolbar_action(&mut state, "Extrude", CadIcon::Extrude)?;
    match &state.inspector {
        InspectorPanel::FeatureBuilder(fb) => {
            assert_eq!(fb.kind, FeatureBuilderKind::Extrude);
            assert!(fb.target_summary.contains("Active sketch"));
            assert!(fb.target_summary.contains("1 closed profile"));
        }
        other => {
            return Err(AppError::Render(format!(
                "expected FeatureBuilder(Extrude), got {other:?}"
            )));
        }
    }

    // Apply builder -> clears sketch, switches to Part workspace, produces a real 3D solid.
    let _fid = state.apply_feature_builder()?;
    assert_eq!(state.inspector, InspectorPanel::Hidden);
    assert_eq!(state.workspace, WorkspaceMode::Part);
    assert!(state.active_sketch.is_none());
    assert_eq!(state.scene.bodies.len(), 1);
    let (vol_cm3, _, _) = compute_scene_mass_props(&state.scene);
    assert!(
        vol_cm3 > 0.1,
        "expected positive extruded 3D solid volume, got {vol_cm3} cm^3"
    );
    Ok(())
}

#[test]
fn bracket_fillet_feature_builder_uses_sharp_edges_without_smooth_tangent_error()
-> Result<(), AppError> {
    use crate::components::tool_strip::execute_toolbar_action;

    let mut state = crate::scenes::default_launch_state();
    let (vol_before, _, _) = compute_scene_mass_props(&state.scene);

    execute_toolbar_action(&mut state, "Fillet", CadIcon::Fillet)?;
    match &state.inspector {
        InspectorPanel::FeatureBuilder(fb) => {
            assert_eq!(fb.kind, FeatureBuilderKind::Fillet);
            assert_eq!(fb.edge_mode, "sharp");
            assert!(fb.target_summary.contains("Sharp edges"));
        }
        other => {
            return Err(AppError::Render(format!(
                "expected FeatureBuilder(Fillet), got {other:?}"
            )));
        }
    }

    let fid = state.apply_feature_builder()?;
    assert_eq!(state.inspector, InspectorPanel::Hidden);
    let added = state
        .history
        .doc
        .features()
        .into_iter()
        .find(|f| f.id == fid)
        .ok_or_else(|| AppError::Render("missing added fillet feature".to_string()))?;
    assert_eq!(added.kind, "fillet");
    assert_eq!(added.params.get("edges").map(String::as_str), Some("sharp"));

    let (vol_after, _, _) = compute_scene_mass_props(&state.scene);
    assert!(
        vol_after > 0.0 && vol_after < vol_before,
        "expected bracket fillet to preserve valid solid and reduce volume ({vol_after} vs {vol_before})"
    );
    Ok(())
}

#[test]
fn camera_restores_perspective_isometric_leaving_sketch_and_opening_sample() -> Result<(), AppError>
{
    let mut state = StudioState::blank();
    state.create_new_document_for_mode(WorkspaceMode::Sketch);
    assert_eq!(state.scene.camera.projection, ProjectionMode::Orthographic);
    assert!((state.scene.camera.target[0] - 30.0).abs() < 1e-6);
    assert!((state.scene.camera.target[1] - 20.0).abs() < 1e-6);
    assert!(state.scene.camera.eye[2] > 100.0);

    // Leaving Sketch into Part restores Perspective Isometric camera.
    state.set_workspace(WorkspaceMode::Part);
    assert_eq!(state.scene.camera.projection, ProjectionMode::Perspective);
    assert!(
        state.scene.camera.eye[0] > state.scene.camera.target[0]
            && state.scene.camera.eye[1] < state.scene.camera.target[1]
            && state.scene.camera.eye[2] > state.scene.camera.target[2],
        "expected isometric 3D camera eye offset after leaving Sketch, got eye={:?} target={:?}",
        state.scene.camera.eye,
        state.scene.camera.target
    );

    // Re-enter blank Sketch -> pending datum-plane pick, then start XY -> Ortho Top, then open 3D sample -> Perspective Isometric fitted.
    state.active_sketch = None;
    state.set_workspace(WorkspaceMode::Sketch);
    assert!(state.pending_sketch_plane_pick);
    state.sketch_start(Some("xy"), None)?;
    assert!(!state.pending_sketch_plane_pick);
    assert_eq!(state.scene.camera.projection, ProjectionMode::Orthographic);
    state.open_sample("mounting-bracket")?;
    assert_eq!(state.scene.camera.projection, ProjectionMode::Perspective);
    assert!(!state.scene.bodies.is_empty());
    assert!(
        state.scene.camera.eye[0] > state.scene.camera.target[0]
            && state.scene.camera.eye[1] < state.scene.camera.target[1]
            && state.scene.camera.eye[2] > state.scene.camera.target[2],
        "expected isometric 3D camera after opening sample, got eye={:?} target={:?}",
        state.scene.camera.eye,
        state.scene.camera.target
    );

    // Non-Sketch new document restores Perspective Isometric.
    state.create_new_document_for_mode(WorkspaceMode::Sketch);
    assert_eq!(state.scene.camera.projection, ProjectionMode::Orthographic);
    state.create_new_document_for_mode(WorkspaceMode::Part);
    assert_eq!(state.scene.camera.projection, ProjectionMode::Perspective);
    Ok(())
}

#[test]
fn sketch_rect_with_inner_circle_hole_extrude_produces_exact_volume() -> Result<(), AppError> {
    let mut state = StudioState::blank();
    state.create_new_document_for_mode(WorkspaceMode::Sketch);

    let mut sk = Sketch2d::xy();
    sk.add_line([0.0, 0.0], [60.0, 0.0], true, false)?;
    sk.add_line([60.0, 0.0], [60.0, 40.0], true, false)?;
    sk.add_line([60.0, 40.0], [0.0, 40.0], true, false)?;
    sk.add_line([0.0, 40.0], [0.0, 0.0], true, false)?;
    sk.add_circle([30.0, 20.0], 8.0, true, false)?;
    state.active_sketch = Some((sk, IconCullConfig::default()));

    state.open_feature_builder(FeatureBuilderKind::Extrude);
    match &state.inspector {
        InspectorPanel::FeatureBuilder(fb) => {
            assert!(
                fb.target_summary.contains("1 profile, 1 hole"),
                "expected hole count in target summary, got `{}`",
                fb.target_summary
            );
        }
        other => {
            return Err(AppError::Render(format!(
                "expected FeatureBuilder(Extrude), got {other:?}"
            )));
        }
    }

    let _fid = state.apply_feature_builder()?;
    assert_eq!(state.workspace, WorkspaceMode::Part);
    assert_eq!(state.scene.camera.projection, ProjectionMode::Perspective);
    assert_eq!(state.scene.bodies.len(), 1);

    let (vol_cm3, _, _) = compute_scene_mass_props(&state.scene);
    let expected_cm3 = (60.0 * 40.0 - std::f64::consts::PI * 8.0 * 8.0) * 20.0 / 1000.0;
    assert!(
        (vol_cm3 - expected_cm3).abs() / expected_cm3 < 0.01,
        "expected hollow plate volume ~{expected_cm3:.2} cm^3 (not 48.00 cm^3), got {vol_cm3:.2} cm^3"
    );
    Ok(())
}

#[test]
fn entering_drawing_workspace_auto_projects_nonempty_and_keeps_empty_blank() -> Result<(), AppError>
{
    let mut empty_state = StudioState::blank();
    assert!(empty_state.scene.bodies.is_empty());
    empty_state.set_workspace(WorkspaceMode::Drawing);
    assert!(
        empty_state.scene.drawing_sheet.is_none(),
        "empty document in Drawing mode must stay clean blank paper-space"
    );
    let empty_snap = ViewportSnapshot::from_state(&empty_state);
    assert!(empty_snap.scene.drawing_sheet.is_none());
    assert!(!empty_snap.scene.show_viewcube);
    assert!(!empty_snap.scene.show_triad);
    assert!(!empty_snap.scene.show_grid);

    let mut state = StudioState::blank();
    state.open_sample("mounting-bracket")?;
    assert!(state.scene.drawing_sheet.is_none());

    state.set_workspace(WorkspaceMode::Drawing);
    assert!(!state.is_drafting_bar_visible());
    // Even under Drafting2d profile, Drawing workspace never shows the 2D sketch command bar.
    state.set_profile(WorkspaceProfile::Drafting2d);
    assert!(!state.is_drafting_bar_visible());

    let sheet = state.scene.drawing_sheet.as_ref().ok_or_else(|| {
        AppError::Render("expected immediate 4-view drawing_sheet on Drawing entry".to_string())
    })?;
    assert_eq!(sheet.views.len(), 4);
    assert!(sheet.views.iter().all(|v| !v.visible_segments.is_empty()));

    let draw_snap = ViewportSnapshot::from_state(&state);
    assert!(draw_snap.scene.drawing_sheet.is_some());
    assert!(!draw_snap.scene.show_viewcube);
    assert!(!draw_snap.scene.show_triad);
    assert!(!draw_snap.scene.show_grid);

    // Leaving Drawing workspace resumes 3D viewport rendering cleanly.
    state.set_workspace(WorkspaceMode::Part);
    let part_snap = ViewportSnapshot::from_state(&state);
    assert!(part_snap.scene.drawing_sheet.is_none());
    Ok(())
}

#[test]
fn zoom_wheel_scroll_up_zooms_in_ignores_zero_and_honors_invert() {
    let mut state = StudioState::blank();
    let dist = |s: &StudioState| {
        let e = s.scene.camera.eye;
        let t = s.scene.camera.target;
        ((e[0] - t[0]).powi(2) + (e[1] - t[1]).powi(2) + (e[2] - t[2]).powi(2)).sqrt()
    };

    let d0 = dist(&state);
    let rev0 = state.scene_revision;

    // Zero vertical delta (e.g. horizontal trackpad swipe) is a no-op.
    state.zoom_wheel(0.0, 0.0, 0.0);
    assert_eq!(state.scene_revision, rev0);
    assert!((dist(&state) - d0).abs() < 1e-12);

    // Positive winit wheel delta (scroll up / forward) zooms IN (smaller camera distance).
    state.zoom_wheel(1.0, 0.0, 0.0);
    let d_in = dist(&state);
    assert!(
        d_in < d0,
        "expected scroll-up (delta_y > 0) to zoom in: before={d0}, after={d_in}"
    );

    // Negative winit wheel delta (scroll down / backward) zooms OUT back to baseline.
    state.zoom_wheel(-1.0, 0.0, 0.0);
    let d_back = dist(&state);
    assert!(
        (d_back - d0).abs() < 1e-6,
        "expected scroll-down to zoom out back to baseline: d0={d0}, d_back={d_back}"
    );

    // Inverted preference flips polarity: scroll-up zooms OUT.
    state.automation_enabled = true;
    state.set_invert_scroll_zoom(true);
    state.zoom_wheel(1.0, 0.0, 0.0);
    let d_inv = dist(&state);
    assert!(
        d_inv > d0,
        "expected inverted scroll-up to zoom out: before={d0}, after={d_inv}"
    );
}

#[test]
fn orbit_by_and_pan_by_follow_grab_object_screen_directions() {
    let mut state = StudioState::blank();
    state.scene.camera.target = [0.0, 0.0, 0.0];
    state.scene.camera.eye = [0.0, -100.0, 0.0];
    state.scene.camera.up = [0.0, 0.0, 1.0];

    // Dragging right (dx > 0) turns front of part right -> camera orbits left (-X).
    state.orbit_by(50.0, 0.0);
    assert!(
        state.scene.camera.eye[0] < -1.0,
        "expected right-drag orbit to move camera left (-X), got eye={:?}",
        state.scene.camera.eye
    );

    // Reset; dragging down (dy > 0) tilts top of part toward viewer -> camera orbits up (+Z).
    state.scene.camera.eye = [0.0, -100.0, 0.0];
    state.scene.camera.up = [0.0, 0.0, 1.0];
    state.orbit_by(0.0, 50.0);
    assert!(
        state.scene.camera.eye[2] > 1.0,
        "expected down-drag orbit to move camera up (+Z), got eye={:?}",
        state.scene.camera.eye
    );

    // Reset; dragging right (dx > 0) pans geometry right -> camera shifts left (-X).
    state.scene.camera.target = [0.0, 0.0, 0.0];
    state.scene.camera.eye = [0.0, -100.0, 0.0];
    state.scene.camera.up = [0.0, 0.0, 1.0];
    state.pan_by(80.0, 0.0);
    assert!(
        state.scene.camera.target[0] < -1.0,
        "expected right-drag pan to shift camera left (-X), got target={:?}",
        state.scene.camera.target
    );

    // Reset; dragging down (dy > 0) pans geometry down -> camera shifts up (+Z).
    state.scene.camera.target = [0.0, 0.0, 0.0];
    state.scene.camera.eye = [0.0, -100.0, 0.0];
    state.scene.camera.up = [0.0, 0.0, 1.0];
    state.pan_by(0.0, 80.0);
    assert!(
        state.scene.camera.target[2] > 1.0,
        "expected down-drag pan to shift camera up (+Z), got target={:?}",
        state.scene.camera.target
    );
}

#[test]
fn multi_document_tabs_preserve_isolated_sessions_and_close_cleanly() -> Result<(), AppError> {
    let mut state = StudioState::blank();
    state.doc_title = "bracket.calibr".to_owned();
    let _ = state.evaluate_and_sync_scene()?;
    state.apply_param_edit("tab_a", "42 mm")?;
    assert_eq!(state.doc_tab_summaries().len(), 1);
    assert!(!state.close_document_tab(0));

    let idx_b = state.new_document_tab();
    assert_eq!(idx_b, 1);
    assert_eq!(state.doc_tab_summaries().len(), 2);
    assert!(state.doc_title.starts_with("untitled_"));
    assert!(state.bodies.is_empty());

    assert!(state.switch_document_tab(0));
    assert_eq!(state.doc_title, "bracket.calibr");
    assert!(state.params.iter().any(|p| p.name == "tab_a"));

    assert!(state.close_document_tab(1));
    assert_eq!(state.doc_tab_summaries().len(), 1);
    assert_eq!(state.doc_title, "bracket.calibr");
    Ok(())
}

#[test]
fn modal_contextual_sketch_session_returns_to_parent_workspace() -> Result<(), AppError> {
    let mut state = StudioState::blank();
    state.set_workspace(WorkspaceMode::SheetMetal);
    state.enter_sketch_session();
    assert!(state.in_sketch_session());
    assert_eq!(state.workspace, WorkspaceMode::Sketch);
    assert_eq!(state.active_switcher_workspace(), WorkspaceMode::SheetMetal);

    state.sketch_add_rect(25.0, 15.0)?;
    let profiles = state.sketch_finish(false)?;
    assert_eq!(profiles, 1);
    assert!(!state.in_sketch_session());
    assert_eq!(state.workspace, WorkspaceMode::SheetMetal);
    Ok(())
}

#[test]
fn layout_revision_ignores_scene_and_sketch_revisions_and_bumps_on_layout_changes() {
    let mut state = StudioState::default();
    let base_layout = state.layout_revision;
    let same_size = state.viewport_size;

    state.bump_scene_revision();
    state.bump_geometry_revision();
    state.bump_sketch_revision();
    state.orbit_by(12.0, -8.0);
    state.pan_by(10.0, 6.0);
    state.zoom_by(-1.0, 0.0, 0.0);
    state.hover_at(320.0, 240.0);
    state.set_viewport_size(same_size.0, same_size.1);
    assert_eq!(
        state.layout_revision, base_layout,
        "viewport/scene/sketch/hover/no-op resize updates must not bump layout_revision"
    );

    state.set_viewport_size(same_size.0 + 40, same_size.1 + 20);
    assert!(state.layout_revision > base_layout);

    let after_resize = state.layout_revision;
    state.toggle_zen_mode();
    assert!(state.layout_revision > after_resize);

    let after_zen = state.layout_revision;
    state.set_workspace(WorkspaceMode::Assembly);
    assert!(state.layout_revision > after_zen);

    let after_ws = state.layout_revision;
    let _ = state.set_ui_zoom_percent(125);
    assert!(state.layout_revision > after_ws);

    let after_zoom = state.layout_revision;
    let tab_idx = state.new_document_tab();
    assert_eq!(tab_idx, 1);
    assert!(state.layout_revision > after_zoom);

    let after_new_tab = state.layout_revision;
    assert!(state.switch_document_tab(0));
    assert!(state.layout_revision > after_new_tab);

    let after_switch = state.layout_revision;
    assert!(state.close_document_tab(1));
    assert!(state.layout_revision > after_switch);
}

#[test]
fn viewport_live_60hz_hover_orbit_sketch_and_gizmo_zero_undo_and_atomic_commit()
-> Result<(), AppError> {
    use std::time::Instant;

    use calibr::view::GizmoKind;

    use crate::state::ViewportLiveSlice;
    use crate::viewport_bridge::{new_shared_bridge, sync_bridge_live};

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    let _ = state.cached_bvh();
    let bridge = new_shared_bridge(&state);
    let live = ViewportLiveSlice::new(&state);

    let initial_layout_rev = state.layout_revision;
    let initial_scene_rev = state.scene_revision;
    let initial_undo = state.history.undo_labels.len();
    let (w, h) = state.viewport_size;

    // 60 sequential hover + orbit + bridge sync ticks stay off-VDOM and under 4 ms per tick.
    let t0 = Instant::now();
    for i in 0..60_u32 {
        let px = f64::from(w) * (0.35 + f64::from(i % 20) * 0.015);
        let py = f64::from(h) * (0.35 + f64::from(i % 15) * 0.02);
        let _ = live.hover_at_live(&bridge, px, py);
        live.orbit_by_live(1.5, 0.5);
        let _ = sync_bridge_live(&bridge, &live);
    }
    let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / 60.0;
    assert!(
        avg_ms < 4.0,
        "expected 60 hover/orbit/bridge sync ticks to average < 4 ms/tick, got {avg_ms:.3} ms/tick"
    );
    assert_eq!(state.layout_revision, initial_layout_rev);
    assert_eq!(state.scene_revision, initial_scene_rev);
    assert_eq!(state.history.undo_labels.len(), initial_undo);
    assert!(live.revision() >= 60);

    let synced_live_rev = bridge
        .lock()
        .map_err(|_| AppError::Render("bridge mutex poisoned".to_string()))?
        .latest
        .live_revision;
    assert_eq!(synced_live_rev, live.revision());

    // Flush camera/hover back to StudioState, then run 60 sketch move ticks with zero undo pushes.
    live.flush_to_state(&mut state);
    state.set_workspace(WorkspaceMode::Sketch);
    state.enter_sketch_tool(CadIcon::Spline);
    live.reset_from_state(&state);
    let layout_before_sketch = state.layout_revision;
    let undo_before_sketch = state.history.undo_labels.len();
    for i in 0..60_u32 {
        let px = f64::from(w) * 0.4 + f64::from(i) * 2.0;
        let py = f64::from(h) * 0.5 + f64::from(i % 7) * 1.5;
        let _ = live.sketch_pointer_move_live(px, py);
        let _ = sync_bridge_live(&bridge, &live);
    }
    assert_eq!(state.history.undo_labels.len(), undo_before_sketch);
    assert_eq!(state.layout_revision, layout_before_sketch);

    // Gizmo drag: 60 live preview updates push 0 undo entries; 1 commit pushes 1 undo entry.
    state.set_workspace(WorkspaceMode::Part);
    let layout_before_gizmo = state.layout_revision;
    let undo_before_gizmo = state.history.undo_labels.len();
    state.start_gizmo_drag_for_handle(1, GizmoKind::PushPullArrow, [400.0, 300.0]);
    live.reset_from_state(&state);
    live.seed_gizmo_context_from_state(&state);

    for i in 1..=60_u32 {
        let _ = live.update_gizmo_drag_live(400.0, 300.0 - f64::from(i) * 0.5);
        let _ = sync_bridge_live(&bridge, &live);
    }
    assert_eq!(state.history.undo_labels.len(), undo_before_gizmo);
    assert_eq!(state.layout_revision, layout_before_gizmo);

    live.flush_to_state(&mut state);
    assert!(state.commit_gizmo_drag()?);
    assert_eq!(state.history.undo_labels.len(), undo_before_gizmo + 1);
    assert_eq!(state.layout_revision, layout_before_gizmo);
    Ok(())
}

#[test]
fn document_tab_switching_isolates_per_document_fields_and_clears_stale_live_slice()
-> Result<(), AppError> {
    use calibr::view::{MeasurePrecision, MeasureTarget, measure_targets};

    use crate::state::ViewportLiveSlice;
    use crate::viewport_bridge::{new_shared_bridge, sync_bridge_live};

    let mut state = StudioState::blank();
    let _ = state.evaluate_and_sync_scene()?;
    state.rollback_index = Some(0);
    state.hole_bodies.insert(1);
    state.unit_label = "in".to_string();
    state.exploded_offsets.insert(BodyId(1), [12.5, 0.0, 0.0]);
    state
        .exploded_base_positions
        .insert(BodyId(1), vec![[0.0, 0.0, 0.0]]);
    state.explode_selected_step = Some(3);
    state.explode_draft_body_id = Some(1);
    state.explode_draft_axis = "+Z".to_string();
    state.explode_draft_distance_mm = 75.0;
    state.explode_draft_distance_text = "75.0".to_string();
    let measure = measure_targets(
        &MeasureTarget::Point([0.0, 0.0, 0.0]),
        &MeasureTarget::Point([10.0, 0.0, 0.0]),
    );
    state
        .active_measures
        .push((measure, MeasurePrecision::Millimetre(3)));
    state.world_triad_anchor = Some([4.0, 5.0, 6.0]);
    state.mass_summary = Some("Mass: 42.0 g".to_string());
    state.drafting_layers.push("TAB_A_LAYER".to_string());
    state.active_layer = "TAB_A_LAYER".to_string();
    state.drafting_blocks.push("BOLT_M6".to_string());
    state.drafting_xrefs.push("frame.dxf".to_string());

    // Dirty live slice before external tab switch / undo clears stale dirty overrides.
    let bridge = new_shared_bridge(&state);
    let live = ViewportLiveSlice::new(&state);
    live.orbit_by_live(40.0, 15.0);
    let _ = sync_bridge_live(&bridge, &live);
    let tab_a_eye = state.scene.camera.eye;

    // Opening a new tab must give clean defaults rather than leaking Tab A fields.
    let idx_b = state.new_document_tab();
    assert_eq!(idx_b, 1);
    assert_eq!(state.rollback_index, None);
    assert!(state.hole_bodies.is_empty());
    assert_eq!(state.unit_label, "mm");
    assert!(state.exploded_offsets.is_empty());
    assert!(state.exploded_base_positions.is_empty());
    assert_eq!(state.explode_selected_step, None);
    assert_eq!(state.explode_draft_body_id, None);
    assert_eq!(state.explode_draft_axis, "+X");
    assert!((state.explode_draft_distance_mm - 40.0).abs() < 1e-9);
    assert_eq!(state.explode_draft_distance_text, "40.0");
    assert!(state.active_measures.is_empty());
    assert_eq!(state.world_triad_anchor, None);
    assert_eq!(state.mass_summary, None);
    assert!(!state.drafting_layers.iter().any(|l| l == "TAB_A_LAYER"));
    assert_eq!(state.active_layer, "VISIBLE");
    assert!(state.drafting_blocks.is_empty());
    assert!(state.drafting_xrefs.is_empty());

    // sync_from_state_if_needed must clear stale dirty flags when tab/layout revision changed.
    live.sync_from_state_if_needed(&state);
    assert!(live.snapshot_delta_for_bridge().is_none());

    // Switching back to Tab A restores all per-document fields cleanly.
    assert!(state.switch_document_tab(0));
    assert_eq!(state.rollback_index, Some(0));
    assert!(state.hole_bodies.contains(&1));
    assert_eq!(state.unit_label, "in");
    assert_eq!(
        state.exploded_offsets.get(&BodyId(1)),
        Some(&[12.5, 0.0, 0.0])
    );
    assert!(state.exploded_base_positions.contains_key(&BodyId(1)));
    assert_eq!(state.explode_selected_step, Some(3));
    assert_eq!(state.explode_draft_body_id, Some(1));
    assert_eq!(state.explode_draft_axis, "+Z");
    assert!((state.explode_draft_distance_mm - 75.0).abs() < 1e-9);
    assert_eq!(state.explode_draft_distance_text, "75.0");
    assert_eq!(state.active_measures.len(), 1);
    assert_eq!(state.world_triad_anchor, Some([4.0, 5.0, 6.0]));
    assert_eq!(state.mass_summary.as_deref(), Some("Mass: 42.0 g"));
    assert!(state.drafting_layers.iter().any(|l| l == "TAB_A_LAYER"));
    assert_eq!(state.active_layer, "TAB_A_LAYER");
    assert_eq!(state.drafting_blocks, vec!["BOLT_M6".to_string()]);
    assert_eq!(state.drafting_xrefs, vec!["frame.dxf".to_string()]);
    assert_eq!(state.scene.camera.eye, tab_a_eye);
    Ok(())
}

#[test]
fn eval_inline_expr_supports_force_pressure_length_angle_and_param_expressions()
-> Result<(), AppError> {
    use calibr::model::{Dimension, Unit};

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;

    assert!(
        (state.eval_inline_expr("1000 N", Some(Dimension::FORCE), Unit::Newton)? - 1000.0).abs()
            < 1e-9
    );
    assert!(
        (state.eval_inline_expr("-1250", Some(Dimension::FORCE), Unit::Newton)? + 1250.0).abs()
            < 1e-9
    );
    assert!(
        (state.eval_inline_expr("70 GPa", Some(Dimension::PRESSURE), Unit::MegaPascal)? - 70_000.0)
            .abs()
            < 1e-6
    );
    assert!(
        (state.eval_inline_expr("205000", Some(Dimension::PRESSURE), Unit::MegaPascal)?
            - 205_000.0)
            .abs()
            < 1e-6
    );
    assert!(
        (state.eval_inline_expr("width * 0.5", Some(Dimension::LENGTH), Unit::Mm)? - 40.0).abs()
            < 1e-9
    );
    assert!(
        (state.eval_inline_expr("1in + 4.6mm", Some(Dimension::LENGTH), Unit::Mm)? - 30.0).abs()
            < 1e-9
    );
    assert!(
        (state.eval_inline_expr("pi * 1 rad", Some(Dimension::ANGLE), Unit::Deg)? - 180.0).abs()
            < 1e-9
    );
    assert!(
        (state.eval_inline_expr("90 deg", Some(Dimension::ANGLE), Unit::Deg)? - 90.0).abs() < 1e-9
    );
    assert!(
        (state.eval_inline_expr("0.33", Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)?
            - 0.33)
            .abs()
            < 1e-9
    );

    assert!(
        state
            .eval_inline_expr("10 mm", Some(Dimension::FORCE), Unit::Newton)
            .is_err()
    );
    assert!(
        state
            .eval_inline_expr("   ", Some(Dimension::LENGTH), Unit::Mm)
            .is_err()
    );
    Ok(())
}

#[test]
fn drawing_workspace_isolates_paper_space_and_clears_toast_on_switch() -> Result<(), AppError> {
    use crate::viewport_bridge::{
        ViewportSnapshot, build_overlay_3d_lines, build_overlay_scene, render_snapshot_rgba8,
    };
    use calibr::view::{GpuOverlayLine3d, ScalarColorbar};

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    state.scene.show_viewcube = true;
    state.scene.show_triad = true;
    state.scene.show_grid = true;
    state.scene.scalar_legend = Some(ScalarColorbar {
        title: "VON MISES".to_string(),
        unit: "MPa".to_string(),
        min_val: 0.0,
        max_val: 100.0,
        safety_factor: Some(2.5),
    });
    state
        .world_callouts
        .push(([0.0; 3], [1.0; 3], [0.5; 3], "10 mm".to_string()));
    state.colored_callouts.push((
        ([0.0; 3], [1.0; 3], [0.5; 3], "-1000 N".to_string()),
        [1.0, 0.2, 0.2, 1.0],
    ));
    state.overlay_3d_lines.push(GpuOverlayLine3d {
        start: [0.0; 3],
        end: [1.0, 0.0, 0.0],
        color: [1.0; 4],
    });
    state.sim_mesh_wireframe_lines.push(([0.0; 3], [1.0; 3]));
    state.toast = Some((false, "Extrude applied".to_string()));

    // Same-workspace call keeps toast intact.
    state.set_workspace(WorkspaceMode::Part);
    assert!(state.toast.is_some());

    // Empty document stays blank white paper-space on Drawing switch.
    let mut empty = StudioState::blank();
    empty.toast = Some((false, "Stale".to_string()));
    empty.set_workspace(WorkspaceMode::Drawing);
    assert_eq!(empty.toast, None);
    assert!(empty.scene.drawing_sheet.is_none());
    let empty_snap = ViewportSnapshot::from_state(&empty);
    assert!(empty_snap.in_drawing_workspace);
    assert!(empty_snap.scene.drawing_sheet.is_none());
    assert!(empty_snap.scene.bodies.is_empty());
    let white_frame = render_snapshot_rgba8(&empty_snap, 16, 16, 1)
        .ok_or_else(|| AppError::Render("missing blank drawing paper frame".to_string()))?;
    assert!(
        white_frame
            .as_chunks::<4>()
            .0
            .iter()
            .all(|&px| px == [255, 255, 255, 255])
    );

    // Non-empty document clears stale toast, auto-projects 4-view sheet, and strips all 3D overlays.
    state.set_workspace(WorkspaceMode::Drawing);
    assert_eq!(state.toast, None);
    let sheet = state
        .scene
        .drawing_sheet
        .as_ref()
        .ok_or_else(|| AppError::Render("expected auto-projected drawing_sheet".to_string()))?;
    assert_eq!(sheet.views.len(), 4);

    let snap = ViewportSnapshot::from_state(&state);
    assert!(snap.in_drawing_workspace);
    assert!(snap.scene.drawing_sheet.is_some());
    assert!(!snap.scene.show_viewcube);
    assert!(!snap.scene.show_triad);
    assert!(!snap.scene.show_grid);
    assert!(snap.scene.scalar_legend.is_none());
    assert!(snap.world_callouts.is_empty());
    assert!(snap.colored_callouts.is_empty());
    assert!(snap.overlay_3d_lines.is_empty());
    assert!(snap.sim_mesh_wireframe_lines.is_empty());
    assert!(
        build_overlay_scene(&snap, 800, 600, 1.0, true)
            .primitives
            .is_empty()
    );
    assert!(build_overlay_3d_lines(&snap).is_empty());
    Ok(())
}

#[test]
fn datum_plane_picker_activates_ray_intersects_dismisses_and_roundtrips_tabs()
-> Result<(), AppError> {
    use crate::state::SimCollectorTarget;

    let mut state = StudioState::blank();
    assert!(!state.pending_sketch_plane_pick);

    // Entering Sketch with no active sketch and no pre-selected planar face enters datum-plane pick mode.
    state.enter_sketch_session();
    assert_eq!(state.workspace, WorkspaceMode::Sketch);
    assert!(state.pending_sketch_plane_pick);
    assert!(state.active_sketch.is_none());

    // Ray-plane intersection hits a datum plane from the isometric 3D camera.
    let (w, h) = state.viewport_size;
    let hit_plane = state.pick_datum_plane_at(f64::from(w) * 0.5, f64::from(h) * 0.5);
    assert!(
        matches!(hit_plane, Some("xy" | "xz" | "yz")),
        "expected datum plane hit near viewport center, got {hit_plane:?}"
    );

    // Cancel dismisses datum-plane pick and returns to parent workspace.
    let _ = state.sketch_finish(true)?;
    assert!(!state.pending_sketch_plane_pick);
    assert_eq!(state.workspace, WorkspaceMode::Part);

    // Tab snapshot isolates pending_sketch_plane_pick, sketch_plane_offset_mm, and active_sim_collector.
    state.enter_sketch_session();
    state.sketch_plane_offset_mm = 12.5;
    state.active_sim_collector = Some(SimCollectorTarget::Load);
    let idx_b = state.new_document_tab();
    assert_eq!(idx_b, 1);
    assert!(!state.pending_sketch_plane_pick);
    assert!((state.sketch_plane_offset_mm - 0.0).abs() < 1e-12);
    assert_eq!(state.active_sim_collector, None);

    assert!(state.switch_document_tab(0));
    assert!(state.pending_sketch_plane_pick);
    assert!((state.sketch_plane_offset_mm - 12.5).abs() < 1e-12);
    assert_eq!(state.active_sim_collector, Some(SimCollectorTarget::Load));

    // SketchStart clears pending_sketch_plane_pick and preserves offset_mm.
    state.sketch_start_with_offset(Some("xz"), Some(12.5), None)?;
    assert!(!state.pending_sketch_plane_pick);
    let (sk, _) = state.active_sketch.as_ref().ok_or_else(|| {
        AppError::Render("missing sketch after sketch_start_with_offset".to_owned())
    })?;
    assert!((sk.plane.origin[1] - 12.5).abs() < 1e-9);
    Ok(())
}

#[test]
fn drafting_bar_hides_during_datum_picker_and_front_face_beats_datum_quad() -> Result<(), AppError>
{
    use calibr_axp::StudioAction;

    let mut state = StudioState::blank();
    state.dispatch_action(&StudioAction::SketchStart {
        plane: Some("xy".to_owned()),
        offset_mm: Some(0.0),
        body_id: None,
        face_index: None,
    })?;
    state.dispatch_action(&StudioAction::SketchDrawRect {
        min: [-20.0, -20.0],
        max: [20.0, 20.0],
    })?;
    state.dispatch_action(&StudioAction::SketchFinish { discard: false })?;
    state.dispatch_action(&StudioAction::FeatureBuilderOpen {
        kind: "extrude".to_owned(),
    })?;
    state.dispatch_action(&StudioAction::FeatureBuilderSetParam {
        key: "primary".to_owned(),
        value: "20".to_owned(),
    })?;
    state.dispatch_action(&StudioAction::FeatureBuilderApply)?;

    state.set_viewport_size(1000, 700);
    state.scene.camera.eye = [80.0, -80.0, 100.0];
    state.scene.camera.target = [0.0, 0.0, 10.0];
    state.scene.camera.up = [0.0, 0.0, 1.0];
    state.scene.selection.selected_faces.clear();

    // Entering Sketch with no selected face shows datum picker and hides drafting cmd bar.
    state.set_workspace(WorkspaceMode::Sketch);
    assert!(state.pending_sketch_plane_pick);
    assert!(
        !state.is_drafting_bar_visible(),
        "drafting bar must be hidden while datum-plane picker is open"
    );

    // Click center of the top face at Z=20, directly in front of the XY datum quad at Z=0.
    let proj = state
        .scene
        .camera
        .project_point([0.0, 0.0, 20.0], 1000, 700)
        .ok_or_else(|| AppError::Render("failed to project top face center".to_owned()))?;
    assert!(state.pick_sketch_plane_or_face_at(f64::from(proj[0]), f64::from(proj[1])));
    assert!(!state.pending_sketch_plane_pick);
    assert!(
        state.is_drafting_bar_visible(),
        "drafting bar must reappear once sketch plane/face is picked"
    );
    let (sk, _) = state
        .active_sketch
        .as_ref()
        .ok_or_else(|| AppError::Render("expected sketch started on top face".to_owned()))?;
    assert!(
        (sk.plane.origin[2] - 20.0).abs() < 1e-6,
        "front planar face at Z=20 must beat XY datum quad at Z=0, got origin {:?}",
        sk.plane.origin
    );

    // Direct DrawingGenerate from Sketch/Part clears stale focus/toast/datum flags cleanly.
    state.set_workspace(WorkspaceMode::Part);
    state.focused_semantic_id = Some("feature.primary".to_owned());
    state.toast = Some((true, "Stale Part error".to_owned()));
    state.dispatch_action(&StudioAction::DrawingGenerate {
        include_section: false,
        include_dims: Some(true),
        show_title_block: Some(true),
        export_format: None,
        export_path: None,
    })?;
    assert_eq!(state.workspace, WorkspaceMode::Drawing);
    assert_eq!(state.focused_semantic_id, None);
    assert!(!state.pending_sketch_plane_pick);
    assert!(
        state
            .toast
            .as_ref()
            .is_some_and(|(is_err, msg)| !is_err && msg.contains("HLR drawing")),
        "expected fresh drawing toast instead of stale Part error, got {:?}",
        state.toast
    );
    Ok(())
}

#[test]
fn positive_quadrant_datum_plane_picking_rejects_negative_and_hits_positive() -> Result<(), AppError>
{
    let mut state = StudioState::blank();
    state.set_viewport_size(1000, 700);
    state.enter_sketch_session();
    assert!(state.pending_sketch_plane_pick);

    let s = StudioState::datum_plane_extent_for_scene(&state.scene);
    assert!(
        (16.0..=32.0).contains(&s),
        "empty-scene datum extent must stay in [16, 32], got {s}"
    );

    // Top view looking down at XY: positive quadrant hits, negative quadrants return None.
    state.snap_view(calibr::view::StandardView::Top);
    let hit_xy = state
        .scene
        .camera
        .project_point([s * 0.5, s * 0.5, 0.0], 1000, 700)
        .ok_or_else(|| AppError::Render("failed to project positive XY".to_owned()))?;
    assert_eq!(
        state.pick_datum_plane_at(f64::from(hit_xy[0]), f64::from(hit_xy[1])),
        Some("xy")
    );
    for neg in [
        [-5.0, -5.0, 0.0],
        [-5.0, s * 0.5, 0.0],
        [s * 0.5, -5.0, 0.0],
    ] {
        let p = state
            .scene
            .camera
            .project_point(neg, 1000, 700)
            .ok_or_else(|| AppError::Render("failed to project negative XY".to_owned()))?;
        assert_eq!(
            state.pick_datum_plane_at(f64::from(p[0]), f64::from(p[1])),
            None,
            "negative XY quadrant {neg:?} must not hit"
        );
    }

    // Front view looking at XZ: positive quadrant hits, negative quadrants return None.
    state.snap_view(calibr::view::StandardView::Front);
    let hit_xz = state
        .scene
        .camera
        .project_point([s * 0.5, 0.0, s * 0.5], 1000, 700)
        .ok_or_else(|| AppError::Render("failed to project positive XZ".to_owned()))?;
    assert_eq!(
        state.pick_datum_plane_at(f64::from(hit_xz[0]), f64::from(hit_xz[1])),
        Some("xz")
    );
    for neg in [[-5.0, 0.0, s * 0.5], [s * 0.5, 0.0, -5.0]] {
        let p = state
            .scene
            .camera
            .project_point(neg, 1000, 700)
            .ok_or_else(|| AppError::Render("failed to project negative XZ".to_owned()))?;
        assert_eq!(
            state.pick_datum_plane_at(f64::from(p[0]), f64::from(p[1])),
            None,
            "negative XZ quadrant {neg:?} must not hit"
        );
    }

    // Right view looking at YZ: positive quadrant hits, negative quadrants return None.
    state.snap_view(calibr::view::StandardView::Right);
    let hit_yz = state
        .scene
        .camera
        .project_point([0.0, s * 0.5, s * 0.5], 1000, 700)
        .ok_or_else(|| AppError::Render("failed to project positive YZ".to_owned()))?;
    assert_eq!(
        state.pick_datum_plane_at(f64::from(hit_yz[0]), f64::from(hit_yz[1])),
        Some("yz")
    );
    for neg in [[0.0, -5.0, s * 0.5], [0.0, s * 0.5, -5.0]] {
        let p = state
            .scene
            .camera
            .project_point(neg, 1000, 700)
            .ok_or_else(|| AppError::Render("failed to project negative YZ".to_owned()))?;
        assert_eq!(
            state.pick_datum_plane_at(f64::from(p[0]), f64::from(p[1])),
            None,
            "negative YZ quadrant {neg:?} must not hit"
        );
    }
    Ok(())
}

#[test]
fn sketch_finish_centers_camera_on_sketch_centroid_and_bounds_large_scene() -> Result<(), AppError>
{
    use calibr::view::ProjectionMode;
    use calibr_axp::StudioAction;

    // 1. Empty scene: finishing a sketch frames its 3D centroid dead-center in isometric perspective.
    let mut empty_st = StudioState::blank();
    empty_st.set_viewport_size(1200, 800);
    empty_st.dispatch_action(&StudioAction::SketchStart {
        plane: Some("xy".to_owned()),
        offset_mm: Some(0.0),
        body_id: None,
        face_index: None,
    })?;
    empty_st.dispatch_action(&StudioAction::SketchDrawRect {
        min: [20.0, 10.0],
        max: [60.0, 30.0],
    })?;
    let _ = empty_st.sketch_finish(false)?;
    assert_eq!(
        empty_st.scene.camera.projection,
        ProjectionMode::Perspective
    );
    assert!((empty_st.scene.camera.target[0] - 40.0).abs() < 1e-6);
    assert!((empty_st.scene.camera.target[1] - 20.0).abs() < 1e-6);
    assert!(empty_st.scene.camera.target[2].abs() < 1e-6);

    // 2. Large assembly scene: finishing a small local sketch keeps focus near sketch instead of zooming way out.
    let mut big_st = StudioState::blank();
    big_st.set_viewport_size(1200, 800);
    let cst = "calibr 1\nunits mm\nlifecycle in_work\nbody 1 \"LargeBlock\"\nfeature 1 box \"LargeBlock\" body=1 {\n    width = 600 mm\n    depth = 600 mm\n    height = 600 mm\n}\n";
    let _ = big_st.dispatch_action(&StudioAction::DocApplyCst {
        cst_source: cst.to_owned(),
    })?;
    let (_, scene_max) = big_st
        .scene
        .bounding_box()
        .ok_or_else(|| AppError::Render("missing large scene bbox".to_owned()))?;
    assert!(scene_max[0] > 100.0);

    big_st.dispatch_action(&StudioAction::SketchStart {
        plane: Some("xy".to_owned()),
        offset_mm: Some(50.0),
        body_id: None,
        face_index: None,
    })?;
    big_st.dispatch_action(&StudioAction::SketchDrawRect {
        min: [10.0, 20.0],
        max: [20.0, 30.0],
    })?;
    let _ = big_st.sketch_finish(false)?;
    assert_eq!(big_st.scene.camera.projection, ProjectionMode::Perspective);
    assert!((big_st.scene.camera.target[0] - 15.0).abs() < 1e-6);
    assert!((big_st.scene.camera.target[1] - 25.0).abs() < 1e-6);
    assert!((big_st.scene.camera.target[2] - 50.0).abs() < 1e-6);

    let dx = big_st.scene.camera.eye[0] - big_st.scene.camera.target[0];
    let dy = big_st.scene.camera.eye[1] - big_st.scene.camera.target[1];
    let dz = big_st.scene.camera.eye[2] - big_st.scene.camera.target[2];
    let cam_dist = (dx * dx + dy * dy + dz * dz).sqrt();

    let mut full_cam = big_st.scene.camera;
    let (bmin, bmax) = big_st
        .scene
        .bounding_box()
        .ok_or_else(|| AppError::Render("missing scene bbox".to_owned()))?;
    full_cam.fit_bounds(bmin, bmax, 1200.0 / 800.0);
    let full_dist = ((full_cam.eye[0] - full_cam.target[0]).powi(2)
        + (full_cam.eye[1] - full_cam.target[1]).powi(2)
        + (full_cam.eye[2] - full_cam.target[2]).powi(2))
    .sqrt();
    assert!(
        cam_dist < full_dist * 0.25,
        "expected local sketch camera distance {cam_dist:.1} to stay bounded vs full scene {full_dist:.1}"
    );
    Ok(())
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
        cfg2.title_block.title = "G2.1 Housing Assy".to_string();
        cfg2.title_block.part_number = "DWG-G21-002".to_string();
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
    assert_eq!(sheet2.title_block.title, "G2.1 Housing Assy");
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
