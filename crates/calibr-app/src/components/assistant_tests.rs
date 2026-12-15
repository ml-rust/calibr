use std::collections::BTreeMap;

use calibr::model::{
    BodyId, ConfigId, Configuration, CstDocument, CstPatch, FeatureDecl, FeatureId, LifecycleState,
    PatchOp,
};
use calibr::view::{DiffHighlight, DiffTag};

use super::{
    build_affected_outputs_summary, build_inline_review_snapshot, format_value_delta,
    friendly_tool_label, mask_api_key_write_only,
};
use crate::document::{
    compute_scene_mass_props, count_scene_faces, scene_to_io_meshes, upsert_param_patch,
};
use crate::error::AppError;
use crate::state::{CopilotPendingPatch, StudioState};

#[test]
fn mask_api_key_write_only_reveals_only_last_four_chars() {
    assert_eq!(
        mask_api_key_write_only("ol_cloud_demo_masked_sM5P", false),
        "••••••••••••sM5P"
    );
    assert_eq!(mask_api_key_write_only("abcd", false), "••••••••••••");
    assert_eq!(mask_api_key_write_only("", false), "(not set)");
    assert_eq!(mask_api_key_write_only("   ", true), "•••••••••••• (env)");
}

#[test]
fn friendly_tool_label_maps_capabilities_and_workers_cleanly() {
    assert_eq!(
        friendly_tool_label("calibr.doc.apply_cst"),
        "Updating 3D model"
    );
    assert_eq!(
        friendly_tool_label("run_tool:calibr.param.set"),
        "Updating 3D model"
    );
    assert_eq!(
        friendly_tool_label("calibr.material.assign"),
        "Assigning material"
    );
    assert_eq!(
        friendly_tool_label("calibr.sim.fea"),
        "Running strength check"
    );
    assert_eq!(
        friendly_tool_label("calibr.sim.optimize"),
        "Optimizing design"
    );
    assert_eq!(
        friendly_tool_label("calibr.drawing.generate"),
        "Generating 2D drawing"
    );
    assert_eq!(
        friendly_tool_label("calibr.cam.generate"),
        "Generating CNC toolpath"
    );
    assert_eq!(
        friendly_tool_label("calibr.io.export"),
        "Exporting 3D files"
    );
    assert_eq!(
        friendly_tool_label("calibr.io.import"),
        "Importing CAD file"
    );
    assert_eq!(
        friendly_tool_label("calibr.view.camera"),
        "Adjusted camera view"
    );
    assert_eq!(friendly_tool_label("read_state"), "Checking project");
    assert_eq!(
        friendly_tool_label("calibr.hygiene.audit"),
        "Checking printability"
    );
    assert_eq!(
        friendly_tool_label("Worker: Analyst & Mfg · Single objective only..."),
        "Working on task"
    );
}

#[test]
fn format_value_delta_shares_matching_units_and_marks_additions() {
    assert_eq!(format_value_delta(Some("20 mm"), "24 mm"), "20 → 24 mm");
    assert_eq!(format_value_delta(Some("16"), "18 mm"), "16 → 18 mm");
    assert_eq!(format_value_delta(Some("20 mm"), "2 cm"), "20 mm → 2 cm");
    assert_eq!(format_value_delta(Some("40 mm"), "40 mm"), "40 mm");
    assert_eq!(format_value_delta(None, "18 mm"), "+ 18 mm");
}

#[test]
fn inline_review_snapshot_extracts_feature_diff_legend_and_conflict() -> Result<(), AppError> {
    let mut state = StudioState::blank();
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "body 1 \"Bracket\"\n",
        "feature 1 sketch \"Sketch 3\" body=1\n",
        "feature 2 cut \"Cut 1\" body=1 deps=1 {\n",
        "    slot_width = 20 mm\n",
        "    centre_x = 40 mm\n",
        "}\n",
    );
    let doc = CstDocument::parse(src)?;
    state.history.replace_document_undoable(doc, "Load test");
    let expected_hash = state.pending_patch_revision_key();

    let pending = CopilotPendingPatch {
        title: "Widen slot".to_owned(),
        summary: "Widen the slot to 24 mm".to_owned(),
        patch: CstPatch::single(PatchOp::UpdateFeatureParam {
            feature_id: FeatureId(2),
            key: "slot_width".to_owned(),
            value: Some("24 mm".to_owned()),
        }),
        volume_delta_mm3: -420.0,
        mass_delta_g: -1.13,
        dfm_delta: String::new(),
        sf_delta: String::new(),
        fea_comparison: None,
        doc_revision: state.scene_revision,
        expected_doc_hash: expected_hash,
        revision_conflict: false,
    };

    let snap = build_inline_review_snapshot(&state, &pending);
    assert!(snap.target_label.contains("Cut 1 / Sketch 3"));
    assert!(!snap.revision_conflict);
    assert_eq!(
        snap.geometry_legend.as_deref(),
        Some("Additional material removed")
    );
    assert!(
        snap.rows
            .iter()
            .any(|r| r.label == "slot_width" && r.value == "20 → 24 mm" && r.is_delta)
    );

    // Mutating the document invalidates expected_doc_hash immediately.
    state
        .history
        .apply_patch(upsert_param_patch("extra", "5 mm"), "Edit")?;
    let stale_snap = build_inline_review_snapshot(&state, &pending);
    assert!(stale_snap.revision_conflict);

    // Material configuration override emits material legend and row.
    let mut cfg = Configuration::new(ConfigId(1), "Standard");
    cfg.material = Some("Titanium 6Al-4V".to_owned());
    let mat_pending = CopilotPendingPatch {
        title: "Assign Titanium".to_owned(),
        summary: String::new(),
        patch: CstPatch::single(PatchOp::UpsertConfig(Box::new(cfg))),
        volume_delta_mm3: 0.0,
        mass_delta_g: 0.0,
        dfm_delta: String::new(),
        sf_delta: String::new(),
        fea_comparison: None,
        doc_revision: state.scene_revision,
        expected_doc_hash: state.pending_patch_revision_key(),
        revision_conflict: false,
    };
    let mat_snap = build_inline_review_snapshot(&state, &mat_pending);
    assert!(!mat_snap.revision_conflict);
    assert_eq!(
        mat_snap.geometry_legend.as_deref(),
        Some("Material assignment updated")
    );
    assert!(
        mat_snap
            .rows
            .iter()
            .any(|r| r.label == "Material" && r.value == "+ Titanium 6Al-4V" && r.is_delta)
    );

    // InsertFeature negative-kind hint sets removal legend even with zero volume delta.
    let cut_decl = FeatureDecl::new(FeatureId(9), "hole", "Vent Hole");
    let insert_pending = CopilotPendingPatch {
        title: "Add vent hole".to_owned(),
        summary: String::new(),
        patch: CstPatch::single(PatchOp::InsertFeature {
            before: None,
            feature: Box::new(cut_decl),
        }),
        volume_delta_mm3: 0.0,
        mass_delta_g: 0.0,
        dfm_delta: String::new(),
        sf_delta: String::new(),
        fea_comparison: None,
        doc_revision: state.scene_revision,
        expected_doc_hash: state.pending_patch_revision_key(),
        revision_conflict: false,
    };
    let insert_snap = build_inline_review_snapshot(&state, &insert_pending);
    assert!(!insert_snap.revision_conflict);
    assert_eq!(
        insert_snap.geometry_legend.as_deref(),
        Some("Material removal previewed in viewport")
    );
    Ok(())
}

#[test]
fn affected_outputs_summary_tracks_mesh_and_drawing_presence() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    let geom_patch = upsert_param_patch("height", "20 mm");

    assert_eq!(
        build_affected_outputs_summary(&state, &geom_patch),
        "No generated mesh or drawing outputs yet."
    );

    state.sim_mesh_wireframe_lines.push(([0.0; 3], [1.0; 3]));
    assert_eq!(
        build_affected_outputs_summary(&state, &geom_patch),
        "Mesh requires an update."
    );

    let _ = state.rebuild_drawing_sheet(false, true, true)?;
    assert_eq!(
        build_affected_outputs_summary(&state, &geom_patch),
        "Mesh and drawing require an update."
    );

    let lifecycle_patch = CstPatch::single(PatchOp::SetLifecycle(LifecycleState::InReview));
    assert_eq!(
        build_affected_outputs_summary(&state, &lifecycle_patch),
        "No geometry or simulation outputs affected."
    );
    Ok(())
}

#[test]
fn pending_patch_rejects_empty_hash_doc_mutation_and_config_change() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;

    // 1. Empty expected_doc_hash is strictly rejected by both snapshot and approve.
    let empty_hash_patch = CopilotPendingPatch {
        title: "Missing hash".to_owned(),
        summary: String::new(),
        patch: upsert_param_patch("height", "20 mm"),
        volume_delta_mm3: 0.0,
        mass_delta_g: 0.0,
        dfm_delta: String::new(),
        sf_delta: String::new(),
        fea_comparison: None,
        doc_revision: state.scene_revision,
        expected_doc_hash: String::new(),
        revision_conflict: false,
    };
    assert!(build_inline_review_snapshot(&state, &empty_hash_patch).revision_conflict);
    state.copilot.pending_patch = Some(empty_hash_patch);
    assert!(!state.copilot_approve_pending_patch()?);
    assert!(
        state
            .copilot
            .pending_patch
            .as_ref()
            .is_some_and(|p| p.revision_conflict)
    );
    state.copilot_discard_pending_patch();

    // 2. Changing active_config_id after staging triggers a conflict until re-previewed.
    let baseline_scene_bodies = state.scene.bodies.clone();
    let patch = upsert_param_patch("height", "22 mm");
    state.copilot_stage_dry_run_patch("Raise height", "16 → 22 mm", patch, "OK", "SF +10%")?;
    // Growing height tags the modified body in preview_ghost_bodies without mutating scene.bodies.
    assert_eq!(state.scene.bodies, baseline_scene_bodies);
    assert!(
        state
            .copilot
            .preview_ghost_bodies
            .values()
            .any(|b| b.diff_tag == DiffTag::Modified && b.diff_highlight == DiffHighlight::Added)
    );

    let next_cfg = match state.active_config_id {
        Some(ConfigId(1)) => Some(ConfigId(2)),
        _ => Some(ConfigId(1)),
    };
    state.active_config_id = next_cfg;

    let staged_ref = state
        .copilot
        .pending_patch
        .as_ref()
        .ok_or_else(|| AppError::Render("expected pending patch to be staged".to_owned()))?;
    assert!(build_inline_review_snapshot(&state, staged_ref).revision_conflict);
    assert!(!state.copilot_approve_pending_patch()?);
    assert!(
        state
            .copilot
            .pending_patch
            .as_ref()
            .is_some_and(|p| p.revision_conflict)
    );
    assert!(
        state
            .toast
            .as_ref()
            .is_some_and(|(is_err, msg)| *is_err && msg.contains("configuration"))
    );

    // Re-previewing refreshes hash + active_config_id and permits approval.
    state.copilot_repreview_pending_patch()?;
    assert_eq!(state.scene.bodies, baseline_scene_bodies);
    assert!(
        state
            .copilot
            .preview_ghost_bodies
            .values()
            .any(|b| b.diff_tag == DiffTag::Modified && b.diff_highlight == DiffHighlight::Added)
    );
    assert!(
        state
            .copilot
            .pending_patch
            .as_ref()
            .is_some_and(|p| !p.revision_conflict)
    );
    assert!(state.copilot_approve_pending_patch()?);
    assert!(state.copilot.pending_patch.is_none());
    assert!(state.copilot.preview_ghost_bodies.is_empty());
    assert!(
        state
            .scene
            .bodies
            .values()
            .all(|b| b.diff_highlight == DiffHighlight::None && b.diff_tag == DiffTag::Unchanged)
    );
    Ok(())
}

fn added_boss_body_patch(state: &mut StudioState, ghost_bid: BodyId) -> CstPatch {
    let fid = state.next_feature_id();
    let mut params = BTreeMap::new();
    params.insert("plane".to_owned(), "xy".to_owned());
    params.insert(
        "points".to_owned(),
        "[[0 mm, 0 mm], [20 mm, 0 mm], [20 mm, 20 mm], [0 mm, 20 mm]]".to_owned(),
    );
    params.insert("distance".to_owned(), "12 mm".to_owned());
    let mut decl = FeatureDecl::new(fid, "extrude", "Boss Extrude").with_params(params);
    decl.body = Some(ghost_bid);

    CstPatch {
        ops: vec![
            PatchOp::UpsertBody {
                id: ghost_bid,
                name: "Preview Boss".to_owned(),
            },
            PatchOp::InsertFeature {
                before: None,
                feature: Box::new(decl),
            },
        ],
    }
}

#[test]
fn staging_added_body_patch_creates_ghost_preview_and_discard_cleans_up() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    let baseline_scene_bodies = state.scene.bodies.clone();
    let baseline_count = state.scene.bodies.len();
    assert!(baseline_count >= 1);

    let ghost_bid = BodyId(99);
    let patch = added_boss_body_patch(&mut state, ghost_bid);

    state.copilot_stage_dry_run_patch(
        "Add boss body",
        "Create 20x20x12 mm boss body",
        patch,
        "DFM PASS",
        "SF +5%",
    )?;

    let ghost = state
        .copilot
        .preview_ghost_bodies
        .get(&ghost_bid)
        .ok_or_else(|| {
            AppError::Render(
                "expected temporary ghost preview body in preview_ghost_bodies".to_owned(),
            )
        })?;
    assert_eq!(ghost.diff_tag, DiffTag::Added);
    assert_eq!(ghost.diff_highlight, DiffHighlight::Added);
    assert!(ghost.local_aabb.is_some());
    assert_eq!(state.scene.bodies, baseline_scene_bodies);
    assert!(!state.scene.bodies.contains_key(&ghost_bid));
    assert_eq!(state.scene.bodies.len(), baseline_count);

    state.copilot_discard_pending_patch();

    assert!(state.copilot.pending_patch.is_none());
    assert!(state.copilot.preview_ghost_bodies.is_empty());
    assert_eq!(state.scene.bodies, baseline_scene_bodies);
    assert!(!state.scene.bodies.contains_key(&ghost_bid));
    assert_eq!(state.scene.bodies.len(), baseline_count);
    assert!(
        state
            .scene
            .bodies
            .values()
            .all(|b| b.diff_highlight == DiffHighlight::None && b.diff_tag == DiffTag::Unchanged)
    );
    Ok(())
}

#[test]
fn staged_ghost_body_leaves_mass_props_io_meshes_and_face_count_unchanged() -> Result<(), AppError>
{
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;

    let mass_before = compute_scene_mass_props(&state.scene);
    let meshes_before = scene_to_io_meshes(&state.scene);
    let faces_before = count_scene_faces(&state.scene);

    let ghost_bid = BodyId(99);
    let patch = added_boss_body_patch(&mut state, ghost_bid);

    state.copilot_stage_dry_run_patch(
        "Add boss body",
        "Create 20x20x12 mm boss body",
        patch,
        "DFM PASS",
        "SF +5%",
    )?;
    assert!(state.copilot.preview_ghost_bodies.contains_key(&ghost_bid));

    assert_eq!(compute_scene_mass_props(&state.scene), mass_before);
    assert_eq!(scene_to_io_meshes(&state.scene), meshes_before);
    assert_eq!(count_scene_faces(&state.scene), faces_before);
    Ok(())
}

#[test]
fn inline_review_snapshot_includes_before_after_fea_comparison() -> Result<(), AppError> {
    use crate::state::CopilotFeaComparison;
    use calibr::ai::FeaMetricSnapshot;

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    let pending = CopilotPendingPatch {
        title: "Optimize height: 10.00 -> 24.00 mm".to_owned(),
        summary: "Min FOS >= 2.50 met in 4 FEA eval(s)".to_owned(),
        patch: upsert_param_patch("height", "24 mm"),
        volume_delta_mm3: 1000.0,
        mass_delta_g: 2.7,
        dfm_delta: String::new(),
        sf_delta: "Min FOS 1.20 -> 2.65".to_owned(),
        fea_comparison: Some(CopilotFeaComparison {
            before: FeaMetricSnapshot {
                min_fos: 1.20,
                peak_vm_mpa: 230.0,
                max_disp_mm: 0.450,
                mass_g: 27.0,
                volume_mm3: 10_000.0,
            },
            after: FeaMetricSnapshot {
                min_fos: 2.65,
                peak_vm_mpa: 104.2,
                max_disp_mm: 0.120,
                mass_g: 64.8,
                volume_mm3: 24_000.0,
            },
            iterations: 4,
            converged: true,
            goal_summary: "Min FOS >= 2.50".to_owned(),
        }),
        doc_revision: state.scene_revision,
        expected_doc_hash: state.pending_patch_revision_key(),
        revision_conflict: false,
    };

    let snap = build_inline_review_snapshot(&state, &pending);
    assert!(!snap.target_label.contains("->"));
    assert!(snap.target_label.contains('\u{2192}'));
    assert!(
        !snap.rows.iter().any(|r| r.label == "Safety SF"),
        "Safety SF row must be omitted when Before / After FEA table is present"
    );
    let fea_cmp = snap
        .fea_comparison
        .ok_or_else(|| AppError::Render("expected inline fea_comparison".to_owned()))?;
    assert_eq!(fea_cmp.status_label, "Min FOS >= 2.50 (4 evals)");
    assert_eq!(fea_cmp.rows.len(), 4);
    assert_eq!(fea_cmp.rows[0].label, "Min FOS");
    assert_eq!(fea_cmp.rows[0].transition, "1.20 → 2.65");
    assert_eq!(fea_cmp.rows[1].label, "Peak VM");
    assert_eq!(fea_cmp.rows[2].label, "Max Disp");
    assert_eq!(fea_cmp.rows[3].label, "Mass");

    let mut non_converged_pending = pending;
    if let Some(ref mut cmp) = non_converged_pending.fea_comparison {
        cmp.converged = false;
        cmp.iterations = 6;
    }
    let non_conv_snap = build_inline_review_snapshot(&state, &non_converged_pending);
    let non_conv_cmp = non_conv_snap
        .fea_comparison
        .ok_or_else(|| AppError::Render("expected non-converged fea_comparison".to_owned()))?;
    assert_eq!(
        non_conv_cmp.status_label,
        "Min FOS >= 2.50 (best of 6 evals)"
    );
    Ok(())
}

#[test]
fn staging_modified_body_patch_tessellates_post_patch_ghost_with_active_density()
-> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;

    let (bid, baseline_body) = state
        .scene
        .bodies
        .iter()
        .next()
        .map(|(&id, body)| (id, body.clone()))
        .ok_or_else(|| AppError::Render("expected baseline body in evaluated scene".to_owned()))?;
    let (_, scene_bmax) = baseline_body
        .local_aabb
        .ok_or_else(|| AppError::Render("expected baseline body local_aabb".to_owned()))?;
    let baseline_scene_bodies = state.scene.bodies.clone();

    let patch = upsert_param_patch("height", "24 mm");
    state.copilot_stage_dry_run_patch("Grow height", "16 -> 24 mm", patch, "OK", "SF +")?;

    // Live scene remains untouched while ghost holds post-patch tessellated geometry.
    assert_eq!(state.scene.bodies, baseline_scene_bodies);
    let ghost = state
        .copilot
        .preview_ghost_bodies
        .get(&bid)
        .ok_or_else(|| AppError::Render("expected modified ghost body preview".to_owned()))?;
    assert_eq!(ghost.diff_tag, DiffTag::Modified);
    assert_eq!(ghost.diff_highlight, DiffHighlight::Added);

    let (_, ghost_bmax) = ghost
        .local_aabb
        .ok_or_else(|| AppError::Render("expected ghost body local_aabb".to_owned()))?;
    assert!(
        (scene_bmax[2] - 16.0).abs() < 1e-3,
        "expected baseline scene max Z ~ 16.0 mm, got {}",
        scene_bmax[2]
    );
    assert!(
        (ghost_bmax[2] - 24.0).abs() < 1e-3,
        "expected post-patch ghost max Z ~ 24.0 mm, got {}",
        ghost_bmax[2]
    );
    assert!(ghost.mesh.welded_positions.iter().any(|p| p[2] > 23.5));
    assert!(
        baseline_body
            .mesh
            .welded_positions
            .iter()
            .all(|p| p[2] < 16.5)
    );
    assert_ne!(
        ghost.mesh.welded_positions,
        baseline_body.mesh.welded_positions
    );

    // Review card mass delta uses the active study material density (2700 kg/m^3 Aluminum).
    let pending = state
        .copilot
        .pending_patch
        .as_ref()
        .ok_or_else(|| AppError::Render("expected staged pending_patch".to_owned()))?;
    let density = state.active_material_density_kg_m3();
    assert!((density - 2_700.0).abs() < 1e-3);
    let expected_mass_delta_g = pending.volume_delta_mm3 * density * 1e-6;
    assert!(
        (pending.mass_delta_g - expected_mass_delta_g).abs() < 1e-3,
        "expected mass_delta_g {expected_mass_delta_g:.2} g, got {:.2} g",
        pending.mass_delta_g
    );
    Ok(())
}

#[test]
fn apply_cst_patch_invalidates_ghost_previews_and_marks_revision_conflict() -> Result<(), AppError>
{
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;

    state.copilot_stage_dry_run_patch(
        "Raise height",
        "16 -> 24 mm",
        upsert_param_patch("height", "24 mm"),
        "OK",
        "SF +",
    )?;
    assert!(!state.copilot.preview_ghost_bodies.is_empty());
    assert!(
        state
            .copilot
            .pending_patch
            .as_ref()
            .is_some_and(|p| !p.revision_conflict)
    );

    state.apply_cst_patch(upsert_param_patch("width", "96 mm"), "Manual param edit")?;
    assert!(state.copilot.preview_ghost_bodies.is_empty());
    assert!(
        state
            .copilot
            .pending_patch
            .as_ref()
            .is_some_and(|p| p.revision_conflict)
    );
    Ok(())
}
