//! Assistant (copilot) state tests.

use calibr::model::CstDocument;
use calibr::view::{ShadingMode, StandardView};
#[cfg(not(target_arch = "wasm32"))]
use calibr_axp::CameraCommand;
use calibr_axp::StudioAction;

use crate::document::{CommandHistory, DEFAULT_UNDO_CAPACITY, upsert_param_patch};
use crate::error::AppError;
use crate::settings::MIN_CONTEXT_WINDOW_TOKENS;
use crate::state::{
    CopilotMessage, CopilotPlaybookKind, CopilotTab, InspectorPanel, SidebarDragItem, StudioState,
    WorkspaceMode, format_token_count,
};

#[test]
fn copilot_playbooks_drawing_review_sketch_tutor_and_dry_run_ghost_diff() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    state.toggle_copilot();
    assert!(state.copilot.open);

    // 1. Pre-Release Drawing Review playbook
    let draw_msg = state.copilot_run_playbook(CopilotPlaybookKind::PreReleaseDrawingReview)?;
    assert!(draw_msg.contains("Drawing Review"));
    assert!(draw_msg.contains("title_block=OK"));

    // 2. Sketch & Rebuild Tutor playbook + dry_run ghost diff preview
    state.sketch_add_line(25.0)?;
    let tutor_msg = state.copilot_run_playbook(CopilotPlaybookKind::SketchAndRebuildTutor)?;
    assert!(tutor_msg.contains("Sketch & Rebuild Tutor"));
    assert!(state.copilot.pending_patch.is_some());

    // Approving commits as 1 Ctrl+Z-undoable transaction.
    let before_undo = state.history.undo_stack.undo_len();
    assert!(state.copilot_approve_pending_patch()?);
    assert!(state.copilot.pending_patch.is_none());
    assert_eq!(state.history.undo_stack.undo_len(), before_undo + 1);
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn copilot_executes_axp_host_for_drawing_and_tooling_review() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;

    let draw_reply = state.copilot_run_playbook(CopilotPlaybookKind::PreReleaseDrawingReview)?;
    assert!(draw_reply.contains("Drawing Review"));
    assert!(draw_reply.contains("AXP["));

    let hygiene_reply = state.copilot_run_playbook(CopilotPlaybookKind::HygieneAudit)?;
    assert!(hygiene_reply.contains("Hygiene Audit"));
    assert!(hygiene_reply.contains("AXP["));

    let tooling_reply = state.copilot_run_playbook(CopilotPlaybookKind::ToolingReview)?;
    assert!(tooling_reply.contains("Tooling Review"));
    assert!(tooling_reply.contains("AXP["));
    assert!(matches!(state.inspector, InspectorPanel::MoldTooling(_)));
    assert_eq!(state.scene.shading, ShadingMode::DraftAngle);
    Ok(())
}

#[test]
fn assistant_esc_hides_without_clearing_history_and_recall_preserves_draft() {
    let mut state = StudioState::default();
    state.toggle_copilot();
    assert!(state.copilot.open);
    state.copilot.messages.push(CopilotMessage {
        is_user: true,
        text: "check wall thickness".to_owned(),
        tool_traces: Vec::new(),
        traces_expanded: false,
        turn_elapsed_ms: None,
    });
    state.copilot.is_running = true;
    state.copilot.prompt_history = vec!["first".to_owned(), "second".to_owned()];
    state.copilot.prompt_input = "draft in progress".to_owned();

    state.assistant_recall_history(true);
    assert_eq!(state.copilot.prompt_input, "second");
    state.assistant_recall_history(true);
    assert_eq!(state.copilot.prompt_input, "first");
    state.assistant_recall_history(false);
    assert_eq!(state.copilot.prompt_input, "second");
    state.assistant_recall_history(false);
    assert_eq!(state.copilot.prompt_input, "draft in progress");

    state.dismiss_overlays();
    assert!(!state.copilot.open);
    assert_eq!(state.copilot.messages.len(), 1);
    assert!(state.copilot.is_running);
}

#[test]
fn assistant_pending_patch_detects_revision_conflict_and_repreviews() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let patch = upsert_param_patch("height", "20 mm");
    state.copilot_stage_dry_run_patch("Update height", "16 -> 20 mm", patch, "OK", "SF +15%")?;
    // Mutate document after preview staging.
    state.apply_cst_patch(upsert_param_patch("width", "90 mm"), "Edit width")?;

    let applied = state.copilot_approve_pending_patch()?;
    assert!(!applied);
    assert!(
        state
            .copilot
            .pending_patch
            .as_ref()
            .is_some_and(|p| p.revision_conflict)
    );

    state.copilot_repreview_pending_patch()?;
    assert!(
        state
            .copilot
            .pending_patch
            .as_ref()
            .is_some_and(|p| !p.revision_conflict)
    );
    assert!(state.copilot_approve_pending_patch()?);
    assert!(state.copilot.pending_patch.is_none());
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn assistant_detach_server_binds_loopback_with_random_token() -> Result<(), AppError> {
    let mut state = StudioState::default();
    let (endpoint, token) = state.assistant_start_detach_server()?;
    assert!(endpoint.starts_with("http://127.0.0.1:"));
    let hex = token.strip_prefix("ct_").ok_or_else(|| {
        AppError::Render(format!(
            "expected axp_core::CapToken `ct_` prefix, got `{token}`"
        ))
    })?;
    assert_eq!(hex.len(), 64);
    assert!(
        hex.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
        "expected 64 lowercase hex chars after `ct_` prefix"
    );
    assert_eq!(
        state.copilot.detached_endpoint.as_deref(),
        Some(endpoint.as_str())
    );

    let (_endpoint2, token2) = state.assistant_start_detach_server()?;
    assert_ne!(token, token2, "expected distinct random CapTokens per call");
    Ok(())
}

#[test]
fn assistant_attach_dragged_item_deduplicates_mentions_and_opens_chat_tab() {
    let mut state = StudioState::default();
    state.copilot.open = false;
    state.copilot.active_tab = CopilotTab::Settings;

    let feat = SidebarDragItem::Feature {
        name: "Shaft Bore".to_owned(),
        id: 4,
    };
    state.sidebar_drag_item = Some(feat.clone());
    let tok_feat = state.assistant_attach_dragged_item(feat.clone());
    assert_eq!(tok_feat, "@feature:Shaft_Bore");
    assert!(state.copilot.open);
    assert_eq!(state.copilot.active_tab, CopilotTab::Chat);
    assert!(state.sidebar_drag_item.is_none());
    assert_eq!(state.copilot.attached_mentions, vec!["@feature:Shaft_Bore"]);
    assert_eq!(state.copilot.prompt_input.trim(), "@feature:Shaft_Bore");

    // Attaching the same feature again must not duplicate the chip or prompt token.
    let _ = state.assistant_attach_dragged_item(feat);
    assert_eq!(state.copilot.attached_mentions.len(), 1);
    assert_eq!(
        state
            .copilot
            .prompt_input
            .split_whitespace()
            .filter(|t| *t == "@feature:Shaft_Bore")
            .count(),
        1
    );

    let body_tok = state.assistant_attach_dragged_item(SidebarDragItem::Body {
        name: "Bearing Clamp".to_owned(),
        id: 2,
    });
    assert_eq!(body_tok, "@body:Bearing_Clamp");

    let param_tok = state.assistant_attach_dragged_item(SidebarDragItem::Parameter {
        name: "wall".to_owned(),
        value: "12 mm".to_owned(),
    });
    assert_eq!(param_tok, "@param:wall");

    let comp_tok = state.assistant_attach_dragged_item(SidebarDragItem::Component {
        name: "Sub Assembly A".to_owned(),
    });
    assert_eq!(comp_tok, "@component:Sub_Assembly_A");

    assert_eq!(
        state.copilot.attached_mentions,
        vec![
            "@feature:Shaft_Bore",
            "@body:Bearing_Clamp",
            "@param:wall",
            "@component:Sub_Assembly_A",
        ]
    );
    assert!(state.copilot.prompt_input.contains("@feature:Shaft_Bore"));
    assert!(state.copilot.prompt_input.contains("@body:Bearing_Clamp"));
    assert!(state.copilot.prompt_input.contains("@param:wall"));
    assert!(
        state
            .copilot
            .prompt_input
            .contains("@component:Sub_Assembly_A")
    );
}

#[test]
fn assistant_active_context_summary_includes_workbench_selection_history_and_params()
-> Result<(), AppError> {
    let mut state = StudioState::with_start_hub();
    state.open_sample("mounting-bracket")?;
    state.set_workspace(WorkspaceMode::Sim);
    for row in &mut state.features {
        row.is_selected = row.label == "Shaft Bore";
    }
    state.selection_label = "Feature: Shaft Bore".to_owned();

    #[cfg(not(target_arch = "wasm32"))]
    let temp_dir =
        std::env::temp_dir().join(format!("calibr-app-ctx-summary-{}", std::process::id()));
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::fs::create_dir_all(&temp_dir)?;
        let doc_path = temp_dir.join("bracket.calibr");
        std::fs::write(&doc_path, "calibr 1\n")?;
        std::fs::write(temp_dir.join("housing.step"), "ISO-10303-21;\n")?;
        std::fs::write(temp_dir.join("scan.stl"), "solid\n")?;
        std::fs::write(temp_dir.join("notes.txt"), "ignored\n")?;
        state.history.file_path = Some(doc_path);
    }

    let summary = state.assistant_active_context_summary();
    assert!(summary.contains("Workbench: Sim"));
    assert!(summary.contains("Shaft Bore"));
    assert!(summary.contains("Machined Bracket"));
    assert!(summary.contains("Feature History"));
    assert!(summary.contains("L-Flange Base"));
    assert!(summary.contains("Parameters"));
    assert!(summary.contains("flange_w = 64"));
    assert!(summary.contains("wall = 12"));
    assert_eq!(state.assistant_active_item_label(), "Shaft Bore");

    #[cfg(not(target_arch = "wasm32"))]
    {
        assert!(summary.contains("Workspace CAD Files"));
        assert!(summary.contains("bracket.calibr"));
        assert!(summary.contains("housing.step"));
        assert!(summary.contains("scan.stl"));
        assert!(!summary.contains("notes.txt"));
        let _ = std::fs::remove_dir_all(&temp_dir);
    }
    Ok(())
}

#[test]
fn context_meter_formatting_and_window_limit_updates() -> Result<(), AppError> {
    assert_eq!(format_token_count(0), "0");
    assert_eq!(format_token_count(512), "512");
    assert_eq!(format_token_count(4_200), "4.2k");
    assert_eq!(format_token_count(26_400), "26.4k");
    assert_eq!(format_token_count(8_100), "8.1k");
    assert_eq!(format_token_count(32_000), "32k");
    assert_eq!(format_token_count(128_000), "128k");

    let mut state = StudioState::default();
    state.copilot.update_context_budget(4_200, 32_000, 1);
    assert_eq!(state.copilot.context_used_tokens, 4_200);
    assert_eq!(state.copilot.context_limit_tokens, 32_000);
    assert_eq!(state.copilot.context_percent, 13);
    assert_eq!(state.copilot.compacted_count, 1);
    assert_eq!(state.copilot.context_meter_label(), "4.2k / 32k · 13%");

    // Clamping floor at MIN_CONTEXT_WINDOW_TOKENS (4096)
    state.copilot.update_context_budget(2_048, 1_024, 0);
    assert_eq!(
        state.copilot.context_limit_tokens,
        MIN_CONTEXT_WINDOW_TOKENS
    );
    assert_eq!(state.copilot.context_percent, 50);

    // Switching profiles syncs context_limit_tokens from profile.context_window_tokens.
    state.assistant_select_profile("openai");
    assert_eq!(state.copilot.context_limit_tokens, 128_000);

    // Updating profile.context_window_tokens reflects in effective_llm_config and meter.
    if let Some(prof) = state.copilot.settings.profiles.get_mut("openai") {
        prof.context_window_tokens = 2_048;
    }
    state.copilot.sync_context_limit_from_settings();
    assert_eq!(
        state.copilot.context_limit_tokens,
        MIN_CONTEXT_WINDOW_TOKENS
    );
    let (cfg, _) = state.copilot.settings.effective_llm_config();
    assert_eq!(cfg.context_limit_tokens, MIN_CONTEXT_WINDOW_TOKENS);

    // Bidirectional CAD sync applies CST edits and skips no-op syncs.
    let _ = state.evaluate_and_sync_scene()?;
    let original_cst = state.history.doc.to_canonical_text();
    assert!(!state.sync_document_from_assistant_cst(&original_cst)?);

    let edited_cst = original_cst.replace("80 mm", "110 mm");
    assert_ne!(edited_cst, original_cst);
    assert!(state.sync_document_from_assistant_cst(&edited_cst)?);
    assert!(state.history.doc.to_canonical_text().contains("110 mm"));
    assert!(state.history.dirty);
    Ok(())
}

#[test]
fn sync_document_from_assistant_cst_supports_single_step_undo_and_atomic_rollback()
-> Result<(), AppError> {
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    state.sync_params_from_history();
    let initial_cst = state.history.doc.to_canonical_text();
    let initial_params = state.params.clone();
    let initial_undo_len = state.history.undo_stack.undo_len();

    // 1. Valid Assistant CST change is undoable in 1 step and redoable in 1 step.
    let modified_cst = initial_cst.replace("80 mm", "120 mm");
    assert_ne!(modified_cst, initial_cst);
    assert!(state.sync_document_from_assistant_cst(&modified_cst)?);
    assert_eq!(state.history.doc.to_canonical_text(), modified_cst);
    assert_eq!(state.history.undo_stack.undo_len(), initial_undo_len + 1);

    assert!(state.undo()?);
    assert_eq!(state.history.doc.to_canonical_text(), initial_cst);
    assert_eq!(state.params, initial_params);

    assert!(state.redo()?);
    assert_eq!(state.history.doc.to_canonical_text(), modified_cst);

    // 2. Failing evaluation rolls back history, params, and last_eval atomically.
    let before_err_cst = state.history.doc.to_canonical_text();
    let before_err_params = state.params.clone();
    let before_err_undo_len = state.history.undo_stack.undo_len();
    let before_err_has_eval = state.last_eval.is_some();
    let broken_eval_cst =
        before_err_cst.replace("param width = 120 mm", "param width = nonexistent_var + 1");
    assert_ne!(broken_eval_cst, before_err_cst);
    assert!(
        state
            .sync_document_from_assistant_cst(&broken_eval_cst)
            .is_err()
    );
    assert_eq!(state.history.doc.to_canonical_text(), before_err_cst);
    assert_eq!(state.params, before_err_params);
    assert_eq!(state.history.undo_stack.undo_len(), before_err_undo_len);
    assert_eq!(state.last_eval.is_some(), before_err_has_eval);
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn apply_assistant_camera_command_applies_preset_before_focus_fit_bounds() -> Result<(), AppError> {
    let mut state = StudioState {
        viewport_size: (1200, 800),
        ..Default::default()
    };
    let _ = state.evaluate_and_sync_scene()?;
    let bid = *state
        .scene
        .bodies
        .keys()
        .next()
        .ok_or_else(|| AppError::Render("missing CST body".to_string()))?;

    let mut expected_cam = state.scene.camera;
    let bbox = state.scene.bounding_box();
    expected_cam.snap_view(StandardView::Front, bbox);
    if let Some((bmin, bmax)) = bbox {
        expected_cam.fit_bounds(bmin, bmax, 1200.0 / 800.0);
    }

    let cmd = CameraCommand {
        preset: Some("front".to_owned()),
        focus_body_id: Some(bid.0),
        orbit_yaw_deg: None,
        orbit_pitch_deg: None,
        zoom_factor: None,
        reason: None,
    };
    state.apply_assistant_camera_command(&cmd);
    for k in 0..3 {
        assert!(
            (state.scene.camera.eye[k] - expected_cam.eye[k]).abs() < 1e-6,
            "eye[{k}] mismatch: got {}, expected {}",
            state.scene.camera.eye[k],
            expected_cam.eye[k]
        );
        assert!(
            (state.scene.camera.target[k] - expected_cam.target[k]).abs() < 1e-6,
            "target[{k}] mismatch: got {}, expected {}",
            state.scene.camera.target[k],
            expected_cam.target[k]
        );
    }
    Ok(())
}

#[test]
fn assistant_optimize_cantilever_benchmark_discard_approve_and_undo() -> Result<(), AppError> {
    let cantilever_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param length = 100 mm\n",
        "param width = 10 mm\n",
        "param height = 10 mm\n",
        "body 1 \"Cantilever Bracket\"\n",
        "feature 1 box \"Beam\" body=1 {\n",
        "    dx = length\n",
        "    dy = width\n",
        "    dz = height\n",
        "}\n",
    );
    let doc = CstDocument::parse(cantilever_src)?;
    let mut state = StudioState::blank();
    state.history = CommandHistory::new(doc, DEFAULT_UNDO_CAPACITY);
    state.sync_params_from_history();
    let _ = state.evaluate_and_sync_scene()?;
    state.sim_set_fixed_support(Some("X-min"), None)?;
    state.sim_set_load(Some([0.0, 0.0, -2000.0]), Some("X-max"), None)?;

    let baseline_doc_hash = state.history.doc.content_hash();
    let baseline_doc_text = state.history.doc.to_text();
    let baseline_scene_bodies = state.scene.bodies.clone();
    let baseline_undo_len = state.history.undo_stack.undo_len();
    let baseline_height_expr = state
        .history
        .doc
        .params()
        .into_iter()
        .find(|p| p.name == "height")
        .map(|p| p.expr.clone())
        .ok_or_else(|| AppError::Render("missing baseline height param".to_owned()))?;

    // 1. Run closed-loop design optimization -> must converge without mutating CST/scene.
    let opt_res = state.dispatch_action(&StudioAction::AssistantOptimizeDesign {
        min_fos: Some(2.5),
        max_disp_mm: None,
        max_mass_g: None,
        target_param: Some("height".to_owned()),
        max_iters: Some(10),
        material: None,
        load_newtons: None,
        fixed_set: None,
        load_set: None,
        target_edge_mm: None,
    })?;
    assert!(opt_res.ok);
    assert_eq!(opt_res.data["converged"].as_bool(), Some(true));
    assert_eq!(opt_res.data["status"].as_str(), Some("converged"));
    assert_eq!(opt_res.data["dry_run"].as_bool(), Some(true));
    let before_fos = opt_res.data["before"]["min_fos"]
        .as_f64()
        .ok_or_else(|| AppError::Render("missing before.min_fos".to_owned()))?;
    let after_fos = opt_res.data["after"]["min_fos"]
        .as_f64()
        .ok_or_else(|| AppError::Render("missing after.min_fos".to_owned()))?;
    let before_vm = opt_res.data["before"]["peak_vm_mpa"]
        .as_f64()
        .ok_or_else(|| AppError::Render("missing before.peak_vm_mpa".to_owned()))?;
    let after_vm = opt_res.data["after"]["peak_vm_mpa"]
        .as_f64()
        .ok_or_else(|| AppError::Render("missing after.peak_vm_mpa".to_owned()))?;
    assert!(
        before_fos < 2.0,
        "expected under-spec before.min_fos < 2.0, got {before_fos}"
    );
    assert!(
        after_fos >= 2.5,
        "expected converged after.min_fos >= 2.5, got {after_fos}"
    );
    assert!(
        after_vm < before_vm,
        "expected peak VM stress reduction: after={after_vm} vs before={before_vm}"
    );

    {
        let pending =
            state.copilot.pending_patch.as_ref().ok_or_else(|| {
                AppError::Render("expected pending_patch to be staged".to_owned())
            })?;
        let cmp = pending.fea_comparison.as_ref().ok_or_else(|| {
            AppError::Render("expected fea_comparison on pending_patch".to_owned())
        })?;
        assert!(cmp.converged);
        assert!(cmp.before.min_fos < 2.0);
        assert!(cmp.after.min_fos >= 2.5);
        assert!(cmp.after.peak_vm_mpa < cmp.before.peak_vm_mpa);
    }
    assert!(!state.copilot.preview_ghost_bodies.is_empty());
    assert_eq!(state.history.doc.content_hash(), baseline_doc_hash);
    assert_eq!(state.scene.bodies, baseline_scene_bodies);

    // 2. Discard clears staged preview and ghosts with zero CST or undo mutation.
    let discard_res = state.dispatch_action(&StudioAction::AssistantDiscardPendingPatch)?;
    assert!(discard_res.ok);
    assert!(state.copilot.pending_patch.is_none());
    assert!(state.copilot.preview_ghost_bodies.is_empty());
    assert_eq!(state.history.doc.content_hash(), baseline_doc_hash);
    assert_eq!(state.history.doc.to_text(), baseline_doc_text);
    assert_eq!(state.history.undo_stack.undo_len(), baseline_undo_len);

    // 3. Re-optimize and Approve -> commits 1 undoable step, updates height, and passes live FEA.
    let opt_res2 = state.dispatch_action(&StudioAction::AssistantOptimizeDesign {
        min_fos: Some(2.5),
        max_disp_mm: None,
        max_mass_g: None,
        target_param: Some("height".to_owned()),
        max_iters: Some(10),
        material: None,
        load_newtons: None,
        fixed_set: None,
        load_set: None,
        target_edge_mm: None,
    })?;
    assert_eq!(opt_res2.data["converged"].as_bool(), Some(true));
    assert!(state.copilot.pending_patch.is_some());

    let approve_res = state.dispatch_action(&StudioAction::AssistantApprovePendingPatch)?;
    assert!(approve_res.ok);
    assert_eq!(approve_res.data["applied"].as_bool(), Some(true));
    assert!(state.copilot.pending_patch.is_none());
    assert!(state.copilot.preview_ghost_bodies.is_empty());
    assert_eq!(state.history.undo_stack.undo_len(), baseline_undo_len + 1);
    let updated_height_expr = state
        .history
        .doc
        .params()
        .into_iter()
        .find(|p| p.name == "height")
        .map(|p| p.expr.clone())
        .ok_or_else(|| AppError::Render("missing updated height param".to_owned()))?;
    assert_ne!(updated_height_expr, baseline_height_expr);

    let _live_peak_vm = state.run_live_fea()?;
    let live_min_fos = state.sim_setup.min_fos.ok_or_else(|| {
        AppError::Render("missing sim_setup.min_fos after run_live_fea".to_owned())
    })?;
    assert!(
        live_min_fos >= 2.5,
        "expected live FEA min_fos >= 2.5 after Approve, got {live_min_fos}"
    );

    // 4. Undo restores baseline height and CstDocument hash/text.
    assert!(state.undo()?);
    let restored_height_expr = state
        .history
        .doc
        .params()
        .into_iter()
        .find(|p| p.name == "height")
        .map(|p| p.expr.clone())
        .ok_or_else(|| AppError::Render("missing restored height param".to_owned()))?;
    assert_eq!(restored_height_expr, baseline_height_expr);
    assert_eq!(state.history.doc.to_text(), baseline_doc_text);
    assert_eq!(state.history.doc.content_hash(), baseline_doc_hash);
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn prepare_live_action_offloads_assistant_optimize_and_playbook_and_rejects_stale_commit()
-> Result<(), AppError> {
    use crate::state::compute::{PreparedComputeJob, PreparedLiveAction, execute_compute_job};

    let cantilever_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param length = 100 mm\n",
        "param width = 10 mm\n",
        "param height = 10 mm\n",
        "body 1 \"Cantilever Bracket\"\n",
        "feature 1 box \"Beam\" body=1 {\n",
        "    dx = length\n",
        "    dy = width\n",
        "    dz = height\n",
        "}\n",
    );
    let doc = CstDocument::parse(cantilever_src)?;
    let mut state = StudioState::blank();
    state.history = CommandHistory::new(doc, DEFAULT_UNDO_CAPACITY);
    state.sync_params_from_history();
    let _ = state.evaluate_and_sync_scene()?;
    state.sim_set_fixed_support(Some("X-min"), None)?;
    state.sim_set_load(Some([0.0, 0.0, -2000.0]), Some("X-max"), None)?;

    let baseline_doc_hash = state.history.doc.content_hash();
    let baseline_scene_bodies = state.scene.bodies.clone();
    let msg_count_initial = state.copilot.messages.len();

    // 1. Live AssistantOptimizeDesign must offload off-thread rather than running Immediate.
    let opt_action = StudioAction::AssistantOptimizeDesign {
        min_fos: Some(2.5),
        max_disp_mm: None,
        max_mass_g: None,
        target_param: Some("height".to_owned()),
        max_iters: Some(10),
        material: None,
        load_newtons: None,
        fixed_set: None,
        load_set: None,
        target_edge_mm: None,
    };
    let opt_job = match state.prepare_live_action(&opt_action) {
        PreparedLiveAction::Offloaded(job) => job,
        PreparedLiveAction::Immediate(_) => {
            return Err(AppError::Render(
                "expected AssistantOptimizeDesign to return PreparedLiveAction::Offloaded"
                    .to_owned(),
            ));
        }
    };
    match &*opt_job {
        PreparedComputeJob::AssistantOptimizeDesign {
            job,
            is_playbook: false,
            post_chat_message: false,
            ..
        } => {
            assert!(
                job.target_edge_mm <= 5.0,
                "expected bounded target_edge_mm <= 5.0 mm on 10 mm thick cantilever, got {}",
                job.target_edge_mm
            );
        }
        other => {
            return Err(AppError::Render(format!(
                "unexpected PreparedComputeJob variant: {other:?}"
            )));
        }
    }

    let opt_outcome = execute_compute_job(*opt_job);
    let opt_res = state.apply_compute_result(opt_outcome)?;
    assert!(opt_res.ok);
    assert_eq!(opt_res.data["converged"].as_bool(), Some(true));
    assert_eq!(opt_res.data["dry_run"].as_bool(), Some(true));
    assert!(
        state
            .copilot
            .pending_patch
            .as_ref()
            .is_some_and(|p| p.fea_comparison.is_some())
    );
    assert!(!state.copilot.preview_ghost_bodies.is_empty());
    assert_eq!(state.history.doc.content_hash(), baseline_doc_hash);
    assert_eq!(state.scene.bodies, baseline_scene_bodies);
    assert_eq!(state.copilot.messages.len(), msg_count_initial);

    state.copilot_discard_pending_patch();
    let msg_count_after_discard = state.copilot.messages.len();

    // 2. Live Run FEA & Reinforce playbook also offloads and posts one transcript reply.
    let pb_action = StudioAction::AssistantRunPlaybook {
        playbook: "Run FEA & Reinforce".to_owned(),
    };
    let pb_job = match state.prepare_live_action(&pb_action) {
        PreparedLiveAction::Offloaded(job) => job,
        PreparedLiveAction::Immediate(_) => {
            return Err(AppError::Render(
                "expected Run FEA & Reinforce playbook to offload".to_owned(),
            ));
        }
    };
    assert!(matches!(
        &*pb_job,
        PreparedComputeJob::AssistantOptimizeDesign {
            is_playbook: true,
            post_chat_message: true,
            ..
        }
    ));

    let pb_outcome = execute_compute_job(*pb_job);
    let pb_res = state.apply_compute_result(pb_outcome)?;
    assert!(pb_res.ok);
    assert_eq!(
        pb_res.data["playbook"].as_str(),
        Some("Run FEA & Reinforce")
    );
    assert!(state.copilot.pending_patch.is_some());
    assert_eq!(state.copilot.messages.len(), msg_count_after_discard + 1);

    // 3. Concurrent CST mutation between prepare and apply must reject stale commit.
    let stale_job = match state.prepare_live_action(&opt_action) {
        PreparedLiveAction::Offloaded(job) => job,
        PreparedLiveAction::Immediate(_) => {
            return Err(AppError::Render(
                "expected stale-test AssistantOptimizeDesign to offload".to_owned(),
            ));
        }
    };
    state.apply_cst_patch(
        upsert_param_patch("width", "12 mm"),
        "Concurrent width edit",
    )?;
    let stale_outcome = execute_compute_job(*stale_job);
    assert!(state.apply_compute_result(stale_outcome).is_err());
    Ok(())
}

#[test]
fn run_live_fea_matches_assistant_optimize_mesh_and_fos_parity() -> Result<(), AppError> {
    let cantilever_src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param length = 100 mm\n",
        "param width = 10 mm\n",
        "param height = 10 mm\n",
        "body 1 \"Cantilever Bracket\"\n",
        "feature 1 box \"Beam\" body=1 {\n",
        "    dx = length\n",
        "    dy = width\n",
        "    dz = height\n",
        "}\n",
    );
    let doc = CstDocument::parse(cantilever_src)?;
    let mut state = StudioState::blank();
    state.history = CommandHistory::new(doc, DEFAULT_UNDO_CAPACITY);
    state.sync_params_from_history();
    let _ = state.evaluate_and_sync_scene()?;
    state.sim_set_fixed_support(Some("X-min"), None)?;
    state.sim_set_load(Some([0.0, 0.0, -2000.0]), Some("X-max"), None)?;

    let live_before_vm = f64::from(state.run_live_fea()?);
    let live_before_fos = state
        .sim_setup
        .min_fos
        .ok_or_else(|| AppError::Render("missing baseline min_fos from run_live_fea".to_owned()))?;

    let opt_res = state.dispatch_action(&StudioAction::AssistantOptimizeDesign {
        min_fos: Some(2.5),
        max_disp_mm: None,
        max_mass_g: None,
        target_param: Some("height".to_owned()),
        max_iters: Some(10),
        material: None,
        load_newtons: None,
        fixed_set: None,
        load_set: None,
        target_edge_mm: None,
    })?;
    assert_eq!(opt_res.data["converged"].as_bool(), Some(true));
    let opt_before_fos = opt_res.data["before"]["min_fos"]
        .as_f64()
        .ok_or_else(|| AppError::Render("missing before.min_fos".to_owned()))?;
    let opt_before_vm = opt_res.data["before"]["peak_vm_mpa"]
        .as_f64()
        .ok_or_else(|| AppError::Render("missing before.peak_vm_mpa".to_owned()))?;
    let opt_after_fos = opt_res.data["after"]["min_fos"]
        .as_f64()
        .ok_or_else(|| AppError::Render("missing after.min_fos".to_owned()))?;
    let opt_after_vm = opt_res.data["after"]["peak_vm_mpa"]
        .as_f64()
        .ok_or_else(|| AppError::Render("missing after.peak_vm_mpa".to_owned()))?;

    assert!(
        (live_before_fos - opt_before_fos).abs() <= 0.02,
        "baseline Run Study FOS ({live_before_fos:.4}) must match optimization before FOS ({opt_before_fos:.4})"
    );
    assert!(
        (live_before_vm - opt_before_vm).abs() / opt_before_vm.max(1.0) <= 0.02,
        "baseline Run Study Peak VM ({live_before_vm:.2}) must match optimization before Peak VM ({opt_before_vm:.2})"
    );

    let _ = state.dispatch_action(&StudioAction::AssistantApprovePendingPatch)?;
    let live_after_vm = f64::from(state.run_live_fea()?);
    let live_after_fos = state.sim_setup.min_fos.ok_or_else(|| {
        AppError::Render("missing post-approve min_fos from run_live_fea".to_owned())
    })?;
    assert!(
        (live_after_fos - opt_after_fos).abs() <= 0.02,
        "post-approve Run Study FOS ({live_after_fos:.4}) must match optimization after FOS ({opt_after_fos:.4})"
    );
    assert!(
        (live_after_vm - opt_after_vm).abs() / opt_after_vm.max(1.0) <= 0.02,
        "post-approve Run Study Peak VM ({live_after_vm:.2}) must match optimization after Peak VM ({opt_after_vm:.2})"
    );
    Ok(())
}
