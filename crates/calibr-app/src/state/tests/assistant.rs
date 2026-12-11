//! Assistant (copilot) state tests.

use calibr::view::{ShadingMode, StandardView};
#[cfg(not(target_arch = "wasm32"))]
use calibr_axp::CameraCommand;

use crate::document::upsert_param_patch;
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
    assert_eq!(cfg.context_window_tokens, MIN_CONTEXT_WINDOW_TOKENS);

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
