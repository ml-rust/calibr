//! Studio action schema, SSE streaming, activity bus, and loopback router tests for `calibr-axp`.

use super::support::*;

#[tokio::test]
async fn sse_streaming_emits_status_updates_and_accumulates_tool_calls_and_content() -> TestResult {
    use axum::http::header;
    use axum::response::IntoResponse;

    #[derive(Clone)]
    struct SseMockState {
        turn: Arc<AtomicUsize>,
    }

    async fn mock_sse_endpoint(
        State(state): State<SseMockState>,
        Json(payload): Json<Value>,
    ) -> Result<impl IntoResponse, (StatusCode, String)> {
        if payload.get("stream").and_then(Value::as_bool) != Some(true) {
            return Err((
                StatusCode::BAD_REQUEST,
                "expected stream: true in request payload".to_owned(),
            ));
        }
        let turn = state.turn.fetch_add(1, Ordering::SeqCst);
        let sse_body = if turn == 0 {
            let chunk1 = json!({
                "choices": [{ "delta": { "reasoning_content": "Analyzing width parameter..." } }]
            });
            let chunk2 = json!({
                "choices": [{ "delta": { "reasoning": "Will update width to 90 mm." } }]
            });
            let chunk3 = json!({
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "id": "call_sse_1",
                            "type": "function",
                            "function": { "name": "calibr_param_set", "arguments": "{\"name\":\"w\"," }
                        }]
                    }
                }]
            });
            let chunk4 = json!({
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "function": { "arguments": "\"value\":\"90 mm\"}" }
                        }]
                    }
                }]
            });
            format!(
                "data: {chunk1}\n\ndata: {chunk2}\n\ndata: {chunk3}\n\ndata: {chunk4}\n\ndata: [DONE]\n\n"
            )
        } else {
            let chunk1 = json!({
                "choices": [{ "delta": { "content": "Updated width " } }]
            });
            let chunk2 = json!({
                "choices": [{ "delta": { "content": "to 90 mm." } }]
            });
            let chunk3 = json!({
                "choices": [],
                "usage": {
                    "prompt_tokens": 310,
                    "completion_tokens": 12,
                    "total_tokens": 322
                }
            });
            format!("data: {chunk1}\n\ndata: {chunk2}\n\ndata: {chunk3}\n\ndata: [DONE]\n\n")
        };

        Ok((
            [(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")],
            sse_body,
        ))
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let mock_state = SseMockState {
        turn: Arc::new(AtomicUsize::new(0)),
    };
    let app = Router::new()
        .route("/v1/chat/completions", post(mock_sse_endpoint))
        .with_state(mock_state);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let doc = CstDocument::parse(SAMPLE_BOX_DOC)?;
    let host = CalibrAxpHost::new(doc, None)?;
    let dir = tempfile::tempdir()?;
    let (sid, _token) = host
        .open_ai_session(dir.path(), EnforcementTier::DevNone, None)
        .await?;

    let cfg = LlmConfig {
        preset: LlmProviderPreset::OllamaLocal,
        base_url: format!("http://{addr}/v1"),
        api_key: None,
        model: "qwen2.5-coder:14b".to_owned(),
        max_tool_rounds: 4,
        temperature: 0.2,
        context_limit_tokens: 8_192,
        allow_camera_control: true,
        api_key_from_env: false,
    };

    let mut harness = AssistantHarness::new();
    let cancel = AtomicBool::new(false);
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let resp = harness
        .chat_turn(
            &CalibrDomain::new(&host),
            &sid,
            &cfg,
            "Set width w to 90 mm",
            TurnIo::new(&cancel).with_events(&tx),
        )
        .await?;

    assert_eq!(resp.reply, "Updated width to 90 mm.");
    assert_eq!(resp.tool_calls_made, vec!["calibr.param.set".to_owned()]);
    assert_eq!(
        resp.usage,
        Some(LlmUsage {
            prompt_tokens: 310,
            completion_tokens: 12,
            total_tokens: 322,
        })
    );

    let mut statuses = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        if let CopilotStreamEvent::StatusUpdate { label } = ev {
            statuses.push(label);
        }
    }

    assert!(statuses.iter().any(|s| s == "Thinking..."));
    assert!(statuses.iter().any(|s| s == "Thinking through design..."));
    assert!(statuses.iter().any(|s| s == "Building 3D geometry..."));
    assert!(statuses.iter().any(|s| s == "Updating 3D model..."));
    assert!(statuses.iter().any(|s| s == "Reviewing results..."));
    assert!(statuses.iter().any(|s| s == "Writing reply..."));
    // Reasoning delta arrived twice consecutively, but StatusUpdate must be throttled (no adjacent dupes).
    for pair in statuses.windows(2) {
        assert_ne!(
            pair[0], pair[1],
            "adjacent duplicate StatusUpdate emitted: {statuses:?}"
        );
    }

    server.abort();
    Ok(())
}

#[test]
fn activity_bus_ring_replay_and_human_ttl_expiry() {
    use crate::activity::{
        ACTIVITY_RING_CAPACITY, ActivityBus, ActivityPhase, ActorKind, HUMAN_ACTIVE_TTL_MS,
        WindowGeometry,
    };

    let bus = ActivityBus::new();
    for i in 0..(ACTIVITY_RING_CAPACITY + 20) {
        let ev = bus.publish_at(
            ActorKind::ExternalController,
            ActivityPhase::ViewportUpdated {
                view_label: "Isometric".to_owned(),
                entity_count: i,
            },
            None,
            1_000 + i as u64,
        );
        assert_eq!(ev.seq, (i + 1) as u64);
    }

    let full_replay = bus.replay_since(0);
    assert_eq!(full_replay.len(), ACTIVITY_RING_CAPACITY);
    assert_eq!(full_replay.first().map(|e| e.seq), Some(21));
    assert_eq!(
        full_replay.last().map(|e| e.seq),
        Some((ACTIVITY_RING_CAPACITY + 20) as u64)
    );

    let tail = bus.replay_since((ACTIVITY_RING_CAPACITY + 17) as u64);
    assert_eq!(tail.len(), 3);
    assert_eq!(
        tail.iter().map(|e| e.seq).collect::<Vec<_>>(),
        vec![
            (ACTIVITY_RING_CAPACITY + 18) as u64,
            (ACTIVITY_RING_CAPACITY + 19) as u64,
            (ACTIVITY_RING_CAPACITY + 20) as u64,
        ]
    );

    // Human typing becomes active and auto-expires after HUMAN_ACTIVE_TTL_MS (2000 ms).
    let t0 = 10_000_u64;
    bus.publish_at(
        ActorKind::Human,
        ActivityPhase::Typing {
            target_id: "assistant.input".to_owned(),
        },
        None,
        t0,
    );
    let snap_active = bus.snapshot_at(t0 + HUMAN_ACTIVE_TTL_MS - 1);
    assert!(snap_active.human_active);
    assert!(snap_active.any_active);
    assert!(!snap_active.ai_active);

    let snap_expired = bus.snapshot_at(t0 + HUMAN_ACTIVE_TTL_MS);
    assert!(!snap_expired.human_active);
    assert!(!snap_expired.any_active);

    // Assistant + Worker presence, ViewportUpdated preservation, and Responded clearing.
    bus.set_window_geometry(WindowGeometry {
        x: 10,
        y: 20,
        w: 1440,
        h: 900,
        scale: 1.0,
    });
    bus.publish_at(
        ActorKind::Assistant,
        ActivityPhase::Thinking {
            step: "Building 3D geometry...".to_owned(),
            elapsed_s: 1,
        },
        None,
        t0 + 2_100,
    );
    bus.publish_at(
        ActorKind::WorkerModeler,
        ActivityPhase::ToolRunning {
            tool: "calibr.feature.extrude".to_owned(),
            label: "Updating 3D model".to_owned(),
        },
        None,
        t0 + 2_200,
    );
    // ViewportUpdated on Assistant must not prematurely clear ai_active.
    bus.publish_at(
        ActorKind::Assistant,
        ActivityPhase::ViewportUpdated {
            view_label: "Isometric".to_owned(),
            entity_count: 1,
        },
        None,
        t0 + 2_250,
    );
    let snap_ai = bus.snapshot_at(t0 + 2_300);
    assert!(snap_ai.ai_active);
    assert!(snap_ai.any_active);
    assert_eq!(snap_ai.active_workers, vec![ActorKind::WorkerModeler]);
    assert_eq!(snap_ai.current_step.as_deref(), Some("Updating 3D model"));
    assert_eq!(snap_ai.window_geometry.map(|g| g.w), Some(1440));

    bus.publish_at(
        ActorKind::WorkerModeler,
        ActivityPhase::Idle,
        None,
        t0 + 2_400,
    );
    bus.publish_at(
        ActorKind::Assistant,
        ActivityPhase::Responded {
            rev: "rev-2".to_owned(),
            actions: 1,
            elapsed_ms: 350,
        },
        None,
        t0 + 2_450,
    );
    let snap_done = bus.snapshot_at(t0 + 2_500);
    assert!(!snap_done.ai_active);
    assert!(!snap_done.any_active);
    assert!(snap_done.active_workers.is_empty());
}

#[tokio::test]
async fn sse_mid_stream_error_and_premature_eof_return_llm_error() -> TestResult {
    use axum::http::header;
    use axum::response::IntoResponse;

    async fn mock_sse_error_frame(Json(payload): Json<Value>) -> impl IntoResponse {
        assert_eq!(
            payload.pointer("/stream_options/include_usage"),
            Some(&json!(true))
        );
        let body = "data: {\"error\":{\"message\":\"upstream quota exceeded\"}}\n\n";
        (
            [(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")],
            body,
        )
    }

    async fn mock_sse_premature_eof() -> impl IntoResponse {
        let body = ": keep-alive\n\n";
        (
            [(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")],
            body,
        )
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let app = Router::new()
        .route("/err/chat/completions", post(mock_sse_error_frame))
        .route("/eof/chat/completions", post(mock_sse_premature_eof));
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let doc = CstDocument::parse(SAMPLE_BOX_DOC)?;
    let host = CalibrAxpHost::new(doc, None)?;
    let dir = tempfile::tempdir()?;
    let (sid, _token) = host
        .open_ai_session(dir.path(), EnforcementTier::DevNone, None)
        .await?;
    let cancel = AtomicBool::new(false);

    // 1. Mid-stream {"error": ...} frame fails cleanly with CalibrAxpError::Llm.
    let mut cfg_err = LlmConfig::from_preset(LlmProviderPreset::Custom);
    cfg_err.base_url = format!("http://{addr}/err");
    let (tx1, _rx1) = tokio::sync::mpsc::unbounded_channel();
    let res_err = host
        .chat_with_byok_llm_stream(&sid, &cfg_err, &[], "Hello", &cancel, Some(&tx1))
        .await;
    assert!(
        matches!(res_err, Err(CalibrAxpError::Llm(ref msg)) if msg.contains("upstream quota exceeded")),
        "expected CalibrAxpError::Llm for mid-stream error, got {res_err:?}"
    );

    // 2. Premature EOF without [DONE], content, or tool_calls fails with CalibrAxpError::Llm.
    let mut cfg_eof = LlmConfig::from_preset(LlmProviderPreset::Custom);
    cfg_eof.base_url = format!("http://{addr}/eof");
    let (tx2, _rx2) = tokio::sync::mpsc::unbounded_channel();
    let res_eof = host
        .chat_with_byok_llm_stream(&sid, &cfg_eof, &[], "Hello", &cancel, Some(&tx2))
        .await;
    assert!(
        matches!(&res_eof, Err(CalibrAxpError::Llm(msg)) if msg.contains("before [DONE]")),
        "expected premature EOF Llm error, got {res_eof:?}"
    );

    server.abort();
    Ok(())
}

#[test]
fn studio_action_oneof_schema_bijection_and_validation() -> TestResult {
    use crate::StudioAction;
    use crate::schema::{studio_action_input_schema, validate_params_against_schema};

    fn exhaustive_discriminant(action: &StudioAction) -> &'static str {
        match action {
            StudioAction::WorkspaceSet { .. } => "workspace_set",
            StudioAction::ProfileSet { .. } => "profile_set",
            StudioAction::ProfileCycle => "profile_cycle",
            StudioAction::ConfigCycle => "config_cycle",
            StudioAction::ToolInvoke { .. } => "tool_invoke",
            StudioAction::SketchEnterTool { .. } => "sketch_enter_tool",
            StudioAction::SketchDrawLine { .. } => "sketch_draw_line",
            StudioAction::SketchDrawRect { .. } => "sketch_draw_rect",
            StudioAction::SketchDrawCircle { .. } => "sketch_draw_circle",
            StudioAction::SketchDrawArc { .. } => "sketch_draw_arc",
            StudioAction::SketchCancel => "sketch_cancel",
            StudioAction::FeatureBuilderOpen { .. } => "feature_builder_open",
            StudioAction::FeatureBuilderSetParam { .. } => "feature_builder_set_param",
            StudioAction::FeatureBuilderApply => "feature_builder_apply",
            StudioAction::FeatureBuilderClose => "feature_builder_close",
            StudioAction::DocNew { .. } => "doc_new",
            StudioAction::DocOpenSample { .. } => "doc_open_sample",
            StudioAction::DocUndo => "doc_undo",
            StudioAction::DocRedo => "doc_redo",
            StudioAction::DocReset => "doc_reset",
            StudioAction::DocApplyCst { .. } => "doc_apply_cst",
            StudioAction::ParamSet { .. } => "param_set",
            StudioAction::ParamRemove { .. } => "param_remove",
            StudioAction::DesignTableOpen => "design_table_open",
            StudioAction::DesignTableUpsertConfig { .. } => "design_table_upsert_config",
            StudioAction::ViewStandard { .. } => "view_standard",
            StudioAction::ViewFit => "view_fit",
            StudioAction::ViewShading { .. } => "view_shading",
            StudioAction::ViewProjectionToggle => "view_projection_toggle",
            StudioAction::ViewCamera { .. } => "view_camera",
            StudioAction::ViewFocusBody { .. } => "view_focus_body",
            StudioAction::FeatureInsert { .. } => "feature_insert",
            StudioAction::MaterialAssign { .. } => "material_assign",
            StudioAction::HubOpen => "hub_open",
            StudioAction::HubDismiss => "hub_dismiss",
            StudioAction::ThemeToggle => "theme_toggle",
            StudioAction::ZenToggle => "zen_toggle",
            StudioAction::CopilotToggle => "copilot_toggle",
            StudioAction::PaletteToggle => "palette_toggle",
            StudioAction::InspectorClose => "inspector_close",
            StudioAction::DraftingCommand { .. } => "drafting_command",
            StudioAction::SidebarSelectFeature { .. } => "sidebar_select_feature",
            StudioAction::SidebarToggleBodyVisibility { .. } => "sidebar_toggle_body_visibility",
            StudioAction::SidebarSetRollback { .. } => "sidebar_set_rollback",
            StudioAction::SidebarRenameFeature { .. } => "sidebar_rename_feature",
            StudioAction::SidebarSetFeatureSuppressed { .. } => "sidebar_set_feature_suppressed",
            StudioAction::SidebarMoveFeatureBefore { .. } => "sidebar_move_feature_before",
            StudioAction::SidebarSuppressBlockedDependents => "sidebar_suppress_blocked_dependents",
            StudioAction::SidebarToggleFeatureExpanded { .. } => "sidebar_toggle_feature_expanded",
            StudioAction::SidebarToggleBodyExpanded { .. } => "sidebar_toggle_body_expanded",
            StudioAction::SidebarIsolateBody { .. } => "sidebar_isolate_body",
            StudioAction::SidebarApplyConfig { .. } => "sidebar_apply_config",
            StudioAction::SidebarAppendMakerShape { .. } => "sidebar_append_maker_shape",
            StudioAction::SidebarMakerToggleHole => "sidebar_maker_toggle_hole",
            StudioAction::SidebarMakerGroup => "sidebar_maker_group",
            StudioAction::SidebarMakerAlign => "sidebar_maker_align",
            StudioAction::SidebarMakerDropToWorkplane => "sidebar_maker_drop_to_workplane",
            StudioAction::StatusToggleOsnap => "status_toggle_osnap",
            StudioAction::StatusToggleOrtho => "status_toggle_ortho",
            StudioAction::StatusCycleNavPreset => "status_cycle_nav_preset",
            StudioAction::StatusCycleUiZoom => "status_cycle_ui_zoom",
            StudioAction::UiZoomSet { .. } => "ui_zoom_set",
            StudioAction::PaletteExecute { .. } => "palette_execute",
            StudioAction::PaperSheetAdd => "paper_sheet_add",
            StudioAction::PaperSheetSelect { .. } => "paper_sheet_select",
            StudioAction::ExportExecute { .. } => "export_execute",
            StudioAction::TutorialStart { .. } => "tutorial_start",
            StudioAction::TutorialAdvance => "tutorial_advance",
            StudioAction::TutorialDismiss => "tutorial_dismiss",
            StudioAction::TutorialShowMe => "tutorial_show_me",
            StudioAction::AssistantSetTab { .. } => "assistant_set_tab",
            StudioAction::AssistantRunPlaybook { .. } => "assistant_run_playbook",
            StudioAction::AssistantNewThread => "assistant_new_thread",
            StudioAction::AssistantApprovePendingPatch => "assistant_approve_pending_patch",
            StudioAction::AssistantDiscardPendingPatch => "assistant_discard_pending_patch",
            StudioAction::AssistantRepreviewPendingPatch => "assistant_repreview_pending_patch",
            StudioAction::DirectEditApply => "direct_edit_apply",
            StudioAction::SurfaceKnitApply { .. } => "surface_knit_apply",
            StudioAction::SurfaceThickenApply { .. } => "surface_thicken_apply",
            StudioAction::MoldSetPullDir { .. } => "mold_set_pull_dir",
            StudioAction::MoldSetMinDraftDeg { .. } => "mold_set_min_draft_deg",
            StudioAction::ExplodeAuto => "explode_auto",
            StudioAction::ExplodeCollapse => "explode_collapse",
            StudioAction::ExplodeSetFactor { .. } => "explode_set_factor",
            StudioAction::SimApplyMaterial { .. } => "sim_apply_material",
            StudioAction::SimGenerateMesh => "sim_generate_mesh",
            StudioAction::SimRunFea => "sim_run_fea",
            StudioAction::DesignStudyRefresh => "design_study_refresh",
            StudioAction::DesignStudyRun => "design_study_run",
            StudioAction::DesignStudyCancel => "design_study_cancel",
            StudioAction::ErgoRecompute => "ergo_recompute",
            StudioAction::ErgoSetPosture { .. } => "ergo_set_posture",
            StudioAction::PrintPreflightRecompute => "print_preflight_recompute",
            StudioAction::PrintPreflightClearHighlights => "print_preflight_clear_highlights",
            StudioAction::RenderStudioSetQuality { .. } => "render_studio_set_quality",
            StudioAction::RenderStudioRun { .. } => "render_studio_run",
            StudioAction::RenderStudioCancel => "render_studio_cancel",
            StudioAction::DocSave { .. } => "doc_save",
            StudioAction::DocOpen { .. } => "doc_open",
            StudioAction::SelectBody { .. } => "select_body",
            StudioAction::SelectFace { .. } => "select_face",
            StudioAction::SelectEdge { .. } => "select_edge",
            StudioAction::ClearSelection => "clear_selection",
            StudioAction::SimSetFixedSupport { .. } => "sim_set_fixed_support",
            StudioAction::SimSetLoad { .. } => "sim_set_load",
            StudioAction::SketchStart { .. } => "sketch_start",
            StudioAction::SketchAddConstraint { .. } => "sketch_add_constraint",
            StudioAction::SketchTrim { .. } => "sketch_trim",
            StudioAction::SketchOffset { .. } => "sketch_offset",
            StudioAction::SketchFillet { .. } => "sketch_fillet",
            StudioAction::SketchRegionBoolean { .. } => "sketch_region_boolean",
            StudioAction::SketchFinish { .. } => "sketch_finish",
            StudioAction::AssemblyInsert => "assembly_insert",
            StudioAction::AssemblyAddMate { .. } => "assembly_add_mate",
            StudioAction::AssemblyCheckInterference => "assembly_check_interference",
            StudioAction::AssemblyStepJoint { .. } => "assembly_step_joint",
            StudioAction::DrawingGenerate { .. } => "drawing_generate",
            StudioAction::CamGenerate { .. } => "cam_generate",
            StudioAction::SimRunCfd { .. } => "sim_run_cfd",
            StudioAction::SimRunMbd { .. } => "sim_run_mbd",
            StudioAction::SimOpenSetup => "sim_open_setup",
            StudioAction::SimSetElementOrder { .. } => "sim_set_element_order",
            StudioAction::SimSetStudyKind { .. } => "sim_set_study_kind",
            StudioAction::SimSetPlotMode { .. } => "sim_set_plot_mode",
            StudioAction::SimAddSupport { .. } => "sim_add_support",
            StudioAction::SimRemoveSupport { .. } => "sim_remove_support",
            StudioAction::SimSelectSupport { .. } => "sim_select_support",
            StudioAction::SimAddLoad { .. } => "sim_add_load",
            StudioAction::SimRemoveLoad { .. } => "sim_remove_load",
            StudioAction::SimSelectLoad { .. } => "sim_select_load",
            StudioAction::SimSetMeshControl { .. } => "sim_set_mesh_control",
            StudioAction::CamOpenSetup => "cam_open_setup",
            StudioAction::CamSimulateStock => "cam_simulate_stock",
            StudioAction::CamSetDialect { .. } => "cam_set_dialect",
            StudioAction::CamToggleOverlay { .. } => "cam_toggle_overlay",
            StudioAction::MotionOpenSetup => "motion_open_setup",
            StudioAction::MotionAddJoint { .. } => "motion_add_joint",
            StudioAction::MotionSimulate { .. } => "motion_simulate",
            StudioAction::MotionScrub { .. } => "motion_scrub",
            StudioAction::MotionReset => "motion_reset",
            StudioAction::MotionTogglePlay => "motion_toggle_play",
            StudioAction::MotionSetBodyFixed { .. } => "motion_set_body_fixed",
            StudioAction::ToolSetupSetParam { .. } => "tool_setup_set_param",
            StudioAction::ToolSetupApply => "tool_setup_apply",
            StudioAction::AssistantOptimizeDesign { .. } => "assistant_optimize_design",
            StudioAction::UiClick { .. } => "ui_click",
            StudioAction::UiType { .. } => "ui_type",
            StudioAction::UiSelectOption { .. } => "ui_select_option",
            StudioAction::UiKeyPress { .. } => "ui_key_press",
        }
    }

    let samples = vec![
        StudioAction::WorkspaceSet {
            workspace: "part".to_owned(),
        },
        StudioAction::ProfileSet {
            profile: "mcad".to_owned(),
        },
        StudioAction::ProfileCycle,
        StudioAction::ConfigCycle,
        StudioAction::ToolInvoke {
            label: "Extrude".to_owned(),
        },
        StudioAction::SketchEnterTool {
            tool: "rect".to_owned(),
        },
        StudioAction::SketchDrawLine {
            start: [0.0, 0.0],
            end: [10.0, 0.0],
        },
        StudioAction::SketchDrawRect {
            min: [0.0, 0.0],
            max: [40.0, 30.0],
        },
        StudioAction::SketchDrawCircle {
            center: [10.0, 10.0],
            radius: 5.0,
        },
        StudioAction::SketchDrawArc {
            center: [0.0, 0.0],
            radius: 10.0,
            start_angle: 0.0,
            sweep_angle: 1.5,
        },
        StudioAction::SketchCancel,
        StudioAction::FeatureBuilderOpen {
            kind: "extrude".to_owned(),
        },
        StudioAction::FeatureBuilderSetParam {
            key: "primary".to_owned(),
            value: "12 mm".to_owned(),
        },
        StudioAction::FeatureBuilderApply,
        StudioAction::FeatureBuilderClose,
        StudioAction::DocNew {
            workspace: "part".to_owned(),
        },
        StudioAction::DocOpenSample {
            sample_id: "mounting-bracket".to_owned(),
        },
        StudioAction::DocUndo,
        StudioAction::DocRedo,
        StudioAction::DocReset,
        StudioAction::DocApplyCst {
            cst_source: "part p {}".to_owned(),
        },
        StudioAction::ParamSet {
            name: "w".to_owned(),
            value: "25 mm".to_owned(),
        },
        StudioAction::ParamRemove {
            name: "w".to_owned(),
        },
        StudioAction::DesignTableOpen,
        StudioAction::DesignTableUpsertConfig {
            name: "Variant".to_owned(),
            param_overrides: [("w".to_owned(), "30 mm".to_owned())].into_iter().collect(),
            material: Some("Al 6061".to_owned()),
            part_number: Some("PN-100".to_owned()),
            activate: false,
        },
        StudioAction::ViewStandard {
            view: "iso".to_owned(),
        },
        StudioAction::ViewFit,
        StudioAction::ViewShading {
            mode: "ShadedWithEdges".to_owned(),
        },
        StudioAction::ViewProjectionToggle,
        StudioAction::ViewCamera {
            eye: [100.0, 100.0, 100.0],
            target: [0.0, 0.0, 0.0],
        },
        StudioAction::ViewFocusBody { body_id: 1 },
        StudioAction::FeatureInsert {
            kind: "extrude".to_owned(),
            name: "Boss1".to_owned(),
            body_id: Some(1),
            params: [("distance".to_owned(), "10 mm".to_owned())]
                .into_iter()
                .collect(),
        },
        StudioAction::MaterialAssign {
            preset: "al_6061_t6".to_owned(),
            body_id: Some(1),
        },
        StudioAction::HubOpen,
        StudioAction::HubDismiss,
        StudioAction::ThemeToggle,
        StudioAction::ZenToggle,
        StudioAction::CopilotToggle,
        StudioAction::PaletteToggle,
        StudioAction::InspectorClose,
        StudioAction::DraftingCommand {
            command: "LINE 40".to_owned(),
        },
        StudioAction::SidebarSelectFeature { feature_id: 1 },
        StudioAction::SidebarToggleBodyVisibility { body_id: 1 },
        StudioAction::SidebarSetRollback {
            feature_id: Some(1),
        },
        StudioAction::SidebarRenameFeature {
            feature_id: 1,
            name: "Renamed".to_owned(),
        },
        StudioAction::SidebarSetFeatureSuppressed {
            feature_id: 1,
            suppressed: true,
            cascade: false,
        },
        StudioAction::SidebarMoveFeatureBefore {
            feature_id: 2,
            before_feature_id: Some(1),
        },
        StudioAction::SidebarSuppressBlockedDependents,
        StudioAction::SidebarToggleFeatureExpanded { feature_id: 1 },
        StudioAction::SidebarToggleBodyExpanded { body_id: 1 },
        StudioAction::SidebarIsolateBody { body_id: None },
        StudioAction::SidebarApplyConfig {
            name: "Default".to_owned(),
        },
        StudioAction::SidebarAppendMakerShape {
            shape: "box".to_owned(),
        },
        StudioAction::SidebarMakerToggleHole,
        StudioAction::SidebarMakerGroup,
        StudioAction::SidebarMakerAlign,
        StudioAction::SidebarMakerDropToWorkplane,
        StudioAction::StatusToggleOsnap,
        StudioAction::StatusToggleOrtho,
        StudioAction::StatusCycleNavPreset,
        StudioAction::StatusCycleUiZoom,
        StudioAction::UiZoomSet { percent: 100 },
        StudioAction::PaletteExecute {
            label: "View Fit".to_owned(),
        },
        StudioAction::PaperSheetAdd,
        StudioAction::PaperSheetSelect { index: 0 },
        StudioAction::ExportExecute {
            format: "STEP".to_owned(),
            path: "out.step".to_owned(),
        },
        StudioAction::TutorialStart {
            tutorial_id: "intro".to_owned(),
        },
        StudioAction::TutorialAdvance,
        StudioAction::TutorialDismiss,
        StudioAction::TutorialShowMe,
        StudioAction::AssistantSetTab {
            tab: "chat".to_owned(),
        },
        StudioAction::AssistantRunPlaybook {
            playbook: "dfm".to_owned(),
        },
        StudioAction::AssistantNewThread,
        StudioAction::AssistantApprovePendingPatch,
        StudioAction::AssistantDiscardPendingPatch,
        StudioAction::AssistantRepreviewPendingPatch,
        StudioAction::DirectEditApply,
        StudioAction::SurfaceKnitApply {
            tolerance_mm: Some(0.01),
        },
        StudioAction::SurfaceThickenApply {
            thickness_mm: Some(2.0),
        },
        StudioAction::MoldSetPullDir {
            dir: [0.0, 0.0, 1.0],
        },
        StudioAction::MoldSetMinDraftDeg { deg: 2.0 },
        StudioAction::ExplodeAuto,
        StudioAction::ExplodeCollapse,
        StudioAction::ExplodeSetFactor { factor: 0.5 },
        StudioAction::SimApplyMaterial {
            slug: "al_6061_t6".to_owned(),
        },
        StudioAction::SimGenerateMesh,
        StudioAction::SimRunFea,
        StudioAction::DesignStudyRefresh,
        StudioAction::DesignStudyRun,
        StudioAction::DesignStudyCancel,
        StudioAction::ErgoRecompute,
        StudioAction::ErgoSetPosture {
            posture: "standing".to_owned(),
        },
        StudioAction::PrintPreflightRecompute,
        StudioAction::PrintPreflightClearHighlights,
        StudioAction::RenderStudioSetQuality {
            preset: "studio".to_owned(),
        },
        StudioAction::RenderStudioRun { output_path: None },
        StudioAction::RenderStudioCancel,
        StudioAction::DocSave {
            path: "bracket.calibr".to_owned(),
        },
        StudioAction::DocOpen {
            path: "bracket.calibr".to_owned(),
        },
        StudioAction::SelectBody {
            body_id: 1,
            append: false,
        },
        StudioAction::SelectFace {
            body_id: 1,
            face_index: 0,
            append: false,
        },
        StudioAction::SelectEdge {
            body_id: 1,
            edge_index: 0,
            append: false,
        },
        StudioAction::ClearSelection,
        StudioAction::SimSetFixedSupport {
            face_set: None,
            body_id: Some(1),
            face_index: Some(0),
        },
        StudioAction::SimSetLoad {
            force_n: Some([0.0, 0.0, -500.0]),
            face_set: None,
            body_id: Some(1),
            face_index: Some(1),
        },
        StudioAction::SketchStart {
            plane: Some("xy".to_owned()),
            offset_mm: None,
            body_id: None,
            face_index: None,
        },
        StudioAction::SketchAddConstraint {
            kind: "distance".to_owned(),
            segment_a: None,
            segment_b: None,
            point_a: Some(crate::SketchPointRef {
                segment_id: Some(1),
                point_id: None,
                handle: Some("start".to_owned()),
            }),
            point_b: Some(crate::SketchPointRef {
                segment_id: Some(1),
                point_id: None,
                handle: Some("end".to_owned()),
            }),
            value_mm: Some(25.0),
        },
        StudioAction::SketchTrim {
            segment_id: 1,
            pick: [5.0, 0.0],
        },
        StudioAction::SketchOffset {
            segment_ids: vec![1, 2],
            distance_mm: 2.5,
        },
        StudioAction::SketchFillet {
            seg_a: 1,
            seg_b: 2,
            radius_mm: 3.0,
        },
        StudioAction::SketchRegionBoolean {
            op: "union".to_owned(),
        },
        StudioAction::SketchFinish { discard: false },
        StudioAction::AssemblyInsert,
        StudioAction::AssemblyAddMate {
            part_a: Some("Body 1".to_owned()),
            part_b: Some("Component 2".to_owned()),
            mate_kind: Some("coincident".to_owned()),
            offset_mm: None,
        },
        StudioAction::AssemblyCheckInterference,
        StudioAction::AssemblyStepJoint {
            joint_id: 1,
            target_value: 0.5,
        },
        StudioAction::DrawingGenerate {
            include_section: false,
            include_dims: Some(true),
            show_title_block: Some(true),
            export_format: Some("svg".to_owned()),
            export_path: None,
        },
        StudioAction::CamGenerate {
            tool_diameter_mm: Some(6.0),
            stepdown_mm: Some(2.0),
            feed_mm_min: Some(800.0),
            output_path: None,
        },
        StudioAction::SimRunCfd {
            mode: Some("pipe".to_owned()),
            inlet_velocity_m_s: Some(2.0),
            fluid: Some("water".to_owned()),
        },
        StudioAction::SimRunMbd {
            duration_s: Some(0.5),
            gravity_m_s2: Some(9.806_65),
        },
        StudioAction::SimOpenSetup,
        StudioAction::SimSetElementOrder {
            order: "tet4".to_owned(),
        },
        StudioAction::SimSetStudyKind {
            kind: "static".to_owned(),
        },
        StudioAction::SimSetPlotMode {
            mode: "von_mises".to_owned(),
        },
        StudioAction::SimAddSupport {
            kind: Some("fixed".to_owned()),
            face_set: Some("X-min".to_owned()),
            body_id: None,
            face_index: None,
            name: Some("Support 1".to_owned()),
            patch_kind: None,
            center_mm: None,
            diameter_mm: None,
            width_mm: None,
            height_mm: None,
            tangent_u: None,
            normal: None,
            radial_fixed: None,
            axial_fixed: None,
            tangential_fixed: None,
            axis_origin_mm: None,
            axis_dir: None,
            fix_xyz: None,
            disp_mm: None,
            k_n_n_mm3: None,
            k_t_n_mm3: None,
        },
        StudioAction::SimRemoveSupport {
            index: Some(0),
            id: None,
        },
        StudioAction::SimSelectSupport { index: 0 },
        StudioAction::SimAddLoad {
            kind: Some("distributed_force".to_owned()),
            face_set: Some("X-max".to_owned()),
            body_id: None,
            face_index: None,
            name: Some("Load 1".to_owned()),
            patch_kind: None,
            center_mm: None,
            diameter_mm: None,
            width_mm: None,
            height_mm: None,
            tangent_u: None,
            point_mm: None,
            force_n: Some([0.0, 0.0, -500.0]),
            pressure_mpa: None,
            torque_nm: None,
            ref_point_mm: None,
            axis_dir: None,
            moment_nm: None,
            gravity_m_s2: None,
            fluid_density_kg_m3: None,
            compressive_only: None,
            bearing_load_dir: None,
            bearing_total_force_n: None,
            omega_rad_s: None,
            alpha_rad_s2: None,
            coupling: None,
        },
        StudioAction::SimRemoveLoad {
            index: Some(0),
            id: None,
        },
        StudioAction::SimSelectLoad { index: 0 },
        StudioAction::SimSetMeshControl {
            face_set: Some("X-max".to_owned()),
            body_id: None,
            face_index: None,
            patch_kind: Some("circular".to_owned()),
            center_mm: Some([80.0, 20.0, 8.0]),
            diameter_mm: Some(10.0),
            width_mm: None,
            height_mm: None,
            tangent_u: None,
            point_mm: None,
            target_edge_mm: 2.0,
            growth_rate: Some(1.35),
            radius_mm: None,
            name: Some("Patch Refine".to_owned()),
            clear: Some(false),
        },
        StudioAction::CamOpenSetup,
        StudioAction::CamSimulateStock,
        StudioAction::CamSetDialect {
            dialect: "fanuc".to_owned(),
        },
        StudioAction::CamToggleOverlay {
            backplot: Some(true),
            stock: Some(true),
        },
        StudioAction::MotionOpenSetup,
        StudioAction::MotionAddJoint {
            name: Some("Hinge 1".to_owned()),
            kind: "revolute".to_owned(),
            parent_body: None,
            child_body: 1,
            axis: Some([0.0, 0.0, 1.0]),
            torque_nm: Some(1.5),
            force_n: None,
            stiffness_n_per_m: None,
        },
        StudioAction::MotionSimulate {
            duration_s: Some(0.5),
            time_step_s: Some(0.02),
            gravity_m_s2: Some(9.806_65),
        },
        StudioAction::MotionScrub { step: 0 },
        StudioAction::MotionReset,
        StudioAction::MotionTogglePlay,
        StudioAction::MotionSetBodyFixed {
            body_id: 1,
            fixed: true,
        },
        StudioAction::ToolSetupSetParam {
            param: "hw_size".to_owned(),
            value: "M8".to_owned(),
        },
        StudioAction::ToolSetupApply,
        StudioAction::AssistantOptimizeDesign {
            min_fos: Some(2.5),
            max_disp_mm: Some(0.5),
            max_mass_g: Some(250.0),
            target_param: Some("height".to_owned()),
            max_iters: Some(10),
            material: Some("al6061".to_owned()),
            load_newtons: Some(-1500.0),
            fixed_set: Some("x_min".to_owned()),
            load_set: Some("x_max".to_owned()),
            target_edge_mm: Some(6.0),
        },
        StudioAction::UiClick {
            target_id: "rail.assembly".to_owned(),
        },
        StudioAction::UiType {
            target_id: "motion.joint_force".to_owned(),
            text: "0.015".to_owned(),
            submit: Some(true),
        },
        StudioAction::UiSelectOption {
            trigger_id: "sim.element_order".to_owned(),
            option_id: "sim.order.tet10".to_owned(),
        },
        StudioAction::UiKeyPress {
            key: "Escape".to_owned(),
        },
    ];
    assert_eq!(samples.len(), 149);

    let schema = studio_action_input_schema();
    let branches = schema
        .get("oneOf")
        .and_then(Value::as_array)
        .ok_or("studio_action_input_schema missing oneOf array")?;
    assert_eq!(branches.len(), samples.len());

    let mut branch_actions = BTreeSet::new();
    for branch in branches {
        let act = branch
            .get("properties")
            .and_then(|p| p.get("action"))
            .and_then(|a| a.get("enum"))
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(Value::as_str)
            .ok_or("oneOf branch missing action enum")?;
        assert!(
            branch_actions.insert(act.to_owned()),
            "duplicate oneOf branch for `{act}`"
        );
    }

    let mut sample_actions = BTreeSet::new();
    for sample in &samples {
        let disc = exhaustive_discriminant(sample);
        assert_eq!(disc, sample.action_name());
        assert!(sample_actions.insert(disc.to_owned()));
        let val = serde_json::to_value(sample)?;
        validate_params_against_schema("calibr.ui.action", &val, &schema)?;
        let matching_branches = branches
            .iter()
            .filter(|b| {
                b.get("properties")
                    .and_then(|p| p.get("action"))
                    .and_then(|a| a.get("enum"))
                    .and_then(Value::as_array)
                    .and_then(|arr| arr.first())
                    .and_then(Value::as_str)
                    == Some(disc)
            })
            .count();
        assert_eq!(
            matching_branches, 1,
            "expected exactly 1 oneOf branch for `{disc}`"
        );
    }
    assert_eq!(branch_actions, sample_actions);

    let err_unknown_action = validate_params_against_schema(
        "calibr.ui.action",
        &json!({ "action": "bogus_action" }),
        &schema,
    );
    assert!(matches!(
        err_unknown_action,
        Err(axp_core::Error::InvalidParams { ref reason }) if reason.contains("bogus_action")
    ));

    let err_unknown_field = validate_params_against_schema(
        "calibr.ui.action",
        &json!({ "action": "view_fit", "bogus": 1 }),
        &schema,
    );
    assert!(matches!(
        err_unknown_field,
        Err(axp_core::Error::InvalidParams { ref reason }) if reason.contains("bogus")
    ));

    let err_missing_req = validate_params_against_schema(
        "calibr.ui.action",
        &json!({ "action": "workspace_set" }),
        &schema,
    );
    assert!(matches!(
        err_missing_req,
        Err(axp_core::Error::InvalidParams { ref reason }) if reason.contains("workspace")
    ));

    let serde_err = serde_json::from_value::<StudioAction>(json!({
        "action": "workspace_set",
        "workspace": "part",
        "bogus": 1
    }));
    assert!(serde_err.is_err());

    Ok(())
}

#[test]
fn feature_schemas_accept_full_params_and_reject_unknown_keys() -> TestResult {
    use crate::schema::{
        feature_extrude_input_schema, feature_fillet_input_schema, feature_hole_input_schema,
        validate_params_against_schema,
    };

    let extrude = feature_extrude_input_schema();
    validate_params_against_schema(
        "calibr.feature.extrude",
        &json!({
            "name": "E1",
            "plane": "XY",
            "width": 40.0,
            "height": "30 mm",
            "distance": 12.0,
            "symmetric": true
        }),
        &extrude,
    )?;
    assert!(
        validate_params_against_schema(
            "calibr.feature.extrude",
            &json!({ "name": "E1", "bogus_key": 1 }),
            &extrude,
        )
        .is_err()
    );

    let hole = feature_hole_input_schema();
    validate_params_against_schema(
        "calibr.feature.hole",
        &json!({
            "name": "H1",
            "diameter": 6.0,
            "on_face": "top",
            "depth": "10 mm"
        }),
        &hole,
    )?;
    assert!(
        validate_params_against_schema(
            "calibr.feature.hole",
            &json!({ "name": "H1", "bogus_key": 1 }),
            &hole,
        )
        .is_err()
    );

    let fillet = feature_fillet_input_schema();
    validate_params_against_schema(
        "calibr.feature.fillet",
        &json!({
            "name": "F1",
            "radius": 2.5,
            "edges": "all",
            "concave_only": false
        }),
        &fillet,
    )?;
    assert!(
        validate_params_against_schema(
            "calibr.feature.fillet",
            &json!({ "name": "F1", "bogus_key": 1 }),
            &fillet,
        )
        .is_err()
    );

    Ok(())
}

#[tokio::test]
async fn loopback_router_rejects_unauthorized_session_open_and_headless_ui_action() -> TestResult {
    use axp_proto::JobStartResponse;

    let doc = CstDocument::parse(SAMPLE_BOX_DOC)?;
    let host = CalibrAxpHost::new(doc, None)?;
    let dir = tempfile::tempdir()?;
    let token = "test-live-action-token-0123456789abcdef";
    let router = build_loopback_router(host.runtime().clone(), token, dir.path())?;

    let open_body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "session.open",
        "params": {
            "protocol_version": axp_proto::PROTOCOL_VERSION
        }
    })
    .to_string();

    // 1. Missing bootstrap bearer token on POST / session.open yields JSON-RPC UNAUTHORIZED.
    let unauth_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/")
                .header(header::HOST, "127.0.0.1")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(open_body.clone()))?,
        )
        .await?;
    assert_eq!(unauth_resp.status(), StatusCode::OK);
    let unauth_json: Value =
        serde_json::from_slice(&axum::body::to_bytes(unauth_resp.into_body(), usize::MAX).await?)?;
    assert_eq!(
        unauth_json["error"]["code"],
        json!(axp_transport::UNAUTHORIZED),
        "expected JSON-RPC UNAUTHORIZED without bootstrap token, got {unauth_json}"
    );

    // 2. Wrong bootstrap bearer token on POST / session.open yields JSON-RPC UNAUTHORIZED.
    let bad_auth_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/")
                .header(header::HOST, "127.0.0.1")
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::AUTHORIZATION, "Bearer wrong-token")
                .body(Body::from(open_body.clone()))?,
        )
        .await?;
    assert_eq!(bad_auth_resp.status(), StatusCode::OK);
    let bad_auth_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(bad_auth_resp.into_body(), usize::MAX).await?,
    )?;
    assert_eq!(
        bad_auth_json["error"]["code"],
        json!(axp_transport::UNAUTHORIZED),
        "expected JSON-RPC UNAUTHORIZED for wrong bootstrap token, got {bad_auth_json}"
    );

    // 3. Invalid bearer token on GET /state/subscribe returns HTTP 401 Unauthorized.
    let sse_unauth = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/state/subscribe?session_id=s_invalid&from_seq=0")
                .header(header::HOST, "127.0.0.1")
                .header(header::AUTHORIZATION, "Bearer wrong-token")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(sse_unauth.status(), StatusCode::UNAUTHORIZED);

    // 4. Authorized session running calibr.ui.action without a LiveStudioController fails cleanly.
    let open_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/")
                .header(header::HOST, "127.0.0.1")
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::AUTHORIZATION, format!("Bearer {token}"))
                .body(Body::from(open_body))?,
        )
        .await?;
    assert_eq!(open_resp.status(), StatusCode::OK);
    let open_json: Value =
        serde_json::from_slice(&axum::body::to_bytes(open_resp.into_body(), usize::MAX).await?)?;
    let session_id = open_json["result"]["session_id"]
        .as_str()
        .ok_or("missing session_id")?;
    let cap_token = open_json["result"]["cap_token"]
        .as_str()
        .ok_or("missing cap_token")?;

    let job_body = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "job.start",
        "params": {
            "session_id": session_id,
            "cap_token": cap_token,
            "kind": "capability",
            "name": "calibr.ui.action",
            "params": {
                "action": "workspace_set",
                "workspace": "sketch"
            },
            "wait_ms": 5_000
        }
    })
    .to_string();
    let job_resp = router
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/")
                .header(header::HOST, "127.0.0.1")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(job_body))?,
        )
        .await?;
    assert_eq!(job_resp.status(), StatusCode::OK);
    let job_json: Value =
        serde_json::from_slice(&axum::body::to_bytes(job_resp.into_body(), usize::MAX).await?)?;
    let start_resp: JobStartResponse = serde_json::from_value(job_json["result"].clone())?;
    match start_resp.status {
        Some(JobStatusProto::Failed { reason, .. }) => {
            assert!(
                reason.contains("LiveStudioController"),
                "expected informative LiveStudioController failure reason, got: {reason}"
            );
        }
        other => {
            return Err(format!(
                "expected Failed status without LiveStudioController, got {other:?}"
            )
            .into());
        }
    }

    Ok(())
}

#[tokio::test]
async fn calibr_ui_action_and_live_forwarding_through_host() -> TestResult {
    use crate::{LiveStudioController, StudioAction, StudioActionResult};

    let dir = tempfile::tempdir()?;

    // 1. Without a live controller, calibr.ui.action fails cleanly with an informative message.
    let doc = CstDocument::parse(SAMPLE_BOX_DOC)?;
    let headless_host = CalibrAxpHost::new(doc.clone(), None)?;
    let (h_sid, _) = headless_host
        .open_ai_session(dir.path(), EnforcementTier::DevNone, None)
        .await?;
    let headless_res = headless_host
        .run_tool(
            &h_sid,
            "calibr.ui.action",
            json!({ "action": "zen_toggle" }),
            false,
            None,
            Some(5_000),
        )
        .await;
    let failed_cleanly = match headless_res {
        Err(err) => err.to_string().contains("LiveStudioController"),
        Ok(resp) => {
            matches!(resp.status, Some(JobStatusProto::Failed { .. }))
                && format!("{:?}", resp.status).contains("LiveStudioController")
        }
    };
    assert!(
        failed_cleanly,
        "expected informative failure when no LiveStudioController is attached"
    );

    // 2. With a live controller, calibr.ui.action and mutating CAD capabilities forward live actions.
    let (controller, mut rx) = LiveStudioController::channel();
    let recorded = Arc::new(tokio::sync::Mutex::new(Vec::<StudioAction>::new()));
    let recorded_clone = Arc::clone(&recorded);
    let pump = tokio::spawn(async move {
        while let Some(env) = rx.recv().await {
            let name = env.action.action_name();
            recorded_clone.lock().await.push(env.action);
            let _ = env.reply_tx.send(Ok(StudioActionResult {
                ok: true,
                summary: format!("dispatched {name}"),
                toast: None,
                state: None,
                data: json!({ "action": name }),
            }));
        }
    });

    let live_host = CalibrAxpHost::with_live_controller(doc, None, controller)?;
    let (sid, _) = live_host
        .open_ai_session(dir.path(), EnforcementTier::DevNone, None)
        .await?;

    let ui_resp = live_host
        .run_tool(
            &sid,
            "calibr.ui.action",
            json!({ "action": "workspace_set", "workspace": "sketch" }),
            false,
            None,
            Some(5_000),
        )
        .await?;
    assert_eq!(ui_resp.status, Some(JobStatusProto::Exited { code: 0 }));
    let ui_out = ui_resp.result.ok_or("missing calibr.ui.action result")?;
    assert_eq!(ui_out["ok"], json!(true));
    assert_eq!(ui_out["summary"], json!("dispatched workspace_set"));

    let param_resp = live_host
        .run_tool(
            &sid,
            "calibr.param.set",
            json!({ "name": "h", "value": "25 mm" }),
            false,
            None,
            Some(5_000),
        )
        .await?;
    assert_eq!(param_resp.status, Some(JobStatusProto::Exited { code: 0 }));

    let undo_resp = live_host
        .run_tool(&sid, "calibr.doc.undo", json!({}), false, None, Some(5_000))
        .await?;
    assert_eq!(undo_resp.status, Some(JobStatusProto::Exited { code: 0 }));

    let redo_resp = live_host
        .run_tool(&sid, "calibr.doc.redo", json!({}), false, None, Some(5_000))
        .await?;
    assert_eq!(redo_resp.status, Some(JobStatusProto::Exited { code: 0 }));

    let cam_iso = live_host
        .run_tool(
            &sid,
            "calibr.view.camera",
            json!({ "preset": "iso" }),
            false,
            None,
            Some(5_000),
        )
        .await?;
    assert_eq!(cam_iso.status, Some(JobStatusProto::Exited { code: 0 }));

    let cam_fit = live_host
        .run_tool(
            &sid,
            "calibr.view.camera",
            json!({ "preset": "fit" }),
            false,
            None,
            Some(5_000),
        )
        .await?;
    assert_eq!(cam_fit.status, Some(JobStatusProto::Exited { code: 0 }));

    let cam_orbit = live_host
        .run_tool(
            &sid,
            "calibr.view.camera",
            json!({ "orbit_yaw_deg": 25.0 }),
            false,
            None,
            Some(5_000),
        )
        .await?;
    assert_eq!(cam_orbit.status, Some(JobStatusProto::Exited { code: 0 }));

    let apply_cst = live_host
        .run_tool(
            &sid,
            "calibr.doc.apply_cst",
            json!({ "cst": SAMPLE_BOX_DOC }),
            false,
            None,
            Some(5_000),
        )
        .await?;
    assert_eq!(apply_cst.status, Some(JobStatusProto::Exited { code: 0 }));

    let actions = recorded.lock().await.clone();
    assert_eq!(actions.len(), 8);
    assert_eq!(
        actions[0],
        StudioAction::WorkspaceSet {
            workspace: "sketch".to_owned(),
        }
    );
    assert_eq!(
        actions[1],
        StudioAction::ParamSet {
            name: "h".to_owned(),
            value: "25 mm".to_owned(),
        }
    );
    assert_eq!(actions[2], StudioAction::DocUndo);
    assert_eq!(actions[3], StudioAction::DocRedo);
    assert_eq!(
        actions[4],
        StudioAction::ViewStandard {
            view: "iso".to_owned(),
        }
    );
    assert_eq!(actions[5], StudioAction::ViewFit);
    assert!(matches!(actions[6], StudioAction::ViewCamera { .. }));
    assert_eq!(
        actions[7],
        StudioAction::DocApplyCst {
            cst_source: SAMPLE_BOX_DOC.to_owned(),
        }
    );

    pump.abort();
    Ok(())
}

#[tokio::test]
async fn loopback_router_serves_l0_discovery_without_leaking_capabilities_or_tokens() -> TestResult
{
    use axp_proto::DiscoveryDocument;

    let doc = CstDocument::parse(SAMPLE_BOX_DOC)?;
    let host = CalibrAxpHost::new(doc, None)?;
    let dir = tempfile::tempdir()?;
    let policy = crate::build_loopback_policy_with_min_version(
        "calibr-secret",
        dir.path(),
        Some(axp_proto::PROTOCOL_VERSION_0_2),
    )?;
    let router =
        axp_studio::server::build_loopback_router_with_policy(host.runtime().clone(), policy);

    let resp = router
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/")
                .header(header::HOST, "127.0.0.1")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await?;
    let body_text = String::from_utf8(bytes.to_vec())?;
    assert!(
        !body_text.contains("calibr-secret"),
        "L0 discovery must never leak bootstrap tokens"
    );
    assert!(
        !body_text.contains("calibr.ui.action"),
        "L0 discovery must never leak session capabilities"
    );
    let discovery: DiscoveryDocument = serde_json::from_str(&body_text)?;
    assert_eq!(discovery.protocol, "axp");
    assert_eq!(discovery.title, "Calibr Studio");
    assert!(discovery.summary.contains("CAD"));
    assert!(discovery.endpoints.mcp.is_some());
    Ok(())
}

#[tokio::test]
async fn studio_activity_state_provider_serves_lazy_studio_uris_and_host_presence() -> TestResult {
    use crate::{
        ActivityBus, ActivityPhase, ActivitySnapshot, ActorKind, HOST_PRESENCE_URI, HostActor,
        HostPresence, STATE_URI_STUDIO_ACTIVITY, STATE_URI_STUDIO_STATE, STATE_URI_STUDIO_UI_TREE,
        StudioAutomationState, UiElementRect, UiTreeSnapshot, WindowGeometry,
    };

    let doc = CstDocument::parse(SAMPLE_BOX_DOC)?;
    let host = CalibrAxpHost::new(doc, None)?;
    let bus = Arc::new(ActivityBus::new());
    host.attach_activity_bus(Arc::clone(&bus));
    let dir = tempfile::tempdir()?;
    let (sid, _) = host
        .open_ai_session(dir.path(), EnforcementTier::DevNone, None)
        .await?;

    let listed = host.list_state(&sid, None)?;
    for uri in [
        STATE_URI_STUDIO_STATE,
        STATE_URI_STUDIO_UI_TREE,
        STATE_URI_STUDIO_ACTIVITY,
        HOST_PRESENCE_URI,
    ] {
        assert!(
            listed.entries.iter().any(|s| s.uri == uri),
            "expected lazy state URI `{uri}` in state.list"
        );
    }

    // Initial presence is Idle.
    let initial = host.read_state(&sid, &[HOST_PRESENCE_URI.to_owned()])?;
    let idle_entry = initial
        .entries
        .get(HOST_PRESENCE_URI)
        .ok_or("missing host presence entry")?;
    let idle_presence: HostPresence = serde_json::from_value(idle_entry.value.clone())?;
    assert_eq!(idle_presence.actor, HostActor::Idle);
    assert!(!idle_presence.busy);

    // Publishing human activity flips presence lazily to Human + busy.
    bus.publish(
        ActorKind::Human,
        ActivityPhase::PointerActive {
            action: "orbit".to_owned(),
        },
        Some("dragging viewport".to_owned()),
    );
    bus.set_studio_state(StudioAutomationState {
        doc_title: "Bracket".to_owned(),
        toast: Some("Sketch active".to_owned()),
        ..StudioAutomationState::default()
    });
    bus.set_ui_tree(UiTreeSnapshot {
        window_geometry: WindowGeometry {
            x: 10,
            y: 20,
            w: 1280,
            h: 720,
            scale: 1.0,
        },
        safe_open_center: [640, 360],
        elements: vec![UiElementRect {
            id: "viewport".to_owned(),
            role: "canvas".to_owned(),
            enabled: true,
            visible: true,
            rect_physical: [0, 0, 1280, 720],
        }],
    });

    let batch = host.read_state(
        &sid,
        &[
            HOST_PRESENCE_URI.to_owned(),
            STATE_URI_STUDIO_STATE.to_owned(),
            STATE_URI_STUDIO_UI_TREE.to_owned(),
            STATE_URI_STUDIO_ACTIVITY.to_owned(),
        ],
    )?;

    let human_presence: HostPresence = serde_json::from_value(
        batch
            .entries
            .get(HOST_PRESENCE_URI)
            .ok_or("missing updated host presence")?
            .value
            .clone(),
    )?;
    assert_eq!(human_presence.actor, HostActor::Human);
    assert!(human_presence.busy);

    let studio_state: StudioAutomationState = serde_json::from_value(
        batch
            .entries
            .get(STATE_URI_STUDIO_STATE)
            .ok_or("missing studio state")?
            .value
            .clone(),
    )?;
    assert_eq!(studio_state.doc_title, "Bracket");
    assert_eq!(studio_state.toast.as_deref(), Some("Sketch active"));

    let ui_tree: UiTreeSnapshot = serde_json::from_value(
        batch
            .entries
            .get(STATE_URI_STUDIO_UI_TREE)
            .ok_or("missing ui tree")?
            .value
            .clone(),
    )?;
    assert_eq!(ui_tree.elements.len(), 1);
    assert_eq!(ui_tree.elements[0].id, "viewport");

    let activity: ActivitySnapshot = serde_json::from_value(
        batch
            .entries
            .get(STATE_URI_STUDIO_ACTIVITY)
            .ok_or("missing activity snapshot")?
            .value
            .clone(),
    )?;
    assert!(activity.human_active);
    assert!(activity.any_active);
    Ok(())
}

#[tokio::test]
async fn state_subscribe_sse_emits_live_events_when_activity_bus_updates() -> TestResult {
    use axp_proto::{StateChangeEvent, StateChangeKind};
    use futures_util::StreamExt;

    use crate::{
        ActivityBus, ActivityPhase, ActorKind, HOST_PRESENCE_URI, STATE_URI_STUDIO_ACTIVITY,
        STATE_URI_STUDIO_STATE, StudioAutomationState,
    };

    let doc = CstDocument::parse(SAMPLE_BOX_DOC)?;
    let host = CalibrAxpHost::new(doc, None)?;
    let bus = Arc::new(ActivityBus::new());
    host.attach_activity_bus(Arc::clone(&bus));
    let dir = tempfile::tempdir()?;
    let router = build_loopback_router(host.runtime().clone(), "calibr-secret", dir.path())?;

    // Open a session using server defaults with explicit 1.0.0 protocol_version.
    let open_body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "session.open",
        "params": {
            "protocol_version": axp_proto::PROTOCOL_VERSION
        }
    })
    .to_string();
    let open_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/")
                .header(header::HOST, "127.0.0.1")
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::AUTHORIZATION, "Bearer calibr-secret")
                .body(Body::from(open_body))?,
        )
        .await?;
    assert_eq!(open_resp.status(), StatusCode::OK);
    let open_json: Value =
        serde_json::from_slice(&axum::body::to_bytes(open_resp.into_body(), usize::MAX).await?)?;
    let session_id = open_json["result"]["session_id"]
        .as_str()
        .ok_or("missing session_id")?
        .to_owned();
    let cap_token = open_json["result"]["cap_token"]
        .as_str()
        .ok_or("missing cap_token")?
        .to_owned();

    // Connect to GET /state/subscribe before mutating ActivityBus to verify live SSE push.
    let sse_resp = router
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(format!(
                    "/state/subscribe?session_id={session_id}&from_seq=1"
                ))
                .header(header::HOST, "127.0.0.1")
                .header(header::AUTHORIZATION, format!("Bearer {cap_token}"))
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(sse_resp.status(), StatusCode::OK);

    let bus_writer = Arc::clone(&bus);
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(25)).await;
        bus_writer.publish(
            ActorKind::Human,
            ActivityPhase::Typing {
                target_id: "prompt-input".to_owned(),
            },
            None,
        );
        bus_writer.set_studio_state(StudioAutomationState {
            doc_title: "Bracket".to_owned(),
            ..StudioAutomationState::default()
        });
    });

    let mut stream = sse_resp.into_body().into_data_stream();
    let mut seen_uris = BTreeSet::new();
    let mut buffer = String::new();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);

    while !(seen_uris.contains(STATE_URI_STUDIO_ACTIVITY)
        && seen_uris.contains(HOST_PRESENCE_URI)
        && seen_uris.contains(STATE_URI_STUDIO_STATE))
    {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        let chunk = tokio::time::timeout(remaining, stream.next())
            .await
            .map_err(|_| "timed out waiting for SSE state change events")?
            .ok_or("SSE stream ended before expected events arrived")??;
        buffer.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(pos) = buffer.find("\n\n") {
            let frame = buffer[..pos].to_owned();
            buffer.drain(..pos + 2);
            for line in frame.lines() {
                if let Some(data) = line.strip_prefix("data:") {
                    let evt: StateChangeEvent = serde_json::from_str(data.trim())?;
                    assert_eq!(evt.kind, StateChangeKind::Updated);
                    seen_uris.insert(evt.uri);
                }
            }
        }
    }

    assert!(seen_uris.contains(STATE_URI_STUDIO_ACTIVITY));
    assert!(seen_uris.contains(HOST_PRESENCE_URI));
    assert!(seen_uris.contains(STATE_URI_STUDIO_STATE));
    Ok(())
}

#[tokio::test]
async fn loopback_router_one_rtt_job_start_executes_calibr_ui_action_on_live_controller()
-> TestResult {
    use axp_proto::JobStartResponse;

    use crate::{LiveStudioController, StudioAction, StudioActionResult};

    let doc = CstDocument::parse(SAMPLE_BOX_DOC)?;
    let (controller, mut rx) = LiveStudioController::channel();
    let recorded = Arc::new(tokio::sync::Mutex::new(Vec::<StudioAction>::new()));
    let recorded_clone = Arc::clone(&recorded);
    let pump = tokio::spawn(async move {
        while let Some(env) = rx.recv().await {
            let name = env.action.action_name();
            recorded_clone.lock().await.push(env.action);
            let _ = env.reply_tx.send(Ok(StudioActionResult {
                ok: true,
                summary: format!("dispatched {name}"),
                toast: None,
                state: None,
                data: json!({ "action": name }),
            }));
        }
    });

    let host = CalibrAxpHost::with_live_controller(doc, None, controller)?;
    let dir = tempfile::tempdir()?;
    let router = build_loopback_router(host.runtime().clone(), "calibr-secret", dir.path())?;

    let open_body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "session.open",
        "params": {
            "protocol_version": axp_proto::PROTOCOL_VERSION
        }
    })
    .to_string();
    let open_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/")
                .header(header::HOST, "127.0.0.1")
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::AUTHORIZATION, "Bearer calibr-secret")
                .body(Body::from(open_body))?,
        )
        .await?;
    assert_eq!(open_resp.status(), StatusCode::OK);
    let open_json: Value =
        serde_json::from_slice(&axum::body::to_bytes(open_resp.into_body(), usize::MAX).await?)?;
    let session_id = open_json["result"]["session_id"]
        .as_str()
        .ok_or("missing session_id")?;
    let cap_token = open_json["result"]["cap_token"]
        .as_str()
        .ok_or("missing cap_token")?;

    let job_body = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "job.start",
        "params": {
            "session_id": session_id,
            "cap_token": cap_token,
            "kind": "capability",
            "name": "calibr.ui.action",
            "params": {
                "action": "workspace_set",
                "workspace": "sketch"
            },
            "wait_ms": 5_000
        }
    })
    .to_string();
    let job_resp = router
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/")
                .header(header::HOST, "127.0.0.1")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(job_body))?,
        )
        .await?;
    assert_eq!(job_resp.status(), StatusCode::OK);
    let job_json: Value =
        serde_json::from_slice(&axum::body::to_bytes(job_resp.into_body(), usize::MAX).await?)?;
    let start_resp: JobStartResponse = serde_json::from_value(job_json["result"].clone())?;
    assert_eq!(start_resp.status, Some(JobStatusProto::Exited { code: 0 }));
    let result_val = start_resp.result.ok_or("missing inline 1-RTT result")?;
    assert_eq!(result_val["ok"], json!(true));
    assert_eq!(result_val["summary"], json!("dispatched workspace_set"));

    let actions = recorded.lock().await.clone();
    assert_eq!(
        actions,
        vec![StudioAction::WorkspaceSet {
            workspace: "sketch".to_owned(),
        }]
    );

    pump.abort();
    Ok(())
}

#[tokio::test]
async fn loopback_router_negotiates_v0_2_0_x_calibr_cad_and_resourceless_session() -> TestResult {
    use axp_proto::{JobStartResponse, JobStatusProto, SessionOpenResponse};
    use axum::body::Body;
    use axum::http::{Method, Request, StatusCode, header};
    use tower::ServiceExt;

    let doc = CstDocument::parse(SAMPLE_BOX_DOC)?;
    let host = CalibrAxpHost::new(doc, None)?;
    let dir = tempfile::tempdir()?;
    let policy = crate::build_loopback_policy_with_min_version(
        "calibr-secret",
        dir.path(),
        Some(axp_proto::PROTOCOL_VERSION_0_2),
    )?;
    let router =
        axp_studio::server::build_loopback_router_with_policy(host.runtime().clone(), policy);

    let open_body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "session.open",
        "params": {
            "protocol_version": axp_proto::PROTOCOL_VERSION_0_2,
            "resources": [],
            "capabilities": ["tool:calibr.view.camera", "tool:calibr.fs.list_files"],
            "profiles": {
                "axp.core": ["0.2"],
                "axp.execution": ["0.2"],
                "axp.state": ["0.2"],
                crate::CALIBR_CAD_PROFILE: ["0.2"]
            },
            "required_profiles": ["axp.execution", crate::CALIBR_CAD_PROFILE]
        }
    })
    .to_string();
    let open_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/")
                .header(header::HOST, "127.0.0.1")
                .header(header::AUTHORIZATION, "Bearer calibr-secret")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(open_body))?,
        )
        .await?;
    assert_eq!(open_resp.status(), StatusCode::OK);
    let open_json: Value =
        serde_json::from_slice(&axum::body::to_bytes(open_resp.into_body(), usize::MAX).await?)?;
    let opened: SessionOpenResponse = serde_json::from_value(open_json["result"].clone())?;
    assert_eq!(
        opened.protocol_version.as_deref(),
        Some(axp_proto::PROTOCOL_VERSION_0_2)
    );
    assert!(
        opened
            .profiles
            .as_ref()
            .is_some_and(|p| p.contains_key(crate::CALIBR_CAD_PROFILE)),
        "expected negotiated x-calibr.cad profile, got {:?}",
        opened.profiles
    );

    let cam_body = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "job.start",
        "params": {
            "session_id": opened.session_id,
            "cap_token": opened.cap_token,
            "kind": "capability",
            "name": "calibr.view.camera",
            "params": { "preset": "front" },
            "wait_ms": 5_000
        }
    })
    .to_string();
    let cam_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/")
                .header(header::HOST, "127.0.0.1")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(cam_body))?,
        )
        .await?;
    assert_eq!(cam_resp.status(), StatusCode::OK);
    let cam_json: Value =
        serde_json::from_slice(&axum::body::to_bytes(cam_resp.into_body(), usize::MAX).await?)?;
    if cam_json["result"].is_null() {
        return Err(format!("calibr.view.camera job.start returned error: {cam_json}").into());
    }
    let cam_start: JobStartResponse = serde_json::from_value(cam_json["result"].clone())?;
    assert_eq!(cam_start.status, Some(JobStatusProto::Exited { code: 0 }));

    let fs_body = json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "job.start",
        "params": {
            "session_id": opened.session_id,
            "cap_token": opened.cap_token,
            "kind": "capability",
            "name": "calibr.fs.list_files",
            "params": {},
            "wait_ms": 5_000
        }
    })
    .to_string();
    let fs_resp = router
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/")
                .header(header::HOST, "127.0.0.1")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(fs_body))?,
        )
        .await?;
    assert_eq!(fs_resp.status(), StatusCode::OK);
    let fs_json: Value =
        serde_json::from_slice(&axum::body::to_bytes(fs_resp.into_body(), usize::MAX).await?)?;
    if let Some(err_obj) = fs_json.get("error") {
        let msg = err_obj.to_string().to_ascii_lowercase();
        assert!(
            msg.contains("workspace"),
            "expected workspace required error, got: {err_obj}"
        );
    } else {
        let fs_start: JobStartResponse = serde_json::from_value(fs_json["result"].clone())?;
        match fs_start.status {
            Some(JobStatusProto::Failed { reason, .. }) => {
                assert!(
                    reason.to_ascii_lowercase().contains("workspace"),
                    "expected workspace required failure, got: {reason}"
                );
            }
            other => {
                return Err(format!(
                    "expected Failed status for resource-less fs.list_files, got {other:?}"
                )
                .into());
            }
        }
    }

    Ok(())
}

#[tokio::test]
async fn loopback_router_negotiates_v1_0_0_x_calibr_cad_and_resourceless_session() -> TestResult {
    use axp_proto::SessionOpenResponse;
    use axum::body::Body;
    use axum::http::{Method, Request, StatusCode, header};
    use tower::ServiceExt;

    let doc = CstDocument::parse(SAMPLE_BOX_DOC)?;
    let host = CalibrAxpHost::new(doc, None)?;
    let dir = tempfile::tempdir()?;
    let policy = crate::build_loopback_policy_with_min_version(
        "calibr-secret",
        dir.path(),
        Some(axp_proto::PROTOCOL_VERSION_0_2),
    )?;
    let router =
        axp_studio::server::build_loopback_router_with_policy(host.runtime().clone(), policy);

    let open_body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "session.open",
        "params": {
            "protocol_version": axp_proto::PROTOCOL_VERSION,
            "resources": [],
            "capabilities": ["tool:calibr.view.camera", "tool:calibr.fs.list_files"],
            "profiles": {
                "axp.core": ["1.0"],
                "axp.execution": ["1.0"],
                "axp.state": ["1.0"],
                crate::CALIBR_CAD_PROFILE: [crate::CALIBR_CAD_PROFILE_VERSION]
            },
            "required_profiles": ["axp.execution", crate::CALIBR_CAD_PROFILE]
        }
    })
    .to_string();
    let open_resp = router
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/")
                .header(header::HOST, "127.0.0.1")
                .header(header::AUTHORIZATION, "Bearer calibr-secret")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(open_body))?,
        )
        .await?;
    assert_eq!(open_resp.status(), StatusCode::OK);
    let open_json: Value =
        serde_json::from_slice(&axum::body::to_bytes(open_resp.into_body(), usize::MAX).await?)?;
    let opened: SessionOpenResponse = serde_json::from_value(open_json["result"].clone())?;
    assert_eq!(
        opened.protocol_version.as_deref(),
        Some(axp_proto::PROTOCOL_VERSION)
    );
    assert_eq!(
        opened
            .profiles
            .as_ref()
            .and_then(|p| p.get(crate::CALIBR_CAD_PROFILE))
            .map(|p| p.version.as_str()),
        Some(crate::CALIBR_CAD_PROFILE_VERSION)
    );

    Ok(())
}

#[tokio::test]
async fn fs_grant_enforcement_blocks_attenuated_export_and_list_files() -> TestResult {
    use axp_proto::{Capability, EnforcementTier, JobStatusProto};
    use axp_studio::RunTool;

    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("part.calibr"), SAMPLE_BOX_DOC)?;
    let doc = CstDocument::parse(SAMPLE_BOX_DOC)?;
    let host = CalibrAxpHost::with_fs_grant_enforcement(
        doc,
        None,
        crate::PathConfinement::default(),
        true,
    )?;

    let (sid, _cap_token) = host
        .open_ai_session(dir.path(), EnforcementTier::DevNone, None)
        .await?;

    // Full session grants fs.read($workspace) and fs.write($workspace), so export, drawing, and cam succeed and emit artifacts.
    let export_job = host
        .studio_host()
        .run_tool(
            &sid,
            RunTool::new(
                "calibr.io.export",
                json!({ "format": "stl", "path": "out/box.stl" }),
            ),
        )
        .await?;
    assert_eq!(export_job.status, Some(JobStatusProto::Exited { code: 0 }));
    assert!(dir.path().join("out/box.stl").is_file());
    assert!(
        export_job
            .result
            .as_ref()
            .and_then(|v| v.get("artifact_id"))
            .and_then(Value::as_str)
            .is_some(),
        "expected artifact_id on calibr.io.export result: {:?}",
        export_job.result
    );

    let drawing_job = host
        .studio_host()
        .run_tool(
            &sid,
            RunTool::new(
                "calibr.drawing.generate",
                json!({ "format": "svg", "path": "out/sheet.svg" }),
            ),
        )
        .await?;
    assert_eq!(drawing_job.status, Some(JobStatusProto::Exited { code: 0 }));
    assert!(dir.path().join("out/sheet.svg").is_file());
    assert!(
        drawing_job
            .result
            .as_ref()
            .and_then(|v| v.get("artifact_id"))
            .and_then(Value::as_str)
            .is_some(),
        "expected artifact_id on calibr.drawing.generate result: {:?}",
        drawing_job.result
    );

    let cam_job = host
        .studio_host()
        .run_tool(
            &sid,
            RunTool::new("calibr.cam.generate", json!({ "path": "out/toolpath.nc" })),
        )
        .await?;
    assert_eq!(cam_job.status, Some(JobStatusProto::Exited { code: 0 }));
    assert!(dir.path().join("out/toolpath.nc").is_file());
    assert!(
        cam_job
            .result
            .as_ref()
            .and_then(|v| v.get("artifact_id"))
            .and_then(Value::as_str)
            .is_some(),
        "expected artifact_id on calibr.cam.generate result: {:?}",
        cam_job.result
    );

    // Verify calibr.io.export is no longer annotated read_only.
    let inspected = host
        .studio_host()
        .inspect_tools(&sid, &["calibr.io.export".to_owned()])?;
    let export_cap = inspected
        .capabilities
        .get("calibr.io.export")
        .ok_or("missing calibr.io.export capability")?;
    assert_eq!(
        export_cap.annotations.as_ref().map(|a| a.read_only),
        Some(false)
    );

    // Delegate child session with tool grants only (attenuating away fs.read / fs.write).
    let (child_sid, _tier, _child_token) = host
        .delegate_subagent_session(
            &sid,
            &[
                Capability("tool:calibr.io.export".to_owned()),
                Capability("tool:calibr.drawing.generate".to_owned()),
                Capability("tool:calibr.cam.generate".to_owned()),
                Capability("tool:calibr.fs.list_files".to_owned()),
            ],
            None,
            Some(true),
        )
        .await?;

    let denied_export = host
        .studio_host()
        .run_tool(
            &child_sid,
            RunTool::new(
                "calibr.io.export",
                json!({ "format": "stl", "path": "out/denied.stl" }),
            ),
        )
        .await;
    match denied_export {
        Err(err) => {
            assert!(
                err.to_string().contains("fs.write($workspace)"),
                "expected fs.write($workspace) denial, got: {err}"
            );
        }
        Ok(res) => match res.status {
            Some(JobStatusProto::Failed { reason, .. }) => {
                assert!(
                    reason.contains("fs.write($workspace)"),
                    "expected fs.write($workspace) failure, got: {reason}"
                );
            }
            other => {
                return Err(format!("expected attenuated export failure, got {other:?}").into());
            }
        },
    }

    let denied_list = host
        .studio_host()
        .run_tool(&child_sid, RunTool::new("calibr.fs.list_files", json!({})))
        .await;
    match denied_list {
        Err(err) => {
            let msg = err.to_string();
            assert!(
                msg.contains("fs.read($workspace)"),
                "expected fs.read($workspace) denial, got: {msg}"
            );
        }
        Ok(res) => match res.status {
            Some(JobStatusProto::Failed { reason, .. }) => {
                assert!(
                    reason.contains("fs.read($workspace)"),
                    "expected fs.read($workspace) failure, got: {reason}"
                );
            }
            other => {
                return Err(
                    format!("expected attenuated list_files failure, got {other:?}").into(),
                );
            }
        },
    }

    for (tool_name, params) in [
        (
            "calibr.drawing.generate",
            json!({ "format": "svg", "path": "out/denied.svg" }),
        ),
        ("calibr.cam.generate", json!({ "path": "out/denied.nc" })),
    ] {
        let denied = host
            .studio_host()
            .run_tool(&child_sid, RunTool::new(tool_name, params))
            .await;
        match denied {
            Err(err) => {
                assert!(
                    err.to_string().contains("fs.write($workspace)"),
                    "expected fs.write($workspace) denial for {tool_name}, got: {err}"
                );
            }
            Ok(res) => match res.status {
                Some(JobStatusProto::Failed { reason, .. }) => {
                    assert!(
                        reason.contains("fs.write($workspace)"),
                        "expected fs.write($workspace) failure for {tool_name}, got: {reason}"
                    );
                }
                other => {
                    return Err(
                        format!("expected attenuated {tool_name} failure, got {other:?}").into(),
                    );
                }
            },
        }
    }

    // Verify subdir traversal / absolute path is rejected before fs grant check.
    for bad_subdir in ["/etc", "../.."] {
        let bad_res = host
            .studio_host()
            .run_tool(
                &sid,
                RunTool::new("calibr.fs.list_files", json!({ "subdir": bad_subdir })),
            )
            .await;
        match bad_res {
            Err(err) => {
                let msg = err.to_string();
                assert!(
                    msg.contains("relative") || msg.contains("traversal"),
                    "expected subdir rejection for {bad_subdir}, got: {msg}"
                );
            }
            Ok(res) => match res.status {
                Some(JobStatusProto::Failed { reason, .. }) => {
                    assert!(
                        reason.contains("relative") || reason.contains("traversal"),
                        "expected subdir rejection for {bad_subdir}, got: {reason}"
                    );
                }
                other => {
                    return Err(format!(
                        "expected subdir rejection for {bad_subdir}, got {other:?}"
                    )
                    .into());
                }
            },
        }
    }

    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn fs_grant_enforcement_accepts_symlinked_workspace_root() -> TestResult {
    use axp_proto::{EnforcementTier, JobStatusProto};
    use axp_studio::RunTool;

    let base = tempfile::tempdir()?;
    let real_ws = base.path().join("real-ws");
    std::fs::create_dir_all(&real_ws)?;
    std::fs::write(real_ws.join("part.calibr"), SAMPLE_BOX_DOC)?;
    let link_ws = base.path().join("link-ws");
    std::os::unix::fs::symlink(&real_ws, &link_ws)?;

    let doc = CstDocument::parse(SAMPLE_BOX_DOC)?;
    let host = CalibrAxpHost::with_fs_grant_enforcement(
        doc,
        None,
        crate::PathConfinement::default(),
        true,
    )?;
    let (sid, _cap) = host
        .open_ai_session(&link_ws, EnforcementTier::DevNone, None)
        .await?;

    let export_job = host
        .studio_host()
        .run_tool(
            &sid,
            RunTool::new(
                "calibr.io.export",
                json!({ "format": "stl", "path": "out/sym.stl" }),
            ),
        )
        .await?;
    assert_eq!(export_job.status, Some(JobStatusProto::Exited { code: 0 }));
    assert!(real_ws.join("out/sym.stl").is_file());

    let list_job = host
        .studio_host()
        .run_tool(&sid, RunTool::new("calibr.fs.list_files", json!({})))
        .await?;
    assert_eq!(list_job.status, Some(JobStatusProto::Exited { code: 0 }));

    Ok(())
}

#[tokio::test]
async fn v1_0_0_strict_validation_rejects_unknown_field_duplicate_field_and_bare_grant()
-> TestResult {
    use axum::body::Body;
    use axum::http::{Method, Request, StatusCode, header};
    use tower::ServiceExt;

    let doc = CstDocument::parse(SAMPLE_BOX_DOC)?;
    let host = CalibrAxpHost::new(doc, None)?;
    let dir = tempfile::tempdir()?;
    let policy = crate::build_loopback_policy_with_min_version(
        "calibr-secret",
        dir.path(),
        Some(axp_proto::PROTOCOL_VERSION_0_2),
    )?;
    let router =
        axp_studio::server::build_loopback_router_with_policy(host.runtime().clone(), policy);

    let post_raw = |raw_body: String| {
        let router = router.clone();
        async move {
            let resp = router
                .oneshot(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/")
                        .header(header::HOST, "127.0.0.1")
                        .header(header::AUTHORIZATION, "Bearer calibr-secret")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(raw_body))?,
                )
                .await?;
            assert_eq!(resp.status(), StatusCode::OK);
            let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await?;
            let val: Value = serde_json::from_slice(&bytes)?;
            Ok::<Value, Box<dyn std::error::Error>>(val)
        }
    };

    // 1. Unknown field in session.open params.
    let unknown_resp = post_raw(
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "session.open",
            "params": {
                "protocol_version": axp_proto::PROTOCOL_VERSION,
                "bogus_field": 1
            }
        })
        .to_string(),
    )
    .await?;
    assert_eq!(
        unknown_resp["error"]["data"]["details"]["reason"],
        json!("unknown_field"),
        "expected unknown_field, got {unknown_resp}"
    );

    // 2. Duplicate key in raw JSON.
    let dup_raw = r#"{"jsonrpc":"2.0","id":2,"method":"session.open","params":{"protocol_version":"1.0.0","protocol_version":"1.0.0"}}"#.to_owned();
    let dup_resp = post_raw(dup_raw).await?;
    assert_eq!(
        dup_resp["error"]["data"]["details"]["reason"],
        json!("duplicate_field"),
        "expected duplicate_field, got {dup_resp}"
    );

    // 3. Bare capability grant without `tool:` prefix.
    let grant_resp = post_raw(
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session.open",
            "params": {
                "protocol_version": axp_proto::PROTOCOL_VERSION,
                "capabilities": ["calibr.view.camera"]
            }
        })
        .to_string(),
    )
    .await?;
    assert_eq!(
        grant_resp["error"]["data"]["details"]["reason"],
        json!("unknown_grant"),
        "expected unknown_grant, got {grant_resp}"
    );

    Ok(())
}

#[tokio::test]
async fn mcp_edge_initialize_list_call_and_delete_session_work_end_to_end() -> TestResult {
    use axum::body::Body;
    use axum::http::{Method, Request, StatusCode, header};
    use tower::ServiceExt;

    let doc = CstDocument::parse(SAMPLE_BOX_DOC)?;
    let host = CalibrAxpHost::new(doc, None)?;
    let dir = tempfile::tempdir()?;
    let policy = crate::build_loopback_policy_with_min_version(
        "calibr-secret",
        dir.path(),
        Some(axp_proto::PROTOCOL_VERSION_0_2),
    )?;
    let router =
        axp_studio::server::build_loopback_router_with_policy(host.runtime().clone(), policy);

    // 1. initialize
    let init_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/mcp")
                .header(header::HOST, "127.0.0.1")
                .header(header::AUTHORIZATION, "Bearer calibr-secret")
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::ACCEPT, "application/json, text/event-stream")
                .body(Body::from(
                    json!({
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {},
                            "clientInfo": { "name": "calibr-test", "version": "1.0.0" }
                        }
                    })
                    .to_string(),
                ))?,
        )
        .await?;
    assert_eq!(init_resp.status(), StatusCode::OK);
    let mcp_session_id = init_resp
        .headers()
        .get("mcp-session-id")
        .and_then(|v| v.to_str().ok())
        .ok_or("missing Mcp-Session-Id header")?
        .to_owned();

    // 2. tools/list
    let list_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/mcp")
                .header(header::HOST, "127.0.0.1")
                .header(header::AUTHORIZATION, "Bearer calibr-secret")
                .header("mcp-session-id", &mcp_session_id)
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::ACCEPT, "application/json, text/event-stream")
                .body(Body::from(
                    json!({
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/list",
                        "params": {}
                    })
                    .to_string(),
                ))?,
        )
        .await?;
    assert_eq!(list_resp.status(), StatusCode::OK);
    let list_json: Value =
        serde_json::from_slice(&axum::body::to_bytes(list_resp.into_body(), usize::MAX).await?)?;
    let tools = list_json["result"]["tools"]
        .as_array()
        .ok_or("expected tools array in tools/list response")?;
    assert!(
        !tools.is_empty(),
        "expected non-empty MCP tools list, got {list_json}"
    );
    let history_tool = tools
        .iter()
        .filter_map(|t| t.get("name").and_then(Value::as_str))
        .find(|name| *name == "calibr.doc.history" || *name == "calibr_doc_history")
        .ok_or("expected calibr.doc.history in MCP tools/list")?
        .to_owned();

    // 3. tools/call
    let call_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/mcp")
                .header(header::HOST, "127.0.0.1")
                .header(header::AUTHORIZATION, "Bearer calibr-secret")
                .header("mcp-session-id", &mcp_session_id)
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::ACCEPT, "application/json, text/event-stream")
                .body(Body::from(
                    json!({
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": history_tool,
                            "arguments": {}
                        }
                    })
                    .to_string(),
                ))?,
        )
        .await?;
    assert_eq!(call_resp.status(), StatusCode::OK);
    let call_json: Value =
        serde_json::from_slice(&axum::body::to_bytes(call_resp.into_body(), usize::MAX).await?)?;
    assert_eq!(call_json["result"]["isError"], json!(false), "{call_json}");

    // 4. DELETE /mcp
    let del_resp = router
        .oneshot(
            Request::builder()
                .method(Method::DELETE)
                .uri("/mcp")
                .header(header::HOST, "127.0.0.1")
                .header(header::AUTHORIZATION, "Bearer calibr-secret")
                .header("mcp-session-id", &mcp_session_id)
                .body(Body::empty())?,
        )
        .await?;
    assert!(
        del_resp.status().is_success(),
        "expected DELETE /mcp 2xx, got {}",
        del_resp.status()
    );

    Ok(())
}
