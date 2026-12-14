//! Exhaustive unified `StudioAction` matrix and live AXP + HTTP integration tests.

use std::collections::BTreeSet;
use std::sync::Arc;

use axp_proto::{
    EnforcementTier, JobPayload, JobStartRequest, JobStatusProto, SessionCloseRequest,
    SessionOpenRequest, StateReadRequest,
};
use calibr::view::{NavPreset, ProjectionMode, ShadingMode};
use calibr_axp::{
    ActivityBus, CalibrAxpHost, HOST_PRESENCE_URI, HostActor, HostPresence, LiveStudioController,
    STATE_URI_STUDIO_STATE, StudioAction, StudioActionResult, StudioAutomationState,
    build_loopback_router,
};
use serde_json::json;

use crate::components::tool_strip::{resolve_toolbar_spec, visible_tool_labels};
use crate::document::{blank_cst_document, compute_scene_mass_props};
use crate::error::AppError;
use crate::state::{
    FeatureBuilderKind, InspectorPanel, StudioState, WorkspaceMode, WorkspaceProfile,
};

fn stage_surface_loft_test_sketches(state: &mut StudioState) -> Result<(), AppError> {
    use calibr::model::{CstPatch, FeatureDecl, PatchOp};
    use calibr::sketch::{Sketch2d, SketchPlane};
    use std::collections::BTreeMap;

    for (idx, z) in [0.0_f64, 20.0_f64].into_iter().enumerate() {
        let mut sk = Sketch2d::new(
            SketchPlane::from_origin_axes([0.0, 0.0, z], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
                .map_err(|e| AppError::Render(e.to_string()))?,
        );
        sk.add_line([0.0, 0.0], [20.0, 0.0], false, false)
            .map_err(|e| AppError::Render(e.to_string()))?;
        sk.add_line([20.0, 0.0], [25.0, 10.0], false, false)
            .map_err(|e| AppError::Render(e.to_string()))?;
        let json = serde_json::to_string(&sk).map_err(|e| AppError::Render(e.to_string()))?;
        let fid = state.next_feature_id();
        let mut params = BTreeMap::new();
        params.insert(
            "sketch_json".to_owned(),
            crate::state::evaluate::quote_cst_string(&json),
        );
        let decl = FeatureDecl::new(fid, "sketch", format!("LoftSec_{idx}")).with_params(params);
        state.apply_cst_patch(
            CstPatch::new(vec![PatchOp::InsertFeature {
                before: state.insert_before_feature(),
                feature: Box::new(decl),
            }]),
            "Stage surface loft section sketch",
        )?;
    }
    Ok(())
}

fn profile_action_name(profile: WorkspaceProfile) -> &'static str {
    match profile {
        WorkspaceProfile::Mcad => "mcad",
        WorkspaceProfile::Direct => "direct",
        WorkspaceProfile::Maker => "maker",
        WorkspaceProfile::Drafting2d => "drafting2d",
        WorkspaceProfile::SimCam => "simcam",
        WorkspaceProfile::Viz => "viz",
    }
}

#[derive(Debug, Clone, PartialEq)]
struct ObservableState {
    active_tool: Option<crate::components::icons::CadIcon>,
    inspector_tag: String,
    toast: Option<(bool, String)>,
    scene_revision: u64,
    geometry_revision: u64,
    sketch_revision: u64,
    body_count: usize,
    feature_count: usize,
    shading: ShadingMode,
    section_count: usize,
    has_file_prompt: bool,
    has_sketch: bool,
    sketch_segments: usize,
    layer_count: usize,
    block_count: usize,
    xref_count: usize,
    has_drawing_sheet: bool,
    sim_fixed: String,
    sim_load: String,
    has_scalar_legend: bool,
    show_combs: bool,
}

impl ObservableState {
    fn capture(state: &StudioState) -> Self {
        Self {
            active_tool: state.active_tool,
            inspector_tag: format!("{:?}", std::mem::discriminant(&state.inspector)),
            toast: state.toast.clone(),
            scene_revision: state.scene_revision,
            geometry_revision: state.geometry_revision,
            sketch_revision: state.sketch_revision,
            body_count: state.bodies.len(),
            feature_count: state.features.len(),
            shading: state.scene.shading,
            section_count: state.scene.section.planes.len(),
            has_file_prompt: state.file_prompt.is_some(),
            has_sketch: state.active_sketch.is_some(),
            sketch_segments: state
                .active_sketch
                .as_ref()
                .map_or(0, |(sk, _)| sk.segments.len()),
            layer_count: state.drafting_layers.len(),
            block_count: state.drafting_blocks.len(),
            xref_count: state.drafting_xrefs.len(),
            has_drawing_sheet: state.scene.drawing_sheet.is_some(),
            sim_fixed: state.sim_setup.fixed_set.clone(),
            sim_load: state.sim_setup.load_set.clone(),
            has_scalar_legend: state.scene.scalar_legend.is_some(),
            show_combs: state.show_curvature_combs,
        }
    }
}

fn is_heavy_eval_tool(label: &str) -> bool {
    matches!(
        label,
        "DFM"
            | "Mold Draft"
            | "Base View"
            | "Section View"
            | "Dimension"
            | "Title Block"
            | "Interference"
            | "Send to Slicer"
    )
}

#[test]
fn every_workspace_profile_and_toolbar_button_dispatches_via_unified_action_bus()
-> Result<(), AppError> {
    // 1. Every WorkspaceMode::ALL (11 tabs) and WorkspaceProfile::ALL (6 profiles) dispatches cleanly.
    let mut nav_state = StudioState::blank();
    nav_state.automation_enabled = true;

    for mode in WorkspaceMode::ALL {
        let res = nav_state.dispatch_action(&StudioAction::WorkspaceSet {
            workspace: mode.label().to_owned(),
        })?;
        assert!(res.ok, "WorkspaceSet failed for {mode:?}");
        assert_eq!(nav_state.workspace, mode);
        assert!(res.state.is_some());
    }

    for profile in WorkspaceProfile::ALL {
        let res = nav_state.dispatch_action(&StudioAction::ProfileSet {
            profile: profile_action_name(profile).to_owned(),
        })?;
        assert!(res.ok, "ProfileSet failed for {profile:?}");
        assert_eq!(nav_state.active_profile, profile);
        // NavPreset is decoupled from WorkspaceProfile switches.
        assert_eq!(nav_state.nav_preset, NavPreset::Calibr);
    }

    // Cycling profile walks cleanly across all 6 profiles and wraps around.
    nav_state.dispatch_action(&StudioAction::ProfileSet {
        profile: "mcad".to_owned(),
    })?;
    let mut cycled = Vec::new();
    for _ in 0..WorkspaceProfile::ALL.len() {
        nav_state.dispatch_action(&StudioAction::ProfileCycle)?;
        cycled.push(nav_state.active_profile);
    }
    assert_eq!(cycled.len(), 6);
    assert_eq!(nav_state.active_profile, WorkspaceProfile::Mcad);

    // Unknown tool label MUST return an error (no silent no-op).
    let unknown_err = nav_state.dispatch_action(&StudioAction::ToolInvoke {
        label: "NonExistentBogusToolbarButton".to_owned(),
    });
    assert!(
        unknown_err.is_err(),
        "unknown toolbar tool must return an explicit error"
    );

    // 2. Build reusable base fixtures once for fast exhaustive button verification.
    let mut blank_base = StudioState::blank();
    blank_base.automation_enabled = true;

    let mut bracket_base = StudioState::blank();
    bracket_base.automation_enabled = true;
    bracket_base.dispatch_action(&StudioAction::DocOpenSample {
        sample_id: "mounting-bracket".to_owned(),
    })?;
    assert!(!bracket_base.bodies.is_empty());

    let mut fea_bracket_base = StudioState::blank();
    fea_bracket_base.automation_enabled = true;
    fea_bracket_base.dispatch_action(&StudioAction::DocOpenSample {
        sample_id: "fea-l-bracket".to_owned(),
    })?;
    assert!(!fea_bracket_base.bodies.is_empty());

    let mut surface_base = StudioState::blank();
    surface_base.automation_enabled = true;
    surface_base.dispatch_action(&StudioAction::WorkspaceSet {
        workspace: "surface".to_owned(),
    })?;
    stage_surface_loft_test_sketches(&mut surface_base)?;
    let _ = surface_base.surface_loft()?;
    assert!(surface_base.bodies.iter().any(|b| b.is_open_surface));

    let mut sketch_regions_base = StudioState::blank();
    sketch_regions_base.automation_enabled = true;
    sketch_regions_base.dispatch_action(&StudioAction::WorkspaceSet {
        workspace: "sketch".to_owned(),
    })?;
    sketch_regions_base.dispatch_action(&StudioAction::SketchDrawRect {
        min: [0.0, 0.0],
        max: [24.0, 20.0],
    })?;
    sketch_regions_base.dispatch_action(&StudioAction::SketchDrawRect {
        min: [12.0, 6.0],
        max: [36.0, 26.0],
    })?;

    // 3. Exhaustively test every visible Row 2 toolbar button across all 6 profiles x 9 workspaces.
    let mut tested_heavy_non_part: BTreeSet<(WorkspaceMode, &'static str)> = BTreeSet::new();
    let mut total_button_checks = 0_usize;

    for profile in WorkspaceProfile::ALL {
        for mode in WorkspaceMode::ALL {
            let labels = visible_tool_labels(profile, mode);
            assert!(
                !labels.is_empty(),
                "expected visible tools for ({profile:?}, {mode:?})"
            );

            for label in labels {
                assert!(
                    resolve_toolbar_spec(profile, mode, false, label).is_some(),
                    "resolve_toolbar_spec missed visible button '{label}' for ({profile:?}, {mode:?})"
                );

                // Non-Part workspaces share identical tool strips across profiles; avoid redundant
                // repeated heavy FEA/HLR/DFM solves while still executing every unique button.
                if mode != WorkspaceMode::Part
                    && is_heavy_eval_tool(label)
                    && !tested_heavy_non_part.insert((mode, label))
                {
                    continue;
                }

                // Attempt from blank first.
                let mut blank_st = blank_base.clone();
                blank_st.dispatch_action(&StudioAction::ProfileSet {
                    profile: profile_action_name(profile).to_owned(),
                })?;
                blank_st.dispatch_action(&StudioAction::WorkspaceSet {
                    workspace: mode.label().to_owned(),
                })?;
                blank_st.toast = None;
                let before_blank = ObservableState::capture(&blank_st);
                let blank_outcome = blank_st.dispatch_action(&StudioAction::ToolInvoke {
                    label: label.to_owned(),
                });

                match blank_outcome {
                    Ok(res) => {
                        assert!(
                            res.ok,
                            "button '{label}' ({profile:?}, {mode:?}) returned !ok"
                        );
                        let after_blank = ObservableState::capture(&blank_st);
                        assert_ne!(
                            before_blank, after_blank,
                            "button '{label}' ({profile:?}, {mode:?}) produced no observable state change on blank doc"
                        );
                    }
                    Err(err) => {
                        let msg = err.to_string();
                        assert!(
                            !msg.contains("unhandled toolbar action")
                                && !msg.contains("unknown toolbar tool"),
                            "button '{label}' ({profile:?}, {mode:?}) fell through unhandled: {msg}"
                        );

                        // Retry on the appropriate geometry-populated fixture.
                        let mut geo_st = if matches!(
                            label,
                            "Region Union" | "Region Cut" | "Region Intersect" | "Finish Sketch"
                        ) {
                            sketch_regions_base.clone()
                        } else if mode == WorkspaceMode::Surface
                            && matches!(label, "Extend" | "Thicken")
                        {
                            surface_base.clone()
                        } else if matches!(label, "Boolean") {
                            fea_bracket_base.clone()
                        } else {
                            bracket_base.clone()
                        };

                        geo_st.dispatch_action(&StudioAction::ProfileSet {
                            profile: profile_action_name(profile).to_owned(),
                        })?;
                        geo_st.dispatch_action(&StudioAction::WorkspaceSet {
                            workspace: mode.label().to_owned(),
                        })?;
                        geo_st.toast = None;
                        let before_geo = ObservableState::capture(&geo_st);
                        let res = geo_st
                            .dispatch_action(&StudioAction::ToolInvoke {
                                label: label.to_owned(),
                            })
                            .map_err(|geo_err| {
                                AppError::Render(format!(
                                    "button '{label}' ({profile:?}, {mode:?}) failed even on geometry fixture: {geo_err}"
                                ))
                            })?;
                        assert!(res.ok);
                        let after_geo = ObservableState::capture(&geo_st);
                        assert_ne!(
                            before_geo, after_geo,
                            "button '{label}' ({profile:?}, {mode:?}) produced no observable state change on geometry fixture"
                        );
                    }
                }
                total_button_checks += 1;
            }
        }
    }

    assert!(
        total_button_checks >= 100,
        "expected >= 100 toolbar button matrix checks, ran {total_button_checks}"
    );
    let _ = std::fs::remove_file(std::env::temp_dir().join("calibr_slicer_export.3mf"));
    Ok(())
}

#[tokio::test]
async fn live_axp_http_action_and_capability_reflect_in_live_studio_state()
-> Result<(), Box<dyn std::error::Error>> {
    let bus = Arc::new(ActivityBus::new());
    let (controller, mut rx) = LiveStudioController::channel();

    let mut initial_state = StudioState::blank();
    initial_state.activity_bus = Arc::clone(&bus);
    initial_state.automation_enabled = true;
    initial_state.live_controller = Some(controller.clone());
    initial_state.sync_automation();

    let live_state = Arc::new(tokio::sync::Mutex::new(initial_state));
    let pump_state = Arc::clone(&live_state);
    let pump_handle = tokio::spawn(async move {
        while let Some(env) = rx.recv().await {
            let reply = {
                let mut st = pump_state.lock().await;
                st.dispatch_action(&env.action)
                    .map_err(|err| err.to_string())
            };
            let _ = env.reply_tx.send(reply);
        }
    });

    // 1. Mount unified pure-AXP loopback router on the same CalibrAxpHost + ActivityBus.
    let workspace_root = std::env::temp_dir();
    let host = CalibrAxpHost::with_live_controller(blank_cst_document(), None, controller.clone())?;
    host.attach_activity_bus(Arc::clone(&bus));

    let token = "test-live-studio-bearer-token-9876543210";
    let router = build_loopback_router(host.runtime().clone(), token, &workspace_root)?;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let base_url = format!("http://{addr}");
    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    // 2. Connect an external axp_client::Client + open an in-process AI session on the same host.
    let axp_http = axp_client::Client::new(&base_url)?;
    let discovery = axp_http.discover().await?;
    assert_eq!(discovery.protocol, "axp");
    assert_eq!(discovery.title, "Calibr Studio");

    let http_sess = axp_http
        .open_session_with_token(&SessionOpenRequest::default(), token)
        .await?;
    let (sid, _) = host
        .open_ai_session(&workspace_root, EnforcementTier::DevNone, None)
        .await?;

    let post_action = |action: StudioAction| {
        let client = axp_http.clone();
        let session_id = http_sess.session_id.clone();
        let cap_token = http_sess.cap_token.clone();
        async move {
            let resp = client
                .start_job(&JobStartRequest {
                    session_id,
                    cap_token,
                    payload: JobPayload::Capability {
                        name: "calibr.ui.action".to_owned(),
                        params: serde_json::to_value(&action)?,
                    },
                    cwd: None,
                    capabilities: Vec::new(),
                    idempotency_key: None,
                    dry_run: false,
                    expected_revision: None,
                    wait_ms: Some(10_000),
                })
                .await?;
            assert_eq!(resp.status, Some(JobStatusProto::Exited { code: 0 }));
            let val = resp.result.ok_or("missing 1-RTT calibr.ui.action result")?;
            let parsed: StudioActionResult = serde_json::from_value(val)?;
            Ok::<_, Box<dyn std::error::Error>>(parsed)
        }
    };

    // Start state: blank document with zero bodies and zero features.
    {
        let st = live_state.lock().await;
        assert!(st.bodies.is_empty());
        assert!(st.features.is_empty());
    }

    // Step 1 (HTTP AXP 1-RTT): Switch to Sketch workspace (enters 3D datum-plane picker), then start XY sketch.
    let res = post_action(StudioAction::WorkspaceSet {
        workspace: "sketch".to_owned(),
    })
    .await?;
    assert!(res.ok);
    {
        let st = live_state.lock().await;
        assert_eq!(st.workspace, WorkspaceMode::Sketch);
        assert!(st.pending_sketch_plane_pick);
        assert!(st.active_sketch.is_none());
    }
    let res = post_action(StudioAction::SketchStart {
        plane: Some("xy".to_owned()),
        offset_mm: None,
        body_id: None,
        face_index: None,
    })
    .await?;
    assert!(res.ok);
    {
        let st = live_state.lock().await;
        assert!(!st.pending_sketch_plane_pick);
        assert!(st.active_sketch.is_some());
    }

    // Step 2 (AXP calibr.ui.action): Draw a closed 40x30 mm rectangle in the live sketch.
    let draw_job = host
        .run_tool(
            &sid,
            "calibr.ui.action",
            json!({
                "action": "sketch_draw_rect",
                "min": [0.0, 0.0],
                "max": [40.0, 30.0]
            }),
            false,
            None,
            Some(5_000),
        )
        .await?;
    assert_eq!(draw_job.status, Some(JobStatusProto::Exited { code: 0 }));
    {
        let st = live_state.lock().await;
        let seg_count = st
            .active_sketch
            .as_ref()
            .map_or(0, |(sk, _)| sk.segments.len());
        assert_eq!(seg_count, 4);
    }

    // Step 3 (HTTP AXP 1-RTT): Open Extrude FeatureBuilder and set depth = 20 mm.
    let res = post_action(StudioAction::FeatureBuilderOpen {
        kind: "extrude".to_owned(),
    })
    .await?;
    assert!(res.ok);
    let res = post_action(StudioAction::FeatureBuilderSetParam {
        key: "primary".to_owned(),
        value: "20 mm".to_owned(),
    })
    .await?;
    assert!(res.ok);
    {
        let st = live_state.lock().await;
        match &st.inspector {
            InspectorPanel::FeatureBuilder(fb) => {
                assert_eq!(fb.kind, FeatureBuilderKind::Extrude);
                assert_eq!(fb.primary_value, "20 mm");
            }
            other => {
                return Err(format!("expected Extrude FeatureBuilder, got {other:?}").into());
            }
        }
    }

    // Step 4 (AXP calibr.ui.action): Apply Extrude FeatureBuilder -> produces live 3D solid Body 1!
    let extrude_job = host
        .run_tool(
            &sid,
            "calibr.ui.action",
            json!({ "action": "feature_builder_apply" }),
            false,
            None,
            Some(10_000),
        )
        .await?;
    assert_eq!(extrude_job.status, Some(JobStatusProto::Exited { code: 0 }));
    {
        let st = live_state.lock().await;
        assert_eq!(st.bodies.len(), 1);
        assert_eq!(st.features.len(), 2);
        assert_eq!(st.workspace, WorkspaceMode::Part);
        assert_eq!(st.inspector, InspectorPanel::Hidden);
    }

    // Step 5 (HTTP AXP 1-RTT): Open Fillet FeatureBuilder, set radius = 2 mm, and Apply!
    let res = post_action(StudioAction::FeatureBuilderOpen {
        kind: "fillet".to_owned(),
    })
    .await?;
    assert!(res.ok);
    let res = post_action(StudioAction::FeatureBuilderSetParam {
        key: "primary".to_owned(),
        value: "2 mm".to_owned(),
    })
    .await?;
    assert!(res.ok);
    let res = post_action(StudioAction::FeatureBuilderApply).await?;
    assert!(res.ok);
    {
        let st = live_state.lock().await;
        assert_eq!(st.bodies.len(), 1);
        assert_eq!(st.features.len(), 3);
        assert_eq!(st.inspector, InspectorPanel::Hidden);
    }

    // Step 6 (AXP calibr.param.set): Mutates engine AND immediately reflects in live StudioState!
    let param_job = host
        .run_tool(
            &sid,
            "calibr.param.set",
            json!({ "name": "flange_t", "value": "12 mm" }),
            false,
            None,
            Some(10_000),
        )
        .await?;
    assert_eq!(param_job.status, Some(JobStatusProto::Exited { code: 0 }));
    {
        let st = live_state.lock().await;
        assert!(
            st.params
                .iter()
                .any(|p| p.name == "flange_t" && p.expr == "12 mm"),
            "expected calibr.param.set to reflect in live StudioState.params"
        );
    }

    // Step 7 (HTTP AXP 1-RTT): Toggle projection & view camera -> verifies live viewport state mutations.
    let res = post_action(StudioAction::ViewProjectionToggle).await?;
    assert!(res.ok);
    {
        let st = live_state.lock().await;
        assert_eq!(st.scene.camera.projection, ProjectionMode::Orthographic);
    }

    // Step 8 (AXP calibr.doc.undo #1): Reverts calibr.param.set in both engine and live StudioState.
    let undo_param_job = host
        .run_tool(
            &sid,
            "calibr.doc.undo",
            json!({}),
            false,
            None,
            Some(10_000),
        )
        .await?;
    assert_eq!(
        undo_param_job.status,
        Some(JobStatusProto::Exited { code: 0 })
    );
    {
        let st = live_state.lock().await;
        assert!(
            !st.history.doc.to_text().contains("flange_t"),
            "expected first calibr.doc.undo to revert flange_t in live StudioState"
        );
        assert_eq!(st.features.len(), 3);
    }

    // Step 9 (AXP calibr.doc.undo #2): Reverts Fillet on live StudioState via LiveStudioController!
    let undo_fillet_job = host
        .run_tool(
            &sid,
            "calibr.doc.undo",
            json!({}),
            false,
            None,
            Some(10_000),
        )
        .await?;
    assert_eq!(
        undo_fillet_job.status,
        Some(JobStatusProto::Exited { code: 0 })
    );
    {
        let st = live_state.lock().await;
        assert_eq!(
            st.features.len(),
            2,
            "expected second calibr.doc.undo to revert Fillet feature in live StudioState"
        );
        assert_eq!(st.bodies.len(), 1);
    }

    // Step 10 (HTTP AXP state.read): Live studio state and host presence match mutated StudioState!
    let state_entry = axp_http
        .read_state(&StateReadRequest {
            session_id: http_sess.session_id.clone(),
            cap_token: http_sess.cap_token.clone(),
            uri: STATE_URI_STUDIO_STATE.to_owned(),
        })
        .await?;
    let snap: StudioAutomationState = serde_json::from_value(state_entry.value)?;
    assert_eq!(snap.body_count, 1);
    assert_eq!(snap.active_view.workspace, "Modeling");
    assert_eq!(snap.active_view.projection, "Orthographic");

    let presence_entry = axp_http
        .read_state(&StateReadRequest {
            session_id: http_sess.session_id.clone(),
            cap_token: http_sess.cap_token.clone(),
            uri: HOST_PRESENCE_URI.to_owned(),
        })
        .await?;
    let presence: HostPresence = serde_json::from_value(presence_entry.value)?;
    assert_eq!(presence.actor, HostActor::Idle);
    assert!(!presence.busy);
    assert!(
        !bus.replay_since(0).is_empty(),
        "expected dispatched actions to publish ActivityEvents on ActivityBus"
    );

    let _ = axp_http
        .close_session(&SessionCloseRequest {
            session_id: http_sess.session_id,
            cap_token: http_sess.cap_token,
        })
        .await;
    let _ = host.close_session(&sid);
    server_handle.abort();
    pump_handle.abort();
    Ok(())
}

#[test]
fn closing_unit1_sidebar_status_overlays_tutorials_and_assistant_actions_work()
-> Result<(), Box<dyn std::error::Error>> {
    let mut state = StudioState::blank();
    state.dispatch_action(&StudioAction::DocOpenSample {
        sample_id: "mounting-bracket".to_owned(),
    })?;
    assert!(!state.features.is_empty(), "sample should seed features");
    assert!(!state.bodies.is_empty(), "sample should seed bodies");

    // 1. Sidebar: rollback, body expand, body visibility, body isolate, config apply
    let first_fid = state.features[0].id;
    let rb_res = state.dispatch_action(&StudioAction::SidebarSetRollback {
        feature_id: Some(first_fid),
    })?;
    assert_eq!(rb_res.data["rollback_index"], json!(0));
    assert_eq!(state.rollback_index, Some(0));

    let rb_clear = state.dispatch_action(&StudioAction::SidebarSetRollback { feature_id: None })?;
    assert!(rb_clear.data["rollback_index"].is_null());
    assert_eq!(state.rollback_index, None);

    let first_bid = state.bodies[0].id;
    let exp_res =
        state.dispatch_action(&StudioAction::SidebarToggleBodyExpanded { body_id: first_bid })?;
    assert_eq!(exp_res.data["expanded"], json!(false));
    assert!(state.collapsed_bodies.contains(&first_bid));

    let vis_res =
        state.dispatch_action(&StudioAction::SidebarToggleBodyVisibility { body_id: first_bid })?;
    assert_eq!(vis_res.data["visible"], json!(false));
    let vis_res2 =
        state.dispatch_action(&StudioAction::SidebarToggleBodyVisibility { body_id: first_bid })?;
    assert_eq!(vis_res2.data["visible"], json!(true));

    let iso_res = state.dispatch_action(&StudioAction::SidebarIsolateBody {
        body_id: Some(first_bid),
    })?;
    assert_eq!(iso_res.data["isolated_body"], json!(first_bid));
    let iso_clear = state.dispatch_action(&StudioAction::SidebarIsolateBody { body_id: None })?;
    assert!(iso_clear.data["isolated_body"].is_null());

    let cfg_name = state.active_config.clone();
    let cfg_res = state.dispatch_action(&StudioAction::SidebarApplyConfig {
        name: cfg_name.clone(),
    })?;
    assert_eq!(cfg_res.data["active_config"], json!(cfg_name));

    // 2. Sidebar Maker actions
    let box_res = state.dispatch_action(&StudioAction::SidebarAppendMakerShape {
        shape: "box".to_owned(),
    })?;
    assert_eq!(box_res.data["shape"], json!("Box"));
    let cyl_res = state.dispatch_action(&StudioAction::SidebarAppendMakerShape {
        shape: "cylinder".to_owned(),
    })?;
    assert_eq!(cyl_res.data["shape"], json!("Cylinder"));
    let hole_res = state.dispatch_action(&StudioAction::SidebarMakerToggleHole)?;
    assert!(hole_res.data["is_hole"].is_boolean());
    let _ = state.dispatch_action(&StudioAction::SidebarMakerDropToWorkplane)?;

    // 3. Status Bar: OSNAP, ORTHO, NavPreset
    let prev_osnap = state.osnap_enabled;
    let osnap_res = state.dispatch_action(&StudioAction::StatusToggleOsnap)?;
    assert_eq!(osnap_res.data["osnap"], json!(!prev_osnap));
    assert_eq!(state.osnap_enabled, !prev_osnap);

    let prev_ortho = state.ortho_enabled;
    let ortho_res = state.dispatch_action(&StudioAction::StatusToggleOrtho)?;
    assert_eq!(ortho_res.data["ortho"], json!(!prev_ortho));
    assert_eq!(state.ortho_enabled, !prev_ortho);

    let prev_nav = state.nav_preset;
    let nav_res = state.dispatch_action(&StudioAction::StatusCycleNavPreset)?;
    assert_ne!(state.nav_preset, prev_nav);
    assert_eq!(nav_res.data["nav_preset"], json!(state.nav_preset.label()));

    // 4. Viewport Overlays: PaperSheetAdd/Select, PaletteExecute, ExportExecute (STEP + STL)
    let initial_sheets = state.paper_sheets.len();
    let add_sheet = state.dispatch_action(&StudioAction::PaperSheetAdd)?;
    assert_eq!(state.paper_sheets.len(), initial_sheets + 1);
    assert_eq!(add_sheet.data["sheet_count"], json!(initial_sheets + 1));
    let sel_sheet = state.dispatch_action(&StudioAction::PaperSheetSelect { index: 0 })?;
    assert_eq!(state.active_sheet_index, 0);
    assert_eq!(sel_sheet.data["active_sheet"], json!(0));

    let pal_res = state.dispatch_action(&StudioAction::PaletteExecute {
        label: "Extrude Boss".to_owned(),
    })?;
    assert!(pal_res.ok);
    assert_eq!(pal_res.data["message"], json!("Extrude Boss"));

    let tmp_dir = std::env::temp_dir().join(format!("calibr_export_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir)?;
    let step_path = tmp_dir.join("unit1_export.step");
    let step_res = state.dispatch_action(&StudioAction::ExportExecute {
        format: "STEP".to_owned(),
        path: step_path.display().to_string(),
    })?;
    assert!(step_path.is_file(), "STEP export file should exist");
    assert!(
        step_res.data["bytes_written"].as_u64().unwrap_or(0) > 0,
        "STEP export should write non-empty bytes"
    );

    let stl_path = tmp_dir.join("unit1_export.stl");
    let stl_res = state.dispatch_action(&StudioAction::ExportExecute {
        format: "STL".to_owned(),
        path: stl_path.display().to_string(),
    })?;
    assert!(stl_path.is_file(), "STL export file should exist");
    assert!(
        stl_res.data["bytes_written"].as_u64().unwrap_or(0) > 0,
        "STL export should write non-empty bytes"
    );
    let _ = std::fs::remove_dir_all(&tmp_dir);

    // 5. Tutorials: TutorialStart, TutorialAdvance, TutorialDismiss
    let tut_id = crate::state::start_hub_tutorials()[0].id.to_owned();
    let tut_start = state.dispatch_action(&StudioAction::TutorialStart {
        tutorial_id: tut_id.clone(),
    })?;
    assert_eq!(tut_start.data["tutorial_step"], json!(0));
    assert!(state.active_tutorial.is_some());

    let tut_adv = state.dispatch_action(&StudioAction::TutorialAdvance)?;
    assert_eq!(tut_adv.data["active"], json!(true));
    assert_eq!(tut_adv.data["tutorial_step"], json!(1));

    let tut_dismiss = state.dispatch_action(&StudioAction::TutorialDismiss)?;
    assert_eq!(tut_dismiss.data["active"], json!(false));
    assert!(state.active_tutorial.is_none());

    // 5b. JSON-driven OnboardingTutorial round-trip, predicate auto-advance, and Show Me
    let custom_spec = calibr_axp::OnboardingTutorialSpec {
        id: "json-tutorial".to_owned(),
        title: "JSON Tutorial".to_owned(),
        steps: vec![
            calibr_axp::TutorialStep {
                title: "Open Sketch".to_owned(),
                narration: "Switch to Sketch workspace.".to_owned(),
                action: Some(StudioAction::WorkspaceSet {
                    workspace: "sketch".to_owned(),
                }),
                target_semantic_id: Some("tool.create-sketch".to_owned()),
                predicate: Some(calibr_axp::TutorialPredicate::WorkspaceIs {
                    workspace: "sketch".to_owned(),
                }),
            },
            calibr_axp::TutorialStep {
                title: "Build Sample".to_owned(),
                narration: "Open Mounting Bracket sample.".to_owned(),
                action: Some(StudioAction::DocOpenSample {
                    sample_id: "mounting-bracket".to_owned(),
                }),
                target_semantic_id: Some("topbar.workspace-switcher".to_owned()),
                predicate: Some(calibr_axp::TutorialPredicate::BodyCountAtLeast { count: 1 }),
            },
            calibr_axp::TutorialStep {
                title: "Done".to_owned(),
                narration: "Final review step.".to_owned(),
                action: None,
                target_semantic_id: None,
                predicate: None,
            },
        ],
        current_step: 0,
    };
    let spec_json =
        serde_json::to_string(&custom_spec).map_err(|err| AppError::Render(err.to_string()))?;
    let parsed_tut =
        crate::state::OnboardingTutorial::from_json(&spec_json).map_err(AppError::Cli)?;
    assert_eq!(parsed_tut.id, "json-tutorial");
    assert_eq!(parsed_tut.steps.len(), 3);

    state.start_tutorial_from_spec(custom_spec);
    assert_eq!(
        state.active_tutorial.as_ref().map(|t| t.current_step),
        Some(0)
    );

    // Triggering step 0's predicate via dispatch_action auto-advances once to step 1.
    let _ = state.dispatch_action(&StudioAction::WorkspaceSet {
        workspace: "sketch".to_owned(),
    })?;
    assert_eq!(
        state.active_tutorial.as_ref().map(|t| t.current_step),
        Some(1)
    );

    // TutorialShowMe on step 1 runs DocOpenSample and auto-advances once to step 2 (no double-advance).
    let show_me_res = state.dispatch_action(&StudioAction::TutorialShowMe)?;
    assert_eq!(show_me_res.data["executed"], json!(true));
    assert_eq!(
        state.active_tutorial.as_ref().map(|t| t.current_step),
        Some(2)
    );
    let _ = state.dispatch_action(&StudioAction::TutorialDismiss)?;

    // Recursive tutorial-control actions are rejected in both JSON loading and runtime dispatch.
    let recursive_spec = calibr_axp::OnboardingTutorialSpec {
        id: "recursive-guard".to_owned(),
        title: "Recursive Guard".to_owned(),
        steps: vec![calibr_axp::TutorialStep {
            title: "Self Call".to_owned(),
            narration: "Must be rejected cleanly.".to_owned(),
            action: Some(StudioAction::TutorialShowMe),
            target_semantic_id: None,
            predicate: None,
        }],
        current_step: 0,
    };
    let recursive_json =
        serde_json::to_string(&recursive_spec).map_err(|err| AppError::Render(err.to_string()))?;
    assert!(crate::state::OnboardingTutorial::from_json(&recursive_json).is_err());

    state.start_tutorial_from_spec(recursive_spec);
    assert!(state.run_tutorial_show_me().is_err());
    assert!(
        state
            .dispatch_action(&StudioAction::TutorialShowMe)
            .is_err()
    );
    let _ = state.dispatch_action(&StudioAction::TutorialDismiss)?;

    // 6. Assistant Drawer: AssistantSetTab, AssistantRunPlaybook, AssistantNewThread, PendingPatch
    let tab_res = state.dispatch_action(&StudioAction::AssistantSetTab {
        tab: "playbooks".to_owned(),
    })?;
    assert_eq!(tab_res.data["tab"], json!("Playbooks"));
    assert_eq!(
        state.copilot.active_tab,
        crate::state::CopilotTab::Playbooks
    );

    let pb_res = state.dispatch_action(&StudioAction::AssistantRunPlaybook {
        playbook: "hygiene_audit".to_owned(),
    })?;
    assert_eq!(pb_res.data["playbook"], json!("Hygiene Audit"));
    assert!(pb_res.data["playbook_report"].is_string());

    let err_pb = state.dispatch_action(&StudioAction::AssistantRunPlaybook {
        playbook: "nonexistent_playbook".to_owned(),
    });
    assert!(err_pb.is_err(), "unknown playbook must return Err");

    let new_thread = state.dispatch_action(&StudioAction::AssistantNewThread)?;
    assert!(new_thread.ok);

    let approve_none = state.dispatch_action(&StudioAction::AssistantApprovePendingPatch)?;
    assert_eq!(approve_none.data["applied"], json!(false));
    let discard_none = state.dispatch_action(&StudioAction::AssistantDiscardPendingPatch)?;
    assert_eq!(discard_none.data["has_pending_patch"], json!(false));

    Ok(())
}

#[test]
fn closing_unit2_specialized_inspector_panel_actions_execute_real_computations()
-> Result<(), Box<dyn std::error::Error>> {
    // 1. Mounting bracket: DirectEditApply, MoldSetPullDir, MoldSetMinDraftDeg,
    //    ExplodeAuto, ExplodeSetFactor, ExplodeCollapse, DesignStudyRefresh, DesignStudyRun,
    //    ErgoSetPosture, ErgoRecompute, PrintPreflightRecompute, PrintPreflightClearHighlights,
    //    RenderStudioSetQuality, RenderStudioRun.
    let mut state = StudioState::default();
    state.open_sample("mounting-bracket")?;

    // Direct Edit
    state.start_direct_edit();
    let de_res = state.dispatch_action(&StudioAction::DirectEditApply)?;
    assert!(de_res.ok);
    assert_eq!(de_res.data["applied"], json!(true));
    assert_eq!(de_res.data["op_name"], json!("OffsetFace"));

    // Mold Tooling
    let mold_dir = state.dispatch_action(&StudioAction::MoldSetPullDir {
        dir: [1.0, 0.0, 0.0],
    })?;
    assert!(mold_dir.ok);
    assert!(mold_dir.data["core_area_mm2"].as_f64().is_some());
    assert!(mold_dir.data["undercut_area_mm2"].as_f64().is_some());

    let mold_draft = state.dispatch_action(&StudioAction::MoldSetMinDraftDeg { deg: 2.0 })?;
    assert!(mold_draft.ok);
    assert_eq!(mold_draft.data["min_draft_deg"], json!(2.0));

    // Exploded View
    let exp_auto = state.dispatch_action(&StudioAction::ExplodeAuto)?;
    assert!(exp_auto.ok);
    assert_eq!(exp_auto.data["exploded_pct"], json!(100.0));

    let exp_half = state.dispatch_action(&StudioAction::ExplodeSetFactor { factor: 0.5 })?;
    assert!(exp_half.ok);
    assert_eq!(exp_half.data["exploded_pct"], json!(50.0));

    let exp_collapse = state.dispatch_action(&StudioAction::ExplodeCollapse)?;
    assert!(exp_collapse.ok);
    assert_eq!(exp_collapse.data["exploded_pct"], json!(0.0));

    // Design Study (keep sample budget small so test runs quickly and deterministically)
    let ds_refresh = state.dispatch_action(&StudioAction::DesignStudyRefresh)?;
    assert!(ds_refresh.ok);
    assert!(
        ds_refresh.data["variable_count"].as_u64().unwrap_or(0) > 0,
        "mounting-bracket should expose numeric parameters for design study"
    );
    state.design_study.sample_count = 4;
    let ds_run = state.dispatch_action(&StudioAction::DesignStudyRun)?;
    assert!(ds_run.ok);
    assert!(
        ds_run.data["eval_count"].as_u64().unwrap_or(0) > 0,
        "DesignStudyRun must execute real evaluations"
    );
    assert!(state.design_study.result.is_some());

    let ds_cancel = state.dispatch_action(&StudioAction::DesignStudyCancel)?;
    assert!(ds_cancel.ok);

    // Ergonomics
    let ergo_posture = state.dispatch_action(&StudioAction::ErgoSetPosture {
        posture: "seated".to_owned(),
    })?;
    assert!(ergo_posture.ok);
    assert_eq!(ergo_posture.data["posture"], json!("Seated"));
    assert!(ergo_posture.data["ergo_risk_level"].is_string());

    let ergo_recomp = state.dispatch_action(&StudioAction::ErgoRecompute)?;
    assert!(ergo_recomp.ok);
    assert!(ergo_recomp.data["rula_score"].as_u64().is_some());
    assert!(ergo_recomp.data["reba_score"].as_u64().is_some());
    assert!(state.ergo.report.is_some());

    // Print Preflight
    let pre_pp_overlays = state.scene.overlays.len();
    assert!(
        pre_pp_overlays > 0,
        "expected prior Mold/Ergo actions to leave non-preflight overlays"
    );
    let pp_recomp = state.dispatch_action(&StudioAction::PrintPreflightRecompute)?;
    assert!(pp_recomp.ok);
    assert!(pp_recomp.data["body_count"].as_u64().unwrap_or(0) > 0);
    assert!(pp_recomp.data["overhang_triangles"].as_u64().is_some());
    assert!(state.print_preflight.report.is_some());

    let pp_clear = state.dispatch_action(&StudioAction::PrintPreflightClearHighlights)?;
    assert!(pp_clear.ok);
    assert_eq!(pp_clear.data["overlay_count"], json!(pre_pp_overlays));
    assert!(state.print_preflight.emitted_overlays.is_empty());

    // Render Studio
    let rs_qual = state.dispatch_action(&StudioAction::RenderStudioSetQuality {
        preset: "draft".to_owned(),
    })?;
    assert!(rs_qual.ok);
    assert_eq!(rs_qual.data["preset"], json!("Draft"));
    assert_eq!(rs_qual.data["render_size"], json!([320, 240]));

    let rs_run = state.dispatch_action(&StudioAction::RenderStudioRun { output_path: None })?;
    assert!(rs_run.ok);
    assert_eq!(rs_run.data["render_size"], json!([320, 240]));
    assert!(rs_run.data["samples_completed"].as_u64().unwrap_or(0) > 0);
    assert!(state.render_studio.last_frame_rgba.is_some());

    let rs_cancel = state.dispatch_action(&StudioAction::RenderStudioCancel)?;
    assert!(rs_cancel.ok);

    // 2. FEA L-Bracket: SimApplyMaterial, SimGenerateMesh, SimRunFea
    let mut fea_state = StudioState::default();
    fea_state.open_sample("fea-l-bracket")?;

    let mat_res = fea_state.dispatch_action(&StudioAction::SimApplyMaterial {
        slug: "steel_1045".to_owned(),
    })?;
    assert!(mat_res.ok);
    assert_eq!(mat_res.data["material_id"], json!("steel_1045"));

    let mesh_res = fea_state.dispatch_action(&StudioAction::SimGenerateMesh)?;
    assert!(mesh_res.ok);
    assert!(mesh_res.data["nodes"].as_u64().unwrap_or(0) > 0);
    assert!(mesh_res.data["elements"].as_u64().unwrap_or(0) > 0);

    let fix_res = fea_state.dispatch_action(&StudioAction::SimSetFixedSupport {
        face_set: Some("X-min".to_owned()),
        body_id: None,
        face_index: None,
    })?;
    assert!(fix_res.ok);
    let load_res = fea_state.dispatch_action(&StudioAction::SimSetLoad {
        force_n: Some([0.0, 0.0, -1000.0]),
        face_set: Some("X-max".to_owned()),
        body_id: None,
        face_index: None,
    })?;
    assert!(load_res.ok);

    let fea_res = fea_state.dispatch_action(&StudioAction::SimRunFea)?;
    assert!(fea_res.ok);
    assert!(
        fea_res.data["von_mises_mpa"].as_f64().unwrap_or(0.0) > 0.0,
        "SimRunFea must produce positive von Mises stress"
    );

    // 3. Surface Knit & Thicken on an open surface body
    let mut surf_state = StudioState::default();
    surf_state.open_sample("mounting-bracket")?;
    surf_state.dispatch_action(&StudioAction::WorkspaceSet {
        workspace: "surface".to_owned(),
    })?;
    stage_surface_loft_test_sketches(&mut surf_state)?;
    let _ = surf_state.surface_loft()?;
    let knit_res = surf_state.dispatch_action(&StudioAction::SurfaceKnitApply {
        tolerance_mm: Some(0.05),
    })?;
    assert!(knit_res.ok);
    assert!(knit_res.data["feature_id"].as_u64().is_some());

    let _ = surf_state.surface_loft()?;
    let thicken_res = surf_state.dispatch_action(&StudioAction::SurfaceThickenApply {
        thickness_mm: Some(2.0),
    })?;
    assert!(thicken_res.ok);
    assert!(thicken_res.data["feature_id"].as_u64().is_some());

    Ok(())
}

#[test]
fn external_export_and_render_actions_reject_path_traversal_and_escape()
-> Result<(), Box<dyn std::error::Error>> {
    let mut state = StudioState::blank();
    state.open_sample("mounting-bracket")?;

    let traversal = state.dispatch_action(&StudioAction::ExportExecute {
        format: "STEP".to_owned(),
        path: "../../etc/calibr_escape.step".to_owned(),
    });
    assert!(
        traversal.is_err(),
        "external AXP export must reject parent traversal"
    );

    let outside = state.dispatch_action(&StudioAction::ExportExecute {
        format: "STL".to_owned(),
        path: "/etc/calibr_forbidden.stl".to_owned(),
    });
    assert!(
        outside.is_err(),
        "external AXP export must reject paths outside workspace/temp roots"
    );

    let render_escape = state.dispatch_action(&StudioAction::RenderStudioRun {
        output_path: Some("/etc/calibr_forbidden.png".to_owned()),
    });
    assert!(
        render_escape.is_err(),
        "external AXP render must reject paths outside workspace/temp roots"
    );

    Ok(())
}

#[test]
fn ui_zoom_actions_cycle_and_snap_presets() -> Result<(), Box<dyn std::error::Error>> {
    let mut state = StudioState::blank();
    state.automation_enabled = true;
    assert_eq!(state.ui_zoom_percent, 100);

    let r1 = state.dispatch_action(&StudioAction::StatusCycleUiZoom)?;
    assert_eq!(state.ui_zoom_percent, 110);
    assert_eq!(r1.data["ui_zoom_percent"], json!(110));

    let r2 = state.dispatch_action(&StudioAction::StatusCycleUiZoom)?;
    assert_eq!(state.ui_zoom_percent, 125);
    assert_eq!(r2.data["ui_zoom_percent"], json!(125));

    let r3 = state.dispatch_action(&StudioAction::StatusCycleUiZoom)?;
    assert_eq!(state.ui_zoom_percent, 90);
    assert_eq!(r3.data["ui_zoom_percent"], json!(90));

    let r4 = state.dispatch_action(&StudioAction::StatusCycleUiZoom)?;
    assert_eq!(state.ui_zoom_percent, 100);
    assert_eq!(r4.data["ui_zoom_percent"], json!(100));

    let r5 = state.dispatch_action(&StudioAction::UiZoomSet { percent: 122 })?;
    assert_eq!(state.ui_zoom_percent, 125);
    assert_eq!(r5.data["ui_zoom_percent"], json!(125));

    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn unified_single_axp_host_shares_undo_stack_across_human_and_axp_edits()
-> Result<(), Box<dyn std::error::Error>> {
    let (controller, mut rx) = LiveStudioController::channel();
    let mut state = StudioState::blank();
    state.live_controller = Some(controller);
    state.open_sample("mounting-bracket")?;
    let host = state.ensure_axp_host()?;

    let shared_state = Arc::new(tokio::sync::Mutex::new(state));
    let pump_state = Arc::clone(&shared_state);
    let pump_handle = tokio::spawn(async move {
        while let Some(env) = rx.recv().await {
            let reply = {
                let mut st = pump_state.lock().await;
                st.dispatch_action(&env.action)
                    .map_err(|err| err.to_string())
            };
            let _ = env.reply_tx.send(reply);
        }
    });

    let (sid, _) = host
        .open_ai_session(std::env::temp_dir(), EnforcementTier::DevNone, None)
        .await?;

    {
        let st = shared_state.lock().await;
        assert_eq!(
            st.history.doc.to_canonical_text(),
            host.current_cst_source().await
        );
    }

    // 1. Human edit
    {
        let mut st = shared_state.lock().await;
        let _ = st.dispatch_action_as(
            &StudioAction::ParamSet {
                name: "custom_w".to_owned(),
                value: "80 mm".to_owned(),
            },
            calibr_axp::ActorKind::Human,
        )?;
        assert_eq!(st.history.undo_stack.undo_len(), 1);
        assert_eq!(
            st.history.doc.to_canonical_text(),
            host.current_cst_source().await
        );
    }

    // 2. AXP calibr.param.set + calibr.feature.extrude + calibr.material.assign
    let p_resp = host
        .run_tool(
            &sid,
            "calibr.param.set".to_owned(),
            json!({ "name": "custom_w", "value": "95 mm" }),
            false,
            None,
            Some(10_000),
        )
        .await?;
    assert_eq!(p_resp.status, Some(JobStatusProto::Exited { code: 0 }));

    let f_resp = host
        .run_tool(
            &sid,
            "calibr.feature.extrude".to_owned(),
            json!({
                "name": "BossExtra",
                "plane": "xy",
                "points": "[[0 mm, 0 mm], [10 mm, 0 mm], [10 mm, 10 mm], [0 mm, 10 mm]]",
                "distance": "12 mm"
            }),
            false,
            None,
            Some(10_000),
        )
        .await?;
    assert_eq!(f_resp.status, Some(JobStatusProto::Exited { code: 0 }));

    let m_resp = host
        .run_tool(
            &sid,
            "calibr.material.assign".to_owned(),
            json!({ "preset": "al_6061_t6" }),
            false,
            None,
            Some(10_000),
        )
        .await?;
    assert_eq!(m_resp.status, Some(JobStatusProto::Exited { code: 0 }));

    {
        let st = shared_state.lock().await;
        assert_eq!(st.history.undo_stack.undo_len(), 3);
        assert_eq!(st.render_studio.active_material_slug, "al_6061_t6");
        assert_eq!(
            st.history.doc.to_canonical_text(),
            host.current_cst_source().await
        );
    }

    // 3. AXP undo, then Human undo, then AXP redo
    let u1 = host
        .run_tool(
            &sid,
            "calibr.doc.undo".to_owned(),
            json!({}),
            false,
            None,
            Some(10_000),
        )
        .await?;
    assert_eq!(u1.status, Some(JobStatusProto::Exited { code: 0 }));

    {
        let mut st = shared_state.lock().await;
        assert_eq!(st.history.undo_stack.undo_len(), 2);
        assert_eq!(st.history.undo_stack.redo_len(), 1);
        assert_eq!(
            st.history.doc.to_canonical_text(),
            host.current_cst_source().await
        );
        assert!(st.undo()?);
        assert_eq!(st.history.undo_stack.undo_len(), 1);
        assert_eq!(st.history.undo_stack.redo_len(), 2);
        assert_eq!(
            st.history.doc.to_canonical_text(),
            host.current_cst_source().await
        );
    }

    let r1 = host
        .run_tool(
            &sid,
            "calibr.doc.redo".to_owned(),
            json!({}),
            false,
            None,
            Some(10_000),
        )
        .await?;
    assert_eq!(r1.status, Some(JobStatusProto::Exited { code: 0 }));

    {
        let st = shared_state.lock().await;
        assert_eq!(st.history.undo_stack.undo_len(), 2);
        assert_eq!(st.history.undo_stack.redo_len(), 1);
        assert_eq!(
            st.history.doc.to_canonical_text(),
            host.current_cst_source().await
        );
    }

    pump_handle.abort();
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn assistant_and_detach_server_reuse_same_axp_host_arc() -> Result<(), Box<dyn std::error::Error>> {
    let mut state = StudioState::blank();
    let h1 = state.ensure_axp_host()?;
    let h2 = state.ensure_axp_host()?;
    assert!(Arc::ptr_eq(&h1, &h2));

    state.apply_param_edit("test_w", "42 mm")?;
    let h3 = state.ensure_axp_host()?;
    assert!(Arc::ptr_eq(&h1, &h3));

    let (_endpoint, _token) = state.assistant_start_detach_server()?;
    let h4 = state
        .axp_host
        .as_ref()
        .ok_or("expected axp_host to remain populated")?;
    assert!(Arc::ptr_eq(&h1, h4));

    let rt = crate::state::shared_axp_tokio_rt()?;
    let cst = rt.block_on(h1.current_cst_source());
    assert!(
        cst.contains("42 mm"),
        "expected synced CST to contain 42 mm"
    );
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn read_only_playbook_tool_guard_prevents_mutating_block_on()
-> Result<(), Box<dyn std::error::Error>> {
    let mut state = StudioState::blank();
    let err = state.run_axp_tool_and_read_state(
        "calibr.param.set",
        json!({ "name": "w", "value": "10 mm" }),
        &[],
    );
    assert!(
        err.is_err(),
        "mutating capability must be rejected on UI thread"
    );

    let ok = state.run_axp_tool_and_read_state(
        "calibr.hygiene.audit",
        json!({}),
        &[calibr_axp::STATE_URI_PROJECT_SUMMARY],
    );
    assert!(ok.is_ok(), "read-only tool failed: {ok:?}");
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn offloaded_compute_does_not_block_concurrent_lightweight_live_actions()
-> Result<(), Box<dyn std::error::Error>> {
    use std::time::{Duration, Instant};

    use crate::state::{PreparedLiveAction, execute_compute_job};

    let bus = Arc::new(ActivityBus::new());
    let (controller, mut rx) = LiveStudioController::channel();

    let mut initial_state = StudioState::blank();
    initial_state.activity_bus = Arc::clone(&bus);
    initial_state.automation_enabled = true;
    initial_state.live_controller = Some(controller.clone());
    initial_state.open_sample("mounting-bracket")?;
    initial_state.dispatch_action(&StudioAction::RenderStudioSetQuality {
        preset: "studio".to_owned(),
    })?;
    let initial_theme = initial_state.theme;
    initial_state.sync_automation();

    let live_state = Arc::new(tokio::sync::Mutex::new(initial_state));
    let pump_state = Arc::clone(&live_state);
    let pump_handle = tokio::spawn(async move {
        while let Some(env) = rx.recv().await {
            let prep = {
                let mut st = pump_state.lock().await;
                st.prepare_live_action(&env.action)
            };
            match prep {
                PreparedLiveAction::Immediate(reply) => {
                    let _ = env.reply_tx.send(*reply);
                }
                PreparedLiveAction::Offloaded(job) => {
                    let failure_handle = job.failure_handle();
                    let (tx, job_rx) = tokio::sync::oneshot::channel();
                    tokio::task::spawn_blocking(move || {
                        let _ = tx.send(execute_compute_job(*job));
                    });
                    let commit_state = Arc::clone(&pump_state);
                    tokio::spawn(async move {
                        let reply = match job_rx.await {
                            Ok(outcome) => {
                                let mut st = commit_state.lock().await;
                                st.apply_compute_result(outcome)
                                    .map_err(|err| err.to_string())
                            }
                            Err(_) => {
                                let msg = "background compute worker dropped".to_owned();
                                let mut st = commit_state.lock().await;
                                let _ = st.fail_compute_job_if_active(failure_handle, &msg);
                                Err(msg)
                            }
                        };
                        let _ = env.reply_tx.send(reply);
                    });
                }
            }
        }
    });

    let heavy_ctrl = controller.clone();
    let heavy_task = tokio::spawn(async move {
        heavy_ctrl
            .dispatch(StudioAction::RenderStudioRun { output_path: None })
            .await
    });

    // Let the pump dequeue and offload RenderStudioRun onto spawn_blocking.
    tokio::time::sleep(Duration::from_millis(5)).await;

    let cam_t0 = Instant::now();
    let cam_res = controller
        .dispatch(StudioAction::ViewCamera {
            eye: [120.0, -90.0, 75.0],
            target: [0.0, 0.0, 0.0],
        })
        .await?;
    let cam_elapsed = cam_t0.elapsed();
    assert!(cam_res.ok);
    assert!(
        cam_elapsed < Duration::from_millis(50),
        "ViewCamera blocked behind RenderStudioRun ({cam_elapsed:?})"
    );

    let theme_t0 = Instant::now();
    let theme_res = controller.dispatch(StudioAction::ThemeToggle).await?;
    let theme_elapsed = theme_t0.elapsed();
    assert!(theme_res.ok);
    assert!(
        theme_elapsed < Duration::from_millis(50),
        "ThemeToggle blocked behind RenderStudioRun ({theme_elapsed:?})"
    );

    let heavy_res = heavy_task.await??;
    assert!(heavy_res.ok);
    {
        let st = live_state.lock().await;
        assert_ne!(st.theme, initial_theme);
        assert!(st.render_studio.last_frame_rgba.is_some());
        assert!(!st.render_studio.running);
    }

    drop(controller);
    pump_handle.abort();
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn stale_compute_result_is_discarded_after_geometry_edit_but_kept_after_camera_orbit()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::render_studio::{RenderQualityPreset, execute_path_trace_render};
    use crate::state::compute::ComputeJobOutcome;
    use crate::state::{execute_fea_solve, execute_sim_mesh};

    let mut state = StudioState::default();
    state.open_sample("fea-l-bracket")?;
    state.sim_set_fixed_support(Some("X-min"), None)?;
    state.sim_set_load(Some([0.0, 0.0, -1000.0]), Some("X-max"), None)?;

    // 1. Camera orbit (scene_revision only) MUST NOT invalidate an in-flight FEA job.
    let (fea_in1, fea_stamp1) = state.prepare_fea_solve_input_stamped(None)?;
    let fea_out1 = execute_fea_solve(fea_in1)?;
    let prev_scene_rev = state.scene_revision;
    let prev_geom_rev = state.geometry_revision;
    state.orbit_by(24.0, -10.0);
    assert!(state.scene_revision > prev_scene_rev);
    assert_eq!(state.geometry_revision, prev_geom_rev);
    assert!(state.try_apply_fea_solve_output(fea_out1, fea_stamp1)?);
    assert!(!state.sim_setup.is_solving);
    assert!(state.sim_setup.last_fea_result.is_some());
    let preserved_min_fos = state.sim_setup.min_fos;
    let preserved_fea_ptr = state.sim_setup.last_fea_result.as_ref().map(Arc::as_ptr);

    // 2. Geometry mutation (ParamSet -> geometry_revision) MUST discard stale FEA and keep prior result.
    let (fea_in2, fea_stamp2) = state.prepare_fea_solve_input_stamped(None)?;
    let fea_out2 = execute_fea_solve(fea_in2)?;
    state.dispatch_action(&StudioAction::ParamSet {
        name: "arm_x".to_owned(),
        value: "90 mm".to_owned(),
    })?;
    assert!(state.geometry_revision > fea_stamp2.geometry_revision);
    assert!(!state.try_apply_fea_solve_output(fea_out2, fea_stamp2)?);
    assert!(!state.sim_setup.is_solving);
    assert!(state.sim_setup.active_cancel.is_none());
    assert_eq!(state.sim_setup.min_fos, preserved_min_fos);
    assert_eq!(
        state.sim_setup.last_fea_result.as_ref().map(Arc::as_ptr),
        preserved_fea_ptr
    );
    assert!(
        state
            .toast
            .as_ref()
            .is_some_and(|(_, msg)| msg.contains("Discarded stale")),
        "expected stale discard toast, got {:?}",
        state.toast
    );

    // 3. RenderStudio: camera orbit keeps result; geometry edit discards & rejects via apply_compute_result.
    state.render_studio.preset = RenderQualityPreset::Draft;
    let (r_in1, r_stamp1) = state.prepare_render_job_input_stamped(None)?;
    let r_out1 = execute_path_trace_render(r_in1)?;
    state.orbit_by(-15.0, 8.0);
    assert!(state.try_apply_render_job_output(r_out1, r_stamp1)?);
    let preserved_frame = state.render_studio.last_frame_rgba.clone();
    assert!(preserved_frame.is_some());

    let (r_in2, r_stamp2) = state.prepare_render_job_input_stamped(None)?;
    let r_out2 = execute_path_trace_render(r_in2)?;
    state.dispatch_action(&StudioAction::ParamSet {
        name: "arm_x".to_owned(),
        value: "75 mm".to_owned(),
    })?;
    let stale_err = state.apply_compute_result(ComputeJobOutcome::RenderStudioRun {
        stamp: r_stamp2,
        result: Ok(r_out2),
    });
    assert!(
        stale_err.is_err(),
        "expected stale RenderStudioRun commit error"
    );
    assert!(!state.render_studio.running);
    assert!(state.render_studio.cancel_token.is_none());
    assert_eq!(state.render_studio.last_frame_rgba, preserved_frame);

    // 4. SimGenerateMesh: geometry edit discards stale mesh output and clears is_solving.
    let (m_in, m_stamp) = state.prepare_sim_mesh_input()?;
    let m_out = execute_sim_mesh(m_in)?;
    state.dispatch_action(&StudioAction::ParamSet {
        name: "arm_x".to_owned(),
        value: "80 mm".to_owned(),
    })?;
    assert!(!state.try_apply_sim_mesh_output(m_out, m_stamp)?);
    assert!(!state.sim_setup.is_solving);
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn superseded_job_id_late_arrival_preserves_active_job_state()
-> Result<(), Box<dyn std::error::Error>> {
    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::render_studio::execute_path_trace_render;

    let mut state = StudioState::default();
    state.open_sample("fea-l-bracket")?;
    state.sim_set_fixed_support(Some("X-min"), None)?;
    state.sim_set_load(Some([0.0, 0.0, -1000.0]), Some("X-max"), None)?;

    // 1. FEA: start job 1, cancel + supersede with job 2, feed job 1 failure late.
    let fea_c1 = Arc::new(AtomicBool::new(false));
    let (_fea_in1, fea_stamp1) = state.prepare_fea_solve_input_stamped(Some(fea_c1))?;
    state.cancel_active_fea();
    let fea_c2 = Arc::new(AtomicBool::new(false));
    let (_fea_in2, fea_stamp2) = state.prepare_fea_solve_input_stamped(Some(fea_c2))?;
    assert!(fea_stamp2.job_id > fea_stamp1.job_id);
    assert!(!state.fail_fea_job_if_active(fea_stamp1, "late fea cancel"));
    assert!(state.sim_setup.is_solving);
    assert_eq!(state.sim_setup.active_job_id, fea_stamp2.job_id);
    assert!(
        state
            .sim_setup
            .active_cancel
            .as_ref()
            .is_some_and(|c| !c.load(Ordering::Relaxed))
    );
    // Clean up FEA job 2 before testing RenderStudio and DesignStudy.
    assert!(state.fail_fea_job_if_active(fea_stamp2, "done"));
    assert!(!state.sim_setup.is_solving);

    // 2. RenderStudio: start job 1, cancel + supersede with job 2, feed job 1 output late.
    let (r_in1, r_stamp1) = state.prepare_render_job_input_stamped(None)?;
    state.cancel_render_job();
    let (_r_in2, r_stamp2) = state.prepare_render_job_input_stamped(None)?;
    assert!(r_stamp2.job_id > r_stamp1.job_id);
    let r_out1 = execute_path_trace_render(r_in1)?;
    assert!(!state.try_apply_render_job_output(r_out1, r_stamp1)?);
    assert!(!state.fail_render_job_if_active(r_stamp1, "late render err"));
    assert!(state.render_studio.running);
    assert_eq!(state.render_studio.active_job_id, r_stamp2.job_id);
    assert!(
        state
            .render_studio
            .cancel_token
            .as_ref()
            .is_some_and(|c| !c.load(Ordering::Relaxed))
    );

    // 3. DesignStudy: start job 1, cancel + supersede with job 2, feed job 1 failure late.
    state.seed_design_study_variables();
    let ds_c1 = Arc::new(AtomicBool::new(false));
    let (_ds_in1, ds_stamp1) = state.prepare_design_study_input_stamped(Some(ds_c1))?;
    state.cancel_design_study();
    let ds_c2 = Arc::new(AtomicBool::new(false));
    let (_ds_in2, ds_stamp2) = state.prepare_design_study_input_stamped(Some(ds_c2))?;
    assert!(ds_stamp2.job_id > ds_stamp1.job_id);
    assert!(!state.fail_design_study_if_active(ds_stamp1, "late study err"));
    assert!(state.design_study.running);
    assert_eq!(state.design_study.active_job_id, ds_stamp2.job_id);
    assert!(
        state
            .design_study
            .cancel_token
            .as_ref()
            .is_some_and(|c| !c.load(Ordering::Relaxed))
    );

    Ok(())
}

#[test]
fn doc_save_and_doc_open_confinement_rejects_traversal_and_escapes()
-> Result<(), Box<dyn std::error::Error>> {
    let ws_root =
        std::env::temp_dir().join(format!("calibr_doc_confinement_{}", std::process::id()));
    let outside_root =
        std::env::temp_dir().join(format!("calibr_doc_outside_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ws_root);
    let _ = std::fs::remove_dir_all(&outside_root);
    std::fs::create_dir_all(&ws_root)?;
    std::fs::create_dir_all(&outside_root)?;

    let mut state = StudioState::default();
    state.open_sample("mounting-bracket")?;
    state.history.file_path = Some(ws_root.join("seed.calibr"));

    // 1. Parent traversal rejected.
    let err_trav = state.dispatch_action(&StudioAction::DocSave {
        path: "../escape.calibr".to_owned(),
    });
    assert!(err_trav.is_err(), "parent traversal must be rejected");

    // 2. Absolute path outside workspace rejected (even inside temp_dir).
    let outside_file = outside_root.join("outside.calibr");
    std::fs::write(&outside_file, "calibr 1\nunits mm\nlifecycle in_work\n")?;
    let err_abs_save = state.dispatch_action(&StudioAction::DocSave {
        path: outside_file.display().to_string(),
    });
    assert!(
        err_abs_save.is_err(),
        "absolute path outside workspace must be rejected for doc_save"
    );
    let err_abs_open = state.dispatch_action(&StudioAction::DocOpen {
        path: outside_file.display().to_string(),
    });
    assert!(
        err_abs_open.is_err(),
        "absolute path outside workspace must be rejected for doc_open"
    );

    // 3. Symlink escape rejected on Unix.
    #[cfg(unix)]
    {
        let symlink_path = ws_root.join("escape_link");
        std::os::unix::fs::symlink(&outside_root, &symlink_path)?;
        let err_sym_open = state.dispatch_action(&StudioAction::DocOpen {
            path: "escape_link/outside.calibr".to_owned(),
        });
        assert!(
            err_sym_open.is_err(),
            "symlink escape must be rejected for doc_open"
        );
        let err_sym_save = state.dispatch_action(&StudioAction::DocSave {
            path: "escape_link/new.calibr".to_owned(),
        });
        assert!(
            err_sym_save.is_err(),
            "symlink escape must be rejected for doc_save"
        );
    }

    // 4. Non-.calibr extension rejected for doc_save.
    let err_ext = state.dispatch_action(&StudioAction::DocSave {
        path: "model.step".to_owned(),
    });
    assert!(
        err_ext.is_err(),
        "doc_save must reject non-.calibr extension"
    );

    // 5. Valid workspace-relative .calibr roundtrip succeeds.
    let save_res = state.dispatch_action(&StudioAction::DocSave {
        path: "sub/bracket.calibr".to_owned(),
    })?;
    assert!(save_res.ok);
    assert!(ws_root.join("sub/bracket.calibr").is_file());
    assert!(save_res.data["bytes_written"].as_u64().unwrap_or(0) > 0);

    let expected_bodies = state.scene.bodies.len();
    let expected_features = state.features.len();

    let _ = state.dispatch_action(&StudioAction::DocReset)?;
    state.history.file_path = Some(ws_root.join("seed.calibr"));
    let open_res = state.dispatch_action(&StudioAction::DocOpen {
        path: "sub/bracket.calibr".to_owned(),
    })?;
    assert!(open_res.ok);
    assert_eq!(open_res.data["body_count"], json!(expected_bodies));
    assert_eq!(open_res.data["feature_count"], json!(expected_features));

    let _ = std::fs::remove_dir_all(&ws_root);
    let _ = std::fs::remove_dir_all(&outside_root);
    Ok(())
}

#[test]
fn select_face_edge_body_and_fea_face_load_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
    let mut state = StudioState::default();
    state.open_sample("fea-l-bracket")?;
    state.sim_set_fixed_support(Some("X-min"), None)?;
    state.sim_set_load(Some([0.0, 0.0, -1000.0]), Some("X-max"), None)?;
    let host = state.ensure_axp_host()?;
    let dir = std::env::temp_dir().join(format!("calibr_sel_fea_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    let rt = tokio::runtime::Runtime::new()?;
    let (sid, _token) = rt.block_on(host.open_ai_session(&dir, EnforcementTier::DevNone, None))?;

    let eval = state
        .last_eval
        .as_ref()
        .ok_or("missing evaluated fea-l-bracket")?;
    let body = eval
        .bodies
        .get(&calibr::model::BodyId(1))
        .ok_or("missing body 1")?;
    let face_ids = body.solid.face_ids();
    let edge_ids = body.solid.edge_ids();
    assert!(face_ids.len() >= 2, "expected at least 2 faces");
    assert!(!edge_ids.is_empty(), "expected at least 1 edge");

    let face_a = face_ids[0].index();
    let face_b = face_ids[face_ids.len() - 1].index();
    let edge_a = edge_ids[0].index();

    // 1. SelectBody, SelectFace (append), SelectEdge (append) -> verify state://selection/active.
    let sel_body = state.dispatch_action(&StudioAction::SelectBody {
        body_id: 1,
        append: false,
    })?;
    assert!(sel_body.ok);
    let sel_face = state.dispatch_action(&StudioAction::SelectFace {
        body_id: 1,
        face_index: face_a,
        append: true,
    })?;
    assert!(sel_face.ok);
    let sel_edge = state.dispatch_action(&StudioAction::SelectEdge {
        body_id: 1,
        edge_index: edge_a,
        append: true,
    })?;
    assert!(sel_edge.ok);

    let active_sel = host.read_state(&sid, &[calibr_axp::STATE_URI_SELECTION_ACTIVE.to_owned()])?;
    let sel_val = &active_sel
        .entries
        .get(calibr_axp::STATE_URI_SELECTION_ACTIVE)
        .ok_or("missing state://selection/active")?
        .value;
    assert_eq!(sel_val["body_ids"], json!([1]));
    assert_eq!(sel_val["faces"], json!([[1, u64::from(face_a)]]));
    assert_eq!(sel_val["edges"], json!([[1, u64::from(edge_a)]]));

    // 2. ClearSelection clears all active selection sets.
    let cleared = state.dispatch_action(&StudioAction::ClearSelection)?;
    assert!(cleared.ok);
    let cleared_sel =
        host.read_state(&sid, &[calibr_axp::STATE_URI_SELECTION_ACTIVE.to_owned()])?;
    let cleared_val = &cleared_sel
        .entries
        .get(calibr_axp::STATE_URI_SELECTION_ACTIVE)
        .ok_or("missing state://selection/active after clear")?
        .value;
    assert_eq!(cleared_val["body_ids"], json!([]));
    assert_eq!(cleared_val["faces"], json!([]));
    assert_eq!(cleared_val["edges"], json!([]));

    // 3. Assign FEA fixed support + load by face and run FEA.
    let fix_res = state.dispatch_action(&StudioAction::SimSetFixedSupport {
        face_set: None,
        body_id: Some(1),
        face_index: Some(face_a),
    })?;
    assert!(fix_res.ok);
    assert_eq!(
        fix_res.data["fixed_set"],
        json!(format!("Face {face_a} (Body 1)"))
    );

    let load_res = state.dispatch_action(&StudioAction::SimSetLoad {
        force_n: Some([0.0, 0.0, -500.0]),
        face_set: None,
        body_id: Some(1),
        face_index: Some(face_b),
    })?;
    assert!(load_res.ok);
    assert_eq!(
        load_res.data["load_set"],
        json!(format!("Face {face_b} (Body 1)"))
    );
    assert_eq!(load_res.data["load_force_n"], json!([0.0, 0.0, -500.0]));

    let fea_res = state.dispatch_action(&StudioAction::SimRunFea)?;
    assert!(fea_res.ok);
    let vm = fea_res.data["von_mises_mpa"]
        .as_f64()
        .ok_or("missing von_mises_mpa")?;
    assert!(vm > 0.0, "expected positive von Mises stress, got {vm}");
    let _ = std::fs::remove_dir_all(&dir);

    Ok(())
}

#[test]
fn sketch_start_constraint_ops_finish_and_extrude() -> Result<(), Box<dyn std::error::Error>> {
    let mut state = StudioState::default();
    let start_res = state.dispatch_action(&StudioAction::SketchStart {
        plane: Some("xy".to_owned()),
        offset_mm: None,
        body_id: None,
        face_index: None,
    })?;
    assert!(start_res.ok);
    assert_eq!(start_res.data["workspace"], json!("Sketch"));

    // Draw 4 lines forming a 40x20 rectangle with slightly skewed endpoints, then constrain & solve.
    let l0 = state.dispatch_action(&StudioAction::SketchDrawLine {
        start: [0.0, 0.0],
        end: [40.0, 1.0],
    })?;
    let l1 = state.dispatch_action(&StudioAction::SketchDrawLine {
        start: [40.0, 0.0],
        end: [41.0, 20.0],
    })?;
    let l2 = state.dispatch_action(&StudioAction::SketchDrawLine {
        start: [40.0, 20.0],
        end: [0.0, 20.0],
    })?;
    let l3 = state.dispatch_action(&StudioAction::SketchDrawLine {
        start: [0.0, 20.0],
        end: [0.0, 0.0],
    })?;
    let s0 = u32::try_from(l0.data["segment_id"].as_u64().ok_or("missing s0")?)?;
    let s1 = u32::try_from(l1.data["segment_id"].as_u64().ok_or("missing s1")?)?;
    let s2 = u32::try_from(l2.data["segment_id"].as_u64().ok_or("missing s2")?)?;
    let s3 = u32::try_from(l3.data["segment_id"].as_u64().ok_or("missing s3")?)?;

    let _ = state.dispatch_action(&StudioAction::SketchAddConstraint {
        kind: "horizontal".to_owned(),
        segment_a: Some(s0),
        segment_b: None,
        point_a: None,
        point_b: None,
        value_mm: None,
    })?;
    let _ = state.dispatch_action(&StudioAction::SketchAddConstraint {
        kind: "vertical".to_owned(),
        segment_a: Some(s1),
        segment_b: None,
        point_a: None,
        point_b: None,
        value_mm: None,
    })?;
    let _ = state.dispatch_action(&StudioAction::SketchAddConstraint {
        kind: "coincident".to_owned(),
        segment_a: None,
        segment_b: None,
        point_a: Some(calibr_axp::SketchPointRef {
            segment_id: Some(s0),
            point_id: None,
            handle: Some("end".to_owned()),
        }),
        point_b: Some(calibr_axp::SketchPointRef {
            segment_id: Some(s1),
            point_id: None,
            handle: Some("start".to_owned()),
        }),
        value_mm: None,
    })?;
    let _ = state.dispatch_action(&StudioAction::SketchAddConstraint {
        kind: "distance".to_owned(),
        segment_a: None,
        segment_b: None,
        point_a: Some(calibr_axp::SketchPointRef {
            segment_id: Some(s0),
            point_id: None,
            handle: Some("start".to_owned()),
        }),
        point_b: Some(calibr_axp::SketchPointRef {
            segment_id: Some(s0),
            point_id: None,
            handle: Some("end".to_owned()),
        }),
        value_mm: Some(50.0),
    })?;
    let _ = state.dispatch_action(&StudioAction::SketchAddConstraint {
        kind: "equal".to_owned(),
        segment_a: Some(s0),
        segment_b: Some(s2),
        point_a: None,
        point_b: None,
        value_mm: None,
    })?;

    let c_res = state.dispatch_action(&StudioAction::SketchDrawCircle {
        center: [25.0, 10.0],
        radius: 4.0,
    })?;
    let sc = u32::try_from(
        c_res.data["segment_id"]
            .as_u64()
            .ok_or("missing circle id")?,
    )?;
    let rad_res = state.dispatch_action(&StudioAction::SketchAddConstraint {
        kind: "radius".to_owned(),
        segment_a: Some(sc),
        segment_b: None,
        point_a: None,
        point_b: None,
        value_mm: Some(5.0),
    })?;
    assert!(rad_res.ok);

    let off_res = state.dispatch_action(&StudioAction::SketchOffset {
        segment_ids: vec![s0],
        distance_mm: 2.0,
    })?;
    assert_eq!(off_res.data["added_count"], json!(1));

    let fil_res = state.dispatch_action(&StudioAction::SketchFillet {
        seg_a: s2,
        seg_b: s3,
        radius_mm: 2.0,
    })?;
    assert!(fil_res.ok);

    let fin_res = state.dispatch_action(&StudioAction::SketchFinish { discard: false })?;
    assert!(fin_res.ok);
    assert_eq!(fin_res.data["workspace"], json!("Part"));
    assert!(
        fin_res.data["profile_count"].as_u64().unwrap_or(0) >= 1,
        "expected at least 1 staged closed profile, got {:?}",
        fin_res.data
    );

    let open_fb = state.dispatch_action(&StudioAction::FeatureBuilderOpen {
        kind: "extrude".to_owned(),
    })?;
    assert!(open_fb.ok);
    let apply_fb = state.dispatch_action(&StudioAction::FeatureBuilderApply)?;
    assert!(apply_fb.ok);
    assert!(!state.bodies.is_empty(), "expected extruded 3D body");
    assert!(state.last_eval.is_some(), "expected evaluated 3D solid");
    Ok(())
}

#[test]
fn assembly_insert_mate_interference_step_joint_live() -> Result<(), Box<dyn std::error::Error>> {
    let mut state = StudioState::default();
    let cst = "calibr 1\nunits mm\nlifecycle in_work\nbody 1 \"Base\"\nfeature 1 box \"BaseBox\" body=1 {\n    width = 40 mm\n    depth = 30 mm\n    height = 15 mm\n}\n";
    let _ = state.dispatch_action(&StudioAction::DocApplyCst {
        cst_source: cst.to_owned(),
    })?;
    assert_eq!(state.bodies.len(), 1);

    let ins = state.dispatch_action(&StudioAction::AssemblyInsert)?;
    assert!(ins.ok);
    assert_eq!(ins.data["body_count"], json!(2));

    let mate = state.dispatch_action(&StudioAction::AssemblyAddMate {
        part_a: None,
        part_b: None,
        mate_kind: Some("coincident".to_owned()),
        offset_mm: None,
    })?;
    assert!(mate.ok);
    assert_eq!(mate.data["mate_kind"], json!("coincident"));
    assert_eq!(mate.data["mate_id"], json!(1));

    let int_res = state.dispatch_action(&StudioAction::AssemblyCheckInterference)?;
    assert!(int_res.ok);
    assert!(int_res.data.get("interference_count").is_some());
    assert!(int_res.data.get("broad_phase_pairs").is_some());

    let step_err = state.dispatch_action(&StudioAction::AssemblyStepJoint {
        joint_id: 999,
        target_value: 0.5,
    });
    assert!(
        step_err.is_err(),
        "expected error when stepping non-existent joint 999"
    );
    Ok(())
}

#[test]
fn drawing_cam_cfd_mbd_live_actions_execute_real_computations()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("calibr_app_unit05b_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;

    let mut state = StudioState::default();
    state.history.file_path = Some(dir.join("seed.calibr"));
    let cst = "calibr 1\nunits mm\nlifecycle in_work\nbody 1 \"Block\"\nfeature 1 box \"BlockBox\" body=1 {\n    width = 50 mm\n    depth = 30 mm\n    height = 12 mm\n}\n";
    let _ = state.dispatch_action(&StudioAction::DocApplyCst {
        cst_source: cst.to_owned(),
    })?;

    let draw_res = state.dispatch_action(&StudioAction::DrawingGenerate {
        include_section: false,
        include_dims: Some(true),
        show_title_block: Some(true),
        export_format: Some("svg".to_owned()),
        export_path: Some("out/block.svg".to_owned()),
    })?;
    assert!(draw_res.ok);
    assert!(draw_res.data["view_count"].as_u64().unwrap_or(0) >= 4);
    assert!(draw_res.data["byte_len"].as_u64().unwrap_or(0) > 0);
    assert!(dir.join("out/block.svg").is_file());

    let cam_res = state.dispatch_action(&StudioAction::CamGenerate {
        tool_diameter_mm: Some(6.0),
        stepdown_mm: Some(3.0),
        feed_mm_min: Some(800.0),
        output_path: Some("out/block.nc".to_owned()),
    })?;
    assert!(cam_res.ok);
    assert!(cam_res.data["operation_count"].as_u64().unwrap_or(0) >= 2);
    assert!(cam_res.data["move_count"].as_u64().unwrap_or(0) > 0);
    assert!(cam_res.data["gcode_line_count"].as_u64().unwrap_or(0) > 0);
    assert!(dir.join("out/block.nc").is_file());

    let cfd_res = state.dispatch_action(&StudioAction::SimRunCfd {
        mode: Some("pipe".to_owned()),
        inlet_velocity_m_s: Some(2.5),
        fluid: Some("water".to_owned()),
    })?;
    assert!(cfd_res.ok);
    assert_eq!(cfd_res.data["mode"], json!("pipe"));
    assert!(cfd_res.data["reynolds_number"].as_f64().unwrap_or(0.0) > 0.0);

    let mbd_res = state.dispatch_action(&StudioAction::SimRunMbd {
        duration_s: Some(0.2),
        gravity_m_s2: Some(9.806_65),
    })?;
    assert!(mbd_res.ok);
    assert_eq!(mbd_res.data["steps"], json!(50));
    assert_eq!(mbd_res.data["body_count"], json!(1));
    assert!(
        !mbd_res.data["final_poses"]
            .as_array()
            .ok_or("missing final_poses")?
            .is_empty()
    );

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn ensure_axp_host_wires_live_viewport_host_for_viewport_and_studio_screenshots()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("calibr_live_vp_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;

    let mut state = StudioState::blank();
    let host = state.ensure_axp_host()?;
    state.open_sample("mounting-bracket")?;

    let (sid, _token) = host
        .open_ai_session(&dir, EnforcementTier::DevNone, None)
        .await?;

    let vp_resp = host
        .run_tool(
            &sid,
            "calibr.view.screenshot",
            json!({ "width": 320, "height": 240 }),
            false,
            None,
            Some(10_000),
        )
        .await?;
    assert_eq!(vp_resp.status, Some(JobStatusProto::Exited { code: 0 }));
    assert_eq!(
        vp_resp.result.as_ref().and_then(|v| v.get("mode")),
        Some(&json!("viewport"))
    );
    let vp_bytes = host.read_artifact(&vp_resp.artifacts[0].artifact_id, None, None)?;
    assert!(vp_bytes.bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    let st_resp = host
        .run_tool(
            &sid,
            "calibr.view.screenshot",
            json!({ "width": 640, "height": 400, "mode": "studio" }),
            false,
            None,
            Some(10_000),
        )
        .await?;
    assert_eq!(st_resp.status, Some(JobStatusProto::Exited { code: 0 }));
    assert_eq!(
        st_resp.result.as_ref().and_then(|v| v.get("mode")),
        Some(&json!("studio"))
    );
    let st_bytes = host.read_artifact(&st_resp.artifacts[0].artifact_id, None, None)?;
    assert!(st_bytes.bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert_ne!(vp_bytes.bytes, st_bytes.bytes);

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn sim_toolbar_buttons_open_setup_without_auto_executing_solver_or_mesher() -> Result<(), AppError>
{
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    state.dispatch_action(&StudioAction::WorkspaceSet {
        workspace: "sim".to_owned(),
    })?;

    for tool_label in ["FEA", "Mesh", "Fixture", "Load", "Von Mises"] {
        state.inspector = InspectorPanel::Hidden;
        let _ = state.dispatch_action(&StudioAction::ToolInvoke {
            label: tool_label.to_owned(),
        })?;
        assert_eq!(
            state.inspector,
            InspectorPanel::SimSetup,
            "toolbar '{tool_label}' must open SimSetup"
        );
        assert!(
            state.sim_setup.last_fea_result.is_none(),
            "toolbar '{tool_label}' must not run FEA solver"
        );
        assert!(
            state.sim_mesh_wireframe_lines.is_empty(),
            "toolbar '{tool_label}' must not auto-generate mesh"
        );
        assert!(state.scene.scalar_legend.is_none());
        assert!(state.sim_setup.fixed_set.is_empty());
        assert!(state.sim_setup.load_set.is_empty());
        match tool_label {
            "Fixture" => assert_eq!(
                state.active_sim_collector,
                Some(crate::state::SimCollectorTarget::Fixed)
            ),
            "Load" => assert_eq!(
                state.active_sim_collector,
                Some(crate::state::SimCollectorTarget::Load)
            ),
            _ => {}
        }
    }

    let _ = state.dispatch_action(&StudioAction::ToolInvoke {
        label: "Probe".to_owned(),
    })?;
    assert!(state.sim_setup.probe_mode);
    assert!(state.active_measures.is_empty());
    Ok(())
}

#[test]
fn ui_sketch_extrude_merge_and_xz_cut_build_watertight_l_bracket_without_doc_apply_cst()
-> Result<(), AppError> {
    let mut state = StudioState::blank();

    // 1. Base flange: XY [0,0]..[80,40], Extrude 10 mm -> 32,000 mm³.
    let _ = state.dispatch_action(&StudioAction::SketchStart {
        plane: Some("xy".to_owned()),
        offset_mm: None,
        body_id: None,
        face_index: None,
    })?;
    assert_eq!(state.scene.camera.projection, ProjectionMode::Orthographic);
    let _ = state.dispatch_action(&StudioAction::SketchDrawRect {
        min: [0.0, 0.0],
        max: [80.0, 40.0],
    })?;
    let _ = state.dispatch_action(&StudioAction::SketchFinish { discard: false })?;
    let _ = state.dispatch_action(&StudioAction::FeatureBuilderOpen {
        kind: "extrude".to_owned(),
    })?;
    let _ = state.dispatch_action(&StudioAction::FeatureBuilderSetParam {
        key: "primary".to_owned(),
        value: "10 mm".to_owned(),
    })?;
    let _ = state.dispatch_action(&StudioAction::FeatureBuilderApply)?;
    assert_eq!(state.bodies.len(), 1);

    // 2. Vertical leg: XY @ +10 mm [0,0]..[12,40], Extrude 50 mm with merge=true -> 56,000 mm³.
    let _ = state.dispatch_action(&StudioAction::SketchStart {
        plane: Some("xy".to_owned()),
        offset_mm: Some(10.0),
        body_id: None,
        face_index: None,
    })?;
    let _ = state.dispatch_action(&StudioAction::SketchDrawRect {
        min: [0.0, 0.0],
        max: [12.0, 40.0],
    })?;
    let _ = state.dispatch_action(&StudioAction::SketchFinish { discard: false })?;
    let _ = state.dispatch_action(&StudioAction::FeatureBuilderOpen {
        kind: "extrude".to_owned(),
    })?;
    assert!(
        matches!(&state.inspector, InspectorPanel::FeatureBuilder(fb) if fb.merge),
        "expected Extrude FeatureBuilder to default merge=true when body exists"
    );
    let _ = state.dispatch_action(&StudioAction::FeatureBuilderSetParam {
        key: "merge".to_owned(),
        value: "true".to_owned(),
    })?;
    let _ = state.dispatch_action(&StudioAction::FeatureBuilderSetParam {
        key: "primary".to_owned(),
        value: "50 mm".to_owned(),
    })?;
    let _ = state.dispatch_action(&StudioAction::FeatureBuilderApply)?;
    assert_eq!(state.bodies.len(), 1, "merged L-bracket must remain 1 body");

    // 3. Front slot: XZ [30,2]..[50,8], Cut 15 mm -> 54,200 mm³.
    let _ = state.dispatch_action(&StudioAction::SketchStart {
        plane: Some("xz".to_owned()),
        offset_mm: None,
        body_id: None,
        face_index: None,
    })?;
    let _ = state.dispatch_action(&StudioAction::SketchDrawRect {
        min: [30.0, 2.0],
        max: [50.0, 8.0],
    })?;
    let _ = state.dispatch_action(&StudioAction::SketchFinish { discard: false })?;
    let _ = state.dispatch_action(&StudioAction::FeatureBuilderOpen {
        kind: "cut".to_owned(),
    })?;
    let _ = state.dispatch_action(&StudioAction::FeatureBuilderSetParam {
        key: "primary".to_owned(),
        value: "15 mm".to_owned(),
    })?;
    let _ = state.dispatch_action(&StudioAction::FeatureBuilderApply)?;

    assert_eq!(state.bodies.len(), 1);
    assert_eq!(state.scene.bodies.len(), 1);
    let (vol_cm3, _, _) = compute_scene_mass_props(&state.scene);
    let vol_mm3 = vol_cm3 * 1000.0;
    assert!(
        (53_800.0..=54_600.0).contains(&vol_mm3),
        "expected L-bracket volume ~54,200 mm³, got {vol_mm3:.1} mm³"
    );
    Ok(())
}

#[test]
fn sim_add_support_add_load_axp_dispatch_and_state_uri_sim_study()
-> Result<(), Box<dyn std::error::Error>> {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene()?;
    let host = state.ensure_axp_host()?;
    let dir = TempDirGuard(
        std::env::temp_dir().join(format!("calibr_sim_study_test_{}", std::process::id())),
    );
    let _ = std::fs::remove_dir_all(&dir.0);
    std::fs::create_dir_all(&dir.0)?;
    let rt = tokio::runtime::Runtime::new()?;
    let (sid, _token) =
        rt.block_on(host.open_ai_session(&dir.0, EnforcementTier::DevNone, None))?;

    let add_sup1 = state.dispatch_action(&StudioAction::SimAddSupport {
        kind: Some("fixed".to_owned()),
        face_set: Some("X-min".to_owned()),
        body_id: None,
        face_index: None,
        name: Some("Clamp End".to_owned()),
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
    })?;
    assert!(add_sup1.ok);
    assert_eq!(add_sup1.data["count"], json!(1));

    let add_sup2 = state.dispatch_action(&StudioAction::SimAddSupport {
        kind: Some("roller".to_owned()),
        face_set: Some("Y-min".to_owned()),
        body_id: None,
        face_index: None,
        name: Some("Side Roller".to_owned()),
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
    })?;
    assert!(add_sup2.ok);
    assert_eq!(add_sup2.data["count"], json!(2));

    let sel_sup = state.dispatch_action(&StudioAction::SimSelectSupport { index: 0 })?;
    assert!(sel_sup.ok);
    assert_eq!(state.sim_setup.active_support_idx, 0);

    let add_load1 = state.dispatch_action(&StudioAction::SimAddLoad {
        kind: Some("distributed_force".to_owned()),
        face_set: Some("X-max".to_owned()),
        body_id: None,
        face_index: None,
        name: Some("Tip Shear".to_owned()),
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
    })?;
    assert!(add_load1.ok);
    assert_eq!(add_load1.data["count"], json!(1));

    let add_load2 = state.dispatch_action(&StudioAction::SimAddLoad {
        kind: Some("torque".to_owned()),
        face_set: Some("X-max".to_owned()),
        body_id: None,
        face_index: None,
        name: Some("Tip Torque".to_owned()),
        patch_kind: None,
        center_mm: None,
        diameter_mm: None,
        width_mm: None,
        height_mm: None,
        tangent_u: None,
        point_mm: None,
        force_n: None,
        pressure_mpa: None,
        torque_nm: Some(12.0),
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
    })?;
    assert!(add_load2.ok);
    assert_eq!(add_load2.data["count"], json!(2));

    let sel_load = state.dispatch_action(&StudioAction::SimSelectLoad { index: 1 })?;
    assert!(sel_load.ok);
    assert_eq!(state.sim_setup.active_load_idx, 1);

    let mesh_ctrl = state.dispatch_action(&StudioAction::SimSetMeshControl {
        face_set: Some("X-max".to_owned()),
        body_id: None,
        face_index: None,
        patch_kind: None,
        center_mm: None,
        diameter_mm: None,
        width_mm: None,
        height_mm: None,
        tangent_u: None,
        point_mm: None,
        target_edge_mm: 4.0,
        growth_rate: Some(1.35),
        radius_mm: Some(12.0),
        name: Some("Tip Refine".to_owned()),
        clear: Some(true),
    })?;
    assert!(mesh_ctrl.ok);
    assert_eq!(mesh_ctrl.data["count"], json!(1));

    let fea_res = state.dispatch_action(&StudioAction::SimRunFea)?;
    assert!(fea_res.ok);

    let study_batch = host.read_state(&sid, &[calibr_axp::STATE_URI_SIM_STUDY.to_owned()])?;
    let study_val = &study_batch
        .entries
        .get(calibr_axp::STATE_URI_SIM_STUDY)
        .ok_or("missing state://studio/sim_study")?
        .value;
    assert_eq!(
        study_val["supports"].as_array().map(Vec::len),
        Some(2),
        "expected 2 supports in state://studio/sim_study"
    );
    assert_eq!(
        study_val["loads"].as_array().map(Vec::len),
        Some(2),
        "expected 2 loads in state://studio/sim_study"
    );
    assert_eq!(study_val["mesh_controls"].as_array().map(Vec::len), Some(1));
    assert!(study_val["max_von_mises_mpa"].as_f64().unwrap_or(0.0) > 0.0);
    assert!(study_val["net_applied_moment_nm"].is_array());
    assert!(study_val["moment_balance_residual_n_m"].is_number());

    let rem_sup = state.dispatch_action(&StudioAction::SimRemoveSupport {
        index: Some(1),
        id: None,
    })?;
    assert!(rem_sup.ok);
    assert_eq!(rem_sup.data["count"], json!(1));

    let rem_load = state.dispatch_action(&StudioAction::SimRemoveLoad {
        index: Some(1),
        id: None,
    })?;
    assert!(rem_load.ok);
    assert_eq!(rem_load.data["count"], json!(1));

    let updated_batch = host.read_state(&sid, &[calibr_axp::STATE_URI_SIM_STUDY.to_owned()])?;
    let updated_val = &updated_batch
        .entries
        .get(calibr_axp::STATE_URI_SIM_STUDY)
        .ok_or("missing updated state://studio/sim_study")?
        .value;
    assert_eq!(updated_val["supports"].as_array().map(Vec::len), Some(1));
    assert_eq!(updated_val["loads"].as_array().map(Vec::len), Some(1));
    Ok(())
}

#[test]
fn sketch_shapes_and_modify_tools_dispatch_via_tool_invoke_and_enter_tool() -> Result<(), AppError>
{
    let mut state = StudioState::blank();
    state.dispatch_action(&StudioAction::WorkspaceSet {
        workspace: "sketch".to_owned(),
    })?;
    state.sketch_start_with_offset(Some("xy"), Some(0.0), None)?;

    for (label, expected_icon) in [
        ("Slot", crate::components::icons::CadIcon::Slot),
        ("Polygon", crate::components::icons::CadIcon::Polygon),
        ("Ellipse", crate::components::icons::CadIcon::Ellipse),
    ] {
        let res = state.dispatch_action(&StudioAction::ToolInvoke {
            label: label.to_owned(),
        })?;
        assert!(res.ok, "ToolInvoke '{label}' failed: {}", res.summary);
        assert_eq!(
            state.active_tool,
            Some(expected_icon),
            "ToolInvoke '{label}' did not activate {expected_icon:?}"
        );
    }

    for (label, expected_kind) in [
        ("Trim", crate::state::ToolSetupKind::SketchTrim),
        ("Extend", crate::state::ToolSetupKind::SketchExtend),
        ("Offset", crate::state::ToolSetupKind::SketchOffset),
        ("Fillet", crate::state::ToolSetupKind::SketchFillet),
    ] {
        let res = state.dispatch_action(&StudioAction::ToolInvoke {
            label: label.to_owned(),
        })?;
        assert!(res.ok, "ToolInvoke '{label}' failed: {}", res.summary);
        assert!(
            matches!(
                &state.inspector,
                crate::state::InspectorPanel::ToolSetup(setup) if setup.kind == expected_kind
            ),
            "ToolInvoke '{label}' did not open {expected_kind:?}"
        );
    }

    for (raw, expected_icon) in [
        ("slot", crate::components::icons::CadIcon::Slot),
        ("polygon", crate::components::icons::CadIcon::Polygon),
        ("ellipse", crate::components::icons::CadIcon::Ellipse),
    ] {
        let res = state.dispatch_action(&StudioAction::SketchEnterTool {
            tool: raw.to_owned(),
        })?;
        assert!(res.ok, "SketchEnterTool '{raw}' failed: {}", res.summary);
        assert_eq!(state.active_tool, Some(expected_icon));
    }
    Ok(())
}
