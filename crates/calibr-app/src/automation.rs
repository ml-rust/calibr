//! Opt-in loopback AXP automation server, local endpoint manifest lifecycle, and live
//! semantic UI tree computation for Calibr Studio.

use std::path::Path;
use std::sync::Arc;

use axp_core::CapToken;
pub use axp_proto::LocalEndpointManifest;
use axp_transport::{AppState, BasePath, LocalEndpointGuard, serve_with_shutdown};
pub use axp_transport::{default_local_run_dir, prune_stale_manifests};
use calibr_axp::{
    CalibrAxpHost, StudioAutomationState, UiElementRect, UiTreeSnapshot, WindowGeometry,
    build_loopback_policy,
};

use crate::components::tool_strip::{active_tool_groups, is_sketch_ribbon_gated};
use crate::error::AppError;
use crate::state::{
    CopilotTab, InspectorPanel, RIGHT_INSPECTOR_WIDTH_PX, STATUS_BAR_HEIGHT_PX, SimSetupState,
    StudioState, TOOL_STRIP_ROW2_PX, TOP_BAR_ROW1_PX, WORKSPACE_RAIL_WIDTH_PX, WorkspaceMode,
    WorkspaceProfile, compute_layout, scale_chrome_px, shared_axp_tokio_rt,
};

/// Local AXP run-directory application slug used for manifest publication and discovery.
pub const CALIBR_LOCAL_APP_NAME: &str = "calibr";

/// RAII guard for the opt-in loopback AXP HTTP/SSE server and its local discovery manifest.
///
/// Dropping this guard signals graceful shutdown to the background server task and automatically
/// removes `<pid>.json` (and `latest.json` if it still points to this PID) via
/// [`LocalEndpointGuard`].
#[derive(Debug)]
pub struct AutomationServerGuard {
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
    server_task: tokio::task::JoinHandle<()>,
    endpoint_guard: LocalEndpointGuard,
}

impl AutomationServerGuard {
    /// Returns the published [`LocalEndpointManifest`] for this server instance.
    #[must_use]
    pub fn manifest(&self) -> &LocalEndpointManifest {
        self.endpoint_guard.manifest()
    }

    /// Returns the filesystem path of this process's `<pid>.json` manifest file.
    #[must_use]
    pub fn pid_manifest_path(&self) -> &Path {
        self.endpoint_guard.pid_path()
    }

    /// Returns the filesystem path of `<app>/latest.json`.
    #[must_use]
    pub fn latest_manifest_path(&self) -> &Path {
        self.endpoint_guard.latest_path()
    }
}

impl Drop for AutomationServerGuard {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        } else {
            self.server_task.abort();
        }
    }
}

/// Returns `true` when automation mode was explicitly opted in via `CALIBR_AUTOMATION=1`
/// or `--automation` CLI flag.
#[must_use]
pub fn is_automation_enabled(cli_flag: bool) -> bool {
    if cli_flag {
        return true;
    }
    std::env::var("CALIBR_AUTOMATION")
        .ok()
        .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
}

/// Converts a human-readable UI label into a deterministic lowercase ASCII slug with
/// `-` separators, collapsing consecutive non-alphanumeric runs.
#[must_use]
pub fn ui_semantic_slug(label: &str) -> String {
    let mut out = String::with_capacity(label.len());
    let mut prev_dash = false;
    for ch in label.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !out.is_empty() && !prev_dash {
            out.push('-');
            prev_dash = true;
        }
    }
    if out.ends_with('-') {
        out.pop();
    }
    out
}

fn start_live_automation_server_inner(
    host: Arc<CalibrAxpHost>,
    run_dir: Option<&Path>,
) -> Result<AutomationServerGuard, AppError> {
    let token = CapToken::generate()
        .map_err(|err| AppError::Render(format!("automation token generation failed: {err}")))?
        .expose()
        .to_owned();
    let workspace_root = std::env::current_dir()
        .ok()
        .filter(|p| p.is_dir())
        .unwrap_or_else(std::env::temp_dir);
    let policy = build_loopback_policy(&token, &workspace_root)
        .map_err(|err| AppError::Render(format!("automation policy init failed: {err}")))?;
    let app_state = AppState::with_runtime(host.runtime().clone())
        .try_with_policy(policy)
        .map_err(|err| AppError::Render(format!("automation policy validation failed: {err}")))?;

    let std_listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    std_listener.set_nonblocking(true)?;
    let addr = std_listener.local_addr()?;

    let rt = shared_axp_tokio_rt()?;
    let listener = {
        let _guard = rt.enter();
        tokio::net::TcpListener::from_std(std_listener)?
    };
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
    let server_task = rt.spawn(async move {
        let _ = serve_with_shutdown(listener, app_state, async move {
            let _ = shutdown_rx.await;
        })
        .await;
    });

    let title = Some("Calibr Studio".to_owned());
    let publish_res = match run_dir {
        Some(dir) => LocalEndpointGuard::publish_in(
            dir,
            CALIBR_LOCAL_APP_NAME,
            format!("http://{addr}"),
            Some(token),
            title,
            axp_proto::PROTOCOL_VERSION,
        ),
        None => LocalEndpointGuard::publish(
            CALIBR_LOCAL_APP_NAME,
            addr,
            &BasePath::default(),
            Some(token),
            title,
            axp_proto::PROTOCOL_VERSION,
        ),
    };

    let endpoint_guard = match publish_res {
        Ok(guard) => guard,
        Err(err) => {
            let _ = shutdown_tx.send(());
            server_task.abort();
            return Err(AppError::StdIo(err));
        }
    };

    Ok(AutomationServerGuard {
        shutdown_tx: Some(shutdown_tx),
        server_task,
        endpoint_guard,
    })
}

/// Starts the opt-in loopback AXP HTTP/SSE server with a live [`calibr_axp::LiveStudioController`]
/// bound to `127.0.0.1:0` on `shared_axp_tokio_rt()`, publishes private `0600` local
/// discovery manifests inside `run_dir`, and returns an RAII [`AutomationServerGuard`].
///
/// # Errors
///
/// Returns [`AppError`] if token generation, AXP host or router initialization, binding
/// loopback, spawning on Tokio, or publishing the local manifest fails.
pub fn start_live_automation_server_in(
    host: Arc<CalibrAxpHost>,
    run_dir: &Path,
) -> Result<AutomationServerGuard, AppError> {
    start_live_automation_server_inner(host, Some(run_dir))
}

/// Starts the opt-in loopback AXP HTTP/SSE server using the shared [`CalibrAxpHost`]
/// publishing manifests under [`default_local_run_dir`].
///
/// # Errors
///
/// Returns [`AppError`] if startup or local endpoint manifest publication fails.
pub fn start_live_automation_server(
    host: Arc<CalibrAxpHost>,
) -> Result<AutomationServerGuard, AppError> {
    start_live_automation_server_inner(host, None)
}

/// Builds a [`StudioAutomationState`] snapshot from the current [`StudioState`].
#[must_use]
pub fn build_studio_automation_state(state: &StudioState) -> StudioAutomationState {
    let last_assistant_reply = state
        .copilot
        .messages
        .iter()
        .rev()
        .find(|m| !m.is_user)
        .map(|m| m.text.clone());
    StudioAutomationState {
        doc_title: state.doc_title.clone(),
        revision: state.scene_revision,
        body_count: state.bodies.len().max(state.scene.bodies.len()),
        active_view: state.build_axp_active_view_snapshot(),
        nav_preset: format!("{:?}", state.nav_preset),
        assistant_open: state.copilot.open,
        last_assistant_reply,
        toast: state.toast.as_ref().map(|(_, msg)| msg.clone()),
    }
}

/// Computes accurate physical screen coordinates for Calibr's semantic UI tree and
/// unobstructed 3D viewport center.
#[must_use]
pub fn compute_ui_tree(
    state: &StudioState,
    window_origin: (i32, i32),
    window_size: (u32, u32),
    scale: f32,
) -> UiTreeSnapshot {
    let safe_scale = if scale.is_finite() && scale > 0.1 {
        scale
    } else {
        1.0
    };
    let (ox, oy) = window_origin;
    let (phys_w, phys_h) = (window_size.0.max(1), window_size.1.max(1));
    let win_w = (phys_w as f32 / safe_scale).max(1.0);
    let win_h = (phys_h as f32 / safe_scale).max(1.0);

    let to_phys_rect = |lx: f32, ly: f32, lw: f32, lh: f32| -> [i32; 4] {
        [
            ox.saturating_add((lx * safe_scale).round() as i32),
            oy.saturating_add((ly * safe_scale).round() as i32),
            (lw * safe_scale).round().max(1.0) as i32,
            (lh * safe_scale).round().max(1.0) as i32,
        ]
    };
    let live_rects: std::collections::BTreeMap<String, [f32; 4]> = state
        .live_dom_rects
        .lock()
        .map(|guard| guard.clone())
        .unwrap_or_default();
    let resolve_rect = |id: &str,
                        fallback_lx: f32,
                        fallback_ly: f32,
                        fallback_lw: f32,
                        fallback_lh: f32|
     -> [i32; 4] {
        if let Some(&[mx, my, mw, mh]) = live_rects.get(id)
            && mx.is_finite()
            && my.is_finite()
            && mw.is_finite()
            && mh.is_finite()
            && mw > 0.5
            && mh > 0.5
        {
            to_phys_rect(mx, my, mw, mh)
        } else {
            to_phys_rect(fallback_lx, fallback_ly, fallback_lw, fallback_lh)
        }
    };

    let layout = compute_layout(state, win_w.round() as u32, win_h.round() as u32);
    let vp_x = layout.viewport_rect[0] as f32;
    let vp_y = layout.viewport_rect[1] as f32;
    let vp_w = layout.viewport_rect[2] as f32;
    let vp_h = layout.viewport_rect[3] as f32;
    let row1_h = scale_chrome_px(TOP_BAR_ROW1_PX, state.ui_zoom_percent) as f32;
    let row2_h = if state.zen_mode || state.workspace == WorkspaceMode::Sim {
        0.0
    } else {
        scale_chrome_px(TOOL_STRIP_ROW2_PX, state.ui_zoom_percent) as f32
    };
    let rail_w = if state.zen_mode {
        0.0
    } else {
        scale_chrome_px(WORKSPACE_RAIL_WIDTH_PX, state.ui_zoom_percent) as f32
    };
    let status_h = scale_chrome_px(STATUS_BAR_HEIGHT_PX, state.ui_zoom_percent) as f32;
    let right_w = scale_chrome_px(RIGHT_INSPECTOR_WIDTH_PX, state.ui_zoom_percent) as f32;

    let mut elements = Vec::with_capacity(24);
    let in_workspace = !state.show_start_hub;

    // 1. Start Hub new-document template cards
    {
        let shell_w = (win_w - 40.0).clamp(320.0, 1120.0);
        let shell_h = (win_h - 40.0).clamp(240.0, 780.0);
        let shell_x = (win_w - shell_w) * 0.5;
        let shell_y = (win_h - shell_h) * 0.5;
        let has_wal =
            state.wal_recovery_available || !state.history.wal_recovery_patches.is_empty();
        let wal_h = if has_wal { 42.0 } else { 0.0 };
        let cards_y = shell_y + 64.0 + wal_h + 18.0 + 34.0;
        let inner_w = (shell_w - 36.0).max(120.0);
        let gap = 10.0;
        let card_w = ((inner_w - gap * 5.0) / 6.0).max(40.0);
        let card_h = 84.0;
        let hub_ids = [
            "hub.new.part",
            "hub.new.assembly",
            "hub.new.drawing",
            "hub.new.sheetmetal",
            "hub.new.surface",
            "hub.new.mesh",
        ];
        for (idx, id) in hub_ids.iter().enumerate() {
            let cx = shell_x + 18.0 + (idx as f32) * (card_w + gap);
            elements.push(UiElementRect {
                id: (*id).to_owned(),
                role: "button".to_owned(),
                enabled: state.show_start_hub,
                visible: state.show_start_hub,
                rect_physical: resolve_rect(id, cx, cards_y, card_w, card_h),
            });
        }
    }

    // 2. Top-bar File Menu, Multi-Document Tab Strip, and Left Workspace Rail
    {
        let item_h = 32.0;
        let item_y = (row1_h - item_h) * 0.5;
        let file_menu_x = 12.0;
        let file_menu_w = 92.0;
        elements.push(UiElementRect {
            id: "topbar.file-menu".to_owned(),
            role: "button".to_owned(),
            enabled: in_workspace,
            visible: in_workspace,
            rect_physical: resolve_rect(
                "topbar.file-menu",
                file_menu_x,
                item_y,
                file_menu_w,
                item_h,
            ),
        });
        elements.push(UiElementRect {
            id: "topbar.home".to_owned(),
            role: "button".to_owned(),
            enabled: in_workspace,
            visible: in_workspace,
            rect_physical: resolve_rect("topbar.home", file_menu_x, item_y, file_menu_w, item_h),
        });

        let tabs = state.doc_tab_summaries();
        let tabs_x = 120.0;
        let tabs_w = (win_w - tabs_x - 420.0).max(120.0);
        elements.push(UiElementRect {
            id: "topbar.doc-tabs".to_owned(),
            role: "tablist".to_owned(),
            enabled: in_workspace,
            visible: in_workspace,
            rect_physical: resolve_rect("topbar.doc-tabs", tabs_x, item_y, tabs_w, item_h),
        });
        let mut cursor_x = tabs_x + 2.0;
        for (idx, tab) in tabs.iter().enumerate() {
            let tab_w = (24.0 + (tab.title.len() as f32) * 6.5).clamp(72.0, 180.0);
            let tab_id = format!("topbar.doc-tab.{idx}");
            elements.push(UiElementRect {
                id: tab_id.clone(),
                role: "tab".to_owned(),
                enabled: in_workspace,
                visible: in_workspace,
                rect_physical: resolve_rect(&tab_id, cursor_x, item_y, tab_w, item_h),
            });
            cursor_x += tab_w + 3.0;
        }
        elements.push(UiElementRect {
            id: "topbar.doc-new".to_owned(),
            role: "button".to_owned(),
            enabled: in_workspace,
            visible: in_workspace,
            rect_physical: resolve_rect("topbar.doc-new", cursor_x, item_y, 32.0, item_h),
        });

        let rail_visible = in_workspace && !state.zen_mode;
        elements.push(UiElementRect {
            id: "rail.workspaces".to_owned(),
            role: "navigation".to_owned(),
            enabled: rail_visible,
            visible: rail_visible,
            rect_physical: resolve_rect(
                "rail.workspaces",
                0.0,
                row1_h,
                rail_w.max(1.0),
                (win_h - row1_h - status_h).max(1.0),
            ),
        });
        let rail_item_w = (rail_w - 8.0).max(36.0);
        let rail_item_h = 52.0_f32;
        let mut rail_y = row1_h + 8.0;
        for (g_idx, group) in WorkspaceMode::RAIL_GROUPS.iter().enumerate() {
            if g_idx > 0 {
                rail_y += 9.0;
            }
            for &mode in *group {
                let rail_id = format!("rail.{}", mode.switcher_slug());
                let ws_id = format!("workspace.{}", ui_semantic_slug(mode.label()));
                elements.push(UiElementRect {
                    id: rail_id.clone(),
                    role: "button".to_owned(),
                    enabled: rail_visible,
                    visible: rail_visible,
                    rect_physical: resolve_rect(&rail_id, 4.0, rail_y, rail_item_w, rail_item_h),
                });
                elements.push(UiElementRect {
                    id: ws_id.clone(),
                    role: "button".to_owned(),
                    enabled: rail_visible,
                    visible: rail_visible,
                    rect_physical: resolve_rect(&ws_id, 4.0, rail_y, rail_item_w, rail_item_h),
                });
                rail_y += rail_item_h + 2.0;
            }
        }
    }

    // 3. Top-bar right action controls (Undo, Redo, Search, Assistant, Zen)
    {
        let btn_h = 30.0;
        let btn_y = (row1_h - btn_h) * 0.5;
        let zen_x = (win_w - 76.0).max(0.0);
        let assistant_w = 94.0;
        let assistant_x = (zen_x - 4.0 - assistant_w).max(0.0);
        let search_w = 168.0;
        let search_x = (assistant_x - 4.0 - search_w).max(0.0);
        let redo_x = (search_x - 34.0).max(0.0);
        let undo_x = (redo_x - 34.0).max(0.0);

        elements.push(UiElementRect {
            id: "topbar.undo".to_owned(),
            role: "button".to_owned(),
            enabled: in_workspace,
            visible: in_workspace,
            rect_physical: resolve_rect("topbar.undo", undo_x, btn_y, 30.0, btn_h),
        });
        elements.push(UiElementRect {
            id: "topbar.redo".to_owned(),
            role: "button".to_owned(),
            enabled: in_workspace,
            visible: in_workspace,
            rect_physical: resolve_rect("topbar.redo", redo_x, btn_y, 30.0, btn_h),
        });
        elements.push(UiElementRect {
            id: "topbar.search".to_owned(),
            role: "button".to_owned(),
            enabled: in_workspace,
            visible: in_workspace,
            rect_physical: resolve_rect("topbar.search", search_x, btn_y, search_w, btn_h),
        });
        elements.push(UiElementRect {
            id: "topbar.assistant".to_owned(),
            role: "button".to_owned(),
            enabled: in_workspace,
            visible: in_workspace,
            rect_physical: resolve_rect("topbar.assistant", assistant_x, btn_y, assistant_w, btn_h),
        });
        elements.push(UiElementRect {
            id: "assistant.toggle".to_owned(),
            role: "button".to_owned(),
            enabled: in_workspace,
            visible: in_workspace,
            rect_physical: resolve_rect("assistant.toggle", assistant_x, btn_y, assistant_w, btn_h),
        });
        elements.push(UiElementRect {
            id: "topbar.zen".to_owned(),
            role: "button".to_owned(),
            enabled: in_workspace,
            visible: in_workspace,
            rect_physical: resolve_rect("topbar.zen", zen_x, btn_y, 30.0, btn_h),
        });
    }

    // 3b. Context-sensitive toolbar buttons inside `.central-region` (`tool.<slug>`)
    if in_workspace && !state.zen_mode && state.workspace != WorkspaceMode::Sim {
        let in_sketch = state.in_sketch_session();
        let row2_y = row1_h + 8.0;
        let btn_h = (row2_h - 16.0).max(16.0);
        if is_sketch_ribbon_gated(
            in_sketch,
            state.pending_sketch_plane_pick,
            state.active_sketch.is_some(),
        ) {
            let prompt_w = 290.0_f32;
            let cancel_w = 72.0_f32;
            elements.push(UiElementRect {
                id: "tool.sketch-pick-prompt".to_owned(),
                role: "text".to_owned(),
                enabled: true,
                visible: true,
                rect_physical: resolve_rect(
                    "tool.sketch-pick-prompt",
                    vp_x + 12.0,
                    row2_y,
                    prompt_w,
                    btn_h,
                ),
            });
            elements.push(UiElementRect {
                id: "tool.cancel-sketch".to_owned(),
                role: "button".to_owned(),
                enabled: true,
                visible: true,
                rect_physical: resolve_rect(
                    "tool.cancel-sketch",
                    vp_x + 12.0 + prompt_w + 8.0,
                    row2_y,
                    cancel_w,
                    btn_h,
                ),
            });
        } else {
            let groups = active_tool_groups(
                state.active_profile,
                state.workspace,
                !state.mesh_bodies.is_empty(),
            );
            let mut cursor_x = vp_x + 12.0_f32;
            for (g_idx, group) in groups.iter().enumerate() {
                if g_idx > 0 {
                    cursor_x += 12.0;
                }
                for tool in *group {
                    let btn_w = (34.0
                        + (tool.label.len() as f32) * 6.8
                        + if tool.flyout { 12.0 } else { 0.0 })
                    .max(48.0);
                    let tool_id = if tool.label == "Cancel" && in_sketch {
                        "tool.cancel-sketch".to_owned()
                    } else {
                        format!("tool.{}", ui_semantic_slug(tool.label))
                    };
                    let rect_physical = resolve_rect(&tool_id, cursor_x, row2_y, btn_w, btn_h);
                    elements.push(UiElementRect {
                        id: tool_id,
                        role: "button".to_owned(),
                        enabled: true,
                        visible: true,
                        rect_physical,
                    });
                    cursor_x += btn_w + 4.0;
                }
            }
            if in_sketch {
                let region_w = 68.0_f32;
                elements.push(UiElementRect {
                    id: "tool.region".to_owned(),
                    role: "combobox".to_owned(),
                    enabled: true,
                    visible: true,
                    rect_physical: resolve_rect("tool.region", cursor_x, row2_y, region_w, btn_h),
                });
            }
        }
    }

    // 4. Top-right viewport HUD (Shading, Projection, Fit, Iso)
    {
        let hud_y = vp_y + 10.0;
        let hud_h = 26.0;
        let hud_gap = 6.0;
        let iso_w = 38.0;
        let fit_w = 38.0;
        let proj_w = 54.0;
        let shading_w = 132.0;

        let right_edge = (vp_x + vp_w - 112.0).max(vp_x + 280.0);
        let iso_x = right_edge - iso_w;
        let fit_x = iso_x - hud_gap - fit_w;
        let proj_x = fit_x - hud_gap - proj_w;
        let shading_x = proj_x - hud_gap - shading_w;

        let hud_items = [
            ("hud.shading", shading_x, shading_w),
            ("hud.projection", proj_x, proj_w),
            ("hud.fit", fit_x, fit_w),
            ("hud.iso", iso_x, iso_w),
        ];
        for (id, x, w) in hud_items {
            elements.push(UiElementRect {
                id: id.to_owned(),
                role: "button".to_owned(),
                enabled: in_workspace,
                visible: in_workspace,
                rect_physical: resolve_rect(id, x, hud_y, w, hud_h),
            });
        }
    }

    // 4b. FeatureBuilder right-inspector parameter + Apply / Cancel controls
    if matches!(state.inspector, InspectorPanel::FeatureBuilder(_)) {
        let fb_visible = in_workspace && !state.zen_mode;
        let insp_w = right_w;
        let insp_x = (win_w - insp_w).max(0.0);
        let btn_h = 26.0_f32;
        let btn_y = (vp_y + 240.0).min((vp_y + vp_h - btn_h - 12.0).max(vp_y + 40.0));
        let apply_w = 64.0_f32;
        let cancel_w = 64.0_f32;
        let apply_x = (insp_x + insp_w - 16.0 - apply_w).max(insp_x + 8.0);
        let cancel_x = (apply_x - 6.0 - cancel_w).max(insp_x + 8.0);
        elements.push(UiElementRect {
            id: "feature.primary".to_owned(),
            role: "textbox".to_owned(),
            enabled: fb_visible,
            visible: fb_visible,
            rect_physical: resolve_rect(
                "feature.primary",
                insp_x + 76.0,
                vp_y + 92.0,
                (insp_w - 92.0).max(60.0),
                24.0,
            ),
        });
        elements.push(UiElementRect {
            id: "feature.close".to_owned(),
            role: "button".to_owned(),
            enabled: fb_visible,
            visible: fb_visible,
            rect_physical: resolve_rect("feature.close", cancel_x, btn_y, cancel_w, btn_h),
        });
        elements.push(UiElementRect {
            id: "feature.apply".to_owned(),
            role: "button".to_owned(),
            enabled: fb_visible,
            visible: fb_visible,
            rect_physical: resolve_rect("feature.apply", apply_x, btn_y, apply_w, btn_h),
        });
    }

    // 4c. 3D Datum-Plane Picker Bar controls (`sketch.pick_plane.*`)
    if in_workspace
        && !state.zen_mode
        && state.workspace == WorkspaceMode::Sketch
        && state.pending_sketch_plane_pick
    {
        let bar_w = 430.0_f32.min((vp_w - 24.0).max(200.0));
        let bar_h = 36.0_f32;
        let bar_x = vp_x + (vp_w - bar_w) * 0.5;
        let bar_y = (vp_y + vp_h - 14.0 - bar_h).max(vp_y + 8.0);
        let mut cursor_x = bar_x + 88.0;
        for id in [
            "sketch.pick_plane.xy",
            "sketch.pick_plane.xz",
            "sketch.pick_plane.yz",
        ] {
            elements.push(UiElementRect {
                id: id.to_owned(),
                role: "button".to_owned(),
                enabled: true,
                visible: true,
                rect_physical: resolve_rect(id, cursor_x, bar_y + 5.0, 36.0, 26.0),
            });
            cursor_x += 40.0;
        }
        elements.push(UiElementRect {
            id: "sketch.pick_plane.offset".to_owned(),
            role: "textbox".to_owned(),
            enabled: true,
            visible: true,
            rect_physical: resolve_rect(
                "sketch.pick_plane.offset",
                cursor_x + 4.0,
                bar_y + 5.0,
                110.0,
                26.0,
            ),
        });
        elements.push(UiElementRect {
            id: "sketch.pick_plane.cancel".to_owned(),
            role: "button".to_owned(),
            enabled: true,
            visible: true,
            rect_physical: resolve_rect(
                "sketch.pick_plane.cancel",
                cursor_x + 120.0,
                bar_y + 5.0,
                62.0,
                26.0,
            ),
        });
    }

    // 4d. SimSetup right-inspector controls (`sim.*`)
    if in_workspace && !state.zen_mode && state.inspector == InspectorPanel::SimSetup {
        let insp_w = right_w;
        let insp_x = (win_w - insp_w).max(0.0);
        let ctrl_x = insp_x + 76.0;
        let ctrl_w = (insp_w - 92.0).max(60.0);
        let half_w = ((ctrl_w - 4.0) * 0.5).max(28.0);
        elements.push(UiElementRect {
            id: "sim.material".to_owned(),
            role: "button".to_owned(),
            enabled: true,
            visible: true,
            rect_physical: resolve_rect("sim.material", ctrl_x, vp_y + 84.0, ctrl_w, 24.0),
        });
        elements.push(UiElementRect {
            id: "sim.order.tet4".to_owned(),
            role: "button".to_owned(),
            enabled: true,
            visible: true,
            rect_physical: resolve_rect("sim.order.tet4", ctrl_x, vp_y + 114.0, half_w, 24.0),
        });
        elements.push(UiElementRect {
            id: "sim.order.tet10".to_owned(),
            role: "button".to_owned(),
            enabled: true,
            visible: true,
            rect_physical: resolve_rect(
                "sim.order.tet10",
                ctrl_x + half_w + 4.0,
                vp_y + 114.0,
                half_w,
                24.0,
            ),
        });
        elements.push(UiElementRect {
            id: "sim.fixed_set".to_owned(),
            role: "button".to_owned(),
            enabled: true,
            visible: true,
            rect_physical: resolve_rect(
                "sim.fixed_set",
                insp_x + 12.0,
                vp_y + 240.0,
                (insp_w - 24.0).max(60.0),
                26.0,
            ),
        });
        elements.push(UiElementRect {
            id: "sim.load_set".to_owned(),
            role: "button".to_owned(),
            enabled: true,
            visible: true,
            rect_physical: resolve_rect(
                "sim.load_set",
                insp_x + 12.0,
                vp_y + 340.0,
                (insp_w - 24.0).max(60.0),
                26.0,
            ),
        });
        let action_y = (vp_y + vp_h - 140.0).max(vp_y + 400.0);
        let action_w = ((insp_w - 30.0) * 0.5).max(48.0);
        elements.push(UiElementRect {
            id: "sim.mesh".to_owned(),
            role: "button".to_owned(),
            enabled: !state.sim_setup.is_solving,
            visible: true,
            rect_physical: resolve_rect("sim.mesh", insp_x + 12.0, action_y, action_w, 26.0),
        });
        elements.push(UiElementRect {
            id: "sim.run_study".to_owned(),
            role: "button".to_owned(),
            enabled: !state.sim_setup.is_solving,
            visible: true,
            rect_physical: resolve_rect(
                "sim.run_study",
                insp_x + 18.0 + action_w,
                action_y,
                action_w,
                26.0,
            ),
        });
    }

    // 4d-bis. ExplodedView right-inspector controls (`explode.*`)
    if in_workspace && !state.zen_mode && state.inspector == InspectorPanel::ExplodedView {
        let insp_w = right_w;
        let insp_x = (win_w - insp_w).max(0.0);
        let insp_top = row1_h;
        let half_w = ((insp_w - 29.0) * 0.5).max(48.0);
        let full_w = (insp_w - 24.0).max(60.0);
        elements.push(UiElementRect {
            id: "explode.auto".to_owned(),
            role: "button".to_owned(),
            enabled: !state.scene.bodies.is_empty(),
            visible: true,
            rect_physical: resolve_rect(
                "explode.auto",
                insp_x + 12.0,
                insp_top + 66.0,
                half_w,
                26.0,
            ),
        });
        elements.push(UiElementRect {
            id: "explode.collapse".to_owned(),
            role: "button".to_owned(),
            enabled: true,
            visible: true,
            rect_physical: resolve_rect(
                "explode.collapse",
                insp_x + 17.0 + half_w,
                insp_top + 66.0,
                half_w,
                26.0,
            ),
        });
        elements.push(UiElementRect {
            id: "explode.factor".to_owned(),
            role: "slider".to_owned(),
            enabled: true,
            visible: true,
            rect_physical: resolve_rect(
                "explode.factor",
                insp_x + 12.0,
                insp_top + 98.0,
                full_w,
                42.0,
            ),
        });
    }

    // 4d-ter. MotionSetup right-inspector playback controls (`motion.*`)
    if in_workspace && !state.zen_mode && state.inspector == InspectorPanel::MotionSetup {
        let insp_w = right_w;
        let insp_x = (win_w - insp_w).max(0.0);
        let insp_top = row1_h;
        let full_w = (insp_w - 24.0).max(60.0);
        let has_result = state.motion.result.is_some();
        let has_steps = state
            .motion
            .result
            .as_ref()
            .is_some_and(|r| r.steps.len() > 1);
        let card_y = if state.motion.joints.is_empty() {
            insp_top + 280.0
        } else {
            insp_top + 480.0
        };
        elements.push(UiElementRect {
            id: "motion.timeline".to_owned(),
            role: "slider".to_owned(),
            enabled: has_result && has_steps,
            visible: has_result,
            rect_physical: resolve_rect(
                "motion.timeline",
                insp_x + 12.0,
                card_y + 24.0,
                full_w,
                42.0,
            ),
        });
        elements.push(UiElementRect {
            id: "motion.reset".to_owned(),
            role: "button".to_owned(),
            enabled: has_result,
            visible: has_result,
            rect_physical: resolve_rect(
                "motion.reset",
                insp_x + 12.0 + full_w - 134.0,
                card_y + 72.0,
                64.0,
                26.0,
            ),
        });
        elements.push(UiElementRect {
            id: "motion.play".to_owned(),
            role: "button".to_owned(),
            enabled: has_result,
            visible: has_result,
            rect_physical: resolve_rect(
                "motion.play",
                insp_x + 12.0 + full_w - 64.0,
                card_y + 72.0,
                64.0,
                26.0,
            ),
        });
    }

    // 4e. Centered 2-Pane Material Library Modal (`sim.material.*`, `sim.mat.*`)
    if in_workspace && state.material_library_modal.open {
        let modal_w = 680.0_f32.min((win_w * 0.92).max(320.0));
        let modal_h = 460.0_f32.min((win_h * 0.88).max(240.0));
        let modal_x = (win_w - modal_w) * 0.5;
        let modal_y = (win_h - modal_h) * 0.5;
        elements.push(UiElementRect {
            id: "sim.material.search".to_owned(),
            role: "textbox".to_owned(),
            enabled: true,
            visible: true,
            rect_physical: resolve_rect(
                "sim.material.search",
                modal_x + modal_w - 296.0,
                modal_y + 10.0,
                240.0,
                26.0,
            ),
        });
        let cat_y = modal_y + 52.0;
        let mut cat_x = modal_x + 14.0;
        for cat_slug in ["all", "metals", "polymers", "composites", "other"] {
            let cat_id = format!("sim.material.cat.{cat_slug}");
            elements.push(UiElementRect {
                id: cat_id.clone(),
                role: "tab".to_owned(),
                enabled: true,
                visible: true,
                rect_physical: resolve_rect(&cat_id, cat_x, cat_y, 88.0, 24.0),
            });
            cat_x += 92.0;
        }
        let catalog = SimSetupState::material_catalog();
        let filtered = SimSetupState::filter_material_catalog(
            &catalog,
            &state.material_library_modal.category,
            &state.material_library_modal.search,
        );
        let list_w = (modal_w * 0.55 - 12.0).max(120.0);
        let mut row_y = modal_y + 92.0;
        let row_h = 28.0_f32;
        let footer_y = modal_y + modal_h - 46.0;
        for entry in filtered {
            let row_id = format!("sim.mat.{}", entry.slug);
            let row_visible = row_y + row_h <= footer_y;
            elements.push(UiElementRect {
                id: row_id.clone(),
                role: "option".to_owned(),
                enabled: true,
                visible: row_visible,
                rect_physical: resolve_rect(&row_id, modal_x + 8.0, row_y, list_w, row_h),
            });
            row_y += row_h + 2.0;
        }
        elements.push(UiElementRect {
            id: "sim.material.cancel".to_owned(),
            role: "button".to_owned(),
            enabled: true,
            visible: true,
            rect_physical: resolve_rect(
                "sim.material.cancel",
                modal_x + modal_w - 208.0,
                footer_y + 8.0,
                74.0,
                28.0,
            ),
        });
        elements.push(UiElementRect {
            id: "sim.material.apply".to_owned(),
            role: "button".to_owned(),
            enabled: true,
            visible: true,
            rect_physical: resolve_rect(
                "sim.material.apply",
                modal_x + modal_w - 126.0,
                footer_y + 8.0,
                112.0,
                28.0,
            ),
        });
    }

    // 5. Floating/docked Assistant popup controls + unobstructed viewport center
    let mut popup = state.copilot.popup;
    popup.clamp_to_viewport(vp_w, vp_h);
    let pop_w = popup.width.min(vp_w.max(1.0));
    let pop_h = popup.height.min(vp_h.max(1.0));
    let pop_x = if popup.docked_right {
        vp_x + (vp_w - pop_w - 12.0).max(12.0)
    } else {
        vp_x + popup.x
    };
    let pop_y = vp_y + popup.y;

    let assistant_visible = in_workspace && state.copilot.open;
    let chat_visible = assistant_visible && state.copilot.active_tab == CopilotTab::Chat;

    // Segmented tabs inside `.assistant-titlebar` (`height: 40px`)
    elements.push(UiElementRect {
        id: "assistant.tab.chat".to_owned(),
        role: "tab".to_owned(),
        enabled: assistant_visible,
        visible: assistant_visible,
        rect_physical: resolve_rect("assistant.tab.chat", pop_x + 96.0, pop_y + 8.0, 46.0, 24.0),
    });
    elements.push(UiElementRect {
        id: "assistant.tab.settings".to_owned(),
        role: "tab".to_owned(),
        enabled: assistant_visible,
        visible: assistant_visible,
        rect_physical: resolve_rect(
            "assistant.tab.settings",
            pop_x + 216.0,
            pop_y + 8.0,
            60.0,
            24.0,
        ),
    });

    // Multi-line composer textarea & Send button at bottom of popup
    let composer_top = (pop_y + pop_h - 114.0).max(pop_y + 44.0);
    elements.push(UiElementRect {
        id: "assistant.input".to_owned(),
        role: "textbox".to_owned(),
        enabled: chat_visible,
        visible: chat_visible,
        rect_physical: resolve_rect(
            "assistant.input",
            pop_x + 12.0,
            composer_top + 10.0,
            (pop_w - 24.0).max(40.0),
            56.0,
        ),
    });
    elements.push(UiElementRect {
        id: "assistant.send".to_owned(),
        role: "button".to_owned(),
        enabled: chat_visible && !state.copilot.is_running,
        visible: chat_visible,
        rect_physical: resolve_rect(
            "assistant.send",
            (pop_x + pop_w - 72.0).max(pop_x + 12.0),
            (pop_y + pop_h - 42.0).max(pop_y + 44.0),
            54.0,
            26.0,
        ),
    });

    // 6. 3D Viewport canvas & safe open center avoiding the docked/floating Assistant popup
    elements.push(UiElementRect {
        id: "viewport.canvas".to_owned(),
        role: "canvas".to_owned(),
        enabled: in_workspace,
        visible: in_workspace,
        rect_physical: resolve_rect("viewport.canvas", vp_x, vp_y, vp_w, vp_h),
    });

    // 7. Bottom Status Bar interactive toggles (`status.osnap`, `status.ortho`, `status.nav-preset`, `status.ui-zoom`)
    if !state.zen_mode && in_workspace {
        let status_y = (win_h - (status_h - 2.0)).max(0.0);
        let show_drafting =
            state.in_sketch_session() || state.active_profile == WorkspaceProfile::Drafting2d;
        elements.push(UiElementRect {
            id: "status.osnap".to_owned(),
            role: "button".to_owned(),
            enabled: show_drafting,
            visible: show_drafting,
            rect_physical: resolve_rect("status.osnap", 150.0, status_y, 72.0, 22.0),
        });
        elements.push(UiElementRect {
            id: "status.ortho".to_owned(),
            role: "button".to_owned(),
            enabled: show_drafting,
            visible: show_drafting,
            rect_physical: resolve_rect("status.ortho", 228.0, status_y, 72.0, 22.0),
        });
        elements.push(UiElementRect {
            id: "status.nav-preset".to_owned(),
            role: "button".to_owned(),
            enabled: true,
            visible: true,
            rect_physical: resolve_rect(
                "status.nav-preset",
                (win_w - 220.0).max(320.0),
                status_y,
                104.0,
                22.0,
            ),
        });
        elements.push(UiElementRect {
            id: "status.ui-zoom".to_owned(),
            role: "button".to_owned(),
            enabled: true,
            visible: true,
            rect_physical: resolve_rect(
                "status.ui-zoom",
                (win_w - 110.0).max(430.0),
                status_y,
                88.0,
                22.0,
            ),
        });
    }

    let (safe_lx, safe_ly) = if assistant_visible {
        let left_free_w = (pop_x - vp_x).max(0.0);
        let right_free_w = ((vp_x + vp_w) - (pop_x + pop_w)).max(0.0);
        if left_free_w >= right_free_w && left_free_w >= 64.0 {
            (vp_x + left_free_w * 0.5, vp_y + vp_h * 0.5)
        } else if right_free_w >= 64.0 {
            (pop_x + pop_w + right_free_w * 0.5, vp_y + vp_h * 0.5)
        } else {
            (vp_x + vp_w * 0.5, vp_y + vp_h * 0.5)
        }
    } else {
        (vp_x + vp_w * 0.5, vp_y + vp_h * 0.5)
    };

    let safe_open_center = [
        ox.saturating_add((safe_lx * safe_scale).round() as i32),
        oy.saturating_add((safe_ly * safe_scale).round() as i32),
    ];

    UiTreeSnapshot {
        window_geometry: WindowGeometry {
            x: ox,
            y: oy,
            w: phys_w,
            h: phys_h,
            scale: safe_scale,
        },
        safe_open_center,
        elements,
    }
}

/// Synchronizes `state.activity_bus`'s semantic UI tree and studio state snapshots using
/// the currently known window geometry (or default `1440x900` at `(0, 0)`).
pub fn sync_automation_snapshots(
    state: &StudioState,
    window_geometry_override: Option<WindowGeometry>,
) {
    if let Some(geom) = window_geometry_override
        && let Ok(mut guard) = state.automation_window_geometry.lock()
    {
        *guard = Some(geom);
    }
    let geom = window_geometry_override
        .or_else(|| {
            state
                .automation_window_geometry
                .lock()
                .ok()
                .and_then(|g| *g)
        })
        .unwrap_or(WindowGeometry {
            x: 0,
            y: 0,
            w: state.viewport_size.0.max(1440),
            h: state.viewport_size.1.max(900),
            scale: state.dpi_scale.max(1.0),
        });
    let tree = compute_ui_tree(state, (geom.x, geom.y), (geom.w, geom.h), geom.scale);
    state.activity_bus.set_ui_tree(tree);
    state
        .activity_bus
        .set_studio_state(build_studio_automation_state(state));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{WorkspaceMode, responsive_dock_widths};

    #[test]
    fn compute_ui_tree_bounds_and_safe_open_center_avoid_docked_assistant() {
        let mut state = StudioState {
            show_start_hub: true,
            ..Default::default()
        };
        state.copilot.open = false;

        let hub_tree = compute_ui_tree(&state, (0, 0), (1440, 900), 1.0);
        for hub_id in [
            "hub.new.part",
            "hub.new.assembly",
            "hub.new.drawing",
            "hub.new.sheetmetal",
            "hub.new.surface",
            "hub.new.mesh",
        ] {
            assert!(
                hub_tree
                    .elements
                    .iter()
                    .any(|e| e.id == hub_id && e.visible && e.enabled),
                "missing Start Hub card '{hub_id}'"
            );
        }
        assert!(
            hub_tree
                .elements
                .iter()
                .any(|e| e.id == "topbar.file-menu" && !e.visible)
        );
        assert!(
            hub_tree
                .elements
                .iter()
                .any(|e| e.id == "rail.part" && !e.visible)
        );

        // Workspace mode with Assistant closed: safe_open_center is full viewport center.
        state.show_start_hub = false;
        state.left_dock_open = true;
        state.copilot.open = false;
        let closed_tree = compute_ui_tree(&state, (100, 50), (1440, 900), 1.0);
        let vp_closed = closed_tree
            .elements
            .iter()
            .find(|e| e.id == "viewport.canvas");
        assert!(vp_closed.is_some());
        if let Some(vp) = vp_closed {
            assert!(vp.visible);
            let (rail_w, browser_w, _) = responsive_dock_widths(1440);
            assert_eq!(vp.rect_physical[0], 100 + (rail_w + browser_w) as i32);
            assert_eq!(
                closed_tree.safe_open_center[0],
                vp.rect_physical[0] + vp.rect_physical[2] / 2
            );
        }

        // Workspace mode with docked-right Assistant open: safe_open_center shifts left of popup.
        state.copilot.open = true;
        state.copilot.popup.docked_right = true;
        state.copilot.popup.width = 410.0;
        let open_tree = compute_ui_tree(&state, (100, 50), (1440, 900), 1.0);

        let input = open_tree
            .elements
            .iter()
            .find(|e| e.id == "assistant.input");
        let send = open_tree.elements.iter().find(|e| e.id == "assistant.send");
        let iso = open_tree.elements.iter().find(|e| e.id == "hud.iso");
        assert!(input.is_some_and(|e| e.visible && e.enabled && e.rect_physical[2] > 100));
        assert!(send.is_some_and(|e| e.visible && e.enabled && e.rect_physical[2] > 20));
        assert!(iso.is_some_and(|e| e.visible && e.enabled));

        if let Some(inp) = input {
            // safe_open_center must sit strictly to the left of the docked Assistant popup.
            assert!(
                open_tree.safe_open_center[0] < inp.rect_physical[0],
                "safe_open_center {:?} must avoid docked Assistant at x={}",
                open_tree.safe_open_center,
                inp.rect_physical[0]
            );
            assert!(
                open_tree.safe_open_center[0] < closed_tree.safe_open_center[0],
                "safe_open_center should shift left when right-docked Assistant opens"
            );
        }
    }

    #[test]
    fn ui_semantic_slug_and_compute_ui_tree_emit_toolbar_and_feature_controls() {
        assert_eq!(ui_semantic_slug("Extrude"), "extrude");
        assert_eq!(ui_semantic_slug("SheetMetal"), "sheetmetal");
        assert_eq!(ui_semantic_slug("Export DXF/SVG"), "export-dxf-svg");
        assert_eq!(ui_semantic_slug("  Convert to B-Rep! "), "convert-to-b-rep");

        let mut state = StudioState::blank();
        state.set_workspace(WorkspaceMode::Sketch);
        let _ = state.sketch_start_with_offset(Some("xy"), Some(0.0), None);
        state.open_feature_builder(crate::state::FeatureBuilderKind::Extrude);

        let tree = compute_ui_tree(&state, (0, 0), (1440, 900), 1.0);
        for expected_id in [
            "tool.finish-sketch",
            "tool.cancel-sketch",
            "tool.line",
            "tool.rect",
            "tool.circle",
            "tool.arc",
            "tool.spline",
            "tool.region",
            "hud.shading",
            "hud.projection",
            "hud.fit",
            "hud.iso",
            "feature.primary",
            "feature.apply",
            "feature.close",
        ] {
            assert!(
                tree.elements
                    .iter()
                    .any(|e| e.id == expected_id && e.visible && e.enabled),
                "expected visible enabled element '{expected_id}' in compute_ui_tree"
            );
        }

        state.zen_mode = true;
        let zen_tree = compute_ui_tree(&state, (0, 0), (1440, 900), 1.0);
        assert!(
            !zen_tree.elements.iter().any(|e| e.id.starts_with("tool.")),
            "Row 2 toolbar buttons should not be emitted in Zen mode"
        );
    }

    #[test]
    fn compute_ui_tree_emits_datum_picker_sim_setup_and_material_library_modal_ids() {
        let mut state = StudioState::blank();
        state.enter_sketch_session();
        let datum_tree = compute_ui_tree(&state, (0, 0), (1280, 720), 2.0);
        for id in [
            "tool.sketch-pick-prompt",
            "tool.cancel-sketch",
            "sketch.pick_plane.xy",
            "sketch.pick_plane.xz",
            "sketch.pick_plane.yz",
            "sketch.pick_plane.offset",
            "sketch.pick_plane.cancel",
        ] {
            assert!(
                datum_tree
                    .elements
                    .iter()
                    .any(|e| e.id == id && e.visible && e.enabled),
                "expected datum picker element '{id}' in compute_ui_tree"
            );
        }

        state.set_workspace(WorkspaceMode::Sim);
        state.open_sim_setup_inspector();
        let sim_tree = compute_ui_tree(&state, (0, 0), (1280, 720), 2.0);
        assert!(
            !sim_tree.elements.iter().any(|e| e.id.starts_with("tool.")),
            "Simulation workspace must omit the top ToolStrip ribbon"
        );
        for id in [
            "rail.sim",
            "sim.material",
            "sim.order.tet4",
            "sim.order.tet10",
            "sim.fixed_set",
            "sim.load_set",
            "sim.mesh",
            "sim.run_study",
        ] {
            assert!(
                sim_tree
                    .elements
                    .iter()
                    .any(|e| e.id == id && e.visible && e.enabled),
                "expected SimSetup element '{id}' in compute_ui_tree"
            );
        }

        state.material_library_modal.open = true;
        state.material_library_modal.category = "metals".to_owned();
        state.material_library_modal.search = "6061".to_owned();
        let mat_tree = compute_ui_tree(&state, (0, 0), (1280, 720), 2.0);
        for id in [
            "sim.material.search",
            "sim.material.cat.all",
            "sim.material.cat.metals",
            "sim.material.cat.polymers",
            "sim.material.cat.composites",
            "sim.material.cat.other",
            "sim.mat.al_6061_t6",
            "sim.material.cancel",
            "sim.material.apply",
        ] {
            assert!(
                mat_tree
                    .elements
                    .iter()
                    .any(|e| e.id == id && e.visible && e.enabled),
                "expected Material Library modal element '{id}' in compute_ui_tree"
            );
        }

        state.material_library_modal.open = false;
        assert!(
            state.open_sample("mounting-bracket").is_ok(),
            "mounting-bracket sample must load in compute_ui_tree test"
        );
        state.set_workspace(WorkspaceMode::Assembly);
        state.open_explode_panel();
        let explode_tree = compute_ui_tree(&state, (0, 0), (1280, 720), 2.0);
        for id in ["explode.auto", "explode.collapse", "explode.factor"] {
            assert!(
                explode_tree
                    .elements
                    .iter()
                    .any(|e| e.id == id && e.visible && e.enabled),
                "expected ExplodedView element '{id}' in compute_ui_tree"
            );
        }

        state.set_workspace(WorkspaceMode::Motion);
        assert!(
            state.run_motion_simulation().is_ok(),
            "motion simulation must succeed in compute_ui_tree test"
        );
        let motion_tree = compute_ui_tree(&state, (0, 0), (1280, 720), 2.0);
        for id in ["motion.timeline", "motion.reset", "motion.play"] {
            assert!(
                motion_tree
                    .elements
                    .iter()
                    .any(|e| e.id == id && e.visible && e.enabled),
                "expected MotionSetup element '{id}' in compute_ui_tree"
            );
        }
    }

    #[test]
    fn compute_ui_tree_prefers_measured_live_dom_rects_over_synthetic_fallback() {
        let state = StudioState::blank();
        if let Ok(mut rects) = state.live_dom_rects.lock() {
            rects.insert("topbar.file-menu".to_owned(), [12.0, 8.0, 96.0, 32.0]);
        }
        let tree = compute_ui_tree(&state, (100, 50), (1440, 900), 1.5);
        let file_menu = tree.elements.iter().find(|e| e.id == "topbar.file-menu");
        assert!(file_menu.is_some());
        if let Some(el) = file_menu {
            assert_eq!(
                el.rect_physical,
                [
                    100 + (12.0_f32 * 1.5).round() as i32,
                    50 + (8.0_f32 * 1.5).round() as i32,
                    (96.0_f32 * 1.5).round() as i32,
                    (32.0_f32 * 1.5).round() as i32,
                ]
            );
        }
    }

    #[test]
    fn automation_server_guard_publishes_axp_manifest_discoverable_and_cleans_up_on_drop() {
        let dir = std::env::temp_dir().join(format!(
            "calibr_automation_test_{}_{}",
            std::process::id(),
            calibr_axp::now_unix_ms()
        ));
        let bus = Arc::new(calibr_axp::ActivityBus::new());
        let (controller, _rx) = calibr_axp::LiveStudioController::channel();
        let host = CalibrAxpHost::from_live_state(
            crate::document::blank_cst_document(),
            None,
            None,
            controller,
        );
        assert!(host.is_ok(), "host init failed: {host:?}");
        let Ok(host) = host else {
            return;
        };
        host.attach_activity_bus(bus);
        let guard = start_live_automation_server_in(Arc::new(host), &dir);
        assert!(guard.is_ok(), "server start failed: {guard:?}");
        if let Ok(guard) = guard {
            let pid_path = guard.pid_manifest_path().to_path_buf();
            let latest_path = guard.latest_manifest_path().to_path_buf();
            assert!(pid_path.exists());
            assert!(latest_path.exists());
            assert_eq!(guard.manifest().protocol, "axp");
            assert_eq!(guard.manifest().app, CALIBR_LOCAL_APP_NAME);
            assert!(guard.manifest().bootstrap_token.is_some());
            assert!(guard.manifest().url.starts_with("http://127.0.0.1:"));

            let discovered = axp_client::discover_local_in(&dir, CALIBR_LOCAL_APP_NAME);
            assert!(
                discovered.is_ok(),
                "axp_client discovery failed: {discovered:?}"
            );
            if let Ok(manifest) = discovered {
                assert_eq!(manifest, *guard.manifest());
            }

            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if let Ok(meta) = std::fs::metadata(&pid_path) {
                    assert_eq!(meta.permissions().mode() & 0o777, 0o600);
                }
            }

            drop(guard);
            assert!(!pid_path.exists());
            assert!(!latest_path.exists());
            assert!(axp_client::discover_local_in(&dir, CALIBR_LOCAL_APP_NAME).is_err());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_stale_manifests_removes_dead_pid_files() {
        let dir = std::env::temp_dir().join(format!(
            "calibr_prune_test_{}_{}",
            std::process::id(),
            calibr_axp::now_unix_ms()
        ));
        let app_dir = dir.join(CALIBR_LOCAL_APP_NAME);
        let _ = std::fs::create_dir_all(&app_dir);
        let stale_pid_path = app_dir.join("999999999.json");
        let stale_manifest = LocalEndpointManifest::new(
            "axp",
            axp_proto::PROTOCOL_VERSION,
            CALIBR_LOCAL_APP_NAME,
            999_999_999,
            1,
            "http://127.0.0.1:1",
        )
        .with_supported_versions(vec![
            axp_proto::PROTOCOL_VERSION_0_2.to_owned(),
            axp_proto::PROTOCOL_VERSION.to_owned(),
        ])
        .with_bootstrap_token("ct_00")
        .with_title("Calibr Studio");
        let payload = serde_json::to_vec(&stale_manifest).unwrap_or_default();
        let _ = std::fs::write(&stale_pid_path, &payload);
        let latest_path = app_dir.join("latest.json");
        let _ = std::fs::write(&latest_path, &payload);

        let removed = prune_stale_manifests(&app_dir);
        #[cfg(target_os = "linux")]
        {
            assert_eq!(removed, 2);
            assert!(!stale_pid_path.exists());
            assert!(!latest_path.exists());
        }
        let _ = removed;
        let _ = std::fs::remove_dir_all(&dir);
    }
}
