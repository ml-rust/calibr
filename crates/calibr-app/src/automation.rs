//! Opt-in loopback automation server, runtime manifest lifecycle, and live
//! semantic UI tree computation for Calibr Studio.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use calibr_axp::{
    ActivityBus, LiveStudioController, StudioAutomationState, UiElementRect, UiTreeSnapshot,
    WindowGeometry, build_live_automation_router, now_unix_ms,
};
use serde::{Deserialize, Serialize};

use crate::components::tool_strip::active_tool_groups;
use crate::error::AppError;
use crate::settings::settings_file_path;
use crate::state::{
    CopilotTab, InspectorPanel, RIGHT_INSPECTOR_WIDTH_PX, StudioState, TOOL_STRIP_ROW2_PX,
    TOP_BAR_ROW1_PX, WorkspaceMode, compute_layout, shared_axp_tokio_rt,
};

static TOKEN_ENTROPY_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Runtime discovery manifest written to `~/.config/calibr/run/<pid>.json`
/// and `~/.config/calibr/run/latest.json` when `--automation` or `CALIBR_AUTOMATION=1` is active.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutomationManifest {
    /// Process identifier of the running `calibr-app` instance.
    pub pid: u32,
    /// Loopback HTTP base URL (`http://127.0.0.1:<port>`).
    pub url: String,
    /// 256-bit hex bearer authentication token required on all routes.
    pub token: String,
    /// Server startup timestamp in milliseconds since the Unix epoch.
    pub started_ms: u64,
}

/// RAII guard for the opt-in loopback automation HTTP server and its runtime manifest files.
///
/// Dropping this guard aborts the background server task and removes the per-PID manifest
/// (and `latest.json` if it still points to this PID).
#[derive(Debug)]
pub struct AutomationServerGuard {
    manifest: AutomationManifest,
    pid_manifest_path: PathBuf,
    latest_manifest_path: PathBuf,
    abort_handle: tokio::task::AbortHandle,
}

impl AutomationServerGuard {
    /// Returns the runtime [`AutomationManifest`] for this server instance.
    #[must_use]
    pub const fn manifest(&self) -> &AutomationManifest {
        &self.manifest
    }

    /// Returns the filesystem path of the per-PID manifest file.
    #[must_use]
    pub fn pid_manifest_path(&self) -> &Path {
        &self.pid_manifest_path
    }
}

impl Drop for AutomationServerGuard {
    fn drop(&mut self) {
        self.abort_handle.abort();
        let _ = fs::remove_file(&self.pid_manifest_path);
        if let Ok(raw) = fs::read_to_string(&self.latest_manifest_path)
            && let Ok(latest) = serde_json::from_str::<AutomationManifest>(&raw)
            && latest.pid == self.manifest.pid
        {
            let _ = fs::remove_file(&self.latest_manifest_path);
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

/// Returns the runtime manifest directory (`~/.config/calibr/run` on Linux).
#[must_use]
pub fn automation_run_dir() -> PathBuf {
    settings_file_path()
        .parent()
        .map_or_else(|| std::env::temp_dir().join("calibr"), Path::to_path_buf)
        .join("run")
}

/// Returns the default `latest.json` manifest path under [`automation_run_dir`].
#[must_use]
pub fn latest_manifest_path() -> PathBuf {
    automation_run_dir().join("latest.json")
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

/// Generates a 256-bit cryptographically mixed random hex token (64 lowercase hex chars).
#[must_use]
pub fn generate_random_hex_token() -> String {
    let mut hasher = blake3::Hasher::new();

    #[cfg(unix)]
    {
        use std::io::Read;
        if let Ok(mut urandom) = fs::File::open("/dev/urandom") {
            let mut buf = [0_u8; 64];
            if urandom.read_exact(&mut buf).is_ok() {
                hasher.update(&buf);
            }
        }
    }

    let wall_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0_u128, |d| d.as_nanos());
    hasher.update(&wall_nanos.to_le_bytes());
    hasher.update(&Instant::now().elapsed().as_nanos().to_le_bytes());
    hasher.update(&std::process::id().to_le_bytes());
    let seq = TOKEN_ENTROPY_COUNTER.fetch_add(1, Ordering::Relaxed);
    hasher.update(&seq.to_le_bytes());

    let mut bytes = [0_u8; 32];
    hasher.finalize_xof().fill(&mut bytes);
    let mut out = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Writes `content` to `path` with `0600` owner-only permissions on Unix using an atomic rename.
fn write_private_file_atomic(path: &Path, content: &[u8]) -> Result<(), AppError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
        }
    }
    let tmp_name = format!(
        ".{}.tmp.{}",
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("manifest"),
        std::process::id()
    );
    let tmp_path = path.with_file_name(tmp_name);

    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(&tmp_path)?;
    file.write_all(content)?;
    file.sync_all()?;
    drop(file);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600));
    }
    fs::rename(&tmp_path, path)?;
    Ok(())
}

/// Removes stale `<pid>.json` (and `latest.json` if pointing to a dead PID) manifest files
/// in `run_dir` whose process no longer exists.
pub fn prune_stale_manifests(run_dir: &Path) {
    let Ok(entries) = fs::read_dir(run_dir) else {
        return;
    };
    let current_pid = std::process::id();
    let is_pid_alive = |pid: u32| -> bool {
        if pid == current_pid {
            return true;
        }
        #[cfg(target_os = "linux")]
        {
            Path::new("/proc").join(pid.to_string()).exists()
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = pid;
            true
        }
    };

    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if stem == "latest" {
            if let Ok(raw) = fs::read_to_string(&path)
                && let Ok(manifest) = serde_json::from_str::<AutomationManifest>(&raw)
                && !is_pid_alive(manifest.pid)
            {
                let _ = fs::remove_file(&path);
            }
        } else if let Ok(pid) = stem.parse::<u32>()
            && !is_pid_alive(pid)
        {
            let _ = fs::remove_file(&path);
        }
    }
}

fn start_automation_server_inner(
    bus: Arc<ActivityBus>,
    controller: Option<LiveStudioController>,
    run_dir: &Path,
) -> Result<AutomationServerGuard, AppError> {
    prune_stale_manifests(run_dir);
    let token = generate_random_hex_token();
    let router = build_live_automation_router(bus, controller, &token)
        .map_err(|err| AppError::Render(format!("automation router init failed: {err}")))?;

    let std_listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    std_listener.set_nonblocking(true)?;
    let addr = std_listener.local_addr()?;
    let url = format!("http://{addr}");

    let rt = shared_axp_tokio_rt()?;
    let join_handle = rt.spawn(async move {
        if let Ok(listener) = tokio::net::TcpListener::from_std(std_listener) {
            let _ = axum::serve(listener, router).await;
        }
    });
    let abort_handle = join_handle.abort_handle();

    let pid = std::process::id();
    let manifest = AutomationManifest {
        pid,
        url,
        token,
        started_ms: now_unix_ms(),
    };
    let payload = serde_json::to_vec_pretty(&manifest)
        .map_err(|err| AppError::Render(format!("manifest serialize failed: {err}")))?;

    let pid_manifest_path = run_dir.join(format!("{pid}.json"));
    let latest_path = run_dir.join("latest.json");
    if let Err(err) = write_private_file_atomic(&pid_manifest_path, &payload)
        .and_then(|()| write_private_file_atomic(&latest_path, &payload))
    {
        abort_handle.abort();
        return Err(err);
    }

    Ok(AutomationServerGuard {
        manifest,
        pid_manifest_path,
        latest_manifest_path: latest_path,
        abort_handle,
    })
}
/// Starts the opt-in loopback automation HTTP server bound to `127.0.0.1:0` on
/// `shared_axp_tokio_rt()`, writes `0600` manifests to `run_dir`, and returns an RAII guard.
///
/// # Errors
///
/// Returns [`AppError`] if binding loopback, building the router, spawning on Tokio,
/// or writing the manifest fails.
pub fn start_automation_server_in(
    bus: Arc<ActivityBus>,
    run_dir: &Path,
) -> Result<AutomationServerGuard, AppError> {
    start_automation_server_inner(bus, None, run_dir)
}

/// Starts the opt-in loopback automation HTTP server using the default [`automation_run_dir`].
///
/// # Errors
///
/// Returns [`AppError`] if startup or manifest creation fails.
pub fn start_automation_server(bus: Arc<ActivityBus>) -> Result<AutomationServerGuard, AppError> {
    let run_dir = automation_run_dir();
    start_automation_server_in(bus, &run_dir)
}

/// Starts the opt-in loopback automation HTTP server with a live [`LiveStudioController`]
/// (exposing `POST /v1/action`) bound to `127.0.0.1:0` on `shared_axp_tokio_rt()`, writes
/// `0600` manifests to `run_dir`, and returns an RAII guard.
///
/// # Errors
///
/// Returns [`AppError`] if binding loopback, building the router, spawning on Tokio,
/// or writing the manifest fails.
pub fn start_live_automation_server_in(
    bus: Arc<ActivityBus>,
    controller: LiveStudioController,
    run_dir: &Path,
) -> Result<AutomationServerGuard, AppError> {
    start_automation_server_inner(bus, Some(controller), run_dir)
}

/// Starts the opt-in loopback automation HTTP server with a live [`LiveStudioController`]
/// using the default [`automation_run_dir`].
///
/// # Errors
///
/// Returns [`AppError`] if startup or manifest creation fails.
pub fn start_live_automation_server(
    bus: Arc<ActivityBus>,
    controller: LiveStudioController,
) -> Result<AutomationServerGuard, AppError> {
    let run_dir = automation_run_dir();
    start_live_automation_server_in(bus, controller, &run_dir)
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

    let layout = compute_layout(state, win_w.round() as u32, win_h.round() as u32);
    let vp_x = layout.viewport_rect[0] as f32;
    let vp_y = layout.viewport_rect[1] as f32;
    let vp_w = layout.viewport_rect[2] as f32;
    let vp_h = layout.viewport_rect[3] as f32;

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
                rect_physical: to_phys_rect(cx, cards_y, card_w, card_h),
            });
        }
    }

    // 2. Top-bar workspace tabs
    {
        let tab_specs: [(&str, WorkspaceMode, f32); 9] = [
            ("workspace.part", WorkspaceMode::Part, 62.0),
            ("workspace.surface", WorkspaceMode::Surface, 76.0),
            ("workspace.sketch", WorkspaceMode::Sketch, 70.0),
            ("workspace.assembly", WorkspaceMode::Assembly, 84.0),
            ("workspace.drawing", WorkspaceMode::Drawing, 78.0),
            ("workspace.sheetmetal", WorkspaceMode::SheetMetal, 94.0),
            ("workspace.sim", WorkspaceMode::Sim, 56.0),
            ("workspace.inspect", WorkspaceMode::Inspect, 74.0),
            ("workspace.render", WorkspaceMode::Render, 68.0),
        ];
        let tab_gap = 2.0;
        let total_w: f32 = tab_specs.iter().map(|(_, _, w)| *w).sum::<f32>() + tab_gap * 8.0;
        let mut cursor_x = ((win_w - total_w) * 0.5).max(220.0);
        let tab_h = 26.0;
        let tab_y = ((TOP_BAR_ROW1_PX as f32) - tab_h) * 0.5;
        for (id, _mode, w) in tab_specs {
            elements.push(UiElementRect {
                id: id.to_owned(),
                role: "tab".to_owned(),
                enabled: in_workspace,
                visible: in_workspace,
                rect_physical: to_phys_rect(cursor_x, tab_y, w, tab_h),
            });
            cursor_x += w + tab_gap;
        }
    }

    // 3. Top-bar Assistant toggle button
    {
        let btn_w = 74.0;
        let btn_h = 26.0;
        let btn_y = ((TOP_BAR_ROW1_PX as f32) - btn_h) * 0.5;
        // 4 right-side icon buttons (Undo, Redo, Zen, Theme) + gaps + right padding ~ 138px
        let btn_x = (win_w - 138.0 - btn_w).max(0.0);
        elements.push(UiElementRect {
            id: "assistant.toggle".to_owned(),
            role: "button".to_owned(),
            enabled: in_workspace,
            visible: in_workspace,
            rect_physical: to_phys_rect(btn_x, btn_y, btn_w, btn_h),
        });
    }

    // 3b. Row 2 visible context-sensitive toolbar buttons (`tool.<slug>`)
    if in_workspace && !state.zen_mode {
        let groups = active_tool_groups(
            state.active_profile,
            state.workspace,
            !state.mesh_bodies.is_empty(),
        );
        let row2_y = (TOP_BAR_ROW1_PX as f32) + 4.0;
        let btn_h = ((TOOL_STRIP_ROW2_PX as f32) - 8.0).max(16.0);
        let mut cursor_x = 12.0_f32;
        for (g_idx, group) in groups.iter().enumerate() {
            if g_idx > 0 {
                cursor_x += 12.0;
            }
            for tool in *group {
                let btn_w =
                    (34.0 + (tool.label.len() as f32) * 6.8 + if tool.flyout { 12.0 } else { 0.0 })
                        .max(48.0);
                elements.push(UiElementRect {
                    id: format!("tool.{}", ui_semantic_slug(tool.label)),
                    role: "button".to_owned(),
                    enabled: true,
                    visible: true,
                    rect_physical: to_phys_rect(cursor_x, row2_y, btn_w, btn_h),
                });
                cursor_x += btn_w + 4.0;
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
                rect_physical: to_phys_rect(x, hud_y, w, hud_h),
            });
        }
    }

    // 4b. FeatureBuilder right-inspector Apply / Cancel controls
    if matches!(state.inspector, InspectorPanel::FeatureBuilder(_)) {
        let fb_visible = in_workspace && !state.zen_mode;
        let insp_w = RIGHT_INSPECTOR_WIDTH_PX as f32;
        let insp_x = (win_w - insp_w).max(0.0);
        let btn_h = 26.0_f32;
        let btn_y = (vp_y + 240.0).min((vp_y + vp_h - btn_h - 12.0).max(vp_y + 40.0));
        let apply_w = 64.0_f32;
        let cancel_w = 64.0_f32;
        let apply_x = (insp_x + insp_w - 16.0 - apply_w).max(insp_x + 8.0);
        let cancel_x = (apply_x - 6.0 - cancel_w).max(insp_x + 8.0);
        elements.push(UiElementRect {
            id: "feature.close".to_owned(),
            role: "button".to_owned(),
            enabled: fb_visible,
            visible: fb_visible,
            rect_physical: to_phys_rect(cancel_x, btn_y, cancel_w, btn_h),
        });
        elements.push(UiElementRect {
            id: "feature.apply".to_owned(),
            role: "button".to_owned(),
            enabled: fb_visible,
            visible: fb_visible,
            rect_physical: to_phys_rect(apply_x, btn_y, apply_w, btn_h),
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
        rect_physical: to_phys_rect(pop_x + 96.0, pop_y + 8.0, 46.0, 24.0),
    });
    elements.push(UiElementRect {
        id: "assistant.tab.settings".to_owned(),
        role: "tab".to_owned(),
        enabled: assistant_visible,
        visible: assistant_visible,
        rect_physical: to_phys_rect(pop_x + 216.0, pop_y + 8.0, 60.0, 24.0),
    });

    // Multi-line composer textarea & Send button at bottom of popup
    let composer_top = (pop_y + pop_h - 114.0).max(pop_y + 44.0);
    elements.push(UiElementRect {
        id: "assistant.input".to_owned(),
        role: "textbox".to_owned(),
        enabled: chat_visible,
        visible: chat_visible,
        rect_physical: to_phys_rect(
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
        rect_physical: to_phys_rect(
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
        rect_physical: to_phys_rect(vp_x, vp_y, vp_w, vp_h),
    });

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
                .any(|e| e.id == "workspace.part" && !e.visible)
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
            assert_eq!(vp.rect_physical[0], 100 + 196);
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
        state.open_feature_builder(crate::state::FeatureBuilderKind::Extrude);

        let tree = compute_ui_tree(&state, (0, 0), (1440, 900), 1.0);
        for expected_id in [
            "tool.line",
            "tool.rect",
            "tool.circle",
            "tool.arc",
            "tool.spline",
            "hud.shading",
            "hud.projection",
            "hud.fit",
            "hud.iso",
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
    fn automation_server_guard_writes_private_manifest_and_cleans_up_on_drop() {
        let dir = std::env::temp_dir().join(format!(
            "calibr_automation_test_{}_{}",
            std::process::id(),
            now_unix_ms()
        ));
        let bus = Arc::new(ActivityBus::new());
        let guard = start_automation_server_in(bus, &dir);
        assert!(guard.is_ok(), "server start failed: {guard:?}");
        if let Ok(guard) = guard {
            let pid_path = guard.pid_manifest_path().to_path_buf();
            let latest_path = dir.join("latest.json");
            assert!(pid_path.exists());
            assert!(latest_path.exists());
            assert_eq!(guard.manifest().token.len(), 64);
            assert!(guard.manifest().url.starts_with("http://127.0.0.1:"));

            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if let Ok(meta) = fs::metadata(&pid_path) {
                    assert_eq!(meta.permissions().mode() & 0o777, 0o600);
                }
            }

            drop(guard);
            assert!(!pid_path.exists());
            assert!(!latest_path.exists());
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_stale_manifests_removes_dead_pid_files() {
        let dir = std::env::temp_dir().join(format!(
            "calibr_prune_test_{}_{}",
            std::process::id(),
            now_unix_ms()
        ));
        let _ = fs::create_dir_all(&dir);
        let stale_pid_path = dir.join("999999999.json");
        let stale_manifest = AutomationManifest {
            pid: 999_999_999,
            url: "http://127.0.0.1:1".to_owned(),
            token: "00".repeat(32),
            started_ms: 1,
        };
        let payload = serde_json::to_vec(&stale_manifest).unwrap_or_default();
        let _ = fs::write(&stale_pid_path, &payload);
        let latest_path = dir.join("latest.json");
        let _ = fs::write(&latest_path, &payload);

        prune_stale_manifests(&dir);
        #[cfg(target_os = "linux")]
        {
            assert!(!stale_pid_path.exists());
            assert!(!latest_path.exists());
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
