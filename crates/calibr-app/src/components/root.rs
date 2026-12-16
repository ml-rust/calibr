//! Root Calibr Studio Dioxus Native shell (`RootApp` + props-driven `StudioRoot` + headless-safe `GlobalShortcutsHost`).

use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use calibr::view::ThemeMode;
use dioxus_native::prelude::dioxus_html::input_data::keyboard_types::{
    Key as KbKey, NamedKey as KbNamedKey,
};
use dioxus_native::prelude::*;
#[cfg(not(target_arch = "wasm32"))]
use dioxus_native::winit::dpi::{LogicalSize, PhysicalPosition, Position, Size};
use dioxus_native::winit::event::{ElementState, WindowEvent};
use dioxus_native::winit::keyboard::{Key, ModifiersState, NamedKey};
#[cfg(not(target_arch = "wasm32"))]
use dioxus_native::winit::monitor::MonitorHandle;
use dioxus_native::winit::window::{Theme as WinitTheme, Window};

use crate::components::icons::CadIcon;
use crate::components::inspector::Inspector;
use crate::components::modals::AppModals;
use crate::components::sidebar::Sidebar;
use crate::components::start_hub::StartHub;
use crate::components::status_bar::StatusBar;
use crate::components::tool_strip::{ToolStrip, execute_toolbar_action};
use crate::components::top_bar::TopBar;
use crate::components::viewport::{Viewport, dispatch_open_file};
use crate::components::widgets::{
    NumericSlider, OverlayPortalState, PopoverRegistry, ShellOverlayPortal,
};
use crate::components::workspace_rail::WorkspaceRail;
use crate::document::{has_native_file_dialog, open_file_dialog, save_file_dialog};
use crate::scenes::default_launch_state;
#[cfg(not(target_arch = "wasm32"))]
use crate::settings::{
    MonitorRect, ThemePreference, WindowGeometry, resolve_startup_window_geometry,
    update_window_geometry_from_state,
};
use crate::state::{
    DockResizeTarget, FilePromptMode, FilePromptState, InitialStudioState, LEFT_DOCK_MAX_PX,
    LEFT_DOCK_MIN_PX, RIGHT_INSPECTOR_MAX_PX, RIGHT_INSPECTOR_MIN_PX, StudioState,
    ViewportLiveSlice, WorkspaceMode, WorkspaceProfile, compute_layout, responsive_dock_widths,
    scale_chrome_px,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::viewport_bridge::sanitize_scale;
use crate::viewport_bridge::{SharedViewportBridge, new_shared_bridge, sync_bridge};

const TOKENS_CSS: &str = include_str!("../../assets/tokens.css");
const LAYOUT_CSS: &str = include_str!("../../assets/layout.css");
const THEME_CSS: &str = include_str!("../../assets/theme.css");

#[cfg(not(target_arch = "wasm32"))]
static LIVE_ACTION_RECEIVER: std::sync::Mutex<Option<calibr_axp::LiveActionReceiver>> =
    std::sync::Mutex::new(None);

type RootSnapshotFn = Box<dyn Fn() -> StudioState>;

pub(crate) struct MountedRootHandle {
    pub(crate) pending_state: Rc<std::cell::RefCell<Option<StudioState>>>,
    pub(crate) waker: Rc<std::cell::RefCell<Option<std::task::Waker>>>,
    pub(crate) snapshot_fn: Rc<std::cell::RefCell<Option<RootSnapshotFn>>>,
}

impl MountedRootHandle {
    pub(crate) fn read_state(&self) -> Option<StudioState> {
        let borrow = self.snapshot_fn.borrow();
        let snapshot = borrow.as_ref()?;
        Some(snapshot())
    }
}

thread_local! {
    static CAPTURE_MOUNTED_ROOT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static PENDING_MOUNT_CAPTURE: std::cell::RefCell<Option<MountedRootHandle>> =
        const { std::cell::RefCell::new(None) };
}

struct MountCaptureGuard;

impl Drop for MountCaptureGuard {
    fn drop(&mut self) {
        CAPTURE_MOUNTED_ROOT.with(|flag| flag.set(false));
    }
}

/// Builds `vdom` inside a headless `DioxusDocument` and captures its mounted [`StudioRoot`] update channel.
pub(crate) fn mount_persistent_studio_document(
    vdom: VirtualDom,
    config: dioxus_native::DocumentConfig,
) -> Result<(dioxus_native::DioxusDocument, MountedRootHandle), String> {
    use blitz_dom::Document as _;

    PENDING_MOUNT_CAPTURE.with(|slot| {
        *slot.borrow_mut() = None;
    });
    CAPTURE_MOUNTED_ROOT.with(|flag| flag.set(true));
    let _guard = MountCaptureGuard;
    let mut doc = dioxus_native::DioxusDocument::new(vdom, config);
    doc.initial_build();
    let _ = doc.poll(None);
    let handle = PENDING_MOUNT_CAPTURE
        .with(|slot| slot.borrow_mut().take())
        .ok_or_else(|| {
            "StudioRoot did not capture mounted update channel during initial_build".to_string()
        })?;
    Ok((doc, handle))
}

/// Registers a [`calibr_axp::LiveActionReceiver`] to be consumed once by [`StudioRoot`].
#[cfg(not(target_arch = "wasm32"))]
pub fn register_live_action_receiver(rx: calibr_axp::LiveActionReceiver) {
    let mut guard = LIVE_ACTION_RECEIVER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = Some(rx);
}

#[cfg(not(target_arch = "wasm32"))]
fn take_live_action_receiver() -> Option<calibr_axp::LiveActionReceiver> {
    let mut guard = LIVE_ACTION_RECEIVER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.take()
}

/// Identifies which viewport overlay input currently holds keyboard focus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ViewportInputFocus {
    DimHud,
    PaletteQuery,
    DraftingCommand,
}

/// Live registry of mounted Blitz DOM element handles keyed by semantic UI element ID.
#[derive(Clone, Copy)]
pub struct LiveMountedNodes {
    /// Semantic ID -> mounted Blitz DOM element handle map.
    pub nodes: CopyValue<BTreeMap<String, Rc<MountedData>>>,
}

/// Tab index constants for the conditional Lower Panel (`#lower_panel.root`).
pub(crate) const LOWER_PANEL_TAB_JOBS: u8 = 0;
pub(crate) const LOWER_PANEL_TAB_CONVERGENCE: u8 = 1;
pub(crate) const LOWER_PANEL_TAB_TIMELINE: u8 = 2;

/// Context handle controlling visibility of the TopBar Preferences popover.
#[derive(Clone, Copy)]
pub(crate) struct PreferencesOpenSignal(pub(crate) Signal<bool>);

/// Context handle indicating headless synchronous compute execution for deterministic captures.
#[derive(Clone, Copy)]
pub(crate) struct HeadlessSyncCompute(pub(crate) bool);

/// Opens a new document tab, flushing and resetting `viewport_live` when mounted.
pub(crate) fn trigger_new_document_tab(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    viewport_live: Option<&ViewportLiveSlice>,
) {
    let mut app = state.write();
    if let Some(slice) = viewport_live {
        slice.flush_to_state(&mut app);
    }
    let _ = app.new_document_tab();
    sync_bridge(&bridge.read(), &app);
    if let Some(slice) = viewport_live {
        slice.reset_from_state(&app);
    }
}

/// Closes `tab_idx` (or the active tab when `None`), prompting on dirty tabs or
/// opening the Start Hub when the last clean tab closes.
pub(crate) fn trigger_close_document_tab(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    viewport_live: Option<&ViewportLiveSlice>,
    tab_idx: Option<usize>,
) {
    let mut app = state.write();
    if let Some(slice) = viewport_live {
        slice.flush_to_state(&mut app);
    }
    let idx = tab_idx.unwrap_or(app.active_tab_idx);
    if app.close_document_tab(idx) {
        sync_bridge(&bridge.read(), &app);
        if let Some(slice) = viewport_live {
            slice.reset_from_state(&app);
        }
    } else if app.dirty_close_prompt {
        sync_bridge(&bridge.read(), &app);
    } else {
        let _ = app.dispatch_human_action(&calibr_axp::StudioAction::HubOpen);
        sync_bridge(&bridge.read(), &app);
        if let Some(slice) = viewport_live {
            slice.reset_from_state(&app);
        }
    }
}

/// Completes a deferred [`PendingCloseAction`](crate::state::PendingCloseAction) after a
/// document save succeeds.
pub(crate) fn finish_save_and_pending_close(
    app: &mut StudioState,
    window_ctx: Option<&Arc<dyn Window>>,
) {
    app.sync_active_tab_metadata();
    let Some(action) = app.pending_close_action.take() else {
        return;
    };
    match action {
        crate::state::PendingCloseAction::CloseTab(idx) => {
            if app.open_tabs.len() > 1 {
                let _ = app.close_document_tab_force(idx);
            } else {
                let _ = app.dispatch_human_action(&calibr_axp::StudioAction::HubOpen);
            }
        }
        crate::state::PendingCloseAction::ExitWindow => {
            if let Some(next_dirty_idx) = app
                .open_tabs
                .iter()
                .enumerate()
                .position(|(i, tab)| i != app.active_tab_idx && tab.dirty)
            {
                let _ = app.switch_document_tab(next_dirty_idx);
                app.dirty_close_prompt = true;
                app.pending_close_action = Some(crate::state::PendingCloseAction::ExitWindow);
            } else {
                app.pending_window_exit = true;
                if let Some(win) = window_ctx {
                    win.request_redraw();
                }
            }
        }
    }
}

/// Saves the active document (or opens Save As when `save_as` is true) without holding
/// `state.write()` across blocking native file dialogs.
pub(crate) fn trigger_save_document(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    viewport_live: Option<&ViewportLiveSlice>,
    window_ctx: Option<&Arc<dyn Window>>,
    save_as: bool,
) {
    {
        let app = state.read();
        if app.import_in_progress || app.file_prompt.is_some() {
            return;
        }
    }
    let (existing_path, default_dir, default_name) = {
        let mut app = state.write();
        if let Some(slice) = viewport_live {
            slice.flush_to_state(&mut app);
        }
        let dir = app
            .history
            .file_path
            .as_deref()
            .and_then(|p| p.parent())
            .map(std::path::Path::to_path_buf);
        (app.history.file_path.clone(), dir, app.doc_title.clone())
    };
    if !save_as && let Some(existing) = existing_path {
        let mut app = state.write();
        match app.save_document(&existing) {
            Ok(_) => finish_save_and_pending_close(&mut app, window_ctx),
            Err(err) => app.toast = Some((true, format!("Save failed: {err}"))),
        }
        sync_bridge(&bridge.read(), &app);
        if let Some(slice) = viewport_live {
            slice.reset_from_state(&app);
        }
        return;
    }
    if has_native_file_dialog() {
        let dir = if save_as {
            default_dir.as_deref()
        } else {
            None
        };
        if let Some(path) = save_file_dialog(&default_name, dir) {
            let mut app = state.write();
            match app.save_document(&path) {
                Ok(_) => finish_save_and_pending_close(&mut app, window_ctx),
                Err(err) => app.toast = Some((true, format!("Save failed: {err}"))),
            }
            sync_bridge(&bridge.read(), &app);
            if let Some(slice) = viewport_live {
                slice.reset_from_state(&app);
            }
        } else {
            state.write().pending_close_action = None;
        }
    } else {
        let path_input = if save_as {
            existing_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or(default_name)
        } else {
            default_name
        };
        let mut app = state.write();
        app.file_prompt = Some(FilePromptState {
            mode: FilePromptMode::Save,
            path_input,
        });
        sync_bridge(&bridge.read(), &app);
    }
}

/// Opens a `.calibr` or supported CAD/mesh file via native file dialog or fallback prompt
/// without holding `state.write()` across blocking native dialogs.
pub(crate) fn trigger_open_file(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
) {
    let default_dir = {
        let app = state.read();
        if app.import_in_progress || app.file_prompt.is_some() {
            return;
        }
        app.history
            .file_path
            .as_deref()
            .and_then(std::path::Path::parent)
            .map(std::path::Path::to_path_buf)
    };
    if has_native_file_dialog() {
        if let Some(path) = open_file_dialog(default_dir.as_deref()) {
            dispatch_open_file(state, bridge, path, false, "");
        }
    } else {
        let mut app = state.write();
        let default_path = app
            .history
            .file_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| app.doc_title.clone());
        app.file_prompt = Some(FilePromptState {
            mode: FilePromptMode::Open,
            path_input: default_path,
        });
        sync_bridge(&bridge.read(), &app);
    }
}

/// Imports a CAD/mesh file via native file dialog or fallback prompt without holding
/// `state.write()` across blocking native dialogs.
pub(crate) fn trigger_import_file(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
) {
    let (default_dir, show_start_hub, default_name) = {
        let app = state.read();
        if app.import_in_progress || app.file_prompt.is_some() {
            return;
        }
        let dir = app
            .history
            .file_path
            .as_deref()
            .and_then(std::path::Path::parent)
            .map(std::path::Path::to_path_buf);
        (dir, app.show_start_hub, app.doc_title.clone())
    };
    if has_native_file_dialog() {
        if let Some(path) = open_file_dialog(default_dir.as_deref()) {
            dispatch_open_file(state, bridge, path, show_start_hub, "Import failed: ");
        }
    } else {
        let mut app = state.write();
        app.file_prompt = Some(FilePromptState {
            mode: FilePromptMode::Open,
            path_input: default_name,
        });
        sync_bridge(&bridge.read(), &app);
    }
}

/// Context handle controlling visibility and active tab of the conditional Lower Panel.
#[derive(Clone, Copy)]
pub(crate) struct LowerPanelOpenSignal {
    pub(crate) open: Signal<bool>,
    pub(crate) tab: Signal<u8>,
    pub(crate) dismissed_job: Signal<Option<u64>>,
}

impl LowerPanelOpenSignal {
    /// Returns whether the Lower Panel is currently shown for `active_job_key`.
    pub(crate) fn is_visible(&self, active_job_key: Option<u64>) -> bool {
        let job_dismissed =
            active_job_key.is_some() && *self.dismissed_job.read() == active_job_key;
        *self.open.read() || (active_job_key.is_some() && !job_dismissed)
    }

    /// Toggles the Lower Panel visibility cleanly, respecting auto-opened active jobs.
    pub(crate) fn toggle_for_job(&mut self, active_job_key: Option<u64>) {
        if self.is_visible(active_job_key) {
            self.open.set(false);
            self.dismissed_job.set(active_job_key);
        } else {
            self.open.set(true);
            self.dismissed_job.set(None);
        }
    }

    /// Opens the Lower Panel and switches directly to `tab`.
    pub(crate) fn open_tab(&mut self, tab: u8) {
        self.tab.set(tab);
        self.open.set(true);
        self.dismissed_job.set(None);
    }
}

/// Returns the active background job key (`Some`) when FEA solve or file import is running.
pub(crate) fn active_background_job_key(app: &StudioState) -> Option<u64> {
    if app.sim_setup.is_solving {
        Some(app.sim_setup.active_job_id.max(1))
    } else if app.import_in_progress {
        Some(u64::MAX)
    } else {
        None
    }
}

struct LowerPanelSnapshot {
    fea_solving: bool,
    fea_study_label: &'static str,
    fea_order_label: &'static str,
    fea_cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    import_running: bool,
    active_job_key: Option<u64>,
    regen_summary: String,
    has_fea_results: bool,
    fea_solver_status: String,
    fea_element_count: Option<usize>,
    fea_node_count: Option<usize>,
    fea_force_residual_n: Option<f64>,
    fea_moment_residual_nm: Option<f64>,
    fea_peak_vm_mpa: Option<f64>,
    fea_min_fos: Option<f64>,
    motion_has_result: bool,
    motion_playing: bool,
    motion_step: usize,
    motion_max_step: usize,
    motion_cur_time_s: f64,
    motion_duration_s: f64,
}

#[cfg(not(target_arch = "wasm32"))]
fn rect_differs(a: [f32; 4], b: [f32; 4]) -> bool {
    (a[0] - b[0]).abs() > 0.5
        || (a[1] - b[1]).abs() > 0.5
        || (a[2] - b[2]).abs() > 0.5
        || (a[3] - b[3]).abs() > 0.5
}

/// Registers a mounted Blitz DOM node under `id` and refreshes its measured logical client rect
/// inside [`StudioState::live_dom_rects`] when automation is enabled.
pub fn register_mounted_node(
    mut mounted_nodes: LiveMountedNodes,
    state: Signal<StudioState>,
    id: impl Into<String>,
    data: Rc<MountedData>,
) {
    let key = id.into();
    mounted_nodes
        .nodes
        .write()
        .insert(key.clone(), data.clone());
    #[cfg(not(target_arch = "wasm32"))]
    {
        let (automation_enabled, rects_arc) = {
            let app = state.peek();
            (app.automation_enabled, app.live_dom_rects.clone())
        };
        if !automation_enabled {
            return;
        }
        dioxus_native::prelude::spawn(async move {
            if let Ok(rect) = data.get_client_rect().await {
                let measured = [
                    rect.origin.x as f32,
                    rect.origin.y as f32,
                    rect.size.width as f32,
                    rect.size.height as f32,
                ];
                if measured[0].is_finite()
                    && measured[1].is_finite()
                    && measured[2].is_finite()
                    && measured[3].is_finite()
                    && measured[2] > 0.5
                    && measured[3] > 0.5
                {
                    let changed = if let Ok(mut guard) = rects_arc.lock() {
                        let differs = guard
                            .get(&key)
                            .is_none_or(|prev| rect_differs(*prev, measured));
                        if differs {
                            guard.insert(key, measured);
                        }
                        differs
                    } else {
                        false
                    };
                    if changed {
                        state.peek().sync_automation();
                    }
                }
            }
        });
    }
    #[cfg(target_arch = "wasm32")]
    let _ = state;
}

/// Props for [`StudioRoot`], enabling deterministic headless screenshot capture from any [`StudioState`].
#[derive(Props, Clone, PartialEq)]
pub struct StudioRootProps {
    /// Initial declarative studio state to mount.
    pub initial_state: InitialStudioState,
}

/// Zero-argument desktop launcher root component for `dioxus_native::launch_cfg`.
#[component]
pub fn RootApp() -> Element {
    let initial = use_hook(|| InitialStudioState(Arc::new(default_launch_state())));
    rsx! {
        StudioRoot { initial_state: initial }
    }
}

/// Props-driven Calibr Studio workbench root shell.
#[component]
pub fn StudioRoot(props: StudioRootProps) -> Element {
    let initial_state = props.initial_state.0.clone();
    let window_ctx = try_consume_context::<Arc<dyn Window>>();
    let has_window = window_ctx.is_some();

    #[cfg(not(target_arch = "wasm32"))]
    let mut pending_live_rx: Option<calibr_axp::LiveActionReceiver> = None;
    #[cfg(not(target_arch = "wasm32"))]
    let mut pending_studio_snap_rx: Option<
        tokio::sync::mpsc::UnboundedReceiver<std::sync::mpsc::SyncSender<Arc<StudioState>>>,
    > = None;
    #[cfg(not(target_arch = "wasm32"))]
    let mut initial_bridge: Option<SharedViewportBridge> = None;

    let mut state = use_context_provider(|| {
        let mut s = (*initial_state).clone();
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(rx) = take_live_action_receiver() {
                pending_live_rx = Some(rx);
            } else if has_window && s.live_controller.is_none() {
                let (ctrl, rx) = calibr_axp::LiveStudioController::channel();
                s.live_controller = Some(ctrl);
                pending_live_rx = Some(rx);
            }
            let (shared, was_precreated) = match s.viewport_bridge.clone() {
                Some(existing) => {
                    sync_bridge(&existing, &s);
                    (existing, true)
                }
                None => (new_shared_bridge(&s), false),
            };
            s.viewport_bridge = Some(Arc::clone(&shared));
            if !was_precreated && let Some(host) = &s.axp_host {
                let viewport: Arc<dyn calibr::ai::ViewportHost> = Arc::new(
                    crate::viewport_capture::LiveViewportHost::new(Arc::clone(&shared)),
                );
                host.attach_viewport(viewport);
            }
            if has_window || s.axp_host.is_some() {
                let (snap_tx, snap_rx) = tokio::sync::mpsc::unbounded_channel::<
                    std::sync::mpsc::SyncSender<Arc<StudioState>>,
                >();
                if let Ok(mut guard) = shared.lock() {
                    guard.studio_snapshot_provider = Some(Arc::new(move || {
                        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
                        snap_tx.send(reply_tx).map_err(|_| {
                            "live Studio UI snapshot receiver is closed".to_string()
                        })?;
                        reply_rx
                            .recv_timeout(std::time::Duration::from_secs(5))
                            .map_err(|_| {
                                "timed out waiting for live Studio state snapshot".to_string()
                            })
                    }));
                    guard.studio_state = None;
                }
                pending_studio_snap_rx = Some(snap_rx);
            }
            initial_bridge = Some(shared);
        }
        Signal::new(s)
    });
    let bridge: CopyValue<SharedViewportBridge> = use_context_provider(|| {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(shared) = initial_bridge.take() {
            return CopyValue::new(shared);
        }
        let app = state.read();
        CopyValue::new(new_shared_bridge(&app))
    });
    let viewport_live = use_context_provider(|| {
        let app = state.read();
        ViewportLiveSlice::new(&app)
    });
    let live_for_capture = viewport_live.clone();
    let live_for_snapshot = viewport_live.clone();
    use_hook(|| {
        let should_capture = CAPTURE_MOUNTED_ROOT.with(std::cell::Cell::get);
        if should_capture {
            let pending_state = Rc::new(std::cell::RefCell::new(None::<StudioState>));
            let waker = Rc::new(std::cell::RefCell::new(None::<std::task::Waker>));
            let snapshot_fn: Rc<std::cell::RefCell<Option<RootSnapshotFn>>> =
                Rc::new(std::cell::RefCell::new(None));
            let pending_task = Rc::clone(&pending_state);
            let waker_task = Rc::clone(&waker);
            let mut state_sig = state;
            let live_capture = live_for_capture.clone();
            dioxus_native::prelude::spawn(async move {
                loop {
                    let next = std::future::poll_fn(|cx| {
                        *waker_task.borrow_mut() = Some(cx.waker().clone());
                        if let Some(next) = pending_task.borrow_mut().take() {
                            std::task::Poll::Ready(next)
                        } else {
                            std::task::Poll::Pending
                        }
                    })
                    .await;
                    state_sig.set(next);
                    let app = state_sig.read();
                    sync_bridge(&bridge.read(), &app);
                    live_capture.reset_from_state(&app);
                }
            });
            let state_for_snapshot = state;
            let live_snap = live_for_snapshot.clone();
            *snapshot_fn.borrow_mut() = Some(Box::new(move || {
                let mut snap = state_for_snapshot.peek().clone();
                if live_snap.is_dirty() {
                    live_snap.flush_to_state(&mut snap);
                }
                snap
            }));
            PENDING_MOUNT_CAPTURE.with(|slot| {
                *slot.borrow_mut() = Some(MountedRootHandle {
                    pending_state,
                    waker,
                    snapshot_fn,
                });
            });
        }
    });
    let mounted_nodes = use_context_provider(|| LiveMountedNodes {
        nodes: CopyValue::new(BTreeMap::new()),
    });
    let _popover_registry = use_context_provider(|| PopoverRegistry {
        entries: CopyValue::new(BTreeMap::new()),
    });
    let _overlay_portal = use_context_provider(|| Signal::new(OverlayPortalState::default()));
    let _vp_focus = use_context_provider(|| Signal::new(None::<ViewportInputFocus>));
    let _prefs_open = use_context_provider(|| PreferencesOpenSignal(Signal::new(false)));
    let _headless_sync = use_context_provider(|| {
        HeadlessSyncCompute(CAPTURE_MOUNTED_ROOT.with(std::cell::Cell::get))
    });
    let mut lower_panel = use_context_provider(|| LowerPanelOpenSignal {
        open: Signal::new(false),
        tab: Signal::new(LOWER_PANEL_TAB_JOBS),
        dismissed_job: Signal::new(None::<u64>),
    });
    let mut prev_workspace = use_hook(|| CopyValue::new(state.peek().workspace));
    use_effect(move || {
        let ws = state.read().workspace;
        let prev = *prev_workspace.read();
        if ws != prev {
            prev_workspace.set(ws);
            let job_key = active_background_job_key(&state.peek());
            if ws == WorkspaceMode::Motion {
                if lower_panel.is_visible(job_key) {
                    lower_panel.tab.set(LOWER_PANEL_TAB_TIMELINE);
                }
            } else if prev == WorkspaceMode::Motion
                && *lower_panel.tab.peek() == LOWER_PANEL_TAB_TIMELINE
                && job_key.is_none()
            {
                lower_panel.open.set(false);
            }
        }
    });
    #[cfg(not(target_arch = "wasm32"))]
    {
        let motion_playing = use_memo(move || state.read().motion.playing);
        let live_for_motion = viewport_live.clone();
        use_effect(move || {
            if !motion_playing() {
                return;
            }
            let Ok(rt) = crate::state::shared_axp_tokio_rt() else {
                return;
            };
            let (tick_tx, mut tick_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
            rt.spawn(async move {
                let mut interval = tokio::time::interval(std::time::Duration::from_millis(33));
                interval.tick().await;
                loop {
                    interval.tick().await;
                    if tick_tx.send(()).is_err() {
                        break;
                    }
                }
            });
            let live_motion_tick = live_for_motion.clone();
            dioxus_native::prelude::spawn(async move {
                while tick_rx.recv().await.is_some() {
                    let Ok(mut app) = state.try_write() else {
                        continue;
                    };
                    if !app.motion.playing || app.workspace != WorkspaceMode::Motion {
                        app.motion.playing = false;
                        break;
                    }
                    if let Some(ref res) = app.motion.result
                        && !res.steps.is_empty()
                    {
                        let next_step = (app.motion.playback_step + 1) % res.steps.len();
                        let _ = app.scrub_motion_step(next_step);
                        sync_bridge(&bridge.read(), &app);
                        live_motion_tick.reset_from_state(&app);
                    } else {
                        app.motion.playing = false;
                        break;
                    }
                }
            });
        });
    }
    let mut body_width = use_signal(|| 0.0_f64);
    let mut drag_window_w = use_signal(|| 0.0_f64);
    type SpotlightCacheKey = (
        String,
        WorkspaceMode,
        WorkspaceProfile,
        bool,
        bool,
        Option<u32>,
        Option<u32>,
        (u32, u32),
        u64,
        u16,
    );
    let mut spotlight_cache =
        use_hook(|| CopyValue::new(None::<(SpotlightCacheKey, Option<[f32; 4]>)>));

    #[cfg(not(target_arch = "wasm32"))]
    let mut prev_layout_stamp = use_hook(|| CopyValue::new(None));
    #[cfg(not(target_arch = "wasm32"))]
    use_effect(move || {
        if !has_window {
            return;
        }
        let (automation_enabled, rects_arc, layout_stamp) = {
            let app = state.read();
            let stamp = (
                app.doc_title.len(),
                app.workspace,
                app.active_profile,
                app.show_start_hub,
                std::mem::discriminant(&app.inspector),
                app.zen_mode,
                app.left_dock_open,
                app.viewport_size,
                app.layout_revision,
            );
            (app.automation_enabled, app.live_dom_rects.clone(), stamp)
        };
        if !automation_enabled {
            return;
        }
        if prev_layout_stamp.read().as_ref() == Some(&layout_stamp) {
            return;
        }
        prev_layout_stamp.set(Some(layout_stamp));
        let mut nodes_cv = mounted_nodes.nodes;
        dioxus_native::prelude::spawn(async move {
            let snapshot: Vec<(String, Rc<MountedData>)> = nodes_cv
                .read()
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            if snapshot.is_empty() {
                return;
            }
            let mut stale_keys: Vec<String> = Vec::new();
            let mut measured_entries: Vec<(String, [f32; 4])> = Vec::with_capacity(snapshot.len());
            for (id, handle) in snapshot {
                match handle.get_client_rect().await {
                    Ok(rect) => {
                        let r = [
                            rect.origin.x as f32,
                            rect.origin.y as f32,
                            rect.size.width as f32,
                            rect.size.height as f32,
                        ];
                        if r[0].is_finite()
                            && r[1].is_finite()
                            && r[2].is_finite()
                            && r[3].is_finite()
                            && r[2] > 0.5
                            && r[3] > 0.5
                        {
                            measured_entries.push((id, r));
                        }
                    }
                    Err(_) => {
                        stale_keys.push(id);
                    }
                }
            }
            if !stale_keys.is_empty() {
                let mut map = nodes_cv.write();
                for key in &stale_keys {
                    map.remove(key);
                }
            }
            let changed = if let Ok(mut guard) = rects_arc.lock() {
                let mut any_changed = false;
                for key in &stale_keys {
                    if guard.remove(key).is_some() {
                        any_changed = true;
                    }
                }
                for (id, rect) in measured_entries {
                    let differs = guard.get(&id).is_none_or(|prev| rect_differs(*prev, rect));
                    if differs {
                        guard.insert(id, rect);
                        any_changed = true;
                    }
                }
                any_changed
            } else {
                false
            };
            if changed {
                state.peek().sync_automation();
            }
        });
    });

    #[cfg(not(target_arch = "wasm32"))]
    let live_for_axp = viewport_live.clone();
    #[cfg(not(target_arch = "wasm32"))]
    use_hook(move || {
        if let Some(mut snap_rx) = pending_studio_snap_rx {
            dioxus_native::prelude::spawn(async move {
                while let Some(reply_tx) = snap_rx.recv().await {
                    let snap = crate::viewport_bridge::snapshot_studio_state(&state.peek());
                    let _ = reply_tx.send(snap);
                }
            });
        }
        if let Some(mut rx) = pending_live_rx {
            dioxus_native::prelude::spawn(async move {
                while let Some(env) = rx.recv().await {
                    let prep = {
                        let mut app = state.write();
                        let prep = app.prepare_live_action(&env.action);
                        sync_bridge(&bridge.read(), &app);
                        live_for_axp.reset_from_state(&app);
                        prep
                    };
                    match prep {
                        crate::state::PreparedLiveAction::Immediate(reply) => {
                            let _ = env.reply_tx.send(*reply);
                        }
                        crate::state::PreparedLiveAction::Offloaded(job) => {
                            let failure_handle = job.failure_handle();
                            let rt = match crate::state::shared_axp_tokio_rt() {
                                Ok(rt) => rt,
                                Err(err) => {
                                    let msg = format!("{err}");
                                    {
                                        let mut app = state.write();
                                        let _ =
                                            app.fail_compute_job_if_active(failure_handle, &msg);
                                        app.sync_automation();
                                        app.sync_live_axp_engine();
                                        sync_bridge(&bridge.read(), &app);
                                        live_for_axp.reset_from_state(&app);
                                    }
                                    let _ = env.reply_tx.send(Err(msg));
                                    continue;
                                }
                            };
                            let (tx, job_rx) = tokio::sync::oneshot::channel();
                            rt.spawn_blocking(move || {
                                let _ = tx.send(crate::state::execute_compute_job(*job));
                            });
                            let live_job = live_for_axp.clone();
                            dioxus_native::prelude::spawn(async move {
                                let reply = match job_rx.await {
                                    Ok(outcome) => {
                                        let mut app = state.write();
                                        let res = app
                                            .apply_compute_result(outcome)
                                            .map_err(|err| err.to_string());
                                        sync_bridge(&bridge.read(), &app);
                                        live_job.reset_from_state(&app);
                                        res
                                    }
                                    Err(_) => {
                                        let msg =
                                            "background compute worker terminated unexpectedly"
                                                .to_owned();
                                        let mut app = state.write();
                                        let _ =
                                            app.fail_compute_job_if_active(failure_handle, &msg);
                                        app.sync_automation();
                                        app.sync_live_axp_engine();
                                        sync_bridge(&bridge.read(), &app);
                                        live_job.reset_from_state(&app);
                                        Err(msg)
                                    }
                                };
                                let _ = env.reply_tx.send(reply);
                            });
                        }
                    }
                }
            });
        }
    });

    let (
        theme,
        zen_mode,
        workspace,
        left_open,
        right_open,
        active_dock_resize,
        body_style,
        show_start_hub,
        active_tutorial,
        ui_zoom_percent,
        spotlight_target,
        lp_snap,
    ) = {
        let app = state.read();
        #[cfg(not(target_arch = "wasm32"))]
        app.sync_automation();
        let left_open = !app.zen_mode && app.left_dock_open;
        let right_open = !app.zen_mode && app.has_docked_inspector();
        let win_w = resolve_body_window_width(&app, window_ctx.as_ref(), *body_width.read());
        let body_style = compute_body_dock_style(&app, win_w, left_open, right_open);
        let fea_solving = app.sim_setup.is_solving;
        let fea_study_label = app.sim_setup.study_kind.label();
        let fea_order_label = match app.sim_setup.element_order {
            calibr::sim::ElementOrder::Tet4 => "Tet4",
            calibr::sim::ElementOrder::Tet10Straight => "Tet10",
            calibr::sim::ElementOrder::Tet10Curved => "Tet10 (Curved)",
        };
        let fea_cancel = app.sim_setup.active_cancel.clone();
        let import_running = app.import_in_progress;
        let active_job_key = active_background_job_key(&app);
        let feature_count = app.features.len();
        let body_count = app.bodies.len();
        let regen_summary = match app.last_regen_ms {
            Some(ms) => {
                format!("Last rebuild: {ms:.1} ms · {feature_count} features · {body_count} bodies")
            }
            None => format!("{feature_count} features · {body_count} bodies"),
        };
        let has_fea_results = app.sim_setup.last_fea_result.is_some()
            || app.sim_setup.reaction_balance_residual_n.is_some()
            || app.sim_setup.moment_balance_residual_n_m.is_some()
            || app.sim_setup.min_fos.is_some()
            || !app.sim_setup.modal_frequencies_hz.is_empty()
            || app.sim_setup.thermal_max_temp_c.is_some()
            || app.sim_setup.simp_final_compliance.is_some();
        let fea_solver_status = if fea_solving {
            format!("Solving {fea_study_label} ({fea_order_label})...")
        } else if let Some(conv) = app.sim_setup.elastoplastic_converged {
            if conv {
                "Converged (Elastoplastic NR)".to_owned()
            } else {
                "Unconverged (Elastoplastic NR)".to_owned()
            }
        } else if let Some(conv) = app.sim_setup.contact_converged {
            if conv {
                "Converged (Contact Active-Set)".to_owned()
            } else {
                "Unconverged (Contact Active-Set)".to_owned()
            }
        } else if has_fea_results {
            format!("Converged ({fea_study_label})")
        } else {
            "Idle".to_owned()
        };
        let fea_element_count = app
            .sim_setup
            .last_fea_mesh
            .as_ref()
            .map(|m| m.elements.len());
        let fea_node_count = app.sim_setup.last_fea_mesh.as_ref().map(|m| m.nodes.len());
        let fea_force_residual_n = app.sim_setup.reaction_balance_residual_n.or_else(|| {
            app.sim_setup
                .last_fea_result
                .as_ref()
                .map(|r| r.reaction_balance_residual_n)
        });
        let fea_moment_residual_nm = app.sim_setup.moment_balance_residual_n_m;
        let fea_peak_vm_mpa = app
            .sim_setup
            .last_fea_result
            .as_ref()
            .map(|r| r.max_von_mises_mpa);
        let fea_min_fos = app.sim_setup.min_fos;
        let (motion_has_result, motion_step, motion_max_step, motion_cur_time_s, motion_duration_s) =
            if let Some(ref res) = app.motion.result {
                let max_step = res.steps.len().saturating_sub(1);
                let cur_step = app.motion.playback_step.min(max_step);
                let cur_time = res.steps.get(cur_step).map_or(0.0, |f| f.time_s);
                let total_time = res.steps.last().map_or(app.motion.duration_s, |f| {
                    f.time_s.max(app.motion.duration_s)
                });
                (true, cur_step, max_step, cur_time, total_time)
            } else {
                (false, 0, 0, 0.0, app.motion.duration_s)
            };
        let lp_snap = LowerPanelSnapshot {
            fea_solving,
            fea_study_label,
            fea_order_label,
            fea_cancel,
            import_running,
            active_job_key,
            regen_summary,
            has_fea_results,
            fea_solver_status,
            fea_element_count,
            fea_node_count,
            fea_force_residual_n,
            fea_moment_residual_nm,
            fea_peak_vm_mpa,
            fea_min_fos,
            motion_has_result,
            motion_playing: app.motion.playing,
            motion_step,
            motion_max_step,
            motion_cur_time_s,
            motion_duration_s,
        };
        let spotlight = app
            .active_tutorial
            .as_ref()
            .filter(|_| !app.show_start_hub)
            .and_then(|tut| tut.current_step_ref())
            .and_then(|step| step.target_semantic_id.as_deref())
            .and_then(|target_id| {
                #[cfg(not(target_arch = "wasm32"))]
                if let Ok(rects) = app.live_dom_rects.lock()
                    && let Some(&rect) = rects.get(target_id)
                {
                    return Some((target_id.to_owned(), rect));
                }
                let cache_key: SpotlightCacheKey = (
                    target_id.to_owned(),
                    app.workspace,
                    app.active_profile,
                    left_open,
                    right_open,
                    app.left_dock_width_px,
                    app.right_inspector_width_px,
                    app.viewport_size,
                    app.layout_revision,
                    app.ui_zoom_percent,
                );
                let cached = spotlight_cache
                    .read()
                    .as_ref()
                    .and_then(|(k, r)| (*k == cache_key).then_some(*r));
                if let Some(rect) = cached {
                    return rect.map(|r| (target_id.to_owned(), r));
                }
                let rect = crate::automation::compute_ui_tree(
                    &app,
                    (0, 0),
                    (app.viewport_size.0.max(1), app.viewport_size.1.max(1)),
                    1.0,
                )
                .elements
                .into_iter()
                .find(|el| el.id == target_id && el.visible)
                .map(|el| el.rect_physical.map(|v| v as f32));
                spotlight_cache.set(Some((cache_key, rect)));
                rect.map(|r| (target_id.to_owned(), r))
            });
        (
            app.theme,
            app.zen_mode,
            app.workspace,
            left_open,
            right_open,
            app.active_dock_resize,
            body_style,
            app.show_start_hub,
            app.active_tutorial.clone(),
            app.ui_zoom_percent,
            spotlight,
            lp_snap,
        )
    };

    let has_active_job = lp_snap.active_job_key.is_some();
    let active_job_key = lp_snap.active_job_key;
    let show_lower_panel = !zen_mode && lower_panel.is_visible(active_job_key);
    let active_lower_tab = *lower_panel.tab.read();
    let timeline_prev_step = lp_snap.motion_step.saturating_sub(1);
    let timeline_next_step = (lp_snap.motion_step + 1).min(lp_snap.motion_max_step);

    let theme_attr = match theme {
        ThemeMode::Dark => "dark",
        ThemeMode::Light => "light",
    };

    let shell_cls = if zen_mode {
        "studio-shell zen-mode"
    } else {
        "studio-shell"
    };

    let body_cls = if zen_mode {
        "studio-body studio-body-zen"
    } else {
        match (left_open, right_open) {
            (true, true) => "studio-body studio-body-3col",
            (true, false) => "studio-body studio-body-left",
            (false, true) => "studio-body studio-body-right",
            (false, false) => "studio-body studio-body-1col",
        }
    };

    let left_handle_cls = if active_dock_resize == Some(DockResizeTarget::LeftBrowser) {
        "dock-resize-handle dock-resize-left is-dragging"
    } else {
        "dock-resize-handle dock-resize-left"
    };
    let right_handle_cls = if active_dock_resize == Some(DockResizeTarget::RightInspector) {
        "dock-resize-handle dock-resize-right is-dragging"
    } else {
        "dock-resize-handle dock-resize-right"
    };

    let font_override = crate::screenshots::font_override_css();
    let ui_zoom_css = crate::settings::ui_zoom_root_font_size_css(ui_zoom_percent);

    let live_shell_up = viewport_live.clone();
    let live_body_move = viewport_live.clone();
    let win_body_move = window_ctx.clone();
    let win_left_down = window_ctx.clone();
    let live_left_dbl = viewport_live.clone();
    let win_left_key = window_ctx.clone();
    let live_left_key = viewport_live.clone();
    let win_right_down = window_ctx.clone();
    let live_right_dbl = viewport_live.clone();
    let win_right_key = window_ctx.clone();
    let live_right_key = viewport_live.clone();
    let live_timeline_play = viewport_live.clone();
    let live_timeline_prev = viewport_live.clone();
    let live_timeline_next = viewport_live.clone();
    let live_timeline_reset = viewport_live.clone();
    let live_timeline_preview = viewport_live.clone();
    let live_timeline_commit = viewport_live.clone();

    rsx! {
        style { "{TOKENS_CSS}" }
        style { "{LAYOUT_CSS}" }
        style { "{THEME_CSS}" }
        style { "{ui_zoom_css}" }
        if let Some(ref css) = font_override {
            style { "{css}" }
        }

        if has_window {
            GlobalShortcutsHost {}
        }

        div {
            class: "{shell_cls}",
            "data-theme": "{theme_attr}",
            onmouseup: move |_| {
                drag_window_w.set(0.0);
                let has_pointer = live_shell_up.has_active_pointer_drag();
                let (has_sidebar, has_gizmo, has_sketch_drag, has_dock_resize) = {
                    let app = state.read();
                    (
                        app.sidebar_drag_item.is_some(),
                        app.active_gizmo_drag.is_some() || live_shell_up.has_active_gizmo_drag(),
                        app.active_sketch_drag.is_some() || live_shell_up.has_active_sketch_drag(),
                        app.active_dock_resize.is_some(),
                    )
                };
                if has_sidebar || has_gizmo || has_sketch_drag || has_pointer || has_dock_resize {
                    let _ = live_shell_up.take_pointer_drag();
                    let mut app = state.write();
                    live_shell_up.flush_to_state(&mut app);
                    app.sidebar_drag_item = None;
                    app.active_dock_resize = None;
                    if app.active_gizmo_drag.is_some() {
                        if let Err(err) = app.commit_gizmo_drag() {
                            app.toast = Some((true, format!("{err}")));
                        }
                        #[cfg(not(target_arch = "wasm32"))]
                        app.sync_live_axp_engine();
                    }
                    let _ = app.sketch_pointer_up();
                    sync_bridge(&bridge.read(), &app);
                    live_shell_up.reset_from_state(&app);
                }
            },
            onmouseleave: move |_| {
                drag_window_w.set(0.0);
                if state.peek().active_dock_resize.is_some() {
                    state.write().active_dock_resize = None;
                }
            },
            TopBar {}
            main {
                class: "{body_cls}",
                style: "{body_style}",
                onmounted: move |evt| {
                    let data = evt.data();
                    dioxus_native::prelude::spawn(async move {
                        if let Ok(rect) = data.get_client_rect().await
                            && rect.size.width.is_finite()
                            && rect.size.width > 1.0
                            && (*body_width.peek() - rect.size.width).abs() > 0.5
                        {
                            body_width.set(rect.size.width);
                        }
                    });
                },
                onresize: move |evt| {
                    if let Ok(sz) = evt.get_border_box_size()
                        && sz.width.is_finite()
                        && sz.width > 1.0
                        && (*body_width.peek() - sz.width).abs() > 0.5
                    {
                        body_width.set(sz.width);
                    }
                },
                onmousemove: move |evt| {
                    let target = state.peek().active_dock_resize;
                    let Some(target) = target else {
                        return;
                    };
                    let coords = evt.client_coordinates();
                    if !coords.x.is_finite() {
                        return;
                    }
                    let cached_w = *drag_window_w.read();
                    let window_w = if cached_w.is_finite() && cached_w > 1.0 {
                        cached_w
                    } else {
                        resolve_body_window_width(
                            &state.peek(),
                            win_body_move.as_ref(),
                            *body_width.read(),
                        )
                    };
                    let mut app = state.write();
                    let norm_zoom = crate::settings::normalize_ui_zoom_percent(app.ui_zoom_percent);
                    let zoom_factor = f64::from(norm_zoom) / 100.0;
                    match target {
                        DockResizeTarget::LeftBrowser => {
                            let rail_base_px =
                                responsive_dock_widths(window_w.round().max(1.0) as u32).0;
                            let rail_w = f64::from(scale_chrome_px(rail_base_px, norm_zoom));
                            let next_w = ((coords.x - rail_w).max(0.0) / zoom_factor).round() as u32;
                            app.set_left_dock_width(next_w);
                        }
                        DockResizeTarget::RightInspector => {
                            let next_w =
                                ((window_w - coords.x).max(0.0) / zoom_factor).round() as u32;
                            app.set_right_inspector_width(next_w);
                        }
                    }
                    sync_bridge(&bridge.read(), &app);
                    live_body_move.reset_from_state(&app);
                },
                onmouseup: move |_| {
                    drag_window_w.set(0.0);
                    if state.peek().active_dock_resize.is_some() {
                        state.write().active_dock_resize = None;
                    }
                },
                if !zen_mode {
                    WorkspaceRail {}
                }
                if left_open {
                    Sidebar {}
                    div {
                        id: "dock.resize.left",
                        class: "{left_handle_cls}",
                        tabindex: "0",
                        title: "Drag to resize Browser (double-click to reset)",
                        onmounted: move |evt| {
                            register_mounted_node(
                                mounted_nodes,
                                state,
                                "dock.resize.left",
                                evt.data(),
                            );
                        },
                        onmousedown: move |evt| {
                            evt.stop_propagation();
                            let w = resolve_body_window_width(
                                &state.peek(),
                                win_left_down.as_ref(),
                                *body_width.read(),
                            );
                            drag_window_w.set(w);
                            state.write().active_dock_resize = Some(DockResizeTarget::LeftBrowser);
                        },
                        ondoubleclick: move |evt| {
                            evt.stop_propagation();
                            drag_window_w.set(0.0);
                            let mut app = state.write();
                            app.active_dock_resize = None;
                            app.reset_dock_width(DockResizeTarget::LeftBrowser);
                            sync_bridge(&bridge.read(), &app);
                            live_left_dbl.reset_from_state(&app);
                        },
                        onkeydown: move |evt: KeyboardEvent| {
                            let w = resolve_body_window_width(
                                &state.peek(),
                                win_left_key.as_ref(),
                                *body_width.read(),
                            );
                            handle_dock_resize_keydown(
                                &evt,
                                DockResizeTarget::LeftBrowser,
                                w,
                                state,
                                bridge,
                                &live_left_key,
                            );
                        },
                    }
                }
                div { class: "central-region",
                    if !zen_mode && workspace != WorkspaceMode::Sim {
                        ToolStrip {}
                    }
                    Viewport {}
                    if show_lower_panel {
                        section {
                            id: "lower_panel.root",
                            class: "lower-panel",
                            div { class: "lower-panel-header",
                                div { class: "lower-panel-title-group",
                                    div {
                                        class: "segmented-control lower-panel-tabs",
                                        style: "display: inline-flex; flex-direction: row; align-items: center; gap: 2px;",
                                        button {
                                            id: "lower_panel.tab.jobs",
                                            class: if active_lower_tab == LOWER_PANEL_TAB_JOBS {
                                                "seg-btn active"
                                            } else {
                                                "seg-btn"
                                            },
                                            onmounted: move |evt| {
                                                register_mounted_node(
                                                    mounted_nodes,
                                                    state,
                                                    "lower_panel.tab.jobs",
                                                    evt.data(),
                                                );
                                            },
                                            onclick: move |_| {
                                                lower_panel.tab.set(LOWER_PANEL_TAB_JOBS);
                                            },
                                            "Jobs / Output"
                                        }
                                        button {
                                            id: "lower_panel.tab.convergence",
                                            class: if active_lower_tab == LOWER_PANEL_TAB_CONVERGENCE {
                                                "seg-btn active"
                                            } else {
                                                "seg-btn"
                                            },
                                            onmounted: move |evt| {
                                                register_mounted_node(
                                                    mounted_nodes,
                                                    state,
                                                    "lower_panel.tab.convergence",
                                                    evt.data(),
                                                );
                                            },
                                            onclick: move |_| {
                                                lower_panel.tab.set(LOWER_PANEL_TAB_CONVERGENCE);
                                            },
                                            "Convergence"
                                        }
                                        button {
                                            id: "lower_panel.tab.timeline",
                                            class: if active_lower_tab == LOWER_PANEL_TAB_TIMELINE {
                                                "seg-btn active"
                                            } else {
                                                "seg-btn"
                                            },
                                            onmounted: move |evt| {
                                                register_mounted_node(
                                                    mounted_nodes,
                                                    state,
                                                    "lower_panel.tab.timeline",
                                                    evt.data(),
                                                );
                                            },
                                            onclick: move |_| {
                                                lower_panel.tab.set(LOWER_PANEL_TAB_TIMELINE);
                                            },
                                            "Timeline"
                                        }
                                    }
                                    span {
                                        class: if has_active_job {
                                            "lower-panel-badge is-running"
                                        } else {
                                            "lower-panel-badge"
                                        },
                                        if has_active_job { "Running" } else { "Idle" }
                                    }
                                }
                                div { class: "lower-panel-actions",
                                    button {
                                        id: "lower_panel.close",
                                        class: "icon-btn",
                                        title: "Collapse Lower Panel (Ctrl+J)",
                                        onclick: move |_| {
                                            lower_panel.open.set(false);
                                            lower_panel.dismissed_job.set(active_job_key);
                                        },
                                        "×"
                                    }
                                }
                            }
                            div { class: "lower-panel-body",
                                match active_lower_tab {
                                    LOWER_PANEL_TAB_CONVERGENCE => rsx! {
                                        if lp_snap.has_fea_results || lp_snap.fea_solving {
                                            div { class: "lower-panel-row",
                                                span { class: "lower-panel-row-label", "Solver Status" }
                                                span { class: "lower-panel-row-detail mono",
                                                    "{lp_snap.fea_solver_status}"
                                                }
                                                if let Some(elems) = lp_snap.fea_element_count {
                                                    span { class: "lower-panel-row-detail mono",
                                                        style: "flex: 0 0 auto;",
                                                        if let Some(nodes) = lp_snap.fea_node_count {
                                                            "{elems} {lp_snap.fea_order_label} · {nodes} nodes"
                                                        } else {
                                                            "{elems} {lp_snap.fea_order_label}"
                                                        }
                                                    }
                                                }
                                            }
                                            div { class: "lower-panel-row",
                                                span { class: "lower-panel-row-label", "||ΣF+ΣR||" }
                                                span { class: "lower-panel-row-detail mono",
                                                    if let Some(res_n) = lp_snap.fea_force_residual_n {
                                                        "{res_n:.2e} N"
                                                    } else {
                                                        "—"
                                                    }
                                                }
                                                span { class: "lower-panel-row-label", "||ΣM_app+ΣM_react||" }
                                                span { class: "lower-panel-row-detail mono",
                                                    if let Some(res_m) = lp_snap.fea_moment_residual_nm {
                                                        "{res_m:.2e} N·m"
                                                    } else {
                                                        "—"
                                                    }
                                                }
                                            }
                                            div { class: "lower-panel-row",
                                                span { class: "lower-panel-row-label", "Peak VM" }
                                                span { class: "lower-panel-row-detail mono",
                                                    if let Some(vm) = lp_snap.fea_peak_vm_mpa {
                                                        "{vm:.2} MPa"
                                                    } else {
                                                        "—"
                                                    }
                                                }
                                                span { class: "lower-panel-row-label", "Min FOS" }
                                                span { class: "lower-panel-row-detail mono",
                                                    if let Some(fos) = lp_snap.fea_min_fos {
                                                        "{fos:.2}"
                                                    } else {
                                                        "—"
                                                    }
                                                }
                                            }
                                        } else {
                                            div { class: "lower-panel-empty",
                                                "No FEA convergence results yet. Run a Simulation study to inspect equilibrium residuals."
                                            }
                                        }
                                    },
                                    LOWER_PANEL_TAB_TIMELINE => rsx! {
                                        if workspace == WorkspaceMode::Motion {
                                            if lp_snap.motion_has_result {
                                                div {
                                                    class: "lower-panel-row",
                                                    style: "gap: 6px;",
                                                    button {
                                                        id: "lower_panel.timeline.play",
                                                        class: "primary-btn",
                                                        onclick: move |_| {
                                                            let mut app = state.write();
                                                            let _ = app.dispatch_human_action(
                                                                &calibr_axp::StudioAction::MotionTogglePlay,
                                                            );
                                                            sync_bridge(&bridge.read(), &app);
                                                            live_timeline_play.reset_from_state(&app);
                                                        },
                                                        if lp_snap.motion_playing { "Pause" } else { "Play" }
                                                    }
                                                    button {
                                                        id: "lower_panel.timeline.step_back",
                                                        class: "secondary-btn",
                                                        disabled: lp_snap.motion_step == 0,
                                                        title: "Step back one frame",
                                                        onclick: move |_| {
                                                            let mut app = state.write();
                                                            app.motion.playing = false;
                                                            let _ = app.dispatch_human_action(
                                                                &calibr_axp::StudioAction::MotionScrub {
                                                                    step: timeline_prev_step,
                                                                },
                                                            );
                                                            sync_bridge(&bridge.read(), &app);
                                                            live_timeline_prev.reset_from_state(&app);
                                                        },
                                                        "Prev"
                                                    }
                                                    button {
                                                        id: "lower_panel.timeline.step_forward",
                                                        class: "secondary-btn",
                                                        disabled: lp_snap.motion_step >= lp_snap.motion_max_step,
                                                        title: "Step forward one frame",
                                                        onclick: move |_| {
                                                            let mut app = state.write();
                                                            app.motion.playing = false;
                                                            let _ = app.dispatch_human_action(
                                                                &calibr_axp::StudioAction::MotionScrub {
                                                                    step: timeline_next_step,
                                                                },
                                                            );
                                                            sync_bridge(&bridge.read(), &app);
                                                            live_timeline_next.reset_from_state(&app);
                                                        },
                                                        "Next"
                                                    }
                                                    button {
                                                        id: "lower_panel.timeline.reset",
                                                        class: "secondary-btn",
                                                        onclick: move |_| {
                                                            let mut app = state.write();
                                                            let _ = app.dispatch_human_action(
                                                                &calibr_axp::StudioAction::MotionReset,
                                                            );
                                                            sync_bridge(&bridge.read(), &app);
                                                            live_timeline_reset.reset_from_state(&app);
                                                        },
                                                        "Reset"
                                                    }
                                                    span {
                                                        class: "lower-panel-row-detail mono",
                                                        style: "text-align: right;",
                                                        "{lp_snap.motion_cur_time_s:.3} s / {lp_snap.motion_duration_s:.2} s · Frame {lp_snap.motion_step}/{lp_snap.motion_max_step}"
                                                    }
                                                }
                                                NumericSlider {
                                                    id: "lower_panel.timeline.slider".to_owned(),
                                                    label: "Frame".to_owned(),
                                                    value: lp_snap.motion_step as f64,
                                                    min: 0.0,
                                                    max: lp_snap.motion_max_step.max(1) as f64,
                                                    step: 1.0,
                                                    unit: "",
                                                    disabled: lp_snap.motion_max_step == 0,
                                                    on_preview: move |v: f64| {
                                                        if v.is_finite() {
                                                            let mut app = state.write();
                                                            app.motion.playing = false;
                                                            let _ = app.scrub_motion_step(
                                                                v.round().max(0.0) as usize,
                                                            );
                                                            sync_bridge(&bridge.read(), &app);
                                                            live_timeline_preview.reset_from_state(&app);
                                                        }
                                                    },
                                                    on_commit: move |v: f64| {
                                                        if v.is_finite() {
                                                            let mut app = state.write();
                                                            let _ = app.dispatch_human_action(
                                                                &calibr_axp::StudioAction::MotionScrub {
                                                                    step: v.round().max(0.0) as usize,
                                                                },
                                                            );
                                                            sync_bridge(&bridge.read(), &app);
                                                            live_timeline_commit.reset_from_state(&app);
                                                        }
                                                    },
                                                }
                                            } else {
                                                div { class: "lower-panel-empty",
                                                    "No recorded Motion trajectory. Click Run Motion in the Motion workbench to scrub playback."
                                                }
                                            }
                                        } else {
                                            div { class: "lower-panel-empty",
                                                "Switch to the Motion workspace to use the interactive playback timeline."
                                            }
                                        }
                                    },
                                    _ => rsx! {
                                        if lp_snap.fea_solving {
                                            div { class: "lower-panel-row",
                                                span { class: "lower-panel-row-label", "FEA Solver" }
                                                span { class: "lower-panel-row-detail mono",
                                                    "{lp_snap.fea_study_label} ({lp_snap.fea_order_label}) — solving in background"
                                                }
                                                if let Some(cancel_flag) = lp_snap.fea_cancel.clone() {
                                                    button {
                                                        id: "lower_panel.cancel_fea",
                                                        class: "btn secondary-btn",
                                                        onclick: move |_| {
                                                            cancel_flag.store(
                                                                true,
                                                                std::sync::atomic::Ordering::Relaxed,
                                                            );
                                                        },
                                                        "Cancel"
                                                    }
                                                }
                                            }
                                        }
                                        if lp_snap.import_running {
                                            div { class: "lower-panel-row",
                                                span { class: "lower-panel-row-label", "File Import" }
                                                span { class: "lower-panel-row-detail",
                                                    "Parsing and healing CAD geometry in background"
                                                }
                                            }
                                        }
                                        div { class: "lower-panel-row",
                                            span { class: "lower-panel-row-label", "Model Kernel" }
                                            span { class: "lower-panel-row-detail mono", "{lp_snap.regen_summary}" }
                                        }
                                        if lp_snap.has_fea_results {
                                            div { class: "lower-panel-row",
                                                span { class: "lower-panel-row-label", "Last Solve" }
                                                span { class: "lower-panel-row-detail mono",
                                                    {
                                                        let mut parts = vec![lp_snap.fea_solver_status.clone()];
                                                        if let Some(elems) = lp_snap.fea_element_count {
                                                            parts.push(format!("{elems} {}", lp_snap.fea_order_label));
                                                        }
                                                        if let Some(vm) = lp_snap.fea_peak_vm_mpa {
                                                            parts.push(format!("Peak VM {vm:.2} MPa"));
                                                        }
                                                        if let Some(fos) = lp_snap.fea_min_fos {
                                                            parts.push(format!("Min FOS {fos:.2}"));
                                                        }
                                                        parts.join(" · ")
                                                    }
                                                }
                                            }
                                        }
                                        if !has_active_job && !lp_snap.has_fea_results {
                                            div { class: "lower-panel-empty",
                                                "No active background jobs. Press Ctrl+J to toggle this panel."
                                            }
                                        }
                                    },
                                }
                            }
                        }
                    }
                }
                if right_open {
                    div {
                        id: "dock.resize.right",
                        class: "{right_handle_cls}",
                        tabindex: "0",
                        title: "Drag to resize Inspector (double-click to reset)",
                        onmounted: move |evt| {
                            register_mounted_node(
                                mounted_nodes,
                                state,
                                "dock.resize.right",
                                evt.data(),
                            );
                        },
                        onmousedown: move |evt| {
                            evt.stop_propagation();
                            let w = resolve_body_window_width(
                                &state.peek(),
                                win_right_down.as_ref(),
                                *body_width.read(),
                            );
                            drag_window_w.set(w);
                            state.write().active_dock_resize =
                                Some(DockResizeTarget::RightInspector);
                        },
                        ondoubleclick: move |evt| {
                            evt.stop_propagation();
                            drag_window_w.set(0.0);
                            let mut app = state.write();
                            app.active_dock_resize = None;
                            app.reset_dock_width(DockResizeTarget::RightInspector);
                            sync_bridge(&bridge.read(), &app);
                            live_right_dbl.reset_from_state(&app);
                        },
                        onkeydown: move |evt: KeyboardEvent| {
                            let w = resolve_body_window_width(
                                &state.peek(),
                                win_right_key.as_ref(),
                                *body_width.read(),
                            );
                            handle_dock_resize_keydown(
                                &evt,
                                DockResizeTarget::RightInspector,
                                w,
                                state,
                                bridge,
                                &live_right_key,
                            );
                        },
                    }
                    Inspector {}
                }
            }
            if !zen_mode {
                StatusBar {}
            }
            AppModals {}
            ShellOverlayPortal {}
            if show_start_hub {
                StartHub {}
            } else if let Some(tut) = active_tutorial {
                {
                    let step_num = tut.current_step + 1;
                    let total = tut.steps.len();
                    let active_step = tut.current_step_ref().cloned();
                    let step_text = active_step
                        .as_ref()
                        .map(|s| {
                            if s.title.is_empty() {
                                s.narration.clone()
                            } else {
                                format!("{}: {}", s.title, s.narration)
                            }
                        })
                        .unwrap_or_default();
                    let has_action = active_step.as_ref().is_some_and(|s| s.action.is_some());
                    let is_last = step_num >= total;
                    rsx! {
                        if let Some((target_id, [rx, ry, rw, rh])) = spotlight_target {
                            div {
                                id: "tutorial.spotlight",
                                class: "tutorial-spotlight-ring",
                                "data-target": "{target_id}",
                                style: "position: fixed; left: {rx}px; top: {ry}px; width: {rw}px; height: {rh}px; pointer-events: none; border: 2px solid #38bdf8; border-radius: 6px; box-sizing: border-box; z-index: 950;",
                            }
                        }
                        div { class: "tutorial-hud-wrap",
                            div { class: "tutorial-hud",
                                span { class: "start-hub-progress-badge", "{tut.title} · {step_num}/{total}" }
                                span { class: "tutorial-hud-text", "{step_text}" }
                                if has_action {
                                    button {
                                        id: "tutorial.show_me",
                                        class: "secondary-btn",
                                        onmounted: move |evt| {
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "tutorial.show_me",
                                                evt.data(),
                                            );
                                        },
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            let _ = app.dispatch_human_action(
                                                &calibr_axp::StudioAction::TutorialShowMe,
                                            );
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                        "Show Me"
                                    }
                                }
                                button {
                                    id: "tutorial.advance",
                                    class: "primary-btn",
                                    onmounted: move |evt| {
                                        register_mounted_node(
                                            mounted_nodes,
                                            state,
                                            "tutorial.advance",
                                            evt.data(),
                                        );
                                    },
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        let _ = app.dispatch_human_action(
                                            &calibr_axp::StudioAction::TutorialAdvance,
                                        );
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    if is_last { "Finish" } else { "Next Step" }
                                }
                                button {
                                    id: "tutorial.dismiss",
                                    class: "icon-btn",
                                    title: "Close Tutorial",
                                    onmounted: move |evt| {
                                        register_mounted_node(
                                            mounted_nodes,
                                            state,
                                            "tutorial.dismiss",
                                            evt.data(),
                                        );
                                    },
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        let _ = app.dispatch_human_action(
                                            &calibr_axp::StudioAction::TutorialDismiss,
                                        );
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "×"
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn monitor_to_rect(m: &MonitorHandle) -> Option<MonitorRect> {
    let scale = m.scale_factor();
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let phys_size = m.current_video_mode()?.size();
    let phys_pos = m.position().unwrap_or_default();
    Some(MonitorRect {
        x: phys_pos.x,
        y: phys_pos.y,
        width: phys_size.width,
        height: phys_size.height,
        scale_factor: scale,
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn read_window_pos_and_logical_size(win: &dyn Window) -> (Option<(i32, i32)>, (u32, u32)) {
    let scale = sanitize_scale(win.scale_factor());
    let pos = win.outer_position().ok().map(|p| (p.x, p.y));
    let sz = win.surface_size();
    let size = (
        (f64::from(sz.width) / scale).round() as u32,
        (f64::from(sz.height) / scale).round() as u32,
    );
    (pos, size)
}

#[cfg(not(target_arch = "wasm32"))]
fn capture_window_geometry(
    win: &dyn Window,
    prev: Option<WindowGeometry>,
) -> Option<WindowGeometry> {
    let (pos, size) = read_window_pos_and_logical_size(win);
    let maximized = win.is_maximized();
    let minimized = win.is_minimized().unwrap_or(false);
    update_window_geometry_from_state(prev, pos, size, maximized, minimized)
}

/// Headless-safe global keyboard shortcut listener mounted only when a native `winit::Window` exists.
#[component]
fn GlobalShortcutsHost() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let viewport_live = try_consume_context::<ViewportLiveSlice>();
    let mut overlay_portal = use_context::<Signal<OverlayPortalState>>();
    let mut vp_focus = use_context::<Signal<Option<ViewportInputFocus>>>();
    let lower_panel_toggle = try_consume_context::<LowerPanelOpenSignal>();
    let prefs_open = try_consume_context::<PreferencesOpenSignal>();
    let mut modifiers = use_signal(ModifiersState::empty);
    let window_ctx = try_consume_context::<Arc<dyn Window>>();
    #[cfg(not(target_arch = "wasm32"))]
    let pending_window_geom = use_hook(|| Rc::new(std::cell::Cell::new(None::<WindowGeometry>)));
    #[cfg(not(target_arch = "wasm32"))]
    let window_save_gen = use_hook(|| Rc::new(std::cell::Cell::new(0_u64)));

    #[cfg(not(target_arch = "wasm32"))]
    {
        let win_for_init = window_ctx.clone();
        let pending_for_init = pending_window_geom.clone();
        use_hook(move || {
            if let Some(win) = &win_for_init {
                if state.peek().copilot.settings.studio.theme == ThemePreference::System
                    && let Some(os_theme) = win.theme()
                {
                    let mode = winit_theme_to_mode(os_theme);
                    state.write().apply_resolved_theme(mode);
                    sync_bridge(&bridge.read(), &state.peek());
                }
                let scale = win.scale_factor() as f32;
                if scale.is_finite() && scale > 0.0 {
                    state.write().dpi_scale = scale;
                }
                let (automation_enabled, saved) = {
                    let app = state.read();
                    (app.automation_enabled, app.copilot.settings.studio.window)
                };
                if automation_enabled {
                    let app = state.read();
                    let pos = win.outer_position().map_or((0, 0), |p| (p.x, p.y));
                    let sz = win.surface_size();
                    let geom = calibr_axp::WindowGeometry {
                        x: pos.0,
                        y: pos.1,
                        w: sz.width.max(1),
                        h: sz.height.max(1),
                        scale: win.scale_factor() as f32,
                    };
                    crate::automation::sync_automation_snapshots(&app, Some(geom));
                } else {
                    let monitors: Vec<MonitorRect> = win
                        .available_monitors()
                        .filter_map(|m| monitor_to_rect(&m))
                        .collect();
                    let active = win
                        .current_monitor()
                        .or_else(|| win.primary_monitor())
                        .and_then(|m| monitor_to_rect(&m));
                    let target = resolve_startup_window_geometry(saved, &monitors, active);
                    pending_for_init.set(Some(target));
                    state.write().copilot.settings.studio.window = Some(target);
                    if !target.maximized && win.is_maximized() {
                        win.set_maximized(false);
                    }
                    let (_, cur_size) = read_window_pos_and_logical_size(win.as_ref());
                    if !win.is_maximized()
                        && (cur_size.0.abs_diff(target.width) > 1
                            || cur_size.1.abs_diff(target.height) > 1)
                    {
                        let _ = win.request_surface_size(Size::Logical(LogicalSize::new(
                            f64::from(target.width),
                            f64::from(target.height),
                        )));
                    }
                    if let (Some(x), Some(y)) = (target.x, target.y)
                        && !target.maximized
                    {
                        win.set_outer_position(Position::Physical(PhysicalPosition::new(x, y)));
                    }
                    if target.maximized && !win.is_maximized() {
                        win.set_maximized(true);
                    }
                }
            }
        });
    }

    let win_for_events = window_ctx;
    dioxus_native::use_window_event(move |event, target| {
        if state.peek().pending_window_exit {
            #[cfg(not(target_arch = "wasm32"))]
            if !state.peek().automation_enabled
                && let Some(win) = &win_for_events
            {
                let next = capture_window_geometry(win.as_ref(), pending_window_geom.get());
                pending_window_geom.set(next);
                state.write().copilot.settings.studio.window = next;
                state.peek().save_settings_if_interactive();
            }
            target.exit();
            return;
        }
        match event {
            WindowEvent::Moved(_)
            | WindowEvent::SurfaceResized(_)
            | WindowEvent::ScaleFactorChanged { .. } =>
            {
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(win) = &win_for_events {
                    let scale = win.scale_factor() as f32;
                    if scale.is_finite()
                        && scale > 0.0
                        && (state.peek().dpi_scale - scale).abs() > 1e-4
                    {
                        state.write().dpi_scale = scale;
                    }
                    let automation_enabled = state.peek().automation_enabled;
                    if automation_enabled {
                        let app = state.peek();
                        let pos = win.outer_position().map_or((0, 0), |p| (p.x, p.y));
                        let sz = win.surface_size();
                        let geom = calibr_axp::WindowGeometry {
                            x: pos.0,
                            y: pos.1,
                            w: sz.width.max(1),
                            h: sz.height.max(1),
                            scale: win.scale_factor() as f32,
                        };
                        crate::automation::sync_automation_snapshots(&app, Some(geom));
                    } else {
                        let prev = pending_window_geom.get();
                        let next = capture_window_geometry(win.as_ref(), prev);
                        if next != prev {
                            pending_window_geom.set(next);
                            let next_gen = window_save_gen.get().wrapping_add(1);
                            window_save_gen.set(next_gen);
                            if let Ok(rt) = crate::state::shared_axp_tokio_rt() {
                                let (tx, rx) = tokio::sync::oneshot::channel::<()>();
                                rt.spawn(async move {
                                    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                                    let _ = tx.send(());
                                });
                                let save_gen_ref = window_save_gen.clone();
                                let pending_ref = pending_window_geom.clone();
                                dioxus_native::prelude::spawn(async move {
                                    if rx.await.is_ok()
                                        && save_gen_ref.get() == next_gen
                                        && !state.peek().automation_enabled
                                    {
                                        state.write().copilot.settings.studio.window =
                                            pending_ref.get();
                                        state.peek().save_settings_if_interactive();
                                    }
                                });
                            }
                        }
                    }
                }
            }
            WindowEvent::ThemeChanged(winit_theme) => {
                #[cfg(not(target_arch = "wasm32"))]
                if state.peek().copilot.settings.studio.theme == ThemePreference::System {
                    let mode = winit_theme_to_mode(*winit_theme);
                    state.write().apply_resolved_theme(mode);
                    sync_bridge(&bridge.read(), &state.peek());
                }
                #[cfg(target_arch = "wasm32")]
                let _ = winit_theme;
            }
            WindowEvent::ModifiersChanged(mods) => {
                modifiers.set(mods.state());
            }
            WindowEvent::Focused(false) => {
                if state.peek().active_dock_resize.is_some() {
                    state.write().active_dock_resize = None;
                }
            }
            WindowEvent::DragEntered { .. } => {
                if state.read().hovered_file.is_none() {
                    state.write().hovered_file = Some(std::path::PathBuf::from(
                        "Drop CAD file (.calibr / .step / .igs / .fcstd / .3dm / .f3d / .f3z / .stl / .3mf / .glb / .dxf / .svg / .kicad_pcb)",
                    ));
                }
            }
            WindowEvent::DragLeft { .. } => {
                state.write().hovered_file = None;
            }
            WindowEvent::DragDropped { .. } => {
                let dropped = state.write().hovered_file.take();
                if let Some(path) = dropped
                    && path.is_file()
                {
                    dispatch_open_file(state, bridge, path, false, "Drop import failed: ");
                } else if has_native_file_dialog() {
                    if let Some(path) = open_file_dialog(None) {
                        dispatch_open_file(state, bridge, path, false, "Drop import failed: ");
                    }
                } else {
                    let mut app = state.write();
                    let default_path = app.doc_title.clone();
                    app.file_prompt = Some(FilePromptState {
                        mode: FilePromptMode::Open,
                        path_input: default_path,
                    });
                }
            }
            WindowEvent::CloseRequested => {
                let has_dirty = state.read().has_any_dirty_tab();
                if has_dirty {
                    let mut app = state.write();
                    app.dirty_close_prompt = true;
                    app.pending_close_action = Some(crate::state::PendingCloseAction::ExitWindow);
                } else {
                    #[cfg(not(target_arch = "wasm32"))]
                    if !state.peek().automation_enabled
                        && let Some(win) = &win_for_events
                    {
                        let next = capture_window_geometry(win.as_ref(), pending_window_geom.get());
                        pending_window_geom.set(next);
                        state.write().copilot.settings.studio.window = next;
                        state.peek().save_settings_if_interactive();
                    }
                    target.exit();
                }
            }
            WindowEvent::KeyboardInput {
                event: key_event, ..
            } => {
                if key_event.state != ElementState::Pressed || key_event.repeat {
                    return;
                }
                let mods = *modifiers.read();
                let ctrl = mods.control_key() || mods.meta_key();
                let alt = mods.alt_key();
                let shift = mods.shift_key();
                let (input_focused, has_blocking_modal, palette_open) = {
                    let app = state.read();
                    let palette_open = app.command_palette.is_some();
                    let modal = app.show_start_hub
                        || app.dirty_close_prompt
                        || app.file_prompt.is_some()
                        || app.material_library_modal.open
                        || app.design_table_modal.open
                        || app.cascade_dialog.is_some()
                        || app.startup_modal
                        || matches!(
                            app.inspector,
                            crate::state::InspectorPanel::ExportModal { .. }
                        )
                        || palette_open;
                    (app.text_input_focused, modal, palette_open)
                };

                match &key_event.logical_key {
                    Key::Named(NamedKey::Escape) => {
                        if overlay_portal.read().is_open() {
                            overlay_portal.write().close();
                            if state.peek().text_input_focused
                                || state.peek().open_popover_id.is_some()
                            {
                                let mut app = state.write();
                                app.text_input_focused = false;
                                app.open_popover_id = None;
                            }
                            return;
                        }
                        if let Some(mut prefs) = prefs_open
                            && *prefs.0.read()
                        {
                            prefs.0.set(false);
                            return;
                        }
                        let mut app = state.write();
                        let has_transient_popup = app.active_gizmo_drag.is_some()
                            || app.command_palette.is_some()
                            || app.context_menu.is_some()
                            || app.dim_hud.is_some()
                            || app.file_prompt.is_some()
                            || app.dirty_close_prompt
                            || app.material_library_modal.open
                            || app.design_table_modal.open
                            || app.cascade_dialog.is_some()
                            || matches!(
                                app.inspector,
                                crate::state::InspectorPanel::ExportModal { .. }
                            )
                            || app.show_start_hub;
                        if has_transient_popup || !app.cancel_sketch_draw_or_tool() {
                            app.dismiss_overlays();
                        }
                        if !app.text_input_focused {
                            vp_focus.set(None);
                        }
                        sync_bridge(&bridge.read(), &app);
                        if let Some(ref slice) = viewport_live {
                            slice.reset_from_state(&app);
                        }
                    }
                    Key::Named(NamedKey::Delete | NamedKey::Backspace)
                        if !input_focused && !has_blocking_modal =>
                    {
                        let mut app = state.write();
                        if app.in_sketch_session() && app.delete_selected_sketch_items() {
                            sync_bridge(&bridge.read(), &app);
                            if let Some(ref slice) = viewport_live {
                                slice.reset_from_state(&app);
                            }
                        }
                    }
                    Key::Named(NamedKey::ArrowUp) if overlay_portal.read().is_open() => {
                        overlay_portal.write().move_highlight(-1);
                    }
                    Key::Named(NamedKey::ArrowDown) if overlay_portal.read().is_open() => {
                        overlay_portal.write().move_highlight(1);
                    }
                    Key::Named(NamedKey::Tab) if !has_blocking_modal => {
                        let cur_focus = *vp_focus.read();
                        if (!input_focused && cur_focus.is_none())
                            || cur_focus == Some(ViewportInputFocus::DimHud)
                        {
                            let mut app = state.write();
                            if let Some(ref mut hud) = app.dim_hud
                                && !hud.fields.is_empty()
                            {
                                let len = hud.fields.len();
                                hud.active_idx = if shift {
                                    (hud.active_idx + len - 1) % len
                                } else {
                                    (hud.active_idx + 1) % len
                                };
                            }
                        }
                    }
                    Key::Named(NamedKey::Enter) => {
                        if overlay_portal.read().is_open() {
                            if state.peek().text_input_focused
                                || state.peek().open_popover_id.is_some()
                            {
                                let mut app = state.write();
                                app.text_input_focused = false;
                                app.open_popover_id = None;
                            }
                            let taken = overlay_portal.write().take_selection(None);
                            if let Some((val, cb)) = taken
                                && let Some(cb) = cb
                            {
                                cb.call(val);
                            }
                            return;
                        }
                        let cur_focus = *vp_focus.read();
                        let top_palette_cmd = if !input_focused
                            || cur_focus == Some(ViewportInputFocus::PaletteQuery)
                        {
                            state
                                .read()
                                .command_palette
                                .as_ref()
                                .and_then(|(_, items)| {
                                    items.first().map(|(label, _, _)| label.clone())
                                })
                        } else {
                            None
                        };
                        if let Some(cmd_label) = top_palette_cmd {
                            let mut app = state.write();
                            if let Err(err) = app.execute_palette_command(&cmd_label) {
                                app.toast = Some((true, format!("{err}")));
                            }
                            app.text_input_focused = false;
                            vp_focus.set(None);
                            sync_bridge(&bridge.read(), &app);
                        } else if !has_blocking_modal
                            && state.read().dim_hud.is_some()
                            && (!input_focused || cur_focus == Some(ViewportInputFocus::DimHud))
                        {
                            let mut app = state.write();
                            app.commit_dim_hud();
                            app.text_input_focused = false;
                            vp_focus.set(None);
                            sync_bridge(&bridge.read(), &app);
                        } else if !has_blocking_modal
                            && (!input_focused
                                || cur_focus == Some(ViewportInputFocus::DraftingCommand))
                            && state.read().is_drafting_bar_visible()
                            && !state.read().drafting_command_input.trim().is_empty()
                        {
                            let mut app = state.write();
                            let raw = app.drafting_command_input.clone();
                            if let Err(err) = app.dispatch_drafting_command(&raw) {
                                app.toast = Some((true, format!("{err}")));
                            }
                            sync_bridge(&bridge.read(), &app);
                        }
                    }
                    Key::Character(ch)
                        if !input_focused
                            && !has_blocking_modal
                            && ctrl
                            && !shift
                            && ch.eq_ignore_ascii_case("z") =>
                    {
                        let mut app = state.write();
                        if let Err(err) = app.undo() {
                            app.toast = Some((true, format!("Undo failed: {err}")));
                        }
                        sync_bridge(&bridge.read(), &app);
                        if let Some(ref slice) = viewport_live {
                            slice.reset_from_state(&app);
                        }
                    }
                    Key::Character(ch)
                        if !input_focused
                            && !has_blocking_modal
                            && ((ctrl && ch.eq_ignore_ascii_case("y"))
                                || (ctrl && shift && ch.eq_ignore_ascii_case("z"))) =>
                    {
                        let mut app = state.write();
                        if let Err(err) = app.redo() {
                            app.toast = Some((true, format!("Redo failed: {err}")));
                        }
                        sync_bridge(&bridge.read(), &app);
                        if let Some(ref slice) = viewport_live {
                            slice.reset_from_state(&app);
                        }
                    }
                    Key::Character(ch) if !has_blocking_modal && ctrl && ch == "1" => {
                        let mut app = state.write();
                        app.toggle_feature_inspector();
                        sync_bridge(&bridge.read(), &app);
                    }
                    Key::Character(ch)
                        if !has_blocking_modal && ctrl && ch.eq_ignore_ascii_case("o") =>
                    {
                        trigger_open_file(state, bridge);
                    }
                    Key::Character(ch)
                        if !has_blocking_modal && ctrl && !shift && !alt && ch == "," =>
                    {
                        if let Some(mut prefs) = prefs_open {
                            let next = !*prefs.0.read();
                            prefs.0.set(next);
                        }
                    }
                    Key::Character(ch)
                        if !has_blocking_modal
                            && ctrl
                            && !shift
                            && !alt
                            && ch.eq_ignore_ascii_case("n") =>
                    {
                        trigger_new_document_tab(state, bridge, viewport_live.as_ref());
                    }
                    Key::Character(ch)
                        if !has_blocking_modal
                            && ctrl
                            && !shift
                            && !alt
                            && ch.eq_ignore_ascii_case("s") =>
                    {
                        trigger_save_document(
                            state,
                            bridge,
                            viewport_live.as_ref(),
                            win_for_events.as_ref(),
                            false,
                        );
                    }
                    Key::Character(ch)
                        if !has_blocking_modal
                            && ctrl
                            && shift
                            && !alt
                            && ch.eq_ignore_ascii_case("s") =>
                    {
                        trigger_save_document(
                            state,
                            bridge,
                            viewport_live.as_ref(),
                            win_for_events.as_ref(),
                            true,
                        );
                    }
                    Key::Character(ch)
                        if !has_blocking_modal
                            && ctrl
                            && !shift
                            && !alt
                            && ch.eq_ignore_ascii_case("i") =>
                    {
                        trigger_import_file(state, bridge);
                    }
                    Key::Character(ch)
                        if !has_blocking_modal
                            && ctrl
                            && !shift
                            && !alt
                            && ch.eq_ignore_ascii_case("w") =>
                    {
                        trigger_close_document_tab(state, bridge, viewport_live.as_ref(), None);
                    }
                    Key::Character(ch)
                        if !has_blocking_modal && ctrl && shift && ch.eq_ignore_ascii_case("e") =>
                    {
                        state.write().open_export_modal();
                    }
                    Key::Named(NamedKey::F3) if !input_focused && !has_blocking_modal => {
                        state.write().toggle_osnap();
                    }
                    Key::Named(NamedKey::F8) if !input_focused && !has_blocking_modal => {
                        state.write().toggle_ortho();
                    }
                    Key::Character(ch)
                        if !has_blocking_modal
                            && ctrl
                            && !shift
                            && ch.eq_ignore_ascii_case("g") =>
                    {
                        let mut app = state.write();
                        if let Err(err) = app.group_maker_selection() {
                            app.toast = Some((true, format!("Group failed: {err}")));
                        }
                        sync_bridge(&bridge.read(), &app);
                    }
                    Key::Character(ch)
                        if !has_blocking_modal && ctrl && shift && ch.eq_ignore_ascii_case("a") =>
                    {
                        let mut app = state.write();
                        app.toggle_copilot();
                        app.assistant_save_popup_geometry();
                    }
                    Key::Character(ch)
                        if (!has_blocking_modal || palette_open)
                            && ctrl
                            && ch.eq_ignore_ascii_case("k") =>
                    {
                        state.write().toggle_command_palette();
                    }
                    Key::Character(ch)
                        if !has_blocking_modal
                            && ctrl
                            && !shift
                            && ch.eq_ignore_ascii_case("j") =>
                    {
                        if let Some(mut lp) = lower_panel_toggle {
                            let job_key = active_background_job_key(&state.peek());
                            lp.toggle_for_job(job_key);
                        }
                    }
                    Key::Character(ch)
                        if !ctrl
                            && !alt
                            && !input_focused
                            && !has_blocking_modal
                            && ch.eq_ignore_ascii_case("o") =>
                    {
                        let mut app = state.write();
                        if app.active_profile == WorkspaceProfile::Direct {
                            app.active_tool = Some(CadIcon::OffsetFace);
                            app.start_direct_edit();
                            sync_bridge(&bridge.read(), &app);
                        }
                    }
                    Key::Character(ch)
                        if !ctrl
                            && !alt
                            && !input_focused
                            && !has_blocking_modal
                            && matches!(
                                ch.as_bytes(),
                                [b'e'
                                    | b'E'
                                    | b'b'
                                    | b'B'
                                    | b'f'
                                    | b'F'
                                    | b'c'
                                    | b'C'
                                    | b'q'
                                    | b'Q'
                                    | b'x'
                                    | b'X'
                                    | b'k'
                                    | b'K']
                            ) =>
                    {
                        let mut app = state.write();
                        if let Some((label, icon)) =
                            match_toolbar_shortcut(ch.as_str(), app.active_profile)
                        {
                            if let Err(err) = execute_toolbar_action(&mut app, label, icon) {
                                app.toast = Some((true, format!("{err}")));
                            }
                            sync_bridge(&bridge.read(), &app);
                        }
                    }
                    Key::Character(ch)
                        if !ctrl
                            && !input_focused
                            && !has_blocking_modal
                            && ch.eq_ignore_ascii_case("h") =>
                    {
                        let mut app = state.write();
                        if app.active_profile == WorkspaceProfile::Maker {
                            if let Err(err) = app.toggle_active_body_hole_role() {
                                app.toast = Some((true, format!("Role toggle failed: {err}")));
                            }
                            sync_bridge(&bridge.read(), &app);
                        }
                    }
                    Key::Character(ch)
                        if !ctrl
                            && !input_focused
                            && !has_blocking_modal
                            && ch.eq_ignore_ascii_case("d") =>
                    {
                        let mut app = state.write();
                        if app.active_profile == WorkspaceProfile::Maker {
                            if let Err(err) = app.drop_to_workplane() {
                                app.toast = Some((true, format!("Drop failed: {err}")));
                            }
                            sync_bridge(&bridge.read(), &app);
                        } else {
                            app.open_dim_hud();
                        }
                    }
                    Key::Character(ch)
                        if !ctrl
                            && !input_focused
                            && !has_blocking_modal
                            && ch.eq_ignore_ascii_case("n") =>
                    {
                        state.write().open_dim_hud();
                    }
                    Key::Character(ch)
                        if !ctrl
                            && !input_focused
                            && !has_blocking_modal
                            && ch.eq_ignore_ascii_case("z") =>
                    {
                        let mut app = state.write();
                        app.toggle_zen_mode();
                        sync_bridge(&bridge.read(), &app);
                        if let Some(ref slice) = viewport_live {
                            slice.reset_from_state(&app);
                        }
                    }
                    Key::Character(ch)
                        if !ctrl && !input_focused && !has_blocking_modal && ch.len() == 1 =>
                    {
                        if let Some(byte) = ch.bytes().next()
                            && (b'1'..=b'9').contains(&byte)
                            && let Some(mode) = WorkspaceMode::from_digit(byte - b'0')
                        {
                            let mut app = state.write();
                            app.set_workspace(mode);
                            sync_bridge(&bridge.read(), &app);
                            if let Some(ref slice) = viewport_live {
                                slice.reset_from_state(&app);
                            }
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    });

    rsx! {}
}

const fn winit_theme_to_mode(theme: WinitTheme) -> ThemeMode {
    match theme {
        WinitTheme::Light => ThemeMode::Light,
        WinitTheme::Dark => ThemeMode::Dark,
    }
}

fn match_toolbar_shortcut(ch: &str, profile: WorkspaceProfile) -> Option<(&'static str, CadIcon)> {
    match (ch.as_bytes(), profile) {
        ([b'e' | b'E'], WorkspaceProfile::Direct | WorkspaceProfile::Mcad) => {
            Some(("Extrude", CadIcon::Extrude))
        }
        ([b'b' | b'B'], WorkspaceProfile::Direct) => Some(("Bevel", CadIcon::Fillet)),
        ([b'f' | b'F'], WorkspaceProfile::Mcad) => Some(("Fillet", CadIcon::Fillet)),
        ([b'c' | b'C'], WorkspaceProfile::Direct | WorkspaceProfile::Mcad) => {
            Some(("Chamfer", CadIcon::Chamfer))
        }
        ([b'q' | b'Q'], WorkspaceProfile::Direct) => Some(("Boolean", CadIcon::CutExtrude)),
        ([b'x' | b'X'], WorkspaceProfile::Direct) => Some(("Delete + Heal", CadIcon::DeleteFace)),
        ([b'k' | b'K'], WorkspaceProfile::Direct) => Some(("Knife", CadIcon::Trim)),
        _ => None,
    }
}

fn resolve_body_window_width(
    state: &StudioState,
    window_ctx: Option<&Arc<dyn Window>>,
    measured_body_w: f64,
) -> f64 {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(win) = window_ctx {
        let (_, (win_w, _)) = read_window_pos_and_logical_size(win.as_ref());
        if win_w > 0 {
            return f64::from(win_w);
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = window_ctx;

    if measured_body_w.is_finite() && measured_body_w > 1.0 {
        return measured_body_w;
    }

    let metrics = compute_layout(state, 0, 0);
    let scale = if state.dpi_scale.is_finite() && state.dpi_scale > 0.0 {
        f64::from(state.dpi_scale)
    } else {
        1.0
    };
    (f64::from(metrics.left_dock_px)
        + (f64::from(state.viewport_size.0.max(1)) / scale)
        + f64::from(metrics.right_inspector_px))
    .max(1.0)
}

fn compute_body_dock_style(
    app: &StudioState,
    window_w: f64,
    left_open: bool,
    right_open: bool,
) -> String {
    if app.zen_mode {
        return String::new();
    }
    let has_custom_left = left_open && app.left_dock_width_px.is_some();
    let has_custom_right = right_open && app.right_inspector_width_px.is_some();
    if !has_custom_left && !has_custom_right {
        return String::new();
    }
    let win_w_u32 = if window_w.is_finite() && window_w > 1.0 {
        window_w.round() as u32
    } else {
        0
    };
    let mut style = String::new();
    if win_w_u32 > 0 {
        let metrics = compute_layout(app, win_w_u32, 1000);
        let (rail_base_px, base_left, base_right) = responsive_dock_widths(win_w_u32);
        let rail_px = scale_chrome_px(rail_base_px, app.ui_zoom_percent);
        let sidebar_px = metrics.left_dock_px.saturating_sub(rail_px);
        let right_px = metrics.right_inspector_px;
        let unshrunk_left = if left_open {
            scale_chrome_px(
                app.left_dock_width_px
                    .unwrap_or(base_left)
                    .clamp(LEFT_DOCK_MIN_PX, LEFT_DOCK_MAX_PX),
                app.ui_zoom_percent,
            )
        } else {
            0
        };
        let unshrunk_right = if right_open {
            scale_chrome_px(
                app.right_inspector_width_px
                    .unwrap_or(base_right)
                    .clamp(RIGHT_INSPECTOR_MIN_PX, RIGHT_INSPECTOR_MAX_PX),
                app.ui_zoom_percent,
            )
        } else {
            0
        };
        if left_open && (has_custom_left || sidebar_px < unshrunk_left) {
            let _ = std::fmt::Write::write_fmt(
                &mut style,
                format_args!("--left-dock-w: {sidebar_px}px; "),
            );
        }
        if right_open && (has_custom_right || right_px < unshrunk_right) {
            let _ = std::fmt::Write::write_fmt(
                &mut style,
                format_args!("--right-dock-w: {right_px}px; "),
            );
        }
    } else {
        if let Some(w) = app.left_dock_width_px
            && left_open
        {
            let scaled = scale_chrome_px(
                w.clamp(LEFT_DOCK_MIN_PX, LEFT_DOCK_MAX_PX),
                app.ui_zoom_percent,
            );
            let _ =
                std::fmt::Write::write_fmt(&mut style, format_args!("--left-dock-w: {scaled}px; "));
        }
        if let Some(w) = app.right_inspector_width_px
            && right_open
        {
            let scaled = scale_chrome_px(
                w.clamp(RIGHT_INSPECTOR_MIN_PX, RIGHT_INSPECTOR_MAX_PX),
                app.ui_zoom_percent,
            );
            let _ = std::fmt::Write::write_fmt(
                &mut style,
                format_args!("--right-dock-w: {scaled}px; "),
            );
        }
    }
    style
}

fn handle_dock_resize_keydown(
    evt: &KeyboardEvent,
    target: DockResizeTarget,
    window_w: f64,
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    viewport_live: &ViewportLiveSlice,
) {
    let delta: Option<i32> = match evt.key() {
        KbKey::Named(KbNamedKey::ArrowLeft) => match target {
            DockResizeTarget::LeftBrowser => Some(-16),
            DockResizeTarget::RightInspector => Some(16),
        },
        KbKey::Named(KbNamedKey::ArrowRight) => match target {
            DockResizeTarget::LeftBrowser => Some(16),
            DockResizeTarget::RightInspector => Some(-16),
        },
        KbKey::Named(KbNamedKey::Home) => {
            evt.prevent_default();
            evt.stop_propagation();
            let mut app = state.write();
            app.reset_dock_width(target);
            sync_bridge(&bridge.read(), &app);
            viewport_live.reset_from_state(&app);
            return;
        }
        _ => None,
    };
    let Some(step) = delta else {
        return;
    };
    evt.prevent_default();
    evt.stop_propagation();
    let win_w_u32 = window_w.round().max(1.0) as u32;
    let (_, base_left, base_right) = responsive_dock_widths(win_w_u32);
    let mut app = state.write();
    match target {
        DockResizeTarget::LeftBrowser => {
            let cur = app
                .left_dock_width_px
                .unwrap_or(base_left)
                .clamp(LEFT_DOCK_MIN_PX, LEFT_DOCK_MAX_PX);
            app.set_left_dock_width(cur.saturating_add_signed(step));
        }
        DockResizeTarget::RightInspector => {
            let cur = app
                .right_inspector_width_px
                .unwrap_or(base_right)
                .clamp(RIGHT_INSPECTOR_MIN_PX, RIGHT_INSPECTOR_MAX_PX);
            app.set_right_inspector_width(cur.saturating_add_signed(step));
        }
    }
    sync_bridge(&bridge.read(), &app);
    viewport_live.reset_from_state(&app);
}
