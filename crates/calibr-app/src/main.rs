//! Native desktop launcher binary for Calibr Studio (`calibr-app`), built on `dioxus-native`.

use std::sync::{Arc, OnceLock};

use calibr_app::document::blank_cst_document;
use calibr_app::settings::{
    ASSISTANT_WINDOW_MIN_HEIGHT, ASSISTANT_WINDOW_MIN_WIDTH, MAIN_WINDOW_DEFAULT_HEIGHT,
    MAIN_WINDOW_DEFAULT_WIDTH, MAIN_WINDOW_MIN_HEIGHT, MAIN_WINDOW_MIN_WIDTH,
};
#[cfg(not(target_arch = "wasm32"))]
use calibr_app::settings::{DEFAULT_UI_ZOOM_PERCENT, UserSettings};
use calibr_app::{
    DetachedAssistantRoot, InitialStudioState, StudioRoot, StudioState, build_bundled_font_ctx,
};
#[cfg(not(target_arch = "wasm32"))]
use calibr_app::{
    LiveViewportHost, SharedViewportBridge, is_automation_enabled, new_shared_bridge,
    register_live_action_receiver, start_live_automation_server,
};
#[cfg(not(target_arch = "wasm32"))]
use calibr_axp::{ActivityBus, CalibrAxpHost, LiveStudioController};
use dioxus_native::prelude::*;
use dioxus_native::{Config, LogicalSize, WindowAttributes, launch_cfg};

static DETACHED_ENDPOINT: OnceLock<Option<String>> = OnceLock::new();
#[cfg(not(target_arch = "wasm32"))]
static SHARED_ACTIVITY_BUS: OnceLock<Arc<ActivityBus>> = OnceLock::new();
#[cfg(not(target_arch = "wasm32"))]
static SHARED_LIVE_CONTROLLER: OnceLock<LiveStudioController> = OnceLock::new();
#[cfg(not(target_arch = "wasm32"))]
static SHARED_AXP_HOST: OnceLock<Arc<CalibrAxpHost>> = OnceLock::new();
#[cfg(not(target_arch = "wasm32"))]
static SHARED_VIEWPORT_BRIDGE: OnceLock<SharedViewportBridge> = OnceLock::new();
#[cfg(not(target_arch = "wasm32"))]
static AUTOMATION_ENABLED: OnceLock<bool> = OnceLock::new();
#[component]
fn InteractiveLaunchApp() -> Element {
    let initial = use_hook(|| {
        let mut s = StudioState::with_start_hub();
        #[cfg(not(target_arch = "wasm32"))]
        {
            s.live_controller = SHARED_LIVE_CONTROLLER.get().cloned();
            s.axp_host = SHARED_AXP_HOST.get().cloned();
            if let Some(bridge) = SHARED_VIEWPORT_BRIDGE.get() {
                s.attach_viewport_bridge(Arc::clone(bridge));
            }
            if let Some(bus) = SHARED_ACTIVITY_BUS.get() {
                s.activity_bus = Arc::clone(bus);
            }
            if AUTOMATION_ENABLED.get().copied().unwrap_or(false) {
                s.automation_enabled = true;
                s.ui_zoom_percent = DEFAULT_UI_ZOOM_PERCENT;
                s.sync_automation();
            }
            s.sync_live_axp_engine();
        }
        InitialStudioState(Arc::new(s))
    });
    rsx! {
        StudioRoot { initial_state: initial }
    }
}

#[component]
fn DetachedAssistantApp() -> Element {
    let endpoint = DETACHED_ENDPOINT.get().cloned().flatten();
    rsx! {
        DetachedAssistantRoot { endpoint }
    }
}

struct LaunchArgs {
    assistant_window: bool,
    endpoint: Option<String>,
    automation: bool,
}

fn parse_launch_args() -> LaunchArgs {
    let mut args = std::env::args().skip(1);
    let mut assistant_window = false;
    let mut endpoint = None;
    let mut automation = false;
    while let Some(arg) = args.next() {
        if arg == "--assistant-window" {
            assistant_window = true;
        } else if arg == "--automation" {
            automation = true;
        } else if arg == "--endpoint" {
            endpoint = args.next();
        } else if let Some(val) = arg.strip_prefix("--endpoint=") {
            endpoint = Some(val.to_owned());
        }
    }
    LaunchArgs {
        assistant_window,
        endpoint,
        automation,
    }
}
fn desktop_launch_config(window_attrs: WindowAttributes) -> Config {
    Config::new()
        .with_window_attributes(window_attrs)
        .with_font_ctx(build_bundled_font_ctx())
}

fn main() {
    let launch_args = parse_launch_args();
    if launch_args.assistant_window {
        let _ = DETACHED_ENDPOINT.set(launch_args.endpoint);
        let window_attrs = WindowAttributes::default()
            .with_title("Calibr Assistant")
            .with_surface_size(LogicalSize::new(440.0, 700.0))
            .with_min_surface_size(LogicalSize::new(
                f64::from(ASSISTANT_WINDOW_MIN_WIDTH),
                f64::from(ASSISTANT_WINDOW_MIN_HEIGHT),
            ))
            .with_resizable(true)
            .with_decorations(true);
        let config = desktop_launch_config(window_attrs);
        launch_cfg(DetachedAssistantApp, Vec::new(), vec![Box::new(config)]);
        return;
    }

    #[cfg(not(target_arch = "wasm32"))]
    let _automation_guard = {
        let automation_on = is_automation_enabled(launch_args.automation);
        let _ = AUTOMATION_ENABLED.set(automation_on);
        let (controller, rx) = LiveStudioController::channel();
        let _ = SHARED_LIVE_CONTROLLER.set(controller.clone());
        register_live_action_receiver(rx);

        let bus = Arc::new(ActivityBus::new());
        let _ = SHARED_ACTIVITY_BUS.set(Arc::clone(&bus));

        let seed_state = StudioState::with_start_hub();
        let shared_bridge = new_shared_bridge(&seed_state);
        let _ = SHARED_VIEWPORT_BRIDGE.set(Arc::clone(&shared_bridge));
        let viewport: Arc<dyn calibr::ai::ViewportHost> =
            Arc::new(LiveViewportHost::new(shared_bridge));

        let shared_host = match CalibrAxpHost::from_live_state(
            blank_cst_document(),
            None,
            Some(viewport),
            controller,
        ) {
            Ok(host) => {
                host.attach_activity_bus(Arc::clone(&bus));
                let host_arc = Arc::new(host);
                let _ = SHARED_AXP_HOST.set(Arc::clone(&host_arc));
                Some(host_arc)
            }
            Err(err) => {
                eprintln!("calibr-app: failed to initialize shared AXP host: {err}");
                None
            }
        };

        if automation_on && let Some(host) = shared_host {
            match start_live_automation_server(host) {
                Ok(guard) => {
                    eprintln!(
                        "calibr-app: AXP loopback server listening at {} (manifest: {})",
                        guard.manifest().url,
                        guard.pid_manifest_path().display()
                    );
                    Some(guard)
                }
                Err(err) => {
                    eprintln!("calibr-app: failed to start automation loopback server: {err}");
                    None
                }
            }
        } else {
            None
        }
    };

    let mut window_attrs = WindowAttributes::default()
        .with_title("Calibr Studio — Parametric B-Rep CAD")
        .with_min_surface_size(LogicalSize::new(
            f64::from(MAIN_WINDOW_MIN_WIDTH),
            f64::from(MAIN_WINDOW_MIN_HEIGHT),
        ));
    #[cfg(not(target_arch = "wasm32"))]
    {
        if !is_automation_enabled(launch_args.automation)
            && let Some(saved) = UserSettings::load_default().studio.window
            && saved.width >= MAIN_WINDOW_MIN_WIDTH
            && saved.height >= MAIN_WINDOW_MIN_HEIGHT
        {
            window_attrs = window_attrs
                .with_surface_size(LogicalSize::new(
                    f64::from(saved.width),
                    f64::from(saved.height),
                ))
                .with_maximized(saved.maximized);
        } else {
            window_attrs = window_attrs.with_surface_size(LogicalSize::new(
                f64::from(MAIN_WINDOW_DEFAULT_WIDTH),
                f64::from(MAIN_WINDOW_DEFAULT_HEIGHT),
            ));
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        window_attrs = window_attrs.with_surface_size(LogicalSize::new(
            f64::from(MAIN_WINDOW_DEFAULT_WIDTH),
            f64::from(MAIN_WINDOW_DEFAULT_HEIGHT),
        ));
    }
    let config = desktop_launch_config(window_attrs);
    launch_cfg(InteractiveLaunchApp, Vec::new(), vec![Box::new(config)]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn desktop_launch_config_uses_bundled_orlo_font_ctx() {
        let mut font_ctx = build_bundled_font_ctx();
        assert!(font_ctx.collection.family_id("Orlo Sans").is_some());
        assert!(font_ctx.collection.family_id("Orlo Mono").is_some());
        assert!(font_ctx.collection.family_id("JetBrains Mono").is_none());
        let _config = desktop_launch_config(WindowAttributes::default());
    }
}
