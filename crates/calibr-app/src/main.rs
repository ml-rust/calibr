//! Native desktop launcher binary for Calibr Studio (`calibr-app`), built on `dioxus-native`.

use std::sync::{Arc, OnceLock};

use calibr_app::{DetachedAssistantRoot, InitialStudioState, StudioRoot, StudioState};
use dioxus_native::prelude::*;
use dioxus_native::{LogicalSize, WindowAttributes, launch_cfg};

static DETACHED_ENDPOINT: OnceLock<Option<String>> = OnceLock::new();

#[component]
fn InteractiveLaunchApp() -> Element {
    let initial = use_hook(|| InitialStudioState(Arc::new(StudioState::with_start_hub())));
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

fn parse_assistant_window_args() -> (bool, Option<String>) {
    let mut args = std::env::args().skip(1);
    let mut assistant_window = false;
    let mut endpoint = None;
    while let Some(arg) = args.next() {
        if arg == "--assistant-window" {
            assistant_window = true;
        } else if arg == "--endpoint" {
            endpoint = args.next();
        } else if let Some(val) = arg.strip_prefix("--endpoint=") {
            endpoint = Some(val.to_owned());
        }
    }
    (assistant_window, endpoint)
}

fn main() {
    let (assistant_window, endpoint) = parse_assistant_window_args();
    if assistant_window {
        let _ = DETACHED_ENDPOINT.set(endpoint);
        let window_attrs = WindowAttributes::default()
            .with_title("Calibr Assistant")
            .with_surface_size(LogicalSize::new(440.0, 700.0))
            .with_resizable(true)
            .with_decorations(true);
        launch_cfg(
            DetachedAssistantApp,
            Vec::new(),
            vec![Box::new(window_attrs)],
        );
        return;
    }

    let window_attrs = WindowAttributes::default()
        .with_title("Calibr Studio — Parametric B-Rep CAD")
        .with_surface_size(LogicalSize::new(1440.0, 900.0));
    launch_cfg(
        InteractiveLaunchApp,
        Vec::new(),
        vec![Box::new(window_attrs)],
    );
}
