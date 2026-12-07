//! Native desktop launcher binary for Calibr Studio (`calibr-app`), built on `dioxus-native`.

use std::sync::Arc;

use calibr_app::{InitialStudioState, StudioRoot, StudioState};
use dioxus_native::prelude::*;
use dioxus_native::{LogicalSize, WindowAttributes, launch_cfg};

#[component]
fn InteractiveLaunchApp() -> Element {
    let initial = use_hook(|| InitialStudioState(Arc::new(StudioState::with_start_hub())));
    rsx! {
        StudioRoot { initial_state: initial }
    }
}

fn main() {
    let window_attrs = WindowAttributes::default()
        .with_title("Calibr Studio — Parametric B-Rep CAD")
        .with_surface_size(LogicalSize::new(1440.0, 900.0));
    launch_cfg(
        InteractiveLaunchApp,
        Vec::new(),
        vec![Box::new(window_attrs)],
    );
}
