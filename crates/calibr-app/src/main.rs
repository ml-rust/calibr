//! Native desktop launcher binary for Calibr Studio (`calibr-app`), built on `dioxus-native`.

use dioxus_native::{LogicalSize, WindowAttributes, launch_cfg};

fn main() {
    let window_attrs = WindowAttributes::default()
        .with_title("Calibr Studio — Parametric B-Rep CAD")
        .with_surface_size(LogicalSize::new(1440.0, 900.0));
    launch_cfg(
        calibr_app::RootApp,
        Vec::new(),
        vec![Box::new(window_attrs)],
    );
}
