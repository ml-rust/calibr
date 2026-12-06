//! Bottom Status Bar (`28 px`): timeline chips, units, manifold/DOF status,
//! real measured render time (`ms`), navigation preset, and selection counter.

use calibr::view::NavPreset;
use dioxus_native::prelude::*;

use crate::components::icons::CadIconSvg;
use crate::state::StudioState;
use crate::viewport_bridge::{SharedViewportBridge, bridge_render_ms};

fn nav_preset_label(preset: NavPreset) -> &'static str {
    match preset {
        NavPreset::Calibr => "Nav: Calibr",
        NavPreset::ClassicCad => "Nav: Classic CAD",
        NavPreset::Trackpad => "Nav: Trackpad",
        NavPreset::RightDrag => "Nav: Right Drag",
        NavPreset::MiddleOrbit => "Nav: Middle Orbit",
        NavPreset::ShiftMiddlePan => "Nav: Shift+Mid Pan",
    }
}

/// Bottom studio status strip (`28 px`).
#[component]
pub fn StatusBar() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();

    let (features, unit_label, dof_label, nav_preset, selection_label, state_render_ms, fps_label) = {
        let app = state.read();
        (
            app.features.clone(),
            app.unit_label.clone(),
            app.sketch_dof_label.clone(),
            app.nav_preset,
            app.selection_label.clone(),
            app.last_render_ms,
            app.fps_label.clone(),
        )
    };

    let render_time_label = bridge_render_ms(&bridge.read())
        .or(state_render_ms)
        .map_or_else(
            || {
                if fps_label.contains("120 FPS") || fps_label.is_empty() {
                    "-- ms".to_string()
                } else {
                    fps_label
                }
            },
            |ms| format!("{ms:.1} ms"),
        );

    let nav_label = nav_preset_label(nav_preset);

    rsx! {
        footer { class: "status-bar",
            div { class: "status-left",
                span { class: "status-chip mono", "{unit_label}" }
                span { class: "status-chip", "{dof_label}" }
            }

            div { class: "status-center",
                for feat in features.iter().take(7) {
                    span {
                        key: "tl-{feat.id}",
                        class: {
                            let mut cls = String::from("timeline-chip");
                            if feat.is_selected {
                                cls.push_str(" selected");
                            }
                            if feat.has_error {
                                cls.push_str(" has-error");
                            }
                            cls
                        },
                        CadIconSvg { icon: feat.icon, size: 11 }
                        span { "{feat.label}" }
                    }
                }
            }

            div { class: "status-right",
                span { class: "status-chip mono", "{render_time_label}" }
                div { class: "status-sep" }
                button {
                    class: "status-chip",
                    onclick: move |_| {
                        let mut app = state.write();
                        app.nav_preset = match app.nav_preset {
                            NavPreset::Calibr => NavPreset::ClassicCad,
                            NavPreset::ClassicCad => NavPreset::Trackpad,
                            NavPreset::Trackpad => NavPreset::RightDrag,
                            NavPreset::RightDrag => NavPreset::MiddleOrbit,
                            NavPreset::MiddleOrbit => NavPreset::ShiftMiddlePan,
                            NavPreset::ShiftMiddlePan => NavPreset::Calibr,
                        };
                    },
                    "{nav_label}"
                }
                div { class: "status-sep" }
                span { class: "status-chip mono", "{selection_label}" }
            }
        }
    }
}
