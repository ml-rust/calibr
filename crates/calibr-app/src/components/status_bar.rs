//! Bottom Status Bar (`28 px`): timeline chips, units, manifold/DOF status,
//! real measured render time (`ms`), navigation preset, and selection counter.

use calibr::view::NavPreset;
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::components::icons::CadIconSvg;
use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::document::compute_scene_mass_props;
use crate::state::{StudioState, WorkspaceMode, WorkspaceProfile};
use crate::viewport_bridge::{SharedViewportBridge, bridge_render_ms, sync_bridge};

fn nav_preset_label(preset: NavPreset) -> String {
    format!("Nav: {}", preset.label())
}
fn compact_timeline_label(label: &str, max_chars: usize) -> String {
    let trimmed = label.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    // Drop parenthetical detail first (e.g. "Clamp Mount A (M6)" -> "Clamp Mount A").
    if let Some((base, _)) = trimmed.split_once(" (") {
        let base_t = base.trim();
        if base_t.chars().count() <= max_chars {
            return base_t.to_string();
        }
    }
    let budget = max_chars.saturating_sub(1);
    let prefix: String = trimmed.chars().take(budget).collect();
    // Prefer breaking on a word boundary when near the end.
    let cut = prefix
        .rfind(' ')
        .filter(|&i| i >= budget / 2)
        .map_or(prefix.as_str(), |i| &prefix[..i])
        .trim_end_matches([' ', '(', '-']);
    format!("{cut}…")
}

/// Bottom studio status strip (`28 px`).
#[component]
pub fn StatusBar() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mounted_nodes = use_context::<LiveMountedNodes>();

    let (
        features,
        unit_label,
        dof_label,
        workspace,
        in_sketch,
        active_profile,
        nav_preset,
        selection_label,
        state_render_ms,
        fps_label,
        mass_measure_label,
        osnap_enabled,
        ortho_enabled,
        ui_zoom_percent,
    ) = {
        let app = state.read();
        let mm_label = if let Some((res, _)) = app.active_measures.last() {
            format!("Dist {:.2} mm", res.min_distance_mm)
        } else {
            let (vol_cm3, _area_cm2, mass_g) = compute_scene_mass_props(&app.scene);
            if vol_cm3 > 1e-6 {
                format!("{vol_cm3:.2} cm³ · {mass_g:.1} g")
            } else {
                "0.00 cm³ · 0.0 g".to_string()
            }
        };
        (
            app.features.clone(),
            app.unit_label.clone(),
            app.sketch_dof_label.clone(),
            app.workspace,
            app.in_sketch_session(),
            app.active_profile,
            app.nav_preset,
            app.selection_label.clone(),
            app.last_render_ms,
            app.fps_label.clone(),
            mm_label,
            app.osnap_enabled,
            app.ortho_enabled,
            app.ui_zoom_percent,
        )
    };
    let show_dof_chip = !dof_label.is_empty()
        && (!dof_label.contains("Sketch DOF")
            || in_sketch
            || (active_profile == WorkspaceProfile::Drafting2d
                && workspace != WorkspaceMode::Drawing));
    let (max_timeline_chips, label_budget) = if show_dof_chip && dof_label.chars().count() > 10 {
        (3, 12)
    } else {
        (4, 14)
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
                if show_dof_chip {
                    span { class: "status-chip", "{dof_label}" }
                }
                button {
                    id: "status.osnap",
                    class: if osnap_enabled {
                        "status-chip status-toggle active mono"
                    } else {
                        "status-chip status-toggle mono"
                    },
                    title: "Toggle Object Snap (F3)",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "status.osnap", evt.data());
                    },
                    onclick: move |_| {
                        let mut app = state.write();
                        let _ = app.dispatch_human_action(&StudioAction::StatusToggleOsnap);
                        sync_bridge(&bridge.read(), &app);
                    },
                    "F3 OSNAP"
                }
                button {
                    id: "status.ortho",
                    class: if ortho_enabled {
                        "status-chip status-toggle active mono"
                    } else {
                        "status-chip status-toggle mono"
                    },
                    title: "Toggle Orthogonal Lock (F8)",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "status.ortho", evt.data());
                    },
                    onclick: move |_| {
                        let mut app = state.write();
                        let _ = app.dispatch_human_action(&StudioAction::StatusToggleOrtho);
                        sync_bridge(&bridge.read(), &app);
                    },
                    "F8 ORTHO"
                }
            }

            div { class: "status-center",
                for feat in features.iter().take(max_timeline_chips) {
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
                        title: "{feat.label}",
                        CadIconSvg { icon: feat.icon, size: 11 }
                        span { class: "timeline-chip-label", "{compact_timeline_label(&feat.label, label_budget)}" }
                    }
                }
                if features.len() > max_timeline_chips {
                    span {
                        class: "timeline-chip timeline-overflow-chip mono",
                        title: "{features.len()} total features",
                        "+{features.len() - max_timeline_chips}"
                    }
                }
            }

            div { class: "status-right",
                span { class: "status-chip mono", "{mass_measure_label}" }
                div { class: "status-sep" }
                span { class: "status-chip mono", "{render_time_label}" }
                div { class: "status-sep" }
                button {
                    id: "status.nav-preset",
                    class: "status-chip",
                    onmounted: move |evt| {
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "status.nav-preset",
                            evt.data(),
                        );
                    },
                    onclick: move |_| {
                        let mut app = state.write();
                        let _ = app.dispatch_human_action(&StudioAction::StatusCycleNavPreset);
                        sync_bridge(&bridge.read(), &app);
                    },
                    "{nav_label}"
                }
                div { class: "status-sep" }
                button {
                    id: "status.ui-zoom",
                    class: "status-chip mono",
                    title: "Cycle Interface Size (90% / 100% / 110% / 125%)",
                    onmounted: move |evt| {
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "status.ui-zoom",
                            evt.data(),
                        );
                    },
                    onclick: move |_| {
                        let mut app = state.write();
                        let _ = app.dispatch_human_action(&StudioAction::StatusCycleUiZoom);
                        sync_bridge(&bridge.read(), &app);
                    },
                    "UI {ui_zoom_percent}%"
                }
                div { class: "status-sep" }
                span { class: "status-chip mono", "{selection_label}" }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::compact_timeline_label;

    #[test]
    fn compact_timeline_label_uses_ellipsis_and_trims_trailing_punct() {
        assert_eq!(compact_timeline_label("Shaft B", 12), "Shaft B");
        assert_eq!(
            compact_timeline_label("Clamp Mount A (M6)", 14),
            "Clamp Mount A"
        );
        assert_eq!(
            compact_timeline_label("Shaft B Bearing Housing", 12),
            "Shaft B…"
        );
        assert_eq!(compact_timeline_label("Extrude(Boss)", 9), "Extrude…");
        assert_eq!(compact_timeline_label("Fillet - Outer Edge", 9), "Fillet…");
        assert_eq!(
            compact_timeline_label("Counterbore12345", 12),
            "Counterbore…"
        );
    }
}
