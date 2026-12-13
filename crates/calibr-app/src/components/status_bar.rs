//! Bottom Status Bar (`28 px`): units, manifold/DOF status,
//! real measured render time (`ms`), navigation preset, UI zoom, and selection counter.

use calibr::view::NavPreset;
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::components::widgets::{PopoverSelect, SelectOption};
use crate::document::compute_scene_mass_props;
use crate::settings::{UI_ZOOM_PRESETS, nav_preset_slug, parse_nav_preset};
use crate::state::{StudioState, WorkspaceMode, WorkspaceProfile};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

/// Bottom studio status strip (`28 px`).
#[component]
pub fn StatusBar() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mounted_nodes = use_context::<LiveMountedNodes>();

    let (
        unit_label,
        dof_label,
        workspace,
        in_sketch,
        active_profile,
        nav_preset,
        selection_label,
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
            app.unit_label.clone(),
            app.sketch_dof_label.clone(),
            app.workspace,
            app.in_sketch_session(),
            app.active_profile,
            app.nav_preset,
            app.selection_label.clone(),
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

    let nav_options: Vec<SelectOption> = NavPreset::all()
        .iter()
        .map(|&preset| SelectOption::new(nav_preset_slug(preset), preset.label()))
        .collect();
    let zoom_options: Vec<SelectOption> = UI_ZOOM_PRESETS
        .iter()
        .map(|pct| SelectOption::new(pct.to_string(), format!("{pct}%")))
        .collect();

    rsx! {
        footer { class: "status-bar",
            div { class: "status-left",
                span { class: "status-readout mono", "{unit_label}" }
                if show_dof_chip {
                    div { class: "status-sep" }
                    span { class: "status-readout", "{dof_label}" }
                }
                div { class: "status-sep" }
                button {
                    id: "status.osnap",
                    class: if osnap_enabled {
                        "status-toggle active mono"
                    } else {
                        "status-toggle mono"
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
                        "status-toggle active mono"
                    } else {
                        "status-toggle mono"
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

            div { class: "status-center" }

            div { class: "status-right",
                span { class: "status-readout mono", "{mass_measure_label}" }
                div { class: "status-sep" }
                PopoverSelect {
                    id: "status.nav-preset".to_owned(),
                    label: "Nav".to_owned(),
                    options: nav_options,
                    selected: nav_preset_slug(nav_preset).to_owned(),
                    compact: true,
                    preferred_width: Some(210.0),
                    on_select: move |slug: String| {
                        let preset = parse_nav_preset(&slug);
                        let mut app = state.write();
                        app.set_nav_preset(preset);
                        sync_bridge(&bridge.read(), &app);
                    },
                }
                div { class: "status-sep" }
                PopoverSelect {
                    id: "status.ui-zoom".to_owned(),
                    label: "UI".to_owned(),
                    options: zoom_options,
                    selected: ui_zoom_percent.to_string(),
                    compact: true,
                    preferred_width: Some(112.0),
                    on_select: move |raw: String| {
                        if let Ok(percent) = raw.parse::<u16>() {
                            let mut app = state.write();
                            let _ = app.dispatch_human_action(&StudioAction::UiZoomSet { percent });
                            sync_bridge(&bridge.read(), &app);
                        }
                    },
                }
                div { class: "status-sep" }
                span { class: "status-readout mono", "{selection_label}" }
            }
        }
    }
}
