//! Bottom Status Bar (`28 px`): units, coordinate context, sketch/drafting toggles,
//! selection counter, projection readout, navigation preset, and UI zoom.

use calibr::view::{NavPreset, ProjectionMode};
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::components::root::{
    LiveMountedNodes, LowerPanelOpenSignal, active_background_job_key, register_mounted_node,
};
use crate::components::widgets::{PopoverSelect, SelectOption};
use crate::settings::{UI_ZOOM_PRESETS, nav_preset_slug, parse_nav_preset};
use crate::state::{StudioState, WorkspaceMode, WorkspaceProfile};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

fn active_sketch_plane_label(app: &StudioState) -> String {
    let Some((ref sketch, _)) = app.active_sketch else {
        return "Select sketch plane".to_owned();
    };
    let n = sketch.plane.normal();
    let base = if n[2].abs() > 0.999 {
        "XY plane"
    } else if n[1].abs() > 0.999 {
        "XZ plane"
    } else if n[0].abs() > 0.999 {
        "YZ plane"
    } else {
        "Planar face"
    };
    let offset = sketch.plane.origin[0] * n[0]
        + sketch.plane.origin[1] * n[1]
        + sketch.plane.origin[2] * n[2];
    if offset.abs() > 1e-3 {
        format!("{base} ({offset:+.1} mm)")
    } else {
        base.to_owned()
    }
}

/// Bottom studio status strip (`28 px`).
#[component]
pub fn StatusBar() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mounted_nodes = use_context::<LiveMountedNodes>();
    let lower_panel = try_consume_context::<LowerPanelOpenSignal>();

    let (
        unit_label,
        coord_context,
        dof_label,
        in_sketch,
        active_profile,
        nav_preset,
        selection_label,
        projection_label,
        osnap_enabled,
        ortho_enabled,
        ui_zoom_percent,
        fea_solving,
        import_running,
        active_job_key,
    ) = {
        let app = state.read();
        let in_sketch = app.in_sketch_session();
        let coord_context = if in_sketch {
            active_sketch_plane_label(&app)
        } else if app.workspace == WorkspaceMode::Drawing {
            app.paper_sheets
                .get(app.active_sheet_index)
                .map_or_else(|| "Sheet 1".to_owned(), |s| s.name.clone())
        } else {
            "Global coordinates".to_owned()
        };
        let projection_label = match app.scene.camera.projection {
            ProjectionMode::Orthographic => "Orthographic",
            ProjectionMode::Perspective => "Perspective",
        };
        let active_job_key = active_background_job_key(&app);
        (
            app.unit_label.clone(),
            coord_context,
            app.sketch_dof_label.clone(),
            in_sketch,
            app.active_profile,
            app.nav_preset,
            app.selection_label.clone(),
            projection_label,
            app.osnap_enabled,
            app.ortho_enabled,
            app.ui_zoom_percent,
            app.sim_setup.is_solving,
            app.import_in_progress,
            active_job_key,
        )
    };
    let show_drafting_controls = in_sketch || active_profile == WorkspaceProfile::Drafting2d;
    let has_active_job = fea_solving || import_running;
    let lower_panel_visible = lower_panel.is_some_and(|lp| lp.is_visible(active_job_key));
    let jobs_label = if fea_solving {
        "Solving..."
    } else if import_running {
        "Importing..."
    } else {
        "Jobs"
    };
    let jobs_cls = if has_active_job || lower_panel_visible {
        "status-toggle active mono"
    } else {
        "status-toggle mono"
    };
    let jobs_title = if lower_panel_visible {
        "Collapse Lower Panel (Ctrl+J)"
    } else {
        "Open Jobs & Diagnostics Panel (Ctrl+J)"
    };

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
                div { class: "status-sep" }
                span { class: "status-readout", "{coord_context}" }
                if show_drafting_controls {
                    if !dof_label.is_empty() {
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
            }

            div { class: "status-center" }

            div { class: "status-right",
                button {
                    id: "status.jobs",
                    class: "{jobs_cls}",
                    style: "border-radius: var(--radius-pill); padding: 0 8px;",
                    title: "{jobs_title}",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "status.jobs", evt.data());
                    },
                    onclick: move |_| {
                        if let Some(mut lp) = lower_panel {
                            let job_key = active_background_job_key(&state.peek());
                            lp.toggle_for_job(job_key);
                        }
                    },
                    "{jobs_label}"
                }
                div { class: "status-sep" }
                span { class: "status-readout", "{selection_label}" }
                span { class: "status-readout", "·" }
                span { class: "status-readout", "{projection_label}" }
                span { class: "status-readout", "·" }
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
                span { class: "status-readout", "·" }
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
            }
        }
    }
}
