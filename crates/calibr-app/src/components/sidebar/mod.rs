//! Collapsible Left Model & Contextual Sketch Browser (`320 px`) matching v0.2 specs.

mod model_browser;
mod model_browser_sections;
mod sketch_browser;
mod workbench_browsers;

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::components::sim_browser::SimBrowser;
use crate::components::widgets::{
    OverlayPortalState, PopoverDescriptor, PopoverRegistry, SelectOption,
};
use crate::state::{StudioState, WorkspaceMode};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};
use model_browser::ModelBrowser;
use sketch_browser::SketchBrowser;

const DEFAULT_SIDEBAR_ANCHOR: [f32; 4] = [248.0, 140.0, 28.0, 24.0];

pub(super) type AnchorMap = Rc<RefCell<BTreeMap<String, Rc<MountedData>>>>;

pub(super) fn register_mounted_node_opt(
    mounted_nodes: Option<LiveMountedNodes>,
    state: Signal<StudioState>,
    id: &str,
    data: Rc<MountedData>,
) {
    if let Some(mn) = mounted_nodes {
        register_mounted_node(mn, state, id, data);
    }
}

pub(super) fn cached_sidebar_dom_rect(state: &Signal<StudioState>, id: &str) -> Option<[f32; 4]> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let app = state.peek();
        app.live_dom_rects
            .lock()
            .ok()
            .and_then(|guard| guard.get(id).copied())
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (state, id);
        None
    }
}

pub(super) fn matches_filter(query: &str, text: &str) -> bool {
    query.is_empty() || text.to_ascii_lowercase().contains(query)
}

pub(super) fn close_sidebar_popovers(
    mut state: Signal<StudioState>,
    portal: Option<Signal<OverlayPortalState>>,
) {
    if let Some(mut portal_sig) = portal
        && portal_sig.peek().is_open()
    {
        portal_sig.write().close();
    }
    if state.peek().open_popover_id.is_some() {
        state.write().open_popover_id = None;
    }
}

pub(super) fn is_popover_open(
    portal: Option<Signal<OverlayPortalState>>,
    open_popover_id: &Option<String>,
    id: &str,
) -> bool {
    portal.as_ref().is_some_and(|p| p.read().is_open_for(id))
        || open_popover_id.as_deref() == Some(id)
}

pub(super) fn register_sidebar_popover(
    popover_registry: &mut Option<PopoverRegistry>,
    id: &str,
    options: Vec<SelectOption>,
    preferred_width: f32,
    on_select: Callback<String>,
) {
    if let Some(registry) = popover_registry {
        registry.entries.write().insert(
            id.to_owned(),
            PopoverDescriptor {
                options,
                selected: String::new(),
                preferred_width: Some(preferred_width),
                searchable: false,
                disabled: false,
                on_select,
            },
        );
    }
}

pub(super) fn open_sidebar_popover(
    mut state: Signal<StudioState>,
    portal: Option<Signal<OverlayPortalState>>,
    anchor_id: &str,
    mounted_handle: Option<Rc<MountedData>>,
    options: Vec<SelectOption>,
    preferred_width: f32,
    on_select: Callback<String>,
) {
    let Some(mut portal_sig) = portal else {
        return;
    };
    if portal_sig.read().is_open_for(anchor_id)
        || state.peek().open_popover_id.as_deref() == Some(anchor_id)
    {
        portal_sig.write().close();
        if state.peek().open_popover_id.as_deref() == Some(anchor_id) {
            state.write().open_popover_id = None;
        }
        return;
    }

    if state.peek().open_popover_id.is_some() {
        state.write().open_popover_id = None;
    }

    let initial_rect = cached_sidebar_dom_rect(&state, anchor_id).unwrap_or(DEFAULT_SIDEBAR_ANCHOR);
    portal_sig.write().open_select(
        anchor_id.to_owned(),
        initial_rect,
        options,
        "",
        Some(preferred_width),
        false,
        Some(on_select),
    );

    if let Some(handle) = mounted_handle {
        let id_owned = anchor_id.to_owned();
        let mut portal_async = portal_sig;
        dioxus_native::prelude::spawn(async move {
            if let Ok(rect) = handle.get_client_rect().await {
                let measured = [
                    rect.origin.x as f32,
                    rect.origin.y as f32,
                    rect.size.width as f32,
                    rect.size.height as f32,
                ];
                if measured[0].is_finite()
                    && measured[1].is_finite()
                    && measured[2] > 0.5
                    && measured[3] > 0.5
                {
                    portal_async
                        .write()
                        .update_anchor_rect_if_active(&id_owned, measured);
                }
            }
        });
    }
}

pub(super) fn render_browser_filter_bar(
    mut state: Signal<StudioState>,
    mounted_nodes: Option<LiveMountedNodes>,
    input_id: &'static str,
    clear_id: &'static str,
    placeholder: &'static str,
    mut filter_query: Signal<String>,
) -> Element {
    let val = filter_query.read().clone();
    rsx! {
        div { class: "browser-filter",
            CadIconSvg { icon: CadIcon::Search, size: 14 }
            input {
                id: "{input_id}",
                "data-semantic-id": "{input_id}",
                class: "browser-filter-input",
                r#type: "text",
                placeholder: "{placeholder}",
                value: "{val}",
                onmounted: move |evt| {
                    register_mounted_node_opt(mounted_nodes, state, input_id, evt.data());
                },
                onfocus: move |_| {
                    state.write().text_input_focused = true;
                },
                onblur: move |_| {
                    state.write().text_input_focused = false;
                },
                oninput: move |evt| {
                    filter_query.set(evt.value());
                },
            }
            if !val.is_empty() {
                button {
                    id: "{clear_id}",
                    class: "browser-filter-clear",
                    title: "Clear filter",
                    onclick: move |_| {
                        filter_query.set(String::new());
                    },
                    "×"
                }
            }
        }
    }
}

pub(super) fn dispatch_sketch_start(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    portal: Option<Signal<OverlayPortalState>>,
    plane: &'static str,
) {
    close_sidebar_popovers(state, portal);
    let mut app = state.write();
    if let Err(err) = app.dispatch_human_action(&StudioAction::SketchStart {
        plane: Some(plane.to_owned()),
        offset_mm: None,
        body_id: None,
        face_index: None,
    }) {
        app.toast = Some((true, format!("{err}")));
    }
    sync_bridge(&bridge.read(), &app);
}

pub(super) fn render_active_rollback_bar(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    cur_idx: Option<usize>,
    up_fids: Vec<u64>,
    down_fids: Vec<u64>,
) -> Element {
    rsx! {
        div {
            id: "sidebar.rollback_bar",
            class: "rollback-bar",
            div { class: "rollback-line" }
            button {
                id: "sidebar.rollback_bar.up",
                class: "rollback-step-btn",
                title: "Step rollback up",
                onclick: move |evt| {
                    evt.stop_propagation();
                    let mut app = state.write();
                    let prev_fid = cur_idx
                        .and_then(|i| i.checked_sub(1))
                        .and_then(|pi| up_fids.get(pi).copied());
                    if let Some(target_fid) = prev_fid {
                        let _ = app.dispatch_human_action(
                            &StudioAction::SidebarSetRollback {
                                feature_id: Some(target_fid),
                            },
                        );
                        sync_bridge(&bridge.read(), &app);
                    }
                },
                "▲"
            }
            button {
                id: "sidebar.rollback_bar.clear",
                class: "rollback-tag",
                title: "Click to clear rollback cursor",
                onclick: move |evt| {
                    evt.stop_propagation();
                    let mut app = state.write();
                    let _ = app.dispatch_human_action(
                        &StudioAction::SidebarSetRollback { feature_id: None },
                    );
                    sync_bridge(&bridge.read(), &app);
                },
                "Rollback ×"
            }
            button {
                id: "sidebar.rollback_bar.down",
                class: "rollback-step-btn",
                title: "Step rollback down",
                onclick: move |evt| {
                    evt.stop_propagation();
                    let mut app = state.write();
                    let next_fid = cur_idx.and_then(|i| down_fids.get(i + 1).copied());
                    let _ = app.dispatch_human_action(
                        &StudioAction::SidebarSetRollback {
                            feature_id: next_fid,
                        },
                    );
                    sync_bridge(&bridge.read(), &app);
                },
                "▼"
            }
        }
    }
}

/// Left Studio browser panel (`320 px`) rendering the Simulation, Contextual Sketch, dedicated workbench, or Model browser.
#[component]
pub fn Sidebar() -> Element {
    let state = use_context::<Signal<StudioState>>();
    let (workspace, in_sketch) = {
        let app = state.read();
        (app.workspace, app.in_sketch_session())
    };
    if workspace == WorkspaceMode::Sim {
        return rsx! {
            SimBrowser {}
        };
    }
    if in_sketch {
        return rsx! {
            SketchBrowser {}
        };
    }
    match workspace {
        WorkspaceMode::Cam => rsx! {
            workbench_browsers::ManufacturingBrowser {}
        },
        WorkspaceMode::Drawing => rsx! {
            workbench_browsers::DrawingBrowser {}
        },
        WorkspaceMode::Inspect => rsx! {
            workbench_browsers::InspectBrowser {}
        },
        WorkspaceMode::Motion => rsx! {
            workbench_browsers::MotionBrowser {}
        },
        WorkspaceMode::Render => rsx! {
            workbench_browsers::RenderBrowser {}
        },
        WorkspaceMode::Part
        | WorkspaceMode::Surface
        | WorkspaceMode::Sketch
        | WorkspaceMode::Assembly
        | WorkspaceMode::SheetMetal
        | WorkspaceMode::Sim => rsx! {
            ModelBrowser {}
        },
    }
}
