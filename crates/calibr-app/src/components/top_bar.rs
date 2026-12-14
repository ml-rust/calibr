//! Row 1 Top Bar: Brand mark, Workspace Switcher (`PopoverSelect`), lifecycle badge,
//! Multi-Document Tab Strip, `Search Ctrl K`, Assistant, Undo/Redo, Zen, and Theme toggle.

use calibr::model::LifecycleState;
use calibr::view::ThemeMode;
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::automation::ui_semantic_slug;
use crate::components::icons::{BrandMark, CadIcon, CadIconSvg};
use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::components::widgets::{PopoverSelect, SelectOption};
use crate::state::{StudioState, ViewportLiveSlice, WorkspaceMode};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

#[cfg(target_os = "macos")]
const SEARCH_SHORTCUT_CHIP: &str = "⌃K";
#[cfg(not(target_os = "macos"))]
const SEARCH_SHORTCUT_CHIP: &str = "Ctrl K";

/// Top-level studio header bar (`38 px`).
#[component]
pub fn TopBar() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mounted_nodes = use_context::<LiveMountedNodes>();
    let viewport_live = try_consume_context::<ViewportLiveSlice>();

    let (
        doc_tabs,
        lifecycle,
        active_config,
        configs,
        switcher_workspace,
        in_sketch,
        theme,
        zen_mode,
        copilot_open,
        show_start_hub,
    ) = {
        let app = state.read();
        (
            app.doc_tab_summaries(),
            app.lifecycle,
            app.active_config.clone(),
            app.configs.clone(),
            app.active_switcher_workspace(),
            app.in_sketch_session(),
            app.theme,
            app.zen_mode,
            app.copilot.open,
            app.show_start_hub,
        )
    };

    let (lifecycle_label, lifecycle_cls) = match lifecycle {
        LifecycleState::InWork => ("IN WORK", "lifecycle-badge lifecycle-inwork"),
        LifecycleState::InReview => ("IN REVIEW", "lifecycle-badge lifecycle-inreview"),
        LifecycleState::Released => ("RELEASED", "lifecycle-badge lifecycle-released"),
        LifecycleState::Obsolete => ("OBSOLETE", "lifecycle-badge lifecycle-obsolete"),
    };

    let workspace_options: Vec<SelectOption> = WorkspaceMode::SWITCHER
        .iter()
        .map(|mode| {
            let opt = SelectOption::new(mode.switcher_slug(), mode.label())
                .with_semantic_id(format!("workspace.{}", ui_semantic_slug(mode.label())));
            match mode {
                WorkspaceMode::Sim => opt.with_hint("FEA"),
                WorkspaceMode::Cam => opt.with_hint("CNC"),
                WorkspaceMode::Motion => opt.with_hint("MBD"),
                _ => opt,
            }
        })
        .collect();
    let selected_ws_slug = switcher_workspace.switcher_slug().to_owned();
    let switcher_label = if in_sketch {
        format!("{} · Sketch", switcher_workspace.label())
    } else {
        String::new()
    };
    let show_close_btns = doc_tabs.len() > 1;

    rsx! {
        header { class: "top-bar",
            div { class: "top-bar-left",
                div { class: "brand-cluster",
                    BrandMark { size: 18 }
                    span { class: "brand-name", "Calibr" }
                }
                PopoverSelect {
                    id: "topbar.workspace-switcher".to_owned(),
                    label: switcher_label,
                    options: workspace_options,
                    selected: selected_ws_slug,
                    compact: true,
                    preferred_width: Some(168.0),
                    on_select: move |ws_slug: String| {
                        let mut app = state.write();
                        let _ = app.dispatch_human_action(&StudioAction::WorkspaceSet {
                            workspace: ws_slug,
                        });
                        sync_bridge(&bridge.read(), &app);
                    },
                }
                span { class: "{lifecycle_cls}",
                    if lifecycle == LifecycleState::Released {
                        CadIconSvg { icon: CadIcon::Lock, size: 11 }
                    }
                    "{lifecycle_label}"
                }
                if configs.len() > 1 {
                    {
                        let cfg_options: Vec<SelectOption> = configs
                            .iter()
                            .map(|cfg| SelectOption::new(cfg.clone(), cfg.clone()))
                            .collect();
                        rsx! {
                            PopoverSelect {
                                id: "topbar.config".to_owned(),
                                label: String::new(),
                                options: cfg_options,
                                selected: active_config.clone(),
                                compact: true,
                                preferred_width: Some(156.0),
                                on_select: move |name: String| {
                                    let mut app = state.write();
                                    if let Err(err) = app.dispatch_human_action(
                                        &StudioAction::SidebarApplyConfig { name },
                                    ) {
                                        app.toast = Some((true, format!("Config switch failed: {err}")));
                                    }
                                    sync_bridge(&bridge.read(), &app);
                                },
                            }
                        }
                    }
                }
            }

            div { class: "top-bar-center",
                nav {
                    id: "topbar.doc-tabs",
                    class: "doc-tabs",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "topbar.doc-tabs", evt.data());
                    },
                    for (idx, tab) in doc_tabs.iter().enumerate() {
                        {
                            let tab_id = format!("topbar.doc-tab.{idx}");
                            let tab_id_mount = tab_id.clone();
                            let close_id = format!("topbar.doc-tab-close.{idx}");
                            let tab_cls = if tab.active { "doc-tab active" } else { "doc-tab" };
                            rsx! {
                                div {
                                    key: "doc-tab-{tab.id}",
                                    class: "{tab_cls}",
                                    button {
                                        id: "{tab_id}",
                                        class: "doc-tab-select",
                                        title: "{tab.title}",
                                        onmounted: move |evt| {
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                tab_id_mount.clone(),
                                                evt.data(),
                                            );
                                        },
                                        onclick: {
                                            let live = viewport_live.clone();
                                            move |_| {
                                                let mut app = state.write();
                                                if let Some(ref slice) = live {
                                                    slice.flush_to_state(&mut app);
                                                }
                                                if app.switch_document_tab(idx) {
                                                    sync_bridge(&bridge.read(), &app);
                                                    if let Some(ref slice) = live {
                                                        slice.reset_from_state(&app);
                                                    }
                                                }
                                            }
                                        },
                                        span { class: "doc-tab-title", "{tab.title}" }
                                        if tab.dirty {
                                            span { class: "doc-tab-dirty", "*" }
                                        }
                                    }
                                    if show_close_btns {
                                        button {
                                            id: "{close_id}",
                                            class: "doc-tab-close",
                                            title: "Close Document Tab",
                                            onclick: {
                                                let live = viewport_live.clone();
                                                move |_| {
                                                    let mut app = state.write();
                                                    if let Some(ref slice) = live {
                                                        slice.flush_to_state(&mut app);
                                                    }
                                                    if app.close_document_tab(idx) {
                                                        sync_bridge(&bridge.read(), &app);
                                                        if let Some(ref slice) = live {
                                                            slice.reset_from_state(&app);
                                                        }
                                                    }
                                                }
                                            },
                                            "×"
                                        }
                                    }
                                }
                            }
                        }
                    }
                    button {
                        id: "topbar.doc-new",
                        class: "doc-tab-new",
                        title: "New Document Tab",
                        onmounted: move |evt| {
                            register_mounted_node(mounted_nodes, state, "topbar.doc-new", evt.data());
                        },
                        onclick: {
                            let live = viewport_live.clone();
                            move |_| {
                                let mut app = state.write();
                                if let Some(ref slice) = live {
                                    slice.flush_to_state(&mut app);
                                }
                                let _ = app.new_document_tab();
                                sync_bridge(&bridge.read(), &app);
                                if let Some(ref slice) = live {
                                    slice.reset_from_state(&app);
                                }
                            }
                        },
                        "+"
                    }
                }
            }

            div { class: "top-bar-right",
                button {
                    id: "topbar.home",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "topbar.home", evt.data());
                    },
                    class: if show_start_hub { "cmd-pill active" } else { "cmd-pill" },
                    title: "Toggle Start / Home Hub",
                    onclick: {
                        let live = viewport_live.clone();
                        move |_| {
                            let mut app = state.write();
                            let action = if app.show_start_hub {
                                StudioAction::HubDismiss
                            } else {
                                StudioAction::HubOpen
                            };
                            let _ = app.dispatch_human_action(&action);
                            sync_bridge(&bridge.read(), &app);
                            if let Some(ref slice) = live {
                                slice.reset_from_state(&app);
                            }
                        }
                    },
                    span { "Home" }
                }
                button {
                    id: "topbar.search",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "topbar.search", evt.data());
                    },
                    class: "cmd-pill cmd-trigger",
                    onclick: move |_| {
                        let mut app = state.write();
                        let _ = app.dispatch_human_action(&StudioAction::PaletteToggle);
                    },
                    CadIconSvg { icon: CadIcon::Search, size: 11 }
                    span { class: "cmd-trigger-label", "Search" }
                    span { class: "kbd-chip", "{SEARCH_SHORTCUT_CHIP}" }
                }
                button {
                    id: "topbar.assistant",
                    onmounted: move |evt| {
                        let data = evt.data();
                        register_mounted_node(mounted_nodes, state, "topbar.assistant", data.clone());
                        register_mounted_node(mounted_nodes, state, "assistant.toggle", data);
                    },
                    class: if copilot_open { "cmd-pill active" } else { "cmd-pill" },
                    title: "Toggle Assistant (Ctrl+Shift+A)",
                    onclick: move |_| {
                        let mut app = state.write();
                        let _ = app.dispatch_human_action(&StudioAction::CopilotToggle);
                    },
                    span { "Assistant" }
                }
                button {
                    id: "topbar.undo",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "topbar.undo", evt.data());
                    },
                    class: "icon-btn",
                    title: "Undo (Ctrl+Z)",
                    onclick: {
                        let live = viewport_live.clone();
                        move |_| {
                            let mut app = state.write();
                            if let Err(err) = app.dispatch_human_action(&StudioAction::DocUndo) {
                                app.toast = Some((true, format!("Undo failed: {err}")));
                            }
                            sync_bridge(&bridge.read(), &app);
                            if let Some(ref slice) = live {
                                slice.reset_from_state(&app);
                            }
                        }
                    },
                    CadIconSvg { icon: CadIcon::Undo, size: 15 }
                }
                button {
                    id: "topbar.redo",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "topbar.redo", evt.data());
                    },
                    class: "icon-btn",
                    title: "Redo (Ctrl+Y)",
                    onclick: {
                        let live = viewport_live.clone();
                        move |_| {
                            let mut app = state.write();
                            if let Err(err) = app.dispatch_human_action(&StudioAction::DocRedo) {
                                app.toast = Some((true, format!("Redo failed: {err}")));
                            }
                            sync_bridge(&bridge.read(), &app);
                            if let Some(ref slice) = live {
                                slice.reset_from_state(&app);
                            }
                        }
                    },
                    CadIconSvg { icon: CadIcon::Redo, size: 15 }
                }
                button {
                    class: if zen_mode { "icon-btn active" } else { "icon-btn" },
                    title: "Toggle Zen Mode (Z)",
                    onclick: {
                        let live = viewport_live;
                        move |_| {
                            let mut app = state.write();
                            let _ = app.dispatch_human_action(&StudioAction::ZenToggle);
                            sync_bridge(&bridge.read(), &app);
                            if let Some(ref slice) = live {
                                slice.reset_from_state(&app);
                            }
                        }
                    },
                    CadIconSvg { icon: CadIcon::Zen, size: 15 }
                }
                button {
                    class: "icon-btn",
                    title: "Toggle Theme",
                    onclick: move |_| {
                        let mut app = state.write();
                        let _ = app.dispatch_human_action(&StudioAction::ThemeToggle);
                        sync_bridge(&bridge.read(), &app);
                    },
                    if theme == ThemeMode::Dark {
                        CadIconSvg { icon: CadIcon::Sun, size: 15 }
                    } else {
                        CadIconSvg { icon: CadIcon::Moon, size: 15 }
                    }
                }
            }
        }
    }
}
