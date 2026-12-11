//! Row 1 Top Bar: Brand mark, document breadcrumb, lifecycle badge, config selector,
//! 7 workspace mode tabs, `Commands... Ctrl+K` pill, Undo/Redo, Zen, and Theme toggle.

use calibr::model::LifecycleState;
use calibr::view::ThemeMode;
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::automation::ui_semantic_slug;
use crate::components::icons::{BrandMark, CadIcon, CadIconSvg};
use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::state::{StudioState, WorkspaceMode, WorkspaceProfile};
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

    let (
        doc_title,
        is_dirty,
        lifecycle,
        active_config,
        configs_len,
        workspace,
        active_profile,
        theme,
        zen_mode,
        copilot_open,
        show_start_hub,
    ) = {
        let app = state.read();
        (
            app.doc_title.clone(),
            app.is_dirty(),
            app.lifecycle,
            app.active_config.clone(),
            app.configs.len(),
            app.workspace,
            app.active_profile,
            app.theme,
            app.zen_mode,
            app.copilot.open,
            app.show_start_hub,
        )
    };
    let display_title = if is_dirty {
        format!("{doc_title}*")
    } else {
        doc_title
    };

    let (lifecycle_label, lifecycle_cls) = match lifecycle {
        LifecycleState::InWork => ("IN WORK", "lifecycle-badge lifecycle-inwork"),
        LifecycleState::InReview => ("IN REVIEW", "lifecycle-badge lifecycle-inreview"),
        LifecycleState::Released => ("RELEASED", "lifecycle-badge lifecycle-released"),
        LifecycleState::Obsolete => ("OBSOLETE", "lifecycle-badge lifecycle-obsolete"),
    };

    rsx! {
        header { class: "top-bar",
            div { class: "top-bar-left",
                div { class: "brand-cluster",
                    BrandMark { size: 18 }
                    span { class: "brand-name", "Calibr" }
                }
                span { class: "breadcrumb-sep", "/" }
                span { class: "doc-title", "{display_title}" }
                span { class: "{lifecycle_cls}",
                    if lifecycle == LifecycleState::Released {
                        CadIconSvg { icon: CadIcon::Lock, size: 11 }
                    }
                    "{lifecycle_label}"
                }
                button {
                    class: "config-pill",
                    onclick: move |_| {
                        let mut app = state.write();
                        if let Err(err) = app.dispatch_human_action(&StudioAction::ConfigCycle) {
                            app.toast = Some((true, format!("Config switch failed: {err}")));
                        }
                        sync_bridge(&bridge.read(), &app);
                    },
                    CadIconSvg { icon: CadIcon::Layers, size: 12 }
                    span { "{active_config}" }
                    if configs_len > 1 {
                        span { class: "tool-caret", "▾" }
                    }
                }
                button {
                    id: "topbar.profile",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "topbar.profile", evt.data());
                    },
                    class: if active_profile == WorkspaceProfile::Mcad {
                        "profile-pill"
                    } else {
                        "profile-pill active"
                    },
                    title: "Switch Workspace Profile (MCAD / Direct / Maker / Drafting 2D / Sim/CAM / Viz)",
                    onclick: move |_| {
                        let mut app = state.write();
                        let _ = app.dispatch_human_action(&StudioAction::ProfileCycle);
                        sync_bridge(&bridge.read(), &app);
                    },
                    CadIconSvg { icon: CadIcon::Cube, size: 12 }
                    span { "{active_profile.label()}" }
                    span { class: "tool-caret", "▾" }
                }
            }

            div { class: "top-bar-center",
                nav { class: "workspace-tabs",
                    for mode in WorkspaceMode::ALL {
                        {
                            let ws_id = format!("workspace.{}", ui_semantic_slug(mode.label()));
                            let ws_id_mount = ws_id.clone();
                            rsx! {
                                button {
                                    key: "{mode.label()}",
                                    id: "{ws_id}",
                                    class: if workspace == mode { "ws-tab active" } else { "ws-tab" },
                                    onmounted: move |evt| {
                                        register_mounted_node(
                                            mounted_nodes,
                                            state,
                                            ws_id_mount.clone(),
                                            evt.data(),
                                        );
                                    },
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        let _ = app.dispatch_human_action(
                                            &StudioAction::WorkspaceSet {
                                                workspace: mode.label().to_owned(),
                                            },
                                        );
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    CadIconSvg { icon: mode.icon(), size: 12 }
                                    span { "{mode.label()}" }
                                }
                            }
                        }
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
                    onclick: move |_| {
                        let mut app = state.write();
                        let action = if app.show_start_hub {
                            StudioAction::HubDismiss
                        } else {
                            StudioAction::HubOpen
                        };
                        let _ = app.dispatch_human_action(&action);
                        sync_bridge(&bridge.read(), &app);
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
                    CadIconSvg { icon: CadIcon::Search, size: 12 }
                    span { class: "cmd-trigger-label", "Search..." }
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
                    onclick: move |_| {
                        let mut app = state.write();
                        if let Err(err) = app.dispatch_human_action(&StudioAction::DocUndo) {
                            app.toast = Some((true, format!("Undo failed: {err}")));
                        }
                        sync_bridge(&bridge.read(), &app);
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
                    onclick: move |_| {
                        let mut app = state.write();
                        if let Err(err) = app.dispatch_human_action(&StudioAction::DocRedo) {
                            app.toast = Some((true, format!("Redo failed: {err}")));
                        }
                        sync_bridge(&bridge.read(), &app);
                    },
                    CadIconSvg { icon: CadIcon::Redo, size: 15 }
                }
                button {
                    class: if zen_mode { "icon-btn active" } else { "icon-btn" },
                    title: "Toggle Zen Mode (Z)",
                    onclick: move |_| {
                        let mut app = state.write();
                        let _ = app.dispatch_human_action(&StudioAction::ZenToggle);
                        sync_bridge(&bridge.read(), &app);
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
