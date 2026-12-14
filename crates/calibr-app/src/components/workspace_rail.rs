//! Left 64 px Vertical Workspace Rail (`#rail.workspaces`) with grouped workbench selectors.

use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::automation::ui_semantic_slug;
use crate::components::icons::CadIconSvg;
use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::state::{StudioState, WorkspaceMode};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

/// Vertical workspace selector rail (`64 px`) on the far left of the Studio body.
#[component]
pub fn WorkspaceRail() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mounted_nodes = use_context::<LiveMountedNodes>();

    let switcher_workspace = state.read().active_switcher_workspace();

    rsx! {
        nav {
            id: "rail.workspaces",
            class: "workspace-rail",
            onmounted: move |evt| {
                register_mounted_node(mounted_nodes, state, "rail.workspaces", evt.data());
            },
            for (group_idx, group) in WorkspaceMode::RAIL_GROUPS.iter().enumerate() {
                if group_idx > 0 {
                    div { class: "rail-sep" }
                }
                for &mode in *group {
                    {
                        let slug = mode.switcher_slug();
                        let rail_id = format!("rail.{slug}");
                        let rail_id_mount = rail_id.clone();
                        let legacy_ws_id = format!("workspace.{}", ui_semantic_slug(mode.label()));
                        let is_active = switcher_workspace == mode;
                        let item_cls = if is_active {
                            "rail-item active"
                        } else {
                            "rail-item"
                        };
                        let item_style = if is_active {
                            ""
                        } else {
                            "background-color: transparent; border-left-color: transparent;"
                        };
                        let title_label = mode.label();
                        let rail_label = mode.rail_label();
                        rsx! {
                            button {
                                key: "rail-{slug}-{is_active}",
                                id: "{rail_id}",
                                class: "{item_cls}",
                                style: item_style,
                                title: "{title_label}",
                                onmounted: move |evt| {
                                    let data = evt.data();
                                    register_mounted_node(
                                        mounted_nodes,
                                        state,
                                        rail_id_mount.clone(),
                                        data.clone(),
                                    );
                                    register_mounted_node(
                                        mounted_nodes,
                                        state,
                                        legacy_ws_id.clone(),
                                        data,
                                    );
                                },
                                onclick: move |_| {
                                    let mut app = state.write();
                                    let _ = app.dispatch_human_action(&StudioAction::WorkspaceSet {
                                        workspace: slug.to_owned(),
                                    });
                                    sync_bridge(&bridge.read(), &app);
                                },
                                CadIconSvg { icon: mode.icon(), size: 22 }
                                span { class: "rail-label", "{rail_label}" }
                            }
                        }
                    }
                }
            }
        }
    }
}
