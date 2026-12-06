//! Collapsible Left Sidebar (`244 px`) with Features tree, Rollback bar, Bodies list,
//! Parameters & Configs table, and Release/Store footer.

use calibr::model::LifecycleState;
use dioxus_native::prelude::*;

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::state::StudioState;
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

/// Left Studio browser panel (`244 px`).
#[component]
pub fn Sidebar() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();

    let (features, rollback_index, bodies, params, configs, active_config, lifecycle) = {
        let app = state.read();
        (
            app.features.clone(),
            app.rollback_index,
            app.bodies.clone(),
            app.params.clone(),
            app.configs.clone(),
            app.active_config.clone(),
            app.lifecycle,
        )
    };

    let release_summary = match lifecycle {
        LifecycleState::InWork => "Store: Local · In Work",
        LifecycleState::InReview => "Store: Local · In Review",
        LifecycleState::Released => "Store: Locked · Released",
        LifecycleState::Obsolete => "Store: Archived · Obsolete",
    };

    rsx! {
        aside { class: "left-sidebar",
            div { class: "sidebar-scroll",
                // FEATURES TREE
                section { class: "panel-section",
                    div { class: "section-header",
                        span { "Features" }
                        span { class: "section-count", "{features.len()}" }
                    }
                    if features.is_empty() {
                        div { class: "tree-row",
                            span { class: "tree-row-label", "No features" }
                        }
                    } else {
                        for (idx, feat) in features.iter().enumerate() {
                            div {
                                key: "feat-{feat.id}",
                                class: {
                                    let mut cls = String::from("tree-row");
                                    if feat.is_selected {
                                        cls.push_str(" selected");
                                    }
                                    if feat.suppressed {
                                        cls.push_str(" suppressed");
                                    }
                                    if feat.rolled_back {
                                        cls.push_str(" rolled-back");
                                    }
                                    cls
                                },
                                onclick: {
                                    let target_id = feat.id;
                                    let target_label = feat.label.clone();
                                    move |_| {
                                        let mut app = state.write();
                                        for row in &mut app.features {
                                            row.is_selected = row.id == target_id;
                                        }
                                        app.selection_label = format!("Feature: {target_label}");
                                    }
                                },
                                CadIconSvg { icon: feat.icon, size: 14 }
                                span { class: "tree-row-label", "{feat.label}" }
                                if feat.has_error {
                                    span { class: "tree-badge-err", "ERR" }
                                }
                            }
                            if rollback_index == Some(idx) {
                                div { class: "rollback-bar",
                                    div { class: "rollback-line" }
                                    span { class: "rollback-tag", "Rollback" }
                                }
                            }
                        }
                    }
                }

                // BODIES LIST
                section { class: "panel-section",
                    div { class: "section-header",
                        span { "Bodies" }
                        span { class: "section-count", "{bodies.len()}" }
                    }
                    if bodies.is_empty() {
                        div { class: "tree-row",
                            span { class: "tree-row-label", "No bodies" }
                        }
                    } else {
                        for body in &bodies {
                            div {
                                key: "body-{body.id}",
                                class: "tree-row",
                                onclick: {
                                    let body_id = body.id;
                                    move |_| {
                                        let mut app = state.write();
                                        if let Some(b) =
                                            app.bodies.iter_mut().find(|row| row.id == body_id)
                                        {
                                            b.visible = !b.visible;
                                            let vis = b.visible;
                                            if let Some(sb) = app
                                                .scene
                                                .bodies
                                                .get_mut(&calibr::model::BodyId(body_id))
                                            {
                                                sb.visible = vis;
                                            }
                                        }
                                        app.bump_scene_revision();
                                        sync_bridge(&bridge.read(), &app);
                                    }
                                },
                                span {
                                    class: "body-swatch",
                                    style: format!(
                                        "background-color: rgb({}, {}, {});",
                                        body.color_hex[0], body.color_hex[1], body.color_hex[2]
                                    ),
                                }
                                span { class: "tree-row-label", "{body.label}" }
                                if body.is_open_surface {
                                    span { class: "body-kind-chip", "Surface" }
                                }
                                if body.visible {
                                    CadIconSvg { icon: CadIcon::Eye, size: 13 }
                                } else {
                                    CadIconSvg { icon: CadIcon::EyeOff, size: 13 }
                                }
                            }
                        }
                    }
                }

                // PARAMETERS & CONFIGS
                section { class: "panel-section",
                    div { class: "section-header",
                        span { "Parameters" }
                        span { class: "section-count", "{params.len()}" }
                    }
                    if configs.len() > 1 {
                        div { class: "chip-row",
                            for cfg in &configs {
                                span {
                                    key: "cfg-{cfg}",
                                    class: if cfg == &active_config {
                                        "mode-chip active"
                                    } else {
                                        "mode-chip"
                                    },
                                    "{cfg}"
                                }
                            }
                        }
                    }
                    div { class: "param-table",
                        for param in &params {
                            div {
                                key: "param-{param.name}",
                                class: if param.error.is_some() {
                                    "param-row has-error"
                                } else {
                                    "param-row"
                                },
                                span { class: "param-name", "{param.name}" }
                                span { class: "param-val", "{param.value}" }
                                if let Some(err) = &param.error {
                                    span { class: "param-err-text", "{err}" }
                                }
                            }
                        }
                    }
                }
            }

            footer { class: "sidebar-footer",
                span { "{release_summary}" }
                if lifecycle == LifecycleState::Released {
                    CadIconSvg { icon: CadIcon::Lock, size: 12 }
                } else {
                    CadIconSvg { icon: CadIcon::Check, size: 12 }
                }
            }
        }
    }
}
