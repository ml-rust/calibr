//! Collapsible Left Sidebar (`244 px`) with Features tree, Rollback bar, Bodies list,
//! Parameters & Configs table, and Release/Store footer.

use calibr::model::LifecycleState;
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::state::{MakerShapeKind, SidebarDragItem, StudioState, WorkspaceProfile};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

/// Left Studio browser panel (`244 px`).
#[component]
pub fn Sidebar() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();

    let (
        features,
        rollback_index,
        bodies,
        collapsed_bodies,
        params,
        configs,
        active_config,
        lifecycle,
        active_profile,
        hole_bodies,
    ) = {
        let app = state.read();
        (
            app.features.clone(),
            app.rollback_index,
            app.bodies.clone(),
            app.collapsed_bodies.clone(),
            app.params.clone(),
            app.configs.clone(),
            app.active_config.clone(),
            app.lifecycle,
            app.active_profile,
            app.hole_bodies.clone(),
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
                // MAKER SHAPE LIBRARY BIN (`Maker` profile only)
                if active_profile == WorkspaceProfile::Maker {
                    section { class: "panel-section maker-bin",
                        div { class: "section-header",
                            span { "Shape Library" }
                            span { class: "section-count", "{MakerShapeKind::ALL.len()}" }
                        }
                        div { class: "maker-shape-grid",
                            for shape in MakerShapeKind::ALL {
                                button {
                                    key: "shape-{shape.label()}",
                                    class: "maker-shape-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        if let Err(err) = app.dispatch_human_action(
                                            &StudioAction::SidebarAppendMakerShape {
                                                shape: shape.label().to_owned(),
                                            },
                                        ) {
                                            app.toast = Some((true, format!("Add shape failed: {err}")));
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    CadIconSvg { icon: shape.icon(), size: 14 }
                                    span { "{shape.label()}" }
                                }
                            }
                        }
                        div { class: "maker-actions-grid",
                            button {
                                class: if hole_bodies.is_empty() {
                                    "maker-action-btn"
                                } else {
                                    "maker-action-btn active"
                                },
                                title: "Toggle Solid / Hole role (H)",
                                onclick: move |_| {
                                    let mut app = state.write();
                                    if let Err(err) = app.dispatch_human_action(
                                        &StudioAction::SidebarMakerToggleHole,
                                    ) {
                                        app.toast = Some((true, format!("Role toggle failed: {err}")));
                                    }
                                    sync_bridge(&bridge.read(), &app);
                                },
                                "Solid/Hole (H)"
                            }
                            button {
                                class: "maker-action-btn",
                                title: "Group active selection (Ctrl+G)",
                                onclick: move |_| {
                                    let mut app = state.write();
                                    if let Err(err) = app.dispatch_human_action(
                                        &StudioAction::SidebarMakerGroup,
                                    ) {
                                        app.toast = Some((true, format!("Group failed: {err}")));
                                    }
                                    sync_bridge(&bridge.read(), &app);
                                },
                                "Group (^G)"
                            }
                            button {
                                class: "maker-action-btn",
                                title: "Align selected shapes",
                                onclick: move |_| {
                                    let mut app = state.write();
                                    if let Err(err) = app.dispatch_human_action(
                                        &StudioAction::SidebarMakerAlign,
                                    ) {
                                        app.toast = Some((true, format!("Align failed: {err}")));
                                    }
                                    sync_bridge(&bridge.read(), &app);
                                },
                                "Align"
                            }
                            button {
                                class: "maker-action-btn",
                                title: "Drop active body to XY workplane (D)",
                                onclick: move |_| {
                                    let mut app = state.write();
                                    if let Err(err) = app.dispatch_human_action(
                                        &StudioAction::SidebarMakerDropToWorkplane,
                                    ) {
                                        app.toast = Some((true, format!("Drop failed: {err}")));
                                    }
                                    sync_bridge(&bridge.read(), &app);
                                },
                                "Drop (D)"
                            }
                        }
                    }
                }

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
                                    move |evt| {
                                        let mut app = state.write();
                                        if evt.modifiers().shift() {
                                            app.assistant_attach_dragged_item(
                                                SidebarDragItem::Feature {
                                                    name: target_label.clone(),
                                                    id: target_id,
                                                },
                                            );
                                            return;
                                        }
                                        let _ = app.dispatch_human_action(
                                            &StudioAction::SidebarSelectFeature {
                                                feature_id: target_id,
                                            },
                                        );
                                        sync_bridge(&bridge.read(), &app);
                                    }
                                },
                                span {
                                    class: "sidebar-drag-handle",
                                    title: "Drag to Assistant chat",
                                    onmousedown: {
                                        let drag_name = feat.label.clone();
                                        let drag_id = feat.id;
                                        move |evt| {
                                            evt.stop_propagation();
                                            state.write().sidebar_drag_item =
                                                Some(SidebarDragItem::Feature {
                                                    name: drag_name.clone(),
                                                    id: drag_id,
                                                });
                                        }
                                    },
                                    "⋮⋮"
                                }
                                CadIconSvg { icon: feat.icon, size: 14 }
                                span {
                                    class: "tree-row-label",
                                    title: "{feat.label}",
                                    "{truncate_sidebar_label(&feat.label, 15)}"
                                }
                                if feat.has_error {
                                    span { class: "tree-badge-err", "ERR" }
                                }
                                button {
                                    class: "sidebar-mention-btn",
                                    title: "Reference feature in Assistant",
                                    onmousedown: move |evt| evt.stop_propagation(),
                                    onclick: {
                                        let ref_name = feat.label.clone();
                                        let ref_id = feat.id;
                                        move |evt| {
                                            evt.stop_propagation();
                                            state.write().assistant_attach_dragged_item(
                                                SidebarDragItem::Feature {
                                                    name: ref_name.clone(),
                                                    id: ref_id,
                                                },
                                            );
                                        }
                                    },
                                    CadIconSvg { icon: CadIcon::Mention, size: 11 }
                                }
                                button {
                                    class: "sidebar-action-btn",
                                    title: "Set Rollback Here",
                                    onclick: {
                                        let fid = feat.id;
                                        let is_here = rollback_index == Some(idx);
                                        move |evt| {
                                            evt.stop_propagation();
                                            let mut app = state.write();
                                            let target = if is_here { None } else { Some(fid) };
                                            if let Err(err) = app.dispatch_human_action(
                                                &StudioAction::SidebarSetRollback {
                                                    feature_id: target,
                                                },
                                            ) {
                                                app.toast = Some((true, format!("{err}")));
                                            }
                                            sync_bridge(&bridge.read(), &app);
                                        }
                                    },
                                    CadIconSvg { icon: CadIcon::Rollback, size: 13 }
                                }
                            }
                            if rollback_index == Some(idx) {
                                button {
                                    class: "rollback-bar",
                                    title: "Click to clear rollback cursor",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        if let Err(err) = app.dispatch_human_action(
                                            &StudioAction::SidebarSetRollback { feature_id: None },
                                        ) {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    div { class: "rollback-line" }
                                    span { class: "rollback-tag", "Rollback ×" }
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
                            {
                                let body_id = body.id;
                                let is_expanded = !collapsed_bodies.contains(&body_id);
                                let child_features: Vec<(usize, &_)> = features
                                    .iter()
                                    .enumerate()
                                    .filter(|(_, feat)| feat.body_id == Some(body_id))
                                    .collect();
                                let child_count = child_features.len();
                                rsx! {
                                    div {
                                        key: "body-{body_id}",
                                        class: "tree-row",
                                        onclick: {
                                            let body_label = body.label.clone();
                                            move |evt| {
                                                let mut app = state.write();
                                                if evt.modifiers().shift() {
                                                    app.assistant_attach_dragged_item(
                                                        SidebarDragItem::Body {
                                                            name: body_label.clone(),
                                                            id: body_id,
                                                        },
                                                    );
                                                    return;
                                                }
                                                let _ = app.dispatch_human_action(
                                                    &StudioAction::SidebarToggleBodyVisibility {
                                                        body_id,
                                                    },
                                                );
                                                sync_bridge(&bridge.read(), &app);
                                            }
                                        },
                                        button {
                                            class: "tree-chevron",
                                            title: if is_expanded {
                                                "Collapse body features"
                                            } else {
                                                "Expand body features"
                                            },
                                            onmousedown: move |evt| evt.stop_propagation(),
                                            onclick: move |evt| {
                                                evt.stop_propagation();
                                                let mut app = state.write();
                                                let _ = app.dispatch_human_action(
                                                    &StudioAction::SidebarToggleBodyExpanded {
                                                        body_id,
                                                    },
                                                );
                                                sync_bridge(&bridge.read(), &app);
                                            },
                                            if is_expanded { "▾" } else { "▸" }
                                        }
                                        span {
                                            class: "sidebar-drag-handle",
                                            title: "Drag to Assistant chat",
                                            onmousedown: {
                                                let drag_name = body.label.clone();
                                                move |evt| {
                                                    evt.stop_propagation();
                                                    state.write().sidebar_drag_item =
                                                        Some(SidebarDragItem::Body {
                                                            name: drag_name.clone(),
                                                            id: body_id,
                                                        });
                                                }
                                            },
                                            "⋮⋮"
                                        }
                                        span {
                                            class: "body-swatch",
                                            style: format!(
                                                "background-color: rgb({}, {}, {});",
                                                body.color_hex[0], body.color_hex[1], body.color_hex[2]
                                            ),
                                        }
                                        span {
                                            class: "tree-row-label",
                                            title: "{body.label}",
                                            {truncate_sidebar_label(&body.label, if child_count > 0 { 8 } else { 12 })}
                                        }
                                        if body.is_open_surface {
                                            span { class: "body-kind-chip", "Surface" }
                                        }
                                        if hole_bodies.contains(&body_id) {
                                            span { class: "body-hole-chip", "Hole" }
                                        }
                                        if child_count > 0 {
                                            span { class: "tree-count-badge", "{child_count}" }
                                        }
                                        button {
                                            class: "sidebar-mention-btn",
                                            title: "Reference body in Assistant",
                                            onmousedown: move |evt| evt.stop_propagation(),
                                            onclick: {
                                                let ref_name = body.label.clone();
                                                move |evt| {
                                                    evt.stop_propagation();
                                                    state.write().assistant_attach_dragged_item(
                                                        SidebarDragItem::Body {
                                                            name: ref_name.clone(),
                                                            id: body_id,
                                                        },
                                                    );
                                                }
                                            },
                                            CadIconSvg { icon: CadIcon::Mention, size: 11 }
                                        }
                                        span {
                                            class: "sidebar-action-btn",
                                            if body.visible {
                                                CadIconSvg { icon: CadIcon::Eye, size: 13 }
                                            } else {
                                                CadIconSvg { icon: CadIcon::EyeOff, size: 13 }
                                            }
                                        }
                                    }
                                    if is_expanded {
                                        for (feat_idx, feat) in child_features {
                                            div {
                                                key: "body-{body_id}-feat-{feat.id}",
                                                class: {
                                                    let mut cls = String::from("tree-row tree-child");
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
                                                    move |evt| {
                                                        let mut app = state.write();
                                                        if evt.modifiers().shift() {
                                                            app.assistant_attach_dragged_item(
                                                                SidebarDragItem::Feature {
                                                                    name: target_label.clone(),
                                                                    id: target_id,
                                                                },
                                                            );
                                                            return;
                                                        }
                                                        let _ = app.dispatch_human_action(
                                                            &StudioAction::SidebarSelectFeature {
                                                                feature_id: target_id,
                                                            },
                                                        );
                                                        sync_bridge(&bridge.read(), &app);
                                                    }
                                                },
                                                span {
                                                    class: "sidebar-drag-handle",
                                                    title: "Drag to Assistant chat",
                                                    onmousedown: {
                                                        let drag_name = feat.label.clone();
                                                        let drag_id = feat.id;
                                                        move |evt| {
                                                            evt.stop_propagation();
                                                            state.write().sidebar_drag_item =
                                                                Some(SidebarDragItem::Feature {
                                                                    name: drag_name.clone(),
                                                                    id: drag_id,
                                                                });
                                                        }
                                                    },
                                                    "⋮⋮"
                                                }
                                                CadIconSvg { icon: feat.icon, size: 13 }
                                                span {
                                                    class: "tree-row-label",
                                                    title: "{feat.label}",
                                                    "{truncate_sidebar_label(&feat.label, 11)}"
                                                }
                                                if feat.has_error {
                                                    span { class: "tree-badge-err", "ERR" }
                                                }
                                                button {
                                                    class: "sidebar-mention-btn",
                                                    title: "Reference feature in Assistant",
                                                    onmousedown: move |evt| evt.stop_propagation(),
                                                    onclick: {
                                                        let ref_name = feat.label.clone();
                                                        let ref_id = feat.id;
                                                        move |evt| {
                                                            evt.stop_propagation();
                                                            state.write().assistant_attach_dragged_item(
                                                                SidebarDragItem::Feature {
                                                                    name: ref_name.clone(),
                                                                    id: ref_id,
                                                                },
                                                            );
                                                        }
                                                    },
                                                    CadIconSvg { icon: CadIcon::Mention, size: 11 }
                                                }
                                                button {
                                                    class: "sidebar-action-btn",
                                                    title: "Set Rollback Here",
                                                    onclick: {
                                                        let fid = feat.id;
                                                        let is_here = rollback_index == Some(feat_idx);
                                                        move |evt| {
                                                            evt.stop_propagation();
                                                            let mut app = state.write();
                                                            let target =
                                                                if is_here { None } else { Some(fid) };
                                                            if let Err(err) = app.dispatch_human_action(
                                                                &StudioAction::SidebarSetRollback {
                                                                    feature_id: target,
                                                                },
                                                            ) {
                                                                app.toast =
                                                                    Some((true, format!("{err}")));
                                                            }
                                                            sync_bridge(&bridge.read(), &app);
                                                        }
                                                    },
                                                    CadIconSvg { icon: CadIcon::Rollback, size: 13 }
                                                }
                                            }
                                        }
                                    }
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
                                button {
                                    key: "cfg-{cfg}",
                                    class: if cfg == &active_config {
                                        "mode-chip active"
                                    } else {
                                        "mode-chip"
                                    },
                                    onclick: {
                                        let cfg_name = cfg.clone();
                                        move |_| {
                                            let mut app = state.write();
                                            if let Err(err) = app.dispatch_human_action(
                                                &StudioAction::SidebarApplyConfig {
                                                    name: cfg_name.clone(),
                                                },
                                            ) {
                                                app.toast = Some((true, format!("{err}")));
                                            }
                                            sync_bridge(&bridge.read(), &app);
                                        }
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
                                onclick: {
                                    let p_name = param.name.clone();
                                    let p_val = param.value.clone();
                                    move |evt| {
                                        if evt.modifiers().shift() {
                                            state.write().assistant_attach_dragged_item(
                                                SidebarDragItem::Parameter {
                                                    name: p_name.clone(),
                                                    value: p_val.clone(),
                                                },
                                            );
                                        }
                                    }
                                },
                                span {
                                    class: "sidebar-drag-handle",
                                    title: "Drag to Assistant chat",
                                    onmousedown: {
                                        let p_name = param.name.clone();
                                        let p_val = param.value.clone();
                                        move |evt| {
                                            evt.stop_propagation();
                                            state.write().sidebar_drag_item =
                                                Some(SidebarDragItem::Parameter {
                                                    name: p_name.clone(),
                                                    value: p_val.clone(),
                                                });
                                        }
                                    },
                                    "⋮⋮"
                                }
                                span { class: "param-name", "{param.name}" }
                                span { class: "param-val", "{param.value}" }
                                button {
                                    class: "sidebar-mention-btn",
                                    title: "Reference parameter in Assistant",
                                    onmousedown: move |evt| evt.stop_propagation(),
                                    onclick: {
                                        let p_name = param.name.clone();
                                        let p_val = param.value.clone();
                                        move |evt| {
                                            evt.stop_propagation();
                                            state.write().assistant_attach_dragged_item(
                                                SidebarDragItem::Parameter {
                                                    name: p_name.clone(),
                                                    value: p_val.clone(),
                                                },
                                            );
                                        }
                                    },
                                    CadIconSvg { icon: CadIcon::Mention, size: 11 }
                                }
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

fn truncate_sidebar_label(label: &str, max_chars: usize) -> String {
    if label.chars().count() <= max_chars {
        return label.to_owned();
    }
    let keep = max_chars.saturating_sub(1);
    let prefix: String = label.chars().take(keep).collect();
    let trimmed = prefix.trim_end_matches([' ', '(', '-']);
    format!("{trimmed}…")
}

#[cfg(test)]
mod tests {
    use super::truncate_sidebar_label;

    #[test]
    fn truncate_sidebar_label_preserves_short_and_trims_trailing_punct() {
        assert_eq!(truncate_sidebar_label("Body 1", 13), "Body 1");
        assert_eq!(truncate_sidebar_label("Extrude1 (Boss)", 10), "Extrude1…");
        assert_eq!(truncate_sidebar_label("Fillet - Outer Edge", 9), "Fillet…");
        assert_eq!(truncate_sidebar_label("BaseSketch12345", 10), "BaseSketc…");
    }
}
