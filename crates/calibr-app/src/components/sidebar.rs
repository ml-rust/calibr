//! Collapsible Left Sidebar (`244 px`) with Features tree, Rollback bar, Bodies list,
//! Parameters & Configs table, and Release/Store footer.

use calibr::model::LifecycleState;
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::widgets::{
    GridCellEdit, GridColumnSpec, GridRowData, PopoverSelect, SelectOption, VirtualDataGrid,
    VirtualTree, VirtualTreeNode,
};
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
                                    "{feat.label}"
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
                                    class: "sidebar-action-btn sidebar-rollback-btn",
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
                        {
                            let mut body_nodes = Vec::new();
                            for body in &bodies {
                                let body_id = body.id;
                                let is_expanded = !collapsed_bodies.contains(&body_id);
                                let child_features: Vec<_> = features
                                    .iter()
                                    .filter(|feat| feat.body_id == Some(body_id))
                                    .collect();
                                let mut body_label = body.label.clone();
                                if body.is_open_surface {
                                    body_label.push_str(" [Surface]");
                                }
                                if hole_bodies.contains(&body_id) {
                                    body_label.push_str(" [Hole]");
                                }
                                let (badge, badge_tone) = if !body.visible {
                                    (Some("OFF".to_owned()), Some("warn".to_owned()))
                                } else if !child_features.is_empty() {
                                    (Some(child_features.len().to_string()), None)
                                } else {
                                    (None, None)
                                };
                                body_nodes.push(VirtualTreeNode {
                                    id: format!("body.{body_id}"),
                                    label: body_label,
                                    depth: 0,
                                    has_children: !child_features.is_empty(),
                                    expanded: is_expanded,
                                    selected: false,
                                    badge,
                                    badge_tone,
                                });
                                if is_expanded {
                                    for feat in child_features {
                                        body_nodes.push(VirtualTreeNode {
                                            id: format!("feat.{}", feat.id),
                                            label: feat.label.clone(),
                                            depth: 1,
                                            has_children: false,
                                            expanded: false,
                                            selected: feat.is_selected,
                                            badge: feat.has_error.then(|| "ERR".to_owned()),
                                            badge_tone: feat.has_error.then(|| "err".to_owned()),
                                        });
                                    }
                                }
                            }
                            let tree_height =
                                ((body_nodes.len().min(8) as f32) * 24.0).max(48.0);
                            rsx! {
                                VirtualTree {
                                    id: "sidebar.bodies.tree".to_owned(),
                                    nodes: body_nodes,
                                    row_height_px: 24.0,
                                    viewport_height_px: tree_height,
                                    on_toggle: move |node_id: String| {
                                        if let Some(raw_id) = node_id.strip_prefix("body.")
                                            && let Ok(body_id) = raw_id.parse::<u64>()
                                        {
                                            let mut app = state.write();
                                            let _ = app.dispatch_human_action(
                                                &StudioAction::SidebarToggleBodyExpanded {
                                                    body_id,
                                                },
                                            );
                                            sync_bridge(&bridge.read(), &app);
                                        }
                                    },
                                    on_select: move |node_id: String| {
                                        if let Some(raw_id) = node_id.strip_prefix("body.")
                                            && let Ok(body_id) = raw_id.parse::<u64>()
                                        {
                                            let mut app = state.write();
                                            let _ = app.dispatch_human_action(
                                                &StudioAction::SidebarToggleBodyVisibility {
                                                    body_id,
                                                },
                                            );
                                            sync_bridge(&bridge.read(), &app);
                                        } else if let Some(raw_id) = node_id.strip_prefix("feat.")
                                            && let Ok(feature_id) = raw_id.parse::<u64>()
                                        {
                                            let mut app = state.write();
                                            let _ = app.dispatch_human_action(
                                                &StudioAction::SidebarSelectFeature {
                                                    feature_id,
                                                },
                                            );
                                            sync_bridge(&bridge.read(), &app);
                                        }
                                    },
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
                        {
                            let cfg_options: Vec<SelectOption> = configs
                                .iter()
                                .map(|cfg| SelectOption::new(cfg.clone(), cfg.clone()))
                                .collect();
                            rsx! {
                                div { class: "field-row",
                                    span { class: "field-label", "Config" }
                                    PopoverSelect {
                                        id: "sidebar.config".to_owned(),
                                        label: String::new(),
                                        options: cfg_options,
                                        selected: active_config.clone(),
                                        compact: true,
                                        preferred_width: Some(176.0),
                                        on_select: move |cfg_name: String| {
                                            let mut app = state.write();
                                            if let Err(err) = app.dispatch_human_action(
                                                &StudioAction::SidebarApplyConfig {
                                                    name: cfg_name,
                                                },
                                            ) {
                                                app.toast = Some((true, format!("{err}")));
                                            }
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                    }
                                }
                            }
                        }
                    }
                    if params.is_empty() {
                        div { class: "tree-row",
                            span { class: "tree-row-label", "No parameters" }
                        }
                    } else {
                        {
                            let columns = vec![
                                GridColumnSpec {
                                    key: "name".to_owned(),
                                    title: "Name".to_owned(),
                                    width_px: 100.0,
                                    editable: false,
                                    numeric: false,
                                },
                                GridColumnSpec {
                                    key: "value".to_owned(),
                                    title: "Value".to_owned(),
                                    width_px: 118.0,
                                    editable: true,
                                    numeric: true,
                                },
                            ];
                            let rows: Vec<GridRowData> = params
                                .iter()
                                .map(|param| GridRowData {
                                    id: param.name.clone(),
                                    cells: vec![param.name.clone(), param.value.clone()],
                                })
                                .collect();
                            let grid_height = ((rows.len().min(8) as f32) * 24.0).max(48.0);
                            rsx! {
                                VirtualDataGrid {
                                    id: "sidebar.params.grid".to_owned(),
                                    columns,
                                    rows,
                                    row_height_px: 24.0,
                                    viewport_height_px: grid_height,
                                    on_cell_edit: move |edit: GridCellEdit| {
                                        let mut app = state.write();
                                        if let Err(err) = app.apply_param_edit(&edit.row_id, &edit.value) {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                }
                                for param in params.iter().filter(|p| p.error.is_some()) {
                                    if let Some(ref err) = param.error {
                                        div {
                                            key: "param-err-{param.name}",
                                            class: "param-err-text",
                                            "{param.name}: {err}"
                                        }
                                    }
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
