//! Collapsible Left Sidebar (`244 px`) with Features tree, Rollback bar, Bodies list,
//! Parameters & Configs table, and Release/Store footer.

use std::collections::{BTreeMap, BTreeSet};

use calibr::model::LifecycleState;
use calibr_axp::StudioAction;
use dioxus_native::prelude::dioxus_html::input_data::keyboard_types::{
    Key as KbKey, NamedKey as KbNamedKey,
};
use dioxus_native::prelude::*;

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::sim_browser::SimBrowser;
use crate::components::widgets::{
    GridCellEdit, GridColumnSpec, GridRowData, PopoverSelect, SelectOption, VirtualDataGrid,
    VirtualTree, VirtualTreeNode,
};
use crate::state::{MakerShapeKind, SidebarDragItem, StudioState, WorkspaceMode, WorkspaceProfile};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

fn render_active_rollback_bar(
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

/// Left Studio browser panel (`244 px`).
#[component]
pub fn Sidebar() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mut selected_param = use_signal(|| None::<String>);
    let mut show_add_param = use_signal(|| false);
    let mut new_param_name = use_signal(String::new);
    let mut new_param_expr = use_signal(String::new);

    if state.read().workspace == WorkspaceMode::Sim {
        return rsx! {
            SimBrowser {}
        };
    }

    let (
        features,
        rollback_index,
        collapsed_features,
        renaming_feature,
        hovered_feature_id,
        cst_features,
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
            app.collapsed_features.clone(),
            app.renaming_feature.clone(),
            app.hovered_feature_id,
            app.history
                .doc
                .features()
                .into_iter()
                .map(|d| {
                    (
                        d.id.0,
                        d.kind.clone(),
                        d.deps.iter().map(|p| p.0).collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>(),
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
                        {
                            let mut parent_deps: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
                            let mut child_deps: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
                            let mut sketch_ids: BTreeSet<u64> = BTreeSet::new();
                            let mut sketch_owner: BTreeMap<u64, u64> = BTreeMap::new();
                            for (fid, kind, _) in &cst_features {
                                if kind == "sketch" {
                                    sketch_ids.insert(*fid);
                                }
                            }
                            for (fid, _, deps) in &cst_features {
                                for &dep in deps {
                                    parent_deps.entry(*fid).or_default().push(dep);
                                    child_deps.entry(dep).or_default().push(*fid);
                                    if sketch_ids.contains(&dep) {
                                        sketch_owner.entry(dep).or_insert(*fid);
                                    }
                                }
                            }
                            let mut nested_sketches_by_owner: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
                            for (idx, feat) in features.iter().enumerate() {
                                if let Some(&owner) = sketch_owner.get(&feat.id) {
                                    nested_sketches_by_owner.entry(owner).or_default().push(idx);
                                }
                            }

                            let hovered_parents: BTreeSet<u64> = hovered_feature_id
                                .and_then(|hid| parent_deps.get(&hid))
                                .map(|v| v.iter().copied().collect())
                                .unwrap_or_default();
                            let hovered_children: BTreeSet<u64> = hovered_feature_id
                                .and_then(|hid| child_deps.get(&hid))
                                .map(|v| v.iter().copied().collect())
                                .unwrap_or_default();

                            let mut feat_nodes: Vec<VirtualTreeNode> = Vec::with_capacity(features.len());
                            let mut extra_row_classes: BTreeMap<String, String> = BTreeMap::new();
                            let mut row_fid_map: BTreeMap<String, u64> = BTreeMap::new();
                            let mut visible_fids: Vec<u64> = Vec::new();
                            let mut rollback_after_node_id: Option<String> = None;

                            for (idx, feat) in features.iter().enumerate() {
                                if sketch_owner.contains_key(&feat.id) {
                                    if rollback_index == Some(idx) {
                                        rollback_after_node_id = feat_nodes.last().map(|n| n.id.clone());
                                    }
                                    continue;
                                }
                                let node_id = format!("f.{}", feat.id);
                                let children = nested_sketches_by_owner.get(&feat.id);
                                let has_children = children.is_some_and(|c| !c.is_empty());
                                let is_expanded = !collapsed_features.contains(&feat.id);
                                let (badge, badge_tone) = if feat.has_error {
                                    (Some("ERR".to_owned()), Some("err".to_owned()))
                                } else if feat.suppressed {
                                    (Some("OFF".to_owned()), Some("warn".to_owned()))
                                } else {
                                    (None, None)
                                };
                                let mut cls_parts = Vec::new();
                                if feat.suppressed {
                                    cls_parts.push("suppressed");
                                }
                                if feat.rolled_back {
                                    cls_parts.push("rolled-back");
                                }
                                if hovered_parents.contains(&feat.id) {
                                    cls_parts.push("is-parent-highlight");
                                }
                                if hovered_children.contains(&feat.id) {
                                    cls_parts.push("is-child-highlight");
                                }
                                if !cls_parts.is_empty() {
                                    extra_row_classes.insert(node_id.clone(), cls_parts.join(" "));
                                }
                                row_fid_map.insert(node_id.clone(), feat.id);
                                visible_fids.push(feat.id);
                                feat_nodes.push(VirtualTreeNode {
                                    id: node_id.clone(),
                                    label: feat.label.clone(),
                                    depth: 0,
                                    has_children,
                                    expanded: is_expanded,
                                    selected: feat.is_selected,
                                    badge,
                                    badge_tone,
                                });
                                if rollback_index == Some(idx) {
                                    rollback_after_node_id = Some(node_id.clone());
                                }
                                if is_expanded && let Some(child_indices) = children {
                                    for &cidx in child_indices {
                                        if let Some(child) = features.get(cidx) {
                                            let child_nid = format!("f.{}", child.id);
                                            let mut c_cls = Vec::new();
                                            if child.suppressed {
                                                c_cls.push("suppressed");
                                            }
                                            if child.rolled_back {
                                                c_cls.push("rolled-back");
                                            }
                                            if hovered_parents.contains(&child.id) {
                                                c_cls.push("is-parent-highlight");
                                            }
                                            if hovered_children.contains(&child.id) {
                                                c_cls.push("is-child-highlight");
                                            }
                                            if !c_cls.is_empty() {
                                                extra_row_classes.insert(child_nid.clone(), c_cls.join(" "));
                                            }
                                            row_fid_map.insert(child_nid.clone(), child.id);
                                            visible_fids.push(child.id);
                                            feat_nodes.push(VirtualTreeNode {
                                                id: child_nid,
                                                label: child.label.clone(),
                                                depth: 1,
                                                has_children: false,
                                                expanded: false,
                                                selected: child.is_selected,
                                                badge: child.has_error.then(|| "ERR".to_owned()),
                                                badge_tone: child.has_error.then(|| "err".to_owned()),
                                            });
                                        }
                                    }
                                }
                            }

                            let feat_by_id: BTreeMap<u64, _> =
                                features.iter().map(|f| (f.id, f.clone())).collect();
                            let ordered_root_fids: Vec<u64> = features.iter().map(|f| f.id).collect();
                            let tree_height = ((feat_nodes.len().min(10) as f32) * 26.0
                                + if rollback_after_node_id.is_some() { 24.0 } else { 0.0 })
                            .max(52.0);
                            let row_fid_select = row_fid_map.clone();
                            let row_fid_toggle = row_fid_map.clone();
                            let row_fid_hover = row_fid_map.clone();
                            let row_fid_dbl = row_fid_map.clone();
                            let row_fid_label = row_fid_map.clone();
                            let row_fid_trail = row_fid_map.clone();
                            let feat_by_id_label = feat_by_id.clone();
                            let feat_by_id_trail = feat_by_id.clone();
                            let feat_by_id_select = feat_by_id.clone();
                            let visible_fids_reorder = visible_fids.clone();
                            let renaming_snapshot = renaming_feature.clone();
                            let rb_after_id = rollback_after_node_id.clone();
                            let rb_fids_up = ordered_root_fids.clone();
                            let rb_fids_down = ordered_root_fids.clone();

                            let show_top_rollback =
                                rollback_index.is_some() && rollback_after_node_id.is_none();
                            let rb_top_up = ordered_root_fids.clone();
                            let rb_top_down = ordered_root_fids.clone();

                            rsx! {
                                if show_top_rollback {
                                    {render_active_rollback_bar(
                                        state,
                                        bridge,
                                        rollback_index,
                                        rb_top_up,
                                        rb_top_down,
                                    )}
                                }
                                VirtualTree {
                                    id: "sidebar.features.tree".to_owned(),
                                    nodes: feat_nodes,
                                    row_height_px: 26.0,
                                    viewport_height_px: tree_height,
                                    extra_row_classes,
                                    on_toggle: move |node_id: String| {
                                        if let Some(&fid) = row_fid_toggle.get(&node_id) {
                                            let mut app = state.write();
                                            let _ = app.dispatch_human_action(
                                                &StudioAction::SidebarToggleFeatureExpanded {
                                                    feature_id: fid,
                                                },
                                            );
                                            sync_bridge(&bridge.read(), &app);
                                        }
                                    },
                                    on_select: move |node_id: String| {
                                        if let Some(&fid) = row_fid_select.get(&node_id) {
                                            let mut app = state.write();
                                            let _ = app.dispatch_human_action(
                                                &StudioAction::SidebarSelectFeature {
                                                    feature_id: fid,
                                                },
                                            );
                                            sync_bridge(&bridge.read(), &app);
                                        }
                                    },
                                    on_hover: move |maybe_nid: Option<String>| {
                                        let next_hover = maybe_nid.and_then(|nid| row_fid_hover.get(&nid).copied());
                                        let cur = state.read().hovered_feature_id;
                                        if cur != next_hover {
                                            state.write().hovered_feature_id = next_hover;
                                        }
                                    },
                                    on_double_click: move |node_id: String| {
                                        if let Some(&fid) = row_fid_dbl.get(&node_id)
                                            && let Some(feat) = feat_by_id_select.get(&fid)
                                        {
                                            state.write().renaming_feature = Some((fid, feat.label.clone()));
                                        }
                                    },
                                    on_reorder: move |(from_idx, to_idx): (usize, usize)| {
                                        let Some(&moved_fid) = visible_fids_reorder.get(from_idx) else {
                                            return;
                                        };
                                        let before_fid = if to_idx > from_idx {
                                            visible_fids_reorder.get(to_idx + 1).copied()
                                        } else {
                                            visible_fids_reorder.get(to_idx).copied()
                                        };
                                        let mut app = state.write();
                                        if let Err(err) = app.dispatch_human_action(
                                            &StudioAction::SidebarMoveFeatureBefore {
                                                feature_id: moved_fid,
                                                before_feature_id: before_fid,
                                            },
                                        ) {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    render_label: Callback::new(move |node_id: String| {
                                        let Some(&fid) = row_fid_label.get(&node_id) else {
                                            return rsx! { span { class: "virtual-tree-label", "{node_id}" } };
                                        };
                                        let Some(feat) = feat_by_id_label.get(&fid) else {
                                            return rsx! { span { class: "virtual-tree-label", "{node_id}" } };
                                        };
                                        if let Some((ren_fid, ref draft)) = renaming_snapshot
                                            && ren_fid == fid
                                        {
                                            let draft_val = draft.clone();
                                            let input_id = format!("sidebar.feature.{fid}.rename_input");
                                            return rsx! {
                                                input {
                                                    id: "{input_id}",
                                                    class: "tree-rename-input",
                                                    value: "{draft_val}",
                                                    autofocus: true,
                                                    onclick: move |evt| evt.stop_propagation(),
                                                    oninput: move |evt| {
                                                        if let Some((_, ref mut d)) = state.write().renaming_feature {
                                                            *d = evt.value();
                                                        }
                                                    },
                                                    onkeydown: move |evt| {
                                                        if evt.key() == KbKey::Named(KbNamedKey::Enter) {
                                                            evt.stop_propagation();
                                                            let mut app = state.write();
                                                            let next_name = app
                                                                .renaming_feature
                                                                .as_ref()
                                                                .map(|(_, s)| s.clone())
                                                                .unwrap_or_default();
                                                            if let Err(err) = app.dispatch_human_action(
                                                                &StudioAction::SidebarRenameFeature {
                                                                    feature_id: fid,
                                                                    name: next_name,
                                                                },
                                                            ) {
                                                                app.toast = Some((true, format!("{err}")));
                                                            }
                                                            app.renaming_feature = None;
                                                            sync_bridge(&bridge.read(), &app);
                                                        } else if evt.key() == KbKey::Named(KbNamedKey::Escape) {
                                                            evt.stop_propagation();
                                                            state.write().renaming_feature = None;
                                                        }
                                                    },
                                                }
                                            };
                                        }
                                        rsx! {
                                            CadIconSvg { icon: feat.icon, size: 13 }
                                            span {
                                                class: "virtual-tree-label",
                                                title: "{feat.label}",
                                                "{feat.label}"
                                            }
                                        }
                                    }),
                                    render_trailing: Callback::new(move |node_id: String| {
                                        let Some(&fid) = row_fid_trail.get(&node_id) else {
                                            return rsx! {};
                                        };
                                        let Some(feat) = feat_by_id_trail.get(&fid) else {
                                            return rsx! {};
                                        };
                                        let suppress_id = format!("sidebar.feature.{fid}.suppress");
                                        let rollback_btn_id = format!("sidebar.feature.{fid}.rollback");
                                        let feat_name = feat.label.clone();
                                        let is_suppressed = feat.suppressed;
                                        let is_rb_here = rb_after_id.as_deref() == Some(node_id.as_str());
                                        rsx! {
                                            button {
                                                id: "{suppress_id}",
                                                class: if is_suppressed {
                                                    "sidebar-action-btn is-active"
                                                } else {
                                                    "sidebar-action-btn"
                                                },
                                                title: if is_suppressed { "Unsuppress feature" } else { "Suppress feature" },
                                                onclick: move |evt| {
                                                    evt.stop_propagation();
                                                    let mut app = state.write();
                                                    if let Err(err) = app.dispatch_human_action(
                                                        &StudioAction::SidebarSetFeatureSuppressed {
                                                            feature_id: fid,
                                                            suppressed: !is_suppressed,
                                                            cascade: is_suppressed,
                                                        },
                                                    ) {
                                                        app.toast = Some((true, format!("{err}")));
                                                    }
                                                    sync_bridge(&bridge.read(), &app);
                                                },
                                                if is_suppressed { "◉" } else { "⊘" }
                                            }
                                            button {
                                                class: "sidebar-mention-btn",
                                                title: "Reference feature in Assistant",
                                                onmousedown: move |evt| evt.stop_propagation(),
                                                onclick: move |evt| {
                                                    evt.stop_propagation();
                                                    state.write().assistant_attach_dragged_item(
                                                        SidebarDragItem::Feature {
                                                            name: feat_name.clone(),
                                                            id: fid,
                                                        },
                                                    );
                                                },
                                                CadIconSvg { icon: CadIcon::Mention, size: 11 }
                                            }
                                            button {
                                                id: "{rollback_btn_id}",
                                                class: if is_rb_here {
                                                    "sidebar-action-btn sidebar-rollback-btn is-active"
                                                } else {
                                                    "sidebar-action-btn sidebar-rollback-btn"
                                                },
                                                title: "Set Rollback Here",
                                                onclick: move |evt| {
                                                    evt.stop_propagation();
                                                    let mut app = state.write();
                                                    let target = if is_rb_here { None } else { Some(fid) };
                                                    if let Err(err) = app.dispatch_human_action(
                                                        &StudioAction::SidebarSetRollback {
                                                            feature_id: target,
                                                        },
                                                    ) {
                                                        app.toast = Some((true, format!("{err}")));
                                                    }
                                                    sync_bridge(&bridge.read(), &app);
                                                },
                                                CadIconSvg { icon: CadIcon::Rollback, size: 12 }
                                            }
                                        }
                                    }),
                                    render_after_row: Callback::new(move |node_id: String| {
                                        if rollback_after_node_id.as_deref() != Some(node_id.as_str()) {
                                            return rsx! {};
                                        }
                                        render_active_rollback_bar(
                                            state,
                                            bridge,
                                            rollback_index,
                                            rb_fids_up.clone(),
                                            rb_fids_down.clone(),
                                        )
                                    }),
                                }
                                if rollback_index.is_none() && !ordered_root_fids.is_empty() {
                                    div {
                                        id: "sidebar.rollback_bar",
                                        class: "rollback-bar is-tail",
                                        div { class: "rollback-line" }
                                        button {
                                            id: "sidebar.rollback_bar.up",
                                            class: "rollback-step-btn",
                                            title: "Roll back above last feature",
                                            onclick: move |_| {
                                                let mut app = state.write();
                                                let prev = ordered_root_fids
                                                    .len()
                                                    .checked_sub(2)
                                                    .and_then(|pi| ordered_root_fids.get(pi).copied())
                                                    .or_else(|| ordered_root_fids.first().copied());
                                                if let Some(fid) = prev {
                                                    let _ = app.dispatch_human_action(
                                                        &StudioAction::SidebarSetRollback {
                                                            feature_id: Some(fid),
                                                        },
                                                    );
                                                    sync_bridge(&bridge.read(), &app);
                                                }
                                            },
                                            "▲ Rollback"
                                        }
                                    }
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
                                    (Some(child_features.len().to_string()), Some("count".to_owned()))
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
                        div { class: "params-header-actions",
                            button {
                                id: "sidebar.design_table.open",
                                class: "secondary-btn compact-btn",
                                title: "Open FamilyTable Design Table",
                                onclick: move |_| {
                                    let mut app = state.write();
                                    let _ = app.dispatch_human_action(&StudioAction::DesignTableOpen);
                                    sync_bridge(&bridge.read(), &app);
                                },
                                "Design Table"
                            }
                            span { class: "section-count", "{params.len()}" }
                        }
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
                    div { class: "params-actions-row",
                        button {
                            id: "sidebar.params.add",
                            class: "secondary-btn compact-btn",
                            title: if *show_add_param.read() {
                                "Hide new parameter inputs"
                            } else {
                                "Add parameter"
                            },
                            onclick: move |_| {
                                let next = !*show_add_param.read();
                                show_add_param.set(next);
                            },
                            if *show_add_param.read() { "Cancel" } else { "+ Add" }
                        }
                        button {
                            id: "sidebar.params.delete",
                            class: "secondary-btn compact-btn",
                            title: "Delete selected parameter",
                            disabled: selected_param.read().is_none(),
                            onclick: move |_| {
                                let Some(target_name) = selected_param.read().clone() else {
                                    return;
                                };
                                let mut app = state.write();
                                match app.dispatch_human_action(&StudioAction::ParamRemove {
                                    name: target_name,
                                }) {
                                    Ok(_) => {
                                        selected_param.set(None);
                                    }
                                    Err(err) => {
                                        app.toast = Some((true, format!("{err}")));
                                    }
                                }
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Delete"
                        }
                    }
                    if *show_add_param.read() {
                        div { class: "params-add-row",
                            div { class: "params-input-wrap params-name-input",
                                input {
                                    id: "sidebar.params.new_name",
                                    class: "field-input",
                                    r#type: "text",
                                    placeholder: "Name",
                                    value: "{new_param_name}",
                                    onfocus: move |_| {
                                        state.write().text_input_focused = true;
                                    },
                                    onblur: move |_| {
                                        state.write().text_input_focused = false;
                                    },
                                    oninput: move |evt: FormEvent| {
                                        new_param_name.set(evt.value());
                                    },
                                }
                                if new_param_name.read().is_empty() {
                                    span { class: "input-placeholder-overlay", "Name" }
                                }
                            }
                            div { class: "params-input-wrap params-expr-input",
                                input {
                                    id: "sidebar.params.new_expr",
                                    class: "field-input",
                                    r#type: "text",
                                    placeholder: "Expr",
                                    value: "{new_param_expr}",
                                    onfocus: move |_| {
                                        state.write().text_input_focused = true;
                                    },
                                    onblur: move |_| {
                                        state.write().text_input_focused = false;
                                    },
                                    oninput: move |evt: FormEvent| {
                                        new_param_expr.set(evt.value());
                                    },
                                }
                                if new_param_expr.read().is_empty() {
                                    span { class: "input-placeholder-overlay", "Expr" }
                                }
                            }
                            button {
                                id: "sidebar.params.confirm",
                                class: "primary-btn compact-btn",
                                title: "Save parameter",
                                onclick: move |_| {
                                    let name = new_param_name.read().trim().to_owned();
                                    let expr = new_param_expr.read().trim().to_owned();
                                    let mut app = state.write();
                                    match app.add_param(&name, &expr) {
                                        Ok(()) => {
                                            new_param_name.set(String::new());
                                            new_param_expr.set(String::new());
                                            selected_param.set(Some(name));
                                            show_add_param.set(false);
                                        }
                                        Err(err) => {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                    }
                                    sync_bridge(&bridge.read(), &app);
                                },
                                "Save"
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
                                    width_px: 68.0,
                                    editable: false,
                                    numeric: false,
                                },
                                GridColumnSpec {
                                    key: "expr".to_owned(),
                                    title: "Expr".to_owned(),
                                    width_px: 76.0,
                                    editable: true,
                                    numeric: false,
                                },
                                GridColumnSpec {
                                    key: "value".to_owned(),
                                    title: "Value".to_owned(),
                                    width_px: 74.0,
                                    editable: false,
                                    numeric: true,
                                },
                            ];
                            let rows: Vec<GridRowData> = params
                                .iter()
                                .map(|param| GridRowData {
                                    id: param.name.clone(),
                                    cells: vec![
                                        param.name.clone(),
                                        param.expr.clone(),
                                        param.value.clone(),
                                    ],
                                })
                                .collect();
                            let grid_height = ((rows.len().min(8) as f32) * 24.0).max(48.0);
                            let selected_row_id = selected_param.read().clone();
                            rsx! {
                                VirtualDataGrid {
                                    id: "sidebar.params.grid".to_owned(),
                                    columns,
                                    rows,
                                    row_height_px: 24.0,
                                    viewport_height_px: grid_height,
                                    selected_row_id,
                                    on_row_click: move |row_id: String| {
                                        selected_param.set(Some(row_id));
                                    },
                                    on_cell_edit: move |edit: GridCellEdit| {
                                        if edit.col_key != "expr" {
                                            return;
                                        }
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
