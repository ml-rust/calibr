//! Parametric Model & Maker Browser view for the left sidebar.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use calibr::assembly::BomKind;
use calibr::model::{BodyId, FeatureId, PatchOp};
use calibr::view::{DiffHighlight, DiffTag};
use calibr_axp::StudioAction;
use dioxus_native::prelude::dioxus_html::input_data::keyboard_types::{
    Key as KbKey, NamedKey as KbNamedKey,
};
use dioxus_native::prelude::*;

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::root::LiveMountedNodes;
use crate::components::widgets::{
    GridCellEdit, GridColumnSpec, GridRowData, OverlayPortalState, PopoverRegistry, PopoverSelect,
    SelectOption, VirtualDataGrid, VirtualTree, VirtualTreeNode,
};
use crate::state::{
    BodyTreeRow, FeatureTreeRow, InspectorPanel, MakerShapeKind, ParamRow, SidebarDragItem,
    StudioState, WorkspaceMode, WorkspaceProfile,
};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

use super::model_browser_sections::{
    AssemblyComponentRow, AssemblyMateRow, ExplodeStepRow, NamedSelRow, RefGeomRow, SheetBendRow,
    is_curve_feature_kind, is_surface_feature_kind, render_assembly_sections,
    render_named_selections_section, render_reference_geometry_section,
    render_sheet_metal_sections, render_surface_sections,
};
use super::{
    AnchorMap, close_sidebar_popovers, dispatch_sketch_start, is_popover_open, matches_filter,
    open_sidebar_popover, register_mounted_node_opt, register_sidebar_popover,
    render_active_rollback_bar, render_browser_filter_bar,
};

pub(super) struct ModelBrowserSnapshot {
    workspace: WorkspaceMode,
    browser_title: &'static str,
    root_doc_label: String,
    features: Vec<FeatureTreeRow>,
    rollback_index: Option<usize>,
    collapsed_features: BTreeSet<u64>,
    renaming_feature: Option<(u64, String)>,
    hovered_feature_id: Option<u64>,
    cst_features: Vec<(u64, String, Vec<u64>)>,
    bodies: Vec<BodyTreeRow>,
    pub(super) selected_bodies: BTreeSet<BodyId>,
    isolated_body: Option<BodyId>,
    params: Vec<ParamRow>,
    configs: Vec<String>,
    active_config: String,
    active_profile: WorkspaceProfile,
    hole_bodies: BTreeSet<u64>,
    open_popover_id: Option<String>,
    feature_diff_badges: BTreeMap<u64, (&'static str, &'static str)>,
    body_diff_badges: BTreeMap<u64, (&'static str, &'static str)>,
    reference_geometry: Vec<RefGeomRow>,
    named_selections: Vec<NamedSelRow>,
    pub(super) assembly_components: Vec<AssemblyComponentRow>,
    pub(super) assembly_mates: Vec<AssemblyMateRow>,
    pub(super) explode_steps: Vec<ExplodeStepRow>,
    pub(super) exploded_view: bool,
    pub(super) explode_factor: f64,
    pub(super) bom_line_count: Option<usize>,
    pub(super) bom_kind_label: &'static str,
    pub(super) is_bom_open: bool,
    pub(super) is_explode_open: bool,
    pub(super) sheet_rule_summary: String,
    pub(super) sheet_base_feature_id: Option<u64>,
    pub(super) sheet_bends: Vec<SheetBendRow>,
    pub(super) flat_pattern_summary: Option<(f64, f64, usize)>,
    pub(super) surface_curves: Vec<(u64, String)>,
    pub(super) surface_features: Vec<FeatureTreeRow>,
    pub(super) surface_bodies: Vec<BodyTreeRow>,
}

fn is_subtractive_feature_kind(kind: &str) -> bool {
    matches!(
        kind.to_ascii_lowercase().as_str(),
        "cut"
            | "extrude_cut"
            | "revolve_cut"
            | "hole"
            | "pocket"
            | "slot"
            | "chamfer"
            | "shell"
            | "boolean_subtract"
            | "split"
            | "trim"
    )
}

fn doc_feature_body(app: &StudioState, fid: FeatureId) -> Option<BodyId> {
    app.history
        .doc
        .features()
        .into_iter()
        .find(|f| f.id == fid)
        .and_then(|f| f.body)
}

type DiffBadgeMap = BTreeMap<u64, (&'static str, &'static str)>;

fn collect_pending_patch_tree_badges(app: &StudioState) -> (DiffBadgeMap, DiffBadgeMap) {
    let Some(pending) = app.copilot.pending_patch.as_ref() else {
        return (BTreeMap::new(), BTreeMap::new());
    };
    let mut feature_badges: DiffBadgeMap = BTreeMap::new();
    let mut body_badges: DiffBadgeMap = BTreeMap::new();

    for op in &pending.patch.ops {
        match op {
            PatchOp::InsertFeature { feature, .. } => {
                let body_badge = if is_subtractive_feature_kind(&feature.kind) {
                    ("−", "err")
                } else {
                    ("+", "ok")
                };
                feature_badges.insert(feature.id.0, ("+", "ok"));
                if let Some(bid) = feature.body {
                    body_badges.insert(bid.0, body_badge);
                }
            }
            PatchOp::RemoveFeature(fid) => {
                feature_badges.insert(fid.0, ("−", "err"));
                if let Some(bid) = doc_feature_body(app, *fid) {
                    body_badges.insert(bid.0, ("−", "err"));
                }
            }
            PatchOp::SetFeatureSuppressed {
                feature_id,
                suppressed,
            } => {
                let badge = if *suppressed {
                    ("−", "err")
                } else {
                    ("+", "ok")
                };
                feature_badges.insert(feature_id.0, badge);
                if let Some(bid) = doc_feature_body(app, *feature_id) {
                    body_badges.insert(bid.0, badge);
                }
            }
            PatchOp::UpdateFeatureParam { feature_id, .. }
            | PatchOp::RenameFeature { feature_id, .. }
            | PatchOp::MoveFeatureBefore { feature_id, .. } => {
                feature_badges.entry(feature_id.0).or_insert(("Δ", "warn"));
                if let Some(bid) = doc_feature_body(app, *feature_id) {
                    body_badges.entry(bid.0).or_insert(("Δ", "warn"));
                }
            }
            PatchOp::SetFeatureBody { feature_id, body } => {
                feature_badges.entry(feature_id.0).or_insert(("Δ", "warn"));
                if let Some(old_bid) = doc_feature_body(app, *feature_id) {
                    body_badges.entry(old_bid.0).or_insert(("Δ", "warn"));
                }
                if let Some(new_bid) = *body {
                    body_badges.entry(new_bid.0).or_insert(("Δ", "warn"));
                }
            }
            PatchOp::UpsertBody { id, .. } => {
                let exists = app.bodies.iter().any(|b| b.id == id.0);
                body_badges.entry(id.0).or_insert(if exists {
                    ("Δ", "warn")
                } else {
                    ("+", "ok")
                });
            }
            PatchOp::RemoveBody(id) => {
                body_badges.insert(id.0, ("−", "err"));
            }
            PatchOp::UpsertParam { name, .. } | PatchOp::RemoveParam(name) => {
                for feat in app.history.doc.features() {
                    if feat.params.values().any(|v| v.contains(name.as_str())) {
                        feature_badges.entry(feat.id.0).or_insert(("Δ", "warn"));
                    }
                }
            }
            PatchOp::UpsertConfig(_)
            | PatchOp::RemoveConfig(_)
            | PatchOp::SetActiveConfig(_)
            | PatchOp::SetHeaderUnits(_)
            | PatchOp::SetRollbackCursor(_)
            | PatchOp::SetLifecycle(_) => {}
        }
    }

    for (bid, sbody) in &app.copilot.preview_ghost_bodies {
        let badge = match (sbody.diff_highlight, sbody.diff_tag) {
            (_, DiffTag::Modified) => Some(("Δ", "warn")),
            (DiffHighlight::Added, _) | (_, DiffTag::Added) => Some(("+", "ok")),
            (DiffHighlight::Removed, _) | (_, DiffTag::Removed) => Some(("−", "err")),
            (DiffHighlight::None, DiffTag::Unchanged) => None,
        };
        if let Some(b) = badge {
            body_badges.entry(bid.0).or_insert(b);
        }
    }

    (feature_badges, body_badges)
}

fn render_tail_rollback_bar(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    portal: Option<Signal<OverlayPortalState>>,
    ordered_root_fids: Vec<u64>,
) -> Element {
    rsx! {
        div {
            id: "sidebar.rollback_bar",
            class: "rollback-bar is-tail",
            div { class: "rollback-line" }
            button {
                id: "sidebar.rollback_bar.up",
                class: "rollback-step-btn rollback-end-label",
                title: "Roll back above last feature",
                onclick: move |evt| {
                    evt.stop_propagation();
                    close_sidebar_popovers(state, portal);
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
                "End of history"
            }
        }
    }
}

fn render_maker_shape_bin(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    hole_bodies: &BTreeSet<u64>,
) -> Element {
    let hole_btn_cls = if hole_bodies.is_empty() {
        "maker-action-btn"
    } else {
        "maker-action-btn active"
    };
    rsx! {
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
                    class: "{hole_btn_cls}",
                    title: "Toggle Solid / Hole role (H)",
                    onclick: move |_| {
                        let mut app = state.write();
                        if let Err(err) = app.dispatch_human_action(&StudioAction::SidebarMakerToggleHole) {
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
                        if let Err(err) = app.dispatch_human_action(&StudioAction::SidebarMakerGroup) {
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
                        if let Err(err) = app.dispatch_human_action(&StudioAction::SidebarMakerAlign) {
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
                        if let Err(err) = app.dispatch_human_action(&StudioAction::SidebarMakerDropToWorkplane) {
                            app.toast = Some((true, format!("Drop failed: {err}")));
                        }
                        sync_bridge(&bridge.read(), &app);
                    },
                    "Drop (D)"
                }
            }
        }
    }
}

fn render_origin_section(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: Option<LiveMountedNodes>,
    portal: Option<Signal<OverlayPortalState>>,
    mut origin_open: Signal<bool>,
    mut selected_origin_plane: Signal<Option<&'static str>>,
    filter_q: &str,
) -> Element {
    let is_filtering = !filter_q.is_empty();
    let planes: Vec<(&'static str, &'static str)> =
        [("xy", "XY Plane"), ("xz", "XZ Plane"), ("yz", "YZ Plane")]
            .into_iter()
            .filter(|(_, label)| matches_filter(filter_q, label))
            .collect();
    if is_filtering && !matches_filter(filter_q, "origin") && planes.is_empty() {
        return rsx! {};
    }
    let expanded = *origin_open.read() || (is_filtering && !planes.is_empty());
    let cur_selected = *selected_origin_plane.read();

    rsx! {
        div {
            id: "model.node.origin",
            class: "browser-row browser-depth-1",
            onmounted: move |evt| {
                register_mounted_node_opt(mounted_nodes, state, "model.node.origin", evt.data());
            },
            onclick: move |_| {
                close_sidebar_popovers(state, portal);
                let cur = *origin_open.read();
                origin_open.set(!cur);
            },
            span { class: "browser-row-chevron",
                CadIconSvg {
                    icon: if expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                    size: 14,
                }
            }
            span { class: "browser-row-icon",
                CadIconSvg { icon: CadIcon::Origin, size: 16 }
            }
            span { class: "browser-row-label", "Origin" }
        }
        if expanded {
            for (plane_key, plane_label) in planes {
                div {
                    key: "origin-plane-{plane_key}",
                    id: "model.origin.{plane_key}",
                    class: if cur_selected == Some(plane_key) {
                        "browser-row browser-depth-2 selected"
                    } else {
                        "browser-row browser-depth-2"
                    },
                    onclick: move |_| {
                        close_sidebar_popovers(state, portal);
                        selected_origin_plane.set(Some(plane_key));
                        state.write().selection_label = plane_label.to_owned();
                    },
                    ondoubleclick: move |_| {
                        dispatch_sketch_start(state, bridge, portal, plane_key);
                    },
                    span { class: "browser-row-leaf-spacer" }
                    span { class: "browser-row-icon",
                        CadIconSvg { icon: CadIcon::Face, size: 15 }
                    }
                    span { class: "browser-row-label", "{plane_label}" }
                    div { class: "browser-row-actions is-hover-reveal",
                        button {
                            id: "model.origin.{plane_key}.sketch",
                            class: "browser-icon-btn add",
                            title: "New Sketch on {plane_label}",
                            onclick: move |evt| {
                                evt.stop_propagation();
                                dispatch_sketch_start(state, bridge, portal, plane_key);
                            },
                            CadIconSvg { icon: CadIcon::Plus, size: 13 }
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_parameters_section(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: Option<LiveMountedNodes>,
    portal: Option<Signal<OverlayPortalState>>,
    mut popover_registry: Option<PopoverRegistry>,
    mounted_anchors: AnchorMap,
    mut params_open: Signal<bool>,
    mut selected_param: Signal<Option<String>>,
    mut show_add_param: Signal<bool>,
    mut new_param_name: Signal<String>,
    mut new_param_expr: Signal<String>,
    params: &[ParamRow],
    open_popover_id: &Option<String>,
    filter_q: &str,
) -> Element {
    let is_filtering = !filter_q.is_empty();
    let filtered_params: Vec<ParamRow> = params
        .iter()
        .filter(|p| {
            matches_filter(filter_q, &p.name)
                || matches_filter(filter_q, &p.expr)
                || matches_filter(filter_q, &p.value)
        })
        .cloned()
        .collect();
    if is_filtering
        && !matches_filter(filter_q, "parameters")
        && filtered_params.is_empty()
        && !*show_add_param.read()
    {
        return rsx! {};
    }

    let mut more_opts = vec![
        SelectOption::new("design_table", "Design Table...")
            .with_semantic_id("sidebar.design-table"),
        SelectOption::new("add_param", "New Parameter"),
    ];
    if selected_param.read().is_some() {
        more_opts.push(SelectOption::new("delete_param", "Delete Selected"));
    }

    let params_more_select = Callback::new(move |value: String| match value.as_str() {
        "design_table" => {
            let mut app = state.write();
            let _ = app.dispatch_human_action(&StudioAction::DesignTableOpen);
            sync_bridge(&bridge.read(), &app);
        }
        "add_param" => {
            params_open.set(true);
            show_add_param.set(true);
        }
        "delete_param" => {
            let target_opt = selected_param.read().clone();
            if let Some(target_name) = target_opt {
                let mut app = state.write();
                match app.dispatch_human_action(&StudioAction::ParamRemove { name: target_name }) {
                    Ok(_) => selected_param.set(None),
                    Err(err) => app.toast = Some((true, format!("{err}"))),
                }
                sync_bridge(&bridge.read(), &app);
            }
        }
        _ => {}
    });

    register_sidebar_popover(
        &mut popover_registry,
        "sidebar.params.more",
        more_opts.clone(),
        184.0,
        params_more_select,
    );

    let more_open = is_popover_open(portal, open_popover_id, "sidebar.params.more");
    let add_active = *show_add_param.read();
    let has_content = !params.is_empty() || add_active;
    let expanded =
        *params_open.read() || add_active || (is_filtering && !filtered_params.is_empty());

    let anchors_more = mounted_anchors.clone();
    let anchors_more_click = mounted_anchors;

    rsx! {
        div {
            id: "model.node.parameters",
            class: "browser-row browser-depth-1",
            onmounted: move |evt| {
                register_mounted_node_opt(mounted_nodes, state, "model.node.parameters", evt.data());
            },
            onclick: move |_| {
                close_sidebar_popovers(state, portal);
                let cur = *params_open.read();
                params_open.set(!cur);
            },
            if has_content {
                span { class: "browser-row-chevron",
                    CadIconSvg {
                        icon: if expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                        size: 14,
                    }
                }
            } else {
                span { class: "browser-row-chevron",
                    CadIconSvg { icon: CadIcon::ChevronRight, size: 14 }
                }
            }
            span { class: "browser-row-icon",
                CadIconSvg { icon: CadIcon::Parameter, size: 16 }
            }
            span { class: "browser-row-label", "Parameters ({params.len()})" }
            div { class: "browser-row-actions",
                button {
                    id: "sidebar.params.add",
                    class: if add_active { "browser-icon-btn add active" } else { "browser-icon-btn add" },
                    title: if add_active { "Hide new parameter inputs" } else { "Add parameter" },
                    onmounted: move |evt| {
                        register_mounted_node_opt(
                            mounted_nodes,
                            state,
                            "sidebar.params.add",
                            evt.data(),
                        );
                    },
                    onclick: move |evt| {
                        evt.stop_propagation();
                        close_sidebar_popovers(state, portal);
                        let next = !*show_add_param.read();
                        if next {
                            params_open.set(true);
                        }
                        show_add_param.set(next);
                    },
                    CadIconSvg { icon: CadIcon::Plus, size: 14 }
                }
                button {
                    id: "sidebar.params.more",
                    class: if more_open { "browser-icon-btn open active" } else { "browser-icon-btn" },
                    title: "Parameter actions",
                    onmounted: move |evt| {
                        let data = evt.data();
                        anchors_more
                            .borrow_mut()
                            .insert("sidebar.params.more".to_owned(), data.clone());
                        register_mounted_node_opt(
                            mounted_nodes,
                            state,
                            "sidebar.params.more",
                            data,
                        );
                    },
                    onclick: move |evt| {
                        evt.stop_propagation();
                        let handle = anchors_more_click
                            .borrow()
                            .get("sidebar.params.more")
                            .cloned();
                        open_sidebar_popover(
                            state,
                            portal,
                            "sidebar.params.more",
                            handle,
                            more_opts.clone(),
                            184.0,
                            params_more_select,
                        );
                    },
                    CadIconSvg { icon: CadIcon::MoreHorizontal, size: 14 }
                }
            }
        }

        if expanded && has_content {
            div { class: "browser-nested-block",
                div { class: "browser-params-bar",
                    button {
                        id: "sidebar.design_table.open",
                        class: "secondary-btn compact-btn",
                        title: "Open FamilyTable Design Table",
                        onmounted: move |evt| {
                            register_mounted_node_opt(
                                mounted_nodes,
                                state,
                                "sidebar.design_table.open",
                                evt.data(),
                            );
                        },
                        onclick: move |_| {
                            close_sidebar_popovers(state, portal);
                            let mut app = state.write();
                            let _ = app.dispatch_human_action(&StudioAction::DesignTableOpen);
                            sync_bridge(&bridge.read(), &app);
                        },
                        "Design Table"
                    }
                    button {
                        id: "sidebar.params.delete",
                        class: "secondary-btn compact-btn",
                        title: "Delete selected parameter",
                        disabled: selected_param.read().is_none(),
                        onmounted: move |evt| {
                            register_mounted_node_opt(
                                mounted_nodes,
                                state,
                                "sidebar.params.delete",
                                evt.data(),
                            );
                        },
                        onclick: move |_| {
                            close_sidebar_popovers(state, portal);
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

                if add_active {
                    div { class: "params-add-row",
                        div { class: "params-input-wrap params-name-input",
                            input {
                                id: "sidebar.params.new_name",
                                class: "field-input",
                                placeholder: "name",
                                value: "{new_param_name.read()}",
                                onfocus: move |_| {
                                    state.write().text_input_focused = true;
                                },
                                onblur: move |_| {
                                    state.write().text_input_focused = false;
                                },
                                oninput: move |evt| {
                                    new_param_name.set(evt.value());
                                },
                                onkeydown: move |evt| {
                                    if evt.key() == KbKey::Named(KbNamedKey::Escape) {
                                        show_add_param.set(false);
                                        state.write().text_input_focused = false;
                                    }
                                },
                            }
                        }
                        div { class: "params-input-wrap params-expr-input",
                            input {
                                id: "sidebar.params.new_expr",
                                class: "field-input",
                                placeholder: "10mm",
                                value: "{new_param_expr.read()}",
                                onfocus: move |_| {
                                    state.write().text_input_focused = true;
                                },
                                onblur: move |_| {
                                    state.write().text_input_focused = false;
                                },
                                oninput: move |evt| {
                                    new_param_expr.set(evt.value());
                                },
                                onkeydown: move |evt| {
                                    if evt.key() == KbKey::Named(KbNamedKey::Escape) {
                                        show_add_param.set(false);
                                        state.write().text_input_focused = false;
                                    }
                                },
                            }
                        }
                        button {
                            id: "sidebar.params.confirm",
                            class: "primary-btn compact-btn",
                            onclick: move |_| {
                                let name = new_param_name.read().trim().to_owned();
                                let expr = new_param_expr.read().trim().to_owned();
                                let mut app = state.write();
                                app.text_input_focused = false;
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

                if !filtered_params.is_empty() {
                    {
                        let columns = vec![
                            GridColumnSpec {
                                key: "name".to_owned(),
                                title: "Name".to_owned(),
                                width_px: 88.0,
                                editable: false,
                                numeric: false,
                            },
                            GridColumnSpec {
                                key: "expr".to_owned(),
                                title: "Value".to_owned(),
                                width_px: 112.0,
                                editable: true,
                                numeric: false,
                            },
                        ];
                        let rows: Vec<GridRowData> = filtered_params
                            .iter()
                            .map(|param| GridRowData {
                                id: param.name.clone(),
                                cells: vec![param.name.clone(), param.expr.clone()],
                            })
                            .collect();
                        let grid_height = ((rows.len().min(8) as f32) * 24.0 + 26.0).max(52.0);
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
                            for param in filtered_params.iter().filter(|p| p.error.is_some()) {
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
    }
}

#[allow(clippy::too_many_arguments)]
fn render_configs_section(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: Option<LiveMountedNodes>,
    portal: Option<Signal<OverlayPortalState>>,
    mut configs_open: Signal<bool>,
    configs: &[String],
    active_config: &str,
    filter_q: &str,
) -> Element {
    let is_filtering = !filter_q.is_empty();
    let matching_cfgs: Vec<String> = configs
        .iter()
        .filter(|c| matches_filter(filter_q, c))
        .cloned()
        .collect();
    if is_filtering && !matches_filter(filter_q, "configurations") && matching_cfgs.is_empty() {
        return rsx! {};
    }
    let has_multiple = configs.len() > 1;
    let expanded =
        *configs_open.read() || has_multiple || (is_filtering && !matching_cfgs.is_empty());

    rsx! {
        div {
            id: "model.node.configs",
            class: "browser-row browser-depth-1",
            onmounted: move |evt| {
                register_mounted_node_opt(mounted_nodes, state, "model.node.configs", evt.data());
            },
            onclick: move |_| {
                close_sidebar_popovers(state, portal);
                let cur = *configs_open.read();
                configs_open.set(!cur);
            },
            span { class: "browser-row-chevron",
                if has_multiple || !configs.is_empty() {
                    CadIconSvg {
                        icon: if expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                        size: 14,
                    }
                }
            }
            span { class: "browser-row-icon",
                CadIconSvg { icon: CadIcon::Layers, size: 16 }
            }
            span { class: "browser-row-label", "Configurations" }
            if has_multiple {
                span { class: "virtual-tree-badge", "{active_config}" }
            }
        }

        if expanded {
            for cfg in matching_cfgs {
                {
                    let cfg_click = cfg.clone();
                    let is_active = cfg == active_config;
                    rsx! {
                        div {
                            key: "cfg-{cfg}",
                            class: if is_active {
                                "browser-row browser-depth-2 selected"
                            } else {
                                "browser-row browser-depth-2"
                            },
                            onclick: move |_| {
                                close_sidebar_popovers(state, portal);
                                let mut app = state.write();
                                if let Err(err) = app.dispatch_human_action(
                                    &StudioAction::SidebarApplyConfig { name: cfg_click.clone() },
                                ) {
                                    app.toast = Some((true, format!("{err}")));
                                }
                                sync_bridge(&bridge.read(), &app);
                            },
                            span { class: "browser-row-leaf-spacer" }
                            span { class: "browser-row-icon",
                                CadIconSvg {
                                    icon: if is_active { CadIcon::Check } else { CadIcon::Layers },
                                    size: 14,
                                }
                            }
                            span { class: "browser-row-label", "{cfg}" }
                        }
                    }
                }
            }
            if has_multiple {
                div { class: "browser-nested-block",
                    {
                        let cfg_options: Vec<SelectOption> = configs
                            .iter()
                            .map(|cfg| SelectOption::new(cfg.clone(), cfg.clone()))
                            .collect();
                        rsx! {
                            PopoverSelect {
                                id: "sidebar.config".to_owned(),
                                label: String::new(),
                                options: cfg_options,
                                selected: active_config.to_owned(),
                                compact: true,
                                preferred_width: Some(184.0),
                                on_select: move |cfg_name: String| {
                                    let mut app = state.write();
                                    if let Err(err) = app.dispatch_human_action(
                                        &StudioAction::SidebarApplyConfig { name: cfg_name },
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
        }
    }
}

fn feature_row_classes(
    feat: &FeatureTreeRow,
    hovered_parents: &BTreeSet<u64>,
    hovered_children: &BTreeSet<u64>,
) -> Option<String> {
    let mut parts = Vec::new();
    if feat.suppressed {
        parts.push("suppressed");
    }
    if feat.rolled_back {
        parts.push("rolled-back");
    }
    if hovered_parents.contains(&feat.id) {
        parts.push("is-parent-highlight");
    }
    if hovered_children.contains(&feat.id) {
        parts.push("is-child-highlight");
    }
    (!parts.is_empty()).then(|| parts.join(" "))
}

fn feature_more_callback(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    fid: u64,
    feat_label: String,
    is_suppressed: bool,
    is_rb_here: bool,
) -> Callback<String> {
    Callback::new(move |value: String| match value.as_str() {
        "inspect" => {
            let mut app = state.write();
            let _ =
                app.dispatch_human_action(&StudioAction::SidebarSelectFeature { feature_id: fid });
            app.open_feature_inspector();
            sync_bridge(&bridge.read(), &app);
        }
        "rename" => {
            let mut app = state.write();
            app.renaming_feature = Some((fid, feat_label.clone()));
            app.text_input_focused = true;
        }
        "suppress" => {
            let mut app = state.write();
            if let Err(err) =
                app.dispatch_human_action(&StudioAction::SidebarSetFeatureSuppressed {
                    feature_id: fid,
                    suppressed: !is_suppressed,
                    cascade: is_suppressed,
                })
            {
                app.toast = Some((true, format!("{err}")));
            }
            sync_bridge(&bridge.read(), &app);
        }
        "rollback" => {
            let mut app = state.write();
            let target = if is_rb_here { None } else { Some(fid) };
            if let Err(err) =
                app.dispatch_human_action(&StudioAction::SidebarSetRollback { feature_id: target })
            {
                app.toast = Some((true, format!("{err}")));
            }
            sync_bridge(&bridge.read(), &app);
        }
        "mention" => {
            state
                .write()
                .assistant_attach_dragged_item(SidebarDragItem::Feature {
                    name: feat_label.clone(),
                    id: fid,
                });
        }
        _ => {}
    })
}

#[allow(clippy::too_many_arguments)]
fn render_features_section(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: Option<LiveMountedNodes>,
    portal: Option<Signal<OverlayPortalState>>,
    mut popover_registry: Option<PopoverRegistry>,
    mounted_anchors: AnchorMap,
    mut features_open: Signal<bool>,
    features: &[FeatureTreeRow],
    rollback_index: Option<usize>,
    collapsed_features: &BTreeSet<u64>,
    renaming_feature: &Option<(u64, String)>,
    hovered_feature_id: Option<u64>,
    cst_features: &[(u64, String, Vec<u64>)],
    feature_diff_badges: &DiffBadgeMap,
    open_popover_id: &Option<String>,
    filter_q: &str,
) -> Element {
    let mut parent_deps: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    let mut child_deps: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    let mut sketch_ids: BTreeSet<u64> = BTreeSet::new();
    let mut sketch_owner: BTreeMap<u64, u64> = BTreeMap::new();
    for (fid, kind, _) in cst_features {
        if kind == "sketch" {
            sketch_ids.insert(*fid);
        }
    }
    for (fid, _, deps) in cst_features {
        for &dep in deps {
            parent_deps.entry(*fid).or_default().push(dep);
            child_deps.entry(dep).or_default().push(*fid);
            if sketch_ids.contains(&dep) {
                sketch_owner.entry(dep).or_insert(*fid);
            }
        }
    }
    let mut nested_sketches_by_owner: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    let mut top_level_count = 0usize;
    for (idx, feat) in features.iter().enumerate() {
        if let Some(&owner) = sketch_owner.get(&feat.id) {
            nested_sketches_by_owner.entry(owner).or_default().push(idx);
        } else {
            top_level_count += 1;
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

    let is_filtering = !filter_q.is_empty();
    let mut feat_nodes = Vec::new();
    let mut extra_row_classes: BTreeMap<String, String> = BTreeMap::new();
    let mut row_fid_map: BTreeMap<String, u64> = BTreeMap::new();
    let mut visible_fids = Vec::new();
    let mut rollback_after_node_id: Option<String> = None;

    for (idx, feat) in features.iter().enumerate() {
        if sketch_owner.contains_key(&feat.id) {
            continue;
        }
        let children = nested_sketches_by_owner.get(&feat.id);
        let child_match = children.is_some_and(|c_indices| {
            c_indices.iter().any(|&cidx| {
                features
                    .get(cidx)
                    .is_some_and(|c| matches_filter(filter_q, &c.label))
            })
        });
        let self_match = matches_filter(filter_q, &feat.label);
        if is_filtering && !self_match && !child_match {
            continue;
        }

        let has_children = children.is_some_and(|v| !v.is_empty());
        let is_expanded = !collapsed_features.contains(&feat.id) || (is_filtering && child_match);
        let node_id = format!("f.{}", feat.id);
        let diff_badge = feature_diff_badges.get(&feat.id).copied();
        let (badge, badge_tone) = if feat.has_error {
            (Some("ERR".to_owned()), Some("err".to_owned()))
        } else if let Some((sym, tone)) = diff_badge {
            (Some(sym.to_owned()), Some(tone.to_owned()))
        } else if feat.suppressed {
            (Some("OFF".to_owned()), Some("warn".to_owned()))
        } else {
            (None, None)
        };
        if let Some(cls) = feature_row_classes(feat, &hovered_parents, &hovered_children) {
            extra_row_classes.insert(node_id.clone(), cls);
        }
        row_fid_map.insert(node_id.clone(), feat.id);
        visible_fids.push(feat.id);
        feat_nodes.push(VirtualTreeNode {
            id: node_id.clone(),
            label: feat.label.clone(),
            depth: 1,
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
                    if is_filtering && !self_match && !matches_filter(filter_q, &child.label) {
                        continue;
                    }
                    let child_nid = format!("f.{}", child.id);
                    if let Some(cls) =
                        feature_row_classes(child, &hovered_parents, &hovered_children)
                    {
                        extra_row_classes.insert(child_nid.clone(), cls);
                    }
                    row_fid_map.insert(child_nid.clone(), child.id);
                    visible_fids.push(child.id);
                    let child_diff = feature_diff_badges.get(&child.id).copied();
                    let (child_badge, child_badge_tone) = if child.has_error {
                        (Some("ERR".to_owned()), Some("err".to_owned()))
                    } else if let Some((sym, tone)) = child_diff {
                        (Some(sym.to_owned()), Some(tone.to_owned()))
                    } else if child.suppressed {
                        (Some("OFF".to_owned()), Some("warn".to_owned()))
                    } else {
                        (None, None)
                    };
                    feat_nodes.push(VirtualTreeNode {
                        id: child_nid,
                        label: child.label.clone(),
                        depth: 2,
                        has_children: false,
                        expanded: false,
                        selected: child.is_selected,
                        badge: child_badge,
                        badge_tone: child_badge_tone,
                    });
                }
            }
        }
    }

    if is_filtering && !matches_filter(filter_q, "features") && feat_nodes.is_empty() {
        return rsx! {};
    }

    let feat_by_id: BTreeMap<u64, FeatureTreeRow> =
        features.iter().map(|f| (f.id, f.clone())).collect();
    let ordered_root_fids: Vec<u64> = features.iter().map(|f| f.id).collect();
    let rb_after_id = rollback_after_node_id.clone();

    let mut feat_more_opts_map: BTreeMap<String, Vec<SelectOption>> = BTreeMap::new();
    for feat in features {
        let more_id = format!("sidebar.feature.{}.more", feat.id);
        let fid = feat.id;
        let feat_label = feat.label.clone();
        let is_suppressed = feat.suppressed;
        let node_id = format!("f.{fid}");
        let is_rb_here = rb_after_id.as_deref() == Some(node_id.as_str());
        let opts = vec![
            SelectOption::new("inspect", "Edit Feature"),
            SelectOption::new("rename", "Rename"),
            SelectOption::new(
                "suppress",
                if is_suppressed {
                    "Unsuppress"
                } else {
                    "Suppress"
                },
            ),
            SelectOption::new(
                "rollback",
                if is_rb_here {
                    "Clear Rollback"
                } else {
                    "Roll Back Here"
                },
            ),
            SelectOption::new("mention", "Reference in Assistant (@)"),
        ];
        feat_more_opts_map.insert(more_id.clone(), opts.clone());
        let on_feat_more =
            feature_more_callback(state, bridge, fid, feat_label, is_suppressed, is_rb_here);
        register_sidebar_popover(&mut popover_registry, &more_id, opts, 188.0, on_feat_more);
    }

    let expanded = *features_open.read() || (is_filtering && !feat_nodes.is_empty());
    let tree_height = ((feat_nodes.len().min(10) as f32) * 28.0
        + if rollback_after_node_id.is_some() {
            24.0
        } else {
            0.0
        })
    .max(28.0);
    let show_top_rollback = rollback_index.is_some() && rollback_after_node_id.is_none();

    let row_fid_select = row_fid_map.clone();
    let row_fid_toggle = row_fid_map.clone();
    let row_fid_hover = row_fid_map.clone();
    let row_fid_dbl = row_fid_map.clone();
    let row_fid_label = row_fid_map.clone();
    let row_fid_trail = row_fid_map;
    let feat_by_id_label = feat_by_id.clone();
    let feat_by_id_trail = feat_by_id.clone();
    let feat_by_id_dbl = feat_by_id;
    let renaming_snapshot = renaming_feature.clone();
    let rb_fids_up = ordered_root_fids.clone();
    let rb_fids_down = ordered_root_fids.clone();
    let rb_top_up = ordered_root_fids.clone();
    let rb_top_down = ordered_root_fids.clone();
    let open_popover_snap = open_popover_id.clone();
    let anchors_feat_mount = mounted_anchors.clone();
    let anchors_feat_click = mounted_anchors;

    rsx! {
        div {
            id: "model.node.features",
            class: "browser-row browser-depth-1",
            onmounted: move |evt| {
                register_mounted_node_opt(mounted_nodes, state, "model.node.features", evt.data());
            },
            onclick: move |_| {
                close_sidebar_popovers(state, portal);
                let cur = *features_open.read();
                features_open.set(!cur);
            },
            span { class: "browser-row-chevron",
                CadIconSvg {
                    icon: if expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                    size: 14,
                }
            }
            span { class: "browser-row-icon",
                CadIconSvg { icon: CadIcon::Folder, size: 16 }
            }
            span { class: "browser-row-label", "Features ({top_level_count})" }
            div { class: "browser-row-actions is-hover-reveal",
                button {
                    id: "model.features.add-sketch",
                    class: "browser-icon-btn add",
                    title: "New Sketch on XY Plane",
                    onclick: move |evt| {
                        evt.stop_propagation();
                        dispatch_sketch_start(state, bridge, portal, "xy");
                    },
                    CadIconSvg { icon: CadIcon::Plus, size: 14 }
                }
            }
        }

        if expanded {
            if feat_nodes.is_empty() {
                div { class: "browser-empty",
                    if is_filtering { "No matching features" } else { "No features" }
                }
            } else {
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
                    row_height_px: 28.0,
                    viewport_height_px: tree_height,
                    extra_row_classes,
                    on_toggle: move |node_id: String| {
                        close_sidebar_popovers(state, portal);
                        if let Some(&fid) = row_fid_toggle.get(&node_id) {
                            let mut app = state.write();
                            let _ = app.dispatch_human_action(
                                &StudioAction::SidebarToggleFeatureExpanded { feature_id: fid },
                            );
                            sync_bridge(&bridge.read(), &app);
                        }
                    },
                    on_select: move |node_id: String| {
                        close_sidebar_popovers(state, portal);
                        if let Some(&fid) = row_fid_select.get(&node_id) {
                            let mut app = state.write();
                            let _ = app.dispatch_human_action(
                                &StudioAction::SidebarSelectFeature { feature_id: fid },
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
                            && let Some(feat) = feat_by_id_dbl.get(&fid)
                        {
                            let mut app = state.write();
                            app.renaming_feature = Some((fid, feat.label.clone()));
                            app.text_input_focused = true;
                        }
                    },
                    on_reorder: move |(from_idx, to_idx): (usize, usize)| {
                        if is_filtering {
                            return;
                        }
                        let Some(&moved_fid) = visible_fids.get(from_idx) else {
                            return;
                        };
                        let before_fid = if to_idx > from_idx {
                            visible_fids.get(to_idx + 1).copied()
                        } else {
                            visible_fids.get(to_idx).copied()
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
                                    onfocus: move |_| {
                                        state.write().text_input_focused = true;
                                    },
                                    onblur: move |_| {
                                        state.write().text_input_focused = false;
                                    },
                                    oninput: move |evt| {
                                        if let Some((_, ref mut d)) = state.write().renaming_feature {
                                            *d = evt.value();
                                        }
                                    },
                                    onkeydown: move |evt| {
                                        if evt.key() == KbKey::Named(KbNamedKey::Enter) {
                                            evt.stop_propagation();
                                            let mut app = state.write();
                                            app.text_input_focused = false;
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
                                            let mut app = state.write();
                                            app.renaming_feature = None;
                                            app.text_input_focused = false;
                                        }
                                    },
                                }
                            };
                        }
                        rsx! {
                            span { class: "browser-row-icon",
                                CadIconSvg { icon: feat.icon, size: 15 }
                            }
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
                        let more_id = format!("sidebar.feature.{fid}.more");
                        let more_id_mount = more_id.clone();
                        let more_id_click = more_id.clone();
                        let feat_name = feat.label.clone();
                        let feat_name_cb = feat.label.clone();
                        let is_suppressed = feat.suppressed;
                        let is_rb_here = rb_after_id.as_deref() == Some(node_id.as_str());
                        let more_open = is_popover_open(portal, &open_popover_snap, &more_id);
                        let opts_for_click = feat_more_opts_map
                            .get(&more_id)
                            .cloned()
                            .unwrap_or_default();
                        let anchors_m = anchors_feat_mount.clone();
                        let anchors_c = anchors_feat_click.clone();
                        let actions_cls = if is_suppressed || is_rb_here || more_open {
                            "browser-row-actions"
                        } else {
                            "browser-row-actions is-hover-reveal"
                        };
                        rsx! {
                            div { class: "{actions_cls}",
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
                                button {
                                    id: "{more_id}",
                                    class: if more_open {
                                        "browser-icon-btn open active"
                                    } else {
                                        "browser-icon-btn"
                                    },
                                    title: "Feature actions",
                                    onmounted: move |evt| {
                                        let data = evt.data();
                                        anchors_m
                                            .borrow_mut()
                                            .insert(more_id_mount.clone(), data.clone());
                                        register_mounted_node_opt(
                                            mounted_nodes,
                                            state,
                                            &more_id_mount,
                                            data,
                                        );
                                    },
                                    onclick: move |evt| {
                                        evt.stop_propagation();
                                        let handle = anchors_c
                                            .borrow()
                                            .get(&more_id_click)
                                            .cloned();
                                        let on_sel = feature_more_callback(
                                            state,
                                            bridge,
                                            fid,
                                            feat_name_cb.clone(),
                                            is_suppressed,
                                            is_rb_here,
                                        );
                                        open_sidebar_popover(
                                            state,
                                            portal,
                                            &more_id_click,
                                            handle,
                                            opts_for_click.clone(),
                                            188.0,
                                            on_sel,
                                        );
                                    },
                                    CadIconSvg { icon: CadIcon::MoreHorizontal, size: 13 }
                                }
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
                if rollback_index.is_none() && !ordered_root_fids.is_empty() && !is_filtering {
                    {render_tail_rollback_bar(state, bridge, portal, ordered_root_fids)}
                }
            }
        }
    }
}

fn body_more_callback(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    body_id: u64,
    body_name: String,
    is_isolated: bool,
) -> Callback<String> {
    Callback::new(move |value: String| match value.as_str() {
        "select" => {
            let mut app = state.write();
            if app.select_body(body_id, false).is_err() {
                app.selection_label = body_name.clone();
            }
            sync_bridge(&bridge.read(), &app);
        }
        "visibility" => {
            let mut app = state.write();
            let _ =
                app.dispatch_human_action(&StudioAction::SidebarToggleBodyVisibility { body_id });
            sync_bridge(&bridge.read(), &app);
        }
        "isolate" => {
            let mut app = state.write();
            let target = if is_isolated { None } else { Some(body_id) };
            let _ =
                app.dispatch_human_action(&StudioAction::SidebarIsolateBody { body_id: target });
            sync_bridge(&bridge.read(), &app);
        }
        "mention" => {
            state
                .write()
                .assistant_attach_dragged_item(SidebarDragItem::Body {
                    name: body_name.clone(),
                    id: body_id,
                });
        }
        _ => {}
    })
}

#[allow(clippy::too_many_arguments)]
fn render_bodies_section(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: Option<LiveMountedNodes>,
    portal: Option<Signal<OverlayPortalState>>,
    mut popover_registry: Option<PopoverRegistry>,
    mounted_anchors: AnchorMap,
    mut bodies_open: Signal<bool>,
    bodies: &[BodyTreeRow],
    selected_bodies: &BTreeSet<BodyId>,
    isolated_body: Option<BodyId>,
    hole_bodies: &BTreeSet<u64>,
    body_diff_badges: &DiffBadgeMap,
    open_popover_id: &Option<String>,
    filter_q: &str,
) -> Element {
    let is_filtering = !filter_q.is_empty();
    let filtered_bodies: Vec<BodyTreeRow> = bodies
        .iter()
        .filter(|b| matches_filter(filter_q, &b.label))
        .cloned()
        .collect();
    if is_filtering && !matches_filter(filter_q, "bodies") && filtered_bodies.is_empty() {
        return rsx! {};
    }

    let mut body_nodes = Vec::new();
    let mut body_map: BTreeMap<u64, BodyTreeRow> = BTreeMap::new();
    let mut body_more_opts_map: BTreeMap<String, Vec<SelectOption>> = BTreeMap::new();

    for body in &filtered_bodies {
        let body_id = body.id;
        let is_selected = selected_bodies.contains(&BodyId(body_id));
        let is_isolated = isolated_body == Some(BodyId(body_id));
        let mut label = body.label.clone();
        if body.is_open_surface {
            label.push_str(" [Surface]");
        }
        if hole_bodies.contains(&body_id) {
            label.push_str(" [Hole]");
        }
        if is_isolated {
            label.push_str(" [Isolated]");
        }
        body_map.insert(body_id, body.clone());
        let body_diff = body_diff_badges.get(&body_id).copied();
        let (badge, badge_tone) = if let Some((sym, tone)) = body_diff {
            (Some(sym.to_owned()), Some(tone.to_owned()))
        } else if !body.visible {
            (Some("OFF".to_owned()), Some("warn".to_owned()))
        } else {
            (None, None)
        };
        body_nodes.push(VirtualTreeNode {
            id: format!("body.{body_id}"),
            label,
            depth: 2,
            has_children: false,
            expanded: false,
            selected: is_selected,
            badge,
            badge_tone,
        });

        let more_id = format!("sidebar.body.{body_id}.more");
        let is_visible = body.visible;
        let body_name = body.label.clone();
        let opts = vec![
            SelectOption::new("select", "Select Body"),
            SelectOption::new(
                "visibility",
                if is_visible { "Hide Body" } else { "Show Body" },
            ),
            SelectOption::new(
                "isolate",
                if is_isolated {
                    "Exit Isolate"
                } else {
                    "Isolate Body"
                },
            ),
            SelectOption::new("mention", "Reference in Assistant (@)"),
        ];
        body_more_opts_map.insert(more_id.clone(), opts.clone());
        let on_body_more = body_more_callback(state, bridge, body_id, body_name, is_isolated);
        register_sidebar_popover(&mut popover_registry, &more_id, opts, 184.0, on_body_more);
    }

    let expanded = *bodies_open.read() || (is_filtering && !body_nodes.is_empty());
    let tree_height = ((body_nodes.len().min(8) as f32) * 28.0).max(28.0);
    let body_map_select = body_map.clone();
    let body_map_label = body_map.clone();
    let body_map_trail = body_map;
    let open_popover_snap = open_popover_id.clone();
    let isolated_snap = isolated_body;
    let anchors_mount = mounted_anchors.clone();
    let anchors_click = mounted_anchors;

    rsx! {
        div {
            id: "model.node.bodies",
            class: "browser-row browser-depth-1",
            onmounted: move |evt| {
                register_mounted_node_opt(mounted_nodes, state, "model.node.bodies", evt.data());
            },
            onclick: move |_| {
                close_sidebar_popovers(state, portal);
                let cur = *bodies_open.read();
                bodies_open.set(!cur);
            },
            span { class: "browser-row-chevron",
                CadIconSvg {
                    icon: if expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                    size: 14,
                }
            }
            span { class: "browser-row-icon",
                CadIconSvg { icon: CadIcon::Folder, size: 16 }
            }
            span { class: "browser-row-label", "Bodies ({bodies.len()})" }
        }

        if expanded {
            if body_nodes.is_empty() {
                div { class: "browser-empty",
                    if is_filtering { "No matching bodies" } else { "No bodies" }
                }
            } else {
                VirtualTree {
                    id: "sidebar.bodies.tree".to_owned(),
                    nodes: body_nodes,
                    row_height_px: 28.0,
                    viewport_height_px: tree_height,
                    on_toggle: move |node_id: String| {
                        if let Some(raw_id) = node_id.strip_prefix("body.")
                            && let Ok(body_id) = raw_id.parse::<u64>()
                        {
                            let mut app = state.write();
                            let _ = app.dispatch_human_action(
                                &StudioAction::SidebarToggleBodyExpanded { body_id },
                            );
                            sync_bridge(&bridge.read(), &app);
                        }
                    },
                    on_select: move |node_id: String| {
                        close_sidebar_popovers(state, portal);
                        if let Some(raw_id) = node_id.strip_prefix("body.")
                            && let Ok(body_id) = raw_id.parse::<u64>()
                        {
                            let mut app = state.write();
                            if app.select_body(body_id, false).is_err()
                                && let Some(body) = body_map_select.get(&body_id)
                            {
                                app.selection_label = body.label.clone();
                            }
                            sync_bridge(&bridge.read(), &app);
                        } else if let Some(raw_id) = node_id.strip_prefix("feat.")
                            && let Ok(feature_id) = raw_id.parse::<u64>()
                        {
                            let mut app = state.write();
                            let _ = app.dispatch_human_action(
                                &StudioAction::SidebarSelectFeature { feature_id },
                            );
                            sync_bridge(&bridge.read(), &app);
                        }
                    },
                    render_label: Callback::new(move |node_id: String| {
                        let Some(raw_id) = node_id.strip_prefix("body.") else {
                            return rsx! { span { class: "virtual-tree-label", "{node_id}" } };
                        };
                        let Ok(body_id) = raw_id.parse::<u64>() else {
                            return rsx! { span { class: "virtual-tree-label", "{node_id}" } };
                        };
                        let Some(body) = body_map_label.get(&body_id) else {
                            return rsx! { span { class: "virtual-tree-label", "{node_id}" } };
                        };
                        rsx! {
                            span { class: "browser-row-icon",
                                CadIconSvg { icon: CadIcon::Part, size: 15 }
                            }
                            span {
                                class: "virtual-tree-label",
                                title: "{body.label}",
                                "{body.label}"
                            }
                        }
                    }),
                    render_trailing: Callback::new(move |node_id: String| {
                        let Some(raw_id) = node_id.strip_prefix("body.") else {
                            return rsx! {};
                        };
                        let Ok(body_id) = raw_id.parse::<u64>() else {
                            return rsx! {};
                        };
                        let Some(body) = body_map_trail.get(&body_id) else {
                            return rsx! {};
                        };
                        let vis_id = format!("sidebar.body.{body_id}.visibility");
                        let more_id = format!("sidebar.body.{body_id}.more");
                        let more_id_mount = more_id.clone();
                        let more_id_click = more_id.clone();
                        let is_visible = body.visible;
                        let is_isolated = isolated_snap == Some(BodyId(body_id));
                        let body_name = body.label.clone();
                        let body_name_cb = body.label.clone();
                        let more_open = is_popover_open(portal, &open_popover_snap, &more_id);
                        let opts_for_click = body_more_opts_map
                            .get(&more_id)
                            .cloned()
                            .unwrap_or_default();
                        let anchors_m = anchors_mount.clone();
                        let anchors_c = anchors_click.clone();
                        rsx! {
                            div { class: "browser-row-actions",
                                button {
                                    id: "{vis_id}",
                                    class: if is_visible {
                                        "browser-icon-btn"
                                    } else {
                                        "browser-icon-btn dimmed"
                                    },
                                    title: if is_visible { "Hide body" } else { "Show body" },
                                    onclick: move |evt| {
                                        evt.stop_propagation();
                                        let mut app = state.write();
                                        let _ = app.dispatch_human_action(
                                            &StudioAction::SidebarToggleBodyVisibility { body_id },
                                        );
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    CadIconSvg {
                                        icon: if is_visible { CadIcon::Eye } else { CadIcon::EyeOff },
                                        size: 14,
                                    }
                                }
                                button {
                                    class: "sidebar-mention-btn",
                                    title: "Reference body in Assistant",
                                    onmousedown: move |evt| evt.stop_propagation(),
                                    onclick: move |evt| {
                                        evt.stop_propagation();
                                        state.write().assistant_attach_dragged_item(
                                            SidebarDragItem::Body {
                                                name: body_name.clone(),
                                                id: body_id,
                                            },
                                        );
                                    },
                                    CadIconSvg { icon: CadIcon::Mention, size: 11 }
                                }
                                button {
                                    id: "{more_id}",
                                    class: if more_open {
                                        "browser-icon-btn open active"
                                    } else {
                                        "browser-icon-btn"
                                    },
                                    title: "Body actions",
                                    onmounted: move |evt| {
                                        let data = evt.data();
                                        anchors_m
                                            .borrow_mut()
                                            .insert(more_id_mount.clone(), data.clone());
                                        register_mounted_node_opt(
                                            mounted_nodes,
                                            state,
                                            &more_id_mount,
                                            data,
                                        );
                                    },
                                    onclick: move |evt| {
                                        evt.stop_propagation();
                                        let handle = anchors_c
                                            .borrow()
                                            .get(&more_id_click)
                                            .cloned();
                                        let on_sel = body_more_callback(
                                            state,
                                            bridge,
                                            body_id,
                                            body_name_cb.clone(),
                                            is_isolated,
                                        );
                                        open_sidebar_popover(
                                            state,
                                            portal,
                                            &more_id_click,
                                            handle,
                                            opts_for_click.clone(),
                                            184.0,
                                            on_sel,
                                        );
                                    },
                                    CadIconSvg { icon: CadIcon::MoreHorizontal, size: 13 }
                                }
                            }
                        }
                    }),
                }
            }
        }
    }
}

fn read_model_snapshot(app: &StudioState) -> ModelBrowserSnapshot {
    let trimmed = app.doc_title.trim();
    let root_doc = trimmed.strip_suffix(".calibr").unwrap_or(trimmed).trim();
    let root_doc_label = if root_doc.is_empty() {
        "Part".to_owned()
    } else {
        root_doc.to_owned()
    };

    let (feature_diff_badges, body_diff_badges) = collect_pending_patch_tree_badges(app);
    let doc_features = app.history.doc.features();

    let mut reference_geometry = Vec::new();
    let mut seen_ref_names = BTreeSet::new();
    if let Some(ref eval) = app.last_eval {
        for name in eval.datum_planes.keys() {
            seen_ref_names.insert(name.clone());
            reference_geometry.push(RefGeomRow {
                name: name.clone(),
                kind_label: "Plane",
                feature_id: None,
            });
        }
        for name in eval.datum_axes.keys() {
            seen_ref_names.insert(name.clone());
            reference_geometry.push(RefGeomRow {
                name: name.clone(),
                kind_label: "Axis",
                feature_id: None,
            });
        }
        for name in eval.datum_points.keys() {
            seen_ref_names.insert(name.clone());
            reference_geometry.push(RefGeomRow {
                name: name.clone(),
                kind_label: "Point",
                feature_id: None,
            });
        }
    }
    for feat in &doc_features {
        let kind_lower = feat.kind.to_ascii_lowercase();
        let ref_kind = match kind_lower.as_str() {
            "datum_plane" | "ref_plane" => Some("Plane"),
            "datum_axis" | "ref_axis" => Some("Axis"),
            "datum_point" | "ref_point" => Some("Point"),
            _ => None,
        };
        if let Some(kind_label) = ref_kind {
            if let Some(existing) = reference_geometry.iter_mut().find(|r| r.name == feat.name) {
                existing.feature_id = Some(feat.id.0);
            } else if seen_ref_names.insert(feat.name.clone()) {
                reference_geometry.push(RefGeomRow {
                    name: feat.name.clone(),
                    kind_label,
                    feature_id: Some(feat.id.0),
                });
            }
        }
    }

    let named_selections: Vec<NamedSelRow> = doc_features
        .iter()
        .filter(|f| {
            matches!(
                f.kind.to_ascii_lowercase().as_str(),
                "named_selection" | "selection_set"
            )
        })
        .map(|f| NamedSelRow {
            name: f.name.clone(),
            feature_id: Some(f.id.0),
        })
        .collect();

    let mut seen_comp_ids = BTreeSet::new();
    let mut assembly_components: Vec<AssemblyComponentRow> = Vec::with_capacity(
        app.bodies
            .len()
            .saturating_add(app.assembly_components.len()),
    );
    for b in &app.bodies {
        seen_comp_ids.insert(b.id);
        if let Some(c) = app.assembly_components.get(&BodyId(b.id)) {
            assembly_components.push(AssemblyComponentRow {
                body_id: c.body_id.0,
                name: c.name.clone(),
                part_number: c.part_number.clone(),
                is_fastener: c.is_fastener,
            });
        } else {
            assembly_components.push(AssemblyComponentRow {
                body_id: b.id,
                name: b.label.clone(),
                part_number: format!("PART-{:03}", b.id),
                is_fastener: false,
            });
        }
    }
    for c in app.assembly_components.values() {
        if seen_comp_ids.insert(c.body_id.0) {
            assembly_components.push(AssemblyComponentRow {
                body_id: c.body_id.0,
                name: c.name.clone(),
                part_number: c.part_number.clone(),
                is_fastener: c.is_fastener,
            });
        }
    }

    let assembly_mates: Vec<AssemblyMateRow> = app
        .assembly_mates
        .iter()
        .map(|m| AssemblyMateRow {
            id: m.id.0,
            name: m.name.clone(),
            kind_label: format!("{:?}", m.kind),
            enabled: m.enabled,
        })
        .collect();

    let explode_steps: Vec<ExplodeStepRow> = app
        .explode_steps
        .iter()
        .map(|s| ExplodeStepRow {
            id: s.id,
            label: s.label.clone(),
            distance_mm: s.distance_mm,
        })
        .collect();

    let bom_kind_label = match app.assembly_bom_kind {
        BomKind::Engineering => "eBOM",
        BomKind::Manufacturing => "mBOM",
    };

    let sheet_base_feat = doc_features.iter().find(|f| {
        f.kind.eq_ignore_ascii_case("sheet_base_flange")
            || f.kind.eq_ignore_ascii_case("sheet_contour_flange")
    });
    let sheet_base_feature_id = sheet_base_feat.map(|f| f.id.0);
    let sheet_rule_summary = if let Some(base) = sheet_base_feat {
        let t = base
            .params
            .get("thickness")
            .cloned()
            .unwrap_or_else(|| "2.0 mm".to_owned());
        let k = base
            .params
            .get("k_factor")
            .cloned()
            .unwrap_or_else(|| "0.44".to_owned());
        format!("{t} · K {k}")
    } else {
        "2.0 mm · K 0.44".to_owned()
    };

    let flat_pattern_summary = app
        .last_eval
        .as_ref()
        .and_then(|e| e.flat_patterns.values().next())
        .map(|fp| {
            (
                fp.bounding_rect_mm[0],
                fp.bounding_rect_mm[1],
                fp.bend_lines.len(),
            )
        });

    let mut sheet_bends: Vec<SheetBendRow> = doc_features
        .iter()
        .filter(|f| {
            matches!(
                f.kind.to_ascii_lowercase().as_str(),
                "sheet_edge_flange"
                    | "sheet_hem"
                    | "sheet_jog"
                    | "sheet_contour_flange"
                    | "sheet_bend"
            )
        })
        .map(|f| {
            let angle = f
                .params
                .get("angle")
                .or_else(|| f.params.get("angle_deg"))
                .cloned()
                .unwrap_or_else(|| "90°".to_owned());
            SheetBendRow {
                label: f.name.clone(),
                detail: angle,
                feature_id: Some(f.id.0),
            }
        })
        .collect();
    if sheet_bends.is_empty()
        && let Some(fp) = app
            .last_eval
            .as_ref()
            .and_then(|e| e.flat_patterns.values().next())
    {
        for (i, bl) in fp.bend_lines.iter().enumerate() {
            sheet_bends.push(SheetBendRow {
                label: format!("Bend {}", i + 1),
                detail: format!("{:.0}° · R{:.1}", bl.angle_deg, bl.inner_radius_mm),
                feature_id: None,
            });
        }
    }

    let surface_curves: Vec<(u64, String)> = doc_features
        .iter()
        .filter(|f| is_curve_feature_kind(&f.kind))
        .map(|f| (f.id.0, f.name.clone()))
        .collect();
    let surface_feat_ids: BTreeSet<u64> = doc_features
        .iter()
        .filter(|f| is_surface_feature_kind(&f.kind))
        .map(|f| f.id.0)
        .collect();
    let surface_features: Vec<FeatureTreeRow> = app
        .features
        .iter()
        .filter(|f| surface_feat_ids.contains(&f.id))
        .cloned()
        .collect();
    let surface_bodies: Vec<BodyTreeRow> = app
        .bodies
        .iter()
        .filter(|b| b.is_open_surface)
        .cloned()
        .collect();

    ModelBrowserSnapshot {
        workspace: app.workspace,
        browser_title: app.workspace.rail_label(),
        root_doc_label,
        features: app.features.clone(),
        rollback_index: app.rollback_index,
        collapsed_features: app.collapsed_features.clone(),
        renaming_feature: app.renaming_feature.clone(),
        hovered_feature_id: app.hovered_feature_id,
        cst_features: doc_features
            .into_iter()
            .map(|d| {
                (
                    d.id.0,
                    d.kind.clone(),
                    d.deps.iter().map(|p| p.0).collect::<Vec<_>>(),
                )
            })
            .collect(),
        bodies: app.bodies.clone(),
        selected_bodies: app.scene.selection.selected_bodies.clone(),
        isolated_body: app.isolated_body,
        params: app.params.clone(),
        configs: app.configs.clone(),
        active_config: app.active_config.clone(),
        active_profile: app.active_profile,
        hole_bodies: app.hole_bodies.clone(),
        open_popover_id: app.open_popover_id.clone(),
        feature_diff_badges,
        body_diff_badges,
        reference_geometry,
        named_selections,
        assembly_components,
        assembly_mates,
        explode_steps,
        exploded_view: app.exploded_view,
        explode_factor: app.explode_factor,
        bom_line_count: app.assembly_last_bom.as_ref().map(|b| b.lines.len()),
        bom_kind_label,
        is_bom_open: matches!(app.inspector, InspectorPanel::AssemblyBom),
        is_explode_open: matches!(app.inspector, InspectorPanel::ExplodedView),
        sheet_rule_summary,
        sheet_base_feature_id,
        sheet_bends,
        flat_pattern_summary,
        surface_curves,
        surface_features,
        surface_bodies,
    }
}

#[component]
pub(super) fn ModelBrowser() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mounted_nodes = try_consume_context::<LiveMountedNodes>();
    let portal = try_consume_context::<Signal<OverlayPortalState>>();
    let mut popover_registry = try_consume_context::<PopoverRegistry>();

    let mut filter_query = use_signal(String::new);
    let mut doc_open = use_signal(|| true);
    let mut origin_open = use_signal(|| false);
    let mut ref_geom_open = use_signal(|| true);
    let mut named_sel_open = use_signal(|| true);
    let mut params_open = use_signal(|| true);
    let mut configs_open = use_signal(|| false);
    let mut features_open = use_signal(|| true);
    let mut bodies_open = use_signal(|| true);
    let mut ws_sec1_open = use_signal(|| true);
    let mut ws_sec2_open = use_signal(|| true);
    let mut ws_sec3_open = use_signal(|| true);
    let selected_origin_plane = use_signal(|| None::<&'static str>);
    let selected_param = use_signal(|| None::<String>);
    let mut show_add_param = use_signal(|| false);
    let new_param_name = use_signal(String::new);
    let new_param_expr = use_signal(String::new);
    let mounted_anchors: AnchorMap =
        use_hook(|| Rc::new(RefCell::new(BTreeMap::<String, Rc<MountedData>>::new())));

    let snap = {
        let app = state.read();
        read_model_snapshot(&app)
    };

    let filter_raw = filter_query.read().clone();
    let filter_q = filter_raw.trim().to_ascii_lowercase();
    let is_filtering = !filter_q.is_empty();
    let doc_expanded = *doc_open.read() || is_filtering;

    let mut header_opts = vec![
        SelectOption::new("expand_all", "Expand All"),
        SelectOption::new("collapse_all", "Collapse All"),
        SelectOption::new("design_table", "Design Table..."),
        SelectOption::new("add_param", "New Parameter"),
    ];
    if !filter_raw.is_empty() {
        header_opts.push(SelectOption::new("clear_filter", "Clear Filter"));
    }

    let header_more_select = Callback::new(move |value: String| match value.as_str() {
        "expand_all" => {
            doc_open.set(true);
            origin_open.set(true);
            ref_geom_open.set(true);
            named_sel_open.set(true);
            params_open.set(true);
            configs_open.set(true);
            features_open.set(true);
            bodies_open.set(true);
            ws_sec1_open.set(true);
            ws_sec2_open.set(true);
            ws_sec3_open.set(true);
        }
        "collapse_all" => {
            origin_open.set(false);
            ref_geom_open.set(false);
            named_sel_open.set(false);
            params_open.set(false);
            configs_open.set(false);
            features_open.set(false);
            bodies_open.set(false);
            ws_sec1_open.set(false);
            ws_sec2_open.set(false);
            ws_sec3_open.set(false);
        }
        "design_table" => {
            let mut app = state.write();
            let _ = app.dispatch_human_action(&StudioAction::DesignTableOpen);
            sync_bridge(&bridge.read(), &app);
        }
        "add_param" => {
            doc_open.set(true);
            params_open.set(true);
            show_add_param.set(true);
        }
        "clear_filter" => {
            filter_query.set(String::new());
        }
        _ => {}
    });

    register_sidebar_popover(
        &mut popover_registry,
        "model.browser.more",
        header_opts.clone(),
        196.0,
        header_more_select,
    );
    register_sidebar_popover(
        &mut popover_registry,
        "model.node.root.more",
        header_opts.clone(),
        196.0,
        header_more_select,
    );

    let header_more_open = is_popover_open(portal, &snap.open_popover_id, "model.browser.more");
    let root_more_open = is_popover_open(portal, &snap.open_popover_id, "model.node.root.more");
    let anchors_hdr = mounted_anchors.clone();
    let anchors_hdr_click = mounted_anchors.clone();
    let anchors_root = mounted_anchors.clone();
    let anchors_root_click = mounted_anchors.clone();
    let header_opts_click = header_opts.clone();
    let root_opts_click = header_opts;

    rsx! {
        aside {
            id: "model.browser",
            class: "left-sidebar browser-shell",
            div { class: "browser-header",
                span { class: "browser-title", "{snap.browser_title}" }
                button {
                    id: "model.browser.more",
                    "data-semantic-id": "model.browser.more",
                    class: if header_more_open {
                        "browser-icon-btn open active"
                    } else {
                        "browser-icon-btn"
                    },
                    title: "Model browser actions",
                    onmounted: move |evt| {
                        let data = evt.data();
                        anchors_hdr
                            .borrow_mut()
                            .insert("model.browser.more".to_owned(), data.clone());
                        register_mounted_node_opt(mounted_nodes, state, "model.browser.more", data);
                    },
                    onclick: move |evt| {
                        evt.stop_propagation();
                        let handle = anchors_hdr_click
                            .borrow()
                            .get("model.browser.more")
                            .cloned();
                        open_sidebar_popover(
                            state,
                            portal,
                            "model.browser.more",
                            handle,
                            header_opts_click.clone(),
                            196.0,
                            header_more_select,
                        );
                    },
                    CadIconSvg { icon: CadIcon::MoreHorizontal, size: 16 }
                }
            }

            {render_browser_filter_bar(
                state,
                mounted_nodes,
                "model.browser.filter",
                "model.browser.filter.clear",
                "Filter tree",
                filter_query,
            )}

            div { class: "browser-tree",
                if snap.active_profile == WorkspaceProfile::Maker {
                    {render_maker_shape_bin(state, bridge, &snap.hole_bodies)}
                }

                div {
                    id: "model.node.root",
                    "data-semantic-id": "model.node.root",
                    class: "browser-row browser-depth-0",
                    onmounted: move |evt| {
                        register_mounted_node_opt(
                            mounted_nodes,
                            state,
                            "model.node.root",
                            evt.data(),
                        );
                    },
                    onclick: move |_| {
                        close_sidebar_popovers(state, portal);
                        let cur = *doc_open.read();
                        doc_open.set(!cur);
                    },
                    span { class: "browser-row-chevron",
                        CadIconSvg {
                            icon: if doc_expanded {
                                CadIcon::ChevronDown
                            } else {
                                CadIcon::ChevronRight
                            },
                            size: 14,
                        }
                    }
                    span { class: "browser-row-icon",
                        CadIconSvg { icon: CadIcon::Part, size: 16 }
                    }
                    span {
                        class: "browser-row-label",
                        title: "{snap.root_doc_label}",
                        "{snap.root_doc_label}"
                    }
                    div {
                        class: if root_more_open {
                            "browser-row-actions"
                        } else {
                            "browser-row-actions is-hover-reveal"
                        },
                        button {
                            id: "model.node.root.more",
                            class: if root_more_open {
                                "browser-icon-btn open active"
                            } else {
                                "browser-icon-btn"
                            },
                            title: "Document actions",
                            onmounted: move |evt| {
                                let data = evt.data();
                                anchors_root
                                    .borrow_mut()
                                    .insert("model.node.root.more".to_owned(), data.clone());
                                register_mounted_node_opt(
                                    mounted_nodes,
                                    state,
                                    "model.node.root.more",
                                    data,
                                );
                            },
                            onclick: move |evt| {
                                evt.stop_propagation();
                                let handle = anchors_root_click
                                    .borrow()
                                    .get("model.node.root.more")
                                    .cloned();
                                open_sidebar_popover(
                                    state,
                                    portal,
                                    "model.node.root.more",
                                    handle,
                                    root_opts_click.clone(),
                                    196.0,
                                    header_more_select,
                                );
                            },
                            CadIconSvg { icon: CadIcon::MoreHorizontal, size: 14 }
                        }
                    }
                }

                if doc_expanded {
                    {render_origin_section(
                        state,
                        bridge,
                        mounted_nodes,
                        portal,
                        origin_open,
                        selected_origin_plane,
                        &filter_q,
                    )}
                    {render_reference_geometry_section(
                        state,
                        bridge,
                        mounted_nodes,
                        portal,
                        ref_geom_open,
                        &snap.reference_geometry,
                        &filter_q,
                    )}
                    {render_named_selections_section(
                        state,
                        bridge,
                        mounted_nodes,
                        portal,
                        named_sel_open,
                        &snap.named_selections,
                        &filter_q,
                    )}
                    {render_parameters_section(
                        state,
                        bridge,
                        mounted_nodes,
                        portal,
                        popover_registry,
                        mounted_anchors.clone(),
                        params_open,
                        selected_param,
                        show_add_param,
                        new_param_name,
                        new_param_expr,
                        &snap.params,
                        &snap.open_popover_id,
                        &filter_q,
                    )}
                    {render_configs_section(
                        state,
                        bridge,
                        mounted_nodes,
                        portal,
                        configs_open,
                        &snap.configs,
                        &snap.active_config,
                        &filter_q,
                    )}
                    if snap.workspace == WorkspaceMode::Assembly {
                        {render_assembly_sections(
                            state,
                            bridge,
                            mounted_nodes,
                            portal,
                            ws_sec1_open,
                            ws_sec2_open,
                            ws_sec3_open,
                            &snap,
                            &filter_q,
                        )}
                    } else if snap.workspace == WorkspaceMode::SheetMetal {
                        {render_sheet_metal_sections(
                            state,
                            bridge,
                            mounted_nodes,
                            portal,
                            ws_sec1_open,
                            &snap,
                            &filter_q,
                        )}
                        {render_features_section(
                            state,
                            bridge,
                            mounted_nodes,
                            portal,
                            popover_registry,
                            mounted_anchors.clone(),
                            features_open,
                            &snap.features,
                            snap.rollback_index,
                            &snap.collapsed_features,
                            &snap.renaming_feature,
                            snap.hovered_feature_id,
                            &snap.cst_features,
                            &snap.feature_diff_badges,
                            &snap.open_popover_id,
                            &filter_q,
                        )}
                        {render_bodies_section(
                            state,
                            bridge,
                            mounted_nodes,
                            portal,
                            popover_registry,
                            mounted_anchors,
                            bodies_open,
                            &snap.bodies,
                            &snap.selected_bodies,
                            snap.isolated_body,
                            &snap.hole_bodies,
                            &snap.body_diff_badges,
                            &snap.open_popover_id,
                            &filter_q,
                        )}
                    } else if snap.workspace == WorkspaceMode::Surface {
                        {render_surface_sections(
                            state,
                            bridge,
                            mounted_nodes,
                            portal,
                            ws_sec1_open,
                            ws_sec2_open,
                            ws_sec3_open,
                            &snap,
                            &filter_q,
                        )}
                    } else {
                        {render_features_section(
                            state,
                            bridge,
                            mounted_nodes,
                            portal,
                            popover_registry,
                            mounted_anchors.clone(),
                            features_open,
                            &snap.features,
                            snap.rollback_index,
                            &snap.collapsed_features,
                            &snap.renaming_feature,
                            snap.hovered_feature_id,
                            &snap.cst_features,
                            &snap.feature_diff_badges,
                            &snap.open_popover_id,
                            &filter_q,
                        )}
                        {render_bodies_section(
                            state,
                            bridge,
                            mounted_nodes,
                            portal,
                            popover_registry,
                            mounted_anchors,
                            bodies_open,
                            &snap.bodies,
                            &snap.selected_bodies,
                            snap.isolated_body,
                            &snap.hole_bodies,
                            &snap.body_diff_badges,
                            &snap.open_popover_id,
                            &filter_q,
                        )}
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::collect_pending_patch_tree_badges;
    use crate::document::upsert_param_patch;
    use crate::error::AppError;
    use crate::state::StudioState;
    use calibr::view::{DiffHighlight, DiffTag};

    #[test]
    fn collect_pending_patch_tree_badges_marks_positive_growth_modified_body_with_delta()
    -> Result<(), AppError> {
        let mut state = StudioState::default();
        let _ = state.evaluate_and_sync_scene()?;
        let bid = *state
            .scene
            .bodies
            .keys()
            .next()
            .ok_or_else(|| AppError::Render("expected body in scene".to_owned()))?;

        state.copilot_stage_dry_run_patch(
            "Grow height",
            "16 -> 24 mm",
            upsert_param_patch("height", "24 mm"),
            "OK",
            "SF +",
        )?;

        let ghost = state
            .copilot
            .preview_ghost_bodies
            .get(&bid)
            .ok_or_else(|| AppError::Render("expected ghost body preview".to_owned()))?;
        assert_eq!(ghost.diff_highlight, DiffHighlight::Added);
        assert_eq!(ghost.diff_tag, DiffTag::Modified);

        let (_feature_badges, body_badges) = collect_pending_patch_tree_badges(&state);
        assert_eq!(body_badges.get(&bid.0), Some(&("Δ", "warn")));
        Ok(())
    }

    #[test]
    fn read_model_snapshot_preserves_all_components_after_assembly_insert_on_mounting_bracket()
    -> Result<(), AppError> {
        let mut state = StudioState::blank();
        state.dispatch_action(&calibr_axp::StudioAction::DocOpenSample {
            sample_id: "mounting-bracket".to_owned(),
        })?;
        assert_eq!(state.bodies.len(), 4);

        state.dispatch_action(&calibr_axp::StudioAction::WorkspaceSet {
            workspace: "assembly".to_owned(),
        })?;
        state.dispatch_action(&calibr_axp::StudioAction::AssemblyInsert)?;

        let snap = super::read_model_snapshot(&state);
        assert_eq!(
            snap.assembly_components.len(),
            5,
            "expected 4 base sample bodies + 1 inserted fastener in Components (5)"
        );
        let ids: Vec<u64> = snap.assembly_components.iter().map(|c| c.body_id).collect();
        assert_eq!(ids, vec![1, 2, 3, 4, 5]);
        assert!(!snap.assembly_components[0].is_fastener);
        assert!(snap.assembly_components[4].is_fastener);
        Ok(())
    }
}
