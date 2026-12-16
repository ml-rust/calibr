//! Reference geometry, named selection, and workspace-specific sections for `ModelBrowser`.

use calibr::model::BodyId;
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::root::LiveMountedNodes;
use crate::components::widgets::OverlayPortalState;
use crate::state::{BodyTreeRow, FeatureTreeRow, StudioState, ToolSetupKind};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

use super::model_browser::ModelBrowserSnapshot;
use super::{
    close_sidebar_popovers, dispatch_sketch_start, matches_filter, register_mounted_node_opt,
};

pub(super) struct RefGeomRow {
    pub(super) name: String,
    pub(super) kind_label: &'static str,
    pub(super) feature_id: Option<u64>,
}

pub(super) struct NamedSelRow {
    pub(super) name: String,
    pub(super) feature_id: Option<u64>,
}

pub(super) struct AssemblyComponentRow {
    pub(super) body_id: u64,
    pub(super) name: String,
    pub(super) part_number: String,
    pub(super) is_fastener: bool,
}

pub(super) struct AssemblyMateRow {
    pub(super) id: u64,
    pub(super) name: String,
    pub(super) kind_label: String,
    pub(super) enabled: bool,
}

pub(super) struct ExplodeStepRow {
    pub(super) id: usize,
    pub(super) label: String,
    pub(super) distance_mm: f64,
}

pub(super) struct SheetBendRow {
    pub(super) label: String,
    pub(super) detail: String,
    pub(super) feature_id: Option<u64>,
}

pub(super) fn is_curve_feature_kind(kind: &str) -> bool {
    matches!(
        kind.to_ascii_lowercase().as_str(),
        "sketch"
            | "curve"
            | "spline"
            | "helix"
            | "projected_curve"
            | "composite_curve"
            | "intersection_curve"
    )
}

pub(super) fn is_surface_feature_kind(kind: &str) -> bool {
    matches!(
        kind.to_ascii_lowercase().as_str(),
        "loft_surface"
            | "sweep_surface"
            | "boundary_surface"
            | "offset_surface"
            | "trim_surface"
            | "extend_surface"
            | "knit_surface"
            | "thicken"
            | "fill_surface"
            | "ruled_surface"
            | "revolve_surface"
            | "extrude_surface"
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_reference_geometry_section(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: Option<LiveMountedNodes>,
    portal: Option<Signal<OverlayPortalState>>,
    mut ref_geom_open: Signal<bool>,
    items: &[RefGeomRow],
    filter_q: &str,
) -> Element {
    if items.is_empty() {
        return rsx! {};
    }
    let is_filtering = !filter_q.is_empty();
    let matching: Vec<(usize, &RefGeomRow)> = items
        .iter()
        .enumerate()
        .filter(|(_, item)| {
            matches_filter(filter_q, &item.name) || matches_filter(filter_q, item.kind_label)
        })
        .collect();
    if is_filtering && !matches_filter(filter_q, "reference geometry") && matching.is_empty() {
        return rsx! {};
    }
    let expanded = *ref_geom_open.read() || (is_filtering && !matching.is_empty());

    rsx! {
        div {
            id: "model.node.ref_geometry",
            "data-semantic-id": "model.node.ref_geometry",
            class: "browser-row browser-depth-1",
            onmounted: move |evt| {
                register_mounted_node_opt(
                    mounted_nodes,
                    state,
                    "model.node.ref_geometry",
                    evt.data(),
                );
            },
            onclick: move |_| {
                close_sidebar_popovers(state, portal);
                let cur = *ref_geom_open.read();
                ref_geom_open.set(!cur);
            },
            span { class: "browser-row-chevron",
                CadIconSvg {
                    icon: if expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                    size: 14,
                }
            }
            span { class: "browser-row-icon",
                CadIconSvg { icon: CadIcon::Face, size: 16 }
            }
            span { class: "browser-row-label", "Reference Geometry ({items.len()})" }
        }
        if expanded {
            for (idx, item) in matching {
                {
                    let row_id = format!("model.ref_geom.{idx}");
                    let name = item.name.clone();
                    let kind_label = item.kind_label;
                    let fid_opt = item.feature_id;
                    let icon = match kind_label {
                        "Axis" => CadIcon::Line,
                        "Point" => CadIcon::Target,
                        _ => CadIcon::Face,
                    };
                    rsx! {
                        div {
                            key: "ref-geom-{idx}",
                            id: "{row_id}",
                            class: "browser-row browser-depth-2",
                            title: "{kind_label}: {name}",
                            onclick: move |_| {
                                close_sidebar_popovers(state, portal);
                                let mut app = state.write();
                                if let Some(fid) = fid_opt {
                                    let _ = app.dispatch_human_action(
                                        &StudioAction::SidebarSelectFeature { feature_id: fid },
                                    );
                                } else {
                                    app.selection_label = name.clone();
                                }
                                sync_bridge(&bridge.read(), &app);
                            },
                            span { class: "browser-row-leaf-spacer" }
                            span { class: "browser-row-icon",
                                CadIconSvg { icon, size: 15 }
                            }
                            span { class: "browser-row-label", "{item.name}" }
                            span { class: "virtual-tree-badge", "{kind_label}" }
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_named_selections_section(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: Option<LiveMountedNodes>,
    portal: Option<Signal<OverlayPortalState>>,
    mut named_sel_open: Signal<bool>,
    items: &[NamedSelRow],
    filter_q: &str,
) -> Element {
    if items.is_empty() {
        return rsx! {};
    }
    let is_filtering = !filter_q.is_empty();
    let matching: Vec<(usize, &NamedSelRow)> = items
        .iter()
        .enumerate()
        .filter(|(_, item)| matches_filter(filter_q, &item.name))
        .collect();
    if is_filtering && !matches_filter(filter_q, "named selections") && matching.is_empty() {
        return rsx! {};
    }
    let expanded = *named_sel_open.read() || (is_filtering && !matching.is_empty());

    rsx! {
        div {
            id: "model.node.named_selections",
            "data-semantic-id": "model.node.named_selections",
            class: "browser-row browser-depth-1",
            onmounted: move |evt| {
                register_mounted_node_opt(
                    mounted_nodes,
                    state,
                    "model.node.named_selections",
                    evt.data(),
                );
            },
            onclick: move |_| {
                close_sidebar_popovers(state, portal);
                let cur = *named_sel_open.read();
                named_sel_open.set(!cur);
            },
            span { class: "browser-row-chevron",
                CadIconSvg {
                    icon: if expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                    size: 14,
                }
            }
            span { class: "browser-row-icon",
                CadIconSvg { icon: CadIcon::Target, size: 16 }
            }
            span { class: "browser-row-label", "Named Selections ({items.len()})" }
        }
        if expanded {
            for (idx, item) in matching {
                {
                    let row_id = format!("model.named_sel.{idx}");
                    let name = item.name.clone();
                    let fid_opt = item.feature_id;
                    rsx! {
                        div {
                            key: "named-sel-{idx}",
                            id: "{row_id}",
                            class: "browser-row browser-depth-2",
                            onclick: move |_| {
                                close_sidebar_popovers(state, portal);
                                let mut app = state.write();
                                if let Some(fid) = fid_opt {
                                    let _ = app.dispatch_human_action(
                                        &StudioAction::SidebarSelectFeature { feature_id: fid },
                                    );
                                } else {
                                    app.selection_label = name.clone();
                                }
                                sync_bridge(&bridge.read(), &app);
                            },
                            span { class: "browser-row-leaf-spacer" }
                            span { class: "browser-row-icon",
                                CadIconSvg { icon: CadIcon::Target, size: 14 }
                            }
                            span { class: "browser-row-label", "{item.name}" }
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_assembly_sections(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: Option<LiveMountedNodes>,
    portal: Option<Signal<OverlayPortalState>>,
    mut components_open: Signal<bool>,
    mut mates_open: Signal<bool>,
    mut explode_open: Signal<bool>,
    snap: &ModelBrowserSnapshot,
    filter_q: &str,
) -> Element {
    let is_filtering = !filter_q.is_empty();
    let comps_match: Vec<&AssemblyComponentRow> = snap
        .assembly_components
        .iter()
        .filter(|c| matches_filter(filter_q, &c.name) || matches_filter(filter_q, &c.part_number))
        .collect();
    let show_comps =
        !is_filtering || matches_filter(filter_q, "components") || !comps_match.is_empty();
    let comps_expanded = *components_open.read() || (is_filtering && !comps_match.is_empty());

    let mates_match: Vec<&AssemblyMateRow> = snap
        .assembly_mates
        .iter()
        .filter(|m| matches_filter(filter_q, &m.name) || matches_filter(filter_q, &m.kind_label))
        .collect();
    let show_mates = !is_filtering || matches_filter(filter_q, "mates") || !mates_match.is_empty();
    let mates_expanded = *mates_open.read() || (is_filtering && !mates_match.is_empty());

    let explode_match: Vec<&ExplodeStepRow> = snap
        .explode_steps
        .iter()
        .filter(|s| matches_filter(filter_q, &s.label))
        .collect();
    let show_explode =
        !is_filtering || matches_filter(filter_q, "exploded views") || !explode_match.is_empty();
    let explode_expanded = *explode_open.read() || (is_filtering && !explode_match.is_empty());

    let show_bom = !is_filtering
        || matches_filter(filter_q, "bom")
        || matches_filter(filter_q, "bill of materials");
    let explode_pct = (snap.explode_factor * 100.0).round() as i32;

    rsx! {
        if show_comps {
            div {
                id: "assembly.node.components",
                "data-semantic-id": "assembly.node.components",
                class: "browser-row browser-depth-1",
                onmounted: move |evt| {
                    register_mounted_node_opt(
                        mounted_nodes,
                        state,
                        "assembly.node.components",
                        evt.data(),
                    );
                },
                onclick: move |_| {
                    close_sidebar_popovers(state, portal);
                    let cur = *components_open.read();
                    components_open.set(!cur);
                },
                span { class: "browser-row-chevron",
                    CadIconSvg {
                        icon: if comps_expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                        size: 14,
                    }
                }
                span { class: "browser-row-icon",
                    CadIconSvg { icon: CadIcon::Assembly, size: 16 }
                }
                span { class: "browser-row-label", "Components ({snap.assembly_components.len()})" }
                div { class: "browser-row-actions is-hover-reveal",
                    button {
                        id: "assembly.components.add",
                        class: "browser-icon-btn add",
                        title: "Insert Assembly Component",
                        onclick: move |evt| {
                            evt.stop_propagation();
                            close_sidebar_popovers(state, portal);
                            let mut app = state.write();
                            app.open_tool_setup(ToolSetupKind::AssemblyInsert);
                            sync_bridge(&bridge.read(), &app);
                        },
                        CadIconSvg { icon: CadIcon::Plus, size: 14 }
                    }
                }
            }
            if comps_expanded {
                if comps_match.is_empty() {
                    div { class: "browser-empty", "No components" }
                } else {
                    for comp in comps_match {
                        {
                            let bid = comp.body_id;
                            let comp_name = crate::state::clean_body_display_label(&comp.name).to_owned();
                            let row_id = format!("assembly.component.{bid}");
                            let is_sel = snap.selected_bodies.contains(&BodyId(bid));
                            let icon = if comp.is_fastener { CadIcon::Bolt } else { CadIcon::Part };
                            rsx! {
                                div {
                                    key: "asm-comp-{bid}",
                                    id: "{row_id}",
                                    class: if is_sel {
                                        "browser-row browser-depth-2 selected"
                                    } else {
                                        "browser-row browser-depth-2"
                                    },
                                    title: "{comp.part_number}",
                                    onclick: move |_| {
                                        close_sidebar_popovers(state, portal);
                                        let mut app = state.write();
                                        if app.select_body(bid, false).is_err() {
                                            app.selection_label = comp_name.clone();
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    span { class: "browser-row-leaf-spacer" }
                                    span { class: "browser-row-icon",
                                        CadIconSvg { icon, size: 15 }
                                    }
                                    span { class: "browser-row-label", "{comp_name}" }
                                }
                            }
                        }
                    }
                }
            }
        }

        if show_mates {
            div {
                id: "assembly.node.mates",
                "data-semantic-id": "assembly.node.mates",
                class: "browser-row browser-depth-1",
                onmounted: move |evt| {
                    register_mounted_node_opt(
                        mounted_nodes,
                        state,
                        "assembly.node.mates",
                        evt.data(),
                    );
                },
                onclick: move |_| {
                    close_sidebar_popovers(state, portal);
                    let cur = *mates_open.read();
                    mates_open.set(!cur);
                },
                span { class: "browser-row-chevron",
                    CadIconSvg {
                        icon: if mates_expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                        size: 14,
                    }
                }
                span { class: "browser-row-icon",
                    CadIconSvg { icon: CadIcon::Constraint, size: 16 }
                }
                span { class: "browser-row-label", "Mates ({snap.assembly_mates.len()})" }
                div { class: "browser-row-actions is-hover-reveal",
                    button {
                        id: "assembly.mates.add",
                        class: "browser-icon-btn add",
                        title: "Add Assembly Mate",
                        onclick: move |evt| {
                            evt.stop_propagation();
                            close_sidebar_popovers(state, portal);
                            let mut app = state.write();
                            app.open_tool_setup(ToolSetupKind::AssemblyMate);
                            sync_bridge(&bridge.read(), &app);
                        },
                        CadIconSvg { icon: CadIcon::Plus, size: 14 }
                    }
                }
            }
            if mates_expanded {
                if mates_match.is_empty() {
                    div { class: "browser-empty", "No mates" }
                } else {
                    for mate in mates_match {
                        {
                            let mid = mate.id;
                            let mname = mate.name.clone();
                            let row_id = format!("assembly.mate.{mid}");
                            let cls = if mate.enabled {
                                "browser-row browser-depth-2"
                            } else {
                                "browser-row browser-depth-2 dimmed"
                            };
                            rsx! {
                                div {
                                    key: "asm-mate-{mid}",
                                    id: "{row_id}",
                                    class: "{cls}",
                                    title: "{mate.kind_label}",
                                    onclick: move |_| {
                                        close_sidebar_popovers(state, portal);
                                        let mut app = state.write();
                                        app.selection_label = mname.clone();
                                        app.open_tool_setup(ToolSetupKind::AssemblyMate);
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    span { class: "browser-row-leaf-spacer" }
                                    span { class: "browser-row-icon",
                                        CadIconSvg { icon: CadIcon::Constraint, size: 14 }
                                    }
                                    span { class: "browser-row-label", "{mate.name}" }
                                }
                            }
                        }
                    }
                }
            }
        }

        if show_explode {
            div {
                id: "assembly.node.exploded",
                "data-semantic-id": "assembly.node.exploded",
                class: if snap.is_explode_open {
                    "browser-row browser-depth-1 selected"
                } else {
                    "browser-row browser-depth-1"
                },
                onmounted: move |evt| {
                    register_mounted_node_opt(
                        mounted_nodes,
                        state,
                        "assembly.node.exploded",
                        evt.data(),
                    );
                },
                onclick: move |_| {
                    close_sidebar_popovers(state, portal);
                    let cur = *explode_open.read();
                    explode_open.set(!cur);
                    let mut app = state.write();
                    app.open_explode_panel();
                    sync_bridge(&bridge.read(), &app);
                },
                span { class: "browser-row-chevron",
                    CadIconSvg {
                        icon: if explode_expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                        size: 14,
                    }
                }
                span { class: "browser-row-icon",
                    CadIconSvg { icon: CadIcon::Layers, size: 16 }
                }
                span { class: "browser-row-label", "Exploded Views" }
                if snap.exploded_view {
                    span { class: "virtual-tree-badge", "{explode_pct}%" }
                }
            }
            if explode_expanded {
                if explode_match.is_empty() {
                    div { class: "browser-empty", "No explode steps" }
                } else {
                    for step in explode_match {
                        {
                            let sid = step.id;
                            let row_id = format!("assembly.explode.step.{sid}");
                            let dist_label = format!("{:.1} mm", step.distance_mm);
                            rsx! {
                                div {
                                    key: "asm-explode-{sid}",
                                    id: "{row_id}",
                                    class: "browser-row browser-depth-2",
                                    title: "{dist_label}",
                                    onclick: move |_| {
                                        close_sidebar_popovers(state, portal);
                                        let mut app = state.write();
                                        app.explode_selected_step = Some(sid);
                                        app.open_explode_panel();
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    span { class: "browser-row-leaf-spacer" }
                                    span { class: "browser-row-icon",
                                        CadIconSvg { icon: CadIcon::MoveFace, size: 14 }
                                    }
                                    span { class: "browser-row-label", "{step.label}" }
                                    span { class: "virtual-tree-badge", "{dist_label}" }
                                }
                            }
                        }
                    }
                }
            }
        }

        if show_bom {
            div {
                id: "assembly.node.bom",
                "data-semantic-id": "assembly.node.bom",
                class: if snap.is_bom_open {
                    "browser-row browser-depth-1 selected"
                } else {
                    "browser-row browser-depth-1"
                },
                title: "Open Assembly Bill of Materials",
                onmounted: move |evt| {
                    register_mounted_node_opt(
                        mounted_nodes,
                        state,
                        "assembly.node.bom",
                        evt.data(),
                    );
                },
                onclick: move |_| {
                    close_sidebar_popovers(state, portal);
                    let mut app = state.write();
                    if let Err(err) = app.open_assembly_bom() {
                        app.toast = Some((true, format!("{err}")));
                    }
                    sync_bridge(&bridge.read(), &app);
                },
                span { class: "browser-row-leaf-spacer" }
                span { class: "browser-row-icon",
                    CadIconSvg { icon: CadIcon::Code, size: 16 }
                }
                span { class: "browser-row-label",
                    if let Some(count) = snap.bom_line_count {
                        "BOM ({count})"
                    } else {
                        "BOM"
                    }
                }
                span { class: "virtual-tree-badge", "{snap.bom_kind_label}" }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_sheet_metal_sections(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: Option<LiveMountedNodes>,
    portal: Option<Signal<OverlayPortalState>>,
    mut bends_open: Signal<bool>,
    snap: &ModelBrowserSnapshot,
    filter_q: &str,
) -> Element {
    let is_filtering = !filter_q.is_empty();
    let show_rule = !is_filtering
        || matches_filter(filter_q, "sheet rule")
        || matches_filter(filter_q, &snap.sheet_rule_summary);
    let bends_match: Vec<(usize, &SheetBendRow)> = snap
        .sheet_bends
        .iter()
        .enumerate()
        .filter(|(_, b)| matches_filter(filter_q, &b.label) || matches_filter(filter_q, &b.detail))
        .collect();
    let show_bends = !is_filtering || matches_filter(filter_q, "bends") || !bends_match.is_empty();
    let bends_expanded = *bends_open.read() || (is_filtering && !bends_match.is_empty());
    let show_flat = !is_filtering
        || matches_filter(filter_q, "flat pattern")
        || matches_filter(filter_q, "unfold");
    let base_fid = snap.sheet_base_feature_id;

    rsx! {
        if show_rule {
            div {
                id: "sheet.node.rule",
                "data-semantic-id": "sheet.node.rule",
                class: "browser-row browser-depth-1",
                title: "{snap.sheet_rule_summary}",
                onmounted: move |evt| {
                    register_mounted_node_opt(mounted_nodes, state, "sheet.node.rule", evt.data());
                },
                onclick: move |_| {
                    close_sidebar_popovers(state, portal);
                    let mut app = state.write();
                    if let Some(fid) = base_fid {
                        let _ = app.dispatch_human_action(&StudioAction::SidebarSelectFeature {
                            feature_id: fid,
                        });
                        app.open_feature_inspector();
                    } else {
                        app.open_tool_setup(ToolSetupKind::SheetBaseFlange);
                    }
                    sync_bridge(&bridge.read(), &app);
                },
                span { class: "browser-row-leaf-spacer" }
                span { class: "browser-row-icon",
                    CadIconSvg { icon: CadIcon::SheetMetal, size: 16 }
                }
                span { class: "browser-row-label", "Sheet Rule" }
                span { class: "virtual-tree-badge", "{snap.sheet_rule_summary}" }
            }
        }

        if show_bends {
            div {
                id: "sheet.node.bends",
                "data-semantic-id": "sheet.node.bends",
                class: "browser-row browser-depth-1",
                onmounted: move |evt| {
                    register_mounted_node_opt(mounted_nodes, state, "sheet.node.bends", evt.data());
                },
                onclick: move |_| {
                    close_sidebar_popovers(state, portal);
                    let cur = *bends_open.read();
                    bends_open.set(!cur);
                },
                span { class: "browser-row-chevron",
                    CadIconSvg {
                        icon: if bends_expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                        size: 14,
                    }
                }
                span { class: "browser-row-icon",
                    CadIconSvg { icon: CadIcon::Fillet, size: 16 }
                }
                span { class: "browser-row-label", "Bends ({snap.sheet_bends.len()})" }
                div { class: "browser-row-actions is-hover-reveal",
                    button {
                        id: "sheet.bends.add",
                        class: "browser-icon-btn add",
                        title: "Add Edge Flange",
                        onclick: move |evt| {
                            evt.stop_propagation();
                            close_sidebar_popovers(state, portal);
                            let mut app = state.write();
                            app.open_tool_setup(ToolSetupKind::SheetEdgeFlange);
                            sync_bridge(&bridge.read(), &app);
                        },
                        CadIconSvg { icon: CadIcon::Plus, size: 14 }
                    }
                }
            }
            if bends_expanded {
                if bends_match.is_empty() {
                    div { class: "browser-empty", "No bends" }
                } else {
                    for (idx, bend) in bends_match {
                        {
                            let row_id = format!("sheet.bend.{idx}");
                            let fid_opt = bend.feature_id;
                            rsx! {
                                div {
                                    key: "sheet-bend-{idx}",
                                    id: "{row_id}",
                                    class: "browser-row browser-depth-2",
                                    title: "{bend.detail}",
                                    onclick: move |_| {
                                        close_sidebar_popovers(state, portal);
                                        let mut app = state.write();
                                        if let Some(fid) = fid_opt {
                                            let _ = app.dispatch_human_action(
                                                &StudioAction::SidebarSelectFeature { feature_id: fid },
                                            );
                                            app.open_feature_inspector();
                                        } else {
                                            app.open_tool_setup(ToolSetupKind::SheetEdgeFlange);
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    span { class: "browser-row-leaf-spacer" }
                                    span { class: "browser-row-icon",
                                        CadIconSvg { icon: CadIcon::Fillet, size: 14 }
                                    }
                                    span { class: "browser-row-label", "{bend.label}" }
                                    span { class: "virtual-tree-badge", "{bend.detail}" }
                                }
                            }
                        }
                    }
                }
            }
        }

        if show_flat {
            div {
                id: "sheet.node.flat_pattern",
                "data-semantic-id": "sheet.node.flat_pattern",
                class: "browser-row browser-depth-1",
                title: "Unfold flat pattern and export DXF",
                onmounted: move |evt| {
                    register_mounted_node_opt(
                        mounted_nodes,
                        state,
                        "sheet.node.flat_pattern",
                        evt.data(),
                    );
                },
                onclick: move |_| {
                    close_sidebar_popovers(state, portal);
                    let mut app = state.write();
                    app.open_tool_setup(ToolSetupKind::SheetUnfold);
                    sync_bridge(&bridge.read(), &app);
                },
                span { class: "browser-row-leaf-spacer" }
                span { class: "browser-row-icon",
                    CadIconSvg { icon: CadIcon::Drawing, size: 16 }
                }
                span { class: "browser-row-label", "Flat Pattern" }
                if let Some((w, h, _)) = snap.flat_pattern_summary {
                    span { class: "virtual-tree-badge", "{w:.0}×{h:.0} mm" }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_surface_sections(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: Option<LiveMountedNodes>,
    portal: Option<Signal<OverlayPortalState>>,
    mut curves_open: Signal<bool>,
    mut surf_feats_open: Signal<bool>,
    mut surf_bodies_open: Signal<bool>,
    snap: &ModelBrowserSnapshot,
    filter_q: &str,
) -> Element {
    let is_filtering = !filter_q.is_empty();
    let curves_match: Vec<&(u64, String)> = snap
        .surface_curves
        .iter()
        .filter(|(_, name)| matches_filter(filter_q, name))
        .collect();
    let show_curves =
        !is_filtering || matches_filter(filter_q, "curves") || !curves_match.is_empty();
    let curves_expanded = *curves_open.read() || (is_filtering && !curves_match.is_empty());

    let sfeats_match: Vec<&FeatureTreeRow> = snap
        .surface_features
        .iter()
        .filter(|f| matches_filter(filter_q, &f.label))
        .collect();
    let show_sfeats =
        !is_filtering || matches_filter(filter_q, "surface features") || !sfeats_match.is_empty();
    let sfeats_expanded = *surf_feats_open.read() || (is_filtering && !sfeats_match.is_empty());

    let sbodies_match: Vec<&BodyTreeRow> = snap
        .surface_bodies
        .iter()
        .filter(|b| matches_filter(filter_q, &b.label))
        .collect();
    let show_sbodies =
        !is_filtering || matches_filter(filter_q, "surface bodies") || !sbodies_match.is_empty();
    let sbodies_expanded = *surf_bodies_open.read() || (is_filtering && !sbodies_match.is_empty());

    rsx! {
        if show_curves {
            div {
                id: "surface.node.curves",
                "data-semantic-id": "surface.node.curves",
                class: "browser-row browser-depth-1",
                onmounted: move |evt| {
                    register_mounted_node_opt(
                        mounted_nodes,
                        state,
                        "surface.node.curves",
                        evt.data(),
                    );
                },
                onclick: move |_| {
                    close_sidebar_popovers(state, portal);
                    let cur = *curves_open.read();
                    curves_open.set(!cur);
                },
                span { class: "browser-row-chevron",
                    CadIconSvg {
                        icon: if curves_expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                        size: 14,
                    }
                }
                span { class: "browser-row-icon",
                    CadIconSvg { icon: CadIcon::Spline, size: 16 }
                }
                span { class: "browser-row-label", "Curves ({snap.surface_curves.len()})" }
                div { class: "browser-row-actions is-hover-reveal",
                    button {
                        id: "surface.curves.add",
                        class: "browser-icon-btn add",
                        title: "New Sketch Curve on XY Plane",
                        onclick: move |evt| {
                            evt.stop_propagation();
                            dispatch_sketch_start(state, bridge, portal, "xy");
                        },
                        CadIconSvg { icon: CadIcon::Plus, size: 14 }
                    }
                }
            }
            if curves_expanded {
                if curves_match.is_empty() {
                    div { class: "browser-empty", "No curves" }
                } else {
                    for (fid, label) in curves_match {
                        {
                            let fid_val = *fid;
                            let row_id = format!("surface.curve.{fid_val}");
                            rsx! {
                                div {
                                    key: "surf-curve-{fid_val}",
                                    id: "{row_id}",
                                    class: "browser-row browser-depth-2",
                                    onclick: move |_| {
                                        close_sidebar_popovers(state, portal);
                                        let mut app = state.write();
                                        let _ = app.dispatch_human_action(
                                            &StudioAction::SidebarSelectFeature { feature_id: fid_val },
                                        );
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    span { class: "browser-row-leaf-spacer" }
                                    span { class: "browser-row-icon",
                                        CadIconSvg { icon: CadIcon::Spline, size: 14 }
                                    }
                                    span { class: "browser-row-label", "{label}" }
                                }
                            }
                        }
                    }
                }
            }
        }

        if show_sfeats {
            div {
                id: "surface.node.features",
                "data-semantic-id": "surface.node.features",
                class: "browser-row browser-depth-1",
                onmounted: move |evt| {
                    register_mounted_node_opt(
                        mounted_nodes,
                        state,
                        "surface.node.features",
                        evt.data(),
                    );
                },
                onclick: move |_| {
                    close_sidebar_popovers(state, portal);
                    let cur = *surf_feats_open.read();
                    surf_feats_open.set(!cur);
                },
                span { class: "browser-row-chevron",
                    CadIconSvg {
                        icon: if sfeats_expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                        size: 14,
                    }
                }
                span { class: "browser-row-icon",
                    CadIconSvg { icon: CadIcon::Surface, size: 16 }
                }
                span { class: "browser-row-label", "Surface Features ({snap.surface_features.len()})" }
                div { class: "browser-row-actions is-hover-reveal",
                    button {
                        id: "surface.features.add",
                        class: "browser-icon-btn add",
                        title: "Loft Open Surface",
                        onclick: move |evt| {
                            evt.stop_propagation();
                            close_sidebar_popovers(state, portal);
                            let mut app = state.write();
                            app.open_tool_setup(ToolSetupKind::SurfaceLoft);
                            sync_bridge(&bridge.read(), &app);
                        },
                        CadIconSvg { icon: CadIcon::Plus, size: 14 }
                    }
                }
            }
            if sfeats_expanded {
                if sfeats_match.is_empty() {
                    div { class: "browser-empty", "No surface features" }
                } else {
                    for feat in sfeats_match {
                        {
                            let fid_val = feat.id;
                            let row_id = format!("surface.feature.{fid_val}");
                            rsx! {
                                div {
                                    key: "surf-feat-{fid_val}",
                                    id: "{row_id}",
                                    class: if feat.is_selected {
                                        "browser-row browser-depth-2 selected"
                                    } else {
                                        "browser-row browser-depth-2"
                                    },
                                    onclick: move |_| {
                                        close_sidebar_popovers(state, portal);
                                        let mut app = state.write();
                                        let _ = app.dispatch_human_action(
                                            &StudioAction::SidebarSelectFeature { feature_id: fid_val },
                                        );
                                        app.open_feature_inspector();
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    span { class: "browser-row-leaf-spacer" }
                                    span { class: "browser-row-icon",
                                        CadIconSvg { icon: feat.icon, size: 14 }
                                    }
                                    span { class: "browser-row-label", "{feat.label}" }
                                }
                            }
                        }
                    }
                }
            }
        }

        if show_sbodies {
            div {
                id: "surface.node.bodies",
                "data-semantic-id": "surface.node.bodies",
                class: "browser-row browser-depth-1",
                onmounted: move |evt| {
                    register_mounted_node_opt(
                        mounted_nodes,
                        state,
                        "surface.node.bodies",
                        evt.data(),
                    );
                },
                onclick: move |_| {
                    close_sidebar_popovers(state, portal);
                    let cur = *surf_bodies_open.read();
                    surf_bodies_open.set(!cur);
                },
                span { class: "browser-row-chevron",
                    CadIconSvg {
                        icon: if sbodies_expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                        size: 14,
                    }
                }
                span { class: "browser-row-icon",
                    CadIconSvg { icon: CadIcon::Layers, size: 16 }
                }
                span { class: "browser-row-label", "Surface Bodies ({snap.surface_bodies.len()})" }
            }
            if sbodies_expanded {
                if sbodies_match.is_empty() {
                    div { class: "browser-empty", "No open surface bodies" }
                } else {
                    for body in sbodies_match {
                        {
                            let bid = body.id;
                            let is_vis = body.visible;
                            let bname = body.label.clone();
                            let row_id = format!("surface.body.{bid}");
                            let is_sel = snap.selected_bodies.contains(&BodyId(bid));
                            rsx! {
                                div {
                                    key: "surf-body-{bid}",
                                    id: "{row_id}",
                                    class: if is_sel {
                                        "browser-row browser-depth-2 selected"
                                    } else {
                                        "browser-row browser-depth-2"
                                    },
                                    onclick: move |_| {
                                        close_sidebar_popovers(state, portal);
                                        let mut app = state.write();
                                        if app.select_body(bid, false).is_err() {
                                            app.selection_label = bname.clone();
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    span { class: "browser-row-leaf-spacer" }
                                    span { class: "browser-row-icon",
                                        CadIconSvg { icon: CadIcon::Surface, size: 14 }
                                    }
                                    span { class: "browser-row-label", "{body.label}" }
                                    div { class: "browser-row-actions",
                                        button {
                                            class: if is_vis {
                                                "browser-icon-btn"
                                            } else {
                                                "browser-icon-btn dimmed"
                                            },
                                            title: if is_vis { "Hide surface body" } else { "Show surface body" },
                                            onclick: move |evt| {
                                                evt.stop_propagation();
                                                let mut app = state.write();
                                                let _ = app.dispatch_human_action(
                                                    &StudioAction::SidebarToggleBodyVisibility { body_id: bid },
                                                );
                                                sync_bridge(&bridge.read(), &app);
                                            },
                                            CadIconSvg {
                                                icon: if is_vis { CadIcon::Eye } else { CadIcon::EyeOff },
                                                size: 14,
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
    }
}
