//! Contextual Sketch Browser view for the left sidebar.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use calibr::sketch::{
    PointHandle, SketchConstraint, SketchConstraintId, SketchEntityRef, SketchPointId,
    SketchSegmentId, SketchSegmentKind,
};
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::root::LiveMountedNodes;
use crate::components::widgets::{OverlayPortalState, PopoverRegistry, SelectOption};
use crate::state::StudioState;
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

use super::{
    AnchorMap, close_sidebar_popovers, dispatch_sketch_start, is_popover_open, matches_filter,
    open_sidebar_popover, register_mounted_node_opt, register_sidebar_popover,
    render_browser_filter_bar,
};

#[derive(Clone, PartialEq)]
struct SketchSegmentItem {
    id: SketchSegmentId,
    icon: CadIcon,
    label: String,
    is_construction: bool,
    is_fixed: bool,
    is_selected: bool,
}

#[derive(Clone, PartialEq)]
struct SketchPointItem {
    id: SketchPointId,
    label: String,
}

#[derive(Clone, PartialEq)]
struct SketchConstraintItem {
    id: SketchConstraintId,
    is_dimension: bool,
    icon: CadIcon,
    label: String,
    is_driven: bool,
    is_enabled: bool,
    is_selected: bool,
}

struct SketchBrowserSnapshot {
    sketch_title: String,
    has_active_sketch: bool,
    pending_plane_pick: bool,
    segments: Vec<SketchSegmentItem>,
    points: Vec<SketchPointItem>,
    dimensions: Vec<SketchConstraintItem>,
    constraints: Vec<SketchConstraintItem>,
    selected_segment_count: usize,
    root_selected: bool,
    open_popover_id: Option<String>,
}

fn format_dim_value(val: f64) -> String {
    if !val.is_finite() {
        return "0".to_owned();
    }
    let rounded = (val * 100.0).round() / 100.0;
    if (rounded - rounded.round()).abs() < 1e-6 {
        format!("{}", rounded.round() as i64)
    } else {
        let s = format!("{rounded:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

const fn sketch_segment_kind_name_and_icon(kind: &SketchSegmentKind) -> (&'static str, CadIcon) {
    match kind {
        SketchSegmentKind::Line { .. } => ("Line", CadIcon::Line),
        SketchSegmentKind::Arc { .. } => ("Arc", CadIcon::Arc),
        SketchSegmentKind::Circle { .. } => ("Circle", CadIcon::Circle),
        SketchSegmentKind::Nurbs(_) => ("Spline", CadIcon::Spline),
        SketchSegmentKind::Ellipse { .. } => ("Ellipse", CadIcon::Ellipse),
        SketchSegmentKind::Slot { .. } => ("Slot", CadIcon::Slot),
        SketchSegmentKind::Polygon { .. } => ("Polygon", CadIcon::Polygon),
    }
}

fn seg_name(sid: SketchSegmentId, seg_labels: &BTreeMap<SketchSegmentId, String>) -> String {
    seg_labels
        .get(&sid)
        .cloned()
        .unwrap_or_else(|| format!("{sid}"))
}

fn format_point_handle_label(
    handle: PointHandle,
    seg_labels: &BTreeMap<SketchSegmentId, String>,
    pt_labels: &BTreeMap<SketchPointId, String>,
) -> String {
    match handle {
        PointHandle::Point(pid) => pt_labels
            .get(&pid)
            .cloned()
            .unwrap_or_else(|| format!("{pid}")),
        PointHandle::SegmentStart(sid) => format!("{} Start", seg_name(sid, seg_labels)),
        PointHandle::SegmentEnd(sid) => format!("{} End", seg_name(sid, seg_labels)),
        PointHandle::SegmentCenter(sid) => format!("{} Center", seg_name(sid, seg_labels)),
    }
}

fn format_entity_ref_label(
    entity: SketchEntityRef,
    seg_labels: &BTreeMap<SketchSegmentId, String>,
    pt_labels: &BTreeMap<SketchPointId, String>,
) -> String {
    match entity {
        SketchEntityRef::Point(pid) => pt_labels
            .get(&pid)
            .cloned()
            .unwrap_or_else(|| format!("{pid}")),
        SketchEntityRef::Segment(sid) => seg_name(sid, seg_labels),
    }
}

fn append_expr_tag(base: String, expr: Option<&str>) -> String {
    if let Some(expr_str) = expr {
        let trimmed = expr_str.trim();
        if !trimmed.is_empty() {
            return format!("{base} ({trimmed})");
        }
    }
    base
}

#[allow(clippy::too_many_arguments)]
fn build_sketch_constraint_item(
    id: SketchConstraintId,
    constraint: &SketchConstraint,
    enabled: bool,
    driven: bool,
    expr: Option<&str>,
    is_selected: bool,
    seg_labels: &BTreeMap<SketchSegmentId, String>,
    pt_labels: &BTreeMap<SketchPointId, String>,
) -> SketchConstraintItem {
    let (is_dimension, base_label) = match *constraint {
        SketchConstraint::Distance(_, _, v) => (
            true,
            append_expr_tag(format!("Distance · {} mm", format_dim_value(v)), expr),
        ),
        SketchConstraint::HorizontalDistance(_, _, v) => (
            true,
            append_expr_tag(format!("Horizontal · {} mm", format_dim_value(v)), expr),
        ),
        SketchConstraint::VerticalDistance(_, _, v) => (
            true,
            append_expr_tag(format!("Vertical · {} mm", format_dim_value(v)), expr),
        ),
        SketchConstraint::Radius(s, v) => (
            true,
            append_expr_tag(
                format!("R{} mm · {}", format_dim_value(v), seg_name(s, seg_labels)),
                expr,
            ),
        ),
        SketchConstraint::Diameter(s, v) => (
            true,
            append_expr_tag(
                format!("Ø{} mm · {}", format_dim_value(v), seg_name(s, seg_labels)),
                expr,
            ),
        ),
        SketchConstraint::Angle(_, _, rad) => (
            true,
            append_expr_tag(
                format!("Angle · {}°", format_dim_value(rad.to_degrees())),
                expr,
            ),
        ),
        SketchConstraint::Fixed(e) => (
            false,
            format!(
                "Fixed · {}",
                format_entity_ref_label(e, seg_labels, pt_labels)
            ),
        ),
        SketchConstraint::Coincident(a, b) => (
            false,
            format!(
                "Coincident · {}, {}",
                format_point_handle_label(a, seg_labels, pt_labels),
                format_point_handle_label(b, seg_labels, pt_labels)
            ),
        ),
        SketchConstraint::Horizontal(s) => {
            (false, format!("Horizontal · {}", seg_name(s, seg_labels)))
        }
        SketchConstraint::Vertical(s) => (false, format!("Vertical · {}", seg_name(s, seg_labels))),
        SketchConstraint::Parallel(a, b) => (
            false,
            format!(
                "Parallel · {}, {}",
                seg_name(a, seg_labels),
                seg_name(b, seg_labels)
            ),
        ),
        SketchConstraint::Perpendicular(a, b) => (
            false,
            format!(
                "Perpendicular · {}, {}",
                seg_name(a, seg_labels),
                seg_name(b, seg_labels)
            ),
        ),
        SketchConstraint::PointOnLine(p, s) => (
            false,
            format!(
                "Point on Line · {}, {}",
                format_point_handle_label(p, seg_labels, pt_labels),
                seg_name(s, seg_labels)
            ),
        ),
        SketchConstraint::PointOnCircle(p, s) => (
            false,
            format!(
                "Point on Circle · {}, {}",
                format_point_handle_label(p, seg_labels, pt_labels),
                seg_name(s, seg_labels)
            ),
        ),
        SketchConstraint::Tangent(a, b) => (
            false,
            format!(
                "Tangent · {}, {}",
                seg_name(a, seg_labels),
                seg_name(b, seg_labels)
            ),
        ),
        SketchConstraint::EqualLength(a, b) => (
            false,
            format!(
                "Equal Length · {}, {}",
                seg_name(a, seg_labels),
                seg_name(b, seg_labels)
            ),
        ),
        SketchConstraint::EqualRadius(a, b) => (
            false,
            format!(
                "Equal Radius · {}, {}",
                seg_name(a, seg_labels),
                seg_name(b, seg_labels)
            ),
        ),
        SketchConstraint::Concentric(a, b) => (
            false,
            format!(
                "Concentric · {}, {}",
                seg_name(a, seg_labels),
                seg_name(b, seg_labels)
            ),
        ),
        SketchConstraint::Midpoint(p, s) => (
            false,
            format!(
                "Midpoint · {}, {}",
                format_point_handle_label(p, seg_labels, pt_labels),
                seg_name(s, seg_labels)
            ),
        ),
        SketchConstraint::Symmetric(a, b, axis) => (
            false,
            format!(
                "Symmetric · {}, {} / {}",
                format_point_handle_label(a, seg_labels, pt_labels),
                format_point_handle_label(b, seg_labels, pt_labels),
                seg_name(axis, seg_labels)
            ),
        ),
    };
    let label = if driven {
        format!("{base_label} [Ref]")
    } else {
        base_label
    };
    SketchConstraintItem {
        id,
        is_dimension,
        icon: if is_dimension {
            CadIcon::Measure
        } else {
            CadIcon::Constraint
        },
        label,
        is_driven: driven,
        is_enabled: enabled,
        is_selected,
    }
}

fn read_sketch_snapshot(app: &StudioState) -> SketchBrowserSnapshot {
    let mut sketch_count = 0usize;
    let mut selected_sketch_label: Option<String> = None;
    let sketch_fids: BTreeSet<u64> = app
        .history
        .doc
        .features()
        .into_iter()
        .filter(|f| f.kind == "sketch")
        .map(|f| {
            sketch_count += 1;
            f.id.0
        })
        .collect();
    for feat in &app.features {
        if feat.is_selected && sketch_fids.contains(&feat.id) {
            selected_sketch_label = Some(feat.label.clone());
            break;
        }
    }
    let sketch_title =
        selected_sketch_label.unwrap_or_else(|| format!("Sketch {}", sketch_count + 1));

    let mut segments = Vec::new();
    let mut points = Vec::new();
    let mut dimensions = Vec::new();
    let mut constraints = Vec::new();

    if let Some((sketch, _)) = app.active_sketch.as_ref() {
        let mut line_n = 0usize;
        let mut arc_n = 0usize;
        let mut circle_n = 0usize;
        let mut spline_n = 0usize;
        let mut ellipse_n = 0usize;
        let mut slot_n = 0usize;
        let mut poly_n = 0usize;
        let mut seg_labels = BTreeMap::new();
        let mut pt_labels = BTreeMap::new();

        for (&sid, seg) in &sketch.segments {
            let (kind_name, icon) = sketch_segment_kind_name_and_icon(&seg.kind);
            let n = match &seg.kind {
                SketchSegmentKind::Line { .. } => {
                    line_n += 1;
                    line_n
                }
                SketchSegmentKind::Arc { .. } => {
                    arc_n += 1;
                    arc_n
                }
                SketchSegmentKind::Circle { .. } => {
                    circle_n += 1;
                    circle_n
                }
                SketchSegmentKind::Nurbs(_) => {
                    spline_n += 1;
                    spline_n
                }
                SketchSegmentKind::Ellipse { .. } => {
                    ellipse_n += 1;
                    ellipse_n
                }
                SketchSegmentKind::Slot { .. } => {
                    slot_n += 1;
                    slot_n
                }
                SketchSegmentKind::Polygon { .. } => {
                    poly_n += 1;
                    poly_n
                }
            };
            let label = format!("{kind_name} {n}");
            seg_labels.insert(sid, label.clone());
            segments.push(SketchSegmentItem {
                id: sid,
                icon,
                label,
                is_construction: seg.is_construction,
                is_fixed: seg.fixed,
                is_selected: app.selected_sketch_segments.contains(&sid),
            });
        }

        for (idx, (&pid, _)) in sketch.points.iter().enumerate() {
            let label = format!("Point {}", idx + 1);
            pt_labels.insert(pid, label.clone());
            points.push(SketchPointItem { id: pid, label });
        }

        for (&cid, entry) in &sketch.constraints {
            let item = build_sketch_constraint_item(
                cid,
                &entry.constraint,
                entry.enabled,
                entry.driven,
                entry.expr.as_deref(),
                app.selected_sketch_constraint == Some(cid),
                &seg_labels,
                &pt_labels,
            );
            if item.is_dimension {
                dimensions.push(item);
            } else {
                constraints.push(item);
            }
        }
    }

    let root_selected =
        app.selected_sketch_segments.is_empty() && app.selected_sketch_constraint.is_none();

    SketchBrowserSnapshot {
        sketch_title,
        has_active_sketch: app.active_sketch.is_some(),
        pending_plane_pick: app.pending_sketch_plane_pick,
        segments,
        points,
        dimensions,
        constraints,
        selected_segment_count: app.selected_sketch_segments.len(),
        root_selected,
        open_popover_id: app.open_popover_id.clone(),
    }
}

#[component]
pub(super) fn SketchBrowser() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mounted_nodes = try_consume_context::<LiveMountedNodes>();
    let portal = try_consume_context::<Signal<OverlayPortalState>>();
    let mut popover_registry = try_consume_context::<PopoverRegistry>();

    let filter_query = use_signal(String::new);
    let mut root_open = use_signal(|| true);
    let mut entities_open = use_signal(|| true);
    let mut dims_open = use_signal(|| true);
    let mut constraints_open = use_signal(|| true);
    let mounted_anchors: AnchorMap =
        use_hook(|| Rc::new(RefCell::new(BTreeMap::<String, Rc<MountedData>>::new())));

    let snap = {
        let app = state.read();
        read_sketch_snapshot(&app)
    };

    let filter_raw = filter_query.read().clone();
    let filter_q = filter_raw.trim().to_ascii_lowercase();
    let is_filtering = !filter_q.is_empty();

    let filtered_segments: Vec<SketchSegmentItem> = snap
        .segments
        .iter()
        .filter(|item| {
            matches_filter(&filter_q, &item.label)
                || (item.is_construction && matches_filter(&filter_q, "construction reference"))
                || (item.is_fixed && matches_filter(&filter_q, "fixed"))
        })
        .cloned()
        .collect();
    let filtered_points: Vec<SketchPointItem> = snap
        .points
        .iter()
        .filter(|pt| matches_filter(&filter_q, &pt.label))
        .cloned()
        .collect();
    let filtered_dims: Vec<SketchConstraintItem> = snap
        .dimensions
        .iter()
        .filter(|item| matches_filter(&filter_q, &item.label))
        .cloned()
        .collect();
    let filtered_cons: Vec<SketchConstraintItem> = snap
        .constraints
        .iter()
        .filter(|item| matches_filter(&filter_q, &item.label))
        .cloned()
        .collect();

    let total_entities = snap.segments.len() + snap.points.len();
    let show_entities_hdr = !is_filtering
        || matches_filter(&filter_q, "entities")
        || !filtered_segments.is_empty()
        || !filtered_points.is_empty();
    let show_dims_hdr =
        !is_filtering || matches_filter(&filter_q, "dimensions") || !filtered_dims.is_empty();
    let show_cons_hdr =
        !is_filtering || matches_filter(&filter_q, "constraints") || !filtered_cons.is_empty();

    let root_expanded = *root_open.read() || is_filtering;
    let entities_expanded = *entities_open.read()
        || (is_filtering && (!filtered_segments.is_empty() || !filtered_points.is_empty()));
    let dims_expanded = *dims_open.read() || (is_filtering && !filtered_dims.is_empty());
    let cons_expanded = *constraints_open.read() || (is_filtering && !filtered_cons.is_empty());

    let mut header_opts = vec![
        SelectOption::new("expand_all", "Expand All"),
        SelectOption::new("collapse_all", "Collapse All"),
    ];
    if snap.selected_segment_count > 0 {
        header_opts.push(SelectOption::new(
            "toggle_construction",
            "Toggle Construction",
        ));
    }
    if snap.has_active_sketch {
        header_opts.push(SelectOption::new("finish", "Finish Sketch"));
        header_opts.push(SelectOption::new("discard", "Discard Sketch"));
    }

    let header_more_select = Callback::new(move |value: String| match value.as_str() {
        "expand_all" => {
            root_open.set(true);
            entities_open.set(true);
            dims_open.set(true);
            constraints_open.set(true);
        }
        "collapse_all" => {
            entities_open.set(false);
            dims_open.set(false);
            constraints_open.set(false);
        }
        "toggle_construction" => {
            let mut app = state.write();
            if let Err(err) = app.toggle_sketch_construction() {
                app.toast = Some((true, format!("{err}")));
            }
            sync_bridge(&bridge.read(), &app);
        }
        "finish" => {
            let mut app = state.write();
            if let Err(err) =
                app.dispatch_human_action(&StudioAction::SketchFinish { discard: false })
            {
                app.toast = Some((true, format!("{err}")));
            }
            sync_bridge(&bridge.read(), &app);
        }
        "discard" => {
            let mut app = state.write();
            if let Err(err) =
                app.dispatch_human_action(&StudioAction::SketchFinish { discard: true })
            {
                app.toast = Some((true, format!("{err}")));
            }
            sync_bridge(&bridge.read(), &app);
        }
        _ => {}
    });

    register_sidebar_popover(
        &mut popover_registry,
        "sketch.browser.more",
        header_opts.clone(),
        196.0,
        header_more_select,
    );
    register_sidebar_popover(
        &mut popover_registry,
        "sketch.browser.root.more",
        header_opts.clone(),
        196.0,
        header_more_select,
    );

    let header_more_open = is_popover_open(portal, &snap.open_popover_id, "sketch.browser.more");
    let root_more_open = is_popover_open(portal, &snap.open_popover_id, "sketch.browser.root.more");
    let anchors_hdr = mounted_anchors.clone();
    let anchors_hdr_click = mounted_anchors.clone();
    let anchors_root = mounted_anchors.clone();
    let anchors_root_click = mounted_anchors;
    let header_opts_click = header_opts.clone();
    let root_opts_click = header_opts;

    rsx! {
        aside {
            id: "sketch.browser",
            class: "left-sidebar browser-shell",
            div { class: "browser-header",
                span { class: "browser-title", "Sketch" }
                button {
                    id: "sketch.browser.more",
                    "data-semantic-id": "sketch.browser.more",
                    class: if header_more_open {
                        "browser-icon-btn open active"
                    } else {
                        "browser-icon-btn open"
                    },
                    title: "Sketch browser actions",
                    onmounted: move |evt| {
                        let data = evt.data();
                        anchors_hdr
                            .borrow_mut()
                            .insert("sketch.browser.more".to_owned(), data.clone());
                        register_mounted_node_opt(mounted_nodes, state, "sketch.browser.more", data);
                    },
                    onclick: move |evt| {
                        evt.stop_propagation();
                        let handle = anchors_hdr_click
                            .borrow()
                            .get("sketch.browser.more")
                            .cloned();
                        open_sidebar_popover(
                            state,
                            portal,
                            "sketch.browser.more",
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
                "sketch.browser.filter",
                "sketch.browser.filter.clear",
                "Filter tree",
                filter_query,
            )}

            div { class: "browser-tree",
                if !snap.has_active_sketch {
                    div {
                        class: "browser-row browser-depth-0 selected",
                        span { class: "browser-row-chevron",
                            CadIconSvg { icon: CadIcon::ChevronDown, size: 14 }
                        }
                        span { class: "browser-row-icon",
                            CadIconSvg { icon: CadIcon::Sketch, size: 16 }
                        }
                        span { class: "browser-row-label",
                            if snap.pending_plane_pick {
                                "Pick Sketch Plane"
                            } else {
                                "Start Sketch"
                            }
                        }
                    }
                    for (plane_key, plane_label) in [("xy", "XY Plane"), ("xz", "XZ Plane"), ("yz", "YZ Plane")] {
                        if matches_filter(&filter_q, plane_label) {
                            div {
                                key: "sketch-pick-{plane_key}",
                                id: "sketch.pick.{plane_key}",
                                class: "browser-row browser-depth-1",
                                onclick: move |_| {
                                    dispatch_sketch_start(state, bridge, portal, plane_key);
                                },
                                span { class: "browser-row-leaf-spacer" }
                                span { class: "browser-row-icon",
                                    CadIconSvg { icon: CadIcon::Face, size: 15 }
                                }
                                span { class: "browser-row-label", "{plane_label}" }
                            }
                        }
                    }
                } else {
                    div {
                        id: "sketch.browser.root",
                        "data-semantic-id": "sketch.browser.root",
                        class: if snap.root_selected {
                            "browser-row browser-depth-0 selected"
                        } else {
                            "browser-row browser-depth-0"
                        },
                        onmounted: move |evt| {
                            register_mounted_node_opt(
                                mounted_nodes,
                                state,
                                "sketch.browser.root",
                                evt.data(),
                            );
                        },
                        onclick: move |_| {
                            close_sidebar_popovers(state, portal);
                            let mut app = state.write();
                            app.selected_sketch_segments.clear();
                            app.selected_sketch_constraint = None;
                            app.bump_sketch_revision();
                            sync_bridge(&bridge.read(), &app);
                        },
                        button {
                            class: "browser-row-chevron",
                            title: if root_expanded { "Collapse sketch" } else { "Expand sketch" },
                            onclick: move |evt| {
                                evt.stop_propagation();
                                let cur = *root_open.read();
                                root_open.set(!cur);
                            },
                            CadIconSvg {
                                icon: if root_expanded {
                                    CadIcon::ChevronDown
                                } else {
                                    CadIcon::ChevronRight
                                },
                                size: 14,
                            }
                        }
                        span { class: "browser-row-icon",
                            CadIconSvg { icon: CadIcon::Sketch, size: 16 }
                        }
                        span {
                            class: "browser-row-label",
                            title: "{snap.sketch_title}",
                            "{snap.sketch_title}"
                        }
                        div {
                            class: if root_more_open {
                                "browser-row-actions"
                            } else {
                                "browser-row-actions is-hover-reveal"
                            },
                            button {
                                id: "sketch.browser.root.more",
                                class: if root_more_open {
                                    "browser-icon-btn open active"
                                } else {
                                    "browser-icon-btn open"
                                },
                                title: "Sketch actions",
                                onmounted: move |evt| {
                                    let data = evt.data();
                                    anchors_root
                                        .borrow_mut()
                                        .insert("sketch.browser.root.more".to_owned(), data.clone());
                                    register_mounted_node_opt(
                                        mounted_nodes,
                                        state,
                                        "sketch.browser.root.more",
                                        data,
                                    );
                                },
                                onclick: move |evt| {
                                    evt.stop_propagation();
                                    let handle = anchors_root_click
                                        .borrow()
                                        .get("sketch.browser.root.more")
                                        .cloned();
                                    open_sidebar_popover(
                                        state,
                                        portal,
                                        "sketch.browser.root.more",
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

                    if root_expanded {
                        if show_entities_hdr {
                            div {
                                id: "sketch.browser.entities",
                                class: "browser-row browser-depth-1",
                                onmounted: move |evt| {
                                    register_mounted_node_opt(
                                        mounted_nodes,
                                        state,
                                        "sketch.browser.entities",
                                        evt.data(),
                                    );
                                },
                                onclick: move |_| {
                                    let cur = *entities_open.read();
                                    entities_open.set(!cur);
                                },
                                span { class: "browser-row-chevron",
                                    CadIconSvg {
                                        icon: if entities_expanded {
                                            CadIcon::ChevronDown
                                        } else {
                                            CadIcon::ChevronRight
                                        },
                                        size: 14,
                                    }
                                }
                                span { class: "browser-row-icon",
                                    CadIconSvg { icon: CadIcon::Folder, size: 16 }
                                }
                                span { class: "browser-row-label", "Entities ({total_entities})" }
                            }

                            if entities_expanded {
                                if filtered_segments.is_empty() && filtered_points.is_empty() {
                                    div { class: "browser-empty",
                                        if is_filtering { "No matching entities" } else { "No entities yet" }
                                    }
                                } else {
                                    for seg in filtered_segments {
                                        {
                                            let sid = seg.id;
                                            let row_id = format!("sketch.entity.{}", sid.0);
                                            let mut row_cls = String::from("browser-row browser-depth-2");
                                            if seg.is_selected {
                                                row_cls.push_str(" selected");
                                            }
                                            if seg.is_construction {
                                                row_cls.push_str(" dimmed");
                                            }
                                            rsx! {
                                                div {
                                                    key: "sk-seg-{sid.0}",
                                                    id: "{row_id}",
                                                    class: "{row_cls}",
                                                    onclick: move |_| {
                                                        close_sidebar_popovers(state, portal);
                                                        let mut app = state.write();
                                                        app.select_sketch_segment(sid, false);
                                                        app.bump_sketch_revision();
                                                        sync_bridge(&bridge.read(), &app);
                                                    },
                                                    span { class: "browser-row-leaf-spacer" }
                                                    span { class: "browser-row-icon",
                                                        CadIconSvg { icon: seg.icon, size: 15 }
                                                    }
                                                    span {
                                                        class: "browser-row-label",
                                                        title: "{seg.label}",
                                                        "{seg.label}"
                                                    }
                                                    if seg.is_construction {
                                                        span { class: "virtual-tree-badge is-warn", "REF" }
                                                    } else if seg.is_fixed {
                                                        span { class: "virtual-tree-badge", "FIX" }
                                                    }
                                                    div { class: "browser-row-actions is-hover-reveal",
                                                        button {
                                                            class: if seg.is_construction {
                                                                "browser-icon-btn active"
                                                            } else {
                                                                "browser-icon-btn"
                                                            },
                                                            title: "Toggle construction geometry",
                                                            onclick: move |evt| {
                                                                evt.stop_propagation();
                                                                let mut app = state.write();
                                                                app.select_sketch_segment(sid, false);
                                                                if let Err(err) = app.toggle_sketch_construction() {
                                                                    app.toast = Some((true, format!("{err}")));
                                                                }
                                                                sync_bridge(&bridge.read(), &app);
                                                            },
                                                            CadIconSvg { icon: CadIcon::Construction, size: 13 }
                                                        }
                                                        button {
                                                            class: "browser-icon-btn",
                                                            title: "Delete entity",
                                                            onclick: move |evt| {
                                                                evt.stop_propagation();
                                                                let mut app = state.write();
                                                                app.select_sketch_segment(sid, false);
                                                                let _ = app.delete_selected_sketch_items();
                                                                sync_bridge(&bridge.read(), &app);
                                                            },
                                                            "×"
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    for pt in filtered_points {
                                        div {
                                            key: "sk-pt-{pt.id.0}",
                                            id: "sketch.point.{pt.id.0}",
                                            class: "browser-row browser-depth-2",
                                            span { class: "browser-row-leaf-spacer" }
                                            span { class: "browser-row-icon",
                                                CadIconSvg { icon: CadIcon::Target, size: 15 }
                                            }
                                            span { class: "browser-row-label", "{pt.label}" }
                                        }
                                    }
                                }
                            }
                        }

                        if show_dims_hdr {
                            div {
                                id: "sketch.browser.dimensions",
                                class: "browser-row browser-depth-1",
                                onmounted: move |evt| {
                                    register_mounted_node_opt(
                                        mounted_nodes,
                                        state,
                                        "sketch.browser.dimensions",
                                        evt.data(),
                                    );
                                },
                                onclick: move |_| {
                                    let cur = *dims_open.read();
                                    dims_open.set(!cur);
                                },
                                span { class: "browser-row-chevron",
                                    CadIconSvg {
                                        icon: if dims_expanded {
                                            CadIcon::ChevronDown
                                        } else {
                                            CadIcon::ChevronRight
                                        },
                                        size: 14,
                                    }
                                }
                                span { class: "browser-row-icon",
                                    CadIconSvg { icon: CadIcon::Measure, size: 16 }
                                }
                                span { class: "browser-row-label", "Dimensions ({snap.dimensions.len()})" }
                            }

                            if dims_expanded {
                                if filtered_dims.is_empty() {
                                    div { class: "browser-empty",
                                        if is_filtering { "No matching dimensions" } else { "No dimensions yet" }
                                    }
                                } else {
                                    for dim in filtered_dims {
                                        {
                                            let cid = dim.id;
                                            let mut row_cls = String::from("browser-row browser-depth-2");
                                            if dim.is_selected {
                                                row_cls.push_str(" selected");
                                            }
                                            if !dim.is_enabled || dim.is_driven {
                                                row_cls.push_str(" dimmed");
                                            }
                                            rsx! {
                                                div {
                                                    key: "sk-dim-{cid.0}",
                                                    id: "sketch.dim.{cid.0}",
                                                    class: "{row_cls}",
                                                    onclick: move |_| {
                                                        close_sidebar_popovers(state, portal);
                                                        let mut app = state.write();
                                                        app.selected_sketch_constraint = Some(cid);
                                                        app.selected_sketch_segments.clear();
                                                        app.bump_sketch_revision();
                                                        sync_bridge(&bridge.read(), &app);
                                                    },
                                                    ondoubleclick: move |_| {
                                                        let mut app = state.write();
                                                        let _ = app.open_sketch_dim_edit(cid, [360.0, 220.0]);
                                                        sync_bridge(&bridge.read(), &app);
                                                    },
                                                    onmouseenter: move |_| {
                                                        state.write().hovered_sketch_constraint = Some(cid);
                                                    },
                                                    onmouseleave: move |_| {
                                                        let mut app = state.write();
                                                        if app.hovered_sketch_constraint == Some(cid) {
                                                            app.hovered_sketch_constraint = None;
                                                        }
                                                    },
                                                    span { class: "browser-row-leaf-spacer" }
                                                    span { class: "browser-row-icon",
                                                        CadIconSvg { icon: dim.icon, size: 15 }
                                                    }
                                                    span {
                                                        class: "browser-row-label",
                                                        title: "{dim.label}",
                                                        "{dim.label}"
                                                    }
                                                    div { class: "browser-row-actions is-hover-reveal",
                                                        button {
                                                            class: if dim.is_driven {
                                                                "browser-icon-btn active"
                                                            } else {
                                                                "browser-icon-btn"
                                                            },
                                                            title: if dim.is_driven {
                                                                "Make driving dimension"
                                                            } else {
                                                                "Make driven (reference) dimension"
                                                            },
                                                            onclick: move |evt| {
                                                                evt.stop_propagation();
                                                                let mut app = state.write();
                                                                if let Err(err) = app.toggle_sketch_constraint_driven(cid) {
                                                                    app.toast = Some((true, format!("{err}")));
                                                                }
                                                                sync_bridge(&bridge.read(), &app);
                                                            },
                                                            CadIconSvg {
                                                                icon: if dim.is_driven { CadIcon::EyeOff } else { CadIcon::Eye },
                                                                size: 13,
                                                            }
                                                        }
                                                        button {
                                                            class: "browser-icon-btn",
                                                            title: "Delete dimension",
                                                            onclick: move |evt| {
                                                                evt.stop_propagation();
                                                                let mut app = state.write();
                                                                app.selected_sketch_constraint = Some(cid);
                                                                app.selected_sketch_segments.clear();
                                                                let _ = app.delete_selected_sketch_items();
                                                                sync_bridge(&bridge.read(), &app);
                                                            },
                                                            "×"
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if show_cons_hdr {
                            div {
                                id: "sketch.browser.constraints",
                                class: "browser-row browser-depth-1",
                                onmounted: move |evt| {
                                    register_mounted_node_opt(
                                        mounted_nodes,
                                        state,
                                        "sketch.browser.constraints",
                                        evt.data(),
                                    );
                                },
                                onclick: move |_| {
                                    let cur = *constraints_open.read();
                                    constraints_open.set(!cur);
                                },
                                span { class: "browser-row-chevron",
                                    CadIconSvg {
                                        icon: if cons_expanded {
                                            CadIcon::ChevronDown
                                        } else {
                                            CadIcon::ChevronRight
                                        },
                                        size: 14,
                                    }
                                }
                                span { class: "browser-row-icon",
                                    CadIconSvg { icon: CadIcon::Constraint, size: 16 }
                                }
                                span { class: "browser-row-label", "Constraints ({snap.constraints.len()})" }
                            }

                            if cons_expanded {
                                if filtered_cons.is_empty() {
                                    div { class: "browser-empty",
                                        if is_filtering { "No matching constraints" } else { "No constraints yet" }
                                    }
                                } else {
                                    for con in filtered_cons {
                                        {
                                            let cid = con.id;
                                            let mut row_cls = String::from("browser-row browser-depth-2");
                                            if con.is_selected {
                                                row_cls.push_str(" selected");
                                            }
                                            if !con.is_enabled {
                                                row_cls.push_str(" dimmed");
                                            }
                                            rsx! {
                                                div {
                                                    key: "sk-con-{cid.0}",
                                                    id: "sketch.constraint.{cid.0}",
                                                    class: "{row_cls}",
                                                    onclick: move |_| {
                                                        close_sidebar_popovers(state, portal);
                                                        let mut app = state.write();
                                                        app.selected_sketch_constraint = Some(cid);
                                                        app.selected_sketch_segments.clear();
                                                        app.bump_sketch_revision();
                                                        sync_bridge(&bridge.read(), &app);
                                                    },
                                                    onmouseenter: move |_| {
                                                        state.write().hovered_sketch_constraint = Some(cid);
                                                    },
                                                    onmouseleave: move |_| {
                                                        let mut app = state.write();
                                                        if app.hovered_sketch_constraint == Some(cid) {
                                                            app.hovered_sketch_constraint = None;
                                                        }
                                                    },
                                                    span { class: "browser-row-leaf-spacer" }
                                                    span { class: "browser-row-icon",
                                                        CadIconSvg { icon: con.icon, size: 15 }
                                                    }
                                                    span {
                                                        class: "browser-row-label",
                                                        title: "{con.label}",
                                                        "{con.label}"
                                                    }
                                                    div { class: "browser-row-actions is-hover-reveal",
                                                        button {
                                                            class: "browser-icon-btn",
                                                            title: "Delete constraint",
                                                            onclick: move |evt| {
                                                                evt.stop_propagation();
                                                                let mut app = state.write();
                                                                app.selected_sketch_constraint = Some(cid);
                                                                app.selected_sketch_segments.clear();
                                                                let _ = app.delete_selected_sketch_items();
                                                                sync_bridge(&bridge.read(), &app);
                                                            },
                                                            "×"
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
        }
    }
}
