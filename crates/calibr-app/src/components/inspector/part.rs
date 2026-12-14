use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use super::collectors::{
    hole_size_select_options, hole_standard_select_options, infer_feature_field_unit, plain_opt,
    render_multi_part_collector, render_single_part_collector, strip_matching_unit_suffix,
};
use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::components::widgets::{PopoverSelect, UnitExprInput};
use crate::state::{
    FeatureBuilderKind, FeatureBuilderState, InspectorPanel, PartCollectorTarget, StudioState,
};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

pub(super) fn render_feature_edit(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    fields: Vec<(String, String)>,
    mode_chips: Vec<(String, bool)>,
) -> Element {
    rsx! {
    div { class: "inspector-card",
        for (idx, (label, val)) in fields.iter().enumerate() {
            {
                let unit = infer_feature_field_unit(label, val);
                let display_val = strip_matching_unit_suffix(val, unit);
                let row_cls = if label.len() + val.len() > 21 || val.len() > 13 {
                    Some("field-row field-stacked".to_owned())
                } else {
                    None
                };
                let field_idx = idx;
                let param_name = label.clone();
                let param_name_commit = label.clone();
                rsx! {
                    UnitExprInput {
                        key: "field-{idx}-{label}",
                        label: label.clone(),
                        value: display_val,
                        unit: unit.to_owned(),
                        wrapper_class: row_cls,
                        on_input: move |next_val: String| {
                            let mut app = state.write();
                            if let InspectorPanel::FeatureEdit {
                                ref mut fields, ..
                            } = app.inspector
                                && let Some(slot) = fields.get_mut(field_idx)
                            {
                                slot.1 = next_val;
                            }
                        },
                        on_commit: move |next_val: String| {
                            let mut app = state.write();
                            if let InspectorPanel::FeatureEdit {
                                ref mut fields, ..
                            } = app.inspector
                                && let Some(slot) = fields.get_mut(field_idx)
                            {
                                slot.1 = next_val.clone();
                            }
                            let _ = param_name;
                            if let Err(err) =
                                app.apply_param_edit(&param_name_commit, &next_val)
                            {
                                app.toast = Some((true, format!("{err}")));
                            }
                            sync_bridge(&bridge.read(), &app);
                        },
                    }
                }
            }
        }
        div { style: "display: flex; flex-direction: row; justify-content: flex-end; gap: 6px; margin-top: 6px;",
            button {
                class: "primary-btn",
                onclick: move |_| {
                    let mut app = state.write();
                    let edits = match &app.inspector {
                        InspectorPanel::FeatureEdit { fields, .. } => {
                            fields.clone()
                        }
                        _ => Vec::new(),
                    };
                    for (name, expr) in edits {
                        if let Err(err) = app.apply_param_edit(&name, &expr) {
                            app.toast = Some((true, format!("{err}")));
                        }
                    }
                    sync_bridge(&bridge.read(), &app);
                },
                "Apply & Regen"
            }
        }
    }
    if !mode_chips.is_empty() {
        div { class: "checkbox-group",
            for (chip_idx, (chip_label, active)) in mode_chips.iter().enumerate() {
                button {
                    key: "chip-{chip_idx}-{chip_label}",
                    class: "checkbox-row",
                    onclick: {
                        let label_for_click = chip_label.clone();
                        move |_| {
                            let mut app = state.write();
                            if let Err(err) =
                                app.toggle_feature_edit_flag(&label_for_click)
                            {
                                app.toast = Some((true, format!("{err}")));
                            }
                            sync_bridge(&bridge.read(), &app);
                        }
                    },
                    span {
                        class: if *active { "checkbox-box checked" } else { "checkbox-box" },
                        if *active { "✓" }
                    }
                    span { class: "checkbox-label", "{chip_label}" }
                }
            }
        }
    }
    }
}

pub(super) fn render_feature_builder(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: LiveMountedNodes,
    fb: Box<FeatureBuilderState>,
    active_part_collector: Option<PartCollectorTarget>,
    scene_bodies: Vec<(u64, String)>,
) -> Element {
    let primary_label = match fb.kind {
        FeatureBuilderKind::Extrude | FeatureBuilderKind::Cut => "Depth",
        FeatureBuilderKind::Revolve | FeatureBuilderKind::Draft => "Angle",
        FeatureBuilderKind::Hole => "Diameter",
        FeatureBuilderKind::Fillet => "Radius",
        FeatureBuilderKind::Chamfer => "Distance",
        FeatureBuilderKind::Shell => "Thickness",
    };
    let show_blank_dims =
        fb.kind == FeatureBuilderKind::Extrude && fb.target_summary.starts_with("Blank document");
    let show_revolve_dims =
        fb.kind == FeatureBuilderKind::Revolve && !fb.target_summary.contains("Active sketch");
    let show_hole_depth = fb.kind == FeatureBuilderKind::Hole && !fb.symmetric;
    let is_extrude_cut = matches!(
        fb.kind,
        FeatureBuilderKind::Extrude | FeatureBuilderKind::Cut
    );
    let is_hole_custom =
        fb.kind == FeatureBuilderKind::Hole && fb.hole_standard.eq_ignore_ascii_case("Custom");
    let is_hole_standard = fb.kind == FeatureBuilderKind::Hole && !is_hole_custom;
    let show_primary = fb.kind != FeatureBuilderKind::Hole || is_hole_custom;
    let show_extrude_blind = !is_extrude_cut || fb.end_condition.eq_ignore_ascii_case("Blind");
    let show_chamfer_d2 = fb.kind == FeatureBuilderKind::Chamfer
        && fb.chamfer_mode.eq_ignore_ascii_case("Two Distances");
    let show_chamfer_angle = fb.kind == FeatureBuilderKind::Chamfer
        && fb.chamfer_mode.eq_ignore_ascii_case("Distance & Angle");
    let show_edge_modes = matches!(
        fb.kind,
        FeatureBuilderKind::Fillet | FeatureBuilderKind::Chamfer
    );
    let show_symmetric = matches!(
        fb.kind,
        FeatureBuilderKind::Extrude | FeatureBuilderKind::Cut | FeatureBuilderKind::Revolve
    );
    let show_merge = fb.kind == FeatureBuilderKind::Extrude;
    let show_through_all = fb.kind == FeatureBuilderKind::Hole;
    let edge_mode = fb.edge_mode.clone();

    let primary_unit = match fb.kind {
        FeatureBuilderKind::Revolve | FeatureBuilderKind::Draft => "deg",
        _ => "mm",
    };
    let secondary_label = if show_blank_dims {
        "Width"
    } else if show_revolve_dims {
        "Radius"
    } else if show_hole_depth {
        "Depth"
    } else {
        "Setback D2"
    };
    let tertiary_label = if show_blank_dims { "Length" } else { "Height" };

    let body_chip_label = fb
        .target_body_id
        .map_or_else(String::new, |id| format!("Body #{id}"));
    let face_chip_label = if fb.target_face_anchor.is_some() {
        if fb.target_face_label.is_empty() {
            "Picked Face".to_string()
        } else {
            fb.target_face_label.clone()
        }
    } else {
        String::new()
    };
    let vertex_chip_label = if fb.target_vertex_point.is_some() {
        fb.target_vertex_label.clone()
    } else {
        String::new()
    };
    let axis_chip_label = fb
        .axis_ref
        .as_ref()
        .map(|(_, _, l)| l.clone())
        .unwrap_or_default();

    let end_cond_opts = vec![
        plain_opt("Blind"),
        plain_opt("Through All"),
        plain_opt("Up to Next"),
        plain_opt("Up to Face"),
        plain_opt("Up to Vertex"),
        plain_opt("Offset from Surface"),
    ];
    let chamfer_mode_opts = vec![plain_opt("Two Distances"), plain_opt("Distance & Angle")];
    let hole_std_opts = hole_standard_select_options();
    let hole_kind_opts = vec![
        plain_opt("Clearance"),
        plain_opt("Tapped"),
        plain_opt("Counterbore"),
        plain_opt("Countersink"),
    ];
    let hole_fit_opts = vec![plain_opt("Close"), plain_opt("Normal"), plain_opt("Loose")];
    let hole_size_opts = hole_size_select_options(&fb.hole_standard);

    rsx! {
        div { class: "inspector-card",
            div {
                class: "inspector-target-summary",
                "{fb.target_summary}"
            }
            if !scene_bodies.is_empty() {
                {render_single_part_collector(
                    state,
                    mounted_nodes,
                    "feature.collector.body",
                    "Target Body",
                    PartCollectorTarget::TargetBody,
                    active_part_collector,
                    &body_chip_label,
                    "Active Body (click to pick)...",
                    Callback::new(move |_| {
                        if let InspectorPanel::FeatureBuilder(ref mut b) = state.write().inspector {
                            b.target_body_id = None;
                        }
                    }),
                )}
            }
            if is_extrude_cut {
                PopoverSelect {
                    id: "feature.end_condition".to_owned(),
                    label: "End Condition".to_owned(),
                    options: end_cond_opts,
                    selected: fb.end_condition.clone(),
                    compact: true,
                    preferred_width: Some(220.0),
                    on_select: move |next_cond: String| {
                        let mut app = state.write();
                        if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                            b.end_condition = next_cond;
                        }
                    },
                }
                if fb.end_condition.eq_ignore_ascii_case("Up to Face")
                    || fb.end_condition.eq_ignore_ascii_case("Offset from Surface")
                {
                    {render_single_part_collector(
                        state,
                        mounted_nodes,
                        "feature.collector.face",
                        "Target Face",
                        PartCollectorTarget::BuilderFace,
                        active_part_collector,
                        &face_chip_label,
                        "Click 3D face in viewport...",
                        Callback::new(move |_| {
                            if let InspectorPanel::FeatureBuilder(ref mut b) = state.write().inspector {
                                b.target_face_anchor = None;
                                b.target_face_label.clear();
                            }
                        }),
                    )}
                }
                if fb.end_condition.eq_ignore_ascii_case("Offset from Surface") {
                    UnitExprInput {
                        id: Some("feature.offset_from_surface".to_owned()),
                        label: "Surface Offset".to_owned(),
                        value: strip_matching_unit_suffix(&fb.offset_from_surface_mm, "mm"),
                        unit: "mm".to_owned(),
                        on_input: move |next_val: String| {
                            let mut app = state.write();
                            if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                                b.offset_from_surface_mm = next_val;
                            }
                        },
                    }
                }
                if fb.end_condition.eq_ignore_ascii_case("Up to Vertex") {
                    {render_single_part_collector(
                        state,
                        mounted_nodes,
                        "feature.collector.vertex",
                        "Target Vertex",
                        PartCollectorTarget::BuilderPoint,
                        active_part_collector,
                        &vertex_chip_label,
                        "Click 3D vertex in viewport...",
                        Callback::new(move |_| {
                            if let InspectorPanel::FeatureBuilder(ref mut b) = state.write().inspector {
                                b.target_vertex_point = None;
                                b.target_vertex_label.clear();
                            }
                        }),
                    )}
                }
            }
            if fb.kind == FeatureBuilderKind::Hole {
                {render_single_part_collector(
                    state,
                    mounted_nodes,
                    "feature.collector.face",
                    "Entry Face",
                    PartCollectorTarget::BuilderFace,
                    active_part_collector,
                    &face_chip_label,
                    "Click face (or top face)...",
                    Callback::new(move |_| {
                        if let InspectorPanel::FeatureBuilder(ref mut b) = state.write().inspector {
                            b.target_face_anchor = None;
                            b.target_face_label.clear();
                        }
                    }),
                )}
                PopoverSelect {
                    id: "feature.hole_standard".to_owned(),
                    label: "Hole Standard".to_owned(),
                    options: hole_std_opts,
                    selected: fb.hole_standard.clone(),
                    compact: true,
                    preferred_width: Some(220.0),
                    on_select: move |next_std: String| {
                        let mut app = state.write();
                        if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                            b.hole_standard = next_std.clone();
                            if next_std.eq_ignore_ascii_case("ISO Metric") {
                                b.hole_size = "M6".to_string();
                            } else if next_std.eq_ignore_ascii_case("ANSI Unified") {
                                b.hole_size = "1/4-20".to_string();
                            }
                        }
                    },
                }
                if is_hole_standard {
                    PopoverSelect {
                        id: "feature.hole_kind".to_owned(),
                        label: "Hole Type".to_owned(),
                        options: hole_kind_opts,
                        selected: fb.hole_kind.clone(),
                        compact: true,
                        preferred_width: Some(220.0),
                        on_select: move |next_kind: String| {
                            let mut app = state.write();
                            if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                                b.hole_kind = next_kind;
                            }
                        },
                    }
                    PopoverSelect {
                        id: "feature.hole_size".to_owned(),
                        label: "Fastener Size".to_owned(),
                        options: hole_size_opts,
                        selected: fb.hole_size.clone(),
                        compact: true,
                        preferred_width: Some(220.0),
                        on_select: move |next_sz: String| {
                            let mut app = state.write();
                            if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                                b.hole_size = next_sz;
                            }
                        },
                    }
                    if fb.hole_kind.eq_ignore_ascii_case("Clearance") {
                        PopoverSelect {
                            id: "feature.hole_fit".to_owned(),
                            label: "Clearance Fit".to_owned(),
                            options: hole_fit_opts,
                            selected: fb.hole_fit.clone(),
                            compact: true,
                            preferred_width: Some(220.0),
                            on_select: move |next_fit: String| {
                                let mut app = state.write();
                                if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                                    b.hole_fit = next_fit;
                                }
                            },
                        }
                    }
                }
            }
            if show_primary && show_extrude_blind {
                UnitExprInput {
                    id: Some("feature.primary".to_owned()),
                    label: primary_label.to_owned(),
                    value: strip_matching_unit_suffix(&fb.primary_value, primary_unit),
                    unit: primary_unit.to_owned(),
                    on_input: move |next_val: String| {
                        let mut app = state.write();
                        if let InspectorPanel::FeatureBuilder(b) = &mut app.inspector {
                            b.primary_value = next_val;
                        }
                    },
                }
            }
            if show_blank_dims || show_revolve_dims || show_hole_depth || show_chamfer_d2 {
                UnitExprInput {
                    id: Some("feature.secondary".to_owned()),
                    label: secondary_label.to_owned(),
                    value: strip_matching_unit_suffix(&fb.secondary_value, "mm"),
                    unit: "mm".to_owned(),
                    on_input: move |next_val: String| {
                        let mut app = state.write();
                        if let InspectorPanel::FeatureBuilder(b) =
                            &mut app.inspector
                        {
                            b.secondary_value = next_val;
                        }
                    },
                }
            }
            if show_blank_dims || show_revolve_dims {
                UnitExprInput {
                    label: tertiary_label.to_owned(),
                    value: strip_matching_unit_suffix(&fb.tertiary_value, "mm"),
                    unit: "mm".to_owned(),
                    on_input: move |next_val: String| {
                        let mut app = state.write();
                        if let InspectorPanel::FeatureBuilder(b) =
                            &mut app.inspector
                        {
                            b.tertiary_value = next_val;
                        }
                    },
                }
            }
            if fb.kind == FeatureBuilderKind::Chamfer {
                PopoverSelect {
                    id: "feature.chamfer_mode".to_owned(),
                    label: "Chamfer Mode".to_owned(),
                    options: chamfer_mode_opts,
                    selected: fb.chamfer_mode.clone(),
                    compact: true,
                    preferred_width: Some(220.0),
                    on_select: move |next_mode: String| {
                        let mut app = state.write();
                        if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                            b.chamfer_mode = next_mode;
                        }
                    },
                }
                if show_chamfer_angle {
                    UnitExprInput {
                        id: Some("feature.chamfer_angle".to_owned()),
                        label: "Bevel Angle".to_owned(),
                        value: strip_matching_unit_suffix(&fb.chamfer_angle_deg, "deg"),
                        unit: "deg".to_owned(),
                        on_input: move |next_val: String| {
                            let mut app = state.write();
                            if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                                b.chamfer_angle_deg = next_val;
                            }
                        },
                    }
                }
            }
            if is_extrude_cut {
                UnitExprInput {
                    id: Some("feature.draft_angle".to_owned()),
                    label: "Draft Angle".to_owned(),
                    value: strip_matching_unit_suffix(&fb.draft_angle_deg, "deg"),
                    unit: "deg".to_owned(),
                    on_input: move |next_val: String| {
                        let mut app = state.write();
                        if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                            b.draft_angle_deg = next_val;
                        }
                    },
                }
            }
            if fb.kind == FeatureBuilderKind::Revolve
                || fb.kind == FeatureBuilderKind::Draft
            {
                {render_single_part_collector(
                    state,
                    mounted_nodes,
                    "feature.collector.axis",
                    if fb.kind == FeatureBuilderKind::Draft {
                        "Pull Direction"
                    } else {
                        "Revolve Axis"
                    },
                    PartCollectorTarget::BuilderAxis,
                    active_part_collector,
                    &axis_chip_label,
                    "Click edge or cylinder...",
                    Callback::new(move |_| {
                        if let InspectorPanel::FeatureBuilder(ref mut b) = state.write().inspector {
                            b.axis_ref = None;
                        }
                    }),
                )}
            }
            if fb.kind == FeatureBuilderKind::Draft {
                {render_single_part_collector(
                    state,
                    mounted_nodes,
                    "feature.collector.face",
                    "Neutral Plane",
                    PartCollectorTarget::BuilderFace,
                    active_part_collector,
                    &face_chip_label,
                    "Click neutral planar face...",
                    Callback::new(move |_| {
                        if let InspectorPanel::FeatureBuilder(ref mut b) = state.write().inspector {
                            b.target_face_anchor = None;
                            b.target_face_label.clear();
                        }
                    }),
                )}
            }
            if fb.kind == FeatureBuilderKind::Shell {
                {render_multi_part_collector(
                    state,
                    mounted_nodes,
                    "feature.collector.faces",
                    "Open Faces",
                    PartCollectorTarget::BuilderFaces,
                    active_part_collector,
                    &fb.target_faces,
                    "Click faces to open...",
                    Callback::new(move |idx: usize| {
                        if let InspectorPanel::FeatureBuilder(ref mut b) = state.write().inspector
                            && idx < b.target_faces.len()
                        {
                            b.target_faces.remove(idx);
                        }
                    }),
                )}
            }
            if show_edge_modes {
                {render_multi_part_collector(
                    state,
                    mounted_nodes,
                    "feature.collector.edges",
                    "Target Edges",
                    PartCollectorTarget::BuilderEdges,
                    active_part_collector,
                    &fb.target_edges,
                    "Click B-Rep edges in viewport...",
                    Callback::new(move |idx: usize| {
                        if let InspectorPanel::FeatureBuilder(ref mut b) = state.write().inspector
                            && idx < b.target_edges.len()
                        {
                            b.target_edges.remove(idx);
                        }
                    }),
                )}
            }
            if show_symmetric || show_merge || is_extrude_cut || fb.kind == FeatureBuilderKind::Revolve {
                div { class: "checkbox-group",
                    if show_symmetric {
                        button {
                            id: "feature.symmetric",
                            "data-semantic-id": "feature.symmetric",
                            class: "checkbox-row",
                            onmounted: move |evt| {
                                register_mounted_node(
                                    mounted_nodes,
                                    state,
                                    "feature.symmetric",
                                    evt.data(),
                                );
                            },
                            onclick: move |_| {
                                let mut app = state.write();
                                if let InspectorPanel::FeatureBuilder(b) =
                                    &mut app.inspector
                                {
                                    b.symmetric = !b.symmetric;
                                }
                            },
                            span {
                                class: if fb.symmetric { "checkbox-box checked" } else { "checkbox-box" },
                                if fb.symmetric { "✓" }
                            }
                            span { class: "checkbox-label", "Symmetric" }
                        }
                    }
                    if show_merge {
                        button {
                            id: "feature.merge",
                            "data-semantic-id": "feature.merge",
                            class: "checkbox-row",
                            onmounted: move |evt| {
                                register_mounted_node(
                                    mounted_nodes,
                                    state,
                                    "feature.merge",
                                    evt.data(),
                                );
                            },
                            onclick: move |_| {
                                let mut app = state.write();
                                if let InspectorPanel::FeatureBuilder(b) =
                                    &mut app.inspector
                                {
                                    b.merge = !b.merge;
                                }
                            },
                            span {
                                class: if fb.merge { "checkbox-box checked" } else { "checkbox-box" },
                                if fb.merge { "✓" }
                            }
                            span { class: "checkbox-label", "Merge with Body" }
                        }
                    }
                    if is_extrude_cut {
                        button {
                            id: "feature.direction2",
                            class: "checkbox-row",
                            onclick: move |_| {
                                let mut app = state.write();
                                if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                                    b.direction2_enabled = !b.direction2_enabled;
                                }
                            },
                            span {
                                class: if fb.direction2_enabled { "checkbox-box checked" } else { "checkbox-box" },
                                if fb.direction2_enabled { "✓" }
                            }
                            span { class: "checkbox-label", "Direction 2" }
                        }
                    }
                    if is_extrude_cut || fb.kind == FeatureBuilderKind::Revolve {
                        button {
                            id: "feature.thin_feature",
                            class: "checkbox-row",
                            onclick: move |_| {
                                let mut app = state.write();
                                if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                                    b.thin_feature = !b.thin_feature;
                                }
                            },
                            span {
                                class: if fb.thin_feature { "checkbox-box checked" } else { "checkbox-box" },
                                if fb.thin_feature { "✓" }
                            }
                            span { class: "checkbox-label", "Thin Feature" }
                        }
                    }
                }
            }
            if is_extrude_cut && fb.direction2_enabled {
                UnitExprInput {
                    id: Some("feature.direction2_distance".to_owned()),
                    label: "Dir 2 Depth".to_owned(),
                    value: strip_matching_unit_suffix(&fb.direction2_distance, "mm"),
                    unit: "mm".to_owned(),
                    on_input: move |next_val: String| {
                        let mut app = state.write();
                        if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                            b.direction2_distance = next_val;
                        }
                    },
                }
            }
            if (is_extrude_cut || fb.kind == FeatureBuilderKind::Revolve)
                && fb.thin_feature
            {
                UnitExprInput {
                    id: Some("feature.thin_wall".to_owned()),
                    label: "Wall Thickness".to_owned(),
                    value: strip_matching_unit_suffix(&fb.thin_wall_mm, "mm"),
                    unit: "mm".to_owned(),
                    on_input: move |next_val: String| {
                        let mut app = state.write();
                        if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                            b.thin_wall_mm = next_val;
                        }
                    },
                }
            }
            if show_through_all {
                div { class: "checkbox-group",
                    button {
                        id: "feature.through_all",
                        class: "checkbox-row",
                        onclick: move |_| {
                            let mut app = state.write();
                            if let InspectorPanel::FeatureBuilder(b) =
                                &mut app.inspector
                            {
                                b.symmetric = !b.symmetric;
                            }
                        },
                        span {
                            class: if fb.symmetric { "checkbox-box checked" } else { "checkbox-box" },
                            if fb.symmetric { "✓" }
                        }
                        span { class: "checkbox-label", "Through All" }
                    }
                }
            }
            if show_edge_modes {
                div { class: "checkbox-group",
                    button {
                        id: "feature.tangent_chain",
                        class: "checkbox-row",
                        onclick: move |_| {
                            let mut app = state.write();
                            if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                                b.tangent_chain = !b.tangent_chain;
                            }
                        },
                        span {
                            class: if fb.tangent_chain { "checkbox-box checked" } else { "checkbox-box" },
                            if fb.tangent_chain { "✓" }
                        }
                        span { class: "checkbox-label", "Tangent Chain" }
                    }
                    if fb.kind == FeatureBuilderKind::Fillet {
                        button {
                            id: "feature.variable_radius",
                            class: "checkbox-row",
                            onclick: move |_| {
                                let mut app = state.write();
                                if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                                    b.variable_radius_enabled = !b.variable_radius_enabled;
                                }
                            },
                            span {
                                class: if fb.variable_radius_enabled { "checkbox-box checked" } else { "checkbox-box" },
                                if fb.variable_radius_enabled { "✓" }
                            }
                            span { class: "checkbox-label", "Variable Radius" }
                        }
                    }
                }
                if fb.kind == FeatureBuilderKind::Fillet && fb.variable_radius_enabled {
                    UnitExprInput {
                        id: Some("feature.variable_radius_end".to_owned()),
                        label: "End Radius".to_owned(),
                        value: strip_matching_unit_suffix(&fb.variable_radius_end, "mm"),
                        unit: "mm".to_owned(),
                        on_input: move |next_val: String| {
                            let mut app = state.write();
                            if let InspectorPanel::FeatureBuilder(ref mut b) = app.inspector {
                                b.variable_radius_end = next_val;
                            }
                        },
                    }
                }
                div { class: "segmented-control",
                    for (mode_key, mode_label) in [
                        ("sharp", "Sharp Edges"),
                        ("selected", "Selected"),
                        ("all", "All Edges"),
                    ] {
                        button {
                            key: "edge-mode-{mode_key}",
                            class: if edge_mode.eq_ignore_ascii_case(mode_key) {
                                "seg-btn active"
                            } else {
                                "seg-btn"
                            },
                            onclick: move |_| {
                                let mut app = state.write();
                                if let InspectorPanel::FeatureBuilder(b) =
                                    &mut app.inspector
                                {
                                    b.edge_mode = mode_key.to_string();
                                }
                            },
                            "{mode_label}"
                        }
                    }
                }
            }
            div {
                style: "display: flex; flex-direction: row; justify-content: flex-end; gap: 6px; margin-top: 8px;",
                button {
                    id: "feature.close",
                    class: "secondary-btn",
                    onmounted: move |evt| {
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "feature.close",
                            evt.data(),
                        );
                    },
                    onclick: move |_| {
                        let mut app = state.write();
                        let _ = app.dispatch_human_action(
                            &StudioAction::FeatureBuilderClose,
                        );
                        sync_bridge(&bridge.read(), &app);
                    },
                    "Cancel"
                }
                button {
                    id: "feature.apply",
                    class: "primary-btn",
                    onmounted: move |evt| {
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "feature.apply",
                            evt.data(),
                        );
                    },
                    onclick: move |_| {
                        let mut app = state.write();
                        if let Err(err) = app.dispatch_human_action(
                            &StudioAction::FeatureBuilderApply,
                        ) {
                            app.toast = Some((true, format!("{err}")));
                        }
                        sync_bridge(&bridge.read(), &app);
                    },
                    "Apply"
                }
            }
        }
    }
}
