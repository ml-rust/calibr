use calibr::assembly::{MateId, MateSpec};
use dioxus_native::prelude::*;

use super::collectors::{
    hole_size_select_options, hole_standard_select_options, plain_opt, render_multi_part_collector,
    render_single_part_collector, render_surface_sketch_selector, strip_matching_unit_suffix,
};
use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::components::widgets::{PopoverSelect, SelectOption, UnitExprInput};
use crate::document::has_native_file_dialog;
use crate::state::{
    InspectorPanel, PartCollectorTarget, StudioState, ToolSetupKind, ToolSetupState,
};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

#[allow(clippy::too_many_arguments)]
pub(super) fn render_tool_setup(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: LiveMountedNodes,
    ts: Box<ToolSetupState>,
    active_part_collector: Option<PartCollectorTarget>,
    scene_bodies: Vec<(u64, String)>,
    assembly_mates: Vec<MateSpec>,
    sketch_names: Vec<String>,
    active_flat_summary: Option<(f64, f64, usize, f64)>,
) -> Element {
    let is_tool_hole_custom =
        ts.kind == ToolSetupKind::Hole && ts.hole_standard.eq_ignore_ascii_case("Custom");
    let primary_spec: Option<(&str, &str)> = match ts.kind {
        ToolSetupKind::LinearPattern | ToolSetupKind::CircularPattern => Some(("Count", "")),
        ToolSetupKind::Hole if is_tool_hole_custom => Some(("Diameter", "mm")),
        ToolSetupKind::AddBox | ToolSetupKind::SheetBaseFlange => Some(("Width", "mm")),
        ToolSetupKind::SketchFillet => Some(("Radius", "mm")),
        ToolSetupKind::SketchOffset => Some(("Offset", "mm")),
        ToolSetupKind::SurfaceThicken => Some(("Thickness", "mm")),
        ToolSetupKind::SurfaceExtend => Some(("Distance", "mm")),
        ToolSetupKind::SurfaceOffset => Some(("Offset", "mm")),
        ToolSetupKind::SurfaceBoundaryFill | ToolSetupKind::SurfaceTrim => {
            Some(("Tolerance", "mm"))
        }
        ToolSetupKind::MeshMove => Some(("Delta X", "mm")),
        ToolSetupKind::MeshScale => Some(("Scale", "")),
        ToolSetupKind::MeshPlaneCut => Some(("Plane Offset", "mm")),
        ToolSetupKind::MeshSmooth => Some(("Iterations", "")),
        ToolSetupKind::MeshDecimate => Some(("Keep Ratio", "")),
        ToolSetupKind::AssemblyMate => {
            match ts
                .mode
                .trim()
                .to_ascii_lowercase()
                .replace([' ', '_'], "")
                .as_str()
            {
                "distance" => Some(("Distance", "mm")),
                "angle" => Some(("Angle", "deg")),
                "gear" => Some(("Ratio", "")),
                "rackandpinion" => Some(("Pitch Radius", "mm")),
                "slot" => Some(("Slot Length", "mm")),
                "cam" => Some(("Cam Radius", "mm")),
                "screw" => Some(("Pitch", "mm")),
                "width" => Some(("Width Span", "mm")),
                _ => None,
            }
        }
        ToolSetupKind::SheetEdgeFlange | ToolSetupKind::SheetHem => Some(("Length", "mm")),
        ToolSetupKind::SheetJog => Some(("Step Offset", "mm")),
        ToolSetupKind::SheetContourFlange => Some(("Extrude Width", "mm")),
        _ => None,
    };
    let secondary_spec: Option<(&str, &str)> = match ts.kind {
        ToolSetupKind::LinearPattern => Some(("Spacing", "mm")),
        ToolSetupKind::CircularPattern => {
            if ts.equal_spacing {
                Some(("Total Angle", "deg"))
            } else {
                Some(("Step Angle", "deg"))
            }
        }
        ToolSetupKind::Hole => Some(("Depth", "mm")),
        ToolSetupKind::AddBox | ToolSetupKind::SheetBaseFlange => Some(("Depth", "mm")),
        ToolSetupKind::MeshMove => Some(("Delta Y", "mm")),
        ToolSetupKind::SheetEdgeFlange => Some(("Angle", "deg")),
        ToolSetupKind::SheetHem => Some(("Bend Radius", "mm")),
        ToolSetupKind::SheetJog => Some(("Flat Run", "mm")),
        ToolSetupKind::SheetContourFlange => Some(("Thickness", "mm")),
        _ => None,
    };
    let tertiary_spec: Option<(&str, &str)> = match ts.kind {
        ToolSetupKind::AddBox => Some(("Height", "mm")),
        ToolSetupKind::SheetBaseFlange => Some(("Thickness", "mm")),
        ToolSetupKind::MeshMove => Some(("Delta Z", "mm")),
        ToolSetupKind::SheetEdgeFlange
        | ToolSetupKind::SheetJog
        | ToolSetupKind::SheetContourFlange => Some(("Bend Radius", "mm")),
        ToolSetupKind::SheetHem if ts.sheet_hem_kind.eq_ignore_ascii_case("Teardrop") => {
            Some(("Gap", "mm"))
        }
        _ => None,
    };
    let axis_options: &[&str] = match ts.kind {
        ToolSetupKind::LinearPattern
        | ToolSetupKind::CircularPattern
        | ToolSetupKind::MeshPlaneCut => &["X", "Y", "Z"],
        ToolSetupKind::Mirror => &["YZ", "XZ", "XY"],
        _ => &[],
    };
    let mode_options: &[&str] = match ts.kind {
        ToolSetupKind::Boolean => &["Union", "Cut", "Intersect"],
        ToolSetupKind::SurfaceExtend => &["u_min", "u_max", "v_min", "v_max"],
        ToolSetupKind::SheetEdgeFlange | ToolSetupKind::SheetHem | ToolSetupKind::SheetJog => {
            &["right", "left", "front", "back"]
        }
        ToolSetupKind::SketchConstraint => &[
            "Horizontal",
            "Vertical",
            "Coincident",
            "Tangent",
            "Parallel",
            "Perpendicular",
            "Equal",
            "Concentric",
            "Fixed",
        ],
        _ => &[],
    };
    let current_axis = ts.axis.clone();
    let current_mode = ts.mode.clone();
    let is_part_tool = matches!(
        ts.kind,
        ToolSetupKind::LinearPattern
            | ToolSetupKind::CircularPattern
            | ToolSetupKind::Mirror
            | ToolSetupKind::Hole
            | ToolSetupKind::SurfaceThicken
            | ToolSetupKind::SurfaceOffset
    );
    let ts_surface_edge_entries: Vec<(String, String)> = ts
        .surface_edges
        .iter()
        .map(|(_, a, lbl)| (a.clone(), lbl.clone()))
        .collect();
    let ts_tool_edge_chip = ts
        .tool_edge
        .as_ref()
        .map(|(_, _, lbl, _)| lbl.clone())
        .unwrap_or_default();
    let ts_tool_edge2_chip = ts
        .tool_edge2
        .as_ref()
        .map(|(_, _, lbl)| lbl.clone())
        .unwrap_or_default();
    let ts_face2_chip = if ts.face2_anchor.is_some() {
        if ts.face2_label.is_empty() {
            "Picked Tool Face".to_string()
        } else {
            ts.face2_label.clone()
        }
    } else if let Some(b2) = ts.tool_body2_id {
        format!("Body #{b2}")
    } else {
        String::new()
    };
    let ts_body_chip = ts
        .source_body_id
        .map_or_else(String::new, |id| format!("Body #{id}"));
    let ts_axis_chip = ts
        .axis_ref
        .as_ref()
        .map(|(_, _, l)| l.clone())
        .unwrap_or_default();
    let ts_axis2_chip = ts
        .axis2_ref
        .as_ref()
        .map(|(_, _, l)| l.clone())
        .unwrap_or_default();
    let ts_plane_chip = ts
        .plane_ref
        .as_ref()
        .map(|(_, _, l)| l.clone())
        .unwrap_or_default();
    let ts_face_chip = if ts.face_anchor.is_some() {
        if ts.face_label.is_empty() {
            "Picked Face".to_string()
        } else {
            ts.face_label.clone()
        }
    } else {
        String::new()
    };

    rsx! {
        div { class: "inspector-card",
            div {
                class: "inspector-target-summary",
                "{ts.target_summary}"
            }
            if primary_spec.is_none()
                && axis_options.is_empty()
                && mode_options.is_empty()
                && !is_part_tool
                && !matches!(
                    ts.kind,
                    ToolSetupKind::AssemblyInsert | ToolSetupKind::AssemblyMate
                )
            {
                div { class: "readout-row",
                    span { class: "readout-label", "Action" }
                    span { class: "readout-value", "{ts.kind.title()}" }
                }
            }
            if ts.kind == ToolSetupKind::AssemblyInsert {
                {
                    let insert_source_opts = vec![
                        plain_opt("ISO/ANSI Fastener"),
                        plain_opt("Part File"),
                    ];
                    let hardware_kind_opts = vec![
                        plain_opt("ISO 4762 SHCS"),
                        plain_opt("ASME B18.3 SHCS"),
                        plain_opt("ASME B18.2.1 Hex Bolt"),
                        plain_opt("ASME B18.2.2 Hex Nut"),
                        plain_opt("ASME B18.21.1 Washer"),
                        plain_opt("DIN 7991 Countersunk"),
                    ];
                    let is_asme = ts.assembly_insert_kind.starts_with("ASME");
                    let size_opts: Vec<SelectOption> = if is_asme {
                        ["#6-32", "#8-32", "#10-24", "1/4-20", "5/16-18", "3/8-16", "1/2-13"]
                            .into_iter()
                            .map(plain_opt)
                            .collect()
                    } else {
                        ["M3", "M4", "M5", "M6", "M8", "M10", "M12", "M16"]
                            .into_iter()
                            .map(plain_opt)
                            .collect()
                    };
                    let needs_length = !ts.assembly_insert_kind.contains("Nut")
                        && !ts.assembly_insert_kind.contains("Washer");
                    let len_unit = if is_asme { "in" } else { "mm" };
                    rsx! {
                        PopoverSelect {
                            id: "tool_setup.assembly_source".to_owned(),
                            label: "Source".to_owned(),
                            options: insert_source_opts,
                            selected: if ts.mode.is_empty() {
                                "ISO/ANSI Fastener".to_string()
                            } else {
                                ts.mode.clone()
                            },
                            compact: true,
                            preferred_width: Some(220.0),
                            on_select: move |next_mode: String| {
                                let mut app = state.write();
                                if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                    setup.mode = next_mode;
                                }
                            },
                        }
                        if ts.mode.eq_ignore_ascii_case("Part File") {
                            div { class: "field-row",
                                span { class: "field-label", "File" }
                                div { style: "display: flex; flex-direction: row; gap: 4px; flex: 1; min-width: 0;",
                                    input {
                                        id: "tool_setup.assembly_file_path",
                                        class: "field-input",
                                        r#type: "text",
                                        value: "{ts.assembly_file_path}",
                                        placeholder: "path/to/part.calibr or .step",
                                        onfocus: move |_| {
                                            state.write().text_input_focused = true;
                                        },
                                        onblur: move |_| {
                                            state.write().text_input_focused = false;
                                        },
                                        oninput: move |evt: FormEvent| {
                                            let mut app = state.write();
                                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                                setup.assembly_file_path = evt.value();
                                            }
                                        },
                                    }
                                    if has_native_file_dialog() {
                                        button {
                                            class: "secondary-btn",
                                            onclick: move |_| {
                                                if let Some(p) = crate::document::open_file_dialog(None) {
                                                    let mut app = state.write();
                                                    if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                                        setup.assembly_file_path = p.display().to_string();
                                                    }
                                                }
                                            },
                                            "Browse"
                                        }
                                    }
                                }
                            }
                        } else {
                            PopoverSelect {
                                id: "tool_setup.assembly_hw_kind".to_owned(),
                                label: "Catalog".to_owned(),
                                options: hardware_kind_opts,
                                selected: ts.assembly_insert_kind.clone(),
                                compact: true,
                                preferred_width: Some(220.0),
                                on_select: move |next_kind: String| {
                                    let mut app = state.write();
                                    if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                        let next_asme = next_kind.starts_with("ASME");
                                        let was_asme = setup.assembly_insert_kind.starts_with("ASME");
                                        setup.assembly_insert_kind = next_kind;
                                        if next_asme && !was_asme {
                                            setup.assembly_fastener_size = "1/4-20".to_string();
                                            setup.assembly_fastener_length = "0.75 in".to_string();
                                        } else if !next_asme && was_asme {
                                            setup.assembly_fastener_size = "M8".to_string();
                                            setup.assembly_fastener_length = "20 mm".to_string();
                                        }
                                    }
                                },
                            }
                            PopoverSelect {
                                id: "tool_setup.assembly_hw_size".to_owned(),
                                label: "Size".to_owned(),
                                options: size_opts,
                                selected: ts.assembly_fastener_size.clone(),
                                compact: true,
                                preferred_width: Some(220.0),
                                on_select: move |next_sz: String| {
                                    let mut app = state.write();
                                    if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                        setup.assembly_fastener_size = next_sz;
                                    }
                                },
                            }
                            if needs_length {
                                UnitExprInput {
                                    id: Some("tool_setup.assembly_hw_len".to_owned()),
                                    label: "Length".to_owned(),
                                    value: strip_matching_unit_suffix(&ts.assembly_fastener_length, len_unit),
                                    unit: len_unit.to_owned(),
                                    on_input: move |next_val: String| {
                                        let mut app = state.write();
                                        if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                            setup.assembly_fastener_length = next_val;
                                        }
                                    },
                                }
                            }
                            div { class: "readout-row",
                                span { class: "readout-label", "Fastener" }
                                span { class: "readout-value mono", "{ts.assembly_insert_kind} · {ts.assembly_fastener_size}" }
                            }
                        }
                    }
                }
            }
            if ts.kind == ToolSetupKind::AssemblyMate {
                {
                    let mate_opts: Vec<SelectOption> = [
                        "Coincident",
                        "Concentric",
                        "Parallel",
                        "Perpendicular",
                        "Distance",
                        "Angle",
                        "Revolute",
                        "Slider",
                        "Cylindrical",
                        "Ball",
                        "Gear",
                        "RackAndPinion",
                        "Slot",
                        "Cam",
                        "Screw",
                        "Width",
                        "Symmetric",
                    ]
                    .into_iter()
                    .map(plain_opt)
                    .collect();
                    let mate_a_chip = ts.mate_label_a.clone();
                    let mate_b_chip = ts.mate_label_b.clone();
                    let show_flip = matches!(
                        ts.mode.trim().to_ascii_lowercase().as_str(),
                        "coincident" | "concentric" | "distance"
                    );
                    rsx! {
                        PopoverSelect {
                            id: "tool_setup.mate_kind".to_owned(),
                            label: "Mate Type".to_owned(),
                            options: mate_opts,
                            selected: ts.mode.clone(),
                            compact: true,
                            searchable: true,
                            preferred_width: Some(220.0),
                            on_select: move |next_kind: String| {
                                let mut app = state.write();
                                if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                    if !setup.mode.eq_ignore_ascii_case(&next_kind) {
                                        match next_kind
                                            .trim()
                                            .to_ascii_lowercase()
                                            .replace([' ', '_'], "")
                                            .as_str()
                                        {
                                            "angle" => {
                                                setup.primary_value =
                                                    "45 deg".to_string();
                                            }
                                            "gear" => {
                                                setup.primary_value =
                                                    "2.0".to_string();
                                            }
                                            "distance" | "slot" | "cam"
                                            | "width" | "rackandpinion"
                                            | "screw" => {
                                                setup.primary_value =
                                                    "10 mm".to_string();
                                            }
                                            _ => {
                                                setup.primary_value =
                                                    "0 mm".to_string();
                                            }
                                        }
                                    }
                                    setup.mode = next_kind;
                                }
                            },
                        }
                        {render_single_part_collector(
                            state,
                            mounted_nodes,
                            "tool_setup.collector.mate_a",
                            "Entity A",
                            PartCollectorTarget::MateFrameA,
                            active_part_collector,
                            &mate_a_chip,
                            "Click face/edge on Part A...",
                            Callback::new(move |_| {
                                if let InspectorPanel::ToolSetup(ref mut setup) = state.write().inspector {
                                    setup.mate_body_a = None;
                                    setup.mate_anchor_a = None;
                                    setup.mate_label_a.clear();
                                    setup.mate_frame_a = None;
                                }
                            }),
                        )}
                        {render_single_part_collector(
                            state,
                            mounted_nodes,
                            "tool_setup.collector.mate_b",
                            "Entity B",
                            PartCollectorTarget::MateFrameB,
                            active_part_collector,
                            &mate_b_chip,
                            "Click face/edge on Part B...",
                            Callback::new(move |_| {
                                if let InspectorPanel::ToolSetup(ref mut setup) = state.write().inspector {
                                    setup.mate_body_b = None;
                                    setup.mate_anchor_b = None;
                                    setup.mate_label_b.clear();
                                    setup.mate_frame_b = None;
                                }
                            }),
                        )}
                        if show_flip {
                            div { class: "checkbox-group",
                                button {
                                    id: "tool_setup.mate_flipped",
                                    class: "checkbox-row",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                            setup.mate_flipped = !setup.mate_flipped;
                                        }
                                    },
                                    span {
                                        class: if ts.mate_flipped { "checkbox-box checked" } else { "checkbox-box" },
                                        if ts.mate_flipped { "✓" }
                                    }
                                    span { class: "checkbox-label", "Flip Alignment" }
                                }
                            }
                        }
                        div { class: "readout-row",
                            span { class: "readout-label", "DOF" }
                            span { class: "readout-value mono", "{ts.mate_dof_summary}" }
                        }
                        if !assembly_mates.is_empty() {
                            div { class: "readout-row",
                                span { class: "readout-label", "Active Mates" }
                                span { class: "readout-value mono", "{assembly_mates.len()}" }
                            }
                            for mate in assembly_mates.iter().take(6) {
                                {
                                    let mid = mate.id;
                                    let mname = mate.name.clone();
                                    rsx! {
                                        div {
                                            key: "active-mate-{mid:?}",
                                            class: "readout-row",
                                            span { class: "readout-label", "{mname}" }
                                            button {
                                                class: "icon-btn",
                                                title: "Delete Mate",
                                                onclick: move |_| {
                                                    let mut app = state.write();
                                                    let _ = app.assembly_remove_mate(MateId(mid.0));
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
            if is_part_tool && !scene_bodies.is_empty() {
                {render_single_part_collector(
                    state,
                    mounted_nodes,
                    "tool_setup.collector.body",
                    "Target Body",
                    PartCollectorTarget::TargetBody,
                    active_part_collector,
                    &ts_body_chip,
                    "Active Body (click to pick)...",
                    Callback::new(move |_| {
                        if let InspectorPanel::ToolSetup(ref mut setup) = state.write().inspector {
                            setup.source_body_id = None;
                        }
                    }),
                )}
            }
            if matches!(ts.kind, ToolSetupKind::LinearPattern | ToolSetupKind::CircularPattern) {
                {render_single_part_collector(
                    state,
                    mounted_nodes,
                    "tool_setup.collector.axis",
                    if ts.kind == ToolSetupKind::CircularPattern {
                        "Rotation Axis"
                    } else {
                        "Direction 1 Ref"
                    },
                    PartCollectorTarget::ToolAxis,
                    active_part_collector,
                    &ts_axis_chip,
                    "Click edge or cylinder axis...",
                    Callback::new(move |_| {
                        if let InspectorPanel::ToolSetup(ref mut setup) = state.write().inspector {
                            setup.axis_ref = None;
                        }
                    }),
                )}
            }
            if ts.kind == ToolSetupKind::Mirror {
                {render_single_part_collector(
                    state,
                    mounted_nodes,
                    "tool_setup.collector.plane",
                    "Mirror Plane",
                    PartCollectorTarget::ToolPlane,
                    active_part_collector,
                    &ts_plane_chip,
                    "Click planar face (or use YZ/XZ/XY)...",
                    Callback::new(move |_| {
                        if let InspectorPanel::ToolSetup(ref mut setup) = state.write().inspector {
                            setup.plane_ref = None;
                        }
                    }),
                )}
            }
            if matches!(
                ts.kind,
                ToolSetupKind::SurfaceLoft | ToolSetupKind::SurfaceBoundaryFill
            ) {
                {render_multi_part_collector(
                    state,
                    mounted_nodes,
                    "tool_setup.collector.surface_edges",
                    if ts.kind == ToolSetupKind::SurfaceLoft {
                        "Section Edges"
                    } else {
                        "Boundary Edges"
                    },
                    PartCollectorTarget::ToolEdges,
                    active_part_collector,
                    &ts_surface_edge_entries,
                    "Click B-Rep edges in viewport...",
                    Callback::new(move |idx: usize| {
                        if let InspectorPanel::ToolSetup(ref mut setup) =
                            state.write().inspector
                            && idx < setup.surface_edges.len()
                        {
                            setup.surface_edges.remove(idx);
                        }
                    }),
                )}
                {render_surface_sketch_selector(state, &sketch_names, &ts.surface_sketches)}
                if ts.kind == ToolSetupKind::SurfaceBoundaryFill {
                    {render_single_part_collector(
                        state,
                        mounted_nodes,
                        "tool_setup.collector.boundary_target",
                        "Attach Shell",
                        PartCollectorTarget::TargetBody,
                        active_part_collector,
                        &ts_body_chip,
                        "Optional existing open shell...",
                        Callback::new(move |_| {
                            if let InspectorPanel::ToolSetup(ref mut setup) =
                                state.write().inspector
                            {
                                setup.source_body_id = None;
                                setup.source_body_label.clear();
                            }
                        }),
                    )}
                }
                PopoverSelect {
                    id: "tool_setup.surface_continuity".to_owned(),
                    label: "Continuity".to_owned(),
                    options: vec![plain_opt("G2"), plain_opt("G1"), plain_opt("G0")],
                    selected: ts.surface_continuity.clone(),
                    compact: true,
                    preferred_width: Some(220.0),
                    on_select: move |next_c: String| {
                        let mut app = state.write();
                        if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                            setup.surface_continuity = next_c;
                        }
                    },
                }
            }
            if ts.kind == ToolSetupKind::SurfaceSweep {
                {render_single_part_collector(
                    state,
                    mounted_nodes,
                    "tool_setup.collector.sweep_profile",
                    "Profile Edge",
                    PartCollectorTarget::ToolEdge,
                    active_part_collector,
                    &ts_tool_edge_chip,
                    "Click profile edge in viewport...",
                    Callback::new(move |_| {
                        if let InspectorPanel::ToolSetup(ref mut setup) =
                            state.write().inspector
                        {
                            setup.tool_edge = None;
                        }
                    }),
                )}
                {render_single_part_collector(
                    state,
                    mounted_nodes,
                    "tool_setup.collector.sweep_rail",
                    "Guide Rail",
                    PartCollectorTarget::ToolEdge2,
                    active_part_collector,
                    &ts_tool_edge2_chip,
                    "Click rail edge in viewport...",
                    Callback::new(move |_| {
                        if let InspectorPanel::ToolSetup(ref mut setup) =
                            state.write().inspector
                        {
                            setup.tool_edge2 = None;
                        }
                    }),
                )}
                {render_surface_sketch_selector(state, &sketch_names, &ts.surface_sketches)}
                PopoverSelect {
                    id: "tool_setup.surface_continuity".to_owned(),
                    label: "Continuity".to_owned(),
                    options: vec![plain_opt("G2"), plain_opt("G1"), plain_opt("G0")],
                    selected: ts.surface_continuity.clone(),
                    compact: true,
                    preferred_width: Some(220.0),
                    on_select: move |next_c: String| {
                        let mut app = state.write();
                        if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                            setup.surface_continuity = next_c;
                        }
                    },
                }
            }
            if ts.kind == ToolSetupKind::SurfaceTrim {
                {render_single_part_collector(
                    state,
                    mounted_nodes,
                    "tool_setup.collector.trim_target",
                    "Target Surface",
                    PartCollectorTarget::ToolFace,
                    active_part_collector,
                    if ts_face_chip.is_empty() { &ts_body_chip } else { &ts_face_chip },
                    "Click target surface face...",
                    Callback::new(move |_| {
                        if let InspectorPanel::ToolSetup(ref mut setup) =
                            state.write().inspector
                        {
                            setup.face_anchor = None;
                            setup.face_label.clear();
                            setup.source_body_id = None;
                        }
                    }),
                )}
                {render_single_part_collector(
                    state,
                    mounted_nodes,
                    "tool_setup.collector.trim_tool",
                    "Tool Surface",
                    PartCollectorTarget::ToolFace2,
                    active_part_collector,
                    &ts_face2_chip,
                    "Click cutting tool face...",
                    Callback::new(move |_| {
                        if let InspectorPanel::ToolSetup(ref mut setup) =
                            state.write().inspector
                        {
                            setup.face2_anchor = None;
                            setup.face2_label.clear();
                            setup.tool_body2_id = None;
                        }
                    }),
                )}
                div { class: "checkbox-group",
                    button {
                        id: "tool_setup.trim_keep_target_positive",
                        class: "checkbox-row",
                        onclick: move |_| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                setup.trim_keep_target_positive = !setup.trim_keep_target_positive;
                            }
                        },
                        span {
                            class: if ts.trim_keep_target_positive { "checkbox-box checked" } else { "checkbox-box" },
                            if ts.trim_keep_target_positive { "✓" }
                        }
                        span { class: "checkbox-label", "Keep Target + Side" }
                    }
                    button {
                        id: "tool_setup.trim_keep_tool",
                        class: "checkbox-row",
                        onclick: move |_| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                setup.trim_keep_tool = !setup.trim_keep_tool;
                            }
                        },
                        span {
                            class: if ts.trim_keep_tool { "checkbox-box checked" } else { "checkbox-box" },
                            if ts.trim_keep_tool { "✓" }
                        }
                        span { class: "checkbox-label", "Keep Tool Faces" }
                    }
                }
            }
            if matches!(ts.kind, ToolSetupKind::SurfaceExtend | ToolSetupKind::SurfaceOffset) {
                {render_single_part_collector(
                    state,
                    mounted_nodes,
                    "tool_setup.collector.surface_face",
                    "Target Face",
                    PartCollectorTarget::ToolFace,
                    active_part_collector,
                    &ts_face_chip,
                    "Click face in viewport...",
                    Callback::new(move |_| {
                        if let InspectorPanel::ToolSetup(ref mut setup) =
                            state.write().inspector
                        {
                            setup.face_anchor = None;
                            setup.face_label.clear();
                        }
                    }),
                )}
            }
            if ts.kind == ToolSetupKind::SurfaceThicken {
                div { class: "checkbox-group",
                    button {
                        id: "tool_setup.surface_symmetric",
                        class: "checkbox-row",
                        onclick: move |_| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                setup.symmetric = !setup.symmetric;
                            }
                        },
                        span {
                            class: if ts.symmetric { "checkbox-box checked" } else { "checkbox-box" },
                            if ts.symmetric { "✓" }
                        }
                        span { class: "checkbox-label", "Symmetric Both Sides" }
                    }
                }
            }
            if matches!(
                ts.kind,
                ToolSetupKind::SheetBaseFlange | ToolSetupKind::SheetContourFlange
            ) {
                if ts.kind == ToolSetupKind::SheetContourFlange {
                    {
                        let sk_opts: Vec<SelectOption> =
                            sketch_names.iter().map(|s| plain_opt(s)).collect();
                        rsx! {
                            PopoverSelect {
                                id: "tool_setup.sheet_sketch".to_owned(),
                                label: "Profile Sketch".to_owned(),
                                options: sk_opts,
                                selected: ts.sheet_sketch.clone(),
                                compact: true,
                                preferred_width: Some(220.0),
                                on_select: move |sk_name: String| {
                                    let mut app = state.write();
                                    if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                        setup.sheet_sketch = sk_name;
                                    }
                                },
                            }
                        }
                    }
                }
                PopoverSelect {
                    id: "tool_setup.sheet_allowance".to_owned(),
                    label: "Bend Model".to_owned(),
                    options: vec![
                        plain_opt("K-Factor"),
                        plain_opt("DIN 6935"),
                        plain_opt("Bend Table (V-Die)"),
                    ],
                    selected: ts.sheet_allowance_model.clone(),
                    compact: true,
                    preferred_width: Some(220.0),
                    on_select: move |next_model: String| {
                        let mut app = state.write();
                        if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                            setup.sheet_allowance_model = next_model;
                        }
                    },
                }
                if ts.sheet_allowance_model == "K-Factor" {
                    UnitExprInput {
                        id: Some("tool_setup.sheet_k_factor".to_owned()),
                        label: "K-Factor".to_owned(),
                        value: ts.sheet_k_factor.clone(),
                        unit: String::new(),
                        on_input: move |next_val: String| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                setup.sheet_k_factor = next_val;
                            }
                        },
                    }
                }
            }
            if matches!(
                ts.kind,
                ToolSetupKind::SheetEdgeFlange
                    | ToolSetupKind::SheetHem
                    | ToolSetupKind::SheetJog
            ) {
                {render_single_part_collector(
                    state,
                    mounted_nodes,
                    "tool_setup.collector.sheet_edge",
                    "Bend Edge",
                    PartCollectorTarget::ToolEdge,
                    active_part_collector,
                    &ts_tool_edge_chip,
                    "Click sheet-metal edge...",
                    Callback::new(move |_| {
                        if let InspectorPanel::ToolSetup(ref mut setup) =
                            state.write().inspector
                        {
                            setup.tool_edge = None;
                        }
                    }),
                )}
                PopoverSelect {
                    id: "tool_setup.sheet_direction".to_owned(),
                    label: "Direction".to_owned(),
                    options: vec![plain_opt("Up"), plain_opt("Down")],
                    selected: ts.sheet_direction.clone(),
                    compact: true,
                    preferred_width: Some(220.0),
                    on_select: move |next_dir: String| {
                        let mut app = state.write();
                        if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                            setup.sheet_direction = next_dir;
                        }
                    },
                }
            }
            if ts.kind == ToolSetupKind::SheetEdgeFlange {
                PopoverSelect {
                    id: "tool_setup.sheet_relief".to_owned(),
                    label: "Corner Relief".to_owned(),
                    options: vec![
                        plain_opt("Tear"),
                        plain_opt("Mitered"),
                        plain_opt("RoundCorner"),
                        plain_opt("Obround"),
                        plain_opt("Rectangular"),
                    ],
                    selected: ts.sheet_relief.clone(),
                    compact: true,
                    preferred_width: Some(220.0),
                    on_select: move |next_rel: String| {
                        let mut app = state.write();
                        if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                            setup.sheet_relief = next_rel;
                        }
                    },
                }
            }
            if ts.kind == ToolSetupKind::SheetHem {
                PopoverSelect {
                    id: "tool_setup.sheet_hem_kind".to_owned(),
                    label: "Hem Type".to_owned(),
                    options: vec![plain_opt("Closed"), plain_opt("Teardrop")],
                    selected: ts.sheet_hem_kind.clone(),
                    compact: true,
                    preferred_width: Some(220.0),
                    on_select: move |next_hk: String| {
                        let mut app = state.write();
                        if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                            setup.sheet_hem_kind = next_hk;
                        }
                    },
                }
            }
            if ts.kind == ToolSetupKind::SheetJog {
                UnitExprInput {
                    id: Some("tool_setup.sheet_jog_angle".to_owned()),
                    label: "Jog Angle".to_owned(),
                    value: strip_matching_unit_suffix(&ts.sheet_jog_angle, "deg"),
                    unit: "deg".to_owned(),
                    on_input: move |next_val: String| {
                        let mut app = state.write();
                        if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                            setup.sheet_jog_angle = next_val;
                        }
                    },
                }
            }
            if ts.kind == ToolSetupKind::SheetUnfold {
                if let Some((fw, fh, n_bends, cut_len)) = active_flat_summary {
                    div { class: "readout-row",
                        span { class: "field-label", "Blank Size" }
                        span { class: "field-value mono", "{fw:.2} × {fh:.2} mm" }
                    }
                    div { class: "readout-row",
                        span { class: "field-label", "Bend Lines" }
                        span { class: "field-value mono", "{n_bends}" }
                    }
                    div { class: "readout-row",
                        span { class: "field-label", "Cut Length" }
                        span { class: "field-value mono", "{cut_len:.2} mm" }
                    }
                }
                div { class: "checkbox-group",
                    button {
                        id: "tool_setup.show_bend_lines",
                        class: "checkbox-row",
                        onclick: move |_| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                setup.show_bend_lines = !setup.show_bend_lines;
                            }
                        },
                        span {
                            class: if ts.show_bend_lines { "checkbox-box checked" } else { "checkbox-box" },
                            if ts.show_bend_lines { "✓" }
                        }
                        span { class: "checkbox-label", "Show 3D Bend Lines" }
                    }
                }
                div { style: "display: flex; flex-direction: row; justify-content: flex-end; gap: 6px;",
                    button {
                        id: "tool_setup.export_flat_dxf",
                        class: "secondary-btn",
                        onclick: move |_| {
                            let mut app = state.write();
                            app.open_export_modal();
                            if let InspectorPanel::ExportModal {
                                ref mut active_format,
                                ..
                            } = app.inspector
                            {
                                *active_format = "DXF".to_string();
                            }
                            app.export_path = "flat_pattern.dxf".to_string();
                            sync_bridge(&bridge.read(), &app);
                        },
                        "Export Flat DXF"
                    }
                }
            }
            if ts.kind == ToolSetupKind::Hole {
                {render_single_part_collector(
                    state,
                    mounted_nodes,
                    "tool_setup.collector.face",
                    "Entry Face",
                    PartCollectorTarget::ToolFace,
                    active_part_collector,
                    &ts_face_chip,
                    "Click face in viewport...",
                    Callback::new(move |_| {
                        if let InspectorPanel::ToolSetup(ref mut setup) = state.write().inspector {
                            setup.face_anchor = None;
                            setup.face_label.clear();
                            setup.point_mm = None;
                        }
                    }),
                )}
                PopoverSelect {
                    id: "tool_setup.hole_standard".to_owned(),
                    label: "Hole Standard".to_owned(),
                    options: hole_standard_select_options(),
                    selected: ts.hole_standard.clone(),
                    compact: true,
                    preferred_width: Some(220.0),
                    on_select: move |next_std: String| {
                        let mut app = state.write();
                        if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                            setup.hole_standard = next_std.clone();
                            if next_std.eq_ignore_ascii_case("ISO Metric") {
                                setup.hole_size = "M6".to_string();
                            } else if next_std.eq_ignore_ascii_case("ANSI Unified") {
                                setup.hole_size = "1/4-20".to_string();
                            }
                        }
                    },
                }
                if !is_tool_hole_custom {
                    PopoverSelect {
                        id: "tool_setup.hole_kind".to_owned(),
                        label: "Hole Type".to_owned(),
                        options: vec![
                            plain_opt("Clearance"),
                            plain_opt("Tapped"),
                            plain_opt("Counterbore"),
                            plain_opt("Countersink"),
                        ],
                        selected: ts.hole_kind.clone(),
                        compact: true,
                        preferred_width: Some(220.0),
                        on_select: move |next_kind: String| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                setup.hole_kind = next_kind;
                            }
                        },
                    }
                    PopoverSelect {
                        id: "tool_setup.hole_size".to_owned(),
                        label: "Fastener Size".to_owned(),
                        options: hole_size_select_options(&ts.hole_standard),
                        selected: ts.hole_size.clone(),
                        compact: true,
                        preferred_width: Some(220.0),
                        on_select: move |next_sz: String| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                setup.hole_size = next_sz;
                            }
                        },
                    }
                    if ts.hole_kind.eq_ignore_ascii_case("Clearance") {
                        PopoverSelect {
                            id: "tool_setup.hole_fit".to_owned(),
                            label: "Clearance Fit".to_owned(),
                            options: vec![
                                plain_opt("Close"),
                                plain_opt("Normal"),
                                plain_opt("Loose"),
                            ],
                            selected: ts.hole_fit.clone(),
                            compact: true,
                            preferred_width: Some(220.0),
                            on_select: move |next_fit: String| {
                                let mut app = state.write();
                                if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                    setup.hole_fit = next_fit;
                                }
                            },
                        }
                    }
                }
            }
            if let Some((lbl, unit)) = primary_spec {
                UnitExprInput {
                    id: Some("tool_setup.primary".to_owned()),
                    label: lbl.to_owned(),
                    value: strip_matching_unit_suffix(&ts.primary_value, unit),
                    unit: unit.to_owned(),
                    on_input: move |next_val: String| {
                        let mut app = state.write();
                        if let InspectorPanel::ToolSetup(ref mut setup) =
                            app.inspector
                        {
                            setup.primary_value = next_val;
                        }
                    },
                }
            }
            if let Some((lbl, unit)) = secondary_spec {
                UnitExprInput {
                    id: Some("tool_setup.secondary".to_owned()),
                    label: lbl.to_owned(),
                    value: strip_matching_unit_suffix(&ts.secondary_value, unit),
                    unit: unit.to_owned(),
                    on_input: move |next_val: String| {
                        let mut app = state.write();
                        if let InspectorPanel::ToolSetup(ref mut setup) =
                            app.inspector
                        {
                            setup.secondary_value = next_val;
                        }
                    },
                }
            }
            if let Some((lbl, unit)) = tertiary_spec {
                UnitExprInput {
                    id: Some("tool_setup.tertiary".to_owned()),
                    label: lbl.to_owned(),
                    value: strip_matching_unit_suffix(&ts.tertiary_value, unit),
                    unit: unit.to_owned(),
                    on_input: move |next_val: String| {
                        let mut app = state.write();
                        if let InspectorPanel::ToolSetup(ref mut setup) =
                            app.inspector
                        {
                            setup.tertiary_value = next_val;
                        }
                    },
                }
            }
            if !axis_options.is_empty() {
                div { class: "segmented-control",
                    for opt in axis_options {
                        {
                            let axis_id = format!(
                                "tool_setup.axis.{}",
                                opt.trim().to_ascii_lowercase().replace(' ', "_")
                            );
                            let axis_id_mount = axis_id.clone();
                            rsx! {
                                button {
                                    key: "tool-axis-{opt}",
                                    id: "{axis_id}",
                                    class: if current_axis.eq_ignore_ascii_case(opt) {
                                        "seg-btn active"
                                    } else {
                                        "seg-btn"
                                    },
                                    onmounted: move |evt| {
                                        register_mounted_node(
                                            mounted_nodes,
                                            state,
                                            axis_id_mount.clone(),
                                            evt.data(),
                                        );
                                    },
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        if let InspectorPanel::ToolSetup(ref mut setup) =
                                            app.inspector
                                        {
                                            setup.axis = (*opt).to_owned();
                                        }
                                    },
                                    "{opt}"
                                }
                            }
                        }
                    }
                }
            }
            if ts.kind == ToolSetupKind::LinearPattern {
                div { class: "checkbox-group",
                    button {
                        id: "tool_setup.dir2_enabled",
                        class: "checkbox-row",
                        onclick: move |_| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                setup.dir2_enabled = !setup.dir2_enabled;
                            }
                        },
                        span {
                            class: if ts.dir2_enabled { "checkbox-box checked" } else { "checkbox-box" },
                            if ts.dir2_enabled { "✓" }
                        }
                        span { class: "checkbox-label", "Direction 2" }
                    }
                }
                if ts.dir2_enabled {
                    {render_single_part_collector(
                        state,
                        mounted_nodes,
                        "tool_setup.collector.axis2",
                        "Direction 2 Ref",
                        PartCollectorTarget::ToolAxis2,
                        active_part_collector,
                        &ts_axis2_chip,
                        "Click edge for Dir 2...",
                        Callback::new(move |_| {
                            if let InspectorPanel::ToolSetup(ref mut setup) = state.write().inspector {
                                setup.axis2_ref = None;
                            }
                        }),
                    )}
                    UnitExprInput {
                        id: Some("tool_setup.dir2_count".to_owned()),
                        label: "Dir 2 Count".to_owned(),
                        value: ts.dir2_count.clone(),
                        unit: String::new(),
                        on_input: move |next_val: String| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                setup.dir2_count = next_val;
                            }
                        },
                    }
                    UnitExprInput {
                        id: Some("tool_setup.dir2_spacing".to_owned()),
                        label: "Dir 2 Spacing".to_owned(),
                        value: strip_matching_unit_suffix(&ts.dir2_spacing, "mm"),
                        unit: "mm".to_owned(),
                        on_input: move |next_val: String| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                setup.dir2_spacing = next_val;
                            }
                        },
                    }
                }
            }
            if ts.kind == ToolSetupKind::CircularPattern {
                div { class: "checkbox-group",
                    button {
                        id: "tool_setup.equal_spacing",
                        class: "checkbox-row",
                        onclick: move |_| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) =
                                app.inspector
                            {
                                setup.equal_spacing = !setup.equal_spacing;
                            }
                        },
                        span {
                            class: if ts.equal_spacing { "checkbox-box checked" } else { "checkbox-box" },
                            if ts.equal_spacing { "✓" }
                        }
                        span { class: "checkbox-label", "Equal Spacing" }
                    }
                }
            }
            if matches!(ts.kind, ToolSetupKind::LinearPattern | ToolSetupKind::CircularPattern) {
                div { class: "field-row",
                    span { class: "field-label", "Skip" }
                    input {
                        id: "tool_setup.skip_instances",
                        class: "expr-input",
                        value: "{ts.skip_instances}",
                        placeholder: "e.g. 1:1 or 2",
                        oninput: move |evt| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                setup.skip_instances = evt.value();
                            }
                        },
                    }
                }
            }
            if ts.kind == ToolSetupKind::Mirror {
                div { class: "checkbox-group",
                    button {
                        id: "tool_setup.keep_original",
                        class: "checkbox-row",
                        onclick: move |_| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                setup.keep_original = !setup.keep_original;
                            }
                        },
                        span {
                            class: if ts.keep_original { "checkbox-box checked" } else { "checkbox-box" },
                            if ts.keep_original { "✓" }
                        }
                        span { class: "checkbox-label", "Keep Original" }
                    }
                    button {
                        id: "tool_setup.merge",
                        class: "checkbox-row",
                        onclick: move |_| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                setup.merge = !setup.merge;
                            }
                        },
                        span {
                            class: if ts.merge { "checkbox-box checked" } else { "checkbox-box" },
                            if ts.merge { "✓" }
                        }
                        span { class: "checkbox-label", "Merge Result" }
                    }
                }
            }
            if !mode_options.is_empty() {
                div { class: "segmented-control",
                    for opt in mode_options {
                        {
                            let mode_id = format!(
                                "tool_setup.mode.{}",
                                opt.trim().to_ascii_lowercase().replace(' ', "_")
                            );
                            let mode_id_mount = mode_id.clone();
                            rsx! {
                                button {
                                    key: "tool-mode-{opt}",
                                    id: "{mode_id}",
                                    class: if current_mode.eq_ignore_ascii_case(opt) {
                                        "seg-btn active"
                                    } else {
                                        "seg-btn"
                                    },
                                    onmounted: move |evt| {
                                        register_mounted_node(
                                            mounted_nodes,
                                            state,
                                            mode_id_mount.clone(),
                                            evt.data(),
                                        );
                                    },
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        if let InspectorPanel::ToolSetup(ref mut setup) =
                                            app.inspector
                                        {
                                            setup.mode = (*opt).to_owned();
                                        }
                                    },
                                    "{opt}"
                                }
                            }
                        }
                    }
                }
            }
            if let Some(ref err_msg) = ts.error {
                div { class: "inline-error-msg", "{err_msg}" }
            }
            div {
                style: "display: flex; flex-direction: row; justify-content: flex-end; gap: 6px; margin-top: 8px;",
                button {
                    id: "tool_setup.cancel",
                    class: "secondary-btn",
                    onmounted: move |evt| {
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "tool_setup.cancel",
                            evt.data(),
                        );
                    },
                    onclick: move |_| {
                        let mut app = state.write();
                        app.cancel_tool_setup();
                        sync_bridge(&bridge.read(), &app);
                    },
                    "Cancel"
                }
                button {
                    id: "tool_setup.apply",
                    class: "primary-btn",
                    onmounted: move |evt| {
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "tool_setup.apply",
                            evt.data(),
                        );
                    },
                    onclick: move |_| {
                        let mut app = state.write();
                        let _ = app.apply_tool_setup();
                        sync_bridge(&bridge.read(), &app);
                    },
                    "Apply"
                }
            }
        }
    }
}
