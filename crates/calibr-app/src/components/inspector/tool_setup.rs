use calibr::assembly::{MateId, MateSpec};
use dioxus_native::prelude::*;

use super::collectors::{
    hole_size_select_options, hole_standard_select_options, opt_with_id_slug, plain_opt,
    render_multi_part_collector, render_single_part_collector, render_surface_sketch_selector,
    strip_matching_unit_suffix,
};
use super::hardware_preview::render_hardware_preview;
use super::part::{
    flat_checkbox_button, flat_readout_row, flat_row_class, flat_section_head, flat_select_row,
};
use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::components::widgets::{SelectOption, UnitExprInput};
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

    let has_definition = primary_spec.is_some()
        || secondary_spec.is_some()
        || tertiary_spec.is_some()
        || !axis_options.is_empty()
        || !mode_options.is_empty()
        || (ts.kind == ToolSetupKind::AssemblyInsert && !ts.mode.eq_ignore_ascii_case("Part File"))
        || matches!(
            ts.kind,
            ToolSetupKind::AssemblyMate
                | ToolSetupKind::Hole
                | ToolSetupKind::SurfaceLoft
                | ToolSetupKind::SurfaceBoundaryFill
                | ToolSetupKind::SurfaceSweep
                | ToolSetupKind::SurfaceTrim
                | ToolSetupKind::SurfaceThicken
                | ToolSetupKind::SheetBaseFlange
                | ToolSetupKind::SheetContourFlange
                | ToolSetupKind::SheetEdgeFlange
                | ToolSetupKind::SheetHem
                | ToolSetupKind::SheetJog
                | ToolSetupKind::SheetUnfold
                | ToolSetupKind::LinearPattern
                | ToolSetupKind::CircularPattern
                | ToolSetupKind::Mirror
        );
    let row_cls = flat_row_class();

    rsx! {
        div { class: "inspector-flat-section", style: "border-top: none;",
            {flat_section_head("Scope")}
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
                {flat_readout_row("Action", ts.kind.title().to_owned(), false)}
            }
            if ts.kind == ToolSetupKind::AssemblyInsert {
                {
                    let insert_source_opts = vec![
                        SelectOption::new("ISO/ANSI Fastener", "ISO/ANSI Fastener")
                            .with_semantic_id("tool_setup.assembly_source.fastener"),
                        SelectOption::new("Part File", "Part File")
                            .with_semantic_id("tool_setup.assembly_source.part_file"),
                    ];
                    let selected_source = if ts.mode.is_empty() {
                        "ISO/ANSI Fastener".to_string()
                    } else {
                        ts.mode.clone()
                    };
                    rsx! {
                        {flat_select_row(
                            "Source",
                            "tool_setup.assembly_source",
                            insert_source_opts,
                            selected_source,
                            false,
                            Callback::new(move |next_mode: String| {
                                let mut app = state.write();
                                if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                    setup.mode = next_mode;
                                }
                            }),
                        )}
                        if ts.mode.eq_ignore_ascii_case("Part File") {
                            div { class: "inspector-flat-row field-row",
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
                        }
                    }
                }
            }
            if ts.kind == ToolSetupKind::AssemblyMate {
                {
                    let mate_a_chip = ts.mate_label_a.clone();
                    let mate_b_chip = ts.mate_label_b.clone();
                    rsx! {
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
            }
            if ts.kind == ToolSetupKind::SheetContourFlange {
                {
                    let sk_opts: Vec<SelectOption> =
                        sketch_names.iter().map(|s| plain_opt(s)).collect();
                    flat_select_row(
                        "Profile Sketch",
                        "tool_setup.sheet_sketch",
                        sk_opts,
                        ts.sheet_sketch.clone(),
                        false,
                        Callback::new(move |sk_name: String| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                setup.sheet_sketch = sk_name;
                            }
                        }),
                    )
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
            }
        }

        if has_definition {
            div { class: "inspector-flat-section",
                {flat_section_head("Definition")}
                if ts.kind == ToolSetupKind::AssemblyInsert && !ts.mode.eq_ignore_ascii_case("Part File") {
                    {
                        let hardware_kind_opts = [
                            "ISO 4762 SHCS",
                            "ASME B18.3 SHCS",
                            "ASME B18.2.1 Hex Bolt",
                            "ASME B18.2.2 Hex Nut",
                            "ASME B18.21.1 Washer",
                            "DIN 7991 Countersunk",
                        ]
                        .into_iter()
                        .map(|lbl| opt_with_id_slug("tool_setup.assembly_hw_kind", lbl))
                        .collect();
                        let is_asme = ts.assembly_insert_kind.starts_with("ASME");
                        let size_opts: Vec<SelectOption> = if is_asme {
                            ["#6-32", "#8-32", "#10-24", "1/4-20", "5/16-18", "3/8-16", "1/2-13"]
                                .into_iter()
                                .map(|lbl| opt_with_id_slug("tool_setup.assembly_hw_size", lbl))
                                .collect()
                        } else {
                            ["M3", "M4", "M5", "M6", "M8", "M10", "M12", "M16"]
                                .into_iter()
                                .map(|lbl| opt_with_id_slug("tool_setup.assembly_hw_size", lbl))
                                .collect()
                        };
                        let needs_length = !ts.assembly_insert_kind.contains("Nut")
                            && !ts.assembly_insert_kind.contains("Washer");
                        let len_unit = if is_asme { "in" } else { "mm" };
                        rsx! {
                            {flat_select_row(
                                "Catalog",
                                "tool_setup.assembly_hw_kind",
                                hardware_kind_opts,
                                ts.assembly_insert_kind.clone(),
                                false,
                                Callback::new(move |next_kind: String| {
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
                                }),
                            )}
                            {flat_select_row(
                                "Size",
                                "tool_setup.assembly_hw_size",
                                size_opts,
                                ts.assembly_fastener_size.clone(),
                                false,
                                Callback::new(move |next_sz: String| {
                                    let mut app = state.write();
                                    if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                        setup.assembly_fastener_size = next_sz;
                                    }
                                }),
                            )}
                            if needs_length {
                                UnitExprInput {
                                    id: Some("tool_setup.assembly_hw_len".to_owned()),
                                    label: "Length".to_owned(),
                                    value: strip_matching_unit_suffix(&ts.assembly_fastener_length, len_unit),
                                    unit: len_unit.to_owned(),
                                    wrapper_class: row_cls.clone(),
                                    on_input: move |next_val: String| {
                                        let mut app = state.write();
                                        if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                            setup.assembly_fastener_length = next_val;
                                        }
                                    },
                                }
                            }
                            {flat_readout_row(
                                "Fastener",
                                format!("{} · {}", ts.assembly_insert_kind, ts.assembly_fastener_size),
                                true,
                            )}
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
                        .map(|lbl| opt_with_id_slug("tool_setup.mate_kind", lbl))
                        .collect();
                        let show_flip = matches!(
                            ts.mode.trim().to_ascii_lowercase().as_str(),
                            "coincident" | "concentric" | "distance"
                        );
                        rsx! {
                            {flat_select_row(
                                "Mate Type",
                                "tool_setup.mate_kind",
                                mate_opts,
                                ts.mode.clone(),
                                true,
                                Callback::new(move |next_kind: String| {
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
                                                    setup.primary_value = "45 deg".to_string();
                                                }
                                                "gear" => {
                                                    setup.primary_value = "2.0".to_string();
                                                }
                                                "distance" | "slot" | "cam"
                                                | "width" | "rackandpinion"
                                                | "screw" => {
                                                    setup.primary_value = "10 mm".to_string();
                                                }
                                                _ => {
                                                    setup.primary_value = "0 mm".to_string();
                                                }
                                            }
                                        }
                                        setup.mode = next_kind;
                                    }
                                }),
                            )}
                            if show_flip {
                                div { class: "checkbox-group",
                                    {flat_checkbox_button(
                                        "tool_setup.mate_flipped",
                                        "Flip Alignment",
                                        ts.mate_flipped,
                                        None,
                                        Callback::new(move |_| {
                                            let mut app = state.write();
                                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                                setup.mate_flipped = !setup.mate_flipped;
                                            }
                                        }),
                                    )}
                                }
                            }
                            {flat_readout_row("DOF", ts.mate_dof_summary.clone(), true)}
                        }
                    }
                }
                if matches!(
                    ts.kind,
                    ToolSetupKind::SurfaceLoft
                        | ToolSetupKind::SurfaceBoundaryFill
                        | ToolSetupKind::SurfaceSweep
                ) {
                    {flat_select_row(
                        "Continuity",
                        "tool_setup.surface_continuity",
                        vec![plain_opt("G2"), plain_opt("G1"), plain_opt("G0")],
                        ts.surface_continuity.clone(),
                        false,
                        Callback::new(move |next_c: String| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                setup.surface_continuity = next_c;
                            }
                        }),
                    )}
                }
                if ts.kind == ToolSetupKind::SurfaceTrim {
                    div { class: "checkbox-group",
                        {flat_checkbox_button(
                            "tool_setup.trim_keep_target_positive",
                            "Keep Target + Side",
                            ts.trim_keep_target_positive,
                            None,
                            Callback::new(move |_| {
                                let mut app = state.write();
                                if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                    setup.trim_keep_target_positive = !setup.trim_keep_target_positive;
                                }
                            }),
                        )}
                        {flat_checkbox_button(
                            "tool_setup.trim_keep_tool",
                            "Keep Tool Faces",
                            ts.trim_keep_tool,
                            None,
                            Callback::new(move |_| {
                                let mut app = state.write();
                                if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                    setup.trim_keep_tool = !setup.trim_keep_tool;
                                }
                            }),
                        )}
                    }
                }
                if ts.kind == ToolSetupKind::SurfaceThicken {
                    div { class: "checkbox-group",
                        {flat_checkbox_button(
                            "tool_setup.surface_symmetric",
                            "Symmetric Both Sides",
                            ts.symmetric,
                            None,
                            Callback::new(move |_| {
                                let mut app = state.write();
                                if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                    setup.symmetric = !setup.symmetric;
                                }
                            }),
                        )}
                    }
                }
                if matches!(
                    ts.kind,
                    ToolSetupKind::SheetBaseFlange | ToolSetupKind::SheetContourFlange
                ) {
                    {flat_select_row(
                        "Bend Model",
                        "tool_setup.sheet_allowance",
                        vec![
                            plain_opt("K-Factor"),
                            plain_opt("DIN 6935"),
                            plain_opt("Bend Table (V-Die)"),
                        ],
                        ts.sheet_allowance_model.clone(),
                        false,
                        Callback::new(move |next_model: String| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                setup.sheet_allowance_model = next_model;
                            }
                        }),
                    )}
                    if ts.sheet_allowance_model == "K-Factor" {
                        UnitExprInput {
                            id: Some("tool_setup.sheet_k_factor".to_owned()),
                            label: "K-Factor".to_owned(),
                            value: ts.sheet_k_factor.clone(),
                            unit: String::new(),
                            wrapper_class: row_cls.clone(),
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
                    {flat_select_row(
                        "Direction",
                        "tool_setup.sheet_direction",
                        vec![plain_opt("Up"), plain_opt("Down")],
                        ts.sheet_direction.clone(),
                        false,
                        Callback::new(move |next_dir: String| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                setup.sheet_direction = next_dir;
                            }
                        }),
                    )}
                }
                if ts.kind == ToolSetupKind::SheetEdgeFlange {
                    {flat_select_row(
                        "Corner Relief",
                        "tool_setup.sheet_relief",
                        vec![
                            plain_opt("Tear"),
                            plain_opt("Mitered"),
                            plain_opt("RoundCorner"),
                            plain_opt("Obround"),
                            plain_opt("Rectangular"),
                        ],
                        ts.sheet_relief.clone(),
                        false,
                        Callback::new(move |next_rel: String| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                setup.sheet_relief = next_rel;
                            }
                        }),
                    )}
                }
                if ts.kind == ToolSetupKind::SheetHem {
                    {flat_select_row(
                        "Hem Type",
                        "tool_setup.sheet_hem_kind",
                        vec![plain_opt("Closed"), plain_opt("Teardrop")],
                        ts.sheet_hem_kind.clone(),
                        false,
                        Callback::new(move |next_hk: String| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                setup.sheet_hem_kind = next_hk;
                            }
                        }),
                    )}
                }
                if ts.kind == ToolSetupKind::SheetJog {
                    UnitExprInput {
                        id: Some("tool_setup.sheet_jog_angle".to_owned()),
                        label: "Jog Angle".to_owned(),
                        value: strip_matching_unit_suffix(&ts.sheet_jog_angle, "deg"),
                        unit: "deg".to_owned(),
                        wrapper_class: row_cls.clone(),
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
                        {flat_readout_row("Blank Size", format!("{fw:.2} × {fh:.2} mm"), true)}
                        {flat_readout_row("Bend Lines", format!("{n_bends}"), true)}
                        {flat_readout_row("Cut Length", format!("{cut_len:.2} mm"), true)}
                    }
                    div { class: "checkbox-group",
                        {flat_checkbox_button(
                            "tool_setup.show_bend_lines",
                            "Show 3D Bend Lines",
                            ts.show_bend_lines,
                            None,
                            Callback::new(move |_| {
                                let mut app = state.write();
                                if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                    setup.show_bend_lines = !setup.show_bend_lines;
                                }
                            }),
                        )}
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
                    {flat_select_row(
                        "Hole Standard",
                        "tool_setup.hole_standard",
                        hole_standard_select_options(),
                        ts.hole_standard.clone(),
                        false,
                        Callback::new(move |next_std: String| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                setup.hole_standard = next_std.clone();
                                if next_std.eq_ignore_ascii_case("ISO Metric") {
                                    setup.hole_size = "M6".to_string();
                                } else if next_std.eq_ignore_ascii_case("ANSI Unified") {
                                    setup.hole_size = "1/4-20".to_string();
                                }
                            }
                        }),
                    )}
                    if !is_tool_hole_custom {
                        {flat_select_row(
                            "Hole Type",
                            "tool_setup.hole_kind",
                            vec![
                                plain_opt("Clearance"),
                                plain_opt("Tapped"),
                                plain_opt("Counterbore"),
                                plain_opt("Countersink"),
                            ],
                            ts.hole_kind.clone(),
                            false,
                            Callback::new(move |next_kind: String| {
                                let mut app = state.write();
                                if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                    setup.hole_kind = next_kind;
                                }
                            }),
                        )}
                        {flat_select_row(
                            "Fastener Size",
                            "tool_setup.hole_size",
                            hole_size_select_options(&ts.hole_standard),
                            ts.hole_size.clone(),
                            false,
                            Callback::new(move |next_sz: String| {
                                let mut app = state.write();
                                if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                    setup.hole_size = next_sz;
                                }
                            }),
                        )}
                        if ts.hole_kind.eq_ignore_ascii_case("Clearance") {
                            {flat_select_row(
                                "Clearance Fit",
                                "tool_setup.hole_fit",
                                vec![
                                    plain_opt("Close"),
                                    plain_opt("Normal"),
                                    plain_opt("Loose"),
                                ],
                                ts.hole_fit.clone(),
                                false,
                                Callback::new(move |next_fit: String| {
                                    let mut app = state.write();
                                    if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                        setup.hole_fit = next_fit;
                                    }
                                }),
                            )}
                        }
                    }
                }
                if let Some((lbl, unit)) = primary_spec {
                    UnitExprInput {
                        id: Some("tool_setup.primary".to_owned()),
                        label: lbl.to_owned(),
                        value: strip_matching_unit_suffix(&ts.primary_value, unit),
                        unit: unit.to_owned(),
                        wrapper_class: row_cls.clone(),
                        on_input: move |next_val: String| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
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
                        wrapper_class: row_cls.clone(),
                        on_input: move |next_val: String| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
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
                        wrapper_class: row_cls.clone(),
                        on_input: move |next_val: String| {
                            let mut app = state.write();
                            if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                setup.tertiary_value = next_val;
                            }
                        },
                    }
                }
                if !axis_options.is_empty() {
                    div { class: "inspector-flat-row field-row",
                        span {
                            class: "field-label",
                            if ts.kind == ToolSetupKind::Mirror { "Plane" } else { "Axis" }
                        }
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
                }
                if ts.kind == ToolSetupKind::LinearPattern {
                    div { class: "checkbox-group",
                        {flat_checkbox_button(
                            "tool_setup.dir2_enabled",
                            "Direction 2",
                            ts.dir2_enabled,
                            None,
                            Callback::new(move |_| {
                                let mut app = state.write();
                                if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                    setup.dir2_enabled = !setup.dir2_enabled;
                                }
                            }),
                        )}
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
                            wrapper_class: row_cls.clone(),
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
                            wrapper_class: row_cls.clone(),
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
                        {flat_checkbox_button(
                            "tool_setup.equal_spacing",
                            "Equal Spacing",
                            ts.equal_spacing,
                            None,
                            Callback::new(move |_| {
                                let mut app = state.write();
                                if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                    setup.equal_spacing = !setup.equal_spacing;
                                }
                            }),
                        )}
                    }
                }
                if matches!(ts.kind, ToolSetupKind::LinearPattern | ToolSetupKind::CircularPattern) {
                    div { class: "inspector-flat-row field-row",
                        span { class: "field-label", "Skip" }
                        div { class: "unit-expr-wrap",
                            input {
                                id: "tool_setup.skip_instances",
                                class: "field-input",
                                value: "{ts.skip_instances}",
                                placeholder: "e.g. 1:1 or 2",
                                onmounted: move |evt| {
                                    register_mounted_node(
                                        mounted_nodes,
                                        state,
                                        "tool_setup.skip_instances",
                                        evt.data(),
                                    );
                                },
                                onfocus: move |_| {
                                    state.write().text_input_focused = true;
                                },
                                onblur: move |_| {
                                    state.write().text_input_focused = false;
                                },
                                oninput: move |evt| {
                                    let mut app = state.write();
                                    if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                        setup.skip_instances = evt.value();
                                    }
                                },
                            }
                        }
                    }
                }
                if ts.kind == ToolSetupKind::Mirror {
                    div { class: "checkbox-group",
                        {flat_checkbox_button(
                            "tool_setup.keep_original",
                            "Keep Original",
                            ts.keep_original,
                            None,
                            Callback::new(move |_| {
                                let mut app = state.write();
                                if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                    setup.keep_original = !setup.keep_original;
                                }
                            }),
                        )}
                        {flat_checkbox_button(
                            "tool_setup.merge",
                            "Merge Result",
                            ts.merge,
                            None,
                            Callback::new(move |_| {
                                let mut app = state.write();
                                if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector {
                                    setup.merge = !setup.merge;
                                }
                            }),
                        )}
                    }
                }
                if !mode_options.is_empty() {
                    {
                        let wrap_modes = mode_options.len() > 4;
                        rsx! {
                            div {
                                class: "segmented-control",
                                style: if wrap_modes { "flex-wrap: wrap;" } else { "" },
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
                                                style: if wrap_modes { "flex: 1 1 30%;" } else { "" },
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
                    }
                }
            }
        }

        if ts.kind == ToolSetupKind::AssemblyInsert && !ts.mode.eq_ignore_ascii_case("Part File") {
            {render_hardware_preview(state, mounted_nodes, &ts)}
        }

        if ts.kind == ToolSetupKind::AssemblyMate && !assembly_mates.is_empty() {
            div { class: "inspector-flat-section",
                {flat_section_head("Active mates")}
                {flat_readout_row("Count", assembly_mates.len().to_string(), true)}
                for mate in assembly_mates.iter().take(6) {
                    {
                        let mid = mate.id;
                        let mname = mate.name.clone();
                        rsx! {
                            div {
                                key: "active-mate-{mid:?}",
                                class: "inspector-flat-row readout-row",
                                span { class: "field-label", "{mname}" }
                                button {
                                    class: "icon-btn",
                                    style: "justify-self: end;",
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

        if let Some(ref err_msg) = ts.error {
            div {
                class: "inline-error-msg",
                style: "margin: 0 16px 8px;",
                "{err_msg}"
            }
        }

        div {
            class: "inspector-footer sim-footer-bar",
            style: "margin-top: auto;",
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
