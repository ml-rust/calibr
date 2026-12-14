//! Context-sensitive Right Inspector (`264 px`, hidden when idle or `ExportModal`)
//! for Feature Edit, Direct Edit, STEP Healing, Measurement, CST Diff, Error Detail, and Model Store.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::AtomicBool;

use calibr::assembly::{BomKind, MateId};
use calibr::draw::{ProjectionStandard, SheetSize};
use calibr::features::{HoleStandardSystem, standard_sizes};
use calibr::model::{BodyId, Dimension, Unit};
use calibr::sim::{BearingProfile, ContactStatus, ElementOrder, TorqueCoupling};
use calibr::view::FeaPlotMode;
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::components::cam_panel::CamPanel;
use crate::components::design_study_panel::DesignStudyPanel;
use crate::components::ergo_panel::ErgoPanel;
use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::motion_panel::MotionPanel;
use crate::components::print_preflight_panel::PrintPreflightPanel;
use crate::components::render_studio_panel::RenderStudioPanel;
use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::components::widgets::{
    GridColumnSpec, GridRowData, NumericSlider, PopoverSelect, SelectOption, UnitExprInput,
    VirtualDataGrid,
};
use crate::document::has_native_file_dialog;
use crate::state::{
    DrawingSheetConfig, FeatureBuilderKind, InspectorPanel, PartCollectorTarget,
    SimBoltPreloadItem, SimCollectorTarget, SimContactItem, SimContactMode, SimLoadDirection,
    SimLoadItem, SimLoadKind, SimSetupState, SimSetupTab, SimStudyKind, SimSupportItem,
    SimSupportKind, SimTargetRegion, SimThermalBcItem, SimThermalBcKind, StudioState,
    ToolSetupKind, explode_axis_from_label, explode_axis_label,
};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

/// Right contextual inspector panel (`264 px`).
#[component]
pub fn Inspector() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mounted_nodes = use_context::<LiveMountedNodes>();
    let mut sim_mat_editing = use_signal(|| Option::<BodyId>::None);
    let (
        panel,
        sim_setup,
        active_sim_collector,
        active_part_collector,
        pull_direction,
        min_draft_deg,
        explode_steps,
        explode_factor,
        explode_selected_step,
        explode_draft_body_id,
        explode_draft_axis,
        explode_draft_distance_text,
        scene_bodies,
        sim_body_rows,
        assembly_bom_kind,
        assembly_last_bom,
        assembly_last_interference,
        assembly_mates,
        paper_sheets,
        active_sheet_index,
        drawing_setup_tab,
        measure_mass,
        sketch_names,
        active_flat_summary,
    ) = {
        let app = state.read();
        let body_list: Vec<(u64, String)> = app
            .scene
            .bodies
            .iter()
            .map(|(bid, b)| (bid.0, b.name.clone()))
            .collect();
        let mut sim_body_rows: Vec<(u64, String)> = app
            .bodies
            .iter()
            .filter(|b| !b.is_open_surface && !app.hole_bodies.contains(&b.id))
            .map(|b| (b.id, b.label.clone()))
            .collect();
        if sim_body_rows.is_empty() {
            sim_body_rows = body_list.clone();
        }
        if sim_body_rows.is_empty() {
            sim_body_rows.push((1, "Body 1".to_owned()));
        }
        let measure_mass = app.active_measure_mass_properties();
        let mut sketch_names: Vec<String> = app
            .active_sketches_map()
            .keys()
            .filter(|k| *k != "active_sketch")
            .cloned()
            .collect();
        if app.active_sketch.is_some() && !sketch_names.iter().any(|k| k == "active_sketch") {
            sketch_names.push("active_sketch".to_string());
        }
        let active_flat_summary = app
            .last_eval
            .as_ref()
            .and_then(|ev| {
                ev.flat_patterns
                    .get(&app.active_body_id())
                    .or_else(|| ev.flat_patterns.values().next())
            })
            .map(|fp| {
                (
                    fp.bounding_rect_mm[0],
                    fp.bounding_rect_mm[1],
                    fp.bend_lines.len(),
                    fp.total_cut_length_mm,
                )
            });
        (
            app.inspector.clone(),
            app.sim_setup.clone(),
            app.active_sim_collector,
            app.active_part_collector,
            app.scene.pull_direction,
            app.scene.min_draft_deg,
            app.explode_steps.clone(),
            app.explode_factor,
            app.explode_selected_step,
            app.explode_draft_body_id,
            app.explode_draft_axis.clone(),
            app.explode_draft_distance_text.clone(),
            body_list,
            sim_body_rows,
            app.assembly_bom_kind,
            app.assembly_last_bom.clone(),
            app.assembly_last_interference.clone(),
            app.assembly_mates.clone(),
            app.paper_sheets.clone(),
            app.active_sheet_index,
            app.drawing_setup_tab.clone(),
            measure_mass,
            sketch_names,
            active_flat_summary,
        )
    };

    if !panel.is_docked() {
        return rsx! {};
    }

    let header_title = match &panel {
        InspectorPanel::FeatureEdit { title, .. }
        | InspectorPanel::DirectEdit { title, .. }
        | InspectorPanel::ErrorDetail { title, .. } => title.clone(),
        InspectorPanel::FeatureBuilder(fb) => fb.kind.title().to_string(),
        InspectorPanel::HealReport(_) => "STEP Healing Report".to_string(),
        InspectorPanel::Measure(_) => "Measurement Probe".to_string(),
        InspectorPanel::CstDiff { .. } => "CST Revision Diff".to_string(),
        InspectorPanel::ModelStoreDrawer { .. } => "Topology & Store".to_string(),
        InspectorPanel::SimSetup => "FEA Simulation Setup".to_string(),
        InspectorPanel::DesignStudy => "Design Study & Optimization".to_string(),
        InspectorPanel::SurfaceKnit { .. } => "Surface Knit & Thicken".to_string(),
        InspectorPanel::MoldTooling(_) => "Mold Tooling & Draft".to_string(),
        InspectorPanel::ExplodedView => "Exploded View".to_string(),
        InspectorPanel::AssemblyBom => "Bill of Materials".to_string(),
        InspectorPanel::AssemblyInterference => "Interference & Clearance".to_string(),
        InspectorPanel::DrawingSetup => "Drawing Sheet Setup".to_string(),
        InspectorPanel::RenderStudio => "Render Studio".to_string(),
        InspectorPanel::Ergonomics => "Ergonomic Analysis".to_string(),
        InspectorPanel::PrintPreflight => "3D Print Pre-Flight".to_string(),
        InspectorPanel::CamSetup => "CAM Workbench".to_string(),
        InspectorPanel::MotionSetup => "Motion / MBD".to_string(),
        InspectorPanel::ToolSetup(ts) => ts.kind.title().to_string(),
        InspectorPanel::Hidden | InspectorPanel::ExportModal { .. } => String::new(),
    };

    let is_sim_setup = matches!(panel, InspectorPanel::SimSetup);
    let sim_is_solving = sim_setup.is_solving;
    let sim_active_tab = sim_setup.active_tab;
    let scroll_cls = if is_sim_setup {
        "inspector-scroll sim-inspector-scroll"
    } else {
        "inspector-scroll"
    };

    rsx! {
        aside { class: "right-inspector",
            div { class: "inspector-header",
                span { class: "inspector-title", "{header_title}" }
                button {
                    id: "inspector.close",
                    class: "icon-btn",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "inspector.close", evt.data());
                    },
                    title: "Close Inspector",
                    onclick: move |_| {
                        let mut app = state.write();
                        let _ = app.dispatch_human_action(&StudioAction::InspectorClose);
                        sync_bridge(&bridge.read(), &app);
                    },
                    "×"
                }
            }
            if is_sim_setup {
                div { class: "sim-tab-bar",
                    div { class: "segmented-control",
                        button {
                            id: "sim.tab.setup",
                            "data-semantic-id": "sim.tab.setup",
                            class: if sim_active_tab == SimSetupTab::Setup {
                                "seg-btn active"
                            } else {
                                "seg-btn"
                            },
                            onmounted: move |evt| {
                                register_mounted_node(
                                    mounted_nodes,
                                    state,
                                    "sim.tab.setup",
                                    evt.data(),
                                );
                            },
                            onclick: move |_| {
                                state.write().sim_setup.active_tab = SimSetupTab::Setup;
                            },
                            "Setup"
                        }
                        button {
                            id: "sim.tab.results",
                            "data-semantic-id": "sim.tab.results",
                            class: if sim_active_tab == SimSetupTab::Results {
                                "seg-btn active"
                            } else {
                                "seg-btn"
                            },
                            onmounted: move |evt| {
                                register_mounted_node(
                                    mounted_nodes,
                                    state,
                                    "sim.tab.results",
                                    evt.data(),
                                );
                            },
                            onclick: move |_| {
                                state.write().sim_setup.active_tab = SimSetupTab::Results;
                            },
                            "Results"
                        }
                    }
                }
            }

            div { class: "{scroll_cls}",
                match panel {
                    InspectorPanel::FeatureEdit { fields, mode_chips, .. } => rsx! {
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
                    },
                    InspectorPanel::FeatureBuilder(fb) => {
                        let primary_label = match fb.kind {
                            FeatureBuilderKind::Extrude | FeatureBuilderKind::Cut => "Depth",
                            FeatureBuilderKind::Revolve | FeatureBuilderKind::Draft => "Angle",
                            FeatureBuilderKind::Hole => "Diameter",
                            FeatureBuilderKind::Fillet => "Radius",
                            FeatureBuilderKind::Chamfer => "Distance",
                            FeatureBuilderKind::Shell => "Thickness",
                        };
                        let show_blank_dims = fb.kind == FeatureBuilderKind::Extrude
                            && fb.target_summary.starts_with("Blank document");
                        let show_revolve_dims = fb.kind == FeatureBuilderKind::Revolve
                            && !fb.target_summary.contains("Active sketch");
                        let show_hole_depth = fb.kind == FeatureBuilderKind::Hole && !fb.symmetric;
                        let is_extrude_cut = matches!(
                            fb.kind,
                            FeatureBuilderKind::Extrude | FeatureBuilderKind::Cut
                        );
                        let is_hole_custom = fb.kind == FeatureBuilderKind::Hole
                            && fb.hole_standard.eq_ignore_ascii_case("Custom");
                        let is_hole_standard =
                            fb.kind == FeatureBuilderKind::Hole && !is_hole_custom;
                        let show_primary = fb.kind != FeatureBuilderKind::Hole
                            || is_hole_custom;
                        let show_extrude_blind = !is_extrude_cut
                            || fb.end_condition.eq_ignore_ascii_case("Blind");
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
                            FeatureBuilderKind::Extrude
                                | FeatureBuilderKind::Cut
                                | FeatureBuilderKind::Revolve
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
                        let chamfer_mode_opts = vec![
                            plain_opt("Two Distances"),
                            plain_opt("Distance & Angle"),
                        ];
                        let hole_std_opts = hole_standard_select_options();
                        let hole_kind_opts = vec![
                            plain_opt("Clearance"),
                            plain_opt("Tapped"),
                            plain_opt("Counterbore"),
                            plain_opt("Countersink"),
                        ];
                        let hole_fit_opts = vec![
                            plain_opt("Close"),
                            plain_opt("Normal"),
                            plain_opt("Loose"),
                        ];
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
                    },
                    InspectorPanel::DirectEdit {
                        op_name,
                        delta_label,
                        ptn_status,
                        ..
                    } => rsx! {
                        div { class: "inspector-card",
                            div { class: "readout-row",
                                span { class: "field-label", "Operation" }
                                span { class: "field-value", "{op_name}" }
                            }
                            div { class: "readout-row",
                                span { class: "field-label", "Delta" }
                                span { class: "field-value", "{delta_label}" }
                            }
                            div { class: "readout-row",
                                span { class: "field-label", "PTN Health" }
                                span { class: "field-value", "{ptn_status}" }
                            }
                            div { style: "display: flex; flex-direction: row; justify-content: flex-end; gap: 6px; margin-top: 6px;",
                                button {
                                    class: "primary-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        if let Err(err) = app.dispatch_human_action(&StudioAction::DirectEditApply) {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "Apply"
                                }
                            }
                        }
                    },
                    InspectorPanel::HealReport(report) => rsx! {
                        div { class: "inspector-card",
                            div { class: "readout-row",
                                span { class: "field-label", "Entities" }
                                span { class: "field-value", "{report.entity_count}" }
                            }
                            div { class: "readout-row",
                                span { class: "field-label", "Closed Solids" }
                                span { class: "field-value", "{report.closed_solids}" }
                            }
                            div { class: "readout-row",
                                span { class: "field-label", "Open Surfaces" }
                                span { class: "field-value", "{report.open_surfaces}" }
                            }
                            div { class: "readout-row",
                                span { class: "field-label", "Merged Vertices" }
                                span { class: "field-value", "{report.merged_vertices}" }
                            }
                            div { class: "readout-row",
                                span { class: "field-label", "Merged Edges" }
                                span { class: "field-value", "{report.merged_edges}" }
                            }
                            div { class: "readout-row",
                                span { class: "field-label", "Flipped Faces" }
                                span { class: "field-value", "{report.flipped_faces}" }
                            }
                            div { class: "readout-row",
                                span { class: "field-label", "Repaired PCurves" }
                                span { class: "field-value", "{report.repaired_pcurves}" }
                            }
                        }
                        if !report.warnings.is_empty() {
                            div { class: "inspector-card",
                                for warn in report.warnings {
                                    div { class: "field-label", "{warn}" }
                                }
                            }
                        }
                    },
                    InspectorPanel::Measure(m) => rsx! {
                        div { class: "inspector-card",
                            div { class: "readout-row",
                                span { class: "field-label", "Min Distance" }
                                span { class: "field-value mono", "{m.min_distance_mm:.3} mm" }
                            }
                            if let Some(center) = m.center_distance_mm {
                                div { class: "readout-row",
                                    span { class: "field-label", "Center Dist" }
                                    span { class: "field-value mono", "{center:.3} mm" }
                                }
                            }
                            if let Some(max_d) = m.max_distance_mm {
                                div { class: "readout-row",
                                    span { class: "field-label", "Max Distance" }
                                    span { class: "field-value mono", "{max_d:.3} mm" }
                                }
                            }
                            div { class: "readout-row field-stacked",
                                span { class: "field-label", "dX / dY / dZ" }
                                span {
                                    class: "field-value mono",
                                    "{m.delta_xyz_mm[0]:.2}, {m.delta_xyz_mm[1]:.2}, {m.delta_xyz_mm[2]:.2}"
                                }
                            }
                            if let Some(ang) = m.angle_deg {
                                div { class: "readout-row",
                                    span { class: "field-label", "Angle" }
                                    span { class: "field-value mono", "{ang:.2}°" }
                                }
                            }
                            if let Some(ra) = m.radius_a_mm {
                                div { class: "readout-row",
                                    span { class: "field-label", "Radius A" }
                                    span { class: "field-value mono", "R {ra:.3} mm (Ø {ra * 2.0:.3})" }
                                }
                            }
                            if let Some(rb) = m.radius_b_mm {
                                div { class: "readout-row",
                                    span { class: "field-label", "Radius B" }
                                    span { class: "field-value mono", "R {rb:.3} mm (Ø {rb * 2.0:.3})" }
                                }
                            }
                            if let Some(la) = m.length_a_mm {
                                div { class: "readout-row",
                                    span { class: "field-label", "Length A" }
                                    span { class: "field-value mono", "{la:.3} mm" }
                                }
                            }
                            if let Some(lb) = m.length_b_mm {
                                div { class: "readout-row",
                                    span { class: "field-label", "Length B" }
                                    span { class: "field-value mono", "{lb:.3} mm" }
                                }
                            }
                        }
                        if let Some(mp) = measure_mass {
                            {
                                let vol_cm3 = mp.volume / 1000.0;
                                let area_cm2 = mp.surface_area / 100.0;
                                let mass_g = mp.mass * 1000.0;
                                let ic = mp.inertia_centroid;
                                let pm = mp.principal_moments;
                                rsx! {
                                    div { class: "inspector-card",
                                        div { class: "readout-row",
                                            span { class: "field-label", "Volume" }
                                            span { class: "field-value mono", "{vol_cm3:.3} cm³" }
                                        }
                                        div { class: "readout-row",
                                            span { class: "field-label", "Surface Area" }
                                            span { class: "field-value mono", "{area_cm2:.3} cm²" }
                                        }
                                        div { class: "readout-row",
                                            span { class: "field-label", "Mass" }
                                            span { class: "field-value mono", "{mass_g:.2} g ({mp.mass:.4} kg)" }
                                        }
                                        div { class: "readout-row field-stacked",
                                            span { class: "field-label", "CG [X, Y, Z]" }
                                            span {
                                                class: "field-value mono",
                                                "{mp.centroid[0]:.2}, {mp.centroid[1]:.2}, {mp.centroid[2]:.2} mm"
                                            }
                                        }
                                        div { class: "readout-row field-stacked",
                                            span { class: "field-label", "Principal I [I1, I2, I3]" }
                                            span {
                                                class: "field-value mono",
                                                "{pm[0]:.2}, {pm[1]:.2}, {pm[2]:.2} kg·mm²"
                                            }
                                        }
                                        div { class: "readout-row field-stacked",
                                            span { class: "field-label", "Inertia [Ixx, Iyy, Izz]" }
                                            span {
                                                class: "field-value mono",
                                                "{ic[0][0]:.2}, {ic[1][1]:.2}, {ic[2][2]:.2} kg·mm²"
                                            }
                                        }
                                        div { class: "readout-row field-stacked",
                                            span { class: "field-label", "Products [Ixy, Ixz, Iyz]" }
                                            span {
                                                class: "field-value mono",
                                                "{ic[0][1]:.2}, {ic[0][2]:.2}, {ic[1][2]:.2} kg·mm²"
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    },
                    InspectorPanel::CstDiff {
                        old_lines,
                        new_lines,
                        volume_delta_mm3,
                        mass_delta_g,
                    } => rsx! {
                        div { class: "inspector-card",
                            div { class: "readout-row",
                                span { class: "field-label", "Volume Δ" }
                                span { class: "field-value", "{volume_delta_mm3:+.1} mm³" }
                            }
                            div { class: "readout-row",
                                span { class: "field-label", "Mass Δ" }
                                span { class: "field-value", "{mass_delta_g:+.2} g" }
                            }
                        }
                        div { class: "diff-block",
                            for line in old_lines.iter().take(6) {
                                div { class: "diff-line-old", "- {line}" }
                            }
                            for line in new_lines.iter().take(6) {
                                div { class: "diff-line-new", "+ {line}" }
                            }
                        }
                    },
                    InspectorPanel::ErrorDetail {
                        code,
                        detail,
                        hint,
                        ..
                    } => rsx! {
                        div { class: "error-box",
                            div { class: "error-code",
                                CadIconSvg { icon: CadIcon::Error, size: 13 }
                                span { " {code}" }
                            }
                            div { class: "error-detail", "{detail}" }
                            div { class: "error-hint", "{hint}" }
                        }
                    },
                    InspectorPanel::ModelStoreDrawer {
                        check_ok,
                        vef,
                        euler_r,
                        euler_chi,
                        solid_count,
                        digest_short,
                        undo_capacity,
                        undo_entries,
                    } => rsx! {
                        div { class: "inspector-card",
                            div { class: "readout-row",
                                span { class: "field-label", "Manifold Check" }
                                span { class: "field-value", if check_ok { "PASS" } else { "FAIL" } }
                            }
                            div { class: "readout-row",
                                span { class: "field-label", "Solids" }
                                span { class: "field-value", "{solid_count}" }
                            }
                            div { class: "readout-row field-stacked",
                                span { class: "field-label", "V / E / F" }
                                span { class: "field-value", "{vef.0} / {vef.1} / {vef.2}" }
                            }
                            div { class: "readout-row",
                                span { class: "field-label", "Euler χ (R={euler_r})" }
                                span { class: "field-value", "{euler_chi}" }
                            }
                            div { class: "readout-row",
                                span { class: "field-label", "BLAKE3" }
                                span { class: "field-value", "{digest_short}" }
                            }
                            div { class: "readout-row",
                                span { class: "field-label", "Undo Ring" }
                                span { class: "field-value", "{undo_entries.len()} / {undo_capacity}" }
                            }
                        }
                        if !undo_entries.is_empty() {
                            div { class: "inspector-card",
                                for entry in undo_entries.iter().take(8) {
                                    div { class: "field-label mono", "{entry}" }
                                }
                            }
                        }
                    },
                    InspectorPanel::SimSetup => {
                        let study_options: Vec<SelectOption> = SimStudyKind::ALL
                            .iter()
                            .map(|study| SelectOption::new(study.label(), study.label()))
                            .collect();
                        let support_kind_options: Vec<SelectOption> = SimSupportKind::ALL
                            .iter()
                            .map(|kind| {
                                SelectOption::new(kind.label(), kind.label())
                                    .with_semantic_id(format!("sim.support_kind.{}", kind.slug()))
                            })
                            .collect();
                        let load_kind_options: Vec<SelectOption> = SimLoadKind::ALL
                            .iter()
                            .map(|kind| {
                                SelectOption::new(kind.label(), kind.label())
                                    .with_semantic_id(format!("sim.load_kind.{}", kind.slug()))
                            })
                            .collect();
                        let load_target_options: Vec<SelectOption> = [
                            ("Face(s)", "faces"),
                            ("Circular Patch (ØD)", "circular"),
                            ("Rect Patch (W×H)", "rect"),
                            ("Point [x,y,z]", "point"),
                            ("All Bodies", "all_bodies"),
                        ]
                        .into_iter()
                        .map(|(label, slug)| {
                            SelectOption::new(label, label)
                                .with_semantic_id(format!("sim.load_target_kind.{slug}"))
                        })
                        .collect();
                        let load_dir_options: Vec<SelectOption> = SimLoadDirection::ALL
                            .iter()
                            .map(|dir| {
                                SelectOption::new(dir.label(), dir.label())
                                    .with_semantic_id(format!("sim.load_direction.{}", dir.slug()))
                            })
                            .collect();
                        let auto_patch_count = sim_setup
                            .supports
                            .iter()
                            .filter(|s| {
                                s.enabled
                                    && matches!(
                                        s.target,
                                        SimTargetRegion::CircularPatch { .. }
                                            | SimTargetRegion::RectPatch { .. }
                                    )
                            })
                            .count()
                            + sim_setup
                                .loads
                                .iter()
                                .filter(|l| {
                                    l.enabled
                                        && matches!(
                                            l.target,
                                            SimTargetRegion::CircularPatch { .. }
                                                | SimTargetRegion::RectPatch { .. }
                                        )
                                })
                                .count();
                        let total_mesh_ctrl_count =
                            auto_patch_count + sim_setup.mesh_controls.len();
                        let (iso_unit_label, iso_dim, iso_unit) = match sim_setup.plot_mode {
                            FeaPlotMode::VonMises | FeaPlotMode::PrincipalMax => {
                                ("MPa", Some(Dimension::PRESSURE), Unit::MegaPascal)
                            }
                            FeaPlotMode::Displacement => ("mm", Some(Dimension::LENGTH), Unit::Mm),
                            FeaPlotMode::FactorOfSafety => (
                                "ratio",
                                Some(Dimension::DIMENSIONLESS),
                                Unit::Dimensionless,
                            ),
                            FeaPlotMode::Temperature => (
                                "°C",
                                Some(Dimension::TEMPERATURE),
                                Unit::DeltaCelsius,
                            ),
                            FeaPlotMode::Density | FeaPlotMode::PlasticStrain => (
                                "ratio",
                                Some(Dimension::DIMENSIONLESS),
                                Unit::Dimensionless,
                            ),
                        };
                        let first_body_id = sim_body_rows.first().map(|(id, _)| BodyId(*id));
                        rsx! {
                            if sim_active_tab == SimSetupTab::Setup {
                            div { class: "inspector-card sim-setup-card",
                                div { class: "sim-section-head",
                                    span { "Study" }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "Study" }
                                    PopoverSelect {
                                        id: "sim.study_kind".to_owned(),
                                        label: String::new(),
                                        options: study_options,
                                        selected: sim_setup.study_kind.label().to_owned(),
                                        compact: true,
                                        preferred_width: Some(220.0),
                                        on_select: move |label: String| {
                                            if let Some(study) = SimStudyKind::ALL
                                                .into_iter()
                                                .find(|k| k.label() == label)
                                            {
                                                let mut app = state.write();
                                                app.sim_setup.study_kind = study;
                                                app.update_sim_overlay_arrows();
                                                sync_bridge(&bridge.read(), &app);
                                            }
                                        },
                                    }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "Order" }
                                    div { class: "segmented-control",
                                        button {
                                            id: "sim.order.tet4",
                                            "data-semantic-id": "sim.order.tet4",
                                            class: if sim_setup.element_order == ElementOrder::Tet4 {
                                                "seg-btn active"
                                            } else {
                                                "seg-btn"
                                            },
                                            onmounted: move |evt| {
                                                register_mounted_node(
                                                    mounted_nodes,
                                                    state,
                                                    "sim.order.tet4",
                                                    evt.data(),
                                                );
                                            },
                                            onclick: move |_| {
                                                let mut app = state.write();
                                                let _ = app.dispatch_human_action(&StudioAction::SimSetElementOrder {
                                                    order: "tet4".to_owned(),
                                                });
                                                sync_bridge(&bridge.read(), &app);
                                            },
                                            "Tet4"
                                        }
                                        button {
                                            id: "sim.order.tet10",
                                            "data-semantic-id": "sim.order.tet10",
                                            class: if sim_setup.element_order == ElementOrder::Tet10Straight {
                                                "seg-btn active"
                                            } else {
                                                "seg-btn"
                                            },
                                            onmounted: move |evt| {
                                                register_mounted_node(
                                                    mounted_nodes,
                                                    state,
                                                    "sim.order.tet10",
                                                    evt.data(),
                                                );
                                            },
                                            onclick: move |_| {
                                                let mut app = state.write();
                                                let _ = app.dispatch_human_action(&StudioAction::SimSetElementOrder {
                                                    order: "tet10".to_owned(),
                                                });
                                                sync_bridge(&bridge.read(), &app);
                                            },
                                            "Tet10"
                                        }
                                    }
                                }
                            }
                            div { class: "inspector-card sim-setup-card",
                                div { class: "sim-section-head",
                                    button {
                                        id: "sim.materials.toggle",
                                        "data-semantic-id": "sim.materials.toggle",
                                        class: "sim-section-toggle",
                                        onmounted: move |evt| {
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "sim.materials.toggle",
                                                evt.data(),
                                            );
                                        },
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            app.sim_setup.materials_section_open =
                                                !app.sim_setup.materials_section_open;
                                        },
                                        span {
                                            class: "sim-tree-chevron",
                                            if sim_setup.materials_section_open { "▾" } else { "▸" }
                                        }
                                        span { {format!("Materials ({})", sim_body_rows.len())} }
                                    }
                                }
                                if sim_setup.materials_section_open {
                                    div { class: "sim-layer-tree",
                                        for (idx, (raw_bid, body_name)) in sim_body_rows.iter().enumerate() {
                                            {
                                                let raw_bid = *raw_bid;
                                                let bid = BodyId(raw_bid);
                                                let mat = sim_setup.effective_material_for_body(bid);
                                                let is_expanded = sim_setup.expanded_material_body == Some(bid);
                                                let row_id = format!("sim.material.row.{raw_bid}");
                                                let row_id_mount = row_id.clone();
                                                let row_id_attr = row_id.clone();
                                                let chevron_id = format!("sim.material.expand.{raw_bid}");
                                                let chevron_id_mount = chevron_id.clone();
                                                let chevron_id_attr = chevron_id.clone();
                                                let trigger_id = if idx == 0 {
                                                    "sim.material".to_owned()
                                                } else {
                                                    format!("sim.material.body.{raw_bid}")
                                                };
                                                let trigger_id_mount = trigger_id.clone();
                                                let trigger_id_attr = trigger_id.clone();
                                                let mat_slug_for_click = mat.material_id.clone();
                                                let is_catalog_mat = SimSetupState::material_catalog().iter().any(|m| {
                                                    m.slug == mat.material_id
                                                        && (m.youngs_modulus_mpa - mat.youngs_modulus_mpa).abs() < 1e-2
                                                        && (m.poissons_ratio - mat.poissons_ratio).abs() < 1e-4
                                                        && (m.yield_mpa - mat.yield_strength_mpa).abs() < 1e-2
                                                });
                                                let is_editing_body = *sim_mat_editing.read() == Some(bid);
                                                rsx! {
                                                    div {
                                                        key: "mat-body-{raw_bid}",
                                                        class: "sim-layer-node",
                                                        div {
                                                            id: "{row_id}",
                                                            "data-semantic-id": "{row_id_attr}",
                                                            class: if is_expanded {
                                                                "sim-layer-row active"
                                                            } else {
                                                                "sim-layer-row"
                                                            },
                                                            onmounted: move |evt| {
                                                                register_mounted_node(
                                                                    mounted_nodes,
                                                                    state,
                                                                    row_id_mount.clone(),
                                                                    evt.data(),
                                                                );
                                                            },
                                                            onclick: move |_| {
                                                                let mut app = state.write();
                                                                app.sim_setup.expanded_material_body =
                                                                    if app.sim_setup.expanded_material_body == Some(bid) {
                                                                        None
                                                                    } else {
                                                                        Some(bid)
                                                                    };
                                                                if app.sim_setup.expanded_material_body.is_none() {
                                                                    sim_mat_editing.set(None);
                                                                }
                                                            },
                                                            button {
                                                                id: "{chevron_id}",
                                                                "data-semantic-id": "{chevron_id_attr}",
                                                                class: "sim-layer-chevron-btn",
                                                                title: if is_expanded {
                                                                    "Collapse Material Properties"
                                                                } else {
                                                                    "Expand Material Properties"
                                                                },
                                                                onmounted: move |evt| {
                                                                    register_mounted_node(
                                                                        mounted_nodes,
                                                                        state,
                                                                        chevron_id_mount.clone(),
                                                                        evt.data(),
                                                                    );
                                                                },
                                                                onclick: move |evt| {
                                                                    evt.stop_propagation();
                                                                    let mut app = state.write();
                                                                    app.sim_setup.expanded_material_body =
                                                                        if app.sim_setup.expanded_material_body == Some(bid) {
                                                                            None
                                                                        } else {
                                                                            Some(bid)
                                                                        };
                                                                    if app.sim_setup.expanded_material_body.is_none() {
                                                                        sim_mat_editing.set(None);
                                                                    }
                                                                },
                                                                if is_expanded { "▾" } else { "▸" }
                                                            }
                                                            span { class: "sim-layer-body-name", "{body_name} ·" }
                                                            button {
                                                                id: "{trigger_id}",
                                                                "data-semantic-id": "{trigger_id_attr}",
                                                                class: "sim-layer-mat-btn material-picker-trigger",
                                                                onmounted: move |evt| {
                                                                    register_mounted_node(
                                                                        mounted_nodes,
                                                                        state,
                                                                        trigger_id_mount.clone(),
                                                                        evt.data(),
                                                                    );
                                                                },
                                                                onclick: move |evt| {
                                                                    evt.stop_propagation();
                                                                    let mut app = state.write();
                                                                    app.open_popover_id = None;
                                                                    app.sim_setup.material_modal_target_body = Some(bid);
                                                                    app.material_library_modal.open = true;
                                                                    app.material_library_modal.category = "all".to_owned();
                                                                    app.material_library_modal.search.clear();
                                                                    app.material_library_modal.preview_slug =
                                                                        mat_slug_for_click.clone();
                                                                },
                                                                span { class: "material-picker-value", "{mat.material_name}" }
                                                                span { class: "material-picker-cue", "▾" }
                                                            }
                                                        }
                                                        if is_expanded {
                                                            div { class: "sim-layer-children",
                                                                if is_catalog_mat && !is_editing_body {
                                                                    div { class: "sim-mat-telemetry-row",
                                                                        span {
                                                                            class: "sim-mat-telemetry mono",
                                                                            {format!(
                                                                                "E {:.1} GPa · ν {:.2} · σy {:.0} MPa",
                                                                                mat.youngs_modulus_mpa / 1000.0,
                                                                                mat.poissons_ratio,
                                                                                mat.yield_strength_mpa
                                                                            )}
                                                                        }
                                                                        button {
                                                                            class: "sim-mat-edit-btn",
                                                                            title: "Edit material properties",
                                                                            onclick: move |_| sim_mat_editing.set(Some(bid)),
                                                                            "Edit"
                                                                        }
                                                                    }
                                                                } else {
                                                                    if is_catalog_mat {
                                                                        div { class: "sim-mat-telemetry-row",
                                                                            span { class: "sim-mat-telemetry", "Custom Overrides" }
                                                                            button {
                                                                                class: "sim-mat-edit-btn",
                                                                                onclick: move |_| sim_mat_editing.set(None),
                                                                                "Done"
                                                                            }
                                                                        }
                                                                    }
                                                                    UnitExprInput {
                                                                        label: "E".to_owned(),
                                                                        value: format!("{:.0}", mat.youngs_modulus_mpa),
                                                                        unit: "MPa".to_owned(),
                                                                        on_input: move |raw: String| {
                                                                            let mut app = state.write();
                                                                            if let Ok(v) = app.eval_inline_expr(
                                                                                &raw,
                                                                                Some(Dimension::PRESSURE),
                                                                                Unit::MegaPascal,
                                                                            ) && v > 0.0
                                                                            {
                                                                                app.sim_setup.update_body_material_props(
                                                                                    bid,
                                                                                    first_body_id,
                                                                                    Some(v),
                                                                                    None,
                                                                                    None,
                                                                                );
                                                                            }
                                                                        },
                                                                        on_commit: move |raw: String| {
                                                                            let mut app = state.write();
                                                                            match app.eval_inline_expr(
                                                                                &raw,
                                                                                Some(Dimension::PRESSURE),
                                                                                Unit::MegaPascal,
                                                                            ) {
                                                                                Ok(v) if v > 0.0 => {
                                                                                    app.sim_setup.update_body_material_props(
                                                                                        bid,
                                                                                        first_body_id,
                                                                                        Some(v),
                                                                                        None,
                                                                                        None,
                                                                                    );
                                                                                }
                                                                                Ok(v) => {
                                                                                    app.toast = Some((
                                                                                        true,
                                                                                        format!("Young's modulus must be positive, got {v}"),
                                                                                    ));
                                                                                }
                                                                                Err(err) => {
                                                                                    app.toast = Some((true, format!("{err}")));
                                                                                }
                                                                            }
                                                                        },
                                                                    }
                                                                    UnitExprInput {
                                                                        label: "Poisson ν".to_owned(),
                                                                        value: format!("{:.3}", mat.poissons_ratio),
                                                                        unit: "ratio".to_owned(),
                                                                        on_input: move |raw: String| {
                                                                            let mut app = state.write();
                                                                            if let Ok(v) = app.eval_inline_expr(
                                                                                &raw,
                                                                                Some(Dimension::DIMENSIONLESS),
                                                                                Unit::Dimensionless,
                                                                            ) && (0.01..0.49).contains(&v)
                                                                            {
                                                                                app.sim_setup.update_body_material_props(
                                                                                    bid,
                                                                                    first_body_id,
                                                                                    None,
                                                                                    Some(v),
                                                                                    None,
                                                                                );
                                                                            }
                                                                        },
                                                                        on_commit: move |raw: String| {
                                                                            let mut app = state.write();
                                                                            match app.eval_inline_expr(
                                                                                &raw,
                                                                                Some(Dimension::DIMENSIONLESS),
                                                                                Unit::Dimensionless,
                                                                            ) {
                                                                                Ok(v) if (0.01..0.49).contains(&v) => {
                                                                                    app.sim_setup.update_body_material_props(
                                                                                        bid,
                                                                                        first_body_id,
                                                                                        None,
                                                                                        Some(v),
                                                                                        None,
                                                                                    );
                                                                                }
                                                                                Ok(v) => {
                                                                                    app.toast = Some((
                                                                                        true,
                                                                                        format!("Poisson ratio must be in (0.01, 0.49), got {v}"),
                                                                                    ));
                                                                                }
                                                                                Err(err) => {
                                                                                    app.toast = Some((true, format!("{err}")));
                                                                                }
                                                                            }
                                                                        },
                                                                    }
                                                                    UnitExprInput {
                                                                        label: "Yield".to_owned(),
                                                                        value: format!("{:.1}", mat.yield_strength_mpa),
                                                                        unit: "MPa".to_owned(),
                                                                        on_input: move |raw: String| {
                                                                            let mut app = state.write();
                                                                            if let Ok(v) = app.eval_inline_expr(
                                                                                &raw,
                                                                                Some(Dimension::PRESSURE),
                                                                                Unit::MegaPascal,
                                                                            ) && v > 0.0
                                                                            {
                                                                                app.sim_setup.update_body_material_props(
                                                                                    bid,
                                                                                    first_body_id,
                                                                                    None,
                                                                                    None,
                                                                                    Some(v),
                                                                                );
                                                                            }
                                                                        },
                                                                        on_commit: move |raw: String| {
                                                                            let mut app = state.write();
                                                                            match app.eval_inline_expr(
                                                                                &raw,
                                                                                Some(Dimension::PRESSURE),
                                                                                Unit::MegaPascal,
                                                                            ) {
                                                                                Ok(v) if v > 0.0 => {
                                                                                    app.sim_setup.update_body_material_props(
                                                                                        bid,
                                                                                        first_body_id,
                                                                                        None,
                                                                                        None,
                                                                                        Some(v),
                                                                                    );
                                                                                }
                                                                                Ok(v) => {
                                                                                    app.toast = Some((
                                                                                        true,
                                                                                        format!("Yield strength must be positive, got {v}"),
                                                                                    ));
                                                                                }
                                                                                Err(err) => {
                                                                                    app.toast = Some((true, format!("{err}")));
                                                                                }
                                                                            }
                                                                        },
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
                            div { class: "inspector-card sim-setup-card",
                                div { class: "sim-section-head",
                                    button {
                                        id: "sim.supports.toggle",
                                        "data-semantic-id": "sim.supports.toggle",
                                        class: "sim-section-toggle",
                                        onmounted: move |evt| {
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "sim.supports.toggle",
                                                evt.data(),
                                            );
                                        },
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            app.sim_setup.supports_section_open =
                                                !app.sim_setup.supports_section_open;
                                        },
                                        span {
                                            class: "sim-tree-chevron",
                                            if sim_setup.supports_section_open { "▾" } else { "▸" }
                                        }
                                        span { {format!("Supports ({})", sim_setup.supports.len())} }
                                    }
                                    button {
                                        id: "sim.support.add",
                                        "data-semantic-id": "sim.support.add",
                                        class: "sim-mini-btn",
                                        onmounted: move |evt| {
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "sim.support.add",
                                                evt.data(),
                                            );
                                        },
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            let _ = app.dispatch_human_action(&StudioAction::SimAddSupport {
                                                kind: Some("fixed".to_owned()),
                                                face_set: None,
                                                body_id: None,
                                                face_index: None,
                                                name: None,
                                                patch_kind: None,
                                                center_mm: None,
                                                diameter_mm: None,
                                                width_mm: None,
                                                height_mm: None,
                                                tangent_u: None,
                                                normal: None,
                                                radial_fixed: None,
                                                axial_fixed: None,
                                                tangential_fixed: None,
                                                axis_origin_mm: None,
                                                axis_dir: None,
                                                fix_xyz: None,
                                                disp_mm: None,
                                                k_n_n_mm3: None,
                                                k_t_n_mm3: None,
                                            });
                                            app.active_sim_collector = Some(SimCollectorTarget::Fixed);
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                        "+ Add"
                                    }
                                }
                                if sim_setup.supports_section_open {
                                    if sim_setup.supports.is_empty() {
                                        {render_sim_support_detail_fields(
                                            state,
                                            bridge,
                                            mounted_nodes,
                                            support_kind_options.clone(),
                                            active_sim_collector,
                                            &sim_setup,
                                            0,
                                            None,
                                        )}
                                    } else {
                                        div { class: "sim-layer-tree",
                                            for (idx, sup) in sim_setup.supports.iter().enumerate() {
                                                {
                                                    let sup_id = sup.id;
                                                    let is_expanded = sim_setup.expanded_support_id == Some(sup_id);
                                                    let row_id = format!("sim.support.item.{idx}");
                                                    let row_id_mount = row_id.clone();
                                                    let row_id_attr = row_id.clone();
                                                    let eye_id = format!("sim.support.toggle.{idx}");
                                                    let eye_id_mount = eye_id.clone();
                                                    let eye_id_attr = eye_id.clone();
                                                    let rem_id = format!("sim.support.remove.{idx}");
                                                    let rem_id_mount = rem_id.clone();
                                                    let rem_id_attr = rem_id.clone();
                                                    let tgt_lbl = sup.target.primary_label();
                                                    let summary = if tgt_lbl.is_empty() {
                                                        format!("{}. {} (pick face)", idx + 1, sup.kind.label())
                                                    } else {
                                                        format!("{}. {} · {tgt_lbl}", idx + 1, sup.kind.label())
                                                    };
                                                    let row_cls = match (is_expanded, sup.enabled) {
                                                        (true, true) => "sim-layer-row active",
                                                        (true, false) => "sim-layer-row active is-disabled",
                                                        (false, true) => "sim-layer-row",
                                                        (false, false) => "sim-layer-row is-disabled",
                                                    };
                                                    rsx! {
                                                        div {
                                                            key: "sup-row-{sup_id}",
                                                            class: "sim-layer-node",
                                                            div {
                                                                id: "{row_id}",
                                                                "data-semantic-id": "{row_id_attr}",
                                                                class: "{row_cls}",
                                                                onmounted: move |evt| {
                                                                    register_mounted_node(
                                                                        mounted_nodes,
                                                                        state,
                                                                        row_id_mount.clone(),
                                                                        evt.data(),
                                                                    );
                                                                },
                                                                onclick: move |_| {
                                                                    let mut app = state.write();
                                                                    let _ = app.dispatch_human_action(
                                                                        &StudioAction::SimSelectSupport { index: idx },
                                                                    );
                                                                    sync_bridge(&bridge.read(), &app);
                                                                },
                                                                button {
                                                                    class: "sim-layer-chevron-btn",
                                                                    title: if is_expanded { "Collapse Support" } else { "Expand Support" },
                                                                    onclick: move |evt| {
                                                                        evt.stop_propagation();
                                                                        let mut app = state.write();
                                                                        if app.sim_setup.expanded_support_id == Some(sup_id) {
                                                                            app.sim_setup.expanded_support_id = None;
                                                                        } else {
                                                                            let _ = app.dispatch_human_action(
                                                                                &StudioAction::SimSelectSupport { index: idx },
                                                                            );
                                                                            sync_bridge(&bridge.read(), &app);
                                                                        }
                                                                    },
                                                                    if is_expanded { "▾" } else { "▸" }
                                                                }
                                                                span { class: "sim-layer-row-label", "{summary}" }
                                                                div { class: "sim-layer-actions",
                                                                    button {
                                                                        id: "{eye_id}",
                                                                        "data-semantic-id": "{eye_id_attr}",
                                                                        class: if sup.enabled {
                                                                            "sim-layer-eye-btn"
                                                                        } else {
                                                                            "sim-layer-eye-btn is-off"
                                                                        },
                                                                        title: if sup.enabled { "Disable Support" } else { "Enable Support" },
                                                                        onmounted: move |evt| {
                                                                            register_mounted_node(
                                                                                mounted_nodes,
                                                                                state,
                                                                                eye_id_mount.clone(),
                                                                                evt.data(),
                                                                            );
                                                                        },
                                                                        onclick: move |evt| {
                                                                            evt.stop_propagation();
                                                                            let mut app = state.write();
                                                                            if let Some(item) = app.sim_setup.supports.get_mut(idx) {
                                                                                item.enabled = !item.enabled;
                                                                            }
                                                                            app.sim_setup.sync_items_to_legacy();
                                                                            app.update_sim_overlay_arrows();
                                                                            app.bump_sketch_revision();
                                                                            sync_bridge(&bridge.read(), &app);
                                                                        },
                                                                        CadIconSvg {
                                                                            icon: if sup.enabled { CadIcon::Eye } else { CadIcon::EyeOff },
                                                                            size: 12,
                                                                        }
                                                                    }
                                                                    button {
                                                                        id: "{rem_id}",
                                                                        "data-semantic-id": "{rem_id_attr}",
                                                                        class: "collector-chip-remove",
                                                                        title: "Remove Support",
                                                                        onmounted: move |evt| {
                                                                            register_mounted_node(
                                                                                mounted_nodes,
                                                                                state,
                                                                                rem_id_mount.clone(),
                                                                                evt.data(),
                                                                            );
                                                                        },
                                                                        onclick: move |evt| {
                                                                            evt.stop_propagation();
                                                                            let mut app = state.write();
                                                                            let _ = app.dispatch_human_action(
                                                                                &StudioAction::SimRemoveSupport {
                                                                                    index: Some(idx),
                                                                                    id: None,
                                                                                },
                                                                            );
                                                                            sync_bridge(&bridge.read(), &app);
                                                                        },
                                                                        "×"
                                                                    }
                                                                }
                                                            }
                                                            if is_expanded {
                                                                div { class: "sim-layer-children",
                                                                    {render_sim_support_detail_fields(
                                                                        state,
                                                                        bridge,
                                                                        mounted_nodes,
                                                                        support_kind_options.clone(),
                                                                        active_sim_collector,
                                                                        &sim_setup,
                                                                        idx,
                                                                        Some(sup),
                                                                    )}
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
                            div { class: "inspector-card sim-setup-card",
                                div { class: "sim-section-head",
                                    button {
                                        id: "sim.loads.toggle",
                                        "data-semantic-id": "sim.loads.toggle",
                                        class: "sim-section-toggle",
                                        onmounted: move |evt| {
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "sim.loads.toggle",
                                                evt.data(),
                                            );
                                        },
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            app.sim_setup.loads_section_open =
                                                !app.sim_setup.loads_section_open;
                                        },
                                        span {
                                            class: "sim-tree-chevron",
                                            if sim_setup.loads_section_open { "▾" } else { "▸" }
                                        }
                                        span { {format!("Loads ({})", sim_setup.loads.len())} }
                                    }
                                    button {
                                        id: "sim.load.add",
                                        "data-semantic-id": "sim.load.add",
                                        class: "sim-mini-btn",
                                        onmounted: move |evt| {
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "sim.load.add",
                                                evt.data(),
                                            );
                                        },
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            let _ = app.dispatch_human_action(&StudioAction::SimAddLoad {
                                                kind: Some("distributed_force".to_owned()),
                                                face_set: None,
                                                body_id: None,
                                                face_index: None,
                                                name: None,
                                                patch_kind: None,
                                                center_mm: None,
                                                diameter_mm: None,
                                                width_mm: None,
                                                height_mm: None,
                                                tangent_u: None,
                                                point_mm: None,
                                                force_n: Some([0.0, 0.0, -1000.0]),
                                                pressure_mpa: None,
                                                torque_nm: None,
                                                ref_point_mm: None,
                                                axis_dir: None,
                                                moment_nm: None,
                                                gravity_m_s2: None,
                                                fluid_density_kg_m3: None,
                                                compressive_only: None,
                                                bearing_load_dir: None,
                                                bearing_total_force_n: None,
                                                omega_rad_s: None,
                                                alpha_rad_s2: None,
                                                coupling: None,
                                            });
                                            app.active_sim_collector = Some(SimCollectorTarget::Load);
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                        "+ Add"
                                    }
                                }
                                if sim_setup.loads_section_open {
                                    if sim_setup.loads.is_empty() {
                                        {render_sim_load_detail_fields(
                                            state,
                                            bridge,
                                            mounted_nodes,
                                            load_kind_options.clone(),
                                            load_target_options.clone(),
                                            load_dir_options.clone(),
                                            active_sim_collector,
                                            &sim_setup,
                                            0,
                                            None,
                                        )}
                                    } else {
                                        div { class: "sim-layer-tree",
                                            for (idx, load) in sim_setup.loads.iter().enumerate() {
                                                {
                                                    let ld_id = load.id;
                                                    let is_expanded = sim_setup.expanded_load_id == Some(ld_id);
                                                    let row_id = format!("sim.load.item.{idx}");
                                                    let row_id_mount = row_id.clone();
                                                    let row_id_attr = row_id.clone();
                                                    let eye_id = format!("sim.load.toggle.{idx}");
                                                    let eye_id_mount = eye_id.clone();
                                                    let eye_id_attr = eye_id.clone();
                                                    let rem_id = format!("sim.load.remove.{idx}");
                                                    let rem_id_mount = rem_id.clone();
                                                    let rem_id_attr = rem_id.clone();
                                                    let tgt_lbl = load.target.primary_label();
                                                    let mag_lbl = format_load_item_summary(load);
                                                    let summary = if tgt_lbl.is_empty() {
                                                        format!("{}. {} · {mag_lbl}", idx + 1, load.kind.callout_tag())
                                                    } else {
                                                        format!(
                                                            "{}. {} · {mag_lbl} · {tgt_lbl}",
                                                            idx + 1,
                                                            load.kind.callout_tag()
                                                        )
                                                    };
                                                    let row_cls = match (is_expanded, load.enabled) {
                                                        (true, true) => "sim-layer-row active",
                                                        (true, false) => "sim-layer-row active is-disabled",
                                                        (false, true) => "sim-layer-row",
                                                        (false, false) => "sim-layer-row is-disabled",
                                                    };
                                                    rsx! {
                                                        div {
                                                            key: "load-row-{ld_id}",
                                                            class: "sim-layer-node",
                                                            div {
                                                                id: "{row_id}",
                                                                "data-semantic-id": "{row_id_attr}",
                                                                class: "{row_cls}",
                                                                onmounted: move |evt| {
                                                                    register_mounted_node(
                                                                        mounted_nodes,
                                                                        state,
                                                                        row_id_mount.clone(),
                                                                        evt.data(),
                                                                    );
                                                                },
                                                                onclick: move |_| {
                                                                    let mut app = state.write();
                                                                    let _ = app.dispatch_human_action(
                                                                        &StudioAction::SimSelectLoad { index: idx },
                                                                    );
                                                                    sync_bridge(&bridge.read(), &app);
                                                                },
                                                                button {
                                                                    class: "sim-layer-chevron-btn",
                                                                    title: if is_expanded { "Collapse Load" } else { "Expand Load" },
                                                                    onclick: move |evt| {
                                                                        evt.stop_propagation();
                                                                        let mut app = state.write();
                                                                        if app.sim_setup.expanded_load_id == Some(ld_id) {
                                                                            app.sim_setup.expanded_load_id = None;
                                                                        } else {
                                                                            let _ = app.dispatch_human_action(
                                                                                &StudioAction::SimSelectLoad { index: idx },
                                                                            );
                                                                            sync_bridge(&bridge.read(), &app);
                                                                        }
                                                                    },
                                                                    if is_expanded { "▾" } else { "▸" }
                                                                }
                                                                span { class: "sim-layer-row-label", "{summary}" }
                                                                div { class: "sim-layer-actions",
                                                                    button {
                                                                        id: "{eye_id}",
                                                                        "data-semantic-id": "{eye_id_attr}",
                                                                        class: if load.enabled {
                                                                            "sim-layer-eye-btn"
                                                                        } else {
                                                                            "sim-layer-eye-btn is-off"
                                                                        },
                                                                        title: if load.enabled { "Disable Load" } else { "Enable Load" },
                                                                        onmounted: move |evt| {
                                                                            register_mounted_node(
                                                                                mounted_nodes,
                                                                                state,
                                                                                eye_id_mount.clone(),
                                                                                evt.data(),
                                                                            );
                                                                        },
                                                                        onclick: move |evt| {
                                                                            evt.stop_propagation();
                                                                            let mut app = state.write();
                                                                            if let Some(item) = app.sim_setup.loads.get_mut(idx) {
                                                                                item.enabled = !item.enabled;
                                                                            }
                                                                            app.sim_setup.sync_items_to_legacy();
                                                                            app.update_sim_overlay_arrows();
                                                                            app.bump_sketch_revision();
                                                                            sync_bridge(&bridge.read(), &app);
                                                                        },
                                                                        CadIconSvg {
                                                                            icon: if load.enabled { CadIcon::Eye } else { CadIcon::EyeOff },
                                                                            size: 12,
                                                                        }
                                                                    }
                                                                    button {
                                                                        id: "{rem_id}",
                                                                        "data-semantic-id": "{rem_id_attr}",
                                                                        class: "collector-chip-remove",
                                                                        title: "Remove Load",
                                                                        onmounted: move |evt| {
                                                                            register_mounted_node(
                                                                                mounted_nodes,
                                                                                state,
                                                                                rem_id_mount.clone(),
                                                                                evt.data(),
                                                                            );
                                                                        },
                                                                        onclick: move |evt| {
                                                                            evt.stop_propagation();
                                                                            let mut app = state.write();
                                                                            let _ = app.dispatch_human_action(
                                                                                &StudioAction::SimRemoveLoad {
                                                                                    index: Some(idx),
                                                                                    id: None,
                                                                                },
                                                                            );
                                                                            sync_bridge(&bridge.read(), &app);
                                                                        },
                                                                        "×"
                                                                    }
                                                                }
                                                            }
                                                            if is_expanded {
                                                                div { class: "sim-layer-children",
                                                                    {render_sim_load_detail_fields(
                                                                        state,
                                                                        bridge,
                                                                        mounted_nodes,
                                                                        load_kind_options.clone(),
                                                                        load_target_options.clone(),
                                                                        load_dir_options.clone(),
                                                                        active_sim_collector,
                                                                        &sim_setup,
                                                                        idx,
                                                                        Some(load),
                                                                    )}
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
                            if total_mesh_ctrl_count > 0 {
                                div { class: "inspector-card sim-setup-card",
                                    div {
                                        id: "sim.mesh_controls.count",
                                        "data-semantic-id": "sim.mesh_controls.count",
                                        class: "readout-row",
                                        onmounted: move |evt| {
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "sim.mesh_controls.count",
                                                evt.data(),
                                            );
                                        },
                                        span { class: "field-label", "Mesh Refine" }
                                        span {
                                            class: "field-value mono",
                                            "{total_mesh_ctrl_count} active"
                                        }
                                    }
                                }
                            }
                            if matches!(
                                sim_setup.study_kind,
                                SimStudyKind::Thermal | SimStudyKind::ThermoMech
                            ) {
                                {sim_thermal_section(state, bridge, &sim_setup, active_sim_collector)}
                            }
                            if sim_setup.study_kind == SimStudyKind::Simp {
                                {sim_simp_section(state, bridge, &sim_setup)}
                            }
                            if sim_setup.study_kind == SimStudyKind::Contact {
                                {sim_contact_section(state, bridge, &sim_setup, active_sim_collector)}
                            }
                            if sim_setup.study_kind == SimStudyKind::BoltPreload {
                                {sim_bolt_section(state, bridge, &sim_setup, active_sim_collector)}
                            }
                            if sim_setup.study_kind == SimStudyKind::Elastoplastic {
                                {sim_elastoplastic_section(state, bridge, &sim_setup)}
                            }
                            } else {
                            div { class: "inspector-card sim-setup-card",
                                div { class: "sim-section-head",
                                    span { "Post-Process" }
                                    span { class: "field-value mono",
                                        {
                                            match sim_setup.plot_mode {
                                                FeaPlotMode::VonMises => "Von Mises",
                                                FeaPlotMode::Displacement => "Displacement",
                                                FeaPlotMode::FactorOfSafety => "FOS",
                                                FeaPlotMode::PrincipalMax => "Principal",
                                                FeaPlotMode::Temperature => "Temperature",
                                                FeaPlotMode::Density => "SIMP Density",
                                                FeaPlotMode::PlasticStrain => "Plastic εp",
                                            }
                                        }
                                    }
                                }
                                div { class: "segmented-control",
                                    for (mode, mode_slug, mode_label, mode_title) in [
                                        (FeaPlotMode::VonMises, "von_mises", "Von Mises", "Von Mises Stress"),
                                        (FeaPlotMode::Displacement, "displacement", "Disp.", "Displacement"),
                                        (FeaPlotMode::FactorOfSafety, "fos", "FOS", "Factor of Safety"),
                                    ] {
                                        {
                                            let plot_id = format!("sim.plot.{mode_slug}");
                                            let plot_id_mount = plot_id.clone();
                                            let plot_id_attr = plot_id.clone();
                                            rsx! {
                                                button {
                                                    key: "plot-{mode_slug}",
                                                    id: "{plot_id}",
                                                    "data-semantic-id": "{plot_id_attr}",
                                                    title: "{mode_title}",
                                                    class: if sim_setup.plot_mode == mode {
                                                        "seg-btn active"
                                                    } else {
                                                        "seg-btn"
                                                    },
                                                    onmounted: move |evt| {
                                                        register_mounted_node(
                                                            mounted_nodes,
                                                            state,
                                                            plot_id_mount.clone(),
                                                            evt.data(),
                                                        );
                                                    },
                                                    onclick: move |_| {
                                                        let mut app = state.write();
                                                        app.sim_setup.plot_mode = mode;
                                                        app.apply_fea_post_settings();
                                                        sync_bridge(&bridge.read(), &app);
                                                    },
                                                    "{mode_label}"
                                                }
                                            }
                                        }
                                    }
                                }
                                if !sim_setup.last_temperatures_c.is_empty()
                                    || !sim_setup.simp_densities.is_empty()
                                    || !sim_setup.nodal_plastic_strain.is_empty()
                                {
                                    div { class: "segmented-control",
                                        if !sim_setup.last_temperatures_c.is_empty() {
                                            button {
                                                id: "sim.plot.temperature",
                                                class: if sim_setup.plot_mode == FeaPlotMode::Temperature {
                                                    "seg-btn active"
                                                } else {
                                                    "seg-btn"
                                                },
                                                onclick: move |_| {
                                                    let mut app = state.write();
                                                    app.sim_setup.plot_mode = FeaPlotMode::Temperature;
                                                    app.apply_fea_post_settings();
                                                    sync_bridge(&bridge.read(), &app);
                                                },
                                                "Temp"
                                            }
                                        }
                                        if !sim_setup.simp_densities.is_empty() {
                                            button {
                                                id: "sim.plot.density",
                                                class: if sim_setup.plot_mode == FeaPlotMode::Density {
                                                    "seg-btn active"
                                                } else {
                                                    "seg-btn"
                                                },
                                                onclick: move |_| {
                                                    let mut app = state.write();
                                                    app.sim_setup.plot_mode = FeaPlotMode::Density;
                                                    app.apply_fea_post_settings();
                                                    sync_bridge(&bridge.read(), &app);
                                                },
                                                "Density"
                                            }
                                        }
                                        if !sim_setup.nodal_plastic_strain.is_empty() {
                                            button {
                                                id: "sim.plot.plastic_strain",
                                                class: if sim_setup.plot_mode == FeaPlotMode::PlasticStrain {
                                                    "seg-btn active"
                                                } else {
                                                    "seg-btn"
                                                },
                                                onclick: move |_| {
                                                    let mut app = state.write();
                                                    app.sim_setup.plot_mode = FeaPlotMode::PlasticStrain;
                                                    app.apply_fea_post_settings();
                                                    sync_bridge(&bridge.read(), &app);
                                                },
                                                "Plastic εp"
                                            }
                                        }
                                    }
                                }
                                UnitExprInput {
                                    label: "FOS Limit".to_owned(),
                                    value: format!("{:.1}", sim_setup.fos_threshold),
                                    unit: "ratio".to_owned(),
                                    on_input: move |raw: String| {
                                        let mut app = state.write();
                                        if let Ok(v) = app.eval_inline_expr(
                                            &raw,
                                            Some(Dimension::DIMENSIONLESS),
                                            Unit::Dimensionless,
                                        ) && v > 0.0
                                        {
                                            app.sim_setup.fos_threshold = v;
                                            app.apply_fea_post_settings();
                                            sync_bridge(&bridge.read(), &app);
                                        }
                                    },
                                    on_commit: move |raw: String| {
                                        let mut app = state.write();
                                        match app.eval_inline_expr(
                                            &raw,
                                            Some(Dimension::DIMENSIONLESS),
                                            Unit::Dimensionless,
                                        ) {
                                            Ok(v) if v > 0.0 => {
                                                app.sim_setup.fos_threshold = v;
                                                app.apply_fea_post_settings();
                                                sync_bridge(&bridge.read(), &app);
                                            }
                                            Ok(v) => {
                                                app.toast = Some((
                                                    true,
                                                    format!("FOS Limit must be positive, got {v}"),
                                                ));
                                            }
                                            Err(err) => {
                                                app.toast = Some((true, format!("{err}")));
                                            }
                                        }
                                    },
                                }
                                if let Some(min_fos) = sim_setup.min_fos {
                                    div { class: "readout-row",
                                        span { class: "field-label", "Min FOS" }
                                        span { class: "field-value mono", "{min_fos:.2}" }
                                    }
                                }
                                div { class: "checkbox-group",
                                    button {
                                        id: "sim.iso_clip",
                                        "data-semantic-id": "sim.iso_clip",
                                        class: "checkbox-row",
                                        onmounted: move |evt| {
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "sim.iso_clip",
                                                evt.data(),
                                            );
                                        },
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            app.sim_setup.iso_clip_enabled = !app.sim_setup.iso_clip_enabled;
                                            app.apply_fea_post_settings();
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                        span {
                                            class: if sim_setup.iso_clip_enabled {
                                                "checkbox-box checked"
                                            } else {
                                                "checkbox-box"
                                            },
                                            if sim_setup.iso_clip_enabled { "✓" }
                                        }
                                        span { class: "checkbox-label", "ISO Clip" }
                                    }
                                    button {
                                        id: "sim.probe",
                                        "data-semantic-id": "sim.probe",
                                        class: "checkbox-row",
                                        onmounted: move |evt| {
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "sim.probe",
                                                evt.data(),
                                            );
                                        },
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            app.sim_setup.probe_mode = !app.sim_setup.probe_mode;
                                            let msg = if app.sim_setup.probe_mode {
                                                "Stress Probe active: click any point on the model".to_string()
                                            } else {
                                                "Stress Probe disabled".to_string()
                                            };
                                            app.toast = Some((false, msg));
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                        span {
                                            class: if sim_setup.probe_mode {
                                                "checkbox-box checked"
                                            } else {
                                                "checkbox-box"
                                            },
                                            if sim_setup.probe_mode { "✓" }
                                        }
                                        span { class: "checkbox-label", "Stress Probe" }
                                    }
                                }
                                if sim_setup.iso_clip_enabled {
                                    UnitExprInput {
                                        label: "ISO Min".to_owned(),
                                        value: format!("{:.2}", sim_setup.iso_clip_min),
                                        unit: iso_unit_label.to_owned(),
                                        on_input: move |raw: String| {
                                            let mut app = state.write();
                                            if let Ok(v) =
                                                app.eval_inline_expr(&raw, iso_dim, iso_unit)
                                            {
                                                app.sim_setup.iso_clip_min = v;
                                                app.apply_fea_post_settings();
                                                sync_bridge(&bridge.read(), &app);
                                            }
                                        },
                                        on_commit: move |raw: String| {
                                            let mut app = state.write();
                                            match app.eval_inline_expr(&raw, iso_dim, iso_unit) {
                                                Ok(v) => {
                                                    app.sim_setup.iso_clip_min = v;
                                                    app.apply_fea_post_settings();
                                                    sync_bridge(&bridge.read(), &app);
                                                }
                                                Err(err) => {
                                                    app.toast = Some((true, format!("{err}")));
                                                }
                                            }
                                        },
                                    }
                                }
                                if let Some(probe) = sim_setup.last_probe {
                                    div { class: "readout-row",
                                        span { class: "field-label", "Probe VM" }
                                        span { class: "field-value mono", "{probe.von_mises_mpa:.1} MPa" }
                                    }
                                    div { class: "readout-row",
                                        span { class: "field-label", "Probe Disp" }
                                        span { class: "field-value mono", "{probe.displacement_mag_mm:.3} mm" }
                                    }
                                    if let Some(fos) = probe.factor_of_safety {
                                        div { class: "readout-row",
                                            span { class: "field-label", "Probe FOS" }
                                            span { class: "field-value mono", "{fos:.2}" }
                                        }
                                    }
                                }
                            }
                            if let Some(react) = sim_setup.total_reaction_n {
                                div { class: "inspector-card sim-setup-card",
                                    div { class: "sim-section-head",
                                        span { "Equilibrium" }
                                    }
                                    if let Some(applied) = sim_setup.total_applied_load_n {
                                        div {
                                            id: "sim.reactions_f",
                                            class: "readout-row",
                                            onmounted: move |evt| {
                                                register_mounted_node(
                                                    mounted_nodes,
                                                    state,
                                                    "sim.reactions_f",
                                                    evt.data(),
                                                );
                                            },
                                            span { class: "field-label", "ΣF (N)" }
                                            span {
                                                class: "field-value mono",
                                                "{applied[0]:.0}, {applied[1]:.0}, {applied[2]:.0}"
                                            }
                                        }
                                    }
                                    div { class: "readout-row",
                                        span { class: "field-label", "ΣR (N)" }
                                        span {
                                            class: "field-value mono",
                                            "{react[0]:.0}, {react[1]:.0}, {react[2]:.0}"
                                        }
                                    }
                                    if let Some(res_n) = sim_setup.reaction_balance_residual_n {
                                        div { class: "readout-row",
                                            span { class: "field-label", "||ΣF+ΣR||" }
                                            span { class: "field-value mono", "{res_n:.2e} N" }
                                        }
                                    }
                                    if let (Some(m_app), Some(m_react)) = (
                                        sim_setup.net_applied_moment_nm,
                                        sim_setup.net_reaction_moment_nm,
                                    ) {
                                        div { class: "readout-row",
                                            span { class: "field-label", "ΣM (N·m)" }
                                            span {
                                                class: "field-value mono",
                                                "{format_compact_vec3(m_app)}"
                                            }
                                        }
                                        div { class: "readout-row",
                                            span { class: "field-label", "ΣM_R (N·m)" }
                                            span {
                                                class: "field-value mono",
                                                "{format_compact_vec3(m_react)}"
                                            }
                                        }
                                    }
                                    if let Some(res_m) = sim_setup.moment_balance_residual_n_m {
                                        div { class: "readout-row",
                                            span { class: "field-label", "||ΣM_app+ΣM_react||" }
                                            span { class: "field-value mono", "{res_m:.2e} N·m" }
                                        }
                                    }
                                }
                            }
                            if let Some(blf) = sim_setup.buckling_load_factor {
                                div { class: "inspector-card",
                                    div { class: "readout-row",
                                        span { class: "field-label", "Buckling BLF" }
                                        span { class: "field-value mono", "{blf:.3}" }
                                    }
                                }
                            }
                            if !sim_setup.modal_frequencies_hz.is_empty() {
                                div { class: "inspector-card",
                                    for (idx, freq) in sim_setup.modal_frequencies_hz.iter().enumerate() {
                                        div {
                                            key: "mode-freq-{idx}",
                                            class: "readout-row",
                                            span { class: "field-label", "Mode {idx + 1}" }
                                            span { class: "field-value mono", "{freq:.1} Hz" }
                                        }
                                    }
                                }
                            }
                            if !sim_setup.h_adaptive_steps.is_empty() {
                                div { class: "inspector-card",
                                    if sim_setup.possible_singularity {
                                        div { class: "error-code", "Possible Stress Singularity" }
                                    }
                                    div { class: "field-label mono", "Pass | Edge | DOFs | MPa | Δ%" }
                                    for step in &sim_setup.h_adaptive_steps {
                                        div {
                                            key: "hadapt-{step.pass}",
                                            class: "field-value mono",
                                            {
                                                let delta_str = step.rel_stress_change.map_or_else(
                                                    || "--".to_string(),
                                                    |d| format!("{:.1}%", d * 100.0),
                                                );
                                                format!(
                                                    "{} | {:.1} | {} | {:.1} | {delta_str}",
                                                    step.pass + 1,
                                                    step.edge_mm,
                                                    step.dof_count,
                                                    step.max_von_mises_mpa
                                                )
                                            }
                                        }
                                    }
                                }
                            }
                            {sim_study_results_cards(&sim_setup)}
                            if sim_setup.total_reaction_n.is_none()
                                && sim_setup.last_fea_result.is_none()
                                && sim_setup.last_temperatures_c.is_empty()
                                && sim_setup.modal_frequencies_hz.is_empty()
                            {
                                div { class: "inspector-card sim-setup-card",
                                    span {
                                        class: "sim-mat-telemetry",
                                        "Run Study below to compute stress and reaction equilibrium."
                                    }
                                }
                            }
                            }
                        }
                    },
                    InspectorPanel::DesignStudy => rsx! {
                        DesignStudyPanel {}
                    },
                    InspectorPanel::RenderStudio => rsx! {
                        RenderStudioPanel {}
                    },
                    InspectorPanel::Ergonomics => rsx! {
                        ErgoPanel {}
                    },
                    InspectorPanel::PrintPreflight => rsx! {
                        PrintPreflightPanel {}
                    },
                    InspectorPanel::CamSetup => rsx! {
                        CamPanel {}
                    },
                    InspectorPanel::MotionSetup => rsx! {
                        MotionPanel {}
                    },
                    InspectorPanel::MoldTooling(report) => {
                        let pull_opts: [(&str, [f32; 3]); 3] = [
                            ("+Z", [0.0, 0.0, 1.0]),
                            ("+X", [1.0, 0.0, 0.0]),
                            ("+Y", [0.0, 1.0, 0.0]),
                        ];
                        rsx! {
                            div { class: "inspector-card",
                                div { class: "field-row",
                                    span { class: "field-label", "Pull Dir" }
                                    div { class: "segmented-control",
                                        for (label, dir) in pull_opts {
                                            button {
                                                key: "pull-{label}",
                                                class: if (pull_direction[0] - dir[0]).abs() < 0.05
                                                    && (pull_direction[1] - dir[1]).abs() < 0.05
                                                    && (pull_direction[2] - dir[2]).abs() < 0.05
                                                {
                                                    "seg-btn active"
                                                } else {
                                                    "seg-btn"
                                                },
                                                onclick: move |_| {
                                                    let mut app = state.write();
                                                    if let Err(err) = app.dispatch_human_action(&StudioAction::MoldSetPullDir {
                                                        dir: [f64::from(dir[0]), f64::from(dir[1]), f64::from(dir[2])],
                                                    }) {
                                                        app.toast = Some((true, format!("{err}")));
                                                    }
                                                    sync_bridge(&bridge.read(), &app);
                                                },
                                                "{label}"
                                            }
                                        }
                                    }
                                }
                                UnitExprInput {
                                    id: Some("mold.min_draft".to_owned()),
                                    label: "Min Draft".to_owned(),
                                    value: format!("{min_draft_deg:.1}"),
                                    unit: "deg".to_owned(),
                                    on_commit: move |raw: String| {
                                        let mut app = state.write();
                                        let normalized = raw.trim().replace('°', " deg");
                                        match app.eval_inline_expr(&normalized, Some(Dimension::ANGLE), Unit::Deg) {
                                            Ok(deg) if deg >= 0.0 => {
                                                if let Err(err) = app.dispatch_human_action(&StudioAction::MoldSetMinDraftDeg { deg }) {
                                                    app.toast = Some((true, format!("{err}")));
                                                }
                                                sync_bridge(&bridge.read(), &app);
                                            }
                                            Ok(_) => {
                                                app.toast = Some((true, "Min draft angle must be non-negative".to_owned()));
                                            }
                                            Err(err) => {
                                                app.toast = Some((true, format!("{err}")));
                                            }
                                        }
                                    },
                                }
                            }
                            div { class: "inspector-card",
                                div { class: "readout-row",
                                    span { class: "field-label", "Tooling" }
                                    span { class: "field-value mono", if report.tooling_ready { "READY" } else { "CHECK" } }
                                }
                                div { class: "readout-row",
                                    span { class: "field-label", "Core Area" }
                                    span { class: "field-value mono", "{report.core_area_mm2:.1} mm²" }
                                }
                                div { class: "readout-row",
                                    span { class: "field-label", "Cavity Area" }
                                    span { class: "field-value mono", "{report.cavity_area_mm2:.1} mm²" }
                                }
                                div { class: "readout-row",
                                    span { class: "field-label", "Marginal" }
                                    span { class: "field-value mono", "{report.marginal_draft_area_mm2:.1} mm²" }
                                }
                                div { class: "readout-row",
                                    span { class: "field-label", "Undercut" }
                                    span { class: "field-value mono", "{report.undercut_area_mm2:.1} mm²" }
                                }
                                div { class: "readout-row",
                                    span { class: "field-label", "Parting Loops" }
                                    span { class: "field-value mono", "{report.parting_lines.len()}" }
                                }
                            }
                        }
                    },
                    InspectorPanel::SurfaceKnit {
                        free_edges,
                        tolerance_mm,
                        thicken_mm,
                        open_body_count,
                    } => rsx! {
                        div { class: "inspector-card",
                            div { class: "readout-row",
                                span { class: "field-label", "Open Shells" }
                                span { class: "field-value mono", "{open_body_count}" }
                            }
                            div { class: "readout-row",
                                span { class: "field-label", "Free Edges" }
                                span { class: "field-value mono", "{free_edges}" }
                            }
                            UnitExprInput {
                                id: Some("surface_knit.tolerance".to_owned()),
                                label: "Heal Tol".to_owned(),
                                value: format!("{tolerance_mm:.4}"),
                                unit: "mm".to_owned(),
                                on_input: move |raw: String| {
                                    let mut app = state.write();
                                    if let Ok(v) = app.eval_inline_length_mm(&raw)
                                        && v > 0.0
                                        && let InspectorPanel::SurfaceKnit {
                                            ref mut tolerance_mm,
                                            ..
                                        } = app.inspector
                                    {
                                        *tolerance_mm = v;
                                    }
                                },
                                on_commit: move |raw: String| {
                                    let mut app = state.write();
                                    match app.eval_inline_length_mm(&raw) {
                                        Ok(v) if v > 0.0 => {
                                            if let InspectorPanel::SurfaceKnit {
                                                ref mut tolerance_mm,
                                                ..
                                            } = app.inspector
                                            {
                                                *tolerance_mm = v;
                                            }
                                        }
                                        Ok(_) => {
                                            app.toast = Some((true, "Heal tolerance must be positive".to_owned()));
                                        }
                                        Err(err) => {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                    }
                                },
                            }
                            UnitExprInput {
                                id: Some("surface_knit.thickness".to_owned()),
                                label: "Thickness".to_owned(),
                                value: format!("{thicken_mm:.2}"),
                                unit: "mm".to_owned(),
                                on_input: move |raw: String| {
                                    let mut app = state.write();
                                    if let Ok(v) = app.eval_inline_length_mm(&raw)
                                        && v > 0.0
                                        && let InspectorPanel::SurfaceKnit {
                                            ref mut thicken_mm,
                                            ..
                                        } = app.inspector
                                    {
                                        *thicken_mm = v;
                                    }
                                },
                                on_commit: move |raw: String| {
                                    let mut app = state.write();
                                    match app.eval_inline_length_mm(&raw) {
                                        Ok(v) if v > 0.0 => {
                                            if let InspectorPanel::SurfaceKnit {
                                                ref mut thicken_mm,
                                                ..
                                            } = app.inspector
                                            {
                                                *thicken_mm = v;
                                            }
                                        }
                                        Ok(_) => {
                                            app.toast = Some((true, "Thickness must be positive".to_owned()));
                                        }
                                        Err(err) => {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                    }
                                },
                            }
                            div { style: "display: flex; flex-direction: row; justify-content: flex-end; gap: 6px; margin-top: 6px;",
                                button {
                                    class: "secondary-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        if let Err(err) = app.dispatch_human_action(&StudioAction::SurfaceKnitApply {
                                            tolerance_mm: None,
                                        }) {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "Knit to Solid"
                                }
                                button {
                                    class: "primary-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        if let Err(err) = app.dispatch_human_action(&StudioAction::SurfaceThickenApply {
                                            thickness_mm: Some(thicken_mm),
                                        }) {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "Thicken"
                                }
                            }
                        }
                    },
                    InspectorPanel::ExplodedView => {
                        let active_body_idx = explode_draft_body_id
                            .and_then(|id| scene_bodies.iter().position(|(bid, _)| *bid == id))
                            .unwrap_or(0);
                        let active_body_id = scene_bodies.get(active_body_idx).map(|(id, _)| *id);
                        let part_options: Vec<SelectOption> = scene_bodies
                            .iter()
                            .map(|(bid, name)| SelectOption::new(bid.to_string(), name.clone()))
                            .collect();
                        let selected_part = active_body_id.map_or_else(String::new, |id| id.to_string());
                        let axis_pills = [
                            ("+X", "+X"),
                            ("−X", "-X"),
                            ("+Y", "+Y"),
                            ("−Y", "-Y"),
                            ("+Z", "+Z"),
                            ("−Z", "-Z"),
                        ];
                        rsx! {
                            div { class: "explode-actions",
                                button {
                                    class: "primary-btn explode-action-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        if let Err(err) = app.dispatch_human_action(&StudioAction::ExplodeAuto) {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "Auto Explode"
                                }
                                button {
                                    class: "secondary-btn explode-action-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        if let Err(err) = app.dispatch_human_action(&StudioAction::ExplodeCollapse) {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "Collapse"
                                }
                            }

                            div { class: "inspector-card",
                                NumericSlider {
                                    id: "explode.factor".to_owned(),
                                    label: "Explode".to_owned(),
                                    value: explode_factor * 100.0,
                                    min: 0.0,
                                    max: 100.0,
                                    step: 1.0,
                                    unit: "%",
                                    precision: Some(0),
                                    on_preview: move |v: f64| {
                                        let mut app = state.write();
                                        app.set_explode_factor((v / 100.0).clamp(0.0, 1.0));
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    on_commit: move |v: f64| {
                                        let mut app = state.write();
                                        app.set_explode_factor((v / 100.0).clamp(0.0, 1.0));
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                }
                            }

                            div { class: "inspector-card",
                                div { class: "explode-slider-header",
                                    span { class: "field-label", "Explode Steps" }
                                    span { class: "field-value mono", "{explode_steps.len()}" }
                                }
                                if explode_steps.is_empty() {
                                    div { class: "explode-hint",
                                        "Click Auto Explode or add a manual step below."
                                    }
                                } else {
                                    div { class: "explode-step-list",
                                        for (idx, step) in explode_steps.iter().enumerate() {
                                            {
                                                let step_id = step.id;
                                                let step_num = idx + 1;
                                                let step_label = step.label.clone();
                                                let axis_lbl = explode_axis_label(step.axis);
                                                let dist_mm = step.distance_mm;
                                                let is_sel = explode_selected_step == Some(step_id);
                                                rsx! {
                                                    div {
                                                        key: "explode-step-{step_id}",
                                                        class: if is_sel {
                                                            "explode-step-row selected"
                                                        } else {
                                                            "explode-step-row"
                                                        },
                                                        onclick: move |_| {
                                                            let mut app = state.write();
                                                            app.select_explode_step(step_id);
                                                            sync_bridge(&bridge.read(), &app);
                                                        },
                                                        div { class: "explode-step-top",
                                                            span {
                                                                class: "explode-step-name",
                                                                "Step {step_num} · {step_label}"
                                                            }
                                                            button {
                                                                class: "explode-step-del",
                                                                title: "Delete Step",
                                                                onclick: move |evt| {
                                                                    evt.stop_propagation();
                                                                    let mut app = state.write();
                                                                    app.delete_explode_step(step_id);
                                                                    sync_bridge(&bridge.read(), &app);
                                                                },
                                                                "×"
                                                            }
                                                        }
                                                        div { class: "explode-step-bottom",
                                                            span {
                                                                class: "explode-step-badge mono",
                                                                "{axis_lbl} · {dist_mm:.0} mm"
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            div { class: "inspector-card",
                                div { class: "explode-slider-header",
                                    span { class: "field-label", "Manual Step" }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "Part" }
                                    PopoverSelect {
                                        id: "explode.part".to_owned(),
                                        label: String::new(),
                                        options: part_options,
                                        selected: selected_part,
                                        placeholder: "None".to_owned(),
                                        disabled: scene_bodies.is_empty(),
                                        compact: true,
                                        preferred_width: Some(180.0),
                                        on_select: move |val: String| {
                                            if let Ok(bid) = val.parse::<u64>() {
                                                let mut app = state.write();
                                                app.select_explode_body(bid);
                                                sync_bridge(&bridge.read(), &app);
                                            }
                                        },
                                    }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "Axis" }
                                    div { class: "segmented-control",
                                        for (axis_label, axis_opt) in axis_pills {
                                            button {
                                                key: "explode-axis-{axis_opt}",
                                                class: if explode_draft_axis == axis_opt {
                                                    "seg-btn active"
                                                } else {
                                                    "seg-btn"
                                                },
                                                onclick: move |_| {
                                                    state.write().explode_draft_axis = axis_opt.to_string();
                                                },
                                                "{axis_label}"
                                            }
                                        }
                                    }
                                }
                                UnitExprInput {
                                    id: Some("explode.distance".to_owned()),
                                    label: "Dist".to_owned(),
                                    value: strip_matching_unit_suffix(&explode_draft_distance_text, "mm"),
                                    unit: "mm".to_owned(),
                                    on_input: move |raw: String| {
                                        let mut app = state.write();
                                        if let Ok(v) = app.eval_inline_length_mm(&raw)
                                            && v >= 0.0
                                        {
                                            app.explode_draft_distance_mm = v;
                                        }
                                        app.explode_draft_distance_text = raw;
                                    },
                                    on_commit: move |raw: String| {
                                        let mut app = state.write();
                                        app.explode_draft_distance_text = raw.clone();
                                        match app.eval_inline_length_mm(&raw) {
                                            Ok(v) if v >= 0.0 => {
                                                app.explode_draft_distance_mm = v;
                                                if let Some(bid) = active_body_id {
                                                    let axis =
                                                        explode_axis_from_label(&app.explode_draft_axis);
                                                    app.add_or_update_explode_step(bid, axis, v);
                                                    sync_bridge(&bridge.read(), &app);
                                                }
                                            }
                                            Ok(_) => {
                                                app.toast = Some((
                                                    true,
                                                    "Enter a non-negative distance in mm".to_string(),
                                                ));
                                            }
                                            Err(err) => {
                                                app.toast = Some((true, format!("{err}")));
                                            }
                                        }
                                    },
                                }
                                div { class: "explode-actions",
                                    button {
                                        class: "primary-btn explode-action-btn",
                                        onclick: move |_| {
                                            if let Some(bid) = active_body_id {
                                                let mut app = state.write();
                                                let raw = app.explode_draft_distance_text.clone();
                                                match app.eval_inline_length_mm(&raw) {
                                                    Ok(dist) if dist >= 0.0 => {
                                                        let axis =
                                                            explode_axis_from_label(&app.explode_draft_axis);
                                                        app.add_or_update_explode_step(bid, axis, dist);
                                                        sync_bridge(&bridge.read(), &app);
                                                    }
                                                    Ok(_) | Err(_) => {
                                                        app.toast = Some((
                                                            true,
                                                            "Enter a non-negative distance in mm"
                                                                .to_string(),
                                                        ));
                                                    }
                                                }
                                            }
                                        },
                                        "Apply Step"
                                    }
                                }
                                div { class: "explode-hint",
                                    "Or drag the 3D gizmo on any selected part"
                                }
                            }
                        }
                    },
                    InspectorPanel::ToolSetup(ts) => {
                        let is_tool_hole_custom = ts.kind == ToolSetupKind::Hole
                            && ts.hole_standard.eq_ignore_ascii_case("Custom");
                        let primary_spec: Option<(&str, &str)> = match ts.kind {
                            ToolSetupKind::LinearPattern | ToolSetupKind::CircularPattern => {
                                Some(("Count", ""))
                            }
                            ToolSetupKind::Hole if is_tool_hole_custom => Some(("Diameter", "mm")),
                            ToolSetupKind::AddBox | ToolSetupKind::SheetBaseFlange => {
                                Some(("Width", "mm"))
                            }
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
                                match ts.mode.trim().to_ascii_lowercase().replace([' ', '_'], "").as_str() {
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
                            ToolSetupKind::SheetEdgeFlange | ToolSetupKind::SheetHem => {
                                Some(("Length", "mm"))
                            }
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
                            ToolSetupKind::AddBox | ToolSetupKind::SheetBaseFlange => {
                                Some(("Depth", "mm"))
                            }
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
                            ToolSetupKind::SheetHem
                                if ts.sheet_hem_kind.eq_ignore_ascii_case("Teardrop") =>
                            {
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
                            ToolSetupKind::SheetEdgeFlange
                            | ToolSetupKind::SheetHem
                            | ToolSetupKind::SheetJog => &["right", "left", "front", "back"],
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
                    InspectorPanel::AssemblyBom => {
                        let bom_kind_opts = vec![
                            plain_opt("Engineering (eBOM)"),
                            plain_opt("Manufacturing (mBOM)"),
                        ];
                        let cur_bom_label = match assembly_bom_kind {
                            BomKind::Engineering => "Engineering (eBOM)".to_string(),
                            BomKind::Manufacturing => "Manufacturing (mBOM)".to_string(),
                        };
                        let bom_cols = vec![
                            GridColumnSpec {
                                key: "item".to_owned(),
                                title: "#".to_owned(),
                                width_px: 26.0,
                                editable: false,
                                numeric: true,
                            },
                            GridColumnSpec {
                                key: "pn".to_owned(),
                                title: "Part No".to_owned(),
                                width_px: 88.0,
                                editable: false,
                                numeric: false,
                            },
                            GridColumnSpec {
                                key: "qty".to_owned(),
                                title: "Qty".to_owned(),
                                width_px: 34.0,
                                editable: false,
                                numeric: true,
                            },
                            GridColumnSpec {
                                key: "mass".to_owned(),
                                title: "Mass (kg)".to_owned(),
                                width_px: 64.0,
                                editable: false,
                                numeric: true,
                            },
                        ];
                        let bom_rows: Vec<GridRowData> = assembly_last_bom
                            .as_ref()
                            .map(|b| {
                                b.lines
                                    .iter()
                                    .map(|l| GridRowData {
                                        id: l.part_number.clone(),
                                        cells: vec![
                                            l.item_no.to_string(),
                                            l.part_number.clone(),
                                            l.qty.to_string(),
                                            format!("{:.3}", l.total_mass_kg),
                                        ],
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        let line_count = bom_rows.len();
                        let total_mass = assembly_last_bom
                            .as_ref()
                            .map_or(0.0, |b| b.total_mass_kg);
                        let grid_h = ((line_count.min(10) as f32) * 24.0).max(56.0);
                        rsx! {
                            div { class: "inspector-card",
                                PopoverSelect {
                                    id: "assembly.bom.kind".to_owned(),
                                    label: "BOM View".to_owned(),
                                    options: bom_kind_opts,
                                    selected: cur_bom_label,
                                    compact: true,
                                    preferred_width: Some(220.0),
                                    on_select: move |val: String| {
                                        let mut app = state.write();
                                        app.assembly_bom_kind = if val.contains("mBOM") {
                                            BomKind::Manufacturing
                                        } else {
                                            BomKind::Engineering
                                        };
                                        let _ = app.refresh_assembly_bom();
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                }
                                div { class: "readout-row",
                                    span { class: "readout-label", "Line Items" }
                                    span { class: "readout-value mono", "{line_count}" }
                                }
                                div { class: "readout-row",
                                    span { class: "readout-label", "Total Mass" }
                                    span { class: "readout-value mono", "{total_mass:.3} kg" }
                                }
                                if !bom_rows.is_empty() {
                                    VirtualDataGrid {
                                        id: "assembly.bom.grid".to_owned(),
                                        columns: bom_cols,
                                        rows: bom_rows,
                                        row_height_px: 24.0,
                                        viewport_height_px: grid_h,
                                        on_cell_edit: move |_| {},
                                    }
                                }
                                div { style: "display: flex; justify-content: flex-end; margin-top: 8px;",
                                    button {
                                        class: "primary-btn",
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            let _ = app.refresh_assembly_bom();
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                        "Refresh BOM"
                                    }
                                }
                            }
                        }
                    }
                    InspectorPanel::AssemblyInterference => {
                        let cols = vec![
                            GridColumnSpec {
                                key: "kind".to_owned(),
                                title: "Type".to_owned(),
                                width_px: 64.0,
                                editable: false,
                                numeric: false,
                            },
                            GridColumnSpec {
                                key: "pair".to_owned(),
                                title: "Pair".to_owned(),
                                width_px: 88.0,
                                editable: false,
                                numeric: false,
                            },
                            GridColumnSpec {
                                key: "metric".to_owned(),
                                title: "Metric".to_owned(),
                                width_px: 68.0,
                                editable: false,
                                numeric: true,
                            },
                        ];
                        let mut rows: Vec<GridRowData> = Vec::new();
                        let (hits, clearances, pairs) = assembly_last_interference
                            .as_ref()
                            .map_or((0, 0, 0), |r| {
                                (
                                    r.interferences.len(),
                                    r.clearance_violations.len(),
                                    r.broad_phase_pairs,
                                )
                            });
                        if let Some(ref rep) = assembly_last_interference {
                            for hit in &rep.interferences {
                                rows.push(GridRowData {
                                    id: format!("int-{}-{}", hit.instance_a.0, hit.instance_b.0),
                                    cells: vec![
                                        "Clash".to_string(),
                                        format!("#{}↔#{}", hit.instance_a.0, hit.instance_b.0),
                                        format!("{:.2} mm³", hit.overlap_volume_mm3),
                                    ],
                                });
                            }
                            for cv in &rep.clearance_violations {
                                rows.push(GridRowData {
                                    id: format!("clr-{}-{}", cv.instance_a.0, cv.instance_b.0),
                                    cells: vec![
                                        "Clearance".to_string(),
                                        format!("#{}↔#{}", cv.instance_a.0, cv.instance_b.0),
                                        format!("{:.2} mm", cv.min_distance_mm),
                                    ],
                                });
                            }
                        }
                        let grid_h = ((rows.len().min(10) as f32) * 24.0).max(56.0);
                        rsx! {
                            div { class: "inspector-card",
                                div { class: "readout-row",
                                    span { class: "readout-label", "Broad-Phase Pairs" }
                                    span { class: "readout-value mono", "{pairs}" }
                                }
                                div { class: "readout-row",
                                    span { class: "readout-label", "Interference Hits" }
                                    span { class: "readout-value mono", "{hits}" }
                                }
                                div { class: "readout-row",
                                    span { class: "readout-label", "Clearance Violations" }
                                    span { class: "readout-value mono", "{clearances}" }
                                }
                                if !rows.is_empty() {
                                    VirtualDataGrid {
                                        id: "assembly.interference.grid".to_owned(),
                                        columns: cols,
                                        rows: rows,
                                        row_height_px: 24.0,
                                        viewport_height_px: grid_h,
                                        on_cell_edit: move |_| {},
                                    }
                                }
                                div { style: "display: flex; justify-content: flex-end; margin-top: 8px;",
                                    button {
                                        class: "primary-btn",
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            let _ = app.assembly_check_interference();
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                        "Re-check"
                                    }
                                }
                            }
                        }
                    }
                    InspectorPanel::DrawingSetup => {
                        let active_cfg = paper_sheets
                            .get(active_sheet_index)
                            .cloned()
                            .unwrap_or_else(|| DrawingSheetConfig::with_name("Sheet 1"));
                        let size_opts = vec![
                            plain_opt("A4"),
                            plain_opt("A3"),
                            plain_opt("A2"),
                            plain_opt("A1"),
                        ];
                        let std_opts = vec![
                            plain_opt("ASME Third-Angle"),
                            plain_opt("ISO First-Angle"),
                        ];
                        let cur_std = match active_cfg.projection_standard {
                            ProjectionStandard::AsmeThirdAngle => "ASME Third-Angle".to_string(),
                            ProjectionStandard::IsoFirstAngle => "ISO First-Angle".to_string(),
                        };
                        let scale_str = format!("{:.2}", active_cfg.scale);
                        rsx! {
                            div { class: "inspector-card",
                                div { class: "readout-row",
                                    span { class: "readout-label", "Active Sheet" }
                                    span { class: "readout-value", "{active_cfg.name} · {drawing_setup_tab}" }
                                }
                                PopoverSelect {
                                    id: "drawing.sheet_size".to_owned(),
                                    label: "Paper Size".to_owned(),
                                    options: size_opts,
                                    selected: active_cfg.size_label().to_string(),
                                    compact: true,
                                    preferred_width: Some(220.0),
                                    on_select: move |sz: String| {
                                        let mut app = state.write();
                                        let idx = app.active_sheet_index;
                                        if let Some(sheet) = app.paper_sheets.get_mut(idx) {
                                            sheet.size = match sz.as_str() {
                                                "A4" => SheetSize::A4,
                                                "A2" => SheetSize::A2,
                                                "A1" => SheetSize::A1,
                                                _ => SheetSize::A3,
                                            };
                                            sheet.invalidate_cache();
                                        }
                                        let _ = app.rebuild_active_drawing_sheet();
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                }
                                PopoverSelect {
                                    id: "drawing.projection_standard".to_owned(),
                                    label: "Standard".to_owned(),
                                    options: std_opts,
                                    selected: cur_std,
                                    compact: true,
                                    preferred_width: Some(220.0),
                                    on_select: move |std_lbl: String| {
                                        let mut app = state.write();
                                        let idx = app.active_sheet_index;
                                        if let Some(sheet) = app.paper_sheets.get_mut(idx) {
                                            sheet.projection_standard = if std_lbl.contains("First-Angle") {
                                                ProjectionStandard::IsoFirstAngle
                                            } else {
                                                ProjectionStandard::AsmeThirdAngle
                                            };
                                            sheet.invalidate_cache();
                                        }
                                        let _ = app.rebuild_active_drawing_sheet();
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                }
                                UnitExprInput {
                                    id: Some("drawing.scale".to_owned()),
                                    label: "Scale".to_owned(),
                                    value: scale_str,
                                    unit: String::new(),
                                    on_input: move |raw: String| {
                                        let parsed = {
                                            let app = state.read();
                                            parse_drawing_scale_expr(&app, &raw)
                                        };
                                        if let Some(scale) = parsed {
                                            let mut app = state.write();
                                            let idx = app.active_sheet_index;
                                            if let Some(sheet) = app.paper_sheets.get_mut(idx) {
                                                sheet.scale = scale;
                                                sheet.invalidate_cache();
                                            }
                                        }
                                    },
                                    on_commit: move |raw: String| {
                                        let mut app = state.write();
                                        if let Some(scale) = parse_drawing_scale_expr(&app, &raw) {
                                            let idx = app.active_sheet_index;
                                            if let Some(sheet) = app.paper_sheets.get_mut(idx) {
                                                sheet.scale = scale;
                                                sheet.invalidate_cache();
                                            }
                                            let _ = app.rebuild_active_drawing_sheet();
                                            sync_bridge(&bridge.read(), &app);
                                        }
                                    },
                                }
                                div { class: "checkbox-group",
                                    button {
                                        id: "drawing.include_section",
                                        class: "checkbox-row",
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            let idx = app.active_sheet_index;
                                            if let Some(sheet) = app.paper_sheets.get_mut(idx) {
                                                sheet.include_section = !sheet.include_section;
                                                sheet.invalidate_cache();
                                            }
                                            let _ = app.rebuild_active_drawing_sheet();
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                        span {
                                            class: if active_cfg.include_section { "checkbox-box checked" } else { "checkbox-box" },
                                            if active_cfg.include_section { "✓" }
                                        }
                                        span { class: "checkbox-label", "Section View (A-A)" }
                                    }
                                    button {
                                        id: "drawing.include_dims",
                                        class: "checkbox-row",
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            let idx = app.active_sheet_index;
                                            if let Some(sheet) = app.paper_sheets.get_mut(idx) {
                                                sheet.include_dims = !sheet.include_dims;
                                                sheet.invalidate_cache();
                                            }
                                            let _ = app.rebuild_active_drawing_sheet();
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                        span {
                                            class: if active_cfg.include_dims { "checkbox-box checked" } else { "checkbox-box" },
                                            if active_cfg.include_dims { "✓" }
                                        }
                                        span { class: "checkbox-label", "Auto Dimensions" }
                                    }
                                    button {
                                        id: "drawing.show_title_block",
                                        class: "checkbox-row",
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            let idx = app.active_sheet_index;
                                            if let Some(sheet) = app.paper_sheets.get_mut(idx) {
                                                sheet.show_title_block = !sheet.show_title_block;
                                                sheet.invalidate_cache();
                                            }
                                            let _ = app.rebuild_active_drawing_sheet();
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                        span {
                                            class: if active_cfg.show_title_block { "checkbox-box checked" } else { "checkbox-box" },
                                            if active_cfg.show_title_block { "✓" }
                                        }
                                        span { class: "checkbox-label", "Title Block" }
                                    }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "Title" }
                                    input {
                                        id: "drawing.title_block.title",
                                        class: "field-input",
                                        r#type: "text",
                                        value: "{active_cfg.title_block.title}",
                                        onfocus: move |_| { state.write().text_input_focused = true; },
                                        onblur: move |_| { state.write().text_input_focused = false; },
                                        oninput: move |evt: FormEvent| {
                                            let mut app = state.write();
                                            let idx = app.active_sheet_index;
                                            if let Some(sheet) = app.paper_sheets.get_mut(idx) {
                                                sheet.title_block.title = evt.value();
                                                sheet.invalidate_cache();
                                            }
                                        },
                                    }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "Part No" }
                                    input {
                                        id: "drawing.title_block.part_number",
                                        class: "field-input",
                                        r#type: "text",
                                        value: "{active_cfg.title_block.part_number}",
                                        onfocus: move |_| { state.write().text_input_focused = true; },
                                        onblur: move |_| { state.write().text_input_focused = false; },
                                        oninput: move |evt: FormEvent| {
                                            let mut app = state.write();
                                            let idx = app.active_sheet_index;
                                            if let Some(sheet) = app.paper_sheets.get_mut(idx) {
                                                sheet.title_block.part_number = evt.value();
                                                sheet.invalidate_cache();
                                            }
                                        },
                                    }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "Material" }
                                    input {
                                        id: "drawing.title_block.material",
                                        class: "field-input",
                                        r#type: "text",
                                        value: "{active_cfg.title_block.material}",
                                        onfocus: move |_| { state.write().text_input_focused = true; },
                                        onblur: move |_| { state.write().text_input_focused = false; },
                                        oninput: move |evt: FormEvent| {
                                            let mut app = state.write();
                                            let idx = app.active_sheet_index;
                                            if let Some(sheet) = app.paper_sheets.get_mut(idx) {
                                                sheet.title_block.material = evt.value();
                                                sheet.invalidate_cache();
                                            }
                                        },
                                    }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "Rev" }
                                    input {
                                        id: "drawing.title_block.rev",
                                        class: "field-input",
                                        r#type: "text",
                                        value: "{active_cfg.revision}",
                                        onfocus: move |_| { state.write().text_input_focused = true; },
                                        onblur: move |_| { state.write().text_input_focused = false; },
                                        oninput: move |evt: FormEvent| {
                                            let mut app = state.write();
                                            let idx = app.active_sheet_index;
                                            if let Some(sheet) = app.paper_sheets.get_mut(idx) {
                                                sheet.revision = evt.value();
                                                sheet.invalidate_cache();
                                            }
                                        },
                                    }
                                }
                                div { style: "display: flex; justify-content: flex-end; margin-top: 8px;",
                                    button {
                                        id: "drawing.update_sheet",
                                        class: "primary-btn",
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            let _ = app.rebuild_active_drawing_sheet();
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                        "Update Sheet"
                                    }
                                }
                            }
                        }
                    }
                    InspectorPanel::Hidden | InspectorPanel::ExportModal { .. } => rsx! {},
                }
            }
            if is_sim_setup {
                div { class: "inspector-footer sim-footer-bar",
                    button {
                        id: "sim.mesh",
                        class: "secondary-btn",
                        disabled: sim_is_solving,
                        onmounted: move |evt| {
                            register_mounted_node(
                                mounted_nodes,
                                state,
                                "sim.mesh",
                                evt.data(),
                            );
                        },
                        onclick: move |_| {
                            dispatch_sim_mesh(state, bridge);
                        },
                        "Mesh"
                    }
                    if sim_is_solving {
                        button {
                            class: "secondary-btn",
                            onclick: move |_| {
                                let mut app = state.write();
                                app.cancel_active_fea();
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Cancel"
                        }
                    } else {
                        button {
                            id: "sim.run_study",
                            class: "primary-btn",
                            onmounted: move |evt| {
                                register_mounted_node(
                                    mounted_nodes,
                                    state,
                                    "sim.run_study",
                                    evt.data(),
                                );
                            },
                            onclick: move |_| {
                                dispatch_fea_study(state, bridge);
                            },
                            "Run Study"
                        }
                    }
                }
            }
        }
    }
}

fn format_compact_scalar(v: f64) -> String {
    let cleaned = if v.abs() < 1e-6 { 0.0 } else { v };
    if (cleaned - cleaned.round()).abs() < 0.05 {
        let r = cleaned.round();
        let r_clean = if r.abs() < 0.5 { 0.0 } else { r };
        format!("{r_clean:.0}")
    } else {
        format!("{cleaned:.1}")
    }
}

fn format_compact_vec3(v: [f64; 3]) -> String {
    format!(
        "{}, {}, {}",
        format_compact_scalar(v[0]),
        format_compact_scalar(v[1]),
        format_compact_scalar(v[2]),
    )
}

/// Dispatches tetrahedral FEA meshing asynchronously on `shared_axp_tokio_rt()` so the
/// Dioxus UI thread remains responsive.
#[cfg(not(target_arch = "wasm32"))]
fn dispatch_sim_mesh(mut state: Signal<StudioState>, bridge: CopyValue<SharedViewportBridge>) {
    let (input, stamp) = {
        let mut app = state.write();
        if app.sim_setup.is_solving {
            return;
        }
        match app.prepare_sim_mesh_input() {
            Ok(pair) => {
                sync_bridge(&bridge.read(), &app);
                pair
            }
            Err(err) => {
                app.toast = Some((true, format!("{err}")));
                sync_bridge(&bridge.read(), &app);
                return;
            }
        }
    };

    let rt = match crate::state::shared_axp_tokio_rt() {
        Ok(rt) => rt,
        Err(err) => {
            let mut app = state.write();
            let _ = app.fail_fea_job_if_active(stamp, &format!("{err}"));
            sync_bridge(&bridge.read(), &app);
            return;
        }
    };

    let (tx, rx) = tokio::sync::oneshot::channel();
    rt.spawn_blocking(move || {
        let _ = tx.send(crate::state::execute_sim_mesh(input));
    });

    dioxus_native::prelude::spawn(async move {
        let res = rx.await;
        let mut app = state.write();
        match res {
            Ok(Ok(output)) => {
                if let Err(err) = app.try_apply_sim_mesh_output(output, stamp) {
                    let _ = app.fail_fea_job_if_active(stamp, &format!("{err}"));
                }
            }
            Ok(Err(err)) => {
                let _ = app.fail_fea_job_if_active(stamp, &format!("{err}"));
            }
            Err(_) => {
                let _ =
                    app.fail_fea_job_if_active(stamp, "tet mesh worker terminated unexpectedly");
            }
        }
        sync_bridge(&bridge.read(), &app);
    });
}

#[cfg(target_arch = "wasm32")]
fn dispatch_sim_mesh(mut state: Signal<StudioState>, bridge: CopyValue<SharedViewportBridge>) {
    let mut app = state.write();
    if let Err(err) = app.dispatch_human_action(&StudioAction::SimGenerateMesh) {
        app.toast = Some((true, format!("{err}")));
    }
    sync_bridge(&bridge.read(), &app);
}

/// Dispatches an FP64 structural FEA study asynchronously on the shared Tokio blocking pool
/// with live atomic cancellation so the Dioxus UI thread never freezes.
#[cfg(not(target_arch = "wasm32"))]
fn dispatch_fea_study(mut state: Signal<StudioState>, bridge: CopyValue<SharedViewportBridge>) {
    let cancel = Arc::new(AtomicBool::new(false));
    let (input, stamp) = {
        let mut app = state.write();
        if app.sim_setup.is_solving {
            return;
        }
        match app.prepare_fea_solve_input_stamped(Some(cancel)) {
            Ok(pair) => {
                sync_bridge(&bridge.read(), &app);
                pair
            }
            Err(err) => {
                app.toast = Some((true, format!("{err}")));
                sync_bridge(&bridge.read(), &app);
                return;
            }
        }
    };

    let rt = match crate::state::shared_axp_tokio_rt() {
        Ok(rt) => rt,
        Err(err) => {
            let mut app = state.write();
            let _ = app.fail_fea_job_if_active(stamp, &format!("{err}"));
            sync_bridge(&bridge.read(), &app);
            return;
        }
    };

    let (tx, rx) = tokio::sync::oneshot::channel();
    rt.spawn_blocking(move || {
        let _ = tx.send(crate::state::execute_fea_solve(input));
    });

    dioxus_native::prelude::spawn(async move {
        let res = rx.await;
        let mut app = state.write();
        match res {
            Ok(Ok(output)) => {
                if let Err(err) = app.try_apply_fea_solve_output(output, stamp) {
                    let _ = app.fail_fea_job_if_active(stamp, &format!("{err}"));
                }
            }
            Ok(Err(err)) => {
                let _ = app.fail_fea_job_if_active(stamp, &format!("{err}"));
            }
            Err(_) => {
                let _ = app.fail_fea_job_if_active(stamp, "FEA worker terminated unexpectedly");
            }
        }
        sync_bridge(&bridge.read(), &app);
    });
}

#[cfg(target_arch = "wasm32")]
fn dispatch_fea_study(mut state: Signal<StudioState>, bridge: CopyValue<SharedViewportBridge>) {
    let mut app = state.write();
    if let Err(err) = app.run_live_fea() {
        app.toast = Some((true, format!("{err}")));
    }
    sync_bridge(&bridge.read(), &app);
}

fn sim_target_kind_label(target: &SimTargetRegion) -> &'static str {
    match target {
        SimTargetRegion::Faces(_) => "Face(s)",
        SimTargetRegion::CircularPatch { .. } => "Circular Patch (ØD)",
        SimTargetRegion::RectPatch { .. } => "Rect Patch (W×H)",
        SimTargetRegion::Point { .. } => "Point [x,y,z]",
        SimTargetRegion::AllBodies => "All Bodies",
    }
}

fn ensure_active_support_mut(app: &mut StudioState) -> &mut SimSupportItem {
    app.sim_setup.reconcile_legacy_sync();
    if app.sim_setup.supports.is_empty() {
        let id = app.sim_setup.next_support_id();
        app.sim_setup.supports.push(SimSupportItem {
            id,
            name: format!("Support {id}"),
            ..SimSupportItem::default()
        });
        app.sim_setup.active_support_idx = 0;
    }
    let idx = app
        .sim_setup
        .active_support_idx
        .min(app.sim_setup.supports.len() - 1);
    &mut app.sim_setup.supports[idx]
}

fn ensure_active_load_mut(app: &mut StudioState) -> &mut SimLoadItem {
    app.sim_setup.reconcile_legacy_sync();
    if app.sim_setup.loads.is_empty() {
        let id = app.sim_setup.next_load_id();
        app.sim_setup.loads.push(SimLoadItem {
            id,
            name: format!("Load {id}"),
            ..SimLoadItem::default()
        });
        app.sim_setup.active_load_idx = 0;
    }
    let idx = app
        .sim_setup
        .active_load_idx
        .min(app.sim_setup.loads.len() - 1);
    &mut app.sim_setup.loads[idx]
}

fn default_load_face_and_center(app: &StudioState) -> (String, [f64; 3]) {
    let (bmin, bmax) = app
        .scene
        .bounding_box()
        .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
    let center = [
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        bmax[2],
    ];
    let face = if !app.sim_setup.load_set.trim().is_empty() {
        app.sim_setup.load_set.clone()
    } else {
        "Z-max".to_owned()
    };
    (face, center)
}

fn commit_sim_item_edit(app: &mut StudioState, bridge: &CopyValue<SharedViewportBridge>) {
    app.sim_setup.sync_items_to_legacy();
    app.update_sim_overlay_arrows();
    app.bump_sketch_revision();
    sync_bridge(&bridge.read(), app);
}

fn ensure_active_thermal_bc_mut(app: &mut StudioState) -> &mut SimThermalBcItem {
    if app.sim_setup.thermal_bcs.is_empty() {
        let id = app.sim_setup.next_thermal_bc_id();
        app.sim_setup.thermal_bcs.push(SimThermalBcItem {
            id,
            name: format!("Thermal BC {id}"),
            ..SimThermalBcItem::default()
        });
        app.sim_setup.active_thermal_bc_idx = 0;
    }
    let idx = app
        .sim_setup
        .active_thermal_bc_idx
        .min(app.sim_setup.thermal_bcs.len() - 1);
    &mut app.sim_setup.thermal_bcs[idx]
}

fn ensure_active_contact_mut(app: &mut StudioState) -> &mut SimContactItem {
    if app.sim_setup.contacts.is_empty() {
        let id = app.sim_setup.next_contact_id();
        app.sim_setup.contacts.push(SimContactItem {
            id,
            name: format!("Contact {id}"),
            ..SimContactItem::default()
        });
        app.sim_setup.active_contact_idx = 0;
    }
    let idx = app
        .sim_setup
        .active_contact_idx
        .min(app.sim_setup.contacts.len() - 1);
    &mut app.sim_setup.contacts[idx]
}

fn ensure_active_bolt_mut(app: &mut StudioState) -> &mut SimBoltPreloadItem {
    if app.sim_setup.bolt_preloads.is_empty() {
        let id = app.sim_setup.next_bolt_id();
        app.sim_setup.bolt_preloads.push(SimBoltPreloadItem {
            id,
            name: format!("Bolt {id}"),
            ..SimBoltPreloadItem::default()
        });
        app.sim_setup.active_bolt_idx = 0;
    }
    let idx = app
        .sim_setup
        .active_bolt_idx
        .min(app.sim_setup.bolt_preloads.len() - 1);
    &mut app.sim_setup.bolt_preloads[idx]
}

fn sim_thermal_section(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    sim_setup: &crate::state::SimSetupState,
    active_sim_collector: Option<SimCollectorTarget>,
) -> Element {
    let kind_options: Vec<SelectOption> = SimThermalBcKind::ALL
        .iter()
        .map(|k| {
            SelectOption::new(k.label(), k.label())
                .with_semantic_id(format!("sim.thermal_bc.{}", k.slug()))
        })
        .collect();
    let active_idx = if sim_setup.thermal_bcs.is_empty() {
        0
    } else {
        sim_setup
            .active_thermal_bc_idx
            .min(sim_setup.thermal_bcs.len() - 1)
    };
    let active_bc = sim_setup.thermal_bcs.get(active_idx).cloned();
    let active_kind = active_bc
        .as_ref()
        .map_or(SimThermalBcKind::FixedTemp, |b| b.kind);
    let active_face = active_bc
        .as_ref()
        .map_or_else(String::new, |b| b.target.primary_label());

    rsx! {
        div { class: "sim-section-head",
            span { "Thermal BCs" }
            button {
                id: "sim.thermal.add",
                class: "sim-mini-btn",
                onclick: move |_| {
                    let mut app = state.write();
                    let id = app.sim_setup.next_thermal_bc_id();
                    app.sim_setup.thermal_bcs.push(SimThermalBcItem {
                        id,
                        name: format!("Thermal BC {id}"),
                        ..SimThermalBcItem::default()
                    });
                    app.sim_setup.active_thermal_bc_idx = app.sim_setup.thermal_bcs.len() - 1;
                    app.active_sim_collector = Some(SimCollectorTarget::ThermalBc);
                    commit_sim_item_edit(&mut app, &bridge);
                },
                "+ Add Thermal BC"
            }
        }
        if !sim_setup.thermal_bcs.is_empty() {
            div { class: "sim-item-list",
                for (idx, tbc) in sim_setup.thermal_bcs.iter().enumerate() {
                    {
                        let tgt = tbc.target.primary_label();
                        let summary = if tgt.is_empty() {
                            format!("{}. {} (pick face)", idx + 1, tbc.kind.label())
                        } else {
                            format!("{}. {} · {tgt}", idx + 1, tbc.kind.label())
                        };
                        rsx! {
                            div {
                                key: "tbc-row-{tbc.id}",
                                class: if idx == active_idx { "sim-list-row active" } else { "sim-list-row" },
                                onclick: move |_| {
                                    let mut app = state.write();
                                    app.sim_setup.active_thermal_bc_idx = idx;
                                    sync_bridge(&bridge.read(), &app);
                                },
                                span { class: "sim-list-row-label", "{summary}" }
                                button {
                                    class: "collector-chip-remove",
                                    onclick: move |evt| {
                                        evt.stop_propagation();
                                        let mut app = state.write();
                                        if idx < app.sim_setup.thermal_bcs.len() {
                                            app.sim_setup.thermal_bcs.remove(idx);
                                            if app.sim_setup.active_thermal_bc_idx >= app.sim_setup.thermal_bcs.len() {
                                                app.sim_setup.active_thermal_bc_idx = app.sim_setup.thermal_bcs.len().saturating_sub(1);
                                            }
                                            commit_sim_item_edit(&mut app, &bridge);
                                        }
                                    },
                                    "×"
                                }
                            }
                        }
                    }
                }
            }
        }
        PopoverSelect {
            id: "sim.thermal.kind".to_owned(),
            label: "Thermal Type".to_owned(),
            options: kind_options,
            selected: active_kind.label().to_owned(),
            compact: true,
            preferred_width: Some(220.0),
            on_select: move |label: String| {
                if let Some(kind) = SimThermalBcKind::ALL.into_iter().find(|k| k.label() == label) {
                    let mut app = state.write();
                    ensure_active_thermal_bc_mut(&mut app).kind = kind;
                    commit_sim_item_edit(&mut app, &bridge);
                }
            },
        }
        div {
            id: "sim.thermal_set",
            class: if active_sim_collector == Some(SimCollectorTarget::ThermalBc) {
                "collector-row active"
            } else {
                "collector-row"
            },
            onclick: move |_| {
                let mut app = state.write();
                if app.active_sim_collector == Some(SimCollectorTarget::ThermalBc) {
                    app.active_sim_collector = None;
                } else {
                    app.active_sim_collector = Some(SimCollectorTarget::ThermalBc);
                    app.toast = Some((false, "Click a 3D face for Thermal BC".to_owned()));
                }
            },
            span { class: "field-label", "Thermal Face" }
            div { class: "collector-chips",
                if active_face.trim().is_empty() {
                    span { class: "collector-placeholder", "Click face in viewport..." }
                } else {
                    span { class: "collector-chip", span { "{active_face}" } }
                }
            }
        }
        match active_kind {
            SimThermalBcKind::FixedTemp => {
                let temp_c = active_bc.as_ref().map_or(65.0, |b| b.temperature_c);
                rsx! {
                    UnitExprInput {
                        key: "therm-temp-{active_idx}",
                        label: "Temp T".to_owned(),
                        value: format!("{temp_c:.1}"),
                        unit: "dC".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::TEMPERATURE), Unit::DeltaCelsius) {
                                ensure_active_thermal_bc_mut(&mut app).temperature_c = v;
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                }
            }
            SimThermalBcKind::HeatFlux => {
                let flux = active_bc.as_ref().map_or(5000.0, |b| b.heat_flux_w_m2);
                rsx! {
                    UnitExprInput {
                        key: "therm-flux-{active_idx}",
                        label: "Heat Flux".to_owned(),
                        value: format!("{flux:.0}"),
                        unit: "W/m²".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless) {
                                ensure_active_thermal_bc_mut(&mut app).heat_flux_w_m2 = v;
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                }
            }
            SimThermalBcKind::Convection => {
                let h_val = active_bc.as_ref().map_or(25.0, |b| b.convection_h_w_m2k);
                let t_amb = active_bc.as_ref().map_or(20.0, |b| b.temperature_c);
                rsx! {
                    UnitExprInput {
                        key: "therm-h-{active_idx}",
                        label: "Film h".to_owned(),
                        value: format!("{h_val:.1}"),
                        unit: "W/m²K".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless) && v >= 0.0 {
                                ensure_active_thermal_bc_mut(&mut app).convection_h_w_m2k = v;
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                    UnitExprInput {
                        label: "Ambient T".to_owned(),
                        value: format!("{t_amb:.1}"),
                        unit: "dC".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::TEMPERATURE), Unit::DeltaCelsius) {
                                ensure_active_thermal_bc_mut(&mut app).temperature_c = v;
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                }
            }
        }
        if sim_setup.study_kind == SimStudyKind::ThermoMech {
            UnitExprInput {
                label: "Delta T".to_owned(),
                value: format!("{:.1}", sim_setup.delta_temp_c),
                unit: "dC".to_owned(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::TEMPERATURE), Unit::DeltaCelsius) {
                        app.sim_setup.delta_temp_c = v;
                    }
                },
            }
        }
    }
}

fn sim_simp_section(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    sim_setup: &crate::state::SimSetupState,
) -> Element {
    let cfg = sim_setup.simp_config;
    rsx! {
        div { class: "sim-section-head",
            span { "SIMP Topology" }
        }
        NumericSlider {
            id: "sim.simp.vol_frac".to_owned(),
            label: "Vol Frac".to_owned(),
            value: cfg.volume_fraction,
            min: 0.10,
            max: 0.90,
            step: 0.05,
            unit: "",
            precision: Some(2),
            on_preview: move |v| {
                state.write().sim_setup.simp_config.volume_fraction = v;
            },
            on_commit: move |v| {
                let mut app = state.write();
                app.sim_setup.simp_config.volume_fraction = v;
                sync_bridge(&bridge.read(), &app);
            },
        }
        UnitExprInput {
            id: Some("sim.simp.penalty".to_owned()),
            label: "Penalty p".to_owned(),
            value: format!("{:.1}", cfg.penalty),
            unit: "ratio".to_owned(),
            on_input: move |raw: String| {
                let mut app = state.write();
                if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
                    && (1.0..=6.0).contains(&v)
                {
                    app.sim_setup.simp_config.penalty = v;
                }
            },
        }
        UnitExprInput {
            id: Some("sim.simp.filter_r".to_owned()),
            label: "Filter R".to_owned(),
            value: format!("{:.1}", cfg.filter_radius_mm),
            unit: "mm".to_owned(),
            on_input: move |raw: String| {
                let mut app = state.write();
                if let Ok(v) = app.eval_inline_length_mm(&raw) && v >= 0.0 {
                    app.sim_setup.simp_config.filter_radius_mm = v;
                }
            },
        }
        NumericSlider {
            id: "sim.simp.max_iter".to_owned(),
            label: "Max Iter".to_owned(),
            value: cfg.max_iterations as f64,
            min: 5.0,
            max: 100.0,
            step: 5.0,
            unit: "",
            precision: Some(0),
            on_preview: move |v: f64| {
                state.write().sim_setup.simp_config.max_iterations = (v.round() as usize).clamp(1, 200);
            },
            on_commit: move |v: f64| {
                let mut app = state.write();
                app.sim_setup.simp_config.max_iterations = (v.round() as usize).clamp(1, 200);
                sync_bridge(&bridge.read(), &app);
            },
        }
        NumericSlider {
            id: "sim.simp.threshold".to_owned(),
            label: "Cutoff ρ".to_owned(),
            value: cfg.density_threshold,
            min: 0.05,
            max: 0.95,
            step: 0.05,
            unit: "",
            precision: Some(2),
            on_preview: move |v| {
                let mut app = state.write();
                app.sim_setup.simp_config.density_threshold = v;
                app.apply_fea_post_settings();
                sync_bridge(&bridge.read(), &app);
            },
            on_commit: move |v| {
                let mut app = state.write();
                app.sim_setup.simp_config.density_threshold = v;
                app.apply_fea_post_settings();
                sync_bridge(&bridge.read(), &app);
            },
        }
    }
}

fn sim_contact_section(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    sim_setup: &crate::state::SimSetupState,
    active_sim_collector: Option<SimCollectorTarget>,
) -> Element {
    let mode_options: Vec<SelectOption> = SimContactMode::ALL
        .iter()
        .map(|m| {
            SelectOption::new(m.label(), m.label())
                .with_semantic_id(format!("sim.contact.mode.{}", m.slug()))
        })
        .collect();
    let active_idx = if sim_setup.contacts.is_empty() {
        0
    } else {
        sim_setup
            .active_contact_idx
            .min(sim_setup.contacts.len() - 1)
    };
    let active_c = sim_setup.contacts.get(active_idx).cloned();
    let active_mode = active_c
        .as_ref()
        .map_or(SimContactMode::Frictional, |c| c.mode);
    let master_lbl = active_c
        .as_ref()
        .map_or_else(String::new, |c| c.master_target.primary_label());
    let slave_lbl = active_c
        .as_ref()
        .map_or_else(String::new, |c| c.slave_target.primary_label());
    let mu = active_c.as_ref().map_or(0.2, |c| c.friction_coeff);
    let k_n = active_c
        .as_ref()
        .map_or(10_000.0, |c| c.normal_stiffness_n_per_mm);

    rsx! {
        div { class: "sim-section-head",
            span { "Contact Pairs" }
            button {
                id: "sim.contact.add",
                class: "sim-mini-btn",
                onclick: move |_| {
                    let mut app = state.write();
                    let id = app.sim_setup.next_contact_id();
                    app.sim_setup.contacts.push(SimContactItem {
                        id,
                        name: format!("Contact {id}"),
                        ..SimContactItem::default()
                    });
                    app.sim_setup.active_contact_idx = app.sim_setup.contacts.len() - 1;
                    app.active_sim_collector = Some(SimCollectorTarget::ContactMaster);
                    commit_sim_item_edit(&mut app, &bridge);
                },
                "+ Add Contact"
            }
        }
        if !sim_setup.contacts.is_empty() {
            div { class: "sim-item-list",
                for (idx, item) in sim_setup.contacts.iter().enumerate() {
                    div {
                        key: "contact-row-{item.id}",
                        class: if idx == active_idx { "sim-list-row active" } else { "sim-list-row" },
                        onclick: move |_| {
                            let mut app = state.write();
                            app.sim_setup.active_contact_idx = idx;
                            sync_bridge(&bridge.read(), &app);
                        },
                        span { class: "sim-list-row-label", "{idx + 1}. {item.mode.label()}" }
                        button {
                            class: "collector-chip-remove",
                            onclick: move |evt| {
                                evt.stop_propagation();
                                let mut app = state.write();
                                if idx < app.sim_setup.contacts.len() {
                                    app.sim_setup.contacts.remove(idx);
                                    if app.sim_setup.active_contact_idx >= app.sim_setup.contacts.len() {
                                        app.sim_setup.active_contact_idx = app.sim_setup.contacts.len().saturating_sub(1);
                                    }
                                    commit_sim_item_edit(&mut app, &bridge);
                                }
                            },
                            "×"
                        }
                    }
                }
            }
        }
        PopoverSelect {
            id: "sim.contact.mode".to_owned(),
            label: "Contact Type".to_owned(),
            options: mode_options,
            selected: active_mode.label().to_owned(),
            compact: true,
            preferred_width: Some(220.0),
            on_select: move |label: String| {
                if let Some(mode) = SimContactMode::ALL.into_iter().find(|m| m.label() == label) {
                    let mut app = state.write();
                    ensure_active_contact_mut(&mut app).mode = mode;
                    commit_sim_item_edit(&mut app, &bridge);
                }
            },
        }
        div {
            id: "sim.contact.master",
            class: if active_sim_collector == Some(SimCollectorTarget::ContactMaster) {
                "collector-row active"
            } else {
                "collector-row"
            },
            onclick: move |_| {
                let mut app = state.write();
                if app.active_sim_collector == Some(SimCollectorTarget::ContactMaster) {
                    app.active_sim_collector = None;
                } else {
                    app.active_sim_collector = Some(SimCollectorTarget::ContactMaster);
                    app.toast = Some((false, "Click master contact face".to_owned()));
                }
            },
            span { class: "field-label", "Master Face" }
            div { class: "collector-chips",
                if master_lbl.trim().is_empty() {
                    span { class: "collector-placeholder", "Click face..." }
                } else {
                    span { class: "collector-chip", span { "{master_lbl}" } }
                }
            }
        }
        div {
            id: "sim.contact.slave",
            class: if active_sim_collector == Some(SimCollectorTarget::ContactSlave) {
                "collector-row active"
            } else {
                "collector-row"
            },
            onclick: move |_| {
                let mut app = state.write();
                if app.active_sim_collector == Some(SimCollectorTarget::ContactSlave) {
                    app.active_sim_collector = None;
                } else {
                    app.active_sim_collector = Some(SimCollectorTarget::ContactSlave);
                    app.toast = Some((false, "Click slave contact face".to_owned()));
                }
            },
            span { class: "field-label", "Slave Face" }
            div { class: "collector-chips",
                if slave_lbl.trim().is_empty() {
                    span { class: "collector-placeholder", "Click face..." }
                } else {
                    span { class: "collector-chip", span { "{slave_lbl}" } }
                }
            }
        }
        if active_mode == SimContactMode::Frictional {
            UnitExprInput {
                key: "contact-mu-{active_idx}",
                label: "Friction μ".to_owned(),
                value: format!("{mu:.2}"),
                unit: "ratio".to_owned(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
                        && v >= 0.0
                    {
                        ensure_active_contact_mut(&mut app).friction_coeff = v;
                        commit_sim_item_edit(&mut app, &bridge);
                    }
                },
            }
        }
        UnitExprInput {
            label: "Stiff k_n".to_owned(),
            value: format!("{k_n:.0}"),
            unit: "N/mm".to_owned(),
            on_input: move |raw: String| {
                let mut app = state.write();
                if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
                    && v > 0.0
                {
                    ensure_active_contact_mut(&mut app).normal_stiffness_n_per_mm = v;
                    commit_sim_item_edit(&mut app, &bridge);
                }
            },
        }
    }
}

fn sim_bolt_section(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    sim_setup: &crate::state::SimSetupState,
    active_sim_collector: Option<SimCollectorTarget>,
) -> Element {
    let active_idx = if sim_setup.bolt_preloads.is_empty() {
        0
    } else {
        sim_setup
            .active_bolt_idx
            .min(sim_setup.bolt_preloads.len() - 1)
    };
    let active_bolt = sim_setup.bolt_preloads.get(active_idx).cloned();
    let bolt_face = active_bolt
        .as_ref()
        .map_or_else(String::new, |b| b.target.primary_label());
    let preload_n = active_bolt.as_ref().map_or(5_000.0, |b| b.preload_force_n);
    let lock_k = active_bolt
        .as_ref()
        .map_or(1_000_000.0, |b| b.lock_stiffness_n_per_mm);

    rsx! {
        div { class: "sim-section-head",
            span { "Bolt Preload" }
            button {
                id: "sim.bolt.add",
                class: "sim-mini-btn",
                onclick: move |_| {
                    let mut app = state.write();
                    let id = app.sim_setup.next_bolt_id();
                    app.sim_setup.bolt_preloads.push(SimBoltPreloadItem {
                        id,
                        name: format!("Bolt {id}"),
                        ..SimBoltPreloadItem::default()
                    });
                    app.sim_setup.active_bolt_idx = app.sim_setup.bolt_preloads.len() - 1;
                    app.active_sim_collector = Some(SimCollectorTarget::BoltPreload);
                    commit_sim_item_edit(&mut app, &bridge);
                },
                "+ Add Bolt"
            }
        }
        if !sim_setup.bolt_preloads.is_empty() {
            div { class: "sim-item-list",
                for (idx, bolt) in sim_setup.bolt_preloads.iter().enumerate() {
                    {
                        let tgt = bolt.target.primary_label();
                        let lbl = if tgt.is_empty() {
                            format!("{}. {:.0} N (pick face)", idx + 1, bolt.preload_force_n)
                        } else {
                            format!("{}. {:.0} N · {tgt}", idx + 1, bolt.preload_force_n)
                        };
                        rsx! {
                            div {
                                key: "bolt-row-{bolt.id}",
                                class: if idx == active_idx { "sim-list-row active" } else { "sim-list-row" },
                                onclick: move |_| {
                                    let mut app = state.write();
                                    app.sim_setup.active_bolt_idx = idx;
                                    sync_bridge(&bridge.read(), &app);
                                },
                                span { class: "sim-list-row-label", "{lbl}" }
                                button {
                                    class: "collector-chip-remove",
                                    onclick: move |evt| {
                                        evt.stop_propagation();
                                        let mut app = state.write();
                                        if idx < app.sim_setup.bolt_preloads.len() {
                                            app.sim_setup.bolt_preloads.remove(idx);
                                            if app.sim_setup.active_bolt_idx >= app.sim_setup.bolt_preloads.len() {
                                                app.sim_setup.active_bolt_idx = app.sim_setup.bolt_preloads.len().saturating_sub(1);
                                            }
                                            commit_sim_item_edit(&mut app, &bridge);
                                        }
                                    },
                                    "×"
                                }
                            }
                        }
                    }
                }
            }
        }
        div {
            id: "sim.bolt.face",
            class: if active_sim_collector == Some(SimCollectorTarget::BoltPreload) {
                "collector-row active"
            } else {
                "collector-row"
            },
            onclick: move |_| {
                let mut app = state.write();
                if app.active_sim_collector == Some(SimCollectorTarget::BoltPreload) {
                    app.active_sim_collector = None;
                } else {
                    app.active_sim_collector = Some(SimCollectorTarget::BoltPreload);
                    app.toast = Some((false, "Click bolt face in viewport".to_owned()));
                }
            },
            span { class: "field-label", "Bolt Face" }
            div { class: "collector-chips",
                if bolt_face.trim().is_empty() {
                    span { class: "collector-placeholder", "Click face in viewport..." }
                } else {
                    span { class: "collector-chip", span { "{bolt_face}" } }
                }
            }
        }
        UnitExprInput {
            label: "Preload F_p".to_owned(),
            value: format!("{preload_n:.0}"),
            unit: "N".to_owned(),
            on_input: move |raw: String| {
                let mut app = state.write();
                if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::FORCE), Unit::Newton) && v > 0.0 {
                    ensure_active_bolt_mut(&mut app).preload_force_n = v;
                    commit_sim_item_edit(&mut app, &bridge);
                }
            },
        }
        UnitExprInput {
            label: "Lock k".to_owned(),
            value: format!("{lock_k:.0}"),
            unit: "N/mm".to_owned(),
            on_input: move |raw: String| {
                let mut app = state.write();
                if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless) && v > 0.0 {
                    ensure_active_bolt_mut(&mut app).lock_stiffness_n_per_mm = v;
                    commit_sim_item_edit(&mut app, &bridge);
                }
            },
        }
    }
}

fn sim_elastoplastic_section(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    sim_setup: &crate::state::SimSetupState,
) -> Element {
    let ep = sim_setup.plastic_config;
    let h_mpa = ep.hardening_modulus_mpa(sim_setup.youngs_modulus_mpa);
    rsx! {
        div { class: "sim-section-head",
            span { "Elastoplasticity (J2)" }
        }
        UnitExprInput {
            id: Some("sim.plastic.et".to_owned()),
            label: "Tangent E_t".to_owned(),
            value: format!("{:.0}", ep.tangent_modulus_mpa),
            unit: "MPa".to_owned(),
            on_input: move |raw: String| {
                let mut app = state.write();
                if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::PRESSURE), Unit::MegaPascal)
                    && v >= 0.0
                    && v < app.sim_setup.youngs_modulus_mpa
                {
                    app.sim_setup.plastic_config.tangent_modulus_mpa = v;
                }
            },
        }
        div { class: "readout-row",
            span { class: "field-label", "Hardening H" }
            span { class: "field-value mono", "{h_mpa:.0} MPa" }
        }
        NumericSlider {
            id: "sim.plastic.steps".to_owned(),
            label: "Load Steps".to_owned(),
            value: ep.num_load_steps as f64,
            min: 1.0,
            max: 30.0,
            step: 1.0,
            unit: "",
            precision: Some(0),
            on_preview: move |v: f64| {
                state.write().sim_setup.plastic_config.num_load_steps = (v.round() as usize).clamp(1, 50);
            },
            on_commit: move |v: f64| {
                let mut app = state.write();
                app.sim_setup.plastic_config.num_load_steps = (v.round() as usize).clamp(1, 50);
                sync_bridge(&bridge.read(), &app);
            },
        }
    }
}

fn sim_study_results_cards(sim_setup: &crate::state::SimSetupState) -> Element {
    let stick_cnt = sim_setup
        .contact_pair_results
        .iter()
        .filter(|r| r.status == ContactStatus::Stick)
        .count();
    let slip_cnt = sim_setup
        .contact_pair_results
        .iter()
        .filter(|r| r.status == ContactStatus::Slip)
        .count();
    let sep_cnt = sim_setup
        .contact_pair_results
        .iter()
        .filter(|r| r.status == ContactStatus::Separated)
        .count();
    let retained_cnt = if sim_setup.simp_densities.is_empty() {
        0
    } else {
        let thresh = sim_setup.simp_config.density_threshold;
        sim_setup
            .simp_densities
            .iter()
            .filter(|&&d| d >= thresh)
            .count()
    };

    rsx! {
        if let (Some(tmin), Some(tmax)) = (sim_setup.thermal_min_temp_c, sim_setup.thermal_max_temp_c) {
            div { class: "inspector-card",
                div { class: "readout-row",
                    span { class: "field-label", "Min Temp" }
                    span { class: "field-value mono", "{tmin:.1} °C" }
                }
                div { class: "readout-row",
                    span { class: "field-label", "Max Temp" }
                    span { class: "field-value mono", "{tmax:.1} °C" }
                }
            }
        }
        if let (Some(c0), Some(c1)) = (sim_setup.simp_initial_compliance, sim_setup.simp_final_compliance) {
            div { class: "inspector-card",
                div { class: "readout-row",
                    span { class: "field-label", "Initial C" }
                    span { class: "field-value mono", "{c0:.2} N·mm" }
                }
                div { class: "readout-row",
                    span { class: "field-label", "Final C" }
                    span { class: "field-value mono", "{c1:.2} N·mm" }
                }
                if let Some(iters) = sim_setup.simp_iterations {
                    div { class: "readout-row",
                        span { class: "field-label", "SIMP Iters" }
                        span { class: "field-value mono", "{iters}" }
                    }
                }
                div { class: "readout-row",
                    span { class: "field-label", "Retained" }
                    span { class: "field-value mono", "{retained_cnt} / {sim_setup.simp_densities.len()}" }
                }
            }
        }
        if sim_setup.contact_converged.is_some() || !sim_setup.contact_pair_results.is_empty() {
            div { class: "inspector-card",
                div { class: "readout-row",
                    span { class: "field-label", "Contact" }
                    span { class: "field-value mono", "{stick_cnt} Stick · {slip_cnt} Slip · {sep_cnt} Sep" }
                }
                if let Some(iters) = sim_setup.contact_iterations {
                    div { class: "readout-row",
                        span { class: "field-label", "Active-Set" }
                        span { class: "field-value mono", "{iters} iters" }
                    }
                }
            }
        }
        if !sim_setup.bolt_final_axial_force_n.is_empty() {
            div { class: "inspector-card",
                if let Some(f_bolt) = sim_setup.bolt_final_axial_force_n.first() {
                    div { class: "readout-row",
                        span { class: "field-label", "Bolt Force" }
                        span { class: "field-value mono", "{f_bolt:.0} N" }
                    }
                }
                if let Some(closure) = sim_setup.bolt_closure_mm.first() {
                    div { class: "readout-row",
                        span { class: "field-label", "Closure δ_p" }
                        span { class: "field-value mono", "{closure:.4} mm" }
                    }
                }
                if let Some(sep) = sim_setup.flange_separated {
                    div { class: "readout-row",
                        span { class: "field-label", "Flange" }
                        span { class: "field-value mono", if sep { "Separated" } else { "Clamped" } }
                    }
                }
            }
        }
        if let Some(max_ep) = sim_setup.max_plastic_strain {
            div { class: "inspector-card",
                div { class: "readout-row",
                    span { class: "field-label", "Max Plastic εp" }
                    span { class: "field-value mono", "{max_ep:.5}" }
                }
                if let Some(conv) = sim_setup.elastoplastic_converged {
                    div { class: "readout-row",
                        span { class: "field-label", "NR Status" }
                        span { class: "field-value mono", if conv { "Converged" } else { "Unconverged" } }
                    }
                }
            }
        }
    }
}

fn sim_load_mag_dim_unit(kind: SimLoadKind) -> (Option<Dimension>, Unit) {
    match kind {
        SimLoadKind::DistributedForce
        | SimLoadKind::PointForce
        | SimLoadKind::Bearing
        | SimLoadKind::RemoteForce => (Some(Dimension::FORCE), Unit::Newton),
        SimLoadKind::Pressure | SimLoadKind::Hydrostatic => {
            (Some(Dimension::PRESSURE), Unit::MegaPascal)
        }
        SimLoadKind::Torque | SimLoadKind::Gravity | SimLoadKind::Centrifugal => {
            (Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
        }
    }
}

fn apply_active_load_scalar(item: &mut SimLoadItem, v: f64) {
    match item.kind {
        SimLoadKind::DistributedForce | SimLoadKind::PointForce | SimLoadKind::RemoteForce => {
            let dir = item.direction;
            apply_directed_load_magnitude(&mut item.force_n, dir, v);
        }
        SimLoadKind::Bearing => {
            item.bearing_total_force_n = v;
        }
        SimLoadKind::Pressure | SimLoadKind::Hydrostatic => {
            item.pressure_mpa = v;
        }
        SimLoadKind::Torque => {
            item.torque_nm = v;
        }
        SimLoadKind::Gravity => {
            item.gravity_m_s2 = [0.0, 0.0, -v.abs()];
        }
        SimLoadKind::Centrifugal => {
            item.omega_rad_s = v;
        }
    }
}

fn format_active_load_magnitude(
    kind: SimLoadKind,
    dir: SimLoadDirection,
    f: [f64; 3],
    pressure_mpa: f64,
    torque_nm: f64,
    item: Option<&SimLoadItem>,
) -> String {
    let mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
    match kind {
        SimLoadKind::DistributedForce | SimLoadKind::PointForce | SimLoadKind::RemoteForce => {
            match dir {
                SimLoadDirection::GlobalNegZ | SimLoadDirection::GlobalPosZ => {
                    format!("{:.1}", f[2])
                }
                SimLoadDirection::GlobalNegX | SimLoadDirection::GlobalPosX => {
                    format!("{:.1}", f[0])
                }
                SimLoadDirection::GlobalNegY | SimLoadDirection::GlobalPosY => {
                    format!("{:.1}", f[1])
                }
                SimLoadDirection::NormalToFace | SimLoadDirection::CustomVector => {
                    format!("{mag:.1}")
                }
            }
        }
        SimLoadKind::Bearing => format!("{:.1}", item.map_or(mag, |l| l.bearing_total_force_n)),
        SimLoadKind::Pressure | SimLoadKind::Hydrostatic => format!("{pressure_mpa:.2}"),
        SimLoadKind::Torque => format!("{torque_nm:.1}"),
        SimLoadKind::Gravity => {
            let g = item.map_or([0.0, 0.0, -9.806_65], |l| l.gravity_m_s2);
            let gm = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            format!("{gm:.2}")
        }
        SimLoadKind::Centrifugal => {
            format!("{:.1}", item.map_or(0.0, |l| l.omega_rad_s))
        }
    }
}

fn format_load_item_summary(load: &SimLoadItem) -> String {
    let f = load.force_n;
    let mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
    match load.kind {
        SimLoadKind::DistributedForce | SimLoadKind::PointForce | SimLoadKind::RemoteForce => {
            format!("{mag:.0} N")
        }
        SimLoadKind::Bearing => format!("{:.0} N", load.bearing_total_force_n),
        SimLoadKind::Pressure | SimLoadKind::Hydrostatic => format!("{:.2} MPa", load.pressure_mpa),
        SimLoadKind::Torque => format!("{:.1} N·m", load.torque_nm),
        SimLoadKind::Gravity => "1 g".to_owned(),
        SimLoadKind::Centrifugal => format!("{:.0} rad/s", load.omega_rad_s),
    }
}

fn apply_directed_load_magnitude(force_n: &mut [f64; 3], dir: SimLoadDirection, value: f64) {
    match dir {
        SimLoadDirection::GlobalNegZ | SimLoadDirection::GlobalPosZ => {
            *force_n = [0.0, 0.0, value];
        }
        SimLoadDirection::GlobalNegX | SimLoadDirection::GlobalPosX => {
            *force_n = [value, 0.0, 0.0];
        }
        SimLoadDirection::GlobalNegY | SimLoadDirection::GlobalPosY => {
            *force_n = [0.0, value, 0.0];
        }
        SimLoadDirection::NormalToFace | SimLoadDirection::CustomVector => {
            let cur_mag =
                (force_n[0] * force_n[0] + force_n[1] * force_n[1] + force_n[2] * force_n[2])
                    .sqrt();
            if cur_mag > 1e-6 {
                let s = value.abs() / cur_mag;
                *force_n = [force_n[0] * s, force_n[1] * s, force_n[2] * s];
            } else {
                *force_n = [0.0, 0.0, value];
            }
        }
    }
}

fn infer_feature_field_unit(label: &str, val: &str) -> &'static str {
    let val_lower = val.trim().to_ascii_lowercase();
    let label_lower = label.trim().to_ascii_lowercase();
    if val_lower.ends_with("deg")
        || val_lower.ends_with('°')
        || label_lower.contains("angle")
        || label_lower.contains("draft")
    {
        "deg"
    } else if val_lower.ends_with("mm")
        || label_lower.contains("depth")
        || label_lower.contains("radius")
        || label_lower.contains("dist")
        || label_lower.contains("width")
        || label_lower.contains("length")
        || label_lower.contains("height")
        || label_lower.contains("thick")
        || label_lower.contains("diam")
        || label_lower.contains("offset")
        || label_lower.contains("pitch")
        || label_lower.contains("size")
    {
        "mm"
    } else {
        ""
    }
}

fn strip_matching_unit_suffix(raw: &str, unit: &str) -> String {
    let trimmed = raw.trim();
    if unit.is_empty() {
        return trimmed.to_owned();
    }
    let lower = trimmed.to_ascii_lowercase();
    let unit_lower = unit.to_ascii_lowercase();
    if lower.len() > unit_lower.len() && lower.ends_with(&unit_lower) {
        let head = trimmed[..trimmed.len() - unit.len()].trim_end();
        if !head.is_empty()
            && (head.ends_with(|c: char| c.is_ascii_digit() || c == '.' || c == ')'))
        {
            return head.to_owned();
        }
    }
    trimmed.to_owned()
}

fn parse_drawing_scale_expr(app: &StudioState, raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let val = if let Some((num_raw, den_raw)) = trimmed.split_once(':') {
        if den_raw.contains(':') {
            return None;
        }
        let num = app
            .eval_inline_expr(num_raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
            .ok()?;
        let den = app
            .eval_inline_expr(den_raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
            .ok()?;
        if !den.is_finite() || den <= 0.0 {
            return None;
        }
        num / den
    } else {
        app.eval_inline_expr(trimmed, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
            .ok()?
    };
    if val.is_finite() && val > 0.0 {
        Some(val.clamp(0.05, 20.0))
    } else {
        None
    }
}

fn plain_opt(label: &str) -> SelectOption {
    SelectOption::new(label, label)
}

fn hole_standard_select_options() -> Vec<SelectOption> {
    vec![
        plain_opt("Custom"),
        plain_opt("ISO Metric"),
        plain_opt("ANSI Unified"),
    ]
}

fn hole_size_select_options(standard: &str) -> Vec<SelectOption> {
    let sys = if standard.eq_ignore_ascii_case("ANSI Unified") {
        HoleStandardSystem::AnsiUnified
    } else {
        HoleStandardSystem::IsoMetric
    };
    standard_sizes(sys).into_iter().map(plain_opt).collect()
}

#[allow(clippy::too_many_arguments)]
fn render_single_part_collector(
    mut state: Signal<StudioState>,
    mounted_nodes: LiveMountedNodes,
    sem_id: &'static str,
    label: &'static str,
    target: PartCollectorTarget,
    active_collector: Option<PartCollectorTarget>,
    chip_label: &str,
    placeholder: &'static str,
    on_clear: Callback<()>,
) -> Element {
    let is_active = active_collector == Some(target);
    let chip_text = chip_label.to_owned();
    rsx! {
        div {
            id: "{sem_id}",
            "data-semantic-id": "{sem_id}",
            class: if is_active { "collector-row active" } else { "collector-row" },
            onmounted: move |evt| {
                register_mounted_node(mounted_nodes, state, sem_id.to_owned(), evt.data());
            },
            onclick: move |_| {
                let mut app = state.write();
                if app.active_part_collector == Some(target) {
                    app.active_part_collector = None;
                } else {
                    app.active_part_collector = Some(target);
                    app.toast = Some((false, format!("Click in 3D viewport to pick {label}")));
                }
            },
            span { class: "field-label", "{label}" }
            div { class: "collector-chips",
                if chip_text.is_empty() {
                    span { class: "collector-placeholder", "{placeholder}" }
                } else {
                    span { class: "collector-chip",
                        span { "{chip_text}" }
                        button {
                            class: "collector-chip-remove",
                            title: "Clear",
                            onclick: move |evt| {
                                evt.stop_propagation();
                                on_clear.call(());
                            },
                            "×"
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_multi_part_collector(
    mut state: Signal<StudioState>,
    mounted_nodes: LiveMountedNodes,
    sem_id: &'static str,
    label: &'static str,
    target: PartCollectorTarget,
    active_collector: Option<PartCollectorTarget>,
    entries: &[(String, String)],
    placeholder: &'static str,
    on_remove: Callback<usize>,
) -> Element {
    let is_active = active_collector == Some(target);
    let items: Vec<(usize, String)> = entries
        .iter()
        .enumerate()
        .map(|(i, (_, lbl))| (i, lbl.clone()))
        .collect();
    rsx! {
        div {
            id: "{sem_id}",
            "data-semantic-id": "{sem_id}",
            class: if is_active { "collector-row active" } else { "collector-row" },
            onmounted: move |evt| {
                register_mounted_node(mounted_nodes, state, sem_id.to_owned(), evt.data());
            },
            onclick: move |_| {
                let mut app = state.write();
                if app.active_part_collector == Some(target) {
                    app.active_part_collector = None;
                } else {
                    app.active_part_collector = Some(target);
                    app.toast = Some((false, format!("Click entities in 3D viewport for {label}")));
                }
            },
            span { class: "field-label", "{label}" }
            div { class: "collector-chips",
                if items.is_empty() {
                    span { class: "collector-placeholder", "{placeholder}" }
                } else {
                    for (idx, chip) in items {
                        span {
                            key: "{sem_id}-chip-{idx}",
                            class: "collector-chip",
                            span { "{chip}" }
                            button {
                                class: "collector-chip-remove",
                                title: "Remove",
                                onclick: move |evt| {
                                    evt.stop_propagation();
                                    on_remove.call(idx);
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

fn render_surface_sketch_selector(
    mut state: Signal<StudioState>,
    sketch_names: &[String],
    selected_sketches: &[String],
) -> Element {
    let sk_opts: Vec<SelectOption> = sketch_names.iter().map(|s| plain_opt(s)).collect();
    let selected_list: Vec<(usize, String)> = selected_sketches
        .iter()
        .enumerate()
        .map(|(i, s)| (i, s.clone()))
        .collect();
    rsx! {
        if !sk_opts.is_empty() {
            PopoverSelect {
                id: "tool_setup.surface_sketch_add".to_owned(),
                label: "Add Sketch".to_owned(),
                options: sk_opts,
                selected: selected_sketches.last().cloned().unwrap_or_default(),
                compact: true,
                preferred_width: Some(220.0),
                on_select: move |sk_name: String| {
                    let mut app = state.write();
                    if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector
                        && !setup.surface_sketches.contains(&sk_name)
                    {
                        setup.surface_sketches.push(sk_name);
                    }
                },
            }
        }
        for (idx, sk_name) in selected_list {
            div {
                key: "surface-sketch-{idx}-{sk_name}",
                class: "readout-row",
                span { class: "readout-label", "Sketch {idx + 1}" }
                span { class: "readout-value mono", "{sk_name}" }
                button {
                    class: "icon-btn",
                    title: "Remove Sketch",
                    onclick: move |_| {
                        let mut app = state.write();
                        if let InspectorPanel::ToolSetup(ref mut setup) = app.inspector
                            && idx < setup.surface_sketches.len()
                        {
                            setup.surface_sketches.remove(idx);
                        }
                    },
                    "×"
                }
            }
        }
    }
}

fn ensure_support_at_mut(app: &mut StudioState, target_idx: usize) -> &mut SimSupportItem {
    if !app.sim_setup.supports.is_empty() {
        app.sim_setup.active_support_idx = target_idx.min(app.sim_setup.supports.len() - 1);
    }
    let item = ensure_active_support_mut(app);
    let id = item.id;
    app.sim_setup.expanded_support_id = Some(id);
    app.sim_setup.expanded_load_id = None;
    let idx = app
        .sim_setup
        .active_support_idx
        .min(app.sim_setup.supports.len() - 1);
    &mut app.sim_setup.supports[idx]
}

fn ensure_load_at_mut(app: &mut StudioState, target_idx: usize) -> &mut SimLoadItem {
    if !app.sim_setup.loads.is_empty() {
        app.sim_setup.active_load_idx = target_idx.min(app.sim_setup.loads.len() - 1);
    }
    let item = ensure_active_load_mut(app);
    let id = item.id;
    app.sim_setup.expanded_load_id = Some(id);
    app.sim_setup.expanded_support_id = None;
    let idx = app
        .sim_setup
        .active_load_idx
        .min(app.sim_setup.loads.len() - 1);
    &mut app.sim_setup.loads[idx]
}

#[allow(clippy::too_many_arguments)]
fn render_sim_support_detail_fields(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: LiveMountedNodes,
    support_kind_options: Vec<SelectOption>,
    active_sim_collector: Option<SimCollectorTarget>,
    sim_setup: &SimSetupState,
    sup_idx: usize,
    sup_opt: Option<&SimSupportItem>,
) -> Element {
    let sup_kind = sup_opt.map_or(SimSupportKind::Fixed, |s| s.kind);
    let sup_face =
        sup_opt.map_or_else(|| sim_setup.fixed_set.clone(), |s| s.target.primary_label());
    let sup_owned = sup_opt.cloned();
    rsx! {
        div { class: "field-row",
            span { class: "field-label", "Support Type" }
            PopoverSelect {
                id: "sim.support.kind".to_owned(),
                label: String::new(),
                options: support_kind_options,
                selected: sup_kind.label().to_owned(),
                compact: true,
                preferred_width: Some(220.0),
                on_select: move |label: String| {
                    if let Some(kind) = SimSupportKind::ALL
                        .into_iter()
                        .find(|k| k.label() == label)
                    {
                        let mut app = state.write();
                        let item = ensure_support_at_mut(&mut app, sup_idx);
                        item.kind = kind;
                        commit_sim_item_edit(&mut app, &bridge);
                    }
                },
            }
        }
        div {
            id: "sim.fixed_set",
            "data-semantic-id": "sim.fixed_set",
            class: if active_sim_collector == Some(SimCollectorTarget::Fixed) {
                "collector-row active"
            } else {
                "collector-row"
            },
            onmounted: move |evt| {
                register_mounted_node(
                    mounted_nodes,
                    state,
                    "sim.fixed_set",
                    evt.data(),
                );
            },
            onclick: move |_| {
                let mut app = state.write();
                if !app.sim_setup.supports.is_empty() {
                    let idx = sup_idx.min(app.sim_setup.supports.len() - 1);
                    app.sim_setup.active_support_idx = idx;
                    app.sim_setup.expanded_support_id = Some(app.sim_setup.supports[idx].id);
                    app.sim_setup.expanded_load_id = None;
                }
                if app.active_sim_collector == Some(SimCollectorTarget::Fixed) {
                    app.active_sim_collector = None;
                } else {
                    app.active_sim_collector = Some(SimCollectorTarget::Fixed);
                    app.toast = Some((
                        false,
                        "Click a 3D face in the viewport to assign Support".to_string(),
                    ));
                }
            },
            span { class: "field-label", "Fixed Set" }
            div { class: "collector-chips",
                if sup_face.trim().is_empty() {
                    span {
                        class: "collector-placeholder",
                        "Click face in viewport..."
                    }
                } else {
                    span { class: "collector-chip",
                        span { "{sup_face}" }
                        button {
                            class: "collector-chip-remove",
                            title: "Clear Support Target",
                            onclick: move |evt| {
                                evt.stop_propagation();
                                let mut app = state.write();
                                app.sim_setup.reconcile_legacy_sync();
                                if app.sim_setup.supports.is_empty() {
                                    app.sim_setup.fixed_set.clear();
                                } else {
                                    let idx = sup_idx.min(app.sim_setup.supports.len() - 1);
                                    app.sim_setup.active_support_idx = idx;
                                    app.sim_setup.supports[idx]
                                        .target
                                        .set_primary_face(String::new());
                                    app.sim_setup.sync_items_to_legacy();
                                }
                                app.update_sim_overlay_arrows();
                                app.bump_sketch_revision();
                                sync_bridge(&bridge.read(), &app);
                            },
                            "×"
                        }
                    }
                }
            }
        }
        if let Some(ref sup) = sup_owned {
            match sup.kind {
                SimSupportKind::Pin => rsx! {
                    div { class: "checkbox-group",
                        for (dof_idx, dof_lbl, checked) in [
                            (0_usize, "Radial", sup.radial_fixed),
                            (1_usize, "Axial", sup.axial_fixed),
                            (2_usize, "Tangential", sup.tangential_fixed),
                        ] {
                            button {
                                key: "pin-dof-{sup_idx}-{dof_idx}",
                                class: "checkbox-row",
                                onclick: move |_| {
                                    let mut app = state.write();
                                    let item = ensure_support_at_mut(&mut app, sup_idx);
                                    match dof_idx {
                                        0 => item.radial_fixed = !item.radial_fixed,
                                        1 => item.axial_fixed = !item.axial_fixed,
                                        _ => item.tangential_fixed = !item.tangential_fixed,
                                    }
                                    commit_sim_item_edit(&mut app, &bridge);
                                },
                                span {
                                    class: if checked { "checkbox-box checked" } else { "checkbox-box" },
                                    if checked { "✓" }
                                }
                                span { class: "checkbox-label", "{dof_lbl}" }
                            }
                        }
                    }
                },
                SimSupportKind::PrescribedDisplacement => rsx! {
                    div { class: "checkbox-group",
                        for (axis_i, axis_lbl) in [(0_usize, "Fix X"), (1_usize, "Fix Y"), (2_usize, "Fix Z")] {
                            {
                                let checked = sup.fix_xyz[axis_i];
                                rsx! {
                                    button {
                                        key: "pdisp-fix-{sup_idx}-{axis_i}",
                                        class: "checkbox-row",
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            let item = ensure_support_at_mut(&mut app, sup_idx);
                                            item.fix_xyz[axis_i] = !item.fix_xyz[axis_i];
                                            commit_sim_item_edit(&mut app, &bridge);
                                        },
                                        span {
                                            class: if checked { "checkbox-box checked" } else { "checkbox-box" },
                                            if checked { "✓" }
                                        }
                                        span { class: "checkbox-label", "{axis_lbl}" }
                                    }
                                }
                            }
                        }
                    }
                    for (axis_i, axis_lbl) in [(0_usize, "dx"), (1_usize, "dy"), (2_usize, "dz")] {
                        UnitExprInput {
                            key: "pdisp-val-{sup_idx}-{axis_i}",
                            label: axis_lbl.to_owned(),
                            value: format!("{:.3}", sup.disp_mm[axis_i]),
                            unit: "mm".to_owned(),
                            on_input: move |raw: String| {
                                let mut app = state.write();
                                if let Ok(v) = app.eval_inline_expr(
                                    &raw,
                                    Some(Dimension::LENGTH),
                                    Unit::Mm,
                                ) {
                                    let item = ensure_support_at_mut(&mut app, sup_idx);
                                    item.disp_mm[axis_i] = v;
                                    commit_sim_item_edit(&mut app, &bridge);
                                }
                            },
                        }
                    }
                },
                SimSupportKind::ElasticWinkler => rsx! {
                    UnitExprInput {
                        key: "winkler-kn-{sup_idx}",
                        label: "k_n".to_owned(),
                        value: format!("{:.2}", sup.k_n_n_mm3),
                        unit: "N/mm³".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(
                                &raw,
                                Some(Dimension::DIMENSIONLESS),
                                Unit::Dimensionless,
                            ) && v >= 0.0
                            {
                                let item = ensure_support_at_mut(&mut app, sup_idx);
                                item.k_n_n_mm3 = v;
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                    UnitExprInput {
                        label: "k_t".to_owned(),
                        value: format!("{:.2}", sup.k_t_n_mm3),
                        unit: "N/mm³".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(
                                &raw,
                                Some(Dimension::DIMENSIONLESS),
                                Unit::Dimensionless,
                            ) && v >= 0.0
                            {
                                let item = ensure_support_at_mut(&mut app, sup_idx);
                                item.k_t_n_mm3 = v;
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                },
                _ => rsx! {},
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_sim_load_detail_fields(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: LiveMountedNodes,
    load_kind_options: Vec<SelectOption>,
    load_target_options: Vec<SelectOption>,
    load_dir_options: Vec<SelectOption>,
    active_sim_collector: Option<SimCollectorTarget>,
    sim_setup: &SimSetupState,
    ld_idx: usize,
    ld_opt: Option<&SimLoadItem>,
) -> Element {
    let ld_kind = ld_opt.map_or(sim_setup.load_kind, |l| l.kind);
    let ld_dir = ld_opt.map_or(sim_setup.load_direction, |l| l.direction);
    let ld_force = ld_opt.map_or(sim_setup.load_force_n, |l| l.force_n);
    let ld_press = ld_opt.map_or(sim_setup.load_pressure_mpa, |l| l.pressure_mpa);
    let ld_torque = ld_opt.map_or(sim_setup.load_torque_nm, |l| l.torque_nm);
    let ld_target = ld_opt.map_or_else(
        || {
            SimTargetRegion::Faces(if sim_setup.load_set.trim().is_empty() {
                Vec::new()
            } else {
                vec![sim_setup.load_set.clone()]
            })
        },
        |l| l.target.clone(),
    );
    let ld_face = ld_target.primary_label();
    let ld_target_label = sim_target_kind_label(&ld_target);
    let show_load_collector = matches!(
        ld_target,
        SimTargetRegion::Faces(_)
            | SimTargetRegion::CircularPatch { .. }
            | SimTargetRegion::RectPatch { .. }
    );
    let load_dir_enabled = matches!(
        ld_kind,
        SimLoadKind::DistributedForce | SimLoadKind::PointForce | SimLoadKind::RemoteForce
    );
    let load_mag_value =
        format_active_load_magnitude(ld_kind, ld_dir, ld_force, ld_press, ld_torque, ld_opt);
    let ld_owned = ld_opt.cloned();
    rsx! {
        div { class: "field-row",
            span { class: "field-label", "Load Type" }
            PopoverSelect {
                id: "sim.load_kind".to_owned(),
                label: String::new(),
                options: load_kind_options,
                selected: ld_kind.label().to_owned(),
                compact: true,
                preferred_width: Some(220.0),
                on_select: move |label: String| {
                    if let Some(kind) = SimLoadKind::ALL
                        .into_iter()
                        .find(|k| k.label() == label)
                    {
                        let mut app = state.write();
                        let item = ensure_load_at_mut(&mut app, ld_idx);
                        item.kind = kind;
                        if matches!(kind, SimLoadKind::Gravity | SimLoadKind::Centrifugal) {
                            item.target = SimTargetRegion::AllBodies;
                        }
                        commit_sim_item_edit(&mut app, &bridge);
                    }
                },
            }
        }
        div { class: "field-row",
            span { class: "field-label", "Target Region" }
            PopoverSelect {
                id: "sim.load_target_kind".to_owned(),
                label: String::new(),
                options: load_target_options,
                selected: ld_target_label.to_owned(),
                compact: true,
                preferred_width: Some(220.0),
                on_select: move |label: String| {
                    let mut app = state.write();
                    let (fallback_face, default_center) = default_load_face_and_center(&app);
                    let item = ensure_load_at_mut(&mut app, ld_idx);
                    let cur_face = item.target.primary_label();
                    let host_face = if cur_face.trim().is_empty()
                        || cur_face == "All Bodies"
                        || cur_face.starts_with("Point (")
                    {
                        fallback_face
                    } else {
                        cur_face
                    };
                    item.target = match label.as_str() {
                        "Circular Patch (ØD)" => SimTargetRegion::CircularPatch {
                            face: host_face,
                            center_mm: default_center,
                            diameter_mm: 10.0,
                        },
                        "Rect Patch (W×H)" => SimTargetRegion::RectPatch {
                            face: host_face,
                            center_mm: default_center,
                            width_mm: 12.0,
                            height_mm: 8.0,
                            tangent_u: [1.0, 0.0, 0.0],
                        },
                        "Point [x,y,z]" => SimTargetRegion::Point {
                            pos_mm: default_center,
                        },
                        "All Bodies" => SimTargetRegion::AllBodies,
                        _ => SimTargetRegion::Faces(if host_face.is_empty() {
                            Vec::new()
                        } else {
                            vec![host_face]
                        }),
                    };
                    commit_sim_item_edit(&mut app, &bridge);
                },
            }
        }
        if show_load_collector {
            div {
                id: "sim.load_set",
                "data-semantic-id": "sim.load_set",
                class: if active_sim_collector == Some(SimCollectorTarget::Load) {
                    "collector-row active"
                } else {
                    "collector-row"
                },
                onmounted: move |evt| {
                    register_mounted_node(
                        mounted_nodes,
                        state,
                        "sim.load_set",
                        evt.data(),
                    );
                },
                onclick: move |_| {
                    let mut app = state.write();
                    if !app.sim_setup.loads.is_empty() {
                        let idx = ld_idx.min(app.sim_setup.loads.len() - 1);
                        app.sim_setup.active_load_idx = idx;
                        app.sim_setup.expanded_load_id = Some(app.sim_setup.loads[idx].id);
                        app.sim_setup.expanded_support_id = None;
                    }
                    if app.active_sim_collector == Some(SimCollectorTarget::Load) {
                        app.active_sim_collector = None;
                    } else {
                        app.active_sim_collector = Some(SimCollectorTarget::Load);
                        app.toast = Some((
                            false,
                            "Click a 3D face in the viewport to assign Structural Load"
                                .to_string(),
                        ));
                    }
                },
                span { class: "field-label", "Load Set" }
                div { class: "collector-chips",
                    if ld_face.trim().is_empty() {
                        span {
                            class: "collector-placeholder",
                            "Click face in viewport..."
                        }
                    } else {
                        span { class: "collector-chip",
                            span { "{ld_face}" }
                            button {
                                class: "collector-chip-remove",
                                title: "Clear Load Target",
                                onclick: move |evt| {
                                    evt.stop_propagation();
                                    let mut app = state.write();
                                    app.sim_setup.reconcile_legacy_sync();
                                    if app.sim_setup.loads.is_empty() {
                                        app.sim_setup.load_set.clear();
                                    } else {
                                        let idx = ld_idx.min(app.sim_setup.loads.len() - 1);
                                        app.sim_setup.active_load_idx = idx;
                                        app.sim_setup.loads[idx]
                                            .target
                                            .set_primary_face(String::new());
                                        app.sim_setup.sync_items_to_legacy();
                                    }
                                    app.update_sim_overlay_arrows();
                                    app.bump_sketch_revision();
                                    sync_bridge(&bridge.read(), &app);
                                },
                                "×"
                            }
                        }
                    }
                }
            }
        }
        match &ld_target {
            SimTargetRegion::CircularPatch {
                center_mm,
                diameter_mm,
                ..
            } => rsx! {
                UnitExprInput {
                    key: "patch-diam-{ld_idx}",
                    label: "Patch ØD".to_owned(),
                    value: format!("{diameter_mm:.1}"),
                    unit: "mm".to_owned(),
                    on_input: move |raw: String| {
                        let mut app = state.write();
                        if let Ok(v) = app.eval_inline_expr(
                            &raw,
                            Some(Dimension::LENGTH),
                            Unit::Mm,
                        ) && v > 0.0
                        {
                            let item = ensure_load_at_mut(&mut app, ld_idx);
                            if let SimTargetRegion::CircularPatch {
                                ref mut diameter_mm,
                                ..
                            } = item.target
                            {
                                *diameter_mm = v;
                            }
                            commit_sim_item_edit(&mut app, &bridge);
                        }
                    },
                }
                for (c_idx, c_lbl) in [(0_usize, "Center X"), (1_usize, "Center Y"), (2_usize, "Center Z")] {
                    UnitExprInput {
                        key: "patch-c-{ld_idx}-{c_idx}",
                        label: c_lbl.to_owned(),
                        value: format!("{:.1}", center_mm[c_idx]),
                        unit: "mm".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(
                                &raw,
                                Some(Dimension::LENGTH),
                                Unit::Mm,
                            ) {
                                let item = ensure_load_at_mut(&mut app, ld_idx);
                                if let SimTargetRegion::CircularPatch {
                                    ref mut center_mm,
                                    ..
                                } = item.target
                                {
                                    center_mm[c_idx] = v;
                                }
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                }
            },
            SimTargetRegion::RectPatch {
                center_mm,
                width_mm,
                height_mm,
                ..
            } => rsx! {
                UnitExprInput {
                    key: "rpatch-w-{ld_idx}",
                    label: "Width W".to_owned(),
                    value: format!("{width_mm:.1}"),
                    unit: "mm".to_owned(),
                    on_input: move |raw: String| {
                        let mut app = state.write();
                        if let Ok(v) = app.eval_inline_expr(
                            &raw,
                            Some(Dimension::LENGTH),
                            Unit::Mm,
                        ) && v > 0.0
                        {
                            let item = ensure_load_at_mut(&mut app, ld_idx);
                            if let SimTargetRegion::RectPatch {
                                ref mut width_mm,
                                ..
                            } = item.target
                            {
                                *width_mm = v;
                            }
                            commit_sim_item_edit(&mut app, &bridge);
                        }
                    },
                }
                UnitExprInput {
                    label: "Height H".to_owned(),
                    value: format!("{height_mm:.1}"),
                    unit: "mm".to_owned(),
                    on_input: move |raw: String| {
                        let mut app = state.write();
                        if let Ok(v) = app.eval_inline_expr(
                            &raw,
                            Some(Dimension::LENGTH),
                            Unit::Mm,
                        ) && v > 0.0
                        {
                            let item = ensure_load_at_mut(&mut app, ld_idx);
                            if let SimTargetRegion::RectPatch {
                                ref mut height_mm,
                                ..
                            } = item.target
                            {
                                *height_mm = v;
                            }
                            commit_sim_item_edit(&mut app, &bridge);
                        }
                    },
                }
                for (c_idx, c_lbl) in [(0_usize, "Center X"), (1_usize, "Center Y"), (2_usize, "Center Z")] {
                    UnitExprInput {
                        key: "rpatch-c-{ld_idx}-{c_idx}",
                        label: c_lbl.to_owned(),
                        value: format!("{:.1}", center_mm[c_idx]),
                        unit: "mm".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(
                                &raw,
                                Some(Dimension::LENGTH),
                                Unit::Mm,
                            ) {
                                let item = ensure_load_at_mut(&mut app, ld_idx);
                                if let SimTargetRegion::RectPatch {
                                    ref mut center_mm,
                                    ..
                                } = item.target
                                {
                                    center_mm[c_idx] = v;
                                }
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                }
            },
            SimTargetRegion::Point { pos_mm } => rsx! {
                for (c_idx, c_lbl) in [(0_usize, "Point X"), (1_usize, "Point Y"), (2_usize, "Point Z")] {
                    UnitExprInput {
                        key: "pt-pos-{ld_idx}-{c_idx}",
                        label: c_lbl.to_owned(),
                        value: format!("{:.1}", pos_mm[c_idx]),
                        unit: "mm".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(
                                &raw,
                                Some(Dimension::LENGTH),
                                Unit::Mm,
                            ) {
                                let item = ensure_load_at_mut(&mut app, ld_idx);
                                if let SimTargetRegion::Point { ref mut pos_mm } = item.target {
                                    pos_mm[c_idx] = v;
                                }
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                }
            },
            _ => rsx! {},
        }
        div { class: "field-row",
            span { class: "field-label", "Direction" }
            PopoverSelect {
                id: "sim.load_direction".to_owned(),
                label: String::new(),
                options: load_dir_options,
                selected: if load_dir_enabled {
                    ld_dir.label().to_owned()
                } else {
                    SimLoadDirection::NormalToFace.label().to_owned()
                },
                disabled: !load_dir_enabled,
                compact: true,
                preferred_width: Some(220.0),
                on_select: move |label: String| {
                    if let Some(dir) = SimLoadDirection::ALL
                        .into_iter()
                        .find(|d| d.label() == label)
                    {
                        let mut app = state.write();
                        let item = ensure_load_at_mut(&mut app, ld_idx);
                        let f = item.force_n;
                        let mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2])
                            .sqrt()
                            .max(1.0);
                        item.direction = dir;
                        if let Some(u) = dir.cardinal_unit() {
                            item.force_n = [u[0] * mag, u[1] * mag, u[2] * mag];
                        }
                        commit_sim_item_edit(&mut app, &bridge);
                    }
                },
            }
        }
        if load_dir_enabled && ld_dir == SimLoadDirection::CustomVector {
            UnitExprInput {
                key: "load-fx-{ld_idx}",
                label: "Fx".to_owned(),
                value: format!("{:.1}", ld_force[0]),
                unit: "N".to_owned(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_expr(
                        &raw,
                        Some(Dimension::FORCE),
                        Unit::Newton,
                    ) {
                        let item = ensure_load_at_mut(&mut app, ld_idx);
                        item.force_n[0] = v;
                        commit_sim_item_edit(&mut app, &bridge);
                    }
                },
            }
            UnitExprInput {
                label: "Fy".to_owned(),
                value: format!("{:.1}", ld_force[1]),
                unit: "N".to_owned(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_expr(
                        &raw,
                        Some(Dimension::FORCE),
                        Unit::Newton,
                    ) {
                        let item = ensure_load_at_mut(&mut app, ld_idx);
                        item.force_n[1] = v;
                        commit_sim_item_edit(&mut app, &bridge);
                    }
                },
            }
            UnitExprInput {
                id: Some("sim.force_fz".to_owned()),
                label: "Fz".to_owned(),
                value: format!("{:.1}", ld_force[2]),
                unit: "N".to_owned(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_expr(
                        &raw,
                        Some(Dimension::FORCE),
                        Unit::Newton,
                    ) {
                        let item = ensure_load_at_mut(&mut app, ld_idx);
                        item.force_n[2] = v;
                        commit_sim_item_edit(&mut app, &bridge);
                    }
                },
            }
        } else {
            UnitExprInput {
                id: Some("sim.force_fz".to_owned()),
                key: "load-mag-{ld_idx}",
                label: ld_kind.field_label().to_owned(),
                value: load_mag_value,
                unit: ld_kind.unit_label().to_owned(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    let (dim, unit) = sim_load_mag_dim_unit(ld_kind);
                    if let Ok(v) = app.eval_inline_expr(&raw, dim, unit) {
                        let item = ensure_load_at_mut(&mut app, ld_idx);
                        apply_active_load_scalar(item, v);
                        commit_sim_item_edit(&mut app, &bridge);
                    }
                },
                on_commit: move |raw: String| {
                    let mut app = state.write();
                    let (dim, unit) = sim_load_mag_dim_unit(ld_kind);
                    match app.eval_inline_expr(&raw, dim, unit) {
                        Ok(v) => {
                            let item = ensure_load_at_mut(&mut app, ld_idx);
                            apply_active_load_scalar(item, v);
                            commit_sim_item_edit(&mut app, &bridge);
                        }
                        Err(err) => {
                            app.toast = Some((true, format!("{err}")));
                        }
                    }
                },
            }
        }
        if let Some(ref ld) = ld_owned {
            match ld.kind {
                SimLoadKind::Hydrostatic => rsx! {
                    UnitExprInput {
                        key: "hydro-rho-{ld_idx}",
                        label: "Density ρ".to_owned(),
                        value: format!("{:.0}", ld.fluid_density_kg_m3),
                        unit: "kg/m³".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(
                                &raw,
                                Some(Dimension::DIMENSIONLESS),
                                Unit::Dimensionless,
                            ) && v >= 0.0
                            {
                                let item = ensure_load_at_mut(&mut app, ld_idx);
                                item.fluid_density_kg_m3 = v;
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                    div { class: "checkbox-group",
                        button {
                            class: "checkbox-row",
                            onclick: move |_| {
                                let mut app = state.write();
                                let item = ensure_load_at_mut(&mut app, ld_idx);
                                item.compressive_only = !item.compressive_only;
                                commit_sim_item_edit(&mut app, &bridge);
                            },
                            span {
                                class: if ld.compressive_only { "checkbox-box checked" } else { "checkbox-box" },
                                if ld.compressive_only { "✓" }
                            }
                            span { class: "checkbox-label", "Compressive Only" }
                        }
                    }
                },
                SimLoadKind::Bearing => rsx! {
                    PopoverSelect {
                        id: "sim.bearing_profile".to_owned(),
                        label: "Profile".to_owned(),
                        options: vec![
                            SelectOption::new("Cosine", "Cosine"),
                            SelectOption::new("Parabolic", "Parabolic"),
                        ],
                        selected: match ld.bearing_profile {
                            BearingProfile::Parabolic => "Parabolic".to_owned(),
                            _ => "Cosine".to_owned(),
                        },
                        compact: true,
                        preferred_width: Some(220.0),
                        on_select: move |lbl: String| {
                            let mut app = state.write();
                            let item = ensure_load_at_mut(&mut app, ld_idx);
                            item.bearing_profile = if lbl == "Parabolic" {
                                BearingProfile::Parabolic
                            } else {
                                BearingProfile::Cosine
                            };
                            commit_sim_item_edit(&mut app, &bridge);
                        },
                    }
                },
                SimLoadKind::Torque => rsx! {
                    PopoverSelect {
                        id: "sim.torque_coupling".to_owned(),
                        label: "Coupling".to_owned(),
                        options: vec![
                            SelectOption::new("Consistent Couple", "Consistent Couple"),
                            SelectOption::new("Rigid RBE2", "Rigid RBE2"),
                            SelectOption::new("Distributing RBE3", "Distributing RBE3"),
                        ],
                        selected: match ld.torque_coupling {
                            TorqueCoupling::ConsistentCouple => "Consistent Couple".to_owned(),
                            TorqueCoupling::RigidRbe2 => "Rigid RBE2".to_owned(),
                            TorqueCoupling::DistributingRbe3 => "Distributing RBE3".to_owned(),
                        },
                        compact: true,
                        preferred_width: Some(220.0),
                        on_select: move |lbl: String| {
                            let mut app = state.write();
                            let item = ensure_load_at_mut(&mut app, ld_idx);
                            item.torque_coupling = match lbl.as_str() {
                                "Rigid RBE2" => TorqueCoupling::RigidRbe2,
                                "Distributing RBE3" => TorqueCoupling::DistributingRbe3,
                                _ => TorqueCoupling::ConsistentCouple,
                            };
                            commit_sim_item_edit(&mut app, &bridge);
                        },
                    }
                },
                SimLoadKind::RemoteForce => rsx! {
                    for (idx_m, m_lbl) in [(0_usize, "Mx"), (1_usize, "My"), (2_usize, "Mz")] {
                        UnitExprInput {
                            key: "remote-m-{ld_idx}-{idx_m}",
                            label: m_lbl.to_owned(),
                            value: format!("{:.1}", ld.remote_moment_nm[idx_m]),
                            unit: "N·m".to_owned(),
                            on_input: move |raw: String| {
                                let mut app = state.write();
                                if let Ok(v) = app.eval_inline_expr(
                                    &raw,
                                    Some(Dimension::DIMENSIONLESS),
                                    Unit::Dimensionless,
                                ) {
                                    let item = ensure_load_at_mut(&mut app, ld_idx);
                                    item.remote_moment_nm[idx_m] = v;
                                    commit_sim_item_edit(&mut app, &bridge);
                                }
                            },
                        }
                    }
                    for (idx_r, r_lbl) in [(0_usize, "Ref X"), (1_usize, "Ref Y"), (2_usize, "Ref Z")] {
                        UnitExprInput {
                            key: "remote-ref-{ld_idx}-{idx_r}",
                            label: r_lbl.to_owned(),
                            value: format!("{:.1}", ld.ref_point_mm[idx_r]),
                            unit: "mm".to_owned(),
                            on_input: move |raw: String| {
                                let mut app = state.write();
                                if let Ok(v) = app.eval_inline_expr(
                                    &raw,
                                    Some(Dimension::LENGTH),
                                    Unit::Mm,
                                ) {
                                    let item = ensure_load_at_mut(&mut app, ld_idx);
                                    item.ref_point_mm[idx_r] = v;
                                    commit_sim_item_edit(&mut app, &bridge);
                                }
                            },
                        }
                    }
                },
                SimLoadKind::Centrifugal => rsx! {
                    UnitExprInput {
                        key: "cent-alpha-{ld_idx}",
                        label: "Alpha α".to_owned(),
                        value: format!("{:.1}", ld.alpha_rad_s2),
                        unit: "rad/s²".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(
                                &raw,
                                Some(Dimension::DIMENSIONLESS),
                                Unit::Dimensionless,
                            ) {
                                let item = ensure_load_at_mut(&mut app, ld_idx);
                                item.alpha_rad_s2 = v;
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                },
                _ => rsx! {},
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_drawing_scale_expr, strip_matching_unit_suffix};
    use crate::state::StudioState;

    #[test]
    fn strip_matching_unit_suffix_removes_trailing_badge_unit_only() {
        assert_eq!(strip_matching_unit_suffix("20.0 mm", "mm"), "20.0");
        assert_eq!(strip_matching_unit_suffix("10mm", "mm"), "10");
        assert_eq!(strip_matching_unit_suffix("360.0 deg", "deg"), "360.0");
        assert_eq!(
            strip_matching_unit_suffix("width * 0.5", "mm"),
            "width * 0.5"
        );
        assert_eq!(strip_matching_unit_suffix("20 in", "mm"), "20 in");
        assert_eq!(strip_matching_unit_suffix("through", "mm"), "through");
    }

    #[test]
    fn parse_drawing_scale_expr_supports_ratios_expressions_and_rejects_invalid() {
        let app = StudioState::blank();
        assert_eq!(parse_drawing_scale_expr(&app, "1:2"), Some(0.5));
        assert_eq!(parse_drawing_scale_expr(&app, "2:1"), Some(2.0));
        assert_eq!(parse_drawing_scale_expr(&app, "1/2"), Some(0.5));
        assert_eq!(parse_drawing_scale_expr(&app, "0.25"), Some(0.25));
        assert_eq!(parse_drawing_scale_expr(&app, "0"), None);
        assert_eq!(parse_drawing_scale_expr(&app, "-1"), None);
        assert_eq!(parse_drawing_scale_expr(&app, "1:0"), None);
        assert_eq!(parse_drawing_scale_expr(&app, "10 mm"), None);
        assert_eq!(parse_drawing_scale_expr(&app, "1:2:3"), None);
    }
}
