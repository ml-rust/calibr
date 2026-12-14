use calibr::model::BodyId;
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use super::assembly_drawing::{
    render_assembly_bom, render_assembly_interference, render_drawing_setup, render_exploded_view,
    render_mold_tooling, render_surface_knit,
};
use super::diagnostics::render_diagnostics;
use super::part::{render_feature_builder, render_feature_edit};
use super::sim::{dispatch_fea_study, dispatch_sim_mesh, render_sim_setup};
use super::tool_setup::render_tool_setup;
use crate::components::cam_panel::CamPanel;
use crate::components::design_study_panel::DesignStudyPanel;
use crate::components::ergo_panel::ErgoPanel;
use crate::components::motion_panel::MotionPanel;
use crate::components::print_preflight_panel::PrintPreflightPanel;
use crate::components::render_studio_panel::RenderStudioPanel;
use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::state::{InspectorPanel, SimSetupTab, StudioState};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

/// Right contextual inspector panel (`264 px`).
#[component]
pub fn Inspector() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mounted_nodes = use_context::<LiveMountedNodes>();
    let sim_mat_editing = use_signal(|| Option::<BodyId>::None);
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
                    InspectorPanel::FeatureEdit {
                        fields, mode_chips, ..
                    } => render_feature_edit(state, bridge, fields, mode_chips),
                    InspectorPanel::FeatureBuilder(fb) => render_feature_builder(
                        state,
                        bridge,
                        mounted_nodes,
                        fb,
                        active_part_collector,
                        scene_bodies,
                    ),
                    diag @ (InspectorPanel::DirectEdit { .. }
                    | InspectorPanel::HealReport(_)
                    | InspectorPanel::Measure(_)
                    | InspectorPanel::CstDiff { .. }
                    | InspectorPanel::ErrorDetail { .. }
                    | InspectorPanel::ModelStoreDrawer { .. }) => {
                        render_diagnostics(state, bridge, diag, measure_mass)
                    }
                    InspectorPanel::SimSetup => render_sim_setup(
                        state,
                        bridge,
                        mounted_nodes,
                        sim_mat_editing,
                        sim_setup,
                        active_sim_collector,
                        sim_body_rows,
                    ),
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
                        render_mold_tooling(state, bridge, report, pull_direction, min_draft_deg)
                    }
                    InspectorPanel::SurfaceKnit {
                        free_edges,
                        tolerance_mm,
                        thicken_mm,
                        open_body_count,
                    } => render_surface_knit(
                        state,
                        bridge,
                        free_edges,
                        tolerance_mm,
                        thicken_mm,
                        open_body_count,
                    ),
                    InspectorPanel::ExplodedView => render_exploded_view(
                        state,
                        bridge,
                        explode_steps,
                        explode_factor,
                        explode_selected_step,
                        explode_draft_body_id,
                        explode_draft_axis,
                        explode_draft_distance_text,
                        scene_bodies,
                    ),
                    InspectorPanel::ToolSetup(ts) => render_tool_setup(
                        state,
                        bridge,
                        mounted_nodes,
                        ts,
                        active_part_collector,
                        scene_bodies,
                        assembly_mates,
                        sketch_names,
                        active_flat_summary,
                    ),
                    InspectorPanel::AssemblyBom => {
                        render_assembly_bom(state, bridge, assembly_bom_kind, assembly_last_bom)
                    }
                    InspectorPanel::AssemblyInterference => {
                        render_assembly_interference(state, bridge, assembly_last_interference)
                    }
                    InspectorPanel::DrawingSetup => render_drawing_setup(
                        state,
                        bridge,
                        paper_sheets,
                        active_sheet_index,
                        drawing_setup_tab,
                    ),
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
