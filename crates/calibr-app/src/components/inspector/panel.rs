use calibr::model::BodyId;
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use super::assembly_drawing::{
    render_assembly_bom, render_assembly_interference, render_drawing_setup, render_exploded_view,
    render_mold_tooling, render_surface_knit,
};
use super::diagnostics::render_diagnostics;
use super::part::{
    render_body_inspector, render_feature_builder, render_feature_edit, render_sketch_inspector,
};
use super::sim::{render_sim_setup_inspector, sim_inspector_header};
use super::tool_setup::render_tool_setup;
use crate::components::cam_panel::CamPanel;
use crate::components::design_study_panel::DesignStudyPanel;
use crate::components::ergo_panel::ErgoPanel;
use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::motion_panel::MotionPanel;
use crate::components::print_preflight_panel::PrintPreflightPanel;
use crate::components::render_studio_panel::RenderStudioPanel;
use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::state::{InspectorPanel, StudioState};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

/// Right contextual inspector panel (`264 px`).
#[component]
pub fn Inspector() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mounted_nodes = use_context::<LiveMountedNodes>();
    let (
        panel,
        has_docked,
        contextual_sketch,
        contextual_body,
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
        let has_docked = app.has_docked_inspector();
        let contextual_sketch = app
            .is_contextual_sketch_inspector_active()
            .then(|| (app.active_sketch_title(), app.active_sketch.is_some()));
        let contextual_body = if contextual_sketch.is_none() {
            app.is_contextual_body_inspector_active().map(|bid| {
                let title = app
                    .bodies
                    .iter()
                    .find(|b| b.id == bid)
                    .map(|b| b.label.clone())
                    .or_else(|| app.scene.bodies.get(&BodyId(bid)).map(|b| b.name.clone()))
                    .unwrap_or_else(|| format!("Body {bid}"));
                (bid, title)
            })
        } else {
            None
        };
        (
            app.inspector.clone(),
            has_docked,
            contextual_sketch,
            contextual_body,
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

    if !has_docked {
        return rsx! {};
    }

    let is_sim_setup = matches!(panel, InspectorPanel::SimSetup);
    let (header_icon, header_title) = if let Some((ref sk_title, _)) = contextual_sketch {
        (Some(CadIcon::Sketch), sk_title.clone())
    } else if let Some((_, ref body_title)) = contextual_body {
        (Some(CadIcon::Part), body_title.clone())
    } else {
        match &panel {
            InspectorPanel::FeatureEdit { title, .. }
            | InspectorPanel::DirectEdit { title, .. }
            | InspectorPanel::ErrorDetail { title, .. } => (None, title.clone()),
            InspectorPanel::FeatureBuilder(fb) => (None, fb.kind.title().to_string()),
            InspectorPanel::HealReport(_) => (None, "STEP Healing Report".to_string()),
            InspectorPanel::Measure(_) => (None, "Measurement Probe".to_string()),
            InspectorPanel::CstDiff { .. } => (None, "CST Revision Diff".to_string()),
            InspectorPanel::ModelStoreDrawer { .. } => (None, "Topology & Store".to_string()),
            InspectorPanel::SimSetup => {
                let (icon, title) = sim_inspector_header(&sim_setup, &sim_body_rows);
                (Some(icon), title)
            }
            InspectorPanel::DesignStudy => (None, "Design Study & Optimization".to_string()),
            InspectorPanel::SurfaceKnit { .. } => (None, "Surface Knit & Thicken".to_string()),
            InspectorPanel::MoldTooling(_) => (None, "Mold Tooling & Draft".to_string()),
            InspectorPanel::ExplodedView => (None, "Exploded View".to_string()),
            InspectorPanel::AssemblyBom => (None, "Bill of Materials".to_string()),
            InspectorPanel::AssemblyInterference => (None, "Interference & Clearance".to_string()),
            InspectorPanel::DrawingSetup => (None, "Drawing Sheet Setup".to_string()),
            InspectorPanel::RenderStudio => (None, "Render Studio".to_string()),
            InspectorPanel::Ergonomics => (None, "Ergonomic Analysis".to_string()),
            InspectorPanel::PrintPreflight => (None, "3D Print Pre-Flight".to_string()),
            InspectorPanel::CamSetup => (None, "CAM Workbench".to_string()),
            InspectorPanel::MotionSetup => (None, "Motion / MBD".to_string()),
            InspectorPanel::ToolSetup(ts) => (None, ts.kind.title().to_string()),
            InspectorPanel::Hidden | InspectorPanel::ExportModal { .. } => (None, String::new()),
        }
    };

    let scroll_cls = if is_sim_setup {
        "inspector-scroll sim-inspector-scroll"
    } else {
        "inspector-scroll"
    };

    rsx! {
        aside { class: "right-inspector",
            div { class: "inspector-header",
                div {
                    style: "display: inline-flex; align-items: center; gap: 8px; min-width: 0; flex: 1;",
                    if let Some(icon) = header_icon {
                        span {
                            style: "display: inline-flex; align-items: center; color: var(--accent); flex-shrink: 0;",
                            CadIconSvg { icon, size: 16 }
                        }
                    }
                    span { class: "inspector-title", "{header_title}" }
                }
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

            div { class: "{scroll_cls}",
                if let Some((sk_title, has_live_sketch)) = contextual_sketch {
                    {render_sketch_inspector(
                        state,
                        bridge,
                        mounted_nodes,
                        (!has_live_sketch).then_some(sk_title),
                    )}
                } else if let Some((body_id, _)) = contextual_body {
                    {render_body_inspector(state, bridge, mounted_nodes, body_id)}
                } else {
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
                    InspectorPanel::SimSetup => render_sim_setup_inspector(
                        state,
                        bridge,
                        mounted_nodes,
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
            }
        }
    }
}
