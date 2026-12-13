//! Context-sensitive Right Inspector (`264 px`, hidden when idle or `ExportModal`)
//! for Feature Edit, Direct Edit, STEP Healing, Measurement, CST Diff, Error Detail, and Model Store.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::AtomicBool;

use calibr::model::{Dimension, Unit};
use calibr::sim::ElementOrder;
use calibr::view::FeaPlotMode;
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::components::design_study_panel::DesignStudyPanel;
use crate::components::ergo_panel::ErgoPanel;
use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::print_preflight_panel::PrintPreflightPanel;
use crate::components::render_studio_panel::RenderStudioPanel;
use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::components::widgets::{NumericSlider, PopoverSelect, SelectOption, UnitExprInput};
use crate::state::{
    FeatureBuilderKind, InspectorPanel, SimCollectorTarget, SimLoadDirection, SimLoadKind,
    SimStudyKind, StudioState, ToolSetupKind, explode_axis_from_label, explode_axis_label,
};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

/// Right contextual inspector panel (`264 px`).
#[component]
pub fn Inspector() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mounted_nodes = use_context::<LiveMountedNodes>();
    let (
        panel,
        sim_setup,
        active_sim_collector,
        pull_direction,
        min_draft_deg,
        explode_steps,
        explode_factor,
        explode_selected_step,
        explode_draft_body_id,
        explode_draft_axis,
        explode_draft_distance_text,
        scene_bodies,
    ) = {
        let app = state.read();
        let body_list: Vec<(u64, String)> = app
            .scene
            .bodies
            .iter()
            .map(|(bid, b)| (bid.0, b.name.clone()))
            .collect();
        (
            app.inspector.clone(),
            app.sim_setup.clone(),
            app.active_sim_collector,
            app.scene.pull_direction,
            app.scene.min_draft_deg,
            app.explode_steps.clone(),
            app.explode_factor,
            app.explode_selected_step,
            app.explode_draft_body_id,
            app.explode_draft_axis.clone(),
            app.explode_draft_distance_text.clone(),
            body_list,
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
        InspectorPanel::RenderStudio => "Render Studio".to_string(),
        InspectorPanel::Ergonomics => "Ergonomic Analysis".to_string(),
        InspectorPanel::PrintPreflight => "3D Print Pre-Flight".to_string(),
        InspectorPanel::ToolSetup(ts) => ts.kind.title().to_string(),
        InspectorPanel::Hidden | InspectorPanel::ExportModal { .. } => String::new(),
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

            div { class: "inspector-scroll",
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
                        let show_chamfer_d2 = fb.kind == FeatureBuilderKind::Chamfer;
                        let show_edge_modes = matches!(
                            fb.kind,
                            FeatureBuilderKind::Fillet | FeatureBuilderKind::Chamfer
                        );
                        let show_symmetric = matches!(
                            fb.kind,
                            FeatureBuilderKind::Extrude | FeatureBuilderKind::Cut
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

                        rsx! {
                            div { class: "inspector-card",
                                div {
                                    class: "inspector-target-summary",
                                    "{fb.target_summary}"
                                }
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
                                if show_blank_dims || show_revolve_dims || show_hole_depth || show_chamfer_d2 {
                                    UnitExprInput {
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
                                if show_symmetric || show_merge {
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
                                    }
                                }
                                if show_through_all {
                                    div { class: "checkbox-group",
                                        button {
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
                                span { class: "field-value", "{m.min_distance_mm:.3} mm" }
                            }
                            if let Some(center) = m.center_distance_mm {
                                div { class: "readout-row",
                                    span { class: "field-label", "Center Dist" }
                                    span { class: "field-value", "{center:.3} mm" }
                                }
                            }
                            if let Some(max_d) = m.max_distance_mm {
                                div { class: "readout-row",
                                    span { class: "field-label", "Max Distance" }
                                    span { class: "field-value", "{max_d:.3} mm" }
                                }
                            }
                            div { class: "readout-row field-stacked",
                                span { class: "field-label", "dX / dY / dZ" }
                                span {
                                    class: "field-value",
                                    "{m.delta_xyz_mm[0]:.2}, {m.delta_xyz_mm[1]:.2}, {m.delta_xyz_mm[2]:.2}"
                                }
                            }
                            if let Some(ang) = m.angle_deg {
                                div { class: "readout-row",
                                    span { class: "field-label", "Angle" }
                                    span { class: "field-value", "{ang:.2}°" }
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
                        let load_kind_options: Vec<SelectOption> = SimLoadKind::ALL
                            .iter()
                            .map(|kind| {
                                SelectOption::new(kind.label(), kind.label())
                                    .with_semantic_id(format!("sim.load_kind.{}", kind.slug()))
                            })
                            .collect();
                        let load_dir_options: Vec<SelectOption> = SimLoadDirection::ALL
                            .iter()
                            .map(|dir| {
                                SelectOption::new(dir.label(), dir.label())
                                    .with_semantic_id(format!("sim.load_direction.{}", dir.slug()))
                            })
                            .collect();
                        let load_dir_enabled = matches!(
                            sim_setup.load_kind,
                            SimLoadKind::DistributedForce | SimLoadKind::PointForce
                        );
                        let load_mag_val = {
                            let f = sim_setup.load_force_n;
                            let mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
                            match sim_setup.load_kind {
                                SimLoadKind::DistributedForce
                                | SimLoadKind::PointForce
                                | SimLoadKind::Bearing
                                | SimLoadKind::RemoteForce => {
                                    match sim_setup.load_direction {
                                        SimLoadDirection::GlobalNegZ
                                        | SimLoadDirection::GlobalPosZ => {
                                            format!("{:.1}", f[2])
                                        }
                                        SimLoadDirection::GlobalNegX
                                        | SimLoadDirection::GlobalPosX => {
                                            format!("{:.1}", f[0])
                                        }
                                        SimLoadDirection::GlobalNegY
                                        | SimLoadDirection::GlobalPosY => {
                                            format!("{:.1}", f[1])
                                        }
                                        SimLoadDirection::NormalToFace
                                        | SimLoadDirection::CustomVector => {
                                            format!("{mag:.1}")
                                        }
                                    }
                                }
                                SimLoadKind::Pressure | SimLoadKind::Hydrostatic => {
                                    format!("{:.2}", sim_setup.load_pressure_mpa)
                                }
                                SimLoadKind::Torque => format!("{:.1}", sim_setup.load_torque_nm),
                                SimLoadKind::Gravity => "9.81".to_owned(),
                                SimLoadKind::Centrifugal => "0.0".to_owned(),
                            }
                        };
                        let load_mag_value = load_mag_val;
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
                        };
                        rsx! {
                            div { class: "inspector-card sim-setup-card",
                                div { class: "sim-section-head",
                                    span { "Study & Material" }
                                }
                                PopoverSelect {
                                    id: "sim.study_kind".to_owned(),
                                    label: "Study".to_owned(),
                                    options: study_options,
                                    selected: sim_setup.study_kind.label().to_owned(),
                                    compact: true,
                                    preferred_width: Some(220.0),
                                    on_select: move |label: String| {
                                        if let Some(study) = SimStudyKind::ALL
                                            .into_iter()
                                            .find(|k| k.label() == label)
                                        {
                                            state.write().sim_setup.study_kind = study;
                                        }
                                    },
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "Material" }
                                    button {
                                        id: "sim.material",
                                        class: "material-picker-trigger",
                                        onmounted: move |evt| {
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "sim.material",
                                                evt.data(),
                                            );
                                        },
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            app.open_popover_id = None;
                                            app.material_library_modal.open = true;
                                            app.material_library_modal.category = "all".to_owned();
                                            app.material_library_modal.search.clear();
                                            app.material_library_modal.preview_slug =
                                                app.sim_setup.material_id.clone();
                                        },
                                        span { class: "material-picker-value", "{sim_setup.material_name}" }
                                        span { class: "material-picker-cue", "Library ▾" }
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
                            UnitExprInput {
                                label: "E".to_owned(),
                                value: format!("{:.0}", sim_setup.youngs_modulus_mpa),
                                unit: "MPa".to_owned(),
                                on_input: move |raw: String| {
                                    let mut app = state.write();
                                    if let Ok(v) = app.eval_inline_expr(
                                        &raw,
                                        Some(Dimension::PRESSURE),
                                        Unit::MegaPascal,
                                    ) && v > 0.0
                                    {
                                        app.sim_setup.youngs_modulus_mpa = v;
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
                                            app.sim_setup.youngs_modulus_mpa = v;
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
                                value: format!("{:.3}", sim_setup.poissons_ratio),
                                unit: "ratio".to_owned(),
                                on_input: move |raw: String| {
                                    let mut app = state.write();
                                    if let Ok(v) = app.eval_inline_expr(
                                        &raw,
                                        Some(Dimension::DIMENSIONLESS),
                                        Unit::Dimensionless,
                                    ) && (0.01..0.49).contains(&v)
                                    {
                                        app.sim_setup.poissons_ratio = v;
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
                                            app.sim_setup.poissons_ratio = v;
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
                                value: format!("{:.1}", sim_setup.yield_mpa),
                                unit: "MPa".to_owned(),
                                on_input: move |raw: String| {
                                    let mut app = state.write();
                                    if let Ok(v) = app.eval_inline_expr(
                                        &raw,
                                        Some(Dimension::PRESSURE),
                                        Unit::MegaPascal,
                                    ) && v > 0.0
                                    {
                                        app.sim_setup.yield_mpa = v;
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
                                            app.sim_setup.yield_mpa = v;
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
                                    if app.active_sim_collector == Some(SimCollectorTarget::Fixed) {
                                        app.active_sim_collector = None;
                                    } else {
                                        app.active_sim_collector = Some(SimCollectorTarget::Fixed);
                                        app.toast = Some((
                                            false,
                                            "Click a 3D face in the viewport to assign Fixed Support"
                                                .to_string(),
                                        ));
                                    }
                                },
                                span { class: "field-label", "Fixed Set" }
                                div { class: "collector-chips",
                                    if sim_setup.fixed_set.trim().is_empty() {
                                        span {
                                            class: "collector-placeholder",
                                            "Click face in viewport..."
                                        }
                                    } else {
                                        span { class: "collector-chip",
                                            span { "{sim_setup.fixed_set}" }
                                            button {
                                                class: "collector-chip-remove",
                                                title: "Clear Fixed Support",
                                                onclick: move |evt| {
                                                    evt.stop_propagation();
                                                    let mut app = state.write();
                                                    app.sim_setup.fixed_set.clear();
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
                                    if sim_setup.load_set.trim().is_empty() {
                                        span {
                                            class: "collector-placeholder",
                                            "Click face in viewport..."
                                        }
                                    } else {
                                        span { class: "collector-chip",
                                            span { "{sim_setup.load_set}" }
                                            button {
                                                class: "collector-chip-remove",
                                                title: "Clear Load Set",
                                                onclick: move |evt| {
                                                    evt.stop_propagation();
                                                    let mut app = state.write();
                                                    app.sim_setup.load_set.clear();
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
                            PopoverSelect {
                                id: "sim.load_kind".to_owned(),
                                label: "Load Type".to_owned(),
                                options: load_kind_options,
                                selected: sim_setup.load_kind.label().to_owned(),
                                compact: true,
                                preferred_width: Some(220.0),
                                on_select: move |label: String| {
                                    if let Some(kind) = SimLoadKind::ALL
                                        .into_iter()
                                        .find(|k| k.label() == label)
                                    {
                                        let mut app = state.write();
                                        app.sim_setup.load_kind = kind;
                                        app.update_sim_overlay_arrows();
                                        app.bump_sketch_revision();
                                        sync_bridge(&bridge.read(), &app);
                                    }
                                },
                            }
                            PopoverSelect {
                                id: "sim.load_direction".to_owned(),
                                label: "Direction".to_owned(),
                                options: load_dir_options,
                                selected: if load_dir_enabled {
                                    sim_setup.load_direction.label().to_owned()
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
                                        let f = app.sim_setup.load_force_n;
                                        let mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2])
                                            .sqrt()
                                            .max(1.0);
                                        app.sim_setup.load_direction = dir;
                                        if let Some(u) = dir.cardinal_unit() {
                                            app.sim_setup.load_force_n =
                                                [u[0] * mag, u[1] * mag, u[2] * mag];
                                        }
                                        app.update_sim_overlay_arrows();
                                        app.bump_sketch_revision();
                                        sync_bridge(&bridge.read(), &app);
                                    }
                                },
                            }
                            if load_dir_enabled
                                && sim_setup.load_direction == SimLoadDirection::CustomVector
                            {
                                UnitExprInput {
                                    label: "Fx".to_owned(),
                                    value: format!("{:.1}", sim_setup.load_force_n[0]),
                                    unit: "N".to_owned(),
                                    on_input: move |raw: String| {
                                        let mut app = state.write();
                                        if let Ok(v) = app.eval_inline_expr(
                                            &raw,
                                            Some(Dimension::FORCE),
                                            Unit::Newton,
                                        ) {
                                            app.sim_setup.load_force_n[0] = v;
                                            app.update_sim_overlay_arrows();
                                            app.bump_sketch_revision();
                                            sync_bridge(&bridge.read(), &app);
                                        }
                                    },
                                }
                                UnitExprInput {
                                    label: "Fy".to_owned(),
                                    value: format!("{:.1}", sim_setup.load_force_n[1]),
                                    unit: "N".to_owned(),
                                    on_input: move |raw: String| {
                                        let mut app = state.write();
                                        if let Ok(v) = app.eval_inline_expr(
                                            &raw,
                                            Some(Dimension::FORCE),
                                            Unit::Newton,
                                        ) {
                                            app.sim_setup.load_force_n[1] = v;
                                            app.update_sim_overlay_arrows();
                                            app.bump_sketch_revision();
                                            sync_bridge(&bridge.read(), &app);
                                        }
                                    },
                                }
                                UnitExprInput {
                                    label: "Fz".to_owned(),
                                    value: format!("{:.1}", sim_setup.load_force_n[2]),
                                    unit: "N".to_owned(),
                                    on_input: move |raw: String| {
                                        let mut app = state.write();
                                        if let Ok(v) = app.eval_inline_expr(
                                            &raw,
                                            Some(Dimension::FORCE),
                                            Unit::Newton,
                                        ) {
                                            app.sim_setup.load_force_n[2] = v;
                                            app.update_sim_overlay_arrows();
                                            app.bump_sketch_revision();
                                            sync_bridge(&bridge.read(), &app);
                                        }
                                    },
                                }
                            } else {
                            UnitExprInput {
                                id: Some("sim.force_fz".to_owned()),
                                label: sim_setup.load_kind.field_label().to_owned(),
                                value: load_mag_value,
                                unit: sim_setup.load_kind.unit_label().to_owned(),
                                on_input: move |raw: String| {
                                    let mut app = state.write();
                                    let (dim, unit) = match app.sim_setup.load_kind {
                                        SimLoadKind::DistributedForce
                                        | SimLoadKind::PointForce
                                        | SimLoadKind::Bearing
                                        | SimLoadKind::RemoteForce => {
                                            (Some(Dimension::FORCE), Unit::Newton)
                                        }
                                        SimLoadKind::Pressure | SimLoadKind::Hydrostatic => {
                                            (Some(Dimension::PRESSURE), Unit::MegaPascal)
                                        }
                                        SimLoadKind::Torque
                                        | SimLoadKind::Gravity
                                        | SimLoadKind::Centrifugal => {
                                            (Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
                                        }
                                    };
                                    if let Ok(v) = app.eval_inline_expr(&raw, dim, unit) {
                                        match app.sim_setup.load_kind {
                                            SimLoadKind::DistributedForce
                                            | SimLoadKind::PointForce
                                            | SimLoadKind::Bearing
                                            | SimLoadKind::RemoteForce => {
                                                let dir = app.sim_setup.load_direction;
                                                apply_directed_load_magnitude(
                                                    &mut app.sim_setup.load_force_n,
                                                    dir,
                                                    v,
                                                );
                                            }
                                            SimLoadKind::Pressure | SimLoadKind::Hydrostatic => {
                                                app.sim_setup.load_pressure_mpa = v;
                                            }
                                            SimLoadKind::Torque => {
                                                app.sim_setup.load_torque_nm = v;
                                            }
                                            SimLoadKind::Gravity | SimLoadKind::Centrifugal => {}
                                        }
                                        app.sim_setup.sync_legacy_to_items();
                                        app.update_sim_overlay_arrows();
                                        app.bump_sketch_revision();
                                        sync_bridge(&bridge.read(), &app);
                                    }
                                },
                                on_commit: move |raw: String| {
                                    let mut app = state.write();
                                    let (dim, unit) = match app.sim_setup.load_kind {
                                        SimLoadKind::DistributedForce
                                        | SimLoadKind::PointForce
                                        | SimLoadKind::Bearing
                                        | SimLoadKind::RemoteForce => {
                                            (Some(Dimension::FORCE), Unit::Newton)
                                        }
                                        SimLoadKind::Pressure | SimLoadKind::Hydrostatic => {
                                            (Some(Dimension::PRESSURE), Unit::MegaPascal)
                                        }
                                        SimLoadKind::Torque
                                        | SimLoadKind::Gravity
                                        | SimLoadKind::Centrifugal => {
                                            (Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
                                        }
                                    };
                                    match app.eval_inline_expr(&raw, dim, unit) {
                                        Ok(v) => {
                                            match app.sim_setup.load_kind {
                                                SimLoadKind::DistributedForce
                                                | SimLoadKind::PointForce
                                                | SimLoadKind::Bearing
                                                | SimLoadKind::RemoteForce => {
                                                    let dir = app.sim_setup.load_direction;
                                                    apply_directed_load_magnitude(
                                                        &mut app.sim_setup.load_force_n,
                                                        dir,
                                                        v,
                                                    );
                                                }
                                                SimLoadKind::Pressure | SimLoadKind::Hydrostatic => {
                                                    app.sim_setup.load_pressure_mpa = v;
                                                }
                                                SimLoadKind::Torque => {
                                                    app.sim_setup.load_torque_nm = v;
                                                }
                                                SimLoadKind::Gravity | SimLoadKind::Centrifugal => {}
                                            }
                                            app.sim_setup.sync_legacy_to_items();
                                            app.update_sim_overlay_arrows();
                                            app.bump_sketch_revision();
                                            sync_bridge(&bridge.read(), &app);
                                        }
                                        Err(err) => {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                    }
                                },
                            }
                            }
                            div { class: "sim-actions-row",
                                button {
                                    id: "sim.mesh",
                                    class: "secondary-btn",
                                    disabled: sim_setup.is_solving,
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
                                if sim_setup.is_solving {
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
                                            thickness_mm: Some(2.0),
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
                        let primary_spec: Option<(&str, &str)> = match ts.kind {
                            ToolSetupKind::LinearPattern => Some(("Count", "")),
                            ToolSetupKind::AddBox | ToolSetupKind::SheetBaseFlange => {
                                Some(("Width", "mm"))
                            }
                            ToolSetupKind::SketchFillet => Some(("Radius", "mm")),
                            ToolSetupKind::SketchOffset => Some(("Offset", "mm")),
                            ToolSetupKind::SurfaceThicken => Some(("Thickness", "mm")),
                            ToolSetupKind::SurfaceExtend => Some(("Distance", "mm")),
                            ToolSetupKind::MeshMove => Some(("Delta X", "mm")),
                            ToolSetupKind::MeshScale => Some(("Scale", "")),
                            ToolSetupKind::MeshPlaneCut => Some(("Plane Offset", "mm")),
                            ToolSetupKind::MeshSmooth => Some(("Iterations", "")),
                            ToolSetupKind::MeshDecimate => Some(("Keep Ratio", "")),
                            ToolSetupKind::AssemblyMate
                                if ts.mode.eq_ignore_ascii_case("distance") =>
                            {
                                Some(("Distance", "mm"))
                            }
                            ToolSetupKind::SheetEdgeFlange => Some(("Length", "mm")),
                            _ => None,
                        };
                        let secondary_spec: Option<(&str, &str)> = match ts.kind {
                            ToolSetupKind::LinearPattern => Some(("Spacing", "mm")),
                            ToolSetupKind::AddBox | ToolSetupKind::SheetBaseFlange => {
                                Some(("Depth", "mm"))
                            }
                            ToolSetupKind::MeshMove => Some(("Delta Y", "mm")),
                            ToolSetupKind::SheetEdgeFlange => Some(("Angle", "deg")),
                            _ => None,
                        };
                        let tertiary_spec: Option<(&str, &str)> = match ts.kind {
                            ToolSetupKind::AddBox => Some(("Height", "mm")),
                            ToolSetupKind::SheetBaseFlange => Some(("Thickness", "mm")),
                            ToolSetupKind::MeshMove => Some(("Delta Z", "mm")),
                            ToolSetupKind::SheetEdgeFlange => Some(("Bend Radius", "mm")),
                            _ => None,
                        };
                        let axis_options: &[&str] = match ts.kind {
                            ToolSetupKind::LinearPattern | ToolSetupKind::MeshPlaneCut => {
                                &["X", "Y", "Z"]
                            }
                            ToolSetupKind::Mirror => &["YZ", "XZ", "XY"],
                            _ => &[],
                        };
                        let mode_options: &[&str] = match ts.kind {
                            ToolSetupKind::Boolean => &["Union", "Cut", "Intersect"],
                            ToolSetupKind::AssemblyMate => {
                                &["Coincident", "Concentric", "Parallel", "Distance"]
                            }
                            ToolSetupKind::SheetEdgeFlange => &["right", "left", "front", "back"],
                            _ => &[],
                        };
                        let current_axis = ts.axis.clone();
                        let current_mode = ts.mode.clone();

                        rsx! {
                            div { class: "inspector-card",
                                div {
                                    class: "inspector-target-summary",
                                    "{ts.target_summary}"
                                }
                                if primary_spec.is_none()
                                    && axis_options.is_empty()
                                    && mode_options.is_empty()
                                {
                                    div { class: "readout-row",
                                        span { class: "readout-label", "Action" }
                                        span { class: "readout-value", "{ts.kind.title()}" }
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
                    InspectorPanel::Hidden | InspectorPanel::ExportModal { .. } => rsx! {},
                }
            }
        }
    }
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

#[cfg(test)]
mod tests {
    use super::strip_matching_unit_suffix;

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
}
