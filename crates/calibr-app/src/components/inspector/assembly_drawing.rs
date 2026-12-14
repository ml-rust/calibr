use calibr::assembly::{BomKind, BomTable, InterferenceReport};
use calibr::draw::{ProjectionStandard, SheetSize};
use calibr::model::{Dimension, Unit};
use calibr::sim::MoldToolingReport;
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use super::collectors::{plain_opt, strip_matching_unit_suffix};
use crate::components::widgets::{
    GridColumnSpec, GridRowData, NumericSlider, PopoverSelect, SelectOption, UnitExprInput,
    VirtualDataGrid,
};
use crate::state::{
    DrawingSheetConfig, ExplodeStepEntry, InspectorPanel, StudioState, explode_axis_from_label,
    explode_axis_label,
};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

pub(super) fn render_mold_tooling(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    report: MoldToolingReport,
    pull_direction: [f32; 3],
    min_draft_deg: f32,
) -> Element {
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
}

pub(super) fn render_surface_knit(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    free_edges: usize,
    tolerance_mm: f64,
    thicken_mm: f64,
    open_body_count: usize,
) -> Element {
    rsx! {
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
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_exploded_view(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    explode_steps: Vec<ExplodeStepEntry>,
    explode_factor: f64,
    explode_selected_step: Option<usize>,
    explode_draft_body_id: Option<u64>,
    explode_draft_axis: String,
    explode_draft_distance_text: String,
    scene_bodies: Vec<(u64, String)>,
) -> Element {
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
}

pub(super) fn render_assembly_bom(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    assembly_bom_kind: BomKind,
    assembly_last_bom: Option<BomTable>,
) -> Element {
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
    let total_mass = assembly_last_bom.as_ref().map_or(0.0, |b| b.total_mass_kg);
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

pub(super) fn render_assembly_interference(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    assembly_last_interference: Option<InterferenceReport>,
) -> Element {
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
    let (hits, clearances, pairs) = assembly_last_interference.as_ref().map_or((0, 0, 0), |r| {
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

pub(super) fn render_drawing_setup(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    paper_sheets: Vec<DrawingSheetConfig>,
    active_sheet_index: usize,
    drawing_setup_tab: String,
) -> Element {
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
    let std_opts = vec![plain_opt("ASME Third-Angle"), plain_opt("ISO First-Angle")];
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

pub(super) fn parse_drawing_scale_expr(app: &StudioState, raw: &str) -> Option<f64> {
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
