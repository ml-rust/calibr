//! Inspector panel component for Parametric Design Studies, DOE, and Multi-Objective Optimization.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::AtomicBool;

use calibr::model::{Dimension, Unit};
use calibr_study::{StudyGoal, StudyMetric, StudyResult};
use dioxus_native::prelude::*;

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::widgets::{GridColumnSpec, GridRowData, UnitExprInput, VirtualDataGrid};
use crate::state::StudioState;
use crate::study::{DesignStudyState, StudyMethodKind, has_configured_fea};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};
use calibr_axp::StudioAction;

fn flat_section_head(title: &str) -> Element {
    rsx! {
        div {
            class: "inspector-flat-section-head",
            style: "display: flex; align-items: center; gap: 6px; font-size: 1.2rem; font-weight: 600; color: var(--text-primary); margin-bottom: 4px;",
            span {
                style: "display: inline-flex; align-items: center; color: var(--text-muted);",
                CadIconSvg { icon: CadIcon::ChevronDown, size: 14 }
            }
            span { "{title}" }
        }
    }
}

fn flat_row_class() -> Option<String> {
    Some("inspector-flat-row field-row".to_owned())
}

const PRIMARY_OBJECTIVES: [(&str, StudyGoal); 3] = [
    ("Min Mass", StudyGoal::Minimize(StudyMetric::MassKg)),
    (
        "Min Disp",
        StudyGoal::Minimize(StudyMetric::MaxDisplacementMm),
    ),
    (
        "Min Stress",
        StudyGoal::Minimize(StudyMetric::MaxVonMisesMpa),
    ),
];

const SECONDARY_OBJECTIVES: [(&str, Option<StudyGoal>); 3] = [
    ("None", None),
    (
        "Min Disp",
        Some(StudyGoal::Minimize(StudyMetric::MaxDisplacementMm)),
    ),
    (
        "Max FOS",
        Some(StudyGoal::Maximize(StudyMetric::MinFactorOfSafety)),
    ),
];

/// Renders the `InspectorPanel::DesignStudy` body inside the right docked inspector.
#[component]
pub fn DesignStudyPanel() -> Element {
    let state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let selected_candidate = use_signal(|| None::<String>);

    let (study, fea_ready) = {
        let app = state.read();
        (app.design_study.clone(), has_configured_fea(&app.sim_setup))
    };

    rsx! {
        {method_and_budget_card(state, &study, fea_ready)}
        {variables_card(state, &study)}
        {objectives_and_actions_card(state, bridge, &study)}

        if let Some(ref status) = study.status {
            div { class: "inspector-flat-section",
                div { class: "field-label mono", "{status}" }
            }
        }
        if let Some(ref err) = study.error {
            div { class: "inspector-flat-section",
                div { class: "error-box",
                    div { class: "error-detail", "{err}" }
                }
            }
        }
        if let Some(ref res) = study.result {
            {results_section(state, bridge, res, selected_candidate)}
        }
    }
}

fn study_var_dim_unit(unit: &str) -> (Option<Dimension>, Unit) {
    let u = unit.trim().to_ascii_lowercase();
    match u.as_str() {
        "mm" | "cm" | "m" | "in" | "ft" => (Some(Dimension::LENGTH), Unit::Mm),
        "deg" | "rad" | "°" => (Some(Dimension::ANGLE), Unit::Deg),
        _ => (Some(Dimension::DIMENSIONLESS), Unit::Dimensionless),
    }
}

fn method_and_budget_card(
    mut state: Signal<StudioState>,
    study: &DesignStudyState,
    fea_ready: bool,
) -> Element {
    let budget_label = match study.method {
        StudyMethodKind::LatinHypercube => "Samples",
        StudyMethodKind::Nsga2 => "Pop Size",
        StudyMethodKind::Slsqp => "Max Iter",
    };

    let fea_checked = study.include_fea && fea_ready;
    let row_cls = flat_row_class();

    rsx! {
        div { class: "inspector-flat-section", style: "border-top: none;",
            {flat_section_head("Optimization Method")}
            div { class: "segmented-control",
                for method in StudyMethodKind::ALL {
                    button {
                        key: "ds-method-{method.label()}",
                        class: if study.method == method {
                            "seg-btn active"
                        } else {
                            "seg-btn"
                        },
                        disabled: study.running,
                        onclick: move |_| {
                            state.write().design_study.method = method;
                        },
                        "{method.label()}"
                    }
                }
            }
            UnitExprInput {
                id: Some("design_study.budget".to_owned()),
                label: budget_label.to_owned(),
                value: study.sample_count.to_string(),
                unit: String::new(),
                disabled: study.running,
                wrapper_class: row_cls.clone(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if !app.design_study.running
                        && let Ok(v) = app.eval_inline_expr(
                            &raw,
                            Some(Dimension::DIMENSIONLESS),
                            Unit::Dimensionless,
                        )
                    {
                        let count = v.round();
                        if count >= 1.0 {
                            app.design_study.sample_count = count as usize;
                        }
                    }
                },
                on_commit: move |raw: String| {
                    let mut app = state.write();
                    if app.design_study.running {
                        return;
                    }
                    match app.eval_inline_expr(
                        &raw,
                        Some(Dimension::DIMENSIONLESS),
                        Unit::Dimensionless,
                    ) {
                        Ok(v) if v.round() >= 1.0 => {
                            app.design_study.sample_count = v.round() as usize;
                        }
                        Ok(_) => {
                            app.toast = Some((true, "Count must be >= 1".to_owned()));
                        }
                        Err(err) => {
                            app.toast = Some((true, format!("{err}")));
                        }
                    }
                },
            }
            if study.method == StudyMethodKind::Nsga2 {
                UnitExprInput {
                    id: Some("design_study.generations".to_owned()),
                    label: "Generations".to_owned(),
                    value: study.generations.to_string(),
                    unit: String::new(),
                    disabled: study.running,
                    wrapper_class: row_cls,
                    on_input: move |raw: String| {
                        let mut app = state.write();
                        if !app.design_study.running
                            && let Ok(v) = app.eval_inline_expr(
                                &raw,
                                Some(Dimension::DIMENSIONLESS),
                                Unit::Dimensionless,
                            )
                        {
                            let gens = v.round();
                            if gens >= 1.0 {
                                app.design_study.generations = gens as usize;
                            }
                        }
                    },
                    on_commit: move |raw: String| {
                        let mut app = state.write();
                        if app.design_study.running {
                            return;
                        }
                        match app.eval_inline_expr(
                            &raw,
                            Some(Dimension::DIMENSIONLESS),
                            Unit::Dimensionless,
                        ) {
                            Ok(v) if v.round() >= 1.0 => {
                                app.design_study.generations = v.round() as usize;
                            }
                            Ok(_) => {
                                app.toast = Some((true, "Generations must be >= 1".to_owned()));
                            }
                            Err(err) => {
                                app.toast = Some((true, format!("{err}")));
                            }
                        }
                    },
                }
            }
            div { class: "checkbox-group",
                button {
                    class: "checkbox-row",
                    disabled: study.running || !fea_ready,
                    onclick: move |_| {
                        let mut app = state.write();
                        app.design_study.include_fea = !app.design_study.include_fea;
                    },
                    span {
                        class: if fea_checked { "checkbox-box checked" } else { "checkbox-box" },
                        if fea_checked { "✓" }
                    }
                    span { class: "checkbox-label",
                        if !fea_ready {
                            "Coupled FEA (No BCs)"
                        } else {
                            "Coupled FEA"
                        }
                    }
                }
            }
        }
    }
}

fn variables_card(mut state: Signal<StudioState>, study: &DesignStudyState) -> Element {
    let row_cls = flat_row_class();
    rsx! {
        div { class: "inspector-flat-section",
            div {
                style: "display: flex; flex-direction: row; align-items: center; justify-content: space-between; margin-bottom: 4px;",
                div {
                    class: "inspector-flat-section-head",
                    style: "display: flex; align-items: center; gap: 6px; font-size: 1.2rem; font-weight: 600; color: var(--text-primary);",
                    span {
                        style: "display: inline-flex; align-items: center; color: var(--text-muted);",
                        CadIconSvg { icon: CadIcon::ChevronDown, size: 14 }
                    }
                    span { "Variables ({study.variables.len()})" }
                }
                button {
                    class: "secondary-btn",
                    disabled: study.running,
                    onclick: move |_| {
                        let mut app = state.write();
                        if let Err(err) = app.dispatch_human_action(&StudioAction::DesignStudyRefresh) {
                            app.toast = Some((true, format!("{err}")));
                        }
                    },
                    "Refresh"
                }
            }
            if study.variables.is_empty() {
                div { class: "field-label", "No numeric parameters found in document." }
            } else {
                for (idx, var) in study.variables.iter().enumerate() {
                    {
                        let var_name = var.name.clone();
                        let unit_badge = if var.unit.is_empty() {
                            String::new()
                        } else {
                            format!(" ({})", var.unit)
                        };
                        let lower_val = format!("{:.3}", var.lower);
                        let upper_val = format!("{:.3}", var.upper);
                        let (dim, target_unit) = study_var_dim_unit(&var.unit);
                        let unit_str = var.unit.clone();
                        let bounds_invalid = !var.lower.is_finite()
                            || !var.upper.is_finite()
                            || var.lower >= var.upper;
                        rsx! {
                            div {
                                key: "ds-var-{idx}-{var_name}",
                                style: "display: flex; flex-direction: column; gap: 3px; padding: 4px 0; border-top: 1px solid var(--border-subtle, rgba(255,255,255,0.08));",
                                span { class: "field-label mono", "{var_name}{unit_badge}" }
                                UnitExprInput {
                                    label: "Min".to_owned(),
                                    value: lower_val,
                                    unit: unit_str.clone(),
                                    disabled: study.running,
                                    wrapper_class: row_cls.clone(),
                                    on_input: move |raw: String| {
                                        let mut app = state.write();
                                        if !app.design_study.running
                                            && let Ok(v) = app.eval_inline_expr(&raw, dim, target_unit)
                                            && let Some(slot) = app.design_study.variables.get_mut(idx)
                                        {
                                            slot.lower = v;
                                        }
                                    },
                                    on_commit: move |raw: String| {
                                        let mut app = state.write();
                                        if app.design_study.running {
                                            return;
                                        }
                                        match app.eval_inline_expr(&raw, dim, target_unit) {
                                            Ok(v) => {
                                                if let Some(slot) = app.design_study.variables.get_mut(idx) {
                                                    slot.lower = v;
                                                }
                                            }
                                            Err(err) => {
                                                app.toast = Some((true, format!("{err}")));
                                            }
                                        }
                                    },
                                }
                                UnitExprInput {
                                    label: "Max".to_owned(),
                                    value: upper_val,
                                    unit: unit_str,
                                    disabled: study.running,
                                    wrapper_class: row_cls.clone(),
                                    on_input: move |raw: String| {
                                        let mut app = state.write();
                                        if !app.design_study.running
                                            && let Ok(v) = app.eval_inline_expr(&raw, dim, target_unit)
                                            && let Some(slot) = app.design_study.variables.get_mut(idx)
                                        {
                                            slot.upper = v;
                                        }
                                    },
                                    on_commit: move |raw: String| {
                                        let mut app = state.write();
                                        if app.design_study.running {
                                            return;
                                        }
                                        match app.eval_inline_expr(&raw, dim, target_unit) {
                                            Ok(v) => {
                                                if let Some(slot) = app.design_study.variables.get_mut(idx) {
                                                    slot.upper = v;
                                                }
                                            }
                                            Err(err) => {
                                                app.toast = Some((true, format!("{err}")));
                                            }
                                        }
                                    },
                                }
                                if bounds_invalid {
                                    div { class: "error-detail", "Bounds require lower < upper" }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn objectives_and_actions_card(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    study: &DesignStudyState,
) -> Element {
    let min_fos_text = study
        .min_fos_constraint
        .map_or_else(String::new, |v| format!("{v:.2}"));
    let max_disp_text = study
        .max_disp_constraint_mm
        .map_or_else(String::new, |v| format!("{v:.3}"));
    let row_cls = flat_row_class();

    rsx! {
        div { class: "inspector-flat-section",
            {flat_section_head("Primary Objective")}
            div { class: "segmented-control",
                for (label, goal) in PRIMARY_OBJECTIVES {
                    button {
                        key: "ds-obj1-{label}",
                        class: if study.primary_goal == goal {
                            "seg-btn active"
                        } else {
                            "seg-btn"
                        },
                        disabled: study.running,
                        onclick: move |_| {
                            state.write().design_study.primary_goal = goal;
                        },
                        "{label}"
                    }
                }
            }
            if study.method != StudyMethodKind::Slsqp {
                div { class: "field-label", "Secondary Objective (Pareto)" }
                div { class: "segmented-control",
                    for (label, goal) in SECONDARY_OBJECTIVES {
                        button {
                            key: "ds-obj2-{label}",
                            class: if study.secondary_goal == goal {
                                "seg-btn active"
                            } else {
                                "seg-btn"
                            },
                            disabled: study.running,
                            onclick: move |_| {
                                state.write().design_study.secondary_goal = goal;
                            },
                            "{label}"
                        }
                    }
                }
            }
            UnitExprInput {
                id: Some("design_study.min_fos".to_owned()),
                label: "Min FOS ≥".to_owned(),
                value: min_fos_text,
                unit: "ratio".to_owned(),
                disabled: study.running,
                wrapper_class: row_cls.clone(),
                placeholder: Some("None".to_owned()),
                on_input: move |raw: String| {
                    let trimmed = raw.trim();
                    let mut app = state.write();
                    if app.design_study.running {
                        return;
                    }
                    if trimmed.is_empty() {
                        app.design_study.min_fos_constraint = None;
                    } else if let Ok(v) = app.eval_inline_expr(
                        trimmed,
                        Some(Dimension::DIMENSIONLESS),
                        Unit::Dimensionless,
                    ) && v > 0.0
                    {
                        app.design_study.min_fos_constraint = Some(v);
                    }
                },
                on_commit: move |raw: String| {
                    let trimmed = raw.trim();
                    let mut app = state.write();
                    if app.design_study.running {
                        return;
                    }
                    if trimmed.is_empty() {
                        app.design_study.min_fos_constraint = None;
                    } else {
                        match app.eval_inline_expr(
                            trimmed,
                            Some(Dimension::DIMENSIONLESS),
                            Unit::Dimensionless,
                        ) {
                            Ok(v) if v > 0.0 => {
                                app.design_study.min_fos_constraint = Some(v);
                            }
                            Ok(_) => {
                                app.toast = Some((true, "Min FOS must be positive".to_owned()));
                            }
                            Err(err) => {
                                app.toast = Some((true, format!("{err}")));
                            }
                        }
                    }
                },
            }
            UnitExprInput {
                id: Some("design_study.max_disp".to_owned()),
                label: "Max Disp ≤".to_owned(),
                value: max_disp_text,
                unit: "mm".to_owned(),
                disabled: study.running,
                wrapper_class: row_cls,
                placeholder: Some("None".to_owned()),
                on_input: move |raw: String| {
                    let trimmed = raw.trim();
                    let mut app = state.write();
                    if app.design_study.running {
                        return;
                    }
                    if trimmed.is_empty() {
                        app.design_study.max_disp_constraint_mm = None;
                    } else if let Ok(v) = app.eval_inline_length_mm(trimmed)
                        && v > 0.0
                    {
                        app.design_study.max_disp_constraint_mm = Some(v);
                    }
                },
                on_commit: move |raw: String| {
                    let trimmed = raw.trim();
                    let mut app = state.write();
                    if app.design_study.running {
                        return;
                    }
                    if trimmed.is_empty() {
                        app.design_study.max_disp_constraint_mm = None;
                    } else {
                        match app.eval_inline_length_mm(trimmed) {
                            Ok(v) if v > 0.0 => {
                                app.design_study.max_disp_constraint_mm = Some(v);
                            }
                            Ok(_) => {
                                app.toast = Some((true, "Max Disp must be positive".to_owned()));
                            }
                            Err(err) => {
                                app.toast = Some((true, format!("{err}")));
                            }
                        }
                    }
                },
            }

            div {
                style: "display: flex; flex-direction: row; justify-content: flex-end; gap: 6px; margin-top: 6px;",
                if study.running {
                    button {
                        class: "secondary-btn",
                        onclick: move |_| {
                            let mut app = state.write();
                            if let Err(err) = app.dispatch_human_action(&StudioAction::DesignStudyCancel) {
                                app.toast = Some((true, format!("{err}")));
                            }
                            sync_bridge(&bridge.read(), &app);
                        },
                        "Cancel"
                    }
                } else {
                    button {
                        class: "primary-btn",
                        disabled: study.variables.is_empty(),
                        onclick: move |_| {
                            dispatch_design_study(state, bridge);
                        },
                        "Run Study"
                    }
                }
            }
        }
    }
}

fn results_section(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    res: &StudyResult,
    mut selected_candidate: Signal<Option<String>>,
) -> Element {
    let columns = vec![
        GridColumnSpec {
            key: "id".to_owned(),
            title: "#".to_owned(),
            width_px: 38.0,
            editable: false,
            numeric: true,
        },
        GridColumnSpec {
            key: "mass".to_owned(),
            title: "kg".to_owned(),
            width_px: 54.0,
            editable: false,
            numeric: true,
        },
        GridColumnSpec {
            key: "stress".to_owned(),
            title: "MPa".to_owned(),
            width_px: 54.0,
            editable: false,
            numeric: true,
        },
        GridColumnSpec {
            key: "disp".to_owned(),
            title: "mm".to_owned(),
            width_px: 54.0,
            editable: false,
            numeric: true,
        },
        GridColumnSpec {
            key: "fos".to_owned(),
            title: "FOS".to_owned(),
            width_px: 44.0,
            editable: false,
            numeric: true,
        },
    ];
    let rows: Vec<GridRowData> = res
        .pareto_front
        .iter()
        .map(|cand| {
            let cells = cand.metrics.map_or_else(
                || {
                    vec![
                        cand.id.to_string(),
                        "--".to_owned(),
                        "--".to_owned(),
                        "--".to_owned(),
                        "--".to_owned(),
                    ]
                },
                |m| {
                    vec![
                        cand.id.to_string(),
                        format!("{:.3}", m.mass_kg),
                        format!("{:.1}", m.max_von_mises_mpa),
                        format!("{:.3}", m.max_displacement_mm),
                        format!("{:.2}", m.min_fos),
                    ]
                },
            );
            GridRowData {
                id: cand.id.to_string(),
                cells,
            }
        })
        .collect();
    let grid_height = ((rows.len().min(8) as f32) * 24.0).max(48.0);
    let selected_id = selected_candidate.read().clone();
    let selected_summary = selected_id.as_deref().and_then(|sid| {
        let cid = sid.parse::<usize>().ok()?;
        let cand = res.pareto_front.iter().find(|c| c.id == cid)?;
        let params_text = cand
            .params
            .iter()
            .map(|(k, v)| format!("{k}={v:.2}"))
            .collect::<Vec<_>>()
            .join(" · ");
        Some((cid, params_text))
    });

    rsx! {
        div { class: "inspector-flat-section",
            {flat_section_head("Results")}
            div { class: "inspector-flat-row readout-row",
                span { class: "field-label", "Evaluations" }
                span { class: "field-value mono", "{res.total_evaluations}" }
            }
            div { class: "inspector-flat-row readout-row",
                span { class: "field-label", "Pareto Front" }
                span { class: "field-value mono", "{res.pareto_front.len()}" }
            }
            div { class: "inspector-flat-row readout-row",
                span { class: "field-label", "Infeasible Geom" }
                span { class: "field-value mono", "{res.infeasible_geometry_count}" }
            }
        }

        if !res.pareto_front.is_empty() {
            div { class: "inspector-flat-section",
                {flat_section_head("Pareto Candidates (click row to apply)")}
                VirtualDataGrid {
                    id: "design_study.pareto_grid".to_owned(),
                    columns,
                    rows,
                    row_height_px: 24.0,
                    viewport_height_px: grid_height,
                    selected_row_id: selected_id,
                    on_cell_edit: move |_| {},
                    on_row_click: move |row_id: String| {
                        selected_candidate.set(Some(row_id.clone()));
                        if let Ok(cid) = row_id.parse::<usize>() {
                            let mut app = state.write();
                            if let Err(err) = app.apply_study_candidate(cid) {
                                app.design_study.error = Some(err.clone());
                                app.toast = Some((true, err));
                            }
                            sync_bridge(&bridge.read(), &app);
                        }
                    },
                }
                if let Some((cid, params_text)) = selected_summary {
                    div { class: "readout-row field-stacked",
                        span { class: "field-label", "Applied #{cid}" }
                        span { class: "field-value mono", "{params_text}" }
                    }
                }
            }
        }
    }
}

/// Dispatches a parametric design study asynchronously on the shared Tokio blocking pool
/// with live atomic cancellation so the Dioxus UI thread remains responsive.
#[cfg(not(target_arch = "wasm32"))]
fn dispatch_design_study(mut state: Signal<StudioState>, bridge: CopyValue<SharedViewportBridge>) {
    let cancel = Arc::new(AtomicBool::new(false));
    let (input, stamp) = {
        let mut app = state.write();
        if app.design_study.running {
            return;
        }
        match app.prepare_design_study_input_stamped(Some(cancel)) {
            Ok(pair) => {
                sync_bridge(&bridge.read(), &app);
                pair
            }
            Err(err) => {
                app.design_study.cancel_token = None;
                app.design_study.error = Some(err.clone());
                app.toast = Some((true, err));
                sync_bridge(&bridge.read(), &app);
                return;
            }
        }
    };

    let rt = match crate::state::shared_axp_tokio_rt() {
        Ok(rt) => rt,
        Err(err) => {
            let mut app = state.write();
            let _ = app.fail_design_study_if_active(stamp, &format!("{err}"));
            sync_bridge(&bridge.read(), &app);
            return;
        }
    };

    let (tx, rx) = tokio::sync::oneshot::channel();
    rt.spawn_blocking(move || {
        let _ = tx.send(crate::study::execute_design_study(input));
    });

    dioxus_native::prelude::spawn(async move {
        let res = rx.await;
        let mut app = state.write();
        match res {
            Ok(Ok(study_result)) => {
                if let Err(err) = app.try_apply_design_study_result(study_result, stamp) {
                    let _ = app.fail_design_study_if_active(stamp, &format!("{err}"));
                }
            }
            Ok(Err(err)) => {
                let _ = app.fail_design_study_if_active(stamp, &err);
            }
            Err(_) => {
                let _ = app.fail_design_study_if_active(
                    stamp,
                    "design study worker terminated unexpectedly",
                );
            }
        }
        sync_bridge(&bridge.read(), &app);
    });
}

#[cfg(target_arch = "wasm32")]
fn dispatch_design_study(mut state: Signal<StudioState>, bridge: CopyValue<SharedViewportBridge>) {
    let mut app = state.write();
    if app.design_study.running {
        return;
    }
    match app.prepare_design_study_input(None) {
        Ok(input) => match crate::study::execute_design_study(input) {
            Ok(study_result) => app.apply_design_study_result(study_result),
            Err(err) => {
                app.design_study.running = false;
                app.design_study.cancel_token = None;
                app.design_study.error = Some(err.clone());
                app.toast = Some((true, err));
            }
        },
        Err(err) => {
            app.design_study.running = false;
            app.design_study.cancel_token = None;
            app.design_study.error = Some(err.clone());
            app.toast = Some((true, err));
        }
    }
    sync_bridge(&bridge.read(), &app);
}
