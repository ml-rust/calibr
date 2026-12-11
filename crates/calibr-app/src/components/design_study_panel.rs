//! Inspector panel component for Parametric Design Studies, DOE, and Multi-Objective Optimization.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::AtomicBool;

use calibr_study::{StudyGoal, StudyMetric, StudyResult};
use dioxus_native::prelude::*;

use crate::state::StudioState;
use crate::study::{DesignStudyState, StudyMethodKind, has_configured_fea};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};
use calibr_axp::StudioAction;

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

    let (study, fea_ready) = {
        let app = state.read();
        (app.design_study.clone(), has_configured_fea(&app.sim_setup))
    };

    rsx! {
        {method_and_budget_card(state, &study, fea_ready)}
        {variables_card(state, &study)}
        {objectives_and_actions_card(state, bridge, &study)}

        if let Some(ref status) = study.status {
            div { class: "inspector-card",
                div { class: "field-label mono", "{status}" }
            }
        }
        if let Some(ref err) = study.error {
            div { class: "error-box",
                div { class: "error-detail", "{err}" }
            }
        }
        if let Some(ref res) = study.result {
            {results_section(state, bridge, res)}
        }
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

    rsx! {
        div { class: "chip-row",
            for method in StudyMethodKind::ALL {
                button {
                    key: "ds-method-{method.label()}",
                    class: if study.method == method {
                        "mode-chip active"
                    } else {
                        "mode-chip"
                    },
                    disabled: study.running,
                    onclick: move |_| {
                        state.write().design_study.method = method;
                    },
                    "{method.label()}"
                }
            }
        }

        div { class: "inspector-card",
            div { class: "field-row",
                span { class: "field-label", "{budget_label}" }
                input {
                    class: "field-input",
                    r#type: "text",
                    value: "{study.sample_count}",
                    onfocus: move |_| {
                        state.write().text_input_focused = true;
                    },
                    onblur: move |_| {
                        state.write().text_input_focused = false;
                    },
                    oninput: move |evt: FormEvent| {
                        if let Ok(v) = evt.value().trim().parse::<usize>()
                            && v >= 1
                        {
                            let mut app = state.write();
                            if !app.design_study.running {
                                app.design_study.sample_count = v;
                            }
                        }
                    },
                }
            }
            if study.method == StudyMethodKind::Nsga2 {
                div { class: "field-row",
                    span { class: "field-label", "Generations" }
                    input {
                        class: "field-input",
                        r#type: "text",
                        value: "{study.generations}",
                        onfocus: move |_| {
                            state.write().text_input_focused = true;
                        },
                        onblur: move |_| {
                            state.write().text_input_focused = false;
                        },
                        oninput: move |evt: FormEvent| {
                            if let Ok(v) = evt.value().trim().parse::<usize>()
                                && v >= 1
                            {
                                let mut app = state.write();
                                if !app.design_study.running {
                                    app.design_study.generations = v;
                                }
                            }
                        },
                    }
                }
            }
            div { class: "chip-row",
                button {
                    class: if study.include_fea && fea_ready {
                        "mode-chip active"
                    } else {
                        "mode-chip"
                    },
                    disabled: study.running || !fea_ready,
                    onclick: move |_| {
                        let mut app = state.write();
                        app.design_study.include_fea = !app.design_study.include_fea;
                    },
                    if !fea_ready {
                        "Geometry Only (No FEA BCs)"
                    } else if study.include_fea {
                        "Coupled FEA: On"
                    } else {
                        "Geometry Only"
                    }
                }
            }
        }
    }
}

fn variables_card(mut state: Signal<StudioState>, study: &DesignStudyState) -> Element {
    rsx! {
        div { class: "inspector-card",
            div {
                style: "display: flex; flex-direction: row; align-items: center; justify-content: space-between; margin-bottom: 4px;",
                span { class: "field-label", "Variables ({study.variables.len()})" }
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
                        let bounds_invalid = !var.lower.is_finite()
                            || !var.upper.is_finite()
                            || var.lower >= var.upper;
                        rsx! {
                            div {
                                key: "ds-var-{idx}-{var_name}",
                                style: "display: flex; flex-direction: column; gap: 3px; padding: 4px 0; border-top: 1px solid var(--border-subtle, rgba(255,255,255,0.08));",
                                span { class: "field-label mono", "{var_name}{unit_badge}" }
                                div {
                                    style: "display: flex; flex-direction: row; align-items: center; gap: 4px;",
                                    input {
                                        class: "field-input",
                                        r#type: "text",
                                        value: "{lower_val}",
                                        onfocus: move |_| {
                                            state.write().text_input_focused = true;
                                        },
                                        onblur: move |_| {
                                            state.write().text_input_focused = false;
                                        },
                                        oninput: move |evt: FormEvent| {
                                            if let Ok(v) = evt.value().trim().parse::<f64>()
                                                && v.is_finite()
                                            {
                                                let mut app = state.write();
                                                if !app.design_study.running
                                                    && let Some(slot) = app.design_study.variables.get_mut(idx)
                                                {
                                                    slot.lower = v;
                                                }
                                            }
                                        },
                                    }
                                    span { class: "field-label", ".." }
                                    input {
                                        class: "field-input",
                                        r#type: "text",
                                        value: "{upper_val}",
                                        onfocus: move |_| {
                                            state.write().text_input_focused = true;
                                        },
                                        onblur: move |_| {
                                            state.write().text_input_focused = false;
                                        },
                                        oninput: move |evt: FormEvent| {
                                            if let Ok(v) = evt.value().trim().parse::<f64>()
                                                && v.is_finite()
                                            {
                                                let mut app = state.write();
                                                if !app.design_study.running
                                                    && let Some(slot) = app.design_study.variables.get_mut(idx)
                                                {
                                                    slot.upper = v;
                                                }
                                            }
                                        },
                                    }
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

    rsx! {
        div { class: "inspector-card",
            div { class: "field-label", "Primary Objective" }
            div { class: "chip-row",
                for (label, goal) in PRIMARY_OBJECTIVES {
                    button {
                        key: "ds-obj1-{label}",
                        class: if study.primary_goal == goal {
                            "mode-chip active"
                        } else {
                            "mode-chip"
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
                div { class: "chip-row",
                    for (label, goal) in SECONDARY_OBJECTIVES {
                        button {
                            key: "ds-obj2-{label}",
                            class: if study.secondary_goal == goal {
                                "mode-chip active"
                            } else {
                                "mode-chip"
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
            div { class: "field-row",
                span { class: "field-label", "Min FOS >=" }
                input {
                    class: "field-input",
                    r#type: "text",
                    value: "{min_fos_text}",
                    onfocus: move |_| {
                        state.write().text_input_focused = true;
                    },
                    onblur: move |_| {
                        state.write().text_input_focused = false;
                    },
                    oninput: move |evt: FormEvent| {
                        let raw = evt.value();
                        let trimmed = raw.trim();
                        if trimmed.is_empty() {
                            let mut app = state.write();
                            if !app.design_study.running {
                                app.design_study.min_fos_constraint = None;
                            }
                        } else if let Ok(v) = trimmed.parse::<f64>()
                            && v.is_finite()
                            && v > 0.0
                        {
                            let mut app = state.write();
                            if !app.design_study.running {
                                app.design_study.min_fos_constraint = Some(v);
                            }
                        }
                    },
                }
            }
            div { class: "field-row field-stacked",
                span { class: "field-label", "Max Disp (mm) <=" }
                input {
                    class: "field-input",
                    r#type: "text",
                    value: "{max_disp_text}",
                    onfocus: move |_| {
                        state.write().text_input_focused = true;
                    },
                    onblur: move |_| {
                        state.write().text_input_focused = false;
                    },
                    oninput: move |evt: FormEvent| {
                        let raw = evt.value();
                        let trimmed = raw.trim();
                        if trimmed.is_empty() {
                            let mut app = state.write();
                            if !app.design_study.running {
                                app.design_study.max_disp_constraint_mm = None;
                            }
                        } else if let Ok(v) = trimmed.parse::<f64>()
                            && v.is_finite()
                            && v > 0.0
                        {
                            let mut app = state.write();
                            if !app.design_study.running {
                                app.design_study.max_disp_constraint_mm = Some(v);
                            }
                        }
                    },
                }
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
) -> Element {
    rsx! {
        div { class: "inspector-card",
            div { class: "field-row",
                span { class: "field-label", "Evaluations" }
                span { class: "field-value mono", "{res.total_evaluations}" }
            }
            div { class: "field-row",
                span { class: "field-label", "Pareto Front" }
                span { class: "field-value mono", "{res.pareto_front.len()}" }
            }
            div { class: "field-row",
                span { class: "field-label", "Infeasible Geom" }
                span { class: "field-value mono", "{res.infeasible_geometry_count}" }
            }
        }

        if !res.pareto_front.is_empty() {
            div { class: "inspector-card",
                div { class: "field-label", "Pareto Trade-Off Candidates" }
                for cand in res.pareto_front.iter().take(12) {
                    {
                        let cid = cand.id;
                        let param_summary = cand
                            .params
                            .iter()
                            .take(3)
                            .map(|(k, v)| format!("{k}={v:.1}"))
                            .collect::<Vec<_>>()
                            .join(" · ");
                        let metrics_line = cand.metrics.map_or_else(
                            || "No metrics".to_string(),
                            |m| {
                                format!(
                                    "{:.3} kg | {:.1} MPa | {:.3} mm | FOS {:.2}",
                                    m.mass_kg,
                                    m.max_von_mises_mpa,
                                    m.max_displacement_mm,
                                    m.min_fos
                                )
                            },
                        );
                        rsx! {
                            div {
                                key: "ds-pareto-{cid}",
                                style: "display: flex; flex-direction: column; gap: 3px; padding: 5px 0; border-top: 1px solid var(--border-subtle, rgba(255,255,255,0.08));",
                                div {
                                    style: "display: flex; flex-direction: row; align-items: center; justify-content: space-between; gap: 4px;",
                                    span { class: "field-value mono", "#{cid} · {param_summary}" }
                                    button {
                                        class: "primary-btn",
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            if let Err(err) = app.apply_study_candidate(cid) {
                                                app.design_study.error = Some(err.clone());
                                                app.toast = Some((true, err));
                                            }
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                        "Apply"
                                    }
                                }
                                div { class: "field-label mono", "{metrics_line}" }
                            }
                        }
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
    let input = {
        let mut app = state.write();
        if app.design_study.running {
            return;
        }
        match app.prepare_design_study_input(Some(Arc::clone(&cancel))) {
            Ok(input) => {
                let method_label = app.design_study.method.label();
                let mode_tag = if input.sim_setup.is_some() {
                    "CAD+FEA"
                } else {
                    "Geometry"
                };
                app.design_study.running = true;
                app.design_study.cancel_token = Some(cancel);
                app.design_study.error = None;
                let msg = format!("Running {method_label} ({mode_tag})...");
                app.design_study.status = Some(msg.clone());
                app.toast = Some((false, msg));
                sync_bridge(&bridge.read(), &app);
                input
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
            app.design_study.running = false;
            app.design_study.cancel_token = None;
            let msg = format!("{err}");
            app.design_study.error = Some(msg.clone());
            app.toast = Some((true, msg));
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
                app.apply_design_study_result(study_result);
            }
            Ok(Err(err)) => {
                app.design_study.running = false;
                app.design_study.cancel_token = None;
                app.design_study.status = None;
                app.design_study.error = Some(err.clone());
                app.toast = Some((true, err));
            }
            Err(_) => {
                app.design_study.running = false;
                app.design_study.cancel_token = None;
                app.design_study.status = None;
                let msg = "design study worker terminated unexpectedly".to_string();
                app.design_study.error = Some(msg.clone());
                app.toast = Some((true, msg));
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
