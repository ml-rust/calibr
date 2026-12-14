//! Inspector panel component for Ergonomic Analysis: ANSUR II manikin controls,
//! 7-DOF arm IK reach target, task loading, and live RULA/REBA/NIOSH/sightline/balance/clearance readouts.

use calibr::model::{Dimension, Unit};
use calibr_axp::StudioAction;
use calibr_ergo::{ArmSide, CouplingQuality, ManikinProfile, PostureMode, Sex};
use dioxus_native::prelude::*;

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::widgets::{NumericSlider, UnitExprInput};
use crate::ergo::{ErgoAnalysisReport, ErgoPanelState};
use crate::state::StudioState;
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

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

const SEX_OPTIONS: [(&str, Sex); 2] = [("Female", Sex::Female), ("Male", Sex::Male)];

const PERCENTILE_OPTIONS: [(&str, ManikinProfile); 3] = [
    ("5th", ManikinProfile::Percentile5),
    ("50th", ManikinProfile::Percentile50),
    ("95th", ManikinProfile::Percentile95),
];

const POSTURE_OPTIONS: [(&str, PostureMode); 2] = [
    ("Standing", PostureMode::Standing),
    ("Seated", PostureMode::Seated),
];

const ARM_OPTIONS: [(&str, ArmSide); 2] = [("Left", ArmSide::Left), ("Right", ArmSide::Right)];

const COUPLING_OPTIONS: [(&str, CouplingQuality); 3] = [
    ("Good", CouplingQuality::Good),
    ("Fair", CouplingQuality::Fair),
    ("Poor", CouplingQuality::Poor),
];

/// Renders the `InspectorPanel::Ergonomics` body inside the right docked inspector.
#[component]
pub fn ErgoPanel() -> Element {
    let state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();

    let ergo = state.read().ergo.clone();

    rsx! {
        {manikin_card(state, bridge, &ergo)}
        {reach_and_task_card(state, bridge, &ergo)}
        {niosh_card(state, bridge, &ergo)}
        if let Some(report) = ergo.report {
            {readouts_card(&report)}
        }
    }
}

fn update_ergo(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mut update: impl FnMut(&mut StudioState),
) {
    let mut app = state.write();
    update(&mut app);
    app.recompute_ergonomics();
    sync_bridge(&bridge.read(), &app);
}

struct ErgoFieldSpec<'a> {
    row_key: &'a str,
    label: &'a str,
    unit: &'static str,
    dim: Dimension,
    target_unit: Unit,
    value: f64,
    nonneg_only: bool,
}

fn numeric_field_row(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    spec: ErgoFieldSpec<'_>,
    mut apply: impl FnMut(&mut StudioState, f64) + Copy + 'static,
) -> Element {
    let display_val = if spec.value.is_finite() && (!spec.nonneg_only || spec.value >= 0.0) {
        spec.value
    } else {
        0.0
    };
    let dim = spec.dim;
    let target_unit = spec.target_unit;
    let nonneg_only = spec.nonneg_only;

    rsx! {
        UnitExprInput {
            key: "{spec.row_key}",
            id: Some(spec.row_key.to_owned()),
            label: spec.label.to_owned(),
            value: format!("{display_val:.1}"),
            unit: spec.unit.to_owned(),
            wrapper_class: flat_row_class(),
            on_input: move |raw: String| {
                let mut app = state.write();
                let normalized = if target_unit == Unit::Deg {
                    raw.trim().replace('°', " deg")
                } else {
                    raw
                };
                if let Ok(v) = app.eval_inline_expr(&normalized, Some(dim), target_unit)
                    && (!nonneg_only || v >= 0.0)
                {
                    apply(&mut app, v);
                    app.recompute_ergonomics();
                    sync_bridge(&bridge.read(), &app);
                }
            },
            on_commit: move |raw: String| {
                let mut app = state.write();
                let normalized = if target_unit == Unit::Deg {
                    raw.trim().replace('°', " deg")
                } else {
                    raw
                };
                match app.eval_inline_expr(&normalized, Some(dim), target_unit) {
                    Ok(v) if !nonneg_only || v >= 0.0 => {
                        apply(&mut app, v);
                        app.recompute_ergonomics();
                        sync_bridge(&bridge.read(), &app);
                    }
                    Ok(_) => {
                        app.toast = Some((true, "Value must be non-negative".to_owned()));
                    }
                    Err(err) => {
                        app.toast = Some((true, format!("{err}")));
                    }
                }
            },
        }
    }
}

fn manikin_card(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    ergo: &ErgoPanelState,
) -> Element {
    rsx! {
        div { class: "inspector-flat-section", style: "border-top: none;",
            {flat_section_head("Manikin (ANSUR II)")}
            div { class: "segmented-control",
                for (label, sex) in SEX_OPTIONS {
                    button {
                        key: "ergo-sex-{label}",
                        class: if ergo.sex == sex { "seg-btn active" } else { "seg-btn" },
                        onclick: move |_| update_ergo(state, bridge, |app| app.ergo.sex = sex),
                        "{label}"
                    }
                }
            }
            div { class: "segmented-control",
                for (label, profile) in PERCENTILE_OPTIONS {
                    button {
                        key: "ergo-pct-{label}",
                        class: if ergo.profile == profile { "seg-btn active" } else { "seg-btn" },
                        onclick: move |_| update_ergo(state, bridge, |app| app.ergo.profile = profile),
                        "{label}"
                    }
                }
            }
            div { class: "segmented-control",
                for (label, posture) in POSTURE_OPTIONS {
                    button {
                        key: "ergo-posture-{label}",
                        class: if ergo.posture == posture { "seg-btn active" } else { "seg-btn" },
                        onclick: move |_| {
                            let mut app = state.write();
                            if let Err(err) = app.dispatch_human_action(&StudioAction::ErgoSetPosture {
                                posture: label.to_ascii_lowercase(),
                            }) {
                                app.toast = Some((true, format!("{err}")));
                            }
                            sync_bridge(&bridge.read(), &app);
                        },
                        "{label}"
                    }
                }
            }
            div { class: "checkbox-group",
                button {
                    class: "checkbox-row",
                    onclick: move |_| {
                        let mut app = state.write();
                        if app.ergo.enabled {
                            app.clear_ergonomic_overlay();
                        } else {
                            app.ergo.enabled = true;
                            app.recompute_ergonomics();
                        }
                        sync_bridge(&bridge.read(), &app);
                    },
                    span {
                        class: if ergo.enabled { "checkbox-box checked" } else { "checkbox-box" },
                        if ergo.enabled { "✓" }
                    }
                    span { class: "checkbox-label", "Show Manikin" }
                }
                button {
                    class: "checkbox-row",
                    onclick: move |_| {
                        update_ergo(state, bridge, |app| {
                            app.ergo.show_reach_envelope = !app.ergo.show_reach_envelope;
                        });
                    },
                    span {
                        class: if ergo.show_reach_envelope { "checkbox-box checked" } else { "checkbox-box" },
                        if ergo.show_reach_envelope { "✓" }
                    }
                    span { class: "checkbox-label", "Reach Envelope" }
                }
            }
            div { style: "display: flex; flex-direction: row; justify-content: flex-end;",
                button {
                    class: "secondary-btn",
                    onclick: move |_| {
                        let mut app = state.write();
                        if let Err(err) = app.dispatch_human_action(&StudioAction::ErgoRecompute) {
                            app.toast = Some((true, format!("{err}")));
                        }
                        sync_bridge(&bridge.read(), &app);
                    },
                    "Recompute"
                }
            }
        }
    }
}

fn reach_and_task_card(
    state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    ergo: &ErgoPanelState,
) -> Element {
    let target = ergo.reach_target_mm;
    let axis_rows: [(&str, &str, usize, f64); 3] = [
        ("ergo-target-0", "Target X", 0, target[0]),
        ("ergo-target-1", "Target Y", 1, target[1]),
        ("ergo-target-2", "Target Z", 2, target[2]),
    ];

    rsx! {
        div { class: "inspector-flat-section",
            {flat_section_head("Reach & Task Inputs")}
            div { class: "segmented-control",
                for (label, side) in ARM_OPTIONS {
                    button {
                        key: "ergo-arm-{label}",
                        class: if ergo.active_arm == side { "seg-btn active" } else { "seg-btn" },
                        onclick: move |_| update_ergo(state, bridge, |app| app.ergo.active_arm = side),
                        "{label} Arm"
                    }
                }
            }
            div { class: "checkbox-group",
                button {
                    class: "checkbox-row",
                    onclick: move |_| {
                        update_ergo(state, bridge, |app| app.ergo.use_ik = !app.ergo.use_ik);
                    },
                    span {
                        class: if ergo.use_ik { "checkbox-box checked" } else { "checkbox-box" },
                        if ergo.use_ik { "✓" }
                    }
                    span { class: "checkbox-label", "IK Reach" }
                }
            }
            for (row_key, label, axis_idx, val) in axis_rows {
                {numeric_field_row(
                    state,
                    bridge,
                    ErgoFieldSpec {
                        row_key,
                        label,
                        unit: "mm",
                        dim: Dimension::LENGTH,
                        target_unit: Unit::Mm,
                        value: val,
                        nonneg_only: false,
                    },
                    move |app, v| {
                        app.ergo.reach_target_mm[axis_idx] = v;
                    },
                )}
            }
            {numeric_field_row(
                state,
                bridge,
                ErgoFieldSpec {
                    row_key: "ergo-held-load",
                    label: "Held Load",
                    unit: "kg",
                    dim: Dimension::MASS,
                    target_unit: Unit::Kg,
                    value: ergo.held_load_kg,
                    nonneg_only: true,
                },
                |app, v| app.ergo.held_load_kg = v,
            )}
            div { class: "checkbox-group",
                button {
                    class: "checkbox-row",
                    onclick: move |_| {
                        update_ergo(state, bridge, |app| {
                            app.ergo.repeated_or_static = !app.ergo.repeated_or_static;
                        });
                    },
                    span {
                        class: if ergo.repeated_or_static { "checkbox-box checked" } else { "checkbox-box" },
                        if ergo.repeated_or_static { "✓" }
                    }
                    span { class: "checkbox-label", "Static / Repeated" }
                }
            }
            div { class: "inspector-flat-row field-row",
                span { class: "field-label", "Coupling" }
                div { class: "segmented-control",
                    for (label, coupling) in COUPLING_OPTIONS {
                        button {
                            key: "ergo-coupling-{label}",
                            class: if ergo.coupling == coupling { "seg-btn active" } else { "seg-btn" },
                            onclick: move |_| update_ergo(state, bridge, |app| app.ergo.coupling = coupling),
                            "{label}"
                        }
                    }
                }
            }
            {numeric_field_row(
                state,
                bridge,
                ErgoFieldSpec {
                    row_key: "ergo-hand-radius",
                    label: "Hand Rad",
                    unit: "mm",
                    dim: Dimension::LENGTH,
                    target_unit: Unit::Mm,
                    value: ergo.hand_radius_mm,
                    nonneg_only: true,
                },
                |app, v| app.ergo.hand_radius_mm = v,
            )}
            NumericSlider {
                id: "ergo.trunk_flex".to_owned(),
                label: "Trunk Flex".to_owned(),
                value: ergo.trunk_flex_deg,
                min: -30.0,
                max: 90.0,
                step: 1.0,
                unit: "deg",
                precision: Some(0),
                on_preview: move |v| update_ergo(state, bridge, |app| app.ergo.trunk_flex_deg = v),
                on_commit: move |v| update_ergo(state, bridge, |app| app.ergo.trunk_flex_deg = v),
            }
            NumericSlider {
                id: "ergo.neck_flex".to_owned(),
                label: "Neck Flex".to_owned(),
                value: ergo.neck_flex_deg,
                min: -45.0,
                max: 75.0,
                step: 1.0,
                unit: "deg",
                precision: Some(0),
                on_preview: move |v| update_ergo(state, bridge, |app| app.ergo.neck_flex_deg = v),
                on_commit: move |v| update_ergo(state, bridge, |app| app.ergo.neck_flex_deg = v),
            }
        }
    }
}

fn niosh_card(
    state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    ergo: &ErgoPanelState,
) -> Element {
    rsx! {
        div { class: "inspector-flat-section",
            {flat_section_head("NIOSH Lifting Equation (1991)")}
            {numeric_field_row(
                state,
                bridge,
                ErgoFieldSpec {
                    row_key: "ergo.niosh_h",
                    label: "Horiz H",
                    unit: "cm",
                    dim: Dimension::LENGTH,
                    target_unit: Unit::Cm,
                    value: ergo.niosh_horizontal_cm,
                    nonneg_only: true,
                },
                |app, v| app.ergo.niosh_horizontal_cm = v,
            )}
            {numeric_field_row(
                state,
                bridge,
                ErgoFieldSpec {
                    row_key: "ergo.niosh_v",
                    label: "Vert V",
                    unit: "cm",
                    dim: Dimension::LENGTH,
                    target_unit: Unit::Cm,
                    value: ergo.niosh_vertical_cm,
                    nonneg_only: true,
                },
                |app, v| app.ergo.niosh_vertical_cm = v,
            )}
            {numeric_field_row(
                state,
                bridge,
                ErgoFieldSpec {
                    row_key: "ergo.niosh_d",
                    label: "Travel D",
                    unit: "cm",
                    dim: Dimension::LENGTH,
                    target_unit: Unit::Cm,
                    value: ergo.niosh_travel_cm,
                    nonneg_only: true,
                },
                |app, v| app.ergo.niosh_travel_cm = v,
            )}
            {numeric_field_row(
                state,
                bridge,
                ErgoFieldSpec {
                    row_key: "ergo.niosh_a",
                    label: "Asym A",
                    unit: "deg",
                    dim: Dimension::ANGLE,
                    target_unit: Unit::Deg,
                    value: ergo.niosh_asymmetry_deg,
                    nonneg_only: true,
                },
                |app, v| app.ergo.niosh_asymmetry_deg = v,
            )}
            {numeric_field_row(
                state,
                bridge,
                ErgoFieldSpec {
                    row_key: "ergo.niosh_freq",
                    label: "Freq",
                    unit: "/min",
                    dim: Dimension::DIMENSIONLESS,
                    target_unit: Unit::Dimensionless,
                    value: ergo.niosh_lifts_per_min,
                    nonneg_only: true,
                },
                |app, v| app.ergo.niosh_lifts_per_min = v,
            )}
            {numeric_field_row(
                state,
                bridge,
                ErgoFieldSpec {
                    row_key: "ergo.niosh_dur",
                    label: "Duration",
                    unit: "hr",
                    dim: Dimension::DIMENSIONLESS,
                    target_unit: Unit::Dimensionless,
                    value: ergo.niosh_duration_hours,
                    nonneg_only: true,
                },
                |app, v| app.ergo.niosh_duration_hours = v,
            )}
        }
    }
}

fn readouts_card(report: &ErgoAnalysisReport) -> Element {
    let rula_color = match report.rula.action_level {
        1 => "#2ecc71",
        2 => "#f1c40f",
        _ => "#e74c3c",
    };
    let reach_status = if report.reach.target_in_primary {
        "Primary"
    } else if report.reach.target_in_secondary {
        "Secondary"
    } else {
        "Out of Reach"
    };
    let cone_label = if report.sightline.in_optimal_cone {
        "Optimal"
    } else if report.sightline.in_comfortable_cone {
        "Comfortable"
    } else {
        "Outside"
    };
    let sightline_status = if report.sightline.visible {
        "Visible"
    } else {
        "Occluded"
    };
    let balance_status = if report.balance.stable {
        "Stable"
    } else {
        "Tip-Over"
    };

    rsx! {
        div { class: "inspector-flat-section",
            {flat_section_head("Live Ergonomic Readouts")}
            div { class: "inspector-flat-row readout-row",
                span { class: "field-label", "RULA" }
                span {
                    class: "field-value mono",
                    style: "color: {rula_color}; font-weight: 600;",
                    "{report.rula.grand_score} / 7 (AL {report.rula.action_level})"
                }
            }
            div { class: "field-label", "{report.rula.summary}" }
            div { class: "readout-row field-stacked",
                span { class: "field-label", "REBA" }
                span {
                    class: "field-value mono",
                    "{report.reba.grand_score} / 15 ({report.reba.risk_level})"
                }
            }
            div { class: "readout-row field-stacked",
                span { class: "field-label", "NIOSH" }
                span {
                    class: "field-value mono",
                    if report.niosh.lifting_index.is_finite() {
                        "RWL {report.niosh.rwl_kg:.1} kg · LI {report.niosh.lifting_index:.2} ({report.niosh.risk_level})"
                    } else {
                        "RWL {report.niosh.rwl_kg:.1} kg · LI INF ({report.niosh.risk_level})"
                    }
                }
            }
            div { class: "readout-row field-stacked",
                span { class: "field-label", "Reach" }
                span {
                    class: "field-value mono",
                    if let Some(ik) = report.ik {
                        if ik.residual_mm.is_finite() {
                            "{reach_status} · IK {ik.residual_mm:.2} mm"
                        } else {
                            "{reach_status} · IK Unreachable"
                        }
                    } else {
                        "{reach_status} · IK Off"
                    }
                }
            }
            div { class: "readout-row field-stacked",
                span { class: "field-label", "Sightline" }
                span { class: "field-value mono", "{sightline_status} · {cone_label}" }
            }
            div { class: "readout-row field-stacked",
                span { class: "field-label", "Balance" }
                span {
                    class: "field-value mono",
                    if report.balance.support_margin_mm.is_finite() {
                        "{balance_status} ({report.balance.support_margin_mm:+.1} mm)"
                    } else {
                        "{balance_status}"
                    }
                }
            }
            div { class: "readout-row field-stacked",
                span { class: "field-label", "Hand Clearance" }
                span {
                    class: "field-value mono",
                    if !report.clearance.clearance_mm.is_finite() {
                        "No Geometry"
                    } else if report.clearance.collision {
                        "Collision ({report.clearance.clearance_mm:.1} mm)"
                    } else {
                        "Clear ({report.clearance.clearance_mm:.1} mm)"
                    }
                }
            }
        }
    }
}
