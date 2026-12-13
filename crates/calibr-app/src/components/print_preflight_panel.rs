//! Inspector panel component for 3D Print Pre-Flight Checks: build-plate grounding,
//! disconnected islands, overhang angle threshold, open boundary edges, and 1-click Drop to Build Plate.

use std::borrow::Cow;

use calibr::model::{Dimension, Unit};
use calibr::sim::{BodyPreflightFinding, PrintPreflightReport};
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::components::widgets::UnitExprInput;
use crate::state::StudioState;
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

/// Renders the `InspectorPanel::PrintPreflight` body inside the right docked inspector.
#[component]
pub fn PrintPreflightPanel() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();

    let (cfg, summary_el, body_cards) = {
        let app = state.read();
        let cfg = app.print_preflight.config;
        let report = app.print_preflight.report.as_ref();
        let summary_el = report.map(|r| summary_card(state, bridge, r));
        let body_cards: Vec<Element> = report
            .map(|r| {
                r.bodies
                    .iter()
                    .map(|finding| body_finding_card(state, bridge, finding))
                    .collect()
            })
            .unwrap_or_default();
        (cfg, summary_el, body_cards)
    };
    let overhang_deg = if cfg.max_overhang_deg.is_finite() {
        cfg.max_overhang_deg.clamp(0.0, 90.0)
    } else {
        45.0
    };
    let bed_z_mm = if cfg.build_plate_z_mm.is_finite() {
        cfg.build_plate_z_mm
    } else {
        0.0
    };

    rsx! {
        if let Some(card) = summary_el {
            {card}
        }

        div { class: "inspector-card",
            div { class: "field-label", "Pre-Flight Settings" }
            UnitExprInput {
                id: Some("preflight.overhang".to_owned()),
                label: "Overhang".to_owned(),
                value: format!("{overhang_deg:.1}"),
                unit: "deg".to_owned(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    let normalized = raw.trim().replace('°', " deg");
                    if let Ok(v) = app.eval_inline_expr(&normalized, Some(Dimension::ANGLE), Unit::Deg)
                        && (0.0..=90.0).contains(&v)
                    {
                        app.print_preflight.config.max_overhang_deg = v;
                        app.recompute_print_preflight();
                        sync_bridge(&bridge.read(), &app);
                    }
                },
                on_commit: move |raw: String| {
                    let mut app = state.write();
                    let normalized = raw.trim().replace('°', " deg");
                    match app.eval_inline_expr(&normalized, Some(Dimension::ANGLE), Unit::Deg) {
                        Ok(v) if (0.0..=90.0).contains(&v) => {
                            app.print_preflight.config.max_overhang_deg = v;
                            app.recompute_print_preflight();
                            sync_bridge(&bridge.read(), &app);
                        }
                        Ok(_) => {
                            app.toast = Some((true, "Overhang angle must be between 0 and 90 deg".to_owned()));
                        }
                        Err(err) => {
                            app.toast = Some((true, format!("{err}")));
                        }
                    }
                },
            }
            UnitExprInput {
                id: Some("preflight.bed_z".to_owned()),
                label: "Bed Z".to_owned(),
                value: format!("{bed_z_mm:.2}"),
                unit: "mm".to_owned(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_length_mm(&raw) {
                        app.print_preflight.config.build_plate_z_mm = v;
                        app.recompute_print_preflight();
                        sync_bridge(&bridge.read(), &app);
                    }
                },
                on_commit: move |raw: String| {
                    let mut app = state.write();
                    match app.eval_inline_length_mm(&raw) {
                        Ok(v) => {
                            app.print_preflight.config.build_plate_z_mm = v;
                            app.recompute_print_preflight();
                            sync_bridge(&bridge.read(), &app);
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
                        if let Err(err) = app.dispatch_human_action(&StudioAction::PrintPreflightClearHighlights) {
                            app.toast = Some((true, format!("{err}")));
                        }
                        sync_bridge(&bridge.read(), &app);
                    },
                    "Clear Highlights"
                }
                button {
                    class: "primary-btn",
                    onclick: move |_| {
                        let mut app = state.write();
                        if let Err(err) = app.dispatch_human_action(&StudioAction::PrintPreflightRecompute) {
                            app.toast = Some((true, format!("{err}")));
                        }
                        sync_bridge(&bridge.read(), &app);
                    },
                    "Re-Check"
                }
            }
        }

        for card in body_cards {
            {card}
        }
    }
}

fn summary_card(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    report: &PrintPreflightReport,
) -> Element {
    let (badge_text, badge_color) = if report.ready_to_print {
        ("Ready to Print", "#2ecc71")
    } else {
        ("Issues Found", "#e74c3c")
    };

    rsx! {
        div { class: "inspector-card",
            div { class: "readout-row",
                span { class: "field-label", "Status" }
                span {
                    class: "field-value mono",
                    style: "color: {badge_color}; font-weight: 600;",
                    "{badge_text}"
                }
            }
            div { class: "readout-row",
                span { class: "field-label", "Floating Parts" }
                span { class: "field-value mono", "{report.floating_body_count}" }
            }
            div { class: "readout-row",
                span { class: "field-label", "Islands" }
                span { class: "field-value mono", "{report.disconnected_island_count}" }
            }
            div { class: "readout-row field-stacked",
                span { class: "field-label", "Overhangs" }
                span {
                    class: "field-value mono",
                    "{report.total_overhang_triangles} ({report.total_overhang_area_mm2:.1} mm²)"
                }
            }
            div { class: "readout-row",
                span { class: "field-label", "Open Surfaces" }
                span { class: "field-value mono", "{report.open_surface_count}" }
            }
            if report.floating_body_count > 0 {
                div { style: "display: flex; flex-direction: row; justify-content: flex-end; margin-top: 6px;",
                    button {
                        class: "primary-btn",
                        onclick: move |_| {
                            let mut app = state.write();
                            let _ = app.drop_all_floating_to_build_plate();
                            sync_bridge(&bridge.read(), &app);
                        },
                        "Drop All to Build Plate"
                    }
                }
            }
        }
    }
}

fn body_finding_card(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    finding: &BodyPreflightFinding,
) -> Element {
    let body_id = finding.body_id;
    let gap_mm = -finding.drop_to_bed_dz_mm;
    let floating_label: Cow<'static, str> = if finding.floating_above_bed {
        Cow::Owned(format!("+{gap_mm:.2} mm"))
    } else {
        Cow::Borrowed("Grounded")
    };
    let island_label = if finding.disconnected_island {
        "Disconnected"
    } else {
        "Connected"
    };

    rsx! {
        div {
            key: "preflight-body-{body_id.0}",
            class: "inspector-card",
            div { class: "field-label", "{finding.name}" }
            div { class: "readout-row",
                span { class: "field-label", "Bed Contact" }
                span { class: "field-value mono", "{floating_label}" }
            }
            div { class: "readout-row",
                span { class: "field-label", "Island" }
                span { class: "field-value mono", "{island_label}" }
            }
            div { class: "readout-row field-stacked",
                span { class: "field-label", "Overhangs" }
                span {
                    class: "field-value mono",
                    "{finding.overhang_triangle_count} ({finding.overhang_area_mm2:.1} mm²)"
                }
            }
            div { class: "readout-row",
                span { class: "field-label", "Open Edges" }
                span { class: "field-value mono", "{finding.open_boundary_edge_count}" }
            }
            if finding.floating_above_bed {
                div { style: "display: flex; flex-direction: row; justify-content: flex-end; margin-top: 6px;",
                    button {
                        class: "primary-btn",
                        onclick: move |_| {
                            let mut app = state.write();
                            let _ = app.drop_body_to_build_plate(body_id);
                            sync_bridge(&bridge.read(), &app);
                        },
                        "Drop to Build Plate"
                    }
                }
            }
        }
    }
}
