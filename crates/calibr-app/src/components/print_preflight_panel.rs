//! Inspector panel component for 3D Print Pre-Flight Checks: build-plate grounding,
//! disconnected islands, overhang angle threshold, open boundary edges, and 1-click Drop to Build Plate.

use std::borrow::Cow;

use calibr::sim::{BodyPreflightFinding, PrintPreflightReport};
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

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
            div { class: "field-row",
                span { class: "field-label", "Overhang (°)" }
                input {
                    class: "field-input",
                    r#type: "text",
                    value: "{overhang_deg:.1}",
                    onfocus: move |_| {
                        state.write().text_input_focused = true;
                    },
                    onblur: move |_| {
                        state.write().text_input_focused = false;
                    },
                    oninput: move |evt: FormEvent| {
                        if let Ok(v) = evt.value().trim().parse::<f64>()
                            && v.is_finite()
                            && (0.0..=90.0).contains(&v)
                        {
                            let mut app = state.write();
                            app.print_preflight.config.max_overhang_deg = v;
                            app.recompute_print_preflight();
                            sync_bridge(&bridge.read(), &app);
                        }
                    },
                }
            }
            div { class: "field-row",
                span { class: "field-label", "Bed Z (mm)" }
                input {
                    class: "field-input",
                    r#type: "text",
                    value: "{bed_z_mm:.2}",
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
                            app.print_preflight.config.build_plate_z_mm = v;
                            app.recompute_print_preflight();
                            sync_bridge(&bridge.read(), &app);
                        }
                    },
                }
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
            div { class: "field-row",
                span { class: "field-label", "Status" }
                span {
                    class: "field-value mono",
                    style: "color: {badge_color}; font-weight: 600;",
                    "{badge_text}"
                }
            }
            div { class: "field-row",
                span { class: "field-label", "Floating Parts" }
                span { class: "field-value mono", "{report.floating_body_count}" }
            }
            div { class: "field-row",
                span { class: "field-label", "Islands" }
                span { class: "field-value mono", "{report.disconnected_island_count}" }
            }
            div { class: "field-row field-stacked",
                span { class: "field-label", "Overhangs" }
                span {
                    class: "field-value mono",
                    "{report.total_overhang_triangles} ({report.total_overhang_area_mm2:.1} mm²)"
                }
            }
            div { class: "field-row",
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
            div { class: "field-row",
                span { class: "field-label", "Bed Contact" }
                span { class: "field-value mono", "{floating_label}" }
            }
            div { class: "field-row",
                span { class: "field-label", "Island" }
                span { class: "field-value mono", "{island_label}" }
            }
            div { class: "field-row field-stacked",
                span { class: "field-label", "Overhangs" }
                span {
                    class: "field-value mono",
                    "{finding.overhang_triangle_count} ({finding.overhang_area_mm2:.1} mm²)"
                }
            }
            div { class: "field-row",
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
