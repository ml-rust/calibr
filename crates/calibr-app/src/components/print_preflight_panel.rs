//! Inspector panel component for 3D Print Pre-Flight Checks: build-plate grounding,
//! disconnected islands, overhang angle threshold, open boundary edges, and 1-click Drop to Build Plate.

use std::borrow::Cow;

use calibr::model::{Dimension, Unit};
use calibr::sim::{BodyPreflightFinding, PrintPreflightReport};
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::widgets::UnitExprInput;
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
    let bed_x_mm = if cfg.bed_size_xy_mm[0].is_finite() && cfg.bed_size_xy_mm[0] > 0.0 {
        cfg.bed_size_xy_mm[0]
    } else {
        250.0
    };
    let bed_y_mm = if cfg.bed_size_xy_mm[1].is_finite() && cfg.bed_size_xy_mm[1] > 0.0 {
        cfg.bed_size_xy_mm[1]
    } else {
        250.0
    };
    let max_z_mm = if cfg.max_z_mm.is_finite() && cfg.max_z_mm > 0.0 {
        cfg.max_z_mm
    } else {
        250.0
    };
    let min_wall_mm = if cfg.min_wall_thickness_mm.is_finite() && cfg.min_wall_thickness_mm >= 0.0 {
        cfg.min_wall_thickness_mm
    } else {
        0.8
    };

    let has_summary = summary_el.is_some();
    let row_cls = flat_row_class();

    rsx! {
        if let Some(card) = summary_el {
            {card}
        }

        div {
            class: "inspector-flat-section",
            style: if has_summary { "" } else { "border-top: none;" },
            {flat_section_head("Pre-Flight Settings")}
            UnitExprInput {
                id: Some("preflight.overhang".to_owned()),
                label: "Overhang".to_owned(),
                value: format!("{overhang_deg:.1}"),
                unit: "deg".to_owned(),
                wrapper_class: row_cls.clone(),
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
                wrapper_class: row_cls.clone(),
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
            UnitExprInput {
                id: Some("preflight.bed_x".to_owned()),
                label: "Bed X".to_owned(),
                value: format!("{bed_x_mm:.1}"),
                unit: "mm".to_owned(),
                wrapper_class: row_cls.clone(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_length_mm(&raw) && v > 0.0 {
                        app.print_preflight.config.bed_size_xy_mm[0] = v;
                        app.recompute_print_preflight();
                        sync_bridge(&bridge.read(), &app);
                    }
                },
                on_commit: move |raw: String| {
                    let mut app = state.write();
                    match app.eval_inline_length_mm(&raw) {
                        Ok(v) if v > 0.0 => {
                            app.print_preflight.config.bed_size_xy_mm[0] = v;
                            app.recompute_print_preflight();
                            sync_bridge(&bridge.read(), &app);
                        }
                        Ok(_) => {
                            app.toast = Some((true, "Bed X must be positive".to_owned()));
                        }
                        Err(err) => {
                            app.toast = Some((true, format!("{err}")));
                        }
                    }
                },
            }
            UnitExprInput {
                id: Some("preflight.bed_y".to_owned()),
                label: "Bed Y".to_owned(),
                value: format!("{bed_y_mm:.1}"),
                unit: "mm".to_owned(),
                wrapper_class: row_cls.clone(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_length_mm(&raw) && v > 0.0 {
                        app.print_preflight.config.bed_size_xy_mm[1] = v;
                        app.recompute_print_preflight();
                        sync_bridge(&bridge.read(), &app);
                    }
                },
                on_commit: move |raw: String| {
                    let mut app = state.write();
                    match app.eval_inline_length_mm(&raw) {
                        Ok(v) if v > 0.0 => {
                            app.print_preflight.config.bed_size_xy_mm[1] = v;
                            app.recompute_print_preflight();
                            sync_bridge(&bridge.read(), &app);
                        }
                        Ok(_) => {
                            app.toast = Some((true, "Bed Y must be positive".to_owned()));
                        }
                        Err(err) => {
                            app.toast = Some((true, format!("{err}")));
                        }
                    }
                },
            }
            UnitExprInput {
                id: Some("preflight.max_z".to_owned()),
                label: "Max Z".to_owned(),
                value: format!("{max_z_mm:.1}"),
                unit: "mm".to_owned(),
                wrapper_class: row_cls.clone(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_length_mm(&raw) && v > 0.0 {
                        app.print_preflight.config.max_z_mm = v;
                        app.recompute_print_preflight();
                        sync_bridge(&bridge.read(), &app);
                    }
                },
                on_commit: move |raw: String| {
                    let mut app = state.write();
                    match app.eval_inline_length_mm(&raw) {
                        Ok(v) if v > 0.0 => {
                            app.print_preflight.config.max_z_mm = v;
                            app.recompute_print_preflight();
                            sync_bridge(&bridge.read(), &app);
                        }
                        Ok(_) => {
                            app.toast = Some((true, "Max Z must be positive".to_owned()));
                        }
                        Err(err) => {
                            app.toast = Some((true, format!("{err}")));
                        }
                    }
                },
            }
            UnitExprInput {
                id: Some("preflight.min_wall".to_owned()),
                label: "Min Wall".to_owned(),
                value: format!("{min_wall_mm:.2}"),
                unit: "mm".to_owned(),
                wrapper_class: row_cls,
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_length_mm(&raw) && v >= 0.0 {
                        app.print_preflight.config.min_wall_thickness_mm = v;
                        app.recompute_print_preflight();
                        sync_bridge(&bridge.read(), &app);
                    }
                },
                on_commit: move |raw: String| {
                    let mut app = state.write();
                    match app.eval_inline_length_mm(&raw) {
                        Ok(v) if v >= 0.0 => {
                            app.print_preflight.config.min_wall_thickness_mm = v;
                            app.recompute_print_preflight();
                            sync_bridge(&bridge.read(), &app);
                        }
                        Ok(_) => {
                            app.toast = Some((true, "Min wall thickness must be non-negative".to_owned()));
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
        div { class: "inspector-flat-section", style: "border-top: none;",
            {flat_section_head("Pre-Flight Summary")}
            div { class: "inspector-flat-row readout-row",
                span { class: "field-label", "Status" }
                span {
                    class: "field-value mono",
                    style: "color: {badge_color}; font-weight: 600;",
                    "{badge_text}"
                }
            }
            div { class: "inspector-flat-row readout-row",
                span { class: "field-label", "Floating Parts" }
                span { class: "field-value mono", "{report.floating_body_count}" }
            }
            div { class: "inspector-flat-row readout-row",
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
            div { class: "inspector-flat-row readout-row",
                span { class: "field-label", "Open Surfaces" }
                span { class: "field-value mono", "{report.open_surface_count}" }
            }
            div { class: "readout-row field-stacked",
                span { class: "field-label", "Build Volume" }
                span {
                    class: "field-value mono",
                    if report.scene_exceeds_build_volume || report.build_volume_exceeded_count > 0 {
                        "Exceeded (+{report.scene_exceeded_dimensions_mm[0]:.1}, +{report.scene_exceeded_dimensions_mm[1]:.1}, +{report.scene_exceeded_dimensions_mm[2]:.1} mm)"
                    } else {
                        "Within Bounds"
                    }
                }
            }
            div { class: "readout-row field-stacked",
                span { class: "field-label", "Thin Walls" }
                span {
                    class: "field-value mono",
                    if let Some(min_w) = report.min_wall_thickness_mm {
                        "{report.total_thin_wall_triangles} tris (min {min_w:.2} mm)"
                    } else {
                        "0"
                    }
                }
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
            class: "inspector-flat-section",
            {flat_section_head(&finding.name)}
            div { class: "inspector-flat-row readout-row",
                span { class: "field-label", "Bed Contact" }
                span { class: "field-value mono", "{floating_label}" }
            }
            div { class: "inspector-flat-row readout-row",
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
            div { class: "inspector-flat-row readout-row",
                span { class: "field-label", "Open Edges" }
                span { class: "field-value mono", "{finding.open_boundary_edge_count}" }
            }
            div { class: "inspector-flat-row readout-row",
                span { class: "field-label", "Build Vol" }
                span {
                    class: "field-value mono",
                    if finding.exceeds_build_volume {
                        "+{finding.exceeded_dimensions_mm[0]:.1},+{finding.exceeded_dimensions_mm[1]:.1},+{finding.exceeded_dimensions_mm[2]:.1} mm"
                    } else {
                        "OK"
                    }
                }
            }
            div { class: "inspector-flat-row readout-row",
                span { class: "field-label", "Thin Walls" }
                span {
                    class: "field-value mono",
                    if let Some(min_w) = finding.min_measured_wall_mm {
                        "{finding.thin_wall_triangle_count} ({min_w:.2} mm)"
                    } else {
                        "0"
                    }
                }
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
