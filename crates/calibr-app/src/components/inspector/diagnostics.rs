use cadr::brep::MassProperties;
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use super::part::{flat_readout_row, flat_section_head};
use crate::components::icons::{CadIcon, CadIconSvg};
use crate::state::{InspectorPanel, StudioState};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

pub(super) fn render_diagnostics(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    panel: InspectorPanel,
    measure_mass: Option<MassProperties>,
) -> Element {
    match panel {
        InspectorPanel::DirectEdit {
            op_name,
            delta_label,
            ptn_status,
            ..
        } => rsx! {
            div { class: "inspector-flat-section", style: "border-top: none;",
                {flat_section_head("Direct Edit")}
                {flat_readout_row("Operation", op_name, false)}
                {flat_readout_row("Delta", delta_label, true)}
                {flat_readout_row("PTN Health", ptn_status, false)}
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
            div { class: "inspector-flat-section", style: "border-top: none;",
                {flat_section_head("STEP Healing Summary")}
                {flat_readout_row("Entities", report.entity_count.to_string(), true)}
                {flat_readout_row("Closed Solids", report.closed_solids.to_string(), true)}
                {flat_readout_row("Open Surfaces", report.open_surfaces.to_string(), true)}
                {flat_readout_row("Merged Vertices", report.merged_vertices.to_string(), true)}
                {flat_readout_row("Merged Edges", report.merged_edges.to_string(), true)}
                {flat_readout_row("Flipped Faces", report.flipped_faces.to_string(), true)}
                {flat_readout_row("Repaired PCurves", report.repaired_pcurves.to_string(), true)}
            }
            if !report.warnings.is_empty() {
                div { class: "inspector-flat-section",
                    {flat_section_head("Warnings")}
                    for warn in report.warnings {
                        div { class: "field-label", "{warn}" }
                    }
                }
            }
        },
        InspectorPanel::Measure(m) => rsx! {
            div { class: "inspector-flat-section", style: "border-top: none;",
                {flat_section_head("Measurement")}
                {flat_readout_row("Min Distance", format!("{:.3} mm", m.min_distance_mm), true)}
                if let Some(center) = m.center_distance_mm {
                    {flat_readout_row("Center Dist", format!("{center:.3} mm"), true)}
                }
                if let Some(max_d) = m.max_distance_mm {
                    {flat_readout_row("Max Distance", format!("{max_d:.3} mm"), true)}
                }
                div { class: "readout-row field-stacked",
                    span { class: "field-label", "dX / dY / dZ" }
                    span {
                        class: "field-value mono",
                        "{m.delta_xyz_mm[0]:.2}, {m.delta_xyz_mm[1]:.2}, {m.delta_xyz_mm[2]:.2}"
                    }
                }
                if let Some(ang) = m.angle_deg {
                    {flat_readout_row("Angle", format!("{ang:.2}°"), true)}
                }
                if let Some(ra) = m.radius_a_mm {
                    {flat_readout_row("Radius A", format!("R {ra:.3} mm (Ø {:.3})", ra * 2.0), true)}
                }
                if let Some(rb) = m.radius_b_mm {
                    {flat_readout_row("Radius B", format!("R {rb:.3} mm (Ø {:.3})", rb * 2.0), true)}
                }
                if let Some(la) = m.length_a_mm {
                    {flat_readout_row("Length A", format!("{la:.3} mm"), true)}
                }
                if let Some(lb) = m.length_b_mm {
                    {flat_readout_row("Length B", format!("{lb:.3} mm"), true)}
                }
            }
            if let Some(mp) = measure_mass {
                {
                    let vol_cm3 = mp.volume / 1000.0;
                    let area_cm2 = mp.surface_area / 100.0;
                    let mass_g = mp.mass * 1000.0;
                    let ic = mp.inertia_centroid;
                    let pm = mp.principal_moments;
                    rsx! {
                        div { class: "inspector-flat-section",
                            {flat_section_head("Mass Properties")}
                            {flat_readout_row("Volume", format!("{vol_cm3:.3} cm³"), true)}
                            {flat_readout_row("Surface Area", format!("{area_cm2:.3} cm²"), true)}
                            {flat_readout_row("Mass", format!("{mass_g:.2} g ({:.4} kg)", mp.mass), true)}
                            div { class: "readout-row field-stacked",
                                span { class: "field-label", "CG [X, Y, Z]" }
                                span {
                                    class: "field-value mono",
                                    "{mp.centroid[0]:.2}, {mp.centroid[1]:.2}, {mp.centroid[2]:.2} mm"
                                }
                            }
                            div { class: "readout-row field-stacked",
                                span { class: "field-label", "Principal I [I1, I2, I3]" }
                                span {
                                    class: "field-value mono",
                                    "{pm[0]:.2}, {pm[1]:.2}, {pm[2]:.2} kg·mm²"
                                }
                            }
                            div { class: "readout-row field-stacked",
                                span { class: "field-label", "Inertia [Ixx, Iyy, Izz]" }
                                span {
                                    class: "field-value mono",
                                    "{ic[0][0]:.2}, {ic[1][1]:.2}, {ic[2][2]:.2} kg·mm²"
                                }
                            }
                            div { class: "readout-row field-stacked",
                                span { class: "field-label", "Products [Ixy, Ixz, Iyz]" }
                                span {
                                    class: "field-value mono",
                                    "{ic[0][1]:.2}, {ic[0][2]:.2}, {ic[1][2]:.2} kg·mm²"
                                }
                            }
                        }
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
            div { class: "inspector-flat-section", style: "border-top: none;",
                {flat_section_head("CST Diff")}
                {flat_readout_row("Volume Δ", format!("{volume_delta_mm3:+.1} mm³"), true)}
                {flat_readout_row("Mass Δ", format!("{mass_delta_g:+.2} g"), true)}
            }
            div { class: "inspector-flat-section",
                {flat_section_head("Delta Lines")}
                div { class: "diff-block",
                    for line in old_lines.iter().take(6) {
                        div { class: "diff-line-old", "- {line}" }
                    }
                    for line in new_lines.iter().take(6) {
                        div { class: "diff-line-new", "+ {line}" }
                    }
                }
            }
        },
        InspectorPanel::ErrorDetail {
            code, detail, hint, ..
        } => rsx! {
            div { class: "inspector-flat-section", style: "border-top: none;",
                div { class: "error-box",
                    div { class: "error-code",
                        CadIconSvg { icon: CadIcon::Error, size: 13 }
                        span { " {code}" }
                    }
                    div { class: "error-detail", "{detail}" }
                    div { class: "error-hint", "{hint}" }
                }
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
            div { class: "inspector-flat-section", style: "border-top: none;",
                {flat_section_head("Model Store")}
                {flat_readout_row(
                    "Manifold Check",
                    if check_ok { "PASS" } else { "FAIL" }.to_owned(),
                    true,
                )}
                {flat_readout_row("Solids", solid_count.to_string(), true)}
                div { class: "readout-row field-stacked",
                    span { class: "field-label", "V / E / F" }
                    span { class: "field-value", "{vef.0} / {vef.1} / {vef.2}" }
                }
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Euler χ (R={euler_r})" }
                    span { class: "field-value mono", "{euler_chi}" }
                }
                {flat_readout_row("BLAKE3", digest_short, true)}
                {flat_readout_row(
                    "Undo Ring",
                    format!("{} / {undo_capacity}", undo_entries.len()),
                    true,
                )}
            }
            if !undo_entries.is_empty() {
                div { class: "inspector-flat-section",
                    {flat_section_head("Recent Undo Entries")}
                    for entry in undo_entries.iter().take(8) {
                        div { class: "field-label mono", "{entry}" }
                    }
                }
            }
        },
        _ => rsx! {},
    }
}
