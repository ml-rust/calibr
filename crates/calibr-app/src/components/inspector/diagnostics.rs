use cadr::brep::MassProperties;
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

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
                    span { class: "field-value mono", "{m.min_distance_mm:.3} mm" }
                }
                if let Some(center) = m.center_distance_mm {
                    div { class: "readout-row",
                        span { class: "field-label", "Center Dist" }
                        span { class: "field-value mono", "{center:.3} mm" }
                    }
                }
                if let Some(max_d) = m.max_distance_mm {
                    div { class: "readout-row",
                        span { class: "field-label", "Max Distance" }
                        span { class: "field-value mono", "{max_d:.3} mm" }
                    }
                }
                div { class: "readout-row field-stacked",
                    span { class: "field-label", "dX / dY / dZ" }
                    span {
                        class: "field-value mono",
                        "{m.delta_xyz_mm[0]:.2}, {m.delta_xyz_mm[1]:.2}, {m.delta_xyz_mm[2]:.2}"
                    }
                }
                if let Some(ang) = m.angle_deg {
                    div { class: "readout-row",
                        span { class: "field-label", "Angle" }
                        span { class: "field-value mono", "{ang:.2}°" }
                    }
                }
                if let Some(ra) = m.radius_a_mm {
                    div { class: "readout-row",
                        span { class: "field-label", "Radius A" }
                        span { class: "field-value mono", "R {ra:.3} mm (Ø {ra * 2.0:.3})" }
                    }
                }
                if let Some(rb) = m.radius_b_mm {
                    div { class: "readout-row",
                        span { class: "field-label", "Radius B" }
                        span { class: "field-value mono", "R {rb:.3} mm (Ø {rb * 2.0:.3})" }
                    }
                }
                if let Some(la) = m.length_a_mm {
                    div { class: "readout-row",
                        span { class: "field-label", "Length A" }
                        span { class: "field-value mono", "{la:.3} mm" }
                    }
                }
                if let Some(lb) = m.length_b_mm {
                    div { class: "readout-row",
                        span { class: "field-label", "Length B" }
                        span { class: "field-value mono", "{lb:.3} mm" }
                    }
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
                        div { class: "inspector-card",
                            div { class: "readout-row",
                                span { class: "field-label", "Volume" }
                                span { class: "field-value mono", "{vol_cm3:.3} cm³" }
                            }
                            div { class: "readout-row",
                                span { class: "field-label", "Surface Area" }
                                span { class: "field-value mono", "{area_cm2:.3} cm²" }
                            }
                            div { class: "readout-row",
                                span { class: "field-label", "Mass" }
                                span { class: "field-value mono", "{mass_g:.2} g ({mp.mass:.4} kg)" }
                            }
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
            code, detail, hint, ..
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
        _ => rsx! {},
    }
}
