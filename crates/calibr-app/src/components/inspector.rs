//! Context-sensitive Right Inspector (`260 px`, hidden when idle or `ExportModal`)
//! for Feature Edit, Direct Edit, STEP Healing, Measurement, CST Diff, Error Detail, and Model Store.

use dioxus_native::prelude::*;

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::state::{InspectorPanel, StudioState};

/// Right contextual inspector panel (`260 px`).
#[component]
pub fn Inspector() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let panel = state.read().inspector.clone();

    if !panel.is_docked() {
        return rsx! {};
    }

    let header_title = match &panel {
        InspectorPanel::FeatureEdit { title, .. }
        | InspectorPanel::DirectEdit { title, .. }
        | InspectorPanel::ErrorDetail { title, .. } => title.clone(),
        InspectorPanel::HealReport(_) => "STEP Healing Report".to_string(),
        InspectorPanel::Measure(_) => "Measurement Probe".to_string(),
        InspectorPanel::CstDiff { .. } => "CST Revision Diff".to_string(),
        InspectorPanel::ModelStoreDrawer { .. } => "Topology & Store".to_string(),
        InspectorPanel::Hidden | InspectorPanel::ExportModal { .. } => String::new(),
    };

    rsx! {
        aside { class: "right-inspector",
            div { class: "inspector-header",
                span { class: "inspector-title", "{header_title}" }
                button {
                    class: "icon-btn",
                    title: "Close Inspector",
                    onclick: move |_| {
                        state.write().inspector = InspectorPanel::Hidden;
                    },
                    "×"
                }
            }

            div { class: "inspector-scroll",
                match panel {
                    InspectorPanel::FeatureEdit { fields, mode_chips, .. } => rsx! {
                        div { class: "inspector-card",
                            for (label, val) in fields {
                                div { class: "field-row",
                                    span { class: "field-label", "{label}" }
                                    span { class: "field-value", "{val}" }
                                }
                            }
                        }
                        if !mode_chips.is_empty() {
                            div { class: "chip-row",
                                for (chip_label, active) in mode_chips {
                                    span {
                                        class: if active { "mode-chip active" } else { "mode-chip" },
                                        "{chip_label}"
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
                            div { class: "field-row",
                                span { class: "field-label", "Operation" }
                                span { class: "field-value", "{op_name}" }
                            }
                            div { class: "field-row",
                                span { class: "field-label", "Delta" }
                                span { class: "field-value", "{delta_label}" }
                            }
                            div { class: "field-row",
                                span { class: "field-label", "PTN Health" }
                                span { class: "field-value", "{ptn_status}" }
                            }
                        }
                    },
                    InspectorPanel::HealReport(report) => rsx! {
                        div { class: "inspector-card",
                            div { class: "field-row",
                                span { class: "field-label", "Entities" }
                                span { class: "field-value", "{report.entity_count}" }
                            }
                            div { class: "field-row",
                                span { class: "field-label", "Closed Solids" }
                                span { class: "field-value", "{report.closed_solids}" }
                            }
                            div { class: "field-row",
                                span { class: "field-label", "Open Surfaces" }
                                span { class: "field-value", "{report.open_surfaces}" }
                            }
                            div { class: "field-row",
                                span { class: "field-label", "Merged Vertices" }
                                span { class: "field-value", "{report.merged_vertices}" }
                            }
                            div { class: "field-row",
                                span { class: "field-label", "Merged Edges" }
                                span { class: "field-value", "{report.merged_edges}" }
                            }
                            div { class: "field-row",
                                span { class: "field-label", "Flipped Faces" }
                                span { class: "field-value", "{report.flipped_faces}" }
                            }
                            div { class: "field-row",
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
                            div { class: "field-row",
                                span { class: "field-label", "Min Distance" }
                                span { class: "field-value", "{m.min_distance_mm:.3} mm" }
                            }
                            if let Some(center) = m.center_distance_mm {
                                div { class: "field-row",
                                    span { class: "field-label", "Center Dist" }
                                    span { class: "field-value", "{center:.3} mm" }
                                }
                            }
                            if let Some(max_d) = m.max_distance_mm {
                                div { class: "field-row",
                                    span { class: "field-label", "Max Distance" }
                                    span { class: "field-value", "{max_d:.3} mm" }
                                }
                            }
                            div { class: "field-row",
                                span { class: "field-label", "dX / dY / dZ" }
                                span {
                                    class: "field-value",
                                    "{m.delta_xyz_mm[0]:.2}, {m.delta_xyz_mm[1]:.2}, {m.delta_xyz_mm[2]:.2}"
                                }
                            }
                            if let Some(ang) = m.angle_deg {
                                div { class: "field-row",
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
                            div { class: "field-row",
                                span { class: "field-label", "Volume Δ" }
                                span { class: "field-value", "{volume_delta_mm3:+.1} mm³" }
                            }
                            div { class: "field-row",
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
                            div { class: "field-row",
                                span { class: "field-label", "Manifold Check" }
                                span { class: "field-value", if check_ok { "PASS" } else { "FAIL" } }
                            }
                            div { class: "field-row",
                                span { class: "field-label", "Solids" }
                                span { class: "field-value", "{solid_count}" }
                            }
                            div { class: "field-row",
                                span { class: "field-label", "V / E / F" }
                                span { class: "field-value", "{vef.0} / {vef.1} / {vef.2}" }
                            }
                            div { class: "field-row",
                                span { class: "field-label", "Euler χ (R={euler_r})" }
                                span { class: "field-value", "{euler_chi}" }
                            }
                            div { class: "field-row",
                                span { class: "field-label", "BLAKE3" }
                                span { class: "field-value", "{digest_short}" }
                            }
                            div { class: "field-row",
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
                    InspectorPanel::Hidden | InspectorPanel::ExportModal { .. } => rsx! {},
                }
            }
        }
    }
}
