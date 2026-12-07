//! Context-sensitive Right Inspector (`260 px`, hidden when idle or `ExportModal`)
//! for Feature Edit, Direct Edit, STEP Healing, Measurement, CST Diff, Error Detail, and Model Store.

use calibr::sim::ElementOrder;
use dioxus_native::prelude::*;

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::state::{InspectorPanel, SimSetupState, StudioState};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

/// Right contextual inspector panel (`260 px`).
#[component]
pub fn Inspector() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let (panel, sim_setup) = {
        let app = state.read();
        (app.inspector.clone(), app.sim_setup.clone())
    };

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
        InspectorPanel::SimSetup => "FEA Simulation Setup".to_string(),
        InspectorPanel::SurfaceKnit { .. } => "Surface Knit & Thicken".to_string(),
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
                            for (idx, (label, val)) in fields.iter().enumerate() {
                                div {
                                    key: "field-{idx}-{label}",
                                    class: if label.len() + val.len() > 21 || val.len() > 13 {
                                        "field-row field-stacked"
                                    } else {
                                        "field-row"
                                    },
                                    span { class: "field-label", "{label}" }
                                    input {
                                        class: "field-input",
                                        r#type: "text",
                                        value: "{val}",
                                        oninput: {
                                            let field_idx = idx;
                                            move |evt: FormEvent| {
                                                let next_val = evt.value();
                                                let mut app = state.write();
                                                if let InspectorPanel::FeatureEdit {
                                                    ref mut fields, ..
                                                } = app.inspector
                                                    && let Some(slot) = fields.get_mut(field_idx)
                                                {
                                                    slot.1 = next_val;
                                                }
                                            }
                                        },
                                        onchange: {
                                            let param_name = label.clone();
                                            move |evt: FormEvent| {
                                                let next_val = evt.value();
                                                let mut app = state.write();
                                                if let Err(err) =
                                                    app.apply_param_edit(&param_name, &next_val)
                                                {
                                                    app.toast = Some((true, format!("{err}")));
                                                }
                                                sync_bridge(&bridge.read(), &app);
                                            }
                                        },
                                    }
                                }
                            }
                            div { style: "display: flex; flex-direction: row; justify-content: flex-end; gap: 6px; margin-top: 6px;",
                                button {
                                    class: "primary-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        let edits = match &app.inspector {
                                            InspectorPanel::FeatureEdit { fields, .. } => {
                                                fields.clone()
                                            }
                                            _ => Vec::new(),
                                        };
                                        for (name, expr) in edits {
                                            if let Err(err) = app.apply_param_edit(&name, &expr) {
                                                app.toast = Some((true, format!("{err}")));
                                            }
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "Apply & Regen"
                                }
                            }
                        }
                        if !mode_chips.is_empty() {
                            div { class: "chip-row",
                                for (chip_idx, (chip_label, active)) in mode_chips.iter().enumerate() {
                                    button {
                                        key: "chip-{chip_idx}-{chip_label}",
                                        class: if *active { "mode-chip active" } else { "mode-chip" },
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            if let InspectorPanel::FeatureEdit {
                                                ref mut mode_chips,
                                                ..
                                            } = app.inspector
                                                && let Some(slot) = mode_chips.get_mut(chip_idx)
                                            {
                                                slot.1 = !slot.1;
                                            }
                                            app.bump_geometry_revision();
                                            sync_bridge(&bridge.read(), &app);
                                        },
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
                    InspectorPanel::SimSetup => rsx! {
                        div { class: "chip-row",
                            button {
                                class: if sim_setup.material_name.contains("6061") {
                                    "mode-chip active"
                                } else {
                                    "mode-chip"
                                },
                                onclick: move |_| {
                                    let mut app = state.write();
                                    let prev_order = app.sim_setup.element_order;
                                    let prev_fix = app.sim_setup.fixed_set.clone();
                                    let prev_load = app.sim_setup.load_set.clone();
                                    let prev_f = app.sim_setup.load_force_n;
                                    app.sim_setup = SimSetupState::al_6061();
                                    app.sim_setup.element_order = prev_order;
                                    app.sim_setup.fixed_set = prev_fix;
                                    app.sim_setup.load_set = prev_load;
                                    app.sim_setup.load_force_n = prev_f;
                                },
                                "Al 6061"
                            }
                            button {
                                class: if sim_setup.material_name.contains("Steel") {
                                    "mode-chip active"
                                } else {
                                    "mode-chip"
                                },
                                onclick: move |_| {
                                    let mut app = state.write();
                                    let prev_order = app.sim_setup.element_order;
                                    let prev_fix = app.sim_setup.fixed_set.clone();
                                    let prev_load = app.sim_setup.load_set.clone();
                                    let prev_f = app.sim_setup.load_force_n;
                                    app.sim_setup = SimSetupState::steel_1045();
                                    app.sim_setup.element_order = prev_order;
                                    app.sim_setup.fixed_set = prev_fix;
                                    app.sim_setup.load_set = prev_load;
                                    app.sim_setup.load_force_n = prev_f;
                                },
                                "Steel 1045"
                            }
                            button {
                                class: if sim_setup.material_name.contains("Ti-") {
                                    "mode-chip active"
                                } else {
                                    "mode-chip"
                                },
                                onclick: move |_| {
                                    let mut app = state.write();
                                    let prev_order = app.sim_setup.element_order;
                                    let prev_fix = app.sim_setup.fixed_set.clone();
                                    let prev_load = app.sim_setup.load_set.clone();
                                    let prev_f = app.sim_setup.load_force_n;
                                    app.sim_setup = SimSetupState::ti_6al_4v();
                                    app.sim_setup.element_order = prev_order;
                                    app.sim_setup.fixed_set = prev_fix;
                                    app.sim_setup.load_set = prev_load;
                                    app.sim_setup.load_force_n = prev_f;
                                },
                                "Ti-6Al-4V"
                            }
                        }
                        div { class: "chip-row",
                            button {
                                class: if sim_setup.element_order == ElementOrder::Tet4 {
                                    "mode-chip active"
                                } else {
                                    "mode-chip"
                                },
                                onclick: move |_| {
                                    state.write().sim_setup.element_order = ElementOrder::Tet4;
                                },
                                "Tet4"
                            }
                            button {
                                class: if sim_setup.element_order == ElementOrder::Tet10Straight {
                                    "mode-chip active"
                                } else {
                                    "mode-chip"
                                },
                                onclick: move |_| {
                                    state.write().sim_setup.element_order = ElementOrder::Tet10Straight;
                                },
                                "Tet10"
                            }
                        }
                        div { class: "inspector-card",
                            div { class: "field-row",
                                span { class: "field-label", "Material" }
                                input {
                                    class: "field-input",
                                    r#type: "text",
                                    value: "{sim_setup.material_name}",
                                    oninput: move |evt: FormEvent| {
                                        state.write().sim_setup.material_name = evt.value();
                                    },
                                }
                            }
                            div { class: "field-row",
                                span { class: "field-label", "E (MPa)" }
                                input {
                                    class: "field-input",
                                    r#type: "text",
                                    value: "{sim_setup.youngs_modulus_mpa:.0}",
                                    oninput: move |evt: FormEvent| {
                                        if let Ok(v) = evt.value().trim().parse::<f64>()
                                            && v > 0.0
                                        {
                                            state.write().sim_setup.youngs_modulus_mpa = v;
                                        }
                                    },
                                }
                            }
                            div { class: "field-row",
                                span { class: "field-label", "Poisson ν" }
                                input {
                                    class: "field-input",
                                    r#type: "text",
                                    value: "{sim_setup.poissons_ratio:.3}",
                                    oninput: move |evt: FormEvent| {
                                        if let Ok(v) = evt.value().trim().parse::<f64>()
                                            && (0.01..0.49).contains(&v)
                                        {
                                            state.write().sim_setup.poissons_ratio = v;
                                        }
                                    },
                                }
                            }
                            div { class: "field-row",
                                span { class: "field-label", "Yield (MPa)" }
                                input {
                                    class: "field-input",
                                    r#type: "text",
                                    value: "{sim_setup.yield_mpa:.1}",
                                    oninput: move |evt: FormEvent| {
                                        if let Ok(v) = evt.value().trim().parse::<f64>()
                                            && v > 0.0
                                        {
                                            state.write().sim_setup.yield_mpa = v;
                                        }
                                    },
                                }
                            }
                            div { class: "field-row",
                                span { class: "field-label", "Fixed Set" }
                                input {
                                    class: "field-input",
                                    r#type: "text",
                                    value: "{sim_setup.fixed_set}",
                                    oninput: move |evt: FormEvent| {
                                        let mut app = state.write();
                                        app.sim_setup.fixed_set = evt.value();
                                        app.update_sim_overlay_arrows();
                                        app.bump_sketch_revision();
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                }
                            }
                            div { class: "field-row",
                                span { class: "field-label", "Load Set" }
                                input {
                                    class: "field-input",
                                    r#type: "text",
                                    value: "{sim_setup.load_set}",
                                    oninput: move |evt: FormEvent| {
                                        let mut app = state.write();
                                        app.sim_setup.load_set = evt.value();
                                        app.update_sim_overlay_arrows();
                                        app.bump_sketch_revision();
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                }
                            }
                            div { class: "field-row",
                                span { class: "field-label", "Force Fz (N)" }
                                input {
                                    class: "field-input",
                                    r#type: "text",
                                    value: "{sim_setup.load_force_n[2]:.1}",
                                    oninput: move |evt: FormEvent| {
                                        if let Ok(v) = evt.value().trim().parse::<f64>() {
                                            let mut app = state.write();
                                            app.sim_setup.load_force_n[2] = v;
                                            app.update_sim_overlay_arrows();
                                            app.bump_sketch_revision();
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
                                        if let Err(err) = app.sim_generate_mesh() {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "Mesh"
                                }
                                button {
                                    class: "primary-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        if let Err(err) = app.run_live_fea() {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "Run FEA"
                                }
                            }
                        }
                    },
                    InspectorPanel::SurfaceKnit {
                        free_edges,
                        tolerance_mm,
                        open_body_count,
                    } => rsx! {
                        div { class: "inspector-card",
                            div { class: "field-row",
                                span { class: "field-label", "Open Shells" }
                                span { class: "field-value mono", "{open_body_count}" }
                            }
                            div { class: "field-row",
                                span { class: "field-label", "Free Edges" }
                                span { class: "field-value mono", "{free_edges}" }
                            }
                            div { class: "field-row",
                                span { class: "field-label", "Heal Tol (mm)" }
                                input {
                                    class: "field-input",
                                    r#type: "text",
                                    value: "{tolerance_mm:.4}",
                                    oninput: move |evt: FormEvent| {
                                        if let Ok(v) = evt.value().trim().parse::<f64>()
                                            && v > 0.0
                                            && let InspectorPanel::SurfaceKnit {
                                                ref mut tolerance_mm,
                                                ..
                                            } = state.write().inspector
                                        {
                                            *tolerance_mm = v;
                                        }
                                    },
                                }
                            }
                            div { style: "display: flex; flex-direction: row; justify-content: flex-end; gap: 6px; margin-top: 6px;",
                                button {
                                    class: "secondary-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        let tol = match app.inspector {
                                            InspectorPanel::SurfaceKnit { tolerance_mm, .. } => {
                                                tolerance_mm
                                            }
                                            _ => 0.01,
                                        };
                                        if let Err(err) = app.surface_knit(tol) {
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
                                        if let Err(err) = app.surface_thicken(2.0) {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "Thicken"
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
