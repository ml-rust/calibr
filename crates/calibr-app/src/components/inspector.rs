//! Context-sensitive Right Inspector (`260 px`, hidden when idle or `ExportModal`)
//! for Feature Edit, Direct Edit, STEP Healing, Measurement, CST Diff, Error Detail, and Model Store.

use calibr::sim::ElementOrder;
use dioxus_native::prelude::*;

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::state::{
    InspectorPanel, SimSetupState, SimStudyKind, StudioState, explode_axis_from_label,
    explode_axis_label,
};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

/// Right contextual inspector panel (`260 px`).
#[component]
pub fn Inspector() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mut slider_dragging = use_signal(|| false);
    let (
        panel,
        sim_setup,
        pull_direction,
        min_draft_deg,
        explode_steps,
        explode_factor,
        explode_selected_step,
        explode_draft_body_id,
        explode_draft_axis,
        explode_draft_distance_text,
        scene_bodies,
    ) = {
        let app = state.read();
        let body_list: Vec<(u64, String)> = app
            .scene
            .bodies
            .iter()
            .map(|(bid, b)| (bid.0, b.name.clone()))
            .collect();
        (
            app.inspector.clone(),
            app.sim_setup.clone(),
            app.scene.pull_direction,
            app.scene.min_draft_deg,
            app.explode_steps.clone(),
            app.explode_factor,
            app.explode_selected_step,
            app.explode_draft_body_id,
            app.explode_draft_axis.clone(),
            app.explode_draft_distance_text.clone(),
            body_list,
        )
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
        InspectorPanel::MoldTooling(_) => "Mold Tooling & Draft".to_string(),
        InspectorPanel::ExplodedView => "Exploded View".to_string(),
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
                        let mut app = state.write();
                        if app.inspector == InspectorPanel::ExplodedView {
                            app.close_explode_panel();
                        } else {
                            app.inspector = InspectorPanel::Hidden;
                            app.text_input_focused = false;
                        }
                        sync_bridge(&bridge.read(), &app);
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
                    InspectorPanel::SimSetup => {
                        let matlr_count = SimSetupState::available_presets().len();
                        let quick_presets: [(&str, &str); 6] = [
                            ("al_6061_t6", "Al 6061"),
                            ("steel_1045", "Steel 1045"),
                            ("ti_6al_4v", "Ti-6Al-4V"),
                            ("pla_fdm", "PLA FDM"),
                            ("petg_fdm", "PETG FDM"),
                            ("silicone_60a", "Silicone 60A"),
                        ];
                        rsx! {
                            div { class: "chip-row",
                                for study in SimStudyKind::ALL {
                                    button {
                                        key: "study-{study.label()}",
                                        class: if sim_setup.study_kind == study {
                                            "mode-chip active"
                                        } else {
                                            "mode-chip"
                                        },
                                        onclick: move |_| {
                                            state.write().sim_setup.study_kind = study;
                                        },
                                        "{study.label()}"
                                    }
                                }
                            }
                            div { class: "chip-row",
                                for (slug, label) in quick_presets {
                                    button {
                                        key: "matlr-{slug}",
                                        class: if sim_setup.material_id == slug {
                                            "mode-chip active"
                                        } else {
                                            "mode-chip"
                                        },
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            let _ = app.sim_setup.apply_matlr_preset(slug);
                                        },
                                        "{label}"
                                    }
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
                                    span { class: "field-label", "matlr DB" }
                                    span { class: "field-value mono", "{matlr_count} presets" }
                                }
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
                        }
                    },
                    InspectorPanel::MoldTooling(report) => {
                        let pull_opts: [(&str, [f32; 3]); 3] = [
                            ("+Z", [0.0, 0.0, 1.0]),
                            ("+X", [1.0, 0.0, 0.0]),
                            ("+Y", [0.0, 1.0, 0.0]),
                        ];
                        let draft_opts: [f32; 3] = [1.0, 2.0, 3.0];
                        rsx! {
                            div { class: "chip-row",
                                for (label, dir) in pull_opts {
                                    button {
                                        key: "pull-{label}",
                                        class: if (pull_direction[0] - dir[0]).abs() < 0.05
                                            && (pull_direction[1] - dir[1]).abs() < 0.05
                                            && (pull_direction[2] - dir[2]).abs() < 0.05
                                        {
                                            "mode-chip active"
                                        } else {
                                            "mode-chip"
                                        },
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            if let Err(err) = app.set_mold_pull_direction(dir) {
                                                app.toast = Some((true, format!("{err}")));
                                            }
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                        "Pull {label}"
                                    }
                                }
                            }
                            div { class: "chip-row",
                                for deg in draft_opts {
                                    button {
                                        key: "draft-{deg:.0}",
                                        class: if (min_draft_deg - deg).abs() < 0.05 {
                                            "mode-chip active"
                                        } else {
                                            "mode-chip"
                                        },
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            if let Err(err) = app.set_mold_min_draft_deg(deg) {
                                                app.toast = Some((true, format!("{err}")));
                                            }
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                        "{deg:.1}°"
                                    }
                                }
                            }
                            div { class: "inspector-card",
                                div { class: "field-row",
                                    span { class: "field-label", "Tooling" }
                                    span { class: "field-value mono", if report.tooling_ready { "READY" } else { "CHECK" } }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "Core Area" }
                                    span { class: "field-value mono", "{report.core_area_mm2:.1} mm²" }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "Cavity Area" }
                                    span { class: "field-value mono", "{report.cavity_area_mm2:.1} mm²" }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "Marginal" }
                                    span { class: "field-value mono", "{report.marginal_draft_area_mm2:.1} mm²" }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "Undercut" }
                                    span { class: "field-value mono", "{report.undercut_area_mm2:.1} mm²" }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "Parting Loops" }
                                    span { class: "field-value mono", "{report.parting_lines.len()}" }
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
                    InspectorPanel::ExplodedView => {
                        let explode_pct = (explode_factor * 100.0).round() as i32;
                        let active_body_idx = explode_draft_body_id
                            .and_then(|id| scene_bodies.iter().position(|(bid, _)| *bid == id))
                            .unwrap_or(0);
                        let active_body_label = scene_bodies
                            .get(active_body_idx)
                            .map(|(_, name)| name.clone())
                            .unwrap_or_else(|| "None".to_string());
                        let active_body_id = scene_bodies.get(active_body_idx).map(|(id, _)| *id);
                        let body_count = scene_bodies.len();
                        let prev_body_id = if body_count > 0 {
                            Some(scene_bodies[(active_body_idx + body_count - 1) % body_count].0)
                        } else {
                            None
                        };
                        let next_body_id = if body_count > 0 {
                            Some(scene_bodies[(active_body_idx + 1) % body_count].0)
                        } else {
                            None
                        };
                        let axis_pills = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"];
                        rsx! {
                            div { class: "explode-actions",
                                button {
                                    class: "primary-btn explode-action-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        app.auto_explode_assembly();
                                        let _ = app.fit_all();
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "Auto Explode"
                                }
                                button {
                                    class: "secondary-btn explode-action-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        app.collapse_exploded_view();
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "Collapse"
                                }
                            }

                            div { class: "inspector-card",
                                div { class: "explode-slider-header",
                                    span { class: "field-label", "Explode" }
                                    span { class: "field-value mono", "{explode_pct}%" }
                                }
                                div {
                                    class: "explode-slider-hit",
                                    onmousedown: move |evt| {
                                        slider_dragging.set(true);
                                        let frac = (evt.element_coordinates().x / 174.0).clamp(0.0, 1.0);
                                        let mut app = state.write();
                                        app.set_explode_factor(frac);
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    onmousemove: move |evt| {
                                        if *slider_dragging.read() {
                                            let frac =
                                                (evt.element_coordinates().x / 174.0).clamp(0.0, 1.0);
                                            let mut app = state.write();
                                            app.set_explode_factor(frac);
                                            sync_bridge(&bridge.read(), &app);
                                        }
                                    },
                                    onmouseup: move |_| {
                                        slider_dragging.set(false);
                                    },
                                    onmouseleave: move |_| {
                                        slider_dragging.set(false);
                                    },
                                    div { class: "explode-slider-track",
                                        div {
                                            class: "explode-slider-fill",
                                            style: format!("width: {explode_pct}%;"),
                                        }
                                        div {
                                            class: "explode-slider-thumb",
                                            style: format!("left: {explode_pct}%;"),
                                        }
                                    }
                                }
                                div { class: "explode-slider-ticks",
                                    for tick_pct in [0_i32, 25, 50, 75, 100] {
                                        button {
                                            key: "explode-tick-{tick_pct}",
                                            class: if (explode_pct - tick_pct).abs() <= 2 {
                                                "explode-slider-tick active mono"
                                            } else {
                                                "explode-slider-tick mono"
                                            },
                                            onclick: move |_| {
                                                let mut app = state.write();
                                                app.set_explode_factor(f64::from(tick_pct) / 100.0);
                                                sync_bridge(&bridge.read(), &app);
                                            },
                                            "{tick_pct}%"
                                        }
                                    }
                                }
                            }

                            div { class: "inspector-card",
                                div { class: "explode-slider-header",
                                    span { class: "field-label", "Explode Steps" }
                                    span { class: "field-value mono", "{explode_steps.len()}" }
                                }
                                if explode_steps.is_empty() {
                                    div { class: "explode-hint",
                                        "Click Auto Explode or add a manual step below."
                                    }
                                } else {
                                    div { class: "explode-step-list",
                                        for (idx, step) in explode_steps.iter().enumerate() {
                                            {
                                                let step_id = step.id;
                                                let step_num = idx + 1;
                                                let step_label = step.label.clone();
                                                let axis_lbl = explode_axis_label(step.axis);
                                                let dist_mm = step.distance_mm;
                                                let is_sel = explode_selected_step == Some(step_id);
                                                rsx! {
                                                    div {
                                                        key: "explode-step-{step_id}",
                                                        class: if is_sel {
                                                            "explode-step-row selected"
                                                        } else {
                                                            "explode-step-row"
                                                        },
                                                        onclick: move |_| {
                                                            let mut app = state.write();
                                                            app.select_explode_step(step_id);
                                                            sync_bridge(&bridge.read(), &app);
                                                        },
                                                        div { class: "explode-step-top",
                                                            span {
                                                                class: "explode-step-name",
                                                                "Step {step_num} · {step_label}"
                                                            }
                                                            button {
                                                                class: "explode-step-del",
                                                                title: "Delete Step",
                                                                onclick: move |evt| {
                                                                    evt.stop_propagation();
                                                                    let mut app = state.write();
                                                                    app.delete_explode_step(step_id);
                                                                    sync_bridge(&bridge.read(), &app);
                                                                },
                                                                "×"
                                                            }
                                                        }
                                                        div { class: "explode-step-bottom",
                                                            span {
                                                                class: "explode-step-badge mono",
                                                                "{axis_lbl} · {dist_mm:.0} mm"
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            div { class: "inspector-card",
                                div { class: "explode-slider-header",
                                    span { class: "field-label", "Manual Step" }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "Part" }
                                    div { class: "explode-body-picker",
                                        button {
                                            class: "explode-cycle-btn",
                                            title: "Previous Part",
                                            onclick: move |_| {
                                                if let Some(pid) = prev_body_id {
                                                    let mut app = state.write();
                                                    app.select_explode_body(pid);
                                                    sync_bridge(&bridge.read(), &app);
                                                }
                                            },
                                            "‹"
                                        }
                                        span {
                                            class: "field-value",
                                            "{active_body_label}"
                                        }
                                        button {
                                            class: "explode-cycle-btn",
                                            title: "Next Part",
                                            onclick: move |_| {
                                                if let Some(nid) = next_body_id {
                                                    let mut app = state.write();
                                                    app.select_explode_body(nid);
                                                    sync_bridge(&bridge.read(), &app);
                                                }
                                            },
                                            "›"
                                        }
                                    }
                                }
                                div { class: "explode-axis-row",
                                    for axis_opt in axis_pills {
                                        button {
                                            key: "explode-axis-{axis_opt}",
                                            class: if explode_draft_axis == axis_opt {
                                                "mode-chip active explode-axis-pill"
                                            } else {
                                                "mode-chip explode-axis-pill"
                                            },
                                            onclick: move |_| {
                                                state.write().explode_draft_axis = axis_opt.to_string();
                                            },
                                            "{axis_opt}"
                                        }
                                    }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "Dist (mm)" }
                                    input {
                                        class: "field-input",
                                        r#type: "text",
                                        value: "{explode_draft_distance_text}",
                                        onfocus: move |_| {
                                            state.write().text_input_focused = true;
                                        },
                                        onblur: move |_| {
                                            state.write().text_input_focused = false;
                                        },
                                        oninput: move |evt: FormEvent| {
                                            let raw = evt.value();
                                            let mut app = state.write();
                                            if let Ok(v) = raw.trim().parse::<f64>()
                                                && v.is_finite()
                                                && v >= 0.0
                                            {
                                                app.explode_draft_distance_mm = v;
                                            }
                                            app.explode_draft_distance_text = raw;
                                        },
                                        onchange: move |evt: FormEvent| {
                                            let raw = evt.value();
                                            if let Some(bid) = active_body_id {
                                                let mut app = state.write();
                                                if let Ok(v) = raw.trim().parse::<f64>()
                                                    && v.is_finite()
                                                    && v >= 0.0
                                                {
                                                    let axis =
                                                        explode_axis_from_label(&app.explode_draft_axis);
                                                    app.add_or_update_explode_step(bid, axis, v);
                                                    sync_bridge(&bridge.read(), &app);
                                                }
                                            }
                                        },
                                    }
                                }
                                div { class: "explode-actions",
                                    button {
                                        class: "primary-btn explode-action-btn",
                                        onclick: move |_| {
                                            if let Some(bid) = active_body_id {
                                                let mut app = state.write();
                                                let parsed = app
                                                    .explode_draft_distance_text
                                                    .trim()
                                                    .parse::<f64>()
                                                    .ok()
                                                    .filter(|v| v.is_finite() && *v >= 0.0);
                                                if let Some(dist) = parsed {
                                                    let axis =
                                                        explode_axis_from_label(&app.explode_draft_axis);
                                                    app.add_or_update_explode_step(bid, axis, dist);
                                                    sync_bridge(&bridge.read(), &app);
                                                } else {
                                                    app.toast = Some((
                                                        true,
                                                        "Enter a non-negative distance in mm"
                                                            .to_string(),
                                                    ));
                                                }
                                            }
                                        },
                                        "Apply Step"
                                    }
                                }
                                div { class: "explode-hint",
                                    "Or drag the 3D gizmo on any selected part"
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
