#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::AtomicBool;

use calibr::model::{BodyId, Dimension, Unit};
use calibr::sim::ElementOrder;
use calibr::view::FeaPlotMode;
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use super::sim_sections::{
    render_sim_load_detail_fields, render_sim_support_detail_fields, sim_bolt_section,
    sim_contact_section, sim_elastoplastic_section, sim_simp_section, sim_study_results_cards,
    sim_thermal_section,
};
use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::components::widgets::{PopoverSelect, SelectOption, UnitExprInput};
use crate::state::{
    SimCollectorTarget, SimLoadDirection, SimLoadItem, SimLoadKind, SimSetupState, SimSetupTab,
    SimStudyKind, SimSupportKind, SimTargetRegion, StudioState,
};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

pub(super) fn render_sim_setup(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: LiveMountedNodes,
    mut sim_mat_editing: Signal<Option<BodyId>>,
    sim_setup: SimSetupState,
    active_sim_collector: Option<SimCollectorTarget>,
    sim_body_rows: Vec<(u64, String)>,
) -> Element {
    let sim_active_tab = sim_setup.active_tab;
    let study_options: Vec<SelectOption> = SimStudyKind::ALL
        .iter()
        .map(|study| SelectOption::new(study.label(), study.label()))
        .collect();
    let support_kind_options: Vec<SelectOption> = SimSupportKind::ALL
        .iter()
        .map(|kind| {
            SelectOption::new(kind.label(), kind.label())
                .with_semantic_id(format!("sim.support_kind.{}", kind.slug()))
        })
        .collect();
    let load_kind_options: Vec<SelectOption> = SimLoadKind::ALL
        .iter()
        .map(|kind| {
            SelectOption::new(kind.label(), kind.label())
                .with_semantic_id(format!("sim.load_kind.{}", kind.slug()))
        })
        .collect();
    let load_target_options: Vec<SelectOption> = [
        ("Face(s)", "faces"),
        ("Circular Patch (ØD)", "circular"),
        ("Rect Patch (W×H)", "rect"),
        ("Point [x,y,z]", "point"),
        ("All Bodies", "all_bodies"),
    ]
    .into_iter()
    .map(|(label, slug)| {
        SelectOption::new(label, label).with_semantic_id(format!("sim.load_target_kind.{slug}"))
    })
    .collect();
    let load_dir_options: Vec<SelectOption> = SimLoadDirection::ALL
        .iter()
        .map(|dir| {
            SelectOption::new(dir.label(), dir.label())
                .with_semantic_id(format!("sim.load_direction.{}", dir.slug()))
        })
        .collect();
    let auto_patch_count = sim_setup
        .supports
        .iter()
        .filter(|s| {
            s.enabled
                && matches!(
                    s.target,
                    SimTargetRegion::CircularPatch { .. } | SimTargetRegion::RectPatch { .. }
                )
        })
        .count()
        + sim_setup
            .loads
            .iter()
            .filter(|l| {
                l.enabled
                    && matches!(
                        l.target,
                        SimTargetRegion::CircularPatch { .. } | SimTargetRegion::RectPatch { .. }
                    )
            })
            .count();
    let total_mesh_ctrl_count = auto_patch_count + sim_setup.mesh_controls.len();
    let (iso_unit_label, iso_dim, iso_unit) = match sim_setup.plot_mode {
        FeaPlotMode::VonMises | FeaPlotMode::PrincipalMax => {
            ("MPa", Some(Dimension::PRESSURE), Unit::MegaPascal)
        }
        FeaPlotMode::Displacement => ("mm", Some(Dimension::LENGTH), Unit::Mm),
        FeaPlotMode::FactorOfSafety => {
            ("ratio", Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
        }
        FeaPlotMode::Temperature => ("°C", Some(Dimension::TEMPERATURE), Unit::DeltaCelsius),
        FeaPlotMode::Density | FeaPlotMode::PlasticStrain => {
            ("ratio", Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
        }
    };
    let first_body_id = sim_body_rows.first().map(|(id, _)| BodyId(*id));
    rsx! {
        if sim_active_tab == SimSetupTab::Setup {
        div { class: "inspector-card sim-setup-card",
            div { class: "sim-section-head",
                span { "Study" }
            }
            div { class: "field-row",
                span { class: "field-label", "Study" }
                PopoverSelect {
                    id: "sim.study_kind".to_owned(),
                    label: String::new(),
                    options: study_options,
                    selected: sim_setup.study_kind.label().to_owned(),
                    compact: true,
                    preferred_width: Some(220.0),
                    on_select: move |label: String| {
                        if let Some(study) = SimStudyKind::ALL
                            .into_iter()
                            .find(|k| k.label() == label)
                        {
                            let mut app = state.write();
                            app.sim_setup.study_kind = study;
                            app.update_sim_overlay_arrows();
                            sync_bridge(&bridge.read(), &app);
                        }
                    },
                }
            }
            div { class: "field-row",
                span { class: "field-label", "Order" }
                div { class: "segmented-control",
                    button {
                        id: "sim.order.tet4",
                        "data-semantic-id": "sim.order.tet4",
                        class: if sim_setup.element_order == ElementOrder::Tet4 {
                            "seg-btn active"
                        } else {
                            "seg-btn"
                        },
                        onmounted: move |evt| {
                            register_mounted_node(
                                mounted_nodes,
                                state,
                                "sim.order.tet4",
                                evt.data(),
                            );
                        },
                        onclick: move |_| {
                            let mut app = state.write();
                            let _ = app.dispatch_human_action(&StudioAction::SimSetElementOrder {
                                order: "tet4".to_owned(),
                            });
                            sync_bridge(&bridge.read(), &app);
                        },
                        "Tet4"
                    }
                    button {
                        id: "sim.order.tet10",
                        "data-semantic-id": "sim.order.tet10",
                        class: if sim_setup.element_order == ElementOrder::Tet10Straight {
                            "seg-btn active"
                        } else {
                            "seg-btn"
                        },
                        onmounted: move |evt| {
                            register_mounted_node(
                                mounted_nodes,
                                state,
                                "sim.order.tet10",
                                evt.data(),
                            );
                        },
                        onclick: move |_| {
                            let mut app = state.write();
                            let _ = app.dispatch_human_action(&StudioAction::SimSetElementOrder {
                                order: "tet10".to_owned(),
                            });
                            sync_bridge(&bridge.read(), &app);
                        },
                        "Tet10"
                    }
                }
            }
        }
        div { class: "inspector-card sim-setup-card",
            div { class: "sim-section-head",
                button {
                    id: "sim.materials.toggle",
                    "data-semantic-id": "sim.materials.toggle",
                    class: "sim-section-toggle",
                    onmounted: move |evt| {
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "sim.materials.toggle",
                            evt.data(),
                        );
                    },
                    onclick: move |_| {
                        let mut app = state.write();
                        app.sim_setup.materials_section_open =
                            !app.sim_setup.materials_section_open;
                    },
                    span {
                        class: "sim-tree-chevron",
                        if sim_setup.materials_section_open { "▾" } else { "▸" }
                    }
                    span { {format!("Materials ({})", sim_body_rows.len())} }
                }
            }
            if sim_setup.materials_section_open {
                div { class: "sim-layer-tree",
                    for (idx, (raw_bid, body_name)) in sim_body_rows.iter().enumerate() {
                        {
                            let raw_bid = *raw_bid;
                            let bid = BodyId(raw_bid);
                            let mat = sim_setup.effective_material_for_body(bid);
                            let is_expanded = sim_setup.expanded_material_body == Some(bid);
                            let row_id = format!("sim.material.row.{raw_bid}");
                            let row_id_mount = row_id.clone();
                            let row_id_attr = row_id.clone();
                            let chevron_id = format!("sim.material.expand.{raw_bid}");
                            let chevron_id_mount = chevron_id.clone();
                            let chevron_id_attr = chevron_id.clone();
                            let trigger_id = if idx == 0 {
                                "sim.material".to_owned()
                            } else {
                                format!("sim.material.body.{raw_bid}")
                            };
                            let trigger_id_mount = trigger_id.clone();
                            let trigger_id_attr = trigger_id.clone();
                            let mat_slug_for_click = mat.material_id.clone();
                            let is_catalog_mat = SimSetupState::material_catalog().iter().any(|m| {
                                m.slug == mat.material_id
                                    && (m.youngs_modulus_mpa - mat.youngs_modulus_mpa).abs() < 1e-2
                                    && (m.poissons_ratio - mat.poissons_ratio).abs() < 1e-4
                                    && (m.yield_mpa - mat.yield_strength_mpa).abs() < 1e-2
                            });
                            let is_editing_body = *sim_mat_editing.read() == Some(bid);
                            rsx! {
                                div {
                                    key: "mat-body-{raw_bid}",
                                    class: "sim-layer-node",
                                    div {
                                        id: "{row_id}",
                                        "data-semantic-id": "{row_id_attr}",
                                        class: if is_expanded {
                                            "sim-layer-row active"
                                        } else {
                                            "sim-layer-row"
                                        },
                                        onmounted: move |evt| {
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                row_id_mount.clone(),
                                                evt.data(),
                                            );
                                        },
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            app.sim_setup.expanded_material_body =
                                                if app.sim_setup.expanded_material_body == Some(bid) {
                                                    None
                                                } else {
                                                    Some(bid)
                                                };
                                            if app.sim_setup.expanded_material_body.is_none() {
                                                sim_mat_editing.set(None);
                                            }
                                        },
                                        button {
                                            id: "{chevron_id}",
                                            "data-semantic-id": "{chevron_id_attr}",
                                            class: "sim-layer-chevron-btn",
                                            title: if is_expanded {
                                                "Collapse Material Properties"
                                            } else {
                                                "Expand Material Properties"
                                            },
                                            onmounted: move |evt| {
                                                register_mounted_node(
                                                    mounted_nodes,
                                                    state,
                                                    chevron_id_mount.clone(),
                                                    evt.data(),
                                                );
                                            },
                                            onclick: move |evt| {
                                                evt.stop_propagation();
                                                let mut app = state.write();
                                                app.sim_setup.expanded_material_body =
                                                    if app.sim_setup.expanded_material_body == Some(bid) {
                                                        None
                                                    } else {
                                                        Some(bid)
                                                    };
                                                if app.sim_setup.expanded_material_body.is_none() {
                                                    sim_mat_editing.set(None);
                                                }
                                            },
                                            if is_expanded { "▾" } else { "▸" }
                                        }
                                        span { class: "sim-layer-body-name", "{body_name} ·" }
                                        button {
                                            id: "{trigger_id}",
                                            "data-semantic-id": "{trigger_id_attr}",
                                            class: "sim-layer-mat-btn material-picker-trigger",
                                            onmounted: move |evt| {
                                                register_mounted_node(
                                                    mounted_nodes,
                                                    state,
                                                    trigger_id_mount.clone(),
                                                    evt.data(),
                                                );
                                            },
                                            onclick: move |evt| {
                                                evt.stop_propagation();
                                                let mut app = state.write();
                                                app.open_popover_id = None;
                                                app.sim_setup.material_modal_target_body = Some(bid);
                                                app.material_library_modal.open = true;
                                                app.material_library_modal.category = "all".to_owned();
                                                app.material_library_modal.search.clear();
                                                app.material_library_modal.preview_slug =
                                                    mat_slug_for_click.clone();
                                            },
                                            span { class: "material-picker-value", "{mat.material_name}" }
                                            span { class: "material-picker-cue", "▾" }
                                        }
                                    }
                                    if is_expanded {
                                        div { class: "sim-layer-children",
                                            if is_catalog_mat && !is_editing_body {
                                                div { class: "sim-mat-telemetry-row",
                                                    span {
                                                        class: "sim-mat-telemetry mono",
                                                        {format!(
                                                            "E {:.1} GPa · ν {:.2} · σy {:.0} MPa",
                                                            mat.youngs_modulus_mpa / 1000.0,
                                                            mat.poissons_ratio,
                                                            mat.yield_strength_mpa
                                                        )}
                                                    }
                                                    button {
                                                        class: "sim-mat-edit-btn",
                                                        title: "Edit material properties",
                                                        onclick: move |_| sim_mat_editing.set(Some(bid)),
                                                        "Edit"
                                                    }
                                                }
                                            } else {
                                                if is_catalog_mat {
                                                    div { class: "sim-mat-telemetry-row",
                                                        span { class: "sim-mat-telemetry", "Custom Overrides" }
                                                        button {
                                                            class: "sim-mat-edit-btn",
                                                            onclick: move |_| sim_mat_editing.set(None),
                                                            "Done"
                                                        }
                                                    }
                                                }
                                                UnitExprInput {
                                                    label: "E".to_owned(),
                                                    value: format!("{:.0}", mat.youngs_modulus_mpa),
                                                    unit: "MPa".to_owned(),
                                                    on_input: move |raw: String| {
                                                        let mut app = state.write();
                                                        if let Ok(v) = app.eval_inline_expr(
                                                            &raw,
                                                            Some(Dimension::PRESSURE),
                                                            Unit::MegaPascal,
                                                        ) && v > 0.0
                                                        {
                                                            app.sim_setup.update_body_material_props(
                                                                bid,
                                                                first_body_id,
                                                                Some(v),
                                                                None,
                                                                None,
                                                            );
                                                        }
                                                    },
                                                    on_commit: move |raw: String| {
                                                        let mut app = state.write();
                                                        match app.eval_inline_expr(
                                                            &raw,
                                                            Some(Dimension::PRESSURE),
                                                            Unit::MegaPascal,
                                                        ) {
                                                            Ok(v) if v > 0.0 => {
                                                                app.sim_setup.update_body_material_props(
                                                                    bid,
                                                                    first_body_id,
                                                                    Some(v),
                                                                    None,
                                                                    None,
                                                                );
                                                            }
                                                            Ok(v) => {
                                                                app.toast = Some((
                                                                    true,
                                                                    format!("Young's modulus must be positive, got {v}"),
                                                                ));
                                                            }
                                                            Err(err) => {
                                                                app.toast = Some((true, format!("{err}")));
                                                            }
                                                        }
                                                    },
                                                }
                                                UnitExprInput {
                                                    label: "Poisson ν".to_owned(),
                                                    value: format!("{:.3}", mat.poissons_ratio),
                                                    unit: "ratio".to_owned(),
                                                    on_input: move |raw: String| {
                                                        let mut app = state.write();
                                                        if let Ok(v) = app.eval_inline_expr(
                                                            &raw,
                                                            Some(Dimension::DIMENSIONLESS),
                                                            Unit::Dimensionless,
                                                        ) && (0.01..0.49).contains(&v)
                                                        {
                                                            app.sim_setup.update_body_material_props(
                                                                bid,
                                                                first_body_id,
                                                                None,
                                                                Some(v),
                                                                None,
                                                            );
                                                        }
                                                    },
                                                    on_commit: move |raw: String| {
                                                        let mut app = state.write();
                                                        match app.eval_inline_expr(
                                                            &raw,
                                                            Some(Dimension::DIMENSIONLESS),
                                                            Unit::Dimensionless,
                                                        ) {
                                                            Ok(v) if (0.01..0.49).contains(&v) => {
                                                                app.sim_setup.update_body_material_props(
                                                                    bid,
                                                                    first_body_id,
                                                                    None,
                                                                    Some(v),
                                                                    None,
                                                                );
                                                            }
                                                            Ok(v) => {
                                                                app.toast = Some((
                                                                    true,
                                                                    format!("Poisson ratio must be in (0.01, 0.49), got {v}"),
                                                                ));
                                                            }
                                                            Err(err) => {
                                                                app.toast = Some((true, format!("{err}")));
                                                            }
                                                        }
                                                    },
                                                }
                                                UnitExprInput {
                                                    label: "Yield".to_owned(),
                                                    value: format!("{:.1}", mat.yield_strength_mpa),
                                                    unit: "MPa".to_owned(),
                                                    on_input: move |raw: String| {
                                                        let mut app = state.write();
                                                        if let Ok(v) = app.eval_inline_expr(
                                                            &raw,
                                                            Some(Dimension::PRESSURE),
                                                            Unit::MegaPascal,
                                                        ) && v > 0.0
                                                        {
                                                            app.sim_setup.update_body_material_props(
                                                                bid,
                                                                first_body_id,
                                                                None,
                                                                None,
                                                                Some(v),
                                                            );
                                                        }
                                                    },
                                                    on_commit: move |raw: String| {
                                                        let mut app = state.write();
                                                        match app.eval_inline_expr(
                                                            &raw,
                                                            Some(Dimension::PRESSURE),
                                                            Unit::MegaPascal,
                                                        ) {
                                                            Ok(v) if v > 0.0 => {
                                                                app.sim_setup.update_body_material_props(
                                                                    bid,
                                                                    first_body_id,
                                                                    None,
                                                                    None,
                                                                    Some(v),
                                                                );
                                                            }
                                                            Ok(v) => {
                                                                app.toast = Some((
                                                                    true,
                                                                    format!("Yield strength must be positive, got {v}"),
                                                                ));
                                                            }
                                                            Err(err) => {
                                                                app.toast = Some((true, format!("{err}")));
                                                            }
                                                        }
                                                    },
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        div { class: "inspector-card sim-setup-card",
            div { class: "sim-section-head",
                button {
                    id: "sim.supports.toggle",
                    "data-semantic-id": "sim.supports.toggle",
                    class: "sim-section-toggle",
                    onmounted: move |evt| {
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "sim.supports.toggle",
                            evt.data(),
                        );
                    },
                    onclick: move |_| {
                        let mut app = state.write();
                        app.sim_setup.supports_section_open =
                            !app.sim_setup.supports_section_open;
                    },
                    span {
                        class: "sim-tree-chevron",
                        if sim_setup.supports_section_open { "▾" } else { "▸" }
                    }
                    span { {format!("Supports ({})", sim_setup.supports.len())} }
                }
                button {
                    id: "sim.support.add",
                    "data-semantic-id": "sim.support.add",
                    class: "sim-mini-btn",
                    onmounted: move |evt| {
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "sim.support.add",
                            evt.data(),
                        );
                    },
                    onclick: move |_| {
                        let mut app = state.write();
                        let _ = app.dispatch_human_action(&StudioAction::SimAddSupport {
                            kind: Some("fixed".to_owned()),
                            face_set: None,
                            body_id: None,
                            face_index: None,
                            name: None,
                            patch_kind: None,
                            center_mm: None,
                            diameter_mm: None,
                            width_mm: None,
                            height_mm: None,
                            tangent_u: None,
                            normal: None,
                            radial_fixed: None,
                            axial_fixed: None,
                            tangential_fixed: None,
                            axis_origin_mm: None,
                            axis_dir: None,
                            fix_xyz: None,
                            disp_mm: None,
                            k_n_n_mm3: None,
                            k_t_n_mm3: None,
                        });
                        app.active_sim_collector = Some(SimCollectorTarget::Fixed);
                        sync_bridge(&bridge.read(), &app);
                    },
                    "+ Add"
                }
            }
            if sim_setup.supports_section_open {
                if sim_setup.supports.is_empty() {
                    {render_sim_support_detail_fields(
                        state,
                        bridge,
                        mounted_nodes,
                        support_kind_options.clone(),
                        active_sim_collector,
                        &sim_setup,
                        0,
                        None,
                    )}
                } else {
                    div { class: "sim-layer-tree",
                        for (idx, sup) in sim_setup.supports.iter().enumerate() {
                            {
                                let sup_id = sup.id;
                                let is_expanded = sim_setup.expanded_support_id == Some(sup_id);
                                let row_id = format!("sim.support.item.{idx}");
                                let row_id_mount = row_id.clone();
                                let row_id_attr = row_id.clone();
                                let eye_id = format!("sim.support.toggle.{idx}");
                                let eye_id_mount = eye_id.clone();
                                let eye_id_attr = eye_id.clone();
                                let rem_id = format!("sim.support.remove.{idx}");
                                let rem_id_mount = rem_id.clone();
                                let rem_id_attr = rem_id.clone();
                                let tgt_lbl = sup.target.primary_label();
                                let summary = if tgt_lbl.is_empty() {
                                    format!("{}. {} (pick face)", idx + 1, sup.kind.label())
                                } else {
                                    format!("{}. {} · {tgt_lbl}", idx + 1, sup.kind.label())
                                };
                                let row_cls = match (is_expanded, sup.enabled) {
                                    (true, true) => "sim-layer-row active",
                                    (true, false) => "sim-layer-row active is-disabled",
                                    (false, true) => "sim-layer-row",
                                    (false, false) => "sim-layer-row is-disabled",
                                };
                                rsx! {
                                    div {
                                        key: "sup-row-{sup_id}",
                                        class: "sim-layer-node",
                                        div {
                                            id: "{row_id}",
                                            "data-semantic-id": "{row_id_attr}",
                                            class: "{row_cls}",
                                            onmounted: move |evt| {
                                                register_mounted_node(
                                                    mounted_nodes,
                                                    state,
                                                    row_id_mount.clone(),
                                                    evt.data(),
                                                );
                                            },
                                            onclick: move |_| {
                                                let mut app = state.write();
                                                let _ = app.dispatch_human_action(
                                                    &StudioAction::SimSelectSupport { index: idx },
                                                );
                                                sync_bridge(&bridge.read(), &app);
                                            },
                                            button {
                                                class: "sim-layer-chevron-btn",
                                                title: if is_expanded { "Collapse Support" } else { "Expand Support" },
                                                onclick: move |evt| {
                                                    evt.stop_propagation();
                                                    let mut app = state.write();
                                                    if app.sim_setup.expanded_support_id == Some(sup_id) {
                                                        app.sim_setup.expanded_support_id = None;
                                                    } else {
                                                        let _ = app.dispatch_human_action(
                                                            &StudioAction::SimSelectSupport { index: idx },
                                                        );
                                                        sync_bridge(&bridge.read(), &app);
                                                    }
                                                },
                                                if is_expanded { "▾" } else { "▸" }
                                            }
                                            span { class: "sim-layer-row-label", "{summary}" }
                                            div { class: "sim-layer-actions",
                                                button {
                                                    id: "{eye_id}",
                                                    "data-semantic-id": "{eye_id_attr}",
                                                    class: if sup.enabled {
                                                        "sim-layer-eye-btn"
                                                    } else {
                                                        "sim-layer-eye-btn is-off"
                                                    },
                                                    title: if sup.enabled { "Disable Support" } else { "Enable Support" },
                                                    onmounted: move |evt| {
                                                        register_mounted_node(
                                                            mounted_nodes,
                                                            state,
                                                            eye_id_mount.clone(),
                                                            evt.data(),
                                                        );
                                                    },
                                                    onclick: move |evt| {
                                                        evt.stop_propagation();
                                                        let mut app = state.write();
                                                        if let Some(item) = app.sim_setup.supports.get_mut(idx) {
                                                            item.enabled = !item.enabled;
                                                        }
                                                        app.sim_setup.sync_items_to_legacy();
                                                        app.update_sim_overlay_arrows();
                                                        app.bump_sketch_revision();
                                                        sync_bridge(&bridge.read(), &app);
                                                    },
                                                    CadIconSvg {
                                                        icon: if sup.enabled { CadIcon::Eye } else { CadIcon::EyeOff },
                                                        size: 12,
                                                    }
                                                }
                                                button {
                                                    id: "{rem_id}",
                                                    "data-semantic-id": "{rem_id_attr}",
                                                    class: "collector-chip-remove",
                                                    title: "Remove Support",
                                                    onmounted: move |evt| {
                                                        register_mounted_node(
                                                            mounted_nodes,
                                                            state,
                                                            rem_id_mount.clone(),
                                                            evt.data(),
                                                        );
                                                    },
                                                    onclick: move |evt| {
                                                        evt.stop_propagation();
                                                        let mut app = state.write();
                                                        let _ = app.dispatch_human_action(
                                                            &StudioAction::SimRemoveSupport {
                                                                index: Some(idx),
                                                                id: None,
                                                            },
                                                        );
                                                        sync_bridge(&bridge.read(), &app);
                                                    },
                                                    "×"
                                                }
                                            }
                                        }
                                        if is_expanded {
                                            div { class: "sim-layer-children",
                                                {render_sim_support_detail_fields(
                                                    state,
                                                    bridge,
                                                    mounted_nodes,
                                                    support_kind_options.clone(),
                                                    active_sim_collector,
                                                    &sim_setup,
                                                    idx,
                                                    Some(sup),
                                                )}
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        div { class: "inspector-card sim-setup-card",
            div { class: "sim-section-head",
                button {
                    id: "sim.loads.toggle",
                    "data-semantic-id": "sim.loads.toggle",
                    class: "sim-section-toggle",
                    onmounted: move |evt| {
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "sim.loads.toggle",
                            evt.data(),
                        );
                    },
                    onclick: move |_| {
                        let mut app = state.write();
                        app.sim_setup.loads_section_open =
                            !app.sim_setup.loads_section_open;
                    },
                    span {
                        class: "sim-tree-chevron",
                        if sim_setup.loads_section_open { "▾" } else { "▸" }
                    }
                    span { {format!("Loads ({})", sim_setup.loads.len())} }
                }
                button {
                    id: "sim.load.add",
                    "data-semantic-id": "sim.load.add",
                    class: "sim-mini-btn",
                    onmounted: move |evt| {
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "sim.load.add",
                            evt.data(),
                        );
                    },
                    onclick: move |_| {
                        let mut app = state.write();
                        let _ = app.dispatch_human_action(&StudioAction::SimAddLoad {
                            kind: Some("distributed_force".to_owned()),
                            face_set: None,
                            body_id: None,
                            face_index: None,
                            name: None,
                            patch_kind: None,
                            center_mm: None,
                            diameter_mm: None,
                            width_mm: None,
                            height_mm: None,
                            tangent_u: None,
                            point_mm: None,
                            force_n: Some([0.0, 0.0, -1000.0]),
                            pressure_mpa: None,
                            torque_nm: None,
                            ref_point_mm: None,
                            axis_dir: None,
                            moment_nm: None,
                            gravity_m_s2: None,
                            fluid_density_kg_m3: None,
                            compressive_only: None,
                            bearing_load_dir: None,
                            bearing_total_force_n: None,
                            omega_rad_s: None,
                            alpha_rad_s2: None,
                            coupling: None,
                        });
                        app.active_sim_collector = Some(SimCollectorTarget::Load);
                        sync_bridge(&bridge.read(), &app);
                    },
                    "+ Add"
                }
            }
            if sim_setup.loads_section_open {
                if sim_setup.loads.is_empty() {
                    {render_sim_load_detail_fields(
                        state,
                        bridge,
                        mounted_nodes,
                        load_kind_options.clone(),
                        load_target_options.clone(),
                        load_dir_options.clone(),
                        active_sim_collector,
                        &sim_setup,
                        0,
                        None,
                    )}
                } else {
                    div { class: "sim-layer-tree",
                        for (idx, load) in sim_setup.loads.iter().enumerate() {
                            {
                                let ld_id = load.id;
                                let is_expanded = sim_setup.expanded_load_id == Some(ld_id);
                                let row_id = format!("sim.load.item.{idx}");
                                let row_id_mount = row_id.clone();
                                let row_id_attr = row_id.clone();
                                let eye_id = format!("sim.load.toggle.{idx}");
                                let eye_id_mount = eye_id.clone();
                                let eye_id_attr = eye_id.clone();
                                let rem_id = format!("sim.load.remove.{idx}");
                                let rem_id_mount = rem_id.clone();
                                let rem_id_attr = rem_id.clone();
                                let tgt_lbl = load.target.primary_label();
                                let mag_lbl = format_load_item_summary(load);
                                let summary = if tgt_lbl.is_empty() {
                                    format!("{}. {} · {mag_lbl}", idx + 1, load.kind.callout_tag())
                                } else {
                                    format!(
                                        "{}. {} · {mag_lbl} · {tgt_lbl}",
                                        idx + 1,
                                        load.kind.callout_tag()
                                    )
                                };
                                let row_cls = match (is_expanded, load.enabled) {
                                    (true, true) => "sim-layer-row active",
                                    (true, false) => "sim-layer-row active is-disabled",
                                    (false, true) => "sim-layer-row",
                                    (false, false) => "sim-layer-row is-disabled",
                                };
                                rsx! {
                                    div {
                                        key: "load-row-{ld_id}",
                                        class: "sim-layer-node",
                                        div {
                                            id: "{row_id}",
                                            "data-semantic-id": "{row_id_attr}",
                                            class: "{row_cls}",
                                            onmounted: move |evt| {
                                                register_mounted_node(
                                                    mounted_nodes,
                                                    state,
                                                    row_id_mount.clone(),
                                                    evt.data(),
                                                );
                                            },
                                            onclick: move |_| {
                                                let mut app = state.write();
                                                let _ = app.dispatch_human_action(
                                                    &StudioAction::SimSelectLoad { index: idx },
                                                );
                                                sync_bridge(&bridge.read(), &app);
                                            },
                                            button {
                                                class: "sim-layer-chevron-btn",
                                                title: if is_expanded { "Collapse Load" } else { "Expand Load" },
                                                onclick: move |evt| {
                                                    evt.stop_propagation();
                                                    let mut app = state.write();
                                                    if app.sim_setup.expanded_load_id == Some(ld_id) {
                                                        app.sim_setup.expanded_load_id = None;
                                                    } else {
                                                        let _ = app.dispatch_human_action(
                                                            &StudioAction::SimSelectLoad { index: idx },
                                                        );
                                                        sync_bridge(&bridge.read(), &app);
                                                    }
                                                },
                                                if is_expanded { "▾" } else { "▸" }
                                            }
                                            span { class: "sim-layer-row-label", "{summary}" }
                                            div { class: "sim-layer-actions",
                                                button {
                                                    id: "{eye_id}",
                                                    "data-semantic-id": "{eye_id_attr}",
                                                    class: if load.enabled {
                                                        "sim-layer-eye-btn"
                                                    } else {
                                                        "sim-layer-eye-btn is-off"
                                                    },
                                                    title: if load.enabled { "Disable Load" } else { "Enable Load" },
                                                    onmounted: move |evt| {
                                                        register_mounted_node(
                                                            mounted_nodes,
                                                            state,
                                                            eye_id_mount.clone(),
                                                            evt.data(),
                                                        );
                                                    },
                                                    onclick: move |evt| {
                                                        evt.stop_propagation();
                                                        let mut app = state.write();
                                                        if let Some(item) = app.sim_setup.loads.get_mut(idx) {
                                                            item.enabled = !item.enabled;
                                                        }
                                                        app.sim_setup.sync_items_to_legacy();
                                                        app.update_sim_overlay_arrows();
                                                        app.bump_sketch_revision();
                                                        sync_bridge(&bridge.read(), &app);
                                                    },
                                                    CadIconSvg {
                                                        icon: if load.enabled { CadIcon::Eye } else { CadIcon::EyeOff },
                                                        size: 12,
                                                    }
                                                }
                                                button {
                                                    id: "{rem_id}",
                                                    "data-semantic-id": "{rem_id_attr}",
                                                    class: "collector-chip-remove",
                                                    title: "Remove Load",
                                                    onmounted: move |evt| {
                                                        register_mounted_node(
                                                            mounted_nodes,
                                                            state,
                                                            rem_id_mount.clone(),
                                                            evt.data(),
                                                        );
                                                    },
                                                    onclick: move |evt| {
                                                        evt.stop_propagation();
                                                        let mut app = state.write();
                                                        let _ = app.dispatch_human_action(
                                                            &StudioAction::SimRemoveLoad {
                                                                index: Some(idx),
                                                                id: None,
                                                            },
                                                        );
                                                        sync_bridge(&bridge.read(), &app);
                                                    },
                                                    "×"
                                                }
                                            }
                                        }
                                        if is_expanded {
                                            div { class: "sim-layer-children",
                                                {render_sim_load_detail_fields(
                                                    state,
                                                    bridge,
                                                    mounted_nodes,
                                                    load_kind_options.clone(),
                                                    load_target_options.clone(),
                                                    load_dir_options.clone(),
                                                    active_sim_collector,
                                                    &sim_setup,
                                                    idx,
                                                    Some(load),
                                                )}
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if total_mesh_ctrl_count > 0 {
            div { class: "inspector-card sim-setup-card",
                div {
                    id: "sim.mesh_controls.count",
                    "data-semantic-id": "sim.mesh_controls.count",
                    class: "readout-row",
                    onmounted: move |evt| {
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "sim.mesh_controls.count",
                            evt.data(),
                        );
                    },
                    span { class: "field-label", "Mesh Refine" }
                    span {
                        class: "field-value mono",
                        "{total_mesh_ctrl_count} active"
                    }
                }
            }
        }
        if matches!(
            sim_setup.study_kind,
            SimStudyKind::Thermal | SimStudyKind::ThermoMech
        ) {
            {sim_thermal_section(state, bridge, &sim_setup, active_sim_collector)}
        }
        if sim_setup.study_kind == SimStudyKind::Simp {
            {sim_simp_section(state, bridge, &sim_setup)}
        }
        if sim_setup.study_kind == SimStudyKind::Contact {
            {sim_contact_section(state, bridge, &sim_setup, active_sim_collector)}
        }
        if sim_setup.study_kind == SimStudyKind::BoltPreload {
            {sim_bolt_section(state, bridge, &sim_setup, active_sim_collector)}
        }
        if sim_setup.study_kind == SimStudyKind::Elastoplastic {
            {sim_elastoplastic_section(state, bridge, &sim_setup)}
        }
        } else {
        div { class: "inspector-card sim-setup-card",
            div { class: "sim-section-head",
                span { "Post-Process" }
                span { class: "field-value mono",
                    {
                        match sim_setup.plot_mode {
                            FeaPlotMode::VonMises => "Von Mises",
                            FeaPlotMode::Displacement => "Displacement",
                            FeaPlotMode::FactorOfSafety => "FOS",
                            FeaPlotMode::PrincipalMax => "Principal",
                            FeaPlotMode::Temperature => "Temperature",
                            FeaPlotMode::Density => "SIMP Density",
                            FeaPlotMode::PlasticStrain => "Plastic εp",
                        }
                    }
                }
            }
            div { class: "segmented-control",
                for (mode, mode_slug, mode_label, mode_title) in [
                    (FeaPlotMode::VonMises, "von_mises", "Von Mises", "Von Mises Stress"),
                    (FeaPlotMode::Displacement, "displacement", "Disp.", "Displacement"),
                    (FeaPlotMode::FactorOfSafety, "fos", "FOS", "Factor of Safety"),
                ] {
                    {
                        let plot_id = format!("sim.plot.{mode_slug}");
                        let plot_id_mount = plot_id.clone();
                        let plot_id_attr = plot_id.clone();
                        rsx! {
                            button {
                                key: "plot-{mode_slug}",
                                id: "{plot_id}",
                                "data-semantic-id": "{plot_id_attr}",
                                title: "{mode_title}",
                                class: if sim_setup.plot_mode == mode {
                                    "seg-btn active"
                                } else {
                                    "seg-btn"
                                },
                                onmounted: move |evt| {
                                    register_mounted_node(
                                        mounted_nodes,
                                        state,
                                        plot_id_mount.clone(),
                                        evt.data(),
                                    );
                                },
                                onclick: move |_| {
                                    let mut app = state.write();
                                    app.sim_setup.plot_mode = mode;
                                    app.apply_fea_post_settings();
                                    sync_bridge(&bridge.read(), &app);
                                },
                                "{mode_label}"
                            }
                        }
                    }
                }
            }
            if !sim_setup.last_temperatures_c.is_empty()
                || !sim_setup.simp_densities.is_empty()
                || !sim_setup.nodal_plastic_strain.is_empty()
            {
                div { class: "segmented-control",
                    if !sim_setup.last_temperatures_c.is_empty() {
                        button {
                            id: "sim.plot.temperature",
                            class: if sim_setup.plot_mode == FeaPlotMode::Temperature {
                                "seg-btn active"
                            } else {
                                "seg-btn"
                            },
                            onclick: move |_| {
                                let mut app = state.write();
                                app.sim_setup.plot_mode = FeaPlotMode::Temperature;
                                app.apply_fea_post_settings();
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Temp"
                        }
                    }
                    if !sim_setup.simp_densities.is_empty() {
                        button {
                            id: "sim.plot.density",
                            class: if sim_setup.plot_mode == FeaPlotMode::Density {
                                "seg-btn active"
                            } else {
                                "seg-btn"
                            },
                            onclick: move |_| {
                                let mut app = state.write();
                                app.sim_setup.plot_mode = FeaPlotMode::Density;
                                app.apply_fea_post_settings();
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Density"
                        }
                    }
                    if !sim_setup.nodal_plastic_strain.is_empty() {
                        button {
                            id: "sim.plot.plastic_strain",
                            class: if sim_setup.plot_mode == FeaPlotMode::PlasticStrain {
                                "seg-btn active"
                            } else {
                                "seg-btn"
                            },
                            onclick: move |_| {
                                let mut app = state.write();
                                app.sim_setup.plot_mode = FeaPlotMode::PlasticStrain;
                                app.apply_fea_post_settings();
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Plastic εp"
                        }
                    }
                }
            }
            UnitExprInput {
                label: "FOS Limit".to_owned(),
                value: format!("{:.1}", sim_setup.fos_threshold),
                unit: "ratio".to_owned(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_expr(
                        &raw,
                        Some(Dimension::DIMENSIONLESS),
                        Unit::Dimensionless,
                    ) && v > 0.0
                    {
                        app.sim_setup.fos_threshold = v;
                        app.apply_fea_post_settings();
                        sync_bridge(&bridge.read(), &app);
                    }
                },
                on_commit: move |raw: String| {
                    let mut app = state.write();
                    match app.eval_inline_expr(
                        &raw,
                        Some(Dimension::DIMENSIONLESS),
                        Unit::Dimensionless,
                    ) {
                        Ok(v) if v > 0.0 => {
                            app.sim_setup.fos_threshold = v;
                            app.apply_fea_post_settings();
                            sync_bridge(&bridge.read(), &app);
                        }
                        Ok(v) => {
                            app.toast = Some((
                                true,
                                format!("FOS Limit must be positive, got {v}"),
                            ));
                        }
                        Err(err) => {
                            app.toast = Some((true, format!("{err}")));
                        }
                    }
                },
            }
            if let Some(min_fos) = sim_setup.min_fos {
                div { class: "readout-row",
                    span { class: "field-label", "Min FOS" }
                    span { class: "field-value mono", "{min_fos:.2}" }
                }
            }
            div { class: "checkbox-group",
                button {
                    id: "sim.iso_clip",
                    "data-semantic-id": "sim.iso_clip",
                    class: "checkbox-row",
                    onmounted: move |evt| {
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "sim.iso_clip",
                            evt.data(),
                        );
                    },
                    onclick: move |_| {
                        let mut app = state.write();
                        app.sim_setup.iso_clip_enabled = !app.sim_setup.iso_clip_enabled;
                        app.apply_fea_post_settings();
                        sync_bridge(&bridge.read(), &app);
                    },
                    span {
                        class: if sim_setup.iso_clip_enabled {
                            "checkbox-box checked"
                        } else {
                            "checkbox-box"
                        },
                        if sim_setup.iso_clip_enabled { "✓" }
                    }
                    span { class: "checkbox-label", "ISO Clip" }
                }
                button {
                    id: "sim.probe",
                    "data-semantic-id": "sim.probe",
                    class: "checkbox-row",
                    onmounted: move |evt| {
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "sim.probe",
                            evt.data(),
                        );
                    },
                    onclick: move |_| {
                        let mut app = state.write();
                        app.sim_setup.probe_mode = !app.sim_setup.probe_mode;
                        let msg = if app.sim_setup.probe_mode {
                            "Stress Probe active: click any point on the model".to_string()
                        } else {
                            "Stress Probe disabled".to_string()
                        };
                        app.toast = Some((false, msg));
                        sync_bridge(&bridge.read(), &app);
                    },
                    span {
                        class: if sim_setup.probe_mode {
                            "checkbox-box checked"
                        } else {
                            "checkbox-box"
                        },
                        if sim_setup.probe_mode { "✓" }
                    }
                    span { class: "checkbox-label", "Stress Probe" }
                }
            }
            if sim_setup.iso_clip_enabled {
                UnitExprInput {
                    label: "ISO Min".to_owned(),
                    value: format!("{:.2}", sim_setup.iso_clip_min),
                    unit: iso_unit_label.to_owned(),
                    on_input: move |raw: String| {
                        let mut app = state.write();
                        if let Ok(v) =
                            app.eval_inline_expr(&raw, iso_dim, iso_unit)
                        {
                            app.sim_setup.iso_clip_min = v;
                            app.apply_fea_post_settings();
                            sync_bridge(&bridge.read(), &app);
                        }
                    },
                    on_commit: move |raw: String| {
                        let mut app = state.write();
                        match app.eval_inline_expr(&raw, iso_dim, iso_unit) {
                            Ok(v) => {
                                app.sim_setup.iso_clip_min = v;
                                app.apply_fea_post_settings();
                                sync_bridge(&bridge.read(), &app);
                            }
                            Err(err) => {
                                app.toast = Some((true, format!("{err}")));
                            }
                        }
                    },
                }
            }
            if let Some(probe) = sim_setup.last_probe {
                div { class: "readout-row",
                    span { class: "field-label", "Probe VM" }
                    span { class: "field-value mono", "{probe.von_mises_mpa:.1} MPa" }
                }
                div { class: "readout-row",
                    span { class: "field-label", "Probe Disp" }
                    span { class: "field-value mono", "{probe.displacement_mag_mm:.3} mm" }
                }
                if let Some(fos) = probe.factor_of_safety {
                    div { class: "readout-row",
                        span { class: "field-label", "Probe FOS" }
                        span { class: "field-value mono", "{fos:.2}" }
                    }
                }
            }
        }
        if let Some(react) = sim_setup.total_reaction_n {
            div { class: "inspector-card sim-setup-card",
                div { class: "sim-section-head",
                    span { "Equilibrium" }
                }
                if let Some(applied) = sim_setup.total_applied_load_n {
                    div {
                        id: "sim.reactions_f",
                        class: "readout-row",
                        onmounted: move |evt| {
                            register_mounted_node(
                                mounted_nodes,
                                state,
                                "sim.reactions_f",
                                evt.data(),
                            );
                        },
                        span { class: "field-label", "ΣF (N)" }
                        span {
                            class: "field-value mono",
                            "{applied[0]:.0}, {applied[1]:.0}, {applied[2]:.0}"
                        }
                    }
                }
                div { class: "readout-row",
                    span { class: "field-label", "ΣR (N)" }
                    span {
                        class: "field-value mono",
                        "{react[0]:.0}, {react[1]:.0}, {react[2]:.0}"
                    }
                }
                if let Some(res_n) = sim_setup.reaction_balance_residual_n {
                    div { class: "readout-row",
                        span { class: "field-label", "||ΣF+ΣR||" }
                        span { class: "field-value mono", "{res_n:.2e} N" }
                    }
                }
                if let (Some(m_app), Some(m_react)) = (
                    sim_setup.net_applied_moment_nm,
                    sim_setup.net_reaction_moment_nm,
                ) {
                    div { class: "readout-row",
                        span { class: "field-label", "ΣM (N·m)" }
                        span {
                            class: "field-value mono",
                            "{format_compact_vec3(m_app)}"
                        }
                    }
                    div { class: "readout-row",
                        span { class: "field-label", "ΣM_R (N·m)" }
                        span {
                            class: "field-value mono",
                            "{format_compact_vec3(m_react)}"
                        }
                    }
                }
                if let Some(res_m) = sim_setup.moment_balance_residual_n_m {
                    div { class: "readout-row",
                        span { class: "field-label", "||ΣM_app+ΣM_react||" }
                        span { class: "field-value mono", "{res_m:.2e} N·m" }
                    }
                }
            }
        }
        if let Some(blf) = sim_setup.buckling_load_factor {
            div { class: "inspector-card",
                div { class: "readout-row",
                    span { class: "field-label", "Buckling BLF" }
                    span { class: "field-value mono", "{blf:.3}" }
                }
            }
        }
        if !sim_setup.modal_frequencies_hz.is_empty() {
            div { class: "inspector-card",
                for (idx, freq) in sim_setup.modal_frequencies_hz.iter().enumerate() {
                    div {
                        key: "mode-freq-{idx}",
                        class: "readout-row",
                        span { class: "field-label", "Mode {idx + 1}" }
                        span { class: "field-value mono", "{freq:.1} Hz" }
                    }
                }
            }
        }
        if !sim_setup.h_adaptive_steps.is_empty() {
            div { class: "inspector-card",
                if sim_setup.possible_singularity {
                    div { class: "error-code", "Possible Stress Singularity" }
                }
                div { class: "field-label mono", "Pass | Edge | DOFs | MPa | Δ%" }
                for step in &sim_setup.h_adaptive_steps {
                    div {
                        key: "hadapt-{step.pass}",
                        class: "field-value mono",
                        {
                            let delta_str = step.rel_stress_change.map_or_else(
                                || "--".to_string(),
                                |d| format!("{:.1}%", d * 100.0),
                            );
                            format!(
                                "{} | {:.1} | {} | {:.1} | {delta_str}",
                                step.pass + 1,
                                step.edge_mm,
                                step.dof_count,
                                step.max_von_mises_mpa
                            )
                        }
                    }
                }
            }
        }
        {sim_study_results_cards(&sim_setup)}
        if sim_setup.total_reaction_n.is_none()
            && sim_setup.last_fea_result.is_none()
            && sim_setup.last_temperatures_c.is_empty()
            && sim_setup.modal_frequencies_hz.is_empty()
        {
            div { class: "inspector-card sim-setup-card",
                span {
                    class: "sim-mat-telemetry",
                    "Run Study below to compute stress and reaction equilibrium."
                }
            }
        }
        }
    }
}

fn format_compact_scalar(v: f64) -> String {
    let cleaned = if v.abs() < 1e-6 { 0.0 } else { v };
    if (cleaned - cleaned.round()).abs() < 0.05 {
        let r = cleaned.round();
        let r_clean = if r.abs() < 0.5 { 0.0 } else { r };
        format!("{r_clean:.0}")
    } else {
        format!("{cleaned:.1}")
    }
}

fn format_compact_vec3(v: [f64; 3]) -> String {
    format!(
        "{}, {}, {}",
        format_compact_scalar(v[0]),
        format_compact_scalar(v[1]),
        format_compact_scalar(v[2]),
    )
}

/// Dispatches tetrahedral FEA meshing asynchronously on `shared_axp_tokio_rt()` so the
/// Dioxus UI thread remains responsive.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn dispatch_sim_mesh(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
) {
    let (input, stamp) = {
        let mut app = state.write();
        if app.sim_setup.is_solving {
            return;
        }
        match app.prepare_sim_mesh_input() {
            Ok(pair) => {
                sync_bridge(&bridge.read(), &app);
                pair
            }
            Err(err) => {
                app.toast = Some((true, format!("{err}")));
                sync_bridge(&bridge.read(), &app);
                return;
            }
        }
    };

    let rt = match crate::state::shared_axp_tokio_rt() {
        Ok(rt) => rt,
        Err(err) => {
            let mut app = state.write();
            let _ = app.fail_fea_job_if_active(stamp, &format!("{err}"));
            sync_bridge(&bridge.read(), &app);
            return;
        }
    };

    let (tx, rx) = tokio::sync::oneshot::channel();
    rt.spawn_blocking(move || {
        let _ = tx.send(crate::state::execute_sim_mesh(input));
    });

    dioxus_native::prelude::spawn(async move {
        let res = rx.await;
        let mut app = state.write();
        match res {
            Ok(Ok(output)) => {
                if let Err(err) = app.try_apply_sim_mesh_output(output, stamp) {
                    let _ = app.fail_fea_job_if_active(stamp, &format!("{err}"));
                }
            }
            Ok(Err(err)) => {
                let _ = app.fail_fea_job_if_active(stamp, &format!("{err}"));
            }
            Err(_) => {
                let _ =
                    app.fail_fea_job_if_active(stamp, "tet mesh worker terminated unexpectedly");
            }
        }
        sync_bridge(&bridge.read(), &app);
    });
}

#[cfg(target_arch = "wasm32")]
pub(super) fn dispatch_sim_mesh(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
) {
    let mut app = state.write();
    if let Err(err) = app.dispatch_human_action(&StudioAction::SimGenerateMesh) {
        app.toast = Some((true, format!("{err}")));
    }
    sync_bridge(&bridge.read(), &app);
}

/// Dispatches an FP64 structural FEA study asynchronously on the shared Tokio blocking pool
/// with live atomic cancellation so the Dioxus UI thread never freezes.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn dispatch_fea_study(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
) {
    let cancel = Arc::new(AtomicBool::new(false));
    let (input, stamp) = {
        let mut app = state.write();
        if app.sim_setup.is_solving {
            return;
        }
        match app.prepare_fea_solve_input_stamped(Some(cancel)) {
            Ok(pair) => {
                sync_bridge(&bridge.read(), &app);
                pair
            }
            Err(err) => {
                app.toast = Some((true, format!("{err}")));
                sync_bridge(&bridge.read(), &app);
                return;
            }
        }
    };

    let rt = match crate::state::shared_axp_tokio_rt() {
        Ok(rt) => rt,
        Err(err) => {
            let mut app = state.write();
            let _ = app.fail_fea_job_if_active(stamp, &format!("{err}"));
            sync_bridge(&bridge.read(), &app);
            return;
        }
    };

    let (tx, rx) = tokio::sync::oneshot::channel();
    rt.spawn_blocking(move || {
        let _ = tx.send(crate::state::execute_fea_solve(input));
    });

    dioxus_native::prelude::spawn(async move {
        let res = rx.await;
        let mut app = state.write();
        match res {
            Ok(Ok(output)) => {
                if let Err(err) = app.try_apply_fea_solve_output(output, stamp) {
                    let _ = app.fail_fea_job_if_active(stamp, &format!("{err}"));
                }
            }
            Ok(Err(err)) => {
                let _ = app.fail_fea_job_if_active(stamp, &format!("{err}"));
            }
            Err(_) => {
                let _ = app.fail_fea_job_if_active(stamp, "FEA worker terminated unexpectedly");
            }
        }
        sync_bridge(&bridge.read(), &app);
    });
}

#[cfg(target_arch = "wasm32")]
pub(super) fn dispatch_fea_study(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
) {
    let mut app = state.write();
    if let Err(err) = app.run_live_fea() {
        app.toast = Some((true, format!("{err}")));
    }
    sync_bridge(&bridge.read(), &app);
}

fn format_load_item_summary(load: &SimLoadItem) -> String {
    let f = load.force_n;
    let mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
    match load.kind {
        SimLoadKind::DistributedForce | SimLoadKind::PointForce | SimLoadKind::RemoteForce => {
            format!("{mag:.0} N")
        }
        SimLoadKind::Bearing => format!("{:.0} N", load.bearing_total_force_n),
        SimLoadKind::Pressure | SimLoadKind::Hydrostatic => format!("{:.2} MPa", load.pressure_mpa),
        SimLoadKind::Torque => format!("{:.1} N·m", load.torque_nm),
        SimLoadKind::Gravity => "1 g".to_owned(),
        SimLoadKind::Centrifugal => format!("{:.0} rad/s", load.omega_rad_s),
    }
}
