use calibr::model::{Dimension, Unit};
use calibr::sim::{BearingProfile, ContactStatus, TorqueCoupling};
use dioxus_native::prelude::*;

use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::components::widgets::{NumericSlider, PopoverSelect, SelectOption, UnitExprInput};
use crate::state::{
    SimBoltPreloadItem, SimCollectorTarget, SimContactItem, SimContactMode, SimLoadDirection,
    SimLoadItem, SimLoadKind, SimSetupState, SimStudyKind, SimSupportItem, SimSupportKind,
    SimTargetRegion, SimThermalBcItem, SimThermalBcKind, StudioState,
};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

pub(super) fn sim_target_kind_label(target: &SimTargetRegion) -> &'static str {
    match target {
        SimTargetRegion::Faces(_) => "Face(s)",
        SimTargetRegion::CircularPatch { .. } => "Circular Patch (ØD)",
        SimTargetRegion::RectPatch { .. } => "Rect Patch (W×H)",
        SimTargetRegion::Point { .. } => "Point [x,y,z]",
        SimTargetRegion::AllBodies => "All Bodies",
    }
}

fn ensure_active_support_mut(app: &mut StudioState) -> &mut SimSupportItem {
    app.sim_setup.reconcile_legacy_sync();
    if app.sim_setup.supports.is_empty() {
        let id = app.sim_setup.next_support_id();
        app.sim_setup.supports.push(SimSupportItem {
            id,
            name: format!("Support {id}"),
            ..SimSupportItem::default()
        });
        app.sim_setup.active_support_idx = 0;
    }
    let idx = app
        .sim_setup
        .active_support_idx
        .min(app.sim_setup.supports.len() - 1);
    &mut app.sim_setup.supports[idx]
}

fn ensure_active_load_mut(app: &mut StudioState) -> &mut SimLoadItem {
    app.sim_setup.reconcile_legacy_sync();
    if app.sim_setup.loads.is_empty() {
        let id = app.sim_setup.next_load_id();
        app.sim_setup.loads.push(SimLoadItem {
            id,
            name: format!("Load {id}"),
            ..SimLoadItem::default()
        });
        app.sim_setup.active_load_idx = 0;
    }
    let idx = app
        .sim_setup
        .active_load_idx
        .min(app.sim_setup.loads.len() - 1);
    &mut app.sim_setup.loads[idx]
}

fn default_load_face_and_center(app: &StudioState) -> (String, [f64; 3]) {
    let (bmin, bmax) = app
        .scene
        .bounding_box()
        .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
    let center = [
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        bmax[2],
    ];
    let face = if !app.sim_setup.load_set.trim().is_empty() {
        app.sim_setup.load_set.clone()
    } else {
        "Z-max".to_owned()
    };
    (face, center)
}

pub(super) fn commit_sim_item_edit(
    app: &mut StudioState,
    bridge: &CopyValue<SharedViewportBridge>,
) {
    app.sim_setup.sync_items_to_legacy();
    app.update_sim_overlay_arrows();
    app.bump_sketch_revision();
    sync_bridge(&bridge.read(), app);
}

fn ensure_active_thermal_bc_mut(app: &mut StudioState) -> &mut SimThermalBcItem {
    if app.sim_setup.thermal_bcs.is_empty() {
        let id = app.sim_setup.next_thermal_bc_id();
        app.sim_setup.thermal_bcs.push(SimThermalBcItem {
            id,
            name: format!("Thermal BC {id}"),
            ..SimThermalBcItem::default()
        });
        app.sim_setup.active_thermal_bc_idx = 0;
    }
    let idx = app
        .sim_setup
        .active_thermal_bc_idx
        .min(app.sim_setup.thermal_bcs.len() - 1);
    &mut app.sim_setup.thermal_bcs[idx]
}

fn ensure_active_contact_mut(app: &mut StudioState) -> &mut SimContactItem {
    if app.sim_setup.contacts.is_empty() {
        let id = app.sim_setup.next_contact_id();
        app.sim_setup.contacts.push(SimContactItem {
            id,
            name: format!("Contact {id}"),
            ..SimContactItem::default()
        });
        app.sim_setup.active_contact_idx = 0;
    }
    let idx = app
        .sim_setup
        .active_contact_idx
        .min(app.sim_setup.contacts.len() - 1);
    &mut app.sim_setup.contacts[idx]
}

fn ensure_active_bolt_mut(app: &mut StudioState) -> &mut SimBoltPreloadItem {
    if app.sim_setup.bolt_preloads.is_empty() {
        let id = app.sim_setup.next_bolt_id();
        app.sim_setup.bolt_preloads.push(SimBoltPreloadItem {
            id,
            name: format!("Bolt {id}"),
            ..SimBoltPreloadItem::default()
        });
        app.sim_setup.active_bolt_idx = 0;
    }
    let idx = app
        .sim_setup
        .active_bolt_idx
        .min(app.sim_setup.bolt_preloads.len() - 1);
    &mut app.sim_setup.bolt_preloads[idx]
}

pub(super) fn sim_thermal_section(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    sim_setup: &crate::state::SimSetupState,
    active_sim_collector: Option<SimCollectorTarget>,
) -> Element {
    let kind_options: Vec<SelectOption> = SimThermalBcKind::ALL
        .iter()
        .map(|k| {
            SelectOption::new(k.label(), k.label())
                .with_semantic_id(format!("sim.thermal_bc.{}", k.slug()))
        })
        .collect();
    let active_idx = if sim_setup.thermal_bcs.is_empty() {
        0
    } else {
        sim_setup
            .active_thermal_bc_idx
            .min(sim_setup.thermal_bcs.len() - 1)
    };
    let active_bc = sim_setup.thermal_bcs.get(active_idx).cloned();
    let active_kind = active_bc
        .as_ref()
        .map_or(SimThermalBcKind::FixedTemp, |b| b.kind);
    let active_face = active_bc
        .as_ref()
        .map_or_else(String::new, |b| b.target.primary_label());

    rsx! {
        div { class: "sim-section-head",
            span { "Thermal BCs" }
            button {
                id: "sim.thermal.add",
                class: "sim-mini-btn",
                onclick: move |_| {
                    let mut app = state.write();
                    let id = app.sim_setup.next_thermal_bc_id();
                    app.sim_setup.thermal_bcs.push(SimThermalBcItem {
                        id,
                        name: format!("Thermal BC {id}"),
                        ..SimThermalBcItem::default()
                    });
                    app.sim_setup.active_thermal_bc_idx = app.sim_setup.thermal_bcs.len() - 1;
                    app.active_sim_collector = Some(SimCollectorTarget::ThermalBc);
                    commit_sim_item_edit(&mut app, &bridge);
                },
                "+ Add Thermal BC"
            }
        }
        if !sim_setup.thermal_bcs.is_empty() {
            div { class: "sim-item-list",
                for (idx, tbc) in sim_setup.thermal_bcs.iter().enumerate() {
                    {
                        let tgt = tbc.target.primary_label();
                        let summary = if tgt.is_empty() {
                            format!("{}. {} (pick face)", idx + 1, tbc.kind.label())
                        } else {
                            format!("{}. {} · {tgt}", idx + 1, tbc.kind.label())
                        };
                        rsx! {
                            div {
                                key: "tbc-row-{tbc.id}",
                                class: if idx == active_idx { "sim-list-row active" } else { "sim-list-row" },
                                onclick: move |_| {
                                    let mut app = state.write();
                                    app.sim_setup.active_thermal_bc_idx = idx;
                                    sync_bridge(&bridge.read(), &app);
                                },
                                span { class: "sim-list-row-label", "{summary}" }
                                button {
                                    class: "collector-chip-remove",
                                    onclick: move |evt| {
                                        evt.stop_propagation();
                                        let mut app = state.write();
                                        if idx < app.sim_setup.thermal_bcs.len() {
                                            app.sim_setup.thermal_bcs.remove(idx);
                                            if app.sim_setup.active_thermal_bc_idx >= app.sim_setup.thermal_bcs.len() {
                                                app.sim_setup.active_thermal_bc_idx = app.sim_setup.thermal_bcs.len().saturating_sub(1);
                                            }
                                            commit_sim_item_edit(&mut app, &bridge);
                                        }
                                    },
                                    "×"
                                }
                            }
                        }
                    }
                }
            }
        }
        PopoverSelect {
            id: "sim.thermal.kind".to_owned(),
            label: "Thermal Type".to_owned(),
            options: kind_options,
            selected: active_kind.label().to_owned(),
            compact: true,
            preferred_width: Some(220.0),
            on_select: move |label: String| {
                if let Some(kind) = SimThermalBcKind::ALL.into_iter().find(|k| k.label() == label) {
                    let mut app = state.write();
                    ensure_active_thermal_bc_mut(&mut app).kind = kind;
                    commit_sim_item_edit(&mut app, &bridge);
                }
            },
        }
        div {
            id: "sim.thermal_set",
            class: if active_sim_collector == Some(SimCollectorTarget::ThermalBc) {
                "collector-row active"
            } else {
                "collector-row"
            },
            onclick: move |_| {
                let mut app = state.write();
                if app.active_sim_collector == Some(SimCollectorTarget::ThermalBc) {
                    app.active_sim_collector = None;
                } else {
                    app.active_sim_collector = Some(SimCollectorTarget::ThermalBc);
                    app.toast = Some((false, "Click a 3D face for Thermal BC".to_owned()));
                }
            },
            span { class: "field-label", "Thermal Face" }
            div { class: "collector-chips",
                if active_face.trim().is_empty() {
                    span { class: "collector-placeholder", "Click face in viewport..." }
                } else {
                    span { class: "collector-chip", span { "{active_face}" } }
                }
            }
        }
        match active_kind {
            SimThermalBcKind::FixedTemp => {
                let temp_c = active_bc.as_ref().map_or(65.0, |b| b.temperature_c);
                rsx! {
                    UnitExprInput {
                        key: "therm-temp-{active_idx}",
                        label: "Temp T".to_owned(),
                        value: format!("{temp_c:.1}"),
                        unit: "dC".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::TEMPERATURE), Unit::DeltaCelsius) {
                                ensure_active_thermal_bc_mut(&mut app).temperature_c = v;
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                }
            }
            SimThermalBcKind::HeatFlux => {
                let flux = active_bc.as_ref().map_or(5000.0, |b| b.heat_flux_w_m2);
                rsx! {
                    UnitExprInput {
                        key: "therm-flux-{active_idx}",
                        label: "Heat Flux".to_owned(),
                        value: format!("{flux:.0}"),
                        unit: "W/m²".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless) {
                                ensure_active_thermal_bc_mut(&mut app).heat_flux_w_m2 = v;
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                }
            }
            SimThermalBcKind::Convection => {
                let h_val = active_bc.as_ref().map_or(25.0, |b| b.convection_h_w_m2k);
                let t_amb = active_bc.as_ref().map_or(20.0, |b| b.temperature_c);
                rsx! {
                    UnitExprInput {
                        key: "therm-h-{active_idx}",
                        label: "Film h".to_owned(),
                        value: format!("{h_val:.1}"),
                        unit: "W/m²K".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless) && v >= 0.0 {
                                ensure_active_thermal_bc_mut(&mut app).convection_h_w_m2k = v;
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                    UnitExprInput {
                        label: "Ambient T".to_owned(),
                        value: format!("{t_amb:.1}"),
                        unit: "dC".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::TEMPERATURE), Unit::DeltaCelsius) {
                                ensure_active_thermal_bc_mut(&mut app).temperature_c = v;
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                }
            }
        }
        if sim_setup.study_kind == SimStudyKind::ThermoMech {
            UnitExprInput {
                label: "Delta T".to_owned(),
                value: format!("{:.1}", sim_setup.delta_temp_c),
                unit: "dC".to_owned(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::TEMPERATURE), Unit::DeltaCelsius) {
                        app.sim_setup.delta_temp_c = v;
                    }
                },
            }
        }
    }
}

pub(super) fn sim_simp_section(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    sim_setup: &crate::state::SimSetupState,
) -> Element {
    let cfg = sim_setup.simp_config;
    rsx! {
        div { class: "sim-section-head",
            span { "SIMP Topology" }
        }
        NumericSlider {
            id: "sim.simp.vol_frac".to_owned(),
            label: "Vol Frac".to_owned(),
            value: cfg.volume_fraction,
            min: 0.10,
            max: 0.90,
            step: 0.05,
            unit: "",
            precision: Some(2),
            on_preview: move |v| {
                state.write().sim_setup.simp_config.volume_fraction = v;
            },
            on_commit: move |v| {
                let mut app = state.write();
                app.sim_setup.simp_config.volume_fraction = v;
                sync_bridge(&bridge.read(), &app);
            },
        }
        UnitExprInput {
            id: Some("sim.simp.penalty".to_owned()),
            label: "Penalty p".to_owned(),
            value: format!("{:.1}", cfg.penalty),
            unit: "ratio".to_owned(),
            on_input: move |raw: String| {
                let mut app = state.write();
                if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
                    && (1.0..=6.0).contains(&v)
                {
                    app.sim_setup.simp_config.penalty = v;
                }
            },
        }
        UnitExprInput {
            id: Some("sim.simp.filter_r".to_owned()),
            label: "Filter R".to_owned(),
            value: format!("{:.1}", cfg.filter_radius_mm),
            unit: "mm".to_owned(),
            on_input: move |raw: String| {
                let mut app = state.write();
                if let Ok(v) = app.eval_inline_length_mm(&raw) && v >= 0.0 {
                    app.sim_setup.simp_config.filter_radius_mm = v;
                }
            },
        }
        NumericSlider {
            id: "sim.simp.max_iter".to_owned(),
            label: "Max Iter".to_owned(),
            value: cfg.max_iterations as f64,
            min: 5.0,
            max: 100.0,
            step: 5.0,
            unit: "",
            precision: Some(0),
            on_preview: move |v: f64| {
                state.write().sim_setup.simp_config.max_iterations = (v.round() as usize).clamp(1, 200);
            },
            on_commit: move |v: f64| {
                let mut app = state.write();
                app.sim_setup.simp_config.max_iterations = (v.round() as usize).clamp(1, 200);
                sync_bridge(&bridge.read(), &app);
            },
        }
        NumericSlider {
            id: "sim.simp.threshold".to_owned(),
            label: "Cutoff ρ".to_owned(),
            value: cfg.density_threshold,
            min: 0.05,
            max: 0.95,
            step: 0.05,
            unit: "",
            precision: Some(2),
            on_preview: move |v| {
                let mut app = state.write();
                app.sim_setup.simp_config.density_threshold = v;
                app.apply_fea_post_settings();
                sync_bridge(&bridge.read(), &app);
            },
            on_commit: move |v| {
                let mut app = state.write();
                app.sim_setup.simp_config.density_threshold = v;
                app.apply_fea_post_settings();
                sync_bridge(&bridge.read(), &app);
            },
        }
    }
}

pub(super) fn sim_contact_section(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    sim_setup: &crate::state::SimSetupState,
    active_sim_collector: Option<SimCollectorTarget>,
) -> Element {
    let mode_options: Vec<SelectOption> = SimContactMode::ALL
        .iter()
        .map(|m| {
            SelectOption::new(m.label(), m.label())
                .with_semantic_id(format!("sim.contact.mode.{}", m.slug()))
        })
        .collect();
    let active_idx = if sim_setup.contacts.is_empty() {
        0
    } else {
        sim_setup
            .active_contact_idx
            .min(sim_setup.contacts.len() - 1)
    };
    let active_c = sim_setup.contacts.get(active_idx).cloned();
    let active_mode = active_c
        .as_ref()
        .map_or(SimContactMode::Frictional, |c| c.mode);
    let master_lbl = active_c
        .as_ref()
        .map_or_else(String::new, |c| c.master_target.primary_label());
    let slave_lbl = active_c
        .as_ref()
        .map_or_else(String::new, |c| c.slave_target.primary_label());
    let mu = active_c.as_ref().map_or(0.2, |c| c.friction_coeff);
    let k_n = active_c
        .as_ref()
        .map_or(10_000.0, |c| c.normal_stiffness_n_per_mm);

    rsx! {
        div { class: "sim-section-head",
            span { "Contact Pairs" }
            button {
                id: "sim.contact.add",
                class: "sim-mini-btn",
                onclick: move |_| {
                    let mut app = state.write();
                    let id = app.sim_setup.next_contact_id();
                    app.sim_setup.contacts.push(SimContactItem {
                        id,
                        name: format!("Contact {id}"),
                        ..SimContactItem::default()
                    });
                    app.sim_setup.active_contact_idx = app.sim_setup.contacts.len() - 1;
                    app.active_sim_collector = Some(SimCollectorTarget::ContactMaster);
                    commit_sim_item_edit(&mut app, &bridge);
                },
                "+ Add Contact"
            }
        }
        if !sim_setup.contacts.is_empty() {
            div { class: "sim-item-list",
                for (idx, item) in sim_setup.contacts.iter().enumerate() {
                    div {
                        key: "contact-row-{item.id}",
                        class: if idx == active_idx { "sim-list-row active" } else { "sim-list-row" },
                        onclick: move |_| {
                            let mut app = state.write();
                            app.sim_setup.active_contact_idx = idx;
                            sync_bridge(&bridge.read(), &app);
                        },
                        span { class: "sim-list-row-label", "{idx + 1}. {item.mode.label()}" }
                        button {
                            class: "collector-chip-remove",
                            onclick: move |evt| {
                                evt.stop_propagation();
                                let mut app = state.write();
                                if idx < app.sim_setup.contacts.len() {
                                    app.sim_setup.contacts.remove(idx);
                                    if app.sim_setup.active_contact_idx >= app.sim_setup.contacts.len() {
                                        app.sim_setup.active_contact_idx = app.sim_setup.contacts.len().saturating_sub(1);
                                    }
                                    commit_sim_item_edit(&mut app, &bridge);
                                }
                            },
                            "×"
                        }
                    }
                }
            }
        }
        PopoverSelect {
            id: "sim.contact.mode".to_owned(),
            label: "Contact Type".to_owned(),
            options: mode_options,
            selected: active_mode.label().to_owned(),
            compact: true,
            preferred_width: Some(220.0),
            on_select: move |label: String| {
                if let Some(mode) = SimContactMode::ALL.into_iter().find(|m| m.label() == label) {
                    let mut app = state.write();
                    ensure_active_contact_mut(&mut app).mode = mode;
                    commit_sim_item_edit(&mut app, &bridge);
                }
            },
        }
        div {
            id: "sim.contact.master",
            class: if active_sim_collector == Some(SimCollectorTarget::ContactMaster) {
                "collector-row active"
            } else {
                "collector-row"
            },
            onclick: move |_| {
                let mut app = state.write();
                if app.active_sim_collector == Some(SimCollectorTarget::ContactMaster) {
                    app.active_sim_collector = None;
                } else {
                    app.active_sim_collector = Some(SimCollectorTarget::ContactMaster);
                    app.toast = Some((false, "Click master contact face".to_owned()));
                }
            },
            span { class: "field-label", "Master Face" }
            div { class: "collector-chips",
                if master_lbl.trim().is_empty() {
                    span { class: "collector-placeholder", "Click face..." }
                } else {
                    span { class: "collector-chip", span { "{master_lbl}" } }
                }
            }
        }
        div {
            id: "sim.contact.slave",
            class: if active_sim_collector == Some(SimCollectorTarget::ContactSlave) {
                "collector-row active"
            } else {
                "collector-row"
            },
            onclick: move |_| {
                let mut app = state.write();
                if app.active_sim_collector == Some(SimCollectorTarget::ContactSlave) {
                    app.active_sim_collector = None;
                } else {
                    app.active_sim_collector = Some(SimCollectorTarget::ContactSlave);
                    app.toast = Some((false, "Click slave contact face".to_owned()));
                }
            },
            span { class: "field-label", "Slave Face" }
            div { class: "collector-chips",
                if slave_lbl.trim().is_empty() {
                    span { class: "collector-placeholder", "Click face..." }
                } else {
                    span { class: "collector-chip", span { "{slave_lbl}" } }
                }
            }
        }
        if active_mode == SimContactMode::Frictional {
            UnitExprInput {
                key: "contact-mu-{active_idx}",
                label: "Friction μ".to_owned(),
                value: format!("{mu:.2}"),
                unit: "ratio".to_owned(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
                        && v >= 0.0
                    {
                        ensure_active_contact_mut(&mut app).friction_coeff = v;
                        commit_sim_item_edit(&mut app, &bridge);
                    }
                },
            }
        }
        UnitExprInput {
            label: "Stiff k_n".to_owned(),
            value: format!("{k_n:.0}"),
            unit: "N/mm".to_owned(),
            on_input: move |raw: String| {
                let mut app = state.write();
                if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
                    && v > 0.0
                {
                    ensure_active_contact_mut(&mut app).normal_stiffness_n_per_mm = v;
                    commit_sim_item_edit(&mut app, &bridge);
                }
            },
        }
    }
}

pub(super) fn sim_bolt_section(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    sim_setup: &crate::state::SimSetupState,
    active_sim_collector: Option<SimCollectorTarget>,
) -> Element {
    let active_idx = if sim_setup.bolt_preloads.is_empty() {
        0
    } else {
        sim_setup
            .active_bolt_idx
            .min(sim_setup.bolt_preloads.len() - 1)
    };
    let active_bolt = sim_setup.bolt_preloads.get(active_idx).cloned();
    let bolt_face = active_bolt
        .as_ref()
        .map_or_else(String::new, |b| b.target.primary_label());
    let preload_n = active_bolt.as_ref().map_or(5_000.0, |b| b.preload_force_n);
    let lock_k = active_bolt
        .as_ref()
        .map_or(1_000_000.0, |b| b.lock_stiffness_n_per_mm);

    rsx! {
        div { class: "sim-section-head",
            span { "Bolt Preload" }
            button {
                id: "sim.bolt.add",
                class: "sim-mini-btn",
                onclick: move |_| {
                    let mut app = state.write();
                    let id = app.sim_setup.next_bolt_id();
                    app.sim_setup.bolt_preloads.push(SimBoltPreloadItem {
                        id,
                        name: format!("Bolt {id}"),
                        ..SimBoltPreloadItem::default()
                    });
                    app.sim_setup.active_bolt_idx = app.sim_setup.bolt_preloads.len() - 1;
                    app.active_sim_collector = Some(SimCollectorTarget::BoltPreload);
                    commit_sim_item_edit(&mut app, &bridge);
                },
                "+ Add Bolt"
            }
        }
        if !sim_setup.bolt_preloads.is_empty() {
            div { class: "sim-item-list",
                for (idx, bolt) in sim_setup.bolt_preloads.iter().enumerate() {
                    {
                        let tgt = bolt.target.primary_label();
                        let lbl = if tgt.is_empty() {
                            format!("{}. {:.0} N (pick face)", idx + 1, bolt.preload_force_n)
                        } else {
                            format!("{}. {:.0} N · {tgt}", idx + 1, bolt.preload_force_n)
                        };
                        rsx! {
                            div {
                                key: "bolt-row-{bolt.id}",
                                class: if idx == active_idx { "sim-list-row active" } else { "sim-list-row" },
                                onclick: move |_| {
                                    let mut app = state.write();
                                    app.sim_setup.active_bolt_idx = idx;
                                    sync_bridge(&bridge.read(), &app);
                                },
                                span { class: "sim-list-row-label", "{lbl}" }
                                button {
                                    class: "collector-chip-remove",
                                    onclick: move |evt| {
                                        evt.stop_propagation();
                                        let mut app = state.write();
                                        if idx < app.sim_setup.bolt_preloads.len() {
                                            app.sim_setup.bolt_preloads.remove(idx);
                                            if app.sim_setup.active_bolt_idx >= app.sim_setup.bolt_preloads.len() {
                                                app.sim_setup.active_bolt_idx = app.sim_setup.bolt_preloads.len().saturating_sub(1);
                                            }
                                            commit_sim_item_edit(&mut app, &bridge);
                                        }
                                    },
                                    "×"
                                }
                            }
                        }
                    }
                }
            }
        }
        div {
            id: "sim.bolt.face",
            class: if active_sim_collector == Some(SimCollectorTarget::BoltPreload) {
                "collector-row active"
            } else {
                "collector-row"
            },
            onclick: move |_| {
                let mut app = state.write();
                if app.active_sim_collector == Some(SimCollectorTarget::BoltPreload) {
                    app.active_sim_collector = None;
                } else {
                    app.active_sim_collector = Some(SimCollectorTarget::BoltPreload);
                    app.toast = Some((false, "Click bolt face in viewport".to_owned()));
                }
            },
            span { class: "field-label", "Bolt Face" }
            div { class: "collector-chips",
                if bolt_face.trim().is_empty() {
                    span { class: "collector-placeholder", "Click face in viewport..." }
                } else {
                    span { class: "collector-chip", span { "{bolt_face}" } }
                }
            }
        }
        UnitExprInput {
            label: "Preload F_p".to_owned(),
            value: format!("{preload_n:.0}"),
            unit: "N".to_owned(),
            on_input: move |raw: String| {
                let mut app = state.write();
                if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::FORCE), Unit::Newton) && v > 0.0 {
                    ensure_active_bolt_mut(&mut app).preload_force_n = v;
                    commit_sim_item_edit(&mut app, &bridge);
                }
            },
        }
        UnitExprInput {
            label: "Lock k".to_owned(),
            value: format!("{lock_k:.0}"),
            unit: "N/mm".to_owned(),
            on_input: move |raw: String| {
                let mut app = state.write();
                if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless) && v > 0.0 {
                    ensure_active_bolt_mut(&mut app).lock_stiffness_n_per_mm = v;
                    commit_sim_item_edit(&mut app, &bridge);
                }
            },
        }
    }
}

pub(super) fn sim_elastoplastic_section(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    sim_setup: &crate::state::SimSetupState,
) -> Element {
    let ep = sim_setup.plastic_config;
    let h_mpa = ep.hardening_modulus_mpa(sim_setup.youngs_modulus_mpa);
    rsx! {
        div { class: "sim-section-head",
            span { "Elastoplasticity (J2)" }
        }
        UnitExprInput {
            id: Some("sim.plastic.et".to_owned()),
            label: "Tangent E_t".to_owned(),
            value: format!("{:.0}", ep.tangent_modulus_mpa),
            unit: "MPa".to_owned(),
            on_input: move |raw: String| {
                let mut app = state.write();
                if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::PRESSURE), Unit::MegaPascal)
                    && v >= 0.0
                    && v < app.sim_setup.youngs_modulus_mpa
                {
                    app.sim_setup.plastic_config.tangent_modulus_mpa = v;
                }
            },
        }
        div { class: "readout-row",
            span { class: "field-label", "Hardening H" }
            span { class: "field-value mono", "{h_mpa:.0} MPa" }
        }
        NumericSlider {
            id: "sim.plastic.steps".to_owned(),
            label: "Load Steps".to_owned(),
            value: ep.num_load_steps as f64,
            min: 1.0,
            max: 30.0,
            step: 1.0,
            unit: "",
            precision: Some(0),
            on_preview: move |v: f64| {
                state.write().sim_setup.plastic_config.num_load_steps = (v.round() as usize).clamp(1, 50);
            },
            on_commit: move |v: f64| {
                let mut app = state.write();
                app.sim_setup.plastic_config.num_load_steps = (v.round() as usize).clamp(1, 50);
                sync_bridge(&bridge.read(), &app);
            },
        }
    }
}

pub(super) fn sim_study_results_cards(sim_setup: &crate::state::SimSetupState) -> Element {
    let stick_cnt = sim_setup
        .contact_pair_results
        .iter()
        .filter(|r| r.status == ContactStatus::Stick)
        .count();
    let slip_cnt = sim_setup
        .contact_pair_results
        .iter()
        .filter(|r| r.status == ContactStatus::Slip)
        .count();
    let sep_cnt = sim_setup
        .contact_pair_results
        .iter()
        .filter(|r| r.status == ContactStatus::Separated)
        .count();
    let retained_cnt = if sim_setup.simp_densities.is_empty() {
        0
    } else {
        let thresh = sim_setup.simp_config.density_threshold;
        sim_setup
            .simp_densities
            .iter()
            .filter(|&&d| d >= thresh)
            .count()
    };

    rsx! {
        if let (Some(tmin), Some(tmax)) = (sim_setup.thermal_min_temp_c, sim_setup.thermal_max_temp_c) {
            div { class: "inspector-card",
                div { class: "readout-row",
                    span { class: "field-label", "Min Temp" }
                    span { class: "field-value mono", "{tmin:.1} °C" }
                }
                div { class: "readout-row",
                    span { class: "field-label", "Max Temp" }
                    span { class: "field-value mono", "{tmax:.1} °C" }
                }
            }
        }
        if let (Some(c0), Some(c1)) = (sim_setup.simp_initial_compliance, sim_setup.simp_final_compliance) {
            div { class: "inspector-card",
                div { class: "readout-row",
                    span { class: "field-label", "Initial C" }
                    span { class: "field-value mono", "{c0:.2} N·mm" }
                }
                div { class: "readout-row",
                    span { class: "field-label", "Final C" }
                    span { class: "field-value mono", "{c1:.2} N·mm" }
                }
                if let Some(iters) = sim_setup.simp_iterations {
                    div { class: "readout-row",
                        span { class: "field-label", "SIMP Iters" }
                        span { class: "field-value mono", "{iters}" }
                    }
                }
                div { class: "readout-row",
                    span { class: "field-label", "Retained" }
                    span { class: "field-value mono", "{retained_cnt} / {sim_setup.simp_densities.len()}" }
                }
            }
        }
        if sim_setup.contact_converged.is_some() || !sim_setup.contact_pair_results.is_empty() {
            div { class: "inspector-card",
                div { class: "readout-row",
                    span { class: "field-label", "Contact" }
                    span { class: "field-value mono", "{stick_cnt} Stick · {slip_cnt} Slip · {sep_cnt} Sep" }
                }
                if let Some(iters) = sim_setup.contact_iterations {
                    div { class: "readout-row",
                        span { class: "field-label", "Active-Set" }
                        span { class: "field-value mono", "{iters} iters" }
                    }
                }
            }
        }
        if !sim_setup.bolt_final_axial_force_n.is_empty() {
            div { class: "inspector-card",
                if let Some(f_bolt) = sim_setup.bolt_final_axial_force_n.first() {
                    div { class: "readout-row",
                        span { class: "field-label", "Bolt Force" }
                        span { class: "field-value mono", "{f_bolt:.0} N" }
                    }
                }
                if let Some(closure) = sim_setup.bolt_closure_mm.first() {
                    div { class: "readout-row",
                        span { class: "field-label", "Closure δ_p" }
                        span { class: "field-value mono", "{closure:.4} mm" }
                    }
                }
                if let Some(sep) = sim_setup.flange_separated {
                    div { class: "readout-row",
                        span { class: "field-label", "Flange" }
                        span { class: "field-value mono", if sep { "Separated" } else { "Clamped" } }
                    }
                }
            }
        }
        if let Some(max_ep) = sim_setup.max_plastic_strain {
            div { class: "inspector-card",
                div { class: "readout-row",
                    span { class: "field-label", "Max Plastic εp" }
                    span { class: "field-value mono", "{max_ep:.5}" }
                }
                if let Some(conv) = sim_setup.elastoplastic_converged {
                    div { class: "readout-row",
                        span { class: "field-label", "NR Status" }
                        span { class: "field-value mono", if conv { "Converged" } else { "Unconverged" } }
                    }
                }
            }
        }
    }
}

fn sim_load_mag_dim_unit(kind: SimLoadKind) -> (Option<Dimension>, Unit) {
    match kind {
        SimLoadKind::DistributedForce
        | SimLoadKind::PointForce
        | SimLoadKind::Bearing
        | SimLoadKind::RemoteForce => (Some(Dimension::FORCE), Unit::Newton),
        SimLoadKind::Pressure | SimLoadKind::Hydrostatic => {
            (Some(Dimension::PRESSURE), Unit::MegaPascal)
        }
        SimLoadKind::Torque | SimLoadKind::Gravity | SimLoadKind::Centrifugal => {
            (Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
        }
    }
}

fn apply_active_load_scalar(item: &mut SimLoadItem, v: f64) {
    match item.kind {
        SimLoadKind::DistributedForce | SimLoadKind::PointForce | SimLoadKind::RemoteForce => {
            let dir = item.direction;
            apply_directed_load_magnitude(&mut item.force_n, dir, v);
        }
        SimLoadKind::Bearing => {
            item.bearing_total_force_n = v;
        }
        SimLoadKind::Pressure | SimLoadKind::Hydrostatic => {
            item.pressure_mpa = v;
        }
        SimLoadKind::Torque => {
            item.torque_nm = v;
        }
        SimLoadKind::Gravity => {
            item.gravity_m_s2 = [0.0, 0.0, -v.abs()];
        }
        SimLoadKind::Centrifugal => {
            item.omega_rad_s = v;
        }
    }
}

fn format_active_load_magnitude(
    kind: SimLoadKind,
    dir: SimLoadDirection,
    f: [f64; 3],
    pressure_mpa: f64,
    torque_nm: f64,
    item: Option<&SimLoadItem>,
) -> String {
    let mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
    match kind {
        SimLoadKind::DistributedForce | SimLoadKind::PointForce | SimLoadKind::RemoteForce => {
            match dir {
                SimLoadDirection::GlobalNegZ | SimLoadDirection::GlobalPosZ => {
                    format!("{:.1}", f[2])
                }
                SimLoadDirection::GlobalNegX | SimLoadDirection::GlobalPosX => {
                    format!("{:.1}", f[0])
                }
                SimLoadDirection::GlobalNegY | SimLoadDirection::GlobalPosY => {
                    format!("{:.1}", f[1])
                }
                SimLoadDirection::NormalToFace | SimLoadDirection::CustomVector => {
                    format!("{mag:.1}")
                }
            }
        }
        SimLoadKind::Bearing => format!("{:.1}", item.map_or(mag, |l| l.bearing_total_force_n)),
        SimLoadKind::Pressure | SimLoadKind::Hydrostatic => format!("{pressure_mpa:.2}"),
        SimLoadKind::Torque => format!("{torque_nm:.1}"),
        SimLoadKind::Gravity => {
            let g = item.map_or([0.0, 0.0, -9.806_65], |l| l.gravity_m_s2);
            let gm = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            format!("{gm:.2}")
        }
        SimLoadKind::Centrifugal => {
            format!("{:.1}", item.map_or(0.0, |l| l.omega_rad_s))
        }
    }
}

fn apply_directed_load_magnitude(force_n: &mut [f64; 3], dir: SimLoadDirection, value: f64) {
    match dir {
        SimLoadDirection::GlobalNegZ | SimLoadDirection::GlobalPosZ => {
            *force_n = [0.0, 0.0, value];
        }
        SimLoadDirection::GlobalNegX | SimLoadDirection::GlobalPosX => {
            *force_n = [value, 0.0, 0.0];
        }
        SimLoadDirection::GlobalNegY | SimLoadDirection::GlobalPosY => {
            *force_n = [0.0, value, 0.0];
        }
        SimLoadDirection::NormalToFace | SimLoadDirection::CustomVector => {
            let cur_mag =
                (force_n[0] * force_n[0] + force_n[1] * force_n[1] + force_n[2] * force_n[2])
                    .sqrt();
            if cur_mag > 1e-6 {
                let s = value.abs() / cur_mag;
                *force_n = [force_n[0] * s, force_n[1] * s, force_n[2] * s];
            } else {
                *force_n = [0.0, 0.0, value];
            }
        }
    }
}

fn ensure_support_at_mut(app: &mut StudioState, target_idx: usize) -> &mut SimSupportItem {
    if !app.sim_setup.supports.is_empty() {
        app.sim_setup.active_support_idx = target_idx.min(app.sim_setup.supports.len() - 1);
    }
    let item = ensure_active_support_mut(app);
    let id = item.id;
    app.sim_setup.expanded_support_id = Some(id);
    app.sim_setup.expanded_load_id = None;
    let idx = app
        .sim_setup
        .active_support_idx
        .min(app.sim_setup.supports.len() - 1);
    &mut app.sim_setup.supports[idx]
}

fn ensure_load_at_mut(app: &mut StudioState, target_idx: usize) -> &mut SimLoadItem {
    if !app.sim_setup.loads.is_empty() {
        app.sim_setup.active_load_idx = target_idx.min(app.sim_setup.loads.len() - 1);
    }
    let item = ensure_active_load_mut(app);
    let id = item.id;
    app.sim_setup.expanded_load_id = Some(id);
    app.sim_setup.expanded_support_id = None;
    let idx = app
        .sim_setup
        .active_load_idx
        .min(app.sim_setup.loads.len() - 1);
    &mut app.sim_setup.loads[idx]
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_sim_support_detail_fields(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: LiveMountedNodes,
    support_kind_options: Vec<SelectOption>,
    active_sim_collector: Option<SimCollectorTarget>,
    sim_setup: &SimSetupState,
    sup_idx: usize,
    sup_opt: Option<&SimSupportItem>,
) -> Element {
    let sup_kind = sup_opt.map_or(SimSupportKind::Fixed, |s| s.kind);
    let sup_face =
        sup_opt.map_or_else(|| sim_setup.fixed_set.clone(), |s| s.target.primary_label());
    let sup_owned = sup_opt.cloned();
    rsx! {
        div { class: "field-row",
            span { class: "field-label", "Support Type" }
            PopoverSelect {
                id: "sim.support.kind".to_owned(),
                label: String::new(),
                options: support_kind_options,
                selected: sup_kind.label().to_owned(),
                compact: true,
                preferred_width: Some(220.0),
                on_select: move |label: String| {
                    if let Some(kind) = SimSupportKind::ALL
                        .into_iter()
                        .find(|k| k.label() == label)
                    {
                        let mut app = state.write();
                        let item = ensure_support_at_mut(&mut app, sup_idx);
                        item.kind = kind;
                        commit_sim_item_edit(&mut app, &bridge);
                    }
                },
            }
        }
        div {
            id: "sim.fixed_set",
            "data-semantic-id": "sim.fixed_set",
            class: if active_sim_collector == Some(SimCollectorTarget::Fixed) {
                "collector-row active"
            } else {
                "collector-row"
            },
            onmounted: move |evt| {
                register_mounted_node(
                    mounted_nodes,
                    state,
                    "sim.fixed_set",
                    evt.data(),
                );
            },
            onclick: move |_| {
                let mut app = state.write();
                if !app.sim_setup.supports.is_empty() {
                    let idx = sup_idx.min(app.sim_setup.supports.len() - 1);
                    app.sim_setup.active_support_idx = idx;
                    app.sim_setup.expanded_support_id = Some(app.sim_setup.supports[idx].id);
                    app.sim_setup.expanded_load_id = None;
                }
                if app.active_sim_collector == Some(SimCollectorTarget::Fixed) {
                    app.active_sim_collector = None;
                } else {
                    app.active_sim_collector = Some(SimCollectorTarget::Fixed);
                    app.toast = Some((
                        false,
                        "Click a 3D face in the viewport to assign Support".to_string(),
                    ));
                }
            },
            span { class: "field-label", "Fixed Set" }
            div { class: "collector-chips",
                if sup_face.trim().is_empty() {
                    span {
                        class: "collector-placeholder",
                        "Click face in viewport..."
                    }
                } else {
                    span { class: "collector-chip",
                        span { "{sup_face}" }
                        button {
                            class: "collector-chip-remove",
                            title: "Clear Support Target",
                            onclick: move |evt| {
                                evt.stop_propagation();
                                let mut app = state.write();
                                app.sim_setup.reconcile_legacy_sync();
                                if app.sim_setup.supports.is_empty() {
                                    app.sim_setup.fixed_set.clear();
                                } else {
                                    let idx = sup_idx.min(app.sim_setup.supports.len() - 1);
                                    app.sim_setup.active_support_idx = idx;
                                    app.sim_setup.supports[idx]
                                        .target
                                        .set_primary_face(String::new());
                                    app.sim_setup.sync_items_to_legacy();
                                }
                                app.update_sim_overlay_arrows();
                                app.bump_sketch_revision();
                                sync_bridge(&bridge.read(), &app);
                            },
                            "×"
                        }
                    }
                }
            }
        }
        if let Some(ref sup) = sup_owned {
            match sup.kind {
                SimSupportKind::Pin => rsx! {
                    div { class: "checkbox-group",
                        for (dof_idx, dof_lbl, checked) in [
                            (0_usize, "Radial", sup.radial_fixed),
                            (1_usize, "Axial", sup.axial_fixed),
                            (2_usize, "Tangential", sup.tangential_fixed),
                        ] {
                            button {
                                key: "pin-dof-{sup_idx}-{dof_idx}",
                                class: "checkbox-row",
                                onclick: move |_| {
                                    let mut app = state.write();
                                    let item = ensure_support_at_mut(&mut app, sup_idx);
                                    match dof_idx {
                                        0 => item.radial_fixed = !item.radial_fixed,
                                        1 => item.axial_fixed = !item.axial_fixed,
                                        _ => item.tangential_fixed = !item.tangential_fixed,
                                    }
                                    commit_sim_item_edit(&mut app, &bridge);
                                },
                                span {
                                    class: if checked { "checkbox-box checked" } else { "checkbox-box" },
                                    if checked { "✓" }
                                }
                                span { class: "checkbox-label", "{dof_lbl}" }
                            }
                        }
                    }
                },
                SimSupportKind::PrescribedDisplacement => rsx! {
                    div { class: "checkbox-group",
                        for (axis_i, axis_lbl) in [(0_usize, "Fix X"), (1_usize, "Fix Y"), (2_usize, "Fix Z")] {
                            {
                                let checked = sup.fix_xyz[axis_i];
                                rsx! {
                                    button {
                                        key: "pdisp-fix-{sup_idx}-{axis_i}",
                                        class: "checkbox-row",
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            let item = ensure_support_at_mut(&mut app, sup_idx);
                                            item.fix_xyz[axis_i] = !item.fix_xyz[axis_i];
                                            commit_sim_item_edit(&mut app, &bridge);
                                        },
                                        span {
                                            class: if checked { "checkbox-box checked" } else { "checkbox-box" },
                                            if checked { "✓" }
                                        }
                                        span { class: "checkbox-label", "{axis_lbl}" }
                                    }
                                }
                            }
                        }
                    }
                    for (axis_i, axis_lbl) in [(0_usize, "dx"), (1_usize, "dy"), (2_usize, "dz")] {
                        UnitExprInput {
                            key: "pdisp-val-{sup_idx}-{axis_i}",
                            label: axis_lbl.to_owned(),
                            value: format!("{:.3}", sup.disp_mm[axis_i]),
                            unit: "mm".to_owned(),
                            on_input: move |raw: String| {
                                let mut app = state.write();
                                if let Ok(v) = app.eval_inline_expr(
                                    &raw,
                                    Some(Dimension::LENGTH),
                                    Unit::Mm,
                                ) {
                                    let item = ensure_support_at_mut(&mut app, sup_idx);
                                    item.disp_mm[axis_i] = v;
                                    commit_sim_item_edit(&mut app, &bridge);
                                }
                            },
                        }
                    }
                },
                SimSupportKind::ElasticWinkler => rsx! {
                    UnitExprInput {
                        key: "winkler-kn-{sup_idx}",
                        label: "k_n".to_owned(),
                        value: format!("{:.2}", sup.k_n_n_mm3),
                        unit: "N/mm³".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(
                                &raw,
                                Some(Dimension::DIMENSIONLESS),
                                Unit::Dimensionless,
                            ) && v >= 0.0
                            {
                                let item = ensure_support_at_mut(&mut app, sup_idx);
                                item.k_n_n_mm3 = v;
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                    UnitExprInput {
                        label: "k_t".to_owned(),
                        value: format!("{:.2}", sup.k_t_n_mm3),
                        unit: "N/mm³".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(
                                &raw,
                                Some(Dimension::DIMENSIONLESS),
                                Unit::Dimensionless,
                            ) && v >= 0.0
                            {
                                let item = ensure_support_at_mut(&mut app, sup_idx);
                                item.k_t_n_mm3 = v;
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                },
                _ => rsx! {},
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_sim_load_detail_fields(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: LiveMountedNodes,
    load_kind_options: Vec<SelectOption>,
    load_target_options: Vec<SelectOption>,
    load_dir_options: Vec<SelectOption>,
    active_sim_collector: Option<SimCollectorTarget>,
    sim_setup: &SimSetupState,
    ld_idx: usize,
    ld_opt: Option<&SimLoadItem>,
) -> Element {
    let ld_kind = ld_opt.map_or(sim_setup.load_kind, |l| l.kind);
    let ld_dir = ld_opt.map_or(sim_setup.load_direction, |l| l.direction);
    let ld_force = ld_opt.map_or(sim_setup.load_force_n, |l| l.force_n);
    let ld_press = ld_opt.map_or(sim_setup.load_pressure_mpa, |l| l.pressure_mpa);
    let ld_torque = ld_opt.map_or(sim_setup.load_torque_nm, |l| l.torque_nm);
    let ld_target = ld_opt.map_or_else(
        || {
            SimTargetRegion::Faces(if sim_setup.load_set.trim().is_empty() {
                Vec::new()
            } else {
                vec![sim_setup.load_set.clone()]
            })
        },
        |l| l.target.clone(),
    );
    let ld_face = ld_target.primary_label();
    let ld_target_label = sim_target_kind_label(&ld_target);
    let show_load_collector = matches!(
        ld_target,
        SimTargetRegion::Faces(_)
            | SimTargetRegion::CircularPatch { .. }
            | SimTargetRegion::RectPatch { .. }
    );
    let load_dir_enabled = matches!(
        ld_kind,
        SimLoadKind::DistributedForce | SimLoadKind::PointForce | SimLoadKind::RemoteForce
    );
    let load_mag_value =
        format_active_load_magnitude(ld_kind, ld_dir, ld_force, ld_press, ld_torque, ld_opt);
    let ld_owned = ld_opt.cloned();
    rsx! {
        div { class: "field-row",
            span { class: "field-label", "Load Type" }
            PopoverSelect {
                id: "sim.load_kind".to_owned(),
                label: String::new(),
                options: load_kind_options,
                selected: ld_kind.label().to_owned(),
                compact: true,
                preferred_width: Some(220.0),
                on_select: move |label: String| {
                    if let Some(kind) = SimLoadKind::ALL
                        .into_iter()
                        .find(|k| k.label() == label)
                    {
                        let mut app = state.write();
                        let item = ensure_load_at_mut(&mut app, ld_idx);
                        item.kind = kind;
                        if matches!(kind, SimLoadKind::Gravity | SimLoadKind::Centrifugal) {
                            item.target = SimTargetRegion::AllBodies;
                        }
                        commit_sim_item_edit(&mut app, &bridge);
                    }
                },
            }
        }
        div { class: "field-row",
            span { class: "field-label", "Target Region" }
            PopoverSelect {
                id: "sim.load_target_kind".to_owned(),
                label: String::new(),
                options: load_target_options,
                selected: ld_target_label.to_owned(),
                compact: true,
                preferred_width: Some(220.0),
                on_select: move |label: String| {
                    let mut app = state.write();
                    let (fallback_face, default_center) = default_load_face_and_center(&app);
                    let item = ensure_load_at_mut(&mut app, ld_idx);
                    let cur_face = item.target.primary_label();
                    let host_face = if cur_face.trim().is_empty()
                        || cur_face == "All Bodies"
                        || cur_face.starts_with("Point (")
                    {
                        fallback_face
                    } else {
                        cur_face
                    };
                    item.target = match label.as_str() {
                        "Circular Patch (ØD)" => SimTargetRegion::CircularPatch {
                            face: host_face,
                            center_mm: default_center,
                            diameter_mm: 10.0,
                        },
                        "Rect Patch (W×H)" => SimTargetRegion::RectPatch {
                            face: host_face,
                            center_mm: default_center,
                            width_mm: 12.0,
                            height_mm: 8.0,
                            tangent_u: [1.0, 0.0, 0.0],
                        },
                        "Point [x,y,z]" => SimTargetRegion::Point {
                            pos_mm: default_center,
                        },
                        "All Bodies" => SimTargetRegion::AllBodies,
                        _ => SimTargetRegion::Faces(if host_face.is_empty() {
                            Vec::new()
                        } else {
                            vec![host_face]
                        }),
                    };
                    commit_sim_item_edit(&mut app, &bridge);
                },
            }
        }
        if show_load_collector {
            div {
                id: "sim.load_set",
                "data-semantic-id": "sim.load_set",
                class: if active_sim_collector == Some(SimCollectorTarget::Load) {
                    "collector-row active"
                } else {
                    "collector-row"
                },
                onmounted: move |evt| {
                    register_mounted_node(
                        mounted_nodes,
                        state,
                        "sim.load_set",
                        evt.data(),
                    );
                },
                onclick: move |_| {
                    let mut app = state.write();
                    if !app.sim_setup.loads.is_empty() {
                        let idx = ld_idx.min(app.sim_setup.loads.len() - 1);
                        app.sim_setup.active_load_idx = idx;
                        app.sim_setup.expanded_load_id = Some(app.sim_setup.loads[idx].id);
                        app.sim_setup.expanded_support_id = None;
                    }
                    if app.active_sim_collector == Some(SimCollectorTarget::Load) {
                        app.active_sim_collector = None;
                    } else {
                        app.active_sim_collector = Some(SimCollectorTarget::Load);
                        app.toast = Some((
                            false,
                            "Click a 3D face in the viewport to assign Structural Load"
                                .to_string(),
                        ));
                    }
                },
                span { class: "field-label", "Load Set" }
                div { class: "collector-chips",
                    if ld_face.trim().is_empty() {
                        span {
                            class: "collector-placeholder",
                            "Click face in viewport..."
                        }
                    } else {
                        span { class: "collector-chip",
                            span { "{ld_face}" }
                            button {
                                class: "collector-chip-remove",
                                title: "Clear Load Target",
                                onclick: move |evt| {
                                    evt.stop_propagation();
                                    let mut app = state.write();
                                    app.sim_setup.reconcile_legacy_sync();
                                    if app.sim_setup.loads.is_empty() {
                                        app.sim_setup.load_set.clear();
                                    } else {
                                        let idx = ld_idx.min(app.sim_setup.loads.len() - 1);
                                        app.sim_setup.active_load_idx = idx;
                                        app.sim_setup.loads[idx]
                                            .target
                                            .set_primary_face(String::new());
                                        app.sim_setup.sync_items_to_legacy();
                                    }
                                    app.update_sim_overlay_arrows();
                                    app.bump_sketch_revision();
                                    sync_bridge(&bridge.read(), &app);
                                },
                                "×"
                            }
                        }
                    }
                }
            }
        }
        match &ld_target {
            SimTargetRegion::CircularPatch {
                center_mm,
                diameter_mm,
                ..
            } => rsx! {
                UnitExprInput {
                    key: "patch-diam-{ld_idx}",
                    label: "Patch ØD".to_owned(),
                    value: format!("{diameter_mm:.1}"),
                    unit: "mm".to_owned(),
                    on_input: move |raw: String| {
                        let mut app = state.write();
                        if let Ok(v) = app.eval_inline_expr(
                            &raw,
                            Some(Dimension::LENGTH),
                            Unit::Mm,
                        ) && v > 0.0
                        {
                            let item = ensure_load_at_mut(&mut app, ld_idx);
                            if let SimTargetRegion::CircularPatch {
                                ref mut diameter_mm,
                                ..
                            } = item.target
                            {
                                *diameter_mm = v;
                            }
                            commit_sim_item_edit(&mut app, &bridge);
                        }
                    },
                }
                for (c_idx, c_lbl) in [(0_usize, "Center X"), (1_usize, "Center Y"), (2_usize, "Center Z")] {
                    UnitExprInput {
                        key: "patch-c-{ld_idx}-{c_idx}",
                        label: c_lbl.to_owned(),
                        value: format!("{:.1}", center_mm[c_idx]),
                        unit: "mm".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(
                                &raw,
                                Some(Dimension::LENGTH),
                                Unit::Mm,
                            ) {
                                let item = ensure_load_at_mut(&mut app, ld_idx);
                                if let SimTargetRegion::CircularPatch {
                                    ref mut center_mm,
                                    ..
                                } = item.target
                                {
                                    center_mm[c_idx] = v;
                                }
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                }
            },
            SimTargetRegion::RectPatch {
                center_mm,
                width_mm,
                height_mm,
                ..
            } => rsx! {
                UnitExprInput {
                    key: "rpatch-w-{ld_idx}",
                    label: "Width W".to_owned(),
                    value: format!("{width_mm:.1}"),
                    unit: "mm".to_owned(),
                    on_input: move |raw: String| {
                        let mut app = state.write();
                        if let Ok(v) = app.eval_inline_expr(
                            &raw,
                            Some(Dimension::LENGTH),
                            Unit::Mm,
                        ) && v > 0.0
                        {
                            let item = ensure_load_at_mut(&mut app, ld_idx);
                            if let SimTargetRegion::RectPatch {
                                ref mut width_mm,
                                ..
                            } = item.target
                            {
                                *width_mm = v;
                            }
                            commit_sim_item_edit(&mut app, &bridge);
                        }
                    },
                }
                UnitExprInput {
                    label: "Height H".to_owned(),
                    value: format!("{height_mm:.1}"),
                    unit: "mm".to_owned(),
                    on_input: move |raw: String| {
                        let mut app = state.write();
                        if let Ok(v) = app.eval_inline_expr(
                            &raw,
                            Some(Dimension::LENGTH),
                            Unit::Mm,
                        ) && v > 0.0
                        {
                            let item = ensure_load_at_mut(&mut app, ld_idx);
                            if let SimTargetRegion::RectPatch {
                                ref mut height_mm,
                                ..
                            } = item.target
                            {
                                *height_mm = v;
                            }
                            commit_sim_item_edit(&mut app, &bridge);
                        }
                    },
                }
                for (c_idx, c_lbl) in [(0_usize, "Center X"), (1_usize, "Center Y"), (2_usize, "Center Z")] {
                    UnitExprInput {
                        key: "rpatch-c-{ld_idx}-{c_idx}",
                        label: c_lbl.to_owned(),
                        value: format!("{:.1}", center_mm[c_idx]),
                        unit: "mm".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(
                                &raw,
                                Some(Dimension::LENGTH),
                                Unit::Mm,
                            ) {
                                let item = ensure_load_at_mut(&mut app, ld_idx);
                                if let SimTargetRegion::RectPatch {
                                    ref mut center_mm,
                                    ..
                                } = item.target
                                {
                                    center_mm[c_idx] = v;
                                }
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                }
            },
            SimTargetRegion::Point { pos_mm } => rsx! {
                for (c_idx, c_lbl) in [(0_usize, "Point X"), (1_usize, "Point Y"), (2_usize, "Point Z")] {
                    UnitExprInput {
                        key: "pt-pos-{ld_idx}-{c_idx}",
                        label: c_lbl.to_owned(),
                        value: format!("{:.1}", pos_mm[c_idx]),
                        unit: "mm".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(
                                &raw,
                                Some(Dimension::LENGTH),
                                Unit::Mm,
                            ) {
                                let item = ensure_load_at_mut(&mut app, ld_idx);
                                if let SimTargetRegion::Point { ref mut pos_mm } = item.target {
                                    pos_mm[c_idx] = v;
                                }
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                }
            },
            _ => rsx! {},
        }
        div { class: "field-row",
            span { class: "field-label", "Direction" }
            PopoverSelect {
                id: "sim.load_direction".to_owned(),
                label: String::new(),
                options: load_dir_options,
                selected: if load_dir_enabled {
                    ld_dir.label().to_owned()
                } else {
                    SimLoadDirection::NormalToFace.label().to_owned()
                },
                disabled: !load_dir_enabled,
                compact: true,
                preferred_width: Some(220.0),
                on_select: move |label: String| {
                    if let Some(dir) = SimLoadDirection::ALL
                        .into_iter()
                        .find(|d| d.label() == label)
                    {
                        let mut app = state.write();
                        let item = ensure_load_at_mut(&mut app, ld_idx);
                        let f = item.force_n;
                        let mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2])
                            .sqrt()
                            .max(1.0);
                        item.direction = dir;
                        if let Some(u) = dir.cardinal_unit() {
                            item.force_n = [u[0] * mag, u[1] * mag, u[2] * mag];
                        }
                        commit_sim_item_edit(&mut app, &bridge);
                    }
                },
            }
        }
        if load_dir_enabled && ld_dir == SimLoadDirection::CustomVector {
            UnitExprInput {
                key: "load-fx-{ld_idx}",
                label: "Fx".to_owned(),
                value: format!("{:.1}", ld_force[0]),
                unit: "N".to_owned(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_expr(
                        &raw,
                        Some(Dimension::FORCE),
                        Unit::Newton,
                    ) {
                        let item = ensure_load_at_mut(&mut app, ld_idx);
                        item.force_n[0] = v;
                        commit_sim_item_edit(&mut app, &bridge);
                    }
                },
            }
            UnitExprInput {
                label: "Fy".to_owned(),
                value: format!("{:.1}", ld_force[1]),
                unit: "N".to_owned(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_expr(
                        &raw,
                        Some(Dimension::FORCE),
                        Unit::Newton,
                    ) {
                        let item = ensure_load_at_mut(&mut app, ld_idx);
                        item.force_n[1] = v;
                        commit_sim_item_edit(&mut app, &bridge);
                    }
                },
            }
            UnitExprInput {
                id: Some("sim.force_fz".to_owned()),
                label: "Fz".to_owned(),
                value: format!("{:.1}", ld_force[2]),
                unit: "N".to_owned(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_expr(
                        &raw,
                        Some(Dimension::FORCE),
                        Unit::Newton,
                    ) {
                        let item = ensure_load_at_mut(&mut app, ld_idx);
                        item.force_n[2] = v;
                        commit_sim_item_edit(&mut app, &bridge);
                    }
                },
            }
        } else {
            UnitExprInput {
                id: Some("sim.force_fz".to_owned()),
                key: "load-mag-{ld_idx}",
                label: ld_kind.field_label().to_owned(),
                value: load_mag_value,
                unit: ld_kind.unit_label().to_owned(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    let (dim, unit) = sim_load_mag_dim_unit(ld_kind);
                    if let Ok(v) = app.eval_inline_expr(&raw, dim, unit) {
                        let item = ensure_load_at_mut(&mut app, ld_idx);
                        apply_active_load_scalar(item, v);
                        commit_sim_item_edit(&mut app, &bridge);
                    }
                },
                on_commit: move |raw: String| {
                    let mut app = state.write();
                    let (dim, unit) = sim_load_mag_dim_unit(ld_kind);
                    match app.eval_inline_expr(&raw, dim, unit) {
                        Ok(v) => {
                            let item = ensure_load_at_mut(&mut app, ld_idx);
                            apply_active_load_scalar(item, v);
                            commit_sim_item_edit(&mut app, &bridge);
                        }
                        Err(err) => {
                            app.toast = Some((true, format!("{err}")));
                        }
                    }
                },
            }
        }
        if let Some(ref ld) = ld_owned {
            match ld.kind {
                SimLoadKind::Hydrostatic => rsx! {
                    UnitExprInput {
                        key: "hydro-rho-{ld_idx}",
                        label: "Density ρ".to_owned(),
                        value: format!("{:.0}", ld.fluid_density_kg_m3),
                        unit: "kg/m³".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(
                                &raw,
                                Some(Dimension::DIMENSIONLESS),
                                Unit::Dimensionless,
                            ) && v >= 0.0
                            {
                                let item = ensure_load_at_mut(&mut app, ld_idx);
                                item.fluid_density_kg_m3 = v;
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                    div { class: "checkbox-group",
                        button {
                            class: "checkbox-row",
                            onclick: move |_| {
                                let mut app = state.write();
                                let item = ensure_load_at_mut(&mut app, ld_idx);
                                item.compressive_only = !item.compressive_only;
                                commit_sim_item_edit(&mut app, &bridge);
                            },
                            span {
                                class: if ld.compressive_only { "checkbox-box checked" } else { "checkbox-box" },
                                if ld.compressive_only { "✓" }
                            }
                            span { class: "checkbox-label", "Compressive Only" }
                        }
                    }
                },
                SimLoadKind::Bearing => rsx! {
                    PopoverSelect {
                        id: "sim.bearing_profile".to_owned(),
                        label: "Profile".to_owned(),
                        options: vec![
                            SelectOption::new("Cosine", "Cosine"),
                            SelectOption::new("Parabolic", "Parabolic"),
                        ],
                        selected: match ld.bearing_profile {
                            BearingProfile::Parabolic => "Parabolic".to_owned(),
                            _ => "Cosine".to_owned(),
                        },
                        compact: true,
                        preferred_width: Some(220.0),
                        on_select: move |lbl: String| {
                            let mut app = state.write();
                            let item = ensure_load_at_mut(&mut app, ld_idx);
                            item.bearing_profile = if lbl == "Parabolic" {
                                BearingProfile::Parabolic
                            } else {
                                BearingProfile::Cosine
                            };
                            commit_sim_item_edit(&mut app, &bridge);
                        },
                    }
                },
                SimLoadKind::Torque => rsx! {
                    PopoverSelect {
                        id: "sim.torque_coupling".to_owned(),
                        label: "Coupling".to_owned(),
                        options: vec![
                            SelectOption::new("Consistent Couple", "Consistent Couple"),
                            SelectOption::new("Rigid RBE2", "Rigid RBE2"),
                            SelectOption::new("Distributing RBE3", "Distributing RBE3"),
                        ],
                        selected: match ld.torque_coupling {
                            TorqueCoupling::ConsistentCouple => "Consistent Couple".to_owned(),
                            TorqueCoupling::RigidRbe2 => "Rigid RBE2".to_owned(),
                            TorqueCoupling::DistributingRbe3 => "Distributing RBE3".to_owned(),
                        },
                        compact: true,
                        preferred_width: Some(220.0),
                        on_select: move |lbl: String| {
                            let mut app = state.write();
                            let item = ensure_load_at_mut(&mut app, ld_idx);
                            item.torque_coupling = match lbl.as_str() {
                                "Rigid RBE2" => TorqueCoupling::RigidRbe2,
                                "Distributing RBE3" => TorqueCoupling::DistributingRbe3,
                                _ => TorqueCoupling::ConsistentCouple,
                            };
                            commit_sim_item_edit(&mut app, &bridge);
                        },
                    }
                },
                SimLoadKind::RemoteForce => rsx! {
                    for (idx_m, m_lbl) in [(0_usize, "Mx"), (1_usize, "My"), (2_usize, "Mz")] {
                        UnitExprInput {
                            key: "remote-m-{ld_idx}-{idx_m}",
                            label: m_lbl.to_owned(),
                            value: format!("{:.1}", ld.remote_moment_nm[idx_m]),
                            unit: "N·m".to_owned(),
                            on_input: move |raw: String| {
                                let mut app = state.write();
                                if let Ok(v) = app.eval_inline_expr(
                                    &raw,
                                    Some(Dimension::DIMENSIONLESS),
                                    Unit::Dimensionless,
                                ) {
                                    let item = ensure_load_at_mut(&mut app, ld_idx);
                                    item.remote_moment_nm[idx_m] = v;
                                    commit_sim_item_edit(&mut app, &bridge);
                                }
                            },
                        }
                    }
                    for (idx_r, r_lbl) in [(0_usize, "Ref X"), (1_usize, "Ref Y"), (2_usize, "Ref Z")] {
                        UnitExprInput {
                            key: "remote-ref-{ld_idx}-{idx_r}",
                            label: r_lbl.to_owned(),
                            value: format!("{:.1}", ld.ref_point_mm[idx_r]),
                            unit: "mm".to_owned(),
                            on_input: move |raw: String| {
                                let mut app = state.write();
                                if let Ok(v) = app.eval_inline_expr(
                                    &raw,
                                    Some(Dimension::LENGTH),
                                    Unit::Mm,
                                ) {
                                    let item = ensure_load_at_mut(&mut app, ld_idx);
                                    item.ref_point_mm[idx_r] = v;
                                    commit_sim_item_edit(&mut app, &bridge);
                                }
                            },
                        }
                    }
                },
                SimLoadKind::Centrifugal => rsx! {
                    UnitExprInput {
                        key: "cent-alpha-{ld_idx}",
                        label: "Alpha α".to_owned(),
                        value: format!("{:.1}", ld.alpha_rad_s2),
                        unit: "rad/s²".to_owned(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(
                                &raw,
                                Some(Dimension::DIMENSIONLESS),
                                Unit::Dimensionless,
                            ) {
                                let item = ensure_load_at_mut(&mut app, ld_idx);
                                item.alpha_rad_s2 = v;
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                },
                _ => rsx! {},
            }
        }
    }
}
