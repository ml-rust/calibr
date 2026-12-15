use calibr::model::{Dimension, Unit};
use calibr::sim::ContactStatus;
use dioxus_native::prelude::*;

use crate::components::design_study_panel::DesignStudyPanel;
use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::components::widgets::{NumericSlider, PopoverSelect, SelectOption, UnitExprInput};
use crate::state::{
    SimBoltPreloadItem, SimBrowserSelection, SimCollectorTarget, SimContactItem, SimContactMode,
    SimLoadItem, SimSetupState, SimStudyKind, SimSupportItem, SimThermalBcItem, SimThermalBcKind,
    StudioState,
};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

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
            div { class: "inspector-flat-section",
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Min Temp" }
                    span { class: "field-value mono", "{tmin:.1} °C" }
                }
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Max Temp" }
                    span { class: "field-value mono", "{tmax:.1} °C" }
                }
            }
        }
        if let (Some(c0), Some(c1)) = (sim_setup.simp_initial_compliance, sim_setup.simp_final_compliance) {
            div { class: "inspector-flat-section",
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Initial C" }
                    span { class: "field-value mono", "{c0:.2} N·mm" }
                }
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Final C" }
                    span { class: "field-value mono", "{c1:.2} N·mm" }
                }
                if let Some(iters) = sim_setup.simp_iterations {
                    div { class: "inspector-flat-row readout-row",
                        span { class: "field-label", "SIMP Iters" }
                        span { class: "field-value mono", "{iters}" }
                    }
                }
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Retained" }
                    span { class: "field-value mono", "{retained_cnt} / {sim_setup.simp_densities.len()}" }
                }
            }
        }
        if sim_setup.contact_converged.is_some() || !sim_setup.contact_pair_results.is_empty() {
            div { class: "inspector-flat-section",
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Contact" }
                    span { class: "field-value mono", "{stick_cnt} Stick · {slip_cnt} Slip · {sep_cnt} Sep" }
                }
                if let Some(iters) = sim_setup.contact_iterations {
                    div { class: "inspector-flat-row readout-row",
                        span { class: "field-label", "Active-Set" }
                        span { class: "field-value mono", "{iters} iters" }
                    }
                }
            }
        }
        if !sim_setup.bolt_final_axial_force_n.is_empty() {
            div { class: "inspector-flat-section",
                if let Some(f_bolt) = sim_setup.bolt_final_axial_force_n.first() {
                    div { class: "inspector-flat-row readout-row",
                        span { class: "field-label", "Bolt Force" }
                        span { class: "field-value mono", "{f_bolt:.0} N" }
                    }
                }
                if let Some(closure) = sim_setup.bolt_closure_mm.first() {
                    div { class: "inspector-flat-row readout-row",
                        span { class: "field-label", "Closure δ_p" }
                        span { class: "field-value mono", "{closure:.4} mm" }
                    }
                }
                if let Some(sep) = sim_setup.flange_separated {
                    div { class: "inspector-flat-row readout-row",
                        span { class: "field-label", "Flange" }
                        span { class: "field-value mono", if sep { "Separated" } else { "Clamped" } }
                    }
                }
            }
        }
        if let Some(max_ep) = sim_setup.max_plastic_strain {
            div { class: "inspector-flat-section",
                div { class: "inspector-flat-row readout-row",
                    span { class: "field-label", "Max Plastic εp" }
                    span { class: "field-value mono", "{max_ep:.5}" }
                }
                if let Some(conv) = sim_setup.elastoplastic_converged {
                    div { class: "inspector-flat-row readout-row",
                        span { class: "field-label", "NR Status" }
                        span { class: "field-value mono", if conv { "Converged" } else { "Unconverged" } }
                    }
                }
            }
        }
    }
}

fn section_flat_head(title: &'static str) -> Element {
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

fn section_flat_row_class() -> Option<String> {
    Some("inspector-flat-row field-row".to_owned())
}

fn section_flat_readout(label: &'static str, value: String, mono: bool) -> Element {
    let val_cls = if mono {
        "field-value mono"
    } else {
        "field-value"
    };
    let val_style = if mono {
        ""
    } else {
        "font-family: var(--font-sans); color: var(--text-primary);"
    };
    rsx! {
        div { class: "inspector-flat-row readout-row",
            span { class: "field-label", "{label}" }
            span { class: "{val_cls}", style: "{val_style}", "{value}" }
        }
    }
}

fn ensure_thermal_bc_at(app: &mut StudioState, target_idx: usize) -> &mut SimThermalBcItem {
    if app.sim_setup.thermal_bcs.is_empty() {
        let id = app.sim_setup.next_thermal_bc_id();
        app.sim_setup.thermal_bcs.push(SimThermalBcItem {
            id,
            name: format!("Thermal BC {id}"),
            ..SimThermalBcItem::default()
        });
        app.sim_setup.active_thermal_bc_idx = 0;
    }
    let idx = target_idx.min(app.sim_setup.thermal_bcs.len() - 1);
    app.sim_setup.active_thermal_bc_idx = idx;
    &mut app.sim_setup.thermal_bcs[idx]
}

fn ensure_contact_at(app: &mut StudioState, target_idx: usize) -> &mut SimContactItem {
    if app.sim_setup.contacts.is_empty() {
        let id = app.sim_setup.next_contact_id();
        app.sim_setup.contacts.push(SimContactItem {
            id,
            name: format!("Contact {id}"),
            ..SimContactItem::default()
        });
        app.sim_setup.active_contact_idx = 0;
    }
    let idx = target_idx.min(app.sim_setup.contacts.len() - 1);
    app.sim_setup.active_contact_idx = idx;
    &mut app.sim_setup.contacts[idx]
}

fn ensure_bolt_at(app: &mut StudioState, target_idx: usize) -> &mut SimBoltPreloadItem {
    if app.sim_setup.bolt_preloads.is_empty() {
        let id = app.sim_setup.next_bolt_id();
        app.sim_setup.bolt_preloads.push(SimBoltPreloadItem {
            id,
            name: format!("Bolt {id}"),
            ..SimBoltPreloadItem::default()
        });
        app.sim_setup.active_bolt_idx = 0;
    }
    let idx = target_idx.min(app.sim_setup.bolt_preloads.len() - 1);
    app.sim_setup.active_bolt_idx = idx;
    &mut app.sim_setup.bolt_preloads[idx]
}

/// Renders the dedicated flat single-object inspector for `SimBrowserSelection::ThermalBc(idx)`.
pub(super) fn render_thermal_bc_inspector(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: LiveMountedNodes,
    sim_setup: &SimSetupState,
    active_sim_collector: Option<SimCollectorTarget>,
    idx: usize,
) -> Element {
    let tbc_idx = if sim_setup.thermal_bcs.is_empty() {
        0
    } else {
        idx.min(sim_setup.thermal_bcs.len() - 1)
    };
    let Some(tbc) = sim_setup.thermal_bcs.get(tbc_idx).cloned() else {
        return rsx! {
            div { class: "inspector-flat-section", style: "border-top: none;",
                {section_flat_head("Thermal BC")}
                {section_flat_readout("Status", "No thermal boundary condition selected".to_owned(), false)}
                button {
                    id: "sim.thermal.add",
                    "data-semantic-id": "sim.thermal.add",
                    class: "secondary-btn",
                    style: "width: 100%; margin-top: 4px;",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "sim.thermal.add", evt.data());
                    },
                    onclick: move |_| {
                        let mut app = state.write();
                        let id = app.sim_setup.next_thermal_bc_id();
                        app.sim_setup.thermal_bcs.push(SimThermalBcItem {
                            id,
                            name: format!("Thermal BC {id}"),
                            ..SimThermalBcItem::default()
                        });
                        let new_idx = app.sim_setup.thermal_bcs.len() - 1;
                        app.sim_setup.active_thermal_bc_idx = new_idx;
                        app.sim_setup.selected_node = SimBrowserSelection::ThermalBc(new_idx);
                        app.active_sim_collector = Some(SimCollectorTarget::ThermalBc);
                        commit_sim_item_edit(&mut app, &bridge);
                    },
                    "+ Add Thermal BC"
                }
            }
        };
    };

    let kind_options: Vec<SelectOption> = SimThermalBcKind::ALL
        .iter()
        .map(|k| {
            SelectOption::new(k.label(), k.label())
                .with_semantic_id(format!("sim.thermal_bc.{}", k.slug()))
        })
        .collect();
    let face_lbl = tbc.target.primary_label();
    let is_collector_active = active_sim_collector == Some(SimCollectorTarget::ThermalBc);
    let has_face = !face_lbl.trim().is_empty();
    let collector_cls = if is_collector_active || has_face {
        "inspector-flat-row collector-row active"
    } else {
        "inspector-flat-row collector-row"
    };
    let row_cls = section_flat_row_class();

    rsx! {
        div { class: "inspector-flat-section", style: "border-top: none;",
            {section_flat_head("Scope")}
            {section_flat_readout("Status", if tbc.enabled { "Active".to_owned() } else { "Suppressed".to_owned() }, false)}
            div {
                id: "sim.thermal_set",
                "data-semantic-id": "sim.thermal_set",
                class: "{collector_cls}",
                onmounted: move |evt| {
                    register_mounted_node(mounted_nodes, state, "sim.thermal_set", evt.data());
                },
                onclick: move |_| {
                    let mut app = state.write();
                    app.sim_setup.active_thermal_bc_idx = tbc_idx;
                    if app.active_sim_collector == Some(SimCollectorTarget::ThermalBc) {
                        app.active_sim_collector = None;
                    } else {
                        app.active_sim_collector = Some(SimCollectorTarget::ThermalBc);
                        app.toast = Some((false, "Click a 3D face in the viewport to assign Thermal BC".to_owned()));
                    }
                },
                span { class: "field-label", "Selection" }
                div { class: "collector-chips",
                    if !has_face {
                        span { class: "collector-placeholder", style: "flex: 1;", "Click face in viewport..." }
                        span {
                            style: "display: inline-flex; align-items: center; color: var(--text-muted); flex-shrink: 0;",
                            CadIconSvg { icon: CadIcon::Target, size: 14 }
                        }
                    } else {
                        span { class: "collector-chip",
                            span {
                                style: "display: inline-flex; align-items: center; gap: 6px; min-width: 0; overflow: hidden;",
                                CadIconSvg { icon: CadIcon::Face, size: 14 }
                                span { style: "overflow: hidden; text-overflow: ellipsis;", "{face_lbl}" }
                            }
                            button {
                                class: "collector-chip-remove",
                                title: "Clear Thermal BC Face",
                                onclick: move |evt| {
                                    evt.stop_propagation();
                                    let mut app = state.write();
                                    if let Some(item) = app.sim_setup.thermal_bcs.get_mut(tbc_idx) {
                                        item.target.set_primary_face(String::new());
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

        div { class: "inspector-flat-section",
            {section_flat_head("Definition")}
            div { class: "inspector-flat-row field-row",
                span { class: "field-label", "Thermal type" }
                PopoverSelect {
                    id: "sim.thermal.kind".to_owned(),
                    label: String::new(),
                    options: kind_options,
                    selected: tbc.kind.label().to_owned(),
                    compact: true,
                    preferred_width: Some(220.0),
                    on_select: move |label: String| {
                        if let Some(kind) = SimThermalBcKind::ALL.into_iter().find(|k| k.label() == label) {
                            let mut app = state.write();
                            ensure_thermal_bc_at(&mut app, tbc_idx).kind = kind;
                            commit_sim_item_edit(&mut app, &bridge);
                        }
                    },
                }
            }
            match tbc.kind {
                SimThermalBcKind::FixedTemp => rsx! {
                    UnitExprInput {
                        key: "therm-single-temp-{tbc_idx}",
                        id: Some("sim.thermal.temp".to_owned()),
                        label: "Temperature T".to_owned(),
                        value: format!("{:.1}", tbc.temperature_c),
                        unit: "dC".to_owned(),
                        wrapper_class: row_cls.clone(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::TEMPERATURE), Unit::DeltaCelsius) {
                                ensure_thermal_bc_at(&mut app, tbc_idx).temperature_c = v;
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                },
                SimThermalBcKind::HeatFlux => rsx! {
                    UnitExprInput {
                        key: "therm-single-flux-{tbc_idx}",
                        id: Some("sim.thermal.flux".to_owned()),
                        label: "Heat Flux".to_owned(),
                        value: format!("{:.0}", tbc.heat_flux_w_m2),
                        unit: "W/m²".to_owned(),
                        wrapper_class: row_cls.clone(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless) {
                                ensure_thermal_bc_at(&mut app, tbc_idx).heat_flux_w_m2 = v;
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                },
                SimThermalBcKind::Convection => rsx! {
                    UnitExprInput {
                        key: "therm-single-h-{tbc_idx}",
                        id: Some("sim.thermal.film_h".to_owned()),
                        label: "Film h".to_owned(),
                        value: format!("{:.1}", tbc.convection_h_w_m2k),
                        unit: "W/m²K".to_owned(),
                        wrapper_class: row_cls.clone(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless) && v >= 0.0 {
                                ensure_thermal_bc_at(&mut app, tbc_idx).convection_h_w_m2k = v;
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                    UnitExprInput {
                        id: Some("sim.thermal.ambient".to_owned()),
                        label: "Ambient T".to_owned(),
                        value: format!("{:.1}", tbc.temperature_c),
                        unit: "dC".to_owned(),
                        wrapper_class: row_cls.clone(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::TEMPERATURE), Unit::DeltaCelsius) {
                                ensure_thermal_bc_at(&mut app, tbc_idx).temperature_c = v;
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                },
            }
            if sim_setup.study_kind == SimStudyKind::ThermoMech {
                UnitExprInput {
                    key: "therm-single-dt-{tbc_idx}",
                    label: "Delta T".to_owned(),
                    value: format!("{:.1}", sim_setup.delta_temp_c),
                    unit: "dC".to_owned(),
                    wrapper_class: row_cls,
                    on_input: move |raw: String| {
                        let mut app = state.write();
                        if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::TEMPERATURE), Unit::DeltaCelsius) {
                            app.sim_setup.delta_temp_c = v;
                        }
                    },
                }
            }
            div { style: "display: flex; gap: 6px; margin-top: 6px;",
                button {
                    id: "sim.thermal.toggle_enabled",
                    "data-semantic-id": "sim.thermal.toggle_enabled",
                    class: "secondary-btn",
                    style: "flex: 1;",
                    onclick: move |_| {
                        let mut app = state.write();
                        if let Some(item) = app.sim_setup.thermal_bcs.get_mut(tbc_idx) {
                            item.enabled = !item.enabled;
                            commit_sim_item_edit(&mut app, &bridge);
                        }
                    },
                    if tbc.enabled { "Suppress" } else { "Enable" }
                }
                button {
                    id: "sim.thermal.remove",
                    "data-semantic-id": "sim.thermal.remove",
                    class: "secondary-btn",
                    style: "flex: 1;",
                    onclick: move |_| {
                        let mut app = state.write();
                        if tbc_idx < app.sim_setup.thermal_bcs.len() {
                            app.sim_setup.thermal_bcs.remove(tbc_idx);
                            if app.sim_setup.thermal_bcs.is_empty() {
                                app.sim_setup.active_thermal_bc_idx = 0;
                                app.sim_setup.selected_node = SimBrowserSelection::StudySettings;
                            } else {
                                let next = tbc_idx.min(app.sim_setup.thermal_bcs.len() - 1);
                                app.sim_setup.active_thermal_bc_idx = next;
                                app.sim_setup.selected_node = SimBrowserSelection::ThermalBc(next);
                            }
                            commit_sim_item_edit(&mut app, &bridge);
                        }
                    },
                    "Remove"
                }
            }
        }
    }
}

/// Renders the dedicated flat single-object inspector for `SimBrowserSelection::Contact(idx)`.
pub(super) fn render_contact_inspector(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: LiveMountedNodes,
    sim_setup: &SimSetupState,
    active_sim_collector: Option<SimCollectorTarget>,
    idx: usize,
) -> Element {
    let contact_idx = if sim_setup.contacts.is_empty() {
        0
    } else {
        idx.min(sim_setup.contacts.len() - 1)
    };
    let Some(contact) = sim_setup.contacts.get(contact_idx).cloned() else {
        return rsx! {
            div { class: "inspector-flat-section", style: "border-top: none;",
                {section_flat_head("Contact Pair")}
                {section_flat_readout("Status", "No contact pair selected".to_owned(), false)}
                button {
                    id: "sim.contact.add",
                    "data-semantic-id": "sim.contact.add",
                    class: "secondary-btn",
                    style: "width: 100%; margin-top: 4px;",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "sim.contact.add", evt.data());
                    },
                    onclick: move |_| {
                        let mut app = state.write();
                        let id = app.sim_setup.next_contact_id();
                        app.sim_setup.contacts.push(SimContactItem {
                            id,
                            name: format!("Contact {id}"),
                            ..SimContactItem::default()
                        });
                        let new_idx = app.sim_setup.contacts.len() - 1;
                        app.sim_setup.active_contact_idx = new_idx;
                        app.sim_setup.selected_node = SimBrowserSelection::Contact(new_idx);
                        app.active_sim_collector = Some(SimCollectorTarget::ContactMaster);
                        commit_sim_item_edit(&mut app, &bridge);
                    },
                    "+ Add Contact"
                }
            }
        };
    };

    let mode_options: Vec<SelectOption> = SimContactMode::ALL
        .iter()
        .map(|m| {
            SelectOption::new(m.label(), m.label())
                .with_semantic_id(format!("sim.contact.mode.{}", m.slug()))
        })
        .collect();
    let master_lbl = contact.master_target.primary_label();
    let slave_lbl = contact.slave_target.primary_label();
    let master_active = active_sim_collector == Some(SimCollectorTarget::ContactMaster)
        || !master_lbl.trim().is_empty();
    let slave_active = active_sim_collector == Some(SimCollectorTarget::ContactSlave)
        || !slave_lbl.trim().is_empty();
    let row_cls = section_flat_row_class();

    rsx! {
        div { class: "inspector-flat-section", style: "border-top: none;",
            {section_flat_head("Scope")}
            {section_flat_readout("Status", if contact.enabled { "Active".to_owned() } else { "Suppressed".to_owned() }, false)}
            div {
                id: "sim.contact.master",
                "data-semantic-id": "sim.contact.master",
                class: if master_active { "inspector-flat-row collector-row active" } else { "inspector-flat-row collector-row" },
                onmounted: move |evt| {
                    register_mounted_node(mounted_nodes, state, "sim.contact.master", evt.data());
                },
                onclick: move |_| {
                    let mut app = state.write();
                    app.sim_setup.active_contact_idx = contact_idx;
                    if app.active_sim_collector == Some(SimCollectorTarget::ContactMaster) {
                        app.active_sim_collector = None;
                    } else {
                        app.active_sim_collector = Some(SimCollectorTarget::ContactMaster);
                        app.toast = Some((false, "Click master contact face in viewport".to_owned()));
                    }
                },
                span { class: "field-label", "Master face" }
                div { class: "collector-chips",
                    if master_lbl.trim().is_empty() {
                        span { class: "collector-placeholder", style: "flex: 1;", "Click face in viewport..." }
                        CadIconSvg { icon: CadIcon::Target, size: 14 }
                    } else {
                        span { class: "collector-chip",
                            span {
                                style: "display: inline-flex; align-items: center; gap: 6px; min-width: 0; overflow: hidden;",
                                CadIconSvg { icon: CadIcon::Face, size: 14 }
                                span { style: "overflow: hidden; text-overflow: ellipsis;", "{master_lbl}" }
                            }
                            button {
                                class: "collector-chip-remove",
                                title: "Clear Master Face",
                                onclick: move |evt| {
                                    evt.stop_propagation();
                                    let mut app = state.write();
                                    if let Some(item) = app.sim_setup.contacts.get_mut(contact_idx) {
                                        item.master_target.set_primary_face(String::new());
                                        commit_sim_item_edit(&mut app, &bridge);
                                    }
                                },
                                "×"
                            }
                        }
                    }
                }
            }
            div {
                id: "sim.contact.slave",
                "data-semantic-id": "sim.contact.slave",
                class: if slave_active { "inspector-flat-row collector-row active" } else { "inspector-flat-row collector-row" },
                onmounted: move |evt| {
                    register_mounted_node(mounted_nodes, state, "sim.contact.slave", evt.data());
                },
                onclick: move |_| {
                    let mut app = state.write();
                    app.sim_setup.active_contact_idx = contact_idx;
                    if app.active_sim_collector == Some(SimCollectorTarget::ContactSlave) {
                        app.active_sim_collector = None;
                    } else {
                        app.active_sim_collector = Some(SimCollectorTarget::ContactSlave);
                        app.toast = Some((false, "Click slave contact face in viewport".to_owned()));
                    }
                },
                span { class: "field-label", "Slave face" }
                div { class: "collector-chips",
                    if slave_lbl.trim().is_empty() {
                        span { class: "collector-placeholder", style: "flex: 1;", "Click face in viewport..." }
                        CadIconSvg { icon: CadIcon::Target, size: 14 }
                    } else {
                        span { class: "collector-chip",
                            span {
                                style: "display: inline-flex; align-items: center; gap: 6px; min-width: 0; overflow: hidden;",
                                CadIconSvg { icon: CadIcon::Face, size: 14 }
                                span { style: "overflow: hidden; text-overflow: ellipsis;", "{slave_lbl}" }
                            }
                            button {
                                class: "collector-chip-remove",
                                title: "Clear Slave Face",
                                onclick: move |evt| {
                                    evt.stop_propagation();
                                    let mut app = state.write();
                                    if let Some(item) = app.sim_setup.contacts.get_mut(contact_idx) {
                                        item.slave_target.set_primary_face(String::new());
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

        div { class: "inspector-flat-section",
            {section_flat_head("Definition")}
            div { class: "inspector-flat-row field-row",
                span { class: "field-label", "Contact type" }
                PopoverSelect {
                    id: "sim.contact.mode".to_owned(),
                    label: String::new(),
                    options: mode_options,
                    selected: contact.mode.label().to_owned(),
                    compact: true,
                    preferred_width: Some(220.0),
                    on_select: move |label: String| {
                        if let Some(mode) = SimContactMode::ALL.into_iter().find(|m| m.label() == label) {
                            let mut app = state.write();
                            ensure_contact_at(&mut app, contact_idx).mode = mode;
                            commit_sim_item_edit(&mut app, &bridge);
                        }
                    },
                }
            }
            if contact.mode == SimContactMode::Frictional {
                UnitExprInput {
                    key: "contact-single-mu-{contact_idx}",
                    id: Some("sim.contact.friction".to_owned()),
                    label: "Friction μ".to_owned(),
                    value: format!("{:.2}", contact.friction_coeff),
                    unit: "ratio".to_owned(),
                    wrapper_class: row_cls.clone(),
                    on_input: move |raw: String| {
                        let mut app = state.write();
                        if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
                            && v >= 0.0
                        {
                            ensure_contact_at(&mut app, contact_idx).friction_coeff = v;
                            commit_sim_item_edit(&mut app, &bridge);
                        }
                    },
                }
            }
            UnitExprInput {
                key: "contact-single-kn-{contact_idx}",
                id: Some("sim.contact.stiffness".to_owned()),
                label: "Stiffness k_n".to_owned(),
                value: format!("{:.0}", contact.normal_stiffness_n_per_mm),
                unit: "N/mm".to_owned(),
                wrapper_class: row_cls,
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
                        && v > 0.0
                    {
                        ensure_contact_at(&mut app, contact_idx).normal_stiffness_n_per_mm = v;
                        commit_sim_item_edit(&mut app, &bridge);
                    }
                },
            }
            div { style: "display: flex; gap: 6px; margin-top: 6px;",
                button {
                    id: "sim.contact.toggle_enabled",
                    "data-semantic-id": "sim.contact.toggle_enabled",
                    class: "secondary-btn",
                    style: "flex: 1;",
                    onclick: move |_| {
                        let mut app = state.write();
                        if let Some(item) = app.sim_setup.contacts.get_mut(contact_idx) {
                            item.enabled = !item.enabled;
                            commit_sim_item_edit(&mut app, &bridge);
                        }
                    },
                    if contact.enabled { "Suppress" } else { "Enable" }
                }
                button {
                    id: "sim.contact.remove",
                    "data-semantic-id": "sim.contact.remove",
                    class: "secondary-btn",
                    style: "flex: 1;",
                    onclick: move |_| {
                        let mut app = state.write();
                        if contact_idx < app.sim_setup.contacts.len() {
                            app.sim_setup.contacts.remove(contact_idx);
                            if app.sim_setup.contacts.is_empty() {
                                app.sim_setup.active_contact_idx = 0;
                                app.sim_setup.selected_node = SimBrowserSelection::StudySettings;
                            } else {
                                let next = contact_idx.min(app.sim_setup.contacts.len() - 1);
                                app.sim_setup.active_contact_idx = next;
                                app.sim_setup.selected_node = SimBrowserSelection::Contact(next);
                            }
                            commit_sim_item_edit(&mut app, &bridge);
                        }
                    },
                    "Remove"
                }
            }
        }
    }
}

/// Renders the dedicated flat single-object inspector for `SimBrowserSelection::BoltPreload(idx)`.
pub(super) fn render_bolt_preload_inspector(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: LiveMountedNodes,
    sim_setup: &SimSetupState,
    active_sim_collector: Option<SimCollectorTarget>,
    idx: usize,
) -> Element {
    let bolt_idx = if sim_setup.bolt_preloads.is_empty() {
        0
    } else {
        idx.min(sim_setup.bolt_preloads.len() - 1)
    };
    let Some(bolt) = sim_setup.bolt_preloads.get(bolt_idx).cloned() else {
        return rsx! {
            div { class: "inspector-flat-section", style: "border-top: none;",
                {section_flat_head("Bolt Preload")}
                {section_flat_readout("Status", "No bolt preload selected".to_owned(), false)}
                button {
                    id: "sim.bolt.add",
                    "data-semantic-id": "sim.bolt.add",
                    class: "secondary-btn",
                    style: "width: 100%; margin-top: 4px;",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "sim.bolt.add", evt.data());
                    },
                    onclick: move |_| {
                        let mut app = state.write();
                        let id = app.sim_setup.next_bolt_id();
                        app.sim_setup.bolt_preloads.push(SimBoltPreloadItem {
                            id,
                            name: format!("Bolt {id}"),
                            ..SimBoltPreloadItem::default()
                        });
                        let new_idx = app.sim_setup.bolt_preloads.len() - 1;
                        app.sim_setup.active_bolt_idx = new_idx;
                        app.sim_setup.selected_node = SimBrowserSelection::BoltPreload(new_idx);
                        app.active_sim_collector = Some(SimCollectorTarget::BoltPreload);
                        commit_sim_item_edit(&mut app, &bridge);
                    },
                    "+ Add Bolt"
                }
            }
        };
    };

    let face_lbl = bolt.target.primary_label();
    let is_collector_active = active_sim_collector == Some(SimCollectorTarget::BoltPreload);
    let has_face = !face_lbl.trim().is_empty();
    let axis_str = bolt.bolt_axis.map_or_else(
        || "Auto (from face)".to_owned(),
        |a| format!("({:.2}, {:.2}, {:.2})", a[0], a[1], a[2]),
    );
    let row_cls = section_flat_row_class();

    rsx! {
        div { class: "inspector-flat-section", style: "border-top: none;",
            {section_flat_head("Scope")}
            {section_flat_readout("Status", if bolt.enabled { "Active".to_owned() } else { "Suppressed".to_owned() }, false)}
            div {
                id: "sim.bolt.face",
                "data-semantic-id": "sim.bolt.face",
                class: if is_collector_active || has_face {
                    "inspector-flat-row collector-row active"
                } else {
                    "inspector-flat-row collector-row"
                },
                onmounted: move |evt| {
                    register_mounted_node(mounted_nodes, state, "sim.bolt.face", evt.data());
                },
                onclick: move |_| {
                    let mut app = state.write();
                    app.sim_setup.active_bolt_idx = bolt_idx;
                    if app.active_sim_collector == Some(SimCollectorTarget::BoltPreload) {
                        app.active_sim_collector = None;
                    } else {
                        app.active_sim_collector = Some(SimCollectorTarget::BoltPreload);
                        app.toast = Some((false, "Click bolt face in viewport".to_owned()));
                    }
                },
                span { class: "field-label", "Bolt face" }
                div { class: "collector-chips",
                    if !has_face {
                        span { class: "collector-placeholder", style: "flex: 1;", "Click face in viewport..." }
                        CadIconSvg { icon: CadIcon::Target, size: 14 }
                    } else {
                        span { class: "collector-chip",
                            span {
                                style: "display: inline-flex; align-items: center; gap: 6px; min-width: 0; overflow: hidden;",
                                CadIconSvg { icon: CadIcon::Face, size: 14 }
                                span { style: "overflow: hidden; text-overflow: ellipsis;", "{face_lbl}" }
                            }
                            button {
                                class: "collector-chip-remove",
                                title: "Clear Bolt Face",
                                onclick: move |evt| {
                                    evt.stop_propagation();
                                    let mut app = state.write();
                                    if let Some(item) = app.sim_setup.bolt_preloads.get_mut(bolt_idx) {
                                        item.target.set_primary_face(String::new());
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

        div { class: "inspector-flat-section",
            {section_flat_head("Definition")}
            UnitExprInput {
                key: "bolt-single-fp-{bolt_idx}",
                id: Some("sim.bolt.preload_force".to_owned()),
                label: "Preload F_p".to_owned(),
                value: format!("{:.0}", bolt.preload_force_n),
                unit: "N".to_owned(),
                wrapper_class: row_cls.clone(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::FORCE), Unit::Newton) && v > 0.0 {
                        ensure_bolt_at(&mut app, bolt_idx).preload_force_n = v;
                        commit_sim_item_edit(&mut app, &bridge);
                    }
                },
            }
            UnitExprInput {
                key: "bolt-single-k-{bolt_idx}",
                id: Some("sim.bolt.lock_stiffness".to_owned()),
                label: "Lock k".to_owned(),
                value: format!("{:.0}", bolt.lock_stiffness_n_per_mm),
                unit: "N/mm".to_owned(),
                wrapper_class: row_cls,
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless) && v > 0.0 {
                        ensure_bolt_at(&mut app, bolt_idx).lock_stiffness_n_per_mm = v;
                        commit_sim_item_edit(&mut app, &bridge);
                    }
                },
            }
            {section_flat_readout("Bolt axis", axis_str, bolt.bolt_axis.is_some())}
            div { style: "display: flex; gap: 6px; margin-top: 6px;",
                button {
                    id: "sim.bolt.toggle_enabled",
                    "data-semantic-id": "sim.bolt.toggle_enabled",
                    class: "secondary-btn",
                    style: "flex: 1;",
                    onclick: move |_| {
                        let mut app = state.write();
                        if let Some(item) = app.sim_setup.bolt_preloads.get_mut(bolt_idx) {
                            item.enabled = !item.enabled;
                            commit_sim_item_edit(&mut app, &bridge);
                        }
                    },
                    if bolt.enabled { "Suppress" } else { "Enable" }
                }
                button {
                    id: "sim.bolt.remove",
                    "data-semantic-id": "sim.bolt.remove",
                    class: "secondary-btn",
                    style: "flex: 1;",
                    onclick: move |_| {
                        let mut app = state.write();
                        if bolt_idx < app.sim_setup.bolt_preloads.len() {
                            app.sim_setup.bolt_preloads.remove(bolt_idx);
                            if app.sim_setup.bolt_preloads.is_empty() {
                                app.sim_setup.active_bolt_idx = 0;
                                app.sim_setup.selected_node = SimBrowserSelection::StudySettings;
                            } else {
                                let next = bolt_idx.min(app.sim_setup.bolt_preloads.len() - 1);
                                app.sim_setup.active_bolt_idx = next;
                                app.sim_setup.selected_node = SimBrowserSelection::BoltPreload(next);
                            }
                            commit_sim_item_edit(&mut app, &bridge);
                        }
                    },
                    "Remove"
                }
            }
        }
    }
}

/// Renders the Design Studies inspector body by embedding [`DesignStudyPanel`].
pub(super) fn render_design_studies_inspector() -> Element {
    rsx! {
        DesignStudyPanel {}
    }
}

/// Study type selector with inline confirmation banner when switching away from a study with
/// populated boundary conditions.
#[component]
pub(super) fn SimStudyTypeSelector(study_kind: SimStudyKind) -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mounted_nodes = use_context::<LiveMountedNodes>();
    let mut pending_study = use_signal(|| None::<SimStudyKind>);

    let study_options: Vec<SelectOption> = SimStudyKind::ALL
        .iter()
        .map(|study| {
            SelectOption::new(study.label(), study.label())
                .with_semantic_id(format!("sim.study_kind.{}", study.slug()))
        })
        .collect();

    let pending_target = *pending_study.read();

    rsx! {
        div { class: "inspector-flat-row field-row",
            span { class: "field-label", "Study type" }
            PopoverSelect {
                id: "sim.study_kind".to_owned(),
                label: String::new(),
                options: study_options,
                selected: study_kind.label().to_owned(),
                compact: true,
                preferred_width: Some(220.0),
                on_select: move |label: String| {
                    if let Some(study) = SimStudyKind::ALL.into_iter().find(|k| k.label() == label) {
                        if study == study_kind {
                            pending_study.set(None);
                            return;
                        }
                        let has_populated_bcs = {
                            let app = state.read();
                            !app.sim_setup.supports.is_empty()
                                || !app.sim_setup.loads.is_empty()
                                || !app.sim_setup.thermal_bcs.is_empty()
                                || !app.sim_setup.contacts.is_empty()
                                || !app.sim_setup.bolt_preloads.is_empty()
                        };
                        if has_populated_bcs {
                            pending_study.set(Some(study));
                        } else {
                            pending_study.set(None);
                            let mut app = state.write();
                            app.sim_setup.study_kind = study;
                            app.update_sim_overlay_arrows();
                            sync_bridge(&bridge.read(), &app);
                        }
                    }
                },
            }
        }
        if let Some(target) = pending_target {
            div {
                id: "sim.study_switch_banner",
                "data-semantic-id": "sim.study_switch_banner",
                style: "margin: 6px 0; padding: 8px 10px; border-radius: 6px; background-color: var(--warning-soft); border: 1px solid var(--warning); display: flex; flex-direction: column; gap: 8px;",
                onmounted: move |evt| {
                    register_mounted_node(mounted_nodes, state, "sim.study_switch_banner", evt.data());
                },
                div {
                    style: "font-size: 1.1rem; line-height: 1.35; color: var(--text-primary);",
                    {format!(
                        "Switch from {} to {}? Existing supports, loads, or physics BCs may not apply to this study type.",
                        study_kind.label(),
                        target.label()
                    )}
                }
                div { style: "display: flex; gap: 6px;",
                    button {
                        id: "sim.study_switch.keep",
                        "data-semantic-id": "sim.study_switch.keep",
                        class: "secondary-btn",
                        style: "flex: 1;",
                        onmounted: move |evt| {
                            register_mounted_node(mounted_nodes, state, "sim.study_switch.keep", evt.data());
                        },
                        onclick: move |_| {
                            pending_study.set(None);
                        },
                        "Keep Current"
                    }
                    button {
                        id: "sim.study_switch.confirm",
                        "data-semantic-id": "sim.study_switch.confirm",
                        class: "primary-btn",
                        style: "flex: 1;",
                        onmounted: move |evt| {
                            register_mounted_node(mounted_nodes, state, "sim.study_switch.confirm", evt.data());
                        },
                        onclick: move |_| {
                            pending_study.set(None);
                            let mut app = state.write();
                            app.sim_setup.study_kind = target;
                            app.update_sim_overlay_arrows();
                            sync_bridge(&bridge.read(), &app);
                        },
                        "Switch Study"
                    }
                }
            }
        }
    }
}

/// Revertable draft Cancel / Apply bar for `SimBrowserSelection::Load(idx)`.
#[component]
pub(super) fn SimLoadDraftBar(load_idx: usize, current: Option<SimLoadItem>) -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mounted_nodes = use_context::<LiveMountedNodes>();

    let current_id = current.as_ref().map(|l| l.id);
    let mut baseline = use_signal(|| (load_idx, current_id, current.clone()));
    {
        let snap = baseline.read();
        let switched = snap.0 != load_idx
            || (snap.1.is_some() && current_id.is_some() && snap.1 != current_id);
        drop(snap);
        if switched {
            baseline.set((load_idx, current_id, current.clone()));
        }
    }

    let is_dirty = baseline.read().2 != current;
    if !is_dirty {
        return rsx! {};
    }

    let current_for_apply = current.clone();
    rsx! {
        div {
            id: "sim.load.draft_bar",
            "data-semantic-id": "sim.load.draft_bar",
            class: "inspector-flat-section",
            style: "display: flex; flex-direction: column; gap: 6px;",
            onmounted: move |evt| {
                register_mounted_node(mounted_nodes, state, "sim.load.draft_bar", evt.data());
            },
            span {
                style: "font-size: 1.05rem; color: var(--text-muted);",
                "Live preview active · apply or revert changes"
            }
            div { style: "display: flex; gap: 6px;",
                button {
                    id: "sim.load.cancel",
                    "data-semantic-id": "sim.load.cancel",
                    class: "secondary-btn",
                    style: "flex: 1;",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "sim.load.cancel", evt.data());
                    },
                    onclick: move |_| {
                        let saved = baseline.read().2.clone();
                        let mut app = state.write();
                        match saved {
                            Some(prev) => {
                                if load_idx < app.sim_setup.loads.len() {
                                    app.sim_setup.loads[load_idx] = prev;
                                } else {
                                    app.sim_setup.loads.push(prev);
                                }
                            }
                            None => {
                                if load_idx < app.sim_setup.loads.len() {
                                    app.sim_setup.loads.remove(load_idx);
                                }
                            }
                        }
                        app.toast = Some((false, "Reverted load edits".to_owned()));
                        commit_sim_item_edit(&mut app, &bridge);
                    },
                    "Cancel"
                }
                button {
                    id: "sim.load.apply",
                    "data-semantic-id": "sim.load.apply",
                    class: "primary-btn",
                    style: "flex: 1;",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "sim.load.apply", evt.data());
                    },
                    onclick: move |_| {
                        let applied = current_for_apply.clone();
                        let applied_id = applied.as_ref().map(|l| l.id);
                        baseline.set((load_idx, applied_id, applied));
                        let mut app = state.write();
                        app.toast = Some((false, "Applied load edits".to_owned()));
                        commit_sim_item_edit(&mut app, &bridge);
                    },
                    "Apply"
                }
            }
        }
    }
}

/// Revertable draft Cancel / Apply bar for `SimBrowserSelection::Support(idx)`.
#[component]
pub(super) fn SimSupportDraftBar(sup_idx: usize, current: Option<SimSupportItem>) -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mounted_nodes = use_context::<LiveMountedNodes>();

    let current_id = current.as_ref().map(|s| s.id);
    let mut baseline = use_signal(|| (sup_idx, current_id, current.clone()));
    {
        let snap = baseline.read();
        let switched =
            snap.0 != sup_idx || (snap.1.is_some() && current_id.is_some() && snap.1 != current_id);
        drop(snap);
        if switched {
            baseline.set((sup_idx, current_id, current.clone()));
        }
    }

    let is_dirty = baseline.read().2 != current;
    if !is_dirty {
        return rsx! {};
    }

    let current_for_apply = current.clone();
    rsx! {
        div {
            id: "sim.support.draft_bar",
            "data-semantic-id": "sim.support.draft_bar",
            class: "inspector-flat-section",
            style: "display: flex; flex-direction: column; gap: 6px;",
            onmounted: move |evt| {
                register_mounted_node(mounted_nodes, state, "sim.support.draft_bar", evt.data());
            },
            span {
                style: "font-size: 1.05rem; color: var(--text-muted);",
                "Live preview active · apply or revert changes"
            }
            div { style: "display: flex; gap: 6px;",
                button {
                    id: "sim.support.cancel",
                    "data-semantic-id": "sim.support.cancel",
                    class: "secondary-btn",
                    style: "flex: 1;",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "sim.support.cancel", evt.data());
                    },
                    onclick: move |_| {
                        let saved = baseline.read().2.clone();
                        let mut app = state.write();
                        match saved {
                            Some(prev) => {
                                if sup_idx < app.sim_setup.supports.len() {
                                    app.sim_setup.supports[sup_idx] = prev;
                                } else {
                                    app.sim_setup.supports.push(prev);
                                }
                            }
                            None => {
                                if sup_idx < app.sim_setup.supports.len() {
                                    app.sim_setup.supports.remove(sup_idx);
                                }
                            }
                        }
                        app.toast = Some((false, "Reverted support edits".to_owned()));
                        commit_sim_item_edit(&mut app, &bridge);
                    },
                    "Cancel"
                }
                button {
                    id: "sim.support.apply",
                    "data-semantic-id": "sim.support.apply",
                    class: "primary-btn",
                    style: "flex: 1;",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "sim.support.apply", evt.data());
                    },
                    onclick: move |_| {
                        let applied = current_for_apply.clone();
                        let applied_id = applied.as_ref().map(|s| s.id);
                        baseline.set((sup_idx, applied_id, applied));
                        let mut app = state.write();
                        app.toast = Some((false, "Applied support edits".to_owned()));
                        commit_sim_item_edit(&mut app, &bridge);
                    },
                    "Apply"
                }
            }
        }
    }
}
