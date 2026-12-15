use calibr::model::{Dimension, Unit};
use calibr::sim::ContactStatus;
use dioxus_native::prelude::*;

use crate::components::widgets::{NumericSlider, PopoverSelect, SelectOption, UnitExprInput};
use crate::state::{
    SimBoltPreloadItem, SimCollectorTarget, SimContactItem, SimContactMode, SimStudyKind,
    SimThermalBcItem, SimThermalBcKind, StudioState,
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
