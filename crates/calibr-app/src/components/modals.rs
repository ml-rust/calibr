//! Top-level app-shell modal overlays (`Material Library` and `Design Table`).

use calibr::model::{ConfigId, Configuration};
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::components::widgets::{GridCellEdit, GridColumnSpec, GridRowData, VirtualDataGrid};
use crate::state::{SimSetupState, StudioState};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

/// Renders top-level full-window modals (`Material Library` and `Design Table`) over the entire shell.
#[component]
pub fn AppModals() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mounted_nodes = use_context::<LiveMountedNodes>();

    let (
        material_library_modal,
        sim_material_id,
        material_modal_title,
        design_table_modal,
        design_table_configs,
        design_table_params,
        active_config_id,
        active_config_name,
    ) = {
        let app = state.read();
        let target_body = app.sim_setup.material_modal_target_body;
        let sim_mat_id = target_body.map_or_else(
            || app.sim_setup.material_id.clone(),
            |bid| app.sim_setup.effective_material_for_body(bid).material_id,
        );
        let modal_title = match target_body {
            Some(bid) => {
                let body_lbl = app
                    .bodies
                    .iter()
                    .find(|b| b.id == bid.0)
                    .map_or_else(|| format!("Body {}", bid.0), |b| b.label.clone());
                format!("Material Library — {body_lbl}")
            }
            None => "Material Library".to_owned(),
        };
        (
            app.material_library_modal.clone(),
            sim_mat_id,
            modal_title,
            app.design_table_modal.clone(),
            app.history
                .doc
                .configs()
                .into_iter()
                .map(Configuration::from)
                .collect::<Vec<_>>(),
            app.history
                .doc
                .params()
                .into_iter()
                .map(|p| (p.name.clone(), p.expr.clone()))
                .collect::<Vec<_>>(),
            app.active_config_id.map(|id| id.0),
            app.active_config.clone(),
        )
    };

    rsx! {
        // 2-Pane Material Library Modal Popup
        if material_library_modal.open {
            {
                let catalog = SimSetupState::material_catalog();
                let filtered = SimSetupState::filter_material_catalog(
                    &catalog,
                    &material_library_modal.category,
                    &material_library_modal.search,
                );
                let active_slug = if material_library_modal.preview_slug.is_empty() {
                    sim_material_id.clone()
                } else {
                    material_library_modal.preview_slug.clone()
                };
                let preview_entry = catalog
                    .iter()
                    .find(|entry| entry.slug == active_slug)
                    .or_else(|| filtered.first())
                    .or_else(|| catalog.first())
                    .cloned();
                let apply_slug = preview_entry
                    .as_ref()
                    .map_or_else(|| sim_material_id.clone(), |m| m.slug.clone());

                rsx! {
                    div {
                        class: "modal-backdrop",
                        onclick: move |evt| evt.stop_propagation(),
                        onmousedown: move |evt| evt.stop_propagation(),
                        div {
                            class: "modal-card material-modal-card",
                            onmousedown: move |evt| evt.stop_propagation(),
                            div { class: "modal-header material-modal-header",
                                span { class: "modal-title", "{material_modal_title}" }
                                input {
                                    id: "sim.material.search",
                                    class: "field-input material-search-input",
                                    r#type: "text",
                                    placeholder: "Search materials...",
                                    value: "{material_library_modal.search}",
                                    onmounted: move |evt| {
                                        register_mounted_node(
                                            mounted_nodes,
                                            state,
                                            "sim.material.search",
                                            evt.data(),
                                        );
                                    },
                                    onfocus: move |_| {
                                        state.write().text_input_focused = true;
                                    },
                                    onblur: move |_| {
                                        state.write().text_input_focused = false;
                                    },
                                    oninput: move |evt: FormEvent| {
                                        state.write().material_library_modal.search = evt.value();
                                    },
                                }
                                button {
                                    class: "icon-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        app.material_library_modal.open = false;
                                        app.sim_setup.material_modal_target_body = None;
                                        app.text_input_focused = false;
                                    },
                                    "×"
                                }
                            }
                            div { class: "material-modal-tabs",
                                div { class: "segmented-control",
                                    for (cat_slug, cat_label) in [
                                        ("all", "All"),
                                        ("metals", "Metals"),
                                        ("polymers", "Polymers"),
                                        ("composites", "Composites"),
                                        ("other", "Other"),
                                    ] {
                                        {
                                            let cat_id = format!("sim.material.cat.{cat_slug}");
                                            let cat_id_mount = cat_id.clone();
                                            let is_active = material_library_modal.category == cat_slug;
                                            rsx! {
                                                button {
                                                    key: "cat-{cat_slug}",
                                                    id: "{cat_id}",
                                                    class: if is_active { "seg-btn active" } else { "seg-btn" },
                                                    onmounted: move |evt| {
                                                        register_mounted_node(
                                                            mounted_nodes,
                                                            state,
                                                            cat_id_mount.clone(),
                                                            evt.data(),
                                                        );
                                                    },
                                                    onclick: move |_| {
                                                        state.write().material_library_modal.category =
                                                            cat_slug.to_owned();
                                                    },
                                                    "{cat_label}"
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            div { class: "material-modal-split",
                                div { class: "material-list-pane",
                                    if filtered.is_empty() {
                                        div { class: "material-list-empty",
                                            "No matching materials"
                                        }
                                    } else {
                                        for entry in filtered {
                                            {
                                                let row_id = format!("sim.mat.{}", entry.slug);
                                                let row_id_mount = row_id.clone();
                                                let row_slug = entry.slug.clone();
                                                let is_selected = preview_entry
                                                    .as_ref()
                                                    .is_some_and(|p| p.slug == entry.slug);
                                                rsx! {
                                                    button {
                                                        key: "{entry.slug}",
                                                        id: "{row_id}",
                                                        class: if is_selected {
                                                            "material-list-row active"
                                                        } else {
                                                            "material-list-row"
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
                                                            state.write().material_library_modal.preview_slug =
                                                                row_slug.clone();
                                                        },
                                                        span { class: "material-row-name", "{entry.name}" }
                                                        span { class: "material-row-cat", "{entry.category_label}" }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                div { class: "material-props-pane",
                                    div { class: "sim-section-head",
                                        span { "Key Engineering Properties" }
                                    }
                                    if let Some(ref mat) = preview_entry {
                                        div { class: "material-preview-head",
                                            span { class: "material-preview-name", "{mat.name}" }
                                            span { class: "material-preview-meta mono",
                                                "{mat.category_label} · {mat.slug}"
                                            }
                                        }
                                        div { class: "readout-row",
                                            span { class: "field-label", "Young's Modulus (E)" }
                                            span { class: "field-value",
                                                {format!("{:.1} GPa ({:.0} MPa)", mat.youngs_modulus_mpa / 1000.0, mat.youngs_modulus_mpa)}
                                            }
                                        }
                                        div { class: "readout-row",
                                            span { class: "field-label", "Poisson's Ratio (ν)" }
                                            span { class: "field-value",
                                                {format!("{:.3}", mat.poissons_ratio)}
                                            }
                                        }
                                        div { class: "readout-row",
                                            span { class: "field-label", "Yield Strength" }
                                            span { class: "field-value",
                                                {format!("{:.1} MPa", mat.yield_mpa)}
                                            }
                                        }
                                        div { class: "readout-row",
                                            span { class: "field-label", "Density" }
                                            span { class: "field-value",
                                                {format!("{:.0} kg/m³", mat.density_kg_m3)}
                                            }
                                        }
                                        div { class: "readout-row",
                                            span { class: "field-label", "Thermal Cond." }
                                            span { class: "field-value",
                                                {format!("{:.1} W/m·K", mat.thermal_conductivity_w_mk)}
                                            }
                                        }
                                        div { class: "readout-row",
                                            span { class: "field-label", "CTE" }
                                            span { class: "field-value",
                                                {format!("{:.1} µm/m·K", mat.cte_per_k * 1e6)}
                                            }
                                        }
                                    }
                                }
                            }
                            div { class: "material-modal-footer",
                                button {
                                    id: "sim.material.cancel",
                                    class: "secondary-btn",
                                    onmounted: move |evt| {
                                        register_mounted_node(
                                            mounted_nodes,
                                            state,
                                            "sim.material.cancel",
                                            evt.data(),
                                        );
                                    },
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        app.material_library_modal.open = false;
                                        app.sim_setup.material_modal_target_body = None;
                                        app.text_input_focused = false;
                                    },
                                    "Cancel"
                                }
                                button {
                                    id: "sim.material.apply",
                                    class: "primary-btn",
                                    onmounted: move |evt| {
                                        register_mounted_node(
                                            mounted_nodes,
                                            state,
                                            "sim.material.apply",
                                            evt.data(),
                                        );
                                    },
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        app.material_library_modal.open = false;
                                        app.text_input_focused = false;
                                        if let Err(err) = app.dispatch_human_action(
                                            &StudioAction::SimApplyMaterial {
                                                slug: apply_slug.clone(),
                                            },
                                        ) {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "Apply Material"
                                }
                            }
                        }
                    }
                }
            }
        }

        // Centered FamilyTable Design Table Modal
        if design_table_modal.open {
            {
                let mut columns = vec![GridColumnSpec {
                    key: "config".to_owned(),
                    title: "Config".to_owned(),
                    width_px: 132.0,
                    editable: true,
                    numeric: false,
                }];
                for (pname, _) in &design_table_params {
                    columns.push(GridColumnSpec {
                        key: format!("param:{pname}"),
                        title: pname.clone(),
                        width_px: 108.0,
                        editable: true,
                        numeric: true,
                    });
                }
                columns.push(GridColumnSpec {
                    key: "material".to_owned(),
                    title: "Material".to_owned(),
                    width_px: 112.0,
                    editable: true,
                    numeric: false,
                });
                columns.push(GridColumnSpec {
                    key: "part_number".to_owned(),
                    title: "Part #".to_owned(),
                    width_px: 96.0,
                    editable: true,
                    numeric: false,
                });

                let rows: Vec<GridRowData> = design_table_configs
                    .iter()
                    .map(|cfg| {
                        let mut cells = Vec::with_capacity(columns.len());
                        cells.push(cfg.name.clone());
                        for (pname, base_expr) in &design_table_params {
                            let cell = cfg
                                .param_overrides
                                .get(pname)
                                .cloned()
                                .unwrap_or_else(|| base_expr.clone());
                            cells.push(cell);
                        }
                        cells.push(cfg.material.clone().unwrap_or_default());
                        cells.push(cfg.part_number.clone().unwrap_or_default());
                        GridRowData {
                            id: cfg.id.0.to_string(),
                            cells,
                        }
                    })
                    .collect();

                let selected_cfg_u64 = design_table_modal
                    .selected_config_id
                    .or(active_config_id)
                    .or_else(|| design_table_configs.first().map(|c| c.id.0));
                let selected_cfg_name = selected_cfg_u64.and_then(|id| {
                    design_table_configs
                        .iter()
                        .find(|c| c.id.0 == id)
                        .map(|c| c.name.clone())
                });
                let selected_row_id = selected_cfg_u64.map(|id| id.to_string());
                let can_delete_cfg = design_table_configs.len() > 1
                    && selected_cfg_u64.is_some()
                    && selected_cfg_u64 != active_config_id;
                let grid_height = ((rows.len().clamp(3, 10) as f32) * 26.0).max(96.0);

                rsx! {
                    div {
                        class: "modal-backdrop",
                        onclick: move |evt| evt.stop_propagation(),
                        onmousedown: move |evt| evt.stop_propagation(),
                        div {
                            id: "design_table.modal",
                            class: "modal-card design-table-modal-card",
                            onmounted: move |evt| {
                                register_mounted_node(
                                    mounted_nodes,
                                    state,
                                    "design_table.modal",
                                    evt.data(),
                                );
                            },
                            onmousedown: move |evt| evt.stop_propagation(),
                            div { class: "modal-header material-modal-header",
                                span { class: "modal-title", "Design Table" }
                                span { class: "material-preview-meta mono",
                                    "Active: {active_config_name}"
                                }
                                button {
                                    id: "design_table.close_x",
                                    class: "icon-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        app.design_table_modal.open = false;
                                        app.text_input_focused = false;
                                    },
                                    "×"
                                }
                            }
                            div { class: "design-table-toolbar",
                                input {
                                    id: "design_table.new_name",
                                    class: "field-input design-table-name-input",
                                    r#type: "text",
                                    placeholder: "New configuration name...",
                                    value: "{design_table_modal.new_config_name}",
                                    onfocus: move |_| {
                                        state.write().text_input_focused = true;
                                    },
                                    onblur: move |_| {
                                        state.write().text_input_focused = false;
                                    },
                                    oninput: move |evt: FormEvent| {
                                        state.write().design_table_modal.new_config_name =
                                            evt.value();
                                    },
                                }
                                button {
                                    id: "design_table.add_config",
                                    class: "secondary-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        let draft = app.design_table_modal.new_config_name.trim().to_owned();
                                        let next_id = app
                                            .history
                                            .doc
                                            .configs()
                                            .into_iter()
                                            .map(|c| c.id.0)
                                            .max()
                                            .unwrap_or(0)
                                            .saturating_add(1);
                                        let name = if draft.is_empty() {
                                            format!("Config {next_id}")
                                        } else {
                                            draft
                                        };
                                        let cfg = Configuration::new(ConfigId(next_id), name);
                                        match app.upsert_design_table_config(cfg, false) {
                                            Ok(cid) => {
                                                app.design_table_modal.new_config_name.clear();
                                                app.design_table_modal.selected_config_id =
                                                    Some(cid.0);
                                            }
                                            Err(err) => {
                                                app.toast = Some((true, format!("{err}")));
                                            }
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "+ Add Config"
                                }
                            }
                            div { class: "design-table-grid-wrap",
                                if rows.is_empty() {
                                    div { class: "material-list-empty",
                                        "No configurations defined. Add a configuration above to create a FamilyTable."
                                    }
                                } else {
                                    VirtualDataGrid {
                                        id: "design_table.grid".to_owned(),
                                        columns,
                                        rows,
                                        row_height_px: 26.0,
                                        viewport_height_px: grid_height,
                                        selected_row_id,
                                        on_row_click: move |row_id: String| {
                                            if let Ok(cid) = row_id.parse::<u64>() {
                                                state
                                                    .write()
                                                    .design_table_modal
                                                    .selected_config_id = Some(cid);
                                            }
                                        },
                                        on_cell_edit: move |edit: GridCellEdit| {
                                            let Ok(cid_u64) = edit.row_id.parse::<u64>() else {
                                                return;
                                            };
                                            let mut app = state.write();
                                            app.ensure_history_seeded();
                                            let Some(decl) = app
                                                .history
                                                .doc
                                                .configs()
                                                .into_iter()
                                                .find(|c| c.id.0 == cid_u64)
                                            else {
                                                return;
                                            };
                                            let mut cfg = Configuration::from(decl);
                                            let trimmed = edit.value.trim();
                                            if edit.col_key == "config" {
                                                if trimmed.is_empty() {
                                                    return;
                                                }
                                                cfg.name = trimmed.to_owned();
                                            } else if let Some(pname) =
                                                edit.col_key.strip_prefix("param:")
                                            {
                                                if trimmed.is_empty() {
                                                    cfg.param_overrides.remove(pname);
                                                } else {
                                                    match crate::document::resolve_param_expr_with_unit(
                                                        &app.history.doc,
                                                        pname,
                                                        trimmed,
                                                    ) {
                                                        Ok(resolved) => {
                                                            cfg.param_overrides.insert(
                                                                pname.to_owned(),
                                                                resolved,
                                                            );
                                                        }
                                                        Err(err) => {
                                                            app.toast =
                                                                Some((true, format!("{err}")));
                                                            return;
                                                        }
                                                    }
                                                }
                                            } else if edit.col_key == "material" {
                                                cfg.material = (!trimmed.is_empty())
                                                    .then(|| trimmed.to_owned());
                                            } else if edit.col_key == "part_number" {
                                                cfg.part_number = (!trimmed.is_empty())
                                                    .then(|| trimmed.to_owned());
                                            }
                                            if let Err(err) =
                                                app.upsert_design_table_config(cfg, false)
                                            {
                                                app.toast = Some((true, format!("{err}")));
                                            }
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                    }
                                }
                            }
                            div { class: "material-modal-footer",
                                button {
                                    id: "design_table.delete",
                                    class: "secondary-btn",
                                    disabled: !can_delete_cfg,
                                    onclick: move |_| {
                                        let Some(cid) = selected_cfg_u64 else {
                                            return;
                                        };
                                        let mut app = state.write();
                                        match app.remove_design_table_config(ConfigId(cid)) {
                                            Ok(()) => {
                                                app.design_table_modal.selected_config_id =
                                                    app.active_config_id.map(|id| id.0);
                                            }
                                            Err(err) => {
                                                app.toast = Some((true, format!("{err}")));
                                            }
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "Delete Config"
                                }
                                button {
                                    id: "design_table.activate",
                                    class: "primary-btn",
                                    disabled: selected_cfg_name.is_none(),
                                    onclick: move |_| {
                                        let Some(ref cfg_name) = selected_cfg_name else {
                                            return;
                                        };
                                        let mut app = state.write();
                                        if let Err(err) = app.dispatch_human_action(
                                            &StudioAction::SidebarApplyConfig {
                                                name: cfg_name.clone(),
                                            },
                                        ) {
                                            app.toast = Some((true, format!("{err}")));
                                        }
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "Activate Config"
                                }
                                button {
                                    id: "design_table.close",
                                    class: "secondary-btn",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        app.design_table_modal.open = false;
                                        app.text_input_focused = false;
                                    },
                                    "Close"
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
