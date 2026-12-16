#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::AtomicBool;

use calibr::model::{BodyId, Dimension, Unit};
use calibr::sim::{BearingProfile, ElementOrder, ForceDistribution, LoadCsys, TorqueCoupling};
use calibr::view::FeaPlotMode;
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use super::sim_sections::{
    SimLoadDraftBar, SimStudyTypeSelector, SimSupportDraftBar, commit_sim_item_edit,
    render_bolt_preload_inspector, render_contact_inspector, render_design_studies_inspector,
    render_thermal_bc_inspector, sim_bolt_section, sim_contact_section, sim_elastoplastic_section,
    sim_simp_section, sim_study_results_cards, sim_thermal_section,
};
use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::root::{HeadlessSyncCompute, LiveMountedNodes, register_mounted_node};
use crate::components::widgets::{PopoverSelect, SelectOption, UnitExprInput};
use crate::state::{
    SimBrowserSelection, SimCollectorTarget, SimLoadDirection, SimLoadItem, SimLoadKind,
    SimSetupState, SimSetupTab, SimStudyKind, SimSupportItem, SimSupportKind, SimTargetRegion,
    StudioState,
};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

/// Computes the header `(icon, title)` for the active Simulation selection.
#[must_use]
pub(super) fn sim_inspector_header(
    sim_setup: &SimSetupState,
    sim_body_rows: &[(u64, String)],
) -> (CadIcon, String) {
    if sim_setup.selected_node == SimBrowserSelection::Results
        || sim_setup.active_tab == SimSetupTab::Results
    {
        return (CadIcon::Chart, "Results".to_owned());
    }
    match sim_setup.selected_node {
        SimBrowserSelection::StudySettings => (CadIcon::Settings, "Study Settings".to_owned()),
        SimBrowserSelection::GeometryBody(body_id) => {
            let name = sim_body_rows
                .iter()
                .find(|(id, _)| *id == body_id)
                .map_or_else(|| format!("Body {body_id}"), |(_, n)| n.clone());
            (CadIcon::Part, name)
        }
        SimBrowserSelection::Material(idx) => {
            let bid = sim_body_rows
                .get(idx)
                .or_else(|| sim_body_rows.first())
                .map(|(id, _)| BodyId(*id));
            let name = bid.map_or_else(
                || sim_setup.material_name.clone(),
                |b| sim_setup.effective_material_for_body(b).material_name,
            );
            (CadIcon::Material, name)
        }
        SimBrowserSelection::Support(idx) => {
            let sup = sim_setup
                .supports
                .get(idx)
                .or_else(|| sim_setup.supports.get(sim_setup.active_support_idx));
            let title = sup.map_or_else(
                || "Fixed Support 1".to_owned(),
                |item| {
                    if item.name.trim().is_empty() || item.name == format!("Support {}", item.id) {
                        let kind_lbl = if item.kind == SimSupportKind::Fixed {
                            "Fixed Support"
                        } else {
                            support_kind_display_label(item.kind)
                        };
                        format!("{kind_lbl} {}", idx + 1)
                    } else {
                        item.name.clone()
                    }
                },
            );
            (CadIcon::Support, title)
        }
        SimBrowserSelection::Load(idx) => {
            let load = sim_setup
                .loads
                .get(idx)
                .or_else(|| sim_setup.loads.get(sim_setup.active_load_idx));
            let title = load.map_or_else(
                || format!("{} 1", load_kind_display_label(sim_setup.load_kind)),
                |item| {
                    if item.name.trim().is_empty() || item.name == format!("Load {}", item.id) {
                        format!("{} {}", load_kind_display_label(item.kind), idx + 1)
                    } else {
                        item.name.clone()
                    }
                },
            );
            (CadIcon::Load, title)
        }
        SimBrowserSelection::ThermalBc(idx) => {
            let title = sim_setup
                .thermal_bcs
                .get(idx)
                .filter(|t| !t.name.trim().is_empty())
                .map_or_else(|| format!("Thermal BC {}", idx + 1), |t| t.name.clone());
            (CadIcon::Sim, title)
        }
        SimBrowserSelection::Contact(idx) => {
            let title = sim_setup
                .contacts
                .get(idx)
                .filter(|c| !c.name.trim().is_empty())
                .map_or_else(|| format!("Contact {}", idx + 1), |c| c.name.clone());
            (CadIcon::Sim, title)
        }
        SimBrowserSelection::BoltPreload(idx) => {
            let title = sim_setup
                .bolt_preloads
                .get(idx)
                .filter(|b| !b.name.trim().is_empty())
                .map_or_else(|| format!("Bolt {}", idx + 1), |b| b.name.clone());
            (CadIcon::Bolt, title)
        }
        SimBrowserSelection::GlobalMesh => (CadIcon::Sim, "Global Mesh".to_owned()),
        SimBrowserSelection::MeshControl(idx) => {
            let title = sim_setup
                .mesh_controls
                .get(idx)
                .filter(|m| !m.name.trim().is_empty())
                .map_or_else(|| format!("Mesh Control {}", idx + 1), |m| m.name.clone());
            (CadIcon::Sim, title)
        }
        SimBrowserSelection::DesignStudies => (CadIcon::Chart, "Design Studies".to_owned()),
        SimBrowserSelection::Results => (CadIcon::Chart, "Results".to_owned()),
    }
}

/// Renders the single-object Simulation inspector body dispatched by `selected_node`
/// (with `active_tab == SimSetupTab::Results` compatibility).
pub(super) fn render_sim_setup_inspector(
    state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: LiveMountedNodes,
    sim_setup: SimSetupState,
    active_sim_collector: Option<SimCollectorTarget>,
    sim_body_rows: Vec<(u64, String)>,
) -> Element {
    let headless_sync = try_consume_context::<HeadlessSyncCompute>().is_some_and(|h| h.0);
    if sim_setup.selected_node == SimBrowserSelection::Results
        || sim_setup.active_tab == SimSetupTab::Results
    {
        return render_results_inspector(state, bridge, mounted_nodes, &sim_setup);
    }
    match sim_setup.selected_node {
        SimBrowserSelection::Load(idx) => render_load_inspector(
            state,
            bridge,
            mounted_nodes,
            &sim_setup,
            active_sim_collector,
            idx,
        ),
        SimBrowserSelection::Support(idx) => render_support_inspector(
            state,
            bridge,
            mounted_nodes,
            &sim_setup,
            active_sim_collector,
            idx,
        ),
        SimBrowserSelection::ThermalBc(idx) => render_thermal_bc_inspector(
            state,
            bridge,
            mounted_nodes,
            &sim_setup,
            active_sim_collector,
            idx,
        ),
        SimBrowserSelection::Contact(idx) => render_contact_inspector(
            state,
            bridge,
            mounted_nodes,
            &sim_setup,
            active_sim_collector,
            idx,
        ),
        SimBrowserSelection::BoltPreload(idx) => render_bolt_preload_inspector(
            state,
            bridge,
            mounted_nodes,
            &sim_setup,
            active_sim_collector,
            idx,
        ),
        SimBrowserSelection::GlobalMesh => {
            render_global_mesh_inspector(state, bridge, mounted_nodes, &sim_setup, headless_sync)
        }
        SimBrowserSelection::MeshControl(idx) => render_mesh_control_inspector(
            state,
            bridge,
            mounted_nodes,
            &sim_setup,
            idx,
            headless_sync,
        ),
        SimBrowserSelection::Material(idx) => {
            render_material_inspector(state, mounted_nodes, &sim_setup, &sim_body_rows, idx)
        }
        SimBrowserSelection::GeometryBody(body_id) => {
            render_geometry_body_inspector(state, &sim_setup, &sim_body_rows, body_id)
        }
        SimBrowserSelection::StudySettings => {
            render_study_settings_inspector(state, bridge, &sim_setup, active_sim_collector)
        }
        SimBrowserSelection::DesignStudies => render_design_studies_inspector(),
        SimBrowserSelection::Results => {
            render_results_inspector(state, bridge, mounted_nodes, &sim_setup)
        }
    }
}

fn flat_section_head(title: &'static str) -> Element {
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

fn flat_readout_row(label: &'static str, value: String, mono: bool) -> Element {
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

fn flat_readout_row_with_id(
    id: &'static str,
    mounted_nodes: LiveMountedNodes,
    state: Signal<StudioState>,
    label: &'static str,
    value: String,
    mono: bool,
) -> Element {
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
        div {
            id: "{id}",
            "data-semantic-id": "{id}",
            class: "inspector-flat-row readout-row",
            onmounted: move |evt| {
                register_mounted_node(mounted_nodes, state, id, evt.data());
            },
            span { class: "field-label", "{label}" }
            span { class: "{val_cls}", style: "{val_style}", "{value}" }
        }
    }
}

fn flat_row_class() -> Option<String> {
    Some("inspector-flat-row field-row".to_owned())
}

fn render_checkbox_toggle(
    key_str: String,
    sem_id: Option<&'static str>,
    mounted_nodes: LiveMountedNodes,
    state: Signal<StudioState>,
    label: &'static str,
    checked: bool,
    on_click: Callback<()>,
) -> Element {
    rsx! {
        button {
            key: "{key_str}",
            id: sem_id,
            "data-semantic-id": sem_id,
            class: "checkbox-row",
            onmounted: move |evt| {
                if let Some(id) = sem_id {
                    register_mounted_node(mounted_nodes, state, id.to_owned(), evt.data());
                }
            },
            onclick: move |_| on_click.call(()),
            span {
                class: if checked { "checkbox-box checked" } else { "checkbox-box" },
                if checked { "✓" }
            }
            span { class: "checkbox-label", "{label}" }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_xyz_inputs(
    key_prefix: &str,
    labels: [&'static str; 3],
    values: [f64; 3],
    unit: &'static str,
    dim: Option<Dimension>,
    unit_kind: Unit,
    semantic_z: Option<&'static str>,
    mut state: Signal<StudioState>,
    on_axis_value: impl Fn(&mut StudioState, usize, f64) + Clone + 'static,
) -> Element {
    let row_cls = flat_row_class();
    rsx! {
        for (axis_i, axis_lbl) in labels.into_iter().enumerate() {
            {
                let sem = if axis_i == 2 { semantic_z.map(str::to_owned) } else { None };
                let cb = on_axis_value.clone();
                rsx! {
                    UnitExprInput {
                        key: "{key_prefix}-{axis_i}",
                        id: sem,
                        label: axis_lbl.to_owned(),
                        value: format_compact_scalar(values[axis_i]),
                        unit: unit.to_owned(),
                        wrapper_class: row_cls.clone(),
                        on_input: move |raw: String| {
                            let mut app = state.write();
                            if let Ok(v) = app.eval_inline_expr(&raw, dim, unit_kind) {
                                cb(&mut app, axis_i, v);
                            }
                        },
                    }
                }
            }
        }
    }
}

fn load_kind_display_label(kind: SimLoadKind) -> &'static str {
    match kind {
        SimLoadKind::DistributedForce => "Distributed Force",
        SimLoadKind::Pressure => "Pressure",
        SimLoadKind::PointForce => "Point Force",
        SimLoadKind::Torque => "Torque",
        SimLoadKind::Hydrostatic => "Hydrostatic",
        SimLoadKind::Bearing => "Bearing",
        SimLoadKind::RemoteForce => "Remote Force",
        SimLoadKind::Gravity => "Gravity",
        SimLoadKind::Centrifugal => "Centrifugal",
    }
}

fn support_kind_display_label(kind: SimSupportKind) -> &'static str {
    match kind {
        SimSupportKind::Fixed => "Fixed",
        SimSupportKind::Roller => "Roller",
        SimSupportKind::Pin => "Pin",
        SimSupportKind::PrescribedDisplacement => "Prescribed Displacement",
        SimSupportKind::Symmetry => "Symmetry",
        SimSupportKind::ElasticWinkler => "Elastic Winkler",
    }
}

fn load_direction_display_label(dir: SimLoadDirection) -> &'static str {
    match dir {
        SimLoadDirection::GlobalNegZ => "−Z",
        SimLoadDirection::GlobalPosZ => "+Z",
        SimLoadDirection::GlobalNegX => "−X",
        SimLoadDirection::GlobalPosX => "+X",
        SimLoadDirection::GlobalNegY => "−Y",
        SimLoadDirection::GlobalPosY => "+Y",
        SimLoadDirection::NormalToFace => "Normal",
        SimLoadDirection::CustomVector => "Custom Vector",
    }
}

fn entity_type_label(target: &SimTargetRegion) -> &'static str {
    match target {
        SimTargetRegion::Faces(_) => "Faces",
        SimTargetRegion::CircularPatch { .. } => "Circular Patch (ØD)",
        SimTargetRegion::RectPatch { .. } => "Rect Patch (W×H)",
        SimTargetRegion::Point { .. } => "Point",
        SimTargetRegion::AllBodies => "Body",
    }
}

fn target_selection_chip_text(target: &SimTargetRegion, fallback_face: &str) -> String {
    match target {
        SimTargetRegion::Faces(faces) => {
            let valid: Vec<&str> = faces
                .iter()
                .map(String::as_str)
                .filter(|f| !f.trim().is_empty())
                .collect();
            if valid.is_empty() {
                let fb = fallback_face.trim();
                if fb.is_empty() {
                    String::new()
                } else {
                    format!("{fb} (1)")
                }
            } else {
                format!("{} ({})", valid[0], valid.len())
            }
        }
        SimTargetRegion::CircularPatch { face, .. } | SimTargetRegion::RectPatch { face, .. } => {
            let trimmed = face.trim();
            if trimmed.is_empty() {
                String::new()
            } else {
                format!("{trimmed} (1)")
            }
        }
        SimTargetRegion::Point { pos_mm } => {
            format!("({:.1}, {:.1}, {:.1})", pos_mm[0], pos_mm[1], pos_mm[2])
        }
        SimTargetRegion::AllBodies => "All Bodies".to_owned(),
    }
}

fn default_face_and_center(app: &StudioState) -> (String, [f64; 3]) {
    let (bmin, bmax) = app
        .scene
        .bounding_box()
        .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
    let center = [
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        bmax[2],
    ];
    let face = if app.sim_setup.load_set.trim().is_empty() {
        "Z-max".to_owned()
    } else {
        app.sim_setup.load_set.clone()
    };
    (face, center)
}

fn ensure_load_at(app: &mut StudioState, target_idx: usize) -> &mut SimLoadItem {
    app.sim_setup.reconcile_legacy_sync();
    if app.sim_setup.loads.is_empty() {
        let id = app.sim_setup.next_load_id();
        app.sim_setup.loads.push(SimLoadItem {
            id,
            name: format!("{} {id}", load_kind_display_label(app.sim_setup.load_kind)),
            ..SimLoadItem::default()
        });
        app.sim_setup.active_load_idx = 0;
    }
    let idx = target_idx.min(app.sim_setup.loads.len() - 1);
    app.sim_setup.active_load_idx = idx;
    app.sim_setup.expanded_load_id = Some(app.sim_setup.loads[idx].id);
    app.sim_setup.expanded_support_id = None;
    &mut app.sim_setup.loads[idx]
}

fn ensure_support_at(app: &mut StudioState, target_idx: usize) -> &mut SimSupportItem {
    app.sim_setup.reconcile_legacy_sync();
    if app.sim_setup.supports.is_empty() {
        let id = app.sim_setup.next_support_id();
        app.sim_setup.supports.push(SimSupportItem {
            id,
            name: format!("Fixed Support {id}"),
            ..SimSupportItem::default()
        });
        app.sim_setup.active_support_idx = 0;
    }
    let idx = target_idx.min(app.sim_setup.supports.len() - 1);
    app.sim_setup.active_support_idx = idx;
    app.sim_setup.expanded_support_id = Some(app.sim_setup.supports[idx].id);
    app.sim_setup.expanded_load_id = None;
    &mut app.sim_setup.supports[idx]
}

#[allow(clippy::too_many_arguments)]
fn render_selection_collector_row(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: LiveMountedNodes,
    sem_id: &'static str,
    target_kind: SimCollectorTarget,
    active_sim_collector: Option<SimCollectorTarget>,
    item_idx: usize,
    chip_text: String,
    clear_title: &'static str,
) -> Element {
    let is_active = active_sim_collector == Some(target_kind);
    let has_selection = !chip_text.trim().is_empty();
    let row_cls = if is_active || has_selection {
        "inspector-flat-row collector-row active"
    } else {
        "inspector-flat-row collector-row"
    };
    rsx! {
        div {
            id: "{sem_id}",
            "data-semantic-id": "{sem_id}",
            class: "{row_cls}",
            onmounted: move |evt| {
                register_mounted_node(mounted_nodes, state, sem_id.to_owned(), evt.data());
            },
            onclick: move |_| {
                let mut app = state.write();
                match target_kind {
                    SimCollectorTarget::Load if !app.sim_setup.loads.is_empty() => {
                        let idx = item_idx.min(app.sim_setup.loads.len() - 1);
                        app.sim_setup.active_load_idx = idx;
                        app.sim_setup.expanded_load_id = Some(app.sim_setup.loads[idx].id);
                        app.sim_setup.expanded_support_id = None;
                    }
                    SimCollectorTarget::Fixed if !app.sim_setup.supports.is_empty() => {
                        let idx = item_idx.min(app.sim_setup.supports.len() - 1);
                        app.sim_setup.active_support_idx = idx;
                        app.sim_setup.expanded_support_id = Some(app.sim_setup.supports[idx].id);
                        app.sim_setup.expanded_load_id = None;
                    }
                    _ => {}
                }
                if app.active_sim_collector == Some(target_kind) {
                    app.active_sim_collector = None;
                } else {
                    app.active_sim_collector = Some(target_kind);
                    let kind_name = if target_kind == SimCollectorTarget::Fixed { "Support" } else { "Load" };
                    app.toast = Some((false, format!("Click a 3D face in the viewport to assign {kind_name}")));
                }
            },
            span { class: "field-label", "Selection" }
            div { class: "collector-chips",
                if !has_selection {
                    span { class: "collector-placeholder", style: "flex: 1;", "Click face in viewport..." }
                    span {
                        style: "display: inline-flex; align-items: center; color: var(--text-muted); flex-shrink: 0;",
                        CadIconSvg { icon: CadIcon::Target, size: 14 }
                    }
                } else {
                    span { class: "collector-chip",
                        span {
                            style: "display: inline-flex; align-items: center; gap: 6px; min-width: 0; overflow: hidden;",
                            span { style: "display: inline-flex; align-items: center; flex-shrink: 0;",
                                CadIconSvg { icon: CadIcon::Face, size: 14 }
                            }
                            span { style: "overflow: hidden; text-overflow: ellipsis;", "{chip_text}" }
                        }
                        span {
                            style: "display: inline-flex; align-items: center; gap: 4px; flex-shrink: 0;",
                            CadIconSvg { icon: CadIcon::Target, size: 14 }
                            button {
                                class: "collector-chip-remove",
                                title: "{clear_title}",
                                onclick: move |evt| {
                                    evt.stop_propagation();
                                    let mut app = state.write();
                                    app.sim_setup.reconcile_legacy_sync();
                                    match target_kind {
                                        SimCollectorTarget::Load => {
                                            if app.sim_setup.loads.is_empty() {
                                                app.sim_setup.load_set.clear();
                                            } else {
                                                let idx = item_idx.min(app.sim_setup.loads.len() - 1);
                                                app.sim_setup.active_load_idx = idx;
                                                app.sim_setup.loads[idx].target.set_primary_face(String::new());
                                                app.sim_setup.sync_items_to_legacy();
                                            }
                                        }
                                        SimCollectorTarget::Fixed => {
                                            if app.sim_setup.supports.is_empty() {
                                                app.sim_setup.fixed_set.clear();
                                            } else {
                                                let idx = item_idx.min(app.sim_setup.supports.len() - 1);
                                                app.sim_setup.active_support_idx = idx;
                                                app.sim_setup.supports[idx].target.set_primary_face(String::new());
                                                app.sim_setup.sync_items_to_legacy();
                                            }
                                        }
                                        _ => {}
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
    }
}

fn render_target_geometry_inputs(
    key_prefix: &str,
    target: &SimTargetRegion,
    mut state: Signal<StudioState>,
    on_edit: impl Fn(&mut StudioState, Box<dyn FnOnce(&mut SimTargetRegion)>) + Clone + 'static,
) -> Element {
    let row_cls = flat_row_class();
    match target {
        SimTargetRegion::CircularPatch {
            center_mm,
            diameter_mm,
            ..
        } => {
            let on_c = on_edit.clone();
            rsx! {
                UnitExprInput {
                    key: "{key_prefix}-diam",
                    label: "Patch ØD".to_owned(),
                    value: format!("{diameter_mm:.1}"),
                    unit: "mm".to_owned(),
                    wrapper_class: row_cls,
                    on_input: move |raw: String| {
                        let mut app = state.write();
                        if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::LENGTH), Unit::Mm) && v > 0.0 {
                            on_edit(&mut app, Box::new(move |tgt| {
                                if let SimTargetRegion::CircularPatch { diameter_mm, .. } = tgt {
                                    *diameter_mm = v;
                                }
                            }));
                        }
                    },
                }
                {render_xyz_inputs(
                    &format!("{key_prefix}-c"),
                    ["Center X", "Center Y", "Center Z"],
                    *center_mm,
                    "mm",
                    Some(Dimension::LENGTH),
                    Unit::Mm,
                    None,
                    state,
                    move |app, axis_i, v| {
                        on_c(app, Box::new(move |tgt| {
                            if let SimTargetRegion::CircularPatch { center_mm, .. } = tgt {
                                center_mm[axis_i] = v;
                            }
                        }));
                    },
                )}
            }
        }
        SimTargetRegion::RectPatch {
            center_mm,
            width_mm,
            height_mm,
            ..
        } => {
            let on_w = on_edit.clone();
            let on_h = on_edit.clone();
            let on_c = on_edit;
            rsx! {
                UnitExprInput {
                    key: "{key_prefix}-w",
                    label: "Width W".to_owned(),
                    value: format!("{width_mm:.1}"),
                    unit: "mm".to_owned(),
                    wrapper_class: row_cls.clone(),
                    on_input: move |raw: String| {
                        let mut app = state.write();
                        if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::LENGTH), Unit::Mm) && v > 0.0 {
                            on_w(&mut app, Box::new(move |tgt| {
                                if let SimTargetRegion::RectPatch { width_mm, .. } = tgt {
                                    *width_mm = v;
                                }
                            }));
                        }
                    },
                }
                UnitExprInput {
                    label: "Height H".to_owned(),
                    value: format!("{height_mm:.1}"),
                    unit: "mm".to_owned(),
                    wrapper_class: row_cls,
                    on_input: move |raw: String| {
                        let mut app = state.write();
                        if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::LENGTH), Unit::Mm) && v > 0.0 {
                            on_h(&mut app, Box::new(move |tgt| {
                                if let SimTargetRegion::RectPatch { height_mm, .. } = tgt {
                                    *height_mm = v;
                                }
                            }));
                        }
                    },
                }
                {render_xyz_inputs(
                    &format!("{key_prefix}-rc"),
                    ["Center X", "Center Y", "Center Z"],
                    *center_mm,
                    "mm",
                    Some(Dimension::LENGTH),
                    Unit::Mm,
                    None,
                    state,
                    move |app, axis_i, v| {
                        on_c(app, Box::new(move |tgt| {
                            if let SimTargetRegion::RectPatch { center_mm, .. } = tgt {
                                center_mm[axis_i] = v;
                            }
                        }));
                    },
                )}
            }
        }
        SimTargetRegion::Point { pos_mm } => render_xyz_inputs(
            &format!("{key_prefix}-pt"),
            ["Point X", "Point Y", "Point Z"],
            *pos_mm,
            "mm",
            Some(Dimension::LENGTH),
            Unit::Mm,
            None,
            state,
            move |app, axis_i, v| {
                on_edit(
                    app,
                    Box::new(move |tgt| {
                        if let SimTargetRegion::Point { pos_mm } = tgt {
                            pos_mm[axis_i] = v;
                        }
                    }),
                );
            },
        ),
        _ => rsx! {},
    }
}

fn render_load_inspector(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: LiveMountedNodes,
    sim_setup: &SimSetupState,
    active_sim_collector: Option<SimCollectorTarget>,
    idx: usize,
) -> Element {
    let load_idx = if sim_setup.loads.is_empty() {
        0
    } else {
        idx.min(sim_setup.loads.len() - 1)
    };
    let ld_opt = sim_setup.loads.get(load_idx);
    let ld_kind = ld_opt.map_or(sim_setup.load_kind, |l| l.kind);
    let ld_dir = ld_opt.map_or(sim_setup.load_direction, |l| l.direction);
    let ld_force = ld_opt.map_or(sim_setup.load_force_n, |l| l.force_n);
    let ld_press = ld_opt.map_or(sim_setup.load_pressure_mpa, |l| l.pressure_mpa);
    let ld_torque = ld_opt.map_or(sim_setup.load_torque_nm, |l| l.torque_nm);
    let ld_csys = ld_opt.map_or(LoadCsys::Global, |l| l.csys);
    let ld_dist = ld_opt.map_or(ForceDistribution::Total, |l| l.distribution);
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
    let ld_owned = ld_opt.cloned();

    let entity_options: Vec<SelectOption> = [
        ("Faces", "faces"),
        ("Circular Patch (ØD)", "circular"),
        ("Rect Patch (W×H)", "rect"),
        ("Point", "point"),
        ("Body", "all_bodies"),
    ]
    .into_iter()
    .map(|(lbl, slug)| {
        SelectOption::new(lbl, lbl).with_semantic_id(format!("sim.load_target_kind.{slug}"))
    })
    .collect();
    let load_kind_options: Vec<SelectOption> = SimLoadKind::ALL
        .iter()
        .map(|k| {
            SelectOption::new(k.slug(), load_kind_display_label(*k))
                .with_semantic_id(format!("sim.load_kind.{}", k.slug()))
        })
        .collect();
    let load_dir_options: Vec<SelectOption> = SimLoadDirection::ALL
        .iter()
        .map(|d| {
            SelectOption::new(d.slug(), load_direction_display_label(*d))
                .with_semantic_id(format!("sim.load_direction.{}", d.slug()))
        })
        .collect();
    let basis_options = if ld_kind == SimLoadKind::DistributedForce {
        vec![
            SelectOption::new("total", "Total force").with_semantic_id("sim.load_basis.total"),
            SelectOption::new("traction", "Traction (MPa)")
                .with_semantic_id("sim.load_basis.traction"),
        ]
    } else {
        vec![SelectOption::new("total", "Total force").with_semantic_id("sim.load_basis.total")]
    };
    let basis_selected = match ld_dist {
        ForceDistribution::Total => "total",
        ForceDistribution::TractionMpa => "traction",
    };
    let frame_options = vec![
        SelectOption::new("global", "Global").with_semantic_id("sim.load_frame.global"),
        SelectOption::new("local", "Local").with_semantic_id("sim.load_frame.local"),
        SelectOption::new("cylindrical", "Cylindrical")
            .with_semantic_id("sim.load_frame.cylindrical"),
    ];
    let frame_selected = match ld_csys {
        LoadCsys::Global => "global",
        LoadCsys::LocalCartesian { .. } => "local",
        LoadCsys::Cylindrical { .. } => "cylindrical",
    };

    let show_face_collector = matches!(
        ld_target,
        SimTargetRegion::Faces(_)
            | SimTargetRegion::CircularPatch { .. }
            | SimTargetRegion::RectPatch { .. }
    );
    let chip_text = target_selection_chip_text(&ld_target, &sim_setup.load_set);
    let is_vector_force = matches!(
        ld_kind,
        SimLoadKind::DistributedForce | SimLoadKind::PointForce | SimLoadKind::RemoteForce
    );
    let show_frame = is_vector_force || ld_kind == SimLoadKind::Bearing;
    let mag_unit =
        if ld_kind == SimLoadKind::DistributedForce && ld_dist == ForceDistribution::TractionMpa {
            "MPa"
        } else {
            ld_kind.unit_label()
        };
    let force_mag =
        (ld_force[0] * ld_force[0] + ld_force[1] * ld_force[1] + ld_force[2] * ld_force[2]).sqrt();
    let scalar_value = match ld_kind {
        SimLoadKind::DistributedForce | SimLoadKind::PointForce | SimLoadKind::RemoteForce => {
            format_compact_scalar(force_mag)
        }
        SimLoadKind::Bearing => {
            format_compact_scalar(ld_opt.map_or(force_mag, |l| l.bearing_total_force_n))
        }
        SimLoadKind::Pressure | SimLoadKind::Hydrostatic => format!("{ld_press:.2}"),
        SimLoadKind::Torque => format!("{ld_torque:.1}"),
        SimLoadKind::Gravity => {
            let g = ld_opt.map_or([0.0, 0.0, -9.806_65], |l| l.gravity_m_s2);
            format!("{:.2}", (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt())
        }
        SimLoadKind::Centrifugal => format!("{:.1}", ld_opt.map_or(0.0, |l| l.omega_rad_s)),
    };
    let (dim, unit_kind) = load_scalar_dim_unit(ld_kind, ld_dist);
    let ld_kind_slug = ld_kind.slug();

    rsx! {
        div { class: "inspector-flat-section", style: "border-top: none;",
            {flat_section_head("Scope")}
            div { class: "inspector-flat-row field-row",
                span { class: "field-label", "Entity type" }
                PopoverSelect {
                    id: "sim.load_target_kind".to_owned(),
                    label: String::new(),
                    options: entity_options,
                    selected: entity_type_label(&ld_target).to_owned(),
                    compact: true,
                    preferred_width: Some(220.0),
                    on_select: move |label: String| {
                        let mut app = state.write();
                        let (fallback_face, default_center) = default_face_and_center(&app);
                        let item = ensure_load_at(&mut app, load_idx);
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
                            "Point" => SimTargetRegion::Point { pos_mm: default_center },
                            "Body" => SimTargetRegion::AllBodies,
                            _ => SimTargetRegion::Faces(if host_face.is_empty() { Vec::new() } else { vec![host_face] }),
                        };
                        commit_sim_item_edit(&mut app, &bridge);
                    },
                }
            }
            if show_face_collector {
                {render_selection_collector_row(
                    state,
                    bridge,
                    mounted_nodes,
                    "sim.load_set",
                    SimCollectorTarget::Load,
                    active_sim_collector,
                    load_idx,
                    chip_text,
                    "Clear Load Target",
                )}
            } else {
                {flat_readout_row("Selection", chip_text, false)}
            }
            {render_target_geometry_inputs(
                &format!("ld-tgt-{load_idx}"),
                &ld_target,
                state,
                move |app, mutate| {
                    let item = ensure_load_at(app, load_idx);
                    mutate(&mut item.target);
                    commit_sim_item_edit(app, &bridge);
                },
            )}
        }

        div { class: "inspector-flat-section",
            {flat_section_head("Definition")}
            div { class: "inspector-flat-row field-row",
                span { class: "field-label", "Load type" }
                PopoverSelect {
                    id: "sim.load_kind".to_owned(),
                    label: String::new(),
                    options: load_kind_options,
                    selected: ld_kind.slug().to_owned(),
                    compact: true,
                    preferred_width: Some(220.0),
                    on_select: move |val: String| {
                        if let Some(kind) = SimLoadKind::ALL.into_iter().find(|k| {
                            k.slug() == val || k.label() == val || load_kind_display_label(*k) == val
                        }) {
                            let mut app = state.write();
                            let item = ensure_load_at(&mut app, load_idx);
                            item.kind = kind;
                            if matches!(kind, SimLoadKind::Gravity | SimLoadKind::Centrifugal) {
                                item.target = SimTargetRegion::AllBodies;
                            }
                            commit_sim_item_edit(&mut app, &bridge);
                        }
                    },
                }
            }
            if ld_kind == SimLoadKind::DistributedForce {
                {flat_readout_row_with_id(
                    "sim.load_distribution",
                    mounted_nodes,
                    state,
                    "Distribution",
                    "Uniform".to_owned(),
                    false,
                )}
            }
            if is_vector_force {
                div { class: "inspector-flat-row field-row",
                    span { class: "field-label", "Force basis" }
                    PopoverSelect {
                        id: "sim.load_force_basis".to_owned(),
                        label: String::new(),
                        options: basis_options,
                        selected: basis_selected.to_owned(),
                        compact: true,
                        preferred_width: Some(220.0),
                        on_select: move |val: String| {
                            let mut app = state.write();
                            ensure_load_at(&mut app, load_idx).distribution = if val == "traction" {
                                ForceDistribution::TractionMpa
                            } else {
                                ForceDistribution::Total
                            };
                            commit_sim_item_edit(&mut app, &bridge);
                        },
                    }
                }
            }
            if is_vector_force && ld_dir == SimLoadDirection::CustomVector {
                {render_xyz_inputs(
                    &format!("ld-vec-{load_idx}"),
                    ["Fx", "Fy", "Fz"],
                    ld_force,
                    mag_unit,
                    dim,
                    unit_kind,
                    Some("sim.force_fz"),
                    state,
                    move |app, axis_i, v| {
                        ensure_load_at(app, load_idx).force_n[axis_i] = v;
                        commit_sim_item_edit(app, &bridge);
                    },
                )}
            } else {
                UnitExprInput {
                    key: "load-mag-{load_idx}-{ld_kind_slug}-{basis_selected}",
                    id: Some("sim.force_fz".to_owned()),
                    label: "Magnitude".to_owned(),
                    value: scalar_value,
                    unit: mag_unit.to_owned(),
                    wrapper_class: flat_row_class(),
                    on_input: move |raw: String| {
                        let mut app = state.write();
                        if let Ok(v) = app.eval_inline_expr(&raw, dim, unit_kind) {
                            apply_load_magnitude_scalar(ensure_load_at(&mut app, load_idx), v);
                            commit_sim_item_edit(&mut app, &bridge);
                        }
                    },
                    on_commit: move |raw: String| {
                        let mut app = state.write();
                        match app.eval_inline_expr(&raw, dim, unit_kind) {
                            Ok(v) => {
                                apply_load_magnitude_scalar(ensure_load_at(&mut app, load_idx), v);
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                            Err(err) => app.toast = Some((true, format!("{err}"))),
                        }
                    },
                }
            }
            if show_frame {
                div { class: "inspector-flat-row field-row",
                    span { class: "field-label", "Frame" }
                    PopoverSelect {
                        id: "sim.load_frame".to_owned(),
                        label: String::new(),
                        options: frame_options,
                        selected: frame_selected.to_owned(),
                        compact: true,
                        preferred_width: Some(220.0),
                        on_select: move |val: String| {
                            let mut app = state.write();
                            ensure_load_at(&mut app, load_idx).csys = match val.as_str() {
                                "local" => LoadCsys::LocalCartesian {
                                    origin_mm: [0.0; 3],
                                    x_axis: [1.0, 0.0, 0.0],
                                    z_axis: [0.0, 0.0, 1.0],
                                },
                                "cylindrical" => LoadCsys::Cylindrical {
                                    origin_mm: [0.0; 3],
                                    axis_dir: [0.0, 0.0, 1.0],
                                },
                                _ => LoadCsys::Global,
                            };
                            commit_sim_item_edit(&mut app, &bridge);
                        },
                    }
                }
            }
            if is_vector_force {
                div { class: "inspector-flat-row field-row",
                    span { class: "field-label", "Direction" }
                    PopoverSelect {
                        id: "sim.load_direction".to_owned(),
                        label: String::new(),
                        options: load_dir_options,
                        selected: ld_dir.slug().to_owned(),
                        compact: true,
                        preferred_width: Some(220.0),
                        on_select: move |val: String| {
                            if let Some(dir) = SimLoadDirection::ALL.into_iter().find(|d| {
                                d.slug() == val || d.label() == val || load_direction_display_label(*d) == val
                            }) {
                                let mut app = state.write();
                                let item = ensure_load_at(&mut app, load_idx);
                                let f = item.force_n;
                                let mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt().max(1.0);
                                item.direction = dir;
                                if let Some(u) = dir.cardinal_unit() {
                                    item.force_n = [u[0] * mag, u[1] * mag, u[2] * mag];
                                }
                                commit_sim_item_edit(&mut app, &bridge);
                            }
                        },
                    }
                }
            }
            if let Some(ref ld) = ld_owned {
                {render_load_kind_specific_fields(state, bridge, mounted_nodes, load_idx, ld)}
            }
        }

        div { class: "inspector-flat-section",
            {flat_section_head("Display")}
            div { class: "inspector-flat-row field-row",
                span { class: "field-label", "Load arrows" }
                PopoverSelect {
                    id: "sim.load_arrows_visible".to_owned(),
                    label: String::new(),
                    options: vec![
                        SelectOption::new("visible", "Visible").with_semantic_id("sim.load_arrows.visible"),
                        SelectOption::new("hidden", "Hidden").with_semantic_id("sim.load_arrows.hidden"),
                    ],
                    selected: if sim_setup.load_glyphs_visible { "visible".to_owned() } else { "hidden".to_owned() },
                    compact: true,
                    preferred_width: Some(220.0),
                    on_select: move |val: String| {
                        let mut app = state.write();
                        app.sim_setup.load_glyphs_visible = val == "visible";
                        app.update_sim_overlay_arrows();
                        app.bump_sketch_revision();
                        sync_bridge(&bridge.read(), &app);
                    },
                }
            }
        }
        SimLoadDraftBar {
            load_idx,
            current: ld_owned.clone(),
        }
    }
}

fn render_load_kind_specific_fields(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: LiveMountedNodes,
    load_idx: usize,
    ld: &SimLoadItem,
) -> Element {
    let row_cls = flat_row_class();
    match ld.kind {
        SimLoadKind::Hydrostatic => rsx! {
            UnitExprInput {
                key: "hydro-rho-{load_idx}",
                label: "Fluid density".to_owned(),
                value: format!("{:.0}", ld.fluid_density_kg_m3),
                unit: "kg/m³".to_owned(),
                wrapper_class: row_cls,
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
                        && v >= 0.0
                    {
                        ensure_load_at(&mut app, load_idx).fluid_density_kg_m3 = v;
                        commit_sim_item_edit(&mut app, &bridge);
                    }
                },
            }
            div { class: "checkbox-group", style: "display: flex; flex-direction: row; flex-wrap: wrap; gap: 10px;",
                {render_checkbox_toggle(
                    format!("hydro-comp-{load_idx}"),
                    None,
                    mounted_nodes,
                    state,
                    "Compressive only",
                    ld.compressive_only,
                    Callback::new(move |_| {
                        let mut app = state.write();
                        let item = ensure_load_at(&mut app, load_idx);
                        item.compressive_only = !item.compressive_only;
                        commit_sim_item_edit(&mut app, &bridge);
                    }),
                )}
            }
        },
        SimLoadKind::Bearing => rsx! {
            div { class: "inspector-flat-row field-row",
                span { class: "field-label", "Profile" }
                PopoverSelect {
                    id: "sim.bearing_profile".to_owned(),
                    label: String::new(),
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
                        ensure_load_at(&mut app, load_idx).bearing_profile = if lbl == "Parabolic" {
                            BearingProfile::Parabolic
                        } else {
                            BearingProfile::Cosine
                        };
                        commit_sim_item_edit(&mut app, &bridge);
                    },
                }
            }
        },
        SimLoadKind::Torque => rsx! {
            div { class: "inspector-flat-row field-row",
                span { class: "field-label", "Coupling" }
                PopoverSelect {
                    id: "sim.torque_coupling".to_owned(),
                    label: String::new(),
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
                        ensure_load_at(&mut app, load_idx).torque_coupling = match lbl.as_str() {
                            "Rigid RBE2" => TorqueCoupling::RigidRbe2,
                            "Distributing RBE3" => TorqueCoupling::DistributingRbe3,
                            _ => TorqueCoupling::ConsistentCouple,
                        };
                        commit_sim_item_edit(&mut app, &bridge);
                    },
                }
            }
        },
        SimLoadKind::RemoteForce => rsx! {
            {render_xyz_inputs(
                &format!("rem-m-{load_idx}"),
                ["Moment Mx", "Moment My", "Moment Mz"],
                ld.remote_moment_nm,
                "N·m",
                Some(Dimension::DIMENSIONLESS),
                Unit::Dimensionless,
                None,
                state,
                move |app, axis_i, v| {
                    ensure_load_at(app, load_idx).remote_moment_nm[axis_i] = v;
                    commit_sim_item_edit(app, &bridge);
                },
            )}
            {render_xyz_inputs(
                &format!("rem-ref-{load_idx}"),
                ["Ref X", "Ref Y", "Ref Z"],
                ld.ref_point_mm,
                "mm",
                Some(Dimension::LENGTH),
                Unit::Mm,
                None,
                state,
                move |app, axis_i, v| {
                    ensure_load_at(app, load_idx).ref_point_mm[axis_i] = v;
                    commit_sim_item_edit(app, &bridge);
                },
            )}
        },
        SimLoadKind::Centrifugal => rsx! {
            UnitExprInput {
                key: "cent-alpha-{load_idx}",
                label: "Alpha α".to_owned(),
                value: format!("{:.1}", ld.alpha_rad_s2),
                unit: "rad/s²".to_owned(),
                wrapper_class: row_cls,
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless) {
                        ensure_load_at(&mut app, load_idx).alpha_rad_s2 = v;
                        commit_sim_item_edit(&mut app, &bridge);
                    }
                },
            }
        },
        _ => rsx! {},
    }
}

fn load_scalar_dim_unit(
    kind: SimLoadKind,
    distribution: ForceDistribution,
) -> (Option<Dimension>, Unit) {
    match kind {
        SimLoadKind::DistributedForce if distribution == ForceDistribution::TractionMpa => {
            (Some(Dimension::PRESSURE), Unit::MegaPascal)
        }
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

fn apply_load_magnitude_scalar(item: &mut SimLoadItem, v: f64) {
    match item.kind {
        SimLoadKind::DistributedForce | SimLoadKind::PointForce | SimLoadKind::RemoteForce => {
            if let Some(u) = item.direction.cardinal_unit() {
                let next_f = [u[0] * v, u[1] * v, u[2] * v];
                item.force_n = next_f;
                if v < 0.0 {
                    item.direction = SimLoadDirection::from_force_vector(next_f);
                }
            } else {
                item.force_n = [0.0, 0.0, -v.abs()];
            }
        }
        SimLoadKind::Bearing => item.bearing_total_force_n = v,
        SimLoadKind::Pressure | SimLoadKind::Hydrostatic => item.pressure_mpa = v,
        SimLoadKind::Torque => item.torque_nm = v,
        SimLoadKind::Gravity => item.gravity_m_s2 = [0.0, 0.0, -v.abs()],
        SimLoadKind::Centrifugal => item.omega_rad_s = v,
    }
}

fn render_support_inspector(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: LiveMountedNodes,
    sim_setup: &SimSetupState,
    active_sim_collector: Option<SimCollectorTarget>,
    idx: usize,
) -> Element {
    let sup_idx = if sim_setup.supports.is_empty() {
        0
    } else {
        idx.min(sim_setup.supports.len() - 1)
    };
    let sup_opt = sim_setup.supports.get(sup_idx);
    let sup_kind = sup_opt.map_or(SimSupportKind::Fixed, |s| s.kind);
    let sup_target = sup_opt.map_or_else(
        || {
            SimTargetRegion::Faces(if sim_setup.fixed_set.trim().is_empty() {
                Vec::new()
            } else {
                vec![sim_setup.fixed_set.clone()]
            })
        },
        |s| s.target.clone(),
    );
    let chip_text = target_selection_chip_text(&sup_target, &sim_setup.fixed_set);
    let support_kind_options: Vec<SelectOption> = SimSupportKind::ALL
        .iter()
        .map(|k| {
            SelectOption::new(k.slug(), support_kind_display_label(*k))
                .with_semantic_id(format!("sim.support_kind.{}", k.slug()))
        })
        .collect();
    let dof_summary = support_dof_summary(sup_opt);
    let sup_owned = sup_opt.cloned();
    let row_cls = flat_row_class();

    rsx! {
        div { class: "inspector-flat-section", style: "border-top: none;",
            {flat_section_head("Scope")}
            {flat_readout_row_with_id(
                "sim.support.entity_type",
                mounted_nodes,
                state,
                "Entity type",
                entity_type_label(&sup_target).to_owned(),
                false,
            )}
            {render_selection_collector_row(
                state,
                bridge,
                mounted_nodes,
                "sim.fixed_set",
                SimCollectorTarget::Fixed,
                active_sim_collector,
                sup_idx,
                chip_text,
                "Clear Support Target",
            )}
        }

        div { class: "inspector-flat-section",
            {flat_section_head("Definition")}
            div { class: "inspector-flat-row field-row",
                span { class: "field-label", "Support type" }
                PopoverSelect {
                    id: "sim.support.kind".to_owned(),
                    label: String::new(),
                    options: support_kind_options,
                    selected: sup_kind.slug().to_owned(),
                    compact: true,
                    preferred_width: Some(220.0),
                    on_select: move |val: String| {
                        if let Some(kind) = SimSupportKind::ALL.into_iter().find(|k| {
                            k.slug() == val || k.label() == val || support_kind_display_label(*k) == val
                        }) {
                            let mut app = state.write();
                            ensure_support_at(&mut app, sup_idx).kind = kind;
                            commit_sim_item_edit(&mut app, &bridge);
                        }
                    },
                }
            }
            {flat_readout_row("Constrained DOFs", dof_summary, true)}
            if let Some(ref sup) = sup_owned {
                match sup.kind {
                    SimSupportKind::Pin => rsx! {
                        div { class: "checkbox-group", style: "display: flex; flex-direction: row; flex-wrap: wrap; gap: 10px;",
                            for (dof_idx, dof_lbl, checked) in [
                                (0_usize, "Radial", sup.radial_fixed),
                                (1_usize, "Axial", sup.axial_fixed),
                                (2_usize, "Tangential", sup.tangential_fixed),
                            ] {
                                {render_checkbox_toggle(
                                    format!("pin-dof-{sup_idx}-{dof_idx}"),
                                    None,
                                    mounted_nodes,
                                    state,
                                    dof_lbl,
                                    checked,
                                    Callback::new(move |_| {
                                        let mut app = state.write();
                                        let item = ensure_support_at(&mut app, sup_idx);
                                        match dof_idx {
                                            0 => item.radial_fixed = !item.radial_fixed,
                                            1 => item.axial_fixed = !item.axial_fixed,
                                            _ => item.tangential_fixed = !item.tangential_fixed,
                                        }
                                        commit_sim_item_edit(&mut app, &bridge);
                                    }),
                                )}
                            }
                        }
                    },
                    SimSupportKind::PrescribedDisplacement => rsx! {
                        div { class: "checkbox-group", style: "display: flex; flex-direction: row; flex-wrap: wrap; gap: 10px;",
                            for (axis_i, axis_lbl) in [(0_usize, "Fix X"), (1_usize, "Fix Y"), (2_usize, "Fix Z")] {
                                {render_checkbox_toggle(
                                    format!("pdisp-fix-{sup_idx}-{axis_i}"),
                                    None,
                                    mounted_nodes,
                                    state,
                                    axis_lbl,
                                    sup.fix_xyz[axis_i],
                                    Callback::new(move |_| {
                                        let mut app = state.write();
                                        let item = ensure_support_at(&mut app, sup_idx);
                                        item.fix_xyz[axis_i] = !item.fix_xyz[axis_i];
                                        commit_sim_item_edit(&mut app, &bridge);
                                    }),
                                )}
                            }
                        }
                        {render_xyz_inputs(
                            &format!("pdisp-val-{sup_idx}"),
                            ["dx", "dy", "dz"],
                            sup.disp_mm,
                            "mm",
                            Some(Dimension::LENGTH),
                            Unit::Mm,
                            None,
                            state,
                            move |app, axis_i, v| {
                                ensure_support_at(app, sup_idx).disp_mm[axis_i] = v;
                                commit_sim_item_edit(app, &bridge);
                            },
                        )}
                    },
                    SimSupportKind::ElasticWinkler => rsx! {
                        for (is_normal, lbl, val) in [
                            (true, "k_n", sup.k_n_n_mm3),
                            (false, "k_t", sup.k_t_n_mm3),
                        ] {
                            UnitExprInput {
                                key: "winkler-{sup_idx}-{lbl}",
                                label: lbl.to_owned(),
                                value: format!("{val:.2}"),
                                unit: "N/mm³".to_owned(),
                                wrapper_class: row_cls.clone(),
                                on_input: move |raw: String| {
                                    let mut app = state.write();
                                    if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
                                        && v >= 0.0
                                    {
                                        let item = ensure_support_at(&mut app, sup_idx);
                                        if is_normal { item.k_n_n_mm3 = v; } else { item.k_t_n_mm3 = v; }
                                        commit_sim_item_edit(&mut app, &bridge);
                                    }
                                },
                            }
                        }
                    },
                    _ => rsx! {},
                }
            }
        }
        SimSupportDraftBar {
            sup_idx,
            current: sup_owned.clone(),
        }
    }
}

fn support_dof_summary(sup_opt: Option<&SimSupportItem>) -> String {
    let Some(sup) = sup_opt else {
        return "UX, UY, UZ = 0".to_owned();
    };
    match sup.kind {
        SimSupportKind::Fixed => "UX, UY, UZ = 0".to_owned(),
        SimSupportKind::Roller => "U · n = 0 (normal)".to_owned(),
        SimSupportKind::Symmetry => "U · n = 0 (symmetry)".to_owned(),
        SimSupportKind::Pin => {
            let mut parts = Vec::new();
            if sup.radial_fixed {
                parts.push("Ur");
            }
            if sup.axial_fixed {
                parts.push("Uz");
            }
            if sup.tangential_fixed {
                parts.push("Uθ");
            }
            if parts.is_empty() {
                "Free".to_owned()
            } else {
                format!("{} = 0", parts.join(", "))
            }
        }
        SimSupportKind::PrescribedDisplacement => {
            let mut parts = Vec::new();
            for (i, ax) in ["UX", "UY", "UZ"].into_iter().enumerate() {
                if sup.fix_xyz[i] {
                    parts.push(format!("{ax} = {:.2}", sup.disp_mm[i]));
                }
            }
            if parts.is_empty() {
                "Free".to_owned()
            } else {
                format!("{} mm", parts.join(", "))
            }
        }
        SimSupportKind::ElasticWinkler => {
            format!("kn {:.1}, kt {:.1} N/mm³", sup.k_n_n_mm3, sup.k_t_n_mm3)
        }
    }
}

fn render_global_mesh_inspector(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: LiveMountedNodes,
    sim_setup: &SimSetupState,
    headless_sync: bool,
) -> Element {
    let order_selected = match sim_setup.element_order {
        ElementOrder::Tet4 => "tet4",
        ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => "tet10",
    };
    let order_options = vec![
        SelectOption::new("tet4", "Tet4 · Linear").with_semantic_id("sim.order.tet4"),
        SelectOption::new("tet10", "Tet10 · Quadratic").with_semantic_id("sim.order.tet10"),
    ];
    let is_patch = |t: &SimTargetRegion| {
        matches!(
            t,
            SimTargetRegion::CircularPatch { .. } | SimTargetRegion::RectPatch { .. }
        )
    };
    let auto_patch_count = sim_setup
        .supports
        .iter()
        .filter(|s| s.enabled && is_patch(&s.target))
        .count()
        + sim_setup
            .loads
            .iter()
            .filter(|l| l.enabled && is_patch(&l.target))
            .count();
    let total_mesh_ctrl_count = auto_patch_count + sim_setup.mesh_controls.len();

    rsx! {
        div { class: "inspector-flat-section", style: "border-top: none;",
            {flat_section_head("Elements")}
            {flat_readout_row("Type", "Tetrahedral".to_owned(), false)}
            div { class: "inspector-flat-row field-row",
                span { class: "field-label", "Order" }
                PopoverSelect {
                    id: "sim.element_order".to_owned(),
                    label: String::new(),
                    options: order_options,
                    selected: order_selected.to_owned(),
                    compact: true,
                    preferred_width: Some(220.0),
                    on_select: move |order: String| {
                        let mut app = state.write();
                        let _ = app.dispatch_human_action(&StudioAction::SimSetElementOrder { order });
                        sync_bridge(&bridge.read(), &app);
                    },
                }
            }
        }

        div { class: "inspector-flat-section",
            {flat_section_head("Sizing")}
            {flat_readout_row_with_id(
                "sim.mesh.method",
                mounted_nodes,
                state,
                "Method",
                "Automatic".to_owned(),
                false,
            )}
            if total_mesh_ctrl_count > 0 {
                div {
                    id: "sim.mesh_controls.count",
                    "data-semantic-id": "sim.mesh_controls.count",
                    class: "inspector-flat-row readout-row",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "sim.mesh_controls.count", evt.data());
                    },
                    span { class: "field-label", "Local controls" }
                    span { class: "field-value mono", "{total_mesh_ctrl_count} active" }
                }
            }
            if let Some(ref mesh) = sim_setup.last_fea_mesh {
                {flat_readout_row(
                    "Last mesh",
                    format!("{} nodes · {} elems", mesh.nodes.len(), mesh.elements.len()),
                    true,
                )}
            }
            button {
                id: "sim.mesh.generate",
                "data-semantic-id": "sim.mesh.generate",
                class: "secondary-btn",
                style: "width: 100%; margin-top: 4px;",
                disabled: sim_setup.is_solving,
                onmounted: move |evt| {
                    register_mounted_node(mounted_nodes, state, "sim.mesh.generate", evt.data());
                },
                onclick: move |_| dispatch_sim_mesh(state, bridge, headless_sync),
                if sim_setup.is_solving { "Meshing..." } else { "Generate Mesh" }
            }
        }
    }
}

fn render_mesh_control_inspector(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: LiveMountedNodes,
    sim_setup: &SimSetupState,
    idx: usize,
    headless_sync: bool,
) -> Element {
    let Some(mc) = sim_setup.mesh_controls.get(idx) else {
        return rsx! {
            div { class: "inspector-flat-section", style: "border-top: none;",
                {flat_section_head("Sizing")}
                {flat_readout_row("Status", "No local mesh control selected".to_owned(), false)}
            }
        };
    };
    let row_cls = flat_row_class();
    let sel_text = target_selection_chip_text(&mc.target, "");
    let show_radius = mc.radius_mm.is_some() || matches!(mc.target, SimTargetRegion::Point { .. });
    let radius_val = mc.radius_mm.unwrap_or(mc.target_edge_mm * 4.0);

    rsx! {
        div { class: "inspector-flat-section", style: "border-top: none;",
            {flat_section_head("Scope")}
            {flat_readout_row("Entity type", entity_type_label(&mc.target).to_owned(), false)}
            {flat_readout_row(
                "Selection",
                if sel_text.is_empty() { "Unassigned".to_owned() } else { sel_text },
                false,
            )}
            {render_target_geometry_inputs(
                &format!("mc-tgt-{idx}"),
                &mc.target,
                state,
                move |app, mutate| {
                    if let Some(item) = app.sim_setup.mesh_controls.get_mut(idx) {
                        mutate(&mut item.target);
                        sync_bridge(&bridge.read(), app);
                    }
                },
            )}
        }

        div { class: "inspector-flat-section",
            {flat_section_head("Sizing")}
            UnitExprInput {
                key: "mc-edge-{idx}",
                id: Some("sim.mesh_control.edge".to_owned()),
                label: "Target edge".to_owned(),
                value: format!("{:.2}", mc.target_edge_mm),
                unit: "mm".to_owned(),
                wrapper_class: row_cls.clone(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::LENGTH), Unit::Mm)
                        && v > 0.0
                        && let Some(item) = app.sim_setup.mesh_controls.get_mut(idx)
                    {
                        item.target_edge_mm = v;
                        sync_bridge(&bridge.read(), &app);
                    }
                },
            }
            UnitExprInput {
                key: "mc-growth-{idx}",
                id: Some("sim.mesh_control.growth".to_owned()),
                label: "Growth rate".to_owned(),
                value: format!("{:.2}", mc.growth_rate),
                unit: "ratio".to_owned(),
                wrapper_class: row_cls.clone(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
                        && v > 1.0
                        && let Some(item) = app.sim_setup.mesh_controls.get_mut(idx)
                    {
                        item.growth_rate = v;
                        sync_bridge(&bridge.read(), &app);
                    }
                },
            }
            if show_radius {
                UnitExprInput {
                    key: "mc-radius-{idx}",
                    id: Some("sim.mesh_control.radius".to_owned()),
                    label: "Radius".to_owned(),
                    value: format!("{radius_val:.1}"),
                    unit: "mm".to_owned(),
                    wrapper_class: row_cls,
                    on_input: move |raw: String| {
                        let mut app = state.write();
                        if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::LENGTH), Unit::Mm)
                            && v > 0.0
                            && let Some(item) = app.sim_setup.mesh_controls.get_mut(idx)
                        {
                            item.radius_mm = Some(v);
                            sync_bridge(&bridge.read(), &app);
                        }
                    },
                }
            }
            button {
                id: "sim.mesh.generate",
                "data-semantic-id": "sim.mesh.generate",
                class: "secondary-btn",
                style: "width: 100%; margin-top: 4px;",
                disabled: sim_setup.is_solving,
                onmounted: move |evt| {
                    register_mounted_node(mounted_nodes, state, "sim.mesh.generate", evt.data());
                },
                onclick: move |_| dispatch_sim_mesh(state, bridge, headless_sync),
                if sim_setup.is_solving { "Meshing..." } else { "Generate Mesh" }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_material_prop_input(
    mut state: Signal<StudioState>,
    bid: BodyId,
    first_body_id: Option<BodyId>,
    key_str: String,
    sem_id: &'static str,
    label: &'static str,
    value: String,
    unit_lbl: &'static str,
    dim: Option<Dimension>,
    unit: Unit,
    prop_slot: u8,
) -> Element {
    let apply_if_valid = move |app: &mut StudioState, v: f64| -> Result<(), String> {
        match prop_slot {
            0 if v > 0.0 => {
                app.sim_setup
                    .update_body_material_props(bid, first_body_id, Some(v), None, None);
                Ok(())
            }
            1 if (0.01..0.49).contains(&v) => {
                app.sim_setup
                    .update_body_material_props(bid, first_body_id, None, Some(v), None);
                Ok(())
            }
            2 if v > 0.0 => {
                app.sim_setup
                    .update_body_material_props(bid, first_body_id, None, None, Some(v));
                Ok(())
            }
            0 => Err(format!("Young's modulus must be positive, got {v}")),
            1 => Err(format!("Poisson ratio must be in (0.01, 0.49), got {v}")),
            _ => Err(format!("Yield strength must be positive, got {v}")),
        }
    };
    rsx! {
        UnitExprInput {
            key: "{key_str}",
            id: Some(sem_id.to_owned()),
            label: label.to_owned(),
            value: value,
            unit: unit_lbl.to_owned(),
            wrapper_class: flat_row_class(),
            on_input: move |raw: String| {
                let mut app = state.write();
                if let Ok(v) = app.eval_inline_expr(&raw, dim, unit) {
                    let _ = apply_if_valid(&mut app, v);
                }
            },
            on_commit: move |raw: String| {
                let mut app = state.write();
                match app.eval_inline_expr(&raw, dim, unit) {
                    Ok(v) => {
                        if let Err(msg) = apply_if_valid(&mut app, v) {
                            app.toast = Some((true, msg));
                        }
                    }
                    Err(err) => app.toast = Some((true, format!("{err}"))),
                }
            },
        }
    }
}

fn render_material_inspector(
    mut state: Signal<StudioState>,
    mounted_nodes: LiveMountedNodes,
    sim_setup: &SimSetupState,
    sim_body_rows: &[(u64, String)],
    idx: usize,
) -> Element {
    let (raw_bid, body_name) = sim_body_rows
        .get(idx)
        .cloned()
        .or_else(|| sim_body_rows.first().cloned())
        .unwrap_or((1, "Body 1".to_owned()));
    let bid = BodyId(raw_bid);
    let first_body_id = sim_body_rows.first().map(|(id, _)| BodyId(*id));
    let mat = sim_setup.effective_material_for_body(bid);
    let mat_slug = mat.material_id.clone();
    let mat_name = mat.material_name.clone();

    rsx! {
        div { class: "inspector-flat-section", style: "border-top: none;",
            {flat_section_head("Assignment")}
            {flat_readout_row("Scope", body_name, false)}
            div { class: "inspector-flat-row field-row",
                span { class: "field-label", "Material" }
                button {
                    id: "sim.material",
                    "data-semantic-id": "sim.material",
                    class: "popover-select-trigger compact material-picker-trigger",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "sim.material", evt.data());
                    },
                    onclick: move |_| {
                        let mut app = state.write();
                        app.open_popover_id = None;
                        app.sim_setup.material_modal_target_body = Some(bid);
                        app.material_library_modal.open = true;
                        app.material_library_modal.category = "all".to_owned();
                        app.material_library_modal.search.clear();
                        app.material_library_modal.preview_slug = mat_slug.clone();
                    },
                    span { class: "popover-select-value", "{mat_name}" }
                    span { class: "popover-select-caret", "▾" }
                }
            }
            {render_material_prop_input(
                state,
                bid,
                first_body_id,
                format!("mat-e-{raw_bid}"),
                "sim.material.e",
                "Young's Modulus (E)",
                format!("{:.0}", mat.youngs_modulus_mpa),
                "MPa",
                Some(Dimension::PRESSURE),
                Unit::MegaPascal,
                0,
            )}
            {render_material_prop_input(
                state,
                bid,
                first_body_id,
                format!("mat-nu-{raw_bid}"),
                "sim.material.nu",
                "Poisson's Ratio (ν)",
                format!("{:.3}", mat.poissons_ratio),
                "ratio",
                Some(Dimension::DIMENSIONLESS),
                Unit::Dimensionless,
                1,
            )}
            {render_material_prop_input(
                state,
                bid,
                first_body_id,
                format!("mat-y-{raw_bid}"),
                "sim.material.yield",
                "Yield Strength (σy)",
                format!("{:.1}", mat.yield_strength_mpa),
                "MPa",
                Some(Dimension::PRESSURE),
                Unit::MegaPascal,
                2,
            )}
            {flat_readout_row("Density (ρ)", format!("{:.0} kg/m³", mat.density_kg_m3), true)}
            {flat_readout_row("Conductivity (k)", format!("{:.1} W/m·K", mat.thermal_conductivity), true)}
            {flat_readout_row("CTE (α)", format!("{:.2e} /K", mat.cte), true)}
        }
    }
}

fn render_geometry_body_inspector(
    state: Signal<StudioState>,
    sim_setup: &SimSetupState,
    sim_body_rows: &[(u64, String)],
    body_id: u64,
) -> Element {
    let bid = BodyId(body_id);
    let body_name = sim_body_rows
        .iter()
        .find(|(id, _)| *id == body_id)
        .map_or_else(|| format!("Body {body_id}"), |(_, n)| n.clone());
    let mat = sim_setup.effective_material_for_body(bid);
    let body_mass = {
        let app = state.read();
        app.last_eval.as_ref().and_then(|eval| {
            eval.bodies.get(&bid).map(|b| b.mass.clone()).or_else(|| {
                (sim_body_rows.len() <= 1)
                    .then(|| eval.bodies.values().next().map(|b| b.mass.clone()))
                    .flatten()
            })
        })
    };
    let (vol_str, mass_str, area_str) = body_mass.map_or_else(
        || ("—".to_owned(), "—".to_owned(), "—".to_owned()),
        |mp| {
            let vol_cm3 = mp.volume / 1000.0;
            let mass_g = vol_cm3 * (mat.density_kg_m3 / 1000.0);
            let m_txt = if mass_g >= 1000.0 {
                format!("{:.3} kg", mass_g / 1000.0)
            } else {
                format!("{mass_g:.1} g")
            };
            (
                format!("{vol_cm3:.2} cm³"),
                m_txt,
                format!("{:.1} cm²", mp.surface_area / 100.0),
            )
        },
    );

    rsx! {
        div { class: "inspector-flat-section", style: "border-top: none;",
            {flat_section_head("Participation")}
            {flat_readout_row("Body", body_name, false)}
            {flat_readout_row("Role", "Included solid".to_owned(), false)}
            {flat_readout_row("Material", mat.material_name, false)}
            {flat_readout_row("Volume", vol_str, true)}
            {flat_readout_row("Mass", mass_str, true)}
            {flat_readout_row("Surface area", area_str, true)}
        }
    }
}

fn render_study_settings_inspector(
    state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    sim_setup: &SimSetupState,
    active_sim_collector: Option<SimCollectorTarget>,
) -> Element {
    let order_label = match sim_setup.element_order {
        ElementOrder::Tet4 => "Tet4 · Linear",
        ElementOrder::Tet10Straight => "Tet10 · Quadratic",
        ElementOrder::Tet10Curved => "Tet10 · Curved",
    };
    let enabled_supports = sim_setup.supports.iter().filter(|s| s.enabled).count();
    let enabled_loads = sim_setup.loads.iter().filter(|l| l.enabled).count();

    rsx! {
        div { class: "inspector-flat-section", style: "border-top: none;",
            {flat_section_head("Study")}
            SimStudyTypeSelector { study_kind: sim_setup.study_kind }
            {flat_readout_row("Element order", order_label.to_owned(), false)}
            {flat_readout_row(
                "Boundary inputs",
                format!("{enabled_supports} supports · {enabled_loads} loads"),
                true,
            )}
        }

        div { class: "inspector-flat-section",
            {flat_section_head("Parameters")}
            match sim_setup.study_kind {
                SimStudyKind::Static => rsx! {
                    {flat_readout_row("Formulation", "Linear isotropic elastic".to_owned(), false)}
                    {flat_readout_row("Solver", "Sparse direct FP64".to_owned(), false)}
                },
                SimStudyKind::Modal => rsx! {
                    {flat_readout_row("Mode count", "4 lowest undamped".to_owned(), false)}
                    {flat_readout_row(
                        "Support mode",
                        if enabled_supports == 0 { "Free-free".to_owned() } else { "Constrained".to_owned() },
                        false,
                    )}
                },
                SimStudyKind::Buckling => rsx! {
                    {flat_readout_row("Formulation", "Linearized eigenvalue".to_owned(), false)}
                    {flat_readout_row("Buckling modes", "3 lowest critical".to_owned(), false)}
                },
                SimStudyKind::HAdaptive => rsx! {
                    {flat_readout_row("Target measure", "Von Mises stress".to_owned(), false)}
                    {flat_readout_row("Tolerance", "5.0% Δmax".to_owned(), true)}
                    {flat_readout_row("Refinement", "3 passes · 0.72× ratio".to_owned(), true)}
                },
                SimStudyKind::Orthotropic => rsx! {
                    {flat_readout_row("Material axes", "Global (X, Y, Z)".to_owned(), false)}
                    {flat_readout_row("Failure index", "Tsai-Wu".to_owned(), false)}
                },
                SimStudyKind::Thermal | SimStudyKind::ThermoMech => {
                    sim_thermal_section(state, bridge, sim_setup, active_sim_collector)
                }
                SimStudyKind::Simp => sim_simp_section(state, bridge, sim_setup),
                SimStudyKind::Contact => {
                    sim_contact_section(state, bridge, sim_setup, active_sim_collector)
                }
                SimStudyKind::BoltPreload => {
                    sim_bolt_section(state, bridge, sim_setup, active_sim_collector)
                }
                SimStudyKind::Elastoplastic => sim_elastoplastic_section(state, bridge, sim_setup),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_plot_mode_btn(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: LiveMountedNodes,
    active_mode: FeaPlotMode,
    mode: FeaPlotMode,
    slug: &'static str,
    label: &'static str,
    title: &'static str,
) -> Element {
    let plot_id = format!("sim.plot.{slug}");
    let plot_id_mount = plot_id.clone();
    let plot_id_attr = plot_id.clone();
    rsx! {
        button {
            key: "plot-{slug}",
            id: "{plot_id}",
            "data-semantic-id": "{plot_id_attr}",
            title: "{title}",
            class: if active_mode == mode { "seg-btn active" } else { "seg-btn" },
            onmounted: move |evt| {
                register_mounted_node(mounted_nodes, state, plot_id_mount.clone(), evt.data());
            },
            onclick: move |_| {
                let mut app = state.write();
                app.sim_setup.plot_mode = mode;
                app.apply_fea_post_settings();
                sync_bridge(&bridge.read(), &app);
            },
            "{label}"
        }
    }
}

fn render_results_inspector(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mounted_nodes: LiveMountedNodes,
    sim_setup: &SimSetupState,
) -> Element {
    let (iso_unit_label, iso_dim, iso_unit) = match sim_setup.plot_mode {
        FeaPlotMode::VonMises | FeaPlotMode::PrincipalMax => {
            ("MPa", Some(Dimension::PRESSURE), Unit::MegaPascal)
        }
        FeaPlotMode::Displacement => ("mm", Some(Dimension::LENGTH), Unit::Mm),
        FeaPlotMode::FactorOfSafety | FeaPlotMode::Density | FeaPlotMode::PlasticStrain => {
            ("ratio", Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
        }
        FeaPlotMode::Temperature => ("°C", Some(Dimension::TEMPERATURE), Unit::DeltaCelsius),
    };
    let active_mode_name = match sim_setup.plot_mode {
        FeaPlotMode::VonMises => "Von Mises",
        FeaPlotMode::Displacement => "Displacement",
        FeaPlotMode::FactorOfSafety => "FOS",
        FeaPlotMode::PrincipalMax => "Principal",
        FeaPlotMode::Temperature => "Temperature",
        FeaPlotMode::Density => "SIMP Density",
        FeaPlotMode::PlasticStrain => "Plastic εp",
    };

    rsx! {
        div { class: "inspector-flat-section", style: "border-top: none;",
            {flat_section_head("Field")}
            {flat_readout_row("Quantity", active_mode_name.to_owned(), false)}
            div { class: "segmented-control",
                for (mode, slug, label, title) in [
                    (FeaPlotMode::VonMises, "von_mises", "Von Mises", "Von Mises Stress"),
                    (FeaPlotMode::Displacement, "displacement", "Disp.", "Displacement"),
                    (FeaPlotMode::FactorOfSafety, "fos", "FOS", "Factor of Safety"),
                ] {
                    {render_plot_mode_btn(state, bridge, mounted_nodes, sim_setup.plot_mode, mode, slug, label, title)}
                }
            }
            if !sim_setup.last_temperatures_c.is_empty()
                || !sim_setup.simp_densities.is_empty()
                || !sim_setup.nodal_plastic_strain.is_empty()
            {
                div { class: "segmented-control",
                    if !sim_setup.last_temperatures_c.is_empty() {
                        {render_plot_mode_btn(state, bridge, mounted_nodes, sim_setup.plot_mode, FeaPlotMode::Temperature, "temperature", "Temp", "Temperature")}
                    }
                    if !sim_setup.simp_densities.is_empty() {
                        {render_plot_mode_btn(state, bridge, mounted_nodes, sim_setup.plot_mode, FeaPlotMode::Density, "density", "Density", "SIMP Density")}
                    }
                    if !sim_setup.nodal_plastic_strain.is_empty() {
                        {render_plot_mode_btn(state, bridge, mounted_nodes, sim_setup.plot_mode, FeaPlotMode::PlasticStrain, "plastic_strain", "Plastic εp", "Equivalent Plastic Strain")}
                    }
                }
            }
            UnitExprInput {
                id: Some("sim.fos_limit".to_owned()),
                label: "FOS Limit".to_owned(),
                value: format!("{:.1}", sim_setup.fos_threshold),
                unit: "ratio".to_owned(),
                wrapper_class: flat_row_class(),
                on_input: move |raw: String| {
                    let mut app = state.write();
                    if let Ok(v) = app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless)
                        && v > 0.0
                    {
                        app.sim_setup.fos_threshold = v;
                        app.apply_fea_post_settings();
                        sync_bridge(&bridge.read(), &app);
                    }
                },
                on_commit: move |raw: String| {
                    let mut app = state.write();
                    match app.eval_inline_expr(&raw, Some(Dimension::DIMENSIONLESS), Unit::Dimensionless) {
                        Ok(v) if v > 0.0 => {
                            app.sim_setup.fos_threshold = v;
                            app.apply_fea_post_settings();
                            sync_bridge(&bridge.read(), &app);
                        }
                        Ok(v) => app.toast = Some((true, format!("FOS Limit must be positive, got {v}"))),
                        Err(err) => app.toast = Some((true, format!("{err}"))),
                    }
                },
            }
            if let Some(min_fos) = sim_setup.min_fos {
                {flat_readout_row("Min FOS", format!("{min_fos:.2}"), true)}
            }
            div { class: "checkbox-group", style: "display: flex; flex-direction: row; flex-wrap: wrap; gap: 10px;",
                {render_checkbox_toggle(
                    "res-iso-clip".to_owned(),
                    Some("sim.iso_clip"),
                    mounted_nodes,
                    state,
                    "ISO Clip",
                    sim_setup.iso_clip_enabled,
                    Callback::new(move |_| {
                        let mut app = state.write();
                        app.sim_setup.iso_clip_enabled = !app.sim_setup.iso_clip_enabled;
                        app.apply_fea_post_settings();
                        sync_bridge(&bridge.read(), &app);
                    }),
                )}
                {render_checkbox_toggle(
                    "res-probe".to_owned(),
                    Some("sim.probe"),
                    mounted_nodes,
                    state,
                    "Stress Probe",
                    sim_setup.probe_mode,
                    Callback::new(move |_| {
                        let mut app = state.write();
                        app.sim_setup.probe_mode = !app.sim_setup.probe_mode;
                        let msg = if app.sim_setup.probe_mode {
                            "Stress Probe active: click any point on the model".to_owned()
                        } else {
                            "Stress Probe disabled".to_owned()
                        };
                        app.toast = Some((false, msg));
                        sync_bridge(&bridge.read(), &app);
                    }),
                )}
            }
            if sim_setup.iso_clip_enabled {
                UnitExprInput {
                    label: "ISO Min".to_owned(),
                    value: format!("{:.2}", sim_setup.iso_clip_min),
                    unit: iso_unit_label.to_owned(),
                    wrapper_class: flat_row_class(),
                    on_input: move |raw: String| {
                        let mut app = state.write();
                        if let Ok(v) = app.eval_inline_expr(&raw, iso_dim, iso_unit) {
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
                            Err(err) => app.toast = Some((true, format!("{err}"))),
                        }
                    },
                }
            }
            if let Some(probe) = sim_setup.last_probe {
                {flat_readout_row("Probe VM", format!("{:.1} MPa", probe.von_mises_mpa), true)}
                {flat_readout_row("Probe Disp", format!("{:.3} mm", probe.displacement_mag_mm), true)}
                if let Some(fos) = probe.factor_of_safety {
                    {flat_readout_row("Probe FOS", format!("{fos:.2}"), true)}
                }
            }
        }

        if let Some(react) = sim_setup.total_reaction_n {
            div { class: "inspector-flat-section",
                {flat_section_head("Equilibrium")}
                if let Some(applied) = sim_setup.total_applied_load_n {
                    div {
                        id: "sim.reactions_f",
                        class: "inspector-flat-row readout-row",
                        onmounted: move |evt| {
                            register_mounted_node(mounted_nodes, state, "sim.reactions_f", evt.data());
                        },
                        span { class: "field-label", "ΣF (N)" }
                        span { class: "field-value mono", {format_int_vec3(applied)} }
                    }
                }
                {flat_readout_row("ΣR (N)", format_int_vec3(react), true)}
                if let Some(res_n) = sim_setup.reaction_balance_residual_n {
                    {flat_readout_row("||ΣF+ΣR||", format!("{res_n:.2e} N"), true)}
                }
                if let (Some(m_app), Some(m_react)) = (sim_setup.net_applied_moment_nm, sim_setup.net_reaction_moment_nm) {
                    {flat_readout_row("ΣM (N·m)", format_compact_vec3(m_app), true)}
                    {flat_readout_row("ΣM_R (N·m)", format_compact_vec3(m_react), true)}
                }
                if let Some(res_m) = sim_setup.moment_balance_residual_n_m {
                    {flat_readout_row("||ΣM_app+ΣM_react||", format!("{res_m:.2e} N·m"), true)}
                }
            }
        }

        if let Some(blf) = sim_setup.buckling_load_factor {
            div { class: "inspector-flat-section",
                {flat_section_head("Buckling")}
                {flat_readout_row("Buckling BLF", format!("{blf:.3}"), true)}
            }
        }
        if !sim_setup.modal_frequencies_hz.is_empty() {
            div { class: "inspector-flat-section",
                {flat_section_head("Modes")}
                for (idx, freq) in sim_setup.modal_frequencies_hz.iter().enumerate() {
                    div { key: "mode-freq-{idx}", class: "inspector-flat-row readout-row",
                        span { class: "field-label", {format!("Mode {}", idx + 1)} }
                        span { class: "field-value mono", "{freq:.1} Hz" }
                    }
                }
            }
        }
        if !sim_setup.h_adaptive_steps.is_empty() {
            div { class: "inspector-flat-section",
                {flat_section_head("Convergence")}
                if sim_setup.possible_singularity {
                    div { class: "error-code", "Possible Stress Singularity" }
                }
                div { class: "field-label mono", "Pass | Edge | DOFs | MPa | Δ%" }
                for step in &sim_setup.h_adaptive_steps {
                    {
                        let step_pass = step.pass;
                        let delta_str = step.rel_stress_change.map_or_else(
                            || "--".to_owned(),
                            |d| format!("{:.1}%", d * 100.0),
                        );
                        rsx! {
                            div { key: "hadapt-{step_pass}", class: "field-value mono",
                                {format!("{} | {:.1} | {} | {:.1} | {delta_str}", step.pass + 1, step.edge_mm, step.dof_count, step.max_von_mises_mpa)}
                            }
                        }
                    }
                }
            }
        }
        {sim_study_results_cards(sim_setup)}
        if sim_setup.total_reaction_n.is_none()
            && sim_setup.last_fea_result.is_none()
            && sim_setup.last_temperatures_c.is_empty()
            && sim_setup.modal_frequencies_hz.is_empty()
        {
            div { class: "inspector-flat-section",
                span {
                    class: "sim-mat-telemetry",
                    "Run Study in the Simulation Browser to compute stress and reaction equilibrium."
                }
            }
        }

        div { class: "inspector-flat-section",
            button {
                id: "sim.return_to_setup",
                "data-semantic-id": "sim.return_to_setup",
                class: "secondary-btn",
                style: "width: 100%;",
                onmounted: move |evt| {
                    register_mounted_node(mounted_nodes, state, "sim.return_to_setup", evt.data());
                },
                onclick: move |_| {
                    let mut app = state.write();
                    app.sim_setup.active_tab = SimSetupTab::Setup;
                    if app.sim_setup.selected_node == SimBrowserSelection::Results {
                        app.sim_setup.selected_node = SimBrowserSelection::StudySettings;
                    }
                    app.update_sim_overlay_arrows();
                    sync_bridge(&bridge.read(), &app);
                },
                "Return to setup"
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
    headless_sync: bool,
) {
    if headless_sync {
        let mut app = state.write();
        if !app.sim_setup.is_solving {
            if let Err(err) = app.dispatch_human_action(&StudioAction::SimGenerateMesh) {
                app.toast = Some((true, format!("{err}")));
            }
            sync_bridge(&bridge.read(), &app);
        }
        return;
    }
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
    _headless_sync: bool,
) {
    let mut app = state.write();
    if let Err(err) = app.dispatch_human_action(&StudioAction::SimGenerateMesh) {
        app.toast = Some((true, format!("{err}")));
    }
    sync_bridge(&bridge.read(), &app);
}

/// Dispatches an FP64 structural FEA study asynchronously on the shared Tokio blocking pool
/// with live atomic cancellation so the Dioxus UI thread never freezes.
#[allow(dead_code)]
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

#[allow(dead_code)]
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

fn format_int_vec3(v: [f64; 3]) -> String {
    let clean = |x: f64| if x.abs() < 0.5 { 0.0 } else { x };
    format!("{:.0}, {:.0}, {:.0}", clean(v[0]), clean(v[1]), clean(v[2]))
}
