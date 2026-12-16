//! Left Simulation Study Browser (`320 px`) rendered when `WorkspaceMode::Sim` is active.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::AtomicBool;

use calibr::model::BodyId;
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::root::{HeadlessSyncCompute, LiveMountedNodes, register_mounted_node};
use crate::components::widgets::{
    OverlayPortalState, PopoverDescriptor, PopoverRegistry, SelectOption,
};
use crate::state::{InspectorPanel, SimBrowserSelection, SimSetupTab, SimStudyKind, StudioState};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

#[path = "sim_browser_physics.rs"]
mod physics;

const DEFAULT_ANCHOR_RECT: [f32; 4] = [248.0, 140.0, 28.0, 24.0];

fn cached_dom_rect(state: &Signal<StudioState>, id: &str) -> Option<[f32; 4]> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let app = state.peek();
        app.live_dom_rects
            .lock()
            .ok()
            .and_then(|guard| guard.get(id).copied())
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (state, id);
        None
    }
}

fn study_root_label(kind: SimStudyKind) -> String {
    match kind {
        SimStudyKind::Static => "Static Structural 1".to_owned(),
        other => format!("{} 1", other.label()),
    }
}

fn matches_filter(query: &str, text: &str) -> bool {
    query.is_empty() || text.to_ascii_lowercase().contains(query)
}

fn register_popover_descriptor(
    popover_registry: &mut Option<PopoverRegistry>,
    id: &str,
    options: Vec<SelectOption>,
    preferred_width: f32,
    on_select: Callback<String>,
) {
    if let Some(registry) = popover_registry {
        registry.entries.write().insert(
            id.to_owned(),
            PopoverDescriptor {
                options,
                selected: String::new(),
                preferred_width: Some(preferred_width),
                searchable: false,
                disabled: false,
                on_select,
            },
        );
    }
}

fn open_portal_popover(
    mut state: Signal<StudioState>,
    mut portal: Signal<OverlayPortalState>,
    anchor_id: &str,
    mounted_handle: Option<Rc<MountedData>>,
    options: Vec<SelectOption>,
    preferred_width: f32,
    on_select: Callback<String>,
) {
    if portal.read().is_open_for(anchor_id)
        || state.peek().open_popover_id.as_deref() == Some(anchor_id)
    {
        portal.write().close();
        if state.peek().open_popover_id.as_deref() == Some(anchor_id) {
            state.write().open_popover_id = None;
        }
        return;
    }

    if state.peek().open_popover_id.is_some() {
        state.write().open_popover_id = None;
    }

    let initial_rect = cached_dom_rect(&state, anchor_id).unwrap_or(DEFAULT_ANCHOR_RECT);
    portal.write().open_select(
        anchor_id.to_owned(),
        initial_rect,
        options,
        "",
        Some(preferred_width),
        false,
        Some(on_select),
    );

    if let Some(handle) = mounted_handle {
        let id_owned = anchor_id.to_owned();
        let mut portal_async = portal;
        dioxus_native::prelude::spawn(async move {
            if let Ok(rect) = handle.get_client_rect().await {
                let measured = [
                    rect.origin.x as f32,
                    rect.origin.y as f32,
                    rect.size.width as f32,
                    rect.size.height as f32,
                ];
                if measured[0].is_finite()
                    && measured[1].is_finite()
                    && measured[2] > 0.5
                    && measured[3] > 0.5
                {
                    portal_async
                        .write()
                        .update_anchor_rect_if_active(&id_owned, measured);
                }
            }
        });
    }
}

fn close_any_open_popover(mut state: Signal<StudioState>, mut portal: Signal<OverlayPortalState>) {
    if portal.peek().is_open() {
        portal.write().close();
    }
    if state.peek().open_popover_id.is_some() {
        state.write().open_popover_id = None;
    }
}

fn select_browser_node(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    portal: Signal<OverlayPortalState>,
    selection: SimBrowserSelection,
    material_body: Option<BodyId>,
    support_target: Option<(usize, u64)>,
    load_target: Option<(usize, u64)>,
) {
    close_any_open_popover(state, portal);
    let mut app = state.write();
    app.sim_setup.selected_node = selection;
    if let Some(bid) = material_body {
        app.sim_setup.expanded_material_body = Some(bid);
    }
    if let Some((idx, sid)) = support_target {
        app.sim_setup.active_support_idx = idx;
        app.sim_setup.supports_section_open = true;
        app.sim_setup.expanded_support_id = Some(sid);
        app.sim_setup.expanded_load_id = None;
    }
    if let Some((idx, lid)) = load_target {
        app.sim_setup.active_load_idx = idx;
        app.sim_setup.loads_section_open = true;
        app.sim_setup.expanded_load_id = Some(lid);
        app.sim_setup.expanded_support_id = None;
    }
    match selection {
        SimBrowserSelection::ThermalBc(idx) => {
            app.sim_setup.active_thermal_bc_idx = idx;
        }
        SimBrowserSelection::Contact(idx) => {
            app.sim_setup.active_contact_idx = idx;
        }
        SimBrowserSelection::BoltPreload(idx) => {
            app.sim_setup.active_bolt_idx = idx;
        }
        SimBrowserSelection::DesignStudies => {
            app.seed_design_study_variables();
        }
        _ => {}
    }
    app.sim_setup.active_tab = if matches!(selection, SimBrowserSelection::Results) {
        SimSetupTab::Results
    } else {
        SimSetupTab::Setup
    };
    app.inspector = InspectorPanel::SimSetup;
    sync_bridge(&bridge.read(), &app);
}

fn open_material_library(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    target_body: Option<BodyId>,
    body_idx: usize,
) {
    let mut app = state.write();
    let slug = target_body.map_or_else(
        || app.sim_setup.material_id.clone(),
        |bid| app.sim_setup.effective_material_for_body(bid).material_id,
    );
    app.open_popover_id = None;
    app.sim_setup.material_modal_target_body = target_body;
    app.sim_setup.selected_node = SimBrowserSelection::Material(body_idx);
    app.sim_setup.active_tab = SimSetupTab::Setup;
    app.inspector = InspectorPanel::SimSetup;
    app.material_library_modal.open = true;
    app.material_library_modal.category = "all".to_owned();
    app.material_library_modal.search.clear();
    app.material_library_modal.preview_slug = slug;
    sync_bridge(&bridge.read(), &app);
}

fn add_support_kind(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    kind: &str,
) {
    let mut app = state.write();
    let action = StudioAction::SimAddSupport {
        kind: Some(kind.to_owned()),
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
    };
    match app.dispatch_human_action(&action) {
        Ok(_) => {
            let idx = app.sim_setup.active_support_idx;
            app.sim_setup.selected_node = SimBrowserSelection::Support(idx);
            app.sim_setup.active_tab = SimSetupTab::Setup;
            app.inspector = InspectorPanel::SimSetup;
        }
        Err(err) => {
            app.toast = Some((true, format!("{err}")));
        }
    }
    sync_bridge(&bridge.read(), &app);
}

fn add_load_kind(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    kind: &str,
) {
    let mut app = state.write();
    let action = StudioAction::SimAddLoad {
        kind: Some(kind.to_owned()),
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
        force_n: None,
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
    };
    match app.dispatch_human_action(&action) {
        Ok(_) => {
            let idx = app.sim_setup.active_load_idx;
            app.sim_setup.selected_node = SimBrowserSelection::Load(idx);
            app.sim_setup.active_tab = SimSetupTab::Setup;
            app.inspector = InspectorPanel::SimSetup;
        }
        Err(err) => {
            app.toast = Some((true, format!("{err}")));
        }
    }
    sync_bridge(&bridge.read(), &app);
}

fn add_local_mesh_control(mut state: Signal<StudioState>, bridge: CopyValue<SharedViewportBridge>) {
    let mut app = state.write();
    let has_selected_face = !app.scene.selection.selected_faces.is_empty();
    let action = StudioAction::SimSetMeshControl {
        face_set: None,
        body_id: None,
        face_index: None,
        patch_kind: None,
        center_mm: None,
        diameter_mm: None,
        width_mm: None,
        height_mm: None,
        tangent_u: None,
        point_mm: if has_selected_face {
            None
        } else {
            Some([0.0, 0.0, 0.0])
        },
        target_edge_mm: 2.0,
        growth_rate: Some(1.35),
        radius_mm: if has_selected_face { None } else { Some(10.0) },
        name: None,
        clear: None,
    };
    match app.dispatch_human_action(&action) {
        Ok(_) => {
            let idx = app.sim_setup.mesh_controls.len().saturating_sub(1);
            app.sim_setup.selected_node = SimBrowserSelection::MeshControl(idx);
            app.sim_setup.active_tab = SimSetupTab::Setup;
            app.inspector = InspectorPanel::SimSetup;
        }
        Err(err) => {
            app.toast = Some((true, format!("{err}")));
        }
    }
    sync_bridge(&bridge.read(), &app);
}

fn clear_mesh(mut state: Signal<StudioState>, bridge: CopyValue<SharedViewportBridge>) {
    let mut app = state.write();
    app.sim_mesh_wireframe_lines.clear();
    app.sim_setup.last_fea_mesh = None;
    app.bump_sketch_revision();
    app.toast = Some((false, "Cleared simulation mesh".to_owned()));
    sync_bridge(&bridge.read(), &app);
}

#[cfg(not(target_arch = "wasm32"))]
fn dispatch_sim_mesh_browser(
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
fn dispatch_sim_mesh_browser(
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

#[cfg(not(target_arch = "wasm32"))]
fn dispatch_fea_study_browser(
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
            Ok(Ok(output)) => match app.try_apply_fea_solve_output(output, stamp) {
                Ok(true) => {
                    app.sim_setup.selected_node = SimBrowserSelection::Results;
                    app.sim_setup.active_tab = SimSetupTab::Results;
                }
                Ok(false) => {}
                Err(err) => {
                    let _ = app.fail_fea_job_if_active(stamp, &format!("{err}"));
                }
            },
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
fn dispatch_fea_study_browser(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
) {
    let mut app = state.write();
    if let Err(err) = app.run_live_fea() {
        app.toast = Some((true, format!("{err}")));
    } else {
        app.sim_setup.selected_node = SimBrowserSelection::Results;
        app.sim_setup.active_tab = SimSetupTab::Results;
    }
    sync_bridge(&bridge.read(), &app);
}

fn parse_indexed_command(raw: &str) -> Option<(&str, usize)> {
    let (cmd, rest) = raw.split_once(':')?;
    let idx = rest.parse::<usize>().ok()?;
    Some((cmd, idx))
}

fn support_popover_options() -> Vec<SelectOption> {
    vec![
        SelectOption::new("fixed", "Fixed").with_semantic_id("sim.browser.supports.add.fixed"),
        SelectOption::new("roller", "Roller").with_semantic_id("sim.browser.supports.add.roller"),
        SelectOption::new("pin", "Pin").with_semantic_id("sim.browser.supports.add.pin"),
        SelectOption::new("prescribed_displacement", "Prescribed Displacement")
            .with_semantic_id("sim.browser.supports.add.prescribed_displacement"),
        SelectOption::new("symmetry", "Symmetry")
            .with_semantic_id("sim.browser.supports.add.symmetry"),
    ]
}

fn load_popover_options() -> Vec<SelectOption> {
    vec![
        SelectOption::new("distributed_force", "Distributed force")
            .with_semantic_id("sim.browser.loads.add.distributed_force"),
        SelectOption::new("pressure", "Pressure")
            .with_semantic_id("sim.browser.loads.add.pressure"),
        SelectOption::new("point_force", "Point force")
            .with_semantic_id("sim.browser.loads.add.point_force"),
        SelectOption::new("torque", "Torque").with_semantic_id("sim.browser.loads.add.torque"),
        SelectOption::new("bearing", "Bearing load")
            .with_semantic_id("sim.browser.loads.add.bearing"),
        SelectOption::new("remote_force", "Remote force")
            .with_semantic_id("sim.browser.loads.add.remote_force"),
        SelectOption::new("gravity", "Gravity").with_semantic_id("sim.browser.loads.add.gravity"),
    ]
}

fn mesh_more_options() -> Vec<SelectOption> {
    vec![
        SelectOption::new("generate_mesh", "Generate Mesh").with_semantic_id("sim.mesh"),
        SelectOption::new("clear_mesh", "Clear Mesh").with_semantic_id("sim.browser.mesh.clear"),
    ]
}

fn item_more_options(noun: &str, idx: usize, enabled: bool) -> Vec<SelectOption> {
    vec![
        SelectOption::new(format!("edit:{idx}"), format!("Edit {noun}")),
        SelectOption::new(
            format!("toggle:{idx}"),
            if enabled {
                format!("Suppress {noun}")
            } else {
                format!("Enable {noun}")
            },
        ),
        SelectOption::new(format!("remove:{idx}"), format!("Remove {noun}")),
    ]
}

/// Left Simulation Study Browser dock (`WorkspaceMode::Sim`).
#[component]
pub fn SimBrowser() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mounted_nodes = use_context::<LiveMountedNodes>();
    let portal = use_context::<Signal<OverlayPortalState>>();
    let mut popover_registry = try_consume_context::<PopoverRegistry>();
    let headless_sync = try_consume_context::<HeadlessSyncCompute>().is_some_and(|h| h.0);

    let mut study_open = use_signal(|| true);
    let mut geometry_open = use_signal(|| true);
    let mut materials_open = use_signal(|| true);
    let mut supports_open = use_signal(|| true);
    let mut loads_open = use_signal(|| true);
    let mut thermal_open = use_signal(|| true);
    let mut contacts_open = use_signal(|| true);
    let mut bolts_open = use_signal(|| true);
    let mut mesh_open = use_signal(|| true);

    let mounted_anchors =
        use_hook(|| Rc::new(RefCell::new(BTreeMap::<String, Rc<MountedData>>::new())));

    let (sim_setup, open_popover_id, sim_body_rows) = {
        let app = state.read();
        let body_list: Vec<(u64, String)> = app
            .scene
            .bodies
            .iter()
            .map(|(bid, b)| (bid.0, b.name.clone()))
            .collect();
        let mut bodies: Vec<(u64, String)> = app
            .bodies
            .iter()
            .filter(|b| !b.is_open_surface && !app.hole_bodies.contains(&b.id))
            .map(|b| (b.id, b.label.clone()))
            .collect();
        if bodies.is_empty() {
            bodies = body_list;
        }
        if bodies.is_empty() {
            bodies.push((1, "Body 1".to_owned()));
        }
        (app.sim_setup.clone(), app.open_popover_id.clone(), bodies)
    };

    let selected_node = sim_setup.selected_node;
    let filter_raw = sim_setup.browser_filter.clone();
    let filter_q = filter_raw.trim().to_ascii_lowercase();
    let is_filtering = !filter_q.is_empty();
    let load_glyphs_visible = sim_setup.load_glyphs_visible;
    let is_solving = sim_setup.is_solving;
    let results_count = usize::from(sim_setup.last_fea_result.is_some());
    let root_label = study_root_label(sim_setup.study_kind);
    let first_body_id = sim_body_rows.first().map(|(id, _)| BodyId(*id));

    let more_options = vec![
        SelectOption::new("expand_all", "Expand All"),
        SelectOption::new("collapse_all", "Collapse All"),
        SelectOption::new(
            "toggle_glyphs",
            if load_glyphs_visible {
                "Hide Load Glyphs"
            } else {
                "Show Load Glyphs"
            },
        ),
        SelectOption::new("add_thermal_bc", "Add Thermal BC")
            .with_semantic_id("sim.browser.more.add_thermal_bc"),
        SelectOption::new("add_contact", "Add Contact Pair")
            .with_semantic_id("sim.browser.more.add_contact"),
        SelectOption::new("add_bolt_preload", "Add Bolt Preload")
            .with_semantic_id("sim.browser.more.add_bolt_preload"),
        SelectOption::new("generate_mesh", "Generate Mesh"),
        SelectOption::new("clear_mesh", "Clear Mesh"),
    ];
    let more_select = Callback::new(move |choice: String| match choice.as_str() {
        "expand_all" => {
            study_open.set(true);
            geometry_open.set(true);
            materials_open.set(true);
            supports_open.set(true);
            loads_open.set(true);
            thermal_open.set(true);
            contacts_open.set(true);
            bolts_open.set(true);
            mesh_open.set(true);
        }
        "collapse_all" => {
            geometry_open.set(false);
            materials_open.set(false);
            supports_open.set(false);
            loads_open.set(false);
            thermal_open.set(false);
            contacts_open.set(false);
            bolts_open.set(false);
            mesh_open.set(false);
        }
        "toggle_glyphs" => {
            let mut app = state.write();
            app.sim_setup.load_glyphs_visible = !app.sim_setup.load_glyphs_visible;
            app.update_sim_overlay_arrows();
            sync_bridge(&bridge.read(), &app);
        }
        "add_thermal_bc" => {
            thermal_open.set(true);
            physics::add_thermal_bc(state, bridge);
        }
        "add_contact" => {
            contacts_open.set(true);
            physics::add_contact_pair(state, bridge);
        }
        "add_bolt_preload" => {
            bolts_open.set(true);
            physics::add_bolt_preload(state, bridge);
        }
        "generate_mesh" => dispatch_sim_mesh_browser(state, bridge, headless_sync),
        "clear_mesh" => clear_mesh(state, bridge),
        _ => {}
    });
    register_popover_descriptor(
        &mut popover_registry,
        "sim.browser.more",
        more_options.clone(),
        196.0,
        more_select,
    );

    let materials_more_options = vec![
        SelectOption::new("open_library", "Material Library..."),
        SelectOption::new("preset_al", "Assign Aluminum 6061-T6"),
        SelectOption::new("preset_steel", "Assign Steel 1045"),
        SelectOption::new("preset_ti", "Assign Ti-6Al-4V"),
    ];
    let materials_more_select = Callback::new(move |choice: String| match choice.as_str() {
        "open_library" => open_material_library(state, bridge, first_body_id, 0),
        "preset_al" | "preset_steel" | "preset_ti" => {
            let slug = match choice.as_str() {
                "preset_al" => "al_6061_t6",
                "preset_steel" => "steel_1045",
                _ => "ti_6al_4v",
            };
            let mut app = state.write();
            let _ = app
                .sim_setup
                .apply_matlr_preset_for_body(first_body_id, first_body_id, slug);
            app.sim_setup.selected_node = SimBrowserSelection::Material(0);
            app.sim_setup.active_tab = SimSetupTab::Setup;
            app.inspector = InspectorPanel::SimSetup;
            app.bump_sketch_revision();
            sync_bridge(&bridge.read(), &app);
        }
        _ => {}
    });
    register_popover_descriptor(
        &mut popover_registry,
        "sim.browser.materials.more",
        materials_more_options.clone(),
        212.0,
        materials_more_select,
    );

    let supports_add_opts = support_popover_options();
    let supports_add_select = Callback::new(move |kind: String| {
        supports_open.set(true);
        add_support_kind(state, bridge, &kind);
    });
    register_popover_descriptor(
        &mut popover_registry,
        "sim.browser.supports.add",
        supports_add_opts.clone(),
        216.0,
        supports_add_select,
    );

    let supports_more_opts = vec![
        SelectOption::new("add_fixed", "Add Fixed Support"),
        SelectOption::new("clear_all", "Clear All Supports")
            .with_disabled(sim_setup.supports.is_empty()),
    ];
    let supports_more_select = Callback::new(move |choice: String| match choice.as_str() {
        "add_fixed" => {
            supports_open.set(true);
            add_support_kind(state, bridge, "fixed");
        }
        "clear_all" => {
            let mut app = state.write();
            app.sim_setup.supports.clear();
            app.sim_setup.active_support_idx = 0;
            app.sim_setup.expanded_support_id = None;
            app.sim_setup.sync_items_to_legacy();
            if matches!(app.sim_setup.selected_node, SimBrowserSelection::Support(_)) {
                app.sim_setup.selected_node = SimBrowserSelection::StudySettings;
            }
            app.update_sim_overlay_arrows();
            app.bump_sketch_revision();
            sync_bridge(&bridge.read(), &app);
        }
        _ => {}
    });
    register_popover_descriptor(
        &mut popover_registry,
        "sim.browser.supports.more",
        supports_more_opts.clone(),
        200.0,
        supports_more_select,
    );

    let loads_add_opts = load_popover_options();
    let loads_add_select = Callback::new(move |kind: String| {
        loads_open.set(true);
        add_load_kind(state, bridge, &kind);
    });
    register_popover_descriptor(
        &mut popover_registry,
        "sim.browser.loads.add",
        loads_add_opts.clone(),
        216.0,
        loads_add_select,
    );

    let loads_more_opts = vec![
        SelectOption::new("add_distributed", "Add Distributed Force"),
        SelectOption::new(
            "toggle_glyphs",
            if load_glyphs_visible {
                "Hide Load Glyphs"
            } else {
                "Show Load Glyphs"
            },
        ),
        SelectOption::new("clear_all", "Clear All Loads").with_disabled(sim_setup.loads.is_empty()),
    ];
    let loads_more_select = Callback::new(move |choice: String| match choice.as_str() {
        "add_distributed" => {
            loads_open.set(true);
            add_load_kind(state, bridge, "distributed_force");
        }
        "toggle_glyphs" => {
            let mut app = state.write();
            app.sim_setup.load_glyphs_visible = !app.sim_setup.load_glyphs_visible;
            app.update_sim_overlay_arrows();
            sync_bridge(&bridge.read(), &app);
        }
        "clear_all" => {
            let mut app = state.write();
            app.sim_setup.loads.clear();
            app.sim_setup.active_load_idx = 0;
            app.sim_setup.expanded_load_id = None;
            app.sim_setup.sync_items_to_legacy();
            if matches!(app.sim_setup.selected_node, SimBrowserSelection::Load(_)) {
                app.sim_setup.selected_node = SimBrowserSelection::StudySettings;
            }
            app.update_sim_overlay_arrows();
            app.bump_sketch_revision();
            sync_bridge(&bridge.read(), &app);
        }
        _ => {}
    });
    register_popover_descriptor(
        &mut popover_registry,
        "sim.browser.loads.more",
        loads_more_opts.clone(),
        204.0,
        loads_more_select,
    );

    let mesh_more_opts = mesh_more_options();
    let mesh_more_select = Callback::new(move |choice: String| match choice.as_str() {
        "generate_mesh" => {
            select_browser_node(
                state,
                bridge,
                portal,
                SimBrowserSelection::GlobalMesh,
                None,
                None,
                None,
            );
            dispatch_sim_mesh_browser(state, bridge, headless_sync);
        }
        "clear_mesh" => clear_mesh(state, bridge),
        _ => {}
    });
    register_popover_descriptor(
        &mut popover_registry,
        "sim.browser.mesh.more",
        mesh_more_opts.clone(),
        196.0,
        mesh_more_select,
    );

    let support_item_select = Callback::new(move |choice: String| {
        let Some((cmd, idx)) = parse_indexed_command(&choice) else {
            return;
        };
        let mut app = state.write();
        let Some(sup_id) = app.sim_setup.supports.get(idx).map(|s| s.id) else {
            return;
        };
        match cmd {
            "edit" => {
                app.sim_setup.selected_node = SimBrowserSelection::Support(idx);
                app.sim_setup.active_support_idx = idx;
                app.sim_setup.supports_section_open = true;
                app.sim_setup.expanded_support_id = Some(sup_id);
                app.sim_setup.expanded_load_id = None;
                app.sim_setup.active_tab = SimSetupTab::Setup;
                app.inspector = InspectorPanel::SimSetup;
            }
            "toggle" => {
                if let Some(sup) = app.sim_setup.supports.get_mut(idx) {
                    sup.enabled = !sup.enabled;
                }
                app.sim_setup.sync_items_to_legacy();
                app.update_sim_overlay_arrows();
                app.bump_sketch_revision();
            }
            "remove" => {
                let action = StudioAction::SimRemoveSupport {
                    index: Some(idx),
                    id: Some(sup_id),
                };
                if let Err(err) = app.dispatch_human_action(&action) {
                    app.toast = Some((true, format!("{err}")));
                } else if app.sim_setup.supports.is_empty() {
                    app.sim_setup.selected_node = SimBrowserSelection::StudySettings;
                } else {
                    let next = idx.min(app.sim_setup.supports.len() - 1);
                    app.sim_setup.active_support_idx = next;
                    app.sim_setup.selected_node = SimBrowserSelection::Support(next);
                }
            }
            _ => {}
        }
        sync_bridge(&bridge.read(), &app);
    });

    let load_item_select = Callback::new(move |choice: String| {
        let Some((cmd, idx)) = parse_indexed_command(&choice) else {
            return;
        };
        let mut app = state.write();
        let Some(load_id) = app.sim_setup.loads.get(idx).map(|l| l.id) else {
            return;
        };
        match cmd {
            "edit" => {
                app.sim_setup.selected_node = SimBrowserSelection::Load(idx);
                app.sim_setup.active_load_idx = idx;
                app.sim_setup.loads_section_open = true;
                app.sim_setup.expanded_load_id = Some(load_id);
                app.sim_setup.expanded_support_id = None;
                app.sim_setup.active_tab = SimSetupTab::Setup;
                app.inspector = InspectorPanel::SimSetup;
            }
            "toggle" => {
                if let Some(load) = app.sim_setup.loads.get_mut(idx) {
                    load.enabled = !load.enabled;
                }
                app.sim_setup.sync_items_to_legacy();
                app.update_sim_overlay_arrows();
                app.bump_sketch_revision();
            }
            "remove" => {
                let action = StudioAction::SimRemoveLoad {
                    index: Some(idx),
                    id: Some(load_id),
                };
                if let Err(err) = app.dispatch_human_action(&action) {
                    app.toast = Some((true, format!("{err}")));
                } else if app.sim_setup.loads.is_empty() {
                    app.sim_setup.selected_node = SimBrowserSelection::StudySettings;
                } else {
                    let next = idx.min(app.sim_setup.loads.len() - 1);
                    app.sim_setup.active_load_idx = next;
                    app.sim_setup.selected_node = SimBrowserSelection::Load(next);
                }
            }
            _ => {}
        }
        sync_bridge(&bridge.read(), &app);
    });

    let mesh_control_item_select = Callback::new(move |choice: String| {
        let Some((cmd, idx)) = parse_indexed_command(&choice) else {
            return;
        };
        let mut app = state.write();
        if idx >= app.sim_setup.mesh_controls.len() {
            return;
        }
        match cmd {
            "edit" => {
                app.sim_setup.selected_node = SimBrowserSelection::MeshControl(idx);
                app.sim_setup.active_tab = SimSetupTab::Setup;
                app.inspector = InspectorPanel::SimSetup;
            }
            "toggle" => {
                if let Some(mc) = app.sim_setup.mesh_controls.get_mut(idx) {
                    mc.enabled = !mc.enabled;
                }
                app.bump_sketch_revision();
            }
            "remove" => {
                app.sim_setup.mesh_controls.remove(idx);
                if app.sim_setup.mesh_controls.is_empty() {
                    app.sim_setup.selected_node = SimBrowserSelection::GlobalMesh;
                } else {
                    let next = idx.min(app.sim_setup.mesh_controls.len() - 1);
                    app.sim_setup.selected_node = SimBrowserSelection::MeshControl(next);
                }
                app.bump_sketch_revision();
            }
            _ => {}
        }
        sync_bridge(&bridge.read(), &app);
    });

    let physics_callbacks = physics::PhysicsCallbacks::new(state, bridge);

    let filtered_bodies: Vec<(u64, String)> = sim_body_rows
        .iter()
        .filter(|(_, label)| matches_filter(&filter_q, label))
        .cloned()
        .collect();
    let geometry_header_match = matches_filter(&filter_q, "geometry");
    let show_geometry = !is_filtering || geometry_header_match || !filtered_bodies.is_empty();
    let display_bodies: Vec<(u64, String)> = if geometry_header_match {
        sim_body_rows.clone()
    } else {
        filtered_bodies
    };

    let material_rows: Vec<(usize, u64, String)> = sim_body_rows
        .iter()
        .enumerate()
        .map(|(idx, (raw_bid, body_label))| {
            let mat = sim_setup.effective_material_for_body(BodyId(*raw_bid));
            let row_label = if sim_body_rows.len() > 1 {
                format!("{body_label}: {}", mat.material_name)
            } else {
                mat.material_name
            };
            (idx, *raw_bid, row_label)
        })
        .collect();
    let materials_header_match = matches_filter(&filter_q, "materials");
    let filtered_materials: Vec<(usize, u64, String)> = material_rows
        .iter()
        .filter(|(_, _, label)| matches_filter(&filter_q, label))
        .cloned()
        .collect();
    let show_materials = !is_filtering || materials_header_match || !filtered_materials.is_empty();
    let display_materials: Vec<(usize, u64, String)> = if materials_header_match {
        material_rows
    } else {
        filtered_materials
    };

    let supports_header_match = matches_filter(&filter_q, "supports");
    let filtered_supports: Vec<(usize, u64, String, bool)> = sim_setup
        .supports
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            matches_filter(&filter_q, &s.name) || matches_filter(&filter_q, s.kind.label())
        })
        .map(|(idx, s)| (idx, s.id, s.name.clone(), s.enabled))
        .collect();
    let show_supports = !is_filtering || supports_header_match || !filtered_supports.is_empty();
    let display_supports: Vec<(usize, u64, String, bool)> = if supports_header_match {
        sim_setup
            .supports
            .iter()
            .enumerate()
            .map(|(idx, s)| (idx, s.id, s.name.clone(), s.enabled))
            .collect()
    } else {
        filtered_supports
    };

    let loads_header_match = matches_filter(&filter_q, "loads");
    let filtered_loads: Vec<(usize, u64, String, bool)> = sim_setup
        .loads
        .iter()
        .enumerate()
        .filter(|(_, l)| {
            matches_filter(&filter_q, &l.name) || matches_filter(&filter_q, l.kind.label())
        })
        .map(|(idx, l)| (idx, l.id, l.name.clone(), l.enabled))
        .collect();
    let show_loads = !is_filtering || loads_header_match || !filtered_loads.is_empty();
    let display_loads: Vec<(usize, u64, String, bool)> = if loads_header_match {
        sim_setup
            .loads
            .iter()
            .enumerate()
            .map(|(idx, l)| (idx, l.id, l.name.clone(), l.enabled))
            .collect()
    } else {
        filtered_loads
    };

    let mesh_header_match = matches_filter(&filter_q, "mesh");
    let global_mesh_match = matches_filter(&filter_q, "global mesh");
    let filtered_mesh_controls: Vec<(usize, String, bool)> = sim_setup
        .mesh_controls
        .iter()
        .enumerate()
        .filter(|(_, mc)| matches_filter(&filter_q, &mc.name))
        .map(|(idx, mc)| (idx, mc.name.clone(), mc.enabled))
        .collect();
    let show_mesh = !is_filtering
        || mesh_header_match
        || global_mesh_match
        || !filtered_mesh_controls.is_empty();
    let show_global_mesh = !is_filtering || mesh_header_match || global_mesh_match;
    let display_mesh_controls: Vec<(usize, String, bool)> = if mesh_header_match {
        sim_setup
            .mesh_controls
            .iter()
            .enumerate()
            .map(|(idx, mc)| (idx, mc.name.clone(), mc.enabled))
            .collect()
    } else {
        filtered_mesh_controls
    };

    let physics_collections =
        physics::PhysicsCollections::from_setup(&sim_setup, &filter_q, is_filtering);

    let show_study_settings = matches_filter(&filter_q, "study settings");
    let show_design_studies = matches_filter(&filter_q, "design studies");
    let show_results = matches_filter(&filter_q, "results");
    let root_label_match = matches_filter(&filter_q, &root_label);
    let any_child_visible = show_geometry
        || show_materials
        || show_supports
        || show_loads
        || physics_collections.any_visible()
        || show_mesh
        || show_study_settings
        || show_design_studies
        || show_results;
    let show_study_root = !is_filtering || root_label_match || any_child_visible;
    let is_unconfigured_study = sim_setup.supports.is_empty()
        && sim_setup.loads.is_empty()
        && sim_setup.thermal_bcs.is_empty()
        && sim_setup.contacts.is_empty()
        && sim_setup.bolt_preloads.is_empty()
        && sim_setup.body_materials.is_empty()
        && sim_setup.last_fea_result.is_none();

    let study_expanded = *study_open.read() || is_filtering;
    let geometry_expanded = *geometry_open.read() || is_filtering;
    let materials_expanded = *materials_open.read() || is_filtering;
    let supports_expanded = *supports_open.read() || is_filtering;
    let loads_expanded = *loads_open.read() || is_filtering;
    let thermal_expanded = *thermal_open.read() || is_filtering;
    let contacts_expanded = *contacts_open.read() || is_filtering;
    let bolts_expanded = *bolts_open.read() || is_filtering;
    let mesh_expanded = *mesh_open.read() || is_filtering;

    for (idx, _, _, enabled) in &display_supports {
        let id = format!("sim.browser.support.{idx}.more");
        let opts = item_more_options("Support", *idx, *enabled);
        register_popover_descriptor(&mut popover_registry, &id, opts, 188.0, support_item_select);
    }

    for (idx, _, _, enabled) in &display_loads {
        let id = format!("sim.browser.load.{idx}.more");
        let opts = item_more_options("Load", *idx, *enabled);
        register_popover_descriptor(&mut popover_registry, &id, opts, 188.0, load_item_select);
    }

    physics_collections.register_popovers(&mut popover_registry, physics_callbacks);

    for (idx, _, enabled) in &display_mesh_controls {
        let id = format!("sim.browser.mesh_control.{idx}.more");
        let opts = item_more_options("Mesh Control", *idx, *enabled);
        register_popover_descriptor(
            &mut popover_registry,
            &id,
            opts,
            196.0,
            mesh_control_item_select,
        );
    }

    let header_more_open = portal.read().is_open_for("sim.browser.more")
        || open_popover_id.as_deref() == Some("sim.browser.more");
    let materials_more_open = portal.read().is_open_for("sim.browser.materials.more")
        || open_popover_id.as_deref() == Some("sim.browser.materials.more");
    let supports_add_open = portal.read().is_open_for("sim.browser.supports.add")
        || open_popover_id.as_deref() == Some("sim.browser.supports.add");
    let supports_more_open = portal.read().is_open_for("sim.browser.supports.more")
        || open_popover_id.as_deref() == Some("sim.browser.supports.more");
    let loads_add_open = portal.read().is_open_for("sim.browser.loads.add")
        || open_popover_id.as_deref() == Some("sim.browser.loads.add");
    let loads_more_open = portal.read().is_open_for("sim.browser.loads.more")
        || open_popover_id.as_deref() == Some("sim.browser.loads.more");
    let mesh_more_open = portal.read().is_open_for("sim.browser.mesh.more")
        || open_popover_id.as_deref() == Some("sim.browser.mesh.more");

    let anchors_header = mounted_anchors.clone();
    let anchors_header_click = mounted_anchors.clone();
    let anchors_mat_more = mounted_anchors.clone();
    let anchors_mat_more_click = mounted_anchors.clone();
    let anchors_sup_add = mounted_anchors.clone();
    let anchors_sup_add_click = mounted_anchors.clone();
    let anchors_sup_more = mounted_anchors.clone();
    let anchors_sup_more_click = mounted_anchors.clone();
    let anchors_load_add = mounted_anchors.clone();
    let anchors_load_add_click = mounted_anchors.clone();
    let anchors_load_more = mounted_anchors.clone();
    let anchors_load_more_click = mounted_anchors.clone();
    let anchors_mesh_more = mounted_anchors.clone();
    let anchors_mesh_more_click = mounted_anchors.clone();

    let physics_ctx = physics::PhysicsRenderCtx {
        state,
        bridge,
        mounted_nodes,
        portal,
        mounted_anchors: mounted_anchors.clone(),
        open_popover_id: open_popover_id.clone(),
        selected_node,
    };

    rsx! {
        aside { id: "sim.browser", class: "left-sidebar browser-shell",
            div { class: "browser-header",
                span { class: "browser-title", "Simulation" }
                button {
                    id: "sim.browser.more",
                    "data-semantic-id": "sim.browser.more",
                    class: if header_more_open { "browser-icon-btn open" } else { "browser-icon-btn" },
                    title: "Study browser options",
                    onmounted: move |evt| {
                        let data = evt.data();
                        anchors_header
                            .borrow_mut()
                            .insert("sim.browser.more".to_owned(), data.clone());
                        register_mounted_node(mounted_nodes, state, "sim.browser.more", data);
                    },
                    onclick: move |evt| {
                        evt.stop_propagation();
                        let handle = anchors_header_click
                            .borrow()
                            .get("sim.browser.more")
                            .cloned();
                        open_portal_popover(
                            state,
                            portal,
                            "sim.browser.more",
                            handle,
                            more_options.clone(),
                            196.0,
                            more_select,
                        );
                    },
                    CadIconSvg { icon: CadIcon::MoreHorizontal, size: 16 }
                }
            }

            div { class: "browser-filter",
                CadIconSvg { icon: CadIcon::Search, size: 14 }
                input {
                    id: "sim.browser.filter",
                    "data-semantic-id": "sim.browser.filter",
                    class: "browser-filter-input",
                    r#type: "text",
                    placeholder: "Filter study",
                    value: "{filter_raw}",
                    onmounted: move |evt| {
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "sim.browser.filter",
                            evt.data(),
                        );
                    },
                    onfocus: move |_| {
                        state.write().text_input_focused = true;
                    },
                    onblur: move |_| {
                        state.write().text_input_focused = false;
                    },
                    oninput: move |evt| {
                        state.write().sim_setup.browser_filter = evt.value();
                    },
                }
                if !filter_raw.is_empty() {
                    button {
                        id: "sim.browser.filter.clear",
                        class: "browser-filter-clear",
                        title: "Clear filter",
                        onclick: move |_| {
                            state.write().sim_setup.browser_filter.clear();
                        },
                        "×"
                    }
                }
            }

            div { class: "browser-tree",
                if is_unconfigured_study && !is_filtering {
                    {physics::render_empty_state(&physics_ctx, study_open)}
                }
                if !show_study_root {
                    div { class: "browser-empty", "No matching study items" }
                } else {
                    div {
                        id: "sim.browser.study",
                        "data-semantic-id": "sim.browser.study",
                        class: "browser-row browser-depth-0",
                        onmounted: move |evt| {
                            register_mounted_node(
                                mounted_nodes,
                                state,
                                "sim.browser.study",
                                evt.data(),
                            );
                        },
                        onclick: move |_| {
                            let cur = *study_open.read();
                            study_open.set(!cur);
                        },
                        span { class: "browser-row-chevron",
                            CadIconSvg {
                                icon: if study_expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                                size: 14,
                            }
                        }
                        span { class: "browser-row-icon",
                            CadIconSvg { icon: CadIcon::Sim, size: 16 }
                        }
                        span { class: "browser-row-label", "{root_label}" }
                    }

                    if study_expanded {
                        if show_geometry {
                            div {
                                id: "sim.browser.geometry",
                                "data-semantic-id": "sim.browser.geometry",
                                class: "browser-row browser-depth-1",
                                onmounted: move |evt| {
                                    register_mounted_node(
                                        mounted_nodes,
                                        state,
                                        "sim.browser.geometry",
                                        evt.data(),
                                    );
                                },
                                onclick: move |_| {
                                    let cur = *geometry_open.read();
                                    geometry_open.set(!cur);
                                },
                                span { class: "browser-row-chevron",
                                    CadIconSvg {
                                        icon: if geometry_expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                                        size: 14,
                                    }
                                }
                                span { class: "browser-row-icon",
                                    CadIconSvg { icon: CadIcon::Folder, size: 16 }
                                }
                                span { class: "browser-row-label",
                                    {format!("Geometry ({})", sim_body_rows.len())}
                                }
                            }
                            if geometry_expanded {
                                for (raw_bid, body_label) in &display_bodies {
                                    {
                                        let bid = *raw_bid;
                                        let is_sel = selected_node == SimBrowserSelection::GeometryBody(bid);
                                        let row_id = format!("sim.browser.body.{bid}");
                                        let row_id_mount = row_id.clone();
                                        let row_cls = if is_sel {
                                            "browser-row browser-depth-2 selected"
                                        } else {
                                            "browser-row browser-depth-2"
                                        };
                                        rsx! {
                                            div {
                                                key: "geo-{bid}",
                                                id: "{row_id}",
                                                "data-semantic-id": "{row_id}",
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
                                                    select_browser_node(
                                                        state,
                                                        bridge,
                                                        portal,
                                                        SimBrowserSelection::GeometryBody(bid),
                                                        None,
                                                        None,
                                                        None,
                                                    );
                                                },
                                                span { class: "browser-row-leaf-spacer" }
                                                span { class: "browser-row-icon",
                                                    CadIconSvg { icon: CadIcon::Part, size: 16 }
                                                }
                                                span { class: "browser-row-label", "{body_label}" }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if show_materials {
                            div {
                                id: "sim.browser.materials",
                                "data-semantic-id": "sim.browser.materials",
                                class: "browser-row browser-depth-1",
                                onmounted: move |evt| {
                                    register_mounted_node(
                                        mounted_nodes,
                                        state,
                                        "sim.browser.materials",
                                        evt.data(),
                                    );
                                },
                                onclick: move |_| {
                                    let cur = *materials_open.read();
                                    materials_open.set(!cur);
                                },
                                span { class: "browser-row-chevron",
                                    CadIconSvg {
                                        icon: if materials_expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                                        size: 14,
                                    }
                                }
                                span { class: "browser-row-icon",
                                    CadIconSvg { icon: CadIcon::Folder, size: 16 }
                                }
                                span { class: "browser-row-label",
                                    {format!("Materials ({})", sim_body_rows.len())}
                                }
                                div { class: "browser-row-actions",
                                    button {
                                        id: "sim.browser.materials.add",
                                        "data-semantic-id": "sim.browser.materials.add",
                                        class: "browser-icon-btn add",
                                        title: "Open Material Library",
                                        onmounted: move |evt| {
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "sim.browser.materials.add",
                                                evt.data(),
                                            );
                                        },
                                        onclick: move |evt| {
                                            evt.stop_propagation();
                                            close_any_open_popover(state, portal);
                                            open_material_library(state, bridge, first_body_id, 0);
                                        },
                                        CadIconSvg { icon: CadIcon::Plus, size: 16 }
                                    }
                                    button {
                                        id: "sim.browser.materials.more",
                                        "data-semantic-id": "sim.browser.materials.more",
                                        class: if materials_more_open {
                                            "browser-icon-btn open"
                                        } else {
                                            "browser-icon-btn"
                                        },
                                        title: "Material actions",
                                        onmounted: move |evt| {
                                            let data = evt.data();
                                            anchors_mat_more
                                                .borrow_mut()
                                                .insert("sim.browser.materials.more".to_owned(), data.clone());
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "sim.browser.materials.more",
                                                data,
                                            );
                                        },
                                        onclick: move |evt| {
                                            evt.stop_propagation();
                                            let handle = anchors_mat_more_click
                                                .borrow()
                                                .get("sim.browser.materials.more")
                                                .cloned();
                                            open_portal_popover(
                                                state,
                                                portal,
                                                "sim.browser.materials.more",
                                                handle,
                                                materials_more_options.clone(),
                                                212.0,
                                                materials_more_select,
                                            );
                                        },
                                        CadIconSvg { icon: CadIcon::MoreHorizontal, size: 16 }
                                    }
                                }
                            }
                            if materials_expanded {
                                for (idx, raw_bid, mat_label) in &display_materials {
                                    {
                                        let mat_idx = *idx;
                                        let bid = BodyId(*raw_bid);
                                        let is_sel = selected_node == SimBrowserSelection::Material(mat_idx);
                                        let row_id = format!("sim.browser.material.{mat_idx}");
                                        let row_id_mount = row_id.clone();
                                        let row_cls = if is_sel {
                                            "browser-row browser-depth-2 selected"
                                        } else {
                                            "browser-row browser-depth-2"
                                        };
                                        rsx! {
                                            div {
                                                key: "mat-{mat_idx}-{raw_bid}",
                                                id: "{row_id}",
                                                "data-semantic-id": "{row_id}",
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
                                                    select_browser_node(
                                                        state,
                                                        bridge,
                                                        portal,
                                                        SimBrowserSelection::Material(mat_idx),
                                                        Some(bid),
                                                        None,
                                                        None,
                                                    );
                                                },
                                                span { class: "browser-row-leaf-spacer" }
                                                span { class: "browser-row-icon",
                                                    CadIconSvg { icon: CadIcon::Material, size: 16 }
                                                }
                                                span { class: "browser-row-label", "{mat_label}" }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if show_supports {
                            div {
                                id: "sim.browser.supports",
                                "data-semantic-id": "sim.browser.supports",
                                class: "browser-row browser-depth-1",
                                onmounted: move |evt| {
                                    register_mounted_node(
                                        mounted_nodes,
                                        state,
                                        "sim.browser.supports",
                                        evt.data(),
                                    );
                                },
                                onclick: move |_| {
                                    let cur = *supports_open.read();
                                    supports_open.set(!cur);
                                },
                                span { class: "browser-row-chevron",
                                    CadIconSvg {
                                        icon: if supports_expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                                        size: 14,
                                    }
                                }
                                span { class: "browser-row-icon",
                                    CadIconSvg { icon: CadIcon::Folder, size: 16 }
                                }
                                span { class: "browser-row-label",
                                    {format!("Supports ({})", sim_setup.supports.len())}
                                }
                                div { class: "browser-row-actions",
                                    button {
                                        id: "sim.browser.supports.add",
                                        "data-semantic-id": "sim.browser.supports.add",
                                        class: if supports_add_open {
                                            "browser-icon-btn add open"
                                        } else {
                                            "browser-icon-btn add"
                                        },
                                        title: "Add support",
                                        onmounted: move |evt| {
                                            let data = evt.data();
                                            anchors_sup_add
                                                .borrow_mut()
                                                .insert("sim.browser.supports.add".to_owned(), data.clone());
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "sim.browser.supports.add",
                                                data,
                                            );
                                        },
                                        onclick: move |evt| {
                                            evt.stop_propagation();
                                            let handle = anchors_sup_add_click
                                                .borrow()
                                                .get("sim.browser.supports.add")
                                                .cloned();
                                            open_portal_popover(
                                                state,
                                                portal,
                                                "sim.browser.supports.add",
                                                handle,
                                                supports_add_opts.clone(),
                                                216.0,
                                                supports_add_select,
                                            );
                                        },
                                        CadIconSvg { icon: CadIcon::Plus, size: 16 }
                                    }
                                    button {
                                        id: "sim.browser.supports.more",
                                        "data-semantic-id": "sim.browser.supports.more",
                                        class: if supports_more_open {
                                            "browser-icon-btn open"
                                        } else {
                                            "browser-icon-btn"
                                        },
                                        title: "Support actions",
                                        onmounted: move |evt| {
                                            let data = evt.data();
                                            anchors_sup_more
                                                .borrow_mut()
                                                .insert("sim.browser.supports.more".to_owned(), data.clone());
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "sim.browser.supports.more",
                                                data,
                                            );
                                        },
                                        onclick: move |evt| {
                                            evt.stop_propagation();
                                            let handle = anchors_sup_more_click
                                                .borrow()
                                                .get("sim.browser.supports.more")
                                                .cloned();
                                            open_portal_popover(
                                                state,
                                                portal,
                                                "sim.browser.supports.more",
                                                handle,
                                                supports_more_opts.clone(),
                                                200.0,
                                                supports_more_select,
                                            );
                                        },
                                        CadIconSvg { icon: CadIcon::MoreHorizontal, size: 16 }
                                    }
                                }
                            }
                            if supports_expanded {
                                for (idx, sid, name, enabled) in &display_supports {
                                    {
                                        let sup_idx = *idx;
                                        let sup_id = *sid;
                                        let sup_enabled = *enabled;
                                        let is_sel = selected_node == SimBrowserSelection::Support(sup_idx);
                                        let row_id = format!("sim.browser.support.{sup_idx}");
                                        let row_id_mount = row_id.clone();
                                        let eye_id = format!("sim.browser.support.{sup_idx}.eye");
                                        let eye_id_mount = eye_id.clone();
                                        let more_id = format!("sim.browser.support.{sup_idx}.more");
                                        let more_id_mount = more_id.clone();
                                        let more_id_click = more_id.clone();
                                        let anchors_item = mounted_anchors.clone();
                                        let anchors_item_click = mounted_anchors.clone();
                                        let more_open = portal.read().is_open_for(&more_id)
                                            || open_popover_id.as_deref() == Some(more_id.as_str());
                                        let mut row_cls = String::from("browser-row browser-depth-2");
                                        if is_sel {
                                            row_cls.push_str(" selected");
                                        }
                                        if !sup_enabled {
                                            row_cls.push_str(" dimmed");
                                        }
                                        let eye_cls = if !sup_enabled {
                                            "browser-icon-btn dimmed"
                                        } else if is_sel {
                                            "browser-icon-btn active"
                                        } else {
                                            "browser-icon-btn"
                                        };
                                        let item_opts = item_more_options("Support", sup_idx, sup_enabled);
                                        rsx! {
                                            div {
                                                key: "sup-{sup_id}",
                                                id: "{row_id}",
                                                "data-semantic-id": "{row_id}",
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
                                                    select_browser_node(
                                                        state,
                                                        bridge,
                                                        portal,
                                                        SimBrowserSelection::Support(sup_idx),
                                                        None,
                                                        Some((sup_idx, sup_id)),
                                                        None,
                                                    );
                                                },
                                                span { class: "browser-row-leaf-spacer" }
                                                span { class: "browser-row-icon support",
                                                    CadIconSvg { icon: CadIcon::Support, size: 16 }
                                                }
                                                span { class: "browser-row-label", "{name}" }
                                                div { class: "browser-row-actions",
                                                    button {
                                                        id: "{eye_id}",
                                                        "data-semantic-id": "{eye_id}",
                                                        class: "{eye_cls}",
                                                        title: if sup_enabled {
                                                            "Hide support"
                                                        } else {
                                                            "Show support"
                                                        },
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
                                                            if let Some(sup) = app.sim_setup.supports.get_mut(sup_idx) {
                                                                sup.enabled = !sup.enabled;
                                                            }
                                                            app.sim_setup.sync_items_to_legacy();
                                                            app.update_sim_overlay_arrows();
                                                            app.bump_sketch_revision();
                                                            sync_bridge(&bridge.read(), &app);
                                                        },
                                                        CadIconSvg {
                                                            icon: if sup_enabled {
                                                                CadIcon::Eye
                                                            } else {
                                                                CadIcon::EyeOff
                                                            },
                                                            size: 16,
                                                        }
                                                    }
                                                    button {
                                                        id: "{more_id}",
                                                        "data-semantic-id": "{more_id}",
                                                        class: if more_open {
                                                            "browser-icon-btn open"
                                                        } else {
                                                            "browser-icon-btn"
                                                        },
                                                        title: "Support options",
                                                        onmounted: move |evt| {
                                                            let data = evt.data();
                                                            anchors_item
                                                                .borrow_mut()
                                                                .insert(more_id_mount.clone(), data.clone());
                                                            register_mounted_node(
                                                                mounted_nodes,
                                                                state,
                                                                more_id_mount.clone(),
                                                                data,
                                                            );
                                                        },
                                                        onclick: move |evt| {
                                                            evt.stop_propagation();
                                                            let handle = anchors_item_click
                                                                .borrow()
                                                                .get(&more_id_click)
                                                                .cloned();
                                                            open_portal_popover(
                                                                state,
                                                                portal,
                                                                &more_id_click,
                                                                handle,
                                                                item_opts.clone(),
                                                                188.0,
                                                                support_item_select,
                                                            );
                                                        },
                                                        CadIconSvg { icon: CadIcon::MoreHorizontal, size: 16 }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if show_loads {
                            div {
                                id: "sim.browser.loads",
                                "data-semantic-id": "sim.browser.loads",
                                class: "browser-row browser-depth-1",
                                onmounted: move |evt| {
                                    register_mounted_node(
                                        mounted_nodes,
                                        state,
                                        "sim.browser.loads",
                                        evt.data(),
                                    );
                                },
                                onclick: move |_| {
                                    let cur = *loads_open.read();
                                    loads_open.set(!cur);
                                },
                                span { class: "browser-row-chevron",
                                    CadIconSvg {
                                        icon: if loads_expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                                        size: 14,
                                    }
                                }
                                span { class: "browser-row-icon",
                                    CadIconSvg { icon: CadIcon::Folder, size: 16 }
                                }
                                span { class: "browser-row-label",
                                    {format!("Loads ({})", sim_setup.loads.len())}
                                }
                                div { class: "browser-row-actions",
                                    button {
                                        id: "sim.browser.loads.add",
                                        "data-semantic-id": "sim.browser.loads.add",
                                        class: if loads_add_open {
                                            "browser-icon-btn add open"
                                        } else {
                                            "browser-icon-btn add"
                                        },
                                        title: "Add load",
                                        onmounted: move |evt| {
                                            let data = evt.data();
                                            anchors_load_add
                                                .borrow_mut()
                                                .insert("sim.browser.loads.add".to_owned(), data.clone());
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "sim.browser.loads.add",
                                                data,
                                            );
                                        },
                                        onclick: move |evt| {
                                            evt.stop_propagation();
                                            let handle = anchors_load_add_click
                                                .borrow()
                                                .get("sim.browser.loads.add")
                                                .cloned();
                                            open_portal_popover(
                                                state,
                                                portal,
                                                "sim.browser.loads.add",
                                                handle,
                                                loads_add_opts.clone(),
                                                216.0,
                                                loads_add_select,
                                            );
                                        },
                                        CadIconSvg { icon: CadIcon::Plus, size: 16 }
                                    }
                                    button {
                                        id: "sim.browser.loads.more",
                                        "data-semantic-id": "sim.browser.loads.more",
                                        class: if loads_more_open {
                                            "browser-icon-btn open"
                                        } else {
                                            "browser-icon-btn"
                                        },
                                        title: "Load actions",
                                        onmounted: move |evt| {
                                            let data = evt.data();
                                            anchors_load_more
                                                .borrow_mut()
                                                .insert("sim.browser.loads.more".to_owned(), data.clone());
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "sim.browser.loads.more",
                                                data,
                                            );
                                        },
                                        onclick: move |evt| {
                                            evt.stop_propagation();
                                            let handle = anchors_load_more_click
                                                .borrow()
                                                .get("sim.browser.loads.more")
                                                .cloned();
                                            open_portal_popover(
                                                state,
                                                portal,
                                                "sim.browser.loads.more",
                                                handle,
                                                loads_more_opts.clone(),
                                                204.0,
                                                loads_more_select,
                                            );
                                        },
                                        CadIconSvg { icon: CadIcon::MoreHorizontal, size: 16 }
                                    }
                                }
                            }
                            if loads_expanded {
                                for (idx, lid, name, enabled) in &display_loads {
                                    {
                                        let load_idx = *idx;
                                        let load_id = *lid;
                                        let load_enabled = *enabled;
                                        let is_sel = selected_node == SimBrowserSelection::Load(load_idx);
                                        let row_id = format!("sim.browser.load.{load_idx}");
                                        let row_id_mount = row_id.clone();
                                        let eye_id = format!("sim.browser.load.{load_idx}.eye");
                                        let eye_id_mount = eye_id.clone();
                                        let more_id = format!("sim.browser.load.{load_idx}.more");
                                        let more_id_mount = more_id.clone();
                                        let more_id_click = more_id.clone();
                                        let anchors_item = mounted_anchors.clone();
                                        let anchors_item_click = mounted_anchors.clone();
                                        let more_open = portal.read().is_open_for(&more_id)
                                            || open_popover_id.as_deref() == Some(more_id.as_str());
                                        let mut row_cls = String::from("browser-row browser-depth-2");
                                        if is_sel {
                                            row_cls.push_str(" selected");
                                        }
                                        if !load_enabled {
                                            row_cls.push_str(" dimmed");
                                        }
                                        let eye_cls = if !load_enabled {
                                            "browser-icon-btn dimmed"
                                        } else if is_sel {
                                            "browser-icon-btn active"
                                        } else {
                                            "browser-icon-btn"
                                        };
                                        let item_opts = item_more_options("Load", load_idx, load_enabled);
                                        rsx! {
                                            div {
                                                key: "load-{load_id}",
                                                id: "{row_id}",
                                                "data-semantic-id": "{row_id}",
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
                                                    select_browser_node(
                                                        state,
                                                        bridge,
                                                        portal,
                                                        SimBrowserSelection::Load(load_idx),
                                                        None,
                                                        None,
                                                        Some((load_idx, load_id)),
                                                    );
                                                },
                                                span { class: "browser-row-leaf-spacer" }
                                                span { class: "browser-row-icon load",
                                                    CadIconSvg { icon: CadIcon::Load, size: 16 }
                                                }
                                                span { class: "browser-row-label", "{name}" }
                                                div { class: "browser-row-actions",
                                                    button {
                                                        id: "{eye_id}",
                                                        "data-semantic-id": "{eye_id}",
                                                        class: "{eye_cls}",
                                                        title: if load_enabled {
                                                            "Hide load"
                                                        } else {
                                                            "Show load"
                                                        },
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
                                                            if let Some(load) = app.sim_setup.loads.get_mut(load_idx) {
                                                                load.enabled = !load.enabled;
                                                            }
                                                            app.sim_setup.sync_items_to_legacy();
                                                            app.update_sim_overlay_arrows();
                                                            app.bump_sketch_revision();
                                                            sync_bridge(&bridge.read(), &app);
                                                        },
                                                        CadIconSvg {
                                                            icon: if load_enabled {
                                                                CadIcon::Eye
                                                            } else {
                                                                CadIcon::EyeOff
                                                            },
                                                            size: 16,
                                                        }
                                                    }
                                                    button {
                                                        id: "{more_id}",
                                                        "data-semantic-id": "{more_id}",
                                                        class: if more_open {
                                                            "browser-icon-btn open"
                                                        } else {
                                                            "browser-icon-btn"
                                                        },
                                                        title: "Load options",
                                                        onmounted: move |evt| {
                                                            let data = evt.data();
                                                            anchors_item
                                                                .borrow_mut()
                                                                .insert(more_id_mount.clone(), data.clone());
                                                            register_mounted_node(
                                                                mounted_nodes,
                                                                state,
                                                                more_id_mount.clone(),
                                                                data,
                                                            );
                                                        },
                                                        onclick: move |evt| {
                                                            evt.stop_propagation();
                                                            let handle = anchors_item_click
                                                                .borrow()
                                                                .get(&more_id_click)
                                                                .cloned();
                                                            open_portal_popover(
                                                                state,
                                                                portal,
                                                                &more_id_click,
                                                                handle,
                                                                item_opts.clone(),
                                                                188.0,
                                                                load_item_select,
                                                            );
                                                        },
                                                        CadIconSvg { icon: CadIcon::MoreHorizontal, size: 16 }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if physics_collections.show_thermal_bcs {
                            {physics::render_thermal_bcs(
                                &physics_ctx,
                                thermal_open,
                                thermal_expanded,
                                sim_setup.thermal_bcs.len(),
                                &physics_collections.display_thermal_bcs,
                                physics_callbacks.thermal_item_select,
                            )}
                        }

                        if physics_collections.show_contacts {
                            {physics::render_contacts(
                                &physics_ctx,
                                contacts_open,
                                contacts_expanded,
                                sim_setup.contacts.len(),
                                &physics_collections.display_contacts,
                                physics_callbacks.contact_item_select,
                            )}
                        }

                        if physics_collections.show_bolts {
                            {physics::render_bolt_preloads(
                                &physics_ctx,
                                bolts_open,
                                bolts_expanded,
                                sim_setup.bolt_preloads.len(),
                                &physics_collections.display_bolts,
                                physics_callbacks.bolt_item_select,
                            )}
                        }

                        if show_mesh {
                            div {
                                id: "sim.browser.mesh",
                                "data-semantic-id": "sim.browser.mesh",
                                class: "browser-row browser-depth-1",
                                onmounted: move |evt| {
                                    register_mounted_node(
                                        mounted_nodes,
                                        state,
                                        "sim.browser.mesh",
                                        evt.data(),
                                    );
                                },
                                onclick: move |_| {
                                    let cur = *mesh_open.read();
                                    mesh_open.set(!cur);
                                },
                                span { class: "browser-row-chevron",
                                    CadIconSvg {
                                        icon: if mesh_expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                                        size: 14,
                                    }
                                }
                                span { class: "browser-row-icon",
                                    CadIconSvg { icon: CadIcon::Sim, size: 16 }
                                }
                                span { class: "browser-row-label", "Mesh" }
                                div { class: "browser-row-actions",
                                    button {
                                        id: "sim.browser.mesh.add",
                                        "data-semantic-id": "sim.browser.mesh.add",
                                        class: "browser-icon-btn add",
                                        title: "Add local mesh control",
                                        onmounted: move |evt| {
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "sim.browser.mesh.add",
                                                evt.data(),
                                            );
                                        },
                                        onclick: move |evt| {
                                            evt.stop_propagation();
                                            close_any_open_popover(state, portal);
                                            mesh_open.set(true);
                                            add_local_mesh_control(state, bridge);
                                        },
                                        CadIconSvg { icon: CadIcon::Plus, size: 16 }
                                    }
                                    button {
                                        id: "sim.browser.mesh.more",
                                        "data-semantic-id": "sim.browser.mesh.more",
                                        class: if mesh_more_open {
                                            "browser-icon-btn open"
                                        } else {
                                            "browser-icon-btn"
                                        },
                                        title: "Mesh actions",
                                        onmounted: move |evt| {
                                            let data = evt.data();
                                            anchors_mesh_more
                                                .borrow_mut()
                                                .insert("sim.browser.mesh.more".to_owned(), data.clone());
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "sim.browser.mesh.more",
                                                data,
                                            );
                                        },
                                        onclick: move |evt| {
                                            evt.stop_propagation();
                                            let handle = anchors_mesh_more_click
                                                .borrow()
                                                .get("sim.browser.mesh.more")
                                                .cloned();
                                            open_portal_popover(
                                                state,
                                                portal,
                                                "sim.browser.mesh.more",
                                                handle,
                                                mesh_more_opts.clone(),
                                                196.0,
                                                mesh_more_select,
                                            );
                                        },
                                        CadIconSvg { icon: CadIcon::MoreHorizontal, size: 16 }
                                    }
                                }
                            }
                            if mesh_expanded {
                                if show_global_mesh {
                                    div {
                                        id: "sim.browser.global-mesh",
                                        "data-semantic-id": "sim.browser.global-mesh",
                                        class: if selected_node == SimBrowserSelection::GlobalMesh {
                                            "browser-row browser-depth-2 selected"
                                        } else {
                                            "browser-row browser-depth-2"
                                        },
                                        onmounted: move |evt| {
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                "sim.browser.global-mesh",
                                                evt.data(),
                                            );
                                        },
                                        onclick: move |_| {
                                            select_browser_node(
                                                state,
                                                bridge,
                                                portal,
                                                SimBrowserSelection::GlobalMesh,
                                                None,
                                                None,
                                                None,
                                            );
                                        },
                                        span { class: "browser-row-leaf-spacer" }
                                        span { class: "browser-row-icon",
                                            CadIconSvg { icon: CadIcon::Sim, size: 16 }
                                        }
                                        span { class: "browser-row-label", "Global Mesh" }
                                    }
                                }
                                for (idx, mc_name, enabled) in &display_mesh_controls {
                                    {
                                        let mc_idx = *idx;
                                        let is_sel = selected_node == SimBrowserSelection::MeshControl(mc_idx);
                                        let row_id = format!("sim.browser.mesh_control.{mc_idx}");
                                        let row_id_mount = row_id.clone();
                                        let more_id = format!("sim.browser.mesh_control.{mc_idx}.more");
                                        let more_id_mount = more_id.clone();
                                        let more_id_click = more_id.clone();
                                        let anchors_item = mounted_anchors.clone();
                                        let anchors_item_click = mounted_anchors.clone();
                                        let more_open = portal.read().is_open_for(&more_id)
                                            || open_popover_id.as_deref() == Some(more_id.as_str());
                                        let mut row_cls = String::from("browser-row browser-depth-2");
                                        if is_sel {
                                            row_cls.push_str(" selected");
                                        }
                                        if !*enabled {
                                            row_cls.push_str(" dimmed");
                                        }
                                        let item_opts =
                                            item_more_options("Mesh Control", mc_idx, *enabled);
                                        rsx! {
                                            div {
                                                key: "mc-{mc_idx}",
                                                id: "{row_id}",
                                                "data-semantic-id": "{row_id}",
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
                                                    select_browser_node(
                                                        state,
                                                        bridge,
                                                        portal,
                                                        SimBrowserSelection::MeshControl(mc_idx),
                                                        None,
                                                        None,
                                                        None,
                                                    );
                                                },
                                                span { class: "browser-row-leaf-spacer" }
                                                span { class: "browser-row-icon",
                                                    CadIconSvg { icon: CadIcon::Sim, size: 16 }
                                                }
                                                span { class: "browser-row-label", "{mc_name}" }
                                                div { class: "browser-row-actions",
                                                    button {
                                                        id: "{more_id}",
                                                        "data-semantic-id": "{more_id}",
                                                        class: if more_open {
                                                            "browser-icon-btn open"
                                                        } else {
                                                            "browser-icon-btn"
                                                        },
                                                        title: "Mesh control options",
                                                        onmounted: move |evt| {
                                                            let data = evt.data();
                                                            anchors_item
                                                                .borrow_mut()
                                                                .insert(more_id_mount.clone(), data.clone());
                                                            register_mounted_node(
                                                                mounted_nodes,
                                                                state,
                                                                more_id_mount.clone(),
                                                                data,
                                                            );
                                                        },
                                                        onclick: move |evt| {
                                                            evt.stop_propagation();
                                                            let handle = anchors_item_click
                                                                .borrow()
                                                                .get(&more_id_click)
                                                                .cloned();
                                                            open_portal_popover(
                                                                state,
                                                                portal,
                                                                &more_id_click,
                                                                handle,
                                                                item_opts.clone(),
                                                                196.0,
                                                                mesh_control_item_select,
                                                            );
                                                        },
                                                        CadIconSvg { icon: CadIcon::MoreHorizontal, size: 16 }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if show_study_settings {
                            div {
                                id: "sim.browser.study-settings",
                                "data-semantic-id": "sim.browser.study-settings",
                                class: if selected_node == SimBrowserSelection::StudySettings {
                                    "browser-row browser-depth-1 selected"
                                } else {
                                    "browser-row browser-depth-1"
                                },
                                onmounted: move |evt| {
                                    register_mounted_node(
                                        mounted_nodes,
                                        state,
                                        "sim.browser.study-settings",
                                        evt.data(),
                                    );
                                },
                                onclick: move |_| {
                                    select_browser_node(
                                        state,
                                        bridge,
                                        portal,
                                        SimBrowserSelection::StudySettings,
                                        None,
                                        None,
                                        None,
                                    );
                                },
                                span { class: "browser-row-leaf-spacer" }
                                span { class: "browser-row-icon",
                                    CadIconSvg { icon: CadIcon::Settings, size: 16 }
                                }
                                span { class: "browser-row-label", "Study Settings" }
                            }
                        }

                        if show_design_studies {
                            {physics::render_design_studies(&physics_ctx)}
                        }

                        if show_results {
                            div {
                                id: "sim.browser.results",
                                "data-semantic-id": "sim.browser.results",
                                class: if selected_node == SimBrowserSelection::Results {
                                    "browser-row browser-depth-1 selected"
                                } else {
                                    "browser-row browser-depth-1"
                                },
                                onmounted: move |evt| {
                                    register_mounted_node(
                                        mounted_nodes,
                                        state,
                                        "sim.browser.results",
                                        evt.data(),
                                    );
                                },
                                onclick: move |_| {
                                    select_browser_node(
                                        state,
                                        bridge,
                                        portal,
                                        SimBrowserSelection::Results,
                                        None,
                                        None,
                                        None,
                                    );
                                },
                                span { class: "browser-row-leaf-spacer" }
                                span { class: "browser-row-icon",
                                    CadIconSvg { icon: CadIcon::Chart, size: 16 }
                                }
                                span { class: "browser-row-label",
                                    {format!("Results ({results_count})")}
                                }
                            }
                        }
                    }
                }
            }

            footer { class: "browser-footer",
                if is_solving {
                    div { class: "browser-run-row",
                        button {
                            id: "sim.run_study",
                            "data-semantic-id": "sim.run_study",
                            class: "browser-run-btn running",
                            disabled: true,
                            onmounted: move |evt| {
                                register_mounted_node(
                                    mounted_nodes,
                                    state,
                                    "sim.run_study",
                                    evt.data(),
                                );
                            },
                            CadIconSvg { icon: CadIcon::Play, size: 15 }
                            span { "Running..." }
                        }
                        button {
                            id: "sim.run_study.cancel",
                            "data-semantic-id": "sim.run_study.cancel",
                            class: "browser-cancel-btn",
                            title: "Cancel active FEA solve",
                            onmounted: move |evt| {
                                register_mounted_node(
                                    mounted_nodes,
                                    state,
                                    "sim.run_study.cancel",
                                    evt.data(),
                                );
                            },
                            onclick: move |_| {
                                let mut app = state.write();
                                app.cancel_active_fea();
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Cancel"
                        }
                    }
                } else {
                    button {
                        id: "sim.run_study",
                        "data-semantic-id": "sim.run_study",
                        class: "browser-run-btn",
                        onmounted: move |evt| {
                            register_mounted_node(
                                mounted_nodes,
                                state,
                                "sim.run_study",
                                evt.data(),
                            );
                        },
                        onclick: move |_| {
                            close_any_open_popover(state, portal);
                            dispatch_fea_study_browser(state, bridge);
                        },
                        CadIconSvg { icon: CadIcon::Play, size: 15 }
                        span { "Run Study" }
                    }
                }
            }
        }
    }
}
