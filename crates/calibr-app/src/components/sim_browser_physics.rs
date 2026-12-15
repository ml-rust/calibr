//! Multi-physics collection renderers and helpers for [`super::SimBrowser`].

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use dioxus_native::prelude::*;

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::components::widgets::{OverlayPortalState, PopoverRegistry};
use crate::state::{
    InspectorPanel, SimBoltPreloadItem, SimBrowserSelection, SimCollectorTarget, SimContactItem,
    SimSetupState, SimSetupTab, SimStudyKind, SimThermalBcItem, StudioState,
};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

/// Shared context passed from `SimBrowser` to multi-physics collection renderers.
pub(super) struct PhysicsRenderCtx {
    pub(super) state: Signal<StudioState>,
    pub(super) bridge: CopyValue<SharedViewportBridge>,
    pub(super) mounted_nodes: LiveMountedNodes,
    pub(super) portal: Signal<OverlayPortalState>,
    pub(super) mounted_anchors: Rc<RefCell<BTreeMap<String, Rc<MountedData>>>>,
    pub(super) open_popover_id: Option<String>,
    pub(super) selected_node: SimBrowserSelection,
}

/// Filtered multi-physics collections displayed in the simulation browser tree.
pub(super) struct PhysicsCollections {
    pub(super) show_thermal_bcs: bool,
    pub(super) display_thermal_bcs: Vec<(usize, u64, String, bool)>,
    pub(super) show_contacts: bool,
    pub(super) display_contacts: Vec<(usize, u64, String, bool)>,
    pub(super) show_bolts: bool,
    pub(super) display_bolts: Vec<(usize, u64, String, bool)>,
}

/// Item-level popover callbacks for Thermal BCs, Contacts, and Bolt Preloads.
#[derive(Clone, Copy)]
pub(super) struct PhysicsCallbacks {
    pub(super) thermal_item_select: Callback<String>,
    pub(super) contact_item_select: Callback<String>,
    pub(super) bolt_item_select: Callback<String>,
}

pub(super) fn add_thermal_bc(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
) {
    let mut app = state.write();
    let id = app.sim_setup.next_thermal_bc_id();
    app.sim_setup.thermal_bcs.push(SimThermalBcItem {
        id,
        name: format!("Thermal BC {id}"),
        ..SimThermalBcItem::default()
    });
    let idx = app.sim_setup.thermal_bcs.len() - 1;
    app.sim_setup.active_thermal_bc_idx = idx;
    app.sim_setup.selected_node = SimBrowserSelection::ThermalBc(idx);
    app.sim_setup.active_tab = SimSetupTab::Setup;
    app.active_sim_collector = Some(SimCollectorTarget::ThermalBc);
    app.inspector = InspectorPanel::SimSetup;
    app.update_sim_overlay_arrows();
    app.bump_sketch_revision();
    sync_bridge(&bridge.read(), &app);
}

pub(super) fn add_contact_pair(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
) {
    let mut app = state.write();
    let id = app.sim_setup.next_contact_id();
    app.sim_setup.contacts.push(SimContactItem {
        id,
        name: format!("Contact {id}"),
        ..SimContactItem::default()
    });
    let idx = app.sim_setup.contacts.len() - 1;
    app.sim_setup.active_contact_idx = idx;
    app.sim_setup.selected_node = SimBrowserSelection::Contact(idx);
    app.sim_setup.active_tab = SimSetupTab::Setup;
    app.active_sim_collector = Some(SimCollectorTarget::ContactMaster);
    app.inspector = InspectorPanel::SimSetup;
    app.update_sim_overlay_arrows();
    app.bump_sketch_revision();
    sync_bridge(&bridge.read(), &app);
}

pub(super) fn add_bolt_preload(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
) {
    let mut app = state.write();
    let id = app.sim_setup.next_bolt_id();
    app.sim_setup.bolt_preloads.push(SimBoltPreloadItem {
        id,
        name: format!("Bolt {id}"),
        ..SimBoltPreloadItem::default()
    });
    let idx = app.sim_setup.bolt_preloads.len() - 1;
    app.sim_setup.active_bolt_idx = idx;
    app.sim_setup.selected_node = SimBrowserSelection::BoltPreload(idx);
    app.sim_setup.active_tab = SimSetupTab::Setup;
    app.active_sim_collector = Some(SimCollectorTarget::BoltPreload);
    app.inspector = InspectorPanel::SimSetup;
    app.update_sim_overlay_arrows();
    app.bump_sketch_revision();
    sync_bridge(&bridge.read(), &app);
}

impl PhysicsCallbacks {
    pub(super) fn new(
        mut state: Signal<StudioState>,
        bridge: CopyValue<SharedViewportBridge>,
    ) -> Self {
        let thermal_item_select = Callback::new(move |choice: String| {
            let Some((cmd, idx)) = super::parse_indexed_command(&choice) else {
                return;
            };
            let mut app = state.write();
            if idx >= app.sim_setup.thermal_bcs.len() {
                return;
            }
            match cmd {
                "edit" => {
                    app.sim_setup.active_thermal_bc_idx = idx;
                    app.sim_setup.selected_node = SimBrowserSelection::ThermalBc(idx);
                    app.sim_setup.active_tab = SimSetupTab::Setup;
                    app.inspector = InspectorPanel::SimSetup;
                }
                "toggle" => {
                    if let Some(tbc) = app.sim_setup.thermal_bcs.get_mut(idx) {
                        tbc.enabled = !tbc.enabled;
                    }
                    app.update_sim_overlay_arrows();
                    app.bump_sketch_revision();
                }
                "remove" => {
                    app.sim_setup.thermal_bcs.remove(idx);
                    if app.sim_setup.thermal_bcs.is_empty() {
                        app.sim_setup.active_thermal_bc_idx = 0;
                        app.sim_setup.selected_node = SimBrowserSelection::StudySettings;
                    } else {
                        let next = idx.min(app.sim_setup.thermal_bcs.len() - 1);
                        app.sim_setup.active_thermal_bc_idx = next;
                        app.sim_setup.selected_node = SimBrowserSelection::ThermalBc(next);
                    }
                    app.update_sim_overlay_arrows();
                    app.bump_sketch_revision();
                }
                _ => {}
            }
            sync_bridge(&bridge.read(), &app);
        });

        let contact_item_select = Callback::new(move |choice: String| {
            let Some((cmd, idx)) = super::parse_indexed_command(&choice) else {
                return;
            };
            let mut app = state.write();
            if idx >= app.sim_setup.contacts.len() {
                return;
            }
            match cmd {
                "edit" => {
                    app.sim_setup.active_contact_idx = idx;
                    app.sim_setup.selected_node = SimBrowserSelection::Contact(idx);
                    app.sim_setup.active_tab = SimSetupTab::Setup;
                    app.inspector = InspectorPanel::SimSetup;
                }
                "toggle" => {
                    if let Some(c) = app.sim_setup.contacts.get_mut(idx) {
                        c.enabled = !c.enabled;
                    }
                    app.update_sim_overlay_arrows();
                    app.bump_sketch_revision();
                }
                "remove" => {
                    app.sim_setup.contacts.remove(idx);
                    if app.sim_setup.contacts.is_empty() {
                        app.sim_setup.active_contact_idx = 0;
                        app.sim_setup.selected_node = SimBrowserSelection::StudySettings;
                    } else {
                        let next = idx.min(app.sim_setup.contacts.len() - 1);
                        app.sim_setup.active_contact_idx = next;
                        app.sim_setup.selected_node = SimBrowserSelection::Contact(next);
                    }
                    app.update_sim_overlay_arrows();
                    app.bump_sketch_revision();
                }
                _ => {}
            }
            sync_bridge(&bridge.read(), &app);
        });

        let bolt_item_select = Callback::new(move |choice: String| {
            let Some((cmd, idx)) = super::parse_indexed_command(&choice) else {
                return;
            };
            let mut app = state.write();
            if idx >= app.sim_setup.bolt_preloads.len() {
                return;
            }
            match cmd {
                "edit" => {
                    app.sim_setup.active_bolt_idx = idx;
                    app.sim_setup.selected_node = SimBrowserSelection::BoltPreload(idx);
                    app.sim_setup.active_tab = SimSetupTab::Setup;
                    app.inspector = InspectorPanel::SimSetup;
                }
                "toggle" => {
                    if let Some(b) = app.sim_setup.bolt_preloads.get_mut(idx) {
                        b.enabled = !b.enabled;
                    }
                    app.update_sim_overlay_arrows();
                    app.bump_sketch_revision();
                }
                "remove" => {
                    app.sim_setup.bolt_preloads.remove(idx);
                    if app.sim_setup.bolt_preloads.is_empty() {
                        app.sim_setup.active_bolt_idx = 0;
                        app.sim_setup.selected_node = SimBrowserSelection::StudySettings;
                    } else {
                        let next = idx.min(app.sim_setup.bolt_preloads.len() - 1);
                        app.sim_setup.active_bolt_idx = next;
                        app.sim_setup.selected_node = SimBrowserSelection::BoltPreload(next);
                    }
                    app.update_sim_overlay_arrows();
                    app.bump_sketch_revision();
                }
                _ => {}
            }
            sync_bridge(&bridge.read(), &app);
        });

        Self {
            thermal_item_select,
            contact_item_select,
            bolt_item_select,
        }
    }
}

impl PhysicsCollections {
    pub(super) fn from_setup(
        sim_setup: &SimSetupState,
        filter_q: &str,
        is_filtering: bool,
    ) -> Self {
        let has_thermal_collection = !sim_setup.thermal_bcs.is_empty()
            || matches!(
                sim_setup.study_kind,
                SimStudyKind::Thermal | SimStudyKind::ThermoMech
            );
        let thermal_header_match = super::matches_filter(filter_q, "thermal bcs");
        let filtered_thermal_bcs: Vec<(usize, u64, String, bool)> = sim_setup
            .thermal_bcs
            .iter()
            .enumerate()
            .filter(|(_, t)| {
                super::matches_filter(filter_q, &t.name)
                    || super::matches_filter(filter_q, t.kind.label())
            })
            .map(|(idx, t)| (idx, t.id, t.name.clone(), t.enabled))
            .collect();
        let show_thermal_bcs = has_thermal_collection
            && (!is_filtering || thermal_header_match || !filtered_thermal_bcs.is_empty());
        let display_thermal_bcs: Vec<(usize, u64, String, bool)> = if thermal_header_match {
            sim_setup
                .thermal_bcs
                .iter()
                .enumerate()
                .map(|(idx, t)| (idx, t.id, t.name.clone(), t.enabled))
                .collect()
        } else {
            filtered_thermal_bcs
        };

        let has_contacts_collection = !sim_setup.contacts.is_empty()
            || matches!(
                sim_setup.study_kind,
                SimStudyKind::Contact | SimStudyKind::BoltPreload
            );
        let contacts_header_match = super::matches_filter(filter_q, "contacts");
        let filtered_contacts: Vec<(usize, u64, String, bool)> = sim_setup
            .contacts
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                super::matches_filter(filter_q, &c.name)
                    || super::matches_filter(filter_q, c.mode.label())
            })
            .map(|(idx, c)| (idx, c.id, c.name.clone(), c.enabled))
            .collect();
        let show_contacts = has_contacts_collection
            && (!is_filtering || contacts_header_match || !filtered_contacts.is_empty());
        let display_contacts: Vec<(usize, u64, String, bool)> = if contacts_header_match {
            sim_setup
                .contacts
                .iter()
                .enumerate()
                .map(|(idx, c)| (idx, c.id, c.name.clone(), c.enabled))
                .collect()
        } else {
            filtered_contacts
        };

        let has_bolts_collection = !sim_setup.bolt_preloads.is_empty()
            || sim_setup.study_kind == SimStudyKind::BoltPreload;
        let bolts_header_match = super::matches_filter(filter_q, "bolt preloads");
        let filtered_bolts: Vec<(usize, u64, String, bool)> = sim_setup
            .bolt_preloads
            .iter()
            .enumerate()
            .filter(|(_, b)| super::matches_filter(filter_q, &b.name))
            .map(|(idx, b)| (idx, b.id, b.name.clone(), b.enabled))
            .collect();
        let show_bolts = has_bolts_collection
            && (!is_filtering || bolts_header_match || !filtered_bolts.is_empty());
        let display_bolts: Vec<(usize, u64, String, bool)> = if bolts_header_match {
            sim_setup
                .bolt_preloads
                .iter()
                .enumerate()
                .map(|(idx, b)| (idx, b.id, b.name.clone(), b.enabled))
                .collect()
        } else {
            filtered_bolts
        };

        Self {
            show_thermal_bcs,
            display_thermal_bcs,
            show_contacts,
            display_contacts,
            show_bolts,
            display_bolts,
        }
    }

    pub(super) fn any_visible(&self) -> bool {
        self.show_thermal_bcs || self.show_contacts || self.show_bolts
    }

    pub(super) fn register_popovers(
        &self,
        popover_registry: &mut Option<PopoverRegistry>,
        callbacks: PhysicsCallbacks,
    ) {
        for (idx, _, _, enabled) in &self.display_thermal_bcs {
            let id = format!("sim.browser.thermal_bc.{idx}.more");
            let opts = super::item_more_options("Thermal BC", *idx, *enabled);
            super::register_popover_descriptor(
                popover_registry,
                &id,
                opts,
                196.0,
                callbacks.thermal_item_select,
            );
        }

        for (idx, _, _, enabled) in &self.display_contacts {
            let id = format!("sim.browser.contact.{idx}.more");
            let opts = super::item_more_options("Contact", *idx, *enabled);
            super::register_popover_descriptor(
                popover_registry,
                &id,
                opts,
                188.0,
                callbacks.contact_item_select,
            );
        }

        for (idx, _, _, enabled) in &self.display_bolts {
            let id = format!("sim.browser.bolt_preload.{idx}.more");
            let opts = super::item_more_options("Bolt Preload", *idx, *enabled);
            super::register_popover_descriptor(
                popover_registry,
                &id,
                opts,
                196.0,
                callbacks.bolt_item_select,
            );
        }
    }
}

pub(super) fn render_empty_state(ctx: &PhysicsRenderCtx, mut study_open: Signal<bool>) -> Element {
    let state = ctx.state;
    let bridge = ctx.bridge;
    let mounted_nodes = ctx.mounted_nodes;
    let portal = ctx.portal;

    rsx! {
        div {
            id: "sim.browser.empty_state",
            "data-semantic-id": "sim.browser.empty_state",
            style: "margin: 6px 8px 8px; padding: 10px; border-radius: 6px; border: 1px solid var(--border-subtle); background-color: var(--bg-elevated); display: flex; flex-direction: column; gap: 8px;",
            onmounted: move |evt| {
                register_mounted_node(
                    mounted_nodes,
                    state,
                    "sim.browser.empty_state",
                    evt.data(),
                );
            },
            span {
                style: "font-size: 1.1rem; line-height: 1.35; color: var(--text-secondary);",
                "Configure study type, material, supports, and loads to run FEA."
            }
            button {
                id: "sim.browser.create_study",
                "data-semantic-id": "sim.browser.create_study",
                class: "primary-btn",
                style: "width: 100%;",
                onmounted: move |evt| {
                    register_mounted_node(
                        mounted_nodes,
                        state,
                        "sim.browser.create_study",
                        evt.data(),
                    );
                },
                onclick: move |_| {
                    study_open.set(true);
                    super::select_browser_node(
                        state,
                        bridge,
                        portal,
                        SimBrowserSelection::StudySettings,
                        None,
                        None,
                        None,
                    );
                },
                "Create / Configure Study"
            }
        }
    }
}

pub(super) fn render_thermal_bcs(
    ctx: &PhysicsRenderCtx,
    mut thermal_open: Signal<bool>,
    thermal_expanded: bool,
    total_count: usize,
    display_thermal_bcs: &[(usize, u64, String, bool)],
    thermal_item_select: Callback<String>,
) -> Element {
    let mut state = ctx.state;
    let bridge = ctx.bridge;
    let mounted_nodes = ctx.mounted_nodes;
    let portal = ctx.portal;
    let selected_node = ctx.selected_node;

    rsx! {
        div {
            id: "sim.browser.thermal_bcs",
            "data-semantic-id": "sim.browser.thermal_bcs",
            class: "browser-row browser-depth-1",
            onmounted: move |evt| {
                register_mounted_node(
                    mounted_nodes,
                    state,
                    "sim.browser.thermal_bcs",
                    evt.data(),
                );
            },
            onclick: move |_| {
                let cur = *thermal_open.read();
                thermal_open.set(!cur);
            },
            span { class: "browser-row-chevron",
                CadIconSvg {
                    icon: if thermal_expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                    size: 14,
                }
            }
            span { class: "browser-row-icon",
                CadIconSvg { icon: CadIcon::Folder, size: 16 }
            }
            span { class: "browser-row-label",
                {format!("Thermal BCs ({total_count})")}
            }
            div { class: "browser-row-actions",
                button {
                    id: "sim.browser.thermal_bcs.add",
                    "data-semantic-id": "sim.browser.thermal_bcs.add",
                    class: "browser-icon-btn add",
                    title: "Add thermal BC",
                    onmounted: move |evt| {
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "sim.browser.thermal_bcs.add",
                            evt.data(),
                        );
                    },
                    onclick: move |evt| {
                        evt.stop_propagation();
                        super::close_any_open_popover(state, portal);
                        thermal_open.set(true);
                        add_thermal_bc(state, bridge);
                    },
                    CadIconSvg { icon: CadIcon::Plus, size: 16 }
                }
            }
        }
        if thermal_expanded {
            for (idx, tid, name, enabled) in display_thermal_bcs {
                {
                    let tbc_idx = *idx;
                    let tbc_id = *tid;
                    let tbc_enabled = *enabled;
                    let is_sel = selected_node == SimBrowserSelection::ThermalBc(tbc_idx);
                    let row_id = format!("sim.browser.thermal_bc.{tbc_idx}");
                    let row_id_mount = row_id.clone();
                    let eye_id = format!("sim.browser.thermal_bc.{tbc_idx}.eye");
                    let eye_id_mount = eye_id.clone();
                    let more_id = format!("sim.browser.thermal_bc.{tbc_idx}.more");
                    let more_id_mount = more_id.clone();
                    let more_id_click = more_id.clone();
                    let anchors_item = ctx.mounted_anchors.clone();
                    let anchors_item_click = ctx.mounted_anchors.clone();
                    let more_open = portal.read().is_open_for(&more_id)
                        || ctx.open_popover_id.as_deref() == Some(more_id.as_str());
                    let mut row_cls = String::from("browser-row browser-depth-2");
                    if is_sel {
                        row_cls.push_str(" selected");
                    }
                    if !tbc_enabled {
                        row_cls.push_str(" dimmed");
                    }
                    let eye_cls = if !tbc_enabled {
                        "browser-icon-btn dimmed"
                    } else if is_sel {
                        "browser-icon-btn active"
                    } else {
                        "browser-icon-btn"
                    };
                    let item_opts = super::item_more_options("Thermal BC", tbc_idx, tbc_enabled);
                    rsx! {
                        div {
                            key: "tbc-{tbc_id}",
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
                                super::select_browser_node(
                                    state,
                                    bridge,
                                    portal,
                                    SimBrowserSelection::ThermalBc(tbc_idx),
                                    None,
                                    None,
                                    None,
                                );
                            },
                            span { class: "browser-row-leaf-spacer" }
                            span { class: "browser-row-icon",
                                CadIconSvg { icon: CadIcon::Sim, size: 16 }
                            }
                            span { class: "browser-row-label", "{name}" }
                            div { class: "browser-row-actions",
                                button {
                                    id: "{eye_id}",
                                    "data-semantic-id": "{eye_id}",
                                    class: "{eye_cls}",
                                    title: if tbc_enabled { "Suppress thermal BC" } else { "Enable thermal BC" },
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
                                        if let Some(tbc) = app.sim_setup.thermal_bcs.get_mut(tbc_idx) {
                                            tbc.enabled = !tbc.enabled;
                                        }
                                        app.update_sim_overlay_arrows();
                                        app.bump_sketch_revision();
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    CadIconSvg {
                                        icon: if tbc_enabled { CadIcon::Eye } else { CadIcon::EyeOff },
                                        size: 16,
                                    }
                                }
                                button {
                                    id: "{more_id}",
                                    "data-semantic-id": "{more_id}",
                                    class: if more_open { "browser-icon-btn open" } else { "browser-icon-btn" },
                                    title: "Thermal BC options",
                                    onmounted: move |evt| {
                                        let data = evt.data();
                                        anchors_item.borrow_mut().insert(more_id_mount.clone(), data.clone());
                                        register_mounted_node(
                                            mounted_nodes,
                                            state,
                                            more_id_mount.clone(),
                                            data,
                                        );
                                    },
                                    onclick: move |evt| {
                                        evt.stop_propagation();
                                        let handle = anchors_item_click.borrow().get(&more_id_click).cloned();
                                        super::open_portal_popover(
                                            state,
                                            portal,
                                            &more_id_click,
                                            handle,
                                            item_opts.clone(),
                                            196.0,
                                            thermal_item_select,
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
}

pub(super) fn render_contacts(
    ctx: &PhysicsRenderCtx,
    mut contacts_open: Signal<bool>,
    contacts_expanded: bool,
    total_count: usize,
    display_contacts: &[(usize, u64, String, bool)],
    contact_item_select: Callback<String>,
) -> Element {
    let mut state = ctx.state;
    let bridge = ctx.bridge;
    let mounted_nodes = ctx.mounted_nodes;
    let portal = ctx.portal;
    let selected_node = ctx.selected_node;

    rsx! {
        div {
            id: "sim.browser.contacts",
            "data-semantic-id": "sim.browser.contacts",
            class: "browser-row browser-depth-1",
            onmounted: move |evt| {
                register_mounted_node(
                    mounted_nodes,
                    state,
                    "sim.browser.contacts",
                    evt.data(),
                );
            },
            onclick: move |_| {
                let cur = *contacts_open.read();
                contacts_open.set(!cur);
            },
            span { class: "browser-row-chevron",
                CadIconSvg {
                    icon: if contacts_expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                    size: 14,
                }
            }
            span { class: "browser-row-icon",
                CadIconSvg { icon: CadIcon::Folder, size: 16 }
            }
            span { class: "browser-row-label",
                {format!("Contacts ({total_count})")}
            }
            div { class: "browser-row-actions",
                button {
                    id: "sim.browser.contacts.add",
                    "data-semantic-id": "sim.browser.contacts.add",
                    class: "browser-icon-btn add",
                    title: "Add contact pair",
                    onmounted: move |evt| {
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "sim.browser.contacts.add",
                            evt.data(),
                        );
                    },
                    onclick: move |evt| {
                        evt.stop_propagation();
                        super::close_any_open_popover(state, portal);
                        contacts_open.set(true);
                        add_contact_pair(state, bridge);
                    },
                    CadIconSvg { icon: CadIcon::Plus, size: 16 }
                }
            }
        }
        if contacts_expanded {
            for (idx, cid, name, enabled) in display_contacts {
                {
                    let c_idx = *idx;
                    let c_id = *cid;
                    let c_enabled = *enabled;
                    let is_sel = selected_node == SimBrowserSelection::Contact(c_idx);
                    let row_id = format!("sim.browser.contact.{c_idx}");
                    let row_id_mount = row_id.clone();
                    let eye_id = format!("sim.browser.contact.{c_idx}.eye");
                    let eye_id_mount = eye_id.clone();
                    let more_id = format!("sim.browser.contact.{c_idx}.more");
                    let more_id_mount = more_id.clone();
                    let more_id_click = more_id.clone();
                    let anchors_item = ctx.mounted_anchors.clone();
                    let anchors_item_click = ctx.mounted_anchors.clone();
                    let more_open = portal.read().is_open_for(&more_id)
                        || ctx.open_popover_id.as_deref() == Some(more_id.as_str());
                    let mut row_cls = String::from("browser-row browser-depth-2");
                    if is_sel {
                        row_cls.push_str(" selected");
                    }
                    if !c_enabled {
                        row_cls.push_str(" dimmed");
                    }
                    let eye_cls = if !c_enabled {
                        "browser-icon-btn dimmed"
                    } else if is_sel {
                        "browser-icon-btn active"
                    } else {
                        "browser-icon-btn"
                    };
                    let item_opts = super::item_more_options("Contact", c_idx, c_enabled);
                    rsx! {
                        div {
                            key: "contact-{c_id}",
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
                                super::select_browser_node(
                                    state,
                                    bridge,
                                    portal,
                                    SimBrowserSelection::Contact(c_idx),
                                    None,
                                    None,
                                    None,
                                );
                            },
                            span { class: "browser-row-leaf-spacer" }
                            span { class: "browser-row-icon",
                                CadIconSvg { icon: CadIcon::Sim, size: 16 }
                            }
                            span { class: "browser-row-label", "{name}" }
                            div { class: "browser-row-actions",
                                button {
                                    id: "{eye_id}",
                                    "data-semantic-id": "{eye_id}",
                                    class: "{eye_cls}",
                                    title: if c_enabled { "Suppress contact" } else { "Enable contact" },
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
                                        if let Some(c) = app.sim_setup.contacts.get_mut(c_idx) {
                                            c.enabled = !c.enabled;
                                        }
                                        app.update_sim_overlay_arrows();
                                        app.bump_sketch_revision();
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    CadIconSvg {
                                        icon: if c_enabled { CadIcon::Eye } else { CadIcon::EyeOff },
                                        size: 16,
                                    }
                                }
                                button {
                                    id: "{more_id}",
                                    "data-semantic-id": "{more_id}",
                                    class: if more_open { "browser-icon-btn open" } else { "browser-icon-btn" },
                                    title: "Contact options",
                                    onmounted: move |evt| {
                                        let data = evt.data();
                                        anchors_item.borrow_mut().insert(more_id_mount.clone(), data.clone());
                                        register_mounted_node(
                                            mounted_nodes,
                                            state,
                                            more_id_mount.clone(),
                                            data,
                                        );
                                    },
                                    onclick: move |evt| {
                                        evt.stop_propagation();
                                        let handle = anchors_item_click.borrow().get(&more_id_click).cloned();
                                        super::open_portal_popover(
                                            state,
                                            portal,
                                            &more_id_click,
                                            handle,
                                            item_opts.clone(),
                                            188.0,
                                            contact_item_select,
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
}

pub(super) fn render_bolt_preloads(
    ctx: &PhysicsRenderCtx,
    mut bolts_open: Signal<bool>,
    bolts_expanded: bool,
    total_count: usize,
    display_bolts: &[(usize, u64, String, bool)],
    bolt_item_select: Callback<String>,
) -> Element {
    let mut state = ctx.state;
    let bridge = ctx.bridge;
    let mounted_nodes = ctx.mounted_nodes;
    let portal = ctx.portal;
    let selected_node = ctx.selected_node;

    rsx! {
        div {
            id: "sim.browser.bolt_preloads",
            "data-semantic-id": "sim.browser.bolt_preloads",
            class: "browser-row browser-depth-1",
            onmounted: move |evt| {
                register_mounted_node(
                    mounted_nodes,
                    state,
                    "sim.browser.bolt_preloads",
                    evt.data(),
                );
            },
            onclick: move |_| {
                let cur = *bolts_open.read();
                bolts_open.set(!cur);
            },
            span { class: "browser-row-chevron",
                CadIconSvg {
                    icon: if bolts_expanded { CadIcon::ChevronDown } else { CadIcon::ChevronRight },
                    size: 14,
                }
            }
            span { class: "browser-row-icon",
                CadIconSvg { icon: CadIcon::Folder, size: 16 }
            }
            span { class: "browser-row-label",
                {format!("Bolt Preloads ({total_count})")}
            }
            div { class: "browser-row-actions",
                button {
                    id: "sim.browser.bolt_preloads.add",
                    "data-semantic-id": "sim.browser.bolt_preloads.add",
                    class: "browser-icon-btn add",
                    title: "Add bolt preload",
                    onmounted: move |evt| {
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "sim.browser.bolt_preloads.add",
                            evt.data(),
                        );
                    },
                    onclick: move |evt| {
                        evt.stop_propagation();
                        super::close_any_open_popover(state, portal);
                        bolts_open.set(true);
                        add_bolt_preload(state, bridge);
                    },
                    CadIconSvg { icon: CadIcon::Plus, size: 16 }
                }
            }
        }
        if bolts_expanded {
            for (idx, bid, name, enabled) in display_bolts {
                {
                    let b_idx = *idx;
                    let b_id = *bid;
                    let b_enabled = *enabled;
                    let is_sel = selected_node == SimBrowserSelection::BoltPreload(b_idx);
                    let row_id = format!("sim.browser.bolt_preload.{b_idx}");
                    let row_id_mount = row_id.clone();
                    let eye_id = format!("sim.browser.bolt_preload.{b_idx}.eye");
                    let eye_id_mount = eye_id.clone();
                    let more_id = format!("sim.browser.bolt_preload.{b_idx}.more");
                    let more_id_mount = more_id.clone();
                    let more_id_click = more_id.clone();
                    let anchors_item = ctx.mounted_anchors.clone();
                    let anchors_item_click = ctx.mounted_anchors.clone();
                    let more_open = portal.read().is_open_for(&more_id)
                        || ctx.open_popover_id.as_deref() == Some(more_id.as_str());
                    let mut row_cls = String::from("browser-row browser-depth-2");
                    if is_sel {
                        row_cls.push_str(" selected");
                    }
                    if !b_enabled {
                        row_cls.push_str(" dimmed");
                    }
                    let eye_cls = if !b_enabled {
                        "browser-icon-btn dimmed"
                    } else if is_sel {
                        "browser-icon-btn active"
                    } else {
                        "browser-icon-btn"
                    };
                    let item_opts = super::item_more_options("Bolt Preload", b_idx, b_enabled);
                    rsx! {
                        div {
                            key: "bolt-{b_id}",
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
                                super::select_browser_node(
                                    state,
                                    bridge,
                                    portal,
                                    SimBrowserSelection::BoltPreload(b_idx),
                                    None,
                                    None,
                                    None,
                                );
                            },
                            span { class: "browser-row-leaf-spacer" }
                            span { class: "browser-row-icon",
                                CadIconSvg { icon: CadIcon::Bolt, size: 16 }
                            }
                            span { class: "browser-row-label", "{name}" }
                            div { class: "browser-row-actions",
                                button {
                                    id: "{eye_id}",
                                    "data-semantic-id": "{eye_id}",
                                    class: "{eye_cls}",
                                    title: if b_enabled { "Suppress bolt preload" } else { "Enable bolt preload" },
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
                                        if let Some(b) = app.sim_setup.bolt_preloads.get_mut(b_idx) {
                                            b.enabled = !b.enabled;
                                        }
                                        app.update_sim_overlay_arrows();
                                        app.bump_sketch_revision();
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    CadIconSvg {
                                        icon: if b_enabled { CadIcon::Eye } else { CadIcon::EyeOff },
                                        size: 16,
                                    }
                                }
                                button {
                                    id: "{more_id}",
                                    "data-semantic-id": "{more_id}",
                                    class: if more_open { "browser-icon-btn open" } else { "browser-icon-btn" },
                                    title: "Bolt preload options",
                                    onmounted: move |evt| {
                                        let data = evt.data();
                                        anchors_item.borrow_mut().insert(more_id_mount.clone(), data.clone());
                                        register_mounted_node(
                                            mounted_nodes,
                                            state,
                                            more_id_mount.clone(),
                                            data,
                                        );
                                    },
                                    onclick: move |evt| {
                                        evt.stop_propagation();
                                        let handle = anchors_item_click.borrow().get(&more_id_click).cloned();
                                        super::open_portal_popover(
                                            state,
                                            portal,
                                            &more_id_click,
                                            handle,
                                            item_opts.clone(),
                                            196.0,
                                            bolt_item_select,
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
}

pub(super) fn render_design_studies(ctx: &PhysicsRenderCtx) -> Element {
    let state = ctx.state;
    let bridge = ctx.bridge;
    let mounted_nodes = ctx.mounted_nodes;
    let portal = ctx.portal;
    let selected_node = ctx.selected_node;

    rsx! {
        div {
            id: "sim.browser.design_studies",
            "data-semantic-id": "sim.browser.design_studies",
            class: if selected_node == SimBrowserSelection::DesignStudies {
                "browser-row browser-depth-1 selected"
            } else {
                "browser-row browser-depth-1"
            },
            onmounted: move |evt| {
                register_mounted_node(
                    mounted_nodes,
                    state,
                    "sim.browser.design_studies",
                    evt.data(),
                );
            },
            onclick: move |_| {
                super::select_browser_node(
                    state,
                    bridge,
                    portal,
                    SimBrowserSelection::DesignStudies,
                    None,
                    None,
                    None,
                );
            },
            span { class: "browser-row-leaf-spacer" }
            span { class: "browser-row-icon",
                CadIconSvg { icon: CadIcon::Chart, size: 16 }
            }
            span { class: "browser-row-label", "Design Studies" }
        }
    }
}
