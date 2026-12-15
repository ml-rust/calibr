//! Row 1 Top Bar (`48 px`): Brand File menu, conditional lifecycle & config controls,
//! Multi-Document Tab Strip, Undo/Redo, `Search commands Ctrl K`, Assistant, Zen, and Theme toggle.

use std::rc::Rc;

use calibr::model::LifecycleState;
use calibr::view::ThemeMode;
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::components::icons::{BrandMark, CadIcon, CadIconSvg};
use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::components::viewport::dispatch_open_file;
use crate::components::widgets::{
    OverlayPortalState, PopoverDescriptor, PopoverRegistry, PopoverSelect, SelectOption,
};
use crate::document::{has_native_file_dialog, open_file_dialog, save_file_dialog};
use crate::state::{FilePromptMode, FilePromptState, StudioState, ViewportLiveSlice};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

#[cfg(target_os = "macos")]
const SEARCH_SHORTCUT_CHIP: &str = "⌃K";
#[cfg(not(target_os = "macos"))]
const SEARCH_SHORTCUT_CHIP: &str = "Ctrl K";

const FILE_MENU_FALLBACK_RECT: [f32; 4] = [12.0, 8.0, 92.0, 32.0];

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

/// Top-level studio header bar (`48 px`).
#[component]
pub fn TopBar() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mounted_nodes = use_context::<LiveMountedNodes>();
    let viewport_live = try_consume_context::<ViewportLiveSlice>();
    let mut portal = use_context::<Signal<OverlayPortalState>>();
    let mut popover_registry = try_consume_context::<PopoverRegistry>();
    let mut file_menu_mounted = use_signal(|| None::<Rc<MountedData>>);
    let mut hovered_tab = use_signal(|| None::<usize>);
    let mut focused_tab = use_signal(|| None::<usize>);

    let (
        doc_tabs,
        lifecycle,
        active_config,
        configs,
        theme,
        zen_mode,
        copilot_open,
        open_popover_id,
    ) = {
        let app = state.read();
        (
            app.doc_tab_summaries(),
            app.lifecycle,
            app.active_config.clone(),
            app.configs.clone(),
            app.theme,
            app.zen_mode,
            app.copilot.open,
            app.open_popover_id.clone(),
        )
    };

    let (lifecycle_label, lifecycle_cls) = match lifecycle {
        LifecycleState::InWork => ("IN WORK", "lifecycle-badge lifecycle-inwork"),
        LifecycleState::InReview => ("IN REVIEW", "lifecycle-badge lifecycle-inreview"),
        LifecycleState::Released => ("RELEASED", "lifecycle-badge lifecycle-released"),
        LifecycleState::Obsolete => ("OBSOLETE", "lifecycle-badge lifecycle-obsolete"),
    };

    let file_menu_options = vec![
        SelectOption::new("home", "Home / Start Hub").with_semantic_id("topbar.home"),
        SelectOption::new("new", "New Document").with_hint("Ctrl+N"),
        SelectOption::new("open", "Open...").with_hint("Ctrl+O"),
        SelectOption::new("save", "Save").with_hint("Ctrl+S"),
        SelectOption::new("save_as", "Save As...").with_hint("Ctrl+Shift+S"),
        SelectOption::new("import", "Import...").with_hint("Ctrl+I"),
        SelectOption::new("export", "Export...").with_hint("Ctrl+Shift+E"),
        SelectOption::new("close", "Close").with_hint("Ctrl+W"),
    ];

    let file_menu_select = {
        let live = viewport_live.clone();
        Callback::new(move |choice: String| match choice.as_str() {
            "home" => {
                let mut app = state.write();
                let action = if app.show_start_hub {
                    StudioAction::HubDismiss
                } else {
                    StudioAction::HubOpen
                };
                let _ = app.dispatch_human_action(&action);
                sync_bridge(&bridge.read(), &app);
                if let Some(ref slice) = live {
                    slice.reset_from_state(&app);
                }
            }
            "new" => {
                let mut app = state.write();
                if let Some(ref slice) = live {
                    slice.flush_to_state(&mut app);
                }
                let _ = app.new_document_tab();
                sync_bridge(&bridge.read(), &app);
                if let Some(ref slice) = live {
                    slice.reset_from_state(&app);
                }
            }
            "open" => {
                let default_dir = state
                    .read()
                    .history
                    .file_path
                    .as_deref()
                    .and_then(|p| p.parent())
                    .map(std::path::Path::to_path_buf);
                if has_native_file_dialog() {
                    if let Some(path) = open_file_dialog(default_dir.as_deref()) {
                        dispatch_open_file(state, bridge, path, false, "");
                    }
                } else {
                    let mut app = state.write();
                    let default_path = app
                        .history
                        .file_path
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| app.doc_title.clone());
                    app.file_prompt = Some(FilePromptState {
                        mode: FilePromptMode::Open,
                        path_input: default_path,
                    });
                }
            }
            "save" => {
                let mut app = state.write();
                if let Some(existing) = app.history.file_path.clone() {
                    if let Err(err) = app.save_document(&existing) {
                        app.toast = Some((true, format!("Save failed: {err}")));
                    }
                } else if has_native_file_dialog() {
                    let default_name = app.doc_title.clone();
                    if let Some(path) = save_file_dialog(&default_name, None)
                        && let Err(err) = app.save_document(&path)
                    {
                        app.toast = Some((true, format!("Save failed: {err}")));
                    }
                } else {
                    let default_path = app.doc_title.clone();
                    app.file_prompt = Some(FilePromptState {
                        mode: FilePromptMode::Save,
                        path_input: default_path,
                    });
                }
                sync_bridge(&bridge.read(), &app);
            }
            "save_as" => {
                let mut app = state.write();
                let default_dir = app
                    .history
                    .file_path
                    .as_deref()
                    .and_then(|p| p.parent())
                    .map(std::path::Path::to_path_buf);
                let default_name = app.doc_title.clone();
                if has_native_file_dialog() {
                    if let Some(path) = save_file_dialog(&default_name, default_dir.as_deref())
                        && let Err(err) = app.save_document(&path)
                    {
                        app.toast = Some((true, format!("Save failed: {err}")));
                    }
                } else {
                    let default_path = app
                        .history
                        .file_path
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or(default_name);
                    app.file_prompt = Some(FilePromptState {
                        mode: FilePromptMode::Save,
                        path_input: default_path,
                    });
                }
                sync_bridge(&bridge.read(), &app);
            }
            "import" => {
                let default_dir = state
                    .read()
                    .history
                    .file_path
                    .as_deref()
                    .and_then(|p| p.parent())
                    .map(std::path::Path::to_path_buf);
                if has_native_file_dialog() {
                    if let Some(path) = open_file_dialog(default_dir.as_deref()) {
                        dispatch_open_file(state, bridge, path, false, "Import failed: ");
                    }
                } else {
                    let mut app = state.write();
                    let default_path = app.doc_title.clone();
                    app.file_prompt = Some(FilePromptState {
                        mode: FilePromptMode::Open,
                        path_input: default_path,
                    });
                }
            }
            "export" => {
                let mut app = state.write();
                app.open_export_modal();
                sync_bridge(&bridge.read(), &app);
            }
            "close" => {
                let mut app = state.write();
                if let Some(ref slice) = live {
                    slice.flush_to_state(&mut app);
                }
                let active_idx = app.active_tab_idx;
                if app.close_document_tab(active_idx) {
                    sync_bridge(&bridge.read(), &app);
                    if let Some(ref slice) = live {
                        slice.reset_from_state(&app);
                    }
                } else if app.is_dirty() {
                    app.dirty_close_prompt = true;
                } else {
                    let _ = app.dispatch_human_action(&StudioAction::HubOpen);
                    sync_bridge(&bridge.read(), &app);
                    if let Some(ref slice) = live {
                        slice.reset_from_state(&app);
                    }
                }
            }
            _ => {}
        })
    };

    if let Some(ref mut registry) = popover_registry {
        registry.entries.write().insert(
            "topbar.file-menu".to_owned(),
            PopoverDescriptor {
                options: file_menu_options.clone(),
                selected: String::new(),
                preferred_width: Some(216.0),
                searchable: false,
                disabled: false,
                on_select: file_menu_select,
            },
        );
    }

    let file_menu_open = portal.read().is_open_for("topbar.file-menu")
        || open_popover_id.as_deref() == Some("topbar.file-menu");
    let file_menu_cls = if file_menu_open {
        "brand-trigger open"
    } else {
        "brand-trigger"
    };
    let is_single_tab = doc_tabs.len() <= 1;

    rsx! {
        header { class: "top-bar",
            div { class: "top-bar-left",
                button {
                    id: "topbar.file-menu",
                    class: "{file_menu_cls}",
                    title: "File Menu",
                    onmounted: move |evt| {
                        let data = evt.data();
                        file_menu_mounted.set(Some(data.clone()));
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "topbar.file-menu",
                            data.clone(),
                        );
                        register_mounted_node(mounted_nodes, state, "topbar.home", data);
                    },
                    onclick: move |_| {
                        if portal.read().is_open_for("topbar.file-menu") {
                            portal.write().close();
                            return;
                        }
                        let initial_rect = cached_dom_rect(&state, "topbar.file-menu")
                            .unwrap_or(FILE_MENU_FALLBACK_RECT);
                        portal.write().open_select(
                            "topbar.file-menu",
                            initial_rect,
                            file_menu_options.clone(),
                            "",
                            Some(216.0),
                            false,
                            Some(file_menu_select),
                        );
                        if let Some(handle) = file_menu_mounted.peek().clone() {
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
                                            .update_anchor_rect_if_active("topbar.file-menu", measured);
                                    }
                                }
                            });
                        }
                    },
                    BrandMark { size: 18 }
                    span { class: "brand-name", "Calibr" }
                    CadIconSvg { icon: CadIcon::ChevronDown, size: 12 }
                }
                if lifecycle != LifecycleState::InWork {
                    span { class: "{lifecycle_cls}",
                        if lifecycle == LifecycleState::Released {
                            CadIconSvg { icon: CadIcon::Lock, size: 11 }
                        }
                        "{lifecycle_label}"
                    }
                }
                if configs.len() > 1 {
                    {
                        let cfg_options: Vec<SelectOption> = configs
                            .iter()
                            .map(|cfg| SelectOption::new(cfg.clone(), cfg.clone()))
                            .collect();
                        rsx! {
                            PopoverSelect {
                                id: "topbar.config".to_owned(),
                                label: String::new(),
                                options: cfg_options,
                                selected: active_config.clone(),
                                compact: true,
                                preferred_width: Some(156.0),
                                on_select: move |name: String| {
                                    let mut app = state.write();
                                    if let Err(err) = app.dispatch_human_action(
                                        &StudioAction::SidebarApplyConfig { name },
                                    ) {
                                        app.toast = Some((true, format!("Config switch failed: {err}")));
                                    }
                                    sync_bridge(&bridge.read(), &app);
                                },
                            }
                        }
                    }
                }
            }

            div { class: "top-bar-center",
                nav {
                    id: "topbar.doc-tabs",
                    class: "doc-tabs",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "topbar.doc-tabs", evt.data());
                    },
                    for (idx, tab) in doc_tabs.iter().enumerate() {
                        {
                            let tab_id = format!("topbar.doc-tab.{idx}");
                            let tab_id_mount = tab_id.clone();
                            let close_id = format!("topbar.doc-tab-close.{idx}");
                            let tab_cls = if tab.active { "doc-tab active" } else { "doc-tab" };
                            let close_visible = !is_single_tab
                                || *hovered_tab.read() == Some(idx)
                                || *focused_tab.read() == Some(idx);
                            let close_style = if close_visible {
                                "opacity: 1;"
                            } else {
                                "opacity: 0;"
                            };
                            rsx! {
                                div {
                                    key: "doc-tab-{tab.id}",
                                    class: "{tab_cls}",
                                    onmouseenter: move |_| hovered_tab.set(Some(idx)),
                                    onmouseleave: move |_| {
                                        if *hovered_tab.read() == Some(idx) {
                                            hovered_tab.set(None);
                                        }
                                    },
                                    button {
                                        id: "{tab_id}",
                                        class: "doc-tab-select",
                                        title: "{tab.title}",
                                        onfocus: move |_| focused_tab.set(Some(idx)),
                                        onblur: move |_| {
                                            if *focused_tab.read() == Some(idx) {
                                                focused_tab.set(None);
                                            }
                                        },
                                        onmounted: move |evt| {
                                            register_mounted_node(
                                                mounted_nodes,
                                                state,
                                                tab_id_mount.clone(),
                                                evt.data(),
                                            );
                                        },
                                        onclick: {
                                            let live = viewport_live.clone();
                                            move |_| {
                                                let mut app = state.write();
                                                if let Some(ref slice) = live {
                                                    slice.flush_to_state(&mut app);
                                                }
                                                if app.switch_document_tab(idx) {
                                                    sync_bridge(&bridge.read(), &app);
                                                    if let Some(ref slice) = live {
                                                        slice.reset_from_state(&app);
                                                    }
                                                }
                                            }
                                        },
                                        span { class: "doc-tab-title", "{tab.title}" }
                                        if tab.dirty {
                                            span {
                                                class: "doc-tab-dirty",
                                                title: "Unsaved changes",
                                                style: "font-size: 0.72rem; line-height: 1;",
                                                "●"
                                            }
                                        }
                                    }
                                    button {
                                        id: "{close_id}",
                                        class: "doc-tab-close",
                                        style: "{close_style}",
                                        title: "Close Document Tab",
                                        onfocus: move |_| focused_tab.set(Some(idx)),
                                        onblur: move |_| {
                                            if *focused_tab.read() == Some(idx) {
                                                focused_tab.set(None);
                                            }
                                        },
                                        onclick: {
                                            let live = viewport_live.clone();
                                            move |_| {
                                                let mut app = state.write();
                                                if let Some(ref slice) = live {
                                                    slice.flush_to_state(&mut app);
                                                }
                                                if app.close_document_tab(idx) {
                                                    sync_bridge(&bridge.read(), &app);
                                                    if let Some(ref slice) = live {
                                                        slice.reset_from_state(&app);
                                                    }
                                                } else if app.is_dirty() {
                                                    app.dirty_close_prompt = true;
                                                } else {
                                                    let _ = app.dispatch_human_action(&StudioAction::HubOpen);
                                                    sync_bridge(&bridge.read(), &app);
                                                    if let Some(ref slice) = live {
                                                        slice.reset_from_state(&app);
                                                    }
                                                }
                                            }
                                        },
                                        "×"
                                    }
                                }
                            }
                        }
                    }
                    button {
                        id: "topbar.doc-new",
                        class: "doc-tab-new",
                        title: "New Document Tab",
                        onmounted: move |evt| {
                            register_mounted_node(mounted_nodes, state, "topbar.doc-new", evt.data());
                        },
                        onclick: {
                            let live = viewport_live.clone();
                            move |_| {
                                let mut app = state.write();
                                if let Some(ref slice) = live {
                                    slice.flush_to_state(&mut app);
                                }
                                let _ = app.new_document_tab();
                                sync_bridge(&bridge.read(), &app);
                                if let Some(ref slice) = live {
                                    slice.reset_from_state(&app);
                                }
                            }
                        },
                        CadIconSvg { icon: CadIcon::Plus, size: 14 }
                    }
                }
            }

            div { class: "top-bar-right",
                button {
                    id: "topbar.undo",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "topbar.undo", evt.data());
                    },
                    class: "icon-btn",
                    title: "Undo (Ctrl+Z)",
                    onclick: {
                        let live = viewport_live.clone();
                        move |_| {
                            let mut app = state.write();
                            if let Err(err) = app.dispatch_human_action(&StudioAction::DocUndo) {
                                app.toast = Some((true, format!("Undo failed: {err}")));
                            }
                            sync_bridge(&bridge.read(), &app);
                            if let Some(ref slice) = live {
                                slice.reset_from_state(&app);
                            }
                        }
                    },
                    CadIconSvg { icon: CadIcon::Undo, size: 15 }
                }
                button {
                    id: "topbar.redo",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "topbar.redo", evt.data());
                    },
                    class: "icon-btn",
                    title: "Redo (Ctrl+Y)",
                    onclick: {
                        let live = viewport_live.clone();
                        move |_| {
                            let mut app = state.write();
                            if let Err(err) = app.dispatch_human_action(&StudioAction::DocRedo) {
                                app.toast = Some((true, format!("Redo failed: {err}")));
                            }
                            sync_bridge(&bridge.read(), &app);
                            if let Some(ref slice) = live {
                                slice.reset_from_state(&app);
                            }
                        }
                    },
                    CadIconSvg { icon: CadIcon::Redo, size: 15 }
                }
                button {
                    id: "topbar.search",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "topbar.search", evt.data());
                    },
                    class: "cmd-pill cmd-trigger",
                    onclick: move |_| {
                        let mut app = state.write();
                        let _ = app.dispatch_human_action(&StudioAction::PaletteToggle);
                    },
                    CadIconSvg { icon: CadIcon::Search, size: 12 }
                    span { class: "cmd-trigger-label", "Search commands" }
                    span { class: "kbd-chip", "{SEARCH_SHORTCUT_CHIP}" }
                }
                button {
                    id: "topbar.assistant",
                    onmounted: move |evt| {
                        let data = evt.data();
                        register_mounted_node(mounted_nodes, state, "topbar.assistant", data.clone());
                        register_mounted_node(mounted_nodes, state, "assistant.toggle", data);
                    },
                    class: if copilot_open { "cmd-pill active" } else { "cmd-pill" },
                    title: "Toggle Assistant (Ctrl+Shift+A)",
                    onclick: move |_| {
                        let mut app = state.write();
                        let _ = app.dispatch_human_action(&StudioAction::CopilotToggle);
                    },
                    CadIconSvg { icon: CadIcon::Assistant, size: 14 }
                    span { "Assistant" }
                }
                button {
                    id: "topbar.zen",
                    onmounted: move |evt| {
                        register_mounted_node(mounted_nodes, state, "topbar.zen", evt.data());
                    },
                    class: if zen_mode { "icon-btn active" } else { "icon-btn" },
                    title: "Toggle Zen Mode (Z)",
                    onclick: {
                        let live = viewport_live;
                        move |_| {
                            let mut app = state.write();
                            let _ = app.dispatch_human_action(&StudioAction::ZenToggle);
                            sync_bridge(&bridge.read(), &app);
                            if let Some(ref slice) = live {
                                slice.reset_from_state(&app);
                            }
                        }
                    },
                    CadIconSvg { icon: CadIcon::Zen, size: 15 }
                }
                button {
                    class: "icon-btn",
                    title: "Toggle Theme",
                    onclick: move |_| {
                        let mut app = state.write();
                        let _ = app.dispatch_human_action(&StudioAction::ThemeToggle);
                        sync_bridge(&bridge.read(), &app);
                    },
                    if theme == ThemeMode::Dark {
                        CadIconSvg { icon: CadIcon::Sun, size: 15 }
                    } else {
                        CadIconSvg { icon: CadIcon::Moon, size: 15 }
                    }
                }
            }
        }
    }
}
