//! Row 1 Top Bar (`48 px`): Brand File menu, conditional lifecycle & config controls,
//! Multi-Document Tab Strip, Undo/Redo, `Search commands Ctrl K`, Assistant, Zen, and Theme toggle.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use calibr::model::LifecycleState;
use calibr::view::{NavPreset, ThemeMode};
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;
use dioxus_native::winit::window::{Theme as WinitTheme, Window};

use crate::components::icons::{BrandMark, CadIcon, CadIconSvg};
use crate::components::root::{
    LiveMountedNodes, PreferencesOpenSignal, register_mounted_node, trigger_close_document_tab,
    trigger_import_file, trigger_new_document_tab, trigger_open_file, trigger_save_document,
};
use crate::components::viewport::dispatch_open_file;
use crate::components::widgets::{
    OverlayPortalState, PopoverDescriptor, PopoverRegistry, PopoverSelect, SelectOption,
};
use crate::settings::{ThemePreference, UI_ZOOM_PRESETS, nav_preset_slug, parse_nav_preset};
use crate::state::{DocumentTabSummary, StudioState, ViewportLiveSlice};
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

fn non_empty_file_name(path: &Path) -> Option<&str> {
    path.file_name()
        .and_then(std::ffi::OsStr::to_str)
        .filter(|s| !s.is_empty())
}

fn disambiguated_tab_labels(
    app: &StudioState,
    tabs: &[DocumentTabSummary],
) -> Vec<(String, String)> {
    let mut title_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for tab in tabs {
        *title_counts.entry(tab.title.as_str()).or_insert(0) += 1;
    }

    tabs.iter()
        .enumerate()
        .map(|(idx, tab)| {
            let file_path = if tab.active || app.open_tabs.is_empty() {
                app.history.file_path.as_deref()
            } else {
                app.open_tabs
                    .get(idx)
                    .and_then(|entry| entry.session.as_deref())
                    .and_then(|snap| snap.history.file_path.as_deref())
            };
            let is_duplicate = title_counts.get(tab.title.as_str()).copied().unwrap_or(0) > 1;
            let display = if is_duplicate {
                if let Some(parent) = file_path
                    .and_then(Path::parent)
                    .and_then(non_empty_file_name)
                {
                    format!("{} — {parent}", tab.title)
                } else {
                    tab.title.clone()
                }
            } else {
                tab.title.clone()
            };
            let tooltip = file_path
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| display.clone());
            (display, tooltip)
        })
        .collect()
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
    let os_window = try_consume_context::<Arc<dyn Window>>();
    let mut file_menu_mounted = use_signal(|| None::<Rc<MountedData>>);
    let mut hovered_tab = use_signal(|| None::<usize>);
    let mut focused_tab = use_signal(|| None::<usize>);
    let mut prefs_open = use_context::<PreferencesOpenSignal>().0;

    let (
        doc_tabs,
        tab_labels,
        lifecycle,
        active_config,
        configs,
        theme,
        theme_pref,
        nav_preset,
        ui_zoom_percent,
        invert_scroll_zoom,
        recent_files,
        zen_mode,
        copilot_open,
        open_popover_id,
    ) = {
        let app = state.read();
        let summaries = app.doc_tab_summaries();
        let labels = disambiguated_tab_labels(&app, &summaries);
        (
            summaries,
            labels,
            app.lifecycle,
            app.active_config.clone(),
            app.configs.clone(),
            app.theme,
            app.copilot.settings.studio.theme,
            app.nav_preset,
            app.ui_zoom_percent,
            app.invert_scroll_zoom,
            app.recent_files.clone(),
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

    let mut file_menu_options = vec![
        SelectOption::new("home", "Home / Start Hub").with_semantic_id("topbar.home"),
        SelectOption::new("new", "New Document").with_hint("Ctrl+N"),
        SelectOption::new("open", "Open...").with_hint("Ctrl+O"),
        SelectOption::new("save", "Save").with_hint("Ctrl+S"),
        SelectOption::new("save_as", "Save As...").with_hint("Ctrl+Shift+S"),
        SelectOption::new("import", "Import...").with_hint("Ctrl+I"),
        SelectOption::new("export", "Export...").with_hint("Ctrl+Shift+E"),
        SelectOption::new("close", "Close").with_hint("Ctrl+W"),
        SelectOption::new("__recent_header", "Recent").with_disabled(true),
    ];
    if recent_files.is_empty() {
        file_menu_options
            .push(SelectOption::new("__recent_empty", "No recent files").with_disabled(true));
    } else {
        for (idx, entry) in recent_files.iter().take(5).enumerate() {
            let p = Path::new(entry);
            let label = non_empty_file_name(p).unwrap_or(entry.as_str());
            let mut opt = SelectOption::new(format!("recent:{entry}"), label)
                .with_semantic_id(format!("topbar.recent.{idx}"));
            if let Some(parent_hint) = p.parent().and_then(non_empty_file_name) {
                opt = opt.with_hint(parent_hint);
            }
            file_menu_options.push(opt);
        }
    }
    file_menu_options.push(
        SelectOption::new("preferences", "Preferences...")
            .with_semantic_id("topbar.preferences")
            .with_hint("Ctrl+,"),
    );

    let file_menu_select = {
        let live = viewport_live.clone();
        let win = os_window.clone();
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
                trigger_new_document_tab(state, bridge, live.as_ref());
            }
            "open" => {
                trigger_open_file(state, bridge);
            }
            "save" => {
                trigger_save_document(state, bridge, live.as_ref(), win.as_ref(), false);
            }
            "save_as" => {
                trigger_save_document(state, bridge, live.as_ref(), win.as_ref(), true);
            }
            "import" => {
                trigger_import_file(state, bridge);
            }
            "export" => {
                let mut app = state.write();
                app.open_export_modal();
                sync_bridge(&bridge.read(), &app);
            }
            "close" => {
                trigger_close_document_tab(state, bridge, live.as_ref(), None);
            }
            "preferences" => {
                let next = !*prefs_open.read();
                prefs_open.set(next);
            }
            _ => {
                if let Some(entry) = choice.strip_prefix("recent:") {
                    if Path::new(entry).is_file() {
                        dispatch_open_file(state, bridge, PathBuf::from(entry), false, "");
                    } else {
                        let mut app = state.write();
                        let stem = entry.strip_suffix(".calibr").unwrap_or(entry);
                        if app.open_sample(stem).is_ok() {
                            sync_bridge(&bridge.read(), &app);
                            if let Some(ref slice) = live {
                                slice.reset_from_state(&app);
                            }
                        } else {
                            app.toast = Some((true, format!("Recent file not found: {entry}")));
                        }
                    }
                }
            }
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
                            let (display_title, tab_tooltip) = tab_labels
                                .get(idx)
                                .cloned()
                                .unwrap_or_else(|| (tab.title.clone(), tab.title.clone()));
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
                                        title: "{tab_tooltip}",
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
                                        span { class: "doc-tab-title", "{display_title}" }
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
                                                trigger_close_document_tab(
                                                    state,
                                                    bridge,
                                                    live.as_ref(),
                                                    Some(idx),
                                                );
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
                                trigger_new_document_tab(state, bridge, live.as_ref());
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
        if *prefs_open.read() {
            {
                let nav_options: Vec<SelectOption> = NavPreset::all()
                    .iter()
                    .map(|&preset| SelectOption::new(nav_preset_slug(preset), preset.label()))
                    .collect();
                rsx! {
                    div {
                        style: "position: fixed; inset: 0; z-index: 879;",
                        onclick: move |_| prefs_open.set(false),
                    }
                    div {
                        id: "topbar.preferences-panel",
                        class: "popover-menu",
                        style: "position: fixed; top: 52px; left: 12px; width: 312px; padding: 10px 12px; z-index: 880; display: flex; flex-direction: column; gap: 10px;",
                        div {
                            style: "display: flex; align-items: center; justify-content: space-between;",
                            span { class: "field-label", style: "font-weight: 600;", "Preferences" }
                            button {
                                class: "icon-btn",
                                title: "Close Preferences",
                                onclick: move |_| prefs_open.set(false),
                                "×"
                            }
                        }
                        div { class: "inspector-flat-row field-row",
                            span { class: "field-label", "Theme" }
                            div { class: "segmented-control",
                                for pref in [
                                    ThemePreference::System,
                                    ThemePreference::Light,
                                    ThemePreference::Dark,
                                ] {
                                    {
                                        let win_for_theme = os_window.clone();
                                        rsx! {
                                            button {
                                                key: "prefs-theme-{pref.label()}",
                                                class: if theme_pref == pref { "seg-btn active" } else { "seg-btn" },
                                                onclick: move |_| {
                                                    let sys_mode = win_for_theme
                                                        .as_ref()
                                                        .and_then(|win| win.theme())
                                                        .map(|t| match t {
                                                            WinitTheme::Light => ThemeMode::Light,
                                                            WinitTheme::Dark => ThemeMode::Dark,
                                                        });
                                                    let mut app = state.write();
                                                    app.set_theme_preference(pref, sys_mode);
                                                    sync_bridge(&bridge.read(), &app);
                                                },
                                                "{pref.label()}"
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        div { class: "inspector-flat-row field-row",
                            span { class: "field-label", "Navigation" }
                            PopoverSelect {
                                id: "prefs.nav-preset".to_owned(),
                                label: String::new(),
                                options: nav_options,
                                selected: nav_preset_slug(nav_preset).to_owned(),
                                compact: true,
                                preferred_width: Some(180.0),
                                on_select: move |slug: String| {
                                    let preset = parse_nav_preset(&slug);
                                    let mut app = state.write();
                                    app.set_nav_preset(preset);
                                    sync_bridge(&bridge.read(), &app);
                                },
                            }
                        }
                        div { class: "inspector-flat-row field-row",
                            span { class: "field-label", "UI Zoom" }
                            div { class: "segmented-control",
                                for &percent in &UI_ZOOM_PRESETS {
                                    button {
                                        key: "prefs-zoom-{percent}",
                                        class: if ui_zoom_percent == percent { "seg-btn active" } else { "seg-btn" },
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            let _ = app.dispatch_human_action(&StudioAction::UiZoomSet { percent });
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                        "{percent}%"
                                    }
                                }
                            }
                        }
                        div { class: "inspector-flat-row field-row",
                            span { class: "field-label", "Scroll Zoom" }
                            div { class: "segmented-control",
                                button {
                                    class: if !invert_scroll_zoom { "seg-btn active" } else { "seg-btn" },
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        app.set_invert_scroll_zoom(false);
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "Standard"
                                }
                                button {
                                    class: if invert_scroll_zoom { "seg-btn active" } else { "seg-btn" },
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        app.set_invert_scroll_zoom(true);
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    "Inverted"
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
