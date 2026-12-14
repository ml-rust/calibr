//! Floating, draggable, resizable, closable, and detachable AI-native **Assistant** panel
//! with `Chat`, `Playbooks`, and `Settings` tabs, non-blocking BYOK AXP streaming, and
//! 3D ghost-diff `dry_run` Approve / Re-preview / Discard cards.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use calibr::model::{BodyId, ConfigId, CstDocument, CstPatch, FeatureDecl, FeatureId, PatchOp};
use calibr::view::ThemeMode;
use calibr_axp::StudioAction;
use dioxus_native::prelude::dioxus_html::input_data::keyboard_types::{Key as KbKey, NamedKey};
use dioxus_native::prelude::*;
use dioxus_native::winit::window::{Theme as WinitTheme, Window};

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::markdown::render_markdown_blocks;
use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::components::widgets::{PopoverSelect, SelectOption};
use crate::settings::ThemePreference;
use crate::state::{
    ConnectionStatus, CopilotMessage, CopilotPendingPatch, CopilotPlaybookKind, CopilotTab,
    PopupDragMode, PopupDragState, StudioState, ToolTraceEntry, format_token_count,
};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

const TOKENS_CSS: &str = include_str!("../../assets/tokens.css");
const LAYOUT_CSS: &str = include_str!("../../assets/layout.css");
const THEME_CSS: &str = include_str!("../../assets/theme.css");

const MENTION_CHIPS: [&str; 9] = [
    "@selection",
    "@body",
    "@feature",
    "@sketch",
    "@drawing",
    "@fea",
    "@dfm",
    "@tooling",
    "@hygiene",
];

const PROFILE_ORDER: [&str; 5] = [
    "ollama_cloud",
    "ollama_local",
    "openai",
    "blazr_local",
    "custom",
];

/// Maps an internal AXP tool or worker identifier to a short, plain-language activity label.
pub(crate) fn friendly_tool_label(tool: &str) -> &'static str {
    let trimmed = tool.trim();
    let normalized = trimmed.strip_prefix("run_tool:").unwrap_or(trimmed);
    if normalized.starts_with("Worker:") || normalized == "Worker" {
        return "Working on task";
    }
    match normalized {
        "calibr.doc.apply_cst"
        | "calibr.feature.extrude"
        | "calibr.feature.hole"
        | "calibr.feature.fillet"
        | "calibr.param.set" => "Updating 3D model",
        "calibr.material.assign" => "Assigning material",
        "calibr.sim.fea" | "calibr.sim.cfd" | "calibr.sim.mbd" => "Running strength check",
        "calibr.drawing.generate" => "Generating 2D drawing",
        "calibr.cam.generate" => "Generating CNC toolpath",
        "calibr.io.export" => "Exporting 3D files",
        "calibr.io.import" => "Importing CAD file",
        "calibr.view.camera" => "Adjusted camera view",
        "calibr.ui.action" => "Updating workspace",
        "calibr.doc.history" | "calibr.fs.list_files" | "read_state" => "Checking project",
        "calibr.hygiene.audit"
        | "calibr.review.tooling"
        | "calibr.review.drawing"
        | "calibr.review.dfm" => "Checking printability",
        _ => "Working on task",
    }
}

/// Floating, draggable, resizable, and detachable Assistant overlay rendered inside `.viewport-stage-shell`.
#[component]
pub fn CopilotDrawer() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let (is_open, dragging_item) = {
        let app = state.read();
        (app.copilot.open, app.sidebar_drag_item.clone())
    };
    if !is_open {
        if let Some(item) = dragging_item {
            let label = item.display_label();
            return rsx! {
                div {
                    class: "assistant-drop-target dragging assistant-closed-drop-zone",
                    onmouseup: move |evt| {
                        evt.stop_propagation();
                        let dragged = state.read().sidebar_drag_item.clone();
                        if let Some(dragged) = dragged {
                            state.write().assistant_attach_dragged_item(dragged);
                        }
                    },
                    div { class: "assistant-drop-banner-title", "Drop to reference in Assistant" }
                    div { class: "assistant-drop-banner-sub mono", "{label}" }
                }
            };
        }
        return rsx! {};
    }
    rsx! {
        AssistantSurface { detached: false }
    }
}

/// Props for [`DetachedAssistantRoot`] launched by `calibr-app --assistant-window`.
#[derive(Props, Clone, PartialEq)]
pub struct DetachedAssistantProps {
    /// Optional loopback AXP endpoint URL (`http://127.0.0.1:<port>`).
    pub endpoint: Option<String>,
}

/// Full-window root component for the detached native OS Assistant window (`Calibr Assistant`).
#[component]
pub fn DetachedAssistantRoot(props: DetachedAssistantProps) -> Element {
    let endpoint = props.endpoint.clone();
    let state = use_context_provider(|| {
        let mut s = StudioState::with_start_hub();
        s.show_start_hub = false;
        s.copilot.open = true;
        s.copilot.detached = true;
        s.copilot.detached_endpoint = endpoint;
        Signal::new(s)
    });
    let _bridge: CopyValue<SharedViewportBridge> = use_context_provider(|| {
        let app = state.read();
        CopyValue::new(crate::viewport_bridge::new_shared_bridge(&app))
    });
    let _popup_drag: Signal<Option<PopupDragState>> = use_context_provider(|| Signal::new(None));

    let theme_attr = match state.read().theme {
        ThemeMode::Dark => "dark",
        ThemeMode::Light => "light",
    };

    let ui_zoom_percent = state.read().ui_zoom_percent;
    let ui_zoom_css = crate::settings::ui_zoom_root_font_size_css(ui_zoom_percent);
    let font_override = crate::screenshots::font_override_css();

    rsx! {
        style { "{TOKENS_CSS}" }
        style { "{LAYOUT_CSS}" }
        style { "{THEME_CSS}" }
        style { "{ui_zoom_css}" }
        if let Some(ref css) = font_override {
            style { "{css}" }
        }

        div {
            class: "assistant-detached-shell",
            "data-theme": "{theme_attr}",
            AssistantSurface { detached: true }
        }
    }
}

#[derive(Props, Clone, PartialEq)]
struct AssistantSurfaceProps {
    detached: bool,
}

#[component]
fn AssistantSurface(props: AssistantSurfaceProps) -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mounted_nodes = try_consume_context::<LiveMountedNodes>();
    let mut popup_drag = try_consume_context::<Signal<Option<PopupDragState>>>();
    let os_window = try_consume_context::<Arc<dyn Window>>();
    let active_cancel: Signal<Option<Arc<AtomicBool>>> = use_signal(|| None);
    let elapsed_secs: Signal<u64> = use_signal(|| 0);

    let (
        copilot,
        selection_label,
        active_item_label,
        detached_endpoint,
        dragging_item,
        review_snapshot,
    ) = {
        let app = state.read();
        let review_snapshot = app
            .copilot
            .pending_patch
            .as_ref()
            .map(|pending| build_inline_review_snapshot(&app, pending));
        (
            app.copilot.clone(),
            app.selection_label.clone(),
            app.assistant_active_item_label(),
            app.copilot.detached_endpoint.clone(),
            app.sidebar_drag_item.clone(),
            review_snapshot,
        )
    };

    let popup = copilot.popup;
    let is_dragging_sidebar = dragging_item.is_some();
    let container_class = match (props.detached, is_dragging_sidebar) {
        (true, true) => "assistant-popup is-detached assistant-drop-target dragging",
        (true, false) => "assistant-popup is-detached assistant-drop-target",
        (false, true) => "assistant-popup assistant-drop-target dragging",
        (false, false) => "assistant-popup assistant-drop-target",
    };
    let container_style = if props.detached {
        String::new()
    } else if popup.docked_right {
        format!(
            "right: 12px; top: {:.0}px; width: {:.0}px; height: {:.0}px;",
            popup.y, popup.width, popup.height
        )
    } else {
        format!(
            "left: {:.0}px; top: {:.0}px; width: {:.0}px; height: {:.0}px;",
            popup.x, popup.y, popup.width, popup.height
        )
    };

    let active_profile_id = copilot.settings.active_profile_id.clone();
    let active_profile = copilot.settings.profiles.get(&active_profile_id).cloned();
    let (_, key_from_env) = copilot.settings.effective_llm_config();

    let submit_current_prompt = move || {
        let prompt = state.read().copilot.prompt_input.trim().to_owned();
        if prompt.is_empty() || state.read().copilot.is_running {
            return;
        }
        dispatch_assistant_turn(state, bridge, active_cancel, elapsed_secs, prompt);
    };

    let context_meter_text = copilot.context_meter_compact();
    let context_meter_full = copilot.context_meter_label();
    let context_meter_class = if copilot.context_percent >= 80 {
        "assistant-composer-meter mono is-high"
    } else if copilot.context_percent >= 65 {
        "assistant-composer-meter mono is-warn"
    } else {
        "assistant-composer-meter mono"
    };

    rsx! {
        aside {
            class: "{container_class}",
            style: "{container_style}",
            onmousedown: move |evt| {
                evt.stop_propagation();
            },
            onmouseup: move |evt| {
                let dragged = state.read().sidebar_drag_item.clone();
                if let Some(dragged) = dragged {
                    evt.stop_propagation();
                    state.write().assistant_attach_dragged_item(dragged);
                }
            },

            // Single compact header bar: Spark + Assistant + Segmented Tabs | + ↗ ×
            div {
                class: "assistant-titlebar",
                onmousedown: move |evt| {
                    if props.detached {
                        return;
                    }
                    evt.stop_propagation();
                    let coords = evt.client_coordinates();
                    let cur_geom = state.read().copilot.popup;
                    if let Some(ref mut drag_sig) = popup_drag {
                        drag_sig.set(Some(PopupDragState {
                            mode: PopupDragMode::Move,
                            start_pointer_x: coords.x as f32,
                            start_pointer_y: coords.y as f32,
                            start_geom: cur_geom,
                        }));
                    }
                },
                ondoubleclick: move |_| {
                    if !props.detached {
                        let mut app = state.write();
                        app.assistant_reset_popup_geometry();
                        app.assistant_save_popup_geometry();
                    }
                },
                div { class: "assistant-title-left",
                    svg {
                        class: "assistant-spark-icon",
                        width: "14",
                        height: "14",
                        view_box: "0 0 16 16",
                        fill: "none",
                        path {
                            d: "M8 1.5L9.7 6.3L14.5 8L9.7 9.7L8 14.5L6.3 9.7L1.5 8L6.3 6.3L8 1.5Z",
                            stroke: "currentColor",
                            stroke_width: "1.4",
                            stroke_linejoin: "round",
                        }
                    }
                    span { class: "assistant-header-title", "Assistant" }
                    if props.detached && detached_endpoint.is_some() {
                        span { class: "assistant-status-pill is-ok", "Linked" }
                    }
                    div {
                        class: "assistant-seg-tabs",
                        onmousedown: move |evt| evt.stop_propagation(),
                        button {
                            id: "assistant.tab.chat",
                            class: if copilot.active_tab == CopilotTab::Chat {
                                "assistant-seg-tab active"
                            } else {
                                "assistant-seg-tab"
                            },
                            onmounted: move |evt| {
                                if let Some(mounted) = mounted_nodes {
                                    register_mounted_node(
                                        mounted,
                                        state,
                                        "assistant.tab.chat",
                                        evt.data(),
                                    );
                                }
                            },
                            onclick: move |_| {
                                let mut app = state.write();
                                let _ = app.dispatch_human_action(&StudioAction::AssistantSetTab {
                                    tab: "chat".to_owned(),
                                });
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Chat"
                        }
                        button {
                            id: "assistant.tab.playbooks",
                            class: if copilot.active_tab == CopilotTab::Playbooks {
                                "assistant-seg-tab active"
                            } else {
                                "assistant-seg-tab"
                            },
                            onmounted: move |evt| {
                                if let Some(mounted) = mounted_nodes {
                                    register_mounted_node(
                                        mounted,
                                        state,
                                        "assistant.tab.playbooks",
                                        evt.data(),
                                    );
                                }
                            },
                            onclick: move |_| {
                                let mut app = state.write();
                                let _ = app.dispatch_human_action(&StudioAction::AssistantSetTab {
                                    tab: "playbooks".to_owned(),
                                });
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Playbooks"
                        }
                        button {
                            id: "assistant.tab.settings",
                            class: if copilot.active_tab == CopilotTab::Settings {
                                "assistant-seg-tab active"
                            } else {
                                "assistant-seg-tab"
                            },
                            onmounted: move |evt| {
                                if let Some(mounted) = mounted_nodes {
                                    register_mounted_node(
                                        mounted,
                                        state,
                                        "assistant.tab.settings",
                                        evt.data(),
                                    );
                                }
                            },
                            onclick: move |_| {
                                let mut app = state.write();
                                let _ = app.dispatch_human_action(&StudioAction::AssistantSetTab {
                                    tab: "settings".to_owned(),
                                });
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Settings"
                        }
                    }
                }
                div {
                    class: "assistant-title-actions",
                    onmousedown: move |evt| evt.stop_propagation(),
                    button {
                        id: "assistant.new",
                        class: "assistant-icon-btn",
                        title: "New Thread",
                        onmounted: move |evt| {
                            if let Some(mounted) = mounted_nodes {
                                register_mounted_node(
                                    mounted,
                                    state,
                                    "assistant.new",
                                    evt.data(),
                                );
                            }
                        },
                        onclick: move |_| {
                            let mut app = state.write();
                            let _ = app.dispatch_human_action(&StudioAction::AssistantNewThread);
                            app.copilot.active_tab = CopilotTab::Chat;
                            sync_bridge(&bridge.read(), &app);
                        },
                        "+"
                    }
                    if props.detached {
                        button {
                            class: "assistant-icon-btn",
                            title: "Dock Assistant back into main window",
                            onclick: move |_| -> () {
                                if let Some(win) = try_consume_context::<Arc<dyn Window>>() {
                                    win.set_visible(false);
                                }
                                std::process::exit(0);
                            },
                            "↙"
                        }
                    } else {
                        button {
                            class: "assistant-icon-btn",
                            title: "Detach Assistant to native OS window",
                            onclick: move |_| {
                                #[cfg(not(target_arch = "wasm32"))]
                                {
                                    let mut app = state.write();
                                    if let Err(err) = app.assistant_detach_window() {
                                        app.toast = Some((true, format!("Detach failed: {err}")));
                                    }
                                }
                            },
                            "↗"
                        }
                        button {
                            class: "assistant-icon-btn",
                            title: "Close Assistant (Esc)",
                            onclick: move |_| {
                                let mut app = state.write();
                                app.copilot.open = false;
                                app.copilot.popup.open = false;
                                app.text_input_focused = false;
                                app.assistant_save_popup_geometry();
                            },
                            "×"
                        }
                    }
                }
            }

            // Drag-to-Chat drop zone banner while dragging a sidebar item
            if let Some(ref dragged) = dragging_item {
                div { class: "assistant-drop-banner",
                    span { class: "assistant-drop-banner-title", "Drop to reference in Assistant" }
                    span { class: "assistant-drop-banner-sub mono", "{dragged.display_label()}" }
                }
            }

            // Tab body
            if copilot.active_tab == CopilotTab::Playbooks {
                div { class: "copilot-scroll",
                    for pb in CopilotPlaybookKind::ALL {
                        button {
                            key: "pb-{pb.title()}",
                            class: "playbook-card",
                            onclick: move |_| {
                                let mut app = state.write();
                                if let Err(err) = app.dispatch_human_action(
                                    &StudioAction::AssistantRunPlaybook {
                                        playbook: pb.title().to_owned(),
                                    },
                                ) {
                                    app.toast = Some((true, format!("{err}")));
                                } else {
                                    app.copilot.active_tab = CopilotTab::Chat;
                                }
                                sync_bridge(&bridge.read(), &app);
                            },
                            div { class: "playbook-title", "{pb.title()}" }
                            div { class: "playbook-sub", "{pb.subtitle()}" }
                        }
                    }
                }
            } else if copilot.active_tab == CopilotTab::Settings {
                {
                    let profile_options: Vec<SelectOption> = PROFILE_ORDER
                        .iter()
                        .filter_map(|&pid| {
                            copilot
                                .settings
                                .profiles
                                .get(pid)
                                .map(|prof| SelectOption::new(pid, prof.label.clone()))
                        })
                        .collect();
                    rsx! {
                div { class: "copilot-scroll assistant-settings-form",
                    div { class: "assistant-section-label", "Theme" }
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
                                        key: "theme-{pref.label()}",
                                        class: if copilot.settings.studio.theme == pref {
                                            "seg-btn active"
                                        } else {
                                            "seg-btn"
                                        },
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
                    div { class: "assistant-section-label", "Interface Size" }
                    div { class: "segmented-control",
                        for pct in crate::settings::UI_ZOOM_PRESETS {
                            button {
                                key: "ui-zoom-{pct}",
                                class: if state.read().ui_zoom_percent == pct {
                                    "seg-btn active"
                                } else {
                                    "seg-btn"
                                },
                                onclick: move |_| {
                                    let mut app = state.write();
                                    let _ = app.dispatch_human_action(&StudioAction::UiZoomSet {
                                        percent: pct,
                                    });
                                    sync_bridge(&bridge.read(), &app);
                                },
                                "{pct}%"
                            }
                        }
                    }
                    div { class: "assistant-section-label", "Scroll Zoom" }
                    div { class: "segmented-control",
                        button {
                            key: "scroll-zoom-standard",
                            class: if !state.read().invert_scroll_zoom {
                                "seg-btn active"
                            } else {
                                "seg-btn"
                            },
                            onclick: move |_| {
                                let mut app = state.write();
                                app.set_invert_scroll_zoom(false);
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Standard"
                        }
                        button {
                            key: "scroll-zoom-inverted",
                            class: if state.read().invert_scroll_zoom {
                                "seg-btn active"
                            } else {
                                "seg-btn"
                            },
                            onclick: move |_| {
                                let mut app = state.write();
                                app.set_invert_scroll_zoom(true);
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Inverted"
                        }
                    }
                    div { class: "assistant-section-label", "Provider Profile" }
                    PopoverSelect {
                        id: "assistant.profile".to_owned(),
                        label: String::new(),
                        options: profile_options,
                        selected: active_profile_id.clone(),
                        compact: true,
                        preferred_width: Some(210.0),
                        on_select: move |pid: String| {
                            state.write().assistant_select_profile(&pid);
                        },
                    }

                    if let Some(prof) = active_profile {
                        div { class: "assistant-field-group",
                            span { class: "field-label", "Base URL" }
                            input {
                                class: "field-input mono",
                                r#type: "text",
                                value: "{prof.base_url}",
                                onfocus: move |_| {
                                    state.write().text_input_focused = true;
                                },
                                onblur: move |_| {
                                    state.write().text_input_focused = false;
                                },
                                oninput: move |evt: FormEvent| {
                                    let val = evt.value();
                                    let mut app = state.write();
                                    let id = app.copilot.settings.active_profile_id.clone();
                                    if let Some(p) = app.copilot.settings.profiles.get_mut(&id) {
                                        p.base_url = val;
                                    }
                                    app.copilot.connection_status = ConnectionStatus::Idle;
                                    app.copilot.settings_feedback = None;
                                },
                            }
                        }

                        div { class: "assistant-field-group",
                            div { class: "assistant-field-label-row",
                                span { class: "field-label", "API Key" }
                                if key_from_env {
                                    span { class: "assistant-env-badge", "(from env)" }
                                }
                            }
                            if copilot.api_key_editing {
                                div { class: "assistant-key-edit-row",
                                    input {
                                        class: "field-input mono",
                                        r#type: "password",
                                        placeholder: "Paste new API key...",
                                        value: "{copilot.api_key_draft}",
                                        onfocus: move |_| {
                                            state.write().text_input_focused = true;
                                        },
                                        onblur: move |_| {
                                            state.write().text_input_focused = false;
                                        },
                                        oninput: move |evt: FormEvent| {
                                            state.write().copilot.api_key_draft = evt.value();
                                        },
                                    }
                                    button {
                                        class: "secondary-btn",
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            let replacement = app.copilot.api_key_draft.trim().to_owned();
                                            let id = app.copilot.settings.active_profile_id.clone();
                                            if let Some(p) = app.copilot.settings.profiles.get_mut(&id) {
                                                p.api_key = replacement;
                                            }
                                            app.copilot.api_key_editing = false;
                                            app.copilot.api_key_draft.clear();
                                            app.copilot.connection_status = ConnectionStatus::Idle;
                                        },
                                        "Done"
                                    }
                                    button {
                                        class: "secondary-btn",
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            app.copilot.api_key_editing = false;
                                            app.copilot.api_key_draft.clear();
                                        },
                                        "Cancel"
                                    }
                                }
                            } else {
                                {
                                    let masked = mask_api_key_write_only(&prof.api_key, key_from_env);
                                    rsx! {
                                        div { class: "assistant-key-box",
                                            span { class: "assistant-key-value mono", "{masked}" }
                                            div { class: "assistant-key-actions",
                                                button {
                                                    class: "secondary-btn",
                                                    onclick: move |_| {
                                                        let mut app = state.write();
                                                        app.copilot.api_key_editing = true;
                                                        app.copilot.api_key_draft.clear();
                                                    },
                                                    "Replace"
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            div { class: "assistant-vault-badge", "Write-only · encrypted in vault.rkyv" }
                        }

                        div { class: "assistant-field-group",
                            span { class: "field-label", "Model" }
                            input {
                                class: "field-input mono",
                                r#type: "text",
                                value: "{prof.model}",
                                onfocus: move |_| {
                                    state.write().text_input_focused = true;
                                },
                                onblur: move |_| {
                                    state.write().text_input_focused = false;
                                },
                                oninput: move |evt: FormEvent| {
                                    let val = evt.value();
                                    let mut app = state.write();
                                    let id = app.copilot.settings.active_profile_id.clone();
                                    if let Some(p) = app.copilot.settings.profiles.get_mut(&id) {
                                        p.model = val;
                                    }
                                    app.copilot.connection_status = ConnectionStatus::Idle;
                                    app.copilot.settings_feedback = None;
                                },
                            }
                        }

                        div { class: "assistant-field-group",
                            span { class: "field-label", "Context Limit (tokens)" }
                            input {
                                class: "field-input mono",
                                r#type: "text",
                                value: if copilot.context_limit_draft.is_empty() {
                                    prof.context_window_tokens.to_string()
                                } else {
                                    copilot.context_limit_draft.clone()
                                },
                                onfocus: move |_| {
                                    state.write().text_input_focused = true;
                                },
                                onblur: move |_| {
                                    state.write().text_input_focused = false;
                                },
                                oninput: move |evt: FormEvent| {
                                    let val = evt.value();
                                    let mut app = state.write();
                                    app.copilot.context_limit_draft = val.clone();
                                    if let Ok(parsed) = val.trim().parse::<usize>() {
                                        let id = app.copilot.settings.active_profile_id.clone();
                                        if let Some(p) = app.copilot.settings.profiles.get_mut(&id) {
                                            p.context_window_tokens = parsed;
                                        }
                                        app.copilot.sync_context_limit_from_settings();
                                    }
                                    app.copilot.settings_feedback = None;
                                },
                            }
                        }

                        div { class: "assistant-field-group",
                            label {
                                style: "display: flex; align-items: center; gap: 8px; cursor: pointer;",
                                input {
                                    r#type: "checkbox",
                                    checked: copilot.settings.allow_assistant_camera_control,
                                    onchange: move |_| {
                                        let mut app = state.write();
                                        app.copilot.settings.allow_assistant_camera_control =
                                            !app.copilot.settings.allow_assistant_camera_control;
                                        if let Err(err) = app.copilot.settings.save_default() {
                                            app.copilot.settings_feedback = Some((true, err));
                                        }
                                    },
                                }
                                span { class: "field-label", "Allow Assistant to move camera" }
                            }
                        }

                        div { class: "assistant-settings-actions",
                            button {
                                class: "primary-btn",
                                onclick: move |_| {
                                    let mut app = state.write();
                                    if let Err(err) = app.assistant_save_settings() {
                                        app.copilot.settings_feedback = Some((true, err));
                                    }
                                },
                                "Save Settings"
                            }
                            button {
                                class: "secondary-btn",
                                disabled: copilot.connection_status == ConnectionStatus::Testing,
                                onclick: move |_| {
                                    trigger_test_connection(state);
                                },
                                if copilot.connection_status == ConnectionStatus::Testing {
                                    "Testing..."
                                } else {
                                    "Test Connection"
                                }
                            }
                        }

                        match &copilot.connection_status {
                            ConnectionStatus::Idle => rsx! {},
                            ConnectionStatus::Testing => rsx! {
                                div { class: "assistant-conn-badge is-testing",
                                    "Probing endpoint..."
                                }
                            },
                            ConnectionStatus::Connected { status_code, latency_ms, .. } => rsx! {
                                div { class: "assistant-conn-badge is-ok",
                                    "Connected ({status_code} OK · {latency_ms} ms)"
                                }
                            },
                            ConnectionStatus::Failed(err_msg) => rsx! {
                                div { class: "assistant-conn-badge is-err",
                                    "{err_msg}"
                                }
                            },
                        }

                        if let Some((is_err, ref msg)) = copilot.settings_feedback {
                            div {
                                class: if is_err {
                                    "assistant-conn-badge is-err"
                                } else {
                                    "assistant-conn-badge is-ok"
                                },
                                "{msg}"
                            }
                        }
                    }
                }
                    }
                }
            } else {
                // Chat tab: airy auto-scrolled thread + modern multi-line composer
                if let Some(ref note) = copilot.context_note {
                    div { class: "assistant-compact-note mono", "{note}" }
                }

                // Scrollable messages anchored to latest at bottom via flex-direction: column-reverse
                div { class: "copilot-scroll-chat",
                    div { class: "copilot-thread-inner",
                        if copilot.messages.is_empty()
                            && copilot.active_tool_traces.is_empty()
                            && !copilot.is_running
                            && review_snapshot.is_none()
                        {
                            div { class: "copilot-empty",
                                "Ask Calibr to build, modify, analyze, or export your part. Type @ to attach live context."
                            }
                        } else {
                            for (msg_idx, msg) in copilot.messages.iter().enumerate() {
                                div {
                                    key: "cmsg-{msg_idx}",
                                    class: if msg.is_user {
                                        "copilot-msg user"
                                    } else {
                                        "copilot-msg assistant"
                                    },
                                    if !msg.tool_traces.is_empty() {
                                        {
                                            let step_count = msg.tool_traces.len();
                                            let total_ms = msg.turn_elapsed_ms.unwrap_or_else(|| {
                                                msg.tool_traces.iter().map(|t| t.elapsed_ms).sum()
                                            });
                                            let chevron = if msg.traces_expanded { "▾" } else { "▸" };
                                            let noun = if step_count == 1 { "action" } else { "actions" };
                                            let summary_label = if total_ms >= 60_000 {
                                                let mins = total_ms / 60_000;
                                                let secs = (total_ms % 60_000) / 1000;
                                                format!("Ran {step_count} {noun} · {mins}m {secs}s")
                                            } else if total_ms >= 1000 {
                                                format!(
                                                    "Ran {step_count} {noun} · {:.1}s",
                                                    total_ms as f64 / 1000.0
                                                )
                                            } else if total_ms > 0 {
                                                format!("Ran {step_count} {noun} · {total_ms} ms")
                                            } else {
                                                format!("Ran {step_count} {noun}")
                                            };
                                            rsx! {
                                                button {
                                                    class: "assistant-activity-toggle",
                                                    onclick: move |_| {
                                                        let mut app = state.write();
                                                        if let Some(m) = app.copilot.messages.get_mut(msg_idx) {
                                                            m.traces_expanded = !m.traces_expanded;
                                                        }
                                                    },
                                                    span { class: "assistant-activity-chevron", "{chevron}" }
                                                    span { "{summary_label}" }
                                                }
                                            }
                                        }
                                        if msg.traces_expanded {
                                            div { class: "assistant-activity-list",
                                                for (t_idx, trace) in msg.tool_traces.iter().enumerate() {
                                                    {
                                                        let icon = if !trace.done {
                                                            "●"
                                                        } else if trace.ok {
                                                            "✓"
                                                        } else {
                                                            "✗"
                                                        };
                                                        let icon_cls = if !trace.done {
                                                            "assistant-activity-icon is-running"
                                                        } else if trace.ok {
                                                            "assistant-activity-icon is-ok"
                                                        } else {
                                                            "assistant-activity-icon is-err"
                                                        };
                                                        let label = friendly_tool_label(&trace.tool);
                                                        rsx! {
                                                            div {
                                                                key: "mtrace-{msg_idx}-{t_idx}",
                                                                class: "assistant-activity-step",
                                                                span { class: "{icon_cls}", "{icon}" }
                                                                span { class: "assistant-activity-label", "{label}" }
                                                                if trace.done && trace.elapsed_ms > 0 {
                                                                    span { class: "assistant-activity-time mono", "{trace.elapsed_ms} ms" }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if msg.is_user {
                                        div { class: "copilot-user-text", "{msg.text}" }
                                    } else {
                                        {render_markdown_blocks(&msg.text)}
                                    }
                                }
                            }

                            if copilot.is_running {
                                {
                                    let status_text = copilot
                                        .live_status_label
                                        .as_deref()
                                        .unwrap_or("Thinking...");
                                    let secs = *elapsed_secs.read();
                                    let live_line = if secs > 0 {
                                        format!("{status_text} · {secs}s")
                                    } else {
                                        status_text.to_owned()
                                    };
                                    rsx! {
                                        div { class: "assistant-thinking-row",
                                            span { class: "assistant-activity-dot", "●" }
                                            span { class: "assistant-thinking-label", "{live_line}" }
                                        }
                                    }
                                }
                            }
                        }

                        if let Some(ref review) = review_snapshot {
                            {
                                let revision_conflict = review.revision_conflict;
                                rsx! {
                                    div { class: "assistant-review-card",
                                        div { class: "assistant-review-header",
                                            span { class: "assistant-review-header-icon",
                                                CadIconSvg { icon: CadIcon::Assistant, size: 15 }
                                            }
                                            span { class: "assistant-review-title", "Review proposed change" }
                                        }
                                        div { class: "assistant-review-body",
                                            if !review.target_label.is_empty() {
                                                div { class: "assistant-review-target", "{review.target_label}" }
                                            }
                                            if !review.summary.is_empty() {
                                                div { class: "assistant-review-summary", "{review.summary}" }
                                            }
                                            if revision_conflict {
                                                div { class: "assistant-review-conflict",
                                                    "Document changed since preview. Re-preview or Discard."
                                                }
                                            }
                                            for (row_idx, row) in review.rows.iter().enumerate() {
                                                div {
                                                    key: "rdiff-{row_idx}",
                                                    class: "assistant-diff-row",
                                                    span { class: "assistant-diff-label", "{row.label}" }
                                                    span {
                                                        class: if row.is_delta {
                                                            "assistant-diff-delta"
                                                        } else {
                                                            "assistant-diff-value"
                                                        },
                                                        "{row.value}"
                                                    }
                                                }
                                            }
                                            if let Some(ref legend) = review.geometry_legend {
                                                div { class: "assistant-diff-legend",
                                                    span { class: "assistant-diff-swatch" }
                                                    span { "{legend}" }
                                                }
                                            }
                                        }
                                        div { class: "assistant-affected-outputs",
                                            div { class: "assistant-affected-title", "Affected outputs" }
                                            div { class: "assistant-affected-desc", "{review.affected_outputs}" }
                                        }
                                        div { class: "assistant-review-actions",
                                            button {
                                                id: "assistant.review.discard",
                                                class: "secondary-btn",
                                                onmounted: move |evt| {
                                                    if let Some(mounted) = mounted_nodes {
                                                        register_mounted_node(
                                                            mounted,
                                                            state,
                                                            "assistant.review.discard",
                                                            evt.data(),
                                                        );
                                                    }
                                                },
                                                onclick: move |_| {
                                                    let mut app = state.write();
                                                    let _ = app.dispatch_human_action(
                                                        &StudioAction::AssistantDiscardPendingPatch,
                                                    );
                                                    sync_bridge(&bridge.read(), &app);
                                                },
                                                "Discard"
                                            }
                                            if revision_conflict {
                                                button {
                                                    id: "assistant.review.repreview",
                                                    class: "secondary-btn",
                                                    onmounted: move |evt| {
                                                        if let Some(mounted) = mounted_nodes {
                                                            register_mounted_node(
                                                                mounted,
                                                                state,
                                                                "assistant.review.repreview",
                                                                evt.data(),
                                                            );
                                                        }
                                                    },
                                                    onclick: move |_| {
                                                        let mut app = state.write();
                                                        if let Err(err) = app.dispatch_human_action(
                                                            &StudioAction::AssistantRepreviewPendingPatch,
                                                        ) {
                                                            app.toast = Some((true, format!("{err}")));
                                                        }
                                                        sync_bridge(&bridge.read(), &app);
                                                    },
                                                    "Re-preview"
                                                }
                                            }
                                            button {
                                                id: "assistant.review.approve",
                                                class: "primary-btn",
                                                disabled: revision_conflict,
                                                title: if revision_conflict {
                                                    "Document changed since preview. Click Re-preview or Discard."
                                                } else {
                                                    "Approve and apply proposed change (1 Ctrl+Z step)"
                                                },
                                                onmounted: move |evt| {
                                                    if let Some(mounted) = mounted_nodes {
                                                        register_mounted_node(
                                                            mounted,
                                                            state,
                                                            "assistant.review.approve",
                                                            evt.data(),
                                                        );
                                                    }
                                                },
                                                onclick: move |_| {
                                                    if revision_conflict {
                                                        return;
                                                    }
                                                    let mut app = state.write();
                                                    if let Err(err) = app.dispatch_human_action(
                                                        &StudioAction::AssistantApprovePendingPatch,
                                                    ) {
                                                        app.toast = Some((true, format!("{err}")));
                                                    }
                                                    sync_bridge(&bridge.read(), &app);
                                                },
                                                "Approve"
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Attached sidebar drag/click @mention chips directly above composer
                if !copilot.attached_mentions.is_empty() {
                    div { class: "assistant-attached-row",
                        for mention in &copilot.attached_mentions {
                            span {
                                key: "att-{mention}",
                                class: "attached-mention-chip",
                                button {
                                    class: "attached-mention-label",
                                    title: "Insert {mention} into prompt",
                                    onclick: {
                                        let m = mention.clone();
                                        move |_| {
                                            let mut app = state.write();
                                            let exists = app
                                                .copilot
                                                .prompt_input
                                                .split_whitespace()
                                                .any(|tok| tok == m);
                                            if !exists {
                                                app.copilot_insert_mention(&m);
                                            }
                                        }
                                    },
                                    "{mention}"
                                }
                                button {
                                    class: "attached-mention-remove",
                                    title: "Remove {mention}",
                                    onclick: {
                                        let m = mention.clone();
                                        move |_| {
                                            state.write().assistant_remove_attached_mention(&m);
                                        }
                                    },
                                    "×"
                                }
                            }
                        }
                    }
                }

                // Anchored `@` mention picker directly above composer
                if copilot.mention_picker_open {
                    div { class: "assistant-mention-picker",
                        for chip in MENTION_CHIPS {
                            button {
                                key: "pick-{chip}",
                                class: "mention-chip",
                                onclick: move |_| {
                                    let mut app = state.write();
                                    if app.copilot.prompt_input.ends_with('@') {
                                        app.copilot.prompt_input.pop();
                                    }
                                    app.copilot_insert_mention(chip);
                                    app.copilot.mention_picker_open = false;
                                },
                                "{chip}"
                            }
                        }
                    }
                }

                // Modern multi-line Composer Box
                div { class: "assistant-composer-wrap",
                    div { class: "assistant-composer",
                        textarea {
                            id: "assistant.input",
                            class: "assistant-composer-textarea",
                            rows: "3",
                            placeholder: "Ask Calibr to build, modify, analyze, or export...",
                            value: "{copilot.prompt_input}",
                            onmounted: move |evt| {
                                if let Some(mounted) = mounted_nodes {
                                    register_mounted_node(
                                        mounted,
                                        state,
                                        "assistant.input",
                                        evt.data(),
                                    );
                                }
                            },
                            onfocus: move |_| {
                                state.write().text_input_focused = true;
                            },
                            onblur: move |_| {
                                state.write().text_input_focused = false;
                            },
                            oninput: move |evt: FormEvent| {
                                let val = evt.value();
                                let mut app = state.write();
                                app.copilot.mention_picker_open = val.ends_with('@');
                                app.copilot.prompt_input = val;
                                app.copilot.prompt_history_idx = None;
                                #[cfg(not(target_arch = "wasm32"))]
                                app.publish_activity(
                                    calibr_axp::ActorKind::Human,
                                    calibr_axp::ActivityPhase::Typing {
                                        target_id: "assistant.input".to_owned(),
                                    },
                                    None,
                                );
                            },
                            onkeydown: move |evt: KeyboardEvent| {
                                match evt.key() {
                                    KbKey::Named(NamedKey::Enter) => {
                                        if !evt.modifiers().shift() {
                                            evt.prevent_default();
                                            submit_current_prompt();
                                        }
                                    }
                                    KbKey::Named(NamedKey::Escape) => {
                                        state.write().copilot.mention_picker_open = false;
                                    }
                                    _ => {}
                                }
                            },
                        }
                        div { class: "assistant-composer-toolbar",
                            div { class: "assistant-composer-left",
                                span {
                                    class: "assistant-active-chip",
                                    title: "Live active context synced to Assistant: {selection_label}",
                                    "Active: {active_item_label}"
                                }
                                button {
                                    class: if copilot.mention_picker_open {
                                        "assistant-composer-icon active"
                                    } else {
                                        "assistant-composer-icon"
                                    },
                                    title: "Insert @context mention",
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        app.copilot.mention_picker_open = !app.copilot.mention_picker_open;
                                    },
                                    "@"
                                }
                            }
                            div { class: "assistant-composer-right",
                                span {
                                    class: "{context_meter_class}",
                                    title: "Context window usage: {context_meter_full} ({copilot.compacted_count} compactions)",
                                    "{context_meter_text}"
                                }
                                button {
                                    class: "assistant-composer-ghost-btn",
                                    title: "Compact older turns into narrative memory",
                                    disabled: copilot.is_running || copilot.is_compacting,
                                    onclick: move |_| {
                                        dispatch_assistant_compact(state);
                                    },
                                    if copilot.is_compacting { "Compacting..." } else { "Compact" }
                                }
                                if copilot.is_running {
                                    button {
                                        class: "assistant-stop-btn",
                                        title: "Stop current Assistant run",
                                        onclick: move |_| {
                                            if let Some(ref flag) = *active_cancel.read() {
                                                flag.store(true, Ordering::Relaxed);
                                            }
                                        },
                                        "Stop"
                                    }
                                } else {
                                    button {
                                        id: "assistant.send",
                                        class: "assistant-send-btn",
                                        title: "Send prompt (Enter)",
                                        onmounted: move |evt| {
                                            if let Some(mounted) = mounted_nodes {
                                                register_mounted_node(
                                                    mounted,
                                                    state,
                                                    "assistant.send",
                                                    evt.data(),
                                                );
                                            }
                                        },
                                        onclick: move |_| {
                                            submit_current_prompt();
                                        },
                                        "Send"
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Resize grips (floating mode only)
            if !props.detached {
                div {
                    class: "assistant-resize-left",
                    onmousedown: move |evt| {
                        evt.stop_propagation();
                        let coords = evt.client_coordinates();
                        let cur_geom = state.read().copilot.popup;
                        if let Some(ref mut drag_sig) = popup_drag {
                            drag_sig.set(Some(PopupDragState {
                                mode: PopupDragMode::ResizeLeft,
                                start_pointer_x: coords.x as f32,
                                start_pointer_y: coords.y as f32,
                                start_geom: cur_geom,
                            }));
                        }
                    },
                }
                div {
                    class: "assistant-resize-bottom",
                    onmousedown: move |evt| {
                        evt.stop_propagation();
                        let coords = evt.client_coordinates();
                        let cur_geom = state.read().copilot.popup;
                        if let Some(ref mut drag_sig) = popup_drag {
                            drag_sig.set(Some(PopupDragState {
                                mode: PopupDragMode::ResizeBottom,
                                start_pointer_x: coords.x as f32,
                                start_pointer_y: coords.y as f32,
                                start_geom: cur_geom,
                            }));
                        }
                    },
                }
                div {
                    class: "assistant-resize-br",
                    onmousedown: move |evt| {
                        evt.stop_propagation();
                        let coords = evt.client_coordinates();
                        let cur_geom = state.read().copilot.popup;
                        if let Some(ref mut drag_sig) = popup_drag {
                            drag_sig.set(Some(PopupDragState {
                                mode: PopupDragMode::ResizeBottomRight,
                                start_pointer_x: coords.x as f32,
                                start_pointer_y: coords.y as f32,
                                start_geom: cur_geom,
                            }));
                        }
                    },
                }
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn format_worker_label(worker: &str) -> String {
    match worker.trim() {
        "modeler" => "Worker: Modeler".to_owned(),
        "analyst_and_mfg" => "Worker: Analyst & Mfg".to_owned(),
        other if !other.is_empty() => format!("Worker: {other}"),
        _ => "Worker".to_owned(),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn truncate_worker_task(task: &str, max_chars: usize) -> String {
    let trimmed = task.trim();
    let count = trimmed.chars().count();
    if count <= max_chars {
        return trimmed.to_owned();
    }
    let keep = max_chars.saturating_sub(3);
    let mut out: String = trimmed.chars().take(keep).collect();
    out.push_str("...");
    out
}

#[cfg(not(target_arch = "wasm32"))]
struct TurnCompletionSync {
    budget: calibr_axp::ContextBudgetStatus,
    updated_cst: String,
    camera_commands: Vec<calibr_axp::CameraCommand>,
}

#[cfg(not(target_arch = "wasm32"))]
async fn ensure_persistent_runtime(
    guard: &mut Option<crate::state::PersistentAssistantRuntime>,
    host: Arc<calibr_axp::CalibrAxpHost>,
    doc_cst: String,
    workspace_root: std::path::PathBuf,
) -> Result<&mut crate::state::PersistentAssistantRuntime, String> {
    use axp_proto::EnforcementTier;
    use calibr_axp::{
        AssistantHarness, CALIBR_ASSISTANT_PROFILE, CalibrDomain, refresh_pinned_facts,
    };

    if guard.is_none() {
        let (session_id, _token) = host
            .open_ai_session(&workspace_root, EnforcementTier::DevNone, None)
            .await
            .map_err(|err| format!("AXP session failed: {err}"))?;
        let session_path = crate::settings::default_session_rkyv_path();
        let harness = if session_path.exists() {
            AssistantHarness::load_session_rkyv(&CALIBR_ASSISTANT_PROFILE, &session_path)
                .unwrap_or_else(|_| AssistantHarness::new())
        } else {
            AssistantHarness::new()
        };
        *guard = Some(crate::state::PersistentAssistantRuntime {
            host,
            session_id,
            harness,
            session_path,
            workspace_root,
            last_synced_cst: doc_cst,
        });
    } else if let Some(rt_state) = guard.as_mut() {
        if !Arc::ptr_eq(&rt_state.host, &host) {
            let _ = rt_state.host.close_session(&rt_state.session_id);
            let (session_id, _token) = host
                .open_ai_session(&workspace_root, EnforcementTier::DevNone, None)
                .await
                .map_err(|err| format!("AXP session re-sync failed: {err}"))?;
            rt_state.host = host;
            rt_state.session_id = session_id;
        }
        if rt_state.workspace_root != workspace_root {
            rt_state
                .host
                .set_workspace_root(workspace_root.clone())
                .await;
            rt_state.workspace_root = workspace_root;
        }
        if doc_cst != rt_state.last_synced_cst {
            let rev_tag = rt_state.host.engine().revision_tag().await;
            rt_state
                .host
                .studio_host()
                .set_session_revision(&rt_state.session_id, rev_tag);
            rt_state.last_synced_cst = doc_cst;
            refresh_pinned_facts(
                &CalibrDomain::new(&rt_state.host),
                &rt_state.session_id,
                &mut rt_state.harness.memory.pinned,
            );
        }
    }

    guard
        .as_mut()
        .ok_or_else(|| "Assistant runtime initialization failed".to_owned())
}

#[cfg(not(target_arch = "wasm32"))]
fn worker_actor_kind(worker: &str) -> calibr_axp::ActorKind {
    let lower = worker.to_ascii_lowercase();
    if lower.contains("modeler") {
        calibr_axp::ActorKind::WorkerModeler
    } else {
        calibr_axp::ActorKind::WorkerAnalystMfg
    }
}

/// Spawns a non-blocking BYOK LLM turn onto `shared_axp_tokio_rt()` using the persistent
/// `CalibrAxpHost` + `AssistantHarness`, drains [`calibr_axp::CopilotStreamEvent`] updates onto
/// the Dioxus UI thread, persists `default.rkyv`, and performs bidirectional CAD sync.
#[cfg(not(target_arch = "wasm32"))]
fn dispatch_assistant_turn(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mut active_cancel: Signal<Option<Arc<AtomicBool>>>,
    mut elapsed_secs: Signal<u64>,
    prompt: String,
) {
    use calibr_axp::{
        ActivityPhase, ActorKind, CALIBR_ASSISTANT_PROFILE, CalibrDomain, CopilotStreamEvent,
        TurnIo,
    };

    let turn_started = std::time::Instant::now();
    elapsed_secs.set(0);
    let (assistant_runtime, host_res, doc_cst, workspace_root, config, context_header) = {
        let mut app = state.write();
        let context_header = app.assistant_active_context_summary();
        let workspace_root = app.assistant_workspace_root();
        app.copilot.messages.push(CopilotMessage {
            is_user: true,
            text: prompt.clone(),
            tool_traces: Vec::new(),
            traces_expanded: false,
            turn_elapsed_ms: None,
        });
        app.copilot.prompt_history.push(prompt.clone());
        if app.copilot.prompt_history.len() > 64 {
            let excess = app.copilot.prompt_history.len() - 64;
            app.copilot.prompt_history.drain(0..excess);
        }
        app.copilot.prompt_history_idx = None;
        app.copilot.unsent_draft.clear();
        app.copilot.prompt_input.clear();
        app.copilot.mention_picker_open = false;
        app.copilot.is_running = true;
        app.copilot.turn_started_at = Some(turn_started);
        app.copilot.live_status_label = Some("Thinking...".to_owned());
        app.copilot.active_tool_traces.clear();
        app.publish_activity(
            ActorKind::Assistant,
            ActivityPhase::Thinking {
                step: "Thinking...".to_owned(),
                elapsed_s: 0,
            },
            None,
        );
        app.sync_automation();
        let host_res = app.ensure_axp_host();
        app.sync_live_axp_engine();
        let (cfg, _) = app.copilot.settings.effective_llm_config();
        let doc_cst = app.history.doc.to_canonical_text();
        (
            Arc::clone(&app.assistant_runtime),
            host_res,
            doc_cst,
            workspace_root,
            cfg,
            context_header,
        )
    };
    let contextualized_prompt = format!("{context_header}\n\n[User Request]\n{prompt}");

    let cancel_flag = Arc::new(AtomicBool::new(false));
    active_cancel.set(Some(Arc::clone(&cancel_flag)));

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<CopilotStreamEvent>();
    let (done_tx, done_rx) = tokio::sync::oneshot::channel::<TurnCompletionSync>();
    let rt = match crate::state::shared_axp_tokio_rt() {
        Ok(rt) => rt,
        Err(err) => {
            let mut app = state.write();
            app.copilot.is_running = false;
            app.copilot.live_status_label = None;
            app.copilot.turn_started_at = None;
            app.copilot.messages.push(CopilotMessage {
                is_user: false,
                text: format!("Runtime error: {err}"),
                tool_traces: Vec::new(),
                traces_expanded: false,
                turn_elapsed_ms: Some(turn_started.elapsed().as_millis() as u64),
            });
            active_cancel.set(None);
            return;
        }
    };

    let (tick_tx, mut tick_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
    let tick_handle = rt.spawn(async move {
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(1));
        interval.tick().await;
        loop {
            interval.tick().await;
            if tick_tx.send(()).is_err() {
                break;
            }
        }
    });

    let worker_cancel = Arc::clone(&cancel_flag);
    rt.spawn(async move {
        let host = match host_res {
            Ok(host) => host,
            Err(err) => {
                let _ = tx.send(CopilotStreamEvent::Error(format!("{err}")));
                return;
            }
        };
        let mut guard = assistant_runtime.lock().await;
        let rt_state =
            match ensure_persistent_runtime(&mut guard, host, doc_cst, workspace_root).await {
                Ok(rt_state) => rt_state,
                Err(err) => {
                    let _ = tx.send(CopilotStreamEvent::Error(err));
                    return;
                }
            };
        let domain = CalibrDomain::new(&rt_state.host);
        let _ = rt_state
            .harness
            .chat_turn(
                &domain,
                &rt_state.session_id,
                &config,
                &contextualized_prompt,
                TurnIo::new(&worker_cancel).with_events(&tx),
            )
            .await;

        let _ = rt_state
            .harness
            .save_session_rkyv(&CALIBR_ASSISTANT_PROFILE, &rt_state.session_path);
        let budget = rt_state
            .harness
            .context_usage(&CALIBR_ASSISTANT_PROFILE, &config);
        let updated_cst = rt_state.host.current_cst_source().await;
        let camera_commands = rt_state.host.drain_camera_commands();
        rt_state.last_synced_cst = updated_cst.clone();
        let _ = done_tx.send(TurnCompletionSync {
            budget,
            updated_cst,
            camera_commands,
        });
    });

    dioxus_native::prelude::spawn(async move {
        let mut action_count: usize = 0;
        let mut turn_had_reply = false;
        let mut turn_errored = false;
        let mut turn_cancelled = false;
        loop {
            let maybe_event = tokio::select! {
                ev = rx.recv() => ev,
                tick = tick_rx.recv() => {
                    if tick.is_some() {
                        let secs = turn_started.elapsed().as_secs();
                        elapsed_secs.set(secs);
                        let app = state.read();
                        let step = app
                            .copilot
                            .live_status_label
                            .clone()
                            .unwrap_or_else(|| "Thinking...".to_owned());
                        app.publish_activity(
                            ActorKind::Assistant,
                            ActivityPhase::Thinking {
                                step,
                                elapsed_s: secs,
                            },
                            None,
                        );
                    }
                    continue;
                }
            };
            let Some(event) = maybe_event else {
                break;
            };
            let elapsed_s = turn_started.elapsed().as_secs();
            let mut app = state.write();
            match event {
                CopilotStreamEvent::StatusUpdate { label } => {
                    app.copilot.live_status_label = Some(label.clone());
                    app.publish_activity(
                        ActorKind::Assistant,
                        ActivityPhase::Thinking {
                            step: label,
                            elapsed_s,
                        },
                        None,
                    );
                }
                CopilotStreamEvent::TokenDelta { .. } => {}
                CopilotStreamEvent::ToolStarted { tool, detail } => {
                    action_count = action_count.saturating_add(1);
                    let friendly = friendly_tool_label(&tool).to_owned();
                    app.publish_activity(
                        ActorKind::Assistant,
                        ActivityPhase::ToolRunning {
                            tool: tool.clone(),
                            label: friendly,
                        },
                        Some(detail.clone()),
                    );
                    app.copilot.active_tool_traces.push(ToolTraceEntry {
                        tool,
                        detail,
                        done: false,
                        ok: true,
                        elapsed_ms: 0,
                        summary: String::new(),
                        expanded: false,
                    });
                }
                CopilotStreamEvent::ToolFinished {
                    tool,
                    ok,
                    elapsed_ms,
                    summary,
                } => {
                    app.publish_activity(
                        ActorKind::Assistant,
                        ActivityPhase::Thinking {
                            step: "Thinking...".to_owned(),
                            elapsed_s,
                        },
                        Some(summary.clone()),
                    );
                    if let Some(existing) = app
                        .copilot
                        .active_tool_traces
                        .iter_mut()
                        .rev()
                        .find(|t| t.tool == tool && !t.done)
                    {
                        existing.done = true;
                        existing.ok = ok;
                        existing.elapsed_ms = elapsed_ms;
                        existing.summary = summary;
                    } else {
                        app.copilot.active_tool_traces.push(ToolTraceEntry {
                            tool,
                            detail: String::new(),
                            done: true,
                            ok,
                            elapsed_ms,
                            summary,
                            expanded: false,
                        });
                    }
                }
                CopilotStreamEvent::WorkerStarted { worker, task } => {
                    action_count = action_count.saturating_add(1);
                    let actor = worker_actor_kind(&worker);
                    let base = format_worker_label(&worker);
                    let preview = truncate_worker_task(&task, 42);
                    let label = if preview.is_empty() {
                        base
                    } else {
                        format!("{base} · {preview}")
                    };
                    app.publish_activity(
                        actor,
                        ActivityPhase::Thinking {
                            step: label.clone(),
                            elapsed_s: 0,
                        },
                        Some(task.clone()),
                    );
                    app.copilot.active_tool_traces.push(ToolTraceEntry {
                        tool: label,
                        detail: task,
                        done: false,
                        ok: true,
                        elapsed_ms: 0,
                        summary: String::new(),
                        expanded: false,
                    });
                }
                CopilotStreamEvent::WorkerFinished {
                    worker,
                    ok,
                    summary,
                } => {
                    let actor = worker_actor_kind(&worker);
                    let phase = if ok {
                        ActivityPhase::Idle
                    } else {
                        ActivityPhase::Error {
                            message: summary.clone(),
                        }
                    };
                    app.publish_activity(actor, phase, Some(summary.clone()));
                    let base = format_worker_label(&worker);
                    let prefix = format!("{base} ·");
                    if let Some(existing) = app
                        .copilot
                        .active_tool_traces
                        .iter_mut()
                        .rev()
                        .find(|t| !t.done && (t.tool == base || t.tool.starts_with(&prefix)))
                    {
                        existing.done = true;
                        existing.ok = ok;
                        existing.summary = summary;
                    } else {
                        app.copilot.active_tool_traces.push(ToolTraceEntry {
                            tool: base,
                            detail: String::new(),
                            done: true,
                            ok,
                            elapsed_ms: 0,
                            summary,
                            expanded: false,
                        });
                    }
                }
                CopilotStreamEvent::ContextCompacted {
                    before_tokens,
                    after_tokens,
                    turns_folded,
                } => {
                    let limit = app.copilot.context_limit_tokens;
                    let next_count = app.copilot.compacted_count.saturating_add(1);
                    app.copilot
                        .update_context_budget(after_tokens, limit, next_count);
                    let note = if turns_folded > 0 {
                        format!(
                            "Compacted {} → {} tokens ({turns_folded} turns folded)",
                            format_token_count(before_tokens),
                            format_token_count(after_tokens),
                        )
                    } else {
                        format!(
                            "Compacted {} → {} tokens",
                            format_token_count(before_tokens),
                            format_token_count(after_tokens),
                        )
                    };
                    app.copilot.context_note = Some(note);
                }
                CopilotStreamEvent::AssistantReply { reply, .. } => {
                    turn_had_reply = true;
                    app.publish_activity(ActorKind::Assistant, ActivityPhase::StreamingReply, None);
                    let traces = std::mem::take(&mut app.copilot.active_tool_traces);
                    app.copilot.messages.push(CopilotMessage {
                        is_user: false,
                        text: reply,
                        tool_traces: traces,
                        traces_expanded: false,
                        turn_elapsed_ms: Some(turn_started.elapsed().as_millis() as u64),
                    });
                    app.copilot.is_running = false;
                    app.copilot.live_status_label = None;
                    app.copilot.turn_started_at = None;
                }
                CopilotStreamEvent::Error(msg) => {
                    turn_errored = true;
                    app.publish_activity(
                        ActorKind::Assistant,
                        ActivityPhase::Error {
                            message: msg.clone(),
                        },
                        None,
                    );
                    let traces = std::mem::take(&mut app.copilot.active_tool_traces);
                    app.copilot.messages.push(CopilotMessage {
                        is_user: false,
                        text: format!("Error: {msg}"),
                        tool_traces: traces,
                        traces_expanded: false,
                        turn_elapsed_ms: Some(turn_started.elapsed().as_millis() as u64),
                    });
                    app.copilot.is_running = false;
                    app.copilot.live_status_label = None;
                    app.copilot.turn_started_at = None;
                }
                CopilotStreamEvent::Cancelled => {
                    turn_cancelled = true;
                    app.publish_activity(ActorKind::Assistant, ActivityPhase::Idle, None);
                    let traces = std::mem::take(&mut app.copilot.active_tool_traces);
                    app.copilot.messages.push(CopilotMessage {
                        is_user: false,
                        text: "Turn cancelled.".to_owned(),
                        tool_traces: traces,
                        traces_expanded: false,
                        turn_elapsed_ms: Some(turn_started.elapsed().as_millis() as u64),
                    });
                    app.copilot.is_running = false;
                    app.copilot.live_status_label = None;
                    app.copilot.turn_started_at = None;
                }
            }
        }
        tick_handle.abort();

        let sync = done_rx.await.ok();
        let mut app = state.write();
        if let Some(sync) = sync {
            app.copilot.update_context_budget(
                sync.budget.used_tokens,
                sync.budget.limit_tokens,
                sync.budget.compacted_count,
            );
            let mut needs_redraw = false;
            match app.sync_document_from_assistant_cst(&sync.updated_cst) {
                Ok(true) => {
                    needs_redraw = true;
                }
                Ok(false) => {}
                Err(err) => {
                    app.toast = Some((true, format!("CAD sync failed: {err}")));
                }
            }
            if app.live_controller.is_none()
                && app.copilot.settings.allow_assistant_camera_control
                && !sync.camera_commands.is_empty()
            {
                for cmd in &sync.camera_commands {
                    app.apply_assistant_camera_command(cmd);
                }
                needs_redraw = true;
            }
            if needs_redraw {
                sync_bridge(&bridge.read(), &app);
            }
        }
        app.copilot.is_running = false;
        app.copilot.live_status_label = None;
        app.copilot.turn_started_at = None;
        app.publish_activity(ActorKind::WorkerModeler, ActivityPhase::Idle, None);
        app.publish_activity(ActorKind::WorkerAnalystMfg, ActivityPhase::Idle, None);
        if turn_had_reply && !turn_errored && !turn_cancelled {
            app.publish_activity(
                ActorKind::Assistant,
                ActivityPhase::Responded {
                    rev: format!("rev-{}", app.scene_revision),
                    actions: action_count,
                    elapsed_ms: turn_started.elapsed().as_millis() as u64,
                },
                None,
            );
        } else if !turn_errored {
            app.publish_activity(ActorKind::Assistant, ActivityPhase::Idle, None);
        }
        app.sync_automation();
        active_cancel.set(None);
    });
}

#[cfg(target_arch = "wasm32")]
fn dispatch_assistant_turn(
    mut state: Signal<StudioState>,
    _bridge: CopyValue<SharedViewportBridge>,
    _active_cancel: Signal<Option<Arc<AtomicBool>>>,
    _elapsed_secs: Signal<u64>,
    prompt: String,
) {
    let mut app = state.write();
    if let Err(err) = app.copilot_submit_prompt(&prompt) {
        app.toast = Some((true, format!("{err}")));
    }
}

/// Triggers an asynchronous manual context compaction (`AssistantHarness::compact_now`)
/// without blocking the Dioxus UI thread and persists `default.rkyv`.
#[cfg(not(target_arch = "wasm32"))]
fn dispatch_assistant_compact(mut state: Signal<StudioState>) {
    let (assistant_runtime, host_res, doc_cst, workspace_root, config) = {
        let mut app = state.write();
        if app.copilot.is_running || app.copilot.is_compacting {
            return;
        }
        app.copilot.is_compacting = true;
        let host_res = app.ensure_axp_host();
        app.sync_live_axp_engine();
        let (cfg, _) = app.copilot.settings.effective_llm_config();
        let workspace_root = app.assistant_workspace_root();
        let doc_cst = app.history.doc.to_canonical_text();
        (
            Arc::clone(&app.assistant_runtime),
            host_res,
            doc_cst,
            workspace_root,
            cfg,
        )
    };

    let rt = match crate::state::shared_axp_tokio_rt() {
        Ok(rt) => rt,
        Err(err) => {
            let mut app = state.write();
            app.copilot.is_compacting = false;
            app.copilot.context_note = Some(format!("Compact failed: {err}"));
            return;
        }
    };

    let (tx, rx) = tokio::sync::oneshot::channel::<
        Result<
            (
                calibr_axp::ContextBudgetStatus,
                calibr_axp::CompactionReport,
            ),
            String,
        >,
    >();
    rt.spawn(async move {
        let outcome = async {
            let host = host_res.map_err(|err| format!("{err}"))?;
            let mut guard = assistant_runtime.lock().await;
            let rt_state =
                ensure_persistent_runtime(&mut guard, host, doc_cst, workspace_root).await?;
            let report = rt_state
                .harness
                .compact_now(&calibr_axp::CALIBR_ASSISTANT_PROFILE, &config)
                .await;
            let _ = rt_state.harness.save_session_rkyv(
                &calibr_axp::CALIBR_ASSISTANT_PROFILE,
                &rt_state.session_path,
            );
            let budget = rt_state
                .harness
                .context_usage(&calibr_axp::CALIBR_ASSISTANT_PROFILE, &config);
            Ok((budget, report))
        }
        .await;
        let _ = tx.send(outcome);
    });

    dioxus_native::prelude::spawn(async move {
        let res = rx.await;
        let mut app = state.write();
        app.copilot.is_compacting = false;
        match res {
            Ok(Ok((budget, report))) => {
                app.copilot.update_context_budget(
                    budget.used_tokens,
                    budget.limit_tokens,
                    budget.compacted_count,
                );
                if report.skipped {
                    app.copilot.context_note = Some("Nothing to compact yet.".to_owned());
                } else {
                    app.copilot.context_note = Some(format!(
                        "Compacted {} → {} tokens",
                        format_token_count(report.before_tokens),
                        format_token_count(report.after_tokens),
                    ));
                }
            }
            Ok(Err(err)) => {
                app.copilot.context_note = Some(format!("Compact failed: {err}"));
            }
            Err(_) => {}
        }
    });
}

#[cfg(target_arch = "wasm32")]
fn dispatch_assistant_compact(mut state: Signal<StudioState>) {
    state.write().copilot.context_note =
        Some("Context compaction unavailable in wasm32.".to_owned());
}

/// Spawns a non-blocking `calibr_axp::test_connection` probe onto `shared_axp_tokio_rt()`.
#[cfg(not(target_arch = "wasm32"))]
fn trigger_test_connection(mut state: Signal<StudioState>) {
    let config = {
        let mut app = state.write();
        app.copilot.connection_status = ConnectionStatus::Testing;
        app.copilot.settings_feedback = None;
        let (cfg, _) = app.copilot.settings.effective_llm_config();
        cfg
    };

    let rt = match crate::state::shared_axp_tokio_rt() {
        Ok(rt) => rt,
        Err(err) => {
            state.write().copilot.connection_status = ConnectionStatus::Failed(err.to_string());
            return;
        }
    };

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<ConnectionStatus>();
    rt.spawn(async move {
        let outcome = match calibr_axp::test_connection(&config).await {
            Ok(res) if res.ok => ConnectionStatus::Connected {
                status_code: res.status_code,
                latency_ms: res.latency_ms,
                message: res.message,
            },
            Ok(res) => ConnectionStatus::Failed(res.message),
            Err(err) => ConnectionStatus::Failed(err.to_string()),
        };
        let _ = tx.send(outcome);
    });

    dioxus_native::prelude::spawn(async move {
        if let Some(status) = rx.recv().await {
            state.write().copilot.connection_status = status;
        }
    });
}

#[cfg(target_arch = "wasm32")]
fn trigger_test_connection(mut state: Signal<StudioState>) {
    state.write().copilot.connection_status =
        ConnectionStatus::Failed("Connection test unavailable in wasm32".to_owned());
}

/// Formats an API key as a write-only masked preview showing only bullets and the last 4 chars.
pub(crate) fn mask_api_key_write_only(key: &str, key_from_env: bool) -> String {
    let trimmed = key.trim();
    if !trimmed.is_empty() {
        let chars: Vec<char> = trimmed.chars().collect();
        if chars.len() > 4 {
            let tail: String = chars[chars.len() - 4..].iter().collect();
            return format!("••••••••••••{tail}");
        }
        return "••••••••••••".to_owned();
    }
    if key_from_env {
        "•••••••••••• (env)".to_owned()
    } else {
        "(not set)".to_owned()
    }
}

#[derive(Clone, PartialEq, Eq)]
struct ReviewDiffRow {
    label: String,
    value: String,
    is_delta: bool,
}

#[derive(Clone, PartialEq, Eq)]
struct InlineReviewSnapshot {
    target_label: String,
    summary: String,
    rows: Vec<ReviewDiffRow>,
    geometry_legend: Option<String>,
    affected_outputs: String,
    revision_conflict: bool,
}

fn is_unit_token(token: &str) -> bool {
    !token.is_empty()
        && token
            .chars()
            .all(|ch| ch.is_ascii_alphabetic() || matches!(ch, '°' | '%'))
}

fn split_value_and_unit(expr: &str) -> Option<(&str, &str)> {
    let trimmed = expr.trim();
    let (val, unit) = trimmed.rsplit_once(char::is_whitespace)?;
    let val_trimmed = val.trim_end();
    if val_trimmed.is_empty() || !is_unit_token(unit) {
        return None;
    }
    Some((val_trimmed, unit))
}

pub(crate) fn format_value_delta(old: Option<&str>, new: &str) -> String {
    let new_trimmed = new.trim();
    match old.map(str::trim).filter(|s| !s.is_empty()) {
        None => format!("+ {new_trimmed}"),
        Some(old_trimmed) if old_trimmed == new_trimmed => new_trimmed.to_owned(),
        Some(old_trimmed) => {
            if let (Some((old_num, old_unit)), Some((new_num, new_unit))) = (
                split_value_and_unit(old_trimmed),
                split_value_and_unit(new_trimmed),
            ) && old_unit == new_unit
            {
                return format!("{old_num} → {new_num} {new_unit}");
            }
            if let Some((new_num, new_unit)) = split_value_and_unit(new_trimmed)
                && old_trimmed.parse::<f64>().is_ok()
            {
                return format!("{old_trimmed} → {new_num} {new_unit}");
            }
            format!("{old_trimmed} → {new_trimmed}")
        }
    }
}

fn expr_mentions_ident(expr: &str, ident: &str) -> bool {
    expr.split(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
        .any(|tok| tok == ident)
}

fn feature_target_label(doc: &CstDocument, feat: &FeatureDecl) -> String {
    if feat.deps.len() == 1 {
        let dep_id = feat.deps[0];
        if let Some(dep) = doc.features().into_iter().find(|f| f.id == dep_id)
            && dep.kind.eq_ignore_ascii_case("sketch")
        {
            return format!("{} / {}", feat.name, dep.name);
        }
    }
    feat.name.clone()
}

fn push_unique_label(labels: &mut Vec<String>, label: String) {
    if !label.is_empty() && !labels.contains(&label) {
        labels.push(label);
    }
}

fn is_subtractive_feature_kind(kind: &str) -> bool {
    matches!(
        kind.trim().to_ascii_lowercase().as_str(),
        "cut" | "cut_extrude" | "hole" | "chamfer" | "shell"
    )
}

fn feature_display_name(doc: &CstDocument, fid: FeatureId) -> String {
    doc.features()
        .into_iter()
        .find(|f| f.id == fid)
        .map_or_else(|| format!("Feature #{}", fid.0), |f| f.name.clone())
}

fn body_display_name(doc: &CstDocument, bid: BodyId) -> String {
    doc.bodies()
        .into_iter()
        .find(|b| b.id == bid)
        .map_or_else(|| format!("Body #{}", bid.0), |b| b.name.clone())
}

fn config_display_name(doc: &CstDocument, cid: ConfigId) -> String {
    doc.configs()
        .into_iter()
        .find(|c| c.id == cid)
        .map_or_else(|| format!("Config #{}", cid.0), |c| c.name.clone())
}

fn capitalize_first(word: &str) -> String {
    let mut chars = word.chars();
    match chars.next() {
        Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
        None => String::new(),
    }
}

struct PatchDiffAccumulator {
    target_labels: Vec<String>,
    rows: Vec<ReviewDiffRow>,
    touches_geometry: bool,
    touches_material: bool,
    hints_removal: bool,
}

fn collect_patch_op_diffs(
    doc: &CstDocument,
    op: &PatchOp,
    multi_feature_param_edits: bool,
    acc: &mut PatchDiffAccumulator,
) {
    match op {
        PatchOp::UpsertParam { name, expr } => {
            acc.touches_geometry = true;
            let old = doc
                .params()
                .into_iter()
                .find(|p| p.name == *name)
                .map(|p| p.expr.as_str());
            let is_delta = old != Some(expr.as_str());
            acc.rows.push(ReviewDiffRow {
                label: name.clone(),
                value: format_value_delta(old, expr),
                is_delta,
            });
            let refs: Vec<String> = doc
                .features()
                .into_iter()
                .filter(|f| f.params.values().any(|v| expr_mentions_ident(v, name)))
                .map(|f| feature_target_label(doc, f))
                .collect();
            if refs.len() <= 2 {
                for label in refs {
                    push_unique_label(&mut acc.target_labels, label);
                }
            }
        }
        PatchOp::RemoveParam(name) => {
            acc.touches_geometry = true;
            let old = doc
                .params()
                .into_iter()
                .find(|p| p.name == *name)
                .map(|p| p.expr.as_str());
            let value = old.map_or_else(|| "− Removed".to_owned(), |v| format!("− {v}"));
            acc.rows.push(ReviewDiffRow {
                label: name.clone(),
                value,
                is_delta: true,
            });
        }
        PatchOp::UpdateFeatureParam {
            feature_id,
            key,
            value,
        } => {
            acc.touches_geometry = true;
            let feat = doc.features().into_iter().find(|f| f.id == *feature_id);
            if let Some(f) = feat {
                push_unique_label(&mut acc.target_labels, feature_target_label(doc, f));
            }
            let old = feat.and_then(|f| f.params.get(key).map(String::as_str));
            let (val_str, is_delta) = match value {
                Some(new_val) => (
                    format_value_delta(old, new_val),
                    old != Some(new_val.as_str()),
                ),
                None => (
                    old.map_or_else(|| "− Removed".to_owned(), |o| format!("− {o}")),
                    true,
                ),
            };
            let label = if multi_feature_param_edits {
                format!("{} · {key}", feature_display_name(doc, *feature_id))
            } else {
                key.clone()
            };
            acc.rows.push(ReviewDiffRow {
                label,
                value: val_str,
                is_delta,
            });
        }
        PatchOp::InsertFeature { before: _, feature } => {
            acc.touches_geometry = true;
            if is_subtractive_feature_kind(&feature.kind) {
                acc.hints_removal = true;
            }
            push_unique_label(&mut acc.target_labels, feature.name.clone());
            acc.rows.push(ReviewDiffRow {
                label: feature.name.clone(),
                value: format!("+ {}", feature.kind),
                is_delta: true,
            });
            for (k, v) in feature
                .params
                .iter()
                .filter(|(_, v)| v.chars().count() <= 48)
                .take(4)
            {
                acc.rows.push(ReviewDiffRow {
                    label: k.clone(),
                    value: format!("+ {v}"),
                    is_delta: true,
                });
            }
        }
        PatchOp::RemoveFeature(fid) => {
            acc.touches_geometry = true;
            acc.hints_removal = true;
            let name = feature_display_name(doc, *fid);
            push_unique_label(&mut acc.target_labels, name.clone());
            acc.rows.push(ReviewDiffRow {
                label: name,
                value: "− Removed".to_owned(),
                is_delta: true,
            });
        }
        PatchOp::RenameFeature { feature_id, name } => {
            let old = doc
                .features()
                .into_iter()
                .find(|f| f.id == *feature_id)
                .map(|f| f.name.as_str());
            acc.rows.push(ReviewDiffRow {
                label: "Feature name".to_owned(),
                value: format_value_delta(old, name),
                is_delta: old != Some(name.as_str()),
            });
        }
        PatchOp::SetFeatureSuppressed {
            feature_id,
            suppressed,
        } => {
            acc.touches_geometry = true;
            if *suppressed {
                acc.hints_removal = true;
            }
            if let Some(f) = doc.features().into_iter().find(|f| f.id == *feature_id) {
                push_unique_label(&mut acc.target_labels, feature_target_label(doc, f));
            }
            acc.rows.push(ReviewDiffRow {
                label: feature_display_name(doc, *feature_id),
                value: if *suppressed {
                    "Active → Suppressed".to_owned()
                } else {
                    "Suppressed → Active".to_owned()
                },
                is_delta: true,
            });
        }
        PatchOp::SetFeatureBody { feature_id, body } => {
            acc.touches_geometry = true;
            let old_body = doc
                .features()
                .into_iter()
                .find(|f| f.id == *feature_id)
                .and_then(|f| f.body)
                .map_or_else(
                    || "Unassigned".to_owned(),
                    |bid| body_display_name(doc, bid),
                );
            let new_body = body.map_or_else(
                || "Unassigned".to_owned(),
                |bid| body_display_name(doc, bid),
            );
            acc.rows.push(ReviewDiffRow {
                label: format!("{} body", feature_display_name(doc, *feature_id)),
                value: format_value_delta(Some(&old_body), &new_body),
                is_delta: old_body != new_body,
            });
        }
        PatchOp::MoveFeatureBefore { feature_id, before } => {
            acc.touches_geometry = true;
            let target = before.map_or_else(
                || "End of history".to_owned(),
                |bid| format!("Before {}", feature_display_name(doc, bid)),
            );
            acc.rows.push(ReviewDiffRow {
                label: feature_display_name(doc, *feature_id),
                value: target,
                is_delta: true,
            });
        }
        PatchOp::SetHeaderUnits(unit) => {
            acc.touches_geometry = true;
            let old = doc.header().units.to_string();
            let new = unit.to_string();
            acc.rows.push(ReviewDiffRow {
                label: "Document units".to_owned(),
                value: format_value_delta(Some(&old), &new),
                is_delta: old != new,
            });
        }
        PatchOp::SetLifecycle(lc) => {
            let old = doc.header().lifecycle.to_string();
            let new = lc.to_string();
            acc.rows.push(ReviewDiffRow {
                label: "Lifecycle".to_owned(),
                value: format_value_delta(Some(&old), &new),
                is_delta: old != new,
            });
        }
        PatchOp::SetActiveConfig(cid_opt) => {
            acc.touches_geometry = true;
            let old_cfg = doc
                .header()
                .active_config
                .map(|cid| config_display_name(doc, cid));
            let new_cfg =
                cid_opt.map_or_else(|| "Default".to_owned(), |cid| config_display_name(doc, cid));
            acc.rows.push(ReviewDiffRow {
                label: "Configuration".to_owned(),
                value: format_value_delta(old_cfg.as_deref(), &new_cfg),
                is_delta: old_cfg.as_deref() != Some(new_cfg.as_str()),
            });
        }
        PatchOp::UpsertConfig(cfg) => {
            let old_cfg = doc.configs().into_iter().find(|c| c.id == cfg.id);
            let mut added_detail = false;
            let old_mat = old_cfg.and_then(|c| c.material.as_deref());
            if old_mat != cfg.material.as_deref() {
                acc.touches_material = true;
                let new_mat = cfg.material.as_deref().unwrap_or("None");
                acc.rows.push(ReviewDiffRow {
                    label: "Material".to_owned(),
                    value: format_value_delta(old_mat, new_mat),
                    is_delta: true,
                });
                added_detail = true;
            }
            for (k, v) in &cfg.param_overrides {
                let old_v = old_cfg.and_then(|c| c.param_overrides.get(k).map(String::as_str));
                if old_v != Some(v.as_str()) {
                    acc.touches_geometry = true;
                    acc.rows.push(ReviewDiffRow {
                        label: format!("{} · {k}", cfg.name),
                        value: format_value_delta(old_v, v),
                        is_delta: true,
                    });
                    added_detail = true;
                }
            }
            for (fid, sup) in &cfg.suppress_overrides {
                let old_s = old_cfg.and_then(|c| c.suppress_overrides.get(fid).copied());
                if old_s != Some(*sup) {
                    acc.touches_geometry = true;
                    acc.rows.push(ReviewDiffRow {
                        label: format!("{} · {}", cfg.name, feature_display_name(doc, *fid)),
                        value: if *sup {
                            "Active → Suppressed".to_owned()
                        } else {
                            "Suppressed → Active".to_owned()
                        },
                        is_delta: true,
                    });
                    added_detail = true;
                }
            }
            if !added_detail {
                acc.touches_geometry = true;
                acc.rows.push(ReviewDiffRow {
                    label: "Configuration".to_owned(),
                    value: format_value_delta(old_cfg.map(|c| c.name.as_str()), &cfg.name),
                    is_delta: true,
                });
            }
        }
        PatchOp::RemoveConfig(cid) => {
            acc.touches_geometry = true;
            acc.rows.push(ReviewDiffRow {
                label: "Configuration".to_owned(),
                value: format!("− {}", config_display_name(doc, *cid)),
                is_delta: true,
            });
        }
        PatchOp::UpsertBody { id, name } => {
            let old = doc
                .bodies()
                .into_iter()
                .find(|b| b.id == *id)
                .map(|b| b.name.as_str());
            acc.rows.push(ReviewDiffRow {
                label: format!("Body #{}", id.0),
                value: format_value_delta(old, name),
                is_delta: old != Some(name.as_str()),
            });
        }
        PatchOp::RemoveBody(id) => {
            acc.touches_geometry = true;
            acc.hints_removal = true;
            acc.rows.push(ReviewDiffRow {
                label: body_display_name(doc, *id),
                value: "− Removed".to_owned(),
                is_delta: true,
            });
        }
        PatchOp::SetRollbackCursor(fid_opt) => {
            acc.touches_geometry = true;
            let old_rb = doc
                .header()
                .rollback
                .map(|fid| feature_display_name(doc, fid));
            let new_rb = fid_opt.map_or_else(
                || "End of history".to_owned(),
                |fid| feature_display_name(doc, fid),
            );
            acc.rows.push(ReviewDiffRow {
                label: "Rollback cursor".to_owned(),
                value: format_value_delta(old_rb.as_deref(), &new_rb),
                is_delta: true,
            });
        }
    }
}

fn build_inline_review_snapshot(
    app: &StudioState,
    pending: &CopilotPendingPatch,
) -> InlineReviewSnapshot {
    let doc = &app.history.doc;
    let current_doc_hash = doc.content_hash().to_hex();
    let revision_conflict = pending.revision_conflict
        || (!pending.expected_doc_hash.is_empty() && current_doc_hash != pending.expected_doc_hash);

    let mut touched_feature_ids: Vec<FeatureId> = Vec::new();
    for op in &pending.patch.ops {
        if let PatchOp::UpdateFeatureParam { feature_id, .. } = op
            && !touched_feature_ids.contains(feature_id)
        {
            touched_feature_ids.push(*feature_id);
        }
    }
    let multi_feature_param_edits = touched_feature_ids.len() > 1;

    let mut acc = PatchDiffAccumulator {
        target_labels: Vec::new(),
        rows: Vec::new(),
        touches_geometry: false,
        touches_material: false,
        hints_removal: false,
    };

    for op in &pending.patch.ops {
        collect_patch_op_diffs(doc, op, multi_feature_param_edits, &mut acc);
    }

    if pending.volume_delta_mm3.is_finite() && pending.volume_delta_mm3.abs() > 1e-4 {
        acc.rows.push(ReviewDiffRow {
            label: "Volume Δ".to_owned(),
            value: format!("{:+.1} mm³", pending.volume_delta_mm3),
            is_delta: false,
        });
    }
    if pending.mass_delta_g.is_finite() && pending.mass_delta_g.abs() > 1e-4 {
        acc.rows.push(ReviewDiffRow {
            label: "Mass Δ".to_owned(),
            value: format!("{:+.2} g", pending.mass_delta_g),
            is_delta: false,
        });
    }
    let dfm = pending.dfm_delta.trim();
    if !dfm.is_empty() {
        acc.rows.push(ReviewDiffRow {
            label: "DFM".to_owned(),
            value: dfm.to_owned(),
            is_delta: false,
        });
    }
    let sf = pending.sf_delta.trim();
    if !sf.is_empty() {
        acc.rows.push(ReviewDiffRow {
            label: "Safety SF".to_owned(),
            value: sf.to_owned(),
            is_delta: sf.contains('→') || sf.contains("->"),
        });
    }

    let title_trimmed = pending.title.trim();
    let target_label = if acc.target_labels.is_empty() {
        title_trimmed.to_owned()
    } else {
        let joined = acc.target_labels.join(", ");
        if title_trimmed.is_empty() || title_trimmed.eq_ignore_ascii_case("Review proposed change")
        {
            joined
        } else if acc
            .target_labels
            .iter()
            .any(|label| title_trimmed.contains(label.as_str()))
        {
            title_trimmed.to_owned()
        } else {
            format!("{joined} · {title_trimmed}")
        }
    };

    let summary_trimmed = pending.summary.trim();
    let summary = if summary_trimmed.is_empty() || summary_trimmed == target_label {
        String::new()
    } else {
        summary_trimmed.to_owned()
    };

    let geometry_legend = if acc.touches_material {
        Some(if acc.touches_geometry {
            "Material and geometry updated".to_owned()
        } else {
            "Material assignment updated".to_owned()
        })
    } else if pending.volume_delta_mm3 < -1e-4 {
        Some("Additional material removed".to_owned())
    } else if pending.volume_delta_mm3 > 1e-4 {
        Some("Additional material added".to_owned())
    } else if acc.touches_geometry {
        Some(if acc.hints_removal {
            "Material removal previewed in viewport".to_owned()
        } else {
            "Geometry changes highlighted in viewport".to_owned()
        })
    } else {
        None
    };

    let affected_outputs = build_affected_outputs_summary(app, &pending.patch);

    InlineReviewSnapshot {
        target_label,
        summary,
        rows: acc.rows,
        geometry_legend,
        affected_outputs,
        revision_conflict,
    }
}

fn format_affected_outputs_sentence(items: &[&str]) -> String {
    match items {
        [] => "No generated mesh or drawing outputs yet.".to_owned(),
        [only] => format!("{} requires an update.", capitalize_first(only)),
        [first, second] => format!(
            "{} and {second} require an update.",
            capitalize_first(first)
        ),
        [first, middle @ .., last] => {
            let head = capitalize_first(first);
            if middle.is_empty() {
                format!("{head} and {last} require an update.")
            } else {
                format!(
                    "{head}, {}, and {last} require an update.",
                    middle.join(", ")
                )
            }
        }
    }
}

pub(crate) fn build_affected_outputs_summary(app: &StudioState, patch: &CstPatch) -> String {
    let has_mesh =
        app.sim_setup.last_fea_mesh.is_some() || !app.sim_mesh_wireframe_lines.is_empty();
    let has_sim_result = app.sim_setup.last_fea_result.is_some()
        || app.sim_setup.min_fos.is_some()
        || app.sim_setup.thermal_max_temp_c.is_some()
        || app.sim_setup.buckling_load_factor.is_some()
        || !app.sim_setup.modal_frequencies_hz.is_empty();
    let has_drawing = app.scene.drawing_sheet.is_some()
        || app.paper_sheets.iter().any(|s| s.cached_render.is_some());
    let has_cam = app.cam.program.is_some();
    let has_motion = app.motion.result.is_some();
    let has_print = app.print_preflight.report.is_some();

    if !patch.ops.is_empty() {
        let only_lifecycle = patch
            .ops
            .iter()
            .all(|op| matches!(op, PatchOp::SetLifecycle(_)));
        if only_lifecycle {
            return "No geometry or simulation outputs affected.".to_owned();
        }
        let only_renames = patch
            .ops
            .iter()
            .all(|op| matches!(op, PatchOp::RenameFeature { .. }));
        if only_renames {
            return if has_drawing {
                "Drawing requires an update.".to_owned()
            } else {
                "No geometry or mesh outputs affected.".to_owned()
            };
        }
    }

    let mut items: Vec<&'static str> = Vec::new();
    if has_mesh {
        items.push("mesh");
    }
    if has_sim_result {
        items.push("simulation");
    }
    if has_drawing {
        items.push("drawing");
    }
    if has_cam {
        items.push("toolpath");
    }
    if has_motion {
        items.push("motion");
    }
    if has_print {
        items.push("print check");
    }
    format_affected_outputs_sentence(&items)
}

#[cfg(test)]
mod tests {
    use calibr::model::{
        ConfigId, Configuration, CstDocument, CstPatch, FeatureDecl, FeatureId, LifecycleState,
        PatchOp,
    };

    use super::{
        build_affected_outputs_summary, build_inline_review_snapshot, format_value_delta,
        friendly_tool_label, mask_api_key_write_only,
    };
    use crate::document::upsert_param_patch;
    use crate::error::AppError;
    use crate::state::{CopilotPendingPatch, StudioState};

    #[test]
    fn mask_api_key_write_only_reveals_only_last_four_chars() {
        assert_eq!(
            mask_api_key_write_only("ol_cloud_demo_masked_sM5P", false),
            "••••••••••••sM5P"
        );
        assert_eq!(mask_api_key_write_only("abcd", false), "••••••••••••");
        assert_eq!(mask_api_key_write_only("", false), "(not set)");
        assert_eq!(mask_api_key_write_only("   ", true), "•••••••••••• (env)");
    }

    #[test]
    fn friendly_tool_label_maps_capabilities_and_workers_cleanly() {
        assert_eq!(
            friendly_tool_label("calibr.doc.apply_cst"),
            "Updating 3D model"
        );
        assert_eq!(
            friendly_tool_label("run_tool:calibr.param.set"),
            "Updating 3D model"
        );
        assert_eq!(
            friendly_tool_label("calibr.material.assign"),
            "Assigning material"
        );
        assert_eq!(
            friendly_tool_label("calibr.sim.fea"),
            "Running strength check"
        );
        assert_eq!(
            friendly_tool_label("calibr.drawing.generate"),
            "Generating 2D drawing"
        );
        assert_eq!(
            friendly_tool_label("calibr.cam.generate"),
            "Generating CNC toolpath"
        );
        assert_eq!(
            friendly_tool_label("calibr.io.export"),
            "Exporting 3D files"
        );
        assert_eq!(
            friendly_tool_label("calibr.io.import"),
            "Importing CAD file"
        );
        assert_eq!(
            friendly_tool_label("calibr.view.camera"),
            "Adjusted camera view"
        );
        assert_eq!(friendly_tool_label("read_state"), "Checking project");
        assert_eq!(
            friendly_tool_label("calibr.hygiene.audit"),
            "Checking printability"
        );
        assert_eq!(
            friendly_tool_label("Worker: Analyst & Mfg · Single objective only..."),
            "Working on task"
        );
    }

    #[test]
    fn format_value_delta_shares_matching_units_and_marks_additions() {
        assert_eq!(format_value_delta(Some("20 mm"), "24 mm"), "20 → 24 mm");
        assert_eq!(format_value_delta(Some("16"), "18 mm"), "16 → 18 mm");
        assert_eq!(format_value_delta(Some("20 mm"), "2 cm"), "20 mm → 2 cm");
        assert_eq!(format_value_delta(Some("40 mm"), "40 mm"), "40 mm");
        assert_eq!(format_value_delta(None, "18 mm"), "+ 18 mm");
    }

    #[test]
    fn inline_review_snapshot_extracts_feature_diff_legend_and_conflict() -> Result<(), AppError> {
        let mut state = StudioState::blank();
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "body 1 \"Bracket\"\n",
            "feature 1 sketch \"Sketch 3\" body=1\n",
            "feature 2 cut \"Cut 1\" body=1 deps=1 {\n",
            "    slot_width = 20 mm\n",
            "    centre_x = 40 mm\n",
            "}\n",
        );
        let doc = CstDocument::parse(src)?;
        state.history.replace_document_undoable(doc, "Load test");
        let expected_hash = state.history.doc.content_hash().to_hex();

        let pending = CopilotPendingPatch {
            title: "Widen slot".to_owned(),
            summary: "Widen the slot to 24 mm".to_owned(),
            patch: CstPatch::single(PatchOp::UpdateFeatureParam {
                feature_id: FeatureId(2),
                key: "slot_width".to_owned(),
                value: Some("24 mm".to_owned()),
            }),
            volume_delta_mm3: -420.0,
            mass_delta_g: -1.13,
            dfm_delta: String::new(),
            sf_delta: String::new(),
            doc_revision: state.scene_revision,
            expected_doc_hash: expected_hash,
            revision_conflict: false,
        };

        let snap = build_inline_review_snapshot(&state, &pending);
        assert!(snap.target_label.contains("Cut 1 / Sketch 3"));
        assert!(!snap.revision_conflict);
        assert_eq!(
            snap.geometry_legend.as_deref(),
            Some("Additional material removed")
        );
        assert!(
            snap.rows
                .iter()
                .any(|r| r.label == "slot_width" && r.value == "20 → 24 mm" && r.is_delta)
        );

        // Mutating the document invalidates expected_doc_hash immediately.
        state
            .history
            .apply_patch(upsert_param_patch("extra", "5 mm"), "Edit")?;
        let stale_snap = build_inline_review_snapshot(&state, &pending);
        assert!(stale_snap.revision_conflict);

        // Material configuration override emits material legend and row.
        let mut cfg = Configuration::new(ConfigId(1), "Standard");
        cfg.material = Some("Titanium 6Al-4V".to_owned());
        let mat_pending = CopilotPendingPatch {
            title: "Assign Titanium".to_owned(),
            summary: String::new(),
            patch: CstPatch::single(PatchOp::UpsertConfig(Box::new(cfg))),
            volume_delta_mm3: 0.0,
            mass_delta_g: 0.0,
            dfm_delta: String::new(),
            sf_delta: String::new(),
            doc_revision: state.scene_revision,
            expected_doc_hash: String::new(),
            revision_conflict: false,
        };
        let mat_snap = build_inline_review_snapshot(&state, &mat_pending);
        assert_eq!(
            mat_snap.geometry_legend.as_deref(),
            Some("Material assignment updated")
        );
        assert!(
            mat_snap
                .rows
                .iter()
                .any(|r| r.label == "Material" && r.value == "+ Titanium 6Al-4V" && r.is_delta)
        );

        // InsertFeature negative-kind hint sets removal legend even with zero volume delta.
        let cut_decl = FeatureDecl::new(FeatureId(9), "hole", "Vent Hole");
        let insert_pending = CopilotPendingPatch {
            title: "Add vent hole".to_owned(),
            summary: String::new(),
            patch: CstPatch::single(PatchOp::InsertFeature {
                before: None,
                feature: Box::new(cut_decl),
            }),
            volume_delta_mm3: 0.0,
            mass_delta_g: 0.0,
            dfm_delta: String::new(),
            sf_delta: String::new(),
            doc_revision: state.scene_revision,
            expected_doc_hash: String::new(),
            revision_conflict: false,
        };
        let insert_snap = build_inline_review_snapshot(&state, &insert_pending);
        assert_eq!(
            insert_snap.geometry_legend.as_deref(),
            Some("Material removal previewed in viewport")
        );
        Ok(())
    }

    #[test]
    fn affected_outputs_summary_tracks_mesh_and_drawing_presence() -> Result<(), AppError> {
        let mut state = StudioState::default();
        let _ = state.evaluate_and_sync_scene()?;
        let geom_patch = upsert_param_patch("height", "20 mm");

        assert_eq!(
            build_affected_outputs_summary(&state, &geom_patch),
            "No generated mesh or drawing outputs yet."
        );

        state.sim_mesh_wireframe_lines.push(([0.0; 3], [1.0; 3]));
        assert_eq!(
            build_affected_outputs_summary(&state, &geom_patch),
            "Mesh requires an update."
        );

        let _ = state.rebuild_drawing_sheet(false, true, true)?;
        assert_eq!(
            build_affected_outputs_summary(&state, &geom_patch),
            "Mesh and drawing require an update."
        );

        let lifecycle_patch = CstPatch::single(PatchOp::SetLifecycle(LifecycleState::InReview));
        assert_eq!(
            build_affected_outputs_summary(&state, &lifecycle_patch),
            "No geometry or simulation outputs affected."
        );
        Ok(())
    }
}
