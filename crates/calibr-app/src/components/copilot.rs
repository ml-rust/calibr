//! Floating, draggable, resizable, closable, and detachable AI-native **Assistant** panel
//! with `Chat`, `Playbooks`, and `Settings` tabs, non-blocking BYOK AXP streaming, and
//! 3D ghost-diff `dry_run` Approve / Re-preview / Discard cards.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use calibr::view::ThemeMode;
use dioxus_native::prelude::dioxus_html::input_data::keyboard_types::{Key as KbKey, NamedKey};
use dioxus_native::prelude::*;
use dioxus_native::winit::window::Window;

use crate::components::markdown::render_markdown_blocks;
use crate::state::{
    ConnectionStatus, CopilotMessage, CopilotPlaybookKind, CopilotTab, PopupDragMode,
    PopupDragState, StudioState, ToolTraceEntry, format_token_count,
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

    let font_override = crate::screenshots::font_override_css();

    rsx! {
        style { "{TOKENS_CSS}" }
        style { "{LAYOUT_CSS}" }
        style { "{THEME_CSS}" }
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
    let mut popup_drag = try_consume_context::<Signal<Option<PopupDragState>>>();
    let active_cancel: Signal<Option<Arc<AtomicBool>>> = use_signal(|| None);

    let (copilot, selection_label, active_item_label, detached_endpoint, dragging_item) = {
        let app = state.read();
        (
            app.copilot.clone(),
            app.selection_label.clone(),
            app.assistant_active_item_label(),
            app.copilot.detached_endpoint.clone(),
            app.sidebar_drag_item.clone(),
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
        dispatch_assistant_turn(state, bridge, active_cancel, prompt);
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
    let active_running_tool = copilot
        .active_tool_traces
        .iter()
        .rev()
        .find(|t| !t.done)
        .map(|t| t.tool.clone());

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
                            class: if copilot.active_tab == CopilotTab::Chat {
                                "assistant-seg-tab active"
                            } else {
                                "assistant-seg-tab"
                            },
                            onclick: move |_| {
                                state.write().copilot.active_tab = CopilotTab::Chat;
                            },
                            "Chat"
                        }
                        button {
                            class: if copilot.active_tab == CopilotTab::Playbooks {
                                "assistant-seg-tab active"
                            } else {
                                "assistant-seg-tab"
                            },
                            onclick: move |_| {
                                state.write().copilot.active_tab = CopilotTab::Playbooks;
                            },
                            "Playbooks"
                        }
                        button {
                            class: if copilot.active_tab == CopilotTab::Settings {
                                "assistant-seg-tab active"
                            } else {
                                "assistant-seg-tab"
                            },
                            onclick: move |_| {
                                state.write().copilot.active_tab = CopilotTab::Settings;
                            },
                            "Settings"
                        }
                    }
                }
                div {
                    class: "assistant-title-actions",
                    onmousedown: move |evt| evt.stop_propagation(),
                    button {
                        class: "assistant-icon-btn",
                        title: "New Thread",
                        onclick: move |_| {
                            let mut app = state.write();
                            app.assistant_new_thread();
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
                                if let Err(err) = app.copilot_run_playbook(pb) {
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
                div { class: "copilot-scroll assistant-settings-form",
                    div { class: "assistant-section-label", "Provider Profile" }
                    div { class: "assistant-profile-pills",
                        for pid in PROFILE_ORDER {
                            if let Some(prof) = copilot.settings.profiles.get(pid) {
                                button {
                                    key: "prof-{pid}",
                                    class: if active_profile_id == pid {
                                        "mode-chip active"
                                    } else {
                                        "mode-chip"
                                    },
                                    onclick: move |_| {
                                        state.write().assistant_select_profile(pid);
                                    },
                                    "{prof.label}"
                                }
                            }
                        }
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
            } else {
                // Chat tab: airy auto-scrolled thread + modern multi-line composer
                if let Some(ref note) = copilot.context_note {
                    div { class: "assistant-compact-note mono", "{note}" }
                }

                // Scrollable messages anchored to latest at bottom via flex-direction: column-reverse
                div { class: "copilot-scroll-chat",
                    div { class: "copilot-thread-inner",
                        if copilot.messages.is_empty() && copilot.active_tool_traces.is_empty() && !copilot.is_running {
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
                                        div { class: "assistant-trace-row",
                                            for (t_idx, trace) in msg.tool_traces.iter().enumerate() {
                                                {
                                                    let icon = if !trace.done {
                                                        "⟳"
                                                    } else if trace.ok {
                                                        "✓"
                                                    } else {
                                                        "✗"
                                                    };
                                                    let pill_cls = if !trace.done {
                                                        "assistant-tool-pill is-running"
                                                    } else if trace.ok {
                                                        "assistant-tool-pill is-ok"
                                                    } else {
                                                        "assistant-tool-pill is-err"
                                                    };
                                                    let tool_short = trace.tool.strip_prefix("run_tool:").unwrap_or(&trace.tool);
                                                    rsx! {
                                                        button {
                                                            key: "mtrace-{msg_idx}-{t_idx}",
                                                            class: "{pill_cls}",
                                                            onclick: move |_| {
                                                                let mut app = state.write();
                                                                if let Some(m) = app.copilot.messages.get_mut(msg_idx)
                                                                    && let Some(t) = m.tool_traces.get_mut(t_idx)
                                                                {
                                                                    t.expanded = !t.expanded;
                                                                }
                                                            },
                                                            span { "{icon}" }
                                                            span { class: "mono", "{tool_short}" }
                                                            if trace.done {
                                                                span { class: "assistant-tool-meta mono", "· {trace.elapsed_ms}ms" }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        for (t_idx, trace) in msg.tool_traces.iter().enumerate() {
                                            if trace.expanded {
                                                div {
                                                    key: "mdet-{msg_idx}-{t_idx}",
                                                    class: "assistant-tool-detail mono",
                                                    if !trace.detail.is_empty() {
                                                        div { "args: {trace.detail}" }
                                                    }
                                                    if !trace.summary.is_empty() {
                                                        div { "out: {trace.summary}" }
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

                            if !copilot.active_tool_traces.is_empty() {
                                div { class: "copilot-msg assistant",
                                    div { class: "assistant-trace-row",
                                        for (t_idx, trace) in copilot.active_tool_traces.iter().enumerate() {
                                            {
                                                let icon = if !trace.done {
                                                    "⟳"
                                                } else if trace.ok {
                                                    "✓"
                                                } else {
                                                    "✗"
                                                };
                                                let pill_cls = if !trace.done {
                                                    "assistant-tool-pill is-running"
                                                } else if trace.ok {
                                                    "assistant-tool-pill is-ok"
                                                } else {
                                                    "assistant-tool-pill is-err"
                                                };
                                                let tool_short = trace.tool.strip_prefix("run_tool:").unwrap_or(&trace.tool);
                                                rsx! {
                                                    button {
                                                        key: "atrace-{t_idx}",
                                                        class: "{pill_cls}",
                                                        onclick: move |_| {
                                                            let mut app = state.write();
                                                            if let Some(t) = app.copilot.active_tool_traces.get_mut(t_idx) {
                                                                t.expanded = !t.expanded;
                                                            }
                                                        },
                                                        span { "{icon}" }
                                                        span { class: "mono", "{tool_short}" }
                                                        if trace.done {
                                                            span { class: "assistant-tool-meta mono", "· {trace.elapsed_ms}ms" }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    for (t_idx, trace) in copilot.active_tool_traces.iter().enumerate() {
                                        if trace.expanded {
                                            div {
                                                key: "adet-{t_idx}",
                                                class: "assistant-tool-detail mono",
                                                if !trace.detail.is_empty() {
                                                    div { "args: {trace.detail}" }
                                                }
                                                if !trace.summary.is_empty() {
                                                    div { "out: {trace.summary}" }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            if copilot.is_running {
                                div { class: "assistant-thinking-row",
                                    span { class: "assistant-thinking-dots",
                                        span { class: "thinking-dot" }
                                        span { class: "thinking-dot" }
                                        span { class: "thinking-dot" }
                                    }
                                    span { class: "assistant-thinking-label",
                                        if let Some(ref tool) = active_running_tool {
                                            "Running {tool}..."
                                        } else {
                                            "Thinking..."
                                        }
                                    }
                                }
                            }
                        }

                        if let Some(pending) = copilot.pending_patch {
                            div { class: "copilot-diff-card",
                                div { class: "copilot-diff-title", "3D Ghost-Diff Preview: {pending.title}" }
                                div { class: "copilot-diff-sub", "{pending.summary}" }
                                if pending.revision_conflict {
                                    div { class: "assistant-conn-badge is-err",
                                        "Document changed since preview. Re-preview or Discard."
                                    }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "Volume Δ" }
                                    span { class: "field-value mono", "{pending.volume_delta_mm3:+.1} mm³" }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "Mass Δ" }
                                    span { class: "field-value mono", "{pending.mass_delta_g:+.2} g" }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "DFM" }
                                    span { class: "field-value", "{pending.dfm_delta}" }
                                }
                                div { class: "field-row",
                                    span { class: "field-label", "Safety SF" }
                                    span { class: "field-value", "{pending.sf_delta}" }
                                }
                                div { class: "assistant-diff-actions",
                                    button {
                                        class: "secondary-btn",
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            app.copilot_discard_pending_patch();
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                        "Discard"
                                    }
                                    button {
                                        class: "secondary-btn",
                                        onclick: move |_| {
                                            let mut app = state.write();
                                            if let Err(err) = app.copilot_repreview_pending_patch() {
                                                app.toast = Some((true, format!("{err}")));
                                            }
                                            sync_bridge(&bridge.read(), &app);
                                        },
                                        "Re-preview"
                                    }
                                    if !pending.revision_conflict {
                                        button {
                                            class: "primary-btn",
                                            onclick: move |_| {
                                                let mut app = state.write();
                                                if let Err(err) = app.copilot_approve_pending_patch() {
                                                    app.toast = Some((true, format!("{err}")));
                                                }
                                                sync_bridge(&bridge.read(), &app);
                                            },
                                            "Approve & Apply"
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
                            class: "assistant-composer-textarea",
                            rows: "3",
                            placeholder: "Ask Calibr to build, modify, analyze, or export...",
                            value: "{copilot.prompt_input}",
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
                                        class: "assistant-send-btn",
                                        title: "Send prompt (Enter)",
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
}

#[cfg(not(target_arch = "wasm32"))]
async fn ensure_persistent_runtime(
    guard: &mut Option<crate::state::PersistentAssistantRuntime>,
    doc: calibr::model::CstDocument,
    doc_cst: String,
    workspace_root: std::path::PathBuf,
) -> Result<&mut crate::state::PersistentAssistantRuntime, String> {
    use axp_proto::EnforcementTier;
    use calibr_axp::{AssistantHarness, CalibrAxpHost};

    if guard.is_none() {
        let host =
            CalibrAxpHost::new(doc, None).map_err(|err| format!("AXP host init failed: {err}"))?;
        let (session_id, _token) = host
            .open_ai_session(&workspace_root, EnforcementTier::DevNone, None)
            .await
            .map_err(|err| format!("AXP session failed: {err}"))?;
        let session_path = crate::settings::default_session_rkyv_path();
        let harness = if session_path.exists() {
            AssistantHarness::load_session_rkyv(&session_path)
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
        if rt_state.workspace_root != workspace_root {
            rt_state
                .host
                .set_workspace_root(workspace_root.clone())
                .await;
            rt_state.workspace_root = workspace_root;
        }
        if doc_cst != rt_state.last_synced_cst {
            let _ = rt_state.host.close_session(&rt_state.session_id);
            let host = CalibrAxpHost::new(doc, None)
                .map_err(|err| format!("AXP host re-sync failed: {err}"))?;
            let (session_id, _token) = host
                .open_ai_session(&rt_state.workspace_root, EnforcementTier::DevNone, None)
                .await
                .map_err(|err| format!("AXP session re-sync failed: {err}"))?;
            rt_state.host = host;
            rt_state.session_id = session_id;
            rt_state.last_synced_cst = doc_cst;
            rt_state
                .harness
                .memory
                .pinned
                .refresh_from_blackboard(&rt_state.host, &rt_state.session_id);
        }
    }

    guard
        .as_mut()
        .ok_or_else(|| "Assistant runtime initialization failed".to_owned())
}

/// Spawns a non-blocking BYOK LLM turn onto `shared_axp_tokio_rt()` using the persistent
/// `CalibrAxpHost` + `AssistantHarness`, drains [`calibr_axp::CopilotStreamEvent`] updates onto
/// the Dioxus UI thread, persists `default.rkyv`, and performs bidirectional CAD sync.
#[cfg(not(target_arch = "wasm32"))]
fn dispatch_assistant_turn(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    mut active_cancel: Signal<Option<Arc<AtomicBool>>>,
    prompt: String,
) {
    use calibr_axp::CopilotStreamEvent;

    let (
        assistant_runtime,
        doc,
        doc_cst,
        workspace_root,
        config,
        selection,
        active_sketch,
        drawing_sheet,
        context_header,
    ) = {
        let mut app = state.write();
        let context_header = app.assistant_active_context_summary();
        let workspace_root = app.assistant_workspace_root();
        app.copilot.messages.push(CopilotMessage {
            is_user: true,
            text: prompt.clone(),
            tool_traces: Vec::new(),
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
        app.copilot.active_tool_traces.clear();
        let (cfg, _) = app.copilot.settings.effective_llm_config();
        let sel = app.build_axp_selection_summary();
        let sk = app.active_sketch.as_ref().map(|(s, _)| s.clone());
        let sheet = app.last_eval.as_deref().and_then(|ev| {
            crate::document::build_hlr_drawing_sheet_from_eval(ev, &app.doc_title).ok()
        });
        let doc_cst = app.history.doc.to_canonical_text();
        (
            Arc::clone(&app.assistant_runtime),
            app.history.doc.clone(),
            doc_cst,
            workspace_root,
            cfg,
            sel,
            sk,
            sheet,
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
            app.copilot.messages.push(CopilotMessage {
                is_user: false,
                text: format!("Runtime error: {err}"),
                tool_traces: Vec::new(),
            });
            active_cancel.set(None);
            return;
        }
    };

    let worker_cancel = Arc::clone(&cancel_flag);
    rt.spawn(async move {
        let mut guard = assistant_runtime.lock().await;
        let rt_state =
            match ensure_persistent_runtime(&mut guard, doc, doc_cst, workspace_root).await {
                Ok(rt_state) => rt_state,
                Err(err) => {
                    let _ = tx.send(CopilotStreamEvent::Error(err));
                    return;
                }
            };

        rt_state.host.engine().set_selection(selection).await;
        if let Some(sk) = active_sketch {
            rt_state.host.engine().set_sketch("active", sk).await;
        }
        rt_state
            .host
            .engine()
            .set_drawing_sheet(drawing_sheet)
            .await;

        let _ = rt_state
            .harness
            .chat_turn(
                &rt_state.host,
                &rt_state.session_id,
                &config,
                &contextualized_prompt,
                &worker_cancel,
                Some(&tx),
            )
            .await;

        let _ = rt_state.harness.save_session_rkyv(&rt_state.session_path);
        let budget = rt_state.harness.context_usage(&config);
        let updated_cst = rt_state.host.current_cst_source().await;
        rt_state.last_synced_cst = updated_cst.clone();
        let _ = done_tx.send(TurnCompletionSync {
            budget,
            updated_cst,
        });
    });

    dioxus_native::prelude::spawn(async move {
        while let Some(event) = rx.recv().await {
            let mut app = state.write();
            match event {
                CopilotStreamEvent::ToolStarted { tool, detail } => {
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
                    let base = format_worker_label(&worker);
                    let preview = truncate_worker_task(&task, 42);
                    let label = if preview.is_empty() {
                        base
                    } else {
                        format!("{base} · {preview}")
                    };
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
                            "Compacted {} -> {} tokens ({turns_folded} turns folded)",
                            format_token_count(before_tokens),
                            format_token_count(after_tokens),
                        )
                    } else {
                        format!(
                            "Compacted {} -> {} tokens",
                            format_token_count(before_tokens),
                            format_token_count(after_tokens),
                        )
                    };
                    app.copilot.context_note = Some(note);
                }
                CopilotStreamEvent::AssistantReply { reply, .. } => {
                    let traces = std::mem::take(&mut app.copilot.active_tool_traces);
                    app.copilot.messages.push(CopilotMessage {
                        is_user: false,
                        text: reply,
                        tool_traces: traces,
                    });
                    app.copilot.is_running = false;
                }
                CopilotStreamEvent::Error(msg) => {
                    let traces = std::mem::take(&mut app.copilot.active_tool_traces);
                    app.copilot.messages.push(CopilotMessage {
                        is_user: false,
                        text: format!("Error: {msg}"),
                        tool_traces: traces,
                    });
                    app.copilot.is_running = false;
                }
                CopilotStreamEvent::Cancelled => {
                    let traces = std::mem::take(&mut app.copilot.active_tool_traces);
                    app.copilot.messages.push(CopilotMessage {
                        is_user: false,
                        text: "Turn cancelled.".to_owned(),
                        tool_traces: traces,
                    });
                    app.copilot.is_running = false;
                }
            }
        }

        let sync = done_rx.await.ok();
        let mut app = state.write();
        if let Some(sync) = sync {
            app.copilot.update_context_budget(
                sync.budget.used_tokens,
                sync.budget.limit_tokens,
                sync.budget.compacted_count,
            );
            match app.sync_document_from_assistant_cst(&sync.updated_cst) {
                Ok(true) => {
                    sync_bridge(&bridge.read(), &app);
                }
                Ok(false) => {}
                Err(err) => {
                    app.toast = Some((true, format!("CAD sync failed: {err}")));
                }
            }
        }
        app.copilot.is_running = false;
        active_cancel.set(None);
    });
}

#[cfg(target_arch = "wasm32")]
fn dispatch_assistant_turn(
    mut state: Signal<StudioState>,
    _bridge: CopyValue<SharedViewportBridge>,
    _active_cancel: Signal<Option<Arc<AtomicBool>>>,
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
    let (assistant_runtime, doc, doc_cst, workspace_root, config) = {
        let mut app = state.write();
        if app.copilot.is_running || app.copilot.is_compacting {
            return;
        }
        app.copilot.is_compacting = true;
        let (cfg, _) = app.copilot.settings.effective_llm_config();
        let workspace_root = app.assistant_workspace_root();
        let doc_cst = app.history.doc.to_canonical_text();
        (
            Arc::clone(&app.assistant_runtime),
            app.history.doc.clone(),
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
        let mut guard = assistant_runtime.lock().await;
        let outcome = async {
            let rt_state =
                ensure_persistent_runtime(&mut guard, doc, doc_cst, workspace_root).await?;
            let report = rt_state
                .harness
                .compact_now(&config)
                .await
                .map_err(|err| err.to_string())?;
            let _ = rt_state.harness.save_session_rkyv(&rt_state.session_path);
            let budget = rt_state.harness.context_usage(&config);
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
                        "Compacted {} -> {} tokens",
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

#[cfg(test)]
mod tests {
    use super::mask_api_key_write_only;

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
}
