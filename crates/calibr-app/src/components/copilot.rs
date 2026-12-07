//! Floating, draggable, resizable, closable, and detachable AI-native **Assistant** panel
//! with `Chat`, `Playbooks`, and `Settings` tabs, non-blocking BYOK AXP streaming, and
//! 3D ghost-diff `dry_run` Approve / Re-preview / Discard cards.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use calibr::view::ThemeMode;
use dioxus_native::prelude::dioxus_html::input_data::keyboard_types::{Key as KbKey, NamedKey};
use dioxus_native::prelude::*;
use dioxus_native::winit::window::Window;

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::state::{
    ConnectionStatus, CopilotMessage, CopilotPlaybookKind, CopilotTab, PopupDragMode,
    PopupDragState, StudioState, ToolTraceEntry,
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

    rsx! {
        style { "{TOKENS_CSS}" }
        style { "{LAYOUT_CSS}" }
        style { "{THEME_CSS}" }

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

    let (
        copilot,
        selection_label,
        active_body_label,
        active_item_label,
        has_active_sketch,
        detached_endpoint,
        dragging_item,
    ) = {
        let app = state.read();
        let body_label = app
            .bodies
            .first()
            .map_or_else(|| "Body 1".to_owned(), |b| b.label.clone());
        (
            app.copilot.clone(),
            app.selection_label.clone(),
            body_label,
            app.assistant_active_item_label(),
            app.active_sketch.is_some(),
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
        dispatch_assistant_turn(state, active_cancel, prompt);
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

            // Title bar (drag handle in floating mode, Dock button in detached mode)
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
                    CadIconSvg { icon: CadIcon::Search, size: 13 }
                    span { class: "inspector-title", "Assistant" }
                    if props.detached && detached_endpoint.is_some() {
                        span { class: "assistant-status-pill is-ok", "Linked" }
                    }
                }
                div { class: "assistant-title-actions",
                    if props.detached {
                        button {
                            class: "assistant-hdr-btn",
                            title: "Dock Assistant back into main window",
                            onmousedown: move |evt| evt.stop_propagation(),
                            onclick: move |_| -> () {
                                if let Some(win) = try_consume_context::<Arc<dyn Window>>() {
                                    win.set_visible(false);
                                }
                                std::process::exit(0);
                            },
                            "Dock"
                        }
                    } else {
                        button {
                            class: "assistant-hdr-btn",
                            title: "Detach Assistant to native OS window",
                            onmousedown: move |evt| evt.stop_propagation(),
                            onclick: move |_| {
                                #[cfg(not(target_arch = "wasm32"))]
                                {
                                    let mut app = state.write();
                                    if let Err(err) = app.assistant_detach_window() {
                                        app.toast = Some((true, format!("Detach failed: {err}")));
                                    }
                                }
                            },
                            "Detach"
                        }
                        button {
                            class: "icon-btn",
                            title: "Close Assistant (Esc)",
                            onmousedown: move |evt| evt.stop_propagation(),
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

            // 3 compact tabs: Chat / Playbooks / Settings
            div { class: "assistant-tabs",
                button {
                    class: if copilot.active_tab == CopilotTab::Chat {
                        "mode-chip active"
                    } else {
                        "mode-chip"
                    },
                    onclick: move |_| {
                        state.write().copilot.active_tab = CopilotTab::Chat;
                    },
                    "Chat"
                }
                button {
                    class: if copilot.active_tab == CopilotTab::Playbooks {
                        "mode-chip active"
                    } else {
                        "mode-chip"
                    },
                    onclick: move |_| {
                        state.write().copilot.active_tab = CopilotTab::Playbooks;
                    },
                    "Playbooks"
                }
                button {
                    class: if copilot.active_tab == CopilotTab::Settings {
                        "mode-chip active"
                    } else {
                        "mode-chip"
                    },
                    onclick: move |_| {
                        state.write().copilot.active_tab = CopilotTab::Settings;
                    },
                    "Settings"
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
                                        r#type: "text",
                                        placeholder: "Paste API key...",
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
                                            app.copilot.api_key_revealed = false;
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
                                div { class: "assistant-key-box",
                                    span { class: "assistant-key-value mono",
                                        if !prof.api_key.trim().is_empty() {
                                            if copilot.api_key_revealed {
                                                "{prof.api_key}"
                                            } else {
                                                "••••••••••••"
                                            }
                                        } else if key_from_env {
                                            "••••••••••••"
                                        } else {
                                            "Not set"
                                        }
                                    }
                                    div { class: "assistant-key-actions",
                                        if !prof.api_key.trim().is_empty() {
                                            button {
                                                class: "secondary-btn",
                                                onclick: move |_| {
                                                    let mut app = state.write();
                                                    app.copilot.api_key_revealed = !app.copilot.api_key_revealed;
                                                },
                                                if copilot.api_key_revealed { "Hide" } else { "Reveal" }
                                            }
                                        }
                                        button {
                                            class: "secondary-btn",
                                            onclick: move |_| {
                                                let mut app = state.write();
                                                app.copilot.api_key_editing = true;
                                                app.copilot.api_key_revealed = false;
                                                app.copilot.api_key_draft.clear();
                                            },
                                            "Replace"
                                        }
                                    }
                                }
                            }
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
                // Chat tab: live active item pill + quick context chips + New Thread
                div { class: "assistant-context-bar",
                    div { class: "assistant-context-chips",
                        span {
                            class: "assistant-active-pill",
                            title: "Live active context synced to Assistant: {selection_label}",
                            "Active: {active_item_label}"
                        }
                        button {
                            class: "mention-chip",
                            title: "Active selection: {selection_label}",
                            onclick: move |_| {
                                state.write().copilot_insert_mention("@selection");
                            },
                            "@selection"
                        }
                        button {
                            class: "mention-chip",
                            title: "Active body: {active_body_label}",
                            onclick: move |_| {
                                state.write().copilot_insert_mention("@body");
                            },
                            "@body"
                        }
                        button {
                            class: if has_active_sketch {
                                "mention-chip active"
                            } else {
                                "mention-chip"
                            },
                            title: "Active sketch context",
                            onclick: move |_| {
                                state.write().copilot_insert_mention("@sketch");
                            },
                            "@sketch"
                        }
                    }
                    button {
                        class: "assistant-hdr-btn",
                        title: "Start a new conversation thread",
                        onclick: move |_| {
                            let mut app = state.write();
                            app.assistant_new_thread();
                            sync_bridge(&bridge.read(), &app);
                        },
                        "New Thread"
                    }
                }

                // Attached sidebar drag/click @mention chips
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

                // Scrollable messages + tool trace pills + 3D ghost-diff card
                div { class: "copilot-scroll",
                    if copilot.messages.is_empty() && copilot.active_tool_traces.is_empty() {
                        div { class: "copilot-empty",
                            "Ask Assistant about the active part, insert @mentions, or run a deterministic Playbook."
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
                                    div { class: "assistant-trace-list",
                                        for (t_idx, trace) in msg.tool_traces.iter().enumerate() {
                                            button {
                                                key: "mtrace-{msg_idx}-{t_idx}",
                                                class: if !trace.done {
                                                    "assistant-tool-pill is-running"
                                                } else if trace.ok {
                                                    "assistant-tool-pill is-ok"
                                                } else {
                                                    "assistant-tool-pill is-err"
                                                },
                                                onclick: move |_| {
                                                    let mut app = state.write();
                                                    if let Some(m) = app.copilot.messages.get_mut(msg_idx)
                                                        && let Some(t) = m.tool_traces.get_mut(t_idx)
                                                    {
                                                        t.expanded = !t.expanded;
                                                    }
                                                },
                                                span { class: "mono", "{trace.tool}" }
                                                span { class: "assistant-tool-meta mono",
                                                    if !trace.done {
                                                        "Running..."
                                                    } else if trace.ok {
                                                        "Done · {trace.elapsed_ms} ms"
                                                    } else {
                                                        "Error · {trace.elapsed_ms} ms"
                                                    }
                                                }
                                            }
                                            if trace.expanded {
                                                div { class: "assistant-tool-detail mono",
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
                                div { "{msg.text}" }
                            }
                        }

                        if !copilot.active_tool_traces.is_empty() {
                            div { class: "copilot-msg assistant",
                                div { class: "assistant-trace-list",
                                    for (t_idx, trace) in copilot.active_tool_traces.iter().enumerate() {
                                        button {
                                            key: "atrace-{t_idx}",
                                            class: if !trace.done {
                                                "assistant-tool-pill is-running"
                                            } else if trace.ok {
                                                "assistant-tool-pill is-ok"
                                            } else {
                                                "assistant-tool-pill is-err"
                                            },
                                            onclick: move |_| {
                                                let mut app = state.write();
                                                if let Some(t) = app.copilot.active_tool_traces.get_mut(t_idx) {
                                                    t.expanded = !t.expanded;
                                                }
                                            },
                                            span { class: "mono", "{trace.tool}" }
                                            span { class: "assistant-tool-meta mono",
                                                if !trace.done {
                                                    "Running..."
                                                } else if trace.ok {
                                                    "Done · {trace.elapsed_ms} ms"
                                                } else {
                                                    "Error · {trace.elapsed_ms} ms"
                                                }
                                            }
                                        }
                                        if trace.expanded {
                                            div { class: "assistant-tool-detail mono",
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

                // Anchored `@` mention picker directly above input bar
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

                // Input bar
                div { class: "assistant-input-bar",
                    button {
                        class: if copilot.mention_picker_open {
                            "icon-btn active"
                        } else {
                            "icon-btn"
                        },
                        title: "Insert @context mention",
                        onclick: move |_| {
                            let mut app = state.write();
                            app.copilot.mention_picker_open = !app.copilot.mention_picker_open;
                        },
                        "@"
                    }
                    input {
                        class: "field-input",
                        r#type: "text",
                        placeholder: "Ask Assistant (@selection, @dfm, @fea)...",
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
                                    evt.prevent_default();
                                    submit_current_prompt();
                                }
                                KbKey::Named(NamedKey::ArrowUp) => {
                                    evt.prevent_default();
                                    state.write().assistant_recall_history(true);
                                }
                                KbKey::Named(NamedKey::ArrowDown) => {
                                    evt.prevent_default();
                                    state.write().assistant_recall_history(false);
                                }
                                KbKey::Named(NamedKey::Escape) => {
                                    state.write().copilot.mention_picker_open = false;
                                }
                                _ => {}
                            }
                        },
                    }
                    if copilot.is_running {
                        button {
                            class: "secondary-btn",
                            onclick: move |_| {
                                if let Some(ref flag) = *active_cancel.read() {
                                    flag.store(true, Ordering::Relaxed);
                                }
                            },
                            "Cancel"
                        }
                    } else {
                        button {
                            class: "primary-btn",
                            onclick: move |_| {
                                submit_current_prompt();
                            },
                            "Send"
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

/// Spawns a non-blocking BYOK LLM turn onto `shared_axp_tokio_rt()` and drains
/// [`calibr_axp::CopilotStreamEvent`] updates onto the Dioxus UI thread via `spawn`.
#[cfg(not(target_arch = "wasm32"))]
fn dispatch_assistant_turn(
    mut state: Signal<StudioState>,
    mut active_cancel: Signal<Option<Arc<AtomicBool>>>,
    prompt: String,
) {
    use axp_proto::EnforcementTier;
    use calibr_axp::{CalibrAxpHost, CopilotStreamEvent};

    let (doc, config, history, selection, active_sketch, drawing_sheet, context_header) = {
        let mut app = state.write();
        let history = app.build_axp_chat_history();
        let context_header = app.assistant_active_context_summary();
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
        (
            app.history.doc.clone(),
            cfg,
            history,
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
        let host = match CalibrAxpHost::new(doc, None) {
            Ok(h) => h,
            Err(err) => {
                let _ = tx.send(CopilotStreamEvent::Error(format!(
                    "AXP host init failed: {err}"
                )));
                return;
            }
        };
        host.engine().set_selection(selection).await;
        if let Some(sk) = active_sketch {
            host.engine().set_sketch("active", sk).await;
        }
        host.engine().set_drawing_sheet(drawing_sheet).await;

        let (sid, _token) = match host
            .open_ai_session(std::env::temp_dir(), EnforcementTier::DevNone, None)
            .await
        {
            Ok(pair) => pair,
            Err(err) => {
                let _ = tx.send(CopilotStreamEvent::Error(format!(
                    "AXP session failed: {err}"
                )));
                return;
            }
        };

        let _ = host
            .chat_with_byok_llm_stream(
                &sid,
                &config,
                &history,
                &contextualized_prompt,
                &worker_cancel,
                Some(&tx),
            )
            .await;
        let _ = host.close_session(&sid);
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
        let mut app = state.write();
        app.copilot.is_running = false;
        active_cancel.set(None);
    });
}

#[cfg(target_arch = "wasm32")]
fn dispatch_assistant_turn(
    mut state: Signal<StudioState>,
    _active_cancel: Signal<Option<Arc<AtomicBool>>>,
    prompt: String,
) {
    let mut app = state.write();
    if let Err(err) = app.copilot_submit_prompt(&prompt) {
        app.toast = Some((true, format!("{err}")));
    }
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
