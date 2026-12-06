//! Root Calibr Studio Dioxus Native shell (`RootApp` + props-driven `StudioRoot` + headless-safe `GlobalShortcutsHost`).

use std::sync::Arc;

use calibr::view::ThemeMode;
use dioxus_native::prelude::*;
use dioxus_native::winit::event::{ElementState, WindowEvent};
use dioxus_native::winit::keyboard::{Key, ModifiersState, NamedKey};
use dioxus_native::winit::window::Window;

use crate::components::inspector::Inspector;
use crate::components::sidebar::Sidebar;
use crate::components::status_bar::StatusBar;
use crate::components::tool_strip::ToolStrip;
use crate::components::top_bar::TopBar;
use crate::components::viewport::Viewport;
use crate::scenes::default_launch_state;
use crate::state::{InitialStudioState, StudioState, WorkspaceMode};
use crate::viewport_bridge::{SharedViewportBridge, new_shared_bridge, sync_bridge};

const TOKENS_CSS: &str = include_str!("../../assets/tokens.css");
const LAYOUT_CSS: &str = include_str!("../../assets/layout.css");
const THEME_CSS: &str = include_str!("../../assets/theme.css");

/// Props for [`StudioRoot`], enabling deterministic headless screenshot capture from any [`StudioState`].
#[derive(Props, Clone, PartialEq)]
pub struct StudioRootProps {
    /// Initial declarative studio state to mount.
    pub initial_state: InitialStudioState,
}

/// Zero-argument desktop launcher root component for `dioxus_native::launch_cfg`.
#[component]
pub fn RootApp() -> Element {
    let initial = use_hook(|| InitialStudioState(Arc::new(default_launch_state())));
    rsx! {
        StudioRoot { initial_state: initial }
    }
}

/// Props-driven Calibr Studio workbench root shell.
#[component]
pub fn StudioRoot(props: StudioRootProps) -> Element {
    let initial_state = props.initial_state.0.clone();

    let state = use_context_provider(|| Signal::new((*initial_state).clone()));
    let _bridge: CopyValue<SharedViewportBridge> = use_context_provider(|| {
        let app = state.read();
        CopyValue::new(new_shared_bridge(&app))
    });

    let has_window = try_consume_context::<Arc<dyn Window>>().is_some();

    let (theme, zen_mode, left_open, right_open) = {
        let app = state.read();
        (
            app.theme,
            app.zen_mode,
            !app.zen_mode && app.left_dock_open,
            !app.zen_mode && app.inspector.is_docked(),
        )
    };

    let theme_attr = match theme {
        ThemeMode::Dark => "dark",
        ThemeMode::Light => "light",
    };

    let shell_cls = if zen_mode {
        "studio-shell zen-mode"
    } else {
        "studio-shell"
    };

    let body_cls = match (left_open, right_open) {
        (true, true) => "studio-body studio-body-3col",
        (true, false) => "studio-body studio-body-left",
        (false, true) => "studio-body studio-body-right",
        (false, false) => "studio-body studio-body-1col",
    };

    rsx! {
        style { "{TOKENS_CSS}" }
        style { "{LAYOUT_CSS}" }
        style { "{THEME_CSS}" }

        if has_window {
            GlobalShortcutsHost {}
        }

        div {
            class: "{shell_cls}",
            "data-theme": "{theme_attr}",
            TopBar {}
            if !zen_mode {
                ToolStrip {}
            }
            main { class: "{body_cls}",
                if left_open {
                    Sidebar {}
                }
                Viewport {}
                if right_open {
                    Inspector {}
                }
            }
            if !zen_mode {
                StatusBar {}
            }
        }
    }
}

/// Headless-safe global keyboard shortcut listener mounted only when a native `winit::Window` exists.
#[component]
fn GlobalShortcutsHost() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mut modifiers = use_signal(ModifiersState::empty);

    dioxus_native::use_window_event(move |event, _target| match event {
        WindowEvent::ModifiersChanged(mods) => {
            modifiers.set(mods.state());
        }
        WindowEvent::KeyboardInput {
            event: key_event, ..
        } => {
            if key_event.state != ElementState::Pressed || key_event.repeat {
                return;
            }
            let mods = *modifiers.read();
            let ctrl = mods.control_key() || mods.meta_key();

            match &key_event.logical_key {
                Key::Named(NamedKey::Escape) => {
                    let mut app = state.write();
                    app.dismiss_overlays();
                    sync_bridge(&bridge.read(), &app);
                }
                Key::Character(ch) if ctrl && ch.eq_ignore_ascii_case("k") => {
                    state.write().toggle_command_palette();
                }
                Key::Character(ch) if !ctrl && ch.eq_ignore_ascii_case("z") => {
                    let mut app = state.write();
                    app.toggle_zen_mode();
                    sync_bridge(&bridge.read(), &app);
                }
                Key::Character(ch) if !ctrl && ch.len() == 1 => {
                    if let Some(byte) = ch.bytes().next()
                        && (b'1'..=b'7').contains(&byte)
                        && let Some(mode) = WorkspaceMode::from_digit(byte - b'0')
                    {
                        state.write().set_workspace(mode);
                    }
                }
                _ => {}
            }
        }
        _ => {}
    });

    rsx! {}
}
