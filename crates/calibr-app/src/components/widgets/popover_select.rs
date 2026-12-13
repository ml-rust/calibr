//! Custom Blitz [`PopoverSelect`] dropdown primitive anchored into [`super::ShellOverlayPortal`].

use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use dioxus_native::prelude::dioxus_html::input_data::keyboard_types::{
    Key as KbKey, NamedKey as KbNamedKey,
};
use dioxus_native::prelude::*;
use dioxus_native::winit::window::Window;

use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::components::widgets::portal::{OverlayPortalState, SelectOption};
use crate::state::StudioState;

const FALLBACK_ANCHOR_RECT: [f32; 4] = [12.0, 42.0, 180.0, 26.0];

/// Snapshot of a mounted [`PopoverSelect`] trigger used to sync declarative `StudioState::open_popover_id`.
#[derive(Clone)]
pub struct PopoverDescriptor {
    /// Ordered selectable options rendered inside [`super::ShellOverlayPortal`].
    pub options: Vec<SelectOption>,
    /// Currently active option value.
    pub selected: String,
    /// Optional minimum/preferred popover width in logical CSS pixels.
    pub preferred_width: Option<f32>,
    /// Whether the popover renders a live filter input.
    pub searchable: bool,
    /// Disables opening the popover when `true`.
    pub disabled: bool,
    /// Selection callback invoked with the chosen `SelectOption::value`.
    pub on_select: EventHandler<String>,
}

/// Registry of currently mounted [`PopoverSelect`] descriptors keyed by semantic ID.
#[derive(Clone, Copy)]
pub struct PopoverRegistry {
    /// Semantic ID -> latest [`PopoverDescriptor`] map.
    pub entries: CopyValue<BTreeMap<String, PopoverDescriptor>>,
}

fn cached_trigger_rect(state: &Signal<StudioState>, id: &str) -> Option<[f32; 4]> {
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

/// Props for [`PopoverSelect`].
#[derive(Props, Clone, PartialEq)]
pub struct PopoverSelectProps {
    /// Stable semantic ID registered on the trigger button and used as the portal key.
    pub id: String,
    /// Optional prefix or descriptive label shown before the selected option.
    pub label: String,
    /// Ordered selectable options rendered inside [`super::ShellOverlayPortal`].
    pub options: Vec<SelectOption>,
    /// Currently active option value.
    pub selected: String,
    /// Callback invoked with the newly selected `SelectOption::value`.
    pub on_select: EventHandler<String>,
    /// Optional placeholder shown when `selected` matches no option.
    #[props(default)]
    pub placeholder: String,
    /// Disables opening the popover when `true`.
    #[props(default)]
    pub disabled: bool,
    /// Uses compact trigger sizing suitable for toolbars and top bars.
    #[props(default)]
    pub compact: bool,
    /// Optional minimum/preferred popover width in logical CSS pixels.
    #[props(default)]
    pub preferred_width: Option<f32>,
    /// Renders a live case-insensitive search/filter input at the top of the popover when `true`.
    #[props(default)]
    pub searchable: bool,
}

/// Custom Blitz dropdown trigger that opens an option list inside [`super::ShellOverlayPortal`].
#[component]
pub fn PopoverSelect(props: PopoverSelectProps) -> Element {
    let state = use_context::<Signal<StudioState>>();
    let mut portal = use_context::<Signal<OverlayPortalState>>();
    let mounted_nodes = use_context::<LiveMountedNodes>();
    let mut popover_registry = try_consume_context::<PopoverRegistry>();
    let mut trigger_mounted = use_signal(|| None::<Rc<MountedData>>);

    let id = props.id.clone();
    if let Some(ref mut registry) = popover_registry {
        registry.entries.write().insert(
            id.clone(),
            PopoverDescriptor {
                options: props.options.clone(),
                selected: props.selected.clone(),
                preferred_width: props.preferred_width,
                searchable: props.searchable,
                disabled: props.disabled,
                on_select: props.on_select,
            },
        );
    }

    let is_open = portal.read().is_open_for(&id)
        || state.read().open_popover_id.as_deref() == Some(id.as_str());
    let has_window = try_consume_context::<Arc<dyn Window>>().is_some();

    let selected_label = props
        .options
        .iter()
        .find(|opt| opt.value == props.selected)
        .map(|opt| opt.label.clone())
        .unwrap_or_else(|| {
            if props.selected.is_empty() {
                if props.placeholder.is_empty() {
                    props.label.clone()
                } else {
                    props.placeholder.clone()
                }
            } else {
                props.selected.clone()
            }
        });

    let show_prefix = !props.label.is_empty() && props.label != selected_label;
    let mut trigger_cls = String::from("popover-select-trigger");
    if props.compact {
        trigger_cls.push_str(" compact");
    }
    if is_open {
        trigger_cls.push_str(" open");
    }

    let open_or_toggle = {
        let id = id.clone();
        let options = props.options.clone();
        let selected = props.selected.clone();
        let preferred_width = props.preferred_width;
        let searchable = props.searchable;
        let on_select = props.on_select;
        let disabled = props.disabled;
        move || {
            if disabled {
                return;
            }
            if portal.read().is_open_for(&id) {
                portal.write().close();
                return;
            }
            let initial_rect = cached_trigger_rect(&state, &id).unwrap_or(FALLBACK_ANCHOR_RECT);
            portal.write().open_select(
                id.clone(),
                initial_rect,
                options.clone(),
                selected.clone(),
                preferred_width,
                searchable,
                Some(on_select),
            );
            if let Some(handle) = trigger_mounted.peek().clone() {
                let target_id = id.clone();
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
                                .update_anchor_rect_if_active(&target_id, measured);
                        }
                    }
                });
            }
        }
    };

    let id_for_mount = id.clone();
    let id_for_key = id.clone();
    let mut open_on_click = open_or_toggle.clone();
    let mut open_on_key = open_or_toggle;

    rsx! {
        button {
            id: "{id}",
            class: "{trigger_cls}",
            tabindex: "0",
            disabled: props.disabled,
            onmounted: move |evt| {
                let data = evt.data();
                trigger_mounted.set(Some(data.clone()));
                register_mounted_node(mounted_nodes, state, id_for_mount.clone(), data);
            },
            onclick: move |_| {
                open_on_click();
            },
            onkeydown: move |evt: KeyboardEvent| {
                if props.disabled || has_window {
                    return;
                }
                let currently_open = portal.read().is_open_for(&id_for_key);
                match evt.key() {
                    KbKey::Named(KbNamedKey::ArrowDown) => {
                        evt.prevent_default();
                        if currently_open {
                            portal.write().move_highlight(1);
                        } else {
                            open_on_key();
                        }
                    }
                    KbKey::Named(KbNamedKey::ArrowUp) if currently_open => {
                        evt.prevent_default();
                        portal.write().move_highlight(-1);
                    }
                    KbKey::Named(KbNamedKey::Enter) => {
                        evt.prevent_default();
                        if currently_open {
                            if let Some((val, Some(cb))) = portal.write().take_selection(None) {
                                cb.call(val);
                            }
                        } else {
                            open_on_key();
                        }
                    }
                    KbKey::Named(KbNamedKey::Escape) if currently_open => {
                        evt.prevent_default();
                        portal.write().close();
                    }
                    _ => {}
                }
            },
            if show_prefix {
                span { class: "popover-select-prefix", "{props.label}" }
            }
            span { class: "popover-select-value", "{selected_label}" }
            span { class: "popover-select-caret", "▾" }
        }
    }
}
