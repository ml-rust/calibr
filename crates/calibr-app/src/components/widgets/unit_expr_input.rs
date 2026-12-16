//! Class A [`UnitExprInput`] primitive (inset expression box + focus ring + trailing unit badge).

use dioxus_native::prelude::dioxus_html::input_data::keyboard_types::{
    Key as KbKey, NamedKey as KbNamedKey,
};
use dioxus_native::prelude::*;

use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::state::StudioState;

/// Props for [`UnitExprInput`].
#[derive(Props, Clone, PartialEq)]
pub struct UnitExprInputProps {
    /// Optional semantic DOM identifier registered with `LiveMountedNodes`.
    #[props(default)]
    pub id: Option<String>,
    /// Row field label rendered beside the inset input box.
    pub label: String,
    /// Current formatted value or expression string.
    pub value: String,
    /// Trailing unit badge text (`"mm"`, `"deg"`, `"N"`, `"MPa"`, `"GPa"`, `"ratio"`).
    #[props(default)]
    pub unit: String,
    /// Optional external focus ring override.
    #[props(default)]
    pub focused: bool,
    /// Disables editing when `true`.
    #[props(default)]
    pub disabled: bool,
    /// Optional wrapper row CSS class (defaults to `"field-row"`).
    #[props(default)]
    pub wrapper_class: Option<String>,
    /// Optional input placeholder string.
    #[props(default)]
    pub placeholder: Option<String>,
    /// Optional focus callback.
    #[props(default)]
    pub on_focus: Option<EventHandler<()>>,
    /// Optional blur callback.
    #[props(default)]
    pub on_blur: Option<EventHandler<()>>,
    /// Optional keydown callback.
    #[props(default)]
    pub on_key_down: Option<EventHandler<KeyboardEvent>>,
    /// Optional live-typing handler invoked on `oninput`.
    #[props(default)]
    pub on_input: Option<EventHandler<String>>,
    /// Optional commit handler invoked on `onchange` or blur when dirty.
    #[props(default)]
    pub on_commit: Option<EventHandler<String>>,
    /// Commits dirty draft text on `onblur` and `onchange` when `true` (default `true`).
    #[props(default = true)]
    pub commit_on_blur: bool,
}

/// Class A inset editable box (`.unit-expr-wrap` + `.field-input` + trailing `.unit-badge`).
#[component]
pub fn UnitExprInput(props: UnitExprInputProps) -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let mounted_nodes = use_context::<LiveMountedNodes>();
    let mut is_focused = use_signal(|| false);
    let mut draft = use_signal(|| None::<String>);
    let mut frozen_key_val = use_signal(|| None::<String>);

    let display_val = draft
        .read()
        .as_ref()
        .cloned()
        .unwrap_or_else(|| props.value.clone());
    let id_prefix = props.id.as_deref().unwrap_or("ue");
    let input_sync_val = frozen_key_val
        .read()
        .as_ref()
        .cloned()
        .unwrap_or_else(|| props.value.clone());
    let _input_key = format!("{id_prefix}-{input_sync_val}");
    let val_on_focus = props.value.clone();
    let state_focused = props
        .id
        .as_deref()
        .is_some_and(|id| state.read().focused_semantic_id.as_deref() == Some(id));
    let is_active_focus = *is_focused.read() || props.focused || state_focused;
    let show_virtual_caret = state_focused && !*is_focused.read();
    let wrap_cls = if is_active_focus {
        "unit-expr-wrap focused"
    } else {
        "unit-expr-wrap"
    };
    let row_cls = props.wrapper_class.as_deref().unwrap_or("field-row");
    let id_mount = props.id.clone();
    let on_focus = props.on_focus;
    let on_blur = props.on_blur;
    let on_key_down = props.on_key_down;
    let on_input = props.on_input;
    let on_commit = props.on_commit;

    rsx! {
        div { class: "{row_cls}",
            span { class: "field-label", "{props.label}" }
            div { class: "{wrap_cls}",
                input {
                    key: "{_input_key}",
                    id: props.id.clone(),
                    class: "field-input",
                    r#type: "text",
                    disabled: props.disabled,
                    placeholder: props.placeholder.clone(),
                    value: "{display_val}",
                    onmounted: move |evt| {
                        if let Some(ref node_id) = id_mount {
                            register_mounted_node(
                                mounted_nodes,
                                state,
                                node_id.clone(),
                                evt.data(),
                            );
                        }
                    },
                    onfocus: move |_| {
                        is_focused.set(true);
                        frozen_key_val.set(Some(val_on_focus.clone()));
                        state.write().text_input_focused = true;
                        if let Some(cb) = &on_focus {
                            cb.call(());
                        }
                    },
                    onblur: move |_| {
                        is_focused.set(false);
                        frozen_key_val.set(None);
                        state.write().text_input_focused = false;
                        if props.commit_on_blur
                            && let Some(val) = draft.write().take()
                            && let Some(cb) = &on_commit
                        {
                            cb.call(val);
                        }
                        if let Some(cb) = &on_blur {
                            cb.call(());
                        }
                    },
                    oninput: move |evt: FormEvent| {
                        let next_val = evt.value();
                        if props.commit_on_blur && on_commit.is_some() {
                            draft.set(Some(next_val.clone()));
                        }
                        if let Some(cb) = &on_input {
                            cb.call(next_val);
                        }
                    },
                    onchange: move |evt: FormEvent| {
                        let next_val = evt.value();
                        draft.set(None);
                        if !*is_focused.read() {
                            frozen_key_val.set(None);
                        }
                        if props.commit_on_blur
                            && let Some(cb) = &on_commit
                        {
                            cb.call(next_val);
                        }
                    },
                    onkeydown: move |evt: KeyboardEvent| {
                        let key = evt.key();
                        if let Some(cb) = &on_key_down {
                            cb.call(evt);
                        } else if props.commit_on_blur
                            && key == KbKey::Named(KbNamedKey::Enter)
                            && let Some(val) = draft.write().take()
                            && let Some(cb) = &on_commit
                        {
                            if !*is_focused.read() {
                                frozen_key_val.set(None);
                            }
                            cb.call(val);
                        }
                    },
                }
                if show_virtual_caret {
                    span { class: "unit-expr-caret" }
                }
                if !props.unit.is_empty() {
                    span { class: "unit-badge", "{props.unit}" }
                }
            }
        }
    }
}
