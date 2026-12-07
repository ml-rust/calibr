//! Built-in AI-native Copilot drawer with `@mention` context chips, deterministic engineering
//! Playbooks Library, and 3D ghost-diff `dry_run` Approve / Discard cards.

use dioxus_native::prelude::*;

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::state::{CopilotPlaybookKind, CopilotTab, StudioState};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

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

/// Toggleable right-side AI-native Copilot drawer.
#[component]
pub fn CopilotDrawer() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();

    let copilot = state.read().copilot.clone();
    if !copilot.open {
        return rsx! {};
    }

    rsx! {
        aside { class: "copilot-drawer",
            div { class: "inspector-header",
                div { style: "display: flex; flex-direction: row; align-items: center; gap: 6px;",
                    CadIconSvg { icon: CadIcon::Search, size: 13 }
                    span { class: "inspector-title", "Copilot" }
                }
                button {
                    class: "icon-btn",
                    title: "Close Copilot",
                    onclick: move |_| {
                        state.write().copilot.open = false;
                    },
                    "×"
                }
            }

            div { class: "copilot-tabs",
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
            }

            if let Some(pending) = copilot.pending_patch {
                div { class: "copilot-diff-card",
                    div { class: "copilot-diff-title", "Ghost Diff Preview: {pending.title}" }
                    div { class: "copilot-diff-sub", "{pending.summary}" }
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
                    div { style: "display: flex; flex-direction: row; justify-content: flex-end; gap: 6px; margin-top: 6px;",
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
                            class: "primary-btn",
                            onclick: move |_| {
                                let mut app = state.write();
                                if let Err(err) = app.copilot_approve_pending_patch() {
                                    app.toast = Some((true, format!("{err}")));
                                }
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Approve"
                        }
                    }
                }
            }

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
                                }
                                sync_bridge(&bridge.read(), &app);
                            },
                            div { class: "playbook-title", "{pb.title()}" }
                            div { class: "playbook-sub", "{pb.subtitle()}" }
                        }
                    }
                }
            } else {
                div { class: "copilot-mentions",
                    for chip in MENTION_CHIPS {
                        button {
                            key: "mention-{chip}",
                            class: "mention-chip",
                            onclick: move |_| {
                                state.write().copilot_insert_mention(chip);
                            },
                            "{chip}"
                        }
                    }
                }

                div { class: "copilot-scroll",
                    if copilot.messages.is_empty() {
                        div { class: "copilot-empty",
                            "Use @mentions or run a Playbook for deterministic CAD review, DFM/FEA fixes, and 3D ghost-diff previews."
                        }
                    } else {
                        for (idx, msg) in copilot.messages.iter().enumerate() {
                            div {
                                key: "cmsg-{idx}",
                                class: if msg.is_user {
                                    "copilot-msg user"
                                } else {
                                    "copilot-msg assistant"
                                },
                                "{msg.text}"
                            }
                        }
                    }
                }

                div { class: "copilot-input-bar",
                    input {
                        class: "field-input",
                        r#type: "text",
                        placeholder: "Ask Copilot (@dfm, @fea, @sketch)...",
                        value: "{copilot.prompt_input}",
                        oninput: move |evt: FormEvent| {
                            state.write().copilot.prompt_input = evt.value();
                        },
                    }
                    button {
                        class: "primary-btn",
                        onclick: move |_| {
                            let mut app = state.write();
                            let prompt = app.copilot.prompt_input.clone();
                            if let Err(err) = app.copilot_submit_prompt(&prompt) {
                                app.toast = Some((true, format!("{err}")));
                            }
                            sync_bridge(&bridge.read(), &app);
                        },
                        "Run"
                    }
                }
            }
        }
    }
}
