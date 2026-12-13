//! Full-overlay Start / Home Hub & Interactive Onboarding component.

use std::path::{Path, PathBuf};

use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::components::icons::{BrandMark, CadIcon, CadIconSvg};
use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::components::viewport::dispatch_open_file;
use crate::state::{
    FilePromptMode, FilePromptState, StudioState, WorkspaceMode, start_hub_samples,
    start_hub_tutorials,
};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

/// Full-overlay Start Hub displayed when `StudioState::show_start_hub` is `true`.
#[component]
pub fn StartHub() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mounted_nodes = use_context::<LiveMountedNodes>();

    let (wal_available, wal_count, recent_files, active_tutorial) = {
        let app = state.read();
        (
            app.wal_recovery_available || !app.history.wal_recovery_patches.is_empty(),
            app.history.wal_recovery_patches.len(),
            app.recent_files.clone(),
            app.active_tutorial.clone(),
        )
    };

    let samples = start_hub_samples();
    let tutorials = start_hub_tutorials();

    let new_doc_cards: [(
        &'static str,
        &'static str,
        &'static str,
        CadIcon,
        WorkspaceMode,
    ); 6] = [
        (
            "part",
            "Part",
            "Parametric B-Rep solid",
            CadIcon::Part,
            WorkspaceMode::Part,
        ),
        (
            "assembly",
            "Assembly",
            "Multi-part mate solver",
            CadIcon::Assembly,
            WorkspaceMode::Assembly,
        ),
        (
            "drawing",
            "Drawing",
            "2D HLR & GD&T sheets",
            CadIcon::Drawing,
            WorkspaceMode::Drawing,
        ),
        (
            "sheetmetal",
            "Sheet Metal",
            "Flanges & flat patterns",
            CadIcon::SheetMetal,
            WorkspaceMode::SheetMetal,
        ),
        (
            "surface",
            "Surface",
            "NURBS loft, trim & knit",
            CadIcon::Layers,
            WorkspaceMode::Surface,
        ),
        (
            "mesh",
            "Mesh / Scan",
            "STL/3MF repair & B-Rep fit",
            CadIcon::Cube,
            WorkspaceMode::Inspect,
        ),
    ];

    rsx! {
        div { class: "start-hub-overlay",
            div { class: "start-hub-shell",
                header { class: "start-hub-topbar",
                    div { class: "start-hub-brand",
                        BrandMark { size: 22 }
                        div { class: "start-hub-brand-text",
                            span { class: "start-hub-title", "Calibr Studio" }
                            span { class: "start-hub-subtitle", "Pure-Rust Parametric B-Rep CAD Workbench" }
                        }
                    }
                    div { class: "start-hub-topbar-actions",
                        button {
                            class: "primary-btn",
                            onclick: move |_| {
                                let mut app = state.write();
                                let _ = app.dispatch_human_action(&StudioAction::HubDismiss);
                                sync_bridge(&bridge.read(), &app);
                            },
                            "Continue to Workspace"
                        }
                    }
                }

                if wal_available {
                    div { class: "start-hub-wal",
                        div { class: "start-hub-wal-copy",
                            CadIconSvg { icon: CadIcon::Warning, size: 15 }
                            span {
                                if wal_count > 0 {
                                    "Crash recovery available: {wal_count} uncommitted WAL edits found in ModelStore."
                                } else {
                                    "Crash recovery available: uncommitted WAL session edits detected."
                                }
                            }
                        }
                        div { class: "start-hub-wal-actions",
                            button {
                                class: "primary-btn",
                                onclick: move |_| {
                                    let mut app = state.write();
                                    if let Err(err) = app.apply_wal_recovery() {
                                        app.toast = Some((true, format!("Recovery failed: {err}")));
                                    } else {
                                        app.dismiss_start_hub();
                                    }
                                    sync_bridge(&bridge.read(), &app);
                                },
                                "Recover"
                            }
                            button {
                                class: "secondary-btn",
                                onclick: move |_| {
                                    state.write().discard_wal_recovery();
                                },
                                "Discard"
                            }
                        }
                    }
                }

                div { class: "start-hub-scroll",
                    // Section 1: New Document
                    section { class: "start-hub-section",
                        div { class: "start-hub-section-header",
                            span { class: "start-hub-section-title", "New Document" }
                            span { class: "start-hub-section-meta", "6 templates" }
                        }
                        div { class: "start-hub-grid-new",
                            for (slug, title, subtitle, icon, mode) in new_doc_cards {
                                button {
                                    key: "new-{slug}",
                                    id: "hub.new.{slug}",
                                    class: "start-hub-card",
                                    onmounted: move |evt| {
                                        register_mounted_node(
                                            mounted_nodes,
                                            state,
                                            format!("hub.new.{slug}"),
                                            evt.data(),
                                        );
                                    },
                                    onclick: move |_| {
                                        let mut app = state.write();
                                        let _ = app.dispatch_human_action(&StudioAction::DocNew {
                                            workspace: mode.label().to_owned(),
                                        });
                                        sync_bridge(&bridge.read(), &app);
                                    },
                                    div { class: "start-hub-card-icon",
                                        CadIconSvg { icon, size: 18 }
                                    }
                                    span { class: "start-hub-card-title", "{title}" }
                                    span { class: "start-hub-card-sub", "{subtitle}" }
                                }
                            }
                        }
                    }

                    // Section 2: Curated Samples
                    section { class: "start-hub-section",
                        div { class: "start-hub-section-header",
                            span { class: "start-hub-section-title", "Curated Samples" }
                            span { class: "start-hub-section-meta", "1-click live CST evaluation" }
                        }
                        div { class: "start-hub-grid-samples",
                            for sample in samples {
                                {
                                    let sample_id = sample.id;
                                    rsx! {
                                        button {
                                            key: "sample-{sample.id}",
                                            id: "hub.sample.{sample.id}",
                                            class: "start-hub-sample-card",
                                            onmounted: move |evt| {
                                                register_mounted_node(
                                                    mounted_nodes,
                                                    state,
                                                    format!("hub.sample.{sample_id}"),
                                                    evt.data(),
                                                );
                                            },
                                            onclick: move |_| {
                                                let mut app = state.write();
                                                if let Err(err) = app.dispatch_human_action(
                                                    &StudioAction::DocOpenSample {
                                                        sample_id: sample_id.to_owned(),
                                                    },
                                                ) {
                                                    app.toast = Some((
                                                        true,
                                                        format!("Sample load failed: {err}"),
                                                    ));
                                                }
                                                sync_bridge(&bridge.read(), &app);
                                            },
                                            div { class: "start-hub-sample-head",
                                                span { class: "start-hub-badge", "{sample.category}" }
                                                span { class: "start-hub-open-hint", "Open →" }
                                            }
                                            span { class: "start-hub-card-title", "{sample.title}" }
                                            span { class: "start-hub-card-sub", "{sample.subtitle}" }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Section 3: Interactive Tutorials + Recent Files
                    div { class: "start-hub-grid-bottom",
                        section { class: "start-hub-section",
                            div { class: "start-hub-section-header",
                                span { class: "start-hub-section-title", "Interactive Tutorials" }
                                span { class: "start-hub-section-meta", "Guided CST lessons" }
                            }
                            div { class: "start-hub-tutorial-list",
                                for tut in tutorials {
                                    {
                                        let tut_id = tut.id.clone();
                                        let tut_id_mount = tut_id.clone();
                                        let tut_id_click = tut_id.clone();
                                        let total = tut.steps.len();
                                        let is_active = active_tutorial
                                            .as_ref()
                                            .is_some_and(|active| active.id == tut.id);
                                        let badge_text = if let Some(ref active) = active_tutorial
                                            && active.id == tut.id
                                        {
                                            format!("Step {}/{}", active.current_step + 1, active.steps.len())
                                        } else {
                                            format!("{total} steps")
                                        };
                                        let step_preview = if let Some(ref active) = active_tutorial
                                            && active.id == tut.id
                                        {
                                            active
                                                .current_step_ref()
                                                .map(|s| s.narration.clone())
                                                .unwrap_or_default()
                                        } else {
                                            tut.steps
                                                .first()
                                                .map(|s| s.narration.clone())
                                                .unwrap_or_default()
                                        };
                                        rsx! {
                                            div {
                                                key: "tut-{tut.id}",
                                                class: if is_active {
                                                    "start-hub-tutorial-card active"
                                                } else {
                                                    "start-hub-tutorial-card"
                                                },
                                                div { class: "start-hub-tutorial-head",
                                                    span { class: "start-hub-card-title", "{tut.title}" }
                                                    span { class: "start-hub-progress-badge", "{badge_text}" }
                                                }
                                                span { class: "start-hub-card-sub", "{step_preview}" }
                                                div { class: "start-hub-tutorial-actions",
                                                    button {
                                                        id: "hub.tutorial.{tut.id}",
                                                        class: "secondary-btn",
                                                        onmounted: move |evt| {
                                                            register_mounted_node(
                                                                mounted_nodes,
                                                                state,
                                                                format!("hub.tutorial.{tut_id_mount}"),
                                                                evt.data(),
                                                            );
                                                        },
                                                        onclick: move |_| {
                                                            let mut app = state.write();
                                                            if is_active {
                                                                let _ = app.dispatch_human_action(
                                                                    &StudioAction::TutorialAdvance,
                                                                );
                                                            } else {
                                                                let _ = app.dispatch_human_action(
                                                                    &StudioAction::TutorialStart {
                                                                        tutorial_id: tut_id_click.clone(),
                                                                    },
                                                                );
                                                            }
                                                            sync_bridge(&bridge.read(), &app);
                                                        },
                                                        if is_active { "Next Step" } else { "Start Lesson" }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        section { class: "start-hub-section",
                            div { class: "start-hub-section-header",
                                span { class: "start-hub-section-title", "Recent Files" }
                                span { class: "start-hub-section-meta", "{recent_files.len()} items" }
                            }
                            div { class: "start-hub-recent-list",
                                if recent_files.is_empty() {
                                    div { class: "start-hub-empty",
                                        "No recent files yet. Open a curated sample or press Ctrl+O to load a .calibr or STEP model."
                                    }
                                } else {
                                    for entry in recent_files {
                                        {
                                            let entry_clone = entry.clone();
                                            rsx! {
                                                button {
                                                    key: "recent-{entry}",
                                                    class: "start-hub-recent-row",
                                                    onclick: move |_| {
                                                        let pending_file = {
                                                            let mut app = state.write();
                                                            let stem = entry_clone
                                                                .strip_suffix(".calibr")
                                                                .unwrap_or(&entry_clone);
                                                            let next_file = if app.open_sample(stem).is_err() {
                                                                let p = Path::new(&entry_clone);
                                                                if p.is_file() {
                                                                    Some(PathBuf::from(p))
                                                                } else {
                                                                    app.dismiss_start_hub();
                                                                    app.file_prompt = Some(FilePromptState {
                                                                        mode: FilePromptMode::Open,
                                                                        path_input: entry_clone.clone(),
                                                                    });
                                                                    None
                                                                }
                                                            } else {
                                                                None
                                                            };
                                                            sync_bridge(&bridge.read(), &app);
                                                            next_file
                                                        };
                                                        if let Some(path) = pending_file {
                                                            dispatch_open_file(state, bridge, path, true, "");
                                                        }
                                                    },
                                                    CadIconSvg { icon: CadIcon::Folder, size: 13 }
                                                    span { class: "start-hub-recent-name", "{entry}" }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
