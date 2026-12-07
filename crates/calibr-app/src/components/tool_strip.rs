//! Row 2 Context-Sensitive CAD Tool Strip (`36 px`) with inline 18px SVG icons and flyout carets.

use dioxus_native::prelude::*;

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::state::{StudioState, WorkspaceMode, WorkspaceProfile};
use crate::viewport_bridge::{SharedViewportBridge, sync_bridge};

/// One button descriptor inside the Row 2 context-sensitive tool strip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolSpec {
    /// Vector icon displayed inside the tool button.
    pub icon: CadIcon,
    /// Concise button label.
    pub label: &'static str,
    /// Whether a flyout dropdown caret is shown beside the label.
    pub flyout: bool,
}

const MAKER_TOOLS: &[&[ToolSpec]] = &[
    &[
        ToolSpec {
            icon: CadIcon::Extrude,
            label: "Add",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::CutExtrude,
            label: "Hole",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Fillet,
            label: "Round",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Shell,
            label: "Hollow",
            flyout: false,
        },
    ],
    &[
        ToolSpec {
            icon: CadIcon::Mirror,
            label: "Mirror",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::PatternLinear,
            label: "Array",
            flyout: true,
        },
    ],
    &[ToolSpec {
        icon: CadIcon::Export,
        label: "Export 3MF/STL",
        flyout: false,
    }],
];

const DRAFTING_2D_TOOLS: &[&[ToolSpec]] = &[
    &[
        ToolSpec {
            icon: CadIcon::Line,
            label: "Line",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Circle,
            label: "Circle",
            flyout: true,
        },
        ToolSpec {
            icon: CadIcon::Arc,
            label: "Arc",
            flyout: true,
        },
        ToolSpec {
            icon: CadIcon::Rectangle,
            label: "Rect",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Spline,
            label: "Spline",
            flyout: false,
        },
    ],
    &[
        ToolSpec {
            icon: CadIcon::Offset2d,
            label: "Offset",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Trim,
            label: "Trim",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Extend,
            label: "Extend",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Fillet2d,
            label: "Fillet",
            flyout: false,
        },
    ],
    &[
        ToolSpec {
            icon: CadIcon::Measure,
            label: "Dim",
            flyout: true,
        },
        ToolSpec {
            icon: CadIcon::Layers,
            label: "Layers",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Export,
            label: "Export DXF/SVG",
            flyout: false,
        },
    ],
];

const SIM_CAM_TOOLS: &[&[ToolSpec]] = &[
    &[
        ToolSpec {
            icon: CadIcon::Sim,
            label: "Mesh",
            flyout: true,
        },
        ToolSpec {
            icon: CadIcon::Lock,
            label: "Fixture",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::MoveFace,
            label: "Load",
            flyout: true,
        },
    ],
    &[
        ToolSpec {
            icon: CadIcon::Check,
            label: "Run FEA",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Inspect,
            label: "Von Mises",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Section,
            label: "Section",
            flyout: false,
        },
    ],
    &[
        ToolSpec {
            icon: CadIcon::Measure,
            label: "Probe",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Export,
            label: "Export",
            flyout: false,
        },
    ],
];

const VIZ_TOOLS: &[&[ToolSpec]] = &[
    &[
        ToolSpec {
            icon: CadIcon::Inspect,
            label: "Zebra",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Section,
            label: "Section",
            flyout: true,
        },
        ToolSpec {
            icon: CadIcon::Measure,
            label: "Measure",
            flyout: false,
        },
    ],
    &[
        ToolSpec {
            icon: CadIcon::Layers,
            label: "Appearances",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Export,
            label: "Export GLB",
            flyout: false,
        },
    ],
];

/// Returns the profile-filtered tool groups for `profile` and `mode`.
#[must_use]
pub fn tools_for_profile_and_workspace(
    profile: WorkspaceProfile,
    mode: WorkspaceMode,
) -> &'static [&'static [ToolSpec]] {
    match profile {
        WorkspaceProfile::Mcad => tools_for_workspace(mode),
        WorkspaceProfile::Maker => MAKER_TOOLS,
        WorkspaceProfile::Drafting2d => DRAFTING_2D_TOOLS,
        WorkspaceProfile::SimCam => SIM_CAM_TOOLS,
        WorkspaceProfile::Viz => VIZ_TOOLS,
    }
}

/// Returns flat ordered tool labels visible in [`ToolStrip`] for `profile` and `mode`.
#[must_use]
pub fn visible_tool_labels(profile: WorkspaceProfile, mode: WorkspaceMode) -> Vec<&'static str> {
    tools_for_profile_and_workspace(profile, mode)
        .iter()
        .flat_map(|group| group.iter().map(|spec| spec.label))
        .collect()
}

fn tools_for_workspace(mode: WorkspaceMode) -> &'static [&'static [ToolSpec]] {
    match mode {
        WorkspaceMode::Part => &[
            &[
                ToolSpec {
                    icon: CadIcon::Extrude,
                    label: "Extrude",
                    flyout: true,
                },
                ToolSpec {
                    icon: CadIcon::CutExtrude,
                    label: "Cut",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Revolve,
                    label: "Revolve",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Hole,
                    label: "Hole",
                    flyout: true,
                },
            ],
            &[
                ToolSpec {
                    icon: CadIcon::Fillet,
                    label: "Fillet",
                    flyout: true,
                },
                ToolSpec {
                    icon: CadIcon::Chamfer,
                    label: "Chamfer",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Shell,
                    label: "Shell",
                    flyout: false,
                },
            ],
            &[
                ToolSpec {
                    icon: CadIcon::PatternLinear,
                    label: "Pattern",
                    flyout: true,
                },
                ToolSpec {
                    icon: CadIcon::Mirror,
                    label: "Mirror",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::OffsetFace,
                    label: "Direct Edit",
                    flyout: true,
                },
            ],
            &[
                ToolSpec {
                    icon: CadIcon::Heal,
                    label: "STEP",
                    flyout: true,
                },
                ToolSpec {
                    icon: CadIcon::Export,
                    label: "Export",
                    flyout: false,
                },
            ],
        ],
        WorkspaceMode::Sketch => &[
            &[
                ToolSpec {
                    icon: CadIcon::Line,
                    label: "Line",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Arc,
                    label: "Arc",
                    flyout: true,
                },
                ToolSpec {
                    icon: CadIcon::Circle,
                    label: "Circle",
                    flyout: true,
                },
                ToolSpec {
                    icon: CadIcon::Rectangle,
                    label: "Rect",
                    flyout: true,
                },
                ToolSpec {
                    icon: CadIcon::Spline,
                    label: "Spline",
                    flyout: false,
                },
            ],
            &[
                ToolSpec {
                    icon: CadIcon::Trim,
                    label: "Trim",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Extend,
                    label: "Extend",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Offset2d,
                    label: "Offset",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Fillet2d,
                    label: "Fillet",
                    flyout: false,
                },
            ],
            &[
                ToolSpec {
                    icon: CadIcon::Constraint,
                    label: "Constraint",
                    flyout: true,
                },
                ToolSpec {
                    icon: CadIcon::Measure,
                    label: "Dimension",
                    flyout: false,
                },
            ],
        ],
        WorkspaceMode::Assembly => &[
            &[
                ToolSpec {
                    icon: CadIcon::Assembly,
                    label: "Insert Part",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Constraint,
                    label: "Mate",
                    flyout: true,
                },
                ToolSpec {
                    icon: CadIcon::PatternLinear,
                    label: "Pattern",
                    flyout: true,
                },
            ],
            &[
                ToolSpec {
                    icon: CadIcon::Measure,
                    label: "Interference",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Section,
                    label: "Section",
                    flyout: false,
                },
            ],
        ],
        WorkspaceMode::Drawing => &[
            &[
                ToolSpec {
                    icon: CadIcon::Drawing,
                    label: "Base View",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Section,
                    label: "Section View",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Measure,
                    label: "Dimension",
                    flyout: true,
                },
            ],
            &[ToolSpec {
                icon: CadIcon::Export,
                label: "Export DXF/SVG",
                flyout: false,
            }],
        ],
        WorkspaceMode::SheetMetal => &[
            &[
                ToolSpec {
                    icon: CadIcon::SheetMetal,
                    label: "Base Flange",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Fillet,
                    label: "Edge Flange",
                    flyout: true,
                },
                ToolSpec {
                    icon: CadIcon::CutExtrude,
                    label: "Cutout",
                    flyout: false,
                },
            ],
            &[
                ToolSpec {
                    icon: CadIcon::Layers,
                    label: "Flat Pattern",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Export,
                    label: "Export DXF",
                    flyout: false,
                },
            ],
        ],
        WorkspaceMode::Sim => &[
            &[
                ToolSpec {
                    icon: CadIcon::Sim,
                    label: "Mesh",
                    flyout: true,
                },
                ToolSpec {
                    icon: CadIcon::Lock,
                    label: "Fixture",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::MoveFace,
                    label: "Load",
                    flyout: true,
                },
            ],
            &[
                ToolSpec {
                    icon: CadIcon::Check,
                    label: "Run FEA",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Inspect,
                    label: "Von Mises",
                    flyout: false,
                },
            ],
        ],
        WorkspaceMode::Inspect => &[
            &[
                ToolSpec {
                    icon: CadIcon::Measure,
                    label: "Measure",
                    flyout: true,
                },
                ToolSpec {
                    icon: CadIcon::Section,
                    label: "Section",
                    flyout: true,
                },
                ToolSpec {
                    icon: CadIcon::Inspect,
                    label: "Zebra",
                    flyout: false,
                },
            ],
            &[
                ToolSpec {
                    icon: CadIcon::Heal,
                    label: "STEP Heal",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Diff,
                    label: "CST Diff",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Check,
                    label: "Manifold Check",
                    flyout: false,
                },
            ],
        ],
    }
}

/// Context-sensitive Row 2 tool strip (`36 px`).
#[component]
pub fn ToolStrip() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let (workspace, active_profile, active_tool) = {
        let app = state.read();
        (app.workspace, app.active_profile, app.active_tool)
    };

    let groups = tools_for_profile_and_workspace(active_profile, workspace);

    rsx! {
        div { class: "tool-strip",
            for (g_idx, group) in groups.iter().enumerate() {
                if g_idx > 0 {
                    div { class: "tool-divider" }
                }
                div { class: "tool-group",
                    for tool in *group {
                        button {
                            key: "{tool.label}",
                            class: if active_tool == Some(tool.icon) {
                                "tool-btn active"
                            } else {
                                "tool-btn"
                            },
                            onclick: move |_| {
                                let mut app = state.write();
                                let res: Option<Result<(), crate::error::AppError>> = match tool.label
                                {
                                    "Run FEA" | "Von Mises"
                                        if app.workspace == WorkspaceMode::Sim
                                            || app.active_profile == WorkspaceProfile::SimCam =>
                                    {
                                        app.active_tool = Some(tool.icon);
                                        Some(app.run_live_fea().map(|_| ()))
                                    }
                                    "Extrude" | "Add" => {
                                        app.active_tool = Some(tool.icon);
                                        Some(app.append_extrude_feature(false).map(|_| ()))
                                    }
                                    "Cut" => {
                                        app.active_tool = Some(tool.icon);
                                        Some(app.append_extrude_feature(true).map(|_| ()))
                                    }
                                    "Hole" => {
                                        app.active_tool = Some(tool.icon);
                                        if app.active_profile == WorkspaceProfile::Maker {
                                            Some(app.toggle_active_body_hole_role().map(|_| ()))
                                        } else {
                                            Some(app.append_hole_feature(8.0).map(|_| ()))
                                        }
                                    }
                                    "Fillet" | "Round"
                                        if app.workspace == WorkspaceMode::Part
                                            && app.active_profile != WorkspaceProfile::Drafting2d =>
                                    {
                                        app.active_tool = Some(tool.icon);
                                        Some(app.append_fillet_feature(2.0).map(|_| ()))
                                    }
                                    "Chamfer" => {
                                        app.active_tool = Some(tool.icon);
                                        Some(app.append_chamfer_feature(1.5).map(|_| ()))
                                    }
                                    _ if tool.icon == CadIcon::Export => {
                                        app.open_export_modal();
                                        app.active_tool = Some(tool.icon);
                                        None
                                    }
                                    _ => {
                                        if app.active_tool == Some(tool.icon) {
                                            app.active_tool = None;
                                        } else {
                                            app.active_tool = Some(tool.icon);
                                        }
                                        None
                                    }
                                };
                                if let Some(Err(err)) = res {
                                    app.toast = Some((true, format!("{err}")));
                                }
                                sync_bridge(&bridge.read(), &app);
                            },
                            CadIconSvg { icon: tool.icon, size: 17 }
                            span { "{tool.label}" }
                            if tool.flyout {
                                span { class: "tool-caret", "▾" }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::{tools_for_profile_and_workspace, visible_tool_labels};
    use crate::state::{WorkspaceMode, WorkspaceProfile};

    #[test]
    fn switching_workspace_profile_filters_tool_strip_across_all_five_profiles() {
        let mut seen_sets: BTreeSet<Vec<&'static str>> = BTreeSet::new();

        for profile in WorkspaceProfile::ALL {
            let labels = visible_tool_labels(profile, WorkspaceMode::Part);
            assert!(
                !labels.is_empty(),
                "profile {profile:?} must expose at least one tool"
            );
            assert!(
                labels.len() <= 12,
                "profile {profile:?} tool strip must stay compact, got {} tools",
                labels.len()
            );
            seen_sets.insert(labels);
        }

        assert_eq!(
            seen_sets.len(),
            5,
            "all 5 profiles must produce distinct filtered tool strips"
        );

        let maker = visible_tool_labels(WorkspaceProfile::Maker, WorkspaceMode::Part);
        assert!(maker.contains(&"Add"));
        assert!(maker.contains(&"Hole"));
        assert!(!maker.contains(&"Von Mises"));

        let draft = visible_tool_labels(WorkspaceProfile::Drafting2d, WorkspaceMode::Part);
        assert!(draft.contains(&"Line"));
        assert!(draft.contains(&"Offset"));
        assert!(draft.contains(&"Trim"));
        assert!(!draft.contains(&"Extrude"));

        let sim = visible_tool_labels(WorkspaceProfile::SimCam, WorkspaceMode::Part);
        assert!(sim.contains(&"Mesh"));
        assert!(sim.contains(&"Fixture"));
        assert!(sim.contains(&"Von Mises"));

        let viz = visible_tool_labels(WorkspaceProfile::Viz, WorkspaceMode::Part);
        assert!(viz.contains(&"Zebra"));
        assert!(viz.contains(&"Appearances"));
        assert!(
            tools_for_profile_and_workspace(WorkspaceProfile::Mcad, WorkspaceMode::Sketch).len()
                >= 3
        );
    }
}
