//! Row 2 Context-Sensitive CAD Tool Strip (`36 px`) with inline 18px SVG icons and flyout carets.

use dioxus_native::prelude::*;

use crate::components::icons::{CadIcon, CadIconSvg};
use crate::state::{InspectorPanel, StudioState, WorkspaceMode};

#[derive(Clone, Copy)]
struct ToolSpec {
    icon: CadIcon,
    label: &'static str,
    flyout: bool,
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
                    icon: CadIcon::Inspect,
                    label: "Von Mises",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Check,
                    label: "Factor of Safety",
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
    let (workspace, active_tool) = {
        let app = state.read();
        (app.workspace, app.active_tool)
    };

    let groups = tools_for_workspace(workspace);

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
                                if tool.icon == CadIcon::Export {
                                    app.inspector = InspectorPanel::ExportModal {
                                        active_format: "STEP AP242".to_string(),
                                        unit: app.unit_label.clone(),
                                        lod_fine: true,
                                        tri_count: app
                                            .scene
                                            .bodies
                                            .values()
                                            .map(|b| b.mesh.welded_triangles.len())
                                            .sum(),
                                        face_count: app
                                            .scene
                                            .bodies
                                            .values()
                                            .map(|b| {
                                                b.mesh
                                                    .triangle_faces
                                                    .iter()
                                                    .copied()
                                                    .collect::<std::collections::BTreeSet<_>>()
                                                    .len()
                                            })
                                            .sum(),
                                        est_bytes: 48_120,
                                    };
                                    app.active_tool = Some(tool.icon);
                                } else if app.active_tool == Some(tool.icon) {
                                    app.active_tool = None;
                                } else {
                                    app.active_tool = Some(tool.icon);
                                }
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
