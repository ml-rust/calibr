//! Row 2 Context-Sensitive CAD Tool Strip (`64 px`) with `20 px` icon-over-label buttons and flyout carets.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use calibr::view::FeaPlotMode;
use calibr_axp::StudioAction;
use dioxus_native::prelude::*;

use crate::automation::ui_semantic_slug;
use crate::components::icons::{CadIcon, CadIconSvg};
use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::components::widgets::{
    OverlayPortalState, PopoverDescriptor, PopoverRegistry, SelectOption,
};
use crate::state::{
    FeatureBuilderKind, SimCollectorTarget, StudioState, WorkspaceMode, WorkspaceProfile,
};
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

const DIRECT_TOOLS: &[&[ToolSpec]] = &[
    &[
        ToolSpec {
            icon: CadIcon::Extrude,
            label: "Extrude",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Fillet,
            label: "Bevel",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Chamfer,
            label: "Chamfer",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::OffsetFace,
            label: "Offset",
            flyout: false,
        },
    ],
    &[
        ToolSpec {
            icon: CadIcon::CutExtrude,
            label: "Boolean",
            flyout: true,
        },
        ToolSpec {
            icon: CadIcon::Trim,
            label: "Knife",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::MoveFace,
            label: "Replace Face",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::DeleteFace,
            label: "Delete + Heal",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::MoveFace,
            label: "Draft",
            flyout: false,
        },
    ],
];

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
    &[
        ToolSpec {
            icon: CadIcon::Export,
            label: "Send to Slicer",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Export,
            label: "Export 3MF/STL",
            flyout: false,
        },
    ],
];

const MESH_TOOLS: &[&[ToolSpec]] = &[
    &[
        ToolSpec {
            icon: CadIcon::MoveFace,
            label: "Move",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Layers,
            label: "Copy",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Measure,
            label: "Scale",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Section,
            label: "Plane Cut",
            flyout: false,
        },
    ],
    &[
        ToolSpec {
            icon: CadIcon::Spline,
            label: "Smooth",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Heal,
            label: "Repair",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Trim,
            label: "Decimate",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Part,
            label: "Convert to B-Rep",
            flyout: false,
        },
    ],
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
            icon: CadIcon::Folder,
            label: "Block",
            flyout: false,
        },
        ToolSpec {
            icon: CadIcon::Diff,
            label: "XREF",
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
            label: "FEA",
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
            icon: CadIcon::Layers,
            label: "Design Study",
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
///
/// Non-`Part` workspace tabs always take precedence over non-MCAD profiles so switching to
/// `Sketch`, `Surface`, `Assembly`, `Drawing`, `SheetMetal`, `Sim`, `Inspect`, or `Render`
/// displays that workspace's dedicated tools.
#[must_use]
pub fn tools_for_profile_and_workspace(
    profile: WorkspaceProfile,
    mode: WorkspaceMode,
) -> &'static [&'static [ToolSpec]] {
    if mode != WorkspaceMode::Part {
        return tools_for_workspace(mode);
    }
    match profile {
        WorkspaceProfile::Mcad => tools_for_workspace(mode),
        WorkspaceProfile::Direct => DIRECT_TOOLS,
        WorkspaceProfile::Maker => MAKER_TOOLS,
        WorkspaceProfile::Drafting2d => DRAFTING_2D_TOOLS,
        WorkspaceProfile::SimCam => SIM_CAM_TOOLS,
        WorkspaceProfile::Viz => VIZ_TOOLS,
    }
}

/// Returns the active Row 2 tool groups for `(profile, workspace, has_mesh_bodies)`,
/// selecting mesh-repair tools when mesh bodies are present on `Part`.
#[must_use]
pub fn active_tool_groups(
    profile: WorkspaceProfile,
    workspace: WorkspaceMode,
    has_mesh_bodies: bool,
) -> &'static [&'static [ToolSpec]] {
    if has_mesh_bodies && workspace == WorkspaceMode::Part {
        MESH_TOOLS
    } else {
        tools_for_profile_and_workspace(profile, workspace)
    }
}

/// Returns `true` when `label` is a secondary Sketch tool collapsed into `tool.sketch-more`
/// on compact viewports (`<= 1599px`).
#[must_use]
pub fn is_sketch_secondary_tool(label: &str) -> bool {
    matches!(
        label,
        "Spline" | "Shapes" | "Construction" | "Convert" | "Modify" | "Region"
    )
}

/// Returns `true` when `label` is a secondary Model (`Part`) tool collapsed into
/// `tool.part-more` on compact viewports (`<= 1599px`).
#[must_use]
pub fn is_part_secondary_tool(label: &str) -> bool {
    matches!(
        label,
        "Shell" | "Pattern" | "Mirror" | "Direct Edit" | "Export"
    )
}

/// Returns `true` when the Sketch ribbon must hide draw tools and show the plane-pick prompt.
#[must_use]
pub const fn is_sketch_ribbon_gated(
    in_sketch: bool,
    pending_sketch_plane_pick: bool,
    has_active_sketch: bool,
) -> bool {
    in_sketch && (pending_sketch_plane_pick || !has_active_sketch)
}

/// Returns flat ordered tool labels visible in [`ToolStrip`] for `profile` and `mode`.
#[must_use]
pub fn visible_tool_labels(profile: WorkspaceProfile, mode: WorkspaceMode) -> Vec<&'static str> {
    tools_for_profile_and_workspace(profile, mode)
        .iter()
        .flat_map(|group| group.iter().map(|spec| spec.label))
        .collect()
}

/// Returns flat ordered tool labels visible in [`ToolStrip`] for the live `state`, hiding Sketch
/// draw tools while waiting for datum-plane or planar-face selection.
#[must_use]
pub fn visible_tool_labels_for_state(state: &StudioState) -> Vec<&'static str> {
    if is_sketch_ribbon_gated(
        state.in_sketch_session(),
        state.pending_sketch_plane_pick,
        state.active_sketch.is_some(),
    ) {
        return vec!["Cancel"];
    }
    let mut labels: Vec<&'static str> = active_tool_groups(
        state.active_profile,
        state.workspace,
        !state.mesh_bodies.is_empty(),
    )
    .iter()
    .flat_map(|group| group.iter().map(|spec| spec.label))
    .collect();
    if state.in_sketch_session() {
        labels.push("Region");
    }
    labels
}

const EXTRA_COMPAT_TOOLS: &[ToolSpec] = &[
    ToolSpec {
        icon: CadIcon::PatternLinear,
        label: "Linear Pattern",
        flyout: false,
    },
    ToolSpec {
        icon: CadIcon::PatternCircular,
        label: "Circular Pattern",
        flyout: false,
    },
    ToolSpec {
        icon: CadIcon::Heal,
        label: "STEP",
        flyout: true,
    },
    ToolSpec {
        icon: CadIcon::Slot,
        label: "Slot",
        flyout: false,
    },
    ToolSpec {
        icon: CadIcon::Polygon,
        label: "Polygon",
        flyout: false,
    },
    ToolSpec {
        icon: CadIcon::Ellipse,
        label: "Ellipse",
        flyout: false,
    },
    ToolSpec {
        icon: CadIcon::Extrude,
        label: "Region Union",
        flyout: false,
    },
    ToolSpec {
        icon: CadIcon::CutExtrude,
        label: "Region Cut",
        flyout: false,
    },
    ToolSpec {
        icon: CadIcon::Diff,
        label: "Region Intersect",
        flyout: false,
    },
];

/// Resolves a Row 2 toolbar button [`ToolSpec`] by label, prioritizing the active strip
/// for `(profile, workspace, has_mesh_bodies)` before searching all known tool descriptors.
#[must_use]
pub fn resolve_toolbar_spec(
    profile: WorkspaceProfile,
    workspace: WorkspaceMode,
    has_mesh_bodies: bool,
    label: &str,
) -> Option<ToolSpec> {
    let target = label.trim();
    if target.is_empty() {
        return None;
    }
    let active_groups = active_tool_groups(profile, workspace, has_mesh_bodies);
    if let Some(spec) = active_groups
        .iter()
        .flat_map(|g| g.iter())
        .find(|s| s.label.eq_ignore_ascii_case(target))
    {
        return Some(*spec);
    }
    if let Some(spec) = EXTRA_COMPAT_TOOLS
        .iter()
        .find(|s| s.label.eq_ignore_ascii_case(target))
    {
        return Some(*spec);
    }
    if workspace == WorkspaceMode::Sketch
        && let Some(spec) = DRAFTING_2D_TOOLS
            .iter()
            .flat_map(|g| g.iter())
            .find(|s| s.label.eq_ignore_ascii_case(target))
    {
        return Some(*spec);
    }
    for &groups in &[
        MESH_TOOLS,
        DIRECT_TOOLS,
        MAKER_TOOLS,
        DRAFTING_2D_TOOLS,
        SIM_CAM_TOOLS,
        VIZ_TOOLS,
    ] {
        if let Some(spec) = groups
            .iter()
            .flat_map(|g| g.iter())
            .find(|s| s.label.eq_ignore_ascii_case(target))
        {
            return Some(*spec);
        }
    }
    for mode in WorkspaceMode::ALL {
        if let Some(spec) = tools_for_workspace(mode)
            .iter()
            .flat_map(|g| g.iter())
            .find(|s| s.label.eq_ignore_ascii_case(target))
        {
            return Some(*spec);
        }
    }
    None
}

fn tools_for_workspace(mode: WorkspaceMode) -> &'static [&'static [ToolSpec]] {
    match mode {
        WorkspaceMode::Part => &[
            &[
                ToolSpec {
                    icon: CadIcon::Sketch,
                    label: "Create Sketch",
                    flyout: false,
                },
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
            &[ToolSpec {
                icon: CadIcon::Export,
                label: "Export",
                flyout: false,
            }],
        ],
        WorkspaceMode::Surface => &[
            &[
                ToolSpec {
                    icon: CadIcon::Spline,
                    label: "Loft Surface",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Extrude,
                    label: "Sweep Surface",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Layers,
                    label: "Boundary Fill",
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
                    icon: CadIcon::OffsetFace,
                    label: "Offset",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Heal,
                    label: "Knit to Solid",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Shell,
                    label: "Thicken",
                    flyout: false,
                },
            ],
            &[
                ToolSpec {
                    icon: CadIcon::Inspect,
                    label: "Zebra",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Measure,
                    label: "Curvature",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Spline,
                    label: "Combs",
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
                    icon: CadIcon::Rectangle,
                    label: "Rect",
                    flyout: true,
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
                    icon: CadIcon::Spline,
                    label: "Spline",
                    flyout: false,
                },
            ],
            &[
                ToolSpec {
                    icon: CadIcon::Construction,
                    label: "Construction",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::ConvertEntities,
                    label: "Convert",
                    flyout: false,
                },
            ],
            &[
                ToolSpec {
                    icon: CadIcon::Measure,
                    label: "Dimension",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Constraint,
                    label: "Constraint",
                    flyout: true,
                },
            ],
            &[
                ToolSpec {
                    icon: CadIcon::Error,
                    label: "Cancel",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Check,
                    label: "Finish Sketch",
                    flyout: false,
                },
            ],
        ],
        WorkspaceMode::Assembly => &[
            &[
                ToolSpec {
                    icon: CadIcon::Sketch,
                    label: "Create Sketch",
                    flyout: false,
                },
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
                    icon: CadIcon::Layers,
                    label: "BOM",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Measure,
                    label: "Interference",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::MoveFace,
                    label: "Explode",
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
                ToolSpec {
                    icon: CadIcon::Layers,
                    label: "Title Block",
                    flyout: false,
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
                    icon: CadIcon::Sketch,
                    label: "Create Sketch",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::SheetMetal,
                    label: "Base Flange",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Spline,
                    label: "Contour Flange",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Fillet,
                    label: "Edge Flange",
                    flyout: true,
                },
                ToolSpec {
                    icon: CadIcon::Fillet2d,
                    label: "Hem",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::OffsetFace,
                    label: "Jog",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::CutExtrude,
                    label: "Cutout",
                    flyout: false,
                },
            ],
            &[
                ToolSpec {
                    icon: CadIcon::MoveFace,
                    label: "Unfold",
                    flyout: false,
                },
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
                    label: "FEA",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Inspect,
                    label: "Von Mises",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Layers,
                    label: "Design Study",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Inspect,
                    label: "Ergonomics",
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
                ToolSpec {
                    icon: CadIcon::Sim,
                    label: "DFM",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Inspect,
                    label: "Mold Draft",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Inspect,
                    label: "Ergonomics",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Check,
                    label: "Print Check",
                    flyout: false,
                },
            ],
        ],
        WorkspaceMode::Render => &[
            &[
                ToolSpec {
                    icon: CadIcon::Sun,
                    label: "Render Studio",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Cube,
                    label: "Studio PBR",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Layers,
                    label: "Appearances",
                    flyout: false,
                },
            ],
            &[ToolSpec {
                icon: CadIcon::Export,
                label: "Export PNG",
                flyout: false,
            }],
        ],
        WorkspaceMode::Cam => &[
            &[
                ToolSpec {
                    icon: CadIcon::Part,
                    label: "CAM Setup",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Hole,
                    label: "Add Tool",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Extrude,
                    label: "Add Op",
                    flyout: false,
                },
            ],
            &[
                ToolSpec {
                    icon: CadIcon::PatternLinear,
                    label: "Generate",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Check,
                    label: "Simulate",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Layers,
                    label: "Backplot",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Cube,
                    label: "Stock",
                    flyout: false,
                },
            ],
            &[ToolSpec {
                icon: CadIcon::Export,
                label: "Post G-Code",
                flyout: false,
            }],
        ],
        WorkspaceMode::Motion => &[
            &[
                ToolSpec {
                    icon: CadIcon::Part,
                    label: "Motion Setup",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Constraint,
                    label: "Add Joint",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Assembly,
                    label: "Sync Mates",
                    flyout: false,
                },
            ],
            &[
                ToolSpec {
                    icon: CadIcon::Sim,
                    label: "Run MBD",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Revolve,
                    label: "Play",
                    flyout: false,
                },
                ToolSpec {
                    icon: CadIcon::Undo,
                    label: "Reset",
                    flyout: false,
                },
            ],
        ],
    }
}

/// Dispatches any Row 2 toolbar button across all 6 profiles and 8 workspace modes into a real
/// [`StudioState`] mutation or evaluation action.
///
/// # Errors
///
/// Returns [`crate::error::AppError`] if the underlying parametric, FEA, assembly, drawing,
/// sheet-metal, or sketch operation fails.
pub fn execute_toolbar_action(
    app: &mut StudioState,
    label: &str,
    icon: CadIcon,
) -> Result<(), crate::error::AppError> {
    app.active_tool = Some(icon);
    let is_2d = app.in_sketch_session() || app.active_profile == WorkspaceProfile::Drafting2d;

    match label {
        // --- Sim & Sim/CAM ---
        "FEA" | "Mesh" => {
            app.active_sim_collector = None;
            app.open_sim_setup_inspector();
        }
        "Fixture" | "Fix Support" => {
            app.active_sim_collector = Some(SimCollectorTarget::Fixed);
            app.open_sim_setup_inspector();
        }
        "Load" | "Apply Load" => {
            app.active_sim_collector = Some(SimCollectorTarget::Load);
            app.open_sim_setup_inspector();
        }
        "Von Mises" => {
            app.sim_setup.plot_mode = FeaPlotMode::VonMises;
            if app.sim_setup.last_fea_result.is_some() {
                app.apply_fea_post_settings();
            } else {
                app.open_sim_setup_inspector();
            }
        }
        "Probe" => {
            app.sim_setup.probe_mode = !app.sim_setup.probe_mode;
            app.open_sim_setup_inspector();
            let msg = if app.sim_setup.probe_mode {
                "Stress Probe active: click any point on the model".to_string()
            } else {
                "Stress Probe disabled".to_string()
            };
            app.toast = Some((false, msg));
        }
        "Design Study" => {
            app.open_design_study();
        }
        "Ergonomics" => {
            app.open_ergonomic_analysis();
        }
        "Print Check" => {
            app.open_print_preflight();
        }

        // --- Part & Maker ---
        "Extrude" | "Add" => {
            app.open_feature_builder(FeatureBuilderKind::Extrude);
        }
        "Cut" | "Cutout" => {
            app.open_feature_builder(FeatureBuilderKind::Cut);
        }
        "Revolve" => {
            app.open_feature_builder(FeatureBuilderKind::Revolve);
        }
        "Hole" => {
            app.open_feature_builder(FeatureBuilderKind::Hole);
        }
        "Fillet" | "Round" | "Bevel" => {
            if is_2d {
                app.open_tool_setup(crate::state::ToolSetupKind::SketchFillet);
            } else {
                app.open_feature_builder(FeatureBuilderKind::Fillet);
            }
        }
        "Chamfer" => {
            app.open_feature_builder(FeatureBuilderKind::Chamfer);
        }
        "Shell" | "Hollow" => {
            app.open_feature_builder(FeatureBuilderKind::Shell);
        }
        "Pattern" | "Linear Pattern" | "Array" => {
            app.open_tool_setup(crate::state::ToolSetupKind::LinearPattern);
        }
        "Circular Pattern" => {
            app.open_tool_setup(crate::state::ToolSetupKind::CircularPattern);
        }
        "Mirror" => {
            app.open_tool_setup(crate::state::ToolSetupKind::Mirror);
        }
        "Boolean" => {
            app.open_tool_setup(crate::state::ToolSetupKind::Boolean);
        }
        "Draft" => {
            app.open_feature_builder(FeatureBuilderKind::Draft);
        }
        "Direct Edit" => {
            app.start_direct_edit();
        }
        "Knife" => {
            app.start_direct_edit_op("KnifeImprint", "Sketch / Edge Imprint");
        }
        "Replace Face" => {
            app.start_direct_edit_op("ReplaceFace", "Target Surface");
        }
        "Delete + Heal" => {
            app.start_direct_edit_op("DeleteFace", "Remove + Heal");
        }
        "STEP" | "STEP Heal" => {
            app.file_prompt = Some(crate::state::FilePromptState {
                mode: crate::state::FilePromptMode::Open,
                path_input: "part.step".to_string(),
            });
            app.toast = Some((false, "Select a .step file to import and heal".to_string()));
        }

        // --- Surface Workspace ---
        "Loft Surface" => {
            app.open_tool_setup(crate::state::ToolSetupKind::SurfaceLoft);
        }
        "Sweep Surface" => {
            app.open_tool_setup(crate::state::ToolSetupKind::SurfaceSweep);
        }
        "Boundary Fill" => {
            app.open_tool_setup(crate::state::ToolSetupKind::SurfaceBoundaryFill);
        }
        "Knit to Solid" => {
            app.open_surface_knit_inspector(0.01);
        }
        "Thicken" => {
            app.open_tool_setup(crate::state::ToolSetupKind::SurfaceThicken);
        }
        "Curvature" => {
            app.toggle_curvature_shading();
        }
        "Combs" => {
            app.toggle_curvature_combs();
        }
        "Mold Draft" => {
            let _ = app.run_mold_tooling_analysis()?;
        }

        // --- Mesh / Scan-to-CAD Toolbar ---
        "Move" => {
            app.open_tool_setup(crate::state::ToolSetupKind::MeshMove);
        }
        "Copy" => {
            app.open_tool_setup(crate::state::ToolSetupKind::MeshCopy);
        }
        "Scale" => {
            app.open_tool_setup(crate::state::ToolSetupKind::MeshScale);
        }
        "Plane Cut" => {
            app.open_tool_setup(crate::state::ToolSetupKind::MeshPlaneCut);
        }
        "Smooth" => {
            app.open_tool_setup(crate::state::ToolSetupKind::MeshSmooth);
        }
        "Repair" => {
            app.open_tool_setup(crate::state::ToolSetupKind::MeshRepair);
        }
        "Decimate" => {
            app.open_tool_setup(crate::state::ToolSetupKind::MeshDecimate);
        }
        "Convert to B-Rep" => {
            app.open_tool_setup(crate::state::ToolSetupKind::MeshConvertToBrep);
        }

        // --- Slicer / Maker Ergonomics ---
        "Send to Slicer" => {
            app.open_export_modal();
            if let crate::state::InspectorPanel::ExportModal { active_format, .. } =
                &mut app.inspector
            {
                *active_format = "3MF".to_string();
            }
        }

        // --- Sketch & Drafting 2D ---
        "Create Sketch" => {
            app.enter_sketch_session();
        }
        "Finish Sketch" => {
            let _ = app.sketch_finish(false)?;
        }
        "Cancel" => {
            let _ = app.sketch_finish(true)?;
        }
        "Line" | "Rect" | "Circle" | "Arc" | "Spline" | "Slot" | "Polygon" | "Ellipse" => {
            app.enter_sketch_tool(icon);
        }
        "Construction" => {
            app.active_tool = None;
            app.toggle_sketch_construction()?;
        }
        "Convert" | "Convert Entities" => {
            if !app.scene.selection.selected_edges.is_empty() && app.active_sketch.is_some() {
                let _ = app.convert_selected_edges_to_sketch()?;
            }
            app.enter_sketch_tool(CadIcon::ConvertEntities);
        }
        "Trim" => {
            if app.workspace == WorkspaceMode::Surface {
                app.open_tool_setup(crate::state::ToolSetupKind::SurfaceTrim);
            } else {
                app.open_tool_setup(crate::state::ToolSetupKind::SketchTrim);
            }
        }
        "Extend" => {
            if app.workspace == WorkspaceMode::Surface {
                app.open_tool_setup(crate::state::ToolSetupKind::SurfaceExtend);
            } else {
                app.open_tool_setup(crate::state::ToolSetupKind::SketchExtend);
            }
        }
        "Offset" => {
            if app.workspace == WorkspaceMode::Surface {
                app.open_tool_setup(crate::state::ToolSetupKind::SurfaceOffset);
            } else if app.active_profile == WorkspaceProfile::Direct && !is_2d {
                app.start_direct_edit_op("OffsetFace", "+2.00 mm (Normal)");
            } else {
                app.open_tool_setup(crate::state::ToolSetupKind::SketchOffset);
            }
        }
        "Constraint" => {
            app.open_tool_setup(crate::state::ToolSetupKind::SketchConstraint);
        }
        "Region Union" => {
            let _ = app.apply_sketch_region_boolean(cadr::brep::BooleanOp::Union)?;
        }
        "Region Cut" => {
            let _ = app.apply_sketch_region_boolean(cadr::brep::BooleanOp::Difference)?;
        }
        "Region Intersect" => {
            let _ = app.apply_sketch_region_boolean(cadr::brep::BooleanOp::Intersection)?;
        }
        "Dimension" | "Dim" => {
            if app.workspace == WorkspaceMode::Drawing {
                app.open_drawing_setup("Dimensions");
            } else if !app.selected_sketch_segments.is_empty() {
                let _ = app.add_dimension_to_selected_segment()?;
            } else {
                app.enter_sketch_tool(CadIcon::Measure);
            }
        }
        "Layers" | "Layer" => {
            app.drafting_add_layer(None);
        }
        "Block" => {
            app.drafting_add_block(None)?;
        }
        "XREF" => {
            app.drafting_attach_xref(None);
        }

        // --- Assembly ---
        "Insert Part" | "Insert" => {
            app.open_tool_setup(crate::state::ToolSetupKind::AssemblyInsert);
        }
        "Mate" => {
            app.open_tool_setup(crate::state::ToolSetupKind::AssemblyMate);
        }
        "BOM" => {
            let _ = app.open_assembly_bom()?;
        }
        "Interference" => {
            let _ = app.open_assembly_interference()?;
        }
        "Explode" => {
            app.open_explode_panel();
        }

        // --- Drawing ---
        "Base View" | "Ortho View" => {
            app.open_drawing_setup("Views");
        }
        "Section View" => {
            app.open_drawing_setup("Section");
        }
        "Title Block" => {
            app.open_drawing_setup("Title Block");
        }

        // --- SheetMetal ---
        "Base Flange" => {
            app.open_tool_setup(crate::state::ToolSetupKind::SheetBaseFlange);
        }
        "Contour Flange" => {
            app.open_tool_setup(crate::state::ToolSetupKind::SheetContourFlange);
        }
        "Edge Flange" => {
            app.open_tool_setup(crate::state::ToolSetupKind::SheetEdgeFlange);
        }
        "Hem" => {
            app.open_tool_setup(crate::state::ToolSetupKind::SheetHem);
        }
        "Jog" => {
            app.open_tool_setup(crate::state::ToolSetupKind::SheetJog);
        }
        "Unfold" | "Flat Pattern" => {
            app.open_tool_setup(crate::state::ToolSetupKind::SheetUnfold);
        }

        // --- Inspect & Viz ---
        "Measure" => {
            let _ = app.run_live_measure();
        }
        "Section" => {
            let _ = app.toggle_section_plane();
        }
        "Zebra" => {
            app.toggle_zebra_shading();
        }
        "DFM" => {
            let _ = app.run_live_dfm()?;
        }
        "CST Diff" => {
            app.open_cst_diff_inspector();
        }
        "Manifold Check" => {
            app.run_manifold_check();
        }
        "Appearances" => {
            app.cycle_active_body_appearance();
        }
        "Render Studio" | "Export PNG" => {
            app.open_render_studio();
        }
        "Studio PBR" => {
            app.set_shading_mode(calibr::view::ShadingMode::RealisticPbr);
        }

        // --- CAM Workbench ---
        "CAM Setup" => {
            app.cam.tab = "Setup".to_owned();
            app.open_cam_setup();
            app.toast = Some((false, "Opened CAM Setup".to_owned()));
        }
        "Add Tool" => {
            app.open_cam_setup();
            app.cam.tab = "Tools".to_owned();
            app.add_cam_tool(calibr::cam::ToolKind::FlatEndMill);
            let tool_count = app.cam.tools.len();
            app.toast = Some((false, format!("Added endmill tool (library: {tool_count})")));
        }
        "Add Op" => {
            app.open_cam_setup();
            app.cam.tab = "Operations".to_owned();
            app.add_cam_operation(crate::cam::CamOpKind::Contour2d);
            let op_count = app.cam.operations.len();
            app.toast = Some((
                false,
                format!("Added 2D Contour operation ({op_count} ops)"),
            ));
        }
        "Generate" => {
            app.open_cam_setup();
            app.cam.tab = "Operations".to_owned();
            app.generate_cam_workbench_program()?;
        }
        "Simulate" => {
            app.open_cam_setup();
            app.cam.tab = "Post".to_owned();
            app.simulate_cam_stock()?;
        }
        "Backplot" => {
            app.open_cam_setup();
            app.cam.show_backplot = !app.cam.show_backplot;
            app.refresh_cam_overlays();
            app.toast = Some((
                false,
                if app.cam.show_backplot {
                    "3D toolpath backplot enabled".to_owned()
                } else {
                    "3D toolpath backplot hidden".to_owned()
                },
            ));
        }
        "Stock" => {
            app.open_cam_setup();
            app.cam.show_dexel_preview = !app.cam.show_dexel_preview;
            app.refresh_cam_overlays();
            app.toast = Some((
                false,
                if app.cam.show_dexel_preview {
                    "Dexel stock preview enabled".to_owned()
                } else {
                    "Dexel stock preview hidden".to_owned()
                },
            ));
        }
        "Post G-Code" => {
            app.open_cam_setup();
            app.cam.tab = "Post".to_owned();
            app.post_process_cam_dialect(app.cam.dialect)?;
        }

        // --- Motion / MBD Workbench ---
        "Motion Setup" => {
            app.open_motion_setup();
            app.toast = Some((false, "Opened Motion Setup".to_owned()));
        }
        "Add Joint" => {
            let child_bid = app.scene.bodies.keys().next().copied().ok_or_else(|| {
                crate::error::AppError::Render("no 3D body available for joint".to_owned())
            })?;
            app.open_motion_setup();
            let jid = app.add_motion_joint(crate::motion::MotionJointCreateSpec {
                name: None,
                kind: crate::motion::MotionJointKind::RevoluteMotor,
                parent_body: None,
                child_body: child_bid,
                axis: Some([0.0, 0.0, 1.0]),
                motor_torque_nm: Some(2.0),
                force_n: None,
                stiffness_n_per_m: None,
            })?;
            app.toast = Some((false, format!("Added Revolute Motor #{jid}")));
        }
        "Sync Mates" => {
            app.open_motion_setup();
            app.sync_motion_from_assembly(true);
            let n = app.motion.joints.len();
            app.toast = Some((false, format!("Synced {n} assembly joints")));
        }
        "Run MBD" => {
            app.open_motion_setup();
            app.run_motion_simulation()?;
        }
        "Play" => {
            app.open_motion_setup();
            if app.motion.result.is_none() {
                app.run_motion_simulation()?;
            }
            app.motion.playing = !app.motion.playing;
            app.toast = Some((
                false,
                if app.motion.playing {
                    "Motion playback running".to_owned()
                } else {
                    "Motion playback paused".to_owned()
                },
            ));
        }
        "Reset" => {
            app.open_motion_setup();
            app.reset_motion_playback();
            app.toast = Some((false, "Motion playback reset to baseline".to_owned()));
        }

        // --- Export variants ---
        _ if icon == CadIcon::Export => {
            app.open_export_modal();
            if let crate::state::InspectorPanel::ExportModal { active_format, .. } =
                &mut app.inspector
            {
                if label.contains("3MF") {
                    *active_format = "3MF".to_string();
                    app.export_path = "calibr_export.3mf".to_string();
                } else if label.contains("DXF") {
                    *active_format = "DXF".to_string();
                    if app.workspace == WorkspaceMode::SheetMetal
                        && app
                            .last_eval
                            .as_ref()
                            .is_some_and(|ev| !ev.flat_patterns.is_empty())
                    {
                        app.export_path = "flat_pattern.dxf".to_string();
                    } else {
                        app.export_path = "calibr_export.dxf".to_string();
                    }
                } else if label.contains("GLB") {
                    *active_format = "GLB".to_string();
                    app.export_path = "calibr_export.glb".to_string();
                }
            }
        }
        other => {
            return Err(crate::error::AppError::Cli(format!(
                "unhandled toolbar action: '{other}'"
            )));
        }
    }
    Ok(())
}

fn cached_tool_dom_rect(state: &Signal<StudioState>, id: &str) -> Option<[f32; 4]> {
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

fn register_tool_popover(
    popover_registry: &mut Option<PopoverRegistry>,
    id: &str,
    options: Vec<SelectOption>,
    preferred_width: f32,
    on_select: Callback<String>,
) {
    if let Some(registry) = popover_registry {
        registry.entries.write().insert(
            id.to_owned(),
            PopoverDescriptor {
                options,
                selected: String::new(),
                preferred_width: Some(preferred_width),
                searchable: false,
                disabled: false,
                on_select,
            },
        );
    }
}

fn open_tool_popover(
    mut state: Signal<StudioState>,
    mut portal: Signal<OverlayPortalState>,
    anchor_id: &str,
    mounted_handle: Option<Rc<MountedData>>,
    options: Vec<SelectOption>,
    preferred_width: f32,
    on_select: Callback<String>,
) {
    if portal.read().is_open_for(anchor_id)
        || state.peek().open_popover_id.as_deref() == Some(anchor_id)
    {
        portal.write().close();
        if state.peek().open_popover_id.as_deref() == Some(anchor_id) {
            state.write().open_popover_id = None;
        }
        return;
    }

    if state.peek().open_popover_id.is_some() {
        state.write().open_popover_id = None;
    }

    let initial_rect = cached_tool_dom_rect(&state, anchor_id).unwrap_or([400.0, 56.0, 64.0, 48.0]);
    portal.write().open_select(
        anchor_id.to_owned(),
        initial_rect,
        options,
        "",
        Some(preferred_width),
        false,
        Some(on_select),
    );

    if let Some(handle) = mounted_handle {
        let id_owned = anchor_id.to_owned();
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
                        .update_anchor_rect_if_active(&id_owned, measured);
                }
            }
        });
    }
}

fn close_tool_popover(mut state: Signal<StudioState>, mut portal: Signal<OverlayPortalState>) {
    if portal.peek().is_open() {
        portal.write().close();
    }
    if state.peek().open_popover_id.is_some() {
        state.write().open_popover_id = None;
    }
}

fn dispatch_toolbar_tool(
    mut state: Signal<StudioState>,
    bridge: CopyValue<SharedViewportBridge>,
    label: String,
) {
    let mut app = state.write();
    if let Err(err) = app.dispatch_human_action(&StudioAction::ToolInvoke { label }) {
        app.toast = Some((true, format!("{err}")));
    }
    sync_bridge(&bridge.read(), &app);
}

#[allow(clippy::too_many_arguments)]
fn render_tool_popover_btn(
    state: Signal<StudioState>,
    mounted_nodes: LiveMountedNodes,
    portal: Signal<OverlayPortalState>,
    mounted_anchors: Rc<RefCell<BTreeMap<String, Rc<MountedData>>>>,
    id: &'static str,
    icon: CadIcon,
    label: &'static str,
    active: bool,
    is_open: bool,
    options: Vec<SelectOption>,
    preferred_width: f32,
    on_select: Callback<String>,
    extra_class: &'static str,
) -> Element {
    let anchors_mount = mounted_anchors.clone();
    let anchors_click = mounted_anchors;
    let mut btn_cls = if is_open {
        "tool-btn open".to_owned()
    } else if active {
        "tool-btn active".to_owned()
    } else {
        "tool-btn".to_owned()
    };
    if !extra_class.is_empty() {
        btn_cls.push(' ');
        btn_cls.push_str(extra_class);
    }

    rsx! {
        button {
            key: "{id}",
            id: "{id}",
            class: "{btn_cls}",
            onmounted: move |evt| {
                let data = evt.data();
                anchors_mount.borrow_mut().insert(id.to_owned(), data.clone());
                register_mounted_node(mounted_nodes, state, id, data);
            },
            onclick: move |evt| {
                evt.stop_propagation();
                let handle = anchors_click.borrow().get(id).cloned();
                open_tool_popover(
                    state,
                    portal,
                    id,
                    handle,
                    options.clone(),
                    preferred_width,
                    on_select,
                );
            },
            CadIconSvg { icon, size: 20 }
            span { class: "tool-btn-label",
                span { "{label}" }
                span { class: "tool-caret", "▾" }
            }
        }
    }
}

/// Context-sensitive Row 2 tool strip (`64 px`) with `20 px` icon-over-label workspace tools.
#[component]
pub fn ToolStrip() -> Element {
    let mut state = use_context::<Signal<StudioState>>();
    let bridge = use_context::<CopyValue<SharedViewportBridge>>();
    let mounted_nodes = use_context::<LiveMountedNodes>();
    let portal = use_context::<Signal<OverlayPortalState>>();
    let mut popover_registry = try_consume_context::<PopoverRegistry>();
    let mounted_anchors =
        use_hook(|| Rc::new(RefCell::new(BTreeMap::<String, Rc<MountedData>>::new())));

    let (
        workspace,
        in_sketch,
        pending_plane_pick,
        has_active_sketch,
        active_profile,
        active_tool,
        sketch_construction_mode,
        has_mesh_bodies,
        open_popover_id,
    ) = {
        let app = state.read();
        (
            app.workspace,
            app.in_sketch_session(),
            app.pending_sketch_plane_pick,
            app.active_sketch.is_some(),
            app.active_profile,
            app.active_tool,
            app.sketch_construction_mode,
            !app.mesh_bodies.is_empty(),
            app.open_popover_id.clone(),
        )
    };

    if is_sketch_ribbon_gated(in_sketch, pending_plane_pick, has_active_sketch) {
        return rsx! {
            div { class: "tool-strip sketch-ribbon sketch-pick-gated",
                span {
                    id: "tool.sketch-pick-prompt",
                    class: "sketch-pick-prompt",
                    onmounted: move |evt| {
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "tool.sketch-pick-prompt".to_owned(),
                            evt.data(),
                        );
                    },
                    "Select a datum plane or planar face to sketch on"
                }
                div { class: "tool-strip-spacer" }
                button {
                    key: "Cancel",
                    id: "tool.cancel-sketch",
                    class: "tool-btn tool-cancel-sketch",
                    onmounted: move |evt| {
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "tool.cancel-sketch".to_owned(),
                            evt.data(),
                        );
                    },
                    onclick: move |_| {
                        close_tool_popover(state, portal);
                        let mut app = state.write();
                        let _ = app.sketch_finish(true);
                        sync_bridge(&bridge.read(), &app);
                    },
                    "Cancel"
                }
            }
        };
    }

    let groups = active_tool_groups(active_profile, workspace, has_mesh_bodies);
    let use_part_more = !in_sketch
        && workspace == WorkspaceMode::Part
        && active_profile == WorkspaceProfile::Mcad
        && !has_mesh_bodies;
    let left_groups: Vec<&'static [ToolSpec]> = if in_sketch {
        groups
            .iter()
            .copied()
            .filter(|group| {
                !group
                    .iter()
                    .all(|t| matches!(t.label, "Finish Sketch" | "Cancel"))
            })
            .collect()
    } else {
        groups.to_vec()
    };

    let pattern_options = vec![
        SelectOption::new("Linear Pattern", "Linear Pattern")
            .with_semantic_id("tool.linear-pattern"),
        SelectOption::new("Circular Pattern", "Circular Pattern")
            .with_semantic_id("tool.circular-pattern"),
    ];
    let pattern_select = Callback::new(move |pattern_label: String| {
        dispatch_toolbar_tool(state, bridge, pattern_label);
    });
    if !in_sketch
        && left_groups
            .iter()
            .any(|g| g.iter().any(|t| t.label == "Pattern"))
    {
        register_tool_popover(
            &mut popover_registry,
            "tool.pattern",
            pattern_options.clone(),
            156.0,
            pattern_select,
        );
    }

    let shapes_options = vec![
        SelectOption::new("Slot", "Slot").with_semantic_id("tool.slot"),
        SelectOption::new("Polygon", "Polygon").with_semantic_id("tool.polygon"),
        SelectOption::new("Ellipse", "Ellipse").with_semantic_id("tool.ellipse"),
    ];
    let shapes_select = Callback::new(move |shape_label: String| {
        dispatch_toolbar_tool(state, bridge, shape_label);
    });

    let modify_options = vec![
        SelectOption::new("Trim", "Trim").with_semantic_id("tool.trim"),
        SelectOption::new("Extend", "Extend").with_semantic_id("tool.extend"),
        SelectOption::new("Offset", "Offset").with_semantic_id("tool.offset"),
        SelectOption::new("Fillet", "Fillet").with_semantic_id("tool.fillet"),
    ];
    let modify_select = Callback::new(move |mod_label: String| {
        dispatch_toolbar_tool(state, bridge, mod_label);
    });

    let region_options = vec![
        SelectOption::new("Region Union", "Region Union").with_semantic_id("tool.region-union"),
        SelectOption::new("Region Cut", "Region Cut").with_semantic_id("tool.region-cut"),
        SelectOption::new("Region Intersect", "Region Intersect")
            .with_semantic_id("tool.region-intersect"),
    ];
    let region_select = Callback::new(move |region_label: String| {
        dispatch_toolbar_tool(state, bridge, region_label);
    });

    let sketch_more_options = vec![
        SelectOption::new("Spline", "Spline").with_semantic_id("tool.more.spline"),
        SelectOption::new("Slot", "Shapes · Slot").with_semantic_id("tool.more.slot"),
        SelectOption::new("Polygon", "Shapes · Polygon").with_semantic_id("tool.more.polygon"),
        SelectOption::new("Ellipse", "Shapes · Ellipse").with_semantic_id("tool.more.ellipse"),
        SelectOption::new("Construction", "Construction")
            .with_semantic_id("tool.more.construction"),
        SelectOption::new("Convert", "Convert").with_semantic_id("tool.more.convert"),
        SelectOption::new("Trim", "Modify · Trim").with_semantic_id("tool.more.trim"),
        SelectOption::new("Extend", "Modify · Extend").with_semantic_id("tool.more.extend"),
        SelectOption::new("Offset", "Modify · Offset").with_semantic_id("tool.more.offset"),
        SelectOption::new("Fillet", "Modify · Fillet").with_semantic_id("tool.more.fillet"),
        SelectOption::new("Region Union", "Region · Union")
            .with_semantic_id("tool.more.region-union"),
        SelectOption::new("Region Cut", "Region · Cut").with_semantic_id("tool.more.region-cut"),
        SelectOption::new("Region Intersect", "Region · Intersect")
            .with_semantic_id("tool.more.region-intersect"),
    ];
    let sketch_more_select = Callback::new(move |tool_label: String| {
        dispatch_toolbar_tool(state, bridge, tool_label);
    });

    let part_more_options = vec![
        SelectOption::new("Shell", "Shell").with_semantic_id("tool.more.shell"),
        SelectOption::new("Linear Pattern", "Pattern · Linear")
            .with_semantic_id("tool.more.linear-pattern"),
        SelectOption::new("Circular Pattern", "Pattern · Circular")
            .with_semantic_id("tool.more.circular-pattern"),
        SelectOption::new("Mirror", "Mirror").with_semantic_id("tool.more.mirror"),
        SelectOption::new("Direct Edit", "Direct Edit").with_semantic_id("tool.more.direct-edit"),
        SelectOption::new("Export", "Export").with_semantic_id("tool.more.export"),
    ];
    let part_more_select = Callback::new(move |tool_label: String| {
        dispatch_toolbar_tool(state, bridge, tool_label);
    });

    if in_sketch {
        register_tool_popover(
            &mut popover_registry,
            "tool.shapes",
            shapes_options.clone(),
            132.0,
            shapes_select,
        );
        register_tool_popover(
            &mut popover_registry,
            "tool.sketch-modify",
            modify_options.clone(),
            132.0,
            modify_select,
        );
        register_tool_popover(
            &mut popover_registry,
            "tool.region",
            region_options.clone(),
            156.0,
            region_select,
        );
        register_tool_popover(
            &mut popover_registry,
            "tool.sketch-more",
            sketch_more_options.clone(),
            176.0,
            sketch_more_select,
        );
    } else if use_part_more {
        register_tool_popover(
            &mut popover_registry,
            "tool.part-more",
            part_more_options.clone(),
            168.0,
            part_more_select,
        );
    }

    let pattern_open = portal.read().is_open_for("tool.pattern")
        || open_popover_id.as_deref() == Some("tool.pattern");
    let shapes_open = portal.read().is_open_for("tool.shapes")
        || open_popover_id.as_deref() == Some("tool.shapes");
    let modify_open = portal.read().is_open_for("tool.sketch-modify")
        || open_popover_id.as_deref() == Some("tool.sketch-modify");
    let region_open = portal.read().is_open_for("tool.region")
        || open_popover_id.as_deref() == Some("tool.region");
    let sketch_more_open = portal.read().is_open_for("tool.sketch-more")
        || open_popover_id.as_deref() == Some("tool.sketch-more");
    let part_more_open = portal.read().is_open_for("tool.part-more")
        || open_popover_id.as_deref() == Some("tool.part-more");

    let sketch_more_active = sketch_construction_mode
        || matches!(
            active_tool,
            Some(
                CadIcon::Spline
                    | CadIcon::Slot
                    | CadIcon::Polygon
                    | CadIcon::Ellipse
                    | CadIcon::ConvertEntities
                    | CadIcon::Trim
                    | CadIcon::Extend
                    | CadIcon::Offset2d
                    | CadIcon::Fillet2d
            )
        );
    let part_more_active = matches!(
        active_tool,
        Some(
            CadIcon::Shell
                | CadIcon::PatternLinear
                | CadIcon::PatternCircular
                | CadIcon::Mirror
                | CadIcon::OffsetFace
                | CadIcon::Export
        )
    );

    let groups_view = rsx! {
        for (g_idx, group) in left_groups.iter().enumerate() {
            {
                let group_all_secondary = if in_sketch {
                    group.iter().all(|t| is_sketch_secondary_tool(t.label))
                } else if use_part_more {
                    group.iter().all(|t| is_part_secondary_tool(t.label))
                } else {
                    false
                };
                let divider_cls = if in_sketch || (use_part_more && group_all_secondary) {
                    "tool-divider tool-divider-secondary"
                } else {
                    "tool-divider"
                };
                let group_cls = if group_all_secondary {
                    "tool-group tool-group-secondary"
                } else {
                    "tool-group"
                };
                rsx! {
                    if g_idx > 0 {
                        div { class: "{divider_cls}" }
                    }
                    div { class: "{group_cls}",
                        for tool in *group {
                            if !in_sketch && tool.label == "Pattern" {
                                {render_tool_popover_btn(
                                    state,
                                    mounted_nodes,
                                    portal,
                                    mounted_anchors.clone(),
                                    "tool.pattern",
                                    tool.icon,
                                    "Pattern",
                                    matches!(
                                        active_tool,
                                        Some(CadIcon::PatternLinear | CadIcon::PatternCircular)
                                    ),
                                    pattern_open,
                                    pattern_options.clone(),
                                    156.0,
                                    pattern_select,
                                    if use_part_more {
                                        "tool-btn-secondary"
                                    } else {
                                        ""
                                    },
                                )}
                            } else {
                                {
                                    let tool_id = format!("tool.{}", ui_semantic_slug(tool.label));
                                    let tool_id_mount = tool_id.clone();
                                    let is_active = active_tool == Some(tool.icon)
                                        || (tool.label == "Construction" && sketch_construction_mode);
                                    let is_secondary = (in_sketch && is_sketch_secondary_tool(tool.label))
                                        || (use_part_more && is_part_secondary_tool(tool.label));
                                    let btn_cls = match (is_active, is_secondary) {
                                        (true, true) => "tool-btn active tool-btn-secondary",
                                        (true, false) => "tool-btn active",
                                        (false, true) => "tool-btn tool-btn-secondary",
                                        (false, false) => "tool-btn",
                                    };
                                    rsx! {
                                        button {
                                            key: "{tool.label}",
                                            id: "{tool_id}",
                                            class: "{btn_cls}",
                                            onmounted: move |evt| {
                                                register_mounted_node(
                                                    mounted_nodes,
                                                    state,
                                                    tool_id_mount.clone(),
                                                    evt.data(),
                                                );
                                            },
                                            onclick: move |_| {
                                                close_tool_popover(state, portal);
                                                let mut app = state.write();
                                                if let Err(err) = app.dispatch_human_action(
                                                    &StudioAction::ToolInvoke {
                                                        label: tool.label.to_owned(),
                                                    },
                                                ) {
                                                    app.toast = Some((true, format!("{err}")));
                                                }
                                                sync_bridge(&bridge.read(), &app);
                                            },
                                            CadIconSvg { icon: tool.icon, size: 20 }
                                            span { class: "tool-btn-label",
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
                        if in_sketch && group.first().is_some_and(|t| t.label == "Line") {
                            {render_tool_popover_btn(
                                state,
                                mounted_nodes,
                                portal,
                                mounted_anchors.clone(),
                                "tool.shapes",
                                CadIcon::Slot,
                                "Shapes",
                                matches!(
                                    active_tool,
                                    Some(CadIcon::Slot | CadIcon::Polygon | CadIcon::Ellipse)
                                ),
                                shapes_open,
                                shapes_options.clone(),
                                132.0,
                                shapes_select,
                                "tool-btn-secondary",
                            )}
                        }
                        if in_sketch && group.first().is_some_and(|t| t.label == "Construction") {
                            {render_tool_popover_btn(
                                state,
                                mounted_nodes,
                                portal,
                                mounted_anchors.clone(),
                                "tool.sketch-modify",
                                CadIcon::Trim,
                                "Modify",
                                matches!(
                                    active_tool,
                                    Some(
                                        CadIcon::Trim
                                            | CadIcon::Extend
                                            | CadIcon::Offset2d
                                            | CadIcon::Fillet2d
                                    )
                                ),
                                modify_open,
                                modify_options.clone(),
                                132.0,
                                modify_select,
                                "tool-btn-secondary",
                            )}
                        }
                        if in_sketch && g_idx == left_groups.len().saturating_sub(1) {
                            {render_tool_popover_btn(
                                state,
                                mounted_nodes,
                                portal,
                                mounted_anchors.clone(),
                                "tool.region",
                                CadIcon::Layers,
                                "Region",
                                false,
                                region_open,
                                region_options.clone(),
                                156.0,
                                region_select,
                                "tool-btn-secondary",
                            )}
                        }
                    }
                }
            }
        }
    };

    if in_sketch {
        rsx! {
            div { class: "tool-strip sketch-ribbon",
                div { class: "tool-strip-tools",
                    {groups_view}
                    {render_tool_popover_btn(
                        state,
                        mounted_nodes,
                        portal,
                        mounted_anchors,
                        "tool.sketch-more",
                        CadIcon::MoreHorizontal,
                        "More",
                        sketch_more_active,
                        sketch_more_open,
                        sketch_more_options,
                        176.0,
                        sketch_more_select,
                        "tool-sketch-more-btn",
                    )}
                }
                div { class: "tool-group tool-strip-actions",
                    button {
                        key: "Cancel",
                        id: "tool.cancel-sketch",
                        class: "tool-btn tool-cancel-sketch",
                        onmounted: move |evt| {
                            register_mounted_node(
                                mounted_nodes,
                                state,
                                "tool.cancel-sketch".to_owned(),
                                evt.data(),
                            );
                        },
                        onclick: move |_| {
                            close_tool_popover(state, portal);
                            let mut app = state.write();
                            if let Err(err) = app.dispatch_human_action(
                                &StudioAction::ToolInvoke {
                                    label: "Cancel".to_owned(),
                                },
                            ) {
                                app.toast = Some((true, format!("{err}")));
                            }
                            sync_bridge(&bridge.read(), &app);
                        },
                        span { "Cancel" }
                    }
                    button {
                        key: "Finish Sketch",
                        id: "tool.finish-sketch",
                        class: "tool-btn-primary tool-finish-sketch",
                        onmounted: move |evt| {
                            register_mounted_node(
                                mounted_nodes,
                                state,
                                "tool.finish-sketch".to_owned(),
                                evt.data(),
                            );
                        },
                        onclick: move |_| {
                            close_tool_popover(state, portal);
                            let mut app = state.write();
                            if let Err(err) = app.dispatch_human_action(
                                &StudioAction::ToolInvoke {
                                    label: "Finish Sketch".to_owned(),
                                },
                            ) {
                                app.toast = Some((true, format!("{err}")));
                            }
                            sync_bridge(&bridge.read(), &app);
                        },
                        span { "Finish Sketch" }
                    }
                }
            }
        }
    } else {
        let strip_cls = if use_part_more {
            "tool-strip part-ribbon"
        } else {
            "tool-strip"
        };
        rsx! {
            div { class: "{strip_cls}",
                {groups_view}
                if use_part_more {
                    {render_tool_popover_btn(
                        state,
                        mounted_nodes,
                        portal,
                        mounted_anchors,
                        "tool.part-more",
                        CadIcon::MoreHorizontal,
                        "More",
                        part_more_active,
                        part_more_open,
                        part_more_options,
                        168.0,
                        part_more_select,
                        "tool-part-more-btn",
                    )}
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::{
        tools_for_profile_and_workspace, visible_tool_labels, visible_tool_labels_for_state,
    };
    use crate::state::{StudioState, WorkspaceMode, WorkspaceProfile};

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
            6,
            "all 6 profiles must produce distinct filtered tool strips"
        );

        let direct = visible_tool_labels(WorkspaceProfile::Direct, WorkspaceMode::Part);
        assert!(direct.contains(&"Extrude"));
        assert!(direct.contains(&"Bevel"));
        assert!(direct.contains(&"Chamfer"));
        assert!(direct.contains(&"Offset"));
        assert!(direct.contains(&"Boolean"));
        assert!(direct.contains(&"Knife"));
        assert!(direct.contains(&"Replace Face"));
        assert!(direct.contains(&"Delete + Heal"));
        assert!(direct.contains(&"Draft"));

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
        assert!(sim.contains(&"FEA"));
        assert!(!sim.contains(&"Run FEA"));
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
        let sketch_labels = visible_tool_labels(WorkspaceProfile::Mcad, WorkspaceMode::Sketch);
        assert!(sketch_labels.contains(&"Finish Sketch"));
        assert!(sketch_labels.contains(&"Cancel"));
        assert!(sketch_labels.contains(&"Line"));
        assert!(sketch_labels.contains(&"Dimension"));
        let part_labels = visible_tool_labels(WorkspaceProfile::Mcad, WorkspaceMode::Part);
        assert_eq!(part_labels.first().copied(), Some("Create Sketch"));
    }

    #[test]
    fn workspace_tab_takes_precedence_over_non_mcad_profile_outside_part_mode() {
        let viz_sketch = visible_tool_labels(WorkspaceProfile::Viz, WorkspaceMode::Sketch);
        assert!(viz_sketch.contains(&"Line"));
        assert!(viz_sketch.contains(&"Rect"));
        assert!(viz_sketch.contains(&"Circle"));
        assert!(!viz_sketch.contains(&"Zebra"));
        assert!(!viz_sketch.contains(&"Appearances"));

        for mode in WorkspaceMode::ALL {
            if mode == WorkspaceMode::Part {
                continue;
            }
            let mcad_labels = visible_tool_labels(WorkspaceProfile::Mcad, mode);
            for profile in WorkspaceProfile::ALL {
                assert_eq!(
                    visible_tool_labels(profile, mode),
                    mcad_labels,
                    "expected workspace tab {mode:?} to take precedence over profile {profile:?}"
                );
            }
        }
    }

    #[test]
    fn sketch_ribbon_hides_draw_tools_while_pending_plane_pick_and_restores_on_sketch_start()
    -> Result<(), crate::error::AppError> {
        let mut state = StudioState::blank();
        state.enter_sketch_session();
        assert!(state.pending_sketch_plane_pick);

        let gated_labels = visible_tool_labels_for_state(&state);
        assert_eq!(gated_labels, vec!["Cancel"]);
        for hidden in [
            "Finish Sketch",
            "Line",
            "Arc",
            "Circle",
            "Rect",
            "Spline",
            "Constraint",
            "Dimension",
            "Region",
        ] {
            assert!(
                !gated_labels.contains(&hidden),
                "tool '{hidden}' must be hidden while pending_sketch_plane_pick is true"
            );
        }

        state.sketch_start_with_offset(Some("xy"), Some(0.0), None)?;
        assert!(!state.pending_sketch_plane_pick);
        assert!(state.active_sketch.is_some());

        let active_labels = visible_tool_labels_for_state(&state);
        for shown in [
            "Finish Sketch",
            "Cancel",
            "Line",
            "Arc",
            "Circle",
            "Rect",
            "Spline",
            "Constraint",
            "Dimension",
            "Region",
        ] {
            assert!(
                active_labels.contains(&shown),
                "tool '{shown}' must appear after SketchStart"
            );
        }
        Ok(())
    }
}
