//! Pure-Rust inline SVG CAD icon system (`24x24` Calibr UI v0.2 and `18x18` legacy glyphs).

use dioxus_native::prelude::*;
use serde::{Deserialize, Serialize};

/// Canonical vector icon set used across Calibr Studio toolbars, trees, and overlays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CadIcon {
    /// Parametric solid part workspace.
    Part,
    /// Planar 2D constraint sketch workspace.
    Sketch,
    /// NURBS surface and mesh modelling workspace.
    Surface,
    /// Multi-part assembly and mate constraints workspace.
    Assembly,
    /// 2D engineering drawing and GD&T projection workspace.
    Drawing,
    /// Sheet-metal flange, bend, and flat-pattern workspace.
    SheetMetal,
    /// Structural FEA and modal simulation workspace.
    Sim,
    /// Mechanism motion and kinematic playback workspace.
    Motion,
    /// Inspection, sectioning, and measurement workspace.
    Inspect,
    /// Subtractive CNC and additive manufacturing workspace.
    Manufacturing,
    /// Photorealistic scene, camera, and environment render workspace.
    Render,
    /// AI Assistant sparkle icon.
    Assistant,
    /// Application preferences and settings sliders.
    Settings,
    /// Overflow / context menu horizontal ellipsis.
    MoreHorizontal,
    /// Add valid child item (`+`).
    Plus,
    /// Execute study, simulation, or timeline playback.
    Play,
    /// Fixed or constrained structural support symbol.
    Support,
    /// Distributed structural load arrows.
    Load,
    /// Directional force vector arrow.
    Force,
    /// Geometry collector target reticle.
    Target,
    /// Coordinate origin axes glyph.
    Origin,
    /// Parametric expression variable (`fx`).
    Parameter,
    /// Physical material crosshatch circle.
    Material,
    /// Threaded fastener / bolt preload symbol.
    Bolt,
    /// Time-series or convergence chart plot.
    Chart,
    /// Generated NC / post-processor code glyph.
    Code,
    /// Fit model to viewport bounds.
    Fit,
    /// Planar face selection glyph.
    Face,
    /// Raw machining stock bounding block.
    Stock,
    /// Linear boss extrusion (`add` teal arrow).
    Extrude,
    /// Subtractive pocket/cut extrusion (`cut` coral arrow).
    CutExtrude,
    /// Axisymmetric solid revolution.
    Revolve,
    /// Drilled, counterbored, or countersunk hole feature.
    Hole,
    /// Rolling-ball tangent blend fillet.
    Fillet,
    /// Angled edge chamfer bevel.
    Chamfer,
    /// Constant-thickness hollow shell feature.
    Shell,
    /// Linear rectangular pattern of solids or features.
    PatternLinear,
    /// Circular radial pattern around an axis.
    PatternCircular,
    /// Planar symmetry mirror copy.
    Mirror,
    /// Direct face translation edit.
    MoveFace,
    /// Direct face normal offset edit.
    OffsetFace,
    /// Direct face removal and healing edit.
    DeleteFace,
    /// Straight 2D line segment.
    Line,
    /// Circular 2D arc segment.
    Arc,
    /// Closed 2D circle primitive.
    Circle,
    /// Axis-aligned 2D rectangle profile.
    Rectangle,
    /// Smooth 2D NURBS spline curve with handles.
    Spline,
    /// Straight obround 2D slot profile.
    Slot,
    /// Regular N-sided 2D polygon profile.
    Polygon,
    /// Closed 2D ellipse curve.
    Ellipse,
    /// Toggle reference/construction geometry on sketch segments.
    Construction,
    /// Project 3D B-Rep edge onto active sketch plane.
    ConvertEntities,
    /// Trim curve or segment at intersection.
    Trim,
    /// Extend open segment to nearest boundary.
    Extend,
    /// Parallel 2D profile offset.
    Offset2d,
    /// Rounded 2D corner blend.
    Fillet2d,
    /// Geometric or dimensional sketch constraint.
    Constraint,
    /// Precision point/plane/cylinder measurement probe.
    Measure,
    /// Multi-plane 3D cross-section cut.
    Section,
    /// Undo last atomic CST transaction.
    Undo,
    /// Redo previously undone CST transaction.
    Redo,
    /// Fuzzy command palette search glass.
    Search,
    /// Studio Light theme toggle icon.
    Sun,
    /// Dark theme toggle icon.
    Moon,
    /// Unified CAD/mesh/vector export tray.
    Export,
    /// Tolerant vendor STEP healing and sewing stitch.
    Heal,
    /// Released revision read-only lock padlock.
    Lock,
    /// Visible body or layer eye toggle.
    Eye,
    /// Hidden body or layer crossed eye toggle.
    EyeOff,
    /// Topology verification pass checkmark.
    Check,
    /// Non-fatal warning or conflict triangle.
    Warning,
    /// Blocking constraint or kernel error badge.
    Error,
    /// Project or configuration folder.
    Folder,
    /// Expanded tree section chevron.
    ChevronDown,
    /// Collapsed tree section chevron.
    ChevronRight,
    /// Solid 3D cube body / shading icon.
    Cube,
    /// Git-diffable CST revision comparison icon.
    Diff,
    /// Configurations and display layers stack.
    Layers,
    /// Zen full-viewport focus toggle icon.
    Zen,
    /// Mention/reference item in Assistant chat (`@`).
    Mention,
    /// Feature tree rollback marker icon (arrow to horizontal bar).
    Rollback,
}

impl CadIcon {
    /// All 81 vector CAD icons in deterministic display order.
    pub const ALL: [Self; 81] = [
        Self::Part,
        Self::Sketch,
        Self::Surface,
        Self::Assembly,
        Self::Drawing,
        Self::SheetMetal,
        Self::Sim,
        Self::Motion,
        Self::Inspect,
        Self::Manufacturing,
        Self::Render,
        Self::Assistant,
        Self::Settings,
        Self::MoreHorizontal,
        Self::Plus,
        Self::Play,
        Self::Support,
        Self::Load,
        Self::Force,
        Self::Target,
        Self::Origin,
        Self::Parameter,
        Self::Material,
        Self::Bolt,
        Self::Chart,
        Self::Code,
        Self::Fit,
        Self::Face,
        Self::Stock,
        Self::Extrude,
        Self::CutExtrude,
        Self::Revolve,
        Self::Hole,
        Self::Fillet,
        Self::Chamfer,
        Self::Shell,
        Self::PatternLinear,
        Self::PatternCircular,
        Self::Mirror,
        Self::MoveFace,
        Self::OffsetFace,
        Self::DeleteFace,
        Self::Line,
        Self::Arc,
        Self::Circle,
        Self::Rectangle,
        Self::Spline,
        Self::Slot,
        Self::Polygon,
        Self::Ellipse,
        Self::Construction,
        Self::ConvertEntities,
        Self::Trim,
        Self::Extend,
        Self::Offset2d,
        Self::Fillet2d,
        Self::Constraint,
        Self::Measure,
        Self::Section,
        Self::Undo,
        Self::Redo,
        Self::Search,
        Self::Sun,
        Self::Moon,
        Self::Export,
        Self::Heal,
        Self::Lock,
        Self::Eye,
        Self::EyeOff,
        Self::Check,
        Self::Warning,
        Self::Error,
        Self::Folder,
        Self::ChevronDown,
        Self::ChevronRight,
        Self::Cube,
        Self::Diff,
        Self::Layers,
        Self::Zen,
        Self::Mention,
        Self::Rollback,
    ];

    /// Human-readable command label for tooltips and menus.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Part => "Part",
            Self::Sketch => "Sketch",
            Self::Surface => "Surface",
            Self::Assembly => "Assembly",
            Self::Drawing => "Drawing",
            Self::SheetMetal => "Sheet Metal",
            Self::Sim => "Simulation",
            Self::Motion => "Motion",
            Self::Inspect => "Inspect",
            Self::Manufacturing => "Manufacturing",
            Self::Render => "Render",
            Self::Assistant => "Assistant",
            Self::Settings => "Settings",
            Self::MoreHorizontal => "More Actions",
            Self::Plus => "Add",
            Self::Play => "Run",
            Self::Support => "Support",
            Self::Load => "Load",
            Self::Force => "Force",
            Self::Target => "Target",
            Self::Origin => "Origin",
            Self::Parameter => "Parameter",
            Self::Material => "Material",
            Self::Bolt => "Bolt",
            Self::Chart => "Chart",
            Self::Code => "Code",
            Self::Fit => "Fit View",
            Self::Face => "Face",
            Self::Stock => "Stock",
            Self::Extrude => "Extrude",
            Self::CutExtrude => "Cut Extrude",
            Self::Revolve => "Revolve",
            Self::Hole => "Hole",
            Self::Fillet => "Fillet",
            Self::Chamfer => "Chamfer",
            Self::Shell => "Shell",
            Self::PatternLinear => "Linear Pattern",
            Self::PatternCircular => "Circular Pattern",
            Self::Mirror => "Mirror",
            Self::MoveFace => "Move Face",
            Self::OffsetFace => "Offset Face",
            Self::DeleteFace => "Delete Face",
            Self::Line => "Line",
            Self::Arc => "Arc",
            Self::Circle => "Circle",
            Self::Rectangle => "Rectangle",
            Self::Spline => "Spline",
            Self::Slot => "Slot",
            Self::Polygon => "Polygon",
            Self::Ellipse => "Ellipse",
            Self::Construction => "Construction",
            Self::ConvertEntities => "Convert Entities",
            Self::Trim => "Trim",
            Self::Extend => "Extend",
            Self::Offset2d => "Offset",
            Self::Fillet2d => "Sketch Fillet",
            Self::Constraint => "Constraint",
            Self::Measure => "Measure",
            Self::Section => "Section",
            Self::Undo => "Undo",
            Self::Redo => "Redo",
            Self::Search => "Commands",
            Self::Sun => "Light Theme",
            Self::Moon => "Dark Theme",
            Self::Export => "Export",
            Self::Heal => "STEP Heal",
            Self::Lock => "Released Lock",
            Self::Eye => "Show",
            Self::EyeOff => "Hide",
            Self::Check => "Verify",
            Self::Warning => "Warning",
            Self::Error => "Error",
            Self::Folder => "Folder",
            Self::ChevronDown => "Expand",
            Self::ChevronRight => "Collapse",
            Self::Cube => "Shading",
            Self::Diff => "CST Diff",
            Self::Layers => "Configurations",
            Self::Zen => "Zen Mode",
            Self::Mention => "Mention",
            Self::Rollback => "Rollback",
        }
    }

    /// Default keyboard shortcut badge string for tooltips.
    #[must_use]
    pub const fn shortcut(self) -> &'static str {
        match self {
            Self::Extrude => "E",
            Self::CutExtrude => "Shift+E",
            Self::Revolve => "R",
            Self::Hole => "H",
            Self::Fillet | Self::Fillet2d => "F",
            Self::Chamfer => "C",
            Self::Line => "L",
            Self::Arc => "A",
            Self::Circle => "O",
            Self::Rectangle => "G",
            Self::Construction => "Q",
            Self::Trim => "T",
            Self::Measure => "M",
            Self::Section => "X",
            Self::Undo => "Ctrl+Z",
            Self::Redo => "Ctrl+Y",
            Self::Search => "Ctrl+K",
            Self::Export => "Ctrl+Shift+E",
            Self::Zen => "Z",
            _ => "",
        }
    }

    /// Concise one-line description for tooltips and command palette hints.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Extrude => "Extrude a closed sketch profile into a solid boss.",
            Self::CutExtrude => "Cut a pocket or through-hole from an existing solid.",
            Self::Revolve => "Revolve a closed profile around an axis.",
            Self::Hole => "Drill a simple, counterbored, or countersunk hole.",
            Self::Fillet => "Round sharp B-Rep edges with a rolling-ball tangent blend.",
            Self::Chamfer => "Bevel sharp B-Rep edges by distance or angle.",
            Self::Shell => "Hollow a solid body with uniform wall thickness.",
            Self::Measure => "Measure exact distance, center gap, and dihedral angle.",
            Self::Section => "Slice active bodies with up to four clipping planes.",
            Self::Heal => "Stitch, sew, and repair imported ISO 10303-21 STEP shells.",
            Self::Diff => "Compare parametric CST revisions with physical mass deltas.",
            Self::Export => "Export exact STEP AP242, mesh, or 2D true-arc vector files.",
            Self::Zen => "Collapse chrome docks for maximum 3D viewport focus.",
            Self::Mention => "Reference this item in the Assistant chat.",
            Self::Rollback => "Roll back feature history to this feature.",
            Self::Surface => "Construct NURBS curves, patches, and knit surfaces.",
            Self::Manufacturing => "Create CNC toolpaths or additive build setups.",
            Self::Motion => "Simulate mechanism joints and kinematic motion.",
            Self::Render => "Configure scene lighting, cameras, and materials.",
            Self::Assistant => "Open the engineering AI Assistant.",
            Self::Settings => "Open application preferences and settings.",
            Self::MoreHorizontal => "Open contextual actions for this item.",
            Self::Plus => "Add a valid child object.",
            Self::Play => "Run simulation study or playback timeline.",
            Self::Support => "Define a structural restraint or support.",
            Self::Load => "Apply a distributed load or pressure.",
            Self::Force => "Apply a directional force vector.",
            Self::Target => "Pick target geometry for this collector.",
            Self::Origin => "Reference the part coordinate origin and axes.",
            Self::Parameter => "Edit parametric expression variables.",
            Self::Material => "Assign physical material properties.",
            Self::Bolt => "Define threaded bolt preload or fastener.",
            Self::Chart => "Inspect plot and convergence results.",
            Self::Code => "Preview generated NC or post-processor output.",
            Self::Fit => "Fit the active model to the viewport.",
            Self::Face => "Select or inspect a B-Rep face.",
            Self::Stock => "Configure raw machining stock bounds.",
            Self::Slot => "Sketch a straight obround slot with semicircular ends.",
            Self::Polygon => "Sketch a regular N-sided polygon.",
            Self::Ellipse => "Sketch a closed 2D ellipse from center and major axis.",
            Self::Construction => {
                "Toggle construction (reference) mode on selected sketch segments."
            }
            Self::ConvertEntities => {
                "Project a 3D B-Rep edge associatively onto the active sketch plane."
            }
            _ => "Calibr Studio parametric CAD command.",
        }
    }
}

/// Renders the Calibr geometric caliper/prism brand mark SVG.
#[component]
pub fn BrandMark(#[props(default = 20)] size: u32) -> Element {
    let dim = format!("{size}");
    rsx! {
        span { class: "brand-mark",
            svg {
                width: "{dim}",
                height: "{dim}",
                view_box: "0 0 24 24",
                fill: "none",
                xmlns: "http://www.w3.org/2000/svg",
                stroke: "currentColor",
                stroke_width: "1.8",
                stroke_linecap: "round",
                stroke_linejoin: "round",
                polygon {
                    points: "12,2 21,7 21,17 12,22 3,17 3,7",
                }
                polyline {
                    points: "3,7 12,12 21,7",
                    stroke_width: "1.6",
                }
                line {
                    x1: "12",
                    y1: "12",
                    x2: "12",
                    y2: "22",
                    stroke_width: "1.6",
                }
                circle {
                    cx: "12",
                    cy: "12",
                    r: "2.2",
                    fill: "currentColor",
                    stroke: "none",
                }
            }
        }
    }
}

/// Returns `(view_box, stroke_width)` for a given [`CadIcon`].
const fn icon_svg_metrics(icon: CadIcon) -> (&'static str, &'static str) {
    match icon {
        CadIcon::Part
        | CadIcon::Sketch
        | CadIcon::Surface
        | CadIcon::Assembly
        | CadIcon::Drawing
        | CadIcon::SheetMetal
        | CadIcon::Sim
        | CadIcon::Motion
        | CadIcon::Inspect
        | CadIcon::Manufacturing
        | CadIcon::Render
        | CadIcon::Assistant
        | CadIcon::Settings
        | CadIcon::Plus
        | CadIcon::Play
        | CadIcon::Support
        | CadIcon::Load
        | CadIcon::Force
        | CadIcon::Target
        | CadIcon::Origin
        | CadIcon::Parameter
        | CadIcon::Material
        | CadIcon::Bolt
        | CadIcon::Chart
        | CadIcon::Code
        | CadIcon::Fit
        | CadIcon::Face
        | CadIcon::Stock
        | CadIcon::Extrude
        | CadIcon::CutExtrude
        | CadIcon::Revolve
        | CadIcon::Hole
        | CadIcon::Fillet
        | CadIcon::Chamfer
        | CadIcon::PatternLinear
        | CadIcon::Mirror
        | CadIcon::Undo
        | CadIcon::Redo
        | CadIcon::Search
        | CadIcon::Moon
        | CadIcon::Eye
        | CadIcon::Lock
        | CadIcon::Folder
        | CadIcon::ChevronDown
        | CadIcon::ChevronRight
        | CadIcon::Layers => ("0 0 24 24", "1.7"),
        CadIcon::MoreHorizontal => ("0 0 24 24", "3.6"),
        _ => ("0 0 18 18", "1.5"),
    }
}

/// Renders a crisp inline SVG for any [`CadIcon`] at `size x size` pixels.
#[component]
pub fn CadIconSvg(icon: CadIcon, #[props(default = 16)] size: u32) -> Element {
    let dim = format!("{size}");
    let (view_box, stroke_width) = icon_svg_metrics(icon);
    rsx! {
        svg {
            width: "{dim}",
            height: "{dim}",
            view_box: "{view_box}",
            fill: "none",
            xmlns: "http://www.w3.org/2000/svg",
            stroke: "currentColor",
            stroke_width: "{stroke_width}",
            stroke_linecap: "round",
            stroke_linejoin: "round",
            match icon {
                CadIcon::Part => rsx! {
                    path { d: "M3 7 12 2 21 7V17L12 22 3 17ZM3 7 12 12 21 7M12 12V22" }
                },
                CadIcon::Cube => rsx! {
                    polygon { points: "9,2 15.5,5.5 15.5,12.5 9,16 2.5,12.5 2.5,5.5" }
                    polyline { points: "2.5,5.5 9,9 15.5,5.5" }
                    line { x1: "9", y1: "9", x2: "9", y2: "16" }
                },
                CadIcon::Sketch => rsx! {
                    path { d: "M11 4H3V21H20V14M7 16 8 12 18 2 22 6 12 16ZM16 4 20 8" }
                },
                CadIcon::Surface => rsx! {
                    path { d: "M2 7Q7 1 13 6T22 5L20 17Q16 22 10 17T2 19ZM4 13Q8 9 12 12T21 12M12 6 10 17" }
                },
                CadIcon::Assembly => rsx! {
                    path { d: "M2 7 8 4 14 7V14L8 17 2 14ZM2 7 8 10 14 7M8 10V17M14 9 17 8 22 11V18L16 21 11 18V16M14 13 16 14 22 11M16 14V21" }
                },
                CadIcon::Drawing => rsx! {
                    path { d: "M5 2H15L20 7V22H5ZM15 2V7H20M8 11H16V16H8ZM8 19H15" }
                },
                CadIcon::SheetMetal => rsx! {
                    path { d: "M3 5 10 2V12L21 16 14 21 3 16ZM3 16 10 12" }
                },
                CadIcon::Sim => rsx! {
                    path { d: "M12 2 22 20H2ZM7 11H17L12 20 7 11ZM7 11 17 11M12 2V11" }
                },
                CadIcon::Motion => rsx! {
                    path { d: "M5 5A10 10 0 0 1 21 12M21 6V12H15M19 19A10 10 0 0 1 3 12M3 18V12H9M10 8 16 12 10 16Z" }
                },
                CadIcon::Inspect => rsx! {
                    path { d: "M2 16 16 2 22 8 8 22ZM6 12 9 15M10 8 12 10M14 4 17 7" }
                },
                CadIcon::Manufacturing => rsx! {
                    path { d: "M7 2H17V7L14 10H10L7 7ZM10 10V16H14V10M10 14 14 12M3 15V21H21V15M3 18H7M17 18H21" }
                },
                CadIcon::Render => rsx! {
                    path { d: "M3 7H7L9 4H15L17 7H21V20H3ZM16 13A4 4 0 1 0 8 13 4 4 0 1 0 16 13" }
                },
                CadIcon::Assistant => rsx! {
                    path { d: "M10 2Q11 11 19 12Q11 13 10 22Q9 13 1 12Q9 11 10 2ZM19 2V8M16 5H22" }
                },
                CadIcon::Settings => rsx! {
                    path { d: "M3 6H8M12 6H21M3 18H13M17 18H21M12 6A2 2 0 1 1 8 6 2 2 0 1 1 12 6M17 18A2 2 0 1 1 13 18 2 2 0 1 1 17 18" }
                },
                CadIcon::MoreHorizontal => rsx! {
                    path { d: "M5 12h.2M12 12h.2M19 12h.2" }
                },
                CadIcon::Plus => rsx! {
                    path { d: "M5 12H19M12 5V19" }
                },
                CadIcon::Play => rsx! {
                    path { d: "M6 3 20 12 6 21Z" }
                },
                CadIcon::Support => rsx! {
                    path { d: "M12 3 20 15H4ZM2 15H22M7 15 3 20M13 15 9 20M19 15 15 20" }
                },
                CadIcon::Load => rsx! {
                    path { d: "M3 3V16M12 3V16M21 3V16M1 13 3 16 5 13M9 13 12 16 15 13M19 13 21 16 23 13M2 21H22" }
                },
                CadIcon::Force => rsx! {
                    path { d: "M12 2V19M5 12 12 19 19 12" }
                },
                CadIcon::Target => rsx! {
                    path { d: "M20 12A8 8 0 1 0 4 12 8 8 0 1 0 20 12M1 12H8M16 12H23M12 1V8M12 16V23" }
                },
                CadIcon::Origin => rsx! {
                    path { d: "M5 19V3M5 19H21M5 19 17 7M2 6 5 3 8 6M18 16 21 19 18 22" }
                },
                CadIcon::Parameter => rsx! {
                    path { d: "M5 20Q9 23 10 14L12 6Q13 2 17 4M6 10H16M15 14 21 20M21 14 15 20" }
                },
                CadIcon::Material => rsx! {
                    path { d: "M21 12A9 9 0 1 0 3 12 9 9 0 1 0 21 12M4 15 15 4M7 19 19 7M11 21 21 11" }
                },
                CadIcon::Bolt => rsx! {
                    path { d: "M6 3H18V7H6ZM9 7V21H15V7M9 13 15 10M9 18 15 15" }
                },
                CadIcon::Chart => rsx! {
                    path { d: "M3 3V21H22M7 16 12 10 15 13 21 5" }
                },
                CadIcon::Code => rsx! {
                    path { d: "M7 6 1 12 7 18M17 6 23 12 17 18M14 3 10 21" }
                },
                CadIcon::Fit => rsx! {
                    path { d: "M3 9V3H9M15 3H21V9M3 15V21H9M15 21H21V15M8 12H16M12 8V16" }
                },
                CadIcon::Face => rsx! {
                    path { d: "M4 8 20 3V16L4 21ZM9 11 15 9V13L9 15Z" }
                },
                CadIcon::Stock => rsx! {
                    path { d: "M3 7 12 2 21 7V17L12 22 3 17ZM3 7 12 12 21 7M12 12V22M7 10V18M17 10V18" }
                },
                CadIcon::Extrude => rsx! {
                    path { d: "M3 16 12 12 21 16 12 21ZM12 12V2M8 6 12 2 16 6" }
                },
                CadIcon::CutExtrude => rsx! {
                    path { d: "M3 16 12 12 21 16 12 21ZM12 2V13M8 9 12 13 16 9" }
                },
                CadIcon::Revolve => rsx! {
                    path { d: "M12 2V22M9 5H5V14H9M4 16C-3 9 24 5 21 13Q20 16 15 16M17 13 14 16 17 19" }
                },
                CadIcon::Hole => rsx! {
                    path { d: "M2 8 12 3 22 8V17L12 22 2 17ZM2 8 12 13 22 8M16 8A4 2 0 1 0 8 8 4 2 0 1 0 16 8" }
                },
                CadIcon::Fillet => rsx! {
                    path { d: "M4 3V20H21M9 3Q9 15 21 15" }
                },
                CadIcon::Fillet2d => rsx! {
                    path { d: "M3 14.5 L3 8.5 A5.5 5.5 0 0 1 8.5 3 L14.5 3" }
                    path { d: "M3 8.5 A5.5 5.5 0 0 1 8.5 3", class: "svg-accent", stroke: "currentColor" }
                },
                CadIcon::Chamfer => rsx! {
                    path { d: "M4 3V20H21M9 3V8L16 15H21" }
                },
                CadIcon::Shell => rsx! {
                    rect { x: "2.5", y: "3", width: "13", height: "12", rx: "1.5" }
                    rect { x: "5.5", y: "6", width: "7", height: "6", rx: "0.8", class: "svg-accent", stroke: "currentColor" }
                },
                CadIcon::PatternLinear => rsx! {
                    path { d: "M3 3H10V10H3ZM14 3H21V10H14ZM3 14H10V21H3ZM14 14H21V21H14Z" }
                },
                CadIcon::PatternCircular => rsx! {
                    circle { cx: "9", cy: "9", r: "5.5", stroke_dasharray: "2 2" }
                    circle { cx: "9", cy: "3.5", r: "1.5", fill: "currentColor" }
                    circle { cx: "14.5", cy: "9", r: "1.5", class: "svg-accent", fill: "currentColor", stroke: "none" }
                    circle { cx: "9", cy: "14.5", r: "1.5", class: "svg-accent", fill: "currentColor", stroke: "none" }
                    circle { cx: "3.5", cy: "9", r: "1.5", class: "svg-accent", fill: "currentColor", stroke: "none" }
                },
                CadIcon::Mirror => rsx! {
                    path { d: "M12 2V22M8 6 2 18H8ZM16 6 22 18H16Z" }
                },
                CadIcon::MoveFace => rsx! {
                    rect { x: "3", y: "4", width: "6", height: "10", rx: "1" }
                    line { x1: "9.5", y1: "9", x2: "15.2", y2: "9", class: "svg-accent", stroke: "currentColor" }
                    polyline { points: "12.8,6.5 15.3,9 12.8,11.5", class: "svg-accent", stroke: "currentColor" }
                },
                CadIcon::OffsetFace => rsx! {
                    rect { x: "4.5", y: "5", width: "9", height: "8", rx: "1" }
                    rect { x: "2.2", y: "2.8", width: "13.6", height: "12.4", rx: "1.5", class: "svg-accent", stroke: "currentColor", stroke_dasharray: "2.5 2" }
                },
                CadIcon::DeleteFace => rsx! {
                    rect { x: "3", y: "3.5", width: "12", height: "11", rx: "1" }
                    line { x1: "6.5", y1: "6.5", x2: "11.5", y2: "11.5", class: "svg-danger", stroke: "currentColor" }
                    line { x1: "11.5", y1: "6.5", x2: "6.5", y2: "11.5", class: "svg-danger", stroke: "currentColor" }
                },
                CadIcon::Line => rsx! {
                    line { x1: "3.5", y1: "14.5", x2: "14.5", y2: "3.5" }
                    circle { cx: "3.5", cy: "14.5", r: "1.5", class: "svg-accent", fill: "currentColor", stroke: "none" }
                    circle { cx: "14.5", cy: "3.5", r: "1.5", class: "svg-accent", fill: "currentColor", stroke: "none" }
                },
                CadIcon::Arc => rsx! {
                    path { d: "M3.5 14 A10.5 10.5 0 0 1 14 3.5" }
                    circle { cx: "3.5", cy: "14", r: "1.4", class: "svg-accent", fill: "currentColor", stroke: "none" }
                    circle { cx: "14", cy: "3.5", r: "1.4", class: "svg-accent", fill: "currentColor", stroke: "none" }
                },
                CadIcon::Circle => rsx! {
                    circle { cx: "9", cy: "9", r: "5.8" }
                    circle { cx: "9", cy: "9", r: "1.3", class: "svg-accent", fill: "currentColor", stroke: "none" }
                },
                CadIcon::Rectangle => rsx! {
                    rect { x: "3", y: "4", width: "12", height: "10", rx: "1" }
                    circle { cx: "3", cy: "4", r: "1.3", class: "svg-accent", fill: "currentColor", stroke: "none" }
                    circle { cx: "15", cy: "14", r: "1.3", class: "svg-accent", fill: "currentColor", stroke: "none" }
                },
                CadIcon::Spline => rsx! {
                    path { d: "M3 14 C6 3, 12 15, 15 4" }
                    circle { cx: "3", cy: "14", r: "1.3", class: "svg-accent", fill: "currentColor", stroke: "none" }
                    circle { cx: "9", cy: "9", r: "1.3", class: "svg-accent", fill: "currentColor", stroke: "none" }
                    circle { cx: "15", cy: "4", r: "1.3", class: "svg-accent", fill: "currentColor", stroke: "none" }
                },
                CadIcon::Slot => rsx! {
                    rect { x: "2.5", y: "5.5", width: "13", height: "7", rx: "3.5" }
                    circle { cx: "6", cy: "9", r: "1.2", class: "svg-accent", fill: "currentColor", stroke: "none" }
                    circle { cx: "12", cy: "9", r: "1.2", class: "svg-accent", fill: "currentColor", stroke: "none" }
                },
                CadIcon::Polygon => rsx! {
                    polygon { points: "9,2.5 14.6,5.8 14.6,12.2 9,15.5 3.4,12.2 3.4,5.8" }
                    circle { cx: "9", cy: "9", r: "1.2", class: "svg-accent", fill: "currentColor", stroke: "none" }
                },
                CadIcon::Ellipse => rsx! {
                    ellipse { cx: "9", cy: "9", rx: "6.5", ry: "4" }
                    circle { cx: "9", cy: "9", r: "1.2", class: "svg-accent", fill: "currentColor", stroke: "none" }
                },
                CadIcon::Construction => rsx! {
                    line { x1: "3", y1: "14", x2: "15", y2: "4", stroke_dasharray: "2.5 2.5" }
                    circle { cx: "3", cy: "14", r: "1.3", class: "svg-accent", fill: "currentColor", stroke: "none" }
                    circle { cx: "15", cy: "4", r: "1.3", class: "svg-accent", fill: "currentColor", stroke: "none" }
                },
                CadIcon::ConvertEntities => rsx! {
                    polygon { points: "3,4 11,4 11,11 3,11", stroke_dasharray: "2 1.5" }
                    line { x1: "11", y1: "11", x2: "15.5", y2: "15.5", class: "svg-accent", stroke: "currentColor" }
                    polyline { points: "12,15.5 15.5,15.5 15.5,12", class: "svg-accent", stroke: "currentColor" }
                },
                CadIcon::Trim => rsx! {
                    line { x1: "3", y1: "14", x2: "14", y2: "3" }
                    line { x1: "4", y1: "4", x2: "9", y2: "9", class: "svg-danger", stroke: "currentColor", stroke_dasharray: "2 2" }
                    line { x1: "9", y1: "9", x2: "14.5", y2: "14.5" }
                },
                CadIcon::Extend => rsx! {
                    line { x1: "13.5", y1: "3", x2: "13.5", y2: "15" }
                    line { x1: "3", y1: "9", x2: "9", y2: "9" }
                    line { x1: "9", y1: "9", x2: "13.5", y2: "9", class: "svg-accent", stroke: "currentColor", stroke_dasharray: "2 2" }
                },
                CadIcon::Offset2d => rsx! {
                    path { d: "M3 13 L3 5 L11 5" }
                    path { d: "M6.5 14.5 L6.5 8.5 L14.5 8.5", class: "svg-accent", stroke: "currentColor" }
                },
                CadIcon::Constraint => rsx! {
                    line { x1: "3.5", y1: "14.5", x2: "14.5", y2: "14.5" }
                    line { x1: "3.5", y1: "3.5", x2: "3.5", y2: "14.5" }
                    rect { x: "3.5", y: "10.5", width: "4", height: "4", class: "svg-accent", stroke: "currentColor" }
                },
                CadIcon::Measure => rsx! {
                    line { x1: "3", y1: "13", x2: "15", y2: "5" }
                    line { x1: "3", y1: "10.5", x2: "3", y2: "15.5", class: "svg-accent", stroke: "currentColor" }
                    line { x1: "15", y1: "2.5", x2: "15", y2: "7.5", class: "svg-accent", stroke: "currentColor" }
                },
                CadIcon::Section => rsx! {
                    rect { x: "3", y: "3", width: "12", height: "12", rx: "1" }
                    line { x1: "2", y1: "9", x2: "16", y2: "9", class: "svg-accent", stroke: "currentColor" }
                    line { x1: "5", y1: "12", x2: "8", y2: "9" }
                    line { x1: "9", y1: "12", x2: "12", y2: "9" }
                },
                CadIcon::Undo => rsx! {
                    path { d: "M9 5 3 11 9 17M3 11H15Q21 11 21 19" }
                },
                CadIcon::Redo => rsx! {
                    path { d: "M15 5 21 11 15 17M21 11H9Q3 11 3 19" }
                },
                CadIcon::Search => rsx! {
                    path { d: "M17 10A7 7 0 1 0 3 10 7 7 0 1 0 17 10M15 15 21 21" }
                },
                CadIcon::Sun => rsx! {
                    circle { cx: "9", cy: "9", r: "3.2" }
                    line { x1: "9", y1: "2", x2: "9", y2: "4" }
                    line { x1: "9", y1: "14", x2: "9", y2: "16" }
                    line { x1: "2", y1: "9", x2: "4", y2: "9" }
                    line { x1: "14", y1: "9", x2: "16", y2: "9" }
                },
                CadIcon::Moon => rsx! {
                    path { d: "M20 15A9 9 0 0 1 9 3 9.5 9.5 0 1 0 20 15Z" }
                },
                CadIcon::Export => rsx! {
                    path { d: "M3 11.5 V14.5 H15 V11.5" }
                    line { x1: "9", y1: "11.5", x2: "9", y2: "3.5", class: "svg-accent", stroke: "currentColor" }
                    polyline { points: "6,6.5 9,3.5 12,6.5", class: "svg-accent", stroke: "currentColor" }
                },
                CadIcon::Heal => rsx! {
                    path { d: "M9 3 L14.5 5.5 V9.5 C14.5 12.8 12 14.8 9 15.8 C6 14.8 3.5 12.8 3.5 9.5 V5.5 Z" }
                    line { x1: "9", y1: "6.5", x2: "9", y2: "12", class: "svg-accent", stroke: "currentColor" }
                    line { x1: "6.2", y1: "9.2", x2: "11.8", y2: "9.2", class: "svg-accent", stroke: "currentColor" }
                },
                CadIcon::Lock => rsx! {
                    path { d: "M5 10H19V21H5ZM8 10V7A4 4 0 0 1 16 7V10M12 14V17" }
                },
                CadIcon::Eye => rsx! {
                    path { d: "M2 12Q12 -3 22 12Q12 27 2 12ZM15 12A3 3 0 1 0 9 12 3 3 0 1 0 15 12" }
                },
                CadIcon::EyeOff => rsx! {
                    path { d: "M1.5 9 C3.5 3.8 14.5 3.8 16.5 9" }
                    line { x1: "3", y1: "14.5", x2: "15", y2: "3.5" }
                },
                CadIcon::Check => rsx! {
                    polyline { points: "3.5,9.5 7.2,13.2 14.8,5", class: "svg-success", stroke: "currentColor" }
                },
                CadIcon::Warning => rsx! {
                    polygon { points: "9,2.8 15.8,14.8 2.2,14.8", class: "svg-warning", stroke: "currentColor" }
                    line { x1: "9", y1: "7", x2: "9", y2: "10.8", class: "svg-warning", stroke: "currentColor" }
                    circle { cx: "9", cy: "12.8", r: "0.8", class: "svg-warning", fill: "currentColor", stroke: "none" }
                },
                CadIcon::Error => rsx! {
                    circle { cx: "9", cy: "9", r: "6.2", class: "svg-danger", stroke: "currentColor" }
                    line { x1: "6.5", y1: "6.5", x2: "11.5", y2: "11.5", class: "svg-danger", stroke: "currentColor" }
                    line { x1: "11.5", y1: "6.5", x2: "6.5", y2: "11.5", class: "svg-danger", stroke: "currentColor" }
                },
                CadIcon::Folder => rsx! {
                    path { d: "M2 5H10L12 8H22V20H2ZM2 10H22" }
                },
                CadIcon::ChevronDown => rsx! {
                    path { d: "M6 9 12 15 18 9" }
                },
                CadIcon::ChevronRight => rsx! {
                    path { d: "M9 6 15 12 9 18" }
                },
                CadIcon::Diff => rsx! {
                    rect { x: "2.5", y: "3.5", width: "5.5", height: "11", rx: "1" }
                    rect { x: "10", y: "3.5", width: "5.5", height: "11", rx: "1", class: "svg-accent", stroke: "currentColor" }
                },
                CadIcon::Layers => rsx! {
                    path { d: "M2 7 12 2 22 7 12 12ZM2 12 12 17 22 12M2 17 12 22 22 17" }
                },
                CadIcon::Zen => rsx! {
                    polyline { points: "3,6.5 3,3 6.5,3" }
                    polyline { points: "11.5,3 15,3 15,6.5" }
                    polyline { points: "15,11.5 15,15 11.5,15" }
                    polyline { points: "6.5,15 3,15 3,11.5" }
                },
                CadIcon::Mention => rsx! {
                    circle { cx: "9", cy: "9", r: "2.6" }
                    path { d: "M11.6 9 V10.2 A1.8 1.8 0 0 0 15.2 10.2 V9 A6.2 6.2 0 1 0 12.2 14.3" }
                },
                CadIcon::Rollback => rsx! {
                    line { x1: "9", y1: "3.2", x2: "9", y2: "11.6" }
                    polyline { points: "5.8,8.4 9,11.6 12.2,8.4" }
                    line { x1: "3.5", y1: "14.8", x2: "14.5", y2: "14.8" }
                },
            }
        }
    }
}
