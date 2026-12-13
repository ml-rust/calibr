//! Pure-Rust inline SVG CAD icon system (`18px` / `16px` / `14px`, `stroke-width: 1.5`).

use dioxus_native::prelude::*;
use serde::{Deserialize, Serialize};

/// Canonical vector icon set used across Calibr Studio toolbars, trees, and overlays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CadIcon {
    /// Parametric solid part workspace.
    Part,
    /// Planar 2D constraint sketch workspace.
    Sketch,
    /// Multi-part assembly and mate constraints workspace.
    Assembly,
    /// 2D engineering drawing and GD&T projection workspace.
    Drawing,
    /// Sheet-metal flange, bend, and flat-pattern workspace.
    SheetMetal,
    /// Structural FEA and modal simulation workspace.
    Sim,
    /// Inspection, sectioning, and measurement workspace.
    Inspect,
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
    /// All 59 vector CAD icons in deterministic display order.
    pub const ALL: [Self; 59] = [
        Self::Part,
        Self::Sketch,
        Self::Assembly,
        Self::Drawing,
        Self::SheetMetal,
        Self::Sim,
        Self::Inspect,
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
            Self::Assembly => "Assembly",
            Self::Drawing => "Drawing",
            Self::SheetMetal => "Sheet Metal",
            Self::Sim => "Simulation",
            Self::Inspect => "Inspect",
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

/// Renders a crisp inline SVG for any [`CadIcon`] at `size x size` pixels.
#[component]
pub fn CadIconSvg(icon: CadIcon, #[props(default = 16)] size: u32) -> Element {
    let dim = format!("{size}");
    rsx! {
        svg {
            width: "{dim}",
            height: "{dim}",
            view_box: "0 0 18 18",
            fill: "none",
            xmlns: "http://www.w3.org/2000/svg",
            stroke: "currentColor",
            stroke_width: "1.5",
            stroke_linecap: "round",
            stroke_linejoin: "round",
            match icon {
                CadIcon::Part | CadIcon::Cube => rsx! {
                    polygon { points: "9,2 15.5,5.5 15.5,12.5 9,16 2.5,12.5 2.5,5.5" }
                    polyline { points: "2.5,5.5 9,9 15.5,5.5" }
                    line { x1: "9", y1: "9", x2: "9", y2: "16" }
                },
                CadIcon::Sketch => rsx! {
                    rect { x: "3", y: "3", width: "12", height: "12", rx: "1.5" }
                    line { x1: "3", y1: "12", x2: "15", y2: "6" }
                    circle { cx: "6", cy: "10.5", r: "1.2", class: "svg-accent", fill: "currentColor", stroke: "none" }
                    circle { cx: "12", cy: "7.5", r: "1.2", class: "svg-accent", fill: "currentColor", stroke: "none" }
                },
                CadIcon::Assembly => rsx! {
                    polygon { points: "6,2.5 10.5,5 10.5,10 6,12.5 1.5,10 1.5,5" }
                    polygon { points: "12,6 16.5,8.5 16.5,13.5 12,16 7.5,13.5 7.5,8.5", class: "svg-accent", stroke: "currentColor" }
                },
                CadIcon::Drawing => rsx! {
                    rect { x: "2.5", y: "3", width: "13", height: "12", rx: "1" }
                    line { x1: "2.5", y1: "11.5", x2: "15.5", y2: "11.5" }
                    line { x1: "10", y1: "11.5", x2: "10", y2: "15" }
                    circle { cx: "7.5", cy: "7.2", r: "2.2" }
                },
                CadIcon::SheetMetal => rsx! {
                    polyline { points: "2.5,13 7.5,13 10.5,5 15.5,5" }
                    line { x1: "7.5", y1: "13", x2: "7.5", y2: "15.5", class: "svg-accent", stroke: "currentColor" }
                    line { x1: "10.5", y1: "2.5", x2: "10.5", y2: "5", class: "svg-accent", stroke: "currentColor" }
                },
                CadIcon::Sim => rsx! {
                    polygon { points: "9,2.5 15.5,14 2.5,14" }
                    line { x1: "9", y1: "2.5", x2: "9", y2: "14" }
                    line { x1: "5.8", y1: "8.2", x2: "12.2", y2: "8.2", class: "svg-accent", stroke: "currentColor" }
                },
                CadIcon::Inspect => rsx! {
                    circle { cx: "8", cy: "8", r: "4.8" }
                    line { x1: "11.6", y1: "11.6", x2: "15.5", y2: "15.5" }
                    line { x1: "6", y1: "8", x2: "10", y2: "8", class: "svg-accent", stroke: "currentColor" }
                    line { x1: "8", y1: "6", x2: "8", y2: "10", class: "svg-accent", stroke: "currentColor" }
                },
                CadIcon::Extrude => rsx! {
                    rect { x: "3", y: "10.5", width: "12", height: "4.5", rx: "1" }
                    line { x1: "9", y1: "10.5", x2: "9", y2: "3", class: "svg-accent", stroke: "currentColor" }
                    polyline { points: "6,5.8 9,2.8 12,5.8", class: "svg-accent", stroke: "currentColor" }
                },
                CadIcon::CutExtrude => rsx! {
                    rect { x: "3", y: "3.5", width: "12", height: "11", rx: "1" }
                    line { x1: "9", y1: "4.5", x2: "9", y2: "12", class: "svg-cut", stroke: "currentColor" }
                    polyline { points: "6.2,9.2 9,12.2 11.8,9.2", class: "svg-cut", stroke: "currentColor" }
                },
                CadIcon::Revolve => rsx! {
                    line { x1: "4", y1: "2.5", x2: "4", y2: "15.5", stroke_dasharray: "2 2" }
                    path { d: "M6.5 4.5 C12.5 4.5 14.5 7 14.5 9 C14.5 11 12.5 13.5 6.5 13.5", class: "svg-accent", stroke: "currentColor" }
                    polyline { points: "8.5,11.5 6.3,13.5 8.8,15" }
                },
                CadIcon::Hole => rsx! {
                    ellipse { cx: "9", cy: "5.2", rx: "4.8", ry: "2.2" }
                    line { x1: "4.2", y1: "5.2", x2: "4.2", y2: "12.8" }
                    line { x1: "13.8", y1: "5.2", x2: "13.8", y2: "12.8" }
                    path { d: "M4.2 12.8 A4.8 2.2 0 0 0 13.8 12.8" }
                },
                CadIcon::Fillet | CadIcon::Fillet2d => rsx! {
                    path { d: "M3 14.5 L3 8.5 A5.5 5.5 0 0 1 8.5 3 L14.5 3" }
                    path { d: "M3 8.5 A5.5 5.5 0 0 1 8.5 3", class: "svg-accent", stroke: "currentColor" }
                },
                CadIcon::Chamfer => rsx! {
                    polyline { points: "3,14.5 3,8 8,3 14.5,3" }
                    line { x1: "3", y1: "8", x2: "8", y2: "3", class: "svg-accent", stroke: "currentColor" }
                },
                CadIcon::Shell => rsx! {
                    rect { x: "2.5", y: "3", width: "13", height: "12", rx: "1.5" }
                    rect { x: "5.5", y: "6", width: "7", height: "6", rx: "0.8", class: "svg-accent", stroke: "currentColor" }
                },
                CadIcon::PatternLinear => rsx! {
                    rect { x: "2.5", y: "3", width: "4.5", height: "4.5", rx: "0.8" }
                    rect { x: "11", y: "3", width: "4.5", height: "4.5", rx: "0.8", class: "svg-accent", stroke: "currentColor" }
                    rect { x: "2.5", y: "10.5", width: "4.5", height: "4.5", rx: "0.8", class: "svg-accent", stroke: "currentColor" }
                    rect { x: "11", y: "10.5", width: "4.5", height: "4.5", rx: "0.8", class: "svg-accent", stroke: "currentColor" }
                },
                CadIcon::PatternCircular => rsx! {
                    circle { cx: "9", cy: "9", r: "5.5", stroke_dasharray: "2 2" }
                    circle { cx: "9", cy: "3.5", r: "1.5", fill: "currentColor" }
                    circle { cx: "14.5", cy: "9", r: "1.5", class: "svg-accent", fill: "currentColor", stroke: "none" }
                    circle { cx: "9", cy: "14.5", r: "1.5", class: "svg-accent", fill: "currentColor", stroke: "none" }
                    circle { cx: "3.5", cy: "9", r: "1.5", class: "svg-accent", fill: "currentColor", stroke: "none" }
                },
                CadIcon::Mirror => rsx! {
                    line { x1: "9", y1: "2.5", x2: "9", y2: "15.5", stroke_dasharray: "2 2" }
                    polygon { points: "3,5 7,9 3,13" }
                    polygon { points: "15,5 11,9 15,13", class: "svg-accent", stroke: "currentColor" }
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
                    path { d: "M6 6.5 L3 9.5 L6 12.5" }
                    path { d: "M3.5 9.5 H11.5 A3.5 3.5 0 0 1 11.5 15 H8" }
                },
                CadIcon::Redo => rsx! {
                    path { d: "M12 6.5 L15 9.5 L12 12.5" }
                    path { d: "M14.5 9.5 H6.5 A3.5 3.5 0 0 0 6.5 15 H10" }
                },
                CadIcon::Search => rsx! {
                    circle { cx: "8", cy: "8", r: "4.8" }
                    line { x1: "11.6", y1: "11.6", x2: "15.2", y2: "15.2" }
                },
                CadIcon::Sun => rsx! {
                    circle { cx: "9", cy: "9", r: "3.2" }
                    line { x1: "9", y1: "2", x2: "9", y2: "4" }
                    line { x1: "9", y1: "14", x2: "9", y2: "16" }
                    line { x1: "2", y1: "9", x2: "4", y2: "9" }
                    line { x1: "14", y1: "9", x2: "16", y2: "9" }
                },
                CadIcon::Moon => rsx! {
                    path { d: "M13.5 11.5 A5.5 5.5 0 1 1 6.5 4.5 A4.5 4.5 0 0 0 13.5 11.5 Z" }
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
                    rect { x: "4", y: "8.2", width: "10", height: "6.8", rx: "1.2" }
                    path { d: "M6.2 8.2 V6 A2.8 2.8 0 0 1 11.8 6 V8.2" }
                },
                CadIcon::Eye => rsx! {
                    path { d: "M1.5 9 C3.5 3.2 14.5 3.2 16.5 9 C14.5 14.8 3.5 14.8 1.5 9 Z" }
                    circle { cx: "9", cy: "9", r: "2.25" }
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
                    path { d: "M2.5 5 H7 L8.5 6.8 H15.5 V14 H2.5 Z" }
                },
                CadIcon::ChevronDown => rsx! {
                    polyline { points: "4.5,6.8 9,11.3 13.5,6.8" }
                },
                CadIcon::ChevronRight => rsx! {
                    polyline { points: "6.8,4.5 11.3,9 6.8,13.5" }
                },
                CadIcon::Diff => rsx! {
                    rect { x: "2.5", y: "3.5", width: "5.5", height: "11", rx: "1" }
                    rect { x: "10", y: "3.5", width: "5.5", height: "11", rx: "1", class: "svg-accent", stroke: "currentColor" }
                },
                CadIcon::Layers => rsx! {
                    polygon { points: "9,3 15.5,6.5 9,10 2.5,6.5" }
                    polyline { points: "2.5,10 9,13.5 15.5,10" }
                    polyline { points: "2.5,13 9,16.5 15.5,13", class: "svg-accent", stroke: "currentColor" }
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
