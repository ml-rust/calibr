//! Geometric `18x18` vector CAD icons drawn with `tiny-skia` strokes and minimal accents.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use serde::{Deserialize, Serialize};
use tiny_skia::{
    FillRule, LineCap, LineJoin, Paint, PathBuilder, PixmapMut, Rect, Stroke, StrokeDash, Transform,
};

/// Canonical vector icon set used across Calibr Studio toolbars, trees, and overlays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CadIcon {
    /// Parametric solid part workspace.
    Part,
    /// Planar 2D constraint sketch workspace.
    Sketch,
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
}

impl CadIcon {
    /// All 46 vector CAD icons in deterministic display order.
    pub const ALL: [Self; 46] = [
        Self::Part,
        Self::Sketch,
        Self::Inspect,
        Self::Extrude,
        Self::CutExtrude,
        Self::Revolve,
        Self::Hole,
        Self::Fillet,
        Self::Chamfer,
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
    ];

    /// Short human-readable command name used in tooltips, palettes, and feature trees.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Part => "Part",
            Self::Sketch => "Sketch",
            Self::Inspect => "Inspect",
            Self::Extrude => "Extrude",
            Self::CutExtrude => "Cut Extrude",
            Self::Revolve => "Revolve",
            Self::Hole => "Hole",
            Self::Fillet => "Fillet Edge",
            Self::Chamfer => "Chamfer Edge",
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
            Self::Spline => "NURBS Spline",
            Self::Trim => "Trim",
            Self::Extend => "Extend",
            Self::Offset2d => "Offset 2D",
            Self::Fillet2d => "Sketch Fillet",
            Self::Constraint => "Add Constraint",
            Self::Measure => "Measure",
            Self::Section => "Section View",
            Self::Undo => "Undo",
            Self::Redo => "Redo",
            Self::Search => "Command Palette",
            Self::Sun => "Studio Light Theme",
            Self::Moon => "Dark Theme",
            Self::Export => "Export Model",
            Self::Heal => "Heal & Sew STEP",
            Self::Lock => "Release Lock",
            Self::Eye => "Show Body",
            Self::EyeOff => "Hide Body",
            Self::Check => "Check Topology",
            Self::Warning => "Warning",
            Self::Error => "Error Detail",
            Self::Folder => "Open File",
            Self::ChevronDown => "Collapse",
            Self::ChevronRight => "Expand",
            Self::Cube => "Shading Mode",
            Self::Diff => "CST Diff",
            Self::Layers => "Configurations",
        }
    }

    /// Keyboard shortcut shown in tooltips and the `Ctrl+K` command palette.
    #[must_use]
    pub const fn shortcut(self) -> &'static str {
        match self {
            Self::Part => "1",
            Self::Sketch => "S",
            Self::Inspect => "3",
            Self::Extrude => "E",
            Self::CutExtrude => "Shift+E",
            Self::Revolve => "R",
            Self::Hole => "H",
            Self::Fillet => "F",
            Self::Chamfer => "K",
            Self::PatternLinear => "P",
            Self::PatternCircular => "Shift+P",
            Self::Mirror => "M",
            Self::MoveFace => "G",
            Self::OffsetFace => "O",
            Self::DeleteFace => "Del",
            Self::Line => "L",
            Self::Arc => "A",
            Self::Circle => "C",
            Self::Rectangle => "R",
            Self::Spline => "N",
            Self::Trim => "T",
            Self::Extend => "X",
            Self::Offset2d => "O",
            Self::Fillet2d => "F",
            Self::Constraint => "D",
            Self::Measure => "I",
            Self::Section => "Alt+S",
            Self::Undo => "Ctrl+Z",
            Self::Redo => "Ctrl+Y",
            Self::Search => "Ctrl+K",
            Self::Sun | Self::Moon => "Ctrl+T",
            Self::Export => "Ctrl+E",
            Self::Heal => "Alt+H",
            Self::Lock => "Alt+L",
            Self::Eye | Self::EyeOff => "V",
            Self::Check => "F9",
            Self::Warning => "F8",
            Self::Error => "F7",
            Self::Folder => "Ctrl+O",
            Self::ChevronDown | Self::ChevronRight => "Space",
            Self::Cube => "Z",
            Self::Diff => "Alt+D",
            Self::Layers => "Ctrl+G",
        }
    }

    /// One-sentence tooltip explanation displayed on toolbar hover.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Part => "Switch to 3D parametric B-Rep modeling tools.",
            Self::Sketch => "Edit 2D constrained profiles on a planar datum or face.",
            Self::Inspect => "Inspect curvature, sections, measurements, and topology.",
            Self::Extrude => "Extrude closed 2D profiles into solid bosses with PTN tracking.",
            Self::CutExtrude => "Subtract an extruded profile volume from target solid bodies.",
            Self::Revolve => "Revolve planar profiles around an axis into quadric solids.",
            Self::Hole => "Cut simple, drilled, counterbored, or countersunk bores.",
            Self::Fillet => "Apply rolling-ball tangent fillets along selected B-Rep edges.",
            Self::Chamfer => "Cut symmetric or asymmetric beveled chamfers along edges.",
            Self::PatternLinear => "Repeat solids or features evenly along a linear vector.",
            Self::PatternCircular => "Array features angularly around a datum axis.",
            Self::Mirror => "Mirror geometry symmetrically across a reference plane.",
            Self::MoveFace => "Translate planar B-Rep faces directly with intact PTN.",
            Self::OffsetFace => "Grow or shrink B-Rep faces smoothly along surface normals.",
            Self::DeleteFace => "Remove pockets or bosses and heal surrounding solid faces.",
            Self::Line => "Sketch a straight line segment with endpoint snapping.",
            Self::Arc => "Sketch a tangent or three-point circular arc segment.",
            Self::Circle => "Sketch a full circle constrained by center and radius.",
            Self::Rectangle => "Sketch an orthogonal rectangle with auto-constraints.",
            Self::Spline => "Sketch a smooth clamped rational 2D NURBS spline.",
            Self::Trim => "Trim intersecting curve spans back to nearest junctions.",
            Self::Extend => "Extend open sketch curves along tangent rays to boundaries.",
            Self::Offset2d => "Create a parallel offset chain at fixed signed distance.",
            Self::Fillet2d => "Blend a sharp 2D sketch corner with a tangent circular arc.",
            Self::Constraint => "Apply geometric or dimensional sketch constraints.",
            Self::Measure => "Query exact distance, XYZ deltas, and dihedral angles.",
            Self::Section => "Slice solids interactively with up to six cross-section planes.",
            Self::Undo => "Revert the latest atomic edit from the undo ring.",
            Self::Redo => "Re-apply the most recently undone atomic CST edit.",
            Self::Search => "Open fuzzy command launcher across tools and configurations.",
            Self::Sun => "Switch viewport and UI chrome to high-contrast Studio Light.",
            Self::Moon => "Switch viewport and UI chrome to default Engineering Dark.",
            Self::Export => "Export B-Rep STEP, meshes (STL/3MF/OBJ/GLB), or DXF/SVG.",
            Self::Heal => "Repair gaps, flipped normals, and missing pcurves on STEP shells.",
            Self::Lock => "Toggle engineering release lock state and ECO workflow.",
            Self::Eye => "Toggle solid or surface body visibility in the 3D viewport.",
            Self::EyeOff => "Body hidden; click to restore visibility in the 3D viewport.",
            Self::Check => "Run Euler-Poincare, manifold, and BLAKE3 integrity checks.",
            Self::Warning => "Inspect redundant constraints or non-fatal STEP warnings.",
            Self::Error => "Inspect blocking PTN, cycle, or kernel diagnostic details.",
            Self::Folder => "Open a local .calibr document or STEP file.",
            Self::ChevronDown => "Collapse section rows in the navigation dock.",
            Self::ChevronRight => "Expand section rows in the navigation dock.",
            Self::Cube => "Switch viewport diagnostic and B-Rep shading modes.",
            Self::Diff => "Compare Git .calibr revisions and 3D volume deltas.",
            Self::Layers => "Switch between FamilyTable part configurations.",
        }
    }
}

/// Draws a geometric `CadIcon` scaled from its canonical `18x18` grid to `[x, y, size, size]`.
#[allow(clippy::too_many_arguments)]
pub fn draw_icon(
    pixmap: &mut PixmapMut<'_>,
    icon: CadIcon,
    x: f32,
    y: f32,
    size: f32,
    fg: [u8; 4],
    add_accent: [u8; 4],
    cut_accent: [u8; 4],
) {
    if size <= 1.0 {
        return;
    }
    let scale = size / 18.0;
    let xf = Transform::from_row(scale, 0.0, 0.0, scale, x, y);
    let stroke_w = 1.5 * (18.0 / size).clamp(0.82, 1.25);
    let thin_w = (stroke_w * 0.80).max(0.9);
    let muted = [fg[0], fg[1], fg[2], (f32::from(fg[3]) * 0.45) as u8];

    match icon {
        CadIcon::Part | CadIcon::Cube => {
            stroke_poly(
                pixmap,
                &[
                    [9.0, 2.2],
                    [15.2, 5.6],
                    [15.2, 12.4],
                    [9.0, 15.8],
                    [2.8, 12.4],
                    [2.8, 5.6],
                ],
                true,
                fg,
                stroke_w,
                xf,
            );
            let seam_col = if matches!(icon, CadIcon::Cube) {
                add_accent
            } else {
                fg
            };
            stroke_poly(
                pixmap,
                &[[2.8, 5.6], [9.0, 9.0], [15.2, 5.6]],
                false,
                seam_col,
                thin_w,
                xf,
            );
            stroke_seg(pixmap, [9.0, 9.0], [9.0, 15.8], fg, thin_w, xf);
        }
        CadIcon::Sketch => {
            stroke_poly(
                pixmap,
                &[[2.6, 13.8], [5.8, 4.2], [15.4, 4.2], [12.2, 13.8]],
                true,
                fg,
                stroke_w,
                xf,
            );
            stroke_ring(pixmap, [9.0, 9.0], 2.5, add_accent, thin_w, xf);
            fill_disc(pixmap, [9.0, 9.0], 1.1, fg, xf);
        }
        CadIcon::Inspect => {
            stroke_seg(pixmap, [3.2, 3.5], [3.2, 14.5], fg, stroke_w, xf);
            stroke_seg(pixmap, [3.2, 5.0], [13.5, 5.0], fg, stroke_w, xf);
            stroke_seg(pixmap, [7.8, 3.0], [7.8, 9.5], add_accent, stroke_w, xf);
            stroke_ring(pixmap, [12.0, 11.5], 3.0, fg, stroke_w, xf);
            stroke_seg(pixmap, [14.2, 13.7], [15.8, 15.3], fg, stroke_w, xf);
        }
        CadIcon::Extrude => {
            stroke_poly(
                pixmap,
                &[[3.0, 11.2], [9.0, 8.2], [15.0, 11.2], [9.0, 14.2]],
                true,
                fg,
                stroke_w,
                xf,
            );
            stroke_seg(pixmap, [3.0, 11.2], [3.0, 14.2], muted, thin_w, xf);
            stroke_seg(pixmap, [15.0, 11.2], [15.0, 14.2], muted, thin_w, xf);
            stroke_seg(pixmap, [9.0, 14.2], [9.0, 15.6], muted, thin_w, xf);
            stroke_seg(pixmap, [9.0, 9.6], [9.0, 2.5], add_accent, stroke_w, xf);
            stroke_poly(
                pixmap,
                &[[6.2, 5.2], [9.0, 2.4], [11.8, 5.2]],
                false,
                add_accent,
                stroke_w,
                xf,
            );
        }
        CadIcon::CutExtrude => {
            stroke_poly(
                pixmap,
                &[
                    [2.8, 12.8],
                    [5.4, 12.8],
                    [5.4, 15.2],
                    [12.6, 15.2],
                    [12.6, 12.8],
                    [15.2, 12.8],
                ],
                false,
                fg,
                stroke_w,
                xf,
            );
            stroke_seg(pixmap, [9.0, 2.5], [9.0, 12.0], cut_accent, stroke_w, xf);
            stroke_poly(
                pixmap,
                &[[6.2, 9.2], [9.0, 12.2], [11.8, 9.2]],
                false,
                cut_accent,
                stroke_w,
                xf,
            );
        }
        CadIcon::Revolve => {
            stroke_dashed(
                pixmap,
                [5.0, 2.4],
                [5.0, 15.6],
                muted,
                thin_w,
                &[2.2, 2.0],
                xf,
            );
            stroke_poly(
                pixmap,
                &[
                    [9.2, 3.8],
                    [14.5, 3.8],
                    [14.5, 9.0],
                    [11.2, 9.0],
                    [11.2, 14.2],
                    [9.2, 14.2],
                ],
                true,
                fg,
                stroke_w,
                xf,
            );
            stroke_arc(
                pixmap,
                [7.2, 13.0],
                4.6,
                0.2,
                PI * 1.35,
                add_accent,
                thin_w,
                xf,
            );
            fill_disc(pixmap, [3.2, 11.2], 1.2, add_accent, xf);
        }
        CadIcon::Hole => {
            stroke_poly(pixmap, &[[2.6, 5.6], [15.4, 5.6]], false, fg, stroke_w, xf);
            stroke_poly(
                pixmap,
                &[
                    [4.4, 5.6],
                    [4.4, 9.2],
                    [6.6, 9.2],
                    [6.6, 14.2],
                    [9.0, 15.8],
                    [11.4, 14.2],
                    [11.4, 9.2],
                    [13.6, 9.2],
                    [13.6, 5.6],
                ],
                false,
                fg,
                stroke_w,
                xf,
            );
            stroke_dashed(
                pixmap,
                [9.0, 2.4],
                [9.0, 15.5],
                cut_accent,
                thin_w,
                &[2.2, 1.8],
                xf,
            );
        }
        CadIcon::Fillet => {
            stroke_seg(pixmap, [3.2, 14.2], [3.2, 9.5], fg, stroke_w, xf);
            stroke_seg(pixmap, [9.5, 3.2], [14.2, 3.2], fg, stroke_w, xf);
            stroke_arc(
                pixmap,
                [9.5, 9.5],
                6.3,
                PI,
                FRAC_PI_2,
                add_accent,
                stroke_w * 1.15,
                xf,
            );
            stroke_dashed(
                pixmap,
                [3.2, 9.5],
                [3.2, 3.2],
                muted,
                thin_w,
                &[1.8, 1.8],
                xf,
            );
            stroke_dashed(
                pixmap,
                [3.2, 3.2],
                [9.5, 3.2],
                muted,
                thin_w,
                &[1.8, 1.8],
                xf,
            );
            stroke_seg(pixmap, [11.5, 11.5], [14.8, 14.8], muted, thin_w, xf);
        }
        CadIcon::Chamfer => {
            stroke_seg(pixmap, [3.2, 14.5], [3.2, 8.2], fg, stroke_w, xf);
            stroke_seg(pixmap, [8.2, 3.2], [14.5, 3.2], fg, stroke_w, xf);
            stroke_seg(
                pixmap,
                [3.2, 8.2],
                [8.2, 3.2],
                add_accent,
                stroke_w * 1.15,
                xf,
            );
            stroke_dashed(
                pixmap,
                [3.2, 8.2],
                [3.2, 3.2],
                muted,
                thin_w,
                &[1.8, 1.8],
                xf,
            );
            stroke_dashed(
                pixmap,
                [3.2, 3.2],
                [8.2, 3.2],
                muted,
                thin_w,
                &[1.8, 1.8],
                xf,
            );
        }
        CadIcon::PatternLinear => {
            stroke_rect(pixmap, [2.6, 10.6, 4.6, 4.6], fg, stroke_w, xf);
            stroke_rect(pixmap, [6.8, 6.6, 4.6, 4.6], add_accent, stroke_w, xf);
            stroke_rect(pixmap, [11.0, 2.6, 4.6, 4.6], add_accent, stroke_w, xf);
        }
        CadIcon::PatternCircular => {
            stroke_ring(pixmap, [9.0, 9.0], 4.8, muted, thin_w, xf);
            fill_disc(pixmap, [9.0, 9.0], 1.5, fg, xf);
            for (ang, col) in [
                (-FRAC_PI_2, fg),
                (0.0, add_accent),
                (FRAC_PI_2, add_accent),
                (PI, add_accent),
            ] {
                let (s, c) = ang.sin_cos();
                fill_disc(pixmap, [9.0 + 4.8 * c, 9.0 + 4.8 * s], 2.0, col, xf);
            }
        }
        CadIcon::Mirror => {
            stroke_dashed(
                pixmap,
                [9.0, 2.2],
                [9.0, 15.8],
                muted,
                thin_w,
                &[2.2, 1.8],
                xf,
            );
            stroke_poly(
                pixmap,
                &[[2.6, 13.8], [6.8, 13.8], [6.8, 4.4]],
                true,
                fg,
                stroke_w,
                xf,
            );
            stroke_poly(
                pixmap,
                &[[15.4, 13.8], [11.2, 13.8], [11.2, 4.4]],
                true,
                add_accent,
                stroke_w,
                xf,
            );
        }
        CadIcon::MoveFace => {
            stroke_poly(
                pixmap,
                &[[2.8, 5.2], [9.8, 3.2], [9.8, 12.8], [2.8, 14.8]],
                true,
                muted,
                thin_w,
                xf,
            );
            stroke_poly(
                pixmap,
                &[[8.4, 5.2], [15.4, 3.2], [15.4, 12.8], [8.4, 14.8]],
                true,
                add_accent,
                stroke_w,
                xf,
            );
            stroke_seg(pixmap, [4.5, 9.0], [11.8, 9.0], fg, stroke_w, xf);
            stroke_poly(
                pixmap,
                &[[10.0, 7.2], [12.0, 9.0], [10.0, 10.8]],
                false,
                fg,
                stroke_w,
                xf,
            );
        }
        CadIcon::OffsetFace => {
            stroke_rect(pixmap, [5.4, 5.4, 7.2, 7.2], fg, stroke_w, xf);
            stroke_rect(pixmap, [2.6, 2.6, 12.8, 12.8], add_accent, thin_w, xf);
            stroke_seg(pixmap, [11.2, 6.8], [14.4, 3.6], add_accent, thin_w, xf);
        }
        CadIcon::DeleteFace => {
            stroke_rect(pixmap, [3.2, 3.2, 11.6, 11.6], fg, stroke_w, xf);
            stroke_seg(pixmap, [5.6, 5.6], [12.4, 12.4], cut_accent, stroke_w, xf);
            stroke_seg(pixmap, [12.4, 5.6], [5.6, 12.4], cut_accent, stroke_w, xf);
        }
        CadIcon::Line => {
            stroke_seg(pixmap, [4.2, 13.8], [13.8, 4.2], fg, stroke_w, xf);
            fill_disc(pixmap, [4.2, 13.8], 2.0, add_accent, xf);
            fill_disc(pixmap, [13.8, 4.2], 2.0, add_accent, xf);
        }
        CadIcon::Arc => {
            stroke_arc(pixmap, [13.5, 13.5], 9.2, PI, 1.5 * PI, fg, stroke_w, xf);
            fill_disc(pixmap, [13.5, 13.5], 1.5, add_accent, xf);
            fill_disc(pixmap, [4.3, 13.5], 1.7, fg, xf);
            fill_disc(pixmap, [13.5, 4.3], 1.7, fg, xf);
        }
        CadIcon::Circle => {
            stroke_ring(pixmap, [9.0, 9.0], 5.6, fg, stroke_w, xf);
            fill_disc(pixmap, [9.0, 9.0], 1.6, add_accent, xf);
        }
        CadIcon::Rectangle => {
            stroke_rect(pixmap, [3.2, 4.4, 11.6, 9.2], fg, stroke_w, xf);
            fill_disc(pixmap, [3.2, 4.4], 1.7, add_accent, xf);
            fill_disc(pixmap, [14.8, 13.6], 1.7, add_accent, xf);
        }
        CadIcon::Spline => {
            let mut pb = PathBuilder::new();
            pb.move_to(3.0, 13.5);
            pb.cubic_to(4.2, 3.5, 13.8, 14.5, 15.0, 4.5);
            if let Some(path) = pb.finish() {
                stroke_path(pixmap, &path, fg, stroke_w, None, xf);
            }
            stroke_dashed(
                pixmap,
                [3.0, 13.5],
                [4.5, 4.8],
                muted,
                thin_w,
                &[1.5, 1.5],
                xf,
            );
            fill_disc(pixmap, [4.5, 4.8], 1.6, add_accent, xf);
            fill_disc(pixmap, [13.5, 13.2], 1.6, add_accent, xf);
            fill_disc(pixmap, [3.0, 13.5], 1.5, fg, xf);
            fill_disc(pixmap, [15.0, 4.5], 1.5, fg, xf);
        }
        CadIcon::Trim => {
            stroke_seg(pixmap, [8.5, 2.8], [8.5, 15.2], fg, stroke_w, xf);
            stroke_seg(pixmap, [2.8, 9.0], [8.5, 9.0], fg, stroke_w, xf);
            stroke_dashed(
                pixmap,
                [9.8, 9.0],
                [15.2, 9.0],
                cut_accent,
                stroke_w,
                &[2.0, 1.8],
                xf,
            );
        }
        CadIcon::Extend => {
            stroke_seg(pixmap, [14.5, 2.8], [14.5, 15.2], fg, stroke_w, xf);
            stroke_seg(pixmap, [2.8, 9.0], [8.5, 9.0], fg, stroke_w, xf);
            stroke_dashed(
                pixmap,
                [8.5, 9.0],
                [13.5, 9.0],
                add_accent,
                stroke_w,
                &[2.0, 1.6],
                xf,
            );
            stroke_poly(
                pixmap,
                &[[11.8, 7.0], [13.8, 9.0], [11.8, 11.0]],
                false,
                add_accent,
                thin_w,
                xf,
            );
        }
        CadIcon::Offset2d => {
            stroke_arc(pixmap, [9.0, 11.5], 3.2, PI, TAU, fg, stroke_w, xf);
            stroke_arc(pixmap, [9.0, 11.5], 6.2, PI, TAU, add_accent, stroke_w, xf);
            stroke_seg(pixmap, [9.0, 8.3], [9.0, 5.3], add_accent, thin_w, xf);
        }
        CadIcon::Fillet2d => {
            stroke_seg(pixmap, [3.4, 14.5], [3.4, 8.5], fg, stroke_w, xf);
            stroke_seg(pixmap, [8.5, 3.4], [14.5, 3.4], fg, stroke_w, xf);
            stroke_arc(
                pixmap,
                [8.5, 8.5],
                5.1,
                PI,
                1.5 * PI,
                add_accent,
                stroke_w,
                xf,
            );
        }
        CadIcon::Constraint => {
            stroke_seg(pixmap, [3.4, 13.8], [14.6, 13.8], fg, stroke_w, xf);
            stroke_seg(pixmap, [9.0, 3.4], [9.0, 13.8], fg, stroke_w, xf);
            stroke_poly(
                pixmap,
                &[[9.0, 9.8], [12.6, 9.8], [12.6, 13.8]],
                false,
                add_accent,
                thin_w,
                xf,
            );
        }
        CadIcon::Measure => {
            stroke_seg(pixmap, [3.0, 5.0], [3.0, 13.0], fg, stroke_w, xf);
            stroke_seg(pixmap, [15.0, 5.0], [15.0, 13.0], fg, stroke_w, xf);
            stroke_seg(pixmap, [3.4, 9.0], [14.6, 9.0], add_accent, stroke_w, xf);
            stroke_poly(
                pixmap,
                &[[5.5, 7.0], [3.5, 9.0], [5.5, 11.0]],
                false,
                add_accent,
                thin_w,
                xf,
            );
            stroke_poly(
                pixmap,
                &[[12.5, 7.0], [14.5, 9.0], [12.5, 11.0]],
                false,
                add_accent,
                thin_w,
                xf,
            );
        }
        CadIcon::Section => {
            stroke_poly(
                pixmap,
                &[[3.0, 3.5], [8.5, 3.5], [8.5, 14.5], [3.0, 14.5]],
                true,
                fg,
                stroke_w,
                xf,
            );
            stroke_seg(pixmap, [4.2, 8.2], [7.8, 4.6], add_accent, thin_w, xf);
            stroke_seg(pixmap, [4.2, 12.2], [7.8, 8.6], add_accent, thin_w, xf);
            stroke_seg(pixmap, [10.8, 2.2], [10.8, 15.8], cut_accent, stroke_w, xf);
            stroke_dashed(
                pixmap,
                [10.8, 3.5],
                [15.2, 3.5],
                muted,
                thin_w,
                &[1.8, 1.8],
                xf,
            );
            stroke_dashed(
                pixmap,
                [15.2, 3.5],
                [15.2, 14.5],
                muted,
                thin_w,
                &[1.8, 1.8],
                xf,
            );
            stroke_dashed(
                pixmap,
                [15.2, 14.5],
                [10.8, 14.5],
                muted,
                thin_w,
                &[1.8, 1.8],
                xf,
            );
        }
        CadIcon::Undo => {
            stroke_arc(
                pixmap,
                [10.0, 10.6],
                4.2,
                -FRAC_PI_2,
                0.45 * PI,
                fg,
                stroke_w,
                xf,
            );
            stroke_seg(pixmap, [4.2, 6.4], [10.2, 6.4], fg, stroke_w, xf);
            stroke_poly(
                pixmap,
                &[[6.5, 3.8], [3.9, 6.4], [6.5, 9.0]],
                false,
                fg,
                stroke_w,
                xf,
            );
        }
        CadIcon::Redo => {
            stroke_arc(
                pixmap,
                [8.0, 10.6],
                4.2,
                0.55 * PI,
                1.5 * PI,
                fg,
                stroke_w,
                xf,
            );
            stroke_seg(pixmap, [7.8, 6.4], [13.8, 6.4], fg, stroke_w, xf);
            stroke_poly(
                pixmap,
                &[[11.5, 3.8], [14.1, 6.4], [11.5, 9.0]],
                false,
                fg,
                stroke_w,
                xf,
            );
        }
        CadIcon::Search => {
            stroke_ring(pixmap, [7.8, 7.8], 4.4, fg, stroke_w, xf);
            stroke_seg(pixmap, [11.0, 11.0], [14.8, 14.8], fg, stroke_w * 1.15, xf);
        }
        CadIcon::Sun => {
            stroke_ring(pixmap, [9.0, 9.0], 3.3, fg, stroke_w, xf);
            for k in 0..8 {
                let ang = (k as f32) * (TAU / 8.0);
                let (s, c) = ang.sin_cos();
                stroke_seg(
                    pixmap,
                    [9.0 + 5.2 * c, 9.0 + 5.2 * s],
                    [9.0 + 6.8 * c, 9.0 + 6.8 * s],
                    fg,
                    thin_w,
                    xf,
                );
            }
        }
        CadIcon::Moon => {
            stroke_arc(
                pixmap,
                [9.4, 9.0],
                5.6,
                0.35 * PI,
                1.65 * PI,
                fg,
                stroke_w,
                xf,
            );
            stroke_arc(
                pixmap,
                [12.0, 7.6],
                4.2,
                0.45 * PI,
                1.48 * PI,
                fg,
                stroke_w,
                xf,
            );
        }
        CadIcon::Export => {
            stroke_poly(
                pixmap,
                &[[3.2, 11.0], [3.2, 14.8], [14.8, 14.8], [14.8, 11.0]],
                false,
                fg,
                stroke_w,
                xf,
            );
            stroke_seg(pixmap, [9.0, 11.4], [9.0, 3.2], add_accent, stroke_w, xf);
            stroke_poly(
                pixmap,
                &[[5.8, 6.4], [9.0, 3.1], [12.2, 6.4]],
                false,
                add_accent,
                stroke_w,
                xf,
            );
        }
        CadIcon::Heal => {
            stroke_poly(
                pixmap,
                &[[2.6, 5.0], [7.2, 5.0], [6.4, 13.2], [2.6, 13.2]],
                true,
                fg,
                thin_w,
                xf,
            );
            stroke_poly(
                pixmap,
                &[[10.8, 5.0], [15.4, 5.0], [15.4, 13.2], [11.6, 13.2]],
                true,
                fg,
                thin_w,
                xf,
            );
            stroke_seg(pixmap, [6.8, 7.2], [11.2, 7.2], add_accent, stroke_w, xf);
            stroke_seg(pixmap, [6.6, 11.0], [11.4, 11.0], add_accent, stroke_w, xf);
        }
        CadIcon::Lock => {
            stroke_rect(pixmap, [4.0, 8.2, 10.0, 7.0], fg, stroke_w, xf);
            stroke_arc(pixmap, [9.0, 8.2], 3.2, PI, TAU, fg, stroke_w, xf);
            fill_disc(pixmap, [9.0, 11.7], 1.3, cut_accent, xf);
        }
        CadIcon::Eye | CadIcon::EyeOff => {
            let mut pb = PathBuilder::new();
            pb.move_to(2.4, 9.0);
            pb.quad_to(9.0, 3.4, 15.6, 9.0);
            pb.quad_to(9.0, 14.6, 2.4, 9.0);
            pb.close();
            if let Some(path) = pb.finish() {
                stroke_path(pixmap, &path, fg, thin_w, None, xf);
            }
            stroke_ring(pixmap, [9.0, 9.0], 2.3, fg, thin_w, xf);
            if matches!(icon, CadIcon::EyeOff) {
                stroke_seg(pixmap, [3.2, 14.8], [14.8, 3.2], cut_accent, stroke_w, xf);
            }
        }
        CadIcon::Check => {
            stroke_poly(
                pixmap,
                &[[3.6, 9.4], [7.4, 13.2], [14.4, 5.2]],
                false,
                add_accent,
                stroke_w * 1.15,
                xf,
            );
        }
        CadIcon::Warning => {
            stroke_poly(
                pixmap,
                &[[9.0, 2.8], [15.2, 14.6], [2.8, 14.6]],
                true,
                cut_accent,
                stroke_w,
                xf,
            );
            stroke_seg(pixmap, [9.0, 6.8], [9.0, 10.4], cut_accent, stroke_w, xf);
            fill_disc(pixmap, [9.0, 12.6], 1.1, cut_accent, xf);
        }
        CadIcon::Error => {
            stroke_ring(pixmap, [9.0, 9.0], 6.0, cut_accent, stroke_w, xf);
            stroke_seg(pixmap, [6.4, 6.4], [11.6, 11.6], cut_accent, stroke_w, xf);
            stroke_seg(pixmap, [11.6, 6.4], [6.4, 11.6], cut_accent, stroke_w, xf);
        }
        CadIcon::Folder => {
            stroke_poly(
                pixmap,
                &[
                    [2.6, 4.4],
                    [7.2, 4.4],
                    [8.8, 6.2],
                    [15.4, 6.2],
                    [15.4, 14.2],
                    [2.6, 14.2],
                ],
                true,
                fg,
                stroke_w,
                xf,
            );
        }
        CadIcon::ChevronDown => {
            stroke_poly(
                pixmap,
                &[[5.0, 7.0], [9.0, 11.4], [13.0, 7.0]],
                false,
                fg,
                stroke_w,
                xf,
            );
        }
        CadIcon::ChevronRight => {
            stroke_poly(
                pixmap,
                &[[7.0, 5.0], [11.4, 9.0], [7.0, 13.0]],
                false,
                fg,
                stroke_w,
                xf,
            );
        }
        CadIcon::Diff => {
            stroke_rect(pixmap, [3.0, 3.0, 6.8, 12.0], cut_accent, thin_w, xf);
            stroke_rect(pixmap, [8.2, 3.0, 6.8, 12.0], add_accent, thin_w, xf);
            stroke_seg(pixmap, [5.0, 9.0], [7.8, 9.0], cut_accent, thin_w, xf);
            stroke_seg(pixmap, [10.2, 9.0], [13.0, 9.0], add_accent, thin_w, xf);
            stroke_seg(pixmap, [11.6, 7.6], [11.6, 10.4], add_accent, thin_w, xf);
        }
        CadIcon::Layers => {
            stroke_poly(
                pixmap,
                &[[9.0, 2.8], [15.2, 6.2], [9.0, 9.6], [2.8, 6.2]],
                true,
                fg,
                thin_w,
                xf,
            );
            stroke_poly(
                pixmap,
                &[[3.2, 9.4], [9.0, 12.6], [14.8, 9.4]],
                false,
                add_accent,
                thin_w,
                xf,
            );
            stroke_poly(
                pixmap,
                &[[3.2, 12.4], [9.0, 15.6], [14.8, 12.4]],
                false,
                fg,
                thin_w,
                xf,
            );
        }
    }
}

/// Draws the precision geometric Calibr Studio emblem at `(x, y)` of size `size`.
pub fn draw_brand_mark(pixmap: &mut PixmapMut<'_>, x: f32, y: f32, size: f32, dark_mode: bool) {
    let scale = size / 18.0;
    let xf = Transform::from_row(scale, 0.0, 0.0, scale, x, y);
    let bg = if dark_mode {
        [34, 38, 46, 255]
    } else {
        [226, 232, 240, 255]
    };
    let fg = if dark_mode {
        [230, 234, 240, 255]
    } else {
        [15, 23, 42, 255]
    };
    let teal = if dark_mode {
        [20, 184, 166, 255]
    } else {
        [13, 148, 136, 255]
    };
    fill_rounded_box(pixmap, [0.5, 0.5, 17.0, 17.0], 4.0, bg, xf);
    stroke_poly(
        pixmap,
        &[
            [9.0, 3.0],
            [14.6, 6.1],
            [14.6, 11.9],
            [9.0, 15.0],
            [3.4, 11.9],
            [3.4, 6.1],
        ],
        true,
        fg,
        1.4,
        xf,
    );
    stroke_poly(
        pixmap,
        &[[3.4, 6.1], [9.0, 9.0], [14.6, 6.1]],
        false,
        teal,
        1.5,
        xf,
    );
    stroke_seg(pixmap, [9.0, 9.0], [9.0, 15.0], teal, 1.5, xf);
}

fn fill_rounded_box(
    pixmap: &mut PixmapMut<'_>,
    rect: [f32; 4],
    r: f32,
    col: [u8; 4],
    xf: Transform,
) {
    let [x, y, w, h] = rect;
    let mut pb = PathBuilder::new();
    let r = r.min(w * 0.5).min(h * 0.5);
    pb.move_to(x + r, y);
    pb.line_to(x + w - r, y);
    pb.quad_to(x + w, y, x + w, y + r);
    pb.line_to(x + w, y + h - r);
    pb.quad_to(x + w, y + h, x + w - r, y + h);
    pb.line_to(x + r, y + h);
    pb.quad_to(x, y + h, x, y + h - r);
    pb.line_to(x, y + r);
    pb.quad_to(x, y, x + r, y);
    pb.close();
    if let Some(path) = pb.finish() {
        let mut paint = Paint::default();
        paint.set_color_rgba8(col[0], col[1], col[2], col[3]);
        paint.anti_alias = true;
        pixmap.fill_path(&path, &paint, FillRule::Winding, xf, None);
    }
}

fn stroke_path(
    pixmap: &mut PixmapMut<'_>,
    path: &tiny_skia::Path,
    col: [u8; 4],
    width: f32,
    dash: Option<StrokeDash>,
    xf: Transform,
) {
    let mut paint = Paint::default();
    paint.set_color_rgba8(col[0], col[1], col[2], col[3]);
    paint.anti_alias = true;
    let stroke = Stroke {
        width,
        miter_limit: 4.0,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        dash,
    };
    pixmap.stroke_path(path, &paint, &stroke, xf, None);
}

fn stroke_seg(
    pixmap: &mut PixmapMut<'_>,
    a: [f32; 2],
    b: [f32; 2],
    col: [u8; 4],
    width: f32,
    xf: Transform,
) {
    let mut pb = PathBuilder::new();
    pb.move_to(a[0], a[1]);
    pb.line_to(b[0], b[1]);
    if let Some(path) = pb.finish() {
        stroke_path(pixmap, &path, col, width, None, xf);
    }
}

fn stroke_dashed(
    pixmap: &mut PixmapMut<'_>,
    a: [f32; 2],
    b: [f32; 2],
    col: [u8; 4],
    width: f32,
    pattern: &[f32],
    xf: Transform,
) {
    let mut pb = PathBuilder::new();
    pb.move_to(a[0], a[1]);
    pb.line_to(b[0], b[1]);
    if let Some(path) = pb.finish() {
        let dash = StrokeDash::new(pattern.to_vec(), 0.0);
        stroke_path(pixmap, &path, col, width, dash, xf);
    }
}

fn stroke_poly(
    pixmap: &mut PixmapMut<'_>,
    pts: &[[f32; 2]],
    closed: bool,
    col: [u8; 4],
    width: f32,
    xf: Transform,
) {
    let Some((&first, rest)) = pts.split_first() else {
        return;
    };
    let mut pb = PathBuilder::new();
    pb.move_to(first[0], first[1]);
    for &p in rest {
        pb.line_to(p[0], p[1]);
    }
    if closed {
        pb.close();
    }
    if let Some(path) = pb.finish() {
        stroke_path(pixmap, &path, col, width, None, xf);
    }
}

fn stroke_rect(
    pixmap: &mut PixmapMut<'_>,
    rect: [f32; 4],
    col: [u8; 4],
    width: f32,
    xf: Transform,
) {
    let [x, y, w, h] = rect;
    if let Some(rect) = Rect::from_xywh(x, y, w, h) {
        let mut pb = PathBuilder::new();
        pb.push_rect(rect);
        if let Some(path) = pb.finish() {
            stroke_path(pixmap, &path, col, width, None, xf);
        }
    }
}

fn stroke_ring(
    pixmap: &mut PixmapMut<'_>,
    center: [f32; 2],
    radius: f32,
    col: [u8; 4],
    width: f32,
    xf: Transform,
) {
    let mut pb = PathBuilder::new();
    pb.push_circle(center[0], center[1], radius);
    if let Some(path) = pb.finish() {
        stroke_path(pixmap, &path, col, width, None, xf);
    }
}

fn fill_disc(
    pixmap: &mut PixmapMut<'_>,
    center: [f32; 2],
    radius: f32,
    col: [u8; 4],
    xf: Transform,
) {
    let mut pb = PathBuilder::new();
    pb.push_circle(center[0], center[1], radius);
    if let Some(path) = pb.finish() {
        let mut paint = Paint::default();
        paint.set_color_rgba8(col[0], col[1], col[2], col[3]);
        paint.anti_alias = true;
        pixmap.fill_path(&path, &paint, FillRule::Winding, xf, None);
    }
}

#[allow(clippy::too_many_arguments)]
fn stroke_arc(
    pixmap: &mut PixmapMut<'_>,
    center: [f32; 2],
    radius: f32,
    start_rad: f32,
    end_rad: f32,
    col: [u8; 4],
    width: f32,
    xf: Transform,
) {
    let steps = 20usize;
    let mut pb = PathBuilder::new();
    for k in 0..=steps {
        let t = (k as f32) / (steps as f32);
        let ang = start_rad + t * (end_rad - start_rad);
        let (s, c) = ang.sin_cos();
        let px = center[0] + radius * c;
        let py = center[1] + radius * s;
        if k == 0 {
            pb.move_to(px, py);
        } else {
            pb.line_to(px, py);
        }
    }
    if let Some(path) = pb.finish() {
        stroke_path(pixmap, &path, col, width, None, xf);
    }
}
