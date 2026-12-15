//! Part-workspace types: maker shapes, drafting commands, HUDs, menus, explode steps, and gizmo drags.

use std::collections::BTreeMap;

use cadr::brep::{EdgeId, FaceId};
use calibr::model::{BodyId, CstDocument};
use calibr::sketch::{PointHandle, Sketch2d, SketchConstraintId};
use calibr::view::GizmoKind;
use serde::{Deserialize, Serialize};

use crate::components::icons::CadIcon;
use crate::error::AppError;

/// Primitive 3D shapes available in the Maker profile sidebar shape library.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MakerShapeKind {
    /// Axis-aligned rectangular box solid.
    Box,
    /// Right circular cylinder solid.
    Cylinder,
    /// Closed spherical solid.
    Sphere,
    /// Circular cone or frustum solid.
    Cone,
    /// Torus ring solid.
    Torus,
    /// Sloped triangular wedge solid.
    Wedge,
    /// Regular polygonal prism solid.
    Prism,
    /// Extruded 3D text solid.
    Text3d,
}

impl MakerShapeKind {
    /// All 8 Maker shape library primitives in display order.
    pub const ALL: [Self; 8] = [
        Self::Box,
        Self::Cylinder,
        Self::Sphere,
        Self::Cone,
        Self::Torus,
        Self::Wedge,
        Self::Prism,
        Self::Text3d,
    ];

    /// Human-readable button label for the Maker shape bin.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Box => "Box",
            Self::Cylinder => "Cylinder",
            Self::Sphere => "Sphere",
            Self::Cone => "Cone",
            Self::Torus => "Torus",
            Self::Wedge => "Wedge",
            Self::Prism => "Prism",
            Self::Text3d => "Text 3D",
        }
    }

    /// Canonical CST feature kind keyword for this primitive.
    #[must_use]
    pub const fn cst_kind(self) -> &'static str {
        match self {
            Self::Box => "box",
            Self::Cylinder => "cylinder",
            Self::Sphere => "sphere",
            Self::Cone => "cone",
            Self::Torus => "torus",
            Self::Wedge => "wedge",
            Self::Prism => "prism",
            Self::Text3d => "text3d",
        }
    }

    /// Vector icon representing this primitive in the sidebar and feature tree.
    #[must_use]
    pub const fn icon(self) -> CadIcon {
        match self {
            Self::Box | Self::Wedge | Self::Prism => CadIcon::Cube,
            Self::Cylinder | Self::Cone => CadIcon::Extrude,
            Self::Sphere | Self::Torus => CadIcon::Revolve,
            Self::Text3d => CadIcon::Sketch,
        }
    }

    /// Default deterministic CST parameters for this primitive.
    #[must_use]
    pub fn default_params(self) -> BTreeMap<String, String> {
        let mut params = BTreeMap::new();
        params.insert("role".to_string(), "solid".to_string());
        match self {
            Self::Box => {
                params.insert("width".to_string(), "20 mm".to_string());
                params.insert("depth".to_string(), "20 mm".to_string());
                params.insert("height".to_string(), "20 mm".to_string());
            }
            Self::Cylinder => {
                params.insert("radius".to_string(), "10 mm".to_string());
                params.insert("height".to_string(), "20 mm".to_string());
            }
            Self::Sphere => {
                params.insert("radius".to_string(), "10 mm".to_string());
            }
            Self::Cone => {
                params.insert("bottom_radius".to_string(), "10 mm".to_string());
                params.insert("top_radius".to_string(), "0 mm".to_string());
                params.insert("height".to_string(), "20 mm".to_string());
            }
            Self::Torus => {
                params.insert("major_radius".to_string(), "12 mm".to_string());
                params.insert("minor_radius".to_string(), "3 mm".to_string());
            }
            Self::Wedge => {
                params.insert("width".to_string(), "20 mm".to_string());
                params.insert("depth".to_string(), "20 mm".to_string());
                params.insert("height".to_string(), "15 mm".to_string());
            }
            Self::Prism => {
                params.insert("sides".to_string(), "6".to_string());
                params.insert("radius".to_string(), "10 mm".to_string());
                params.insert("height".to_string(), "20 mm".to_string());
            }
            Self::Text3d => {
                params.insert("text".to_string(), "CALIBR".to_string());
                params.insert("height".to_string(), "10 mm".to_string());
                params.insert("depth".to_string(), "4 mm".to_string());
            }
        }
        params
    }
}

/// Supported commands for the compact 2D Drafting command bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DraftingCommand {
    /// Draw a straight 2D line segment (`LINE` / `L`).
    Line,
    /// Draw a 2D circle (`CIRCLE` / `C`).
    Circle,
    /// Draw a circular 2D arc (`ARC` / `A`).
    Arc,
    /// Offset a 2D curve or profile (`OFFSET` / `O`).
    Offset,
    /// Trim a 2D segment at intersections (`TRIM` / `TR`).
    Trim,
    /// Manage 2D drafting layers (`LAYER` / `LA`).
    Layer,
    /// Insert or define a reusable 2D block (`BLOCK` / `B`).
    Block,
    /// Add a linear, angular, or radial 2D dimension (`DIM` / `D`).
    Dim,
}

impl DraftingCommand {
    /// All 8 quick-dispatch 2D commands in canonical command-bar order.
    pub const ALL: [Self; 8] = [
        Self::Line,
        Self::Circle,
        Self::Arc,
        Self::Offset,
        Self::Trim,
        Self::Layer,
        Self::Block,
        Self::Dim,
    ];

    /// Canonical uppercase keyword shown in the 2D command bar.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Line => "LINE",
            Self::Circle => "CIRCLE",
            Self::Arc => "ARC",
            Self::Offset => "OFFSET",
            Self::Trim => "TRIM",
            Self::Layer => "LAYER",
            Self::Block => "BLOCK",
            Self::Dim => "DIM",
        }
    }

    /// Vector icon activated when this command is dispatched.
    #[must_use]
    pub const fn icon(self) -> CadIcon {
        match self {
            Self::Line => CadIcon::Line,
            Self::Circle => CadIcon::Circle,
            Self::Arc => CadIcon::Arc,
            Self::Offset => CadIcon::Offset2d,
            Self::Trim => CadIcon::Trim,
            Self::Layer => CadIcon::Layers,
            Self::Block => CadIcon::Folder,
            Self::Dim => CadIcon::Measure,
        }
    }

    /// Parses a raw 2D command string (keyword or alias plus optional arguments).
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Cli`] if the command is empty or unrecognized.
    pub fn parse(raw: &str) -> Result<(Self, Option<String>), AppError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(AppError::Cli("empty 2D command".to_string()));
        }
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let head = parts.next().unwrap_or_default().to_ascii_uppercase();
        let arg = parts
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let cmd = match head.as_str() {
            "LINE" | "L" => Self::Line,
            "CIRCLE" | "C" => Self::Circle,
            "ARC" | "A" => Self::Arc,
            "OFFSET" | "O" => Self::Offset,
            "TRIM" | "TR" => Self::Trim,
            "LAYER" | "LA" => Self::Layer,
            "BLOCK" | "B" => Self::Block,
            "DIM" | "D" => Self::Dim,
            _ => {
                return Err(AppError::Cli(format!(
                    "unknown 2D command '{head}' (expected LINE, CIRCLE, ARC, OFFSET, TRIM, LAYER, BLOCK, DIM)"
                )));
            }
        };
        Ok((cmd, arg))
    }
}

/// Floating viewport numeric/expression HUD state (`Tab` cycles fields, `Enter` commits).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DimHudState {
    /// Header title of the active dimension HUD.
    pub title: String,
    /// Ordered `(parameter_name, draft_expression)` pairs.
    pub fields: Vec<(String, String)>,
    /// Index of the currently focused input field.
    pub active_idx: usize,
}

/// Floating right-mouse-button viewport context menu anchor and picked entity metadata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContextMenuState {
    /// Viewport-local X coordinate in logical pixels.
    pub x: f64,
    /// Viewport-local Y coordinate in logical pixels.
    pub y: f64,
    /// Picked body under the cursor, if any.
    pub body_id: Option<BodyId>,
    /// Picked B-Rep face under the cursor, if any.
    pub face_id: Option<FaceId>,
    /// Picked B-Rep edge under the cursor, if any.
    pub edge_id: Option<EdgeId>,
}

/// One ordered translation step in an Assembly exploded view sequence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExplodeStepEntry {
    /// Stable monotonically increasing step identifier.
    pub id: usize,
    /// Human-readable step label (for example `"Bearing Clamp"`).
    pub label: String,
    /// Target scene body identifier (`BodyId.0`).
    pub body_id: u64,
    /// Unit extraction axis `[ax, ay, az]`.
    pub axis: [f64; 3],
    /// Full extraction distance in millimetres at `explode_factor == 1.0`.
    pub distance_mm: f64,
}

/// Parses a cardinal axis pill label (`"+X"`, `"-X"`, `"+Y"`, `"-Y"`, `"+Z"`, `"-Z"`) into a unit vector.
#[must_use]
pub fn explode_axis_from_label(label: &str) -> [f64; 3] {
    match label {
        "-X" => [-1.0, 0.0, 0.0],
        "+Y" => [0.0, 1.0, 0.0],
        "-Y" => [0.0, -1.0, 0.0],
        "+Z" => [0.0, 0.0, 1.0],
        "-Z" => [0.0, 0.0, -1.0],
        _ => [1.0, 0.0, 0.0],
    }
}

/// Formats a unit extraction axis into a short cardinal label (`"+X"`, `"-X"`, `"+Y"`, `"-Y"`, `"+Z"`, `"-Z"`).
#[must_use]
pub fn explode_axis_label(axis: [f64; 3]) -> &'static str {
    let (ax, ay, az) = (axis[0].abs(), axis[1].abs(), axis[2].abs());
    if ax >= ay && ax >= az {
        if axis[0] >= 0.0 { "+X" } else { "-X" }
    } else if ay >= ax && ay >= az {
        if axis[1] >= 0.0 { "+Y" } else { "-Y" }
    } else if axis[2] >= 0.0 {
        "+Z"
    } else {
        "-Z"
    }
}

/// Canonical cardinal axis index (`0` = X, `1` = Y, `2` = Z) for an extraction direction.
#[must_use]
pub(super) fn explode_axis_index(axis: [f64; 3]) -> usize {
    let (ax, ay, az) = (axis[0].abs(), axis[1].abs(), axis[2].abs());
    if ax >= ay && ax >= az {
        0
    } else if ay >= ax && ay >= az {
        1
    } else {
        2
    }
}

/// Target parameter driven by an interactive 3D Feature Builder gizmo drag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FeatureBuilderDragTarget {
    /// Drives `FeatureBuilderState::primary_value`.
    Primary,
    /// Drives `FeatureBuilderState::direction2_distance`.
    Direction2,
}

/// Active interactive 3D gizmo drag session with zero-mutation rollback on `Esc`
/// and atomic single-`Ctrl+Z` commit on pointer-up.
#[derive(Debug, Clone)]
pub struct ActiveGizmoDrag {
    /// Picked gizmo handle identifier.
    pub handle_id: u32,
    /// Kind of manipulation driven by this handle.
    pub kind: GizmoKind,
    /// Screen-space pointer coordinates `[x, y]` at drag start.
    pub start_screen: [f64; 2],
    /// Live signed manipulation delta in millimetres (or degrees for `DraftAngleRing`).
    pub current_delta_mm: f64,
    /// Unmodified CST document snapshot captured at pointer-down for exact `Esc` revert.
    pub base_cst: CstDocument,
    /// Target body affected by this direct manipulation.
    pub target_body: BodyId,
    /// Optional picked face anchor.
    pub target_face: Option<FaceId>,
    /// Optional picked edge anchor.
    pub target_edge: Option<EdgeId>,
    /// Open Feature Builder parameter target when dragging a Feature Builder handle (`None` for Direct Edit / Explode).
    pub feature_builder_target: Option<FeatureBuilderDragTarget>,
    /// Pre-drag scalar value (in mm) of the targeted Feature Builder field at drag start.
    pub feature_builder_base_value: f64,
    /// Handle world-space origin `[x, y, z]` captured at drag start for live visual updates.
    pub feature_builder_base_origin: [f64; 3],
    /// Handle unit axis `[ax, ay, az]` captured at drag start.
    pub feature_builder_axis: [f64; 3],
    /// Handle visual length in millimetres captured at drag start.
    pub feature_builder_base_length_mm: f64,
    /// Pre-drag exploded-view step snapshot captured when dragging inside `ExplodedView`.
    pub explode_base_steps: Option<Vec<ExplodeStepEntry>>,
    /// Pre-drag `explode_factor` captured when dragging inside `ExplodedView`.
    pub explode_base_factor: f64,
    /// Pre-drag world translation offset of `target_body` when dragging inside `ExplodedView`.
    pub explode_base_offset: [f64; 3],
    /// Pre-drag selected explode step id for exact `Esc` revert.
    pub explode_base_selected_step: Option<usize>,
    /// Pre-drag draft body id for exact `Esc` revert.
    pub explode_base_draft_body_id: Option<u64>,
    /// Pre-drag draft axis pill for exact `Esc` revert.
    pub explode_base_draft_axis: String,
    /// Pre-drag draft distance in millimetres for exact `Esc` revert.
    pub explode_base_draft_distance_mm: f64,
    /// Pre-drag draft distance text for exact `Esc` revert.
    pub explode_base_draft_distance_text: String,
}

/// Active interactive 2D sketch point/handle drag session driven off-VDOM via `drag_solve`.
#[derive(Debug, Clone)]
pub struct ActiveSketchDrag {
    /// Target 2D handle pulled by the cursor.
    pub handle: PointHandle,
    /// Unmodified sketch snapshot captured at pointer-down for history commit and `Esc` revert.
    pub initial_sketch: Sketch2d,
    /// Initial `[u, v]` coordinates of `handle` at pointer-down.
    pub start_uv: [f64; 2],
    /// Most recent cursor target `[u, v]` coordinates on the sketch plane.
    pub current_uv: [f64; 2],
}

/// Inline dimension callout edit popover (`sketch.dim_edit`) state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SketchDimEditState {
    /// Target dimensional constraint identifier being edited.
    pub constraint_id: SketchConstraintId,
    /// Raw expression or numeric string in the inline `UnitExprInput`.
    pub expr_text: String,
    /// Whether this constraint is driven (`true`) or driving (`false`).
    pub driven: bool,
    /// Unit badge string (`"mm"` or `"deg"`).
    pub unit: String,
    /// Logical viewport anchor `[x, y]` for the floating popover.
    pub screen_pos: [f64; 2],
    /// Optional inline validation or solver error message.
    pub error: Option<String>,
}
