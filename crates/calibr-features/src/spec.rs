//! Typed parametric feature specifications and CST-to-feature parser.

use std::collections::BTreeMap;
use std::f64::consts::TAU;

use cadr::brep::{EntityKind, LocalRole, OriginFeature, PersistentRef, Profile2d};
use calibr_model::{
    BodyId, Dimension, EntityAnchor, EntityKindDto, FeatureDecl, ParameterTable, Unit, to_unit,
};
use calibr_sketch::{Sketch2d, SketchPlane, extract_profiles};
use serde::{Deserialize, Serialize};

use crate::direct_edit::DirectEditOp;
use crate::error::FeatureError;

/// Body destination policy for generative or patterned features.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FeatureTargetBody {
    /// Creates or assigns the generated solid as body `BodyId`.
    NewBody(BodyId),
    /// Performs a union or cut into existing solid body `BodyId`.
    MergeInto(BodyId),
}

/// Supporting 3D plane specification for inline sketch profiles.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SketchPlaneSpec {
    /// Global XY plane translated along Z by `z_mm`.
    Xy {
        /// Z offset in millimeters.
        z_mm: f64,
    },
    /// Global XZ plane (`u = +X`, `v = +Z`) translated along Y by `y_mm`.
    Xz {
        /// Y offset in millimeters.
        y_mm: f64,
    },
    /// Global YZ plane (`u = +Y`, `v = +Z`) translated along X by `x_mm`.
    Yz {
        /// X offset in millimeters.
        x_mm: f64,
    },
    /// Arbitrary orthonormal plane basis in millimeters.
    Custom {
        /// Plane origin `[x, y, z]` in millimeters.
        origin_mm: [f64; 3],
        /// Horizontal `+u` axis vector.
        u_axis: [f64; 3],
        /// Vertical `+v` axis vector.
        v_axis: [f64; 3],
    },
}

impl Default for SketchPlaneSpec {
    fn default() -> Self {
        Self::Xy { z_mm: 0.0 }
    }
}

impl SketchPlaneSpec {
    /// Converts this specification into a validated [`SketchPlane`].
    pub fn to_sketch_plane(&self) -> Result<SketchPlane, FeatureError> {
        match *self {
            Self::Xy { z_mm } => {
                if !z_mm.is_finite() {
                    return Err(FeatureError::InvalidParameter(
                        "XY plane z_mm must be finite".to_string(),
                    ));
                }
                Ok(SketchPlane::from_origin_axes(
                    [0.0, 0.0, z_mm],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                )?)
            }
            Self::Xz { y_mm } => {
                if !y_mm.is_finite() {
                    return Err(FeatureError::InvalidParameter(
                        "XZ plane y_mm must be finite".to_string(),
                    ));
                }
                Ok(SketchPlane::from_origin_axes(
                    [0.0, y_mm, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                )?)
            }
            Self::Yz { x_mm } => {
                if !x_mm.is_finite() {
                    return Err(FeatureError::InvalidParameter(
                        "YZ plane x_mm must be finite".to_string(),
                    ));
                }
                Ok(SketchPlane::from_origin_axes(
                    [x_mm, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                )?)
            }
            Self::Custom {
                origin_mm,
                u_axis,
                v_axis,
            } => Ok(SketchPlane::from_origin_axes(origin_mm, u_axis, v_axis)?),
        }
    }
}

/// Source specification producing a closed [`Profile2d`] for 3D extrusion or revolution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ProfileSource {
    /// Named [`Sketch2d`] in the evaluation sketch table, selecting extracted `region_index`.
    Sketch {
        /// Key into the document's `sketches` map.
        name: String,
        /// Zero-based deterministic extracted profile region index.
        region_index: usize,
    },
    /// Closed axis-aligned rectangle built cleanly via [`Sketch2d`] + [`extract_profiles`].
    Rect {
        /// Supporting plane.
        plane: SketchPlaneSpec,
        /// Minimum corner `[u0, v0]` in millimeters.
        origin_uv_mm: [f64; 2],
        /// Width along `+u` in millimeters.
        width_mm: f64,
        /// Height along `+v` in millimeters.
        height_mm: f64,
    },
    /// Closed circle built cleanly via [`Sketch2d`] + [`extract_profiles`].
    Circle {
        /// Supporting plane.
        plane: SketchPlaneSpec,
        /// Circle center `[u, v]` in millimeters.
        center_uv_mm: [f64; 2],
        /// Circle radius in millimeters.
        radius_mm: f64,
    },
    /// Closed polygon built cleanly via [`Sketch2d`] + [`extract_profiles`].
    Polygon {
        /// Supporting plane.
        plane: SketchPlaneSpec,
        /// Ordered vertex coordinates `[u, v]` in millimeters (minimum 3 distinct vertices).
        points_uv_mm: Vec<[f64; 2]>,
    },
}

impl ProfileSource {
    /// Extracts a validated [`Profile2d`] from external `sketches` or inline geometry.
    pub fn to_profile(
        &self,
        sketches: &BTreeMap<String, Sketch2d>,
    ) -> Result<Profile2d, FeatureError> {
        match self {
            Self::Sketch { name, region_index } => {
                let sketch = sketches
                    .get(name)
                    .ok_or_else(|| FeatureError::MissingSketch(name.clone()))?;
                let extracted = extract_profiles(sketch)?;
                extracted
                    .into_iter()
                    .nth(*region_index)
                    .map(|ep| ep.profile)
                    .ok_or_else(|| {
                        FeatureError::InvalidParameter(format!(
                            "sketch `{name}` has no profile at region_index {region_index}"
                        ))
                    })
            }
            Self::Rect {
                plane,
                origin_uv_mm,
                width_mm,
                height_mm,
            } => {
                if !width_mm.is_finite()
                    || !height_mm.is_finite()
                    || *width_mm <= 0.0
                    || *height_mm <= 0.0
                {
                    return Err(FeatureError::InvalidParameter(format!(
                        "rectangle width ({width_mm}) and height ({height_mm}) must be positive"
                    )));
                }
                let sp = plane.to_sketch_plane()?;
                let mut sk = Sketch2d::new(sp);
                let [u0, v0] = *origin_uv_mm;
                let u1 = u0 + width_mm;
                let v1 = v0 + height_mm;
                sk.add_line([u0, v0], [u1, v0], true, false)?;
                sk.add_line([u1, v0], [u1, v1], true, false)?;
                sk.add_line([u1, v1], [u0, v1], true, false)?;
                sk.add_line([u0, v1], [u0, v0], true, false)?;
                extract_single_profile(&sk)
            }
            Self::Circle {
                plane,
                center_uv_mm,
                radius_mm,
            } => {
                if !radius_mm.is_finite() || *radius_mm <= 0.0 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "circle radius must be positive, got {radius_mm}"
                    )));
                }
                let sp = plane.to_sketch_plane()?;
                let mut sk = Sketch2d::new(sp);
                sk.add_circle(*center_uv_mm, *radius_mm, true, false)?;
                extract_single_profile(&sk)
            }
            Self::Polygon {
                plane,
                points_uv_mm,
            } => {
                if points_uv_mm.len() < 3 {
                    return Err(FeatureError::InvalidParameter(
                        "polygon profile requires at least 3 vertices".to_string(),
                    ));
                }
                let sp = plane.to_sketch_plane()?;
                let mut sk = Sketch2d::new(sp);
                for idx in 0..points_uv_mm.len() {
                    let a = points_uv_mm[idx];
                    let b = points_uv_mm[(idx + 1) % points_uv_mm.len()];
                    sk.add_line(a, b, true, false)?;
                }
                extract_single_profile(&sk)
            }
        }
    }
}

fn extract_single_profile(sk: &Sketch2d) -> Result<Profile2d, FeatureError> {
    extract_profiles(sk)?
        .into_iter()
        .next()
        .map(|ep| ep.profile)
        .ok_or(FeatureError::Sketch(
            calibr_sketch::SketchError::NoClosedProfile,
        ))
}

/// Parametric sketch declaration or inline profile node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SketchFeatureOp {
    /// Sketch identifier (typically matching an entry in `sketches`).
    pub name: String,
    /// Optional inline geometry profile stored directly on the feature declaration.
    pub inline_profile: Option<ProfileSource>,
}

/// Parametric linear extrusion feature specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtrudeOp {
    /// Profile cross-section source.
    pub profile: ProfileSource,
    /// Total extrusion distance in millimeters (`> 0`).
    pub distance_mm: f64,
    /// When `true`, extrudes symmetrically in `[-distance_mm / 2, +distance_mm / 2]`.
    pub symmetric: bool,
    /// When `true`, subtracts (`Difference`) the extruded volume from `target`.
    pub cut: bool,
    /// Body creation or merge policy.
    pub target: FeatureTargetBody,
}

/// Parametric solid revolution feature specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RevolveOp {
    /// Coplanar profile cross-section source.
    pub profile: ProfileSource,
    /// Point on the axis of revolution in millimeters.
    pub axis_origin_mm: [f64; 3],
    /// Direction vector of the revolution axis.
    pub axis_dir: [f64; 3],
    /// Angular sweep in radians (`0 < angle_rad <= TAU`).
    pub angle_rad: f64,
    /// When `true`, subtracts (`Difference`) the revolved solid from `target`.
    pub cut: bool,
    /// Body creation or merge policy.
    pub target: FeatureTargetBody,
}

/// Hole geometry family and dimensions in millimeters / radians.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum HoleKindSpec {
    /// Straight circular bore, optionally blind with conical drill tip.
    Simple {
        /// Primary bore diameter in millimeters (`> 0`).
        diameter_mm: f64,
        /// Optional axial blind depth in millimeters (`None` for through-hole).
        depth_mm: Option<f64>,
        /// Optional included drill-point tip angle in radians `(0, PI)`.
        tip_angle_rad: Option<f64>,
    },
    /// Two-step cylindrical counterbored hole.
    Counterbore {
        /// Lower bore diameter in millimeters.
        diameter_mm: f64,
        /// Optional total depth in millimeters (`None` for through-hole).
        depth_mm: Option<f64>,
        /// Enlarged counterbore diameter in millimeters (`> diameter_mm`).
        cbore_diameter_mm: f64,
        /// Counterbore depth from entry face in millimeters.
        cbore_depth_mm: f64,
    },
    /// Conically countersunk hole.
    Countersink {
        /// Lower bore diameter in millimeters.
        diameter_mm: f64,
        /// Optional total depth in millimeters (`None` for through-hole).
        depth_mm: Option<f64>,
        /// Countersink entry diameter in millimeters (`> diameter_mm`).
        csink_diameter_mm: f64,
        /// Included conical countersink angle in radians `(0, PI)`.
        csink_angle_rad: f64,
    },
}

/// Parametric hole cutting feature specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HoleOp {
    /// Target solid body to drill into.
    pub target_body: BodyId,
    /// Optional PTN face anchor selecting the entry plane; resolves strictly without fallback.
    pub on_face: Option<EntityAnchor>,
    /// Explicit entry point `[x, y, z]` in millimeters (defaults to resolved face centroid if `None`).
    pub entry_point_mm: Option<[f64; 3]>,
    /// Optional in-plane UV offset added to resolved face centroid when `on_face` is set.
    pub face_offset_uv_mm: Option<[f64; 2]>,
    /// Explicit drilling direction vector (defaults to `-face_normal` when `on_face` is set).
    pub direction: Option<[f64; 3]>,
    /// Hole cross-section type and dimensions.
    pub kind: HoleKindSpec,
}

/// Strategy for selecting B-Rep edges for fillet or chamfer operations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum EdgeSelection {
    /// Resolve specific edges via persistent topological naming anchors.
    Anchors(Vec<EntityAnchor>),
    /// Select all edges on the target solid in deterministic order.
    AllEdges,
    /// Select edges whose midpoint or curve lies within `tolerance_mm` of target 3D points.
    NearPoints(Vec<([f64; 3], f64)>),
}

/// Rolling-ball edge fillet specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FilletOp {
    /// Target body whose edges are filleted.
    pub target_body: BodyId,
    /// Edges to fillet.
    pub edges: EdgeSelection,
    /// Fillet radius in millimeters (`> 0`).
    pub radius_mm: f64,
}

/// Asymmetric edge chamfer specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChamferOp {
    /// Target body whose edges are chamfered.
    pub target_body: BodyId,
    /// Edges to chamfer.
    pub edges: EdgeSelection,
    /// Setback along first adjacent face in millimeters (`> 0`).
    pub d1_mm: f64,
    /// Setback along second adjacent face in millimeters (`> 0`).
    pub d2_mm: f64,
}

/// Solid Boolean operation variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BooleanKind {
    /// Union (`target U tool`).
    Union,
    /// Difference (`target \ tool`).
    Difference,
    /// Intersection (`target & tool`).
    Intersection,
}

/// Multi-body Boolean operation specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BooleanOpSpec {
    /// Primary target body updated by the Boolean operation.
    pub target_body: BodyId,
    /// Tool body combined with or subtracted from `target_body`.
    pub tool_body: BodyId,
    /// Boolean operation kind.
    pub op: BooleanKind,
    /// When `true`, removes `tool_body` from active bodies after applying the operation.
    pub consume_tool: bool,
}

/// Linear solid pattern specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LinearPatternOp {
    /// Body containing the seed solid to pattern.
    pub source_body: BodyId,
    /// Output target body policy (set `MergeInto(base)` to add/cut patterned tool into another body).
    pub target: FeatureTargetBody,
    /// Linear direction vector.
    pub direction: [f64; 3],
    /// Pitch between adjacent instances in millimeters (`> 0`).
    pub spacing_mm: f64,
    /// Total number of instances including the seed (`>= 1`).
    pub count: usize,
    /// Keep patterned instances as separate bodies rather than attempting union merge.
    pub separate_bodies: bool,
    /// When `target` is `MergeInto(other)` with `other != source_body`, subtract instances instead of unioning.
    pub subtract: bool,
    /// Optional flag removing `source_body` when patterning into a different target body.
    pub consume_source: bool,
}

/// Circular solid pattern specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CircularPatternOp {
    /// Body containing the seed solid to pattern.
    pub source_body: BodyId,
    /// Output target body policy.
    pub target: FeatureTargetBody,
    /// Point lying on the rotation axis in millimeters.
    pub axis_origin_mm: [f64; 3],
    /// Rotation axis direction vector.
    pub axis_dir: [f64; 3],
    /// Angular spacing between adjacent instances in radians.
    pub step_angle_rad: f64,
    /// Total number of instances including the seed (`>= 1`).
    pub count: usize,
    /// Keep patterned instances as separate bodies rather than unioning.
    pub separate_bodies: bool,
    /// When merging into a distinct target body, subtract instances instead of unioning.
    pub subtract: bool,
    /// Remove `source_body` after merging into a distinct target body.
    pub consume_source: bool,
}

/// Planar mirror specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MirrorOp {
    /// Body containing the solid to mirror.
    pub source_body: BodyId,
    /// Output target body policy.
    pub target: FeatureTargetBody,
    /// Point on the symmetry plane in millimeters.
    pub plane_origin_mm: [f64; 3],
    /// Symmetry plane normal vector.
    pub plane_normal: [f64; 3],
    /// When `true`, retain the original solid alongside its reflected copy.
    pub keep_original: bool,
    /// When `true` and `keep_original == true`, union original and mirror across overlapping seam.
    pub merge: bool,
}

/// Selector resolving a single B-Rep face on a target solid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FaceSelector {
    /// Resolve via a persistent topological naming anchor.
    Anchor(Box<EntityAnchor>),
    /// Resolve the face whose centroid lies closest within `tolerance_mm` of `point_mm`.
    NearPoint {
        /// 3D probe point `[x, y, z]` in millimeters.
        point_mm: [f64; 3],
        /// Distance tolerance in millimeters (`>= 0`).
        tolerance_mm: f64,
    },
}

/// Selector resolving one or more B-Rep edges on a target solid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum EdgeSelector {
    /// Resolve a specific edge via a persistent topological naming anchor.
    Anchor(Box<EntityAnchor>),
    /// Resolve non-seam edges whose midpoint or curve lies within `tolerance_mm` of `point_mm`.
    NearPoint {
        /// 3D probe point `[x, y, z]` in millimeters.
        point_mm: [f64; 3],
        /// Distance tolerance in millimeters (`>= 0`).
        tolerance_mm: f64,
    },
    /// Resolve all non-seam edges on the target solid in deterministic order.
    AllEdges,
}

/// Thin-wall solid shelling specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShellSpec {
    /// Target solid body to hollow or thin-wall.
    pub body: BodyId,
    /// Wall thickness in millimeters (positive inward, negative outward, non-zero).
    pub thickness: f64,
    /// Faces removed as openings (empty produces a closed hollow solid with an inner void shell).
    pub open_faces: Vec<FaceSelector>,
}

/// Uniform solid face offset specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OffsetSolidSpec {
    /// Target solid body whose faces are offset along their outward normals.
    pub body: BodyId,
    /// Signed offset distance in millimeters (positive outward, negative inward).
    pub distance: f64,
}

/// Radius variation law along a filleted edge parameterized over `t in [0, 1]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FilletRadiusLaw {
    /// Uniform constant radius in millimeters across the entire edge.
    Constant(f64),
    /// Linear ramp from `start` at `t = 0` to `end` at `t = 1` in millimeters.
    Linear {
        /// Radius at `t = 0` in millimeters (`> 0`).
        start: f64,
        /// Radius at `t = 1` in millimeters (`> 0`).
        end: f64,
    },
    /// Cubic Hermite radius law over `t in [0, 1]` with endpoint values and derivatives `dR/dt`.
    CubicHermite {
        /// Radius at `t = 0` in millimeters (`> 0`).
        start: f64,
        /// Radius at `t = 1` in millimeters (`> 0`).
        end: f64,
        /// Derivative `dR/dt` at `t = 0` in millimeters.
        start_slope: f64,
        /// Derivative `dR/dt` at `t = 1` in millimeters.
        end_slope: f64,
    },
    /// Piecewise cubic Hermite interpolation through `(t, radius_mm)` knots spanning `[0, 1]`.
    Samples(Vec<(f64, f64)>),
}

/// Variable-radius rolling-ball edge fillet specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VariableFilletSpec {
    /// Target solid body whose edges are filleted.
    pub body: BodyId,
    /// Ordered `(edge_selector, radius_law)` pairs applied simultaneously.
    pub edge_laws: Vec<(EdgeSelector, FilletRadiusLaw)>,
}

/// Closed 3D NURBS curve specification for sweep profiles and loft cross-sections.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum NurbsSectionSpec {
    /// Exact rational full circle in 3D space.
    Circle {
        /// Circle center `[x, y, z]` in millimeters.
        center_mm: [f64; 3],
        /// First in-plane axis vector.
        u_axis: [f64; 3],
        /// Second in-plane axis vector orthogonal to `u_axis`.
        v_axis: [f64; 3],
        /// Circle radius in millimeters (`> 0`).
        radius_mm: f64,
    },
    /// Closed interpolating NURBS curve through ordered 3D points (auto-closed if open).
    Points {
        /// Ordered 3D interpolation points `[x, y, z]` in millimeters (`>= 3` distinct points).
        points_mm: Vec<[f64; 3]>,
        /// Curve polynomial degree (`0` selects default cubic degree clamped to point count).
        degree: usize,
    },
}

/// Boundary derivative continuity condition at a NURBS loft end section.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum NurbsLoftEndCondition {
    /// Natural unconstrained boundary.
    #[default]
    Free,
    /// Prescribed first derivative `dS/dv` (G1 tangent continuity).
    Tangent([f64; 3]),
    /// Prescribed first and second derivatives `dS/dv` and `d^2S/dv^2` (G2 curvature continuity).
    Curvature {
        /// First cross-section derivative `dS/dv`.
        d1: [f64; 3],
        /// Second cross-section derivative `d^2S/dv^2`.
        d2: [f64; 3],
    },
}

/// Parametric NURBS sweep solid feature specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NurbsSweepFeatureSpec {
    /// Closed profile curve in local `(r, s, t)` frame coordinates (typically in `z = 0`).
    pub profile: NurbsSectionSpec,
    /// Ordered 3D spine interpolation points `[x, y, z]` in millimeters (`>= 2`, or `>= 3` when closed).
    pub spine_points: Vec<[f64; 3]>,
    /// When `true`, closes the spine back to its first point to form a periodic closed sweep.
    pub closed_spine: bool,
    /// Number of RMF frame samples along the spine (`0` selects an automatic kernel default).
    pub spine_samples: usize,
    /// When `true`, subtracts (`Difference`) the swept solid from `target`.
    pub cut: bool,
    /// Body creation or merge policy.
    pub target: FeatureTargetBody,
}

/// Parametric NURBS loft solid feature specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NurbsLoftFeatureSpec {
    /// Ordered closed 3D NURBS cross-section specifications (`>= 2`).
    pub sections: Vec<NurbsSectionSpec>,
    /// Continuity condition at the start section (`v = 0`).
    pub start_condition: NurbsLoftEndCondition,
    /// Continuity condition at the end section (`v = 1`).
    pub end_condition: NurbsLoftEndCondition,
    /// When `true`, subtracts (`Difference`) the lofted solid from `target`.
    pub cut: bool,
    /// Body creation or merge policy.
    pub target: FeatureTargetBody,
}

/// Typed parametric 3D feature operation supported by the Calibr feature evaluator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FeatureOp {
    /// Named or inline 2D sketch node.
    Sketch(SketchFeatureOp),
    /// Linear boss or cut extrusion.
    Extrude(ExtrudeOp),
    /// Solid boss or cut revolution.
    Revolve(RevolveOp),
    /// Simple, counterbored, or countersunk hole feature.
    Hole(HoleOp),
    /// Constant-radius rolling-ball edge fillet.
    Fillet(FilletOp),
    /// Edge setback chamfer.
    Chamfer(ChamferOp),
    /// Thin-wall solid shelling operation.
    Shell(ShellSpec),
    /// Uniform outward/inward solid face offset operation.
    OffsetSolid(OffsetSolidSpec),
    /// Variable-radius rolling-ball edge fillet operation.
    VariableFillet(VariableFilletSpec),
    /// Curved NURBS solid sweep along a 3D spine.
    NurbsSweep(NurbsSweepFeatureSpec),
    /// Curved NURBS solid loft through ordered closed sections.
    NurbsLoft(NurbsLoftFeatureSpec),
    /// Multi-body Boolean operation.
    Boolean(BooleanOpSpec),
    /// Linear solid pattern.
    LinearPattern(LinearPatternOp),
    /// Circular solid pattern.
    CircularPattern(CircularPatternOp),
    /// Planar mirror feature.
    Mirror(MirrorOp),
    /// Non-destructive direct face edit layered onto `target_body`.
    DirectEdit {
        /// Body containing the face to move, offset, or delete.
        target_body: BodyId,
        /// Direct-edit operation specification.
        op: DirectEditOp,
    },
}

/// Parses a CST [`FeatureDecl`] and resolved [`ParameterTable`] into a typed [`FeatureOp`].
pub fn parse_feature_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<FeatureOp, FeatureError> {
    let default_body = decl.body.unwrap_or(BodyId(1));
    let kind = decl.kind.trim().to_ascii_lowercase();

    match kind.as_str() {
        "sketch" => {
            let inline_profile = if decl.params.contains_key("width")
                || decl.params.contains_key("radius")
                || decl.params.contains_key("diameter")
                || decl.params.contains_key("points")
            {
                Some(parse_profile_source(decl, params, None)?)
            } else {
                None
            };
            let name = opt_string(decl, "name").unwrap_or_else(|| decl.name.clone());
            Ok(FeatureOp::Sketch(SketchFeatureOp {
                name,
                inline_profile,
            }))
        }
        "box" => parse_box_op(decl, params, default_body),
        "cylinder" => parse_cylinder_op(decl, params, default_body),
        "extrude_rect" => parse_extrude_rect_op(decl, params, default_body),
        "extrude" | "cut" => {
            let cut = kind == "cut" || opt_bool(decl, "cut")?.unwrap_or(false);
            let distance_mm = req_len(decl, params, &["distance", "depth", "thickness", "height"])?;
            if distance_mm <= 0.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "feature {} `{}` distance must be positive, got {distance_mm}",
                    decl.id, decl.name
                )));
            }
            let symmetric = opt_bool(decl, "symmetric")?.unwrap_or(false);
            let profile = parse_profile_source(decl, params, Some(decl.name.clone()))?;
            let target = resolve_generative_target(decl, default_body, cut)?;
            Ok(FeatureOp::Extrude(ExtrudeOp {
                profile,
                distance_mm,
                symmetric,
                cut,
                target,
            }))
        }
        "revolve" => {
            let cut = opt_bool(decl, "cut")?.unwrap_or(false);
            let profile = parse_profile_source(decl, params, Some(decl.name.clone()))?;
            let axis_origin_mm =
                opt_len_vec3(decl, params, &["axis_origin", "origin"])?.unwrap_or([0.0, 0.0, 0.0]);
            let axis_dir =
                opt_dir_vec3(decl, params, &["axis_dir", "axis"])?.unwrap_or([0.0, 1.0, 0.0]);
            let angle_rad = opt_angle(decl, params, &["angle", "sweep"])?.unwrap_or(TAU);
            let target = resolve_generative_target(decl, default_body, cut)?;
            Ok(FeatureOp::Revolve(RevolveOp {
                profile,
                axis_origin_mm,
                axis_dir,
                angle_rad,
                cut,
                target,
            }))
        }
        "hole" => parse_hole_op(decl, params, default_body),
        "fillet" => {
            let radius_mm = req_len(decl, params, &["radius", "r"])?;
            let edges = parse_edge_selection(decl, params)?;
            Ok(FeatureOp::Fillet(FilletOp {
                target_body: default_body,
                edges,
                radius_mm,
            }))
        }
        "chamfer" => {
            let (d1_mm, d2_mm) = if decl.params.contains_key("d1") || decl.params.contains_key("d2")
            {
                let d1 = req_len(decl, params, &["d1"])?;
                let d2 = opt_len(decl, params, &["d2"])?.unwrap_or(d1);
                (d1, d2)
            } else {
                let d = req_len(decl, params, &["distance", "setback", "d"])?;
                (d, d)
            };
            let edges = parse_edge_selection(decl, params)?;
            Ok(FeatureOp::Chamfer(ChamferOp {
                target_body: default_body,
                edges,
                d1_mm,
                d2_mm,
            }))
        }
        "boolean" => {
            let op_raw = req_string(decl, &["op", "kind", "operation"])?.to_ascii_lowercase();
            let op = match op_raw.as_str() {
                "union" | "add" | "fuse" => BooleanKind::Union,
                "difference" | "diff" | "cut" | "subtract" => BooleanKind::Difference,
                "intersection" | "intersect" | "common" => BooleanKind::Intersection,
                other => {
                    return Err(FeatureError::InvalidParameter(format!(
                        "unknown boolean operation `{other}` in feature {}",
                        decl.id
                    )));
                }
            };
            let target_body =
                opt_body_id(decl, &["target", "target_body"])?.unwrap_or(default_body);
            let tool_body = req_body_id(decl, &["tool", "tool_body"])?;
            let consume_tool = opt_bool(decl, "consume_tool")?.unwrap_or(true);
            Ok(FeatureOp::Boolean(BooleanOpSpec {
                target_body,
                tool_body,
                op,
                consume_tool,
            }))
        }
        "linear_pattern" => parse_linear_pattern_op(decl, params, default_body),
        "circular_pattern" => parse_circular_pattern_op(decl, params, default_body),
        "mirror" => {
            let source_body =
                opt_body_id(decl, &["source", "source_body"])?.unwrap_or(default_body);
            let merge = opt_bool(decl, "merge")?.unwrap_or(true);
            let keep_original = opt_bool(decl, "keep_original")?.unwrap_or(true);
            let plane_origin_mm =
                opt_len_vec3(decl, params, &["plane_origin", "origin"])?.unwrap_or([0.0, 0.0, 0.0]);
            let plane_normal = parse_mirror_normal(decl, params)?;
            let target = match opt_body_id(decl, &["target", "target_body"])? {
                Some(tid) if merge => FeatureTargetBody::MergeInto(tid),
                Some(tid) => FeatureTargetBody::NewBody(tid),
                None if merge && keep_original => FeatureTargetBody::MergeInto(source_body),
                None => FeatureTargetBody::NewBody(default_body),
            };
            Ok(FeatureOp::Mirror(MirrorOp {
                source_body,
                target,
                plane_origin_mm,
                plane_normal,
                keep_original,
                merge,
            }))
        }
        "offset_face" => {
            let target_str = req_string(decl, &["target", "face"])?;
            let target = parse_entity_anchor(&target_str, EntityKindDto::Face)?;
            let distance_mm = req_len(decl, params, &["distance", "offset"])?;
            Ok(FeatureOp::DirectEdit {
                target_body: default_body,
                op: DirectEditOp::OffsetFace {
                    target,
                    distance_mm,
                },
            })
        }
        "move_face" => {
            let target_str = req_string(decl, &["target", "face"])?;
            let target = parse_entity_anchor(&target_str, EntityKindDto::Face)?;
            let delta_mm = req_len_vec3(decl, params, &["delta", "translation"])?;
            Ok(FeatureOp::DirectEdit {
                target_body: default_body,
                op: DirectEditOp::MoveFace { target, delta_mm },
            })
        }
        "delete_face" => {
            let target_str = req_string(decl, &["target", "face"])?;
            let target = parse_entity_anchor(&target_str, EntityKindDto::Face)?;
            Ok(FeatureOp::DirectEdit {
                target_body: default_body,
                op: DirectEditOp::DeleteFace { target },
            })
        }
        "shell" => parse_shell_op(decl, params, default_body),
        "offset_solid" => parse_offset_solid_op(decl, params, default_body),
        "variable_fillet" => parse_variable_fillet_op(decl, params, default_body),
        "nurbs_sweep" => parse_nurbs_sweep_op(decl, params, default_body),
        "nurbs_loft" => parse_nurbs_loft_op(decl, params, default_body),
        other => Err(FeatureError::UnsupportedFeature(format!(
            "unsupported feature kind `{other}` in feature {} `{}`",
            decl.id, decl.name
        ))),
    }
}

fn parse_shell_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let thickness = req_len(decl, params, &["thickness", "wall_thickness", "t"])?;
    if !thickness.is_finite() || thickness == 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "shell feature {} `{}` thickness must be finite and non-zero, got {thickness}",
            decl.id, decl.name
        )));
    }
    let open_faces = parse_face_selectors(decl, params)?;
    Ok(FeatureOp::Shell(ShellSpec {
        body,
        thickness,
        open_faces,
    }))
}

fn parse_offset_solid_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let distance = req_len(decl, params, &["distance", "offset", "d"])?;
    if !distance.is_finite() {
        return Err(FeatureError::InvalidParameter(format!(
            "offset_solid feature {} `{}` distance must be finite, got {distance}",
            decl.id, decl.name
        )));
    }
    Ok(FeatureOp::OffsetSolid(OffsetSolidSpec { body, distance }))
}

fn parse_variable_fillet_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let tol_mm = opt_len(decl, params, &["edge_tol", "tolerance"])?.unwrap_or(1e-3);

    if let Some(raw_laws) = opt_string(decl, "edge_laws") {
        let trimmed = raw_laws.trim();
        let inner = trimmed
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(trimmed);
        let entries = split_top_level_items(inner, ';');
        let entries = if entries.len() == 1 {
            split_top_level_items(inner, ',')
        } else {
            entries
        };
        let mut edge_laws = Vec::with_capacity(entries.len());
        for entry in entries {
            let item = strip_quotes(entry.trim());
            if item.is_empty() {
                continue;
            }
            let (sel_raw, law_raw) = item.split_once('=').ok_or_else(|| {
                FeatureError::InvalidParameter(format!(
                    "variable_fillet feature {} edge_laws entry `{item}` must have `<edge> = <law>` form",
                    decl.id
                ))
            })?;
            let sel = parse_single_edge_selector(sel_raw.trim(), params, tol_mm)?;
            let law = parse_radius_law_expr(law_raw.trim(), params)?;
            edge_laws.push((sel, law));
        }
        if edge_laws.is_empty() {
            return Err(FeatureError::InvalidParameter(format!(
                "variable_fillet feature {} requires at least one edge law",
                decl.id
            )));
        }
        return Ok(FeatureOp::VariableFillet(VariableFilletSpec {
            body,
            edge_laws,
        }));
    }

    let selectors = parse_edge_selectors(decl, params, tol_mm)?;
    let law = parse_radius_law_from_decl(decl, params)?;
    let edge_laws = selectors.into_iter().map(|s| (s, law.clone())).collect();
    Ok(FeatureOp::VariableFillet(VariableFilletSpec {
        body,
        edge_laws,
    }))
}

fn parse_nurbs_sweep_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let profile = if let Some(radius_mm) = opt_len(decl, params, &["profile_radius", "radius"])? {
        let center_mm = opt_len_vec3(decl, params, &["profile_center"])?.unwrap_or([0.0, 0.0, 0.0]);
        let u_axis = opt_dir_vec3(decl, params, &["profile_u_axis"])?.unwrap_or([1.0, 0.0, 0.0]);
        let v_axis = opt_dir_vec3(decl, params, &["profile_v_axis"])?.unwrap_or([0.0, 1.0, 0.0]);
        NurbsSectionSpec::Circle {
            center_mm,
            u_axis,
            v_axis,
            radius_mm,
        }
    } else if let Some(raw_prof) = opt_string(decl, "profile") {
        let degree = opt_usize(decl, params, &["profile_degree", "degree"])?.unwrap_or(3);
        parse_nurbs_section_expr(&raw_prof, params, degree)?
    } else {
        let raw_pts = req_string(decl, &["profile_points"])?;
        let points_mm = parse_len_points_2d_or_3d(&raw_pts, params)?;
        let degree = opt_usize(decl, params, &["profile_degree", "degree"])?.unwrap_or(3);
        NurbsSectionSpec::Points { points_mm, degree }
    };

    let raw_spine = req_string(decl, &["spine_points", "spine"])?;
    let spine_points = parse_len_points3(&raw_spine, params)?;
    let closed_spine = opt_bool(decl, "closed_spine")?.unwrap_or(false);
    let spine_samples = opt_usize(decl, params, &["spine_samples", "samples"])?.unwrap_or(0);
    let cut = opt_bool(decl, "cut")?.unwrap_or(false);
    let target = resolve_generative_target(decl, default_body, cut)?;

    Ok(FeatureOp::NurbsSweep(NurbsSweepFeatureSpec {
        profile,
        spine_points,
        closed_spine,
        spine_samples,
        cut,
        target,
    }))
}

fn parse_nurbs_loft_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let raw_sections = req_string(decl, &["sections"])?;
    let degree = opt_usize(decl, params, &["section_degree", "degree"])?.unwrap_or(3);
    let trimmed = strip_quotes(raw_sections.trim());
    let parts = split_top_level_items(trimmed, '|');
    let parts = if parts.len() == 1 {
        split_top_level_items(trimmed, ';')
    } else {
        parts
    };
    let mut sections = Vec::with_capacity(parts.len());
    for part in parts {
        let p = part.trim();
        if !p.is_empty() {
            sections.push(parse_nurbs_section_expr(p, params, degree)?);
        }
    }
    if sections.len() < 2 {
        return Err(FeatureError::InvalidParameter(format!(
            "nurbs_loft feature {} `{}` requires at least 2 sections, got {}",
            decl.id,
            decl.name,
            sections.len()
        )));
    }
    let start_condition = match opt_string(decl, "start_condition") {
        Some(raw) => parse_loft_end_condition(&raw, params)?,
        None => NurbsLoftEndCondition::Free,
    };
    let end_condition = match opt_string(decl, "end_condition") {
        Some(raw) => parse_loft_end_condition(&raw, params)?,
        None => NurbsLoftEndCondition::Free,
    };
    let cut = opt_bool(decl, "cut")?.unwrap_or(false);
    let target = resolve_generative_target(decl, default_body, cut)?;

    Ok(FeatureOp::NurbsLoft(NurbsLoftFeatureSpec {
        sections,
        start_condition,
        end_condition,
        cut,
        target,
    }))
}

fn parse_face_selectors(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<Vec<FaceSelector>, FeatureError> {
    let Some(raw) = opt_string(decl, "open_faces").or_else(|| opt_string(decl, "faces")) else {
        return Ok(Vec::new());
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "[]" {
        return Ok(Vec::new());
    }
    let tol_mm = opt_len(decl, params, &["face_tol", "tolerance"])?.unwrap_or(1e-3);
    if let Some(near_body) = trimmed.strip_prefix("near:") {
        return split_top_level_items(near_body, '|')
            .into_iter()
            .filter(|s| !s.trim().is_empty())
            .map(|p| {
                Ok(FaceSelector::NearPoint {
                    point_mm: parse_len_vec3_str(p, params)?,
                    tolerance_mm: tol_mm,
                })
            })
            .collect();
    }
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    let mut out = Vec::new();
    for tok in split_top_level_items(inner, ',') {
        let t = strip_quotes(tok.trim());
        if t.is_empty() {
            continue;
        }
        if let Some(pt_raw) = t.strip_prefix("near:") {
            out.push(FaceSelector::NearPoint {
                point_mm: parse_len_vec3_str(pt_raw, params)?,
                tolerance_mm: tol_mm,
            });
        } else {
            out.push(FaceSelector::Anchor(Box::new(parse_entity_anchor(
                t,
                EntityKindDto::Face,
            )?)));
        }
    }
    Ok(out)
}

fn parse_edge_selectors(
    decl: &FeatureDecl,
    params: &ParameterTable,
    tol_mm: f64,
) -> Result<Vec<EdgeSelector>, FeatureError> {
    let raw = req_string(decl, &["edges"])?;
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("all") {
        return Ok(vec![EdgeSelector::AllEdges]);
    }
    if let Some(near_body) = trimmed.strip_prefix("near:") {
        let out: Vec<EdgeSelector> = split_top_level_items(near_body, '|')
            .into_iter()
            .filter(|s| !s.trim().is_empty())
            .map(|p| {
                Ok(EdgeSelector::NearPoint {
                    point_mm: parse_len_vec3_str(p, params)?,
                    tolerance_mm: tol_mm,
                })
            })
            .collect::<Result<Vec<_>, FeatureError>>()?;
        if out.is_empty() {
            return Err(FeatureError::InvalidParameter(
                "edge selection `near:` requires at least one 3D point".to_string(),
            ));
        }
        return Ok(out);
    }
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    let mut out = Vec::new();
    for tok in split_top_level_items(inner, ',') {
        let t = strip_quotes(tok.trim());
        if !t.is_empty() {
            out.push(parse_single_edge_selector(t, params, tol_mm)?);
        }
    }
    if out.is_empty() {
        return Err(FeatureError::InvalidParameter(format!(
            "feature {} edge selection produced empty list",
            decl.id
        )));
    }
    Ok(out)
}

fn parse_single_edge_selector(
    raw: &str,
    params: &ParameterTable,
    tol_mm: f64,
) -> Result<EdgeSelector, FeatureError> {
    let t = strip_quotes(raw.trim());
    if t.eq_ignore_ascii_case("all") {
        return Ok(EdgeSelector::AllEdges);
    }
    if let Some(pt_raw) = t.strip_prefix("near:") {
        return Ok(EdgeSelector::NearPoint {
            point_mm: parse_len_vec3_str(pt_raw, params)?,
            tolerance_mm: tol_mm,
        });
    }
    Ok(EdgeSelector::Anchor(Box::new(parse_entity_anchor(
        t,
        EntityKindDto::Edge,
    )?)))
}

fn parse_radius_law_from_decl(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<FilletRadiusLaw, FeatureError> {
    if let Some(law_expr) = opt_string(decl, "law") {
        let lower = law_expr.trim().to_ascii_lowercase();
        if lower.contains('(') {
            return parse_radius_law_expr(&law_expr, params);
        }
        return match lower.as_str() {
            "constant" => Ok(FilletRadiusLaw::Constant(req_len(
                decl,
                params,
                &["radius", "r"],
            )?)),
            "linear" => Ok(FilletRadiusLaw::Linear {
                start: req_len(decl, params, &["start_radius", "start", "r0"])?,
                end: req_len(decl, params, &["end_radius", "end", "r1"])?,
            }),
            "cubic_hermite" | "hermite" => Ok(FilletRadiusLaw::CubicHermite {
                start: req_len(decl, params, &["start_radius", "start", "r0"])?,
                end: req_len(decl, params, &["end_radius", "end", "r1"])?,
                start_slope: req_len(decl, params, &["start_slope", "s0"])?,
                end_slope: req_len(decl, params, &["end_slope", "s1"])?,
            }),
            "samples" => {
                let raw = req_string(decl, &["samples"])?;
                Ok(FilletRadiusLaw::Samples(parse_radius_samples(
                    &raw, params,
                )?))
            }
            other => Err(FeatureError::InvalidParameter(format!(
                "unknown radius law `{other}` in feature {}",
                decl.id
            ))),
        };
    }
    if let Some(raw_samples) = opt_string(decl, "samples") {
        return Ok(FilletRadiusLaw::Samples(parse_radius_samples(
            &raw_samples,
            params,
        )?));
    }
    if decl.params.contains_key("start_slope") || decl.params.contains_key("end_slope") {
        return Ok(FilletRadiusLaw::CubicHermite {
            start: req_len(decl, params, &["start_radius", "start", "r0"])?,
            end: req_len(decl, params, &["end_radius", "end", "r1"])?,
            start_slope: req_len(decl, params, &["start_slope", "s0"])?,
            end_slope: req_len(decl, params, &["end_slope", "s1"])?,
        });
    }
    if decl.params.contains_key("start_radius")
        || decl.params.contains_key("end_radius")
        || decl.params.contains_key("r0")
        || decl.params.contains_key("r1")
    {
        return Ok(FilletRadiusLaw::Linear {
            start: req_len(decl, params, &["start_radius", "start", "r0"])?,
            end: req_len(decl, params, &["end_radius", "end", "r1"])?,
        });
    }
    Ok(FilletRadiusLaw::Constant(req_len(
        decl,
        params,
        &["radius", "r"],
    )?))
}

fn parse_radius_law_expr(
    raw: &str,
    params: &ParameterTable,
) -> Result<FilletRadiusLaw, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let (head, tail) = clean.split_once('(').ok_or_else(|| {
        FeatureError::InvalidParameter(format!("invalid radius law expression `{raw}`"))
    })?;
    let body = tail.strip_suffix(')').ok_or_else(|| {
        FeatureError::InvalidParameter(format!("unclosed radius law expression `{raw}`"))
    })?;
    let args = split_top_level_items(body, ',');
    match head.trim().to_ascii_lowercase().as_str() {
        "constant" => {
            if args.len() != 1 {
                return Err(FeatureError::InvalidParameter(format!(
                    "constant(...) expects 1 argument, got `{raw}`"
                )));
            }
            Ok(FilletRadiusLaw::Constant(eval_len_expr(args[0], params)?))
        }
        "linear" => {
            if args.len() != 2 {
                return Err(FeatureError::InvalidParameter(format!(
                    "linear(...) expects 2 arguments, got `{raw}`"
                )));
            }
            Ok(FilletRadiusLaw::Linear {
                start: eval_len_expr(args[0], params)?,
                end: eval_len_expr(args[1], params)?,
            })
        }
        "cubic_hermite" | "hermite" => {
            if args.len() != 4 {
                return Err(FeatureError::InvalidParameter(format!(
                    "cubic_hermite(...) expects 4 arguments, got `{raw}`"
                )));
            }
            Ok(FilletRadiusLaw::CubicHermite {
                start: eval_len_expr(args[0], params)?,
                end: eval_len_expr(args[1], params)?,
                start_slope: eval_len_expr(args[2], params)?,
                end_slope: eval_len_expr(args[3], params)?,
            })
        }
        "samples" => Ok(FilletRadiusLaw::Samples(parse_radius_samples(
            body, params,
        )?)),
        other => Err(FeatureError::InvalidParameter(format!(
            "unknown radius law `{other}` in `{raw}`"
        ))),
    }
}

fn parse_radius_samples(
    raw: &str,
    params: &ParameterTable,
) -> Result<Vec<(f64, f64)>, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let inner = clean
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(clean);
    let items = split_top_level_items(inner, ',');
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let pair = parse_bracket_items(item);
        if pair.len() != 2 {
            return Err(FeatureError::InvalidParameter(format!(
                "expected `(t, radius)` sample knot, got `{item}`"
            )));
        }
        let t_qty = params.eval_expr(pair[0].trim())?;
        if t_qty.dim != Dimension::DIMENSIONLESS {
            return Err(FeatureError::InvalidParameter(format!(
                "radius sample parameter t must be dimensionless, got {}",
                t_qty.dim
            )));
        }
        let r_mm = eval_len_expr(pair[1].trim(), params)?;
        out.push((t_qty.value, r_mm));
    }
    if out.len() < 2 {
        return Err(FeatureError::InvalidParameter(
            "radius samples law requires at least 2 (t, radius) knots".to_string(),
        ));
    }
    Ok(out)
}

fn parse_nurbs_section_expr(
    raw: &str,
    params: &ParameterTable,
    degree: usize,
) -> Result<NurbsSectionSpec, FeatureError> {
    let clean = strip_quotes(raw.trim());
    if let Some(rest) = clean
        .strip_prefix("circle(")
        .and_then(|s| s.strip_suffix(')'))
    {
        let args = split_top_level_items(rest, ',');
        return match args.len() {
            2 => Ok(NurbsSectionSpec::Circle {
                center_mm: parse_len_vec3_str(args[0], params)?,
                u_axis: [1.0, 0.0, 0.0],
                v_axis: [0.0, 1.0, 0.0],
                radius_mm: eval_len_expr(args[1], params)?,
            }),
            4 => Ok(NurbsSectionSpec::Circle {
                center_mm: parse_len_vec3_str(args[0], params)?,
                u_axis: parse_dir_vec3_str(args[1], params)?,
                v_axis: parse_dir_vec3_str(args[2], params)?,
                radius_mm: eval_len_expr(args[3], params)?,
            }),
            _ => Err(FeatureError::InvalidParameter(format!(
                "circle(...) expects 2 or 4 arguments, got `{raw}`"
            ))),
        };
    }
    let points_mm = parse_len_points3(clean, params)?;
    Ok(NurbsSectionSpec::Points { points_mm, degree })
}

fn parse_loft_end_condition(
    raw: &str,
    params: &ParameterTable,
) -> Result<NurbsLoftEndCondition, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let lower = clean.to_ascii_lowercase();
    if lower == "free" {
        return Ok(NurbsLoftEndCondition::Free);
    }
    if let Some(rest) = clean
        .strip_prefix("tangent(")
        .and_then(|s| s.strip_suffix(')'))
    {
        return Ok(NurbsLoftEndCondition::Tangent(parse_len_vec3_str(
            rest, params,
        )?));
    }
    if let Some(rest) = clean
        .strip_prefix("curvature(")
        .and_then(|s| s.strip_suffix(')'))
    {
        let args = split_top_level_items(rest, ',');
        if args.len() != 2 {
            return Err(FeatureError::InvalidParameter(format!(
                "curvature(...) expects 2 vectors `(d1, d2)`, got `{raw}`"
            )));
        }
        return Ok(NurbsLoftEndCondition::Curvature {
            d1: parse_len_vec3_str(args[0], params)?,
            d2: parse_len_vec3_str(args[1], params)?,
        });
    }
    Err(FeatureError::InvalidParameter(format!(
        "unknown loft end condition `{raw}` (expected `free`, `tangent([..])`, or `curvature([..], [..])`)"
    )))
}

fn parse_len_points3(raw: &str, params: &ParameterTable) -> Result<Vec<[f64; 3]>, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let inner = clean
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(clean);
    let items = split_top_level_items(inner, ',');
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        if !item.trim().is_empty() {
            out.push(parse_len_vec3_str(item, params)?);
        }
    }
    Ok(out)
}

fn parse_len_points_2d_or_3d(
    raw: &str,
    params: &ParameterTable,
) -> Result<Vec<[f64; 3]>, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let inner = clean
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(clean);
    let items = split_top_level_items(inner, ',');
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        if item.trim().is_empty() {
            continue;
        }
        let coords = parse_bracket_items(item);
        match coords.len() {
            2 => out.push([
                eval_len_expr(coords[0], params)?,
                eval_len_expr(coords[1], params)?,
                0.0,
            ]),
            3 => out.push([
                eval_len_expr(coords[0], params)?,
                eval_len_expr(coords[1], params)?,
                eval_len_expr(coords[2], params)?,
            ]),
            _ => {
                return Err(FeatureError::InvalidParameter(format!(
                    "expected 2D or 3D length point, got `{item}`"
                )));
            }
        }
    }
    Ok(out)
}

fn parse_box_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let origin = opt_len_vec3(decl, params, &["origin", "min"])?.unwrap_or([0.0, 0.0, 0.0]);
    let (dx, dy, dz) = if decl.params.contains_key("dx")
        || decl.params.contains_key("dy")
        || decl.params.contains_key("dz")
    {
        (
            req_len(decl, params, &["dx", "width", "w"])?,
            req_len(decl, params, &["dy", "depth", "d"])?,
            req_len(decl, params, &["dz", "height", "h"])?,
        )
    } else if decl.params.contains_key("distance") || decl.params.contains_key("thickness") {
        (
            req_len(decl, params, &["width", "w"])?,
            req_len(decl, params, &["height", "h", "depth", "d"])?,
            req_len(decl, params, &["distance", "thickness"])?,
        )
    } else {
        (
            req_len(decl, params, &["width", "w"])?,
            req_len(decl, params, &["depth", "d", "length"])?,
            req_len(decl, params, &["height", "h"])?,
        )
    };

    let cut = opt_bool(decl, "cut")?.unwrap_or(false);
    let symmetric = opt_bool(decl, "symmetric")?.unwrap_or(false);
    let plane = SketchPlaneSpec::Custom {
        origin_mm: origin,
        u_axis: [1.0, 0.0, 0.0],
        v_axis: [0.0, 1.0, 0.0],
    };
    let target = resolve_generative_target(decl, default_body, cut)?;

    Ok(FeatureOp::Extrude(ExtrudeOp {
        profile: ProfileSource::Rect {
            plane,
            origin_uv_mm: [0.0, 0.0],
            width_mm: dx,
            height_mm: dy,
        },
        distance_mm: dz,
        symmetric,
        cut,
        target,
    }))
}

fn parse_cylinder_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let radius_mm = if let Some(r) = opt_len(decl, params, &["radius", "r"])? {
        r
    } else {
        0.5 * req_len(decl, params, &["diameter", "d"])?
    };
    let distance_mm = req_len(decl, params, &["height", "distance", "length"])?;
    let plane = parse_plane_spec(decl, params)?;
    let center_uv_mm = opt_len_vec2(decl, params, &["center", "center_uv"])?.unwrap_or([0.0, 0.0]);
    let symmetric = opt_bool(decl, "symmetric")?.unwrap_or(false);
    let cut = opt_bool(decl, "cut")?.unwrap_or(false);
    let target = resolve_generative_target(decl, default_body, cut)?;

    Ok(FeatureOp::Extrude(ExtrudeOp {
        profile: ProfileSource::Circle {
            plane,
            center_uv_mm,
            radius_mm,
        },
        distance_mm,
        symmetric,
        cut,
        target,
    }))
}

fn parse_extrude_rect_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let plane = parse_plane_spec(decl, params)?;
    let width_mm = req_len(decl, params, &["width", "dx"])?;
    let height_mm = req_len(decl, params, &["height", "dy"])?;
    let origin_uv_mm = if let Some(uv) = opt_len_vec2(decl, params, &["origin_uv", "uv0"])? {
        uv
    } else if let Some(c) = opt_len_vec2(decl, params, &["center"])? {
        [c[0] - 0.5 * width_mm, c[1] - 0.5 * height_mm]
    } else {
        [0.0, 0.0]
    };
    let distance_mm = req_len(decl, params, &["distance", "depth", "thickness"])?;
    let symmetric = opt_bool(decl, "symmetric")?.unwrap_or(false);
    let cut = opt_bool(decl, "cut")?.unwrap_or(false);
    let target = resolve_generative_target(decl, default_body, cut)?;

    Ok(FeatureOp::Extrude(ExtrudeOp {
        profile: ProfileSource::Rect {
            plane,
            origin_uv_mm,
            width_mm,
            height_mm,
        },
        distance_mm,
        symmetric,
        cut,
        target,
    }))
}

fn parse_hole_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let diameter_mm = req_len(decl, params, &["diameter", "d"])?;
    let depth_mm = match opt_string(decl, "depth") {
        Some(raw) if raw.eq_ignore_ascii_case("through") => None,
        Some(_) => Some(req_len(decl, params, &["depth"])?),
        None => None,
    };

    let kind = if decl.params.contains_key("cbore_diameter") {
        HoleKindSpec::Counterbore {
            diameter_mm,
            depth_mm,
            cbore_diameter_mm: req_len(decl, params, &["cbore_diameter"])?,
            cbore_depth_mm: req_len(decl, params, &["cbore_depth"])?,
        }
    } else if decl.params.contains_key("csink_diameter") {
        HoleKindSpec::Countersink {
            diameter_mm,
            depth_mm,
            csink_diameter_mm: req_len(decl, params, &["csink_diameter"])?,
            csink_angle_rad: req_angle(decl, params, &["csink_angle"])?,
        }
    } else {
        let tip_angle_rad = opt_angle(decl, params, &["tip_angle"])?;
        HoleKindSpec::Simple {
            diameter_mm,
            depth_mm,
            tip_angle_rad,
        }
    };

    let on_face = match opt_string(decl, "on_face") {
        Some(raw) => Some(parse_entity_anchor(&raw, EntityKindDto::Face)?),
        None => None,
    };
    let entry_point_mm = opt_len_vec3(decl, params, &["entry_point", "center", "origin"])?;
    let face_offset_uv_mm = opt_len_vec2(decl, params, &["face_offset_uv", "uv_offset"])?;
    let direction = opt_dir_vec3(decl, params, &["direction", "dir"])?;

    if on_face.is_none() && (entry_point_mm.is_none() || direction.is_none()) {
        return Err(FeatureError::InvalidParameter(format!(
            "hole feature {} `{}` requires either `on_face` or both `entry_point` and `direction`",
            decl.id, decl.name
        )));
    }

    Ok(FeatureOp::Hole(HoleOp {
        target_body: default_body,
        on_face,
        entry_point_mm,
        face_offset_uv_mm,
        direction,
        kind,
    }))
}

struct PatternCommon {
    target: FeatureTargetBody,
    separate_bodies: bool,
    subtract: bool,
    consume_source: bool,
}

fn parse_pattern_common(
    decl: &FeatureDecl,
    default_body: BodyId,
    source_body: BodyId,
) -> Result<PatternCommon, FeatureError> {
    let separate_bodies = opt_bool(decl, "separate_bodies")?.unwrap_or(false);
    let subtract = opt_bool(decl, "subtract")?.unwrap_or(false);
    let consume_source = opt_bool(decl, "consume_source")?.unwrap_or(false);
    let merge = is_merge_mode(decl)? || subtract;
    let target = match opt_body_id(decl, &["target", "target_body"])? {
        Some(tid) if merge || tid != source_body => FeatureTargetBody::MergeInto(tid),
        Some(tid) => FeatureTargetBody::NewBody(tid),
        None if merge => FeatureTargetBody::MergeInto(default_body),
        None => FeatureTargetBody::NewBody(default_body),
    };
    Ok(PatternCommon {
        target,
        separate_bodies,
        subtract,
        consume_source,
    })
}

fn resolve_generative_target(
    decl: &FeatureDecl,
    default_body: BodyId,
    cut: bool,
) -> Result<FeatureTargetBody, FeatureError> {
    let merge = cut || is_merge_mode(decl)?;
    Ok(if merge {
        FeatureTargetBody::MergeInto(default_body)
    } else {
        FeatureTargetBody::NewBody(default_body)
    })
}

fn parse_linear_pattern_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let source_body = opt_body_id(decl, &["source", "source_body"])?.unwrap_or(default_body);
    let direction = req_dir_vec3(decl, params, &["direction", "dir"])?;
    let spacing_mm = req_len(decl, params, &["spacing", "pitch"])?;
    let count = req_usize(decl, params, &["count"])?;
    let common = parse_pattern_common(decl, default_body, source_body)?;

    Ok(FeatureOp::LinearPattern(LinearPatternOp {
        source_body,
        target: common.target,
        direction,
        spacing_mm,
        count,
        separate_bodies: common.separate_bodies,
        subtract: common.subtract,
        consume_source: common.consume_source,
    }))
}

fn parse_circular_pattern_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let source_body = opt_body_id(decl, &["source", "source_body"])?.unwrap_or(default_body);
    let axis_origin_mm =
        opt_len_vec3(decl, params, &["axis_origin", "origin"])?.unwrap_or([0.0, 0.0, 0.0]);
    let axis_dir = opt_dir_vec3(decl, params, &["axis_dir", "axis"])?.unwrap_or([0.0, 0.0, 1.0]);
    let count = req_usize(decl, params, &["count"])?;
    if count == 0 {
        return Err(FeatureError::InvalidParameter(
            "circular pattern count must be at least 1".to_string(),
        ));
    }

    let step_angle_rad = if let Some(step) = opt_angle(decl, params, &["step_angle"])? {
        step
    } else {
        let total = opt_angle(decl, params, &["angle", "total_angle"])?.unwrap_or(TAU);
        if count <= 1 {
            total
        } else if (total.abs() - TAU).abs() <= 1e-6 {
            total / (count as f64)
        } else {
            total / ((count - 1) as f64)
        }
    };

    let common = parse_pattern_common(decl, default_body, source_body)?;

    Ok(FeatureOp::CircularPattern(CircularPatternOp {
        source_body,
        target: common.target,
        axis_origin_mm,
        axis_dir,
        step_angle_rad,
        count,
        separate_bodies: common.separate_bodies,
        subtract: common.subtract,
        consume_source: common.consume_source,
    }))
}

fn parse_profile_source(
    decl: &FeatureDecl,
    params: &ParameterTable,
    fallback_sketch_name: Option<String>,
) -> Result<ProfileSource, FeatureError> {
    if let Some(name) = opt_string(decl, "sketch").or_else(|| opt_string(decl, "profile")) {
        let region_index = opt_usize(decl, params, &["region", "region_index"])?.unwrap_or(0);
        return Ok(ProfileSource::Sketch { name, region_index });
    }
    if let Some(raw_pts) = opt_string(decl, "points") {
        let plane = parse_plane_spec(decl, params)?;
        let points_uv_mm = parse_len_points2(&raw_pts, params)?;
        return Ok(ProfileSource::Polygon {
            plane,
            points_uv_mm,
        });
    }
    if decl.params.contains_key("radius") || decl.params.contains_key("diameter") {
        let plane = parse_plane_spec(decl, params)?;
        let radius_mm = if let Some(r) = opt_len(decl, params, &["radius"])? {
            r
        } else {
            0.5 * req_len(decl, params, &["diameter"])?
        };
        let center_uv_mm =
            opt_len_vec2(decl, params, &["center", "center_uv"])?.unwrap_or([0.0, 0.0]);
        return Ok(ProfileSource::Circle {
            plane,
            center_uv_mm,
            radius_mm,
        });
    }
    if decl.params.contains_key("width") && decl.params.contains_key("height") {
        let plane = parse_plane_spec(decl, params)?;
        let width_mm = req_len(decl, params, &["width"])?;
        let height_mm = req_len(decl, params, &["height"])?;
        let origin_uv_mm = opt_len_vec2(decl, params, &["origin_uv", "uv0"])?.unwrap_or([0.0, 0.0]);
        return Ok(ProfileSource::Rect {
            plane,
            origin_uv_mm,
            width_mm,
            height_mm,
        });
    }
    if let Some(name) = fallback_sketch_name {
        let region_index = opt_usize(decl, params, &["region", "region_index"])?.unwrap_or(0);
        return Ok(ProfileSource::Sketch { name, region_index });
    }
    Err(FeatureError::InvalidParameter(format!(
        "feature {} `{}` missing profile source (`sketch`, `points`, `radius`, or `width`/`height`)",
        decl.id, decl.name
    )))
}

fn parse_plane_spec(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<SketchPlaneSpec, FeatureError> {
    let offset_z = opt_len(decl, params, &["plane_offset", "z", "offset"])?.unwrap_or(0.0);
    let Some(raw) = opt_string(decl, "plane") else {
        if let Some(origin_mm) = opt_len_vec3(decl, params, &["plane_origin"])? {
            let u_axis = opt_dir_vec3(decl, params, &["u_axis"])?.unwrap_or([1.0, 0.0, 0.0]);
            let v_axis = opt_dir_vec3(decl, params, &["v_axis"])?.unwrap_or([0.0, 1.0, 0.0]);
            return Ok(SketchPlaneSpec::Custom {
                origin_mm,
                u_axis,
                v_axis,
            });
        }
        return Ok(SketchPlaneSpec::Xy { z_mm: offset_z });
    };

    let lower = raw.trim().to_ascii_lowercase();
    if let Some(off_expr) = lower.strip_prefix("xy@") {
        let z_mm = eval_len_expr(off_expr, params)?;
        return Ok(SketchPlaneSpec::Xy { z_mm });
    }
    if let Some(off_expr) = lower.strip_prefix("xz@") {
        let y_mm = eval_len_expr(off_expr, params)?;
        return Ok(SketchPlaneSpec::Xz { y_mm });
    }
    if let Some(off_expr) = lower.strip_prefix("yz@") {
        let x_mm = eval_len_expr(off_expr, params)?;
        return Ok(SketchPlaneSpec::Yz { x_mm });
    }
    match lower.as_str() {
        "xy" => Ok(SketchPlaneSpec::Xy { z_mm: offset_z }),
        "xz" => Ok(SketchPlaneSpec::Xz { y_mm: offset_z }),
        "yz" => Ok(SketchPlaneSpec::Yz { x_mm: offset_z }),
        other => Err(FeatureError::InvalidParameter(format!(
            "unsupported plane specification `{other}`"
        ))),
    }
}

fn parse_mirror_normal(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<[f64; 3], FeatureError> {
    if let Some(n) = opt_dir_vec3(decl, params, &["plane_normal", "normal"])? {
        return Ok(n);
    }
    if let Some(plane) = opt_string(decl, "plane") {
        match plane.trim().to_ascii_lowercase().as_str() {
            "yz" | "x" => return Ok([1.0, 0.0, 0.0]),
            "xz" | "y" => return Ok([0.0, 1.0, 0.0]),
            "xy" | "z" => return Ok([0.0, 0.0, 1.0]),
            other => {
                return Err(FeatureError::InvalidParameter(format!(
                    "unsupported mirror plane `{other}`"
                )));
            }
        }
    }
    Err(FeatureError::InvalidParameter(format!(
        "mirror feature {} missing `plane_normal` or `plane`",
        decl.id
    )))
}

fn parse_edge_selection(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<EdgeSelection, FeatureError> {
    let raw = req_string(decl, &["edges"])?;
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("all") {
        return Ok(EdgeSelection::AllEdges);
    }

    if let Some(near_body) = trimmed.strip_prefix("near:") {
        let tol_mm = opt_len(decl, params, &["edge_tol", "tolerance"])?.unwrap_or(1e-3);
        let pts = split_top_level_items(near_body, '|')
            .into_iter()
            .map(|p| Ok((parse_len_vec3_str(p, params)?, tol_mm)))
            .collect::<Result<Vec<_>, FeatureError>>()?;
        if pts.is_empty() {
            return Err(FeatureError::InvalidParameter(
                "edge selection `near:` requires at least one 3D point".to_string(),
            ));
        }
        return Ok(EdgeSelection::NearPoints(pts));
    }

    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    let tokens = split_top_level_items(inner, ',');
    let mut anchors = Vec::with_capacity(tokens.len());
    for tok in tokens {
        let t = strip_quotes(tok.trim());
        if !t.is_empty() {
            anchors.push(parse_entity_anchor(t, EntityKindDto::Edge)?);
        }
    }
    if anchors.is_empty() {
        return Err(FeatureError::InvalidParameter(format!(
            "feature {} edge selection produced empty anchor list",
            decl.id
        )));
    }
    Ok(EdgeSelection::Anchors(anchors))
}

/// Parses a compact colon-delimited PTN anchor string (`[kind:]<feat_id>:<step>:<role>[:<index>]`).
pub fn parse_entity_anchor(
    raw: &str,
    default_kind: EntityKindDto,
) -> Result<EntityAnchor, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let parts: Vec<&str> = clean.split(':').collect();
    let (kind, rest): (EntityKindDto, &[&str]) = match parts.first().copied() {
        Some("face") => (EntityKindDto::Face, &parts[1..]),
        Some("edge") => (EntityKindDto::Edge, &parts[1..]),
        Some("vertex") => (EntityKindDto::Vertex, &parts[1..]),
        _ => (default_kind, &parts[..]),
    };

    if rest.len() < 3 {
        return Err(FeatureError::InvalidParameter(format!(
            "invalid PTN anchor `{raw}` (expected `[kind:]feature_id:step:role[:index]`)"
        )));
    }

    let feature_id = rest[0].parse::<u64>().map_err(|_| {
        FeatureError::InvalidParameter(format!("invalid PTN anchor feature_id in `{raw}`"))
    })?;
    let step = rest[1].parse::<u32>().map_err(|_| {
        FeatureError::InvalidParameter(format!("invalid PTN anchor step in `{raw}`"))
    })?;
    let role_kw = rest[2].to_ascii_lowercase();
    let role = match role_kw.as_str() {
        "cap_start" => LocalRole::CapStart {
            index: parse_opt_u32(rest.get(3).copied(), 0, raw)?,
        },
        "cap_end" => LocalRole::CapEnd {
            index: parse_opt_u32(rest.get(3).copied(), 0, raw)?,
        },
        "side" => LocalRole::Side {
            index: parse_opt_u32(rest.get(3).copied(), 0, raw)?,
        },
        "body" => LocalRole::Body {
            index: parse_opt_u32(rest.get(3).copied(), 0, raw)?,
        },
        "seam" => LocalRole::Seam {
            index: parse_opt_u32(rest.get(3).copied(), 0, raw)?,
        },
        "apex" => LocalRole::Apex {
            index: parse_opt_u32(rest.get(3).copied(), 0, raw)?,
        },
        "blend" => LocalRole::Blend {
            index: parse_opt_u32(rest.get(3).copied(), 0, raw)?,
        },
        "corner" => LocalRole::Corner {
            index: parse_opt_u32(rest.get(3).copied(), 0, raw)?,
        },
        "hole_wall" => LocalRole::Semantic {
            namespace: 1,
            code: 1,
        },
        "hole_cbore_wall" => LocalRole::Semantic {
            namespace: 1,
            code: 2,
        },
        "hole_seat" => LocalRole::Semantic {
            namespace: 1,
            code: 3,
        },
        "hole_bottom" => LocalRole::Semantic {
            namespace: 1,
            code: 4,
        },
        "hole_tip" => LocalRole::Semantic {
            namespace: 1,
            code: 5,
        },
        "semantic" => {
            let ns = rest
                .get(3)
                .ok_or_else(|| {
                    FeatureError::InvalidParameter(format!("missing namespace in `{raw}`"))
                })?
                .parse::<u16>()
                .map_err(|_| {
                    FeatureError::InvalidParameter(format!("invalid namespace in `{raw}`"))
                })?;
            let code = rest
                .get(4)
                .ok_or_else(|| FeatureError::InvalidParameter(format!("missing code in `{raw}`")))?
                .parse::<u32>()
                .map_err(|_| {
                    FeatureError::InvalidParameter(format!("invalid semantic code in `{raw}`"))
                })?;
            LocalRole::Semantic {
                namespace: ns,
                code,
            }
        }
        "intersection" => {
            let a_slot = parse_opt_u32(rest.get(3).copied(), 0, raw)?;
            let b_slot = parse_opt_u32(rest.get(4).copied(), 0, raw)?;
            let branch = parse_opt_u32(rest.get(5).copied(), 0, raw)?;
            LocalRole::Intersection {
                a_slot,
                b_slot,
                branch,
            }
        }
        other => {
            return Err(FeatureError::InvalidParameter(format!(
                "unknown PTN role `{other}` in `{raw}`"
            )));
        }
    };

    let c_kind = match kind {
        EntityKindDto::Face => EntityKind::Face,
        EntityKindDto::Edge => EntityKind::Edge,
        EntityKindDto::Vertex => EntityKind::Vertex,
    };
    let pref = PersistentRef::root(OriginFeature::new(feature_id, step), c_kind, role);
    Ok(EntityAnchor::from_persistent_ref(pref))
}

fn parse_opt_u32(tok: Option<&str>, default: u32, ctx: &str) -> Result<u32, FeatureError> {
    match tok {
        Some(s) => s.parse::<u32>().map_err(|_| {
            FeatureError::InvalidParameter(format!("invalid role index `{s}` in `{ctx}`"))
        }),
        None => Ok(default),
    }
}

fn is_merge_mode(decl: &FeatureDecl) -> Result<bool, FeatureError> {
    if let Some(m) = opt_bool(decl, "merge")? {
        return Ok(m);
    }
    if let Some(mode) = opt_string(decl, "mode") {
        match mode.trim().to_ascii_lowercase().as_str() {
            "merge" | "add" | "union" | "cut" => return Ok(true),
            "new" | "new_body" => return Ok(false),
            other => {
                return Err(FeatureError::InvalidParameter(format!(
                    "unknown target mode `{other}` in feature {}",
                    decl.id
                )));
            }
        }
    }
    Ok(false)
}

fn missing_param(decl: &FeatureDecl, label: &str, keys: &[&str]) -> FeatureError {
    FeatureError::InvalidParameter(format!(
        "feature {} `{}` missing required {label} `{}`",
        decl.id,
        decl.name,
        keys.join("`|`")
    ))
}

fn opt_string(decl: &FeatureDecl, key: &str) -> Option<String> {
    decl.params
        .get(key)
        .map(|v| strip_quotes(v.trim()).to_string())
}

fn req_string(decl: &FeatureDecl, keys: &[&str]) -> Result<String, FeatureError> {
    for k in keys {
        if let Some(v) = decl.params.get(*k) {
            return Ok(strip_quotes(v.trim()).to_string());
        }
    }
    Err(missing_param(decl, "parameter", keys))
}

fn opt_bool(decl: &FeatureDecl, key: &str) -> Result<Option<bool>, FeatureError> {
    let Some(raw) = decl.params.get(key) else {
        return Ok(None);
    };
    match strip_quotes(raw.trim()).to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Ok(Some(true)),
        "false" | "0" | "no" => Ok(Some(false)),
        other => Err(FeatureError::InvalidParameter(format!(
            "invalid boolean `{other}` for `{key}` in feature {}",
            decl.id
        ))),
    }
}

fn opt_body_id(decl: &FeatureDecl, keys: &[&str]) -> Result<Option<BodyId>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            let id = strip_quotes(raw.trim())
                .parse::<u64>()
                .map(BodyId)
                .map_err(|_| {
                    FeatureError::InvalidParameter(format!(
                        "invalid body id `{raw}` for `{k}` in feature {}",
                        decl.id
                    ))
                })?;
            return Ok(Some(id));
        }
    }
    Ok(None)
}

fn req_body_id(decl: &FeatureDecl, keys: &[&str]) -> Result<BodyId, FeatureError> {
    opt_body_id(decl, keys)?.ok_or_else(|| missing_param(decl, "body id", keys))
}

fn opt_usize(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<Option<usize>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            let qty = params.eval_expr(strip_quotes(raw.trim()))?;
            if qty.dim != Dimension::DIMENSIONLESS {
                return Err(FeatureError::InvalidParameter(format!(
                    "integer parameter `{k}` must be dimensionless, got {}",
                    qty.dim
                )));
            }
            let rounded = qty.value.round();
            if rounded < 0.0 || (qty.value - rounded).abs() > 1e-9 {
                return Err(FeatureError::InvalidParameter(format!(
                    "parameter `{k}` must be a non-negative integer, got {}",
                    qty.value
                )));
            }
            return Ok(Some(rounded as usize));
        }
    }
    Ok(None)
}

fn req_usize(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<usize, FeatureError> {
    opt_usize(decl, params, keys)?.ok_or_else(|| missing_param(decl, "count", keys))
}

fn opt_len(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<Option<f64>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            return Ok(Some(eval_len_expr(strip_quotes(raw.trim()), params)?));
        }
    }
    Ok(None)
}

fn req_len(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<f64, FeatureError> {
    opt_len(decl, params, keys)?.ok_or_else(|| missing_param(decl, "length", keys))
}

fn opt_angle(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<Option<f64>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            return Ok(Some(eval_angle_expr(strip_quotes(raw.trim()), params)?));
        }
    }
    Ok(None)
}

fn req_angle(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<f64, FeatureError> {
    opt_angle(decl, params, keys)?.ok_or_else(|| missing_param(decl, "angle", keys))
}

fn opt_len_vec2(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<Option<[f64; 2]>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            return Ok(Some(parse_len_vec2_str(raw, params)?));
        }
    }
    Ok(None)
}

fn opt_len_vec3(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<Option<[f64; 3]>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            return Ok(Some(parse_len_vec3_str(raw, params)?));
        }
    }
    Ok(None)
}

fn req_len_vec3(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<[f64; 3], FeatureError> {
    opt_len_vec3(decl, params, keys)?.ok_or_else(|| missing_param(decl, "3D point", keys))
}

fn opt_dir_vec3(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<Option<[f64; 3]>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            return Ok(Some(parse_dir_vec3_str(raw, params)?));
        }
    }
    Ok(None)
}

fn req_dir_vec3(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<[f64; 3], FeatureError> {
    opt_dir_vec3(decl, params, keys)?.ok_or_else(|| missing_param(decl, "direction", keys))
}

fn eval_len_expr(expr_text: &str, params: &ParameterTable) -> Result<f64, FeatureError> {
    let qty = params.eval_expr(expr_text)?;
    if qty.dim == Dimension::DIMENSIONLESS && qty.value == 0.0 {
        return Ok(0.0);
    }
    Ok(to_unit(qty, Unit::Mm)?)
}

fn eval_angle_expr(expr_text: &str, params: &ParameterTable) -> Result<f64, FeatureError> {
    let qty = params.eval_expr(expr_text)?;
    if qty.dim == Dimension::DIMENSIONLESS {
        return Ok(qty.value);
    }
    Ok(to_unit(qty, Unit::Rad)?)
}

fn parse_len_vec2_str(raw: &str, params: &ParameterTable) -> Result<[f64; 2], FeatureError> {
    let parts = parse_bracket_items(raw);
    if parts.len() != 2 {
        return Err(FeatureError::InvalidParameter(format!(
            "expected 2D length vector `[u, v]`, got `{raw}`"
        )));
    }
    Ok([
        eval_len_expr(parts[0], params)?,
        eval_len_expr(parts[1], params)?,
    ])
}

fn parse_len_vec3_str(raw: &str, params: &ParameterTable) -> Result<[f64; 3], FeatureError> {
    let parts = parse_bracket_items(raw);
    if parts.len() != 3 {
        return Err(FeatureError::InvalidParameter(format!(
            "expected 3D length vector `[x, y, z]`, got `{raw}`"
        )));
    }
    Ok([
        eval_len_expr(parts[0], params)?,
        eval_len_expr(parts[1], params)?,
        eval_len_expr(parts[2], params)?,
    ])
}

fn parse_dir_vec3_str(raw: &str, params: &ParameterTable) -> Result<[f64; 3], FeatureError> {
    let clean = strip_quotes(raw.trim());
    match clean.to_ascii_lowercase().as_str() {
        "x" | "+x" => return Ok([1.0, 0.0, 0.0]),
        "-x" => return Ok([-1.0, 0.0, 0.0]),
        "y" | "+y" => return Ok([0.0, 1.0, 0.0]),
        "-y" => return Ok([0.0, -1.0, 0.0]),
        "z" | "+z" => return Ok([0.0, 0.0, 1.0]),
        "-z" => return Ok([0.0, 0.0, -1.0]),
        _ => {}
    }
    let parts = parse_bracket_items(raw);
    if parts.len() != 3 {
        return Err(FeatureError::InvalidParameter(format!(
            "expected 3D direction vector `[dx, dy, dz]`, got `{raw}`"
        )));
    }
    let mut out = [0.0_f64; 3];
    for (idx, p) in parts.iter().enumerate() {
        let qty = params.eval_expr(p.trim())?;
        if qty.dim != Dimension::DIMENSIONLESS {
            return Err(FeatureError::InvalidParameter(format!(
                "direction component `{p}` must be dimensionless, got {}",
                qty.dim
            )));
        }
        out[idx] = qty.value;
    }
    Ok(out)
}

fn parse_len_points2(raw: &str, params: &ParameterTable) -> Result<Vec<[f64; 2]>, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let inner = clean
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(clean);
    let items = split_top_level_items(inner, ',');
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(parse_len_vec2_str(item, params)?);
    }
    Ok(out)
}

fn parse_bracket_items(raw: &str) -> Vec<&str> {
    let clean = strip_quotes(raw.trim());
    let inner = clean
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .or_else(|| clean.strip_prefix('(').and_then(|s| s.strip_suffix(')')))
        .unwrap_or(clean);
    split_top_level_items(inner, ',')
}

fn split_top_level_items(s: &str, sep: char) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth_paren = 0usize;
    let mut depth_bracket = 0usize;
    let mut start = 0usize;

    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => depth_paren += 1,
            ')' => depth_paren = depth_paren.saturating_sub(1),
            '[' => depth_bracket += 1,
            ']' => depth_bracket = depth_bracket.saturating_sub(1),
            c if c == sep && depth_paren == 0 && depth_bracket == 0 => {
                out.push(s[start..idx].trim());
                start = idx + ch.len_utf8();
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() || !out.is_empty() {
        out.push(tail);
    }
    out
}

fn strip_quotes(s: &str) -> &str {
    s.strip_prefix('"')
        .and_then(|inner| inner.strip_suffix('"'))
        .unwrap_or(s)
}

#[cfg(test)]
mod tests {
    use calibr_model::{CstDocument, FamilyTable};

    use super::*;

    #[test]
    fn parse_feature_op_handles_cst_primitives_and_anchors()
    -> Result<(), Box<dyn std::error::Error>> {
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "param w = 40 mm\n",
            "param h = w / 2\n",
            "param d = 10 mm\n",
            "body 1 \"Block\"\n",
            "feature 1 box \"Base\" body=1 {\n",
            "    width = w\n",
            "    depth = h\n",
            "    height = d\n",
            "}\n",
            "feature 2 hole \"Mount\" body=1 deps=1 {\n",
            "    on_face = face:1:0:cap_end:0\n",
            "    diameter = 6 mm\n",
            "}\n",
            "feature 3 fillet \"EdgeBlend\" body=1 deps=2 {\n",
            "    radius = 1.5 mm\n",
            "    edges = all\n",
            "}\n",
            "feature 4 offset_face \"GrowTop\" body=1 deps=3 {\n",
            "    target = face:1:0:cap_end:0\n",
            "    distance = 2 mm\n",
            "}\n",
        );
        let doc = CstDocument::parse(src)?;
        let state = FamilyTable::from_document(&doc)?.resolve(&doc, None)?;

        let feats = doc.features();
        assert_eq!(feats.len(), 4);

        let op1 = parse_feature_op(feats[0], &state.parameters)?;
        assert!(matches!(
            op1,
            FeatureOp::Extrude(ExtrudeOp {
                distance_mm,
                profile: ProfileSource::Rect {
                    width_mm,
                    height_mm,
                    ..
                },
                ..
            }) if (distance_mm - 10.0).abs() < 1e-9
                && (width_mm - 40.0).abs() < 1e-9
                && (height_mm - 20.0).abs() < 1e-9
        ));

        let op2 = parse_feature_op(feats[1], &state.parameters)?;
        assert!(matches!(
            op2,
            FeatureOp::Hole(HoleOp {
                on_face: Some(_),
                kind: HoleKindSpec::Simple { diameter_mm, depth_mm: None, .. },
                ..
            }) if (diameter_mm - 6.0).abs() < 1e-9
        ));

        let op3 = parse_feature_op(feats[2], &state.parameters)?;
        assert!(matches!(
            op3,
            FeatureOp::Fillet(FilletOp {
                edges: EdgeSelection::AllEdges,
                radius_mm,
                ..
            }) if (radius_mm - 1.5).abs() < 1e-9
        ));

        let op4 = parse_feature_op(feats[3], &state.parameters)?;
        assert!(matches!(
            op4,
            FeatureOp::DirectEdit {
                op: DirectEditOp::OffsetFace { distance_mm, .. },
                ..
            } if (distance_mm - 2.0).abs() < 1e-9
        ));
        Ok(())
    }

    #[test]
    fn parse_feature_op_handles_curved_brep_features() -> Result<(), Box<dyn std::error::Error>> {
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "param wall = 1.5 mm\n",
            "param off = 0.5 mm\n",
            "body 1 \"Part\"\n",
            "body 2 \"Tube\"\n",
            "body 3 \"Frustum\"\n",
            "feature 1 box \"Base\" body=1 {\n",
            "    width = 20 mm\n",
            "    depth = 12 mm\n",
            "    height = 10 mm\n",
            "}\n",
            "feature 2 shell \"ThinWall\" body=1 deps=1 {\n",
            "    thickness = wall\n",
            "    open_faces = [face:1:0:cap_end:0]\n",
            "}\n",
            "feature 3 offset_solid \"Grow\" body=1 deps=2 {\n",
            "    distance = off\n",
            "}\n",
            "feature 4 variable_fillet \"VarBlend\" body=1 deps=3 {\n",
            "    edges = \"near:[5 mm, 0 mm, 0 mm]\"\n",
            "    law = \"linear\"\n",
            "    start_radius = 0.5 mm\n",
            "    end_radius = 1.5 mm\n",
            "}\n",
            "feature 5 nurbs_sweep \"Tube\" body=2 {\n",
            "    profile_radius = 1.5 mm\n",
            "    spine_points = \"[[0 mm, 0 mm, 0 mm], [0 mm, 0 mm, 10 mm]]\"\n",
            "    closed_spine = false\n",
            "}\n",
            "feature 6 nurbs_loft \"Frustum\" body=3 {\n",
            "    sections = \"circle([0 mm, 0 mm, 0 mm], 4 mm) | circle([0 mm, 0 mm, 8 mm], 2 mm)\"\n",
            "    start_condition = \"free\"\n",
            "    end_condition = \"free\"\n",
            "}\n",
        );
        let doc = CstDocument::parse(src)?;
        let state = FamilyTable::from_document(&doc)?.resolve(&doc, None)?;
        let feats = doc.features();
        assert_eq!(feats.len(), 6);

        let op2 = parse_feature_op(feats[1], &state.parameters)?;
        assert!(matches!(
            op2,
            FeatureOp::Shell(ShellSpec {
                body: BodyId(1),
                thickness,
                ref open_faces,
            }) if (thickness - 1.5).abs() < 1e-9 && open_faces.len() == 1
        ));

        let op3 = parse_feature_op(feats[2], &state.parameters)?;
        assert!(matches!(
            op3,
            FeatureOp::OffsetSolid(OffsetSolidSpec {
                body: BodyId(1),
                distance,
            }) if (distance - 0.5).abs() < 1e-9
        ));

        let op4 = parse_feature_op(feats[3], &state.parameters)?;
        assert!(matches!(
            op4,
            FeatureOp::VariableFillet(VariableFilletSpec {
                body: BodyId(1),
                ref edge_laws,
            }) if matches!(
                edge_laws.as_slice(),
                [(
                    EdgeSelector::NearPoint { .. },
                    FilletRadiusLaw::Linear { start, end }
                )] if (*start - 0.5).abs() < 1e-9 && (*end - 1.5).abs() < 1e-9
            )
        ));

        let op5 = parse_feature_op(feats[4], &state.parameters)?;
        assert!(matches!(
            op5,
            FeatureOp::NurbsSweep(NurbsSweepFeatureSpec {
                profile: NurbsSectionSpec::Circle { radius_mm, .. },
                ref spine_points,
                closed_spine: false,
                ..
            }) if (radius_mm - 1.5).abs() < 1e-9 && spine_points.len() == 2
        ));

        let op6 = parse_feature_op(feats[5], &state.parameters)?;
        assert!(matches!(
            op6,
            FeatureOp::NurbsLoft(NurbsLoftFeatureSpec {
                ref sections,
                start_condition: NurbsLoftEndCondition::Free,
                end_condition: NurbsLoftEndCondition::Free,
                ..
            }) if sections.len() == 2
        ));
        Ok(())
    }
}
