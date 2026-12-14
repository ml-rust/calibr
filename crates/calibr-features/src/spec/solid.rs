//! Solid, datum, pattern, primitive, and top-level FeatureOp specifications.

use std::collections::BTreeMap;

use cadr::brep::Profile2d;
use calibr_model::{BodyId, EntityAnchor, FeatureId};
use calibr_sketch::{Sketch2d, SketchPlane, extract_profiles};
use serde::{Deserialize, Serialize};

use crate::direct_edit::DirectEditOp;
use crate::error::FeatureError;
use crate::hole_standards::HoleStandardRef;

use super::sheet_metal::{
    SheetBaseFlangeSpec, SheetChainedFlangeSpec, SheetContourFlangeSpec, SheetEdgeFlangeSpec,
    SheetHemSpec, SheetJogSpec,
};
use super::surface::{
    BoundarySurfaceSpec, LoftSurfaceSpec, SurfaceExtendSpec, SurfaceKnitSpec, SurfaceTrimSpec,
    SweepSurfaceSpec, ThickenSpec,
};

pub(super) fn default_tangent_angle_tol_deg() -> f64 {
    5.0
}

/// Semantic role of a body in solid/hole grouping workflows.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum BodyRole {
    /// Additive solid volume (default).
    #[default]
    Solid,
    /// Subtractive hole volume applied during [`GroupSpec`] evaluation.
    Hole,
    /// Open non-solid surface shell body (`volume = 0` until knitted closed or thickened).
    Surface,
}

/// Body destination policy for generative or patterned features.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FeatureTargetBody {
    /// Creates or assigns the generated solid as body `BodyId` (refuses overwriting an existing body).
    NewBody(BodyId),
    /// Performs a union or cut into existing solid body `BodyId`.
    MergeInto(BodyId),
    /// Unions with `BodyId` when it already exists, or creates `BodyId` when absent.
    Auto(BodyId),
}

/// Supporting 3D plane specification for inline sketch profiles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    /// Named datum plane resolved from the evaluated datum registry.
    Datum {
        /// Name of the referenced datum plane.
        name: String,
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
        match self {
            Self::Xy { z_mm } => {
                if !z_mm.is_finite() {
                    return Err(FeatureError::InvalidParameter(
                        "XY plane z_mm must be finite".to_string(),
                    ));
                }
                Ok(SketchPlane::from_origin_axes(
                    [0.0, 0.0, *z_mm],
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
                    [0.0, *y_mm, 0.0],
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
                    [*x_mm, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                )?)
            }
            Self::Custom {
                origin_mm,
                u_axis,
                v_axis,
            } => Ok(SketchPlane::from_origin_axes(*origin_mm, *u_axis, *v_axis)?),
            Self::Datum { name } => Err(FeatureError::InvalidParameter(format!(
                "datum plane `{name}` must be resolved through the feature evaluator before profile extraction"
            ))),
        }
    }
}

/// Inner cutout loop inside an inline 2D [`ProfileSource`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ProfileHoleSpec {
    /// Circular inner hole loop in sketch `(u, v)` coordinates.
    Circle {
        /// Hole center `[u, v]` in millimeters.
        center_uv_mm: [f64; 2],
        /// Hole radius in millimeters (`> 0`).
        radius_mm: f64,
    },
    /// Polygonal inner hole loop in sketch `(u, v)` coordinates.
    Polygon {
        /// Ordered vertex coordinates `[u, v]` in millimeters (minimum 3 distinct vertices).
        points_uv_mm: Vec<[f64; 2]>,
    },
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
    /// Inline outer profile combined with one or more inner [`ProfileHoleSpec`] cutout loops.
    WithHoles {
        /// Outer boundary profile (`Rect`, `Circle`, or `Polygon`).
        outer: Box<Self>,
        /// Inner cutout loops carved inside `outer` on the same sketch plane.
        holes: Vec<ProfileHoleSpec>,
    },
}

impl ProfileSource {
    fn inline_plane(&self) -> Option<&SketchPlaneSpec> {
        match self {
            Self::Sketch { .. } => None,
            Self::Rect { plane, .. } | Self::Circle { plane, .. } | Self::Polygon { plane, .. } => {
                Some(plane)
            }
            Self::WithHoles { outer, .. } => outer.inline_plane(),
        }
    }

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
            Self::Rect { .. }
            | Self::Circle { .. }
            | Self::Polygon { .. }
            | Self::WithHoles { .. } => {
                let plane = self.inline_plane().ok_or_else(|| {
                    FeatureError::InvalidParameter(
                        "inline profile with holes requires an inline outer profile plane"
                            .to_string(),
                    )
                })?;
                let sp = plane.to_sketch_plane()?;
                let mut sk = Sketch2d::new(sp);
                populate_inline_profile_sketch(self, &mut sk)?;
                extract_single_profile(&sk)
            }
        }
    }
}

fn populate_inline_profile_sketch(
    src: &ProfileSource,
    sk: &mut Sketch2d,
) -> Result<(), FeatureError> {
    match src {
        ProfileSource::Rect {
            origin_uv_mm,
            width_mm,
            height_mm,
            ..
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
            let [u0, v0] = *origin_uv_mm;
            let u1 = u0 + width_mm;
            let v1 = v0 + height_mm;
            sk.add_line([u0, v0], [u1, v0], true, false)?;
            sk.add_line([u1, v0], [u1, v1], true, false)?;
            sk.add_line([u1, v1], [u0, v1], true, false)?;
            sk.add_line([u0, v1], [u0, v0], true, false)?;
            Ok(())
        }
        ProfileSource::Circle {
            center_uv_mm,
            radius_mm,
            ..
        } => {
            if !radius_mm.is_finite() || *radius_mm <= 0.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "circle radius must be positive, got {radius_mm}"
                )));
            }
            sk.add_circle(*center_uv_mm, *radius_mm, true, false)?;
            Ok(())
        }
        ProfileSource::Polygon { points_uv_mm, .. } => {
            if points_uv_mm.len() < 3 {
                return Err(FeatureError::InvalidParameter(
                    "polygon profile requires at least 3 vertices".to_string(),
                ));
            }
            for idx in 0..points_uv_mm.len() {
                let a = points_uv_mm[idx];
                let b = points_uv_mm[(idx + 1) % points_uv_mm.len()];
                sk.add_line(a, b, true, false)?;
            }
            Ok(())
        }
        ProfileSource::WithHoles { outer, holes } => {
            populate_inline_profile_sketch(outer, sk)?;
            for hole in holes {
                match hole {
                    ProfileHoleSpec::Circle {
                        center_uv_mm,
                        radius_mm,
                    } => {
                        if !radius_mm.is_finite() || *radius_mm <= 0.0 {
                            return Err(FeatureError::InvalidParameter(format!(
                                "hole circle radius must be positive, got {radius_mm}"
                            )));
                        }
                        sk.add_circle(*center_uv_mm, *radius_mm, true, false)?;
                    }
                    ProfileHoleSpec::Polygon { points_uv_mm } => {
                        if points_uv_mm.len() < 3 {
                            return Err(FeatureError::InvalidParameter(
                                "hole polygon requires at least 3 vertices".to_string(),
                            ));
                        }
                        for idx in 0..points_uv_mm.len() {
                            let a = points_uv_mm[idx];
                            let b = points_uv_mm[(idx + 1) % points_uv_mm.len()];
                            sk.add_line(a, b, true, false)?;
                        }
                    }
                }
            }
            Ok(())
        }
        ProfileSource::Sketch { .. } => Err(FeatureError::InvalidParameter(
            "named Sketch source cannot be embedded inside ProfileSource::WithHoles".to_string(),
        )),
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

/// Selector resolving a single B-Rep vertex on a target solid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum VertexSelector {
    /// Resolve via a persistent topological naming anchor.
    Anchor(Box<EntityAnchor>),
    /// Resolve the vertex whose coordinates lie closest within `tolerance_mm` of `point_mm`.
    NearPoint {
        /// 3D probe point `[x, y, z]` in millimeters.
        point_mm: [f64; 3],
        /// Distance tolerance in millimeters (`>= 0`).
        tolerance_mm: f64,
    },
}

/// Termination condition governing linear extrusion depth.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub enum ExtrudeEndCondition {
    /// Extrude to the explicit distance(s) specified on [`ExtrudeOp`].
    #[default]
    Blind,
    /// Extrude completely through the target body along the profile normal.
    ThroughAll,
    /// Terminate the extrusion cleanly on a resolved planar face of the target body.
    UpToFace(FaceSelector),
    /// Terminate at the first solid face encountered along the extrusion direction.
    UpToNext,
    /// Terminate at a resolved B-Rep vertex projected onto the extrusion normal.
    UpToVertex(VertexSelector),
    /// Terminate at a signed offset distance in millimeters from a resolved planar face.
    OffsetFromSurface {
        /// Target planar face selector.
        face: FaceSelector,
        /// Signed offset from the target face along the extrusion direction in millimeters.
        offset_mm: f64,
    },
}

/// Optional secondary-direction specification for asymmetric dual-direction extrusions.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ExtrudeDirection2 {
    /// Termination end condition along the negative extrusion normal.
    #[serde(default)]
    pub end_condition: ExtrudeEndCondition,
    /// Explicit distance in millimeters when `end_condition` is `Blind`.
    #[serde(default)]
    pub distance_mm: f64,
    /// Optional draft taper angle in degrees along Direction 2.
    #[serde(default)]
    pub draft_deg: Option<f64>,
}

/// Parametric linear extrusion feature specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtrudeOp {
    /// Profile cross-section source.
    pub profile: ProfileSource,
    /// Forward extrusion distance in millimeters (`> 0` for `Blind`, ignored when overridden by `end_condition`).
    pub distance_mm: f64,
    /// When `true`, extrudes symmetrically in `[-distance_mm / 2, +distance_mm / 2]`.
    pub symmetric: bool,
    /// When `true`, subtracts (`Difference`) the extruded volume from `target`.
    pub cut: bool,
    /// Body creation or merge policy.
    pub target: FeatureTargetBody,
    /// Semantic solid or hole role assigned when creating a new body.
    #[serde(default)]
    pub role: BodyRole,
    /// Optional draft taper angle in degrees (`> 0` tapers inward along extrusion direction).
    #[serde(default)]
    pub draft_deg: Option<f64>,
    /// Optional thin-wall thickness in millimeters extruding open or closed profiles as a hollow wall.
    #[serde(default)]
    pub thin_wall_mm: Option<f64>,
    /// Optional asymmetric backward extrusion depth in millimeters (`-neg_depth` along normal).
    #[serde(default)]
    pub neg_depth: Option<f64>,
    /// Termination end condition (`Blind`, `ThroughAll`, `UpToFace`, `UpToNext`, `UpToVertex`, `OffsetFromSurface`).
    #[serde(default)]
    pub end_condition: ExtrudeEndCondition,
    /// Optional second-direction extrusion settings (`-normal` direction).
    #[serde(default)]
    pub direction2: Option<ExtrudeDirection2>,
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
    /// Semantic solid or hole role assigned when creating a new body.
    #[serde(default)]
    pub role: BodyRole,
    /// When `true`, revolves symmetrically `[-angle_rad / 2, +angle_rad / 2]` around the sketch plane.
    #[serde(default)]
    pub symmetric: bool,
    /// Optional thin-wall thickness in millimeters revolving open or closed profiles as a hollow wall.
    #[serde(default)]
    pub thin_wall_mm: Option<f64>,
    /// Optional termination condition (`UpToFace` supported for planar stop faces).
    #[serde(default)]
    pub end_condition: Option<ExtrudeEndCondition>,
}

/// Counterbore or countersink seat cut on the far (exit) face of a through-hole.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum FarSideSeatSpec {
    /// Enlarged flat-bottomed cylindrical counterbore pocket cut inward from the exit face.
    Counterbore {
        /// Counterbore seat diameter in millimeters (`> main bore diameter`).
        diameter_mm: f64,
        /// Axial counterbore depth inward from the exit face in millimeters (`> 0`).
        depth_mm: f64,
    },
    /// Conical countersink chamfer cut inward from the exit face.
    Countersink {
        /// Outer countersink diameter at the exit face in millimeters (`> main bore diameter`).
        diameter_mm: f64,
        /// Included conical countersink angle in degrees `(0, 180)`.
        angle_deg: f64,
    },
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
    /// Tapped threaded hole drilled to `minor_diameter_mm` while recording `pitch_mm` metadata.
    Tapped {
        /// Thread pitch in millimeters (`> 0`).
        pitch_mm: f64,
        /// Tap-drill minor diameter in millimeters (`> 0`).
        minor_diameter_mm: f64,
        /// Optional axial blind depth in millimeters (`None` for through-hole).
        #[serde(default)]
        depth_mm: Option<f64>,
    },
    /// Self-supporting 3D-printable teardrop hole whose pointed peak aligns with `up_axis`.
    Teardrop {
        /// Base cylindrical diameter in millimeters (`> 0`).
        diameter_mm: f64,
        /// Optional axial blind depth in millimeters (`None` for through-hole).
        depth_mm: Option<f64>,
        /// Overhang roof angle in degrees `(0, 90)` measured from horizontal (`45.0` default).
        overhang_angle_deg: f64,
        /// Preferred build-up vector projected onto the entry plane (`[0.0, 0.0, 1.0]` default).
        up_axis: [f64; 3],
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
    /// Optional counterbore or countersink seat cut inward from the far-side exit face on through-holes.
    #[serde(default)]
    pub far_side_seat: Option<FarSideSeatSpec>,
    /// Optional ISO Metric or ANSI Unified fastener standard metadata.
    #[serde(default)]
    pub standard: Option<HoleStandardRef>,
    /// Optional additional entry points `[x, y, z]` in millimeters for multi-hole sketch patterns.
    #[serde(default)]
    pub extra_entry_points_mm: Vec<[f64; 3]>,
}

/// Strategy for selecting B-Rep edges for fillet or chamfer operations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum EdgeSelection {
    /// Resolve specific edges via persistent topological naming anchors.
    Anchors(Vec<EntityAnchor>),
    /// Select all edges on the target solid in deterministic order.
    AllEdges,
    /// Select all non-seam sharp edges on the target solid, skipping smooth/tangent edges.
    SharpEdges,
    /// Select edges whose midpoint or curve lies within `tolerance_mm` of target 3D points.
    NearPoints(Vec<([f64; 3], f64)>),
    /// Selects live non-seam edges whose provenance origin matches `feature_id`.
    ByFeatureOrigin {
        /// Upstream feature whose generated or owned edges are selected.
        feature_id: FeatureId,
        /// When `true`, keep only strictly concave edges (e.g., boss or blade root intersections).
        concave_only: bool,
    },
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
    /// When `true`, expands resolved seed edges along G1 tangent-continuous chains.
    #[serde(default)]
    pub tangent_chain: bool,
    /// Angular tolerance in degrees for tangent-chain propagation (default `5.0`).
    #[serde(default = "default_tangent_angle_tol_deg")]
    pub tangent_angle_tol_deg: f64,
    /// Optional per-edge variable-radius laws overriding constant `radius_mm` when non-empty.
    #[serde(default)]
    pub variable_radii: Vec<(EdgeSelector, FilletRadiusLaw)>,
}

/// Chamfer sizing mode.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum ChamferMode {
    /// Explicit setback distances `(d1_mm, d2_mm)` along adjacent faces.
    #[default]
    TwoDistances,
    /// Single setback distance `distance_mm` paired with bevel `angle_deg` (`d2 = d1 * tan(angle)`).
    DistanceAngle {
        /// Primary setback distance in millimeters (`> 0`).
        distance_mm: f64,
        /// Chamfer angle in degrees `(0, 90)`.
        angle_deg: f64,
    },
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
    /// Chamfer sizing mode (`TwoDistances` or `DistanceAngle`).
    #[serde(default)]
    pub mode: ChamferMode,
    /// When `true`, expands resolved seed edges along G1 tangent-continuous chains.
    #[serde(default)]
    pub tangent_chain: bool,
    /// Angular tolerance in degrees for tangent-chain propagation (default `5.0`).
    #[serde(default = "default_tangent_angle_tol_deg")]
    pub tangent_angle_tol_deg: f64,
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

/// Linear solid or feature pattern specification (1D or 2D grid).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinearPatternOp {
    /// Body containing the seed solid to pattern.
    pub source_body: BodyId,
    /// Output target body policy (set `MergeInto(base)` to add/cut patterned tool into another body).
    pub target: FeatureTargetBody,
    /// Linear direction 1 vector.
    pub direction: [f64; 3],
    /// Pitch between adjacent instances along direction 1 in millimeters (`> 0`).
    pub spacing_mm: f64,
    /// Total number of instances along direction 1 including the seed (`>= 1`).
    pub count: usize,
    /// Keep patterned instances as separate bodies rather than attempting union merge.
    pub separate_bodies: bool,
    /// When `target` is `MergeInto(other)` with `other != source_body`, subtract instances instead of unioning.
    pub subtract: bool,
    /// Optional flag removing `source_body` when patterning into a different target body.
    pub consume_source: bool,
    /// Optional secondary direction vector for 2D grid patterns.
    #[serde(default)]
    pub direction2: Option<[f64; 3]>,
    /// Optional pitch along direction 2 in millimeters (`> 0`).
    #[serde(default)]
    pub spacing2_mm: Option<f64>,
    /// Optional instance count along direction 2 (`>= 1`).
    #[serde(default)]
    pub count2: Option<usize>,
    /// Grid indices `(i, j)` omitted from the pattern (`0`-based).
    #[serde(default)]
    pub skip_instances: Vec<(usize, usize)>,
    /// Optional upstream feature IDs to pattern instead of the entire `source_body`.
    #[serde(default)]
    pub source_features: Vec<FeatureId>,
    /// Optional additional bodies patterned alongside `source_body`.
    #[serde(default)]
    pub extra_bodies: Vec<BodyId>,
}

/// Circular solid or feature pattern specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    /// Zero-based instance indices omitted from the pattern.
    #[serde(default)]
    pub skip_instances: Vec<usize>,
    /// Optional upstream feature IDs to pattern instead of the entire `source_body`.
    #[serde(default)]
    pub source_features: Vec<FeatureId>,
    /// Optional additional bodies patterned alongside `source_body`.
    #[serde(default)]
    pub extra_bodies: Vec<BodyId>,
}

/// Planar mirror specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    /// Optional upstream feature IDs to mirror instead of the entire `source_body`.
    #[serde(default)]
    pub source_features: Vec<FeatureId>,
    /// Optional additional bodies mirrored alongside `source_body`.
    #[serde(default)]
    pub extra_bodies: Vec<BodyId>,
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
    /// Selects live non-seam edges whose provenance origin matches `feature_id`.
    ByFeatureOrigin {
        /// Upstream feature whose generated or owned edges are selected.
        feature_id: FeatureId,
        /// When `true`, keep only strictly concave edges (e.g., boss or blade root intersections).
        concave_only: bool,
    },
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
    /// When `true`, expands resolved seed edges along G1 tangent-continuous chains.
    #[serde(default)]
    pub tangent_chain: bool,
    /// Angular tolerance in degrees for tangent-chain propagation (default `5.0`).
    #[serde(default = "default_tangent_angle_tol_deg")]
    pub tangent_angle_tol_deg: f64,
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
    /// Optional named 2D [`Sketch2d`] profile overriding [`Self::profile`] when present.
    #[serde(default)]
    pub profile_sketch: Option<String>,
    /// Ordered 3D spine interpolation points `[x, y, z]` in millimeters (`>= 2`, or `>= 3` when closed).
    pub spine_points: Vec<[f64; 3]>,
    /// Optional ordered list of named 2D [`Sketch2d`] paths lifted into a composite `PathChain` spine when non-empty.
    #[serde(default)]
    pub path_sketches: Vec<String>,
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
    /// Optional named 2D [`Sketch2d`] section profiles overriding [`Self::sections`] when non-empty.
    #[serde(default)]
    pub section_sketches: Vec<String>,
    /// Continuity condition at the start section (`v = 0`).
    pub start_condition: NurbsLoftEndCondition,
    /// Continuity condition at the end section (`v = 1`).
    pub end_condition: NurbsLoftEndCondition,
    /// Optional 3D guide rail point sequences interpolated into NURBS rails for Gordon lofting.
    #[serde(default)]
    pub guides: Vec<Vec<[f64; 3]>>,
    /// When `true`, subtracts (`Difference`) the lofted solid from `target`.
    pub cut: bool,
    /// Body creation or merge policy.
    pub target: FeatureTargetBody,
}

/// Base plane reference for constructing a [`DatumPlaneSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DatumPlaneRef {
    /// Global XY coordinate plane (`normal = +Z`).
    Xy,
    /// Global XZ coordinate plane (`normal = +Y`).
    Xz,
    /// Global YZ coordinate plane (`normal = +X`).
    Yz,
    /// Planar face on an evaluated solid body.
    Face {
        /// Body containing the reference planar face.
        body: BodyId,
        /// Selector resolving the reference planar face.
        face: FaceSelector,
    },
    /// Previously evaluated datum plane by name.
    Datum(String),
    /// Explicit orthonormal plane basis.
    Custom {
        /// Plane origin `[x, y, z]` in millimeters.
        origin_mm: [f64; 3],
        /// Horizontal `+u` axis vector.
        u_axis: [f64; 3],
        /// Vertical `+v` axis vector.
        v_axis: [f64; 3],
    },
}

/// Parametric reference datum plane specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatumPlaneSpec {
    /// Unique datum plane name stored in the evaluated model.
    pub name: String,
    /// Base plane or planar face reference.
    pub reference: DatumPlaneRef,
    /// Signed offset along the base plane normal in millimeters.
    pub offset_mm: f64,
    /// When `true`, negates the plane normal (and `v_axis` to preserve right-handedness).
    pub flip_normal: bool,
}

/// Geometry source for constructing a [`DatumAxisSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DatumAxisSource {
    /// Axis passing from `start_mm` toward `end_mm`.
    TwoPoints {
        /// Start point `[x, y, z]` in millimeters.
        start_mm: [f64; 3],
        /// End point `[x, y, z]` in millimeters (distinct from `start_mm`).
        end_mm: [f64; 3],
    },
    /// Axis defined by an origin point and direction vector.
    PointDirection {
        /// Origin point `[x, y, z]` in millimeters.
        origin_mm: [f64; 3],
        /// Axis direction vector.
        direction: [f64; 3],
    },
    /// Axis extracted from a cylindrical or conical face on an evaluated body.
    CylindricalFace {
        /// Body containing the cylindrical or conical face.
        body: BodyId,
        /// Selector resolving the cylindrical or conical face.
        face: FaceSelector,
    },
}

/// Parametric reference datum axis specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatumAxisSpec {
    /// Unique datum axis name stored in the evaluated model.
    pub name: String,
    /// Axis definition source.
    pub source: DatumAxisSource,
}

/// Geometry source for constructing a [`DatumPointSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DatumPointSource {
    /// Explicit 3D Cartesian coordinates in millimeters.
    Coords([f64; 3]),
    /// Centroid of a resolved B-Rep face on an evaluated body.
    FaceCentroid {
        /// Body containing the reference face.
        body: BodyId,
        /// Selector resolving the reference face.
        face: FaceSelector,
    },
    /// Point at `(u, v)` coordinates on a named evaluated datum plane.
    PlaneUv {
        /// Name of the referenced datum plane.
        datum_plane: String,
        /// In-plane `[u, v]` coordinates in millimeters.
        uv_mm: [f64; 2],
    },
}

/// Parametric reference datum point specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatumPointSpec {
    /// Unique datum point name stored in the evaluated model.
    pub name: String,
    /// Point definition source.
    pub source: DatumPointSource,
}

/// Parametric face draft specification tapering planar side faces along a pull direction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DraftSpec {
    /// Target solid body to draft.
    pub body: BodyId,
    /// Mold pull direction vector.
    pub pull_direction: [f64; 3],
    /// Point lying on the stationary neutral plane in millimeters.
    pub neutral_plane_origin_mm: [f64; 3],
    /// Optional face selector overriding the neutral plane origin and normal.
    pub neutral_face: Option<FaceSelector>,
    /// Draft angle in degrees (`> 0` tapers inward along `pull_direction`, `< 0` flares outward).
    pub angle_deg: f64,
    /// Specific planar side faces to draft (empty automatically selects all planar side faces
    /// perpendicular to `pull_direction`).
    pub faces: Vec<FaceSelector>,
}

/// Thickness extrusion side policy for structural ribs and webs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RibSide {
    /// Symmetric mid-plane extrusion (`[-thickness/2, +thickness/2]`).
    MidPlane,
    /// One-sided extrusion along `+plane_normal`.
    Positive,
    /// One-sided extrusion along `-plane_normal`.
    Negative,
}

/// Parametric structural rib/web feature unioned into a target body.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RibSpec {
    /// Target solid body to reinforce.
    pub target_body: BodyId,
    /// Supporting sketch plane for the 2D rib line or polyline profile.
    pub plane: SketchPlaneSpec,
    /// Ordered 2D profile vertices `[u, v]` in millimeters (`>= 2` points).
    pub profile_points_uv_mm: Vec<[f64; 2]>,
    /// Rib wall thickness perpendicular to `plane` in millimeters (`> 0`).
    pub thickness_mm: f64,
    /// Mid-plane or one-sided extrusion policy.
    pub side: RibSide,
    /// Optional in-plane closing direction toward `target_body` for open line/polyline profiles.
    pub extrude_dir_uv: Option<[f64; 2]>,
}

/// 3D-printing radial and axial thread clearance preset.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum ThreadClearancePreset {
    /// Nominal ISO/Unified thread geometry with zero clearance.
    #[default]
    None,
    /// Standard FDM filament print clearance (`0.20 mm` radial, `0.15 mm` axial).
    FdmStandard,
    /// Tight-fit FDM filament print clearance (`0.12 mm` radial, `0.10 mm` axial).
    FdmTight,
    /// SLA/MSLA resin print clearance (`0.08 mm` radial, `0.06 mm` axial).
    SlaResin,
    /// Custom non-negative radial and axial clearance offsets in millimeters.
    Custom {
        /// Radial thread offset in millimeters (`>= 0.0`).
        radial_mm: f64,
        /// Axial tooth/groove width offset in millimeters (`>= 0.0`).
        axial_mm: f64,
    },
}

impl ThreadClearancePreset {
    /// Returns `(radial_mm, axial_mm)` clearance offsets in millimeters clamped to `>= 0.0`.
    #[must_use]
    pub fn clearances_mm(self) -> (f64, f64) {
        match self {
            Self::None => (0.0, 0.0),
            Self::FdmStandard => (0.20, 0.15),
            Self::FdmTight => (0.12, 0.10),
            Self::SlaResin => (0.08, 0.06),
            Self::Custom {
                radial_mm,
                axial_mm,
            } => (radial_mm.max(0.0), axial_mm.max(0.0)),
        }
    }
}

/// Parametric helical thread solid swept along a cylindrical axis via NURBS sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HelixThreadSpec {
    /// Starting point on the thread axis in millimeters.
    pub axis_origin_mm: [f64; 3],
    /// Thread axis direction vector.
    pub axis_dir: [f64; 3],
    /// Axial thread pitch per full turn in millimeters (`> 0`).
    pub pitch_mm: f64,
    /// Number of helical turns (`> 0`).
    pub turns: f64,
    /// Outer (major) thread radius in millimeters (`> minor_radius_mm`).
    pub major_radius_mm: f64,
    /// Root (minor) thread radius in millimeters (`> 0`).
    pub minor_radius_mm: f64,
    /// Right-handed (`true`) or left-handed (`false`) helix orientation.
    pub right_handed: bool,
    /// Number of RMF samples along the helix spine (`0` selects an automatic kernel default).
    pub spine_samples: usize,
    /// When `true`, subtracts (`Difference`) the thread solid from `target`.
    pub cut: bool,
    /// Body creation or merge policy.
    pub target: FeatureTargetBody,
    /// 3D-printing radial and axial thread clearance preset.
    #[serde(default)]
    pub clearance: ThreadClearancePreset,
}

/// Parametric analytic sphere primitive specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SphereSpec {
    /// Target body identifier created or replaced by this primitive.
    pub body: BodyId,
    /// Sphere center `[x, y, z]` in millimeters.
    pub center: [f64; 3],
    /// Sphere radius in millimeters (`> 0`).
    pub radius: f64,
    /// Semantic solid or hole role.
    #[serde(default)]
    pub role: BodyRole,
}

/// Parametric analytic cone or circular frustum primitive specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConeSpec {
    /// Target body identifier created or replaced by this primitive.
    pub body: BodyId,
    /// Center of the bottom base circle `[x, y, z]` in millimeters.
    pub base_center: [f64; 3],
    /// Non-zero cone axis direction pointing from base to top.
    pub axis: [f64; 3],
    /// Bottom base radius in millimeters (`>= 0`).
    pub bottom_radius: f64,
    /// Top cap radius in millimeters (`>= 0`, `0.0` produces a pointed cone).
    pub top_radius: f64,
    /// Axial height in millimeters (`> 0`).
    pub height: f64,
    /// Semantic solid or hole role.
    #[serde(default)]
    pub role: BodyRole,
}

/// Parametric analytic torus primitive specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TorusSpec {
    /// Target body identifier created or replaced by this primitive.
    pub body: BodyId,
    /// Torus center `[x, y, z]` in millimeters.
    pub center: [f64; 3],
    /// Symmetry axis direction vector.
    pub axis: [f64; 3],
    /// Major radius from center to tube centerline in millimeters (`> minor_radius`).
    pub major_radius: f64,
    /// Minor tube cross-section radius in millimeters (`> 0`).
    pub minor_radius: f64,
    /// Semantic solid or hole role.
    #[serde(default)]
    pub role: BodyRole,
}

/// Parametric right-triangular wedge primitive specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WedgeSpec {
    /// Target body identifier created or replaced by this primitive.
    pub body: BodyId,
    /// Minimum AABB corner `[x, y, z]` in millimeters.
    pub origin: [f64; 3],
    /// Extent along `+X` in millimeters (`> 0`).
    pub size_x: f64,
    /// Extent along `+Y` in millimeters (`> 0`).
    pub size_y: f64,
    /// Extent along `+Z` in millimeters (`> 0`).
    pub size_z: f64,
    /// Semantic solid or hole role.
    #[serde(default)]
    pub role: BodyRole,
}

/// Parametric regular polygonal prism primitive specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PrismSpec {
    /// Target body identifier created or replaced by this primitive.
    pub body: BodyId,
    /// Center of the bottom base polygon `[x, y, z]` in millimeters.
    pub center: [f64; 3],
    /// Circumradius of the regular base polygon in millimeters (`> 0`).
    pub radius: f64,
    /// Number of polygon sides (`>= 3`).
    pub sides: usize,
    /// Extrusion height along `+Z` in millimeters (`> 0`).
    pub height: f64,
    /// Semantic solid or hole role.
    #[serde(default)]
    pub role: BodyRole,
}

/// Parametric extruded 3D geometric block-letter text primitive specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Text3dSpec {
    /// Target body identifier created or replaced by this primitive.
    pub body: BodyId,
    /// ASCII text string to extrude into geometric block-letter solids.
    pub text: String,
    /// Baseline-left origin `[x, y, z]` in millimeters.
    pub origin: [f64; 3],
    /// Total letter height along `+Y` in millimeters (`> 0`).
    pub height_mm: f64,
    /// Extrusion depth along `+Z` in millimeters (`> 0`).
    pub depth_mm: f64,
    /// Semantic solid or hole role.
    #[serde(default)]
    pub role: BodyRole,
}

/// Spatial group operation unioning all [`BodyRole::Solid`] bodies and subtracting all
/// [`BodyRole::Hole`] bodies into a single manifold solid.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupSpec {
    /// Output body identifier receiving the combined manifold solid.
    pub body: BodyId,
    /// Ordered list of input bodies to group.
    pub target_bodies: Vec<BodyId>,
    /// Human-readable name assigned to the grouped solid body.
    pub name: String,
}

/// Axis-aligned bounding box alignment mode for [`AlignSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AlignMode {
    /// Align minimum AABB coordinates (`min_i`).
    Min,
    /// Align AABB midpoints (`0.5 * (min_i + max_i)`).
    Center,
    /// Align maximum AABB coordinates (`max_i`).
    Max,
}

/// Spatial alignment operation translating selected bodies to align their exact AABBs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlignSpec {
    /// Ordered list of bodies to align.
    pub bodies: Vec<BodyId>,
    /// Optional alignment mode along the global X axis.
    pub axis_x: Option<AlignMode>,
    /// Optional alignment mode along the global Y axis.
    pub axis_y: Option<AlignMode>,
    /// Optional alignment mode along the global Z axis.
    pub axis_z: Option<AlignMode>,
}

/// Spatial operation translating a body along Z so its exact `z_min` rests on `plane_z`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DropToWorkplaneSpec {
    /// Target body to translate onto the workplane.
    pub body: BodyId,
    /// Target workplane elevation `z` in millimeters.
    pub plane_z: f64,
}

/// Typed parametric 3D feature operation supported by the Calibr feature evaluator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FeatureOp {
    /// Named or inline 2D sketch node.
    Sketch(SketchFeatureOp),
    /// Reference datum plane.
    DatumPlane(DatumPlaneSpec),
    /// Reference datum axis.
    DatumAxis(DatumAxisSpec),
    /// Reference datum point.
    DatumPoint(DatumPointSpec),
    /// Linear boss or cut extrusion.
    Extrude(ExtrudeOp),
    /// Solid boss or cut revolution.
    Revolve(RevolveOp),
    /// Analytic sphere primitive.
    Sphere(SphereSpec),
    /// Analytic cone or circular frustum primitive.
    Cone(ConeSpec),
    /// Analytic torus primitive.
    Torus(TorusSpec),
    /// Right-triangular wedge primitive.
    Wedge(WedgeSpec),
    /// Regular polygonal prism primitive.
    Prism(PrismSpec),
    /// Extruded 3D geometric block-letter text primitive.
    Text3d(Text3dSpec),
    /// Solid/hole boolean group combination.
    Group(GroupSpec),
    /// Exact AABB spatial alignment of multiple bodies.
    Align(AlignSpec),
    /// Drop a body along Z so its exact `z_min` equals `plane_z`.
    DropToWorkplane(DropToWorkplaneSpec),
    /// Simple, counterbored, or countersunk hole feature.
    Hole(HoleOp),
    /// Constant-radius rolling-ball edge fillet.
    Fillet(FilletOp),
    /// Edge setback chamfer.
    Chamfer(ChamferOp),
    /// Planar side-face draft operation.
    Draft(DraftSpec),
    /// Structural rib or web unioned into a target body.
    Rib(RibSpec),
    /// Helical thread solid swept along a cylindrical axis.
    HelixThread(HelixThreadSpec),
    /// Thin-wall solid shelling operation.
    Shell(ShellSpec),
    /// Uniform outward/inward solid face offset operation.
    OffsetSolid(OffsetSolidSpec),
    /// Variable-radius rolling-ball edge fillet operation.
    VariableFillet(VariableFilletSpec),
    /// Curved NURBS solid sweep along a 3D spine.
    NurbsSweep(NurbsSweepFeatureSpec),
    /// Curved NURBS solid loft through ordered closed sections and optional guide rails.
    NurbsLoft(NurbsLoftFeatureSpec),
    /// Open NURBS loft surface body.
    LoftSurface(LoftSurfaceSpec),
    /// Open 1-rail or 2-rail NURBS sweep surface body.
    SweepSurface(SweepSurfaceSpec),
    /// Open G2 boundary/fill surface body.
    BoundarySurface(BoundarySurfaceSpec),
    /// Mutual surface-surface trim operation.
    SurfaceTrim(SurfaceTrimSpec),
    /// Open surface boundary extension operation.
    SurfaceExtend(SurfaceExtendSpec),
    /// Open surface knitting operation (upgrades to closed solid when `free_edges == 0`).
    SurfaceKnit(SurfaceKnitSpec),
    /// Open surface shell thickening operation producing a watertight closed solid.
    Thicken(ThickenSpec),
    /// Sheet-metal stationary base tab feature.
    SheetBaseFlange(SheetBaseFlangeSpec),
    /// Sheet-metal bent edge flange feature.
    SheetEdgeFlange(SheetEdgeFlangeSpec),
    /// Sheet-metal 180-degree closed or teardrop hem feature.
    SheetHem(SheetHemSpec),
    /// Sheet-metal stepped offset bend-pair jog feature.
    SheetJog(SheetJogSpec),
    /// Sheet-metal contour flange feature (`sheet_metal::v2`).
    SheetContourFlange(SheetContourFlangeSpec),
    /// Sheet-metal multi-stage chained flange feature (`sheet_metal::v2`).
    SheetChainedFlange(SheetChainedFlangeSpec),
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
