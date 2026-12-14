//! Typed parametric feature specifications and CST-to-feature parser.

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, TAU};

use cadr::brep::{EntityKind, LocalRole, OriginFeature, PersistentRef, Profile2d};
use calibr_model::{
    BodyId, Dimension, EntityAnchor, EntityKindDto, FeatureDecl, FeatureId, ParameterTable,
    Quantity, Unit, to_unit,
};
use calibr_sketch::{Sketch2d, SketchPlane, extract_profiles};
use serde::{Deserialize, Serialize};

use crate::direct_edit::DirectEditOp;
use crate::error::FeatureError;
use crate::hole_standards::{
    HoleFitClass, HoleStandardKind, HoleStandardRef, HoleStandardSystem, lookup_row, lookup_row_any,
};
use crate::sheet_metal::{BendAllowanceModel, BendDirection, FlangeEdge, HemKind, ReliefKind};

fn default_tangent_angle_tol_deg() -> f64 {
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

/// CST parametric sheet-metal base tab feature specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SheetBaseFlangeSpec {
    /// Target body created for the sheet-metal part.
    pub body: BodyId,
    /// Human-readable sheet-metal part name.
    pub name: String,
    /// Base tab width along `+X` in millimeters (`> 0`).
    pub width_mm: f64,
    /// Base tab depth along `+Y` in millimeters (`> 0`).
    pub depth_mm: f64,
    /// Uniform sheet thickness in millimeters (`> 0`).
    pub thickness_mm: f64,
    /// Bend allowance / bend deduction calculation model.
    pub allowance: BendAllowanceModel,
    /// Optional circular through-holes `(center_xy_mm, radius_mm)` on the base tab.
    pub base_holes: Vec<([f64; 2], f64)>,
}

/// CST parametric sheet-metal edge flange feature specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SheetEdgeFlangeSpec {
    /// Existing sheet-metal body to bend.
    pub target_body: BodyId,
    /// Stable flange identifier.
    pub flange_id: u32,
    /// Base perimeter edge where the flange attaches.
    pub edge: FlangeEdge,
    /// Outside mold line leg length in millimeters (`> 0`).
    pub length_mm: f64,
    /// Bend sweep angle in radians (`0 < angle_rad < PI`).
    pub angle_rad: f64,
    /// Inside bend radius in millimeters (`>= 0`).
    pub inner_radius_mm: f64,
    /// Fold direction (`Up` or `Down`).
    pub direction: BendDirection,
    /// Corner or transition relief cutout.
    pub relief: ReliefKind,
    /// Optional partial-edge span `[s_start, s_end]` in millimeters along the edge.
    pub span_mm: Option<[f64; 2]>,
}

/// CST parametric sheet-metal 180-degree hem feature specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SheetHemSpec {
    /// Existing sheet-metal body to hem.
    pub target_body: BodyId,
    /// Stable hem identifier.
    pub hem_id: u32,
    /// Base perimeter edge where the hem attaches.
    pub edge: FlangeEdge,
    /// Straight return leg length in millimeters (`> 0`).
    pub length_mm: f64,
    /// Nominal inside bend radius in millimeters (`>= 0`).
    pub inner_radius_mm: f64,
    /// Fold direction (`Up` or `Down`).
    pub direction: BendDirection,
    /// Closed or teardrop hem profile.
    pub kind: HemKind,
}

/// CST parametric sheet-metal stepped offset jog feature specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SheetJogSpec {
    /// Existing sheet-metal body to jog.
    pub target_body: BodyId,
    /// Stable jog identifier.
    pub jog_id: u32,
    /// Base perimeter edge where the jog attaches.
    pub edge: FlangeEdge,
    /// Vertical step offset in millimeters (`> 0`).
    pub offset_mm: f64,
    /// Flat run length beyond the second bend in millimeters (`> 0`).
    pub run_mm: f64,
    /// Bend angle of each jog bend in radians (`0 < angle_rad <= PI/2`).
    pub angle_rad: f64,
    /// Inside bend radius in millimeters (`>= 0`).
    pub inner_radius_mm: f64,
    /// Step direction (`Up` or `Down`).
    pub direction: BendDirection,
}

/// CST parametric sheet-metal contour flange feature specification (`sheet_metal::v2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SheetContourFlangeSpec {
    /// Target body created for the sheet-metal contour flange.
    pub body: BodyId,
    /// Human-readable sheet-metal part name.
    pub name: String,
    /// Ordered 2D outside-mold-line polyline vertices `[x, z]` in millimeters (`>= 2` points).
    #[serde(default)]
    pub profile_points_mm: Vec<[f64; 2]>,
    /// Optional named 2D [`Sketch2d`] profile overriding [`Self::profile_points_mm`] when present.
    #[serde(default)]
    pub profile_sketch: Option<String>,
    /// Uniform sheet thickness in millimeters (`> 0`).
    pub thickness_mm: f64,
    /// Automatic inside bend radius at interior corners in millimeters (`>= 0`).
    pub inner_radius_mm: f64,
    /// Extruded flange width perpendicular to the 2D profile plane in millimeters (`> 0`).
    pub extrude_width_mm: f64,
    /// Bend allowance / bend deduction calculation model.
    pub allowance: BendAllowanceModel,
}

/// CST parametric sheet-metal multi-stage chained flange feature specification (`sheet_metal::v2`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SheetChainedFlangeSpec {
    /// Existing sheet-metal body to extend.
    pub target_body: BodyId,
    /// Stable flange identifier (`> 0`).
    pub flange_id: u32,
    /// Parent flange identifier (`0` attaches to base tab, or an earlier flange's `id`).
    pub parent_flange_id: u32,
    /// Outside mold line leg length in millimeters (`> 0`).
    pub length_mm: f64,
    /// Bend sweep angle in radians (`0 < angle_rad < PI`).
    pub angle_rad: f64,
    /// Inside bend radius in millimeters (`>= 0`).
    pub inner_radius_mm: f64,
    /// Fold direction (`Up` or `Down`).
    pub direction: BendDirection,
    /// Corner or transition relief cutout.
    pub relief: ReliefKind,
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

/// Parametric boundary side along which [`SurfaceExtendSpec`] extends a surface face.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SurfaceExtendSideSpec {
    /// Extend at the minimum `u` parameter boundary (`u_min`).
    UMin,
    /// Extend at the maximum `u` parameter boundary (`u_max`).
    UMax,
    /// Extend at the minimum `v` parameter boundary (`v_min`).
    VMin,
    /// Extend at the maximum `v` parameter boundary (`v_max`).
    VMax,
}

/// Parametric open NURBS loft surface feature specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoftSurfaceSpec {
    /// Target surface body identifier.
    pub body: BodyId,
    /// Ordered open or closed 3D cross-section point sequences (`>= 2` sections, each `>= 2` points).
    #[serde(default)]
    pub sections: Vec<Vec<[f64; 3]>>,
    /// Optional named 2D [`Sketch2d`] section profiles lifted into 3D cross-section curves.
    #[serde(default)]
    pub section_sketches: Vec<String>,
    /// Optional B-Rep edge selectors `(body, edge_selector)` lifted into 3D cross-section curves.
    #[serde(default)]
    pub section_edges: Vec<(BodyId, EdgeSelector)>,
    /// Continuity condition at the start section (`v = 0`).
    #[serde(default)]
    pub start_condition: NurbsLoftEndCondition,
    /// Continuity condition at the end section (`v = 1`).
    #[serde(default)]
    pub end_condition: NurbsLoftEndCondition,
    /// Optional 3D guide rail point sequences for Gordon surface skinning.
    #[serde(default)]
    pub guides: Vec<Vec<[f64; 3]>>,
    /// Optional named 2D [`Sketch2d`] guide paths lifted into 3D guide rails.
    #[serde(default)]
    pub guide_sketches: Vec<String>,
    /// Optional B-Rep edge selectors `(body, edge_selector)` lifted into 3D guide rails.
    #[serde(default)]
    pub guide_edges: Vec<(BodyId, EdgeSelector)>,
    /// Geometric continuity order enforced across boundary seams (`G0`, `G1`, or `G2`).
    #[serde(default)]
    pub continuity: BoundaryContinuitySpec,
}

/// Parametric open 1-rail or 2-rail NURBS sweep surface feature specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepSurfaceSpec {
    /// Target surface body identifier.
    pub body: BodyId,
    /// Ordered 3D profile interpolation points (`>= 2` points).
    #[serde(default)]
    pub profile_points: Vec<[f64; 3]>,
    /// Optional named 2D [`Sketch2d`] profile curve lifted into 3D.
    #[serde(default)]
    pub profile_sketch: Option<String>,
    /// Optional B-Rep edge selector `(body, edge_selector)` used as the sweep profile.
    #[serde(default)]
    pub profile_edge: Option<(BodyId, EdgeSelector)>,
    /// Primary 3D guide rail / spine interpolation points (`>= 2` points).
    #[serde(default)]
    pub rail_points: Vec<[f64; 3]>,
    /// Optional named 2D [`Sketch2d`] primary rail path lifted into 3D.
    #[serde(default)]
    pub rail_sketch: Option<String>,
    /// Optional B-Rep edge selector `(body, edge_selector)` used as the primary guide rail.
    #[serde(default)]
    pub rail_edge: Option<(BodyId, EdgeSelector)>,
    /// Optional second 3D guide rail points for two-rail surface sweep (`>= 2` points).
    #[serde(default)]
    pub rail2_points: Option<Vec<[f64; 3]>>,
    /// Optional named 2D [`Sketch2d`] second rail path lifted into 3D.
    #[serde(default)]
    pub rail2_sketch: Option<String>,
    /// Optional B-Rep edge selector `(body, edge_selector)` used as the second guide rail.
    #[serde(default)]
    pub rail2_edge: Option<(BodyId, EdgeSelector)>,
    /// Number of RMF frame samples for single-rail sweep (`0` selects automatic default).
    #[serde(default)]
    pub spine_samples: usize,
    /// Endpoint matching tolerance in millimeters for two-rail sweeps (`> 0`).
    #[serde(default = "default_surface_tol_mm")]
    pub tolerance_mm: f64,
    /// Geometric continuity order enforced along sweep boundaries (`G0`, `G1`, or `G2`).
    #[serde(default)]
    pub continuity: BoundaryContinuitySpec,
}

/// Geometric continuity order enforced across boundary edges adjacent to existing faces.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum BoundaryContinuitySpec {
    /// Positional continuity (G0).
    G0,
    /// Tangent-plane / unit-normal continuity (G1).
    G1,
    /// Curvature continuity (G2).
    #[default]
    G2,
}

/// Parametric G2-blended boundary fill surface feature specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundarySurfaceSpec {
    /// Target surface body identifier.
    pub body: BodyId,
    /// Ordered boundary curve point sequences forming a closed loop (`>= 2` curves, each `>= 2` points).
    #[serde(default)]
    pub boundary_curves: Vec<Vec<[f64; 3]>>,
    /// Optional named 2D [`Sketch2d`] boundary curves lifted into 3D.
    #[serde(default)]
    pub boundary_sketches: Vec<String>,
    /// Optional B-Rep edge selectors `(body, edge_selector)` forming the fill boundary loop.
    #[serde(default)]
    pub boundary_edges: Vec<(BodyId, EdgeSelector)>,
    /// Endpoint chaining and coplanarity tolerance in millimeters (`> 0`).
    #[serde(default = "default_surface_tol_mm")]
    pub tolerance_mm: f64,
    /// Continuity order enforced against existing neighbor faces sharing boundary edges.
    #[serde(default)]
    pub continuity: BoundaryContinuitySpec,
}

/// Mutual surface-surface trim specification cutting `target_body` against `tool_body`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceTrimSpec {
    /// Target open surface body to trim.
    pub target_body: BodyId,
    /// Intersecting tool surface body.
    pub tool_body: BodyId,
    /// Keep target regions on the positive (`true`) or negative (`false`) normal side of the tool.
    #[serde(default = "default_true")]
    pub keep_target_positive: bool,
    /// Keep tool regions on the positive (`true`) or negative (`false`) normal side of the target.
    #[serde(default = "default_true")]
    pub keep_tool_positive: bool,
    /// When `true`, appends kept trimmed tool faces into `target_body`.
    #[serde(default)]
    pub keep_tool: bool,
    /// When `true`, removes `tool_body` from active bodies after trimming.
    #[serde(default = "default_true")]
    pub consume_tool: bool,
    /// Intersection and trimming tolerance in millimeters (`> 0`).
    #[serde(default = "default_trim_tol_mm")]
    pub tolerance_mm: f64,
}

/// Tangential or linear open surface extension specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceExtendSpec {
    /// Target open surface body to extend.
    pub body: BodyId,
    /// Optional face selector on `body` (`None` selects the first face in the open shell).
    #[serde(default)]
    pub face: Option<FaceSelector>,
    /// Parametric boundary side along which to extend.
    pub side: SurfaceExtendSideSpec,
    /// Positive extension distance in millimeters (`> 0`).
    pub distance_mm: f64,
}

/// Open surface knitting specification that sews faces and upgrades to a closed solid when
/// `free_edges == 0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceKnitSpec {
    /// Output body identifier receiving the knitted surface or upgraded closed solid.
    pub body: BodyId,
    /// Ordered source bodies whose faces are knitted together (`>= 1`).
    pub source_bodies: Vec<BodyId>,
    /// Maximum sewing gap tolerance in millimeters (`> 0`).
    #[serde(default = "default_surface_tol_mm")]
    pub tolerance_mm: f64,
    /// When `true`, fills closed free-edge loops before final sewing.
    #[serde(default)]
    pub fill_holes: bool,
    /// When `true`, removes consumed source bodies whose IDs differ from `body`.
    #[serde(default = "default_true")]
    pub consume_sources: bool,
}

/// Open surface shell thickening specification producing a watertight closed solid.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThickenSpec {
    /// Open surface body to thicken into a watertight closed solid.
    pub body: BodyId,
    /// Wall thickness in millimeters (non-zero; positive along face normal when `symmetric == false`).
    pub thickness_mm: f64,
    /// When `true`, thickens symmetrically by `+/- 0.5 * |thickness_mm|`.
    #[serde(default)]
    pub symmetric: bool,
    /// Sewing tolerance in millimeters (`> 0`).
    #[serde(default = "default_surface_tol_mm")]
    pub tolerance_mm: f64,
}

const fn default_surface_tol_mm() -> f64 {
    1e-2
}

const fn default_trim_tol_mm() -> f64 {
    1e-4
}

const fn default_true() -> bool {
    true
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
            let end_condition = parse_extrude_end_condition(decl, params)?;
            let distance_mm = match end_condition {
                ExtrudeEndCondition::Blind => {
                    let d = req_len(decl, params, &["distance", "depth", "thickness", "height"])?;
                    if d <= 0.0 {
                        return Err(FeatureError::InvalidParameter(format!(
                            "feature {} `{}` distance must be positive, got {d}",
                            decl.id, decl.name
                        )));
                    }
                    d
                }
                ExtrudeEndCondition::ThroughAll
                | ExtrudeEndCondition::UpToFace(_)
                | ExtrudeEndCondition::UpToNext
                | ExtrudeEndCondition::UpToVertex(_)
                | ExtrudeEndCondition::OffsetFromSurface { .. } => {
                    opt_len(decl, params, &["distance", "depth", "thickness", "height"])?
                        .unwrap_or(0.0)
                }
            };
            let symmetric = opt_bool(decl, "symmetric")?.unwrap_or(false);
            let draft_deg = opt_deg(decl, params, &["draft_deg", "draft", "draft_angle"])?;
            let thin_wall_mm = opt_len(decl, params, &["thin_wall_mm", "thin_wall", "wall"])?;
            let neg_depth = opt_len(decl, params, &["neg_depth", "depth_neg", "back_depth"])?;
            let direction2 = parse_extrude_direction2(decl, params)?;
            let profile = parse_profile_source(decl, params, Some(decl.name.clone()))?;
            let target = resolve_generative_target(decl, default_body, cut)?;
            let role = opt_body_role(decl)?;
            Ok(FeatureOp::Extrude(ExtrudeOp {
                profile,
                distance_mm,
                symmetric,
                cut,
                target,
                role,
                draft_deg,
                thin_wall_mm,
                neg_depth,
                end_condition,
                direction2,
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
            let symmetric = opt_bool(decl, "symmetric")?.unwrap_or(false);
            let thin_wall_mm = opt_len(decl, params, &["thin_wall_mm", "thin_wall", "wall"])?;
            let end_condition = if decl.params.contains_key("up_to_face")
                || decl.params.contains_key("end_condition")
            {
                Some(parse_extrude_end_condition(decl, params)?)
            } else {
                None
            };
            let target = resolve_generative_target(decl, default_body, cut)?;
            let role = opt_body_role(decl)?;
            Ok(FeatureOp::Revolve(RevolveOp {
                profile,
                axis_origin_mm,
                axis_dir,
                angle_rad,
                cut,
                target,
                role,
                symmetric,
                thin_wall_mm,
                end_condition,
            }))
        }
        "sphere" => parse_sphere_op(decl, params, default_body),
        "cone" | "frustum" => parse_cone_op(decl, params, default_body),
        "torus" => parse_torus_op(decl, params, default_body),
        "wedge" => parse_wedge_op(decl, params, default_body),
        "prism" | "polygon_prism" => parse_prism_op(decl, params, default_body),
        "text3d" | "text_3d" | "text" => parse_text3d_op(decl, params, default_body),
        "group" => parse_group_op(decl, default_body),
        "align" => parse_align_op(decl),
        "drop_to_workplane" | "drop" => parse_drop_to_workplane_op(decl, params, default_body),
        "hole" => parse_hole_op(decl, params, default_body),
        "fillet" => {
            let tol_mm = opt_len(decl, params, &["edge_tol", "tolerance"])?.unwrap_or(1e-3);
            let tangent_chain = opt_bool(decl, "tangent_chain")?.unwrap_or(false);
            let tangent_angle_tol_deg =
                opt_deg(decl, params, &["tangent_angle_tol_deg", "tangent_tol"])?
                    .unwrap_or_else(default_tangent_angle_tol_deg);
            let variable_radii = if let Some(raw_laws) =
                opt_string(decl, "variable_radii").or_else(|| opt_string(decl, "edge_laws"))
            {
                parse_edge_laws_list(&raw_laws, params, tol_mm, decl.id)?
            } else {
                Vec::new()
            };
            let radius_mm = if variable_radii.is_empty() {
                req_len(decl, params, &["radius", "r"])?
            } else {
                opt_len(decl, params, &["radius", "r"])?.unwrap_or(1.0)
            };
            let edges = if decl.params.contains_key("edges") {
                parse_edge_selection(decl, params)?
            } else if !variable_radii.is_empty() {
                EdgeSelection::AllEdges
            } else {
                parse_edge_selection(decl, params)?
            };
            Ok(FeatureOp::Fillet(FilletOp {
                target_body: default_body,
                edges,
                radius_mm,
                tangent_chain,
                tangent_angle_tol_deg,
                variable_radii,
            }))
        }
        "chamfer" => {
            let tangent_chain = opt_bool(decl, "tangent_chain")?.unwrap_or(false);
            let tangent_angle_tol_deg =
                opt_deg(decl, params, &["tangent_angle_tol_deg", "tangent_tol"])?
                    .unwrap_or_else(default_tangent_angle_tol_deg);
            let (d1_mm, d2_mm, mode) = if let Some(angle_deg) =
                opt_deg(decl, params, &["angle", "angle_deg", "chamfer_angle"])?
            {
                if !angle_deg.is_finite() || angle_deg <= 0.0 || angle_deg >= 90.0 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "chamfer feature {} angle_deg must be in (0, 90), got {angle_deg}",
                        decl.id
                    )));
                }
                let dist = req_len(decl, params, &["distance", "setback", "d", "d1"])?;
                let d2 = dist * angle_deg.to_radians().tan();
                (
                    dist,
                    d2,
                    ChamferMode::DistanceAngle {
                        distance_mm: dist,
                        angle_deg,
                    },
                )
            } else if decl.params.contains_key("d1") || decl.params.contains_key("d2") {
                let d1 = req_len(decl, params, &["d1"])?;
                let d2 = opt_len(decl, params, &["d2"])?.unwrap_or(d1);
                (d1, d2, ChamferMode::TwoDistances)
            } else {
                let d = req_len(decl, params, &["distance", "setback", "d"])?;
                (d, d, ChamferMode::TwoDistances)
            };
            let edges = parse_edge_selection(decl, params)?;
            Ok(FeatureOp::Chamfer(ChamferOp {
                target_body: default_body,
                edges,
                d1_mm,
                d2_mm,
                mode,
                tangent_chain,
                tangent_angle_tol_deg,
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
            let merge = target_merge_preference(decl)?.unwrap_or(true);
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
            let source_features = parse_feature_id_list(decl, &["source_features", "features"])?;
            let extra_bodies = parse_body_id_list(decl, &["extra_bodies", "bodies"])?;
            Ok(FeatureOp::Mirror(MirrorOp {
                source_body,
                target,
                plane_origin_mm,
                plane_normal,
                keep_original,
                merge,
                source_features,
                extra_bodies,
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
        "draft_face" => {
            let target_str = req_string(decl, &["face_ref", "target", "face"])?;
            let face_ref = parse_entity_anchor(&target_str, EntityKindDto::Face)?;
            let pull_direction = opt_dir_vec3(
                decl,
                params,
                &["pull_direction", "pull", "direction", "dir"],
            )?
            .unwrap_or([0.0, 0.0, 1.0]);
            let neutral_plane_origin = opt_len_vec3(
                decl,
                params,
                &["neutral_plane_origin", "neutral_origin", "origin"],
            )?
            .unwrap_or([0.0, 0.0, 0.0]);
            let angle_deg = if let Some(raw_ang) = decl.params.get("angle") {
                let qty = params.eval_expr(strip_quotes(raw_ang.trim()))?;
                if qty.dim == Dimension::DIMENSIONLESS {
                    qty.value
                } else {
                    to_unit(qty, Unit::Deg)?
                }
            } else {
                let qty = params.eval_expr(&req_string(decl, &["angle_deg", "draft_angle"])?)?;
                if qty.dim == Dimension::DIMENSIONLESS {
                    qty.value
                } else {
                    to_unit(qty, Unit::Deg)?
                }
            };
            Ok(FeatureOp::DirectEdit {
                target_body: default_body,
                op: DirectEditOp::DraftFace {
                    face_ref,
                    pull_direction,
                    neutral_plane_origin,
                    angle_deg,
                },
            })
        }
        "replace_face" => {
            let target_str = req_string(decl, &["face", "target"])?;
            let target = parse_entity_anchor(&target_str, EntityKindDto::Face)?;
            let plane_origin_mm = req_len_vec3(decl, params, &["plane_origin", "origin"])?;
            let plane_normal = req_dir_vec3(decl, params, &["plane_normal", "normal"])?;
            Ok(FeatureOp::DirectEdit {
                target_body: default_body,
                op: DirectEditOp::ReplaceFace {
                    target,
                    plane_origin_mm,
                    plane_normal,
                },
            })
        }
        "knife_imprint" | "imprint" => {
            let target_str = req_string(decl, &["face", "target"])?;
            let target = parse_entity_anchor(&target_str, EntityKindDto::Face)?;
            let start_mm = req_len_vec3(decl, params, &["start", "p0"])?;
            let end_mm = req_len_vec3(decl, params, &["end", "p1"])?;
            Ok(FeatureOp::DirectEdit {
                target_body: default_body,
                op: DirectEditOp::KnifeImprint {
                    target,
                    start_mm,
                    end_mm,
                },
            })
        }
        "loft_surface" | "surface_loft" => parse_loft_surface_op(decl, params, default_body),
        "sweep_surface" | "surface_sweep" => parse_sweep_surface_op(decl, params, default_body),
        "boundary_surface" | "fill_surface" => {
            parse_boundary_surface_op(decl, params, default_body)
        }
        "surface_trim" | "trim_surface" => parse_surface_trim_op(decl, params, default_body),
        "surface_extend" | "extend_surface" => parse_surface_extend_op(decl, params, default_body),
        "surface_knit" | "knit_surface" | "knit" => {
            parse_surface_knit_op(decl, params, default_body)
        }
        "thicken" => parse_thicken_op(decl, params, default_body),
        "shell" => parse_shell_op(decl, params, default_body),
        "offset_solid" => parse_offset_solid_op(decl, params, default_body),
        "variable_fillet" => parse_variable_fillet_op(decl, params, default_body),
        "nurbs_sweep" => parse_nurbs_sweep_op(decl, params, default_body),
        "nurbs_loft" => parse_nurbs_loft_op(decl, params, default_body),
        "datum_plane" => parse_datum_plane_op(decl, params, default_body),
        "datum_axis" => parse_datum_axis_op(decl, params, default_body),
        "datum_point" => parse_datum_point_op(decl, params, default_body),
        "draft" => parse_draft_op(decl, params, default_body),
        "rib" => parse_rib_op(decl, params, default_body),
        "helix_thread" | "helix" | "thread" => parse_helix_thread_op(decl, params, default_body),
        "sheet_base_flange" => parse_sheet_base_flange_op(decl, params, default_body),
        "sheet_edge_flange" => parse_sheet_edge_flange_op(decl, params, default_body),
        "sheet_hem" => parse_sheet_hem_op(decl, params, default_body),
        "sheet_jog" => parse_sheet_jog_op(decl, params, default_body),
        "sheet_contour_flange" | "contour_flange" => {
            parse_sheet_contour_flange_op(decl, params, default_body)
        }
        "sheet_chained_flange" | "chained_flange" => {
            parse_sheet_chained_flange_op(decl, params, default_body)
        }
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

fn parse_edge_laws_list(
    raw_laws: &str,
    params: &ParameterTable,
    tol_mm: f64,
    fid: FeatureId,
) -> Result<Vec<(EdgeSelector, FilletRadiusLaw)>, FeatureError> {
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
                "variable_fillet feature {fid} edge_laws entry `{item}` must have `<edge> = <law>` form"
            ))
        })?;
        let sel = parse_single_edge_selector(sel_raw.trim(), params, tol_mm)?;
        let law = parse_radius_law_expr(law_raw.trim(), params)?;
        edge_laws.push((sel, law));
    }
    if edge_laws.is_empty() {
        return Err(FeatureError::InvalidParameter(format!(
            "variable_fillet feature {fid} requires at least one edge law"
        )));
    }
    Ok(edge_laws)
}

fn parse_variable_fillet_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let tol_mm = opt_len(decl, params, &["edge_tol", "tolerance"])?.unwrap_or(1e-3);
    let tangent_chain = opt_bool(decl, "tangent_chain")?.unwrap_or(false);
    let tangent_angle_tol_deg = opt_deg(decl, params, &["tangent_angle_tol_deg", "tangent_tol"])?
        .unwrap_or_else(default_tangent_angle_tol_deg);

    if let Some(raw_laws) = opt_string(decl, "edge_laws") {
        let edge_laws = parse_edge_laws_list(&raw_laws, params, tol_mm, decl.id)?;
        return Ok(FeatureOp::VariableFillet(VariableFilletSpec {
            body,
            edge_laws,
            tangent_chain,
            tangent_angle_tol_deg,
        }));
    }

    let selectors = parse_edge_selectors(decl, params, tol_mm)?;
    let law = parse_radius_law_from_decl(decl, params)?;
    let edge_laws = selectors.into_iter().map(|s| (s, law.clone())).collect();
    Ok(FeatureOp::VariableFillet(VariableFilletSpec {
        body,
        edge_laws,
        tangent_chain,
        tangent_angle_tol_deg,
    }))
}

fn parse_sketch_name_list(decl: &FeatureDecl, keys: &[&str]) -> Vec<String> {
    for k in keys {
        if let Some(raw_sketches) = opt_string(decl, k) {
            let trimmed = strip_quotes(raw_sketches.trim())
                .trim_start_matches('[')
                .trim_end_matches(']');
            return trimmed
                .split([',', ';', '|'])
                .map(|s| strip_quotes(s.trim()).to_string())
                .filter(|s| !s.is_empty())
                .collect();
        }
    }
    Vec::new()
}

fn parse_nurbs_sweep_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let profile_sketch = opt_string(decl, "profile_sketch");
    let path_sketches = parse_sketch_name_list(
        decl,
        &["path_sketches", "path_sketch", "paths", "spine_sketches"],
    );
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
    } else if let Some(raw_pts) = opt_string(decl, "profile_points") {
        let points_mm = parse_len_points_2d_or_3d(&raw_pts, params)?;
        let degree = opt_usize(decl, params, &["profile_degree", "degree"])?.unwrap_or(3);
        NurbsSectionSpec::Points { points_mm, degree }
    } else if profile_sketch.is_some() {
        NurbsSectionSpec::Circle {
            center_mm: [0.0, 0.0, 0.0],
            u_axis: [1.0, 0.0, 0.0],
            v_axis: [0.0, 1.0, 0.0],
            radius_mm: 1.0,
        }
    } else {
        let raw_pts = req_string(decl, &["profile_points"])?;
        let points_mm = parse_len_points_2d_or_3d(&raw_pts, params)?;
        let degree = opt_usize(decl, params, &["profile_degree", "degree"])?.unwrap_or(3);
        NurbsSectionSpec::Points { points_mm, degree }
    };

    let spine_points = if let Some(raw_spine) =
        opt_string(decl, "spine_points").or_else(|| opt_string(decl, "spine"))
    {
        parse_len_points3(&raw_spine, params)?
    } else if !path_sketches.is_empty() {
        Vec::new()
    } else {
        return Err(missing_param(
            decl,
            "parameter",
            &["spine_points", "spine", "path_sketches"],
        ));
    };
    let closed_spine = opt_bool(decl, "closed_spine")?.unwrap_or(false);
    let spine_samples = opt_usize(decl, params, &["spine_samples", "samples"])?.unwrap_or(0);
    let cut = opt_bool(decl, "cut")?.unwrap_or(false);
    let target = resolve_generative_target(decl, default_body, cut)?;

    Ok(FeatureOp::NurbsSweep(NurbsSweepFeatureSpec {
        profile,
        profile_sketch,
        spine_points,
        path_sketches,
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
    let section_sketches = parse_sketch_name_list(decl, &["section_sketches"]);

    let sections = if let Some(raw_sections) = opt_string(decl, "sections") {
        let degree = opt_usize(decl, params, &["section_degree", "degree"])?.unwrap_or(3);
        let trimmed = strip_quotes(raw_sections.trim());
        let parts = split_top_level_items(trimmed, '|');
        let parts = if parts.len() == 1 {
            split_top_level_items(trimmed, ';')
        } else {
            parts
        };
        let mut secs = Vec::with_capacity(parts.len());
        for part in parts {
            let p = part.trim();
            if !p.is_empty() {
                secs.push(parse_nurbs_section_expr(p, params, degree)?);
            }
        }
        secs
    } else {
        Vec::new()
    };
    if sections.len() < 2 && section_sketches.len() < 2 {
        return Err(FeatureError::InvalidParameter(format!(
            "nurbs_loft feature {} `{}` requires at least 2 sections or section_sketches",
            decl.id, decl.name,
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
    let guides = if let Some(raw_guides) = opt_string(decl, "guides") {
        let g_trim = strip_quotes(raw_guides.trim());
        if g_trim.is_empty() || g_trim == "[]" {
            Vec::new()
        } else {
            let g_parts = split_top_level_items(g_trim, '|');
            let g_parts = if g_parts.len() == 1 {
                split_top_level_items(g_trim, ';')
            } else {
                g_parts
            };
            let mut out = Vec::with_capacity(g_parts.len());
            for gp in g_parts {
                let p = gp.trim();
                if !p.is_empty() {
                    out.push(parse_len_points3(p, params)?);
                }
            }
            out
        }
    } else {
        Vec::new()
    };
    let cut = opt_bool(decl, "cut")?.unwrap_or(false);
    let target = resolve_generative_target(decl, default_body, cut)?;

    Ok(FeatureOp::NurbsLoft(NurbsLoftFeatureSpec {
        sections,
        section_sketches,
        start_condition,
        end_condition,
        guides,
        cut,
        target,
    }))
}

fn parse_datum_plane_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let name = opt_string(decl, "name").unwrap_or_else(|| decl.name.clone());
    let offset_mm = opt_len(decl, params, &["offset", "distance"])?.unwrap_or(0.0);
    let flip_normal = opt_bool(decl, "flip_normal")?
        .or(opt_bool(decl, "flip")?)
        .unwrap_or(false);
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let tol_mm = opt_len(decl, params, &["face_tol", "tolerance"])?.unwrap_or(1e-3);

    let reference = if let Some(raw_face) = opt_string(decl, "face") {
        DatumPlaneRef::Face {
            body,
            face: parse_single_face_selector(&raw_face, params, tol_mm)?,
        }
    } else if let Some(datum_name) = opt_string(decl, "datum") {
        DatumPlaneRef::Datum(datum_name)
    } else if let Some(raw_ref) = opt_string(decl, "plane")
        .or_else(|| opt_string(decl, "base"))
        .or_else(|| opt_string(decl, "reference"))
    {
        let clean = strip_quotes(raw_ref.trim());
        if let Some(dname) = clean.strip_prefix("datum:") {
            DatumPlaneRef::Datum(dname.trim().to_string())
        } else if clean.starts_with("near:") || clean.starts_with("face:") {
            DatumPlaneRef::Face {
                body,
                face: parse_single_face_selector(clean, params, tol_mm)?,
            }
        } else {
            match clean.to_ascii_lowercase().as_str() {
                "xy" => DatumPlaneRef::Xy,
                "xz" => DatumPlaneRef::Xz,
                "yz" => DatumPlaneRef::Yz,
                other => DatumPlaneRef::Datum(other.to_string()),
            }
        }
    } else if let Some(origin_mm) = opt_len_vec3(decl, params, &["origin", "plane_origin"])? {
        let u_axis = opt_dir_vec3(decl, params, &["u_axis"])?.unwrap_or([1.0, 0.0, 0.0]);
        let v_axis = opt_dir_vec3(decl, params, &["v_axis"])?.unwrap_or([0.0, 1.0, 0.0]);
        DatumPlaneRef::Custom {
            origin_mm,
            u_axis,
            v_axis,
        }
    } else {
        DatumPlaneRef::Xy
    };

    Ok(FeatureOp::DatumPlane(DatumPlaneSpec {
        name,
        reference,
        offset_mm,
        flip_normal,
    }))
}

fn parse_datum_axis_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let name = opt_string(decl, "name").unwrap_or_else(|| decl.name.clone());
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let tol_mm = opt_len(decl, params, &["face_tol", "tolerance"])?.unwrap_or(1e-3);

    let source = if let Some(raw_face) = opt_string(decl, "face") {
        DatumAxisSource::CylindricalFace {
            body,
            face: parse_single_face_selector(&raw_face, params, tol_mm)?,
        }
    } else if decl.params.contains_key("p1")
        || decl.params.contains_key("start")
        || decl.params.contains_key("p2")
        || decl.params.contains_key("end")
    {
        let start_mm = req_len_vec3(decl, params, &["p1", "start"])?;
        let end_mm = req_len_vec3(decl, params, &["p2", "end"])?;
        DatumAxisSource::TwoPoints { start_mm, end_mm }
    } else {
        let origin_mm = opt_len_vec3(decl, params, &["origin"])?.unwrap_or([0.0, 0.0, 0.0]);
        let direction = req_dir_vec3(decl, params, &["direction", "dir", "axis"])?;
        DatumAxisSource::PointDirection {
            origin_mm,
            direction,
        }
    };

    Ok(FeatureOp::DatumAxis(DatumAxisSpec { name, source }))
}

fn parse_datum_point_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let name = opt_string(decl, "name").unwrap_or_else(|| decl.name.clone());
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let tol_mm = opt_len(decl, params, &["face_tol", "tolerance"])?.unwrap_or(1e-3);

    let source = if let Some(raw_face) = opt_string(decl, "face") {
        DatumPointSource::FaceCentroid {
            body,
            face: parse_single_face_selector(&raw_face, params, tol_mm)?,
        }
    } else if let Some(datum_plane) = opt_string(decl, "datum_plane") {
        let uv_mm = opt_len_vec2(decl, params, &["uv", "point_uv"])?.unwrap_or([0.0, 0.0]);
        DatumPointSource::PlaneUv { datum_plane, uv_mm }
    } else {
        let coords = req_len_vec3(decl, params, &["point", "coords", "origin"])?;
        DatumPointSource::Coords(coords)
    };

    Ok(FeatureOp::DatumPoint(DatumPointSpec { name, source }))
}

fn parse_draft_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let pull_direction = opt_dir_vec3(
        decl,
        params,
        &["pull_direction", "pull", "direction", "dir"],
    )?
    .unwrap_or([0.0, 0.0, 1.0]);
    let neutral_plane_origin_mm = opt_len_vec3(
        decl,
        params,
        &["neutral_origin", "neutral_plane_origin", "origin"],
    )?
    .unwrap_or([0.0, 0.0, 0.0]);
    let tol_mm = opt_len(decl, params, &["face_tol", "tolerance"])?.unwrap_or(1e-3);
    let neutral_face = match opt_string(decl, "neutral_face") {
        Some(raw) => Some(parse_single_face_selector(&raw, params, tol_mm)?),
        None => None,
    };
    let angle_deg = if let Some(raw_ang) = decl.params.get("angle") {
        let qty = params.eval_expr(strip_quotes(raw_ang.trim()))?;
        if qty.dim == Dimension::DIMENSIONLESS {
            qty.value
        } else {
            to_unit(qty, Unit::Deg)?
        }
    } else {
        let qty = params.eval_expr(&req_string(decl, &["angle_deg", "draft_angle"])?)?;
        if qty.dim == Dimension::DIMENSIONLESS {
            qty.value
        } else {
            to_unit(qty, Unit::Deg)?
        }
    };
    let faces = parse_face_selectors(decl, params)?;

    Ok(FeatureOp::Draft(DraftSpec {
        body,
        pull_direction,
        neutral_plane_origin_mm,
        neutral_face,
        angle_deg,
        faces,
    }))
}

fn parse_rib_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let target_body =
        opt_body_id(decl, &["target", "target_body", "body"])?.unwrap_or(default_body);
    let plane = parse_plane_spec(decl, params)?;
    let raw_pts = req_string(decl, &["points", "profile", "profile_points"])?;
    let profile_points_uv_mm = parse_len_points2(&raw_pts, params)?;
    let thickness_mm = req_len(decl, params, &["thickness", "t", "width"])?;
    let side = match opt_string(decl, "side").as_deref() {
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "mid" | "midplane" | "mid_plane" | "symmetric" | "both" => RibSide::MidPlane,
            "positive" | "pos" | "plus" | "+1" => RibSide::Positive,
            "negative" | "neg" | "minus" | "-1" => RibSide::Negative,
            other => {
                return Err(FeatureError::InvalidParameter(format!(
                    "unknown rib side `{other}` in feature {}",
                    decl.id
                )));
            }
        },
        None => RibSide::MidPlane,
    };
    let extrude_dir_uv = opt_dir_vec2(decl, params, &["extrude_dir", "dir_uv", "towards"])?;

    Ok(FeatureOp::Rib(RibSpec {
        target_body,
        plane,
        profile_points_uv_mm,
        thickness_mm,
        side,
        extrude_dir_uv,
    }))
}

fn parse_helix_thread_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let axis_origin_mm =
        opt_len_vec3(decl, params, &["axis_origin", "origin"])?.unwrap_or([0.0, 0.0, 0.0]);
    let axis_dir = opt_dir_vec3(decl, params, &["axis_dir", "axis"])?.unwrap_or([0.0, 0.0, 1.0]);
    let pitch_mm = req_len(decl, params, &["pitch"])?;
    let turns_raw = req_string(decl, &["turns"])?;
    let turns_qty = params.eval_expr(&turns_raw)?;
    if turns_qty.dim != Dimension::DIMENSIONLESS {
        return Err(FeatureError::InvalidParameter(format!(
            "helix_thread turns must be dimensionless, got {}",
            turns_qty.dim
        )));
    }
    let major_radius_mm = if let Some(r) = opt_len(decl, params, &["major_radius"])? {
        r
    } else {
        0.5 * req_len(decl, params, &["major_diameter"])?
    };
    let minor_radius_mm = if let Some(r) = opt_len(decl, params, &["minor_radius"])? {
        r
    } else {
        0.5 * req_len(decl, params, &["minor_diameter"])?
    };
    let right_handed = opt_bool(decl, "right_handed")?.unwrap_or(true);
    let spine_samples = opt_usize(decl, params, &["spine_samples", "samples"])?.unwrap_or(0);
    let cut = opt_bool(decl, "cut")?.unwrap_or(false);
    let target = resolve_generative_target(decl, default_body, cut)?;
    let clearance = parse_thread_clearance(decl, params)?;

    Ok(FeatureOp::HelixThread(HelixThreadSpec {
        axis_origin_mm,
        axis_dir,
        pitch_mm,
        turns: turns_qty.value,
        major_radius_mm,
        minor_radius_mm,
        right_handed,
        spine_samples,
        cut,
        target,
        clearance,
    }))
}

fn parse_thread_clearance(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<ThreadClearancePreset, FeatureError> {
    let base = match opt_string(decl, "clearance") {
        Some(raw) => match strip_quotes(raw.trim()).to_ascii_lowercase().as_str() {
            "none" | "nominal" => ThreadClearancePreset::None,
            "fdm" | "fdm_standard" | "fdm-standard" => ThreadClearancePreset::FdmStandard,
            "fdm_tight" | "fdm-tight" => ThreadClearancePreset::FdmTight,
            "sla" | "sla_resin" | "sla-resin" => ThreadClearancePreset::SlaResin,
            other => {
                return Err(FeatureError::InvalidParameter(format!(
                    "unknown thread clearance preset `{other}` in feature {} `{}`",
                    decl.id, decl.name
                )));
            }
        },
        None => ThreadClearancePreset::None,
    };

    let radial_opt = opt_mm_expr(decl, params, &["radial_clearance_mm", "radial_clearance"])?;
    let axial_opt = opt_mm_expr(decl, params, &["axial_clearance_mm", "axial_clearance"])?;

    if let Some(r) = radial_opt
        && (!r.is_finite() || r < 0.0)
    {
        return Err(FeatureError::InvalidParameter(format!(
            "thread radial_clearance_mm must be finite and non-negative, got {r}"
        )));
    }
    if let Some(a) = axial_opt
        && (!a.is_finite() || a < 0.0)
    {
        return Err(FeatureError::InvalidParameter(format!(
            "thread axial_clearance_mm must be finite and non-negative, got {a}"
        )));
    }

    if radial_opt.is_some() || axial_opt.is_some() {
        let (base_r, base_a) = base.clearances_mm();
        Ok(ThreadClearancePreset::Custom {
            radial_mm: radial_opt.unwrap_or(base_r),
            axial_mm: axial_opt.unwrap_or(base_a),
        })
    } else {
        Ok(base)
    }
}

fn parse_sheet_base_flange_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let name = opt_string(decl, "name").unwrap_or_else(|| decl.name.clone());
    let width_mm = req_len(decl, params, &["width", "base_width", "w"])?;
    let depth_mm = req_len(decl, params, &["depth", "base_depth", "d", "length"])?;
    let thickness_mm = req_len(decl, params, &["thickness", "t"])?;
    let allowance = parse_bend_allowance_model(decl, params)?;
    let base_holes = if let Some(raw_holes) = opt_string(decl, "holes") {
        parse_sheet_holes(&raw_holes, params)?
    } else {
        Vec::new()
    };

    Ok(FeatureOp::SheetBaseFlange(SheetBaseFlangeSpec {
        body,
        name,
        width_mm,
        depth_mm,
        thickness_mm,
        allowance,
        base_holes,
    }))
}

fn parse_sheet_edge_flange_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let target_body =
        opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let flange_id = u32::try_from(decl.id.0).unwrap_or(u32::MAX);
    let edge = parse_flange_edge(&req_string(decl, &["edge"])?)?;
    let length_mm = req_len(decl, params, &["length", "height", "leg"])?;
    let angle_rad = opt_angle(decl, params, &["angle"])?.unwrap_or(FRAC_PI_2);
    let inner_radius_mm = req_len(decl, params, &["radius", "inner_radius", "r"])?;
    let direction = parse_bend_direction(opt_string(decl, "direction").as_deref())?;
    let relief = parse_relief_kind(decl, params)?;
    let span_mm = opt_len_vec2(decl, params, &["span"])?;

    Ok(FeatureOp::SheetEdgeFlange(SheetEdgeFlangeSpec {
        target_body,
        flange_id,
        edge,
        length_mm,
        angle_rad,
        inner_radius_mm,
        direction,
        relief,
        span_mm,
    }))
}

fn parse_sheet_hem_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let target_body =
        opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let hem_id = u32::try_from(decl.id.0).unwrap_or(u32::MAX);
    let edge = parse_flange_edge(&req_string(decl, &["edge"])?)?;
    let length_mm = req_len(decl, params, &["length", "leg"])?;
    let inner_radius_mm = opt_len(decl, params, &["radius", "inner_radius", "r"])?.unwrap_or(0.0);
    let direction = parse_bend_direction(opt_string(decl, "direction").as_deref())?;
    let kind = match opt_string(decl, "kind")
        .or_else(|| opt_string(decl, "hem_kind"))
        .as_deref()
    {
        Some(raw) if raw.trim().eq_ignore_ascii_case("teardrop") => {
            let gap_mm = req_len(decl, params, &["gap", "gap_mm"])?;
            HemKind::Teardrop { gap_mm }
        }
        Some(raw) if raw.trim().eq_ignore_ascii_case("closed") => HemKind::Closed,
        None => {
            if let Some(gap_mm) = opt_len(decl, params, &["gap", "gap_mm"])? {
                HemKind::Teardrop { gap_mm }
            } else {
                HemKind::Closed
            }
        }
        Some(other) => {
            return Err(FeatureError::InvalidParameter(format!(
                "unknown sheet hem kind `{other}` in feature {}",
                decl.id
            )));
        }
    };

    Ok(FeatureOp::SheetHem(SheetHemSpec {
        target_body,
        hem_id,
        edge,
        length_mm,
        inner_radius_mm,
        direction,
        kind,
    }))
}

fn parse_sheet_jog_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let target_body =
        opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let jog_id = u32::try_from(decl.id.0).unwrap_or(u32::MAX);
    let edge = parse_flange_edge(&req_string(decl, &["edge"])?)?;
    let offset_mm = req_len(decl, params, &["offset", "step", "height"])?;
    let run_mm = req_len(decl, params, &["run", "length", "flange_length"])?;
    let angle_rad = opt_angle(decl, params, &["angle"])?.unwrap_or(FRAC_PI_2);
    let inner_radius_mm = req_len(decl, params, &["radius", "inner_radius", "r"])?;
    let direction = parse_bend_direction(opt_string(decl, "direction").as_deref())?;

    Ok(FeatureOp::SheetJog(SheetJogSpec {
        target_body,
        jog_id,
        edge,
        offset_mm,
        run_mm,
        angle_rad,
        inner_radius_mm,
        direction,
    }))
}

fn parse_sheet_contour_flange_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let name = opt_string(decl, "name").unwrap_or_else(|| decl.name.clone());
    let profile_sketch = opt_string(decl, "profile_sketch").or_else(|| opt_string(decl, "sketch"));
    let profile_points_mm = match opt_string(decl, "profile_points")
        .or_else(|| opt_string(decl, "points"))
        .or_else(|| opt_string(decl, "profile"))
    {
        Some(raw) => parse_len_points2(&raw, params)?,
        None if profile_sketch.is_some() => Vec::new(),
        None => {
            return Err(missing_param(
                decl,
                "profile_points",
                &[
                    "profile_points",
                    "points",
                    "profile",
                    "profile_sketch",
                    "sketch",
                ],
            ));
        }
    };
    let thickness_mm = req_len(decl, params, &["thickness", "t"])?;
    let inner_radius_mm =
        opt_len(decl, params, &["radius", "inner_radius", "r"])?.unwrap_or(thickness_mm);
    let extrude_width_mm = req_len(decl, params, &["width", "extrude_width", "w"])?;
    let allowance = parse_bend_allowance_model(decl, params)?;
    Ok(FeatureOp::SheetContourFlange(SheetContourFlangeSpec {
        body,
        name,
        profile_points_mm,
        profile_sketch,
        thickness_mm,
        inner_radius_mm,
        extrude_width_mm,
        allowance,
    }))
}

fn parse_sheet_chained_flange_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let target_body =
        opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let flange_id = opt_usize(decl, params, &["flange_id", "id"])?
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or_else(|| u32::try_from(decl.id.0).unwrap_or(u32::MAX));
    let parent_flange_id = opt_usize(decl, params, &["parent_flange_id", "parent"])?
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(0);
    let length_mm = req_len(decl, params, &["length", "height", "leg"])?;
    let angle_rad = opt_angle(decl, params, &["angle"])?.unwrap_or(FRAC_PI_2);
    let inner_radius_mm = req_len(decl, params, &["radius", "inner_radius", "r"])?;
    let direction = parse_bend_direction(opt_string(decl, "direction").as_deref())?;
    let relief = parse_relief_kind(decl, params)?;
    Ok(FeatureOp::SheetChainedFlange(SheetChainedFlangeSpec {
        target_body,
        flange_id,
        parent_flange_id,
        length_mm,
        angle_rad,
        inner_radius_mm,
        direction,
        relief,
    }))
}

fn parse_single_face_selector(
    raw: &str,
    params: &ParameterTable,
    tol_mm: f64,
) -> Result<FaceSelector, FeatureError> {
    let t = strip_quotes(raw.trim());
    if let Some(pt_raw) = t.strip_prefix("near:") {
        Ok(FaceSelector::NearPoint {
            point_mm: parse_len_vec3_str(pt_raw, params)?,
            tolerance_mm: tol_mm,
        })
    } else {
        Ok(FaceSelector::Anchor(Box::new(parse_entity_anchor(
            t,
            EntityKindDto::Face,
        )?)))
    }
}

fn parse_bend_allowance_model(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<BendAllowanceModel, FeatureError> {
    if let Some(raw_json) =
        opt_string(decl, "bend_table_json").or_else(|| opt_string(decl, "bend_table"))
    {
        let table = crate::sheet_metal::BendTable::from_json(strip_quotes(raw_json.trim()))?;
        return Ok(BendAllowanceModel::Table(table));
    }
    if let Some(raw_model) =
        opt_string(decl, "allowance").or_else(|| opt_string(decl, "bend_model"))
    {
        match strip_quotes(raw_model.trim()).to_ascii_lowercase().as_str() {
            "din6935" | "din_6935" | "din 6935" => return Ok(BendAllowanceModel::Din6935),
            "v_die" | "table" | "bend_table" | "bend table" | "standard_v_die" => {
                return Ok(BendAllowanceModel::Table(
                    crate::sheet_metal::BendTable::standard_mild_steel_v_die(),
                ));
            }
            "k_factor" | "k" | "k-factor" => {}
            other => {
                return Err(FeatureError::InvalidParameter(format!(
                    "unknown sheet bend allowance model `{other}` in feature {}",
                    decl.id
                )));
            }
        }
    }
    if let Some(raw_k) = decl.params.get("k_factor").or_else(|| decl.params.get("k")) {
        let qty = params.eval_expr(strip_quotes(raw_k.trim()))?;
        if qty.dim != Dimension::DIMENSIONLESS {
            return Err(FeatureError::InvalidParameter(format!(
                "k_factor must be dimensionless, got {}",
                qty.dim
            )));
        }
        return Ok(BendAllowanceModel::KFactor { k: qty.value });
    }
    Ok(BendAllowanceModel::KFactor { k: 0.4 })
}

fn parse_flange_edge(raw: &str) -> Result<FlangeEdge, FeatureError> {
    match strip_quotes(raw.trim()).to_ascii_lowercase().as_str() {
        "left" | "-x" => Ok(FlangeEdge::Left),
        "right" | "+x" | "x" => Ok(FlangeEdge::Right),
        "front" | "-y" => Ok(FlangeEdge::Front),
        "back" | "+y" | "y" => Ok(FlangeEdge::Back),
        other => Err(FeatureError::InvalidParameter(format!(
            "unknown sheet flange edge `{other}` (expected `left`, `right`, `front`, or `back`)"
        ))),
    }
}

fn parse_bend_direction(raw: Option<&str>) -> Result<BendDirection, FeatureError> {
    match raw {
        None => Ok(BendDirection::Up),
        Some(s) => match strip_quotes(s.trim()).to_ascii_lowercase().as_str() {
            "up" | "+z" | "z" => Ok(BendDirection::Up),
            "down" | "-z" => Ok(BendDirection::Down),
            other => Err(FeatureError::InvalidParameter(format!(
                "unknown sheet bend direction `{other}` (expected `up` or `down`)"
            ))),
        },
    }
}

fn parse_relief_kind(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<ReliefKind, FeatureError> {
    let Some(raw) = opt_string(decl, "relief") else {
        return Ok(ReliefKind::Tear);
    };
    let clean = strip_quotes(raw.trim()).to_ascii_lowercase();
    match clean.as_str() {
        "tear" => Ok(ReliefKind::Tear),
        "mitered" => Ok(ReliefKind::Mitered {
            gap_mm: opt_len(decl, params, &["relief_gap", "gap"])?.unwrap_or(1.0),
        }),
        "round" | "round_corner" => Ok(ReliefKind::RoundCorner {
            radius_mm: opt_len(decl, params, &["relief_radius"])?.unwrap_or(2.0),
        }),
        "obround" => Ok(ReliefKind::Obround {
            width_mm: opt_len(decl, params, &["relief_width"])?.unwrap_or(2.0),
            depth_mm: opt_len(decl, params, &["relief_depth"])?.unwrap_or(4.0),
        }),
        "rectangular" | "rect" => Ok(ReliefKind::Rectangular {
            width_mm: opt_len(decl, params, &["relief_width"])?.unwrap_or(2.0),
            depth_mm: opt_len(decl, params, &["relief_depth"])?.unwrap_or(4.0),
        }),
        other => Err(FeatureError::InvalidParameter(format!(
            "unknown corner relief `{other}` in feature {}",
            decl.id
        ))),
    }
}

fn parse_sheet_holes(
    raw: &str,
    params: &ParameterTable,
) -> Result<Vec<([f64; 2], f64)>, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let inner = clean
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(clean);
    if inner.trim().is_empty() {
        return Ok(Vec::new());
    }
    let items = split_top_level_items(inner, ';');
    let items = if items.len() == 1 {
        split_top_level_items(inner, '|')
    } else {
        items
    };
    let mut holes = Vec::with_capacity(items.len());
    for item in items {
        let parts = parse_bracket_items(item);
        if parts.len() != 3 {
            return Err(FeatureError::InvalidParameter(format!(
                "sheet hole expects `[x, y, radius]`, got `{item}`"
            )));
        }
        holes.push((
            [
                eval_len_expr(parts[0], params)?,
                eval_len_expr(parts[1], params)?,
            ],
            eval_len_expr(parts[2], params)?,
        ));
    }
    Ok(holes)
}

fn opt_dir_vec2(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<Option<[f64; 2]>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            let parts = parse_bracket_items(raw);
            if parts.len() != 2 {
                return Err(FeatureError::InvalidParameter(format!(
                    "expected 2D direction vector `[du, dv]`, got `{raw}`"
                )));
            }
            let mut out = [0.0_f64; 2];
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
            return Ok(Some(out));
        }
    }
    Ok(None)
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
    let param_concave = opt_bool(decl, "concave_only")?;
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    let mut out = Vec::new();
    for tok in split_top_level_items(inner, ',') {
        let t = strip_quotes(tok.trim());
        if !t.is_empty() {
            out.push(parse_single_edge_selector_with_concave(
                t,
                params,
                tol_mm,
                param_concave,
                decl.id,
            )?);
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
    parse_single_edge_selector_with_concave(raw, params, tol_mm, None, FeatureId(0))
}

fn parse_single_edge_selector_with_concave(
    raw: &str,
    params: &ParameterTable,
    tol_mm: f64,
    param_concave: Option<bool>,
    owner_fid: FeatureId,
) -> Result<EdgeSelector, FeatureError> {
    let t = strip_quotes(raw.trim());
    if t.eq_ignore_ascii_case("all") {
        return Ok(EdgeSelector::AllEdges);
    }
    if let Some(origin_body) = t.strip_prefix("origin:") {
        let (feature_id, concave_only) =
            parse_origin_edge_spec(origin_body, param_concave, owner_fid)?;
        return Ok(EdgeSelector::ByFeatureOrigin {
            feature_id,
            concave_only,
        });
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

fn parse_origin_edge_spec(
    origin_body: &str,
    param_concave: Option<bool>,
    owner_fid: FeatureId,
) -> Result<(FeatureId, bool), FeatureError> {
    let mut parts = origin_body.split(':');
    let id_str = parts.next().unwrap_or("");
    let target_id = id_str.trim().parse::<u64>().map(FeatureId).map_err(|_| {
        FeatureError::InvalidParameter(format!(
            "invalid origin feature id `{id_str}` in `origin:{origin_body}`"
        ))
    })?;
    let explicit_concave = match parts.next() {
        None => None,
        Some(mod_str) => match mod_str.trim().to_ascii_lowercase().as_str() {
            "concave" => Some(true),
            "all" => Some(false),
            other => {
                return Err(FeatureError::InvalidParameter(format!(
                    "invalid origin edge modifier `{other}` in `origin:{origin_body}` (expected `concave` or `all`)"
                )));
            }
        },
    };
    if parts.next().is_some() {
        return Err(FeatureError::InvalidParameter(format!(
            "invalid origin edge selector `origin:{origin_body}` (expected `origin:<feature_id>[:concave|:all]`)"
        )));
    }
    let concave_only = match (explicit_concave, param_concave) {
        (Some(true), Some(false)) | (Some(false), Some(true)) => {
            return Err(FeatureError::InvalidParameter(format!(
                "feature {owner_fid} has conflicting `origin:` edge modifier and `concave_only` parameter"
            )));
        }
        (Some(c), _) => c,
        (None, Some(c)) => c,
        (None, None) => false,
    };
    Ok((target_id, concave_only))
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
    let role = opt_body_role(decl)?;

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
        role,
        draft_deg: None,
        thin_wall_mm: None,
        neg_depth: None,
        end_condition: ExtrudeEndCondition::Blind,
        direction2: None,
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
    let role = opt_body_role(decl)?;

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
        role,
        draft_deg: None,
        thin_wall_mm: None,
        neg_depth: None,
        end_condition: ExtrudeEndCondition::Blind,
        direction2: None,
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
    let role = opt_body_role(decl)?;

    let draft_deg = opt_deg(decl, params, &["draft_deg", "draft", "draft_angle"])?;
    let thin_wall_mm = opt_len(decl, params, &["thin_wall_mm", "thin_wall", "wall"])?;
    let neg_depth = opt_len(decl, params, &["neg_depth", "depth_neg", "back_depth"])?;
    let end_condition = parse_extrude_end_condition(decl, params)?;
    let direction2 = parse_extrude_direction2(decl, params)?;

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
        role,
        draft_deg,
        thin_wall_mm,
        neg_depth,
        end_condition,
        direction2,
    }))
}

fn parse_sphere_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let center = opt_len_vec3(decl, params, &["center", "origin"])?.unwrap_or([0.0, 0.0, 0.0]);
    let radius = if let Some(r) = opt_len(decl, params, &["radius", "r"])? {
        r
    } else {
        0.5 * req_len(decl, params, &["diameter", "d"])?
    };
    if !radius.is_finite() || radius <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "sphere feature {} `{}` radius must be finite and positive, got {radius}",
            decl.id, decl.name
        )));
    }
    let role = opt_body_role(decl)?;
    Ok(FeatureOp::Sphere(SphereSpec {
        body,
        center,
        radius,
        role,
    }))
}

fn parse_cone_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let base_center = opt_len_vec3(decl, params, &["base_center", "center", "origin"])?
        .unwrap_or([0.0, 0.0, 0.0]);
    let axis = opt_dir_vec3(decl, params, &["axis", "axis_dir"])?.unwrap_or([0.0, 0.0, 1.0]);
    let bottom_radius = opt_len(decl, params, &["bottom_radius", "r1", "radius", "r"])?;
    let top_radius = opt_len(decl, params, &["top_radius", "r2"])?.unwrap_or(0.0);
    let bottom_radius = match bottom_radius {
        Some(r) => r,
        None if top_radius > 0.0 => 0.0,
        None => {
            return Err(missing_param(
                decl,
                "length",
                &["bottom_radius", "r1", "radius", "r"],
            ));
        }
    };
    let height = req_len(decl, params, &["height", "h"])?;
    if !bottom_radius.is_finite()
        || !top_radius.is_finite()
        || !height.is_finite()
        || bottom_radius < 0.0
        || top_radius < 0.0
        || (bottom_radius == 0.0 && top_radius == 0.0)
        || height <= 0.0
    {
        return Err(FeatureError::InvalidParameter(format!(
            "cone feature {} `{}` requires finite height > 0 and non-negative radii with at least one positive",
            decl.id, decl.name
        )));
    }
    let role = opt_body_role(decl)?;
    Ok(FeatureOp::Cone(ConeSpec {
        body,
        base_center,
        axis,
        bottom_radius,
        top_radius,
        height,
        role,
    }))
}

fn parse_torus_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let center = opt_len_vec3(decl, params, &["center", "origin"])?.unwrap_or([0.0, 0.0, 0.0]);
    let axis = opt_dir_vec3(decl, params, &["axis", "axis_dir"])?.unwrap_or([0.0, 0.0, 1.0]);
    let major_radius = req_len(decl, params, &["major_radius", "major_r"])?;
    let minor_radius = req_len(decl, params, &["minor_radius", "minor_r", "tube_radius"])?;
    if !major_radius.is_finite()
        || !minor_radius.is_finite()
        || minor_radius <= 0.0
        || major_radius <= minor_radius
    {
        return Err(FeatureError::InvalidParameter(format!(
            "torus feature {} `{}` requires 0 < minor_radius < major_radius, got R={major_radius}, r={minor_radius}",
            decl.id, decl.name
        )));
    }
    let role = opt_body_role(decl)?;
    Ok(FeatureOp::Torus(TorusSpec {
        body,
        center,
        axis,
        major_radius,
        minor_radius,
        role,
    }))
}

fn parse_wedge_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let origin = opt_len_vec3(decl, params, &["origin", "min"])?.unwrap_or([0.0, 0.0, 0.0]);
    let size_x = req_len(decl, params, &["size_x", "dx", "width", "w"])?;
    let size_y = req_len(decl, params, &["size_y", "dy", "depth", "d"])?;
    let size_z = req_len(decl, params, &["size_z", "dz", "height", "h"])?;
    if !size_x.is_finite()
        || !size_y.is_finite()
        || !size_z.is_finite()
        || size_x <= 0.0
        || size_y <= 0.0
        || size_z <= 0.0
    {
        return Err(FeatureError::InvalidParameter(format!(
            "wedge feature {} `{}` requires finite positive dimensions, got ({size_x}, {size_y}, {size_z})",
            decl.id, decl.name
        )));
    }
    let role = opt_body_role(decl)?;
    Ok(FeatureOp::Wedge(WedgeSpec {
        body,
        origin,
        size_x,
        size_y,
        size_z,
        role,
    }))
}

fn parse_prism_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let center = opt_len_vec3(decl, params, &["center", "origin"])?.unwrap_or([0.0, 0.0, 0.0]);
    let radius = if let Some(r) = opt_len(decl, params, &["radius", "r"])? {
        r
    } else {
        0.5 * req_len(decl, params, &["diameter", "d"])?
    };
    let sides = req_usize(decl, params, &["sides", "n"])?;
    let height = req_len(decl, params, &["height", "h"])?;
    if sides < 3 || !radius.is_finite() || radius <= 0.0 || !height.is_finite() || height <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "prism feature {} `{}` requires sides >= 3, radius > 0, height > 0",
            decl.id, decl.name
        )));
    }
    let role = opt_body_role(decl)?;
    Ok(FeatureOp::Prism(PrismSpec {
        body,
        center,
        radius,
        sides,
        height,
        role,
    }))
}

fn parse_text3d_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let text = req_string(decl, &["text", "label", "content"])?;
    let origin = opt_len_vec3(decl, params, &["origin", "position"])?.unwrap_or([0.0, 0.0, 0.0]);
    let height_mm = req_len(decl, params, &["height_mm", "height", "size"])?;
    let depth_mm = req_len(decl, params, &["depth_mm", "depth", "thickness", "extrude"])?;
    if !height_mm.is_finite() || height_mm <= 0.0 || !depth_mm.is_finite() || depth_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "text3d feature {} `{}` requires positive height_mm and depth_mm",
            decl.id, decl.name
        )));
    }
    let role = opt_body_role(decl)?;
    Ok(FeatureOp::Text3d(Text3dSpec {
        body,
        text,
        origin,
        height_mm,
        depth_mm,
        role,
    }))
}

fn parse_group_op(decl: &FeatureDecl, default_body: BodyId) -> Result<FeatureOp, FeatureError> {
    let target_bodies = req_body_ids(decl, &["target_bodies", "bodies"])?;
    let body = opt_body_id(decl, &["body", "output", "output_body"])?
        .or(decl.body)
        .unwrap_or_else(|| target_bodies.first().copied().unwrap_or(default_body));
    let name = opt_string(decl, "name").unwrap_or_else(|| decl.name.clone());
    Ok(FeatureOp::Group(GroupSpec {
        body,
        target_bodies,
        name,
    }))
}

fn parse_align_op(decl: &FeatureDecl) -> Result<FeatureOp, FeatureError> {
    let bodies = req_body_ids(decl, &["bodies", "target_bodies"])?;
    let axis_x = opt_align_mode(decl, &["axis_x", "x"])?;
    let axis_y = opt_align_mode(decl, &["axis_y", "y"])?;
    let axis_z = opt_align_mode(decl, &["axis_z", "z"])?;
    Ok(FeatureOp::Align(AlignSpec {
        bodies,
        axis_x,
        axis_y,
        axis_z,
    }))
}

fn parse_drop_to_workplane_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let plane_z = opt_len(decl, params, &["plane_z", "z"])?.unwrap_or(0.0);
    if !plane_z.is_finite() {
        return Err(FeatureError::InvalidParameter(format!(
            "drop_to_workplane feature {} `{}` plane_z must be finite, got {plane_z}",
            decl.id, decl.name
        )));
    }
    Ok(FeatureOp::DropToWorkplane(DropToWorkplaneSpec {
        body,
        plane_z,
    }))
}

fn opt_body_role(decl: &FeatureDecl) -> Result<BodyRole, FeatureError> {
    let Some(raw) = opt_string(decl, "role") else {
        return Ok(BodyRole::Solid);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "solid" => Ok(BodyRole::Solid),
        "hole" => Ok(BodyRole::Hole),
        "surface" | "sheet" | "open_shell" => Ok(BodyRole::Surface),
        other => Err(FeatureError::InvalidParameter(format!(
            "invalid body role `{other}` in feature {} `{}` (expected `solid`, `hole`, or `surface`)",
            decl.id, decl.name
        ))),
    }
}

fn parse_curve_point_lists(
    raw: &str,
    params: &ParameterTable,
) -> Result<Vec<Vec<[f64; 3]>>, FeatureError> {
    let trimmed = strip_quotes(raw.trim());
    if trimmed.is_empty() || trimmed == "[]" {
        return Ok(Vec::new());
    }
    let parts = split_top_level_items(trimmed, '|');
    let parts = if parts.len() == 1 {
        split_top_level_items(trimmed, ';')
    } else {
        parts
    };
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        let p = part.trim();
        if !p.is_empty() {
            out.push(parse_len_points3(p, params)?);
        }
    }
    Ok(out)
}

fn parse_surface_continuity(decl: &FeatureDecl) -> Result<BoundaryContinuitySpec, FeatureError> {
    match opt_string(decl, "continuity") {
        Some(raw) => match strip_quotes(raw.trim()).to_ascii_lowercase().as_str() {
            "g0" | "position" => Ok(BoundaryContinuitySpec::G0),
            "g1" | "tangent" => Ok(BoundaryContinuitySpec::G1),
            "g2" | "curvature" => Ok(BoundaryContinuitySpec::G2),
            other => Err(FeatureError::InvalidParameter(format!(
                "invalid continuity `{other}` in feature {} (expected `g0`, `g1`, or `g2`)",
                decl.id
            ))),
        },
        None => Ok(BoundaryContinuitySpec::G2),
    }
}

fn parse_body_edge_selector_item(
    raw: &str,
    params: &ParameterTable,
    default_body: BodyId,
    tol_mm: f64,
    fid: FeatureId,
) -> Result<(BodyId, EdgeSelector), FeatureError> {
    let clean = strip_quotes(raw.trim());
    let (body, sel_str) = if let Some((prefix, rest)) = clean.split_once(':')
        && let Ok(bid_num) = prefix.trim().parse::<u64>()
        && (rest.starts_with("near:")
            || rest.starts_with("edge:")
            || rest.starts_with("face:")
            || rest.starts_with("vertex:")
            || rest.eq_ignore_ascii_case("all")
            || rest.starts_with("origin:")
            || rest.split(':').count() >= 3)
    {
        (BodyId(bid_num), rest.trim())
    } else {
        (default_body, clean)
    };
    let selector = if sel_str.eq_ignore_ascii_case("all") {
        EdgeSelector::AllEdges
    } else if let Some(pt_raw) = sel_str.strip_prefix("near:") {
        EdgeSelector::NearPoint {
            point_mm: parse_len_vec3_str(pt_raw, params)?,
            tolerance_mm: tol_mm,
        }
    } else if let Some(origin_body) = sel_str.strip_prefix("origin:") {
        let (feature_id, concave_only) = parse_origin_edge_spec(origin_body, None, fid)?;
        EdgeSelector::ByFeatureOrigin {
            feature_id,
            concave_only,
        }
    } else {
        EdgeSelector::Anchor(Box::new(parse_entity_anchor(sel_str, EntityKindDto::Edge)?))
    };
    Ok((body, selector))
}

fn parse_body_edge_selector_list(
    raw: &str,
    params: &ParameterTable,
    default_body: BodyId,
    tol_mm: f64,
    fid: FeatureId,
) -> Result<Vec<(BodyId, EdgeSelector)>, FeatureError> {
    let trimmed = strip_quotes(raw.trim());
    if trimmed.is_empty() || trimmed == "[]" {
        return Ok(Vec::new());
    }
    let parts = split_top_level_items(trimmed, '|');
    let parts = if parts.len() == 1 {
        split_top_level_items(trimmed, ';')
    } else {
        parts
    };
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        let p = part.trim();
        if !p.is_empty() {
            out.push(parse_body_edge_selector_item(
                p,
                params,
                default_body,
                tol_mm,
                fid,
            )?);
        }
    }
    Ok(out)
}

fn parse_string_list(decl: &FeatureDecl, keys: &[&str]) -> Result<Vec<String>, FeatureError> {
    for &k in keys {
        if let Some(raw) = opt_string(decl, k) {
            let trimmed = strip_quotes(raw.trim());
            if trimmed.is_empty() || trimmed == "[]" {
                return Ok(Vec::new());
            }
            let inner = trimmed
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .unwrap_or(trimmed);
            let sep = if inner.contains('|') { '|' } else { ',' };
            let out: Vec<String> = split_top_level_items(inner, sep)
                .into_iter()
                .map(|item| strip_quotes(item.trim()).to_string())
                .filter(|item| !item.is_empty())
                .collect();
            return Ok(out);
        }
    }
    Ok(Vec::new())
}

fn parse_loft_surface_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let tol_mm = opt_len(decl, params, &["edge_tol", "tolerance"])?.unwrap_or(1e-2);
    let sections = match opt_string(decl, "sections") {
        Some(raw_sections) => parse_curve_point_lists(&raw_sections, params)?,
        None => Vec::new(),
    };
    let section_sketches = parse_string_list(decl, &["section_sketches", "sketches"])?;
    let section_edges = match opt_string(decl, "section_edges") {
        Some(raw) => parse_body_edge_selector_list(&raw, params, body, tol_mm, decl.id)?,
        None => Vec::new(),
    };
    if sections.len() + section_sketches.len() + section_edges.len() < 2 {
        return Err(FeatureError::InvalidParameter(format!(
            "loft_surface feature {} `{}` requires at least 2 sections, sketches, or edges",
            decl.id, decl.name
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
    let guides = match opt_string(decl, "guides") {
        Some(raw) => parse_curve_point_lists(&raw, params)?,
        None => Vec::new(),
    };
    let guide_sketches = parse_string_list(decl, &["guide_sketches"])?;
    let guide_edges = match opt_string(decl, "guide_edges") {
        Some(raw) => parse_body_edge_selector_list(&raw, params, body, tol_mm, decl.id)?,
        None => Vec::new(),
    };
    let continuity = parse_surface_continuity(decl)?;
    Ok(FeatureOp::LoftSurface(LoftSurfaceSpec {
        body,
        sections,
        section_sketches,
        section_edges,
        start_condition,
        end_condition,
        guides,
        guide_sketches,
        guide_edges,
        continuity,
    }))
}

fn parse_sweep_surface_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let tolerance_mm = opt_len(decl, params, &["tolerance", "tol"])?.unwrap_or(1e-2);
    let profile_sketch = opt_string(decl, "profile_sketch");
    let profile_edge = match opt_string(decl, "profile_edge") {
        Some(raw) => Some(parse_body_edge_selector_item(
            &raw,
            params,
            body,
            tolerance_mm,
            decl.id,
        )?),
        None => None,
    };
    let profile_points =
        match opt_string(decl, "profile_points").or_else(|| opt_string(decl, "profile")) {
            Some(raw) => parse_len_points3(&raw, params)?,
            None if profile_sketch.is_some() || profile_edge.is_some() => Vec::new(),
            None => {
                return Err(missing_param(
                    decl,
                    "profile_points",
                    &[
                        "profile_points",
                        "profile",
                        "profile_sketch",
                        "profile_edge",
                    ],
                ));
            }
        };
    let rail_sketch = opt_string(decl, "rail_sketch");
    let rail_edge = match opt_string(decl, "rail_edge") {
        Some(raw) => Some(parse_body_edge_selector_item(
            &raw,
            params,
            body,
            tolerance_mm,
            decl.id,
        )?),
        None => None,
    };
    let rail_points = match opt_string(decl, "rail_points")
        .or_else(|| opt_string(decl, "rail1"))
        .or_else(|| opt_string(decl, "rail"))
        .or_else(|| opt_string(decl, "spine_points"))
        .or_else(|| opt_string(decl, "spine"))
    {
        Some(raw) => parse_len_points3(&raw, params)?,
        None if rail_sketch.is_some() || rail_edge.is_some() => Vec::new(),
        None => {
            return Err(missing_param(
                decl,
                "rail_points",
                &["rail_points", "rail", "rail_sketch", "rail_edge"],
            ));
        }
    };
    let rail2_points = match opt_string(decl, "rail2_points").or_else(|| opt_string(decl, "rail2"))
    {
        Some(raw) => Some(parse_len_points3(&raw, params)?),
        None => None,
    };
    let rail2_sketch = opt_string(decl, "rail2_sketch");
    let rail2_edge = match opt_string(decl, "rail2_edge") {
        Some(raw) => Some(parse_body_edge_selector_item(
            &raw,
            params,
            body,
            tolerance_mm,
            decl.id,
        )?),
        None => None,
    };
    let spine_samples = opt_usize(decl, params, &["spine_samples", "samples"])?.unwrap_or(0);
    let continuity = parse_surface_continuity(decl)?;
    Ok(FeatureOp::SweepSurface(SweepSurfaceSpec {
        body,
        profile_points,
        profile_sketch,
        profile_edge,
        rail_points,
        rail_sketch,
        rail_edge,
        rail2_points,
        rail2_sketch,
        rail2_edge,
        spine_samples,
        tolerance_mm,
        continuity,
    }))
}

fn parse_boundary_surface_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let tolerance_mm = opt_len(decl, params, &["tolerance", "tol"])?.unwrap_or(1e-2);
    let boundary_curves = match opt_string(decl, "boundary_curves")
        .or_else(|| opt_string(decl, "curves"))
        .or_else(|| opt_string(decl, "boundaries"))
    {
        Some(raw_curves) => parse_curve_point_lists(&raw_curves, params)?,
        None => Vec::new(),
    };
    let boundary_sketches = parse_string_list(decl, &["boundary_sketches", "sketches"])?;
    let boundary_edges =
        match opt_string(decl, "boundary_edges").or_else(|| opt_string(decl, "edges")) {
            Some(raw) => parse_body_edge_selector_list(&raw, params, body, tolerance_mm, decl.id)?,
            None => Vec::new(),
        };
    if boundary_curves.len() + boundary_sketches.len() + boundary_edges.len() < 2 {
        return Err(FeatureError::InvalidParameter(format!(
            "boundary_surface feature {} `{}` requires at least 2 boundary curves, sketches, or edges",
            decl.id, decl.name
        )));
    }
    let continuity = parse_surface_continuity(decl)?;
    Ok(FeatureOp::BoundarySurface(BoundarySurfaceSpec {
        body,
        boundary_curves,
        boundary_sketches,
        boundary_edges,
        tolerance_mm,
        continuity,
    }))
}

fn parse_surface_trim_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let target_body =
        opt_body_id(decl, &["target", "target_body", "body"])?.unwrap_or(default_body);
    let tool_body = req_body_id(decl, &["tool", "tool_body"])?;
    let keep_target_positive = opt_bool(decl, "keep_target_positive")?
        .or(opt_bool(decl, "keep_a")?)
        .unwrap_or(true);
    let keep_tool_positive = opt_bool(decl, "keep_tool_positive")?
        .or(opt_bool(decl, "keep_b")?)
        .unwrap_or(true);
    let keep_tool = opt_bool(decl, "keep_tool")?.unwrap_or(false);
    let consume_tool = opt_bool(decl, "consume_tool")?.unwrap_or(true);
    let tolerance_mm = opt_len(decl, params, &["tolerance", "tol"])?.unwrap_or(1e-4);
    Ok(FeatureOp::SurfaceTrim(SurfaceTrimSpec {
        target_body,
        tool_body,
        keep_target_positive,
        keep_tool_positive,
        keep_tool,
        consume_tool,
        tolerance_mm,
    }))
}

fn parse_surface_extend_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let tol_mm = opt_len(decl, params, &["face_tol", "tolerance"])?.unwrap_or(1e-3);
    let face = match opt_string(decl, "face") {
        Some(raw) => Some(parse_single_face_selector(&raw, params, tol_mm)?),
        None => None,
    };
    let raw_side = req_string(decl, &["side", "edge", "boundary"])?;
    let side = match strip_quotes(raw_side.trim()).to_ascii_lowercase().as_str() {
        "u_min" | "umin" | "-u" => SurfaceExtendSideSpec::UMin,
        "u_max" | "umax" | "+u" | "u" => SurfaceExtendSideSpec::UMax,
        "v_min" | "vmin" | "-v" => SurfaceExtendSideSpec::VMin,
        "v_max" | "vmax" | "+v" | "v" => SurfaceExtendSideSpec::VMax,
        other => {
            return Err(FeatureError::InvalidParameter(format!(
                "invalid surface_extend side `{other}` in feature {} (expected `u_min`, `u_max`, `v_min`, or `v_max`)",
                decl.id
            )));
        }
    };
    let distance_mm = req_len(decl, params, &["distance", "distance_mm", "length"])?;
    if !distance_mm.is_finite() || distance_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "surface_extend feature {} distance must be positive, got {distance_mm}",
            decl.id
        )));
    }
    Ok(FeatureOp::SurfaceExtend(SurfaceExtendSpec {
        body,
        face,
        side,
        distance_mm,
    }))
}

fn parse_surface_knit_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let source_bodies = req_body_ids(decl, &["source_bodies", "bodies", "target_bodies"])?;
    let body = opt_body_id(decl, &["body", "output", "output_body"])?
        .or(decl.body)
        .unwrap_or_else(|| source_bodies.first().copied().unwrap_or(default_body));
    let tolerance_mm = opt_len(decl, params, &["tolerance", "tol"])?.unwrap_or(1e-2);
    let fill_holes = opt_bool(decl, "fill_holes")?.unwrap_or(false);
    let consume_sources = opt_bool(decl, "consume_sources")?.unwrap_or(true);
    Ok(FeatureOp::SurfaceKnit(SurfaceKnitSpec {
        body,
        source_bodies,
        tolerance_mm,
        fill_holes,
        consume_sources,
    }))
}

fn parse_thicken_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let body = opt_body_id(decl, &["body", "target", "target_body"])?.unwrap_or(default_body);
    let thickness_mm = req_len(decl, params, &["thickness", "thickness_mm", "t"])?;
    if !thickness_mm.is_finite() || thickness_mm.abs() <= 1e-12 {
        return Err(FeatureError::InvalidParameter(format!(
            "thicken feature {} thickness must be finite and non-zero, got {thickness_mm}",
            decl.id
        )));
    }
    let symmetric = opt_bool(decl, "symmetric")?.unwrap_or(false);
    let tolerance_mm = opt_len(decl, params, &["tolerance", "tol"])?.unwrap_or(1e-2);
    Ok(FeatureOp::Thicken(ThickenSpec {
        body,
        thickness_mm,
        symmetric,
        tolerance_mm,
    }))
}

fn req_body_ids(decl: &FeatureDecl, keys: &[&str]) -> Result<Vec<BodyId>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            let items = parse_bracket_items(raw);
            if items.is_empty() {
                return Err(FeatureError::InvalidParameter(format!(
                    "parameter `{k}` in feature {} `{}` requires at least one body id",
                    decl.id, decl.name
                )));
            }
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let clean = strip_quotes(item.trim());
                let clean = clean.strip_prefix("body:").unwrap_or(clean);
                let id = clean.parse::<u64>().map(BodyId).map_err(|_| {
                    FeatureError::InvalidParameter(format!(
                        "invalid body id `{item}` in `{k}` for feature {}",
                        decl.id
                    ))
                })?;
                out.push(id);
            }
            return Ok(out);
        }
    }
    Err(missing_param(decl, "body list", keys))
}

fn opt_align_mode(decl: &FeatureDecl, keys: &[&str]) -> Result<Option<AlignMode>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            let clean = strip_quotes(raw.trim()).to_ascii_lowercase();
            let mode = match clean.as_str() {
                "min" | "left" | "bottom" | "front" => AlignMode::Min,
                "center" | "centre" | "mid" | "middle" => AlignMode::Center,
                "max" | "right" | "top" | "back" => AlignMode::Max,
                "none" => return Ok(None),
                other => {
                    return Err(FeatureError::InvalidParameter(format!(
                        "invalid align mode `{other}` for `{k}` in feature {} `{}`",
                        decl.id, decl.name
                    )));
                }
            };
            return Ok(Some(mode));
        }
    }
    Ok(None)
}

fn parse_hole_op(
    decl: &FeatureDecl,
    params: &ParameterTable,
    default_body: BodyId,
) -> Result<FeatureOp, FeatureError> {
    let depth_mm = match opt_string(decl, "depth") {
        Some(raw) if raw.eq_ignore_ascii_case("through") || raw.eq_ignore_ascii_case("none") => {
            None
        }
        Some(_) => Some(req_len(decl, params, &["depth"])?),
        None => None,
    };

    let kind_kw = opt_string(decl, "kind")
        .or_else(|| opt_string(decl, "type"))
        .or_else(|| opt_string(decl, "shape"));
    let standard_ref = parse_hole_standard_ref(decl, kind_kw.as_deref())?;
    let is_teardrop = opt_bool(decl, "teardrop")?.unwrap_or(false)
        || kind_kw
            .as_deref()
            .is_some_and(|k| k.eq_ignore_ascii_case("teardrop"))
        || decl.params.contains_key("overhang_angle")
        || decl.params.contains_key("overhang_angle_deg");

    let (kind, bore_diameter_mm) = if is_teardrop {
        if decl.params.contains_key("cbore_diameter")
            || decl.params.contains_key("csink_diameter")
            || decl.params.contains_key("pitch")
            || decl.params.contains_key("pitch_mm")
            || decl.params.contains_key("thread_pitch")
            || decl.params.contains_key("tip_angle")
        {
            return Err(FeatureError::InvalidParameter(format!(
                "teardrop hole {} `{}` cannot combine counterbore/countersink/tapped/tip_angle parameters",
                decl.id, decl.name
            )));
        }
        let diameter_mm = req_len(decl, params, &["diameter", "d"])?;
        let overhang_angle_deg =
            opt_deg(decl, params, &["overhang_angle_deg", "overhang_angle"])?.unwrap_or(45.0);
        if !overhang_angle_deg.is_finite()
            || overhang_angle_deg <= 0.0
            || overhang_angle_deg >= 90.0
        {
            return Err(FeatureError::InvalidParameter(format!(
                "teardrop overhang_angle_deg must be finite in (0, 90), got {overhang_angle_deg}"
            )));
        }
        let up_axis = opt_dir_vec3(decl, params, &["up_axis", "up"])?.unwrap_or([0.0, 0.0, 1.0]);
        (
            HoleKindSpec::Teardrop {
                diameter_mm,
                depth_mm,
                overhang_angle_deg,
                up_axis,
            },
            diameter_mm,
        )
    } else if let Some(ref std_ref) = standard_ref {
        let row = lookup_row(std_ref.system, &std_ref.size).ok_or_else(|| {
            FeatureError::InvalidParameter(format!(
                "unknown hole standard size `{}` in feature {} `{}`",
                std_ref.size, decl.id, decl.name
            ))
        })?;
        let mut h_kind = row.to_hole_kind_spec(std_ref.kind, std_ref.fit, depth_mm);
        if let Some(d_override) = opt_len(decl, params, &["diameter", "d"])? {
            match &mut h_kind {
                HoleKindSpec::Simple { diameter_mm, .. }
                | HoleKindSpec::Counterbore { diameter_mm, .. }
                | HoleKindSpec::Countersink { diameter_mm, .. } => *diameter_mm = d_override,
                HoleKindSpec::Tapped {
                    minor_diameter_mm, ..
                } => *minor_diameter_mm = d_override,
                HoleKindSpec::Teardrop { diameter_mm, .. } => *diameter_mm = d_override,
            }
        }
        let bore_d = match h_kind {
            HoleKindSpec::Simple { diameter_mm, .. }
            | HoleKindSpec::Counterbore { diameter_mm, .. }
            | HoleKindSpec::Countersink { diameter_mm, .. }
            | HoleKindSpec::Teardrop { diameter_mm, .. } => diameter_mm,
            HoleKindSpec::Tapped {
                minor_diameter_mm, ..
            } => minor_diameter_mm,
        };
        (h_kind, bore_d)
    } else if let Some(pitch_mm) = opt_len(decl, params, &["pitch", "pitch_mm", "thread_pitch"])? {
        let minor_diameter_mm = req_len(
            decl,
            params,
            &["minor_diameter", "minor_diameter_mm", "diameter", "d"],
        )?;
        (
            HoleKindSpec::Tapped {
                pitch_mm,
                minor_diameter_mm,
                depth_mm,
            },
            minor_diameter_mm,
        )
    } else {
        let diameter_mm = req_len(decl, params, &["diameter", "d"])?;
        let h_kind = if decl.params.contains_key("cbore_diameter") {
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
        (h_kind, diameter_mm)
    };

    let far_side_seat = parse_far_side_seat(decl, params, bore_diameter_mm)?;
    if far_side_seat.is_some() && depth_mm.is_some() {
        return Err(FeatureError::InvalidParameter(format!(
            "hole feature {} `{}` far_side_seat requires a through-hole (depth must be none/`through`)",
            decl.id, decl.name
        )));
    }

    let on_face = match opt_string(decl, "on_face") {
        Some(raw) => Some(parse_entity_anchor(&raw, EntityKindDto::Face)?),
        None => None,
    };
    let entry_point_mm = opt_len_vec3(decl, params, &["entry_point", "center", "origin"])?;
    let extra_entry_points_mm = if let Some(raw_pts) =
        opt_string(decl, "extra_entry_points").or_else(|| opt_string(decl, "extra_points"))
    {
        parse_len_points3(&raw_pts, params)?
    } else {
        Vec::new()
    };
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
        far_side_seat,
        standard: standard_ref,
        extra_entry_points_mm,
    }))
}

fn parse_hole_standard_ref(
    decl: &FeatureDecl,
    kind_kw: Option<&str>,
) -> Result<Option<HoleStandardRef>, FeatureError> {
    let std_raw = opt_string(decl, "standard").or_else(|| opt_string(decl, "hole_standard"));
    let size_raw = opt_string(decl, "size")
        .or_else(|| opt_string(decl, "thread_size"))
        .or_else(|| opt_string(decl, "fastener"));
    if std_raw.is_none() && size_raw.is_none() {
        return Ok(None);
    }
    let size = size_raw.ok_or_else(|| {
        FeatureError::InvalidParameter(format!(
            "hole feature {} `{}` specifies `standard` without `size`",
            decl.id, decl.name
        ))
    })?;
    let system = if let Some(raw) = std_raw {
        HoleStandardSystem::parse(&raw).ok_or_else(|| {
            FeatureError::InvalidParameter(format!(
                "unknown hole standard `{raw}` in feature {} `{}`",
                decl.id, decl.name
            ))
        })?
    } else if let Some(row) = lookup_row_any(&size) {
        row.system
    } else {
        return Err(FeatureError::InvalidParameter(format!(
            "unknown hole standard size `{size}` in feature {} `{}`",
            decl.id, decl.name
        )));
    };
    let fit = match opt_string(decl, "fit").or_else(|| opt_string(decl, "clearance_fit")) {
        Some(raw) => HoleFitClass::parse(&raw).ok_or_else(|| {
            FeatureError::InvalidParameter(format!(
                "unknown hole fit class `{raw}` in feature {} `{}`",
                decl.id, decl.name
            ))
        })?,
        None => HoleFitClass::Normal,
    };
    let raw_kind = kind_kw
        .map(str::to_string)
        .or_else(|| opt_string(decl, "hole_kind"));
    let kind = match raw_kind {
        Some(raw) => HoleStandardKind::parse(&raw).ok_or_else(|| {
            FeatureError::InvalidParameter(format!(
                "unknown standard hole kind `{raw}` in feature {} `{}`",
                decl.id, decl.name
            ))
        })?,
        None if decl.params.contains_key("cbore_diameter") => HoleStandardKind::Counterbore,
        None if decl.params.contains_key("csink_diameter") => HoleStandardKind::Countersink,
        None if decl.params.contains_key("pitch") || decl.params.contains_key("tapped") => {
            HoleStandardKind::Tapped
        }
        None => HoleStandardKind::Clearance,
    };
    Ok(Some(HoleStandardRef {
        system,
        size,
        fit,
        kind,
    }))
}

fn parse_far_side_seat(
    decl: &FeatureDecl,
    params: &ParameterTable,
    bore_diameter_mm: f64,
) -> Result<Option<FarSideSeatSpec>, FeatureError> {
    let mut cbore: Option<FarSideSeatSpec> = None;
    let mut csink: Option<FarSideSeatSpec> = None;

    if let Some(raw_cb) = opt_string(decl, "far_side_counterbore") {
        let clean = strip_quotes(raw_cb.trim());
        match clean.to_ascii_lowercase().as_str() {
            "false" | "0" | "no" => {}
            "true" | "1" | "yes" => {
                let d = req_mm_expr(
                    decl,
                    params,
                    &[
                        "far_side_cbore_diameter",
                        "far_side_counterbore_diameter",
                        "far_side_diameter",
                        "far_side_d",
                    ],
                )?;
                let depth = req_mm_expr(
                    decl,
                    params,
                    &[
                        "far_side_cbore_depth",
                        "far_side_counterbore_depth",
                        "far_side_depth",
                    ],
                )?;
                cbore = Some(FarSideSeatSpec::Counterbore {
                    diameter_mm: d,
                    depth_mm: depth,
                });
            }
            _ => {
                let unwrapped = clean
                    .strip_prefix("counterbore")
                    .or_else(|| clean.strip_prefix("cbore"))
                    .map(str::trim)
                    .unwrap_or(clean);
                let items = parse_bracket_items(unwrapped);
                if items.len() != 2 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "far_side_counterbore in feature {} `{}` expects `[diameter, depth]`, got `{clean}`",
                        decl.id, decl.name
                    )));
                }
                let d = eval_mm_expr(items[0], params)?;
                let depth = eval_mm_expr(items[1], params)?;
                cbore = Some(FarSideSeatSpec::Counterbore {
                    diameter_mm: d,
                    depth_mm: depth,
                });
            }
        }
    } else if decl.params.contains_key("far_side_cbore_diameter")
        || decl.params.contains_key("far_side_counterbore_diameter")
    {
        let d = req_mm_expr(
            decl,
            params,
            &["far_side_cbore_diameter", "far_side_counterbore_diameter"],
        )?;
        let depth = req_mm_expr(
            decl,
            params,
            &[
                "far_side_cbore_depth",
                "far_side_counterbore_depth",
                "far_side_depth",
            ],
        )?;
        cbore = Some(FarSideSeatSpec::Counterbore {
            diameter_mm: d,
            depth_mm: depth,
        });
    }

    if let Some(raw_cs) = opt_string(decl, "far_side_countersink") {
        let clean = strip_quotes(raw_cs.trim());
        match clean.to_ascii_lowercase().as_str() {
            "false" | "0" | "no" => {}
            "true" | "1" | "yes" => {
                let d = req_mm_expr(
                    decl,
                    params,
                    &[
                        "far_side_csink_diameter",
                        "far_side_countersink_diameter",
                        "far_side_diameter",
                        "far_side_d",
                    ],
                )?;
                let angle_deg = opt_deg(
                    decl,
                    params,
                    &[
                        "far_side_csink_angle",
                        "far_side_countersink_angle",
                        "far_side_angle_deg",
                        "far_side_angle",
                    ],
                )?
                .ok_or_else(|| {
                    missing_param(
                        decl,
                        "angle",
                        &["far_side_csink_angle", "far_side_angle_deg"],
                    )
                })?;
                csink = Some(FarSideSeatSpec::Countersink {
                    diameter_mm: d,
                    angle_deg,
                });
            }
            _ => {
                let unwrapped = clean
                    .strip_prefix("countersink")
                    .or_else(|| clean.strip_prefix("csink"))
                    .map(str::trim)
                    .unwrap_or(clean);
                let items = parse_bracket_items(unwrapped);
                if items.len() != 2 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "far_side_countersink in feature {} `{}` expects `[diameter, angle]`, got `{clean}`",
                        decl.id, decl.name
                    )));
                }
                let d = eval_mm_expr(items[0], params)?;
                let angle_deg = eval_deg_expr(items[1], params)?;
                csink = Some(FarSideSeatSpec::Countersink {
                    diameter_mm: d,
                    angle_deg,
                });
            }
        }
    } else if decl.params.contains_key("far_side_csink_diameter")
        || decl.params.contains_key("far_side_countersink_diameter")
    {
        let d = req_mm_expr(
            decl,
            params,
            &["far_side_csink_diameter", "far_side_countersink_diameter"],
        )?;
        let angle_deg = opt_deg(
            decl,
            params,
            &[
                "far_side_csink_angle",
                "far_side_countersink_angle",
                "far_side_angle_deg",
                "far_side_angle",
            ],
        )?
        .ok_or_else(|| {
            missing_param(
                decl,
                "angle",
                &["far_side_csink_angle", "far_side_angle_deg"],
            )
        })?;
        csink = Some(FarSideSeatSpec::Countersink {
            diameter_mm: d,
            angle_deg,
        });
    }

    let seat = match (cbore, csink) {
        (Some(_), Some(_)) => {
            return Err(FeatureError::InvalidParameter(format!(
                "hole feature {} `{}` cannot specify both far_side_counterbore and far_side_countersink",
                decl.id, decl.name
            )));
        }
        (Some(s), None) | (None, Some(s)) => s,
        (None, None) => return Ok(None),
    };
    match seat {
        FarSideSeatSpec::Counterbore {
            diameter_mm,
            depth_mm,
        } => {
            if !diameter_mm.is_finite() || diameter_mm <= bore_diameter_mm + 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "far_side_counterbore diameter ({diameter_mm}) must exceed main bore diameter ({bore_diameter_mm})"
                )));
            }
            if !depth_mm.is_finite() || depth_mm <= 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "far_side_counterbore depth ({depth_mm}) must be positive"
                )));
            }
            Ok(Some(seat))
        }
        FarSideSeatSpec::Countersink {
            diameter_mm,
            angle_deg,
        } => {
            if !diameter_mm.is_finite() || diameter_mm <= bore_diameter_mm + 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "far_side_countersink diameter ({diameter_mm}) must exceed main bore diameter ({bore_diameter_mm})"
                )));
            }
            if !angle_deg.is_finite() || angle_deg <= 0.0 || angle_deg >= 180.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "far_side_countersink angle_deg must be finite in (0, 180), got {angle_deg}"
                )));
            }
            Ok(Some(seat))
        }
    }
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
    let merge = target_merge_preference(decl)?.unwrap_or(false) || subtract;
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
    if cut {
        return Ok(FeatureTargetBody::MergeInto(default_body));
    }
    Ok(match target_merge_preference(decl)? {
        Some(true) => FeatureTargetBody::MergeInto(default_body),
        Some(false) => FeatureTargetBody::NewBody(default_body),
        None => FeatureTargetBody::Auto(default_body),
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
    let direction2 = opt_dir_vec3(decl, params, &["direction2", "dir2"])?;
    let spacing2_mm = opt_len(decl, params, &["spacing2", "pitch2"])?;
    let count2 = opt_usize(decl, params, &["count2"])?;
    let skip_instances = parse_skip_grid_indices(decl)?;
    let source_features = parse_feature_id_list(decl, &["source_features", "features"])?;
    let extra_bodies = parse_body_id_list(decl, &["extra_bodies", "bodies"])?;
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
        direction2,
        spacing2_mm,
        count2,
        skip_instances,
        source_features,
        extra_bodies,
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

    let skip_instances = parse_skip_linear_indices(decl)?;
    let source_features = parse_feature_id_list(decl, &["source_features", "features"])?;
    let extra_bodies = parse_body_id_list(decl, &["extra_bodies", "bodies"])?;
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
        skip_instances,
        source_features,
        extra_bodies,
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
    let holes = parse_profile_holes(decl, params)?;
    let wrap_holes = |base: ProfileSource| -> ProfileSource {
        if holes.is_empty() {
            base
        } else {
            ProfileSource::WithHoles {
                outer: Box::new(base),
                holes,
            }
        }
    };
    if let Some(raw_pts) = opt_string(decl, "points") {
        let plane = parse_plane_spec(decl, params)?;
        let points_uv_mm = parse_len_points2(&raw_pts, params)?;
        return Ok(wrap_holes(ProfileSource::Polygon {
            plane,
            points_uv_mm,
        }));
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
        return Ok(wrap_holes(ProfileSource::Circle {
            plane,
            center_uv_mm,
            radius_mm,
        }));
    }
    if decl.params.contains_key("width") && decl.params.contains_key("height") {
        let plane = parse_plane_spec(decl, params)?;
        let width_mm = req_len(decl, params, &["width"])?;
        let height_mm = req_len(decl, params, &["height"])?;
        let origin_uv_mm = opt_len_vec2(decl, params, &["origin_uv", "uv0"])?.unwrap_or([0.0, 0.0]);
        return Ok(wrap_holes(ProfileSource::Rect {
            plane,
            origin_uv_mm,
            width_mm,
            height_mm,
        }));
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

fn parse_profile_holes(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<Vec<ProfileHoleSpec>, FeatureError> {
    let mut out = Vec::new();
    if let Some(raw_circles) =
        opt_string(decl, "hole_circles").or_else(|| opt_string(decl, "holes"))
    {
        out.extend(parse_hole_circles(&raw_circles, params)?);
    }
    if let Some(raw_polys) =
        opt_string(decl, "hole_polygons").or_else(|| opt_string(decl, "inner_loops"))
    {
        out.extend(parse_hole_polygons(&raw_polys, params)?);
    }
    Ok(out)
}

fn parse_hole_circles(
    raw: &str,
    params: &ParameterTable,
) -> Result<Vec<ProfileHoleSpec>, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let inner = clean
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(clean)
        .trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let items: Vec<&str> = if !inner.starts_with('[') && !inner.starts_with('(') {
        vec![clean]
    } else {
        let by_semi = split_top_level_items(inner, ';');
        if by_semi.len() > 1 {
            by_semi
        } else {
            let by_pipe = split_top_level_items(inner, '|');
            if by_pipe.len() > 1 {
                by_pipe
            } else {
                split_top_level_items(inner, ',')
            }
        }
    };
    let mut holes = Vec::with_capacity(items.len());
    for item in items {
        if item.trim().is_empty() {
            continue;
        }
        let parts = parse_bracket_items(item);
        if parts.len() != 3 {
            return Err(FeatureError::InvalidParameter(format!(
                "extrude hole circle expects `[x, y, radius]`, got `{item}`"
            )));
        }
        let cx = eval_len_expr(parts[0], params)?;
        let cy = eval_len_expr(parts[1], params)?;
        let r = eval_len_expr(parts[2], params)?;
        if !r.is_finite() || r <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "extrude hole circle radius must be positive, got {r}"
            )));
        }
        holes.push(ProfileHoleSpec::Circle {
            center_uv_mm: [cx, cy],
            radius_mm: r,
        });
    }
    Ok(holes)
}

fn parse_hole_polygons(
    raw: &str,
    params: &ParameterTable,
) -> Result<Vec<ProfileHoleSpec>, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let inner = clean
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(clean)
        .trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let by_semi = split_top_level_items(inner, ';');
    let items = if by_semi.len() > 1 {
        by_semi
    } else {
        let by_pipe = split_top_level_items(inner, '|');
        if by_pipe.len() > 1 {
            by_pipe
        } else {
            split_top_level_items(inner, ',')
        }
    };
    let mut holes = Vec::with_capacity(items.len());
    for item in items {
        if item.trim().is_empty() {
            continue;
        }
        let points_uv_mm = parse_len_points2(item, params)?;
        if points_uv_mm.len() < 3 {
            return Err(FeatureError::InvalidParameter(format!(
                "extrude hole polygon requires at least 3 vertices, got {}",
                points_uv_mm.len()
            )));
        }
        holes.push(ProfileHoleSpec::Polygon { points_uv_mm });
    }
    Ok(holes)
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
    if let Some(datum_name) = raw.trim().strip_prefix("datum:") {
        return Ok(SketchPlaneSpec::Datum {
            name: datum_name.trim().to_string(),
        });
    }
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
        _ => Ok(SketchPlaneSpec::Datum {
            name: raw.trim().to_string(),
        }),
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
    if trimmed.eq_ignore_ascii_case("sharp") {
        return Ok(EdgeSelection::SharpEdges);
    }

    if let Some(origin_body) = trimmed.strip_prefix("origin:") {
        let param_concave = opt_bool(decl, "concave_only")?;
        let (feature_id, concave_only) =
            parse_origin_edge_spec(origin_body, param_concave, decl.id)?;
        return Ok(EdgeSelection::ByFeatureOrigin {
            feature_id,
            concave_only,
        });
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

fn target_merge_preference(decl: &FeatureDecl) -> Result<Option<bool>, FeatureError> {
    if let Some(m) = opt_bool(decl, "merge")? {
        return Ok(Some(m));
    }
    if let Some(mode) = opt_string(decl, "mode") {
        match mode.trim().to_ascii_lowercase().as_str() {
            "merge" | "add" | "union" | "cut" => return Ok(Some(true)),
            "new" | "new_body" => return Ok(Some(false)),
            other => {
                return Err(FeatureError::InvalidParameter(format!(
                    "feature {} `{}` has unknown target mode `{other}`; expected `merge`, `add`, `union`, `cut`, `new`, or `new_body`",
                    decl.id, decl.name
                )));
            }
        }
    }
    Ok(None)
}

fn missing_param(decl: &FeatureDecl, label: &str, keys: &[&str]) -> FeatureError {
    FeatureError::InvalidParameter(format!(
        "feature {} `{}` (kind `{}`) missing required {label} parameter `{}`",
        decl.id,
        decl.name,
        decl.kind,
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
            let val = eval_len_expr(strip_quotes(raw.trim()), params).map_err(|err| {
                FeatureError::InvalidParameter(format!(
                    "feature {} `{}` invalid length `{raw}` for `{k}`: {err}",
                    decl.id, decl.name
                ))
            })?;
            return Ok(Some(val));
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

fn opt_deg(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<Option<f64>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            return Ok(Some(eval_deg_expr(raw, params)?));
        }
    }
    Ok(None)
}

fn eval_deg_expr(expr_text: &str, params: &ParameterTable) -> Result<f64, FeatureError> {
    let qty = params.eval_expr(strip_quotes(expr_text.trim()))?;
    if qty.dim == Dimension::DIMENSIONLESS {
        Ok(qty.value)
    } else {
        Ok(to_unit(qty, Unit::Deg)?)
    }
}

fn eval_mm_expr(expr_text: &str, params: &ParameterTable) -> Result<f64, FeatureError> {
    let qty = params.eval_expr(strip_quotes(expr_text.trim()))?;
    if qty.dim == Dimension::DIMENSIONLESS {
        Ok(qty.value)
    } else {
        Ok(to_unit(qty, Unit::Mm)?)
    }
}

fn opt_mm_expr(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<Option<f64>, FeatureError> {
    for k in keys {
        if let Some(raw) = decl.params.get(*k) {
            return Ok(Some(eval_mm_expr(raw, params)?));
        }
    }
    Ok(None)
}

fn req_mm_expr(
    decl: &FeatureDecl,
    params: &ParameterTable,
    keys: &[&str],
) -> Result<f64, FeatureError> {
    opt_mm_expr(decl, params, keys)?.ok_or_else(|| missing_param(decl, "length", keys))
}

fn parse_single_vertex_selector(
    raw: &str,
    params: &ParameterTable,
    tol_mm: f64,
) -> Result<VertexSelector, FeatureError> {
    let t = strip_quotes(raw.trim());
    if let Some(pt_raw) = t.strip_prefix("near:") {
        Ok(VertexSelector::NearPoint {
            point_mm: parse_len_vec3_str(pt_raw, params)?,
            tolerance_mm: tol_mm,
        })
    } else if t.starts_with('[') || t.starts_with('(') {
        Ok(VertexSelector::NearPoint {
            point_mm: parse_len_vec3_str(t, params)?,
            tolerance_mm: tol_mm,
        })
    } else {
        Ok(VertexSelector::Anchor(Box::new(parse_entity_anchor(
            t,
            EntityKindDto::Vertex,
        )?)))
    }
}

fn parse_feature_id_list(
    decl: &FeatureDecl,
    keys: &[&str],
) -> Result<Vec<FeatureId>, FeatureError> {
    for k in keys {
        if let Some(raw) = opt_string(decl, k) {
            let inner = raw.trim().trim_start_matches('[').trim_end_matches(']');
            let mut out = Vec::new();
            for tok in inner.split([',', ';']) {
                let clean = strip_quotes(tok.trim());
                if clean.is_empty() {
                    continue;
                }
                let id = clean.parse::<u64>().map(FeatureId).map_err(|_| {
                    FeatureError::InvalidParameter(format!(
                        "invalid feature id `{clean}` in `{k}` of feature {}",
                        decl.id
                    ))
                })?;
                out.push(id);
            }
            return Ok(out);
        }
    }
    Ok(Vec::new())
}

fn parse_body_id_list(decl: &FeatureDecl, keys: &[&str]) -> Result<Vec<BodyId>, FeatureError> {
    for k in keys {
        if let Some(raw) = opt_string(decl, k) {
            let inner = raw.trim().trim_start_matches('[').trim_end_matches(']');
            let mut out = Vec::new();
            for tok in inner.split([',', ';']) {
                let clean = strip_quotes(tok.trim());
                if clean.is_empty() {
                    continue;
                }
                let id = clean.parse::<u64>().map(BodyId).map_err(|_| {
                    FeatureError::InvalidParameter(format!(
                        "invalid body id `{clean}` in `{k}` of feature {}",
                        decl.id
                    ))
                })?;
                out.push(id);
            }
            return Ok(out);
        }
    }
    Ok(Vec::new())
}

fn parse_skip_linear_indices(decl: &FeatureDecl) -> Result<Vec<usize>, FeatureError> {
    let Some(raw) = opt_string(decl, "skip_instances").or_else(|| opt_string(decl, "skip")) else {
        return Ok(Vec::new());
    };
    let inner = raw.trim().trim_start_matches('[').trim_end_matches(']');
    let mut out = Vec::new();
    for tok in inner.split([',', ';']) {
        let clean = strip_quotes(tok.trim());
        if clean.is_empty() {
            continue;
        }
        let idx = clean.parse::<usize>().map_err(|_| {
            FeatureError::InvalidParameter(format!(
                "invalid skip index `{clean}` in feature {}",
                decl.id
            ))
        })?;
        out.push(idx);
    }
    Ok(out)
}

fn parse_skip_grid_indices(decl: &FeatureDecl) -> Result<Vec<(usize, usize)>, FeatureError> {
    let Some(raw) = opt_string(decl, "skip_instances").or_else(|| opt_string(decl, "skip")) else {
        return Ok(Vec::new());
    };
    let inner = raw.trim().trim_start_matches('[').trim_end_matches(']');
    let mut out = Vec::new();
    for tok in inner.split([',', ';']) {
        let clean = strip_quotes(tok.trim());
        if clean.is_empty() {
            continue;
        }
        if let Some((a, b)) = clean.split_once(':') {
            let i = a.trim().parse::<usize>().map_err(|_| {
                FeatureError::InvalidParameter(format!(
                    "invalid skip grid index `{clean}` in feature {}",
                    decl.id
                ))
            })?;
            let j = b.trim().parse::<usize>().map_err(|_| {
                FeatureError::InvalidParameter(format!(
                    "invalid skip grid index `{clean}` in feature {}",
                    decl.id
                ))
            })?;
            out.push((i, j));
        } else {
            let i = clean.parse::<usize>().map_err(|_| {
                FeatureError::InvalidParameter(format!(
                    "invalid skip index `{clean}` in feature {}",
                    decl.id
                ))
            })?;
            out.push((i, 0));
        }
    }
    Ok(out)
}

fn parse_extrude_direction2(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<Option<ExtrudeDirection2>, FeatureError> {
    let dist2 = opt_len(
        decl,
        params,
        &["direction2_distance", "dir2_distance", "distance2"],
    )?;
    let cond2_raw = opt_string(decl, "direction2_end_condition")
        .or_else(|| opt_string(decl, "dir2_end_condition"));
    let face2_raw = opt_string(decl, "direction2_up_to_face");
    if dist2.is_none() && cond2_raw.is_none() && face2_raw.is_none() {
        return Ok(None);
    }
    let tol_mm = opt_len(decl, params, &["face_tol", "tolerance"])?.unwrap_or(1e-3);
    let end_condition = if let Some(raw_f) = face2_raw {
        ExtrudeEndCondition::UpToFace(parse_single_face_selector(&raw_f, params, tol_mm)?)
    } else if let Some(raw_c) = cond2_raw {
        parse_end_condition_string(
            &raw_c,
            decl,
            params,
            tol_mm,
            &["direction2_surface_offset", "dir2_offset"],
        )?
    } else {
        ExtrudeEndCondition::Blind
    };
    let draft_deg = opt_deg(
        decl,
        params,
        &[
            "direction2_draft_deg",
            "direction2_draft",
            "direction2_draft_angle",
            "dir2_draft",
            "dir2_draft_deg",
            "dir2_draft_angle",
        ],
    )?;
    Ok(Some(ExtrudeDirection2 {
        end_condition,
        distance_mm: dist2.unwrap_or(0.0),
        draft_deg,
    }))
}

fn parse_end_condition_string(
    raw: &str,
    decl: &FeatureDecl,
    params: &ParameterTable,
    tol_mm: f64,
    offset_keys: &[&str],
) -> Result<ExtrudeEndCondition, FeatureError> {
    let clean = strip_quotes(raw.trim());
    let lower = clean.to_ascii_lowercase();
    if lower == "blind" {
        return Ok(ExtrudeEndCondition::Blind);
    }
    if lower == "through_all" || lower == "through" {
        return Ok(ExtrudeEndCondition::ThroughAll);
    }
    if lower == "up_to_next" || lower == "next" {
        return Ok(ExtrudeEndCondition::UpToNext);
    }
    if let Some(rest) = clean
        .strip_prefix("up_to_vertex:")
        .or_else(|| clean.strip_prefix("vertex:"))
    {
        let sel = parse_single_vertex_selector(rest.trim(), params, tol_mm)?;
        return Ok(ExtrudeEndCondition::UpToVertex(sel));
    }
    if let Some(rest) = clean
        .strip_prefix("offset_from_surface:")
        .or_else(|| clean.strip_prefix("offset:"))
    {
        let face = parse_single_face_selector(rest.trim(), params, tol_mm)?;
        let offset_mm = opt_len(decl, params, offset_keys)?.unwrap_or(0.0);
        return Ok(ExtrudeEndCondition::OffsetFromSurface { face, offset_mm });
    }
    if lower == "offset_from_surface" {
        let raw_face = req_string(decl, &["up_to_face", "offset_face", "surface"])?;
        let face = parse_single_face_selector(&raw_face, params, tol_mm)?;
        let offset_mm = req_len(decl, params, offset_keys)?;
        return Ok(ExtrudeEndCondition::OffsetFromSurface { face, offset_mm });
    }
    if let Some(rest) = clean
        .strip_prefix("up_to_face:")
        .or_else(|| clean.strip_prefix("up_to:"))
    {
        let sel = parse_single_face_selector(rest.trim(), params, tol_mm)?;
        return Ok(ExtrudeEndCondition::UpToFace(sel));
    }
    Err(FeatureError::InvalidParameter(format!(
        "invalid end_condition `{clean}` in feature {} `{}`",
        decl.id, decl.name
    )))
}

fn parse_extrude_end_condition(
    decl: &FeatureDecl,
    params: &ParameterTable,
) -> Result<ExtrudeEndCondition, FeatureError> {
    let tol_mm = opt_len(decl, params, &["face_tol", "tolerance"])?.unwrap_or(1e-3);
    if let Some(raw_vtx) = opt_string(decl, "up_to_vertex") {
        let sel = parse_single_vertex_selector(&raw_vtx, params, tol_mm)?;
        return Ok(ExtrudeEndCondition::UpToVertex(sel));
    }
    if opt_bool(decl, "up_to_next")?.unwrap_or(false) {
        return Ok(ExtrudeEndCondition::UpToNext);
    }
    if let Some(offset_mm) = opt_len(
        decl,
        params,
        &["surface_offset", "offset_from_surface_mm", "face_offset"],
    )? {
        let raw_face = req_string(decl, &["up_to_face", "offset_face", "surface"])?;
        let face = parse_single_face_selector(&raw_face, params, tol_mm)?;
        return Ok(ExtrudeEndCondition::OffsetFromSurface { face, offset_mm });
    }
    if let Some(raw_face) = opt_string(decl, "up_to_face") {
        let sel = parse_single_face_selector(&raw_face, params, tol_mm)?;
        return Ok(ExtrudeEndCondition::UpToFace(sel));
    }
    if opt_bool(decl, "through_all")?.unwrap_or(false) {
        return Ok(ExtrudeEndCondition::ThroughAll);
    }
    if let Some(raw) = opt_string(decl, "end_condition") {
        return parse_end_condition_string(
            &raw,
            decl,
            params,
            tol_mm,
            &["surface_offset", "offset_from_surface_mm", "face_offset"],
        );
    }
    Ok(ExtrudeEndCondition::Blind)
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
    if qty.dim == Dimension::DIMENSIONLESS {
        let with_default = Quantity::from_unit(qty.value, params.default_unit())?;
        return Ok(to_unit(with_default, Unit::Mm)?);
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
            "expected 2D length vector `(u, v)` or `[u, v]` (for example `(10, 20)`), got `{raw}`"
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
            "expected 3D length vector `(x, y, z)` or `[x, y, z]` (for example `(0, 0, 0)`), got `{raw}`"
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
            "expected 3D direction vector `(dx, dy, dz)`, `[dx, dy, dz]`, or axis name (`+x`/`-x`/`+y`/`-y`/`+z`/`-z`), got `{raw}`"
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
#[path = "spec_tests.rs"]
mod tests;
