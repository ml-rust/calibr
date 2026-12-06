//! Serializable Persistent Topological Naming (PTN) DTOs and strict history resolver.

use std::collections::BTreeSet;

use cadr::brep::{
    BrepModel, CurveKind, DisambiguationStage, EdgeId, EdgeQuery, EdgeSignature, EntityKind,
    EvolutionHistory, FaceId, FaceQuery, FaceSignature, LocalRole, OriginFeature, PersistentRef,
    ResolveStatus, SurfaceKind, TopoTag, VertexId, VertexQuery, VertexSignature, resolve_edge,
    resolve_edge_in_model, resolve_face, resolve_face_in_model, resolve_vertex,
    resolve_vertex_in_model,
};
use cadr::predicates::{ExactInt, ExactRational};
use serde::{Deserialize, Serialize};

use crate::error::ModelError;

/// Serializable DTO for [`OriginFeature`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct OriginFeatureDto {
    /// Stable feature identifier assigned by the feature DAG.
    pub feature_id: u64,
    /// Zero-based modeling step index within the operation.
    pub step: u32,
}

impl From<OriginFeature> for OriginFeatureDto {
    fn from(value: OriginFeature) -> Self {
        Self {
            feature_id: value.feature_id,
            step: value.step,
        }
    }
}

impl From<OriginFeatureDto> for OriginFeature {
    fn from(value: OriginFeatureDto) -> Self {
        Self {
            feature_id: value.feature_id,
            step: value.step,
        }
    }
}

/// Serializable DTO for [`EntityKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum EntityKindDto {
    /// Topological face entity.
    Face,
    /// Topological edge entity.
    Edge,
    /// Topological vertex entity.
    Vertex,
}

impl From<EntityKind> for EntityKindDto {
    fn from(value: EntityKind) -> Self {
        match value {
            EntityKind::Face => Self::Face,
            EntityKind::Edge => Self::Edge,
            EntityKind::Vertex => Self::Vertex,
        }
    }
}

impl From<EntityKindDto> for EntityKind {
    fn from(value: EntityKindDto) -> Self {
        match value {
            EntityKindDto::Face => Self::Face,
            EntityKindDto::Edge => Self::Edge,
            EntityKindDto::Vertex => Self::Vertex,
        }
    }
}

/// Serializable DTO for [`LocalRole`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum LocalRoleDto {
    /// Start cap entity.
    CapStart {
        /// Zero-based local cap index.
        index: u32,
    },
    /// End cap entity.
    CapEnd {
        /// Zero-based local cap index.
        index: u32,
    },
    /// Lateral boundary entity along a profile.
    Side {
        /// Zero-based profile segment index.
        index: u32,
    },
    /// Primary curved body surface or bulk entity.
    Body {
        /// Zero-based body entity index.
        index: u32,
    },
    /// Periodic surface seam edge or vertex.
    Seam {
        /// Zero-based seam index.
        index: u32,
    },
    /// Singular apex or pole entity.
    Apex {
        /// Zero-based apex index.
        index: u32,
    },
    /// Fillet or chamfer blend entity.
    Blend {
        /// Zero-based blend index.
        index: u32,
    },
    /// Corner patch entity where multiple blends meet.
    Corner {
        /// Zero-based corner index.
        index: u32,
    },
    /// Intersection entity between two operands.
    Intersection {
        /// Operand A slot index.
        a_slot: u32,
        /// Operand B slot index.
        b_slot: u32,
        /// Multi-component branch index.
        branch: u32,
    },
    /// Application-defined semantic role.
    Semantic {
        /// Namespace tag.
        namespace: u16,
        /// Code within `namespace`.
        code: u32,
    },
}

impl From<LocalRole> for LocalRoleDto {
    fn from(value: LocalRole) -> Self {
        match value {
            LocalRole::CapStart { index } => Self::CapStart { index },
            LocalRole::CapEnd { index } => Self::CapEnd { index },
            LocalRole::Side { index } => Self::Side { index },
            LocalRole::Body { index } => Self::Body { index },
            LocalRole::Seam { index } => Self::Seam { index },
            LocalRole::Apex { index } => Self::Apex { index },
            LocalRole::Blend { index } => Self::Blend { index },
            LocalRole::Corner { index } => Self::Corner { index },
            LocalRole::Intersection {
                a_slot,
                b_slot,
                branch,
            } => Self::Intersection {
                a_slot,
                b_slot,
                branch,
            },
            LocalRole::Semantic { namespace, code } => Self::Semantic { namespace, code },
        }
    }
}

impl From<LocalRoleDto> for LocalRole {
    fn from(value: LocalRoleDto) -> Self {
        match value {
            LocalRoleDto::CapStart { index } => Self::CapStart { index },
            LocalRoleDto::CapEnd { index } => Self::CapEnd { index },
            LocalRoleDto::Side { index } => Self::Side { index },
            LocalRoleDto::Body { index } => Self::Body { index },
            LocalRoleDto::Seam { index } => Self::Seam { index },
            LocalRoleDto::Apex { index } => Self::Apex { index },
            LocalRoleDto::Blend { index } => Self::Blend { index },
            LocalRoleDto::Corner { index } => Self::Corner { index },
            LocalRoleDto::Intersection {
                a_slot,
                b_slot,
                branch,
            } => Self::Intersection {
                a_slot,
                b_slot,
                branch,
            },
            LocalRoleDto::Semantic { namespace, code } => Self::Semantic { namespace, code },
        }
    }
}

/// Serializable DTO for [`PersistentRef`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PersistentRefDto {
    /// Originating modeling feature and step.
    pub origin: OriginFeatureDto,
    /// Entity kind (`Face`, `Edge`, or `Vertex`).
    pub kind: EntityKindDto,
    /// Semantic role inside the originating feature.
    pub role: LocalRoleDto,
    /// Split branch index (`0` for root).
    pub split_index: u32,
    /// Deterministic FNV-1a lineage hash.
    pub lineage_hash: u64,
}

impl From<PersistentRef> for PersistentRefDto {
    fn from(value: PersistentRef) -> Self {
        Self {
            origin: value.origin.into(),
            kind: value.kind.into(),
            role: value.role.into(),
            split_index: value.split_index,
            lineage_hash: value.lineage_hash,
        }
    }
}

impl From<PersistentRefDto> for PersistentRef {
    fn from(value: PersistentRefDto) -> Self {
        Self {
            origin: value.origin.into(),
            kind: value.kind.into(),
            role: value.role.into(),
            split_index: value.split_index,
            lineage_hash: value.lineage_hash,
        }
    }
}

/// Serializable DTO for [`TopoTag`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TopoTagDto {
    /// Source operand index (`0` = A, `1` = B).
    pub source: u32,
    /// Raw slot index of the entity.
    pub index: u32,
    /// Slot generation counter.
    pub generation: u32,
}

impl From<TopoTag> for TopoTagDto {
    fn from(value: TopoTag) -> Self {
        Self {
            source: value.source,
            index: value.index,
            generation: value.generation,
        }
    }
}

impl From<TopoTagDto> for TopoTag {
    fn from(value: TopoTagDto) -> Self {
        Self {
            source: value.source,
            index: value.index,
            generation: value.generation,
        }
    }
}

/// Serializable DTO for [`SurfaceKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SurfaceKindDto {
    /// Planar surface.
    Plane,
    /// Cylindrical surface.
    Cylinder,
    /// Conical surface.
    Cone,
    /// Spherical surface.
    Sphere,
    /// Toroidal surface.
    Torus,
    /// NURBS surface.
    Nurbs,
}

impl From<SurfaceKind> for SurfaceKindDto {
    fn from(value: SurfaceKind) -> Self {
        match value {
            SurfaceKind::Plane => Self::Plane,
            SurfaceKind::Cylinder => Self::Cylinder,
            SurfaceKind::Cone => Self::Cone,
            SurfaceKind::Sphere => Self::Sphere,
            SurfaceKind::Torus => Self::Torus,
            SurfaceKind::Nurbs => Self::Nurbs,
        }
    }
}

impl From<SurfaceKindDto> for SurfaceKind {
    fn from(value: SurfaceKindDto) -> Self {
        match value {
            SurfaceKindDto::Plane => Self::Plane,
            SurfaceKindDto::Cylinder => Self::Cylinder,
            SurfaceKindDto::Cone => Self::Cone,
            SurfaceKindDto::Sphere => Self::Sphere,
            SurfaceKindDto::Torus => Self::Torus,
            SurfaceKindDto::Nurbs => Self::Nurbs,
        }
    }
}

/// Serializable DTO for [`CurveKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CurveKindDto {
    /// 3D line.
    Line,
    /// 3D circle.
    Circle,
    /// 3D ellipse.
    Ellipse,
    /// 3D NURBS curve.
    Nurbs,
}

impl From<CurveKind> for CurveKindDto {
    fn from(value: CurveKind) -> Self {
        match value {
            CurveKind::Line => Self::Line,
            CurveKind::Circle => Self::Circle,
            CurveKind::Ellipse => Self::Ellipse,
            CurveKind::Nurbs => Self::Nurbs,
        }
    }
}

impl From<CurveKindDto> for CurveKind {
    fn from(value: CurveKindDto) -> Self {
        match value {
            CurveKindDto::Line => Self::Line,
            CurveKindDto::Circle => Self::Circle,
            CurveKindDto::Ellipse => Self::Ellipse,
            CurveKindDto::Nurbs => Self::Nurbs,
        }
    }
}

/// Serializable DTO for [`FaceSignature`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FaceSignatureDto {
    /// Surface kind classification.
    pub kind: SurfaceKindDto,
    /// Outward unit normal at evaluation origin.
    pub normal: [f64; 3],
    /// Approximate boundary centroid in 3D.
    pub centroid: [f64; 3],
    /// Surface area.
    pub area: f64,
}

impl From<&FaceSignature> for FaceSignatureDto {
    fn from(value: &FaceSignature) -> Self {
        Self {
            kind: value.kind.into(),
            normal: value.normal,
            centroid: value.centroid,
            area: value.area,
        }
    }
}

impl From<FaceSignature> for FaceSignatureDto {
    fn from(value: FaceSignature) -> Self {
        Self::from(&value)
    }
}

impl From<&FaceSignatureDto> for FaceSignature {
    fn from(value: &FaceSignatureDto) -> Self {
        Self {
            kind: value.kind.into(),
            normal: value.normal,
            centroid: value.centroid,
            area: value.area,
        }
    }
}

impl From<FaceSignatureDto> for FaceSignature {
    fn from(value: FaceSignatureDto) -> Self {
        Self::from(&value)
    }
}

/// Serializable DTO for [`EdgeSignature`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdgeSignatureDto {
    /// Curve kind classification.
    pub kind: CurveKindDto,
    /// Topological tags of adjacent faces.
    pub adjacent_faces: BTreeSet<TopoTagDto>,
    /// Semantic persistent references of adjacent faces.
    pub adjacent_face_refs: BTreeSet<PersistentRefDto>,
    /// Canonicalized endpoint coordinates.
    pub endpoints: [[f64; 3]; 2],
    /// Canonicalized unit endpoint tangents.
    pub tangents: [[f64; 3]; 2],
    /// Midpoint coordinates along curve domain.
    pub midpoint: [f64; 3],
    /// Arc length of the edge.
    pub length: f64,
}

impl From<&EdgeSignature> for EdgeSignatureDto {
    fn from(value: &EdgeSignature) -> Self {
        Self {
            kind: value.kind.into(),
            adjacent_faces: convert_set(&value.adjacent_faces),
            adjacent_face_refs: convert_set(&value.adjacent_face_refs),
            endpoints: value.endpoints,
            tangents: value.tangents,
            midpoint: value.midpoint,
            length: value.length,
        }
    }
}

impl From<EdgeSignature> for EdgeSignatureDto {
    fn from(value: EdgeSignature) -> Self {
        Self::from(&value)
    }
}

impl From<&EdgeSignatureDto> for EdgeSignature {
    fn from(value: &EdgeSignatureDto) -> Self {
        Self {
            kind: value.kind.into(),
            adjacent_faces: convert_set(&value.adjacent_faces),
            adjacent_face_refs: convert_set(&value.adjacent_face_refs),
            endpoints: value.endpoints,
            tangents: value.tangents,
            midpoint: value.midpoint,
            length: value.length,
        }
    }
}

impl From<EdgeSignatureDto> for EdgeSignature {
    fn from(value: EdgeSignatureDto) -> Self {
        Self::from(&value)
    }
}

/// Serializable DTO for an arbitrary-precision [`ExactRational`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ExactRationalDto {
    /// Numerator sign (`-1`, `0`, or `1`).
    pub num_sign: i8,
    /// Little-endian magnitude limbs of the numerator.
    pub num_limbs: Vec<u64>,
    /// Little-endian positive magnitude limbs of the denominator.
    pub den_limbs: Vec<u64>,
}

impl From<&ExactRational> for ExactRationalDto {
    fn from(value: &ExactRational) -> Self {
        Self {
            num_sign: value.numerator().signum(),
            num_limbs: value.numerator().limbs().to_vec(),
            den_limbs: value.denominator().limbs().to_vec(),
        }
    }
}

impl TryFrom<&ExactRationalDto> for ExactRational {
    type Error = ModelError;

    fn try_from(value: &ExactRationalDto) -> Result<Self, Self::Error> {
        let num = exact_int_from_parts(value.num_sign, &value.num_limbs)?;
        let den = exact_int_from_parts(1, &value.den_limbs)?;
        Self::new(num, den).map_err(|err| ModelError::PtnError(err.to_string()))
    }
}

fn exact_int_from_parts(sign: i8, limbs: &[u64]) -> Result<ExactInt, ModelError> {
    match sign {
        0 => {
            if !limbs.is_empty() && limbs.iter().any(|&limb| limb != 0) {
                return Err(ModelError::PtnError(
                    "zero-signed ExactInt cannot have non-zero limbs".to_string(),
                ));
            }
            Ok(ExactInt::zero())
        }
        1 | -1 => {
            if limbs.is_empty() {
                return Err(ModelError::PtnError(
                    "non-zero ExactInt requires non-empty limbs".to_string(),
                ));
            }
            let mut acc = ExactInt::zero();
            for (idx, &limb) in limbs.iter().enumerate() {
                if limb != 0 {
                    let shift = idx.checked_mul(64).ok_or_else(|| {
                        ModelError::PtnError("ExactInt limb shift overflow".to_string())
                    })?;
                    acc = acc + ExactInt::from_u64(limb).shl_bits(shift);
                }
            }
            if acc.is_zero() {
                return Err(ModelError::PtnError(
                    "non-zero ExactInt limbs summed to zero".to_string(),
                ));
            }
            if sign < 0 {
                acc = acc.neg();
            }
            Ok(acc)
        }
        other => Err(ModelError::PtnError(format!(
            "invalid ExactInt sign `{other}`"
        ))),
    }
}

/// Serializable DTO for [`VertexSignature`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VertexSignatureDto {
    /// Floating-point 3D vertex coordinates.
    pub position: [f64; 3],
    /// Exact rational 3D coordinates when present.
    pub exact_position: Option<[ExactRationalDto; 3]>,
    /// Topological tags of incident edges.
    pub incident_edges: BTreeSet<TopoTagDto>,
    /// Topological tags of incident faces.
    pub incident_faces: BTreeSet<TopoTagDto>,
    /// Semantic persistent references of incident edges.
    pub incident_edge_refs: BTreeSet<PersistentRefDto>,
    /// Semantic persistent references of incident faces.
    pub incident_face_refs: BTreeSet<PersistentRefDto>,
}

impl From<&VertexSignature> for VertexSignatureDto {
    fn from(value: &VertexSignature) -> Self {
        Self {
            position: value.position,
            exact_position: value.exact_position.as_ref().map(|coords| {
                [
                    ExactRationalDto::from(&coords[0]),
                    ExactRationalDto::from(&coords[1]),
                    ExactRationalDto::from(&coords[2]),
                ]
            }),
            incident_edges: convert_set(&value.incident_edges),
            incident_faces: convert_set(&value.incident_faces),
            incident_edge_refs: convert_set(&value.incident_edge_refs),
            incident_face_refs: convert_set(&value.incident_face_refs),
        }
    }
}

impl From<VertexSignature> for VertexSignatureDto {
    fn from(value: VertexSignature) -> Self {
        Self::from(&value)
    }
}

impl TryFrom<&VertexSignatureDto> for VertexSignature {
    type Error = ModelError;

    fn try_from(value: &VertexSignatureDto) -> Result<Self, Self::Error> {
        let exact_position = match &value.exact_position {
            Some(coords) => Some([
                ExactRational::try_from(&coords[0])?,
                ExactRational::try_from(&coords[1])?,
                ExactRational::try_from(&coords[2])?,
            ]),
            None => None,
        };
        Ok(Self {
            position: value.position,
            exact_position,
            incident_edges: convert_set(&value.incident_edges),
            incident_faces: convert_set(&value.incident_faces),
            incident_edge_refs: convert_set(&value.incident_edge_refs),
            incident_face_refs: convert_set(&value.incident_face_refs),
        })
    }
}

impl TryFrom<VertexSignatureDto> for VertexSignature {
    type Error = ModelError;

    fn try_from(value: VertexSignatureDto) -> Result<Self, Self::Error> {
        Self::try_from(&value)
    }
}

fn convert_set<A: Copy, B: Ord + From<A>>(set: &BTreeSet<A>) -> BTreeSet<B> {
    set.iter().copied().map(B::from).collect()
}

/// Serializable persistent topological anchor tying CST references to kernel PTN queries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntityAnchor {
    /// Target entity kind (`Face`, `Edge`, or `Vertex`).
    pub kind: EntityKindDto,
    /// Optional starting topological tag at step `0`.
    pub source: Option<TopoTagDto>,
    /// Optional semantic provenance reference.
    pub persistent_ref: Option<PersistentRefDto>,
    /// Expected neighboring semantic references for Tier-2 adjacency disambiguation.
    pub expected_adjacency: BTreeSet<PersistentRefDto>,
    /// Expected neighboring topological tags for Tier-2 adjacency disambiguation.
    pub expected_tag_adjacency: BTreeSet<TopoTagDto>,
    /// Optional face signature (valid only when `kind == EntityKindDto::Face`).
    pub face_signature: Option<FaceSignatureDto>,
    /// Optional edge signature (valid only when `kind == EntityKindDto::Edge`).
    pub edge_signature: Option<EdgeSignatureDto>,
    /// Optional vertex signature (valid only when `kind == EntityKindDto::Vertex`).
    pub vertex_signature: Option<VertexSignatureDto>,
    /// Optional per-step source operand identifiers (`step_sources[k]` for step `k`).
    pub step_sources: Vec<u32>,
}

impl EntityAnchor {
    /// Creates an empty [`EntityAnchor`] for `kind`.
    pub fn new(kind: EntityKindDto) -> Self {
        Self {
            kind,
            source: None,
            persistent_ref: None,
            expected_adjacency: BTreeSet::new(),
            expected_tag_adjacency: BTreeSet::new(),
            face_signature: None,
            edge_signature: None,
            vertex_signature: None,
            step_sources: Vec::new(),
        }
    }

    /// Creates an [`EntityAnchor`] seeded from a semantic [`PersistentRef`].
    pub fn from_persistent_ref(pref: PersistentRef) -> Self {
        let mut anchor = Self::new(pref.kind.into());
        anchor.persistent_ref = Some(pref.into());
        anchor
    }
}

impl From<&FaceQuery> for EntityAnchor {
    fn from(query: &FaceQuery) -> Self {
        Self {
            kind: EntityKindDto::Face,
            source: query.source.map(Into::into),
            persistent_ref: query.persistent_ref.map(Into::into),
            expected_adjacency: convert_set(&query.expected_adjacency),
            expected_tag_adjacency: convert_set(&query.expected_tag_adjacency),
            face_signature: query.signature.as_ref().map(Into::into),
            edge_signature: None,
            vertex_signature: None,
            step_sources: query.step_sources.clone(),
        }
    }
}

impl From<FaceQuery> for EntityAnchor {
    fn from(query: FaceQuery) -> Self {
        Self::from(&query)
    }
}

impl TryFrom<&EntityAnchor> for FaceQuery {
    type Error = ModelError;

    fn try_from(anchor: &EntityAnchor) -> Result<Self, Self::Error> {
        if anchor.kind != EntityKindDto::Face
            || anchor.edge_signature.is_some()
            || anchor.vertex_signature.is_some()
        {
            return Err(ModelError::PtnError(
                "entity anchor does not target a face query".to_string(),
            ));
        }
        Ok(Self {
            source: anchor.source.map(Into::into),
            persistent_ref: anchor.persistent_ref.map(Into::into),
            expected_adjacency: convert_set(&anchor.expected_adjacency),
            expected_tag_adjacency: convert_set(&anchor.expected_tag_adjacency),
            signature: anchor.face_signature.as_ref().map(Into::into),
            step_sources: anchor.step_sources.clone(),
        })
    }
}

impl TryFrom<EntityAnchor> for FaceQuery {
    type Error = ModelError;

    fn try_from(anchor: EntityAnchor) -> Result<Self, Self::Error> {
        Self::try_from(&anchor)
    }
}

impl From<&EdgeQuery> for EntityAnchor {
    fn from(query: &EdgeQuery) -> Self {
        Self {
            kind: EntityKindDto::Edge,
            source: query.source.map(Into::into),
            persistent_ref: query.persistent_ref.map(Into::into),
            expected_adjacency: convert_set(&query.expected_adjacency),
            expected_tag_adjacency: convert_set(&query.expected_tag_adjacency),
            face_signature: None,
            edge_signature: query.signature.as_ref().map(Into::into),
            vertex_signature: None,
            step_sources: query.step_sources.clone(),
        }
    }
}

impl From<EdgeQuery> for EntityAnchor {
    fn from(query: EdgeQuery) -> Self {
        Self::from(&query)
    }
}

impl TryFrom<&EntityAnchor> for EdgeQuery {
    type Error = ModelError;

    fn try_from(anchor: &EntityAnchor) -> Result<Self, Self::Error> {
        if anchor.kind != EntityKindDto::Edge
            || anchor.face_signature.is_some()
            || anchor.vertex_signature.is_some()
        {
            return Err(ModelError::PtnError(
                "entity anchor does not target an edge query".to_string(),
            ));
        }
        Ok(Self {
            source: anchor.source.map(Into::into),
            persistent_ref: anchor.persistent_ref.map(Into::into),
            expected_adjacency: convert_set(&anchor.expected_adjacency),
            expected_tag_adjacency: convert_set(&anchor.expected_tag_adjacency),
            signature: anchor.edge_signature.as_ref().map(Into::into),
            step_sources: anchor.step_sources.clone(),
        })
    }
}

impl TryFrom<EntityAnchor> for EdgeQuery {
    type Error = ModelError;

    fn try_from(anchor: EntityAnchor) -> Result<Self, Self::Error> {
        Self::try_from(&anchor)
    }
}

impl From<&VertexQuery> for EntityAnchor {
    fn from(query: &VertexQuery) -> Self {
        Self {
            kind: EntityKindDto::Vertex,
            source: query.source.map(Into::into),
            persistent_ref: query.persistent_ref.map(Into::into),
            expected_adjacency: convert_set(&query.expected_adjacency),
            expected_tag_adjacency: convert_set(&query.expected_tag_adjacency),
            face_signature: None,
            edge_signature: None,
            vertex_signature: query.signature.as_ref().map(Into::into),
            step_sources: query.step_sources.clone(),
        }
    }
}

impl From<VertexQuery> for EntityAnchor {
    fn from(query: VertexQuery) -> Self {
        Self::from(&query)
    }
}

impl TryFrom<&EntityAnchor> for VertexQuery {
    type Error = ModelError;

    fn try_from(anchor: &EntityAnchor) -> Result<Self, Self::Error> {
        if anchor.kind != EntityKindDto::Vertex
            || anchor.face_signature.is_some()
            || anchor.edge_signature.is_some()
        {
            return Err(ModelError::PtnError(
                "entity anchor does not target a vertex query".to_string(),
            ));
        }
        let signature = match &anchor.vertex_signature {
            Some(sig) => Some(VertexSignature::try_from(sig)?),
            None => None,
        };
        Ok(Self {
            source: anchor.source.map(Into::into),
            persistent_ref: anchor.persistent_ref.map(Into::into),
            expected_adjacency: convert_set(&anchor.expected_adjacency),
            expected_tag_adjacency: convert_set(&anchor.expected_tag_adjacency),
            signature,
            step_sources: anchor.step_sources.clone(),
        })
    }
}

impl TryFrom<EntityAnchor> for VertexQuery {
    type Error = ModelError;

    fn try_from(anchor: EntityAnchor) -> Result<Self, Self::Error> {
        Self::try_from(&anchor)
    }
}

/// Serializable DTO for [`DisambiguationStage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DisambiguationStageDto {
    /// Only one compatible candidate survived.
    Unambiguous,
    /// Disambiguated by stronger semantic provenance match.
    SemanticProvenance,
    /// Disambiguated by stronger topological neighbor overlap.
    Adjacency,
    /// Disambiguated by smaller geometric signature distance.
    GeometricSignature,
    /// Selected by deterministic total tie-break ordering.
    DeterministicTieBreak,
}

impl From<DisambiguationStage> for DisambiguationStageDto {
    fn from(value: DisambiguationStage) -> Self {
        match value {
            DisambiguationStage::Unambiguous => Self::Unambiguous,
            DisambiguationStage::SemanticProvenance => Self::SemanticProvenance,
            DisambiguationStage::Adjacency => Self::Adjacency,
            DisambiguationStage::GeometricSignature => Self::GeometricSignature,
            DisambiguationStage::DeterministicTieBreak => Self::DeterministicTieBreak,
        }
    }
}

impl From<DisambiguationStageDto> for DisambiguationStage {
    fn from(value: DisambiguationStageDto) -> Self {
        match value {
            DisambiguationStageDto::Unambiguous => Self::Unambiguous,
            DisambiguationStageDto::SemanticProvenance => Self::SemanticProvenance,
            DisambiguationStageDto::Adjacency => Self::Adjacency,
            DisambiguationStageDto::GeometricSignature => Self::GeometricSignature,
            DisambiguationStageDto::DeterministicTieBreak => Self::DeterministicTieBreak,
        }
    }
}

/// Structured PTN resolution status without silent fallback on deleted or incompatible entities.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PtnResolution<Id> {
    /// Target entity resolved unambiguously or via deterministic disambiguation.
    Resolved {
        /// Resolved live entity handle.
        id: Id,
        /// Disambiguation tier at which `id` won.
        stage: DisambiguationStageDto,
        /// Number of geometrically compatible candidates evaluated at the final step.
        candidates: usize,
    },
    /// All tracked branches of the entity were deleted at step `at_step`.
    Deleted {
        /// Zero-based index into `history` where deletion occurred.
        at_step: usize,
    },
    /// Evolution history was missing, empty, or lacked live tracked targets.
    MissingHistory,
    /// Surviving entities exist, but none passed geometric compatibility checks.
    IncompatibleGeometry,
}

impl<Id> PtnResolution<Id> {
    /// Returns `true` when resolution succeeded with a live handle.
    #[inline]
    pub const fn is_resolved(&self) -> bool {
        matches!(self, Self::Resolved { .. })
    }

    /// Converts a [`PtnResolution`] into a `Result`, returning [`ModelError::PtnError`] for any non-resolved state.
    pub fn into_result(self) -> Result<(Id, DisambiguationStageDto, usize), ModelError> {
        match self {
            Self::Resolved {
                id,
                stage,
                candidates,
            } => Ok((id, stage, candidates)),
            Self::Deleted { at_step } => Err(ModelError::PtnError(format!(
                "referenced entity deleted at history step {at_step}"
            ))),
            Self::MissingHistory => Err(ModelError::PtnError(
                "missing evolution history for referenced entity".to_string(),
            )),
            Self::IncompatibleGeometry => Err(ModelError::PtnError(
                "surviving entities failed geometric compatibility checks".to_string(),
            )),
        }
    }
}

impl<Id> From<ResolveStatus<Id>> for PtnResolution<Id> {
    fn from(status: ResolveStatus<Id>) -> Self {
        match status {
            ResolveStatus::Resolved {
                id,
                stage,
                candidates,
            } => Self::Resolved {
                id,
                stage: stage.into(),
                candidates,
            },
            ResolveStatus::Deleted { at_step } => Self::Deleted { at_step },
            ResolveStatus::MissingHistory => Self::MissingHistory,
            ResolveStatus::IncompatibleGeometry => Self::IncompatibleGeometry,
        }
    }
}

/// Deterministic wrapper over `cadr::brep` PTN chain resolution with strict failure reporting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PtnResolver;

impl PtnResolver {
    /// Creates a new [`PtnResolver`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }

    /// Resolves a [`FaceQuery`] across `history` without checking against a live model.
    pub fn resolve_face(
        &self,
        history: &[EvolutionHistory],
        query: &FaceQuery,
    ) -> PtnResolution<FaceId> {
        resolve_face(history, query).into()
    }

    /// Resolves an [`EdgeQuery`] across `history` without checking against a live model.
    pub fn resolve_edge(
        &self,
        history: &[EvolutionHistory],
        query: &EdgeQuery,
    ) -> PtnResolution<EdgeId> {
        resolve_edge(history, query).into()
    }

    /// Resolves a [`VertexQuery`] across `history` without checking against a live model.
    pub fn resolve_vertex(
        &self,
        history: &[EvolutionHistory],
        query: &VertexQuery,
    ) -> PtnResolution<VertexId> {
        resolve_vertex(history, query).into()
    }

    /// Resolves a [`FaceQuery`] across `history` and validates live topology/signatures in `model`.
    pub fn resolve_face_in_model(
        &self,
        model: &BrepModel,
        history: &[EvolutionHistory],
        query: &FaceQuery,
    ) -> Result<PtnResolution<FaceId>, ModelError> {
        Ok(resolve_face_in_model(model, history, query)?.into())
    }

    /// Resolves an [`EdgeQuery`] across `history` and validates live topology/signatures in `model`.
    pub fn resolve_edge_in_model(
        &self,
        model: &BrepModel,
        history: &[EvolutionHistory],
        query: &EdgeQuery,
    ) -> Result<PtnResolution<EdgeId>, ModelError> {
        Ok(resolve_edge_in_model(model, history, query)?.into())
    }

    /// Resolves a [`VertexQuery`] across `history` and validates live topology/signatures in `model`.
    pub fn resolve_vertex_in_model(
        &self,
        model: &BrepModel,
        history: &[EvolutionHistory],
        query: &VertexQuery,
    ) -> Result<PtnResolution<VertexId>, ModelError> {
        Ok(resolve_vertex_in_model(model, history, query)?.into())
    }

    /// Converts and resolves an [`EntityAnchor`] targeting a face without checking a live model.
    pub fn resolve_face_anchor(
        &self,
        history: &[EvolutionHistory],
        anchor: &EntityAnchor,
    ) -> Result<PtnResolution<FaceId>, ModelError> {
        let query = FaceQuery::try_from(anchor)?;
        Ok(self.resolve_face(history, &query))
    }

    /// Converts and resolves an [`EntityAnchor`] targeting an edge without checking a live model.
    pub fn resolve_edge_anchor(
        &self,
        history: &[EvolutionHistory],
        anchor: &EntityAnchor,
    ) -> Result<PtnResolution<EdgeId>, ModelError> {
        let query = EdgeQuery::try_from(anchor)?;
        Ok(self.resolve_edge(history, &query))
    }

    /// Converts and resolves an [`EntityAnchor`] targeting a vertex without checking a live model.
    pub fn resolve_vertex_anchor(
        &self,
        history: &[EvolutionHistory],
        anchor: &EntityAnchor,
    ) -> Result<PtnResolution<VertexId>, ModelError> {
        let query = VertexQuery::try_from(anchor)?;
        Ok(self.resolve_vertex(history, &query))
    }

    /// Converts and resolves an [`EntityAnchor`] targeting a face in `model`.
    pub fn resolve_face_anchor_in_model(
        &self,
        model: &BrepModel,
        history: &[EvolutionHistory],
        anchor: &EntityAnchor,
    ) -> Result<PtnResolution<FaceId>, ModelError> {
        let query = FaceQuery::try_from(anchor)?;
        self.resolve_face_in_model(model, history, &query)
    }

    /// Converts and resolves an [`EntityAnchor`] targeting an edge in `model`.
    pub fn resolve_edge_anchor_in_model(
        &self,
        model: &BrepModel,
        history: &[EvolutionHistory],
        anchor: &EntityAnchor,
    ) -> Result<PtnResolution<EdgeId>, ModelError> {
        let query = EdgeQuery::try_from(anchor)?;
        self.resolve_edge_in_model(model, history, &query)
    }

    /// Converts and resolves an [`EntityAnchor`] targeting a vertex in `model`.
    pub fn resolve_vertex_anchor_in_model(
        &self,
        model: &BrepModel,
        history: &[EvolutionHistory],
        anchor: &EntityAnchor,
    ) -> Result<PtnResolution<VertexId>, ModelError> {
        let query = VertexQuery::try_from(anchor)?;
        self.resolve_vertex_in_model(model, history, &query)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cadr::brep::{
        EvolutionKind, ExtrudeConfig, FaceEvolution, Profile2d, ProfileLoop2d, extrude_profile,
    };

    #[test]
    fn ptn_dto_round_trip_and_real_brep_resolution() -> Result<(), Box<dyn std::error::Error>> {
        let mut model = BrepModel::new();
        let outer = ProfileLoop2d::polygon(&[[0.0, 0.0], [10.0, 0.0], [10.0, 5.0], [0.0, 5.0]])?;
        let profile = Profile2d::xy(outer, Vec::new())?;
        let origin = OriginFeature::new(1, 0);
        let (_solid, step0_hist) =
            extrude_profile(&mut model, &profile, ExtrudeConfig::new(4.0, false, origin))?;

        let cap_end_ref =
            PersistentRef::root(origin, EntityKind::Face, LocalRole::CapEnd { index: 0 });
        let resolver = PtnResolver::new();

        let query = FaceQuery::from_ref(cap_end_ref);
        let res =
            resolver.resolve_face_in_model(&model, std::slice::from_ref(&step0_hist), &query)?;
        let (cap_face, _, _) = res.into_result()?;
        let cap_sig = FaceSignature::from_model(&model, cap_face)?;
        assert!((cap_sig.normal[2] - 1.0).abs() < 1e-12);

        let anchor =
            EntityAnchor::from(&FaceQuery::from_ref(cap_end_ref).with_signature(cap_sig.clone()));
        let json = serde_json::to_string(&anchor)?;
        let decoded_anchor: EntityAnchor = serde_json::from_str(&json)?;
        let decoded_res = resolver.resolve_face_anchor_in_model(
            &model,
            std::slice::from_ref(&step0_hist),
            &decoded_anchor,
        )?;
        assert!(matches!(decoded_res, PtnResolution::Resolved { id, .. } if id == cap_face));

        let Some((sample_edge, _)) = model.edges.iter().next() else {
            return Err("expected at least one edge".into());
        };
        let edge_sig = EdgeSignature::from_model(&model, 0, sample_edge)?;
        let edge_anchor = EntityAnchor::from(
            &EdgeQuery::new(TopoTag::from_edge(0, sample_edge)).with_signature(edge_sig),
        );
        let edge_json = serde_json::to_string(&edge_anchor)?;
        let edge_decoded: EntityAnchor = serde_json::from_str(&edge_json)?;
        assert_eq!(edge_decoded.kind, EntityKindDto::Edge);

        let exact_vertex = VertexSignature {
            position: [1.5, -2.25, 4.0],
            exact_position: Some([
                ExactRational::from_f64(1.5)?,
                ExactRational::from_f64(-2.25)?,
                ExactRational::from_f64(4.0)?,
            ]),
            incident_edges: BTreeSet::new(),
            incident_faces: BTreeSet::new(),
            incident_edge_refs: BTreeSet::new(),
            incident_face_refs: BTreeSet::new(),
        };
        let v_dto = VertexSignatureDto::from(&exact_vertex);
        let v_round = VertexSignature::try_from(&v_dto)?;
        assert_eq!(v_round, exact_vertex);

        let mut del_hist = EvolutionHistory::new();
        del_hist.push_face(FaceEvolution {
            source: TopoTag::from_face(0, cap_face),
            kind: EvolutionKind::Deleted,
            results: Vec::new(),
            signature: None,
        });
        let deleted_res =
            resolver.resolve_face_in_model(&model, &[step0_hist.clone(), del_hist], &query)?;
        assert_eq!(deleted_res, PtnResolution::Deleted { at_step: 1 });
        assert!(deleted_res.into_result().is_err());

        let wrong_sig = FaceSignature {
            kind: SurfaceKind::Cylinder,
            normal: [0.0, 0.0, 1.0],
            centroid: [0.0, 0.0, 4.0],
            area: 50.0,
        };
        let incompat_query = FaceQuery::from_ref(cap_end_ref).with_signature(wrong_sig);
        let incompat_res =
            resolver.resolve_face_in_model(&model, &[step0_hist], &incompat_query)?;
        assert_eq!(incompat_res, PtnResolution::IncompatibleGeometry);

        let missing_res = resolver.resolve_face(&[], &query);
        assert_eq!(missing_res, PtnResolution::MissingHistory);
        Ok(())
    }
}
