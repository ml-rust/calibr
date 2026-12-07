//! ISO 10303-242 (STEP AP242) semantic GD&T Product Manufacturing Information (PMI) export.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{BrepModel, EvolutionHistory, FaceId, FaceSignature, SolidId, TopoTag};
use calibr_model::{EntityAnchor, EntityKindDto, PtnResolution, PtnResolver};
use calibr_step::{
    P21Entity, P21File, P21Record, P21Value, StepExportConfig, StepImportConfig, StepImportResult,
    StepProtocol, export_solid_step, parse_p21, write_p21,
};
use serde::{Deserialize, Serialize};

use crate::error::IoError;

/// ISO 10303-242 geometric tolerance entity kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PmiToleranceKind {
    /// Planar form control (`FLATNESS_TOLERANCE`).
    Flatness,
    /// Line form control (`STRAIGHTNESS_TOLERANCE`).
    Straightness,
    /// Cross-sectional roundness (`ROUNDNESS_TOLERANCE`).
    Circularity,
    /// Cylindrical form control (`CYLINDRICITY_TOLERANCE`).
    Cylindricity,
    /// Orientation perpendicularity (`PERPENDICULARITY_TOLERANCE`).
    Perpendicularity,
    /// Orientation parallelism (`PARALLELISM_TOLERANCE`).
    Parallelism,
    /// Orientation angularity (`ANGULARITY_TOLERANCE`).
    Angularity,
    /// Coaxial concentricity (`CONCENTRICITY_TOLERANCE`).
    Concentricity,
    /// True position location (`POSITION_TOLERANCE`).
    Position,
    /// 3D surface profile (`SURFACE_PROFILE_TOLERANCE`).
    SurfaceProfile,
    /// Composite circular runout (`CIRCULAR_RUNOUT_TOLERANCE`).
    CircularRunout,
    /// Composite total runout (`TOTAL_RUNOUT_TOLERANCE`).
    TotalRunout,
}

impl PmiToleranceKind {
    /// Returns the uppercase ISO 10303-242 Part-21 entity keyword for this tolerance kind.
    #[inline]
    #[must_use]
    pub const fn step_entity_name(self) -> &'static str {
        match self {
            Self::Flatness => "FLATNESS_TOLERANCE",
            Self::Straightness => "STRAIGHTNESS_TOLERANCE",
            Self::Circularity => "ROUNDNESS_TOLERANCE",
            Self::Cylindricity => "CYLINDRICITY_TOLERANCE",
            Self::Perpendicularity => "PERPENDICULARITY_TOLERANCE",
            Self::Parallelism => "PARALLELISM_TOLERANCE",
            Self::Angularity => "ANGULARITY_TOLERANCE",
            Self::Concentricity => "CONCENTRICITY_TOLERANCE",
            Self::Position => "POSITION_TOLERANCE",
            Self::SurfaceProfile => "SURFACE_PROFILE_TOLERANCE",
            Self::CircularRunout => "CIRCULAR_RUNOUT_TOLERANCE",
            Self::TotalRunout => "TOTAL_RUNOUT_TOLERANCE",
        }
    }
}

/// Material condition modifier for AP242 tolerance zones and datum reference compartments.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum PmiMaterialModifier {
    /// Regardless of Feature Size (no material modifier).
    #[default]
    Rfs,
    /// Maximum Material Requirement (`MAXIMUM_MATERIAL_REQUIREMENT`).
    Mmc,
    /// Least Material Requirement (`LEAST_MATERIAL_REQUIREMENT`).
    Lmc,
}

impl PmiMaterialModifier {
    /// Returns the ISO 10303-242 modifier enum keyword, or `None` for RFS.
    #[inline]
    #[must_use]
    pub const fn step_modifier_enum(self) -> Option<&'static str> {
        match self {
            Self::Rfs => None,
            Self::Mmc => Some("MAXIMUM_MATERIAL_REQUIREMENT"),
            Self::Lmc => Some("LEAST_MATERIAL_REQUIREMENT"),
        }
    }
}

/// Ordered datum reference entry inside a [`PmiTolerance`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PmiDatumRef {
    /// Datum identifier label such as `"A"`, `"B"`, or `"C"`.
    pub label: String,
    /// Optional material condition modifier applied to this datum compartment.
    #[serde(default)]
    pub modifier: PmiMaterialModifier,
}

impl PmiDatumRef {
    /// Constructs a plain [`PmiDatumRef`] with RFS material condition.
    #[must_use]
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            modifier: PmiMaterialModifier::Rfs,
        }
    }

    /// Attaches a [`PmiMaterialModifier`] to this datum reference.
    #[must_use]
    pub const fn with_modifier(mut self, modifier: PmiMaterialModifier) -> Self {
        self.modifier = modifier;
        self
    }
}

/// Target face reference for a STEP AP242 PMI datum or geometric tolerance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PmiFaceTarget {
    /// Direct zero-based index into the solid's exported `ADVANCED_FACE` list.
    FaceIndex(usize),
    /// Persistent topological anchor resolved deterministically against the exported solid faces.
    Anchor(Box<EntityAnchor>),
}

impl PmiFaceTarget {
    /// Constructs a [`PmiFaceTarget::FaceIndex`] from a zero-based exported face index.
    #[inline]
    #[must_use]
    pub const fn face_index(index: usize) -> Self {
        Self::FaceIndex(index)
    }

    /// Constructs a [`PmiFaceTarget::Anchor`] from a persistent [`EntityAnchor`].
    #[inline]
    #[must_use]
    pub fn anchor(anchor: EntityAnchor) -> Self {
        Self::Anchor(Box::new(anchor))
    }
}

impl From<usize> for PmiFaceTarget {
    #[inline]
    fn from(index: usize) -> Self {
        Self::FaceIndex(index)
    }
}

impl From<EntityAnchor> for PmiFaceTarget {
    #[inline]
    fn from(anchor: EntityAnchor) -> Self {
        Self::Anchor(Box::new(anchor))
    }
}

/// Semantic datum feature bound to one or more `ADVANCED_FACE` targets of the exported solid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PmiDatum {
    /// Datum label such as `"A"`, `"B"`, or `"C"`.
    pub label: String,
    /// Optional engineering description for the datum feature.
    #[serde(default)]
    pub description: String,
    /// Zero-based indices into the solid's exported `ADVANCED_FACE` list.
    #[serde(default)]
    pub face_indices: Vec<usize>,
    /// Typed face targets supporting direct indices or persistent [`EntityAnchor`] references.
    #[serde(default)]
    pub face_targets: Vec<PmiFaceTarget>,
}

/// Semantic GD&T geometric tolerance bound to one or more `ADVANCED_FACE` targets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PmiTolerance {
    /// Human-readable tolerance identifier (for example `"POS_HOLE_1"`).
    pub name: String,
    /// Optional engineering note or callout description.
    #[serde(default)]
    pub description: String,
    /// Geometric tolerance characteristic kind.
    pub kind: PmiToleranceKind,
    /// Tolerance zone magnitude in millimetres (`> 0`).
    pub value_mm: f64,
    /// Whether the tolerance zone is cylindrical (`Ø`).
    #[serde(default)]
    pub diameter_zone: bool,
    /// Material condition modifier applied to the tolerance zone.
    #[serde(default)]
    pub modifier: PmiMaterialModifier,
    /// Ordered primary, secondary, and tertiary datum references (`0..=3`).
    #[serde(default)]
    pub datum_refs: Vec<PmiDatumRef>,
    /// Zero-based indices into the solid's exported `ADVANCED_FACE` list.
    #[serde(default)]
    pub face_indices: Vec<usize>,
    /// Typed face targets supporting direct indices or persistent [`EntityAnchor`] references.
    #[serde(default)]
    pub face_targets: Vec<PmiFaceTarget>,
}

/// Complete collection of STEP AP242 semantic datums and geometric tolerances for a solid.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct PmiAnnotationSet {
    /// Semantic datum features (`DATUM_FEATURE` + `DATUM`).
    #[serde(default)]
    pub datums: Vec<PmiDatum>,
    /// Semantic geometric tolerances (`FLATNESS_TOLERANCE`, `POSITION_TOLERANCE`, etc.).
    #[serde(default)]
    pub tolerances: Vec<PmiTolerance>,
}

/// Imports an ISO 10303-21 STEP AP214/AP242 string via `calibr-step`.
pub fn import_step(step_text: &str, cfg: &StepImportConfig) -> Result<StepImportResult, IoError> {
    Ok(calibr_step::import_step(step_text, cfg)?)
}

/// Exports `solid` from `model` as an ISO 10303-242 (STEP AP242) Part-21 string with full
/// semantic GD&T PMI entities (`DATUM_FEATURE`, `DATUM`, `DATUM_SYSTEM`,
/// `DATUM_REFERENCE_COMPARTMENT`, `LENGTH_MEASURE_WITH_UNIT`, `SHAPE_ASPECT`,
/// `GEOMETRIC_ITEM_SPECIFIC_USAGE`, and typed geometric tolerances) linked to the exported
/// `MANIFOLD_SOLID_BREP` `ADVANCED_FACE` IDs.
pub fn export_step_with_pmi(
    model: &BrepModel,
    solid: SolidId,
    cfg: &StepExportConfig,
    pmi: &PmiAnnotationSet,
) -> Result<String, IoError> {
    export_step_with_pmi_anchors(model, solid, &[], cfg, pmi)
}

/// Exports `solid` from `model` as an ISO 10303-242 (STEP AP242) Part-21 string with full
/// semantic GD&T PMI entities, resolving any [`PmiFaceTarget::Anchor`] references via PTN
/// `history` and deterministic topological/geometric matching against the solid's exported
/// `ADVANCED_FACE` entities.
pub fn export_step_with_pmi_anchors(
    model: &BrepModel,
    solid: SolidId,
    history: &[EvolutionHistory],
    cfg: &StepExportConfig,
    pmi: &PmiAnnotationSet,
) -> Result<String, IoError> {
    let mut ap242_cfg = cfg.clone();
    ap242_cfg.protocol = StepProtocol::Ap242;
    ap242_cfg.pmi_annotations.clear();

    let base_step = export_solid_step(model, solid, &ap242_cfg)?;
    let mut p21 = parse_p21(&base_step)?;

    let ctx = locate_step_context(&p21)?;
    let solid_faces = collect_solid_faces(model, solid)?;
    if solid_faces.len() != ctx.advanced_face_ids.len() {
        return Err(IoError::InvalidInput(format!(
            "solid has {} faces, but exported STEP contains {} ADVANCED_FACE entities",
            solid_faces.len(),
            ctx.advanced_face_ids.len()
        )));
    }
    let face_id_to_index: BTreeMap<FaceId, usize> = solid_faces
        .iter()
        .copied()
        .enumerate()
        .map(|(idx, fid)| (fid, idx))
        .collect();

    validate_pmi_set(pmi, ctx.advanced_face_ids.len())?;

    let mut resolved_datum_faces: Vec<Vec<usize>> = Vec::with_capacity(pmi.datums.len());
    for datum in &pmi.datums {
        resolved_datum_faces.push(resolve_target_indices(
            &format!("PMI datum '{}'", datum.label),
            &datum.face_indices,
            &datum.face_targets,
            model,
            history,
            &solid_faces,
            &face_id_to_index,
        )?);
    }

    let mut resolved_tol_faces: Vec<Vec<usize>> = Vec::with_capacity(pmi.tolerances.len());
    for tol in &pmi.tolerances {
        resolved_tol_faces.push(resolve_target_indices(
            &format!("PMI tolerance '{}'", tol.name),
            &tol.face_indices,
            &tol.face_targets,
            model,
            history,
            &solid_faces,
            &face_id_to_index,
        )?);
    }

    let mut next_id = p21
        .entities
        .keys()
        .next_back()
        .copied()
        .unwrap_or(0)
        .saturating_add(1);
    let unit_scale = ap242_cfg.unit.from_mm_scale();

    let mut datum_ids: BTreeMap<String, u64> = BTreeMap::new();
    for (datum, face_indices) in pmi.datums.iter().zip(resolved_datum_faces.iter()) {
        let label = datum.label.trim().to_string();
        let df_id = push_simple(
            &mut p21,
            &mut next_id,
            "DATUM_FEATURE",
            vec![
                P21Value::String(label.clone()),
                P21Value::String(datum.description.clone()),
                P21Value::EntityRef(ctx.pds_id),
                P21Value::Enum("T".to_string()),
            ],
        );

        for &face_idx in face_indices {
            let face_step_id = ctx.advanced_face_ids[face_idx];
            push_simple(
                &mut p21,
                &mut next_id,
                "GEOMETRIC_ITEM_SPECIFIC_USAGE",
                vec![
                    P21Value::String(format!("DATUM_{label}_FACE_{face_idx}")),
                    P21Value::String(datum.description.clone()),
                    P21Value::EntityRef(df_id),
                    P21Value::EntityRef(ctx.shape_rep_id),
                    P21Value::EntityRef(face_step_id),
                ],
            );
        }

        let datum_id = push_simple(
            &mut p21,
            &mut next_id,
            "DATUM",
            vec![
                P21Value::String(label.clone()),
                P21Value::String(datum.description.clone()),
                P21Value::EntityRef(ctx.pds_id),
                P21Value::Enum("T".to_string()),
                P21Value::String(label.clone()),
            ],
        );
        push_simple(
            &mut p21,
            &mut next_id,
            "SHAPE_ASPECT_RELATIONSHIP",
            vec![
                P21Value::String("datum_feature_to_datum".to_string()),
                P21Value::String(String::new()),
                P21Value::EntityRef(df_id),
                P21Value::EntityRef(datum_id),
            ],
        );
        datum_ids.entry(label).or_insert(datum_id);
    }

    for (tol, face_indices) in pmi.tolerances.iter().zip(resolved_tol_faces.iter()) {
        let mwu_id = push_simple(
            &mut p21,
            &mut next_id,
            "LENGTH_MEASURE_WITH_UNIT",
            vec![
                P21Value::Typed {
                    name: "LENGTH_MEASURE".to_string(),
                    args: vec![P21Value::Real(tol.value_mm * unit_scale)],
                },
                P21Value::EntityRef(ctx.len_unit_id),
            ],
        );

        let sa_id = push_simple(
            &mut p21,
            &mut next_id,
            "SHAPE_ASPECT",
            vec![
                P21Value::String(tol.name.clone()),
                P21Value::String(tol.description.clone()),
                P21Value::EntityRef(ctx.pds_id),
                P21Value::Enum("T".to_string()),
            ],
        );

        for &face_idx in face_indices {
            let face_step_id = ctx.advanced_face_ids[face_idx];
            push_simple(
                &mut p21,
                &mut next_id,
                "GEOMETRIC_ITEM_SPECIFIC_USAGE",
                vec![
                    P21Value::String(format!("{}_FACE_{face_idx}", tol.name)),
                    P21Value::String(tol.description.clone()),
                    P21Value::EntityRef(sa_id),
                    P21Value::EntityRef(ctx.shape_rep_id),
                    P21Value::EntityRef(face_step_id),
                ],
            );
        }

        let entity_name = tol.kind.step_entity_name();
        let has_modifier = tol.modifier.step_modifier_enum().is_some();

        if tol.datum_refs.is_empty() && !has_modifier {
            push_simple(
                &mut p21,
                &mut next_id,
                entity_name,
                vec![
                    P21Value::String(tol.name.clone()),
                    P21Value::String(tol.description.clone()),
                    P21Value::EntityRef(mwu_id),
                    P21Value::EntityRef(sa_id),
                ],
            );
        } else {
            let mut records = vec![
                P21Record {
                    name: "GEOMETRIC_TOLERANCE".to_string(),
                    args: vec![
                        P21Value::String(tol.name.clone()),
                        P21Value::String(tol.description.clone()),
                        P21Value::EntityRef(mwu_id),
                        P21Value::EntityRef(sa_id),
                    ],
                },
                P21Record {
                    name: entity_name.to_string(),
                    args: Vec::new(),
                },
            ];

            if !tol.datum_refs.is_empty() {
                let mut comp_refs = Vec::with_capacity(tol.datum_refs.len());
                let mut sys_labels = Vec::with_capacity(tol.datum_refs.len());
                for dref in &tol.datum_refs {
                    let lbl = dref.label.trim().to_string();
                    let datum_id = if let Some(&existing) = datum_ids.get(&lbl) {
                        existing
                    } else {
                        let created = push_simple(
                            &mut p21,
                            &mut next_id,
                            "DATUM",
                            vec![
                                P21Value::String(lbl.clone()),
                                P21Value::String(String::new()),
                                P21Value::EntityRef(ctx.pds_id),
                                P21Value::Enum("T".to_string()),
                                P21Value::String(lbl.clone()),
                            ],
                        );
                        datum_ids.insert(lbl.clone(), created);
                        created
                    };

                    let mod_list = match dref.modifier.step_modifier_enum() {
                        Some(m) => vec![P21Value::Enum(m.to_string())],
                        None => Vec::new(),
                    };
                    let comp_id = push_simple(
                        &mut p21,
                        &mut next_id,
                        "DATUM_REFERENCE_COMPARTMENT",
                        vec![
                            P21Value::String(lbl.clone()),
                            P21Value::String(String::new()),
                            P21Value::EntityRef(ctx.pds_id),
                            P21Value::Enum("T".to_string()),
                            P21Value::EntityRef(datum_id),
                            P21Value::List(mod_list),
                        ],
                    );
                    comp_refs.push(P21Value::EntityRef(comp_id));
                    sys_labels.push(lbl);
                }

                let ds_id = push_simple(
                    &mut p21,
                    &mut next_id,
                    "DATUM_SYSTEM",
                    vec![
                        P21Value::String(sys_labels.join("-")),
                        P21Value::String(String::new()),
                        P21Value::EntityRef(ctx.pds_id),
                        P21Value::Enum("T".to_string()),
                        P21Value::List(comp_refs),
                    ],
                );

                records.push(P21Record {
                    name: "GEOMETRIC_TOLERANCE_WITH_DATUM_REFERENCE".to_string(),
                    args: vec![P21Value::List(vec![P21Value::EntityRef(ds_id)])],
                });
            }

            if let Some(mod_kw) = tol.modifier.step_modifier_enum() {
                records.push(P21Record {
                    name: "MODIFIED_GEOMETRIC_TOLERANCE".to_string(),
                    args: vec![P21Value::Enum(mod_kw.to_string())],
                });
            }

            push_complex(&mut p21, &mut next_id, records);
        }
    }

    Ok(write_p21(&p21))
}

struct StepBaseContext {
    pds_id: u64,
    len_unit_id: u64,
    shape_rep_id: u64,
    advanced_face_ids: Vec<u64>,
}

fn locate_step_context(p21: &P21File) -> Result<StepBaseContext, IoError> {
    let mut pds_id = None;
    let mut len_unit_id = None;
    let mut shape_rep_id = None;
    let mut advanced_face_ids = Vec::new();

    for (&id, ent) in &p21.entities {
        if pds_id.is_none() && ent.find_record("PRODUCT_DEFINITION_SHAPE").is_some() {
            pds_id = Some(id);
        }
        if len_unit_id.is_none() && ent.find_record("LENGTH_UNIT").is_some() {
            len_unit_id = Some(id);
        }
        if shape_rep_id.is_none()
            && (ent
                .find_record("ADVANCED_BREP_SHAPE_REPRESENTATION")
                .is_some()
                || ent.find_record("SHAPE_REPRESENTATION").is_some())
        {
            shape_rep_id = Some(id);
        }
        if ent.find_record("ADVANCED_FACE").is_some() {
            advanced_face_ids.push(id);
        }
    }

    let pds_id = pds_id.ok_or_else(|| {
        IoError::InvalidInput("exported STEP missing PRODUCT_DEFINITION_SHAPE".to_string())
    })?;
    let len_unit_id = len_unit_id
        .ok_or_else(|| IoError::InvalidInput("exported STEP missing LENGTH_UNIT".to_string()))?;
    let shape_rep_id = shape_rep_id.ok_or_else(|| {
        IoError::InvalidInput("exported STEP missing SHAPE_REPRESENTATION".to_string())
    })?;

    Ok(StepBaseContext {
        pds_id,
        len_unit_id,
        shape_rep_id,
        advanced_face_ids,
    })
}

fn validate_pmi_set(pmi: &PmiAnnotationSet, face_count: usize) -> Result<(), IoError> {
    for datum in &pmi.datums {
        if datum.label.trim().is_empty() {
            return Err(IoError::InvalidInput(
                "PMI datum label must not be empty".to_string(),
            ));
        }
        for &idx in &datum.face_indices {
            if idx >= face_count {
                return Err(IoError::InvalidInput(format!(
                    "PMI datum '{}' references face index {idx}, but solid has {face_count} faces",
                    datum.label
                )));
            }
        }
    }

    for tol in &pmi.tolerances {
        if tol.name.trim().is_empty() {
            return Err(IoError::InvalidInput(
                "PMI tolerance name must not be empty".to_string(),
            ));
        }
        if !tol.value_mm.is_finite() || tol.value_mm <= 0.0 {
            return Err(IoError::InvalidInput(format!(
                "PMI tolerance '{}' value_mm must be finite and positive, got {}",
                tol.name, tol.value_mm
            )));
        }
        if tol.datum_refs.len() > 3 {
            return Err(IoError::InvalidInput(format!(
                "PMI tolerance '{}' accepts at most 3 datum references, got {}",
                tol.name,
                tol.datum_refs.len()
            )));
        }
        for dref in &tol.datum_refs {
            if dref.label.trim().is_empty() {
                return Err(IoError::InvalidInput(format!(
                    "PMI tolerance '{}' contains an empty datum reference label",
                    tol.name
                )));
            }
        }
        for &idx in &tol.face_indices {
            if idx >= face_count {
                return Err(IoError::InvalidInput(format!(
                    "PMI tolerance '{}' references face index {idx}, but solid has {face_count} faces",
                    tol.name
                )));
            }
        }
    }
    Ok(())
}

fn collect_solid_faces(model: &BrepModel, solid_id: SolidId) -> Result<Vec<FaceId>, IoError> {
    let solid = model.solids.get(solid_id).ok_or_else(|| {
        IoError::InvalidInput(format!("solid {solid_id:?} does not exist in BrepModel"))
    })?;
    let mut faces = Vec::new();
    let outer = model.shells.get(solid.outer_shell).ok_or_else(|| {
        IoError::InvalidInput(format!("missing outer shell {:?}", solid.outer_shell))
    })?;
    faces.extend_from_slice(&outer.faces);
    for &void_sh in &solid.inner_shells {
        let sh = model
            .shells
            .get(void_sh)
            .ok_or_else(|| IoError::InvalidInput(format!("missing inner shell {void_sh:?}")))?;
        faces.extend_from_slice(&sh.faces);
    }
    Ok(faces)
}

fn resolve_target_indices(
    owner_label: &str,
    face_indices: &[usize],
    face_targets: &[PmiFaceTarget],
    model: &BrepModel,
    history: &[EvolutionHistory],
    solid_faces: &[FaceId],
    face_id_to_index: &BTreeMap<FaceId, usize>,
) -> Result<Vec<usize>, IoError> {
    let face_count = solid_faces.len();
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(face_indices.len() + face_targets.len());

    for &idx in face_indices {
        if idx >= face_count {
            return Err(IoError::InvalidInput(format!(
                "{owner_label} references face index {idx}, but solid has {face_count} faces"
            )));
        }
        if seen.insert(idx) {
            out.push(idx);
        }
    }

    for target in face_targets {
        let idx = match target {
            PmiFaceTarget::FaceIndex(idx) => {
                if *idx >= face_count {
                    return Err(IoError::InvalidInput(format!(
                        "{owner_label} references face index {idx}, but solid has {face_count} faces"
                    )));
                }
                *idx
            }
            PmiFaceTarget::Anchor(anchor) => resolve_face_anchor_index(
                owner_label,
                anchor,
                model,
                history,
                solid_faces,
                face_id_to_index,
            )?,
        };
        if seen.insert(idx) {
            out.push(idx);
        }
    }

    Ok(out)
}

fn resolve_face_anchor_index(
    owner_label: &str,
    anchor: &EntityAnchor,
    model: &BrepModel,
    history: &[EvolutionHistory],
    solid_faces: &[FaceId],
    face_id_to_index: &BTreeMap<FaceId, usize>,
) -> Result<usize, IoError> {
    if anchor.kind != EntityKindDto::Face {
        return Err(IoError::InvalidInput(format!(
            "{owner_label} anchor must target a Face entity, got {:?}",
            anchor.kind
        )));
    }

    if !history.is_empty() {
        let res = PtnResolver::new()
            .resolve_face_anchor_in_model(model, history, anchor)
            .map_err(|e| {
                IoError::InvalidInput(format!("{owner_label} failed to resolve face anchor: {e}"))
            })?;
        match res {
            PtnResolution::Resolved { id, .. } => {
                return face_id_to_index.get(&id).copied().ok_or_else(|| {
                    IoError::InvalidInput(format!(
                        "{owner_label} anchor resolved to face {id:?}, which does not belong to the exported solid"
                    ))
                });
            }
            PtnResolution::Deleted { at_step } => {
                return Err(IoError::InvalidInput(format!(
                    "{owner_label} face anchor was deleted at history step {at_step}"
                )));
            }
            PtnResolution::IncompatibleGeometry => {
                return Err(IoError::InvalidInput(format!(
                    "{owner_label} face anchor failed geometric compatibility check"
                )));
            }
            PtnResolution::MissingHistory => {}
        }
    }

    if let Some(tag_dto) = anchor.source {
        let target_tag: TopoTag = tag_dto.into();
        for (idx, &fid) in solid_faces.iter().enumerate() {
            if TopoTag::from_face(target_tag.source, fid) == target_tag {
                if let Some(ref sig_dto) = anchor.face_signature {
                    let expected: FaceSignature = sig_dto.into();
                    let actual = FaceSignature::from_model(model, fid)?;
                    if actual.kind != expected.kind {
                        return Err(IoError::InvalidInput(format!(
                            "{owner_label} face anchor TopoTag matched face index {idx}, but surface kind {:?} != expected {:?}",
                            actual.kind, expected.kind
                        )));
                    }
                }
                return Ok(idx);
            }
        }
    }

    if let Some(ref sig_dto) = anchor.face_signature {
        let expected: FaceSignature = sig_dto.into();
        let mut best: Option<(f64, usize)> = None;
        for (idx, &fid) in solid_faces.iter().enumerate() {
            let actual = FaceSignature::from_model(model, fid)?;
            if actual.kind != expected.kind {
                continue;
            }
            let normal_dot = actual.normal[0] * expected.normal[0]
                + actual.normal[1] * expected.normal[1]
                + actual.normal[2] * expected.normal[2];
            if normal_dot < 0.95 {
                continue;
            }
            let dx = actual.centroid[0] - expected.centroid[0];
            let dy = actual.centroid[1] - expected.centroid[1];
            let dz = actual.centroid[2] - expected.centroid[2];
            let centroid_dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if centroid_dist > 1e-2 {
                continue;
            }
            let area_tol = (expected.area.abs() * 0.05).max(1e-3);
            let area_diff = (actual.area - expected.area).abs();
            if area_diff > area_tol {
                continue;
            }
            let score = (1.0 - normal_dot) * 100.0 + centroid_dist + area_diff * 0.01;
            let is_better = match best {
                None => true,
                Some((best_score, best_idx)) => match score.total_cmp(&best_score) {
                    std::cmp::Ordering::Less => true,
                    std::cmp::Ordering::Equal => idx < best_idx,
                    std::cmp::Ordering::Greater => false,
                },
            };
            if is_better {
                best = Some((score, idx));
            }
        }
        if let Some((_, best_idx)) = best {
            return Ok(best_idx);
        }
    }

    Err(IoError::InvalidInput(format!(
        "{owner_label} face anchor could not be resolved against exported solid faces"
    )))
}

fn push_simple(p21: &mut P21File, next_id: &mut u64, name: &str, args: Vec<P21Value>) -> u64 {
    let id = *next_id;
    *next_id = next_id.saturating_add(1);
    p21.entities.insert(
        id,
        P21Entity::Simple(P21Record {
            name: name.to_string(),
            args,
        }),
    );
    id
}

fn push_complex(p21: &mut P21File, next_id: &mut u64, records: Vec<P21Record>) -> u64 {
    let id = *next_id;
    *next_id = next_id.saturating_add(1);
    p21.entities.insert(id, P21Entity::Complex(records));
    id
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use cadr::brep::{
        BrepModel, ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d, extrude_profile,
    };
    use calibr_step::{StepImportConfig, StepPmiKind};

    use super::*;

    fn collect_refs(val: &P21Value, out: &mut BTreeSet<u64>) {
        match val {
            P21Value::EntityRef(id) => {
                out.insert(*id);
            }
            P21Value::List(items) => {
                for item in items {
                    collect_refs(item, out);
                }
            }
            P21Value::Typed { args, .. } => {
                for arg in args {
                    collect_refs(arg, out);
                }
            }
            _ => {}
        }
    }

    #[test]
    fn exports_ap242_step_with_balanced_pmi_entities_linked_to_faces_and_roundtrips()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut model = BrepModel::new();
        let profile = Profile2d::xy(
            ProfileLoop2d::polygon(&[[0.0, 0.0], [20.0, 0.0], [20.0, 15.0], [0.0, 15.0]])?,
            vec![],
        )?;
        let (solid, _) = extrude_profile(
            &mut model,
            &profile,
            ExtrudeConfig::new(10.0, false, OriginFeature::new(1, 0)),
        )?;

        let pmi = PmiAnnotationSet {
            datums: vec![
                PmiDatum {
                    label: "A".to_string(),
                    description: "Bottom mounting plane".to_string(),
                    face_indices: vec![0],
                    face_targets: Vec::new(),
                },
                PmiDatum {
                    label: "B".to_string(),
                    description: "Front reference wall".to_string(),
                    face_indices: vec![2],
                    face_targets: Vec::new(),
                },
                PmiDatum {
                    label: "C".to_string(),
                    description: "Side stop plane".to_string(),
                    face_indices: vec![3],
                    face_targets: Vec::new(),
                },
            ],
            tolerances: vec![
                PmiTolerance {
                    name: "FLAT_TOP".to_string(),
                    description: "Top face flatness".to_string(),
                    kind: PmiToleranceKind::Flatness,
                    value_mm: 0.02,
                    diameter_zone: false,
                    modifier: PmiMaterialModifier::Rfs,
                    datum_refs: Vec::new(),
                    face_indices: vec![1],
                    face_targets: Vec::new(),
                },
                PmiTolerance {
                    name: "POS_BOSS".to_string(),
                    description: "True position to A|B|C".to_string(),
                    kind: PmiToleranceKind::Position,
                    value_mm: 0.05,
                    diameter_zone: true,
                    modifier: PmiMaterialModifier::Mmc,
                    datum_refs: vec![
                        PmiDatumRef::new("A"),
                        PmiDatumRef::new("B").with_modifier(PmiMaterialModifier::Mmc),
                        PmiDatumRef::new("C"),
                    ],
                    face_indices: vec![4],
                    face_targets: Vec::new(),
                },
                PmiTolerance {
                    name: "PERP_WALL".to_string(),
                    description: "Side perpendicularity to A".to_string(),
                    kind: PmiToleranceKind::Perpendicularity,
                    value_mm: 0.03,
                    diameter_zone: false,
                    modifier: PmiMaterialModifier::Rfs,
                    datum_refs: vec![PmiDatumRef::new("A")],
                    face_indices: vec![2],
                    face_targets: Vec::new(),
                },
                PmiTolerance {
                    name: "PAR_TOP".to_string(),
                    description: "Top parallelism to A".to_string(),
                    kind: PmiToleranceKind::Parallelism,
                    value_mm: 0.04,
                    diameter_zone: false,
                    modifier: PmiMaterialModifier::Rfs,
                    datum_refs: vec![PmiDatumRef::new("A")],
                    face_indices: vec![1],
                    face_targets: Vec::new(),
                },
                PmiTolerance {
                    name: "PROF_SURF".to_string(),
                    description: "Profile of surface".to_string(),
                    kind: PmiToleranceKind::SurfaceProfile,
                    value_mm: 0.1,
                    diameter_zone: false,
                    modifier: PmiMaterialModifier::Rfs,
                    datum_refs: vec![PmiDatumRef::new("A"), PmiDatumRef::new("B")],
                    face_indices: vec![5],
                    face_targets: Vec::new(),
                },
                PmiTolerance {
                    name: "CONC_AXIS".to_string(),
                    description: "Concentricity to A".to_string(),
                    kind: PmiToleranceKind::Concentricity,
                    value_mm: 0.025,
                    diameter_zone: true,
                    modifier: PmiMaterialModifier::Rfs,
                    datum_refs: vec![PmiDatumRef::new("A")],
                    face_indices: vec![3],
                    face_targets: Vec::new(),
                },
                PmiTolerance {
                    name: "RUNOUT_CIRC".to_string(),
                    description: "Circular runout to A".to_string(),
                    kind: PmiToleranceKind::CircularRunout,
                    value_mm: 0.015,
                    diameter_zone: false,
                    modifier: PmiMaterialModifier::Rfs,
                    datum_refs: vec![PmiDatumRef::new("A")],
                    face_indices: vec![4],
                    face_targets: Vec::new(),
                },
            ],
        };

        let cfg = StepExportConfig::default();
        let step_text = export_step_with_pmi(&model, solid, &cfg, &pmi)?;

        assert!(step_text.contains("AP242_MANAGED_MODEL_BASED_3D_ENGINEERING"));
        assert!(step_text.contains("MANIFOLD_SOLID_BREP"));
        assert!(step_text.contains("DATUM_FEATURE"));
        assert!(step_text.contains("DATUM("));
        assert!(step_text.contains("DATUM_SYSTEM"));
        assert!(step_text.contains("DATUM_REFERENCE_COMPARTMENT"));
        assert!(step_text.contains("FLATNESS_TOLERANCE"));
        assert!(step_text.contains("POSITION_TOLERANCE"));
        assert!(step_text.contains("PERPENDICULARITY_TOLERANCE"));
        assert!(step_text.contains("PARALLELISM_TOLERANCE"));
        assert!(step_text.contains("CONCENTRICITY_TOLERANCE"));
        assert!(step_text.contains("SURFACE_PROFILE_TOLERANCE"));
        assert!(step_text.contains("CIRCULAR_RUNOUT_TOLERANCE"));
        assert!(step_text.contains("LENGTH_MEASURE_WITH_UNIT"));
        assert!(step_text.contains("GEOMETRIC_ITEM_SPECIFIC_USAGE"));

        // Verify all #id entity references are balanced and defined in the Part-21 DATA section.
        let p21 = parse_p21(&step_text)?;
        let mut all_refs = BTreeSet::new();
        let mut face_ids = BTreeSet::new();
        let mut gisu_face_refs = BTreeSet::new();
        for (&id, ent) in &p21.entities {
            if ent.find_record("ADVANCED_FACE").is_some() {
                face_ids.insert(id);
            }
            if let Some(gisu) = ent.find_record("GEOMETRIC_ITEM_SPECIFIC_USAGE")
                && let Some(face_ref) = gisu.args.get(4).and_then(P21Value::as_entity_ref)
            {
                gisu_face_refs.insert(face_ref);
            }
            for rec in ent.records() {
                for arg in &rec.args {
                    collect_refs(arg, &mut all_refs);
                }
            }
        }
        assert_eq!(face_ids.len(), 6);
        assert!(!gisu_face_refs.is_empty());
        for face_ref in &gisu_face_refs {
            assert!(
                face_ids.contains(face_ref),
                "GEOMETRIC_ITEM_SPECIFIC_USAGE references #{face_ref} which is not an ADVANCED_FACE"
            );
        }
        for ref_id in &all_refs {
            assert!(
                p21.entities.contains_key(ref_id),
                "dangling STEP entity reference #{ref_id}"
            );
        }

        // Round-trip through calibr-io's STEP importer without error.
        let imported = import_step(&step_text, &StepImportConfig::default())?;
        assert_eq!(imported.bodies.len(), 1);
        let datum_count = imported
            .pmi_annotations
            .iter()
            .filter(|a| a.kind == StepPmiKind::DatumFeature)
            .count();
        let tol_count = imported
            .pmi_annotations
            .iter()
            .filter(|a| a.kind == StepPmiKind::GeometricTolerance)
            .count();
        assert_eq!(datum_count, 3);
        assert_eq!(tol_count, 7);

        let pos = imported
            .pmi_annotations
            .iter()
            .find(|a| a.name == "POS_BOSS")
            .ok_or("missing imported POS_BOSS tolerance")?;
        assert_eq!(pos.entity_type, "POSITION_TOLERANCE");
        assert_eq!(pos.datum_refs, vec!["A", "B", "C"]);
        assert!((pos.value.unwrap_or(0.0) - 0.05).abs() < 1e-6);

        Ok(())
    }

    #[test]
    fn rejects_out_of_range_pmi_face_index() -> Result<(), Box<dyn std::error::Error>> {
        let mut model = BrepModel::new();
        let profile = Profile2d::xy(
            ProfileLoop2d::polygon(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])?,
            vec![],
        )?;
        let (solid, _) = extrude_profile(
            &mut model,
            &profile,
            ExtrudeConfig::new(5.0, false, OriginFeature::new(1, 0)),
        )?;

        let pmi = PmiAnnotationSet {
            datums: vec![PmiDatum {
                label: "A".to_string(),
                description: String::new(),
                face_indices: vec![99],
                face_targets: Vec::new(),
            }],
            tolerances: Vec::new(),
        };
        let err = export_step_with_pmi(&model, solid, &StepExportConfig::default(), &pmi);
        assert!(err.is_err());
        Ok(())
    }

    #[test]
    fn binds_entity_anchors_to_exact_advanced_face_ids_and_roundtrips()
    -> Result<(), Box<dyn std::error::Error>> {
        use cadr::brep::{EntityKind, FaceQuery, LocalRole, PersistentRef};

        let mut model = BrepModel::new();
        let profile = Profile2d::xy(
            ProfileLoop2d::polygon(&[[0.0, 0.0], [20.0, 0.0], [20.0, 15.0], [0.0, 15.0]])?,
            vec![],
        )?;
        let origin = OriginFeature::new(7, 0);
        let (solid, hist) = extrude_profile(
            &mut model,
            &profile,
            ExtrudeConfig::new(10.0, false, origin),
        )?;

        let cap_start_ref =
            PersistentRef::root(origin, EntityKind::Face, LocalRole::CapStart { index: 0 });
        let cap_end_ref =
            PersistentRef::root(origin, EntityKind::Face, LocalRole::CapEnd { index: 0 });

        let resolver = PtnResolver::new();
        let (start_fid, _, _) = resolver
            .resolve_face_in_model(
                &model,
                std::slice::from_ref(&hist),
                &FaceQuery::from_ref(cap_start_ref),
            )?
            .into_result()?;
        let (end_fid, _, _) = resolver
            .resolve_face_in_model(
                &model,
                std::slice::from_ref(&hist),
                &FaceQuery::from_ref(cap_end_ref),
            )?
            .into_result()?;

        let solid_faces = collect_solid_faces(&model, solid)?;
        let expected_start_idx = solid_faces
            .iter()
            .position(|&f| f == start_fid)
            .ok_or("CapStart face missing from solid")?;
        let expected_end_idx = solid_faces
            .iter()
            .position(|&f| f == end_fid)
            .ok_or("CapEnd face missing from solid")?;

        let start_sig = FaceSignature::from_model(&model, start_fid)?;
        let end_sig = FaceSignature::from_model(&model, end_fid)?;

        // Datum A uses a PTN PersistentRef anchor; FLAT_TOP uses a geometric-signature-only anchor.
        let datum_anchor = EntityAnchor::from(&FaceQuery::from_ref(cap_start_ref));
        let mut tol_anchor = EntityAnchor::new(EntityKindDto::Face);
        tol_anchor.face_signature = Some(end_sig.into());

        let pmi = PmiAnnotationSet {
            datums: vec![PmiDatum {
                label: "A".to_string(),
                description: "Anchored bottom datum".to_string(),
                face_indices: Vec::new(),
                face_targets: vec![PmiFaceTarget::anchor(datum_anchor)],
            }],
            tolerances: vec![PmiTolerance {
                name: "FLAT_TOP_ANCHOR".to_string(),
                description: "Anchored top flatness".to_string(),
                kind: PmiToleranceKind::Flatness,
                value_mm: 0.015,
                diameter_zone: false,
                modifier: PmiMaterialModifier::Rfs,
                datum_refs: vec![PmiDatumRef::new("A")],
                face_indices: Vec::new(),
                face_targets: vec![PmiFaceTarget::anchor(tol_anchor)],
            }],
        };

        let cfg = StepExportConfig::default();
        let step_text =
            export_step_with_pmi_anchors(&model, solid, std::slice::from_ref(&hist), &cfg, &pmi)?;

        let p21 = parse_p21(&step_text)?;
        let ctx = locate_step_context(&p21)?;
        let expected_start_step_id = ctx.advanced_face_ids[expected_start_idx];
        let expected_end_step_id = ctx.advanced_face_ids[expected_end_idx];

        let mut datum_face_step_id = None;
        let mut tol_face_step_id = None;
        for ent in p21.entities.values() {
            if let Some(gisu) = ent.find_record("GEOMETRIC_ITEM_SPECIFIC_USAGE") {
                let name = gisu
                    .args
                    .first()
                    .and_then(P21Value::as_string)
                    .unwrap_or("");
                let face_ref = gisu.args.get(4).and_then(P21Value::as_entity_ref);
                if name.starts_with("DATUM_A_FACE_") {
                    datum_face_step_id = face_ref;
                } else if name.starts_with("FLAT_TOP_ANCHOR_FACE_") {
                    tol_face_step_id = face_ref;
                }
            }
        }
        assert_eq!(datum_face_step_id, Some(expected_start_step_id));
        assert_eq!(tol_face_step_id, Some(expected_end_step_id));

        // Round-trip via STEP importer.
        let imported = import_step(&step_text, &StepImportConfig::default())?;
        assert_eq!(imported.bodies.len(), 1);
        assert!(
            imported
                .pmi_annotations
                .iter()
                .any(|a| a.kind == StepPmiKind::DatumFeature && a.name == "A")
        );
        assert!(imported.pmi_annotations.iter().any(|a| {
            a.kind == StepPmiKind::GeometricTolerance
                && a.name == "FLAT_TOP_ANCHOR"
                && a.entity_type == "FLATNESS_TOLERANCE"
                && (a.value.unwrap_or(0.0) - 0.015).abs() < 1e-6
        }));

        // Also verify signature-only anchor resolves without evolution history via export_step_with_pmi.
        let mut sig_only_datum = EntityAnchor::new(EntityKindDto::Face);
        sig_only_datum.face_signature = Some(start_sig.into());
        let sig_pmi = PmiAnnotationSet {
            datums: vec![PmiDatum {
                label: "A".to_string(),
                description: "Signature-matched datum".to_string(),
                face_indices: Vec::new(),
                face_targets: vec![PmiFaceTarget::anchor(sig_only_datum)],
            }],
            tolerances: Vec::new(),
        };
        let sig_step = export_step_with_pmi(&model, solid, &cfg, &sig_pmi)?;
        let sig_p21 = parse_p21(&sig_step)?;
        let sig_ctx = locate_step_context(&sig_p21)?;
        let found_sig_face = sig_p21.entities.values().find_map(|ent| {
            let gisu = ent.find_record("GEOMETRIC_ITEM_SPECIFIC_USAGE")?;
            let name = gisu.args.first().and_then(P21Value::as_string)?;
            if name.starts_with("DATUM_A_FACE_") {
                gisu.args.get(4).and_then(P21Value::as_entity_ref)
            } else {
                None
            }
        });
        assert_eq!(
            found_sig_face,
            Some(sig_ctx.advanced_face_ids[expected_start_idx])
        );

        Ok(())
    }
}
