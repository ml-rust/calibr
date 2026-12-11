//! Parametric feature-tree evaluation engine with configuration resolution and deterministic parallelism.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI, TAU};

use cadr::brep::{
    BooleanOp, BrepError, EvolutionHistory, ExtrudeConfig, FaceId, HoleKind, HoleSpec,
    MassProperties, OriginFeature, PathChain, PathSegment3d, Profile2d, ProfileLoop2d,
    ProfileSegment2d, RevolveConfig,
};
use cadr::nurbs::NurbsCurve2d;
use calibr_model::{
    BodyId, CheckpointKey, ConfigId, ContentHash, CstDocument, FamilyTable, FeatureDag,
    FeatureDecl, FeatureId, ModelStore, ResolvedModelState, RollbackCursor,
};
use calibr_sketch::{Sketch2d, SketchSegmentKind};
#[cfg(feature = "rayon")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::checkpoint::{decode_eval_output, encode_eval_output, hash_feature_op};
use crate::direct_edit::apply_direct_edit;
use crate::error::FeatureError;
use crate::kernel::{
    HistoryRoleKind, KernelSolid, KernelTransform, bboxes_overlap, enrich_step_history,
    hash_mass_properties, kernel_boolean, kernel_boolean_multi, kernel_boundary_surface,
    kernel_chamfer, kernel_combine_mass, kernel_cone, kernel_draft, kernel_extrude,
    kernel_extrude_drafted, kernel_far_side_seat, kernel_fillet, kernel_helix_thread, kernel_hole,
    kernel_loft_surface, kernel_nurbs_loft, kernel_nurbs_sweep, kernel_offset_solid, kernel_prism,
    kernel_revolve, kernel_rib, kernel_shell, kernel_sphere, kernel_surface_extend,
    kernel_surface_knit, kernel_surface_trim, kernel_sweep_profile_chain_solid,
    kernel_sweep_surface, kernel_teardrop_hole, kernel_text3d, kernel_thicken, kernel_torus,
    kernel_variable_fillet, kernel_wedge, make_thin_wall_profile, profile2d_to_nurbs_section,
    shift_profile_along_normal, transform_solid,
};
use crate::pattern::{eval_circular_pattern, eval_linear_pattern, eval_mirror_feature};
use crate::sheet_metal::{
    FlangeSpec, FlatPattern, HemSpec, JogSpec, SheetMetalModel, SheetMetalPart,
    build_sheet_metal_model_solid, unfold_sheet_metal_model,
};
use crate::spec::{
    AlignMode, AlignSpec, BodyRole, BooleanKind, BooleanOpSpec, BoundarySurfaceSpec,
    CircularPatternOp, DatumAxisSource, DatumAxisSpec, DatumPlaneRef, DatumPlaneSpec,
    DatumPointSource, DatumPointSpec, DraftSpec, DropToWorkplaneSpec, EdgeSelection, EdgeSelector,
    ExtrudeEndCondition, ExtrudeOp, FaceSelector, FeatureOp, FeatureTargetBody, FilletOp,
    GroupSpec, HelixThreadSpec, HoleKindSpec, HoleOp, LinearPatternOp, LoftSurfaceSpec, MirrorOp,
    NurbsLoftFeatureSpec, NurbsSectionSpec, NurbsSweepFeatureSpec, OffsetSolidSpec, ProfileSource,
    RevolveOp, RibSpec, SheetBaseFlangeSpec, SheetEdgeFlangeSpec, SheetHemSpec, SheetJogSpec,
    ShellSpec, SketchPlaneSpec, SurfaceExtendSpec, SurfaceKnitSpec, SurfaceTrimSpec,
    SweepSurfaceSpec, ThickenSpec, VariableFilletSpec, parse_feature_op,
};

const STEEL_DENSITY_KG_M3: f64 = 7850.0;
const KG_M3_TO_KG_MM3: f64 = 1e-9;

/// Runtime configuration controlling material density, parallel execution, and validation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvaluatorConfig {
    /// Uniform material density in `kg/m^3` used for mass properties (defaults to steel `7850.0`).
    pub density_kg_m3: f64,
    /// Enables deterministic parallel execution across independent bodies and pattern instances.
    pub parallel: bool,
    /// Validates manifoldness, radial edge degree, and Euler-Poincare invariants after evaluation.
    pub validate_topology: bool,
}

impl Default for EvaluatorConfig {
    fn default() -> Self {
        Self {
            density_kg_m3: STEEL_DENSITY_KG_M3,
            parallel: true,
            validate_topology: true,
        }
    }
}

/// Resolved parametric reference datum plane stored in [`PartEvaluation`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatumPlane {
    /// Unique datum plane name.
    pub name: String,
    /// Plane origin `[x, y, z]` in millimeters.
    pub origin_mm: [f64; 3],
    /// Unit plane normal vector (`u_axis x v_axis`).
    pub normal: [f64; 3],
    /// Unit in-plane `+u` axis vector.
    pub u_axis: [f64; 3],
    /// Unit in-plane `+v` axis vector.
    pub v_axis: [f64; 3],
}

impl DatumPlane {
    /// Converts this resolved datum plane into a concrete [`SketchPlaneSpec::Custom`].
    pub fn to_sketch_plane_spec(&self) -> SketchPlaneSpec {
        SketchPlaneSpec::Custom {
            origin_mm: self.origin_mm,
            u_axis: self.u_axis,
            v_axis: self.v_axis,
        }
    }
}

/// Resolved parametric reference datum axis stored in [`PartEvaluation`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatumAxis {
    /// Unique datum axis name.
    pub name: String,
    /// Point lying on the axis in millimeters.
    pub origin_mm: [f64; 3],
    /// Unit axis direction vector.
    pub direction: [f64; 3],
}

/// Resolved parametric reference datum point stored in [`PartEvaluation`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatumPoint {
    /// Unique datum point name.
    pub name: String,
    /// 3D point coordinates `[x, y, z]` in millimeters.
    pub point_mm: [f64; 3],
}

#[derive(Debug, Clone, Default)]
struct DatumRegistry {
    planes: BTreeMap<String, DatumPlane>,
    axes: BTreeMap<String, DatumAxis>,
    points: BTreeMap<String, DatumPoint>,
}

/// Recorded thread metadata for a tapped hole feature on a solid body.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TappedHoleMetadata {
    /// Feature identifier that drilled the tapped hole.
    pub feature_id: FeatureId,
    /// Thread pitch in millimeters (`> 0`).
    pub pitch_mm: f64,
    /// Tap-drill minor diameter in millimeters (`> 0`).
    pub minor_diameter_mm: f64,
    /// Optional axial blind depth in millimeters (`None` for through-hole).
    pub depth_mm: Option<f64>,
    /// Entry point `[x, y, z]` in millimeters.
    pub entry_point_mm: [f64; 3],
    /// Drilling direction vector.
    pub direction: [f64; 3],
}

/// Evaluated live B-Rep state, mass properties, and provenance chain for one solid body.
#[derive(Debug, Clone)]
pub struct BodyState {
    /// Stable body identifier.
    pub id: BodyId,
    /// Human-readable body name.
    pub name: String,
    /// Semantic solid, hole, or open surface role.
    pub role: BodyRole,
    /// Live B-Rep solid (or open shell carrier when [`Self::open_shell`] is `Some`) and its arena.
    pub solid: KernelSolid,
    /// Open shell face handles when [`Self::role`] is [`BodyRole::Surface`]; `None` for closed solids.
    pub open_shell: Option<Vec<FaceId>>,
    /// Exact mass properties (`volume` in `mm^3`, `surface_area` in `mm^2`, `mass` in `kg`).
    pub mass: MassProperties,
    /// Ordered history of modeling steps applied to produce [`Self::solid`].
    pub history: Vec<EvolutionHistory>,
    /// Unfolded true-arc sheet-metal flat pattern when this body was built from sheet-metal features.
    pub flat_pattern: Option<FlatPattern>,
    /// Thread metadata recorded for tapped holes drilled into this body.
    pub tapped_holes: Vec<TappedHoleMetadata>,
}

/// Complete deterministic result returned by regenerating a parametric Calibr document.
#[derive(Debug, Clone)]
pub struct PartEvaluation {
    /// Canonical BLAKE3 hash of the source CST document.
    pub doc_hash: ContentHash,
    /// Active configuration identifier used during evaluation, if any.
    pub active_config: Option<ConfigId>,
    /// Final evaluated solid bodies keyed deterministically by [`BodyId`].
    pub bodies: BTreeMap<BodyId, BodyState>,
    /// Parallel-axis combined mass properties across all active bodies (`None` if `bodies` is empty).
    pub combined_mass: Option<MassProperties>,
    /// Resolved reference datum planes keyed deterministically by name.
    pub datum_planes: BTreeMap<String, DatumPlane>,
    /// Resolved reference datum axes keyed deterministically by name.
    pub datum_axes: BTreeMap<String, DatumAxis>,
    /// Resolved reference datum points keyed deterministically by name.
    pub datum_points: BTreeMap<String, DatumPoint>,
    /// Unfolded true-arc flat patterns for all evaluated sheet-metal bodies keyed by [`BodyId`].
    pub flat_patterns: BTreeMap<BodyId, FlatPattern>,
    /// Evolution history steps emitted by each active feature identifier.
    pub feature_histories: BTreeMap<FeatureId, Vec<EvolutionHistory>>,
    /// Feature identifiers skipped due to suppression or rollback cursor position.
    pub skipped_features: BTreeSet<FeatureId>,
    /// Deterministic BLAKE3 digest over document identity, active features, bodies, datums, and masses.
    pub digest: ContentHash,
}

/// Cache hit/miss statistics recorded during [`evaluate_document_with_store`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RegenCacheStats {
    /// Number of active features satisfied directly from [`ModelStore`] checkpoints.
    pub cache_hits: usize,
    /// Number of active features evaluated from scratch and written to [`ModelStore`].
    pub cache_misses: usize,
    /// Set of feature identifiers served from cached checkpoints.
    pub hit_features: BTreeSet<FeatureId>,
    /// Set of feature identifiers evaluated from scratch.
    pub evaluated_features: BTreeSet<FeatureId>,
}

/// Evaluates a parametric [`CstDocument`] under `config_id` using `sketches` and `cfg`.
pub fn evaluate_document(
    doc: &CstDocument,
    config_id: Option<ConfigId>,
    sketches: &BTreeMap<String, Sketch2d>,
    cfg: &EvaluatorConfig,
) -> Result<PartEvaluation, FeatureError> {
    evaluate_document_with_ops(doc, config_id, sketches, &BTreeMap::new(), cfg)
}

/// Evaluates `doc` incrementally using `store` so unchanged upstream DAG waves hit cached
/// checkpoints instead of re-evaluating from scratch on downstream edits.
pub fn evaluate_document_with_store(
    doc: &CstDocument,
    config_id: Option<ConfigId>,
    sketches: &BTreeMap<String, Sketch2d>,
    store: &ModelStore,
    cfg: &EvaluatorConfig,
) -> Result<(PartEvaluation, RegenCacheStats), FeatureError> {
    evaluate_document_with_ops_and_store(
        doc,
        config_id,
        sketches,
        &BTreeMap::new(),
        Some(store),
        cfg,
    )
}

/// Evaluates `doc` with optional programmatic [`FeatureOp`] overrides keyed by [`FeatureId`].
pub fn evaluate_document_with_ops(
    doc: &CstDocument,
    config_id: Option<ConfigId>,
    sketches: &BTreeMap<String, Sketch2d>,
    op_overrides: &BTreeMap<FeatureId, FeatureOp>,
    cfg: &EvaluatorConfig,
) -> Result<PartEvaluation, FeatureError> {
    let (eval, _) =
        evaluate_document_with_ops_and_store(doc, config_id, sketches, op_overrides, None, cfg)?;
    Ok(eval)
}

/// Evaluates `doc` with optional [`FeatureOp`] overrides and an optional [`ModelStore`] checkpoint
/// cache for incremental DAG wave regeneration.
pub fn evaluate_document_with_ops_and_store(
    doc: &CstDocument,
    config_id: Option<ConfigId>,
    sketches: &BTreeMap<String, Sketch2d>,
    op_overrides: &BTreeMap<FeatureId, FeatureOp>,
    store: Option<&ModelStore>,
    cfg: &EvaluatorConfig,
) -> Result<(PartEvaluation, RegenCacheStats), FeatureError> {
    if !cfg.density_kg_m3.is_finite() || cfg.density_kg_m3 <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "density_kg_m3 must be finite and positive, got {}",
            cfg.density_kg_m3
        )));
    }
    let density_mm = cfg.density_kg_m3 * KG_M3_TO_KG_MM3;

    let table = FamilyTable::from_document(doc)?;
    let resolved = table.resolve(doc, config_id)?;

    let decl_map: BTreeMap<FeatureId, &FeatureDecl> =
        doc.features().into_iter().map(|d| (d.id, d)).collect();
    let mut ops = parse_active_ops(&decl_map, &resolved, op_overrides)?;
    let sketch_registry = build_sketch_registry(&decl_map, &resolved, sketches, &mut ops)?;

    let rollback = doc
        .header()
        .rollback
        .map_or(RollbackCursor::End, RollbackCursor::At);
    let mut cache_stats = RegenCacheStats::default();

    let active_bodies = evaluate_dag_waves(
        &resolved.dag,
        &resolved.plan.active_order,
        &ops,
        &sketch_registry,
        sketches,
        resolved.active_config,
        rollback,
        store,
        &mut cache_stats,
        cfg,
    )?;

    let (bodies, feature_histories, datums, flat_patterns) =
        finalize_bodies(active_bodies, cfg, density_mm)?;

    let solid_masses: Vec<MassProperties> = bodies
        .values()
        .filter(|b| b.open_shell.is_none())
        .map(|b| b.mass.clone())
        .collect();
    let combined_mass = if solid_masses.is_empty() {
        None
    } else {
        Some(kernel_combine_mass(&solid_masses)?)
    };

    let doc_hash = doc.content_hash();
    let skipped_features = resolved.plan.inactive.clone();
    let digest = compute_evaluation_digest(
        doc_hash,
        resolved.active_config,
        &skipped_features,
        &bodies,
        &datums,
        &flat_patterns,
        combined_mass.as_ref(),
        density_mm,
    )?;

    Ok((
        PartEvaluation {
            doc_hash,
            active_config: resolved.active_config,
            bodies,
            combined_mass,
            datum_planes: datums.planes,
            datum_axes: datums.axes,
            datum_points: datums.points,
            flat_patterns,
            feature_histories,
            skipped_features,
            digest,
        },
        cache_stats,
    ))
}

fn parse_active_ops(
    decl_map: &BTreeMap<FeatureId, &FeatureDecl>,
    resolved: &ResolvedModelState,
    op_overrides: &BTreeMap<FeatureId, FeatureOp>,
) -> Result<BTreeMap<FeatureId, FeatureOp>, FeatureError> {
    let mut ops = BTreeMap::new();

    for &fid in &resolved.plan.active_order {
        if let Some(over) = op_overrides.get(&fid) {
            ops.insert(fid, over.clone());
            continue;
        }
        let decl = decl_map
            .get(&fid)
            .ok_or(FeatureError::MissingFeature(fid))?;
        let op = parse_feature_op(decl, &resolved.parameters)?;
        ops.insert(fid, op);
    }

    Ok(ops)
}

fn build_sketch_registry(
    decl_map: &BTreeMap<FeatureId, &FeatureDecl>,
    resolved: &ResolvedModelState,
    sketches: &BTreeMap<String, Sketch2d>,
    ops: &mut BTreeMap<FeatureId, FeatureOp>,
) -> Result<BTreeMap<String, ProfileSource>, FeatureError> {
    let mut inline_by_name: BTreeMap<String, ProfileSource> = BTreeMap::new();
    let mut sketch_op_by_fid: BTreeMap<FeatureId, (String, Option<ProfileSource>)> =
        BTreeMap::new();

    for (&fid, op) in ops.iter() {
        if let FeatureOp::Sketch(sk) = op {
            if let Some(prof) = &sk.inline_profile {
                inline_by_name.insert(sk.name.clone(), prof.clone());
            }
            sketch_op_by_fid.insert(fid, (sk.name.clone(), sk.inline_profile.clone()));
        }
    }

    // Resolve omitted `sketch = "..."` names on Extrude/Revolve from unique Sketch dependency nodes.
    for (&fid, op) in ops.iter_mut() {
        let Some(node) = resolved.dag.nodes.get(&fid) else {
            continue;
        };
        let profile = match op {
            FeatureOp::Extrude(ex) => &mut ex.profile,
            FeatureOp::Revolve(rev) => &mut rev.profile,
            _ => continue,
        };
        if let ProfileSource::Sketch { name, region_index } = profile {
            let needs_lookup = !sketches.contains_key(name)
                && !inline_by_name.contains_key(name)
                && decl_map.get(&fid).is_some_and(|d| {
                    !d.params.contains_key("sketch") && !d.params.contains_key("profile")
                });
            if needs_lookup {
                for &dep_fid in &node.deps {
                    if let Some((sk_name, inline_opt)) = sketch_op_by_fid.get(&dep_fid) {
                        if let Some(inline_src) = inline_opt {
                            *profile = inline_src.clone();
                            break;
                        }
                        if sketches.contains_key(sk_name) {
                            *profile = ProfileSource::Sketch {
                                name: sk_name.clone(),
                                region_index: *region_index,
                            };
                            break;
                        }
                    }
                }
            }
        }
    }

    Ok(inline_by_name)
}

#[derive(Debug, Clone)]
struct LiveBodySlot {
    name: String,
    role: BodyRole,
    solid: KernelSolid,
    history: Vec<EvolutionHistory>,
}

pub(crate) struct UpdatedBody {
    pub(crate) id: BodyId,
    pub(crate) name: Option<String>,
    pub(crate) role: Option<BodyRole>,
    pub(crate) solid: KernelSolid,
    pub(crate) history: Vec<EvolutionHistory>,
}

pub(crate) struct EvalOutput {
    pub(crate) feature_id: FeatureId,
    pub(crate) updated_bodies: Vec<UpdatedBody>,
    pub(crate) removed_bodies: Vec<BodyId>,
    pub(crate) emitted_histories: Vec<EvolutionHistory>,
    pub(crate) emitted_datum_plane: Option<DatumPlane>,
    pub(crate) emitted_datum_axis: Option<DatumAxis>,
    pub(crate) emitted_datum_point: Option<DatumPoint>,
    pub(crate) updated_sheet_model: Option<(BodyId, SheetMetalModel)>,
    pub(crate) emitted_tapped_hole: Option<(BodyId, TappedHoleMetadata)>,
}

impl EvalOutput {
    fn empty(feature_id: FeatureId) -> Self {
        Self {
            feature_id,
            updated_bodies: Vec::new(),
            removed_bodies: Vec::new(),
            emitted_histories: Vec::new(),
            emitted_datum_plane: None,
            emitted_datum_axis: None,
            emitted_datum_point: None,
            updated_sheet_model: None,
            emitted_tapped_hole: None,
        }
    }
}

struct BodyTouch {
    reads: BTreeSet<BodyId>,
    writes: BTreeSet<BodyId>,
    global_alloc: bool,
}

impl BodyTouch {
    fn touch_target(&mut self, target: FeatureTargetBody) {
        match target {
            FeatureTargetBody::NewBody(bid) => {
                self.writes.insert(bid);
            }
            FeatureTargetBody::MergeInto(bid) => {
                self.reads.insert(bid);
                self.writes.insert(bid);
            }
        }
    }

    fn touch_pattern(
        &mut self,
        source_body: BodyId,
        target: FeatureTargetBody,
        separate_bodies: bool,
        consume_source: bool,
    ) {
        self.reads.insert(source_body);
        self.touch_target(target);
        if consume_source {
            self.writes.insert(source_body);
        }
        if separate_bodies || matches!(target, FeatureTargetBody::NewBody(_)) {
            self.global_alloc = true;
        }
    }
}

fn feature_touch(op: &FeatureOp) -> BodyTouch {
    let mut touch = BodyTouch {
        reads: BTreeSet::new(),
        writes: BTreeSet::new(),
        global_alloc: false,
    };

    match op {
        FeatureOp::Sketch(_) => {}
        FeatureOp::DatumPlane(dp) => {
            touch.global_alloc = true;
            if let DatumPlaneRef::Face { body, .. } = dp.reference {
                touch.reads.insert(body);
            }
        }
        FeatureOp::DatumAxis(da) => {
            touch.global_alloc = true;
            if let DatumAxisSource::CylindricalFace { body, .. } = da.source {
                touch.reads.insert(body);
            }
        }
        FeatureOp::DatumPoint(dp) => {
            touch.global_alloc = true;
            if let DatumPointSource::FaceCentroid { body, .. } = dp.source {
                touch.reads.insert(body);
            }
        }
        FeatureOp::Extrude(ex) => touch.touch_target(ex.target),
        FeatureOp::Revolve(rev) => touch.touch_target(rev.target),
        FeatureOp::Sphere(s) => {
            touch.writes.insert(s.body);
        }
        FeatureOp::Cone(c) => {
            touch.writes.insert(c.body);
        }
        FeatureOp::Torus(t) => {
            touch.writes.insert(t.body);
        }
        FeatureOp::Wedge(w) => {
            touch.writes.insert(w.body);
        }
        FeatureOp::Prism(p) => {
            touch.writes.insert(p.body);
        }
        FeatureOp::Text3d(t) => {
            touch.writes.insert(t.body);
        }
        FeatureOp::Group(g) => {
            for &bid in &g.target_bodies {
                touch.reads.insert(bid);
                touch.writes.insert(bid);
            }
            touch.writes.insert(g.body);
            touch.global_alloc = true;
        }
        FeatureOp::Align(a) => {
            for &bid in &a.bodies {
                touch.reads.insert(bid);
                touch.writes.insert(bid);
            }
        }
        FeatureOp::DropToWorkplane(d) => {
            touch.reads.insert(d.body);
            touch.writes.insert(d.body);
        }
        FeatureOp::Hole(h) => {
            touch.reads.insert(h.target_body);
            touch.writes.insert(h.target_body);
        }
        FeatureOp::Fillet(f) => {
            touch.reads.insert(f.target_body);
            touch.writes.insert(f.target_body);
        }
        FeatureOp::Chamfer(c) => {
            touch.reads.insert(c.target_body);
            touch.writes.insert(c.target_body);
        }
        FeatureOp::Draft(d) => {
            touch.reads.insert(d.body);
            touch.writes.insert(d.body);
        }
        FeatureOp::Rib(r) => {
            touch.reads.insert(r.target_body);
            touch.writes.insert(r.target_body);
        }
        FeatureOp::HelixThread(ht) => touch.touch_target(ht.target),
        FeatureOp::Shell(s) => {
            touch.reads.insert(s.body);
            touch.writes.insert(s.body);
        }
        FeatureOp::OffsetSolid(o) => {
            touch.reads.insert(o.body);
            touch.writes.insert(o.body);
        }
        FeatureOp::VariableFillet(vf) => {
            touch.reads.insert(vf.body);
            touch.writes.insert(vf.body);
        }
        FeatureOp::NurbsSweep(sw) => touch.touch_target(sw.target),
        FeatureOp::NurbsLoft(lf) => touch.touch_target(lf.target),
        FeatureOp::LoftSurface(ls) => {
            touch.writes.insert(ls.body);
        }
        FeatureOp::SweepSurface(ss) => {
            touch.writes.insert(ss.body);
        }
        FeatureOp::BoundarySurface(bs) => {
            touch.reads.insert(bs.body);
            touch.writes.insert(bs.body);
        }
        FeatureOp::SurfaceTrim(st) => {
            touch.reads.insert(st.target_body);
            touch.reads.insert(st.tool_body);
            touch.writes.insert(st.target_body);
            if st.consume_tool {
                touch.writes.insert(st.tool_body);
            }
        }
        FeatureOp::SurfaceExtend(se) => {
            touch.reads.insert(se.body);
            touch.writes.insert(se.body);
        }
        FeatureOp::SurfaceKnit(sk) => {
            for &bid in &sk.source_bodies {
                touch.reads.insert(bid);
                if sk.consume_sources {
                    touch.writes.insert(bid);
                }
            }
            touch.writes.insert(sk.body);
            touch.global_alloc = true;
        }
        FeatureOp::Thicken(th) => {
            touch.reads.insert(th.body);
            touch.writes.insert(th.body);
        }
        FeatureOp::SheetBaseFlange(sb) => {
            touch.writes.insert(sb.body);
            touch.global_alloc = true;
        }
        FeatureOp::SheetEdgeFlange(se) => {
            touch.reads.insert(se.target_body);
            touch.writes.insert(se.target_body);
            touch.global_alloc = true;
        }
        FeatureOp::SheetHem(sh) => {
            touch.reads.insert(sh.target_body);
            touch.writes.insert(sh.target_body);
            touch.global_alloc = true;
        }
        FeatureOp::SheetJog(sj) => {
            touch.reads.insert(sj.target_body);
            touch.writes.insert(sj.target_body);
            touch.global_alloc = true;
        }
        FeatureOp::Boolean(b) => {
            touch.reads.insert(b.target_body);
            touch.reads.insert(b.tool_body);
            touch.writes.insert(b.target_body);
            if b.consume_tool {
                touch.writes.insert(b.tool_body);
            }
        }
        FeatureOp::LinearPattern(lp) => {
            touch.touch_pattern(
                lp.source_body,
                lp.target,
                lp.separate_bodies,
                lp.consume_source,
            );
        }
        FeatureOp::CircularPattern(cp) => {
            touch.touch_pattern(
                cp.source_body,
                cp.target,
                cp.separate_bodies,
                cp.consume_source,
            );
        }
        FeatureOp::Mirror(m) => {
            touch.reads.insert(m.source_body);
            touch.touch_target(m.target);
            if m.keep_original && !m.merge {
                touch.global_alloc = true;
            }
        }
        FeatureOp::DirectEdit { target_body, .. } => {
            touch.reads.insert(*target_body);
            touch.writes.insert(*target_body);
        }
    }

    touch
}

struct DagEvalState {
    slots: BTreeMap<BodyId, LiveBodySlot>,
    feature_histories: BTreeMap<FeatureId, Vec<EvolutionHistory>>,
    body_names: BTreeMap<BodyId, String>,
    datums: DatumRegistry,
    sheet_models: BTreeMap<BodyId, SheetMetalModel>,
    tapped_holes: BTreeMap<BodyId, Vec<TappedHoleMetadata>>,
}

struct WaveEvalCtx<'a> {
    slots: &'a BTreeMap<BodyId, LiveBodySlot>,
    sketch_registry: &'a BTreeMap<String, ProfileSource>,
    sketches: &'a BTreeMap<String, Sketch2d>,
    datums: &'a DatumRegistry,
    sheet_models: &'a BTreeMap<BodyId, SheetMetalModel>,
    parallel: bool,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_dag_waves(
    dag: &FeatureDag,
    active_order: &[FeatureId],
    ops: &BTreeMap<FeatureId, FeatureOp>,
    sketch_registry: &BTreeMap<String, ProfileSource>,
    sketches: &BTreeMap<String, Sketch2d>,
    active_config: Option<ConfigId>,
    rollback: RollbackCursor,
    store: Option<&ModelStore>,
    cache_stats: &mut RegenCacheStats,
    cfg: &EvaluatorConfig,
) -> Result<DagEvalState, FeatureError> {
    let body_names: BTreeMap<BodyId, String> = dag
        .bodies
        .iter()
        .map(|(&id, rec)| (id, rec.name.clone()))
        .collect();
    let mut slots: BTreeMap<BodyId, LiveBodySlot> = BTreeMap::new();
    let mut feature_histories: BTreeMap<FeatureId, Vec<EvolutionHistory>> = BTreeMap::new();
    let mut datums = DatumRegistry::default();
    let mut sheet_models: BTreeMap<BodyId, SheetMetalModel> = BTreeMap::new();
    let mut tapped_holes: BTreeMap<BodyId, Vec<TappedHoleMetadata>> = BTreeMap::new();
    let mut feature_keys: BTreeMap<FeatureId, ContentHash> = BTreeMap::new();
    let mut body_keys: BTreeMap<BodyId, ContentHash> = BTreeMap::new();

    let mut remaining: Vec<FeatureId> = active_order.to_vec();
    let mut completed: BTreeSet<FeatureId> = BTreeSet::new();

    while !remaining.is_empty() {
        let mut wave = Vec::new();
        let mut wave_reads = BTreeSet::new();
        let mut wave_writes = BTreeSet::new();
        let mut wave_has_global_alloc = false;
        let mut next_remaining = Vec::with_capacity(remaining.len());

        for &fid in &remaining {
            let node = dag
                .nodes
                .get(&fid)
                .ok_or(FeatureError::MissingFeature(fid))?;
            let deps_ready = node.deps.iter().all(|dep| completed.contains(dep));
            if !deps_ready {
                next_remaining.push(fid);
                continue;
            }

            let op = ops.get(&fid).ok_or(FeatureError::MissingFeature(fid))?;
            let touch = feature_touch(op);

            let conflicts_with_wave = if wave.is_empty() {
                false
            } else if wave_has_global_alloc || touch.global_alloc {
                true
            } else {
                !touch.writes.is_disjoint(&wave_reads)
                    || !touch.writes.is_disjoint(&wave_writes)
                    || !touch.reads.is_disjoint(&wave_writes)
            };

            if conflicts_with_wave {
                next_remaining.push(fid);
                continue;
            }

            wave.push(fid);
            wave_reads.extend(touch.reads);
            wave_writes.extend(touch.writes);
            if touch.global_alloc {
                wave_has_global_alloc = true;
            }
        }

        if wave.is_empty() {
            return Err(FeatureError::Model(
                calibr_model::ModelError::DependencyCycle(next_remaining),
            ));
        }

        let mut next_auto_body_id = slots
            .keys()
            .chain(body_names.keys())
            .map(|b| b.0)
            .max()
            .unwrap_or(0)
            .saturating_add(1);

        let mut wave_cp_keys: BTreeMap<FeatureId, CheckpointKey> = BTreeMap::new();
        let mut cached_outputs: BTreeMap<FeatureId, EvalOutput> = BTreeMap::new();
        let mut miss_wave: Vec<FeatureId> = Vec::with_capacity(wave.len());

        if let Some(st) = store {
            for &fid in &wave {
                let node = dag
                    .nodes
                    .get(&fid)
                    .ok_or(FeatureError::MissingFeature(fid))?;
                let op = ops.get(&fid).ok_or(FeatureError::MissingFeature(fid))?;
                let touch = feature_touch(op);
                let feat_hash = hash_feature_op(op, sketch_registry, sketches)?;

                let mut input_hashes: Vec<ContentHash> = Vec::new();
                for &dep in &node.deps {
                    if let Some(&h) = feature_keys.get(&dep) {
                        input_hashes.push(h);
                    }
                }
                for &rbid in &touch.reads {
                    if let Some(&h) = body_keys.get(&rbid) {
                        input_hashes.push(h);
                    }
                }
                let cp_key =
                    CheckpointKey::derive(active_config, rollback, fid, feat_hash, &input_hashes);
                wave_cp_keys.insert(fid, cp_key);

                if let Some(entry) = st.get_checkpoint(cp_key)?
                    && let Ok(decoded) = decode_eval_output(&entry.payload)
                {
                    cache_stats.cache_hits += 1;
                    cache_stats.hit_features.insert(fid);
                    for body in &decoded.updated_bodies {
                        next_auto_body_id = next_auto_body_id.max(body.id.0.saturating_add(1));
                    }
                    cached_outputs.insert(fid, decoded);
                    continue;
                }
                miss_wave.push(fid);
            }
        } else {
            miss_wave.extend_from_slice(&wave);
        }

        let wave_ctx = WaveEvalCtx {
            slots: &slots,
            sketch_registry,
            sketches,
            datums: &datums,
            sheet_models: &sheet_models,
            parallel: cfg.parallel,
        };

        let evaluated_misses = if miss_wave.is_empty() {
            Vec::new()
        } else if cfg.parallel && miss_wave.len() > 1 {
            eval_wave_parallel(&miss_wave, ops, &wave_ctx, next_auto_body_id)?
        } else {
            let mut seq_out = Vec::with_capacity(miss_wave.len());
            for &fid in &miss_wave {
                let op = ops.get(&fid).ok_or(FeatureError::MissingFeature(fid))?;
                let out = evaluate_single_feature(fid, op, &wave_ctx, next_auto_body_id)?;
                for body in &out.updated_bodies {
                    next_auto_body_id = next_auto_body_id.max(body.id.0.saturating_add(1));
                }
                seq_out.push(out);
            }
            seq_out
        };

        let mut miss_map: BTreeMap<FeatureId, EvalOutput> = BTreeMap::new();
        for out in evaluated_misses {
            cache_stats.cache_misses += 1;
            cache_stats.evaluated_features.insert(out.feature_id);
            if let Some(st) = store
                && let Some(&cp_key) = wave_cp_keys.get(&out.feature_id)
                && let Ok(payload) = encode_eval_output(&out)
            {
                let _ = st.put_checkpoint(cp_key, payload);
            }
            miss_map.insert(out.feature_id, out);
        }

        let mut wave_outputs = Vec::with_capacity(wave.len());
        for &fid in &wave {
            if let Some(out) = cached_outputs
                .remove(&fid)
                .or_else(|| miss_map.remove(&fid))
            {
                wave_outputs.push(out);
            }
        }

        for out in wave_outputs {
            let fid = out.feature_id;
            let key_hash = wave_cp_keys
                .get(&fid)
                .map(CheckpointKey::as_hash)
                .unwrap_or_else(|| ContentHash::of_bytes(&fid.0.to_le_bytes()));
            for rem_id in out.removed_bodies {
                slots.remove(&rem_id);
                sheet_models.remove(&rem_id);
                body_keys.remove(&rem_id);
            }
            for body in out.updated_bodies {
                let bid = body.id;
                let resolved_name = body
                    .name
                    .or_else(|| slots.get(&bid).map(|prev| prev.name.clone()))
                    .or_else(|| body_names.get(&bid).cloned())
                    .unwrap_or_else(|| format!("Body {bid}"));
                let resolved_role = body
                    .role
                    .or_else(|| slots.get(&bid).map(|prev| prev.role))
                    .unwrap_or(BodyRole::Solid);
                slots.insert(
                    bid,
                    LiveBodySlot {
                        name: resolved_name,
                        role: resolved_role,
                        solid: body.solid,
                        history: body.history,
                    },
                );
                body_keys.insert(bid, key_hash);
            }
            if let Some(dp) = out.emitted_datum_plane {
                datums.planes.insert(dp.name.clone(), dp);
            }
            if let Some(da) = out.emitted_datum_axis {
                datums.axes.insert(da.name.clone(), da);
            }
            if let Some(dp) = out.emitted_datum_point {
                datums.points.insert(dp.name.clone(), dp);
            }
            if let Some((bid, sm)) = out.updated_sheet_model {
                sheet_models.insert(bid, sm);
            }
            if let Some((bid, th)) = out.emitted_tapped_hole {
                tapped_holes.entry(bid).or_default().push(th);
            }
            feature_histories.insert(fid, out.emitted_histories);
            feature_keys.insert(fid, key_hash);
            completed.insert(fid);
        }

        remaining = next_remaining;
    }

    Ok(DagEvalState {
        slots,
        feature_histories,
        body_names,
        datums,
        sheet_models,
        tapped_holes,
    })
}

fn eval_wave_parallel(
    wave: &[FeatureId],
    ops: &BTreeMap<FeatureId, FeatureOp>,
    ctx: &WaveEvalCtx<'_>,
    next_auto_body_id: u64,
) -> Result<Vec<EvalOutput>, FeatureError> {
    #[cfg(feature = "rayon")]
    {
        wave.par_iter()
            .map(|&fid| {
                let op = ops.get(&fid).ok_or(FeatureError::MissingFeature(fid))?;
                evaluate_single_feature(fid, op, ctx, next_auto_body_id)
            })
            .collect()
    }

    #[cfg(not(feature = "rayon"))]
    {
        let mut out = Vec::with_capacity(wave.len());
        for &fid in wave {
            let op = ops.get(&fid).ok_or(FeatureError::MissingFeature(fid))?;
            out.push(evaluate_single_feature(fid, op, ctx, next_auto_body_id)?);
        }
        Ok(out)
    }
}

fn evaluate_single_feature(
    fid: FeatureId,
    op: &FeatureOp,
    ctx: &WaveEvalCtx<'_>,
    next_auto_body_id: u64,
) -> Result<EvalOutput, FeatureError> {
    let origin = OriginFeature::new(fid.0, 0);
    let slots = ctx.slots;

    match op {
        FeatureOp::Sketch(sk) => {
            if let Some(prof) = &sk.inline_profile {
                let _ = resolve_profile(prof, ctx.sketch_registry, ctx.sketches, ctx.datums)?;
            } else if !ctx.sketches.contains_key(&sk.name)
                && !ctx.sketch_registry.contains_key(&sk.name)
            {
                return Err(FeatureError::MissingSketch(sk.name.clone()));
            }
            Ok(EvalOutput::empty(fid))
        }
        FeatureOp::DatumPlane(dp) => eval_datum_plane_feature(fid, dp, slots, ctx.datums),
        FeatureOp::DatumAxis(da) => eval_datum_axis_feature(fid, da, slots),
        FeatureOp::DatumPoint(dp) => eval_datum_point_feature(fid, dp, slots, ctx.datums),
        FeatureOp::Extrude(ex) => eval_extrude_feature(fid, ex, ctx),
        FeatureOp::Revolve(rev) => eval_revolve_feature(fid, rev, ctx),
        FeatureOp::Sphere(s) => {
            let (solid, hist) = kernel_sphere(s, origin)?;
            Ok(eval_primitive_output(fid, s.body, s.role, solid, hist))
        }
        FeatureOp::Cone(c) => {
            let (solid, hist) = kernel_cone(c, origin)?;
            Ok(eval_primitive_output(fid, c.body, c.role, solid, hist))
        }
        FeatureOp::Torus(t) => {
            let (solid, hist) = kernel_torus(t, origin)?;
            Ok(eval_primitive_output(fid, t.body, t.role, solid, hist))
        }
        FeatureOp::Wedge(w) => {
            let (solid, hist) = kernel_wedge(w, origin)?;
            Ok(eval_primitive_output(fid, w.body, w.role, solid, hist))
        }
        FeatureOp::Prism(p) => {
            let (solid, hist) = kernel_prism(p, origin)?;
            Ok(eval_primitive_output(fid, p.body, p.role, solid, hist))
        }
        FeatureOp::Text3d(t) => {
            let (solid, hist) = kernel_text3d(t, origin)?;
            Ok(eval_primitive_output(fid, t.body, t.role, solid, hist))
        }
        FeatureOp::Group(g) => eval_group_feature(fid, g, slots, origin),
        FeatureOp::Align(a) => eval_align_feature(fid, a, slots, origin),
        FeatureOp::DropToWorkplane(d) => eval_drop_to_workplane_feature(fid, d, slots, origin),
        FeatureOp::Hole(h) => eval_hole_feature(fid, h, slots, origin),
        FeatureOp::Fillet(fil) => eval_fillet_feature(fid, fil, slots, origin),
        FeatureOp::Chamfer(ch) => eval_chamfer_feature(
            fid,
            ch.target_body,
            &ch.edges,
            ch.d1_mm,
            ch.d2_mm,
            slots,
            origin,
        ),
        FeatureOp::Draft(dr) => eval_draft_feature(fid, dr, slots, origin),
        FeatureOp::Rib(rb) => eval_rib_feature(fid, rb, slots, ctx.datums, origin),
        FeatureOp::HelixThread(ht) => eval_helix_thread_feature(fid, ht, slots, origin),
        FeatureOp::Shell(sh) => eval_shell_feature(fid, sh, slots, origin),
        FeatureOp::OffsetSolid(off) => eval_offset_solid_feature(fid, off, slots, origin),
        FeatureOp::VariableFillet(vf) => eval_variable_fillet_feature(fid, vf, slots, origin),
        FeatureOp::NurbsSweep(sw) => eval_nurbs_sweep_feature(fid, sw, ctx, origin),
        FeatureOp::NurbsLoft(lf) => eval_nurbs_loft_feature(fid, lf, ctx, origin),
        FeatureOp::LoftSurface(ls) => eval_loft_surface_feature(fid, ls, origin),
        FeatureOp::SweepSurface(ss) => eval_sweep_surface_feature(fid, ss, origin),
        FeatureOp::BoundarySurface(bs) => eval_boundary_surface_feature(fid, bs, slots, origin),
        FeatureOp::SurfaceTrim(st) => eval_surface_trim_feature(fid, st, slots, origin),
        FeatureOp::SurfaceExtend(se) => eval_surface_extend_feature(fid, se, slots, origin),
        FeatureOp::SurfaceKnit(sk) => eval_surface_knit_feature(fid, sk, slots, origin),
        FeatureOp::Thicken(th) => eval_thicken_feature(fid, th, slots, origin),
        FeatureOp::SheetBaseFlange(sb) => eval_sheet_base_flange_feature(fid, sb, origin),
        FeatureOp::SheetEdgeFlange(se) => {
            eval_sheet_edge_flange_feature(fid, se, slots, ctx.sheet_models, origin)
        }
        FeatureOp::SheetHem(sh) => eval_sheet_hem_feature(fid, sh, slots, ctx.sheet_models, origin),
        FeatureOp::SheetJog(sj) => eval_sheet_jog_feature(fid, sj, slots, ctx.sheet_models, origin),
        FeatureOp::Boolean(b) => eval_boolean_feature(fid, b, slots, origin),
        FeatureOp::LinearPattern(lp) => {
            eval_linear_pattern_feature(fid, lp, slots, origin, ctx.parallel, next_auto_body_id)
        }
        FeatureOp::CircularPattern(cp) => {
            eval_circular_pattern_feature(fid, cp, slots, origin, ctx.parallel, next_auto_body_id)
        }
        FeatureOp::Mirror(mir) => eval_mirror_op(fid, mir, slots, origin, next_auto_body_id),
        FeatureOp::DirectEdit {
            target_body,
            op: de_op,
        } => {
            let slot = slots
                .get(target_body)
                .ok_or(FeatureError::MissingBody(*target_body))?;
            let (out_solid, hist) = apply_direct_edit(&slot.solid, &slot.history, de_op, origin)?;
            let mut next_hist = slot.history.clone();
            next_hist.push(hist.clone());
            Ok(EvalOutput {
                updated_bodies: vec![UpdatedBody {
                    id: *target_body,
                    name: None,
                    role: None,
                    solid: out_solid,
                    history: next_hist,
                }],
                emitted_histories: vec![hist],
                ..EvalOutput::empty(fid)
            })
        }
    }
}

fn eval_primitive_output(
    fid: FeatureId,
    body: BodyId,
    role: BodyRole,
    solid: KernelSolid,
    hist: EvolutionHistory,
) -> EvalOutput {
    EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: body,
            name: None,
            role: Some(role),
            solid,
            history: vec![hist.clone()],
        }],
        emitted_histories: vec![hist],
        ..EvalOutput::empty(fid)
    }
}

fn eval_group_feature(
    fid: FeatureId,
    g: &GroupSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    if g.target_bodies.is_empty() {
        return Err(FeatureError::InvalidParameter(format!(
            "group feature {fid} requires at least one target body"
        )));
    }
    let mut seen = BTreeSet::new();
    let mut ordered_ids = Vec::with_capacity(g.target_bodies.len());
    for &bid in &g.target_bodies {
        if seen.insert(bid) {
            ordered_ids.push(bid);
        }
    }

    let mut solid_slots: Vec<(BodyId, &LiveBodySlot)> = Vec::new();
    let mut hole_slots: Vec<(BodyId, &LiveBodySlot)> = Vec::new();
    for &bid in &ordered_ids {
        let slot = slots.get(&bid).ok_or(FeatureError::MissingBody(bid))?;
        match slot.role {
            BodyRole::Solid => solid_slots.push((bid, slot)),
            BodyRole::Hole => hole_slots.push((bid, slot)),
            BodyRole::Surface => {
                return Err(FeatureError::InvalidParameter(format!(
                    "group feature {fid} cannot include open surface body {bid}"
                )));
            }
        }
    }
    if solid_slots.is_empty() {
        return Err(FeatureError::InvalidParameter(format!(
            "group feature {fid} requires at least one Solid body"
        )));
    }

    const GROUP_BBOX_PAD: f64 = 1e-4;
    struct GroupCluster {
        body_id: BodyId,
        solid: KernelSolid,
        bbox: ([f64; 3], [f64; 3]),
        history: Vec<EvolutionHistory>,
    }

    let mut clusters: Vec<GroupCluster> = Vec::with_capacity(solid_slots.len());
    let mut emitted_histories = Vec::new();
    let mut step_counter = origin.step;

    for &(bid, s_slot) in &solid_slots {
        let mut cur_id = bid;
        let mut cur_solid = s_slot.solid.clone();
        let mut cur_bbox = cur_solid.bounding_box()?;
        let mut cur_history = s_slot.history.clone();
        let mut merged_into_primary = false;

        let mut next_clusters: Vec<GroupCluster> = Vec::with_capacity(clusters.len() + 1);
        for (c_idx, cl) in clusters.into_iter().enumerate() {
            if !bboxes_overlap(cl.bbox, cur_bbox, GROUP_BBOX_PAD) {
                next_clusters.push(cl);
                continue;
            }

            let is_primary_target = !merged_into_primary && (c_idx == 0 || cl.body_id == g.body);
            let (op_a, hist_a, op_b, hist_b) = if merged_into_primary {
                (&cur_solid, &cur_history, &cl.solid, &cl.history)
            } else {
                (&cl.solid, &cl.history, &cur_solid, &cur_history)
            };

            let (mut out_solids, mut hist) = kernel_boolean_multi(op_a, op_b, BooleanOp::Union)?;
            if out_solids.len() == 1 {
                let merged_solid = out_solids.pop().ok_or_else(|| {
                    FeatureError::NonManifold("expected single union solid".to_string())
                })?;
                let step_origin = OriginFeature::new(origin.feature_id, step_counter);
                step_counter = step_counter.saturating_add(1);
                enrich_step_history(
                    Some((op_a, hist_a.as_slice())),
                    Some((op_b, hist_b.as_slice())),
                    &merged_solid,
                    step_origin,
                    HistoryRoleKind::Boolean,
                    &mut hist,
                )?;
                let mut combined_hist = hist_a.clone();
                combined_hist.push(hist.clone());
                emitted_histories.push(hist);

                if cl.body_id == g.body || (!merged_into_primary && cur_id != g.body) {
                    cur_id = cl.body_id;
                }
                if is_primary_target {
                    merged_into_primary = true;
                }
                cur_solid = merged_solid;
                cur_bbox = cur_solid.bounding_box()?;
                cur_history = combined_hist;
            } else {
                next_clusters.push(cl);
            }
        }

        let cluster = GroupCluster {
            body_id: cur_id,
            solid: cur_solid,
            bbox: cur_bbox,
            history: cur_history,
        };
        if merged_into_primary {
            next_clusters.insert(0, cluster);
        } else {
            next_clusters.push(cluster);
        }
        clusters = next_clusters;
    }

    for &(_, h_slot) in &hole_slots {
        let h_bbox = h_slot.solid.bounding_box()?;
        for cl in &mut clusters {
            if !bboxes_overlap(cl.bbox, h_bbox, GROUP_BBOX_PAD) {
                continue;
            }
            let (next_solid, mut hist) =
                kernel_boolean(&cl.solid, &h_slot.solid, BooleanOp::Difference)?;
            let step_origin = OriginFeature::new(origin.feature_id, step_counter);
            step_counter = step_counter.saturating_add(1);
            enrich_step_history(
                Some((&cl.solid, &cl.history)),
                Some((&h_slot.solid, &h_slot.history)),
                &next_solid,
                step_origin,
                HistoryRoleKind::Boolean,
                &mut hist,
            )?;
            cl.history.push(hist.clone());
            emitted_histories.push(hist);
            cl.solid = next_solid;
            cl.bbox = cl.solid.bounding_box()?;
        }
    }

    let primary_idx = clusters
        .iter()
        .position(|cl| cl.body_id == g.body)
        .unwrap_or(0);
    let group_name = (!g.name.trim().is_empty()).then(|| g.name.clone());
    let mut updated_bodies = Vec::with_capacity(clusters.len());
    let mut kept_ids = BTreeSet::new();
    for (idx, cl) in clusters.into_iter().enumerate() {
        let (id, name) = if idx == primary_idx {
            (g.body, group_name.clone())
        } else {
            (cl.body_id, None)
        };
        kept_ids.insert(id);
        updated_bodies.push(UpdatedBody {
            id,
            name,
            role: Some(BodyRole::Solid),
            solid: cl.solid,
            history: cl.history,
        });
    }

    let removed_bodies: Vec<BodyId> = ordered_ids
        .into_iter()
        .filter(|bid| !kept_ids.contains(bid))
        .collect();

    Ok(EvalOutput {
        updated_bodies,
        removed_bodies,
        emitted_histories,
        ..EvalOutput::empty(fid)
    })
}

fn eval_align_feature(
    fid: FeatureId,
    a: &AlignSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    if a.bodies.is_empty() {
        return Err(FeatureError::InvalidParameter(format!(
            "align feature {fid} requires at least one body"
        )));
    }
    let mut seen = BTreeSet::new();
    let mut ordered_ids = Vec::with_capacity(a.bodies.len());
    for &bid in &a.bodies {
        if seen.insert(bid) {
            ordered_ids.push(bid);
        }
    }

    let mut bboxes: Vec<(BodyId, [f64; 3], [f64; 3])> = Vec::with_capacity(ordered_ids.len());
    let mut group_min = [f64::INFINITY; 3];
    let mut group_max = [f64::NEG_INFINITY; 3];
    for &bid in &ordered_ids {
        let slot = slots.get(&bid).ok_or(FeatureError::MissingBody(bid))?;
        let (bmin, bmax) = slot.solid.bounding_box()?;
        for k in 0..3 {
            group_min[k] = group_min[k].min(bmin[k]);
            group_max[k] = group_max[k].max(bmax[k]);
        }
        bboxes.push((bid, bmin, bmax));
    }

    let group_center = [
        0.5 * (group_min[0] + group_max[0]),
        0.5 * (group_min[1] + group_max[1]),
        0.5 * (group_min[2] + group_max[2]),
    ];
    let modes = [a.axis_x, a.axis_y, a.axis_z];

    let mut updated_bodies = Vec::new();
    let mut emitted_histories = Vec::new();
    for (idx, (bid, bmin, bmax)) in bboxes.into_iter().enumerate() {
        let mut delta = [0.0; 3];
        for k in 0..3 {
            if let Some(mode) = modes[k] {
                delta[k] = match mode {
                    AlignMode::Min => group_min[k] - bmin[k],
                    AlignMode::Center => group_center[k] - 0.5 * (bmin[k] + bmax[k]),
                    AlignMode::Max => group_max[k] - bmax[k],
                };
            }
        }
        if delta[0].abs() <= 1e-12 && delta[1].abs() <= 1e-12 && delta[2].abs() <= 1e-12 {
            continue;
        }
        let slot = slots.get(&bid).ok_or(FeatureError::MissingBody(bid))?;
        let step_origin =
            OriginFeature::new(origin.feature_id, origin.step.saturating_add(idx as u32));
        let (out_solid, hist) = transform_solid(
            &slot.solid,
            &KernelTransform::translation(delta),
            step_origin,
        )?;
        let mut next_hist = slot.history.clone();
        next_hist.push(hist.clone());
        updated_bodies.push(UpdatedBody {
            id: bid,
            name: None,
            role: None,
            solid: out_solid,
            history: next_hist,
        });
        emitted_histories.push(hist);
    }

    Ok(EvalOutput {
        updated_bodies,
        emitted_histories,
        ..EvalOutput::empty(fid)
    })
}

fn eval_drop_to_workplane_feature(
    fid: FeatureId,
    d: &DropToWorkplaneSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    if !d.plane_z.is_finite() {
        return Err(FeatureError::InvalidParameter(format!(
            "drop_to_workplane feature {fid} plane_z must be finite, got {}",
            d.plane_z
        )));
    }
    let slot = slots
        .get(&d.body)
        .ok_or(FeatureError::MissingBody(d.body))?;
    let (bmin, _) = slot.solid.bounding_box()?;
    let dz = d.plane_z - bmin[2];
    if dz.abs() <= 1e-12 {
        return Ok(EvalOutput::empty(fid));
    }
    let (out_solid, hist) = transform_solid(
        &slot.solid,
        &KernelTransform::translation([0.0, 0.0, dz]),
        origin,
    )?;
    let mut next_hist = slot.history.clone();
    next_hist.push(hist.clone());
    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: d.body,
            name: None,
            role: None,
            solid: out_solid,
            history: next_hist,
        }],
        emitted_histories: vec![hist],
        ..EvalOutput::empty(fid)
    })
}

fn eval_extrude_feature(
    fid: FeatureId,
    ex: &ExtrudeOp,
    ctx: &WaveEvalCtx<'_>,
) -> Result<EvalOutput, FeatureError> {
    let origin = OriginFeature::new(fid.0, 0);
    let base_profile = resolve_extrude_profile(ex, ctx)?;
    let profile = if let Some(t) = ex.thin_wall_mm {
        if !t.is_finite() || t <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "extrude {fid} thin_wall_mm must be finite and positive, got {t}"
            )));
        }
        // Open sketches are already thickened in `resolve_extrude_profile`.
        if base_profile.holes.is_empty() && is_open_sketch_profile(&ex.profile, ctx.sketches) {
            base_profile
        } else {
            make_thin_wall_profile(&base_profile, t)?
        }
    } else {
        base_profile
    };

    let norm_profile = profile.validate_and_normalize()?;
    let n_hat = norm_profile.plane_normal()?;

    let (work_profile, effective_dist, effective_sym) = match &ex.end_condition {
        ExtrudeEndCondition::Blind => {
            if let Some(d_neg) = ex.neg_depth {
                if !d_neg.is_finite() || d_neg < 0.0 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "extrude {fid} neg_depth must be finite and non-negative, got {d_neg}"
                    )));
                }
                if ex.symmetric && d_neg > 0.0 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "extrude {fid} cannot combine symmetric=true with positive neg_depth"
                    )));
                }
                if d_neg > 0.0 {
                    let shifted = shift_profile_along_normal(&norm_profile, -d_neg)?;
                    (shifted, ex.distance_mm + d_neg, false)
                } else {
                    (norm_profile, ex.distance_mm, ex.symmetric)
                }
            } else {
                (norm_profile, ex.distance_mm, ex.symmetric)
            }
        }
        ExtrudeEndCondition::ThroughAll => {
            let target_bid = match ex.target {
                FeatureTargetBody::MergeInto(bid) | FeatureTargetBody::NewBody(bid) => bid,
            };
            if let Some(base) = ctx.slots.get(&target_bid) {
                let mut s_min = f64::INFINITY;
                let mut s_max = f64::NEG_INFINITY;
                for vid in base.solid.vertex_ids() {
                    if let Some(v) = base.solid.model.vertices.get(vid) {
                        let p = v.point;
                        let s = (p[0] - norm_profile.plane_origin[0]) * n_hat[0]
                            + (p[1] - norm_profile.plane_origin[1]) * n_hat[1]
                            + (p[2] - norm_profile.plane_origin[2]) * n_hat[2];
                        s_min = s_min.min(s);
                        s_max = s_max.max(s);
                    }
                }
                if !s_min.is_finite() || !s_max.is_finite() {
                    (norm_profile, ex.distance_mm.max(1.0), ex.symmetric)
                } else if ex.symmetric {
                    let lo = s_min.min(0.0) - 1.0;
                    let hi = s_max.max(0.0) + 1.0;
                    let shifted = shift_profile_along_normal(&norm_profile, lo)?;
                    (shifted, hi - lo, false)
                } else if s_max > 0.0 {
                    (norm_profile, s_max + 1.0, false)
                } else {
                    let lo = s_min - 1.0;
                    let shifted = shift_profile_along_normal(&norm_profile, lo)?;
                    (shifted, (-lo).max(1.0), false)
                }
            } else {
                if ex.distance_mm <= 0.0 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "extrude {fid} ThroughAll without existing target body requires positive distance_mm"
                    )));
                }
                (norm_profile, ex.distance_mm, ex.symmetric)
            }
        }
        ExtrudeEndCondition::UpToFace(selector) => {
            let target_bid = match ex.target {
                FeatureTargetBody::MergeInto(bid) => bid,
                FeatureTargetBody::NewBody(bid) => bid,
            };
            let base = ctx
                .slots
                .get(&target_bid)
                .ok_or(FeatureError::MissingBody(target_bid))?;
            let face_id = resolve_face_selector(&base.solid, &base.history, selector, fid)?;
            let (face_origin, face_normal) = base.solid.face_plane_info(face_id)?;
            let denom =
                n_hat[0] * face_normal[0] + n_hat[1] * face_normal[1] + n_hat[2] * face_normal[2];
            if denom.abs() <= 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "extrude {fid} UpToFace target plane is perpendicular to extrusion normal"
                )));
            }
            let delta = [
                face_origin[0] - norm_profile.plane_origin[0],
                face_origin[1] - norm_profile.plane_origin[1],
                face_origin[2] - norm_profile.plane_origin[2],
            ];
            let signed_dist =
                (delta[0] * face_normal[0] + delta[1] * face_normal[1] + delta[2] * face_normal[2])
                    / denom;
            if !signed_dist.is_finite() || signed_dist.abs() <= 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "extrude {fid} UpToFace target plane coincides with sketch plane (dist={signed_dist})"
                )));
            }
            if signed_dist > 0.0 {
                (norm_profile, signed_dist, false)
            } else {
                let shifted = shift_profile_along_normal(&norm_profile, signed_dist)?;
                (shifted, -signed_dist, false)
            }
        }
    };

    let (tool_solid, tool_hist) = if let Some(draft_deg) = ex.draft_deg {
        kernel_extrude_drafted(
            &work_profile,
            effective_dist,
            effective_sym,
            draft_deg,
            origin,
        )?
    } else {
        kernel_extrude(
            &work_profile,
            ExtrudeConfig::new(effective_dist, effective_sym, origin),
        )?
    };

    apply_generative_target(
        ex.target, ex.cut, ex.role, fid, origin, tool_solid, tool_hist, ctx.slots,
    )
}

fn is_open_sketch_profile(source: &ProfileSource, sketches: &BTreeMap<String, Sketch2d>) -> bool {
    let ProfileSource::Sketch { name, .. } = source else {
        return false;
    };
    let Some(sk) = sketches.get(name) else {
        return false;
    };
    calibr_sketch::extract_profiles(sk)
        .map(|p| p.is_empty())
        .unwrap_or(true)
}

fn resolve_extrude_profile(
    ex: &ExtrudeOp,
    ctx: &WaveEvalCtx<'_>,
) -> Result<Profile2d, FeatureError> {
    if let Some(t) = ex.thin_wall_mm
        && let ProfileSource::Sketch { name, .. } = &ex.profile
        && let Some(sk) = ctx.sketches.get(name)
        && is_open_sketch_profile(&ex.profile, ctx.sketches)
    {
        return thicken_open_sketch(sk, t);
    }
    resolve_profile(&ex.profile, ctx.sketch_registry, ctx.sketches, ctx.datums)
}

fn thicken_open_sketch(
    sketch: &Sketch2d,
    wall_thickness_mm: f64,
) -> Result<Profile2d, FeatureError> {
    if !wall_thickness_mm.is_finite() || wall_thickness_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "thin_wall_mm must be finite and positive, got {wall_thickness_mm}"
        )));
    }
    let mut raw_lines: Vec<([f64; 2], [f64; 2])> = Vec::new();
    for seg in sketch.segments.values() {
        if seg.is_construction {
            continue;
        }
        if let SketchSegmentKind::Line { start, end } = seg.kind {
            raw_lines.push((start, end));
        }
    }
    if raw_lines.is_empty() {
        return Err(FeatureError::InvalidParameter(
            "open sketch thin-wall extrude requires at least one non-construction line segment"
                .to_string(),
        ));
    }

    // Chain connected line segments into an ordered polyline.
    let mut chain: Vec<[f64; 2]> = vec![raw_lines[0].0, raw_lines[0].1];
    let mut used = vec![false; raw_lines.len()];
    used[0] = true;
    loop {
        let mut extended = false;
        let tail = chain[chain.len() - 1];
        for (idx, &(a, b)) in raw_lines.iter().enumerate() {
            if used[idx] {
                continue;
            }
            if (a[0] - tail[0]).hypot(a[1] - tail[1]) <= 1e-6 {
                chain.push(b);
                used[idx] = true;
                extended = true;
                break;
            } else if (b[0] - tail[0]).hypot(b[1] - tail[1]) <= 1e-6 {
                chain.push(a);
                used[idx] = true;
                extended = true;
                break;
            }
        }
        if !extended {
            break;
        }
    }

    let half_t = 0.5 * wall_thickness_mm;
    let m = chain.len();
    let mut left_side: Vec<[f64; 2]> = Vec::with_capacity(m);
    let mut right_side: Vec<[f64; 2]> = Vec::with_capacity(m);
    for i in 0..m {
        let n_avg = if i == 0 {
            seg_left_normal(chain[0], chain[1])?
        } else if i + 1 == m {
            seg_left_normal(chain[m - 2], chain[m - 1])?
        } else {
            let n0 = seg_left_normal(chain[i - 1], chain[i])?;
            let n1 = seg_left_normal(chain[i], chain[i + 1])?;
            let sx = n0[0] + n1[0];
            let sy = n0[1] + n1[1];
            let len = sx.hypot(sy);
            if len <= 1e-9 {
                n0
            } else {
                let cos_half = (n0[0] * sx + n0[1] * sy) / len;
                let scale = if cos_half.abs() > 0.2 {
                    1.0 / cos_half
                } else {
                    1.0
                };
                [(sx / len) * scale, (sy / len) * scale]
            }
        };
        left_side.push([
            chain[i][0] + half_t * n_avg[0],
            chain[i][1] + half_t * n_avg[1],
        ]);
        right_side.push([
            chain[i][0] - half_t * n_avg[0],
            chain[i][1] - half_t * n_avg[1],
        ]);
    }

    let mut poly = Vec::with_capacity(2 * m);
    poly.extend_from_slice(&right_side);
    for p in left_side.into_iter().rev() {
        poly.push(p);
    }
    let outer = ProfileLoop2d::polygon(&poly)?;
    Ok(Profile2d::new(
        sketch.plane.origin,
        sketch.plane.u_axis,
        sketch.plane.v_axis,
        outer,
        Vec::new(),
    )?)
}

fn seg_left_normal(a: [f64; 2], b: [f64; 2]) -> Result<[f64; 2], FeatureError> {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len = dx.hypot(dy);
    if len <= 1e-9 {
        return Err(FeatureError::InvalidParameter(
            "degenerate zero-length segment in open thin-wall sketch".to_string(),
        ));
    }
    Ok([-dy / len, dx / len])
}

fn eval_revolve_feature(
    fid: FeatureId,
    rev: &RevolveOp,
    ctx: &WaveEvalCtx<'_>,
) -> Result<EvalOutput, FeatureError> {
    let origin = OriginFeature::new(fid.0, 0);
    let profile = resolve_profile(&rev.profile, ctx.sketch_registry, ctx.sketches, ctx.datums)?;
    let (tool_solid, tool_hist) = kernel_revolve(
        &profile,
        RevolveConfig::new(rev.axis_origin_mm, rev.axis_dir, rev.angle_rad, origin),
    )?;

    apply_generative_target(
        rev.target, rev.cut, rev.role, fid, origin, tool_solid, tool_hist, ctx.slots,
    )
}

#[allow(clippy::too_many_arguments)]
fn apply_generative_target(
    target: FeatureTargetBody,
    cut: bool,
    role: BodyRole,
    fid: FeatureId,
    origin: OriginFeature,
    tool_solid: KernelSolid,
    tool_hist: EvolutionHistory,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
) -> Result<EvalOutput, FeatureError> {
    match target {
        FeatureTargetBody::NewBody(bid) => {
            if cut {
                return Err(FeatureError::InvalidParameter(format!(
                    "cut feature {fid} cannot target NewBody({bid})"
                )));
            }
            Ok(EvalOutput {
                updated_bodies: vec![UpdatedBody {
                    id: bid,
                    name: None,
                    role: Some(role),
                    solid: tool_solid,
                    history: vec![tool_hist.clone()],
                }],
                emitted_histories: vec![tool_hist],
                ..EvalOutput::empty(fid)
            })
        }
        FeatureTargetBody::MergeInto(bid) => {
            let Some(base) = slots.get(&bid) else {
                if cut {
                    return Err(FeatureError::MissingBody(bid));
                }
                return Ok(EvalOutput {
                    updated_bodies: vec![UpdatedBody {
                        id: bid,
                        name: None,
                        role: Some(role),
                        solid: tool_solid,
                        history: vec![tool_hist.clone()],
                    }],
                    emitted_histories: vec![tool_hist],
                    ..EvalOutput::empty(fid)
                });
            };

            let bool_op = if cut {
                BooleanOp::Difference
            } else {
                BooleanOp::Union
            };
            let tool_chain = [tool_hist.clone()];
            let (out_solid, mut bool_hist) = kernel_boolean(&base.solid, &tool_solid, bool_op)?;
            let step_origin = OriginFeature::new(origin.feature_id, origin.step.saturating_add(1));
            enrich_step_history(
                Some((&base.solid, &base.history)),
                Some((&tool_solid, &tool_chain)),
                &out_solid,
                step_origin,
                HistoryRoleKind::Boolean,
                &mut bool_hist,
            )?;
            let mut next_chain = base.history.clone();
            next_chain.push(bool_hist.clone());
            Ok(EvalOutput {
                updated_bodies: vec![UpdatedBody {
                    id: bid,
                    name: None,
                    role: None,
                    solid: out_solid,
                    history: next_chain,
                }],
                emitted_histories: vec![tool_hist, bool_hist],
                ..EvalOutput::empty(fid)
            })
        }
    }
}

fn eval_hole_feature(
    fid: FeatureId,
    h: &HoleOp,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&h.target_body)
        .ok_or(FeatureError::MissingBody(h.target_body))?;

    let (entry_point, direction) = if let Some(anchor) = &h.on_face {
        let face_id = base.solid.resolve_face_anchor(&base.history, anchor, fid)?;
        let (face_origin, out_normal) = base.solid.face_plane_info(face_id)?;
        let sig = base.solid.face_signature(face_id)?;

        let mut entry = h.entry_point_mm.unwrap_or(sig.centroid);
        if let Some(uv_off) = h.face_offset_uv_mm {
            let (prof, _) = base.solid.planar_face_profile(face_id)?;
            entry[0] += uv_off[0] * prof.u_axis[0] + uv_off[1] * prof.v_axis[0];
            entry[1] += uv_off[0] * prof.u_axis[1] + uv_off[1] * prof.v_axis[1];
            entry[2] += uv_off[0] * prof.u_axis[2] + uv_off[1] * prof.v_axis[2];
        }
        // Project explicit/offset entry point cleanly onto the resolved entry plane.
        let dist_to_plane = (entry[0] - face_origin[0]) * out_normal[0]
            + (entry[1] - face_origin[1]) * out_normal[1]
            + (entry[2] - face_origin[2]) * out_normal[2];
        entry = [
            entry[0] - dist_to_plane * out_normal[0],
            entry[1] - dist_to_plane * out_normal[1],
            entry[2] - dist_to_plane * out_normal[2],
        ];
        let dir = h
            .direction
            .unwrap_or([-out_normal[0], -out_normal[1], -out_normal[2]]);
        (entry, dir)
    } else {
        let entry = h.entry_point_mm.ok_or_else(|| {
            FeatureError::InvalidParameter(format!("hole {fid} missing entry_point_mm"))
        })?;
        let dir = h.direction.ok_or_else(|| {
            FeatureError::InvalidParameter(format!("hole {fid} missing direction"))
        })?;
        (entry, dir)
    };

    let mut tapped_meta: Option<TappedHoleMetadata> = None;
    let (bore_diameter_mm, front_seat_depth_mm, is_blind) = match h.kind {
        HoleKindSpec::Simple {
            diameter_mm,
            depth_mm,
            ..
        } => (diameter_mm, 0.0, depth_mm.is_some()),
        HoleKindSpec::Counterbore {
            diameter_mm,
            depth_mm,
            cbore_depth_mm,
            ..
        } => (diameter_mm, cbore_depth_mm.max(0.0), depth_mm.is_some()),
        HoleKindSpec::Countersink {
            diameter_mm,
            depth_mm,
            csink_diameter_mm,
            csink_angle_rad,
        } => {
            let half_tan = (0.5 * csink_angle_rad).tan();
            let front = if half_tan.is_finite() && half_tan > 1e-6 {
                (0.5 * (csink_diameter_mm - diameter_mm) / half_tan).max(0.0)
            } else {
                0.0
            };
            (diameter_mm, front, depth_mm.is_some())
        }
        HoleKindSpec::Tapped {
            minor_diameter_mm,
            depth_mm,
            ..
        } => (minor_diameter_mm, 0.0, depth_mm.is_some()),
        HoleKindSpec::Teardrop {
            diameter_mm,
            depth_mm,
            ..
        } => (diameter_mm, 0.0, depth_mm.is_some()),
    };

    if h.far_side_seat.is_some() && is_blind {
        return Err(FeatureError::InvalidParameter(format!(
            "hole {fid} cannot specify a far_side_seat on a blind hole"
        )));
    }

    let (out_solid, hist) = match h.kind {
        HoleKindSpec::Simple {
            diameter_mm,
            depth_mm,
            tip_angle_rad,
        } => kernel_hole(
            &base.solid,
            HoleSpec::new(
                entry_point,
                direction,
                HoleKind::Simple {
                    diameter: diameter_mm,
                    depth: depth_mm,
                    tip_angle: tip_angle_rad,
                },
                origin,
            ),
        )?,
        HoleKindSpec::Counterbore {
            diameter_mm,
            depth_mm,
            cbore_diameter_mm,
            cbore_depth_mm,
        } => kernel_hole(
            &base.solid,
            HoleSpec::new(
                entry_point,
                direction,
                HoleKind::Counterbore {
                    diameter: diameter_mm,
                    depth: depth_mm,
                    cbore_diameter: cbore_diameter_mm,
                    cbore_depth: cbore_depth_mm,
                },
                origin,
            ),
        )?,
        HoleKindSpec::Countersink {
            diameter_mm,
            depth_mm,
            csink_diameter_mm,
            csink_angle_rad,
        } => kernel_hole(
            &base.solid,
            HoleSpec::new(
                entry_point,
                direction,
                HoleKind::Countersink {
                    diameter: diameter_mm,
                    depth: depth_mm,
                    csink_diameter: csink_diameter_mm,
                    csink_angle: csink_angle_rad,
                },
                origin,
            ),
        )?,
        HoleKindSpec::Tapped {
            pitch_mm,
            minor_diameter_mm,
            depth_mm,
        } => {
            if !pitch_mm.is_finite() || pitch_mm <= 0.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "tapped hole {fid} pitch_mm must be finite and positive, got {pitch_mm}"
                )));
            }
            if !minor_diameter_mm.is_finite() || minor_diameter_mm <= 0.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "tapped hole {fid} minor_diameter_mm must be finite and positive, got {minor_diameter_mm}"
                )));
            }
            tapped_meta = Some(TappedHoleMetadata {
                feature_id: fid,
                pitch_mm,
                minor_diameter_mm,
                depth_mm,
                entry_point_mm: entry_point,
                direction,
            });
            kernel_hole(
                &base.solid,
                HoleSpec::new(
                    entry_point,
                    direction,
                    HoleKind::Simple {
                        diameter: minor_diameter_mm,
                        depth: depth_mm,
                        tip_angle: None,
                    },
                    origin,
                ),
            )?
        }
        HoleKindSpec::Teardrop {
            diameter_mm,
            depth_mm,
            overhang_angle_deg,
            up_axis,
        } => kernel_teardrop_hole(
            &base.solid,
            entry_point,
            direction,
            diameter_mm,
            depth_mm,
            overhang_angle_deg,
            up_axis,
            origin,
        )?,
    };

    let mut output = if let Some(seat) = h.far_side_seat {
        let mut hist_1 = hist;
        enrich_step_history(
            Some((&base.solid, &base.history)),
            None,
            &out_solid,
            origin,
            HistoryRoleKind::Boolean,
            &mut hist_1,
        )?;
        let mut mid_chain = base.history.clone();
        mid_chain.push(hist_1.clone());

        let step_origin = OriginFeature::new(origin.feature_id, origin.step.saturating_add(1));
        let (final_solid, mut hist_2) = kernel_far_side_seat(
            &base.solid,
            &out_solid,
            entry_point,
            direction,
            bore_diameter_mm,
            front_seat_depth_mm,
            seat,
            step_origin,
        )?;
        enrich_step_history(
            Some((&out_solid, &mid_chain)),
            None,
            &final_solid,
            step_origin,
            HistoryRoleKind::Boolean,
            &mut hist_2,
        )?;
        let mut next_chain = mid_chain;
        next_chain.push(hist_2.clone());
        EvalOutput {
            updated_bodies: vec![UpdatedBody {
                id: h.target_body,
                name: None,
                role: None,
                solid: final_solid,
                history: next_chain,
            }],
            emitted_histories: vec![hist_1, hist_2],
            ..EvalOutput::empty(fid)
        }
    } else {
        finalize_single_body_edit(
            fid,
            h.target_body,
            base,
            out_solid,
            hist,
            origin,
            HistoryRoleKind::Boolean,
        )?
    };
    if let Some(meta) = tapped_meta {
        output.emitted_tapped_hole = Some((h.target_body, meta));
    }
    Ok(output)
}

fn eval_fillet_feature(
    fid: FeatureId,
    fil: &FilletOp,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&fil.target_body)
        .ok_or(FeatureError::MissingBody(fil.target_body))?;
    let edge_ids = resolve_edge_selection(&base.solid, &base.history, &fil.edges, fid)?;
    let (out_solid, hist) = kernel_fillet(&base.solid, &edge_ids, fil.radius_mm)?;
    finalize_single_body_edit(
        fid,
        fil.target_body,
        base,
        out_solid,
        hist,
        origin,
        HistoryRoleKind::Blend,
    )
}

fn eval_chamfer_feature(
    fid: FeatureId,
    target_body: BodyId,
    edges: &EdgeSelection,
    d1_mm: f64,
    d2_mm: f64,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&target_body)
        .ok_or(FeatureError::MissingBody(target_body))?;
    let edge_ids = resolve_edge_selection(&base.solid, &base.history, edges, fid)?;
    let (out_solid, hist) = kernel_chamfer(&base.solid, &edge_ids, d1_mm, d2_mm)?;
    finalize_single_body_edit(
        fid,
        target_body,
        base,
        out_solid,
        hist,
        origin,
        HistoryRoleKind::Blend,
    )
}

fn eval_shell_feature(
    fid: FeatureId,
    sh: &ShellSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&sh.body)
        .ok_or(FeatureError::MissingBody(sh.body))?;
    let mut open_faces = Vec::with_capacity(sh.open_faces.len());
    for sel in &sh.open_faces {
        open_faces.push(resolve_face_selector(&base.solid, &base.history, sel, fid)?);
    }
    open_faces.sort();
    open_faces.dedup();
    let (out_solid, hist) = kernel_shell(&base.solid, sh.thickness, &open_faces)?;
    finalize_single_body_edit(
        fid,
        sh.body,
        base,
        out_solid,
        hist,
        origin,
        HistoryRoleKind::Shell,
    )
}

fn eval_offset_solid_feature(
    fid: FeatureId,
    off: &OffsetSolidSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&off.body)
        .ok_or(FeatureError::MissingBody(off.body))?;
    let (out_solid, hist) = kernel_offset_solid(&base.solid, off.distance)?;
    finalize_single_body_edit(
        fid,
        off.body,
        base,
        out_solid,
        hist,
        origin,
        HistoryRoleKind::Offset,
    )
}

fn eval_variable_fillet_feature(
    fid: FeatureId,
    vf: &VariableFilletSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&vf.body)
        .ok_or(FeatureError::MissingBody(vf.body))?;
    if vf.edge_laws.is_empty() {
        return Err(FeatureError::InvalidParameter(format!(
            "variable fillet feature {fid} requires at least one edge law"
        )));
    }
    let mut resolved = Vec::new();
    for (sel, law) in &vf.edge_laws {
        for eid in resolve_edge_selector(&base.solid, &base.history, sel, fid)? {
            resolved.push((eid, law.clone()));
        }
    }
    let (out_solid, hist) = kernel_variable_fillet(&base.solid, &resolved)?;
    finalize_single_body_edit(
        fid,
        vf.body,
        base,
        out_solid,
        hist,
        origin,
        HistoryRoleKind::Blend,
    )
}

fn eval_nurbs_sweep_feature(
    fid: FeatureId,
    sw: &NurbsSweepFeatureSpec,
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let (tool_solid, mut tool_hist) = if !sw.path_sketches.is_empty() {
        let profile = if let Some(sketch_name) = &sw.profile_sketch {
            resolve_profile(
                &ProfileSource::Sketch {
                    name: sketch_name.clone(),
                    region_index: 0,
                },
                ctx.sketch_registry,
                ctx.sketches,
                ctx.datums,
            )?
        } else {
            nurbs_section_to_profile2d(&sw.profile)?
        };
        let spine = build_path_chain_from_sketches(
            &sw.path_sketches,
            ctx.sketch_registry,
            ctx.sketches,
            ctx.datums,
        )?;
        if sw.closed_spine && !spine.is_closed() {
            return Err(FeatureError::InvalidParameter(format!(
                "nurbs_sweep {fid} closed_spine=true but lifted path_sketches chain is open"
            )));
        }
        kernel_sweep_profile_chain_solid(&profile, &spine, sw.spine_samples)?
    } else {
        let resolved_spec;
        let effective = if let Some(sketch_name) = &sw.profile_sketch {
            let prof = resolve_profile(
                &ProfileSource::Sketch {
                    name: sketch_name.clone(),
                    region_index: 0,
                },
                ctx.sketch_registry,
                ctx.sketches,
                ctx.datums,
            )?;
            let section = profile2d_to_nurbs_section(&prof, true)?;
            let mut cloned = sw.clone();
            cloned.profile = section;
            resolved_spec = cloned;
            &resolved_spec
        } else {
            sw
        };
        kernel_nurbs_sweep(effective)?
    };
    enrich_step_history(
        None,
        None,
        &tool_solid,
        origin,
        HistoryRoleKind::Sweep,
        &mut tool_hist,
    )?;
    apply_generative_target(
        sw.target,
        sw.cut,
        BodyRole::Solid,
        fid,
        origin,
        tool_solid,
        tool_hist,
        ctx.slots,
    )
}

fn nurbs_section_to_profile2d(spec: &NurbsSectionSpec) -> Result<Profile2d, FeatureError> {
    match spec {
        NurbsSectionSpec::Circle {
            center_mm,
            u_axis,
            v_axis,
            radius_mm,
        } => {
            if !radius_mm.is_finite() || *radius_mm <= 0.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "sweep circle radius_mm must be finite and positive, got {radius_mm}"
                )));
            }
            let loop_2d = ProfileLoop2d::circle([center_mm[0], center_mm[1]], *radius_mm)?;
            Ok(Profile2d::new(
                [0.0, 0.0, 0.0],
                *u_axis,
                *v_axis,
                loop_2d,
                Vec::new(),
            )?)
        }
        NurbsSectionSpec::Points { points_mm, .. } => {
            if points_mm.len() < 3 {
                return Err(FeatureError::InvalidParameter(format!(
                    "sweep profile requires at least 3 points, got {}",
                    points_mm.len()
                )));
            }
            for &p in points_mm {
                if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                    return Err(FeatureError::InvalidParameter(
                        "sweep profile point contains non-finite coordinates".to_string(),
                    ));
                }
            }
            let mut pts2: Vec<[f64; 2]> = points_mm.iter().map(|p| [p[0], p[1]]).collect();
            if pts2.len() > 3
                && (pts2[0][0] - pts2[pts2.len() - 1][0])
                    .hypot(pts2[0][1] - pts2[pts2.len() - 1][1])
                    <= 1e-7
            {
                pts2.pop();
            }
            let mut area2 = 0.0;
            for i in 0..pts2.len() {
                let a = pts2[i];
                let b = pts2[(i + 1) % pts2.len()];
                area2 += a[0] * b[1] - b[0] * a[1];
            }
            if area2 < 0.0 {
                pts2.reverse();
            }
            let outer = ProfileLoop2d::polygon(&pts2)?;
            Ok(Profile2d::xy(outer, Vec::new())?)
        }
    }
}

fn build_path_chain_from_sketches(
    path_sketches: &[String],
    sketch_registry: &BTreeMap<String, ProfileSource>,
    sketches: &BTreeMap<String, Sketch2d>,
    datums: &DatumRegistry,
) -> Result<PathChain, FeatureError> {
    let mut raw_segments: Vec<PathSegment3d> = Vec::new();
    for sketch_name in path_sketches {
        if let Some(sk) = sketches.get(sketch_name) {
            let plane = sk.plane;
            let mut count = 0usize;
            for seg in sk.segments.values() {
                if seg.is_construction {
                    continue;
                }
                for pseg in sketch_kind_to_profile_segments(&seg.kind)? {
                    raw_segments.push(PathSegment3d::Sketch2d {
                        segment: pseg,
                        plane_origin: plane.origin,
                        u_axis: plane.u_axis,
                        v_axis: plane.v_axis,
                    });
                    count += 1;
                }
            }
            if count == 0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "path sketch `{sketch_name}` contains no non-construction segments"
                )));
            }
        } else if sketch_registry.contains_key(sketch_name) {
            let prof = resolve_profile(
                &ProfileSource::Sketch {
                    name: sketch_name.clone(),
                    region_index: 0,
                },
                sketch_registry,
                sketches,
                datums,
            )?;
            for pseg in prof.outer.segments {
                raw_segments.push(PathSegment3d::Sketch2d {
                    segment: pseg,
                    plane_origin: prof.plane_origin,
                    u_axis: prof.u_axis,
                    v_axis: prof.v_axis,
                });
            }
        } else {
            return Err(FeatureError::MissingSketch(sketch_name.clone()));
        }
    }

    if raw_segments.len() >= 2 {
        let (s0, e0) = path_sketch_segment_endpoints(&raw_segments[0])?;
        let (s1, e1) = path_sketch_segment_endpoints(&raw_segments[1])?;
        let d0_fwd = dist3(e0, s1).min(dist3(e0, e1));
        let d0_rev = dist3(s0, s1).min(dist3(s0, e1));
        if d0_fwd > 1e-5 && d0_rev <= 1e-5 {
            flip_path_sketch_segment(&mut raw_segments[0]);
        }
    }

    for i in 1..raw_segments.len() {
        let (_, prev_end) = path_sketch_segment_endpoints(&raw_segments[i - 1])?;
        let (cur_start, cur_end) = path_sketch_segment_endpoints(&raw_segments[i])?;
        if dist3(cur_start, prev_end) > 1e-5 && dist3(cur_end, prev_end) <= 1e-5 {
            flip_path_sketch_segment(&mut raw_segments[i]);
        }
    }

    Ok(PathChain::new(raw_segments)?)
}

fn sketch_kind_to_profile_segments(
    kind: &SketchSegmentKind,
) -> Result<Vec<ProfileSegment2d>, FeatureError> {
    kind.validate()?;
    match kind {
        SketchSegmentKind::Line { start, end } => Ok(vec![ProfileSegment2d::Line {
            start: *start,
            end: *end,
        }]),
        SketchSegmentKind::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => Ok(vec![ProfileSegment2d::Arc {
            center: *center,
            radius: *radius,
            start_angle: *start_angle,
            sweep: *sweep,
        }]),
        SketchSegmentKind::Circle { center, radius } => Ok(vec![ProfileSegment2d::Circle {
            center: *center,
            radius: *radius,
            ccw: true,
        }]),
        SketchSegmentKind::Nurbs(nc) => Ok(vec![ProfileSegment2d::Nurbs(nc.clone())]),
        SketchSegmentKind::Ellipse {
            center,
            major_end,
            minor_radius,
        } => {
            let dx = major_end[0] - center[0];
            let dy = major_end[1] - center[1];
            let a = dx.hypot(dy);
            let u_hat = [dx / a, dy / a];
            let v_hat = [-u_hat[1], u_hat[0]];
            let b = *minor_radius;
            let w = FRAC_1_SQRT_2;
            let local_pts: [([f64; 2], f64); 9] = [
                ([a, 0.0], 1.0),
                ([a, b], w),
                ([0.0, b], 1.0),
                ([-a, b], w),
                ([-a, 0.0], 1.0),
                ([-a, -b], w),
                ([0.0, -b], 1.0),
                ([a, -b], w),
                ([a, 0.0], 1.0),
            ];
            let mut ctrl_pts = Vec::with_capacity(9);
            for ([lx, ly], wt) in local_pts {
                let px = center[0] + lx * u_hat[0] + ly * v_hat[0];
                let py = center[1] + lx * u_hat[1] + ly * v_hat[1];
                ctrl_pts.push([px * wt, py * wt, wt]);
            }
            let knots = vec![
                0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
            ];
            let nc = NurbsCurve2d::new(2, knots, ctrl_pts).map_err(BrepError::from)?;
            Ok(vec![ProfileSegment2d::Nurbs(nc)])
        }
        SketchSegmentKind::Slot {
            center_a,
            center_b,
            radius,
        } => {
            let dx = center_b[0] - center_a[0];
            let dy = center_b[1] - center_a[1];
            let len = dx.hypot(dy);
            let ux = dx / len;
            let uy = dy / len;
            let nr = [uy, -ux];
            let nl = [-uy, ux];
            let theta = uy.atan2(ux);
            let a_right = [center_a[0] + radius * nr[0], center_a[1] + radius * nr[1]];
            let b_right = [center_b[0] + radius * nr[0], center_b[1] + radius * nr[1]];
            let b_left = [center_b[0] + radius * nl[0], center_b[1] + radius * nl[1]];
            let a_left = [center_a[0] + radius * nl[0], center_a[1] + radius * nl[1]];
            Ok(vec![
                ProfileSegment2d::Line {
                    start: a_right,
                    end: b_right,
                },
                ProfileSegment2d::Arc {
                    center: *center_b,
                    radius: *radius,
                    start_angle: theta - FRAC_PI_2,
                    sweep: PI,
                },
                ProfileSegment2d::Line {
                    start: b_left,
                    end: a_left,
                },
                ProfileSegment2d::Arc {
                    center: *center_a,
                    radius: *radius,
                    start_angle: theta + FRAC_PI_2,
                    sweep: PI,
                },
            ])
        }
        SketchSegmentKind::Polygon {
            center,
            radius,
            sides,
            rotation,
        } => {
            let n = *sides as usize;
            let mut verts = Vec::with_capacity(n);
            for k in 0..n {
                let ang = rotation + (k as f64) * TAU / (n as f64);
                let (s, c) = ang.sin_cos();
                verts.push([center[0] + radius * c, center[1] + radius * s]);
            }
            let mut segs = Vec::with_capacity(n);
            for k in 0..n {
                segs.push(ProfileSegment2d::Line {
                    start: verts[k],
                    end: verts[(k + 1) % n],
                });
            }
            Ok(segs)
        }
    }
}

fn path_sketch_segment_endpoints(
    seg: &PathSegment3d,
) -> Result<([f64; 3], [f64; 3]), FeatureError> {
    match seg {
        PathSegment3d::Sketch2d {
            segment,
            plane_origin,
            u_axis,
            v_axis,
        } => {
            let (d0, d1) = segment.domain();
            let uv0 = segment.eval(d0)?;
            let uv1 = segment.eval(d1)?;
            let lift = |uv: [f64; 2]| -> [f64; 3] {
                [
                    plane_origin[0] + uv[0] * u_axis[0] + uv[1] * v_axis[0],
                    plane_origin[1] + uv[0] * u_axis[1] + uv[1] * v_axis[1],
                    plane_origin[2] + uv[0] * u_axis[2] + uv[1] * v_axis[2],
                ]
            };
            Ok((lift(uv0), lift(uv1)))
        }
        PathSegment3d::Curve {
            curve,
            t_range,
            sense,
        } => {
            let p0 = curve.try_eval(t_range.0)?;
            let p1 = curve.try_eval(t_range.1)?;
            Ok(if *sense { (p0, p1) } else { (p1, p0) })
        }
    }
}

fn flip_path_sketch_segment(seg: &mut PathSegment3d) {
    if let PathSegment3d::Sketch2d { segment, .. } = seg {
        *segment = match std::mem::replace(
            segment,
            ProfileSegment2d::Line {
                start: [0.0, 0.0],
                end: [1.0, 0.0],
            },
        ) {
            ProfileSegment2d::Line { start, end } => ProfileSegment2d::Line {
                start: end,
                end: start,
            },
            ProfileSegment2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => ProfileSegment2d::Arc {
                center,
                radius,
                start_angle: start_angle + sweep,
                sweep: -sweep,
            },
            ProfileSegment2d::Circle {
                center,
                radius,
                ccw,
            } => ProfileSegment2d::Circle {
                center,
                radius,
                ccw: !ccw,
            },
            ProfileSegment2d::Nurbs(nc) => ProfileSegment2d::Nurbs(nc.reverse()),
        };
    }
}

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn eval_nurbs_loft_feature(
    fid: FeatureId,
    lf: &NurbsLoftFeatureSpec,
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let resolved_spec;
    let effective = if !lf.section_sketches.is_empty() {
        let mut sections = Vec::with_capacity(lf.section_sketches.len());
        for sketch_name in &lf.section_sketches {
            let prof = resolve_profile(
                &ProfileSource::Sketch {
                    name: sketch_name.clone(),
                    region_index: 0,
                },
                ctx.sketch_registry,
                ctx.sketches,
                ctx.datums,
            )?;
            sections.push(profile2d_to_nurbs_section(&prof, false)?);
        }
        let mut cloned = lf.clone();
        cloned.sections = sections;
        resolved_spec = cloned;
        &resolved_spec
    } else {
        lf
    };
    let (tool_solid, mut tool_hist) = kernel_nurbs_loft(effective)?;
    enrich_step_history(
        None,
        None,
        &tool_solid,
        origin,
        HistoryRoleKind::Loft,
        &mut tool_hist,
    )?;
    apply_generative_target(
        lf.target,
        lf.cut,
        BodyRole::Solid,
        fid,
        origin,
        tool_solid,
        tool_hist,
        ctx.slots,
    )
}

fn finalize_single_body_edit(
    fid: FeatureId,
    target_body: BodyId,
    base: &LiveBodySlot,
    out_solid: KernelSolid,
    mut hist: EvolutionHistory,
    origin: OriginFeature,
    role_kind: HistoryRoleKind,
) -> Result<EvalOutput, FeatureError> {
    enrich_step_history(
        Some((&base.solid, &base.history)),
        None,
        &out_solid,
        origin,
        role_kind,
        &mut hist,
    )?;
    let mut next_chain = base.history.clone();
    next_chain.push(hist.clone());
    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: target_body,
            name: None,
            role: None,
            solid: out_solid,
            history: next_chain,
        }],
        emitted_histories: vec![hist],
        ..EvalOutput::empty(fid)
    })
}

fn eval_datum_plane_feature(
    fid: FeatureId,
    dp: &DatumPlaneSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    datums: &DatumRegistry,
) -> Result<EvalOutput, FeatureError> {
    if !dp.offset_mm.is_finite() {
        return Err(FeatureError::InvalidParameter(format!(
            "datum_plane {} `{}` offset_mm must be finite, got {}",
            fid, dp.name, dp.offset_mm
        )));
    }
    let (base_origin, u_axis, mut v_axis, mut normal) = match &dp.reference {
        DatumPlaneRef::Xy => (
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ),
        DatumPlaneRef::Xz => (
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ),
        DatumPlaneRef::Yz => (
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ),
        DatumPlaneRef::Face { body, face } => {
            let slot = slots.get(body).ok_or(FeatureError::MissingBody(*body))?;
            let face_id = resolve_face_selector(&slot.solid, &slot.history, face, fid)?;
            let (prof, out_normal) = slot.solid.planar_face_profile(face_id)?;
            (prof.plane_origin, prof.u_axis, prof.v_axis, out_normal)
        }
        DatumPlaneRef::Datum(ref_name) => {
            let parent = datums.planes.get(ref_name).ok_or_else(|| {
                FeatureError::InvalidParameter(format!(
                    "datum_plane {fid} references unknown datum plane `{ref_name}`"
                ))
            })?;
            (
                parent.origin_mm,
                parent.u_axis,
                parent.v_axis,
                parent.normal,
            )
        }
        DatumPlaneRef::Custom {
            origin_mm,
            u_axis,
            v_axis,
        } => {
            let sp = SketchPlaneSpec::Custom {
                origin_mm: *origin_mm,
                u_axis: *u_axis,
                v_axis: *v_axis,
            }
            .to_sketch_plane()?;
            let n = [
                sp.u_axis[1] * sp.v_axis[2] - sp.u_axis[2] * sp.v_axis[1],
                sp.u_axis[2] * sp.v_axis[0] - sp.u_axis[0] * sp.v_axis[2],
                sp.u_axis[0] * sp.v_axis[1] - sp.u_axis[1] * sp.v_axis[0],
            ];
            (sp.origin, sp.u_axis, sp.v_axis, n)
        }
    };

    let origin_mm = [
        base_origin[0] + dp.offset_mm * normal[0],
        base_origin[1] + dp.offset_mm * normal[1],
        base_origin[2] + dp.offset_mm * normal[2],
    ];
    if dp.flip_normal {
        normal = [-normal[0], -normal[1], -normal[2]];
        v_axis = [-v_axis[0], -v_axis[1], -v_axis[2]];
    }

    Ok(EvalOutput {
        emitted_datum_plane: Some(DatumPlane {
            name: dp.name.clone(),
            origin_mm,
            normal,
            u_axis,
            v_axis,
        }),
        ..EvalOutput::empty(fid)
    })
}

fn eval_datum_axis_feature(
    fid: FeatureId,
    da: &DatumAxisSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
) -> Result<EvalOutput, FeatureError> {
    let (origin_mm, raw_dir) = match &da.source {
        DatumAxisSource::TwoPoints { start_mm, end_mm } => (
            *start_mm,
            [
                end_mm[0] - start_mm[0],
                end_mm[1] - start_mm[1],
                end_mm[2] - start_mm[2],
            ],
        ),
        DatumAxisSource::PointDirection {
            origin_mm,
            direction,
        } => (*origin_mm, *direction),
        DatumAxisSource::CylindricalFace { body, face } => {
            let slot = slots.get(body).ok_or(FeatureError::MissingBody(*body))?;
            let face_id = resolve_face_selector(&slot.solid, &slot.history, face, fid)?;
            slot.solid.face_axis_info(face_id)?
        }
    };
    let len = (raw_dir[0] * raw_dir[0] + raw_dir[1] * raw_dir[1] + raw_dir[2] * raw_dir[2]).sqrt();
    if !len.is_finite() || len <= 1e-12 {
        return Err(FeatureError::InvalidParameter(format!(
            "datum_axis {fid} `{}` has degenerate zero-length direction",
            da.name
        )));
    }
    let direction = [raw_dir[0] / len, raw_dir[1] / len, raw_dir[2] / len];
    Ok(EvalOutput {
        emitted_datum_axis: Some(DatumAxis {
            name: da.name.clone(),
            origin_mm,
            direction,
        }),
        ..EvalOutput::empty(fid)
    })
}

fn eval_datum_point_feature(
    fid: FeatureId,
    dp: &DatumPointSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    datums: &DatumRegistry,
) -> Result<EvalOutput, FeatureError> {
    let point_mm = match &dp.source {
        DatumPointSource::Coords(p) => {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(FeatureError::InvalidParameter(format!(
                    "datum_point {fid} `{}` has non-finite coordinates",
                    dp.name
                )));
            }
            *p
        }
        DatumPointSource::FaceCentroid { body, face } => {
            let slot = slots.get(body).ok_or(FeatureError::MissingBody(*body))?;
            let face_id = resolve_face_selector(&slot.solid, &slot.history, face, fid)?;
            slot.solid.face_signature(face_id)?.centroid
        }
        DatumPointSource::PlaneUv { datum_plane, uv_mm } => {
            let plane = datums.planes.get(datum_plane).ok_or_else(|| {
                FeatureError::InvalidParameter(format!(
                    "datum_point {fid} references unknown datum plane `{datum_plane}`"
                ))
            })?;
            [
                plane.origin_mm[0] + uv_mm[0] * plane.u_axis[0] + uv_mm[1] * plane.v_axis[0],
                plane.origin_mm[1] + uv_mm[0] * plane.u_axis[1] + uv_mm[1] * plane.v_axis[1],
                plane.origin_mm[2] + uv_mm[0] * plane.u_axis[2] + uv_mm[1] * plane.v_axis[2],
            ]
        }
    };
    Ok(EvalOutput {
        emitted_datum_point: Some(DatumPoint {
            name: dp.name.clone(),
            point_mm,
        }),
        ..EvalOutput::empty(fid)
    })
}

fn eval_draft_feature(
    fid: FeatureId,
    dr: &DraftSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&dr.body)
        .ok_or(FeatureError::MissingBody(dr.body))?;

    let (neutral_origin, pull_dir) = if let Some(nf_sel) = &dr.neutral_face {
        let nf_id = resolve_face_selector(&base.solid, &base.history, nf_sel, fid)?;
        let (orig, out_n) = base.solid.face_plane_info(nf_id)?;
        let pull = if dr.pull_direction == [0.0, 0.0, 0.0] {
            [-out_n[0], -out_n[1], -out_n[2]]
        } else {
            dr.pull_direction
        };
        (orig, pull)
    } else {
        (dr.neutral_plane_origin_mm, dr.pull_direction)
    };

    let mut face_ids = Vec::with_capacity(dr.faces.len());
    for sel in &dr.faces {
        face_ids.push(resolve_face_selector(&base.solid, &base.history, sel, fid)?);
    }
    face_ids.sort();
    face_ids.dedup();

    let (out_solid, hist) =
        kernel_draft(&base.solid, dr, neutral_origin, pull_dir, &face_ids, origin)?;
    finalize_single_body_edit(
        fid,
        dr.body,
        base,
        out_solid,
        hist,
        origin,
        HistoryRoleKind::Draft,
    )
}

fn eval_rib_feature(
    fid: FeatureId,
    rb: &RibSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    datums: &DatumRegistry,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&rb.target_body)
        .ok_or(FeatureError::MissingBody(rb.target_body))?;
    let resolved_plane = resolve_sketch_plane(&rb.plane, datums)?;
    let (out_solid, rib_hist, mut bool_hist) =
        kernel_rib(&base.solid, rb, &resolved_plane, origin)?;
    let step_origin = OriginFeature::new(origin.feature_id, origin.step.saturating_add(1));
    enrich_step_history(
        Some((&base.solid, &base.history)),
        None,
        &out_solid,
        step_origin,
        HistoryRoleKind::Rib,
        &mut bool_hist,
    )?;
    let mut next_chain = base.history.clone();
    next_chain.push(bool_hist.clone());
    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: rb.target_body,
            name: None,
            role: None,
            solid: out_solid,
            history: next_chain,
        }],
        emitted_histories: vec![rib_hist, bool_hist],
        ..EvalOutput::empty(fid)
    })
}

fn eval_helix_thread_feature(
    fid: FeatureId,
    ht: &HelixThreadSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let (tool_solid, mut tool_hist) = kernel_helix_thread(ht)?;
    enrich_step_history(
        None,
        None,
        &tool_solid,
        origin,
        HistoryRoleKind::Helix,
        &mut tool_hist,
    )?;
    apply_generative_target(
        ht.target,
        ht.cut,
        BodyRole::Solid,
        fid,
        origin,
        tool_solid,
        tool_hist,
        slots,
    )
}

fn eval_sheet_base_flange_feature(
    fid: FeatureId,
    sb: &SheetBaseFlangeSpec,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let part = SheetMetalPart {
        name: sb.name.clone(),
        thickness_mm: sb.thickness_mm,
        base_width_mm: sb.width_mm,
        base_depth_mm: sb.depth_mm,
        base_holes: sb.base_holes.clone(),
        allowance: sb.allowance.clone(),
        flanges: Vec::new(),
    };
    let model = SheetMetalModel::new(part);
    let (solid, mut hist) = build_sheet_metal_model_solid(&model, origin)?;
    enrich_step_history(
        None,
        None,
        &solid,
        origin,
        HistoryRoleKind::SheetMetal,
        &mut hist,
    )?;
    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: sb.body,
            name: Some(sb.name.clone()),
            role: Some(BodyRole::Solid),
            solid,
            history: vec![hist.clone()],
        }],
        emitted_histories: vec![hist],
        updated_sheet_model: Some((sb.body, model)),
        ..EvalOutput::empty(fid)
    })
}

fn eval_sheet_edge_flange_feature(
    fid: FeatureId,
    se: &SheetEdgeFlangeSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    sheet_models: &BTreeMap<BodyId, SheetMetalModel>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&se.target_body)
        .ok_or(FeatureError::MissingBody(se.target_body))?;
    let mut model = sheet_models.get(&se.target_body).cloned().ok_or_else(|| {
        FeatureError::InvalidParameter(format!(
            "sheet_edge_flange {fid} targets body {} which is not a sheet-metal body",
            se.target_body
        ))
    })?;

    let mut flange = FlangeSpec::on_edge(
        se.flange_id,
        se.edge,
        model.part.base_width_mm,
        model.part.base_depth_mm,
        se.length_mm,
        se.angle_rad,
        se.inner_radius_mm,
        se.direction,
        se.relief,
    );
    if let Some([s0, s1]) = se.span_mm {
        let (ep0, ep1) = se
            .edge
            .endpoints(model.part.base_width_mm, model.part.base_depth_mm);
        let len = (ep1[0] - ep0[0]).hypot(ep1[1] - ep0[1]);
        if len > 1e-9 {
            let tx = (ep1[0] - ep0[0]) / len;
            let ty = (ep1[1] - ep0[1]) / len;
            flange.edge_start = [ep0[0] + s0 * tx, ep0[1] + s0 * ty];
            flange.edge_end = [ep0[0] + s1 * tx, ep0[1] + s1 * ty];
        }
    }
    model.part.flanges.push(flange);

    rebuild_sheet_metal_body(fid, se.target_body, base, model, origin)
}

fn eval_sheet_hem_feature(
    fid: FeatureId,
    sh: &SheetHemSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    sheet_models: &BTreeMap<BodyId, SheetMetalModel>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&sh.target_body)
        .ok_or(FeatureError::MissingBody(sh.target_body))?;
    let mut model = sheet_models.get(&sh.target_body).cloned().ok_or_else(|| {
        FeatureError::InvalidParameter(format!(
            "sheet_hem {fid} targets body {} which is not a sheet-metal body",
            sh.target_body
        ))
    })?;
    model.hems.push(HemSpec {
        id: sh.hem_id,
        edge: sh.edge,
        length_mm: sh.length_mm,
        inner_radius_mm: sh.inner_radius_mm,
        direction: sh.direction,
        kind: sh.kind,
    });
    rebuild_sheet_metal_body(fid, sh.target_body, base, model, origin)
}

fn eval_sheet_jog_feature(
    fid: FeatureId,
    sj: &SheetJogSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    sheet_models: &BTreeMap<BodyId, SheetMetalModel>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&sj.target_body)
        .ok_or(FeatureError::MissingBody(sj.target_body))?;
    let mut model = sheet_models.get(&sj.target_body).cloned().ok_or_else(|| {
        FeatureError::InvalidParameter(format!(
            "sheet_jog {fid} targets body {} which is not a sheet-metal body",
            sj.target_body
        ))
    })?;
    model.jogs.push(JogSpec {
        id: sj.jog_id,
        edge: sj.edge,
        offset_mm: sj.offset_mm,
        run_mm: sj.run_mm,
        angle_rad: sj.angle_rad,
        inner_radius_mm: sj.inner_radius_mm,
        direction: sj.direction,
    });
    rebuild_sheet_metal_body(fid, sj.target_body, base, model, origin)
}

fn rebuild_sheet_metal_body(
    fid: FeatureId,
    target_body: BodyId,
    base: &LiveBodySlot,
    model: SheetMetalModel,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let (solid, mut hist) = build_sheet_metal_model_solid(&model, origin)?;
    enrich_step_history(
        Some((&base.solid, &base.history)),
        None,
        &solid,
        origin,
        HistoryRoleKind::SheetMetal,
        &mut hist,
    )?;
    let mut next_chain = base.history.clone();
    next_chain.push(hist.clone());
    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: target_body,
            name: None,
            role: None,
            solid,
            history: next_chain,
        }],
        emitted_histories: vec![hist],
        updated_sheet_model: Some((target_body, model)),
        ..EvalOutput::empty(fid)
    })
}

fn eval_boolean_feature(
    fid: FeatureId,
    b: &BooleanOpSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    if b.target_body == b.tool_body {
        return Err(FeatureError::InvalidParameter(format!(
            "boolean feature {fid} cannot use identical target and tool body {}",
            b.target_body
        )));
    }
    let target = slots
        .get(&b.target_body)
        .ok_or(FeatureError::MissingBody(b.target_body))?;
    let tool = slots
        .get(&b.tool_body)
        .ok_or(FeatureError::MissingBody(b.tool_body))?;

    let op = match b.op {
        BooleanKind::Union => BooleanOp::Union,
        BooleanKind::Difference => BooleanOp::Difference,
        BooleanKind::Intersection => BooleanOp::Intersection,
    };
    let (out_solid, mut hist) = kernel_boolean(&target.solid, &tool.solid, op)?;
    enrich_step_history(
        Some((&target.solid, &target.history)),
        Some((&tool.solid, &tool.history)),
        &out_solid,
        origin,
        HistoryRoleKind::Boolean,
        &mut hist,
    )?;

    let mut next_chain = target.history.clone();
    next_chain.push(hist.clone());
    let removed = if b.consume_tool {
        vec![b.tool_body]
    } else {
        Vec::new()
    };

    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: b.target_body,
            name: None,
            role: None,
            solid: out_solid,
            history: next_chain,
        }],
        removed_bodies: removed,
        emitted_histories: vec![hist],
        ..EvalOutput::empty(fid)
    })
}

fn is_merging_into_other(
    target: FeatureTargetBody,
    source_body: BodyId,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
) -> bool {
    matches!(
        target,
        FeatureTargetBody::MergeInto(bid) if bid != source_body && slots.contains_key(&bid)
    )
}

struct PatternTargetSpec<'a> {
    fid: FeatureId,
    source_name: &'a str,
    source_body: BodyId,
    target: FeatureTargetBody,
    subtract: bool,
    consume_source: bool,
    origin: OriginFeature,
    next_auto_body_id: u64,
}

fn eval_linear_pattern_feature(
    fid: FeatureId,
    lp: &LinearPatternOp,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
    parallel: bool,
    next_auto_body_id: u64,
) -> Result<EvalOutput, FeatureError> {
    let source = slots
        .get(&lp.source_body)
        .ok_or(FeatureError::MissingBody(lp.source_body))?;
    let merging_into_other = is_merging_into_other(lp.target, lp.source_body, slots);
    let pat = eval_linear_pattern(
        &source.solid,
        &source.history,
        lp.direction,
        lp.spacing_mm,
        lp.count,
        lp.separate_bodies || merging_into_other,
        origin,
        parallel,
    )?;
    finalize_pattern_target(
        PatternTargetSpec {
            fid,
            source_name: &source.name,
            source_body: lp.source_body,
            target: lp.target,
            subtract: lp.subtract,
            consume_source: lp.consume_source,
            origin,
            next_auto_body_id,
        },
        pat,
        slots,
    )
}

fn eval_circular_pattern_feature(
    fid: FeatureId,
    cp: &CircularPatternOp,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
    parallel: bool,
    next_auto_body_id: u64,
) -> Result<EvalOutput, FeatureError> {
    let source = slots
        .get(&cp.source_body)
        .ok_or(FeatureError::MissingBody(cp.source_body))?;
    let merging_into_other = is_merging_into_other(cp.target, cp.source_body, slots);
    let pat = eval_circular_pattern(
        &source.solid,
        &source.history,
        cp.axis_origin_mm,
        cp.axis_dir,
        cp.step_angle_rad,
        cp.count,
        cp.separate_bodies || merging_into_other,
        origin,
        parallel,
    )?;
    finalize_pattern_target(
        PatternTargetSpec {
            fid,
            source_name: &source.name,
            source_body: cp.source_body,
            target: cp.target,
            subtract: cp.subtract,
            consume_source: cp.consume_source,
            origin,
            next_auto_body_id,
        },
        pat,
        slots,
    )
}

fn eval_mirror_op(
    fid: FeatureId,
    mir: &MirrorOp,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
    next_auto_body_id: u64,
) -> Result<EvalOutput, FeatureError> {
    let source = slots
        .get(&mir.source_body)
        .ok_or(FeatureError::MissingBody(mir.source_body))?;
    let merging_into_other = is_merging_into_other(mir.target, mir.source_body, slots);
    let pat = eval_mirror_feature(
        &source.solid,
        &source.history,
        mir.plane_origin_mm,
        mir.plane_normal,
        mir.keep_original && !merging_into_other,
        mir.merge && !merging_into_other,
        origin,
    )?;
    finalize_pattern_target(
        PatternTargetSpec {
            fid,
            source_name: &source.name,
            source_body: mir.source_body,
            target: mir.target,
            subtract: false,
            consume_source: false,
            origin,
            next_auto_body_id,
        },
        pat,
        slots,
    )
}

fn finalize_pattern_target(
    mut spec: PatternTargetSpec<'_>,
    pat: crate::pattern::PatternResult,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
) -> Result<EvalOutput, FeatureError> {
    match spec.target {
        FeatureTargetBody::MergeInto(target_bid)
            if target_bid != spec.source_body && slots.contains_key(&target_bid) =>
        {
            let base = slots
                .get(&target_bid)
                .ok_or(FeatureError::MissingBody(target_bid))?;
            let mut cur_solid = base.solid.clone();
            let mut cur_history = base.history.clone();
            let mut emitted = Vec::new();
            let op = if spec.subtract {
                BooleanOp::Difference
            } else {
                BooleanOp::Union
            };

            for (idx, (inst_solid, inst_hist)) in pat
                .solids
                .into_iter()
                .zip(pat.instance_histories)
                .enumerate()
            {
                let step_u32 = u32::try_from(idx).map_err(|_| {
                    FeatureError::InvalidParameter("pattern merge step overflows u32".to_string())
                })?;
                let step_origin = OriginFeature::new(spec.origin.feature_id, step_u32);
                let (mut solids, mut bool_hist) =
                    kernel_boolean_multi(&cur_solid, &inst_solid, op)?;
                if solids.len() != 1 {
                    return Err(FeatureError::NonManifold(format!(
                        "pattern boolean step {idx} expected 1 connected solid, got {}",
                        solids.len()
                    )));
                }
                let next_solid = solids.pop().ok_or_else(|| {
                    FeatureError::NonManifold("pattern boolean returned no solid".to_string())
                })?;
                enrich_step_history(
                    Some((&cur_solid, &cur_history)),
                    Some((&inst_solid, &inst_hist)),
                    &next_solid,
                    step_origin,
                    HistoryRoleKind::Boolean,
                    &mut bool_hist,
                )?;
                cur_solid = next_solid;
                cur_history.push(bool_hist.clone());
                emitted.push(bool_hist);
            }

            let removed = if spec.consume_source {
                vec![spec.source_body]
            } else {
                Vec::new()
            };

            Ok(EvalOutput {
                updated_bodies: vec![UpdatedBody {
                    id: target_bid,
                    name: None,
                    role: None,
                    solid: cur_solid,
                    history: cur_history,
                }],
                removed_bodies: removed,
                emitted_histories: emitted,
                ..EvalOutput::empty(spec.fid)
            })
        }
        FeatureTargetBody::NewBody(primary_bid) | FeatureTargetBody::MergeInto(primary_bid) => {
            if pat.solids.len() == 1 && !pat.merged_histories.is_empty() {
                let mut next_hist = slots
                    .get(&spec.source_body)
                    .map(|s| s.history.clone())
                    .unwrap_or_default();
                next_hist.extend(pat.merged_histories.iter().cloned());
                let only_solid = pat.solids.into_iter().next().ok_or_else(|| {
                    FeatureError::NonManifold("expected single solid from pattern".to_string())
                })?;
                return Ok(EvalOutput {
                    updated_bodies: vec![UpdatedBody {
                        id: primary_bid,
                        name: None,
                        role: None,
                        solid: only_solid,
                        history: next_hist,
                    }],
                    emitted_histories: pat.merged_histories,
                    ..EvalOutput::empty(spec.fid)
                });
            }

            let mut updated = Vec::with_capacity(pat.solids.len());
            let mut emitted = Vec::new();
            let source_role = slots.get(&spec.source_body).map(|s| s.role);
            for (idx, (solid, inst_hist)) in pat
                .solids
                .into_iter()
                .zip(pat.instance_histories)
                .enumerate()
            {
                let (id, name) = if idx == 0 {
                    (primary_bid, None)
                } else {
                    while spec.next_auto_body_id == primary_bid.0
                        || slots.contains_key(&BodyId(spec.next_auto_body_id))
                    {
                        spec.next_auto_body_id = spec.next_auto_body_id.saturating_add(1);
                    }
                    let assigned = BodyId(spec.next_auto_body_id);
                    spec.next_auto_body_id = spec.next_auto_body_id.saturating_add(1);
                    (assigned, Some(format!("{}#{}", spec.source_name, idx + 1)))
                };
                emitted.extend(inst_hist.iter().cloned());
                updated.push(UpdatedBody {
                    id,
                    name,
                    role: source_role,
                    solid,
                    history: inst_hist,
                });
            }
            Ok(EvalOutput {
                updated_bodies: updated,
                emitted_histories: emitted,
                ..EvalOutput::empty(spec.fid)
            })
        }
    }
}

fn resolve_sketch_plane(
    plane: &SketchPlaneSpec,
    datums: &DatumRegistry,
) -> Result<SketchPlaneSpec, FeatureError> {
    match plane {
        SketchPlaneSpec::Datum { name } => datums
            .planes
            .get(name)
            .map(DatumPlane::to_sketch_plane_spec)
            .ok_or_else(|| {
                FeatureError::InvalidParameter(format!(
                    "referenced datum plane `{name}` was not found in evaluated datums"
                ))
            }),
        other => Ok(other.clone()),
    }
}

fn resolve_profile(
    src: &ProfileSource,
    sketch_registry: &BTreeMap<String, ProfileSource>,
    sketches: &BTreeMap<String, Sketch2d>,
    datums: &DatumRegistry,
) -> Result<cadr::brep::Profile2d, FeatureError> {
    let effective = if let ProfileSource::Sketch { name, .. } = src
        && !sketches.contains_key(name)
        && let Some(inline_src) = sketch_registry.get(name)
    {
        inline_src
    } else {
        src
    };

    let resolved_src = resolve_profile_source_planes(effective, datums)?;
    resolved_src.to_profile(sketches)
}

fn resolve_profile_source_planes(
    src: &ProfileSource,
    datums: &DatumRegistry,
) -> Result<ProfileSource, FeatureError> {
    match src {
        ProfileSource::Rect {
            plane,
            origin_uv_mm,
            width_mm,
            height_mm,
        } => Ok(ProfileSource::Rect {
            plane: resolve_sketch_plane(plane, datums)?,
            origin_uv_mm: *origin_uv_mm,
            width_mm: *width_mm,
            height_mm: *height_mm,
        }),
        ProfileSource::Circle {
            plane,
            center_uv_mm,
            radius_mm,
        } => Ok(ProfileSource::Circle {
            plane: resolve_sketch_plane(plane, datums)?,
            center_uv_mm: *center_uv_mm,
            radius_mm: *radius_mm,
        }),
        ProfileSource::Polygon {
            plane,
            points_uv_mm,
        } => Ok(ProfileSource::Polygon {
            plane: resolve_sketch_plane(plane, datums)?,
            points_uv_mm: points_uv_mm.clone(),
        }),
        ProfileSource::WithHoles { outer, holes } => Ok(ProfileSource::WithHoles {
            outer: Box::new(resolve_profile_source_planes(outer, datums)?),
            holes: holes.clone(),
        }),
        ProfileSource::Sketch { .. } => Ok(src.clone()),
    }
}

fn resolve_edge_selection(
    solid: &KernelSolid,
    history: &[EvolutionHistory],
    selection: &EdgeSelection,
    fid: FeatureId,
) -> Result<Vec<cadr::brep::EdgeId>, FeatureError> {
    match selection {
        EdgeSelection::Anchors(anchors) => {
            if anchors.is_empty() {
                return Err(FeatureError::InvalidParameter(format!(
                    "feature {fid} provided an empty edge anchor list"
                )));
            }
            let mut edges = Vec::with_capacity(anchors.len());
            for anchor in anchors {
                edges.push(solid.resolve_edge_anchor(history, anchor, fid)?);
            }
            edges.sort();
            edges.dedup();
            Ok(edges)
        }
        EdgeSelection::AllEdges => {
            let mut edges = Vec::new();
            for eid in solid.edge_ids() {
                if !solid.is_seam_edge(eid)? {
                    edges.push(eid);
                }
            }
            if edges.is_empty() {
                return Err(FeatureError::NonManifold(format!(
                    "target solid for feature {fid} has no non-seam edges"
                )));
            }
            Ok(edges)
        }
        EdgeSelection::SharpEdges => {
            let edges = solid.sharp_edge_ids()?;
            if edges.is_empty() {
                return Err(FeatureError::NonManifold(format!(
                    "target solid for feature {fid} has no sharp non-seam edges"
                )));
            }
            Ok(edges)
        }
        EdgeSelection::NearPoints(pts) => {
            let edges = solid.matching_edges_near(pts)?;
            if edges.is_empty() {
                return Err(FeatureError::InvalidParameter(format!(
                    "feature {fid} matched zero edges near requested points"
                )));
            }
            Ok(edges)
        }
        EdgeSelection::ByFeatureOrigin {
            feature_id,
            concave_only,
        } => resolve_edges_by_feature_origin(solid, history, *feature_id, *concave_only, fid),
    }
}

fn resolve_edges_by_feature_origin(
    solid: &KernelSolid,
    history: &[EvolutionHistory],
    feature_id: FeatureId,
    concave_only: bool,
    fid: FeatureId,
) -> Result<Vec<cadr::brep::EdgeId>, FeatureError> {
    let Some(last) = history.last() else {
        return Err(FeatureError::InvalidParameter(format!(
            "feature {fid} cannot resolve edges by origin feature {feature_id}: target body has empty history"
        )));
    };
    let mut edges = Vec::new();
    for eid in solid.edge_ids() {
        if solid.is_seam_edge(eid)? {
            continue;
        }
        let Some(pref) = last.edge_result_ref(eid) else {
            continue;
        };
        if pref.origin.feature_id != feature_id.0 {
            continue;
        }
        if concave_only && !solid.is_edge_concave(eid)? {
            continue;
        }
        edges.push(eid);
    }
    if edges.is_empty() {
        return Err(FeatureError::InvalidParameter(format!(
            "feature {fid} matched zero{} edges originating from feature {feature_id}",
            if concave_only { " concave" } else { "" }
        )));
    }
    Ok(edges)
}

fn resolve_face_selector(
    solid: &KernelSolid,
    history: &[EvolutionHistory],
    selector: &FaceSelector,
    fid: FeatureId,
) -> Result<cadr::brep::FaceId, FeatureError> {
    match selector {
        FaceSelector::Anchor(anchor) => solid.resolve_face_anchor(history, anchor, fid),
        FaceSelector::NearPoint {
            point_mm,
            tolerance_mm,
        } => solid.matching_face_near(*point_mm, *tolerance_mm),
    }
}

fn resolve_edge_selector(
    solid: &KernelSolid,
    history: &[EvolutionHistory],
    selector: &EdgeSelector,
    fid: FeatureId,
) -> Result<Vec<cadr::brep::EdgeId>, FeatureError> {
    match selector {
        EdgeSelector::Anchor(anchor) => Ok(vec![solid.resolve_edge_anchor(history, anchor, fid)?]),
        EdgeSelector::NearPoint {
            point_mm,
            tolerance_mm,
        } => {
            let edges = solid.matching_edges_near(&[(*point_mm, *tolerance_mm)])?;
            if edges.is_empty() {
                return Err(FeatureError::InvalidParameter(format!(
                    "feature {fid} matched zero edges near {point_mm:?}"
                )));
            }
            Ok(edges)
        }
        EdgeSelector::AllEdges => {
            let mut edges = Vec::new();
            for eid in solid.edge_ids() {
                if !solid.is_seam_edge(eid)? {
                    edges.push(eid);
                }
            }
            if edges.is_empty() {
                return Err(FeatureError::NonManifold(format!(
                    "target solid for feature {fid} has no non-seam edges"
                )));
            }
            Ok(edges)
        }
        EdgeSelector::ByFeatureOrigin {
            feature_id,
            concave_only,
        } => resolve_edges_by_feature_origin(solid, history, *feature_id, *concave_only, fid),
    }
}

type FinalizedBodies = (
    BTreeMap<BodyId, BodyState>,
    BTreeMap<FeatureId, Vec<EvolutionHistory>>,
    DatumRegistry,
    BTreeMap<BodyId, FlatPattern>,
);

fn finalize_bodies(
    mut state: DagEvalState,
    cfg: &EvaluatorConfig,
    density_mm: f64,
) -> Result<FinalizedBodies, FeatureError> {
    let mut flat_patterns: BTreeMap<BodyId, FlatPattern> = BTreeMap::new();
    for (&bid, sm) in &state.sheet_models {
        if state.slots.contains_key(&bid) {
            flat_patterns.insert(bid, unfold_sheet_metal_model(sm)?);
        }
    }

    let ordered: Vec<(BodyId, LiveBodySlot)> =
        std::mem::take(&mut state.slots).into_iter().collect();

    let results: Vec<BodyState> = {
        #[cfg(feature = "rayon")]
        if cfg.parallel && ordered.len() > 1 {
            ordered
                .into_par_iter()
                .map(|(bid, slot)| {
                    build_body_state(
                        bid,
                        slot,
                        &state.body_names,
                        flat_patterns.get(&bid).cloned(),
                        state.tapped_holes.get(&bid).cloned().unwrap_or_default(),
                        cfg,
                        density_mm,
                    )
                })
                .collect::<Result<Vec<_>, FeatureError>>()?
        } else {
            finalize_bodies_seq(
                ordered,
                &state.body_names,
                &flat_patterns,
                &state.tapped_holes,
                cfg,
                density_mm,
            )?
        }

        #[cfg(not(feature = "rayon"))]
        finalize_bodies_seq(
            ordered,
            &state.body_names,
            &flat_patterns,
            &state.tapped_holes,
            cfg,
            density_mm,
        )?
    };

    let mut bodies = BTreeMap::new();
    for bs in results {
        bodies.insert(bs.id, bs);
    }
    Ok((bodies, state.feature_histories, state.datums, flat_patterns))
}

fn finalize_bodies_seq(
    ordered: Vec<(BodyId, LiveBodySlot)>,
    body_names: &BTreeMap<BodyId, String>,
    flat_patterns: &BTreeMap<BodyId, FlatPattern>,
    tapped_holes: &BTreeMap<BodyId, Vec<TappedHoleMetadata>>,
    cfg: &EvaluatorConfig,
    density_mm: f64,
) -> Result<Vec<BodyState>, FeatureError> {
    ordered
        .into_iter()
        .map(|(bid, slot)| {
            build_body_state(
                bid,
                slot,
                body_names,
                flat_patterns.get(&bid).cloned(),
                tapped_holes.get(&bid).cloned().unwrap_or_default(),
                cfg,
                density_mm,
            )
        })
        .collect()
}

fn eval_loft_surface_feature(
    fid: FeatureId,
    ls: &LoftSurfaceSpec,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let (solid, hist) = kernel_loft_surface(ls, origin)?;
    Ok(eval_primitive_output(
        fid,
        ls.body,
        BodyRole::Surface,
        solid,
        hist,
    ))
}

fn eval_sweep_surface_feature(
    fid: FeatureId,
    ss: &SweepSurfaceSpec,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let (solid, hist) = kernel_sweep_surface(ss, origin)?;
    Ok(eval_primitive_output(
        fid,
        ss.body,
        BodyRole::Surface,
        solid,
        hist,
    ))
}

fn eval_boundary_surface_feature(
    fid: FeatureId,
    bs: &BoundarySurfaceSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let target = slots.get(&bs.body).map(|slot| &slot.solid);
    let (solid, hist) = kernel_boundary_surface(target, bs, origin)?;
    Ok(eval_primitive_output(
        fid,
        bs.body,
        BodyRole::Surface,
        solid,
        hist,
    ))
}

fn eval_surface_trim_feature(
    fid: FeatureId,
    st: &SurfaceTrimSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    if st.target_body == st.tool_body {
        return Err(FeatureError::InvalidParameter(format!(
            "surface_trim feature {fid} cannot use identical target and tool body {}",
            st.target_body
        )));
    }
    let target = slots
        .get(&st.target_body)
        .ok_or(FeatureError::MissingBody(st.target_body))?;
    let tool = slots
        .get(&st.tool_body)
        .ok_or(FeatureError::MissingBody(st.tool_body))?;
    let (out_solid, hist) = kernel_surface_trim(&target.solid, &tool.solid, st, origin)?;
    let mut next_chain = target.history.clone();
    next_chain.push(hist.clone());
    let removed = if st.consume_tool {
        vec![st.tool_body]
    } else {
        Vec::new()
    };
    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: st.target_body,
            name: None,
            role: Some(BodyRole::Surface),
            solid: out_solid,
            history: next_chain,
        }],
        removed_bodies: removed,
        emitted_histories: vec![hist],
        ..EvalOutput::empty(fid)
    })
}

fn eval_surface_extend_feature(
    fid: FeatureId,
    se: &SurfaceExtendSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&se.body)
        .ok_or(FeatureError::MissingBody(se.body))?;
    let face_id = match &se.face {
        Some(sel) => resolve_face_selector(&base.solid, &base.history, sel, fid)?,
        None => *base.solid.face_ids().first().ok_or_else(|| {
            FeatureError::NonManifold(format!("surface_extend {fid} target body has no faces"))
        })?,
    };
    let (out_solid, hist) = kernel_surface_extend(&base.solid, face_id, se, origin)?;
    let mut next_chain = base.history.clone();
    next_chain.push(hist.clone());
    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: se.body,
            name: None,
            role: Some(BodyRole::Surface),
            solid: out_solid,
            history: next_chain,
        }],
        emitted_histories: vec![hist],
        ..EvalOutput::empty(fid)
    })
}

fn eval_surface_knit_feature(
    fid: FeatureId,
    sk: &SurfaceKnitSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    if sk.source_bodies.is_empty() {
        return Err(FeatureError::InvalidParameter(format!(
            "surface_knit feature {fid} requires at least one source body"
        )));
    }
    let mut seen = BTreeSet::new();
    let mut ordered = Vec::with_capacity(sk.source_bodies.len());
    for &bid in &sk.source_bodies {
        if seen.insert(bid) {
            ordered.push(bid);
        }
    }
    let mut sources = Vec::with_capacity(ordered.len());
    for &bid in &ordered {
        let slot = slots.get(&bid).ok_or(FeatureError::MissingBody(bid))?;
        sources.push(&slot.solid);
    }
    let (out_solid, is_closed, hist) = kernel_surface_knit(&sources, sk, origin)?;
    let role = if is_closed {
        BodyRole::Solid
    } else {
        BodyRole::Surface
    };
    let removed = if sk.consume_sources {
        ordered.into_iter().filter(|&bid| bid != sk.body).collect()
    } else {
        Vec::new()
    };
    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: sk.body,
            name: None,
            role: Some(role),
            solid: out_solid,
            history: vec![hist.clone()],
        }],
        removed_bodies: removed,
        emitted_histories: vec![hist],
        ..EvalOutput::empty(fid)
    })
}

fn eval_thicken_feature(
    fid: FeatureId,
    th: &ThickenSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&th.body)
        .ok_or(FeatureError::MissingBody(th.body))?;
    let (out_solid, hist) = kernel_thicken(&base.solid, th, origin)?;
    let mut next_chain = base.history.clone();
    next_chain.push(hist.clone());
    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: th.body,
            name: None,
            role: Some(BodyRole::Solid),
            solid: out_solid,
            history: next_chain,
        }],
        emitted_histories: vec![hist],
        ..EvalOutput::empty(fid)
    })
}

fn build_open_shell_body_state(
    bid: BodyId,
    slot: LiveBodySlot,
    body_names: &BTreeMap<BodyId, String>,
    flat_pattern: Option<FlatPattern>,
    tapped_holes: Vec<TappedHoleMetadata>,
    cfg: &EvaluatorConfig,
    density_mm: f64,
) -> Result<BodyState, FeatureError> {
    if cfg.validate_topology {
        slot.solid.validate_open_shell()?;
    }
    let mass = slot.solid.open_shell_mass_properties(density_mm)?;
    let face_ids = slot.solid.face_ids();
    let name = if slot.name.is_empty() {
        body_names
            .get(&bid)
            .cloned()
            .unwrap_or_else(|| format!("Body {bid}"))
    } else {
        slot.name
    };
    Ok(BodyState {
        id: bid,
        name,
        role: BodyRole::Surface,
        solid: slot.solid,
        open_shell: Some(face_ids),
        mass,
        history: slot.history,
        flat_pattern,
        tapped_holes,
    })
}

fn build_body_state(
    bid: BodyId,
    slot: LiveBodySlot,
    body_names: &BTreeMap<BodyId, String>,
    flat_pattern: Option<FlatPattern>,
    tapped_holes: Vec<TappedHoleMetadata>,
    cfg: &EvaluatorConfig,
    density_mm: f64,
) -> Result<BodyState, FeatureError> {
    if slot.role == BodyRole::Surface {
        return build_open_shell_body_state(
            bid,
            slot,
            body_names,
            flat_pattern,
            tapped_holes,
            cfg,
            density_mm,
        );
    }
    if cfg.validate_topology {
        slot.solid.validate()?;
    }
    let mass = slot.solid.mass_properties(density_mm)?;
    let name = if slot.name.is_empty() {
        body_names
            .get(&bid)
            .cloned()
            .unwrap_or_else(|| format!("Body {bid}"))
    } else {
        slot.name
    };
    Ok(BodyState {
        id: bid,
        name,
        role: slot.role,
        solid: slot.solid,
        open_shell: None,
        mass,
        history: slot.history,
        flat_pattern,
        tapped_holes,
    })
}

#[allow(clippy::too_many_arguments)]
fn compute_evaluation_digest(
    doc_hash: ContentHash,
    active_config: Option<ConfigId>,
    skipped_features: &BTreeSet<FeatureId>,
    bodies: &BTreeMap<BodyId, BodyState>,
    datums: &DatumRegistry,
    flat_patterns: &BTreeMap<BodyId, FlatPattern>,
    combined_mass: Option<&MassProperties>,
    density_mm: f64,
) -> Result<ContentHash, FeatureError> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"calibr-part-eval-v1");
    hasher.update(&doc_hash.0);
    match active_config {
        Some(cid) => {
            hasher.update(&[1]);
            hasher.update(&cid.0.to_le_bytes());
        }
        None => {
            hasher.update(&[0]);
        }
    }

    hasher.update(&(skipped_features.len() as u64).to_le_bytes());
    for fid in skipped_features {
        hasher.update(&fid.0.to_le_bytes());
    }

    hasher.update(&(bodies.len() as u64).to_le_bytes());
    for (&bid, body) in bodies {
        hasher.update(&bid.0.to_le_bytes());
        hasher.update(&(body.name.len() as u64).to_le_bytes());
        hasher.update(body.name.as_bytes());
        hasher.update(&[match body.role {
            BodyRole::Solid => 0,
            BodyRole::Hole => 1,
            BodyRole::Surface => 2,
        }]);
        let solid_hash = if body.open_shell.is_some() {
            body.solid.canonical_open_shell_hash(&body.mass)?
        } else {
            body.solid.canonical_hash(density_mm)?
        };
        hasher.update(&solid_hash.0);
    }

    hasher.update(&(datums.planes.len() as u64).to_le_bytes());
    for (name, dp) in &datums.planes {
        hasher.update(&(name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        for v in dp.origin_mm.iter().chain(dp.normal.iter()) {
            hasher.update(&(*v).to_bits().to_le_bytes());
        }
    }
    hasher.update(&(datums.axes.len() as u64).to_le_bytes());
    for (name, da) in &datums.axes {
        hasher.update(&(name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        for v in da.origin_mm.iter().chain(da.direction.iter()) {
            hasher.update(&(*v).to_bits().to_le_bytes());
        }
    }
    hasher.update(&(datums.points.len() as u64).to_le_bytes());
    for (name, dp) in &datums.points {
        hasher.update(&(name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        for v in &dp.point_mm {
            hasher.update(&(*v).to_bits().to_le_bytes());
        }
    }
    hasher.update(&(flat_patterns.len() as u64).to_le_bytes());
    for (&bid, fp) in flat_patterns {
        hasher.update(&bid.0.to_le_bytes());
        hasher.update(&fp.bounding_rect_mm[0].to_bits().to_le_bytes());
        hasher.update(&fp.bounding_rect_mm[1].to_bits().to_le_bytes());
        hasher.update(&fp.total_cut_length_mm.to_bits().to_le_bytes());
        hasher.update(&(fp.bend_lines.len() as u64).to_le_bytes());
    }

    match combined_mass {
        Some(mass) => {
            hasher.update(&[1]);
            hash_mass_properties(&mut hasher, mass);
        }
        None => {
            hasher.update(&[0]);
        }
    }

    Ok(ContentHash(*hasher.finalize().as_bytes()))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    #[test]
    fn evaluate_document_handles_configs_suppression_rollback_and_multibody()
    -> Result<(), Box<dyn std::error::Error>> {
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "active_config 1\n",
            "param len = 40 mm\n",
            "param wid = 20 mm\n",
            "param ht = 10 mm\n",
            "param hole_d = 8 mm\n",
            "body 1 \"Plate\"\n",
            "body 2 \"Boss\"\n",
            "feature 1 box \"PlateBox\" body=1 {\n",
            "    width = len\n",
            "    depth = wid\n",
            "    height = ht\n",
            "}\n",
            "feature 2 hole \"CenterBore\" body=1 deps=1 {\n",
            "    on_face = face:1:0:cap_end:0\n",
            "    diameter = hole_d\n",
            "}\n",
            "feature 3 box \"BossBox\" body=2 {\n",
            "    origin = [5 mm, 5 mm, 10 mm]\n",
            "    width = 10 mm\n",
            "    depth = 10 mm\n",
            "    height = 5 mm\n",
            "}\n",
            "config 1 \"Drilled\" {\n",
            "    suppress 2 = false\n",
            "}\n",
            "config 2 \"Blank\" {\n",
            "    param len = 50 mm\n",
            "    suppress 2 = true\n",
            "}\n",
        );

        let doc = CstDocument::parse(src)?;
        let sketches = BTreeMap::new();
        let cfg = EvaluatorConfig::default();

        // Active config 1: 40x20x10 with d=8 through hole + separate 10x10x5 boss.
        let eval1 = evaluate_document(&doc, None, &sketches, &cfg)?;
        assert_eq!(eval1.active_config, Some(ConfigId(1)));
        assert_eq!(eval1.bodies.len(), 2);
        let b1 = eval1.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
        let b2 = eval1.bodies.get(&BodyId(2)).ok_or("missing body 2")?;
        let expected_v1 = 40.0 * 20.0 * 10.0 - PI * 16.0 * 10.0;
        assert!((b1.mass.volume - expected_v1).abs() < 1e-4);
        assert!((b2.mass.volume - 500.0).abs() < 1e-6);
        // Combined mass = total volume * steel density (7850 kg/m^3 = 7.85e-6 kg/mm^3).
        let combined = eval1
            .combined_mass
            .as_ref()
            .ok_or("missing combined mass")?;
        assert!((combined.volume - (expected_v1 + 500.0)).abs() < 1e-4);
        assert!((combined.mass - combined.volume * 7850.0 * 1e-9).abs() < 1e-9);

        // Config 2: len=50mm, hole suppressed.
        let eval2 = evaluate_document(&doc, Some(ConfigId(2)), &sketches, &cfg)?;
        assert!(eval2.skipped_features.contains(&FeatureId(2)));
        let b1_cfg2 = eval2.bodies.get(&BodyId(1)).ok_or("missing body 1 cfg2")?;
        assert!((b1_cfg2.mass.volume - 50.0 * 20.0 * 10.0).abs() < 1e-6);
        assert_ne!(eval1.digest, eval2.digest);

        // Rollback before feature 3 hides body 2 cleanly without mutating suppression.
        let rolled_src = src.replace("active_config 1\n", "active_config 1\nrollback 2\n");
        let rolled_doc = CstDocument::parse(&rolled_src)?;
        let rolled = evaluate_document(&rolled_doc, None, &sketches, &cfg)?;
        assert!(rolled.skipped_features.contains(&FeatureId(3)));
        assert_eq!(rolled.bodies.len(), 1);
        Ok(())
    }

    #[test]
    fn evaluate_document_with_store_hits_upstream_checkpoints_and_is_bit_identical()
    -> Result<(), Box<dyn std::error::Error>> {
        let base_src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "param len = 40 mm\n",
            "param wid = 20 mm\n",
            "param ht = 10 mm\n",
            "param hole_d = 8 mm\n",
            "body 1 \"Plate\"\n",
            "body 2 \"Boss\"\n",
            "feature 1 box \"PlateBox\" body=1 {\n",
            "    width = len\n",
            "    depth = wid\n",
            "    height = ht\n",
            "}\n",
            "feature 2 hole \"CenterBore\" body=1 deps=1 {\n",
            "    on_face = face:1:0:cap_end:0\n",
            "    diameter = hole_d\n",
            "}\n",
            "feature 3 box \"BossBox\" body=2 {\n",
            "    origin = [5 mm, 5 mm, 10 mm]\n",
            "    width = 10 mm\n",
            "    depth = 10 mm\n",
            "    height = 5 mm\n",
            "}\n",
        );

        let cache_dir =
            std::env::temp_dir().join(format!("calibr_regen_cache_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache_dir);
        let db_path = cache_dir.join("regen_cache.redb");
        let store = ModelStore::open(&db_path)?;

        let doc1 = CstDocument::parse(base_src)?;
        let sketches = BTreeMap::new();
        let cfg = EvaluatorConfig::default();

        // 1. Cold run populates all 3 feature checkpoints.
        let cold1 = evaluate_document(&doc1, None, &sketches, &cfg)?;
        let (cached1, stats1) = evaluate_document_with_store(&doc1, None, &sketches, &store, &cfg)?;
        assert_eq!(stats1.cache_hits, 0);
        assert_eq!(stats1.cache_misses, 3);
        assert_eq!(cached1.digest, cold1.digest);

        // 2. Downstream parameter edit (hole_d: 8 -> 10 mm) skips upstream PlateBox (1) and BossBox (3).
        let downstream_src = base_src.replace("param hole_d = 8 mm", "param hole_d = 10 mm");
        let doc2 = CstDocument::parse(&downstream_src)?;
        let cold2 = evaluate_document(&doc2, None, &sketches, &cfg)?;
        let (cached2, stats2) = evaluate_document_with_store(&doc2, None, &sketches, &store, &cfg)?;
        assert_eq!(stats2.cache_hits, 2);
        assert_eq!(stats2.cache_misses, 1);
        assert!(stats2.hit_features.contains(&FeatureId(1)));
        assert!(stats2.hit_features.contains(&FeatureId(3)));
        assert!(stats2.evaluated_features.contains(&FeatureId(2)));
        assert_eq!(cached2.digest, cold2.digest);
        assert_ne!(cached2.digest, cached1.digest);

        // 3. Upstream parameter edit (len: 40 -> 50 mm) invalidates PlateBox (1) and CenterBore (2),
        //    while untouched independent body BossBox (3) still hits cache.
        let upstream_src = downstream_src.replace("param len = 40 mm", "param len = 50 mm");
        let doc3 = CstDocument::parse(&upstream_src)?;
        let cold3 = evaluate_document(&doc3, None, &sketches, &cfg)?;
        let (cached3, stats3) = evaluate_document_with_store(&doc3, None, &sketches, &store, &cfg)?;
        assert_eq!(stats3.cache_hits, 1);
        assert_eq!(stats3.cache_misses, 2);
        assert!(stats3.hit_features.contains(&FeatureId(3)));
        assert!(stats3.evaluated_features.contains(&FeatureId(1)));
        assert!(stats3.evaluated_features.contains(&FeatureId(2)));
        assert_eq!(cached3.digest, cold3.digest);

        drop(store);
        let _ = std::fs::remove_dir_all(&cache_dir);
        Ok(())
    }

    #[test]
    fn surface_sweep_extend_and_thicken_cst_produces_watertight_solid()
    -> Result<(), Box<dyn std::error::Error>> {
        // 1. Open surface sweep only -> BodyRole::Surface, open_shell = Some(...), volume == 0.0.
        let open_src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "body 1 \"Panel\"\n",
            "feature 1 sweep_surface \"BaseSheet\" body=1 {\n",
            "    profile_points = [[0 mm, 0 mm, 0 mm], [10 mm, 0 mm, 0 mm]]\n",
            "    rail1 = [[0 mm, 0 mm, 0 mm], [0 mm, 20 mm, 0 mm]]\n",
            "    rail2 = [[10 mm, 0 mm, 0 mm], [10 mm, 20 mm, 0 mm]]\n",
            "}\n",
        );
        let open_doc = CstDocument::parse(open_src)?;
        let sketches = BTreeMap::new();
        let cfg = EvaluatorConfig::default();
        let open_eval = evaluate_document(&open_doc, None, &sketches, &cfg)?;
        let open_body = open_eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
        assert_eq!(open_body.role, BodyRole::Surface);
        assert!(open_body.open_shell.as_ref().is_some_and(|f| !f.is_empty()));
        assert_eq!(open_body.mass.volume, 0.0);

        // 2. Full CST pipeline: SweepSurface -> SurfaceExtend (+5 mm along VMax) -> Thicken (2 mm)
        //    produces a watertight closed solid with positive volume and zero free edges.
        let full_src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "body 1 \"Panel\"\n",
            "feature 1 sweep_surface \"BaseSheet\" body=1 {\n",
            "    profile_points = [[0 mm, 0 mm, 0 mm], [10 mm, 0 mm, 0 mm]]\n",
            "    rail1 = [[0 mm, 0 mm, 0 mm], [0 mm, 20 mm, 0 mm]]\n",
            "    rail2 = [[10 mm, 0 mm, 0 mm], [10 mm, 20 mm, 0 mm]]\n",
            "}\n",
            "feature 2 surface_extend \"ExtendTip\" body=1 deps=1 {\n",
            "    side = v_max\n",
            "    distance = 5 mm\n",
            "}\n",
            "feature 3 thicken \"ThickenPanel\" body=1 deps=2 {\n",
            "    thickness = 2 mm\n",
            "}\n",
        );
        let full_doc = CstDocument::parse(full_src)?;
        let full_eval = evaluate_document(&full_doc, None, &sketches, &cfg)?;
        let solid_body = full_eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
        assert_eq!(solid_body.role, BodyRole::Solid);
        assert!(solid_body.open_shell.is_none());
        let topo = solid_body
            .solid
            .model
            .check_manifold_and_euler(solid_body.solid.solid)?;
        assert!(topo.volume > 0.0);
        // 10 mm x (20 + 5) mm x 2 mm = 500 mm^3
        assert!(
            (solid_body.mass.volume - 500.0).abs() < 5.0,
            "expected thickened extended panel volume ~500 mm^3, got {}",
            solid_body.mass.volume
        );
        Ok(())
    }

    #[test]
    fn far_side_counterbore_through_hole_exact_volume_and_watertight()
    -> Result<(), Box<dyn std::error::Error>> {
        use cadr::brep::{TessellationLod, TriangleBvh};

        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "body 1 \"Plate\"\n",
            "body 2 \"CsinkPlate\"\n",
            "feature 1 box \"PlateBox\" body=1 {\n",
            "    width = 40 mm\n",
            "    depth = 40 mm\n",
            "    height = 20 mm\n",
            "}\n",
            "feature 2 hole \"FarCbore\" body=1 deps=1 {\n",
            "    on_face = face:1:0:cap_end:0\n",
            "    diameter = 8 mm\n",
            "    far_side_counterbore = \"[14 mm, 5 mm]\"\n",
            "}\n",
            "feature 3 box \"PlateBox2\" body=2 {\n",
            "    width = 40 mm\n",
            "    depth = 40 mm\n",
            "    height = 20 mm\n",
            "}\n",
            "feature 4 hole \"FarCsink\" body=2 deps=3 {\n",
            "    on_face = face:3:0:cap_end:0\n",
            "    diameter = 8 mm\n",
            "    far_side_countersink = \"[14 mm, 90 deg]\"\n",
            "}\n",
        );

        let doc = CstDocument::parse(src)?;
        let sketches = BTreeMap::new();
        let cfg = EvaluatorConfig::default();
        let eval = evaluate_document(&doc, None, &sketches, &cfg)?;

        let plate = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
        let topo1 = plate
            .solid
            .model
            .check_manifold_and_euler(plate.solid.solid)?;
        assert_eq!(topo1.euler_characteristic, 0);
        assert_eq!(topo1.genus, 1);

        let expected_removed_cbore = PI * 16.0 * 20.0 + PI * (49.0 - 16.0) * 5.0;
        let actual_removed_cbore = 40.0 * 40.0 * 20.0 - plate.mass.volume;
        assert!(
            (actual_removed_cbore - expected_removed_cbore).abs() < 1e-2,
            "far-side counterbore removed volume {actual_removed_cbore} differs from analytical {expected_removed_cbore}"
        );

        // Verify counterbore enlargement lies at exit side (z = 2.5) rather than entry side (z = 17.5).
        let mesh = plate
            .solid
            .model
            .tessellate_solid(plate.solid.solid, TessellationLod::Fine)?;
        let bvh = TriangleBvh::from_mesh(&mesh.welded_positions, &mesh.welded_triangles);
        let hit_exit = bvh
            .ray_intersect([20.0, 20.0, 2.5], [1.0, 0.0, 0.0], 0.0, 19.5)
            .ok_or("missing radial hit inside far-side counterbore")?;
        let hit_entry = bvh
            .ray_intersect([20.0, 20.0, 17.5], [1.0, 0.0, 0.0], 0.0, 19.5)
            .ok_or("missing radial hit inside main bore")?;
        assert!(
            (hit_exit.t - 7.0).abs() < 1e-2,
            "exit radius got {}",
            hit_exit.t
        );
        assert!(
            (hit_entry.t - 4.0).abs() < 1e-2,
            "entry radius got {}",
            hit_entry.t
        );

        let csink_plate = eval.bodies.get(&BodyId(2)).ok_or("missing body 2")?;
        let topo2 = csink_plate
            .solid
            .model
            .check_manifold_and_euler(csink_plate.solid.solid)?;
        assert_eq!(topo2.euler_characteristic, 0);
        assert_eq!(topo2.genus, 1);
        let expected_removed_csink = PI * 16.0 * 20.0 + PI * 45.0;
        let actual_removed_csink = 40.0 * 40.0 * 20.0 - csink_plate.mass.volume;
        assert!(
            (actual_removed_csink - expected_removed_csink).abs() < 1e-2,
            "far-side countersink removed volume {actual_removed_csink} differs from analytical {expected_removed_csink}"
        );
        Ok(())
    }

    #[test]
    fn evaluate_document_teardrop_hole_and_path_sketches_sweep()
    -> Result<(), Box<dyn std::error::Error>> {
        use calibr_sketch::SketchPlane;

        let mut sketches = BTreeMap::new();
        let mut sq = Sketch2d::xy();
        sq.add_line([-1.5, -1.5], [1.5, -1.5], true, false)?;
        sq.add_line([1.5, -1.5], [1.5, 1.5], true, false)?;
        sq.add_line([1.5, 1.5], [-1.5, 1.5], true, false)?;
        sq.add_line([-1.5, 1.5], [-1.5, -1.5], true, false)?;
        sketches.insert("SqProf".to_string(), sq);

        let mut leg_xy = Sketch2d::xy();
        leg_xy.add_line([0.0, 0.0], [20.0, 0.0], true, false)?;
        leg_xy.add_arc([20.0, 10.0], 10.0, -FRAC_PI_2, FRAC_PI_2, true, false)?;
        sketches.insert("LegXY".to_string(), leg_xy);

        let plane_up =
            SketchPlane::from_origin_axes([30.0, 10.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0])?;
        let mut leg_up = Sketch2d::new(plane_up);
        leg_up.add_line([0.0, 0.0], [0.0, 15.0], true, false)?;
        sketches.insert("LegUp".to_string(), leg_up);

        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "body 1 \"Bracket\"\n",
            "body 2 \"Pipe\"\n",
            "feature 1 box \"Block\" body=1 {\n",
            "    width = 30 mm\n",
            "    depth = 30 mm\n",
            "    height = 30 mm\n",
            "}\n",
            "feature 2 hole \"HorizTeardrop\" body=1 deps=1 {\n",
            "    entry_point = [0 mm, 15 mm, 15 mm]\n",
            "    direction = [1, 0, 0]\n",
            "    kind = \"teardrop\"\n",
            "    diameter = 10 mm\n",
            "    overhang_angle_deg = 45 deg\n",
            "    up_axis = [0, 0, 1]\n",
            "}\n",
            "feature 3 nurbs_sweep \"ChainRail\" body=2 {\n",
            "    profile_sketch = \"SqProf\"\n",
            "    path_sketches = \"[LegXY, LegUp]\"\n",
            "    spine_samples = 16\n",
            "}\n",
        );

        let doc = CstDocument::parse(src)?;
        let cfg = EvaluatorConfig::default();
        let eval = evaluate_document(&doc, None, &sketches, &cfg)?;

        let bracket = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
        let topo_b = bracket
            .solid
            .model
            .check_manifold_and_euler(bracket.solid.solid)?;
        assert_eq!(topo_b.euler_characteristic, 0);
        assert_eq!(topo_b.genus, 1);
        let removed = 30.0 * 30.0 * 30.0 - bracket.mass.volume;
        let expected_removed = 30.0 * 25.0 * (0.75 * PI + 1.0);
        assert!(
            (removed - expected_removed).abs() < 1e-2,
            "CST teardrop removed volume {removed} differs from analytical {expected_removed}"
        );

        let pipe = eval.bodies.get(&BodyId(2)).ok_or("missing body 2")?;
        let topo_p = pipe
            .solid
            .model
            .check_manifold_and_euler(pipe.solid.solid)?;
        assert_eq!(topo_p.euler_characteristic, 2);
        assert_eq!(topo_p.genus, 0);
        let expected_pipe_vol = 9.0 * (35.0 + 5.0 * PI);
        let rel_err = (pipe.mass.volume - expected_pipe_vol).abs() / expected_pipe_vol;
        assert!(
            rel_err < 0.01,
            "path_sketches sweep volume rel_err={rel_err} (got {}, expected {expected_pipe_vol})",
            pipe.mass.volume
        );
        Ok(())
    }

    #[test]
    fn sharp_edges_fillet_and_chamfer_skip_smooth_tangent_edges()
    -> Result<(), Box<dyn std::error::Error>> {
        // Body 1: box with a pre-existing corner fillet (introducing smooth/tangent vertical
        // cylinder-to-plane edges) followed by `edges = "sharp"` fillet.
        // Body 2: box with a pre-existing corner fillet followed by `edges = "sharp"` chamfer.
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "body 1 \"FilletedBlock\"\n",
            "body 2 \"ChamferedBlock\"\n",
            "feature 1 box \"BaseA\" body=1 {\n",
            "    width = 40 mm\n",
            "    depth = 30 mm\n",
            "    height = 20 mm\n",
            "}\n",
            "feature 2 fillet \"CornerRoundA\" body=1 deps=1 {\n",
            "    radius = 4 mm\n",
            "    edges = near:[40 mm, 0 mm, 10 mm] | [40 mm, 30 mm, 10 mm]\n",
            "    edge_tol = 1 mm\n",
            "}\n",
            "feature 3 fillet \"SharpAllA\" body=1 deps=2 {\n",
            "    radius = 1 mm\n",
            "    edges = \"sharp\"\n",
            "}\n",
            "feature 4 box \"BaseB\" body=2 {\n",
            "    width = 40 mm\n",
            "    depth = 30 mm\n",
            "    height = 20 mm\n",
            "}\n",
            "feature 5 fillet \"CornerRoundB\" body=2 deps=4 {\n",
            "    radius = 4 mm\n",
            "    edges = near:[40 mm, 0 mm, 10 mm] | [40 mm, 30 mm, 10 mm]\n",
            "    edge_tol = 1 mm\n",
            "}\n",
            "feature 6 chamfer \"SharpAllB\" body=2 deps=5 {\n",
            "    distance = 1 mm\n",
            "    edges = \"sharp\"\n",
            "}\n",
        );

        let doc = CstDocument::parse(src)?;
        let eval = evaluate_document(&doc, None, &BTreeMap::new(), &EvaluatorConfig::default())?;

        let b1 = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
        let topo1 = b1.solid.model.check_manifold_and_euler(b1.solid.solid)?;
        assert_eq!(topo1.euler_characteristic, 2);
        assert!(b1.mass.volume > 0.0 && b1.mass.volume < 40.0 * 30.0 * 20.0);

        let b2 = eval.bodies.get(&BodyId(2)).ok_or("missing body 2")?;
        let topo2 = b2.solid.model.check_manifold_and_euler(b2.solid.solid)?;
        assert_eq!(topo2.euler_characteristic, 2);
        assert!(b2.mass.volume > 0.0 && b2.mass.volume < 40.0 * 30.0 * 20.0);

        // Confirm `edges = "all"` on a previously filleted body still rejects smooth/tangent edges,
        // proving `edges = "sharp"` genuinely filters them out.
        let fail_src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "body 1 \"FilletedBlock\"\n",
            "feature 1 box \"BaseA\" body=1 {\n",
            "    width = 40 mm\n",
            "    depth = 30 mm\n",
            "    height = 20 mm\n",
            "}\n",
            "feature 2 fillet \"CornerRoundA\" body=1 deps=1 {\n",
            "    radius = 4 mm\n",
            "    edges = near:[40 mm, 0 mm, 10 mm]\n",
            "    edge_tol = 1 mm\n",
            "}\n",
            "feature 3 fillet \"AllEdgesFail\" body=1 deps=2 {\n",
            "    radius = 1 mm\n",
            "    edges = \"all\"\n",
            "}\n",
        );
        let fail_doc = CstDocument::parse(fail_src)?;
        assert!(
            evaluate_document(
                &fail_doc,
                None,
                &BTreeMap::new(),
                &EvaluatorConfig::default()
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn extrude_cst_with_circular_and_polygonal_inner_holes_subtracts_exact_volume()
    -> Result<(), Box<dyn std::error::Error>> {
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "body 1 \"PlateWithCircleHole\"\n",
            "body 2 \"PlateWithPolyHole\"\n",
            "feature 1 extrude \"CircleHolePlate\" body=1 {\n",
            "    plane = xy\n",
            "    points = [[0 mm, 0 mm], [60 mm, 0 mm], [60 mm, 40 mm], [0 mm, 40 mm]]\n",
            "    hole_circles = [[30 mm, 20 mm, 8 mm]]\n",
            "    distance = 20 mm\n",
            "}\n",
            "feature 2 extrude \"PolyHolePlate\" body=2 {\n",
            "    plane = xy\n",
            "    width = 60 mm\n",
            "    height = 40 mm\n",
            "    hole_polygons = [[[20 mm, 10 mm], [40 mm, 10 mm], [40 mm, 30 mm], [20 mm, 30 mm]]]\n",
            "    distance = 10 mm\n",
            "}\n",
        );
        let doc = CstDocument::parse(src)?;
        let eval = evaluate_document(&doc, None, &BTreeMap::new(), &EvaluatorConfig::default())?;

        let b1 = eval.bodies.get(&BodyId(1)).ok_or("missing body 1")?;
        let expected_circle_vol = (60.0 * 40.0 - std::f64::consts::PI * 8.0 * 8.0) * 20.0;
        assert!(
            (b1.mass.volume - expected_circle_vol).abs() / expected_circle_vol < 0.01,
            "expected circular-hole extrude volume ~{expected_circle_vol:.2} mm^3, got {:.2}",
            b1.mass.volume
        );

        let b2 = eval.bodies.get(&BodyId(2)).ok_or("missing body 2")?;
        let expected_poly_vol = (60.0 * 40.0 - 20.0 * 20.0) * 10.0;
        assert!(
            (b2.mass.volume - expected_poly_vol).abs() / expected_poly_vol < 0.01,
            "expected polygonal-hole extrude volume ~{expected_poly_vol:.2} mm^3, got {:.2}",
            b2.mass.volume
        );
        Ok(())
    }

    #[test]
    fn group_union_on_flush_coaxial_bracket_and_disjoint_bolts_succeeds()
    -> Result<(), Box<dyn std::error::Error>> {
        let base_src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "param flange_w = 64 mm\n",
            "param span_y = 42 mm\n",
            "param web_h = 46 mm\n",
            "param wall = 12 mm\n",
            "body 1 \"Machined Bracket\"\n",
            "body 2 \"Bearing Clamp\"\n",
            "body 3 \"M6 Bolt A\"\n",
            "body 4 \"M6 Bolt B\"\n",
            "feature 1 extrude \"L-Flange Base\" body=1 {\n",
            "    plane = xz\n",
            "    points = [[0 mm, 0 mm], [64 mm, 0 mm], [64 mm, 12 mm], [14 mm, 12 mm], [14 mm, 46 mm], [0 mm, 46 mm]]\n",
            "    distance = span_y\n",
            "    symmetric = true\n",
            "}\n",
            "feature 2 hole \"Clamp Mount A\" body=1 deps=1 {\n",
            "    entry_point = [46 mm, -11 mm, 12 mm]\n",
            "    direction = -z\n",
            "    diameter = 6.5 mm\n",
            "    cbore_diameter = 11 mm\n",
            "    cbore_depth = 4 mm\n",
            "    depth = through\n",
            "}\n",
            "feature 3 hole \"Clamp Mount B\" body=1 deps=2 {\n",
            "    entry_point = [46 mm, 11 mm, 12 mm]\n",
            "    direction = -z\n",
            "    diameter = 6.5 mm\n",
            "    cbore_diameter = 11 mm\n",
            "    cbore_depth = 4 mm\n",
            "    depth = through\n",
            "}\n",
            "feature 4 hole \"Shaft Bore\" body=1 deps=3 {\n",
            "    entry_point = [14 mm, 0 mm, 30 mm]\n",
            "    direction = -x\n",
            "    diameter = 14 mm\n",
            "    depth = through\n",
            "}\n",
            "feature 5 fillet \"Corner Rounds\" body=1 deps=4 {\n",
            "    radius = 4 mm\n",
            "    edges = near:[64 mm, -21 mm, 6 mm] | [64 mm, 21 mm, 6 mm]\n",
            "    edge_tol = 2 mm\n",
            "}\n",
            "feature 6 cylinder \"Clamp Housing\" body=2 {\n",
            "    plane = yz@14 mm\n",
            "    center = [0 mm, 30 mm]\n",
            "    radius = 12 mm\n",
            "    height = 24 mm\n",
            "}\n",
            "feature 7 hole \"Bearing Bore\" body=2 deps=6 {\n",
            "    entry_point = [38 mm, 0 mm, 30 mm]\n",
            "    direction = -x\n",
            "    diameter = 14 mm\n",
            "    depth = through\n",
            "}\n",
            "feature 8 cylinder \"Fastener M6-A\" body=3 {\n",
            "    plane = xy@4 mm\n",
            "    center = [46 mm, -11 mm]\n",
            "    radius = 3.2 mm\n",
            "    height = 12 mm\n",
            "}\n",
            "feature 9 cylinder \"Fastener M6-B\" body=4 {\n",
            "    plane = xy@4 mm\n",
            "    center = [46 mm, 11 mm]\n",
            "    radius = 3.2 mm\n",
            "    height = 12 mm\n",
            "}\n",
        );

        let base_doc = CstDocument::parse(base_src)?;
        let base_eval = evaluate_document(
            &base_doc,
            None,
            &BTreeMap::new(),
            &EvaluatorConfig::default(),
        )?;
        let v1 = base_eval
            .bodies
            .get(&BodyId(1))
            .ok_or("missing body 1")?
            .mass
            .volume;
        let v2 = base_eval
            .bodies
            .get(&BodyId(2))
            .ok_or("missing body 2")?
            .mass
            .volume;
        let v3 = base_eval
            .bodies
            .get(&BodyId(3))
            .ok_or("missing body 3")?
            .mass
            .volume;
        let v4 = base_eval
            .bodies
            .get(&BodyId(4))
            .ok_or("missing body 4")?
            .mass
            .volume;

        // 1. Flush coplanar + coaxial union of Body 1 and Body 2 merges into 1 watertight solid.
        let pair_src = format!(
            "{base_src}feature 10 group \"Flush Union\" body=1 deps=5,7 {{\n    target_bodies = [1, 2]\n}}\n"
        );
        let pair_doc = CstDocument::parse(&pair_src)?;
        let pair_eval = evaluate_document(
            &pair_doc,
            None,
            &BTreeMap::new(),
            &EvaluatorConfig::default(),
        )?;
        assert!(!pair_eval.bodies.contains_key(&BodyId(2)));
        let merged = pair_eval
            .bodies
            .get(&BodyId(1))
            .ok_or("missing merged body 1")?;
        merged.solid.validate()?;
        let expected_pair_vol = v1 + v2;
        assert!(
            (merged.mass.volume - expected_pair_vol).abs() / expected_pair_vol < 1e-3,
            "expected merged volume ~{expected_pair_vol:.2} mm^3, got {:.2}",
            merged.mass.volume
        );

        // 2. Grouping all 4 bodies merges touching Body 1 + Body 2 and preserves disjoint bolts.
        let all_src = format!(
            "{base_src}feature 10 group \"Group All\" body=1 deps=1,2,3,4,5,6,7,8,9 {{\n    target_bodies = [1, 2, 3, 4]\n}}\n"
        );
        let all_doc = CstDocument::parse(&all_src)?;
        let all_eval = evaluate_document(
            &all_doc,
            None,
            &BTreeMap::new(),
            &EvaluatorConfig::default(),
        )?;
        assert_eq!(all_eval.bodies.len(), 3);
        assert!(all_eval.bodies.contains_key(&BodyId(1)));
        assert!(!all_eval.bodies.contains_key(&BodyId(2)));
        assert!(all_eval.bodies.contains_key(&BodyId(3)));
        assert!(all_eval.bodies.contains_key(&BodyId(4)));
        let mut total_vol = 0.0;
        for body in all_eval.bodies.values() {
            body.solid.validate()?;
            total_vol += body.mass.volume;
        }
        let expected_all_vol = v1 + v2 + v3 + v4;
        assert!(
            (total_vol - expected_all_vol).abs() / expected_all_vol < 1e-3,
            "expected total volume ~{expected_all_vol:.2} mm^3, got {total_vol:.2}"
        );
        Ok(())
    }
}
