//! Parametric feature-tree evaluation engine with configuration resolution and deterministic parallelism.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI, TAU};

use cadr::brep::{
    BooleanOp, BrepError, EvolutionHistory, ExtrudeConfig, FaceId, HoleKind, HoleSpec,
    MassProperties, OriginFeature, PathChain, PathSegment3d, Profile2d, ProfileLoop2d,
    ProfileSegment2d, RevolveConfig, TessellationLod, TriangleBvh,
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
    HistoryRoleKind, KernelSolid, KernelTransform, bboxes_overlap,
    build_far_side_seat_cutter_solid, build_hole_cutter_solid, build_teardrop_cutter_solid,
    enrich_step_history, hash_mass_properties, kernel_boolean, kernel_boolean_multi,
    kernel_boundary_surface, kernel_chamfer, kernel_combine_mass, kernel_cone, kernel_draft,
    kernel_extrude, kernel_extrude_drafted, kernel_far_side_seat, kernel_fillet,
    kernel_helix_thread, kernel_hole, kernel_loft_surface, kernel_nurbs_loft, kernel_nurbs_sweep,
    kernel_offset_open_shell, kernel_offset_solid, kernel_prism, kernel_revolve, kernel_rib,
    kernel_sew_flush_solids, kernel_shell, kernel_sphere, kernel_surface_extend,
    kernel_surface_knit, kernel_surface_trim, kernel_sweep_profile_chain_solid,
    kernel_sweep_surface, kernel_teardrop_hole, kernel_text3d, kernel_thicken, kernel_torus,
    kernel_variable_fillet, kernel_wedge, make_thin_wall_profile, profile2d_to_nurbs_section,
    propagate_tangent_chain, shift_profile_along_normal, transform_solid,
};
use crate::pattern::{
    PatternResult, eval_circular_pattern_with_skips, eval_linear_pattern_grid, eval_mirror_feature,
};
use crate::sheet_metal::{
    ChainedFlangeSpec, ChainedSheetMetalPart, ContourFlangeSpec, FlangeEdge, FlangeSpec,
    FlatPattern, HemSpec, JogSpec, SheetMetalModel, SheetMetalPart,
    build_chained_sheet_metal_solid, build_contour_flange_solid, build_sheet_metal_model_solid,
    unfold_chained_sheet_metal, unfold_contour_flange, unfold_sheet_metal_model,
};
use crate::spec::{
    AlignMode, AlignSpec, BodyRole, BooleanKind, BooleanOpSpec, BoundarySurfaceSpec, ChamferMode,
    ChamferOp, CircularPatternOp, DatumAxisSource, DatumAxisSpec, DatumPlaneRef, DatumPlaneSpec,
    DatumPointSource, DatumPointSpec, DraftSpec, DropToWorkplaneSpec, EdgeSelection, EdgeSelector,
    ExtrudeEndCondition, ExtrudeOp, FaceSelector, FeatureOp, FeatureTargetBody, FilletOp,
    GroupSpec, HelixThreadSpec, HoleKindSpec, HoleOp, LinearPatternOp, LoftSurfaceSpec, MirrorOp,
    NurbsLoftFeatureSpec, NurbsSectionSpec, NurbsSweepFeatureSpec, OffsetSolidSpec, ProfileSource,
    RevolveOp, RibSpec, SheetBaseFlangeSpec, SheetChainedFlangeSpec, SheetContourFlangeSpec,
    SheetEdgeFlangeSpec, SheetHemSpec, SheetJogSpec, ShellSpec, SketchPlaneSpec, SurfaceExtendSpec,
    SurfaceKnitSpec, SurfaceTrimSpec, SweepSurfaceSpec, ThickenSpec, VariableFilletSpec,
    VertexSelector, parse_feature_op,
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
    pub(crate) updated_chained_sheet: Option<(BodyId, ChainedSheetMetalPart)>,
    pub(crate) updated_contour_sheet: Option<(BodyId, ContourFlangeSpec)>,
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
            updated_chained_sheet: None,
            updated_contour_sheet: None,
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
            FeatureTargetBody::MergeInto(bid) | FeatureTargetBody::Auto(bid) => {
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
            for (bid, _) in &ls.section_edges {
                touch.reads.insert(*bid);
            }
            for (bid, _) in &ls.guide_edges {
                touch.reads.insert(*bid);
            }
            touch.writes.insert(ls.body);
        }
        FeatureOp::SweepSurface(ss) => {
            if let Some((bid, _)) = &ss.profile_edge {
                touch.reads.insert(*bid);
            }
            if let Some((bid, _)) = &ss.rail_edge {
                touch.reads.insert(*bid);
            }
            if let Some((bid, _)) = &ss.rail2_edge {
                touch.reads.insert(*bid);
            }
            touch.writes.insert(ss.body);
        }
        FeatureOp::BoundarySurface(bs) => {
            for (bid, _) in &bs.boundary_edges {
                touch.reads.insert(*bid);
            }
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
        FeatureOp::SheetContourFlange(sc) => {
            touch.writes.insert(sc.body);
            touch.global_alloc = true;
        }
        FeatureOp::SheetChainedFlange(scf) => {
            touch.reads.insert(scf.target_body);
            touch.writes.insert(scf.target_body);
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
            for &eb in &lp.extra_bodies {
                touch.reads.insert(eb);
            }
            if !lp.source_features.is_empty() || !lp.extra_bodies.is_empty() {
                touch.global_alloc = true;
            }
        }
        FeatureOp::CircularPattern(cp) => {
            touch.touch_pattern(
                cp.source_body,
                cp.target,
                cp.separate_bodies,
                cp.consume_source,
            );
            for &eb in &cp.extra_bodies {
                touch.reads.insert(eb);
            }
            if !cp.source_features.is_empty() || !cp.extra_bodies.is_empty() {
                touch.global_alloc = true;
            }
        }
        FeatureOp::Mirror(m) => {
            touch.reads.insert(m.source_body);
            touch.touch_target(m.target);
            for &eb in &m.extra_bodies {
                touch.reads.insert(eb);
            }
            if (m.keep_original && !m.merge)
                || !m.source_features.is_empty()
                || !m.extra_bodies.is_empty()
            {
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
    chained_sheets: BTreeMap<BodyId, ChainedSheetMetalPart>,
    contour_sheets: BTreeMap<BodyId, ContourFlangeSpec>,
    tapped_holes: BTreeMap<BodyId, Vec<TappedHoleMetadata>>,
}

struct WaveEvalCtx<'a> {
    slots: &'a BTreeMap<BodyId, LiveBodySlot>,
    ops: &'a BTreeMap<FeatureId, FeatureOp>,
    sketch_registry: &'a BTreeMap<String, ProfileSource>,
    sketches: &'a BTreeMap<String, Sketch2d>,
    datums: &'a DatumRegistry,
    sheet_models: &'a BTreeMap<BodyId, SheetMetalModel>,
    chained_sheets: &'a BTreeMap<BodyId, ChainedSheetMetalPart>,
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
    let mut chained_sheets: BTreeMap<BodyId, ChainedSheetMetalPart> = BTreeMap::new();
    let mut contour_sheets: BTreeMap<BodyId, ContourFlangeSpec> = BTreeMap::new();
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
            ops,
            sketch_registry,
            sketches,
            datums: &datums,
            sheet_models: &sheet_models,
            chained_sheets: &chained_sheets,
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
                chained_sheets.remove(&rem_id);
                contour_sheets.remove(&rem_id);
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
            if let Some((bid, ch)) = out.updated_chained_sheet {
                chained_sheets.insert(bid, ch);
            }
            if let Some((bid, cf)) = out.updated_contour_sheet {
                contour_sheets.insert(bid, cf);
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
        chained_sheets,
        contour_sheets,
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
        FeatureOp::Chamfer(ch) => eval_chamfer_feature(fid, ch, slots, origin),
        FeatureOp::Draft(dr) => eval_draft_feature(fid, dr, slots, origin),
        FeatureOp::Rib(rb) => eval_rib_feature(fid, rb, slots, ctx.datums, origin),
        FeatureOp::HelixThread(ht) => eval_helix_thread_feature(fid, ht, slots, origin),
        FeatureOp::Shell(sh) => eval_shell_feature(fid, sh, slots, origin),
        FeatureOp::OffsetSolid(off) => eval_offset_solid_feature(fid, off, slots, origin),
        FeatureOp::VariableFillet(vf) => eval_variable_fillet_feature(fid, vf, slots, origin),
        FeatureOp::NurbsSweep(sw) => eval_nurbs_sweep_feature(fid, sw, ctx, origin),
        FeatureOp::NurbsLoft(lf) => eval_nurbs_loft_feature(fid, lf, ctx, origin),
        FeatureOp::LoftSurface(ls) => eval_loft_surface_feature(fid, ls, ctx, origin),
        FeatureOp::SweepSurface(ss) => eval_sweep_surface_feature(fid, ss, ctx, origin),
        FeatureOp::BoundarySurface(bs) => eval_boundary_surface_feature(fid, bs, ctx, origin),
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
        FeatureOp::SheetContourFlange(sc) => {
            eval_sheet_contour_flange_feature(fid, sc, ctx, origin)
        }
        FeatureOp::SheetChainedFlange(scf) => eval_sheet_chained_flange_feature(
            fid,
            scf,
            slots,
            ctx.sheet_models,
            ctx.chained_sheets,
            origin,
        ),
        FeatureOp::Boolean(b) => eval_boolean_feature(fid, b, slots, origin),
        FeatureOp::LinearPattern(lp) => {
            eval_linear_pattern_feature(fid, lp, ctx, origin, ctx.parallel, next_auto_body_id)
        }
        FeatureOp::CircularPattern(cp) => {
            eval_circular_pattern_feature(fid, cp, ctx, origin, ctx.parallel, next_auto_body_id)
        }
        FeatureOp::Mirror(mir) => eval_mirror_op(fid, mir, ctx, origin, next_auto_body_id),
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

fn extrude_target_body_id(target: FeatureTargetBody) -> BodyId {
    match target {
        FeatureTargetBody::MergeInto(bid)
        | FeatureTargetBody::NewBody(bid)
        | FeatureTargetBody::Auto(bid) => bid,
    }
}

fn profile_centroid_3d(profile: &Profile2d) -> [f64; 3] {
    let pts = &profile.outer.segments;
    if pts.is_empty() {
        return profile.plane_origin;
    }
    let mut su = 0.0_f64;
    let mut sv = 0.0_f64;
    let mut count = 0usize;
    for seg in pts {
        if let Ok(p) = seg.start_point() {
            su += p[0];
            sv += p[1];
            count += 1;
        }
    }
    if count == 0 {
        return profile.plane_origin;
    }
    let n = count as f64;
    let cu = su / n;
    let cv = sv / n;
    [
        profile.plane_origin[0] + cu * profile.u_axis[0] + cv * profile.v_axis[0],
        profile.plane_origin[1] + cu * profile.u_axis[1] + cv * profile.v_axis[1],
        profile.plane_origin[2] + cu * profile.u_axis[2] + cv * profile.v_axis[2],
    ]
}

fn resolve_vertex_selector(
    solid: &KernelSolid,
    history: &[EvolutionHistory],
    selector: &VertexSelector,
    fid: FeatureId,
) -> Result<[f64; 3], FeatureError> {
    let vid = match selector {
        VertexSelector::Anchor(anchor) => solid.resolve_vertex_anchor(history, anchor, fid)?,
        VertexSelector::NearPoint {
            point_mm,
            tolerance_mm,
        } => solid.matching_vertex_near(*point_mm, *tolerance_mm)?,
    };
    let v = solid
        .model
        .vertices
        .get(vid)
        .ok_or_else(|| FeatureError::InvalidParameter(format!("missing vertex {vid:?}")))?;
    Ok(v.point)
}

fn discretize_profile_loop_2d(lp: &ProfileLoop2d) -> Result<Vec<[f64; 2]>, FeatureError> {
    let mut pts = Vec::new();
    for seg in &lp.segments {
        match seg {
            ProfileSegment2d::Line { start, .. } => pts.push(*start),
            ProfileSegment2d::Arc { .. } | ProfileSegment2d::Nurbs(_) => {
                let (t0, t1) = seg.domain();
                for k in 0..8 {
                    let t = t0 + (t1 - t0) * (k as f64 / 8.0);
                    pts.push(seg.eval(t)?);
                }
            }
            ProfileSegment2d::Circle { .. } => {
                let (t0, t1) = seg.domain();
                for k in 0..16 {
                    let t = t0 + (t1 - t0) * (k as f64 / 16.0);
                    pts.push(seg.eval(t)?);
                }
            }
        }
    }
    Ok(pts)
}

fn point_in_polygon_2d(pt: [f64; 2], poly: &[[f64; 2]]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let pi = poly[i];
        let pj = poly[j];
        let crosses_y = (pi[1] > pt[1]) != (pj[1] > pt[1]);
        if crosses_y {
            let x_int = pj[0] + (pt[1] - pj[1]) * (pi[0] - pj[0]) / (pi[1] - pj[1]);
            if pt[0] < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

fn sample_profile_interior_points_3d(profile: &Profile2d) -> Result<Vec<[f64; 3]>, FeatureError> {
    let outer_poly = discretize_profile_loop_2d(&profile.outer)?;
    if outer_poly.is_empty() {
        return Ok(vec![profile.plane_origin]);
    }
    let mut hole_polys = Vec::with_capacity(profile.holes.len());
    for hole in &profile.holes {
        hole_polys.push(discretize_profile_loop_2d(hole)?);
    }

    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    let mut su = 0.0;
    let mut sv = 0.0;
    for &p in &outer_poly {
        u_min = u_min.min(p[0]);
        u_max = u_max.max(p[0]);
        v_min = v_min.min(p[1]);
        v_max = v_max.max(p[1]);
        su += p[0];
        sv += p[1];
    }
    let centroid = [
        su / (outer_poly.len() as f64),
        sv / (outer_poly.len() as f64),
    ];
    let is_inside = |pt: [f64; 2]| -> bool {
        point_in_polygon_2d(pt, &outer_poly)
            && !hole_polys.iter().any(|hp| point_in_polygon_2d(pt, hp))
    };

    let mut samples_uv = Vec::new();
    if is_inside(centroid) {
        samples_uv.push(centroid);
    }
    let du = u_max - u_min;
    let dv = v_max - v_min;
    if du > 1e-9 && dv > 1e-9 {
        for ix in 0..5 {
            for iy in 0..5 {
                let u = u_min + ((ix as f64 + 0.5) / 5.0) * du;
                let v = v_min + ((iy as f64 + 0.5) / 5.0) * dv;
                if is_inside([u, v]) {
                    samples_uv.push([u, v]);
                }
            }
        }
    }
    if samples_uv.is_empty() {
        let step_scale = du.min(dv).max(1e-3);
        for i in 0..outer_poly.len() {
            let a = outer_poly[i];
            let b = outer_poly[(i + 1) % outer_poly.len()];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len = dx.hypot(dy);
            if len <= 1e-9 {
                continue;
            }
            let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
            let n_in = [-dy / len, dx / len];
            for frac in [0.05, 0.25] {
                let cand = [
                    mid[0] + frac * step_scale * n_in[0],
                    mid[1] + frac * step_scale * n_in[1],
                ];
                if is_inside(cand) {
                    samples_uv.push(cand);
                    break;
                }
            }
        }
    }
    if samples_uv.is_empty() {
        samples_uv.push(centroid);
    }

    let mut pts_3d = Vec::with_capacity(samples_uv.len());
    for uv in samples_uv {
        pts_3d.push(profile.lift_point(uv, 0.0)?);
    }
    Ok(pts_3d)
}

fn resolve_face_plane_signed_dist(
    base: &LiveBodySlot,
    selector: &FaceSelector,
    norm_profile: &Profile2d,
    n_hat: [f64; 3],
    fid: FeatureId,
) -> Result<f64, FeatureError> {
    let face_id = resolve_face_selector(&base.solid, &base.history, selector, fid)?;
    if let Ok((face_origin, face_normal)) = base.solid.face_plane_info(face_id) {
        let denom =
            n_hat[0] * face_normal[0] + n_hat[1] * face_normal[1] + n_hat[2] * face_normal[2];
        if denom.abs() <= 1e-6 {
            return Err(FeatureError::InvalidParameter(format!(
                "extrude {fid} target face plane is perpendicular to extrusion normal"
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
        if !signed_dist.is_finite() {
            return Err(FeatureError::InvalidParameter(format!(
                "extrude {fid} face intersection distance is non-finite"
            )));
        }
        return Ok(signed_dist);
    }

    // Curved / non-planar target face: raycast against target face triangles via BVH.
    let mesh = base
        .solid
        .model
        .tessellate_solid(base.solid.solid, TessellationLod::Fine)?;
    let bvh = TriangleBvh::from_mesh(&mesh.welded_positions, &mesh.welded_triangles);
    let origins = sample_profile_interior_points_3d(norm_profile)?;
    let mut best_fwd: Option<f64> = None;
    let mut best_bwd: Option<f64> = None;
    for orig in origins {
        for hit in bvh.ray_intersect_all(orig, n_hat, -f64::INFINITY, f64::INFINITY, 1e-6, 1e-6) {
            if mesh.triangle_faces.get(hit.triangle_index) != Some(&face_id) || !hit.t.is_finite() {
                continue;
            }
            if hit.t > 1e-4 {
                best_fwd = Some(best_fwd.map_or(hit.t, |cur| cur.min(hit.t)));
            } else if hit.t < -1e-4 {
                best_bwd = Some(best_bwd.map_or(hit.t, |cur| cur.max(hit.t)));
            }
        }
    }
    best_fwd.or(best_bwd).ok_or_else(|| {
        FeatureError::InvalidParameter(format!(
            "extrude {fid} target surface {face_id:?} was not hit along extrusion normal"
        ))
    })
}

fn resolve_extrude_up_to_next(
    base: &LiveBodySlot,
    norm_profile: &Profile2d,
    n_hat: [f64; 3],
    fid: FeatureId,
) -> Result<f64, FeatureError> {
    let dir_len = (n_hat[0] * n_hat[0] + n_hat[1] * n_hat[1] + n_hat[2] * n_hat[2]).sqrt();
    if !dir_len.is_finite() || dir_len <= 1e-12 {
        return Err(FeatureError::InvalidParameter(format!(
            "extrude {fid} UpToNext extrusion direction is degenerate"
        )));
    }
    let dir = [n_hat[0] / dir_len, n_hat[1] / dir_len, n_hat[2] / dir_len];
    let mesh = base
        .solid
        .model
        .tessellate_solid(base.solid.solid, TessellationLod::Fine)?;
    if mesh.welded_triangles.is_empty() {
        return Err(FeatureError::InvalidParameter(format!(
            "extrude {fid} UpToNext target solid has empty tessellation"
        )));
    }
    let bvh = TriangleBvh::from_mesh(&mesh.welded_positions, &mesh.welded_triangles);
    let origins = sample_profile_interior_points_3d(norm_profile)?;

    let mut best_hit: Option<(f64, FaceId, [f64; 3])> = None;
    for orig in origins {
        if let Some(hit) = bvh.ray_intersect(orig, dir, 1e-4, f64::INFINITY)
            && hit.t.is_finite()
            && hit.t > 1e-4
            && let Some(&face_id) = mesh.triangle_faces.get(hit.triangle_index)
        {
            let pt = [
                orig[0] + hit.t * dir[0],
                orig[1] + hit.t * dir[1],
                orig[2] + hit.t * dir[2],
            ];
            let is_closer = best_hit.is_none_or(|(best_t, _, _)| hit.t < best_t);
            if is_closer {
                best_hit = Some((hit.t, face_id, pt));
            }
        }
    }

    best_hit.map(|(t, _face_id, _pt)| t).ok_or_else(|| {
        FeatureError::InvalidParameter(format!(
            "extrude {fid} UpToNext found no forward surface hit along extrusion direction"
        ))
    })
}

#[allow(clippy::too_many_arguments)]
fn resolve_extrude_span_for_condition(
    fid: FeatureId,
    norm_profile: &Profile2d,
    n_hat: [f64; 3],
    target: FeatureTargetBody,
    cut: bool,
    symmetric: bool,
    distance_mm: f64,
    neg_depth: Option<f64>,
    end_condition: &ExtrudeEndCondition,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
) -> Result<(Profile2d, f64, bool), FeatureError> {
    match end_condition {
        ExtrudeEndCondition::Blind => {
            if let Some(d_neg) = neg_depth {
                if !d_neg.is_finite() || d_neg < 0.0 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "extrude {fid} neg_depth must be finite and non-negative, got {d_neg}"
                    )));
                }
                if symmetric && d_neg > 0.0 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "extrude {fid} cannot combine symmetric=true with positive neg_depth"
                    )));
                }
                if d_neg > 0.0 {
                    let shifted = shift_profile_along_normal(norm_profile, -d_neg)?;
                    Ok((shifted, distance_mm + d_neg, false))
                } else {
                    Ok((norm_profile.clone(), distance_mm, symmetric))
                }
            } else if cut && !symmetric {
                let target_bid = extrude_target_body_id(target);
                if let Some((s_min, s_max)) = project_body_along_normal(
                    slots.get(&target_bid),
                    norm_profile.plane_origin,
                    n_hat,
                ) && s_max <= 1e-6
                    && s_min < -1e-6
                {
                    let shifted = shift_profile_along_normal(norm_profile, -distance_mm)?;
                    Ok((shifted, distance_mm, false))
                } else {
                    Ok((norm_profile.clone(), distance_mm, false))
                }
            } else {
                Ok((norm_profile.clone(), distance_mm, symmetric))
            }
        }
        ExtrudeEndCondition::ThroughAll => {
            let target_bid = extrude_target_body_id(target);
            if slots.contains_key(&target_bid) {
                if let Some((s_min, s_max)) = project_body_along_normal(
                    slots.get(&target_bid),
                    norm_profile.plane_origin,
                    n_hat,
                ) {
                    if symmetric {
                        let lo = s_min.min(0.0) - 1.0;
                        let hi = s_max.max(0.0) + 1.0;
                        let shifted = shift_profile_along_normal(norm_profile, lo)?;
                        Ok((shifted, hi - lo, false))
                    } else if s_max > 0.0 {
                        Ok((norm_profile.clone(), s_max + 1.0, false))
                    } else {
                        let lo = s_min - 1.0;
                        let shifted = shift_profile_along_normal(norm_profile, lo)?;
                        Ok((shifted, (-lo).max(1.0), false))
                    }
                } else {
                    Ok((norm_profile.clone(), distance_mm.max(1.0), symmetric))
                }
            } else {
                if distance_mm <= 0.0 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "extrude {fid} ThroughAll without existing target body requires positive distance_mm"
                    )));
                }
                Ok((norm_profile.clone(), distance_mm, symmetric))
            }
        }
        ExtrudeEndCondition::UpToFace(selector) => {
            let target_bid = extrude_target_body_id(target);
            let base = slots
                .get(&target_bid)
                .ok_or(FeatureError::MissingBody(target_bid))?;
            let signed_dist =
                resolve_face_plane_signed_dist(base, selector, norm_profile, n_hat, fid)?;
            if signed_dist.abs() <= 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "extrude {fid} UpToFace target plane coincides with sketch plane (dist={signed_dist})"
                )));
            }
            if signed_dist > 0.0 {
                Ok((norm_profile.clone(), signed_dist, false))
            } else {
                let shifted = shift_profile_along_normal(norm_profile, signed_dist)?;
                Ok((shifted, -signed_dist, false))
            }
        }
        ExtrudeEndCondition::UpToNext => {
            let target_bid = extrude_target_body_id(target);
            let base = slots
                .get(&target_bid)
                .ok_or(FeatureError::MissingBody(target_bid))?;
            let signed_dist = resolve_extrude_up_to_next(base, norm_profile, n_hat, fid)?;
            if signed_dist > 0.0 {
                Ok((norm_profile.clone(), signed_dist, false))
            } else {
                let shifted = shift_profile_along_normal(norm_profile, signed_dist)?;
                Ok((shifted, -signed_dist, false))
            }
        }
        ExtrudeEndCondition::UpToVertex(v_sel) => {
            let target_bid = extrude_target_body_id(target);
            let base = slots
                .get(&target_bid)
                .ok_or(FeatureError::MissingBody(target_bid))?;
            let v_pt = resolve_vertex_selector(&base.solid, &base.history, v_sel, fid)?;
            let delta = [
                v_pt[0] - norm_profile.plane_origin[0],
                v_pt[1] - norm_profile.plane_origin[1],
                v_pt[2] - norm_profile.plane_origin[2],
            ];
            let signed_dist = delta[0] * n_hat[0] + delta[1] * n_hat[1] + delta[2] * n_hat[2];
            if !signed_dist.is_finite() || signed_dist.abs() <= 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "extrude {fid} UpToVertex lies on the sketch plane (dist={signed_dist})"
                )));
            }
            if signed_dist > 0.0 {
                Ok((norm_profile.clone(), signed_dist, false))
            } else {
                let shifted = shift_profile_along_normal(norm_profile, signed_dist)?;
                Ok((shifted, -signed_dist, false))
            }
        }
        ExtrudeEndCondition::OffsetFromSurface { face, offset_mm } => {
            if !offset_mm.is_finite() {
                return Err(FeatureError::InvalidParameter(format!(
                    "extrude {fid} OffsetFromSurface offset_mm must be finite, got {offset_mm}"
                )));
            }
            let target_bid = extrude_target_body_id(target);
            let base = slots
                .get(&target_bid)
                .ok_or(FeatureError::MissingBody(target_bid))?;
            let face_dist = resolve_face_plane_signed_dist(base, face, norm_profile, n_hat, fid)?;
            let signed_dist = face_dist + *offset_mm;
            if !signed_dist.is_finite() || signed_dist.abs() <= 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "extrude {fid} OffsetFromSurface produces zero depth (dist={signed_dist})"
                )));
            }
            if signed_dist > 0.0 {
                Ok((norm_profile.clone(), signed_dist, false))
            } else {
                let shifted = shift_profile_along_normal(norm_profile, signed_dist)?;
                Ok((shifted, -signed_dist, false))
            }
        }
    }
}

fn reflect_profile_loop_u(lp: &ProfileLoop2d) -> Result<ProfileLoop2d, FeatureError> {
    let mut segs = Vec::with_capacity(lp.segments.len());
    for seg in &lp.segments {
        let flipped = match seg {
            ProfileSegment2d::Line { start, end } => ProfileSegment2d::Line {
                start: [-start[0], start[1]],
                end: [-end[0], end[1]],
            },
            ProfileSegment2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => ProfileSegment2d::Arc {
                center: [-center[0], center[1]],
                radius: *radius,
                start_angle: PI - *start_angle,
                sweep: -*sweep,
            },
            ProfileSegment2d::Circle {
                center,
                radius,
                ccw,
            } => ProfileSegment2d::Circle {
                center: [-center[0], center[1]],
                radius: *radius,
                ccw: !*ccw,
            },
            ProfileSegment2d::Nurbs(nc) => {
                let ctrl: Vec<[f64; 3]> = nc
                    .control_points()
                    .iter()
                    .map(|&[wu, wv, w]| [-wu, wv, w])
                    .collect();
                ProfileSegment2d::Nurbs(
                    NurbsCurve2d::new(nc.degree(), nc.knots().to_vec(), ctrl)
                        .map_err(BrepError::from)?,
                )
            }
        };
        segs.push(flipped);
    }
    Ok(ProfileLoop2d::new(segs, lp.segment_ids.clone())?)
}

fn flip_profile_for_neg_normal(profile: &Profile2d) -> Result<Profile2d, FeatureError> {
    let neg_u = [-profile.u_axis[0], -profile.u_axis[1], -profile.u_axis[2]];
    let outer = reflect_profile_loop_u(&profile.outer)?;
    let mut holes = Vec::with_capacity(profile.holes.len());
    for hole in &profile.holes {
        holes.push(reflect_profile_loop_u(hole)?);
    }
    Ok(Profile2d::new(
        profile.plane_origin,
        neg_u,
        profile.v_axis,
        outer,
        holes,
    )?)
}

fn build_extrude_tool_solid(
    fid: FeatureId,
    ex: &ExtrudeOp,
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let base_profile = resolve_extrude_profile(ex, ctx)?;
    let profile = if let Some(t) = ex.thin_wall_mm {
        if !t.is_finite() || t <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "extrude {fid} thin_wall_mm must be finite and positive, got {t}"
            )));
        }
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

    if let Some(ref dir2) = ex.direction2 {
        let (p1, d1, s1) = resolve_extrude_span_for_condition(
            fid,
            &norm_profile,
            n_hat,
            ex.target,
            ex.cut,
            false,
            ex.distance_mm,
            None,
            &ex.end_condition,
            ctx.slots,
        )?;
        let neg_n = [-n_hat[0], -n_hat[1], -n_hat[2]];
        let flipped_profile = flip_profile_for_neg_normal(&norm_profile)?;
        let (p2, d2, s2) = resolve_extrude_span_for_condition(
            fid,
            &flipped_profile,
            neg_n,
            ex.target,
            ex.cut,
            false,
            dir2.distance_mm,
            None,
            &dir2.end_condition,
            ctx.slots,
        )?;

        let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let off1 = dot3(
            [
                p1.plane_origin[0] - norm_profile.plane_origin[0],
                p1.plane_origin[1] - norm_profile.plane_origin[1],
                p1.plane_origin[2] - norm_profile.plane_origin[2],
            ],
            n_hat,
        );
        let off2_neg = dot3(
            [
                p2.plane_origin[0] - norm_profile.plane_origin[0],
                p2.plane_origin[1] - norm_profile.plane_origin[1],
                p2.plane_origin[2] - norm_profile.plane_origin[2],
            ],
            neg_n,
        );
        let a1 = off1;
        let b1 = off1 + d1;
        let a2 = -(off2_neg + d2);
        let b2 = -off2_neg;

        if ex.draft_deg.is_none() && dir2.draft_deg.is_none() && !s1 && !s2 {
            if d2 <= 1e-6 {
                return kernel_extrude(&p1, ExtrudeConfig::new(d1, s1, origin));
            }
            if d1 <= 1e-6 {
                return kernel_extrude(&p2, ExtrudeConfig::new(d2, s2, origin));
            }
            if a1.max(a2) <= b1.min(b2) + 1e-6 {
                let lo = a1.min(a2);
                let hi = b1.max(b2);
                let shifted = shift_profile_along_normal(&norm_profile, lo)?;
                return kernel_extrude(&shifted, ExtrudeConfig::new(hi - lo, false, origin));
            }
        }

        if d1 <= 1e-6 && d2 <= 1e-6 {
            return kernel_extrude(&p1, ExtrudeConfig::new(d1, s1, origin));
        }
        if d2 <= 1e-6 {
            return if let Some(draft_deg) = ex.draft_deg {
                kernel_extrude_drafted(&p1, d1, s1, draft_deg, origin)
            } else {
                kernel_extrude(&p1, ExtrudeConfig::new(d1, s1, origin))
            };
        }
        if d1 <= 1e-6 {
            return if let Some(draft2) = dir2.draft_deg {
                kernel_extrude_drafted(&p2, d2, s2, draft2, origin)
            } else {
                kernel_extrude(&p2, ExtrudeConfig::new(d2, s2, origin))
            };
        }

        let (solid1, hist1) = if let Some(draft_deg) = ex.draft_deg {
            kernel_extrude_drafted(&p1, d1, s1, draft_deg, origin)?
        } else {
            kernel_extrude(&p1, ExtrudeConfig::new(d1, s1, origin))?
        };
        let step_origin = OriginFeature::new(origin.feature_id, origin.step.saturating_add(1));
        let (solid2, hist2) = if let Some(draft2) = dir2.draft_deg {
            kernel_extrude_drafted(&p2, d2, s2, draft2, step_origin)?
        } else {
            kernel_extrude(&p2, ExtrudeConfig::new(d2, s2, step_origin))?
        };
        let (merged, mut bool_hist) = if (a1 - b2).abs() <= 1e-6 {
            kernel_sew_flush_solids(&solid1, &solid2, p1.plane_origin, n_hat, step_origin)?
        } else {
            kernel_boolean(&solid1, &solid2, BooleanOp::Union)?
        };
        enrich_step_history(
            Some((&solid1, std::slice::from_ref(&hist1))),
            Some((&solid2, std::slice::from_ref(&hist2))),
            &merged,
            step_origin,
            HistoryRoleKind::Boolean,
            &mut bool_hist,
        )?;
        return Ok((merged, bool_hist));
    }

    let (work_profile, effective_dist, effective_sym) = resolve_extrude_span_for_condition(
        fid,
        &norm_profile,
        n_hat,
        ex.target,
        ex.cut,
        ex.symmetric,
        ex.distance_mm,
        ex.neg_depth,
        &ex.end_condition,
        ctx.slots,
    )?;

    if let Some(draft_deg) = ex.draft_deg {
        kernel_extrude_drafted(
            &work_profile,
            effective_dist,
            effective_sym,
            draft_deg,
            origin,
        )
    } else {
        kernel_extrude(
            &work_profile,
            ExtrudeConfig::new(effective_dist, effective_sym, origin),
        )
    }
}

fn eval_extrude_feature(
    fid: FeatureId,
    ex: &ExtrudeOp,
    ctx: &WaveEvalCtx<'_>,
) -> Result<EvalOutput, FeatureError> {
    let origin = OriginFeature::new(fid.0, 0);
    let (tool_solid, tool_hist) = build_extrude_tool_solid(fid, ex, ctx, origin)?;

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

fn rotate_vec3_around_axis(v: [f64; 3], axis: [f64; 3], angle_rad: f64) -> [f64; 3] {
    let (s, c) = angle_rad.sin_cos();
    let k_dot_v = axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2];
    let k_cross_v = [
        axis[1] * v[2] - axis[2] * v[1],
        axis[2] * v[0] - axis[0] * v[2],
        axis[0] * v[1] - axis[1] * v[0],
    ];
    [
        v[0] * c + k_cross_v[0] * s + axis[0] * k_dot_v * (1.0 - c),
        v[1] * c + k_cross_v[1] * s + axis[1] * k_dot_v * (1.0 - c),
        v[2] * c + k_cross_v[2] * s + axis[2] * k_dot_v * (1.0 - c),
    ]
}

fn rotate_point_around_axis(
    p: [f64; 3],
    origin: [f64; 3],
    axis_unit: [f64; 3],
    angle_rad: f64,
) -> [f64; 3] {
    let rel = [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]];
    let rot = rotate_vec3_around_axis(rel, axis_unit, angle_rad);
    [origin[0] + rot[0], origin[1] + rot[1], origin[2] + rot[2]]
}

fn build_revolve_tool_solid(
    fid: FeatureId,
    rev: &RevolveOp,
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let base_profile = if let Some(t) = rev.thin_wall_mm
        && let ProfileSource::Sketch { name, .. } = &rev.profile
        && let Some(sk) = ctx.sketches.get(name)
        && is_open_sketch_profile(&rev.profile, ctx.sketches)
    {
        thicken_open_sketch(sk, t)?
    } else {
        resolve_profile(&rev.profile, ctx.sketch_registry, ctx.sketches, ctx.datums)?
    };
    let profile = if let Some(t) = rev.thin_wall_mm {
        if !t.is_finite() || t <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "revolve {fid} thin_wall_mm must be finite and positive, got {t}"
            )));
        }
        if base_profile.holes.is_empty() && is_open_sketch_profile(&rev.profile, ctx.sketches) {
            base_profile
        } else {
            make_thin_wall_profile(&base_profile, t)?
        }
    } else {
        base_profile
    };

    let ax_len = (rev.axis_dir[0] * rev.axis_dir[0]
        + rev.axis_dir[1] * rev.axis_dir[1]
        + rev.axis_dir[2] * rev.axis_dir[2])
        .sqrt();
    if !ax_len.is_finite() || ax_len <= 1e-12 {
        return Err(FeatureError::InvalidParameter(format!(
            "revolve {fid} axis_dir has zero length"
        )));
    }
    let axis_unit = [
        rev.axis_dir[0] / ax_len,
        rev.axis_dir[1] / ax_len,
        rev.axis_dir[2] / ax_len,
    ];

    let sweep_angle = match &rev.end_condition {
        None | Some(ExtrudeEndCondition::Blind) => rev.angle_rad,
        Some(ExtrudeEndCondition::UpToFace(selector)) => {
            resolve_revolve_up_to_face_angle(fid, rev, &profile, axis_unit, selector, ctx.slots)?
        }
        Some(other) => {
            return Err(FeatureError::UnsupportedFeature(format!(
                "revolve {fid} does not support end_condition {other:?}"
            )));
        }
    };

    let work_profile = if rev.symmetric && sweep_angle < std::f64::consts::TAU - 1e-6 {
        let half = -0.5 * sweep_angle;
        Profile2d::new(
            rotate_point_around_axis(profile.plane_origin, rev.axis_origin_mm, axis_unit, half),
            rotate_vec3_around_axis(profile.u_axis, axis_unit, half),
            rotate_vec3_around_axis(profile.v_axis, axis_unit, half),
            profile.outer.clone(),
            profile.holes.clone(),
        )?
    } else {
        profile
    };

    kernel_revolve(
        &work_profile,
        RevolveConfig::new(rev.axis_origin_mm, rev.axis_dir, sweep_angle, origin),
    )
}

fn resolve_revolve_up_to_face_angle(
    fid: FeatureId,
    rev: &RevolveOp,
    profile: &Profile2d,
    axis_unit: [f64; 3],
    selector: &FaceSelector,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
) -> Result<f64, FeatureError> {
    let target_bid = extrude_target_body_id(rev.target);
    let base = slots
        .get(&target_bid)
        .ok_or(FeatureError::MissingBody(target_bid))?;
    let face_id = resolve_face_selector(&base.solid, &base.history, selector, fid)?;
    let (face_origin, face_normal) = base.solid.face_plane_info(face_id)?;
    let n_len = (face_normal[0] * face_normal[0]
        + face_normal[1] * face_normal[1]
        + face_normal[2] * face_normal[2])
        .sqrt();
    if !n_len.is_finite() || n_len <= 1e-12 {
        return Err(FeatureError::InvalidParameter(format!(
            "revolve {fid} UpToFace target face has degenerate normal"
        )));
    }
    let nf = [
        face_normal[0] / n_len,
        face_normal[1] / n_len,
        face_normal[2] / n_len,
    ];
    let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let sub3 = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

    let mut candidates_p0 = vec![profile_centroid_3d(profile)];
    if let Ok(samples) = sample_profile_interior_points_3d(profile) {
        candidates_p0.extend(samples);
    }
    let chosen = candidates_p0.into_iter().find_map(|p0| {
        let rel = sub3(p0, rev.axis_origin_mm);
        let d_ax = dot3(rel, axis_unit);
        let u_vec = [
            rel[0] - d_ax * axis_unit[0],
            rel[1] - d_ax * axis_unit[1],
            rel[2] - d_ax * axis_unit[2],
        ];
        let u_len = dot3(u_vec, u_vec).sqrt();
        if u_len > 1e-6 {
            let c_center = [
                rev.axis_origin_mm[0] + d_ax * axis_unit[0],
                rev.axis_origin_mm[1] + d_ax * axis_unit[1],
                rev.axis_origin_mm[2] + d_ax * axis_unit[2],
            ];
            Some((c_center, u_vec))
        } else {
            None
        }
    });
    let Some((c_center, u_vec)) = chosen else {
        return Err(FeatureError::InvalidParameter(format!(
            "revolve {fid} UpToFace profile lies entirely on the revolution axis"
        )));
    };
    let v_vec = [
        axis_unit[1] * u_vec[2] - axis_unit[2] * u_vec[1],
        axis_unit[2] * u_vec[0] - axis_unit[0] * u_vec[2],
        axis_unit[0] * u_vec[1] - axis_unit[1] * u_vec[0],
    ];

    let a = dot3(u_vec, nf);
    let b = dot3(v_vec, nf);
    let d = dot3(sub3(face_origin, c_center), nf);
    let r_amp = a.hypot(b);
    if !r_amp.is_finite() || r_amp <= 1e-9 {
        return Err(FeatureError::InvalidParameter(format!(
            "revolve {fid} UpToFace target plane is parallel to profile revolution circle"
        )));
    }
    let ratio = d / r_amp;
    if !ratio.is_finite() || ratio.abs() > 1.0 + 1e-6 {
        return Err(FeatureError::InvalidParameter(format!(
            "revolve {fid} UpToFace target plane does not intersect profile revolution circle"
        )));
    }

    let phi = b.atan2(a);
    let delta = ratio.clamp(-1.0, 1.0).acos();
    let mut angles = Vec::new();
    for raw in [phi + delta, phi - delta] {
        let mut ang = raw.rem_euclid(TAU);
        if ang <= 1e-6 {
            ang += TAU;
        }
        if !angles
            .iter()
            .any(|existing: &f64| (*existing - ang).abs() <= 1e-6)
        {
            angles.push(ang);
        }
    }
    angles.sort_by(f64::total_cmp);

    let mesh = base
        .solid
        .model
        .tessellate_solid(base.solid.solid, TessellationLod::Fine)?;
    let face_tris: Vec<[[f64; 3]; 3]> = mesh
        .welded_triangles
        .iter()
        .zip(mesh.triangle_faces.iter())
        .filter_map(|(&[ia, ib, ic], &tri_fid)| {
            if tri_fid == face_id {
                Some([
                    mesh.welded_positions[ia],
                    mesh.welded_positions[ib],
                    mesh.welded_positions[ic],
                ])
            } else {
                None
            }
        })
        .collect();
    let face_bvh = TriangleBvh::build(&face_tris);
    let hit_point_at = |ang: f64| -> [f64; 3] {
        let (s, c) = ang.sin_cos();
        [
            c_center[0] + c * u_vec[0] + s * v_vec[0],
            c_center[1] + c * u_vec[1] + s * v_vec[1],
            c_center[2] + c * u_vec[2] + s * v_vec[2],
        ]
    };

    if !face_bvh.is_empty() {
        for &ang in &angles {
            let p_hit = hit_point_at(ang);
            if let Some(closest) = face_bvh.point_distance_sq(p_hit)
                && closest.distance_sq <= 1e-2
            {
                return Ok(ang);
            }
        }
    }

    angles.into_iter().next().ok_or_else(|| {
        FeatureError::InvalidParameter(format!(
            "revolve {fid} UpToFace yielded no valid sweep angle"
        ))
    })
}

fn eval_revolve_feature(
    fid: FeatureId,
    rev: &RevolveOp,
    ctx: &WaveEvalCtx<'_>,
) -> Result<EvalOutput, FeatureError> {
    let origin = OriginFeature::new(fid.0, 0);
    let (tool_solid, tool_hist) = build_revolve_tool_solid(fid, rev, ctx, origin)?;

    apply_generative_target(
        rev.target, rev.cut, rev.role, fid, origin, tool_solid, tool_hist, ctx.slots,
    )
}

fn project_body_along_normal(
    slot: Option<&LiveBodySlot>,
    origin: [f64; 3],
    n_hat: [f64; 3],
) -> Option<(f64, f64)> {
    let base = slot?;
    let mut s_min = f64::INFINITY;
    let mut s_max = f64::NEG_INFINITY;
    for vid in base.solid.vertex_ids() {
        if let Some(v) = base.solid.model.vertices.get(vid) {
            let p = v.point;
            let s = (p[0] - origin[0]) * n_hat[0]
                + (p[1] - origin[1]) * n_hat[1]
                + (p[2] - origin[2]) * n_hat[2];
            s_min = s_min.min(s);
            s_max = s_max.max(s);
        }
    }
    (s_min.is_finite() && s_max.is_finite()).then_some((s_min, s_max))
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
            if slots.contains_key(&bid) {
                return Err(FeatureError::InvalidParameter(format!(
                    "feature {fid} explicitly sets `merge=false`/`mode=new` on occupied body {bid}; set `merge=true` (or omit `merge`) to union into body {bid}, or target a distinct `body=<next>`"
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
        FeatureTargetBody::MergeInto(bid) | FeatureTargetBody::Auto(bid) => {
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

fn resolve_hole_entry_and_dir(
    fid: FeatureId,
    on_face: Option<&calibr_model::EntityAnchor>,
    entry_point_mm: Option<[f64; 3]>,
    face_offset_uv_mm: Option<[f64; 2]>,
    direction: Option<[f64; 3]>,
    base: &LiveBodySlot,
) -> Result<([f64; 3], [f64; 3]), FeatureError> {
    if let Some(anchor) = on_face {
        let face_id = base.solid.resolve_face_anchor(&base.history, anchor, fid)?;
        let (face_origin, out_normal) = base.solid.face_plane_info(face_id)?;
        let sig = base.solid.face_signature(face_id)?;

        let mut entry = entry_point_mm.unwrap_or(sig.centroid);
        if let Some(uv_off) = face_offset_uv_mm {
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
        let dir = direction.unwrap_or([-out_normal[0], -out_normal[1], -out_normal[2]]);
        Ok((entry, dir))
    } else {
        let entry = entry_point_mm.ok_or_else(|| {
            FeatureError::InvalidParameter(format!("hole {fid} missing entry_point_mm"))
        })?;
        let dir = direction.ok_or_else(|| {
            FeatureError::InvalidParameter(format!("hole {fid} missing direction"))
        })?;
        Ok((entry, dir))
    }
}

fn hole_bore_and_seat_info(h: &HoleOp) -> (f64, f64, bool) {
    match h.kind {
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

    let (entry_point, direction) = resolve_hole_entry_and_dir(
        fid,
        h.on_face.as_ref(),
        h.entry_point_mm,
        h.face_offset_uv_mm,
        h.direction,
        base,
    )?;

    let mut tapped_meta: Option<TappedHoleMetadata> = None;
    let (bore_diameter_mm, front_seat_depth_mm, is_blind) = hole_bore_and_seat_info(h);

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
    if !h.extra_entry_points_mm.is_empty() {
        let mut cur_solid = output
            .updated_bodies
            .first()
            .map(|b| b.solid.clone())
            .unwrap_or_else(|| base.solid.clone());
        let mut cur_history = output
            .updated_bodies
            .first()
            .map(|b| b.history.clone())
            .unwrap_or_else(|| base.history.clone());
        let mut emitted = output.emitted_histories.clone();
        for (extra_idx, &extra_pt) in h.extra_entry_points_mm.iter().enumerate() {
            let step_origin = OriginFeature::new(
                origin.feature_id,
                origin.step.saturating_add(2 + extra_idx as u32),
            );
            let single = HoleOp {
                target_body: h.target_body,
                on_face: h.on_face.clone(),
                entry_point_mm: Some(extra_pt),
                face_offset_uv_mm: None,
                direction: Some(direction),
                kind: h.kind,
                far_side_seat: h.far_side_seat,
                standard: h.standard.clone(),
                extra_entry_points_mm: Vec::new(),
            };
            let temp_slot = LiveBodySlot {
                name: base.name.clone(),
                role: base.role,
                solid: cur_solid.clone(),
                history: cur_history.clone(),
            };
            let mut temp_slots = BTreeMap::new();
            temp_slots.insert(h.target_body, temp_slot);
            let sub_out = eval_hole_feature(fid, &single, &temp_slots, step_origin)?;
            if let Some(ub) = sub_out.updated_bodies.into_iter().next() {
                cur_solid = ub.solid;
                cur_history = ub.history;
            }
            emitted.extend(sub_out.emitted_histories);
        }
        output.updated_bodies = vec![UpdatedBody {
            id: h.target_body,
            name: None,
            role: None,
            solid: cur_solid,
            history: cur_history,
        }];
        output.emitted_histories = emitted;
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
    let (out_solid, hist) = if !fil.variable_radii.is_empty() {
        let mut resolved = Vec::new();
        let mut seen_edges = BTreeSet::new();
        for (sel, law) in &fil.variable_radii {
            let seeds = resolve_edge_selector(&base.solid, &base.history, sel, fid)?;
            let expanded = if fil.tangent_chain {
                propagate_tangent_chain(&base.solid, &seeds, fil.tangent_angle_tol_deg)
            } else {
                seeds
            };
            for eid in expanded {
                if seen_edges.insert(eid) {
                    resolved.push((eid, law.clone()));
                }
            }
        }
        kernel_variable_fillet(&base.solid, &resolved)?
    } else {
        let seeds = resolve_edge_selection(&base.solid, &base.history, &fil.edges, fid)?;
        let edge_ids = if fil.tangent_chain {
            propagate_tangent_chain(&base.solid, &seeds, fil.tangent_angle_tol_deg)
        } else {
            seeds
        };
        kernel_fillet(&base.solid, &edge_ids, fil.radius_mm)?
    };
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
    ch: &ChamferOp,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&ch.target_body)
        .ok_or(FeatureError::MissingBody(ch.target_body))?;
    let seeds = resolve_edge_selection(&base.solid, &base.history, &ch.edges, fid)?;
    let edge_ids = if ch.tangent_chain {
        propagate_tangent_chain(&base.solid, &seeds, ch.tangent_angle_tol_deg)
    } else {
        seeds
    };
    let (d1_mm, d2_mm) = match ch.mode {
        ChamferMode::TwoDistances => (ch.d1_mm, ch.d2_mm),
        ChamferMode::DistanceAngle {
            distance_mm,
            angle_deg,
        } => {
            if !distance_mm.is_finite() || distance_mm <= 0.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "chamfer {fid} distance_mm must be positive, got {distance_mm}"
                )));
            }
            if !angle_deg.is_finite() || angle_deg <= 0.0 || angle_deg >= 90.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "chamfer {fid} angle_deg must be in (0, 90), got {angle_deg}"
                )));
            }
            (distance_mm, distance_mm * angle_deg.to_radians().tan())
        }
    };
    let (out_solid, hist) = kernel_chamfer(&base.solid, &edge_ids, d1_mm, d2_mm)?;
    finalize_single_body_edit(
        fid,
        ch.target_body,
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
    if base.role == BodyRole::Surface {
        let (out_solid, hist) = kernel_offset_open_shell(&base.solid, off.distance, origin)?;
        return finalize_single_body_edit(
            fid,
            off.body,
            base,
            out_solid,
            hist,
            origin,
            HistoryRoleKind::Surface,
        );
    }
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
    let mut seen_edges = BTreeSet::new();
    for (sel, law) in &vf.edge_laws {
        let seeds = resolve_edge_selector(&base.solid, &base.history, sel, fid)?;
        let expanded = if vf.tangent_chain {
            propagate_tangent_chain(&base.solid, &seeds, vf.tangent_angle_tol_deg)
        } else {
            seeds
        };
        for eid in expanded {
            if seen_edges.insert(eid) {
                resolved.push((eid, law.clone()));
            }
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

fn eval_sheet_contour_flange_feature(
    fid: FeatureId,
    sc: &SheetContourFlangeSpec,
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let profile_points_mm = if let Some(ref sketch_name) = sc.profile_sketch {
        sample_sketch_polyline_2d(sketch_name, ctx)?
    } else {
        sc.profile_points_mm.clone()
    };
    let spec = ContourFlangeSpec {
        name: sc.name.clone(),
        profile_points_mm,
        thickness_mm: sc.thickness_mm,
        inner_radius_mm: sc.inner_radius_mm,
        extrude_width_mm: sc.extrude_width_mm,
        allowance: sc.allowance.clone(),
    };
    let (solid, mut hist) = build_contour_flange_solid(&spec, origin)?;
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
            id: sc.body,
            name: Some(sc.name.clone()),
            role: Some(BodyRole::Solid),
            solid,
            history: vec![hist.clone()],
        }],
        emitted_histories: vec![hist],
        updated_contour_sheet: Some((sc.body, spec)),
        ..EvalOutput::empty(fid)
    })
}

fn eval_sheet_chained_flange_feature(
    fid: FeatureId,
    scf: &SheetChainedFlangeSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    sheet_models: &BTreeMap<BodyId, SheetMetalModel>,
    chained_sheets: &BTreeMap<BodyId, ChainedSheetMetalPart>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let base = slots
        .get(&scf.target_body)
        .ok_or(FeatureError::MissingBody(scf.target_body))?;
    let mut chained = if let Some(existing) = chained_sheets.get(&scf.target_body) {
        existing.clone()
    } else if let Some(sm) = sheet_models.get(&scf.target_body) {
        if !sm.hems.is_empty() || !sm.jogs.is_empty() || sm.part.flanges.len() > 1 {
            return Err(FeatureError::InvalidParameter(format!(
                "sheet_chained_flange {fid} requires a single-edge sheet base/flange on body {}",
                scf.target_body
            )));
        }
        let attach_edge = sm
            .part
            .flanges
            .first()
            .and_then(|f| {
                FlangeEdge::from_segment(
                    f.edge_start,
                    f.edge_end,
                    sm.part.base_width_mm,
                    sm.part.base_depth_mm,
                )
            })
            .unwrap_or(FlangeEdge::Right);
        let (base_length_mm, width_mm) = match attach_edge {
            FlangeEdge::Front | FlangeEdge::Back => (sm.part.base_depth_mm, sm.part.base_width_mm),
            FlangeEdge::Left | FlangeEdge::Right => (sm.part.base_width_mm, sm.part.base_depth_mm),
        };
        let chained_flanges = sm
            .part
            .flanges
            .first()
            .map(|f| {
                vec![ChainedFlangeSpec {
                    id: f.id,
                    parent_flange_id: 0,
                    length_mm: f.length_mm,
                    angle_rad: f.angle_rad,
                    inner_radius_mm: f.inner_radius_mm,
                    direction: f.direction,
                    relief: f.relief,
                }]
            })
            .unwrap_or_default();
        ChainedSheetMetalPart {
            name: sm.part.name.clone(),
            thickness_mm: sm.part.thickness_mm,
            base_length_mm,
            width_mm,
            attach_edge,
            allowance: sm.part.allowance.clone(),
            chained_flanges,
        }
    } else {
        return Err(FeatureError::InvalidParameter(format!(
            "sheet_chained_flange {fid} targets body {} which is not a sheet-metal body",
            scf.target_body
        )));
    };

    let parent_flange_id = if scf.parent_flange_id == 0 {
        chained.chained_flanges.last().map_or(0, |f| f.id)
    } else {
        scf.parent_flange_id
    };
    chained.chained_flanges.push(ChainedFlangeSpec {
        id: scf.flange_id,
        parent_flange_id,
        length_mm: scf.length_mm,
        angle_rad: scf.angle_rad,
        inner_radius_mm: scf.inner_radius_mm,
        direction: scf.direction,
        relief: scf.relief,
    });

    let (solid, mut hist) = build_chained_sheet_metal_solid(&chained, origin)?;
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
            id: scf.target_body,
            name: None,
            role: None,
            solid,
            history: next_chain,
        }],
        emitted_histories: vec![hist],
        updated_chained_sheet: Some((scf.target_body, chained)),
        ..EvalOutput::empty(fid)
    })
}

fn sample_sketch_polyline_2d(
    sketch_name: &str,
    ctx: &WaveEvalCtx<'_>,
) -> Result<Vec<[f64; 2]>, FeatureError> {
    let mut pts = Vec::new();
    let push_pt = |pts: &mut Vec<[f64; 2]>, p: [f64; 2]| {
        if pts
            .last()
            .is_none_or(|&prev: &[f64; 2]| (prev[0] - p[0]).hypot(prev[1] - p[1]) > 1e-7)
        {
            pts.push(p);
        }
    };
    if let Some(sk) = ctx.sketches.get(sketch_name) {
        for seg in sk.segments.values() {
            if seg.is_construction {
                continue;
            }
            for pseg in sketch_kind_to_profile_segments(&seg.kind)? {
                let (d0, d1) = pseg.domain();
                let steps = match pseg {
                    ProfileSegment2d::Line { .. } => 1,
                    _ => 8,
                };
                for k in 0..=steps {
                    let t = d0 + (d1 - d0) * (k as f64 / steps as f64);
                    push_pt(&mut pts, pseg.eval(t)?);
                }
            }
        }
    } else if ctx.sketch_registry.contains_key(sketch_name) {
        let prof = resolve_profile(
            &ProfileSource::Sketch {
                name: sketch_name.to_string(),
                region_index: 0,
            },
            ctx.sketch_registry,
            ctx.sketches,
            ctx.datums,
        )?;
        for pseg in &prof.outer.segments {
            let (d0, d1) = pseg.domain();
            let steps = match pseg {
                ProfileSegment2d::Line { .. } => 1,
                _ => 8,
            };
            for k in 0..=steps {
                let t = d0 + (d1 - d0) * (k as f64 / steps as f64);
                push_pt(&mut pts, pseg.eval(t)?);
            }
        }
    } else {
        return Err(FeatureError::MissingSketch(sketch_name.to_string()));
    }
    if pts.len() < 2 {
        return Err(FeatureError::InvalidParameter(format!(
            "contour flange sketch `{sketch_name}` produced fewer than 2 points"
        )));
    }
    Ok(pts)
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
        FeatureTargetBody::MergeInto(bid) | FeatureTargetBody::Auto(bid)
            if bid != source_body && slots.contains_key(&bid)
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

fn build_hole_tool_solid(
    sf_id: FeatureId,
    h: &HoleOp,
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
    base_solid: Option<&KernelSolid>,
) -> Result<Vec<(KernelSolid, EvolutionHistory)>, FeatureError> {
    let base = ctx
        .slots
        .get(&h.target_body)
        .ok_or(FeatureError::MissingBody(h.target_body))?;
    let ref_solid = base_solid.unwrap_or(&base.solid);

    let (primary_entry, primary_dir) = resolve_hole_entry_and_dir(
        sf_id,
        h.on_face.as_ref(),
        h.entry_point_mm,
        h.face_offset_uv_mm,
        h.direction,
        base,
    )?;
    let (bore_diameter_mm, front_seat_depth_mm, is_blind) = hole_bore_and_seat_info(h);
    if h.far_side_seat.is_some() && is_blind {
        return Err(FeatureError::InvalidParameter(format!(
            "hole {sf_id} cannot specify a far_side_seat on a blind hole"
        )));
    }

    let mut placements = vec![(primary_entry, primary_dir)];
    for &extra_pt in &h.extra_entry_points_mm {
        let (pt, dir) = resolve_hole_entry_and_dir(
            sf_id,
            h.on_face.as_ref(),
            Some(extra_pt),
            None,
            Some(primary_dir),
            base,
        )?;
        placements.push((pt, dir));
    }

    let mut tools =
        Vec::with_capacity(placements.len() * if h.far_side_seat.is_some() { 2 } else { 1 });
    let mut step_cursor = origin.step;
    for (entry_point, direction) in placements {
        let step_origin = OriginFeature::new(origin.feature_id, step_cursor);
        step_cursor = step_cursor.saturating_add(1);
        let (main_solid, main_hist) = match h.kind {
            HoleKindSpec::Simple {
                diameter_mm,
                depth_mm,
                tip_angle_rad,
            } => build_hole_cutter_solid(
                ref_solid,
                HoleSpec::new(
                    entry_point,
                    direction,
                    HoleKind::Simple {
                        diameter: diameter_mm,
                        depth: depth_mm,
                        tip_angle: tip_angle_rad,
                    },
                    step_origin,
                ),
            )?,
            HoleKindSpec::Counterbore {
                diameter_mm,
                depth_mm,
                cbore_diameter_mm,
                cbore_depth_mm,
            } => build_hole_cutter_solid(
                ref_solid,
                HoleSpec::new(
                    entry_point,
                    direction,
                    HoleKind::Counterbore {
                        diameter: diameter_mm,
                        depth: depth_mm,
                        cbore_diameter: cbore_diameter_mm,
                        cbore_depth: cbore_depth_mm,
                    },
                    step_origin,
                ),
            )?,
            HoleKindSpec::Countersink {
                diameter_mm,
                depth_mm,
                csink_diameter_mm,
                csink_angle_rad,
            } => build_hole_cutter_solid(
                ref_solid,
                HoleSpec::new(
                    entry_point,
                    direction,
                    HoleKind::Countersink {
                        diameter: diameter_mm,
                        depth: depth_mm,
                        csink_diameter: csink_diameter_mm,
                        csink_angle: csink_angle_rad,
                    },
                    step_origin,
                ),
            )?,
            HoleKindSpec::Tapped {
                pitch_mm,
                minor_diameter_mm,
                depth_mm,
            } => {
                if !pitch_mm.is_finite() || pitch_mm <= 0.0 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "tapped hole {sf_id} pitch_mm must be finite and positive, got {pitch_mm}"
                    )));
                }
                if !minor_diameter_mm.is_finite() || minor_diameter_mm <= 0.0 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "tapped hole {sf_id} minor_diameter_mm must be finite and positive, got {minor_diameter_mm}"
                    )));
                }
                build_hole_cutter_solid(
                    ref_solid,
                    HoleSpec::new(
                        entry_point,
                        direction,
                        HoleKind::Simple {
                            diameter: minor_diameter_mm,
                            depth: depth_mm,
                            tip_angle: None,
                        },
                        step_origin,
                    ),
                )?
            }
            HoleKindSpec::Teardrop {
                diameter_mm,
                depth_mm,
                overhang_angle_deg,
                up_axis,
            } => build_teardrop_cutter_solid(
                ref_solid,
                entry_point,
                direction,
                diameter_mm,
                depth_mm,
                overhang_angle_deg,
                up_axis,
                step_origin,
            )?,
        };
        tools.push((main_solid, main_hist));

        if let Some(seat) = h.far_side_seat {
            let seat_origin = OriginFeature::new(origin.feature_id, step_cursor);
            step_cursor = step_cursor.saturating_add(1);
            let (seat_solid, seat_hist) = build_far_side_seat_cutter_solid(
                ref_solid,
                entry_point,
                direction,
                bore_diameter_mm,
                front_seat_depth_mm,
                seat,
                seat_origin,
            )?;
            tools.push((seat_solid, seat_hist));
        }
    }
    Ok(tools)
}

fn build_feature_tool_solids(
    sf_id: FeatureId,
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
    base_solid: Option<&KernelSolid>,
) -> Result<Vec<(KernelSolid, EvolutionHistory, bool)>, FeatureError> {
    let op = ctx
        .ops
        .get(&sf_id)
        .ok_or(FeatureError::MissingFeature(sf_id))?;
    match op {
        FeatureOp::Extrude(ex) => {
            let (solid, hist) = build_extrude_tool_solid(sf_id, ex, ctx, origin)?;
            Ok(vec![(solid, hist, ex.cut)])
        }
        FeatureOp::Revolve(rev) => {
            let (solid, hist) = build_revolve_tool_solid(sf_id, rev, ctx, origin)?;
            Ok(vec![(solid, hist, rev.cut)])
        }
        FeatureOp::Hole(h) => {
            let tools = build_hole_tool_solid(sf_id, h, ctx, origin, base_solid)?;
            Ok(tools
                .into_iter()
                .map(|(solid, hist)| (solid, hist, true))
                .collect())
        }
        other => Err(FeatureError::InvalidParameter(format!(
            "feature {sf_id} ({other:?}) cannot be patterned as a standalone feature tool"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_feature_level_pattern(
    fid: FeatureId,
    target_bid: BodyId,
    source_features: &[FeatureId],
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
    working_slots: &mut BTreeMap<BodyId, LiveBodySlot>,
    combined: &mut EvalOutput,
    make_pattern: impl Fn(
        &KernelSolid,
        &[EvolutionHistory],
        OriginFeature,
    ) -> Result<PatternResult, FeatureError>,
) -> Result<(), FeatureError> {
    let base = working_slots
        .get(&target_bid)
        .ok_or(FeatureError::MissingBody(target_bid))?
        .clone();
    let mut cur_solid = base.solid.clone();
    let mut cur_history = base.history.clone();

    for (f_idx, &sf_id) in source_features.iter().enumerate() {
        let feat_origin = OriginFeature::new(origin.feature_id, (f_idx as u32) * 1000);
        let tool_list = build_feature_tool_solids(sf_id, ctx, feat_origin, Some(&cur_solid))?;
        let mut step_cursor = feat_origin.step;
        for (tool_solid, tool_hist, is_cut) in tool_list {
            let tool_origin = OriginFeature::new(origin.feature_id, step_cursor);
            let pat = make_pattern(&tool_solid, std::slice::from_ref(&tool_hist), tool_origin)?;
            let bool_op = if is_cut {
                BooleanOp::Difference
            } else {
                BooleanOp::Union
            };
            step_cursor = step_cursor.saturating_add(1);
            for (inst_idx, (inst_solid, inst_hist)) in pat
                .solids
                .into_iter()
                .zip(pat.instance_histories)
                .enumerate()
            {
                let b_origin = OriginFeature::new(origin.feature_id, step_cursor);
                step_cursor = step_cursor.saturating_add(1);
                let (mut solids, mut bool_hist) =
                    kernel_boolean_multi(&cur_solid, &inst_solid, bool_op)?;
                if solids.len() != 1 {
                    return Err(FeatureError::NonManifold(format!(
                        "feature pattern {fid} instance {inst_idx} expected 1 solid, got {}",
                        solids.len()
                    )));
                }
                let next_solid = solids.pop().ok_or_else(|| {
                    FeatureError::NonManifold(
                        "feature pattern boolean returned no solid".to_string(),
                    )
                })?;
                enrich_step_history(
                    Some((&cur_solid, &cur_history)),
                    Some((&inst_solid, &inst_hist)),
                    &next_solid,
                    b_origin,
                    HistoryRoleKind::Boolean,
                    &mut bool_hist,
                )?;
                cur_solid = next_solid;
                cur_history.push(bool_hist.clone());
                combined.emitted_histories.push(bool_hist);
            }
        }
    }

    if let Some(slot) = working_slots.get_mut(&target_bid) {
        slot.solid = cur_solid.clone();
        slot.history = cur_history.clone();
    }
    combined.updated_bodies.push(UpdatedBody {
        id: target_bid,
        name: None,
        role: None,
        solid: cur_solid,
        history: cur_history,
    });
    Ok(())
}

fn dedup_extra_bodies(primary: Option<BodyId>, extra_bodies: &[BodyId]) -> Vec<BodyId> {
    let mut ids = Vec::new();
    if let Some(p) = primary {
        ids.push(p);
    }
    for &eb in extra_bodies {
        if !ids.contains(&eb) {
            ids.push(eb);
        }
    }
    ids
}

#[allow(clippy::too_many_arguments)]
fn apply_pattern_bodies(
    fid: FeatureId,
    primary_source_body: BodyId,
    body_ids: &[BodyId],
    op_target: FeatureTargetBody,
    subtract: bool,
    consume_source: bool,
    origin: OriginFeature,
    step_base: u32,
    working_slots: &mut BTreeMap<BodyId, LiveBodySlot>,
    combined: &mut EvalOutput,
    cursor_next_id: &mut u64,
    make_pat: impl Fn(&LiveBodySlot, bool, OriginFeature) -> Result<PatternResult, FeatureError>,
) -> Result<(), FeatureError> {
    for (b_idx, &bid) in body_ids.iter().enumerate() {
        let source = working_slots
            .get(&bid)
            .ok_or(FeatureError::MissingBody(bid))?
            .clone();
        let is_primary = bid == primary_source_body;
        let target = match op_target {
            FeatureTargetBody::MergeInto(tb) if tb != bid => FeatureTargetBody::MergeInto(tb),
            _ if is_primary => op_target,
            _ => FeatureTargetBody::NewBody(bid),
        };
        let merging_into_other = is_merging_into_other(target, bid, working_slots);
        let step_origin = OriginFeature::new(
            origin.feature_id,
            step_base.saturating_add((b_idx as u32) * 1000),
        );
        let pat = make_pat(&source, merging_into_other, step_origin)?;
        let consume_this = consume_source
            && (is_primary || matches!(target, FeatureTargetBody::MergeInto(tb) if tb != bid));
        let out = finalize_pattern_target(
            PatternTargetSpec {
                fid,
                source_name: &source.name,
                source_body: bid,
                target,
                subtract,
                consume_source: consume_this,
                origin: step_origin,
                next_auto_body_id: *cursor_next_id,
            },
            pat,
            working_slots,
        )?;
        for rem_id in &out.removed_bodies {
            working_slots.remove(rem_id);
            combined.updated_bodies.retain(|ub| ub.id != *rem_id);
            if !combined.removed_bodies.contains(rem_id) {
                combined.removed_bodies.push(*rem_id);
            }
        }
        for ub in out.updated_bodies {
            *cursor_next_id = (*cursor_next_id).max(ub.id.0.saturating_add(1));
            if let Some(slot) = working_slots.get_mut(&ub.id) {
                slot.solid = ub.solid.clone();
                slot.history = ub.history.clone();
                if let Some(ref nm) = ub.name {
                    slot.name = nm.clone();
                }
                if let Some(r) = ub.role {
                    slot.role = r;
                }
            } else {
                working_slots.insert(
                    ub.id,
                    LiveBodySlot {
                        name: ub
                            .name
                            .clone()
                            .unwrap_or_else(|| format!("Body {}", ub.id.0)),
                        role: ub.role.unwrap_or(BodyRole::Solid),
                        solid: ub.solid.clone(),
                        history: ub.history.clone(),
                    },
                );
            }
            if let Some(existing) = combined.updated_bodies.iter_mut().find(|e| e.id == ub.id) {
                *existing = ub;
            } else {
                combined.updated_bodies.push(ub);
            }
        }
        combined.emitted_histories.extend(out.emitted_histories);
    }
    Ok(())
}

fn eval_linear_pattern_feature(
    fid: FeatureId,
    lp: &LinearPatternOp,
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
    parallel: bool,
    next_auto_body_id: u64,
) -> Result<EvalOutput, FeatureError> {
    let mut working_slots = ctx.slots.clone();
    let mut combined = EvalOutput::empty(fid);
    let mut cursor_next_id = next_auto_body_id;

    let body_ids = if !lp.source_features.is_empty() {
        let target_bid = extrude_target_body_id(lp.target);
        let mut skip_with_seed = lp.skip_instances.clone();
        if !skip_with_seed.contains(&(0, 0)) {
            skip_with_seed.push((0, 0));
        }
        eval_feature_level_pattern(
            fid,
            target_bid,
            &lp.source_features,
            ctx,
            origin,
            &mut working_slots,
            &mut combined,
            |tool_solid, tool_hist, st_origin| {
                eval_linear_pattern_grid(
                    tool_solid,
                    tool_hist,
                    lp.direction,
                    lp.spacing_mm,
                    lp.count,
                    lp.direction2,
                    lp.spacing2_mm,
                    lp.count2,
                    &skip_with_seed,
                    true,
                    st_origin,
                    parallel,
                )
            },
        )?;
        dedup_extra_bodies(None, &lp.extra_bodies)
    } else {
        dedup_extra_bodies(Some(lp.source_body), &lp.extra_bodies)
    };

    let step_base = if lp.source_features.is_empty() {
        0
    } else {
        (lp.source_features.len() as u32) * 1000
    };
    apply_pattern_bodies(
        fid,
        lp.source_body,
        &body_ids,
        lp.target,
        lp.subtract,
        lp.consume_source,
        origin,
        step_base,
        &mut working_slots,
        &mut combined,
        &mut cursor_next_id,
        |source, merging_into_other, st_origin| {
            eval_linear_pattern_grid(
                &source.solid,
                &source.history,
                lp.direction,
                lp.spacing_mm,
                lp.count,
                lp.direction2,
                lp.spacing2_mm,
                lp.count2,
                &lp.skip_instances,
                lp.separate_bodies || merging_into_other,
                st_origin,
                parallel,
            )
        },
    )?;
    Ok(combined)
}

fn eval_circular_pattern_feature(
    fid: FeatureId,
    cp: &CircularPatternOp,
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
    parallel: bool,
    next_auto_body_id: u64,
) -> Result<EvalOutput, FeatureError> {
    let mut working_slots = ctx.slots.clone();
    let mut combined = EvalOutput::empty(fid);
    let mut cursor_next_id = next_auto_body_id;

    let body_ids = if !cp.source_features.is_empty() {
        let target_bid = extrude_target_body_id(cp.target);
        let mut skip_with_seed = cp.skip_instances.clone();
        if !skip_with_seed.contains(&0) {
            skip_with_seed.push(0);
        }
        eval_feature_level_pattern(
            fid,
            target_bid,
            &cp.source_features,
            ctx,
            origin,
            &mut working_slots,
            &mut combined,
            |tool_solid, tool_hist, st_origin| {
                eval_circular_pattern_with_skips(
                    tool_solid,
                    tool_hist,
                    cp.axis_origin_mm,
                    cp.axis_dir,
                    cp.step_angle_rad,
                    cp.count,
                    &skip_with_seed,
                    true,
                    st_origin,
                    parallel,
                )
            },
        )?;
        dedup_extra_bodies(None, &cp.extra_bodies)
    } else {
        dedup_extra_bodies(Some(cp.source_body), &cp.extra_bodies)
    };

    let step_base = if cp.source_features.is_empty() {
        0
    } else {
        (cp.source_features.len() as u32) * 1000
    };
    apply_pattern_bodies(
        fid,
        cp.source_body,
        &body_ids,
        cp.target,
        cp.subtract,
        cp.consume_source,
        origin,
        step_base,
        &mut working_slots,
        &mut combined,
        &mut cursor_next_id,
        |source, merging_into_other, st_origin| {
            eval_circular_pattern_with_skips(
                &source.solid,
                &source.history,
                cp.axis_origin_mm,
                cp.axis_dir,
                cp.step_angle_rad,
                cp.count,
                &cp.skip_instances,
                cp.separate_bodies || merging_into_other,
                st_origin,
                parallel,
            )
        },
    )?;
    Ok(combined)
}

fn eval_mirror_op(
    fid: FeatureId,
    mir: &MirrorOp,
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
    next_auto_body_id: u64,
) -> Result<EvalOutput, FeatureError> {
    let mut working_slots = ctx.slots.clone();
    let mut combined = EvalOutput::empty(fid);
    let mut cursor_next_id = next_auto_body_id;

    let body_ids = if !mir.source_features.is_empty() {
        let target_bid = extrude_target_body_id(mir.target);
        eval_feature_level_pattern(
            fid,
            target_bid,
            &mir.source_features,
            ctx,
            origin,
            &mut working_slots,
            &mut combined,
            |tool_solid, tool_hist, st_origin| {
                eval_mirror_feature(
                    tool_solid,
                    tool_hist,
                    mir.plane_origin_mm,
                    mir.plane_normal,
                    false,
                    false,
                    st_origin,
                )
            },
        )?;
        dedup_extra_bodies(None, &mir.extra_bodies)
    } else {
        dedup_extra_bodies(Some(mir.source_body), &mir.extra_bodies)
    };

    let step_base = if mir.source_features.is_empty() {
        0
    } else {
        (mir.source_features.len() as u32) * 1000
    };
    apply_pattern_bodies(
        fid,
        mir.source_body,
        &body_ids,
        mir.target,
        false,
        false,
        origin,
        step_base,
        &mut working_slots,
        &mut combined,
        &mut cursor_next_id,
        |source, merging_into_other, st_origin| {
            eval_mirror_feature(
                &source.solid,
                &source.history,
                mir.plane_origin_mm,
                mir.plane_normal,
                mir.keep_original && !merging_into_other,
                mir.merge && !merging_into_other,
                st_origin,
            )
        },
    )?;
    Ok(combined)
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
                let step_origin = OriginFeature::new(
                    spec.origin.feature_id,
                    spec.origin.step.saturating_add(step_u32),
                );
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
        FeatureTargetBody::NewBody(primary_bid)
        | FeatureTargetBody::MergeInto(primary_bid)
        | FeatureTargetBody::Auto(primary_bid) => {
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
        if !state.chained_sheets.contains_key(&bid) && state.slots.contains_key(&bid) {
            flat_patterns.insert(bid, unfold_sheet_metal_model(sm)?);
        }
    }
    for (&bid, ch) in &state.chained_sheets {
        if state.slots.contains_key(&bid) {
            flat_patterns.insert(bid, unfold_chained_sheet_metal(ch)?);
        }
    }
    for (&bid, cf) in &state.contour_sheets {
        if state.slots.contains_key(&bid) {
            flat_patterns.insert(bid, unfold_contour_flange(cf)?);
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

fn sample_sketch_curve_3d(
    sketch_name: &str,
    ctx: &WaveEvalCtx<'_>,
) -> Result<Vec<[f64; 3]>, FeatureError> {
    let mut pts = Vec::new();
    let push_pt = |pts: &mut Vec<[f64; 3]>, p: [f64; 3]| {
        if pts
            .last()
            .is_none_or(|&prev: &[f64; 3]| dist3(prev, p) > 1e-7)
        {
            pts.push(p);
        }
    };
    let sample_seg_2d = |pts: &mut Vec<[f64; 3]>,
                         pseg: &ProfileSegment2d,
                         origin: [f64; 3],
                         u_axis: [f64; 3],
                         v_axis: [f64; 3]|
     -> Result<(), FeatureError> {
        let (d0, d1) = pseg.domain();
        let steps = match pseg {
            ProfileSegment2d::Line { .. } => 2,
            _ => 16,
        };
        for k in 0..=steps {
            let t = d0 + (d1 - d0) * (k as f64 / steps as f64);
            let uv = pseg.eval(t)?;
            let p3 = [
                origin[0] + uv[0] * u_axis[0] + uv[1] * v_axis[0],
                origin[1] + uv[0] * u_axis[1] + uv[1] * v_axis[1],
                origin[2] + uv[0] * u_axis[2] + uv[1] * v_axis[2],
            ];
            push_pt(pts, p3);
        }
        Ok(())
    };

    if let Some(sk) = ctx.sketches.get(sketch_name) {
        for seg in sk.segments.values() {
            if seg.is_construction {
                continue;
            }
            for pseg in sketch_kind_to_profile_segments(&seg.kind)? {
                sample_seg_2d(
                    &mut pts,
                    &pseg,
                    sk.plane.origin,
                    sk.plane.u_axis,
                    sk.plane.v_axis,
                )?;
            }
        }
    } else if ctx.sketch_registry.contains_key(sketch_name) {
        let prof = resolve_profile(
            &ProfileSource::Sketch {
                name: sketch_name.to_string(),
                region_index: 0,
            },
            ctx.sketch_registry,
            ctx.sketches,
            ctx.datums,
        )?;
        for pseg in &prof.outer.segments {
            sample_seg_2d(&mut pts, pseg, prof.plane_origin, prof.u_axis, prof.v_axis)?;
        }
    } else {
        return Err(FeatureError::MissingSketch(sketch_name.to_string()));
    }

    if pts.len() < 2 {
        return Err(FeatureError::InvalidParameter(format!(
            "surface sketch `{sketch_name}` produced fewer than 2 curve points"
        )));
    }
    Ok(pts)
}

fn sample_edge_selector_3d(
    fid: FeatureId,
    body_id: BodyId,
    sel: &EdgeSelector,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
) -> Result<Vec<[f64; 3]>, FeatureError> {
    let slot = slots
        .get(&body_id)
        .ok_or(FeatureError::MissingBody(body_id))?;
    let eids = resolve_edge_selector(&slot.solid, &slot.history, sel, fid)?;
    let mut pts = Vec::new();
    let push_pt = |pts: &mut Vec<[f64; 3]>, p: [f64; 3]| {
        if pts
            .last()
            .is_none_or(|&prev: &[f64; 3]| dist3(prev, p) > 1e-7)
        {
            pts.push(p);
        }
    };
    for eid in eids {
        let edge = slot.solid.model.edges.get(eid).ok_or_else(|| {
            FeatureError::InvalidParameter(format!("missing edge {eid:?} on body {body_id}"))
        })?;
        let (t0, t1) = edge.t_range;
        let steps = match edge.curve {
            cadr::brep::Curve::Line { .. } => 2,
            _ => 16,
        };
        for k in 0..=steps {
            let t = t0 + (t1 - t0) * (k as f64 / steps as f64);
            push_pt(&mut pts, edge.curve.try_eval(t)?);
        }
    }
    if pts.len() < 2 {
        return Err(FeatureError::InvalidParameter(format!(
            "surface edge selector in feature {fid} produced fewer than 2 points"
        )));
    }
    Ok(pts)
}

fn eval_loft_surface_feature(
    fid: FeatureId,
    ls: &LoftSurfaceSpec,
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let mut resolved_sections = ls.sections.clone();
    for sk_name in &ls.section_sketches {
        resolved_sections.push(sample_sketch_curve_3d(sk_name, ctx)?);
    }
    for (bid, sel) in &ls.section_edges {
        resolved_sections.push(sample_edge_selector_3d(fid, *bid, sel, ctx.slots)?);
    }
    let mut resolved_guides = ls.guides.clone();
    for sk_name in &ls.guide_sketches {
        resolved_guides.push(sample_sketch_curve_3d(sk_name, ctx)?);
    }
    for (bid, sel) in &ls.guide_edges {
        resolved_guides.push(sample_edge_selector_3d(fid, *bid, sel, ctx.slots)?);
    }
    let resolved = LoftSurfaceSpec {
        sections: resolved_sections,
        guides: resolved_guides,
        ..ls.clone()
    };
    let (solid, hist) = kernel_loft_surface(&resolved, origin)?;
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
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let profile_points = if let Some(ref sk_name) = ss.profile_sketch {
        sample_sketch_curve_3d(sk_name, ctx)?
    } else if let Some((bid, ref sel)) = ss.profile_edge {
        sample_edge_selector_3d(fid, bid, sel, ctx.slots)?
    } else {
        ss.profile_points.clone()
    };
    let rail_points = if let Some(ref sk_name) = ss.rail_sketch {
        sample_sketch_curve_3d(sk_name, ctx)?
    } else if let Some((bid, ref sel)) = ss.rail_edge {
        sample_edge_selector_3d(fid, bid, sel, ctx.slots)?
    } else {
        ss.rail_points.clone()
    };
    let rail2_points = if let Some(ref sk_name) = ss.rail2_sketch {
        Some(sample_sketch_curve_3d(sk_name, ctx)?)
    } else if let Some((bid, ref sel)) = ss.rail2_edge {
        Some(sample_edge_selector_3d(fid, bid, sel, ctx.slots)?)
    } else {
        ss.rail2_points.clone()
    };
    let resolved = SweepSurfaceSpec {
        profile_points,
        rail_points,
        rail2_points,
        ..ss.clone()
    };
    let (solid, hist) = kernel_sweep_surface(&resolved, origin)?;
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
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let target = ctx.slots.get(&bs.body).map(|slot| &slot.solid);
    let mut boundary_curves = bs.boundary_curves.clone();
    for sk_name in &bs.boundary_sketches {
        boundary_curves.push(sample_sketch_curve_3d(sk_name, ctx)?);
    }
    for (bid, sel) in &bs.boundary_edges {
        boundary_curves.push(sample_edge_selector_3d(fid, *bid, sel, ctx.slots)?);
    }
    let resolved = BoundarySurfaceSpec {
        boundary_curves,
        ..bs.clone()
    };
    let (solid, hist) = kernel_boundary_surface(target, &resolved, origin)?;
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
#[path = "evaluator_tests.rs"]
mod tests;
