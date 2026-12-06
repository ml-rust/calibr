//! Parametric feature-tree evaluation engine with configuration resolution and deterministic parallelism.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{
    BooleanOp, EvolutionHistory, ExtrudeConfig, HoleKind, HoleSpec, MassProperties, OriginFeature,
    RevolveConfig,
};
use calibr_model::{
    BodyId, ConfigId, ContentHash, CstDocument, FamilyTable, FeatureDag, FeatureDecl, FeatureId,
    ResolvedModelState,
};
use calibr_sketch::Sketch2d;
#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::direct_edit::apply_direct_edit;
use crate::error::FeatureError;
use crate::kernel::{
    HistoryRoleKind, KernelSolid, enrich_step_history, hash_mass_properties, kernel_boolean,
    kernel_boolean_multi, kernel_chamfer, kernel_combine_mass, kernel_extrude, kernel_fillet,
    kernel_hole, kernel_nurbs_loft, kernel_nurbs_sweep, kernel_offset_solid, kernel_revolve,
    kernel_shell, kernel_variable_fillet,
};
use crate::pattern::{eval_circular_pattern, eval_linear_pattern, eval_mirror_feature};
use crate::spec::{
    BooleanKind, BooleanOpSpec, CircularPatternOp, EdgeSelection, EdgeSelector, ExtrudeOp,
    FaceSelector, FeatureOp, FeatureTargetBody, FilletOp, HoleKindSpec, HoleOp, LinearPatternOp,
    MirrorOp, NurbsLoftFeatureSpec, NurbsSweepFeatureSpec, OffsetSolidSpec, ProfileSource,
    RevolveOp, ShellSpec, VariableFilletSpec, parse_feature_op,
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

/// Evaluated live B-Rep state, mass properties, and provenance chain for one solid body.
#[derive(Debug, Clone)]
pub struct BodyState {
    /// Stable body identifier.
    pub id: BodyId,
    /// Human-readable body name.
    pub name: String,
    /// Live closed manifold B-Rep solid and its arena.
    pub solid: KernelSolid,
    /// Exact mass properties (`volume` in `mm^3`, `surface_area` in `mm^2`, `mass` in `kg`).
    pub mass: MassProperties,
    /// Ordered history of modeling steps applied to produce [`Self::solid`].
    pub history: Vec<EvolutionHistory>,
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
    /// Evolution history steps emitted by each active feature identifier.
    pub feature_histories: BTreeMap<FeatureId, Vec<EvolutionHistory>>,
    /// Feature identifiers skipped due to suppression or rollback cursor position.
    pub skipped_features: BTreeSet<FeatureId>,
    /// Deterministic BLAKE3 digest over document identity, active features, bodies, and masses.
    pub digest: ContentHash,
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

/// Evaluates `doc` with optional programmatic [`FeatureOp`] overrides keyed by [`FeatureId`].
pub fn evaluate_document_with_ops(
    doc: &CstDocument,
    config_id: Option<ConfigId>,
    sketches: &BTreeMap<String, Sketch2d>,
    op_overrides: &BTreeMap<FeatureId, FeatureOp>,
    cfg: &EvaluatorConfig,
) -> Result<PartEvaluation, FeatureError> {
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

    let active_bodies = evaluate_dag_waves(
        &resolved.dag,
        &resolved.plan.active_order,
        &ops,
        &sketch_registry,
        sketches,
        cfg,
    )?;

    let (bodies, feature_histories) = finalize_bodies(active_bodies, cfg, density_mm)?;

    let combined_mass = if bodies.is_empty() {
        None
    } else {
        let parts: Vec<MassProperties> = bodies.values().map(|b| b.mass.clone()).collect();
        Some(kernel_combine_mass(&parts)?)
    };

    let doc_hash = doc.content_hash();
    let skipped_features = resolved.plan.inactive.clone();
    let digest = compute_evaluation_digest(
        doc_hash,
        resolved.active_config,
        &skipped_features,
        &bodies,
        combined_mass.as_ref(),
        density_mm,
    )?;

    Ok(PartEvaluation {
        doc_hash,
        active_config: resolved.active_config,
        bodies,
        combined_mass,
        feature_histories,
        skipped_features,
        digest,
    })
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
    solid: KernelSolid,
    history: Vec<EvolutionHistory>,
}

struct UpdatedBody {
    id: BodyId,
    name: Option<String>,
    solid: KernelSolid,
    history: Vec<EvolutionHistory>,
}

struct EvalOutput {
    feature_id: FeatureId,
    updated_bodies: Vec<UpdatedBody>,
    removed_bodies: Vec<BodyId>,
    emitted_histories: Vec<EvolutionHistory>,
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
        FeatureOp::Extrude(ex) => touch.touch_target(ex.target),
        FeatureOp::Revolve(rev) => touch.touch_target(rev.target),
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
}

fn evaluate_dag_waves(
    dag: &FeatureDag,
    active_order: &[FeatureId],
    ops: &BTreeMap<FeatureId, FeatureOp>,
    sketch_registry: &BTreeMap<String, ProfileSource>,
    sketches: &BTreeMap<String, Sketch2d>,
    cfg: &EvaluatorConfig,
) -> Result<DagEvalState, FeatureError> {
    let body_names: BTreeMap<BodyId, String> = dag
        .bodies
        .iter()
        .map(|(&id, rec)| (id, rec.name.clone()))
        .collect();
    let mut slots: BTreeMap<BodyId, LiveBodySlot> = BTreeMap::new();
    let mut feature_histories: BTreeMap<FeatureId, Vec<EvolutionHistory>> = BTreeMap::new();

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

        let wave_outputs = if cfg.parallel && wave.len() > 1 {
            eval_wave_parallel(
                &wave,
                ops,
                &slots,
                sketch_registry,
                sketches,
                cfg.parallel,
                next_auto_body_id,
            )?
        } else {
            let mut seq_out = Vec::with_capacity(wave.len());
            for &fid in &wave {
                let op = ops.get(&fid).ok_or(FeatureError::MissingFeature(fid))?;
                let out = evaluate_single_feature(
                    fid,
                    op,
                    &slots,
                    sketch_registry,
                    sketches,
                    cfg.parallel,
                    next_auto_body_id,
                )?;
                for body in &out.updated_bodies {
                    next_auto_body_id = next_auto_body_id.max(body.id.0.saturating_add(1));
                }
                seq_out.push(out);
            }
            seq_out
        };

        for out in wave_outputs {
            for rem_id in out.removed_bodies {
                slots.remove(&rem_id);
            }
            for body in out.updated_bodies {
                let resolved_name = body
                    .name
                    .or_else(|| body_names.get(&body.id).cloned())
                    .unwrap_or_else(|| format!("Body {}", body.id));
                slots.insert(
                    body.id,
                    LiveBodySlot {
                        name: resolved_name,
                        solid: body.solid,
                        history: body.history,
                    },
                );
            }
            feature_histories.insert(out.feature_id, out.emitted_histories);
            completed.insert(out.feature_id);
        }

        remaining = next_remaining;
    }

    Ok(DagEvalState {
        slots,
        feature_histories,
        body_names,
    })
}

fn eval_wave_parallel(
    wave: &[FeatureId],
    ops: &BTreeMap<FeatureId, FeatureOp>,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    sketch_registry: &BTreeMap<String, ProfileSource>,
    sketches: &BTreeMap<String, Sketch2d>,
    parallel: bool,
    next_auto_body_id: u64,
) -> Result<Vec<EvalOutput>, FeatureError> {
    #[cfg(feature = "rayon")]
    {
        wave.par_iter()
            .map(|&fid| {
                let op = ops.get(&fid).ok_or(FeatureError::MissingFeature(fid))?;
                evaluate_single_feature(
                    fid,
                    op,
                    slots,
                    sketch_registry,
                    sketches,
                    parallel,
                    next_auto_body_id,
                )
            })
            .collect()
    }

    #[cfg(not(feature = "rayon"))]
    {
        let _ = parallel;
        let mut out = Vec::with_capacity(wave.len());
        for &fid in wave {
            let op = ops.get(&fid).ok_or(FeatureError::MissingFeature(fid))?;
            out.push(evaluate_single_feature(
                fid,
                op,
                slots,
                sketch_registry,
                sketches,
                parallel,
                next_auto_body_id,
            )?);
        }
        Ok(out)
    }
}

fn evaluate_single_feature(
    fid: FeatureId,
    op: &FeatureOp,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    sketch_registry: &BTreeMap<String, ProfileSource>,
    sketches: &BTreeMap<String, Sketch2d>,
    parallel: bool,
    next_auto_body_id: u64,
) -> Result<EvalOutput, FeatureError> {
    let origin = OriginFeature::new(fid.0, 0);

    match op {
        FeatureOp::Sketch(sk) => {
            if let Some(prof) = &sk.inline_profile {
                let _ = resolve_profile(prof, sketch_registry, sketches)?;
            } else if !sketches.contains_key(&sk.name) && !sketch_registry.contains_key(&sk.name) {
                return Err(FeatureError::MissingSketch(sk.name.clone()));
            }
            Ok(EvalOutput {
                feature_id: fid,
                updated_bodies: Vec::new(),
                removed_bodies: Vec::new(),
                emitted_histories: Vec::new(),
            })
        }
        FeatureOp::Extrude(ex) => eval_extrude_feature(fid, ex, slots, sketch_registry, sketches),
        FeatureOp::Revolve(rev) => eval_revolve_feature(fid, rev, slots, sketch_registry, sketches),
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
        FeatureOp::Shell(sh) => eval_shell_feature(fid, sh, slots, origin),
        FeatureOp::OffsetSolid(off) => eval_offset_solid_feature(fid, off, slots, origin),
        FeatureOp::VariableFillet(vf) => eval_variable_fillet_feature(fid, vf, slots, origin),
        FeatureOp::NurbsSweep(sw) => eval_nurbs_sweep_feature(fid, sw, slots, origin),
        FeatureOp::NurbsLoft(lf) => eval_nurbs_loft_feature(fid, lf, slots, origin),
        FeatureOp::Boolean(b) => eval_boolean_feature(fid, b, slots, origin),
        FeatureOp::LinearPattern(lp) => {
            eval_linear_pattern_feature(fid, lp, slots, origin, parallel, next_auto_body_id)
        }
        FeatureOp::CircularPattern(cp) => {
            eval_circular_pattern_feature(fid, cp, slots, origin, parallel, next_auto_body_id)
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
                feature_id: fid,
                updated_bodies: vec![UpdatedBody {
                    id: *target_body,
                    name: None,
                    solid: out_solid,
                    history: next_hist,
                }],
                removed_bodies: Vec::new(),
                emitted_histories: vec![hist],
            })
        }
    }
}

fn eval_extrude_feature(
    fid: FeatureId,
    ex: &ExtrudeOp,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    sketch_registry: &BTreeMap<String, ProfileSource>,
    sketches: &BTreeMap<String, Sketch2d>,
) -> Result<EvalOutput, FeatureError> {
    let origin = OriginFeature::new(fid.0, 0);
    let profile = resolve_profile(&ex.profile, sketch_registry, sketches)?;
    let (tool_solid, tool_hist) = kernel_extrude(
        &profile,
        ExtrudeConfig::new(ex.distance_mm, ex.symmetric, origin),
    )?;

    apply_generative_target(ex.target, ex.cut, fid, origin, tool_solid, tool_hist, slots)
}

fn eval_revolve_feature(
    fid: FeatureId,
    rev: &RevolveOp,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    sketch_registry: &BTreeMap<String, ProfileSource>,
    sketches: &BTreeMap<String, Sketch2d>,
) -> Result<EvalOutput, FeatureError> {
    let origin = OriginFeature::new(fid.0, 0);
    let profile = resolve_profile(&rev.profile, sketch_registry, sketches)?;
    let (tool_solid, tool_hist) = kernel_revolve(
        &profile,
        RevolveConfig::new(rev.axis_origin_mm, rev.axis_dir, rev.angle_rad, origin),
    )?;

    apply_generative_target(
        rev.target, rev.cut, fid, origin, tool_solid, tool_hist, slots,
    )
}

fn apply_generative_target(
    target: FeatureTargetBody,
    cut: bool,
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
                feature_id: fid,
                updated_bodies: vec![UpdatedBody {
                    id: bid,
                    name: None,
                    solid: tool_solid,
                    history: vec![tool_hist.clone()],
                }],
                removed_bodies: Vec::new(),
                emitted_histories: vec![tool_hist],
            })
        }
        FeatureTargetBody::MergeInto(bid) => {
            let Some(base) = slots.get(&bid) else {
                if cut {
                    return Err(FeatureError::MissingBody(bid));
                }
                return Ok(EvalOutput {
                    feature_id: fid,
                    updated_bodies: vec![UpdatedBody {
                        id: bid,
                        name: None,
                        solid: tool_solid,
                        history: vec![tool_hist.clone()],
                    }],
                    removed_bodies: Vec::new(),
                    emitted_histories: vec![tool_hist],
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
                feature_id: fid,
                updated_bodies: vec![UpdatedBody {
                    id: bid,
                    name: None,
                    solid: out_solid,
                    history: next_chain,
                }],
                removed_bodies: Vec::new(),
                emitted_histories: vec![tool_hist, bool_hist],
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

    let kind = match h.kind {
        HoleKindSpec::Simple {
            diameter_mm,
            depth_mm,
            tip_angle_rad,
        } => HoleKind::Simple {
            diameter: diameter_mm,
            depth: depth_mm,
            tip_angle: tip_angle_rad,
        },
        HoleKindSpec::Counterbore {
            diameter_mm,
            depth_mm,
            cbore_diameter_mm,
            cbore_depth_mm,
        } => HoleKind::Counterbore {
            diameter: diameter_mm,
            depth: depth_mm,
            cbore_diameter: cbore_diameter_mm,
            cbore_depth: cbore_depth_mm,
        },
        HoleKindSpec::Countersink {
            diameter_mm,
            depth_mm,
            csink_diameter_mm,
            csink_angle_rad,
        } => HoleKind::Countersink {
            diameter: diameter_mm,
            depth: depth_mm,
            csink_diameter: csink_diameter_mm,
            csink_angle: csink_angle_rad,
        },
    };

    let spec = HoleSpec::new(entry_point, direction, kind, origin);
    let (out_solid, hist) = kernel_hole(&base.solid, spec)?;
    finalize_single_body_edit(
        fid,
        h.target_body,
        base,
        out_solid,
        hist,
        origin,
        HistoryRoleKind::Boolean,
    )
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
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let (tool_solid, mut tool_hist) = kernel_nurbs_sweep(sw)?;
    enrich_step_history(
        None,
        None,
        &tool_solid,
        origin,
        HistoryRoleKind::Sweep,
        &mut tool_hist,
    )?;
    apply_generative_target(sw.target, sw.cut, fid, origin, tool_solid, tool_hist, slots)
}

fn eval_nurbs_loft_feature(
    fid: FeatureId,
    lf: &NurbsLoftFeatureSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    let (tool_solid, mut tool_hist) = kernel_nurbs_loft(lf)?;
    enrich_step_history(
        None,
        None,
        &tool_solid,
        origin,
        HistoryRoleKind::Loft,
        &mut tool_hist,
    )?;
    apply_generative_target(lf.target, lf.cut, fid, origin, tool_solid, tool_hist, slots)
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
        feature_id: fid,
        updated_bodies: vec![UpdatedBody {
            id: target_body,
            name: None,
            solid: out_solid,
            history: next_chain,
        }],
        removed_bodies: Vec::new(),
        emitted_histories: vec![hist],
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
        feature_id: fid,
        updated_bodies: vec![UpdatedBody {
            id: b.target_body,
            name: None,
            solid: out_solid,
            history: next_chain,
        }],
        removed_bodies: removed,
        emitted_histories: vec![hist],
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
                feature_id: spec.fid,
                updated_bodies: vec![UpdatedBody {
                    id: target_bid,
                    name: None,
                    solid: cur_solid,
                    history: cur_history,
                }],
                removed_bodies: removed,
                emitted_histories: emitted,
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
                    feature_id: spec.fid,
                    updated_bodies: vec![UpdatedBody {
                        id: primary_bid,
                        name: None,
                        solid: only_solid,
                        history: next_hist,
                    }],
                    removed_bodies: Vec::new(),
                    emitted_histories: pat.merged_histories,
                });
            }

            let mut updated = Vec::with_capacity(pat.solids.len());
            let mut emitted = Vec::new();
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
                    solid,
                    history: inst_hist,
                });
            }
            Ok(EvalOutput {
                feature_id: spec.fid,
                updated_bodies: updated,
                removed_bodies: Vec::new(),
                emitted_histories: emitted,
            })
        }
    }
}

fn resolve_profile(
    src: &ProfileSource,
    sketch_registry: &BTreeMap<String, ProfileSource>,
    sketches: &BTreeMap<String, Sketch2d>,
) -> Result<cadr::brep::Profile2d, FeatureError> {
    if let ProfileSource::Sketch { name, .. } = src
        && !sketches.contains_key(name)
        && let Some(inline_src) = sketch_registry.get(name)
    {
        return inline_src.to_profile(sketches);
    }
    src.to_profile(sketches)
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
        EdgeSelection::NearPoints(pts) => {
            let edges = solid.matching_edges_near(pts)?;
            if edges.is_empty() {
                return Err(FeatureError::InvalidParameter(format!(
                    "feature {fid} matched zero edges near requested points"
                )));
            }
            Ok(edges)
        }
    }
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
    }
}

type FinalizedBodies = (
    BTreeMap<BodyId, BodyState>,
    BTreeMap<FeatureId, Vec<EvolutionHistory>>,
);

fn finalize_bodies(
    mut state: DagEvalState,
    cfg: &EvaluatorConfig,
    density_mm: f64,
) -> Result<FinalizedBodies, FeatureError> {
    let ordered: Vec<(BodyId, LiveBodySlot)> =
        std::mem::take(&mut state.slots).into_iter().collect();

    let results: Vec<BodyState> = {
        #[cfg(feature = "rayon")]
        if cfg.parallel && ordered.len() > 1 {
            ordered
                .into_par_iter()
                .map(|(bid, slot)| build_body_state(bid, slot, &state.body_names, cfg, density_mm))
                .collect::<Result<Vec<_>, FeatureError>>()?
        } else {
            finalize_bodies_seq(ordered, &state.body_names, cfg, density_mm)?
        }

        #[cfg(not(feature = "rayon"))]
        finalize_bodies_seq(ordered, &state.body_names, cfg, density_mm)?
    };

    let mut bodies = BTreeMap::new();
    for bs in results {
        bodies.insert(bs.id, bs);
    }
    Ok((bodies, state.feature_histories))
}

fn finalize_bodies_seq(
    ordered: Vec<(BodyId, LiveBodySlot)>,
    body_names: &BTreeMap<BodyId, String>,
    cfg: &EvaluatorConfig,
    density_mm: f64,
) -> Result<Vec<BodyState>, FeatureError> {
    ordered
        .into_iter()
        .map(|(bid, slot)| build_body_state(bid, slot, body_names, cfg, density_mm))
        .collect()
}

fn build_body_state(
    bid: BodyId,
    slot: LiveBodySlot,
    body_names: &BTreeMap<BodyId, String>,
    cfg: &EvaluatorConfig,
    density_mm: f64,
) -> Result<BodyState, FeatureError> {
    if cfg.validate_topology {
        slot.solid.validate()?;
    }
    let mass = slot.solid.mass_properties(density_mm)?;
    let name = body_names.get(&bid).cloned().unwrap_or(slot.name);
    Ok(BodyState {
        id: bid,
        name,
        solid: slot.solid,
        mass,
        history: slot.history,
    })
}

fn compute_evaluation_digest(
    doc_hash: ContentHash,
    active_config: Option<ConfigId>,
    skipped_features: &BTreeSet<FeatureId>,
    bodies: &BTreeMap<BodyId, BodyState>,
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
        let solid_hash = body.solid.canonical_hash(density_mm)?;
        hasher.update(&solid_hash.0);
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
}
