//! Document regeneration entry points, DAG wave scheduling, finalization, and digests.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{EvolutionHistory, MassProperties, OriginFeature, ProfileSegment2d};
use calibr_model::{
    BodyId, CheckpointKey, ConfigId, ContentHash, CstDocument, FamilyTable, FeatureDag,
    FeatureDecl, FeatureId, ModelStore, ResolvedModelState, RollbackCursor,
};
use calibr_sketch::Sketch2d;
#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::checkpoint::{decode_eval_output, encode_eval_output, hash_feature_op};
use crate::direct_edit::apply_direct_edit;
use crate::error::FeatureError;
use crate::kernel::{
    KernelSolid, hash_mass_properties, kernel_combine_mass, kernel_cone, kernel_prism,
    kernel_sphere, kernel_text3d, kernel_torus, kernel_wedge,
};
use crate::sheet_metal::{
    ChainedSheetMetalPart, ContourFlangeSpec, FlatPattern, SheetMetalModel,
    unfold_chained_sheet_metal, unfold_contour_flange, unfold_sheet_metal_model,
};
use crate::spec::{
    BodyRole, DatumAxisSource, DatumPlaneRef, DatumPointSource, EdgeSelector, FeatureOp,
    ProfileSource, parse_feature_op,
};

use super::features::{
    eval_align_feature, eval_boolean_feature, eval_drop_to_workplane_feature, eval_extrude_feature,
    eval_group_feature, eval_revolve_feature,
};
use super::operations::{
    dist3, eval_boundary_surface_feature, eval_chamfer_feature, eval_datum_axis_feature,
    eval_datum_plane_feature, eval_datum_point_feature, eval_draft_feature, eval_fillet_feature,
    eval_helix_thread_feature, eval_hole_feature, eval_loft_surface_feature,
    eval_nurbs_loft_feature, eval_nurbs_sweep_feature, eval_offset_solid_feature, eval_rib_feature,
    eval_sheet_base_flange_feature, eval_sheet_chained_flange_feature,
    eval_sheet_contour_flange_feature, eval_sheet_edge_flange_feature, eval_sheet_hem_feature,
    eval_sheet_jog_feature, eval_shell_feature, eval_surface_extend_feature,
    eval_surface_knit_feature, eval_surface_trim_feature, eval_sweep_surface_feature,
    eval_thicken_feature, eval_variable_fillet_feature, sketch_kind_to_profile_segments,
};
use super::patterns::{
    eval_circular_pattern_feature, eval_linear_pattern_feature, eval_mirror_op,
    resolve_edge_selector, resolve_profile,
};
use super::types::{
    BodyState, BodyTouch, DagEvalState, DatumRegistry, EvalOutput, EvaluatorConfig,
    FinalizedBodies, KG_M3_TO_KG_MM3, LiveBodySlot, PartEvaluation, RegenCacheStats,
    TappedHoleMetadata, UpdatedBody, WaveEvalCtx,
};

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

pub(super) fn eval_primitive_output(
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

pub(super) fn sample_sketch_curve_3d(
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

pub(super) fn sample_edge_selector_3d(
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
