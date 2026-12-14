//! Linear, circular, and mirror pattern evaluation and selector resolution.

use std::collections::BTreeMap;

use cadr::brep::{BooleanOp, EvolutionHistory, HoleKind, HoleSpec, OriginFeature};
use calibr_model::{BodyId, FeatureId};
use calibr_sketch::Sketch2d;

use crate::error::FeatureError;
use crate::kernel::{
    HistoryRoleKind, KernelSolid, build_far_side_seat_cutter_solid, build_hole_cutter_solid,
    build_teardrop_cutter_solid, enrich_step_history, kernel_boolean_multi,
};
use crate::pattern::{
    PatternResult, eval_circular_pattern_with_skips, eval_linear_pattern_grid, eval_mirror_feature,
};
use crate::spec::{
    BodyRole, CircularPatternOp, EdgeSelection, EdgeSelector, FaceSelector, FeatureOp,
    FeatureTargetBody, HoleKindSpec, HoleOp, LinearPatternOp, MirrorOp, ProfileSource,
    SketchPlaneSpec,
};

use super::features::{
    build_extrude_tool_solid, build_revolve_tool_solid, extrude_target_body_id,
    hole_bore_and_seat_info, resolve_hole_entry_and_dir,
};
use super::types::{DatumPlane, DatumRegistry, EvalOutput, LiveBodySlot, UpdatedBody, WaveEvalCtx};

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

pub(super) fn eval_linear_pattern_feature(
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

pub(super) fn eval_circular_pattern_feature(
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

pub(super) fn eval_mirror_op(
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

pub(super) fn resolve_sketch_plane(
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

pub(super) fn resolve_profile(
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

pub(super) fn resolve_edge_selection(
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

pub(super) fn resolve_face_selector(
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

pub(super) fn resolve_edge_selector(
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
