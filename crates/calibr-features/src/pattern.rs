//! Linear, circular, and mirror feature evaluation with deterministic parallel execution.

use std::f64::consts::TAU;

use cadr::brep::{BooleanOp, EvolutionHistory, OriginFeature};
#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::error::FeatureError;
use crate::kernel::{
    HistoryRoleKind, KernelSolid, KernelTransform, bboxes_overlap, enrich_step_history,
    kernel_boolean_multi, transform_solid,
};

const DIR_EPS: f64 = 1e-12;
const BBOX_OVERLAP_PAD: f64 = 1e-5;

/// Resulting solids and provenance histories produced by a pattern or mirror evaluation.
#[derive(Debug, Clone)]
pub struct PatternResult {
    /// Solid bodies produced by the pattern in canonical index order (`0..count`).
    ///
    /// Overlapping instances with `separate_bodies == false` merge into connected solids;
    /// non-overlapping instances or `separate_bodies == true` remain distinct solids.
    pub solids: Vec<KernelSolid>,
    /// Chronological [`EvolutionHistory`] records for merged cluster reductions.
    ///
    /// When `solids.len() == 1` and instances merged sequentially onto `seed`, these records
    /// extend `seed`'s history chain directly for downstream PTN continuity.
    pub merged_histories: Vec<EvolutionHistory>,
    /// Per-output-solid trailing transform histories when instances remain separate solids.
    pub instance_histories: Vec<Vec<EvolutionHistory>>,
}

/// Evaluates a linear pattern of `count` instances along `direction` with `spacing_mm` pitch.
///
/// When compiled with feature `rayon` and `parallel == true`, instance transforms (`1..count`)
/// execute in parallel and collect in deterministic index order before canonical union reduction.
#[allow(clippy::too_many_arguments)]
pub fn eval_linear_pattern(
    seed: &KernelSolid,
    seed_history: &[EvolutionHistory],
    direction: [f64; 3],
    spacing_mm: f64,
    count: usize,
    separate_bodies: bool,
    origin: OriginFeature,
    parallel: bool,
) -> Result<PatternResult, FeatureError> {
    if count == 0 {
        return Err(FeatureError::InvalidParameter(
            "linear pattern count must be at least 1".to_string(),
        ));
    }
    if !spacing_mm.is_finite() || spacing_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "linear pattern spacing_mm must be finite and positive, got {spacing_mm}"
        )));
    }
    let unit_dir = normalize_dir3(direction, "linear pattern direction")?;

    let mut xforms = Vec::with_capacity(count.saturating_sub(1));
    for idx in 1..count {
        let offset = spacing_mm * (idx as f64);
        xforms.push(KernelTransform::translation([
            unit_dir[0] * offset,
            unit_dir[1] * offset,
            unit_dir[2] * offset,
        ]));
    }

    evaluate_xform_pattern(
        seed,
        seed_history,
        &xforms,
        separate_bodies,
        origin,
        parallel,
    )
}

/// Evaluates a 1D or 2D grid linear pattern with optional Direction 2 and skipped `(i, j)` instances.
///
/// Instance `(0, 0)` is the unshifted `seed`. When `skip_instances` contains `(i, j)` for `i + j > 0`,
/// that instance is omitted; if `(0, 0)` is skipped, the first remaining non-skipped instance acts as
/// the base solid for merging when `separate_bodies == false`.
#[allow(clippy::too_many_arguments)]
pub fn eval_linear_pattern_grid(
    seed: &KernelSolid,
    seed_history: &[EvolutionHistory],
    direction1: [f64; 3],
    spacing1_mm: f64,
    count1: usize,
    direction2: Option<[f64; 3]>,
    spacing2_mm: Option<f64>,
    count2: Option<usize>,
    skip_instances: &[(usize, usize)],
    separate_bodies: bool,
    origin: OriginFeature,
    parallel: bool,
) -> Result<PatternResult, FeatureError> {
    if count1 == 0 {
        return Err(FeatureError::InvalidParameter(
            "linear pattern count must be at least 1".to_string(),
        ));
    }
    if !spacing1_mm.is_finite() || spacing1_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "linear pattern spacing_mm must be finite and positive, got {spacing1_mm}"
        )));
    }
    let u1 = normalize_dir3(direction1, "linear pattern direction")?;
    let c2 = count2.unwrap_or(1);
    if c2 == 0 {
        return Err(FeatureError::InvalidParameter(
            "linear pattern direction2 count must be at least 1".to_string(),
        ));
    }
    let (u2, s2) = if c2 > 1 {
        let d2 = direction2.ok_or_else(|| {
            FeatureError::InvalidParameter(
                "linear pattern direction2 vector required when count2 > 1".to_string(),
            )
        })?;
        let sp2 = spacing2_mm.ok_or_else(|| {
            FeatureError::InvalidParameter(
                "linear pattern spacing2_mm required when count2 > 1".to_string(),
            )
        })?;
        if !sp2.is_finite() || sp2 <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "linear pattern spacing2_mm must be finite and positive, got {sp2}"
            )));
        }
        (normalize_dir3(d2, "linear pattern direction2")?, sp2)
    } else {
        ([0.0, 1.0, 0.0], 0.0)
    };

    let skip_set: std::collections::BTreeSet<(usize, usize)> =
        skip_instances.iter().copied().collect();
    let include_seed = !skip_set.contains(&(0, 0));
    let mut xforms = Vec::new();
    for j in 0..c2 {
        for i in 0..count1 {
            if i == 0 && j == 0 {
                continue;
            }
            if skip_set.contains(&(i, j)) {
                continue;
            }
            let d1 = spacing1_mm * (i as f64);
            let d2 = s2 * (j as f64);
            xforms.push(KernelTransform::translation([
                u1[0] * d1 + u2[0] * d2,
                u1[1] * d1 + u2[1] * d2,
                u1[2] * d1 + u2[2] * d2,
            ]));
        }
    }

    evaluate_xform_pattern_with_seed_flag(
        seed,
        seed_history,
        include_seed,
        &xforms,
        separate_bodies,
        origin,
        parallel,
    )
}

/// Evaluates a circular pattern of `count` instances spaced by `step_angle_rad` around `(axis_origin, axis_dir)`.
///
/// When compiled with feature `rayon` and `parallel == true`, instance transforms (`1..count`)
/// execute in parallel and collect in deterministic index order before canonical union reduction.
#[allow(clippy::too_many_arguments)]
pub fn eval_circular_pattern(
    seed: &KernelSolid,
    seed_history: &[EvolutionHistory],
    axis_origin: [f64; 3],
    axis_dir: [f64; 3],
    step_angle_rad: f64,
    count: usize,
    separate_bodies: bool,
    origin: OriginFeature,
    parallel: bool,
) -> Result<PatternResult, FeatureError> {
    if count == 0 {
        return Err(FeatureError::InvalidParameter(
            "circular pattern count must be at least 1".to_string(),
        ));
    }
    if !step_angle_rad.is_finite()
        || step_angle_rad.abs() <= DIR_EPS
        || step_angle_rad.abs() > TAU + 1e-6
    {
        return Err(FeatureError::InvalidParameter(format!(
            "circular pattern step_angle_rad must be finite and non-zero within [-TAU, TAU], got {step_angle_rad}"
        )));
    }

    let mut xforms = Vec::with_capacity(count.saturating_sub(1));
    for idx in 1..count {
        let angle = step_angle_rad * (idx as f64);
        xforms.push(KernelTransform::rotation_axis_angle(
            axis_origin,
            axis_dir,
            angle,
        )?);
    }

    evaluate_xform_pattern(
        seed,
        seed_history,
        &xforms,
        separate_bodies,
        origin,
        parallel,
    )
}

/// Evaluates a circular pattern of `count` instances with optional `skip_instances` indices (`0..count`).
#[allow(clippy::too_many_arguments)]
pub fn eval_circular_pattern_with_skips(
    seed: &KernelSolid,
    seed_history: &[EvolutionHistory],
    axis_origin: [f64; 3],
    axis_dir: [f64; 3],
    step_angle_rad: f64,
    count: usize,
    skip_instances: &[usize],
    separate_bodies: bool,
    origin: OriginFeature,
    parallel: bool,
) -> Result<PatternResult, FeatureError> {
    if count == 0 {
        return Err(FeatureError::InvalidParameter(
            "circular pattern count must be at least 1".to_string(),
        ));
    }
    if !step_angle_rad.is_finite()
        || step_angle_rad.abs() <= DIR_EPS
        || step_angle_rad.abs() > TAU + 1e-6
    {
        return Err(FeatureError::InvalidParameter(format!(
            "circular pattern step_angle_rad must be finite and non-zero within [-TAU, TAU], got {step_angle_rad}"
        )));
    }
    let skip_set: std::collections::BTreeSet<usize> = skip_instances.iter().copied().collect();
    let include_seed = !skip_set.contains(&0);
    let mut xforms = Vec::new();
    for idx in 1..count {
        if skip_set.contains(&idx) {
            continue;
        }
        let angle = step_angle_rad * (idx as f64);
        xforms.push(KernelTransform::rotation_axis_angle(
            axis_origin,
            axis_dir,
            angle,
        )?);
    }

    evaluate_xform_pattern_with_seed_flag(
        seed,
        seed_history,
        include_seed,
        &xforms,
        separate_bodies,
        origin,
        parallel,
    )
}

/// Evaluates a planar mirror feature across the plane passing through `plane_origin` with `plane_normal`.
pub fn eval_mirror_feature(
    seed: &KernelSolid,
    seed_history: &[EvolutionHistory],
    plane_origin: [f64; 3],
    plane_normal: [f64; 3],
    keep_original: bool,
    merge: bool,
    origin: OriginFeature,
) -> Result<PatternResult, FeatureError> {
    let xform = KernelTransform::mirror_plane(plane_origin, plane_normal)?;
    let (mirrored, mir_hist) = transform_solid(seed, &xform, origin)?;

    if !keep_original {
        return Ok(PatternResult {
            solids: vec![mirrored],
            merged_histories: vec![mir_hist.clone()],
            instance_histories: vec![vec![mir_hist]],
        });
    }

    if !merge {
        return Ok(PatternResult {
            solids: vec![seed.clone(), mirrored],
            merged_histories: Vec::new(),
            instance_histories: vec![seed_history.to_vec(), vec![mir_hist]],
        });
    }

    let instances = vec![(mirrored, mir_hist)];
    reduce_instances_union(seed, seed_history, instances, origin)
}

fn evaluate_xform_pattern(
    seed: &KernelSolid,
    seed_history: &[EvolutionHistory],
    xforms: &[KernelTransform],
    separate_bodies: bool,
    origin: OriginFeature,
    parallel: bool,
) -> Result<PatternResult, FeatureError> {
    evaluate_xform_pattern_with_seed_flag(
        seed,
        seed_history,
        true,
        xforms,
        separate_bodies,
        origin,
        parallel,
    )
}

fn evaluate_xform_pattern_with_seed_flag(
    seed: &KernelSolid,
    seed_history: &[EvolutionHistory],
    include_seed: bool,
    xforms: &[KernelTransform],
    separate_bodies: bool,
    origin: OriginFeature,
    parallel: bool,
) -> Result<PatternResult, FeatureError> {
    if !include_seed && xforms.is_empty() {
        return Err(FeatureError::InvalidParameter(
            "pattern skipped all instances; at least one instance must remain".to_string(),
        ));
    }
    if xforms.is_empty() {
        return Ok(PatternResult {
            solids: vec![seed.clone()],
            merged_histories: Vec::new(),
            instance_histories: vec![seed_history.to_vec()],
        });
    }

    let instances = compute_transformed_instances(seed, xforms, origin, parallel)?;

    if separate_bodies {
        let extra = usize::from(include_seed);
        let mut solids = Vec::with_capacity(extra + instances.len());
        let mut inst_hists = Vec::with_capacity(extra + instances.len());
        if include_seed {
            solids.push(seed.clone());
            inst_hists.push(seed_history.to_vec());
        }
        for (solid, hist) in instances {
            solids.push(solid);
            inst_hists.push(vec![hist]);
        }
        return Ok(PatternResult {
            solids,
            merged_histories: Vec::new(),
            instance_histories: inst_hists,
        });
    }

    if !include_seed {
        let mut inst_iter = instances.into_iter();
        let (first_solid, first_hist) = inst_iter.next().ok_or_else(|| {
            FeatureError::InvalidParameter("pattern produced zero remaining instances".to_string())
        })?;
        let rest: Vec<(KernelSolid, EvolutionHistory)> = inst_iter.collect();
        return reduce_instances_union(&first_solid, &[first_hist], rest, origin);
    }

    reduce_instances_union(seed, seed_history, instances, origin)
}

fn pattern_step_u32(idx: usize) -> Result<u32, FeatureError> {
    u32::try_from(idx + 1)
        .map_err(|_| FeatureError::InvalidParameter("pattern step overflows u32".to_string()))
}

fn compute_transformed_instances(
    seed: &KernelSolid,
    xforms: &[KernelTransform],
    origin: OriginFeature,
    parallel: bool,
) -> Result<Vec<(KernelSolid, EvolutionHistory)>, FeatureError> {
    let _ = u32::try_from(xforms.len().saturating_add(1)).map_err(|_| {
        FeatureError::InvalidParameter("pattern instance count overflows u32".to_string())
    })?;

    #[cfg(feature = "rayon")]
    if parallel && xforms.len() > 1 {
        let pairs: Vec<(usize, &KernelTransform)> = xforms.iter().enumerate().collect();
        return pairs
            .into_par_iter()
            .map(|(idx, xform)| {
                let step = pattern_step_u32(idx)?;
                transform_solid(seed, xform, OriginFeature::new(origin.feature_id, step))
            })
            .collect();
    }

    let _ = parallel;
    let mut out = Vec::with_capacity(xforms.len());
    for (idx, xform) in xforms.iter().enumerate() {
        let step = pattern_step_u32(idx)?;
        out.push(transform_solid(
            seed,
            xform,
            OriginFeature::new(origin.feature_id, step),
        )?);
    }
    Ok(out)
}

fn reduce_instances_union(
    seed: &KernelSolid,
    seed_history: &[EvolutionHistory],
    instances: Vec<(KernelSolid, EvolutionHistory)>,
    origin: OriginFeature,
) -> Result<PatternResult, FeatureError> {
    struct Cluster {
        solid: KernelSolid,
        bbox: ([f64; 3], [f64; 3]),
        history: Vec<EvolutionHistory>,
    }

    let mut clusters = vec![Cluster {
        solid: seed.clone(),
        bbox: seed.bounding_box()?,
        history: seed_history.to_vec(),
    }];
    let mut primary_merged_steps = Vec::new();

    for (idx, (inst_solid, inst_hist)) in instances.into_iter().enumerate() {
        let step_u32 = u32::try_from(idx + 1).map_err(|_| {
            FeatureError::InvalidParameter("pattern merge step overflows u32".to_string())
        })?;
        let step_origin = OriginFeature::new(origin.feature_id, step_u32);

        let mut cur_solid = inst_solid;
        let mut cur_bbox = cur_solid.bounding_box()?;
        let mut cur_chain = vec![inst_hist];

        // Deterministically absorb any existing clusters whose bounding boxes overlap `cur_solid`.
        let mut next_clusters: Vec<Cluster> = Vec::with_capacity(clusters.len() + 1);
        let mut merged_into_primary = false;

        for (c_idx, cl) in clusters.into_iter().enumerate() {
            if !bboxes_overlap(cl.bbox, cur_bbox, BBOX_OVERLAP_PAD) {
                next_clusters.push(cl);
                continue;
            }

            // Keep the primary (`seed`) cluster as operand 0 so history propagation chains linearly.
            let (op_a, hist_a, op_b, hist_b, primary_step) = if merged_into_primary {
                (&cur_solid, &cur_chain, &cl.solid, &cl.history, true)
            } else {
                (&cl.solid, &cl.history, &cur_solid, &cur_chain, c_idx == 0)
            };

            let (out_solids, mut bool_hist) = kernel_boolean_multi(op_a, op_b, BooleanOp::Union)?;
            if out_solids.len() == 1 {
                let merged_solid = out_solids.into_iter().next().ok_or_else(|| {
                    FeatureError::NonManifold("expected single union solid".to_string())
                })?;
                enrich_step_history(
                    Some((op_a, hist_a.as_slice())),
                    Some((op_b, hist_b.as_slice())),
                    &merged_solid,
                    step_origin,
                    HistoryRoleKind::Boolean,
                    &mut bool_hist,
                )?;
                let mut combined_hist = hist_a.clone();
                if primary_step {
                    primary_merged_steps.push(bool_hist.clone());
                    merged_into_primary = true;
                }
                combined_hist.push(bool_hist);
                cur_solid = merged_solid;
                cur_bbox = cur_solid.bounding_box()?;
                cur_chain = combined_hist;
            } else {
                // Non-intersecting despite overlapping AABBs: preserve cluster cleanly.
                next_clusters.push(cl);
            }
        }

        let next_cluster = Cluster {
            solid: cur_solid,
            bbox: cur_bbox,
            history: cur_chain,
        };
        if merged_into_primary {
            next_clusters.insert(0, next_cluster);
        } else {
            next_clusters.push(next_cluster);
        }
        clusters = next_clusters;
    }

    let mut solids = Vec::with_capacity(clusters.len());
    let mut instance_histories = Vec::with_capacity(clusters.len());
    for cl in clusters {
        solids.push(cl.solid);
        instance_histories.push(cl.history);
    }

    let merged_histories = if solids.len() == 1 {
        primary_merged_steps
    } else {
        Vec::new()
    };

    Ok(PatternResult {
        solids,
        merged_histories,
        instance_histories,
    })
}

fn normalize_dir3(v: [f64; 3], label: &str) -> Result<[f64; 3], FeatureError> {
    if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
        return Err(FeatureError::InvalidParameter(format!(
            "{label} has non-finite coordinates"
        )));
    }
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if !len.is_finite() || len <= DIR_EPS {
        return Err(FeatureError::InvalidParameter(format!(
            "{label} has zero length"
        )));
    }
    Ok([v[0] / len, v[1] / len, v[2] / len])
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_2;

    use cadr::brep::{ExtrudeConfig, Profile2d, ProfileLoop2d};

    use super::*;
    use crate::kernel::kernel_extrude;

    fn make_rect_solid(
        origin: OriginFeature,
        min_xy: [f64; 2],
        max_xy: [f64; 2],
        height: f64,
    ) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
        let outer = ProfileLoop2d::polygon(&[
            [min_xy[0], min_xy[1]],
            [max_xy[0], min_xy[1]],
            [max_xy[0], max_xy[1]],
            [min_xy[0], max_xy[1]],
        ])?;
        let prof = Profile2d::xy(outer, Vec::new())?;
        kernel_extrude(&prof, ExtrudeConfig::new(height, false, origin))
    }

    #[test]
    fn linear_circular_and_mirror_patterns_produce_exact_volumes_and_determinism()
    -> Result<(), Box<dyn std::error::Error>> {
        let (seed, seed_hist) =
            make_rect_solid(OriginFeature::new(1, 0), [0.0, 0.0], [10.0, 4.0], 2.0)?;

        // Overlapping linear pattern along +X with pitch 6 mm (count 3 => length 22 mm, width 4 mm, height 2 mm).
        let seq = eval_linear_pattern(
            &seed,
            std::slice::from_ref(&seed_hist),
            [1.0, 0.0, 0.0],
            6.0,
            3,
            false,
            OriginFeature::new(2, 0),
            false,
        )?;
        let par = eval_linear_pattern(
            &seed,
            std::slice::from_ref(&seed_hist),
            [1.0, 0.0, 0.0],
            6.0,
            3,
            false,
            OriginFeature::new(2, 0),
            true,
        )?;
        assert_eq!(seq.solids.len(), 1);
        assert_eq!(par.solids.len(), 1);
        assert!((seq.solids[0].mass_properties(1.0)?.volume - 22.0 * 4.0 * 2.0).abs() < 1e-6);
        assert_eq!(
            seq.solids[0].canonical_hash(7850.0)?,
            par.solids[0].canonical_hash(7850.0)?
        );

        // Separate bodies linear pattern (3 disjoint 10x4x2 bars).
        let sep = eval_linear_pattern(
            &seed,
            std::slice::from_ref(&seed_hist),
            [1.0, 0.0, 0.0],
            15.0,
            3,
            true,
            OriginFeature::new(3, 0),
            true,
        )?;
        assert_eq!(sep.solids.len(), 3);

        // Circular pattern of 4 overlapping corner blocks around Z axis forming a cross.
        let (arm, arm_hist) =
            make_rect_solid(OriginFeature::new(4, 0), [-2.0, -2.0], [6.0, 2.0], 2.0)?;
        let circ = eval_circular_pattern(
            &arm,
            std::slice::from_ref(&arm_hist),
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            FRAC_PI_2,
            4,
            false,
            OriginFeature::new(5, 0),
            true,
        )?;
        assert_eq!(circ.solids.len(), 1);
        // Cross union of 4 arms [-2..6]x[-2..2] around origin: central 4x4 + 4 outer 4x4 squares = 5 * 16 = 80 area, h=2 => vol 160.
        assert!((circ.solids[0].mass_properties(1.0)?.volume - 160.0).abs() < 1e-5);

        // Mirror across x = 0 plane with merge=true => [-10..10]x[0..4]x[0..2].
        let mirrored = eval_mirror_feature(
            &seed,
            std::slice::from_ref(&seed_hist),
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            true,
            true,
            OriginFeature::new(6, 0),
        )?;
        assert_eq!(mirrored.solids.len(), 1);
        assert!((mirrored.solids[0].mass_properties(1.0)?.volume - 20.0 * 4.0 * 2.0).abs() < 1e-6);
        Ok(())
    }
}
