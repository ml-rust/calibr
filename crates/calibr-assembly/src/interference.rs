//! Broad-phase world-AABB sweep and narrow-phase exact B-Rep interference and clearance checks.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{
    BooleanOp, OriginFeature, TessellatedMesh, TessellationLod, boolean_solids, tessellate_solid,
};
use calibr_features::{KernelSolid, transform_solid};
#[cfg(feature = "rayon")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::AssemblyError;
use crate::ids::{ComponentId, InstanceId};
use crate::math::{
    aabb_distance_sq, add3, bboxes_overlap_pad, dot3, norm_sq3, scale3, sub3, transform_bbox,
};
use crate::scene::{AssemblyScene, Se3};

const DEGEN_SEG_TOL: f64 = 1e-24;

/// Configuration parameters for [`check_interference_and_clearance`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InterferenceConfig {
    /// When `true`, skips `(fastener, fastener)` candidate pairs in broad-phase pruning.
    pub skip_fastener_pairs: bool,
    /// Minimum required clearance distance between non-overlapping parts in millimetres (`0.0` disables clearance checks).
    pub min_clearance_mm: f64,
    /// Minimum intersection volume in `mm^3` reported as an interference hit (`>= 0.0`).
    pub volume_tol_mm3: f64,
}

impl Default for InterferenceConfig {
    #[inline]
    fn default() -> Self {
        Self {
            skip_fastener_pairs: true,
            min_clearance_mm: 0.0,
            volume_tol_mm3: 1e-6,
        }
    }
}

/// Exact B-Rep volumetric overlap detected between two assembly instances.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InterferenceHit {
    /// Smaller instance identifier in canonical pair order.
    pub instance_a: InstanceId,
    /// Larger instance identifier in canonical pair order.
    pub instance_b: InstanceId,
    /// Exact intersected B-Rep volume in cubic millimetres.
    pub overlap_volume_mm3: f64,
}

/// Minimum clearance violation detected between two non-overlapping instances.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClearanceViolation {
    /// Smaller instance identifier in canonical pair order.
    pub instance_a: InstanceId,
    /// Larger instance identifier in canonical pair order.
    pub instance_b: InstanceId,
    /// Measured minimum Euclidean surface-to-surface distance in millimetres.
    pub min_distance_mm: f64,
    /// Required minimum clearance threshold in millimetres.
    pub required_mm: f64,
}

/// Summary report returned by [`check_interference_and_clearance`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterferenceReport {
    /// Total candidate instance pairs surviving broad-phase AABB sweep pruning.
    pub broad_phase_pairs: usize,
    /// Detected volumetric interferences sorted deterministically by `(instance_a, instance_b)`.
    pub interferences: Vec<InterferenceHit>,
    /// Detected clearance violations sorted deterministically by `(instance_a, instance_b)`.
    pub clearance_violations: Vec<ClearanceViolation>,
}

struct ActiveItem {
    id: InstanceId,
    component: ComponentId,
    is_fastener: bool,
    world_se3: Se3,
    world_bbox: ([f64; 3], [f64; 3]),
}

struct WorldTriMesh {
    positions: Vec<[f64; 3]>,
    triangles: Vec<[usize; 3]>,
    tri_aabbs: Vec<([f64; 3], [f64; 3])>,
}

struct PreparedInstance {
    world_solid: Option<KernelSolid>,
    mesh: Option<WorldTriMesh>,
}

enum PairEval {
    None,
    Interference(InterferenceHit),
    Clearance(ClearanceViolation),
}

/// Performs broad-phase AABB sweep-and-prune followed by exact narrow-phase B-Rep intersection
/// and minimum clearance distance checks across all active instances in `scene`.
pub fn check_interference_and_clearance(
    scene: &AssemblyScene,
    cfg: &InterferenceConfig,
) -> Result<InterferenceReport, AssemblyError> {
    if !cfg.min_clearance_mm.is_finite() || cfg.min_clearance_mm < 0.0 {
        return Err(AssemblyError::InvalidParameter(format!(
            "min_clearance_mm must be finite and non-negative, got {}",
            cfg.min_clearance_mm
        )));
    }
    if !cfg.volume_tol_mm3.is_finite() || cfg.volume_tol_mm3 < 0.0 {
        return Err(AssemblyError::InvalidParameter(format!(
            "volume_tol_mm3 must be finite and non-negative, got {}",
            cfg.volume_tol_mm3
        )));
    }

    let worlds = scene.world_transforms()?;
    let mut local_bboxes: BTreeMap<ComponentId, ([f64; 3], [f64; 3])> = BTreeMap::new();
    let mut items = Vec::with_capacity(worlds.len());

    for (id, world_se3) in worlds {
        let inst = scene
            .instances
            .get(&id)
            .ok_or(AssemblyError::UnknownInstance(id.0))?;
        let comp = scene
            .components
            .get(&inst.component)
            .ok_or(AssemblyError::UnknownComponent(inst.component.0))?;
        let local_bbox = if let Some(&cached) = local_bboxes.get(&comp.id) {
            cached
        } else {
            let bbox = comp.effective_local_bbox()?;
            local_bboxes.insert(comp.id, bbox);
            bbox
        };
        let world_bbox = transform_bbox(&world_se3.rot, world_se3.trans, local_bbox);
        items.push(ActiveItem {
            id,
            component: inst.component,
            is_fastener: comp.is_fastener,
            world_se3,
            world_bbox,
        });
    }

    let pad = cfg.min_clearance_mm;
    let mut x_order: Vec<usize> = (0..items.len()).collect();
    x_order.sort_by(|&a, &b| {
        items[a].world_bbox.0[0]
            .total_cmp(&items[b].world_bbox.0[0])
            .then_with(|| items[a].id.cmp(&items[b].id))
    });

    let mut broad_pairs: Vec<(usize, usize)> = Vec::new();
    for pos_a in 0..x_order.len() {
        let idx_a = x_order[pos_a];
        let a = &items[idx_a];
        let x_limit = a.world_bbox.1[0] + pad;

        for &idx_b in &x_order[(pos_a + 1)..] {
            let b = &items[idx_b];
            if b.world_bbox.0[0] > x_limit {
                break;
            }
            if cfg.skip_fastener_pairs && a.is_fastener && b.is_fastener {
                continue;
            }
            if !bboxes_overlap_pad(a.world_bbox, b.world_bbox, pad) {
                continue;
            }
            let pair = if idx_a < idx_b {
                (idx_a, idx_b)
            } else {
                (idx_b, idx_a)
            };
            broad_pairs.push(pair);
        }
    }

    broad_pairs.sort_by_key(|&(ia, ib)| (items[ia].id, items[ib].id));
    let broad_phase_pairs = broad_pairs.len();
    if broad_pairs.is_empty() {
        return Ok(InterferenceReport {
            broad_phase_pairs: 0,
            interferences: Vec::new(),
            clearance_violations: Vec::new(),
        });
    }

    let mut active_indices = BTreeSet::new();
    for &(ia, ib) in &broad_pairs {
        active_indices.insert(ia);
        active_indices.insert(ib);
    }

    let mut needed_comp_ids = BTreeSet::new();
    for &idx in &active_indices {
        needed_comp_ids.insert(items[idx].component);
    }

    let mut local_meshes: BTreeMap<ComponentId, TessellatedMesh> = BTreeMap::new();
    if cfg.min_clearance_mm > 0.0 {
        for comp_id in needed_comp_ids {
            if let Some(comp) = scene.components.get(&comp_id)
                && let Some(ref solid) = comp.solid
            {
                let tess = tessellate_solid(&solid.model, solid.solid, TessellationLod::Fine)?;
                local_meshes.insert(comp_id, tess);
            }
        }
    }

    let active_list: Vec<usize> = active_indices.into_iter().collect();
    let prepare_one = |idx: usize| -> Result<(usize, PreparedInstance), AssemblyError> {
        let item = &items[idx];
        let comp = scene
            .components
            .get(&item.component)
            .ok_or(AssemblyError::UnknownComponent(item.component.0))?;
        let world_solid = if let Some(ref solid) = comp.solid {
            if item.world_se3 == Se3::identity() {
                None
            } else {
                let xform = item.world_se3.to_kernel_transform()?;
                let (transformed, _) =
                    transform_solid(solid, &xform, OriginFeature::new(item.id.0, 0))?;
                Some(transformed)
            }
        } else {
            None
        };

        let mesh = if cfg.min_clearance_mm > 0.0 {
            if let Some(local_tess) = local_meshes.get(&comp.id) {
                Some(transform_tessellated_mesh(local_tess, &item.world_se3))
            } else {
                let bbox = local_bboxes
                    .get(&comp.id)
                    .copied()
                    .ok_or(AssemblyError::UnknownComponent(comp.id.0))?;
                Some(build_world_box_mesh(bbox, &item.world_se3))
            }
        } else {
            None
        };

        Ok((idx, PreparedInstance { world_solid, mesh }))
    };

    #[cfg(feature = "rayon")]
    let prepared_vec: Vec<Result<(usize, PreparedInstance), AssemblyError>> = active_list
        .par_iter()
        .map(|&idx| prepare_one(idx))
        .collect();
    #[cfg(not(feature = "rayon"))]
    let prepared_vec: Vec<Result<(usize, PreparedInstance), AssemblyError>> =
        active_list.iter().map(|&idx| prepare_one(idx)).collect();

    let mut prepared: BTreeMap<usize, PreparedInstance> = BTreeMap::new();
    for res in prepared_vec {
        let (idx, inst_prep) = res?;
        prepared.insert(idx, inst_prep);
    }

    let eval_pair = |ia: usize, ib: usize| -> Result<PairEval, AssemblyError> {
        let item_a = &items[ia];
        let item_b = &items[ib];
        let comp_a = scene
            .components
            .get(&item_a.component)
            .ok_or(AssemblyError::UnknownComponent(item_a.component.0))?;
        let comp_b = scene
            .components
            .get(&item_b.component)
            .ok_or(AssemblyError::UnknownComponent(item_b.component.0))?;
        let prep_a = &prepared[&ia];
        let prep_b = &prepared[&ib];

        if bboxes_overlap_pad(item_a.world_bbox, item_b.world_bbox, 0.0)
            && let (Some(src_a), Some(src_b)) = (&comp_a.solid, &comp_b.solid)
        {
            let solid_a: Cow<'_, KernelSolid> = match &prep_a.world_solid {
                Some(s) => Cow::Borrowed(s),
                None => Cow::Borrowed(src_a),
            };
            let solid_b: Cow<'_, KernelSolid> = match &prep_b.world_solid {
                Some(s) => Cow::Borrowed(s),
                None => Cow::Borrowed(src_b),
            };
            let (inter_model, _) = boolean_solids(
                &solid_a.model,
                solid_a.solid,
                &solid_b.model,
                solid_b.solid,
                BooleanOp::Intersection,
            )?;
            let mut overlap_vol = 0.0_f64;
            for (sid, _) in inter_model.solids.iter() {
                overlap_vol += inter_model.mass_properties(sid, 1.0)?.volume;
            }
            if overlap_vol > cfg.volume_tol_mm3 {
                return Ok(PairEval::Interference(InterferenceHit {
                    instance_a: item_a.id,
                    instance_b: item_b.id,
                    overlap_volume_mm3: overlap_vol,
                }));
            }
        }

        if cfg.min_clearance_mm > 0.0 {
            let lb_sq = aabb_distance_sq(item_a.world_bbox, item_b.world_bbox);
            if lb_sq <= cfg.min_clearance_mm * cfg.min_clearance_mm + 1e-9
                && let (Some(mesh_a), Some(mesh_b)) = (&prep_a.mesh, &prep_b.mesh)
            {
                let min_dist = min_mesh_distance(mesh_a, mesh_b, cfg.min_clearance_mm);
                if min_dist < cfg.min_clearance_mm {
                    return Ok(PairEval::Clearance(ClearanceViolation {
                        instance_a: item_a.id,
                        instance_b: item_b.id,
                        min_distance_mm: min_dist,
                        required_mm: cfg.min_clearance_mm,
                    }));
                }
            }
        }

        Ok(PairEval::None)
    };

    #[cfg(feature = "rayon")]
    let pair_results: Vec<Result<PairEval, AssemblyError>> = broad_pairs
        .par_iter()
        .map(|&(ia, ib)| eval_pair(ia, ib))
        .collect();
    #[cfg(not(feature = "rayon"))]
    let pair_results: Vec<Result<PairEval, AssemblyError>> = broad_pairs
        .iter()
        .map(|&(ia, ib)| eval_pair(ia, ib))
        .collect();

    let mut interferences = Vec::new();
    let mut clearance_violations = Vec::new();
    for res in pair_results {
        match res? {
            PairEval::None => {}
            PairEval::Interference(hit) => interferences.push(hit),
            PairEval::Clearance(viol) => clearance_violations.push(viol),
        }
    }

    interferences.sort_by_key(|h| (h.instance_a, h.instance_b));
    clearance_violations.sort_by_key(|v| (v.instance_a, v.instance_b));

    Ok(InterferenceReport {
        broad_phase_pairs,
        interferences,
        clearance_violations,
    })
}

fn transform_tessellated_mesh(local: &TessellatedMesh, world: &Se3) -> WorldTriMesh {
    let positions: Vec<[f64; 3]> = local
        .welded_positions
        .iter()
        .map(|&p| world.apply_point(p))
        .collect();
    let triangles = local.welded_triangles.clone();
    let tri_aabbs = compute_tri_aabbs(&positions, &triangles);
    WorldTriMesh {
        positions,
        triangles,
        tri_aabbs,
    }
}

fn build_world_box_mesh(local_bbox: ([f64; 3], [f64; 3]), world: &Se3) -> WorldTriMesh {
    let (mn, mx) = local_bbox;
    let corners = [
        [mn[0], mn[1], mn[2]],
        [mx[0], mn[1], mn[2]],
        [mx[0], mx[1], mn[2]],
        [mn[0], mx[1], mn[2]],
        [mn[0], mn[1], mx[2]],
        [mx[0], mn[1], mx[2]],
        [mx[0], mx[1], mx[2]],
        [mn[0], mx[1], mx[2]],
    ];
    let positions: Vec<[f64; 3]> = corners.iter().map(|&p| world.apply_point(p)).collect();
    let triangles = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ];
    let tri_aabbs = compute_tri_aabbs(&positions, &triangles);
    WorldTriMesh {
        positions,
        triangles,
        tri_aabbs,
    }
}

fn compute_tri_aabbs(
    positions: &[[f64; 3]],
    triangles: &[[usize; 3]],
) -> Vec<([f64; 3], [f64; 3])> {
    triangles
        .iter()
        .map(|&[ia, ib, ic]| {
            let pa = positions[ia];
            let pb = positions[ib];
            let pc = positions[ic];
            let mn = [
                pa[0].min(pb[0]).min(pc[0]),
                pa[1].min(pb[1]).min(pc[1]),
                pa[2].min(pb[2]).min(pc[2]),
            ];
            let mx = [
                pa[0].max(pb[0]).max(pc[0]),
                pa[1].max(pb[1]).max(pc[1]),
                pa[2].max(pb[2]).max(pc[2]),
            ];
            (mn, mx)
        })
        .collect()
}

fn min_mesh_distance(mesh_a: &WorldTriMesh, mesh_b: &WorldTriMesh, cutoff: f64) -> f64 {
    let mut best_sq = f64::INFINITY;
    let prune_sq = (cutoff + 1e-9) * (cutoff + 1e-9);

    for (idx_a, &tri_a) in mesh_a.triangles.iter().enumerate() {
        let box_a = mesh_a.tri_aabbs[idx_a];
        let pa0 = mesh_a.positions[tri_a[0]];
        let pa1 = mesh_a.positions[tri_a[1]];
        let pa2 = mesh_a.positions[tri_a[2]];

        for (idx_b, &tri_b) in mesh_b.triangles.iter().enumerate() {
            let lb_sq = aabb_distance_sq(box_a, mesh_b.tri_aabbs[idx_b]);
            if lb_sq >= best_sq || lb_sq > prune_sq {
                continue;
            }
            let pb0 = mesh_b.positions[tri_b[0]];
            let pb1 = mesh_b.positions[tri_b[1]];
            let pb2 = mesh_b.positions[tri_b[2]];
            let d2 = dist_sq_tri_tri([pa0, pa1, pa2], [pb0, pb1, pb2]);
            if d2 < best_sq {
                best_sq = d2;
                if best_sq == 0.0 {
                    return 0.0;
                }
            }
        }
    }

    if best_sq.is_finite() {
        best_sq.sqrt()
    } else {
        cutoff + 1.0
    }
}

fn dist_sq_tri_tri(t1: [[f64; 3]; 3], t2: [[f64; 3]; 3]) -> f64 {
    let mut best = f64::INFINITY;
    for &p in &t1 {
        best = best.min(dist_sq_point_tri(p, t2[0], t2[1], t2[2]));
    }
    for &q in &t2 {
        best = best.min(dist_sq_point_tri(q, t1[0], t1[1], t1[2]));
    }
    for i in 0..3 {
        let a0 = t1[i];
        let a1 = t1[(i + 1) % 3];
        for j in 0..3 {
            let b0 = t2[j];
            let b1 = t2[(j + 1) % 3];
            best = best.min(dist_sq_seg_seg(a0, a1, b0, b1));
        }
    }
    best
}

fn dist_sq_point_tri(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return norm_sq3(ap);
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return norm_sq3(bp);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom.abs() > DEGEN_SEG_TOL {
            d1 / denom
        } else {
            0.0
        };
        let q = add3(a, scale3(ab, v));
        return norm_sq3(sub3(p, q));
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return norm_sq3(cp);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom.abs() > DEGEN_SEG_TOL {
            d2 / denom
        } else {
            0.0
        };
        let q = add3(a, scale3(ac, w));
        return norm_sq3(sub3(p, q));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let bc = sub3(c, b);
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom.abs() > DEGEN_SEG_TOL {
            (d4 - d3) / denom
        } else {
            0.0
        };
        let q = add3(b, scale3(bc, w));
        return norm_sq3(sub3(p, q));
    }

    let denom_sum = va + vb + vc;
    let inv_denom = if denom_sum.abs() > DEGEN_SEG_TOL {
        1.0 / denom_sum
    } else {
        0.0
    };
    let v = vb * inv_denom;
    let w = vc * inv_denom;
    let q = add3(a, add3(scale3(ab, v), scale3(ac, w)));
    norm_sq3(sub3(p, q))
}

fn dist_sq_seg_seg(p1: [f64; 3], q1: [f64; 3], p2: [f64; 3], q2: [f64; 3]) -> f64 {
    let d1 = sub3(q1, p1);
    let d2 = sub3(q2, p2);
    let r = sub3(p1, p2);
    let a = dot3(d1, d1);
    let e = dot3(d2, d2);
    let f = dot3(d2, r);

    let (s, t) = if a <= DEGEN_SEG_TOL && e <= DEGEN_SEG_TOL {
        (0.0, 0.0)
    } else if a <= DEGEN_SEG_TOL {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = dot3(d1, r);
        if e <= DEGEN_SEG_TOL {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = dot3(d1, d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > DEGEN_SEG_TOL {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };

    let c1 = add3(p1, scale3(d1, s));
    let c2 = add3(p2, scale3(d2, t));
    norm_sq3(sub3(c1, c2))
}
