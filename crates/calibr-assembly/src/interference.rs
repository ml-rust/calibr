//! Broad-phase world-AABB sweep and narrow-phase exact B-Rep interference and clearance checks.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use cadr::brep::{
    BooleanOp, BvhAabb, OriginFeature, TessellatedMesh, TessellationLod, TriangleBvh,
    boolean_solids, tessellate_solid,
};
use calibr_features::{KernelSolid, transform_solid};
#[cfg(feature = "rayon")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::AssemblyError;
use crate::ids::{ComponentId, InstanceId};
use crate::math::{
    aabb_distance_sq, add3, bboxes_overlap_pad, cross3, dot3, norm_sq3, norm3, scale3, sub3,
    transform_bbox,
};
use crate::scene::{AssemblyScene, Se3};

const DEGEN_SEG_TOL: f64 = 1e-24;
const PREFILTER_SEPARATION_MM: f64 = 0.05;
const WINDING_VERTEX_EPS: f64 = 1e-12;
const WINDING_INSIDE_THRESHOLD: f64 = 0.5;
const INTERSECT_EPS: f64 = 1e-12;
const COPLANAR_DET_TOL: f64 = 1e-12;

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
    bvh: TriangleBvh,
    shell_seeds: Vec<usize>,
}

impl WorldTriMesh {
    fn from_parts(positions: Vec<[f64; 3]>, triangles: Vec<[usize; 3]>) -> Self {
        let tri_aabbs = compute_tri_aabbs(&positions, &triangles);
        let bvh = TriangleBvh::from_mesh(&positions, &triangles);
        let shell_seeds = compute_shell_seeds(positions.len(), &triangles);
        Self {
            positions,
            triangles,
            tri_aabbs,
            bvh,
            shell_seeds,
        }
    }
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
    for comp_id in needed_comp_ids {
        if let Some(comp) = scene.components.get(&comp_id)
            && let Some(ref solid) = comp.solid
        {
            let tess = tessellate_solid(&solid.model, solid.solid, TessellationLod::Fine)?;
            local_meshes.insert(comp_id, tess);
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

        let mesh = if let Some(local_tess) = local_meshes.get(&comp.id) {
            Some(transform_tessellated_mesh(local_tess, &item.world_se3))
        } else {
            let bbox = local_bboxes
                .get(&comp.id)
                .copied()
                .ok_or(AssemblyError::UnknownComponent(comp.id.0))?;
            Some(build_world_box_mesh(bbox, &item.world_se3))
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
            let disjoint = match (&prep_a.mesh, &prep_b.mesh) {
                (Some(mesh_a), Some(mesh_b)) => meshes_strictly_disjoint(mesh_a, mesh_b),
                _ => false,
            };
            if !disjoint {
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
    WorldTriMesh::from_parts(positions, triangles)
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
    WorldTriMesh::from_parts(positions, triangles)
}

fn find_root(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        let p = parent[x];
        parent[x] = parent[p];
        x = p;
    }
    x
}

fn union_roots(parent: &mut [usize], a: usize, b: usize) {
    let ra = find_root(parent, a);
    let rb = find_root(parent, b);
    if ra != rb {
        if ra < rb {
            parent[rb] = ra;
        } else {
            parent[ra] = rb;
        }
    }
}

fn compute_shell_seeds(num_positions: usize, triangles: &[[usize; 3]]) -> Vec<usize> {
    if num_positions == 0 || triangles.is_empty() {
        return Vec::new();
    }
    let mut parent: Vec<usize> = (0..num_positions).collect();
    let mut in_tri = vec![false; num_positions];
    for &[ia, ib, ic] in triangles {
        if ia < num_positions && ib < num_positions && ic < num_positions {
            in_tri[ia] = true;
            in_tri[ib] = true;
            in_tri[ic] = true;
            union_roots(&mut parent, ia, ib);
            union_roots(&mut parent, ia, ic);
        }
    }
    let mut seen = vec![false; num_positions];
    let mut seeds = Vec::new();
    for (idx, &used) in in_tri.iter().enumerate() {
        if used {
            let root = find_root(&mut parent, idx);
            if !seen[root] {
                seen[root] = true;
                seeds.push(idx);
            }
        }
    }
    seeds
}

fn solid_angle_winding(p: [f64; 3], pts: &[[f64; 3]], tris: &[[usize; 3]]) -> f64 {
    let mut omega_sum = 0.0_f64;
    for &[i0, i1, i2] in tris {
        let (Some(&p0), Some(&p1), Some(&p2)) = (pts.get(i0), pts.get(i1), pts.get(i2)) else {
            return 1.0;
        };
        let a = sub3(p0, p);
        let b = sub3(p1, p);
        let c = sub3(p2, p);
        let la = norm3(a);
        let lb = norm3(b);
        let lc = norm3(c);
        if la <= WINDING_VERTEX_EPS || lb <= WINDING_VERTEX_EPS || lc <= WINDING_VERTEX_EPS {
            return 1.0;
        }
        let num = dot3(a, cross3(b, c));
        let den = la * lb * lc + dot3(a, b) * lc + dot3(b, c) * la + dot3(c, a) * lb;
        omega_sum += 2.0 * num.atan2(den);
    }
    omega_sum / (4.0 * PI)
}

fn any_shell_inside(mesh_inner: &WorldTriMesh, mesh_outer: &WorldTriMesh) -> bool {
    if mesh_inner.shell_seeds.is_empty() || mesh_outer.triangles.is_empty() {
        return false;
    }
    mesh_inner.shell_seeds.iter().any(|&idx| {
        mesh_inner.positions.get(idx).is_some_and(|&p| {
            solid_angle_winding(p, &mesh_outer.positions, &mesh_outer.triangles).abs()
                > WINDING_INSIDE_THRESHOLD
        })
    })
}

/// Returns `true` only when closed meshes are separated by at least `PREFILTER_SEPARATION_MM`
/// (above `TessellationLod::Fine` chordal sag) and neither solid encloses a shell of the other.
fn meshes_strictly_disjoint(mesh_a: &WorldTriMesh, mesh_b: &WorldTriMesh) -> bool {
    if mesh_a.positions.is_empty()
        || mesh_a.triangles.is_empty()
        || mesh_b.positions.is_empty()
        || mesh_b.triangles.is_empty()
    {
        return false;
    }
    let min_dist = min_mesh_distance(mesh_a, mesh_b, PREFILTER_SEPARATION_MM);
    if min_dist < PREFILTER_SEPARATION_MM {
        return false;
    }
    !any_shell_inside(mesh_a, mesh_b) && !any_shell_inside(mesh_b, mesh_a)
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
    if mesh_a.bvh.is_empty() || mesh_b.bvh.is_empty() {
        return cutoff + 1.0;
    }

    let mut best_sq = f64::INFINITY;
    let prune_sq = (cutoff + 1e-9) * (cutoff + 1e-9);

    // Phase 1: BVH-accelerated vertex-to-surface distances in O((V_a + V_b) log T).
    for &p in &mesh_a.positions {
        if let Some(hit) = mesh_b.bvh.point_distance_sq(p)
            && hit.distance_sq < best_sq
        {
            best_sq = hit.distance_sq;
            if best_sq == 0.0 {
                return 0.0;
            }
        }
    }
    for &q in &mesh_b.positions {
        if let Some(hit) = mesh_a.bvh.point_distance_sq(q)
            && hit.distance_sq < best_sq
        {
            best_sq = hit.distance_sq;
            if best_sq == 0.0 {
                return 0.0;
            }
        }
    }

    // Phase 2: BVH-pruned edge-to-edge refinement for exact skew-edge clearance.
    if let Some(root_b) = mesh_b.bvh.root_aabb() {
        for (idx_a, &tri_a) in mesh_a.triangles.iter().enumerate() {
            let box_a = mesh_a.tri_aabbs[idx_a];
            let cur_rad = best_sq.sqrt().min(cutoff) + 1e-9;
            let query = BvhAabb {
                min: box_a.0,
                max: box_a.1,
            }
            .expanded(cur_rad);
            if !query.overlaps(&root_b) {
                continue;
            }
            let pa = [
                mesh_a.positions[tri_a[0]],
                mesh_a.positions[tri_a[1]],
                mesh_a.positions[tri_a[2]],
            ];
            for idx_b in mesh_b.bvh.aabb_query(&query) {
                let lb_sq = aabb_distance_sq(box_a, mesh_b.tri_aabbs[idx_b]);
                if lb_sq >= best_sq || lb_sq > prune_sq {
                    continue;
                }
                let tri_b = mesh_b.triangles[idx_b];
                let pb = [
                    mesh_b.positions[tri_b[0]],
                    mesh_b.positions[tri_b[1]],
                    mesh_b.positions[tri_b[2]],
                ];
                if lb_sq <= DEGEN_SEG_TOL && triangles_intersect(pa, pb) {
                    return 0.0;
                }
                let d2 = dist_sq_tri_edges(pa, pb);
                if d2 < best_sq {
                    best_sq = d2;
                    if best_sq == 0.0 {
                        return 0.0;
                    }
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

fn dist_sq_tri_edges(t1: [[f64; 3]; 3], t2: [[f64; 3]; 3]) -> f64 {
    let mut best = f64::INFINITY;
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

fn triangles_intersect(t1: [[f64; 3]; 3], t2: [[f64; 3]; 3]) -> bool {
    for i in 0..3 {
        let j = (i + 1) % 3;
        if seg_intersects_triangle(t1[i], t1[j], t2) || seg_intersects_triangle(t2[i], t2[j], t1) {
            return true;
        }
    }
    false
}

fn seg_intersects_triangle(p0: [f64; 3], p1: [f64; 3], tri: [[f64; 3]; 3]) -> bool {
    let dir = sub3(p1, p0);
    let e1 = sub3(tri[1], tri[0]);
    let e2 = sub3(tri[2], tri[0]);
    let len_prod = (norm_sq3(e1) * norm_sq3(e2)).sqrt() * norm3(dir);
    if len_prod <= DEGEN_SEG_TOL {
        return false;
    }
    let pvec = cross3(dir, e2);
    let det = dot3(e1, pvec);
    if det.abs() <= COPLANAR_DET_TOL * len_prod {
        return false;
    }
    let inv_det = 1.0 / det;
    let tvec = sub3(p0, tri[0]);
    let u = dot3(tvec, pvec) * inv_det;
    if u < -INTERSECT_EPS || u > 1.0 + INTERSECT_EPS {
        return false;
    }
    let qvec = cross3(tvec, e1);
    let v = dot3(dir, qvec) * inv_det;
    if v < -INTERSECT_EPS || u + v > 1.0 + INTERSECT_EPS {
        return false;
    }
    let t = dot3(e2, qvec) * inv_det;
    (-INTERSECT_EPS..=1.0 + INTERSECT_EPS).contains(&t)
}

#[cfg(test)]
mod tests {
    use cadr::brep::{ExtrudeConfig, Profile2d, ProfileLoop2d};
    use calibr_features::{kernel_extrude, kernel_extrude_cylinder_or_ring};

    use super::*;
    use crate::scene::{ComponentDef, InstanceNode, PartMetadata};

    fn make_box_solid(
        dx: f64,
        dy: f64,
        dz: f64,
        feat_id: u64,
    ) -> Result<KernelSolid, Box<dyn std::error::Error>> {
        let loop2 = ProfileLoop2d::polygon(&[[0.0, 0.0], [dx, 0.0], [dx, dy], [0.0, dy]])?;
        let prof = Profile2d::xy(loop2, Vec::new())?;
        let (solid, _) = kernel_extrude(
            &prof,
            ExtrudeConfig::new(dz, false, OriginFeature::new(feat_id, 0)),
        )?;
        Ok(solid)
    }

    fn make_comp(id: u64, pn: &str, solid: KernelSolid) -> Result<ComponentDef, AssemblyError> {
        ComponentDef::from_solid(
            ComponentId(id),
            PartMetadata {
                part_number: pn.to_string(),
                name: pn.to_string(),
                revision: "A".to_string(),
                material: "Steel".to_string(),
                is_buy_cots: false,
                vendor_sku: None,
                bom_excluded: false,
            },
            solid,
            7850.0,
            false,
        )
    }

    fn make_inst(id: u64, comp_id: u64, local_se3: Se3, name: &str) -> InstanceNode {
        InstanceNode {
            id: InstanceId(id),
            component: ComponentId(comp_id),
            parent: None,
            config_id: None,
            local_se3,
            grounded: id == 1,
            suppressed: false,
            name: name.to_string(),
        }
    }

    fn world_mesh(solid: &KernelSolid, world: &Se3) -> Result<WorldTriMesh, AssemblyError> {
        let tess = tessellate_solid(&solid.model, solid.solid, TessellationLod::Fine)?;
        Ok(transform_tessellated_mesh(&tess, world))
    }

    #[test]
    fn bvh_prefilter_disjoint_ring_nested_box_and_overlapping_boxes()
    -> Result<(), Box<dyn std::error::Error>> {
        // 1. Concentric hollow ring (ID 10 mm / OD 20 mm) + inner cylinder (R = 4 mm):
        // overlapping AABBs, 1.0 mm radial gap, zero interference.
        let (ring, _) = kernel_extrude_cylinder_or_ring(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            0.0,
            10.0,
            10.0,
            Some(5.0),
            OriginFeature::new(1, 0),
        )?;
        let (cyl, _) = kernel_extrude_cylinder_or_ring(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            0.0,
            10.0,
            4.0,
            None,
            OriginFeature::new(2, 0),
        )?;
        let ring_mesh = world_mesh(&ring, &Se3::identity())?;
        let cyl_mesh = world_mesh(&cyl, &Se3::identity())?;
        assert!(
            min_mesh_distance(&ring_mesh, &cyl_mesh, PREFILTER_SEPARATION_MM)
                >= PREFILTER_SEPARATION_MM
        );
        assert!(!any_shell_inside(&ring_mesh, &cyl_mesh));
        assert!(!any_shell_inside(&cyl_mesh, &ring_mesh));
        assert!(meshes_strictly_disjoint(&ring_mesh, &cyl_mesh));

        let mut ring_scene = AssemblyScene::new();
        ring_scene.add_component(make_comp(1, "RING", ring)?);
        ring_scene.add_component(make_comp(2, "PIN", cyl)?);
        ring_scene.add_instance(make_inst(1, 1, Se3::identity(), "ring"));
        ring_scene.add_instance(make_inst(2, 2, Se3::identity(), "pin"));

        let ring_rep =
            check_interference_and_clearance(&ring_scene, &InterferenceConfig::default())?;
        assert_eq!(ring_rep.broad_phase_pairs, 1);
        assert!(ring_rep.interferences.is_empty());

        // 2. Nested small box [3..7]^3 inside large box [0..10]^3 (min_dist = 3.0 >= 0.05):
        // must still detect interference with exact 64.0 mm^3 volume.
        let big_box = make_box_solid(10.0, 10.0, 10.0, 3)?;
        let small_box = make_box_solid(4.0, 4.0, 4.0, 4)?;
        let small_pose = Se3::translation([3.0, 3.0, 3.0]);
        let big_mesh = world_mesh(&big_box, &Se3::identity())?;
        let small_mesh = world_mesh(&small_box, &small_pose)?;
        assert!(
            min_mesh_distance(&small_mesh, &big_mesh, PREFILTER_SEPARATION_MM)
                >= PREFILTER_SEPARATION_MM
        );
        assert!(any_shell_inside(&small_mesh, &big_mesh));
        assert!(!any_shell_inside(&big_mesh, &small_mesh));
        assert!(!meshes_strictly_disjoint(&small_mesh, &big_mesh));
        assert!(!meshes_strictly_disjoint(&big_mesh, &small_mesh));

        let mut nested_scene = AssemblyScene::new();
        nested_scene.add_component(make_comp(1, "BIG", big_box.clone())?);
        nested_scene.add_component(make_comp(2, "SMALL", small_box)?);
        nested_scene.add_instance(make_inst(1, 1, Se3::identity(), "big"));
        nested_scene.add_instance(make_inst(2, 2, small_pose, "small"));

        let nested_rep =
            check_interference_and_clearance(&nested_scene, &InterferenceConfig::default())?;
        assert_eq!(nested_rep.broad_phase_pairs, 1);
        assert_eq!(nested_rep.interferences.len(), 1);
        assert!((nested_rep.interferences[0].overlap_volume_mm3 - 64.0).abs() < 1e-6);

        // 3. Overlapping boxes: partial overlap [8..10] x [0..10]^2 (200 mm^3)
        // and crossed bars with no vertex inside the other [4..6] x [4..6] x [3..7] (16 mm^3).
        let overlap_pose = Se3::translation([8.0, 0.0, 0.0]);
        let overlap_mesh = world_mesh(&big_box, &overlap_pose)?;
        assert!(!meshes_strictly_disjoint(&big_mesh, &overlap_mesh));

        let mut overlap_scene = AssemblyScene::new();
        overlap_scene.add_component(make_comp(1, "BOX", big_box)?);
        overlap_scene.add_instance(make_inst(1, 1, Se3::identity(), "box_a"));
        overlap_scene.add_instance(make_inst(2, 1, overlap_pose, "box_b"));

        let overlap_rep =
            check_interference_and_clearance(&overlap_scene, &InterferenceConfig::default())?;
        assert_eq!(overlap_rep.broad_phase_pairs, 1);
        assert_eq!(overlap_rep.interferences.len(), 1);
        assert!((overlap_rep.interferences[0].overlap_volume_mm3 - 200.0).abs() < 1e-6);

        let bar_x = make_box_solid(10.0, 2.0, 4.0, 5)?;
        let bar_y = make_box_solid(2.0, 10.0, 6.0, 6)?;
        let bar_x_pose = Se3::translation([0.0, 4.0, 3.0]);
        let bar_y_pose = Se3::translation([4.0, 0.0, 2.0]);
        let bar_x_mesh = world_mesh(&bar_x, &bar_x_pose)?;
        let bar_y_mesh = world_mesh(&bar_y, &bar_y_pose)?;
        assert!(!meshes_strictly_disjoint(&bar_x_mesh, &bar_y_mesh));

        let mut cross_scene = AssemblyScene::new();
        cross_scene.add_component(make_comp(1, "BAR_X", bar_x)?);
        cross_scene.add_component(make_comp(2, "BAR_Y", bar_y)?);
        cross_scene.add_instance(make_inst(1, 1, bar_x_pose, "bar_x"));
        cross_scene.add_instance(make_inst(2, 2, bar_y_pose, "bar_y"));

        let cross_rep =
            check_interference_and_clearance(&cross_scene, &InterferenceConfig::default())?;
        assert_eq!(cross_rep.broad_phase_pairs, 1);
        assert_eq!(cross_rep.interferences.len(), 1);
        assert!((cross_rep.interferences[0].overlap_volume_mm3 - 16.0).abs() < 1e-6);

        Ok(())
    }
}
