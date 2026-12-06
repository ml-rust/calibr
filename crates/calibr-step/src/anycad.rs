//! Associative external STEP proxy and signature-based persistent topological face rebinding.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{BrepModel, FaceId, FaceSignature, SolidId, Surface, SurfaceKind};

use crate::math::{dot3, norm3, normalize_or_default, sub3};

/// Minimum outward-normal dot product required for two faces to be considered orientation-compatible.
pub const NORMAL_CONSISTENCY_DOT_MIN: f64 = 0.5;

const UNMATCHED_COST: f64 = 1.0e3;
const FORBIDDEN_COST: f64 = 1.0e6;
const FLIP_CENTROID_PROXIMITY_TOL: f64 = 0.30;

/// Scale-invariant geometric signature of a face belonging to an external STEP solid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnyCadFaceSignature {
    /// Analytic or freeform surface classification.
    pub surface_kind: SurfaceKind,
    /// Outward unit face normal (or signed revolution/cylinder axis for degenerate closed seam faces).
    pub unit_normal: [f64; 3],
    /// Optional primary unit axis for axial surfaces (`Cylinder`, `Cone`, `Torus`).
    pub unit_axis: Option<[f64; 3]>,
    /// Face centroid normalized into `[0, 1]^3` relative to the owning solid's AABB.
    pub normalized_centroid: [f64; 3],
    /// Relative centroid rank in `[0, 1]^3` across all faces of the owning solid.
    pub centroid_rank: [f64; 3],
    /// Face surface area divided by the owning solid's total surface area.
    pub relative_area: f64,
    /// Optional characteristic radius divided by the owning solid's AABB diagonal.
    pub relative_radius: Option<f64>,
    /// Underlying B-Rep face orientation sense relative to its geometric surface.
    pub same_sense: bool,
}

/// Deterministic face-rebinding summary produced by [`rebind_external_step_solids`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnyCadRebindReport {
    /// Number of old-solid faces successfully rebound to orientation-compatible new-solid faces.
    pub matched_faces: usize,
    /// Total number of faces on the old solid.
    pub total_faces: usize,
    /// Number of geometrically proximate candidate pairs rejected due to normal-orientation flip.
    pub flipped_normals: usize,
    /// Deterministic 1-to-1 mapping from old solid `FaceId` to new solid `FaceId`.
    pub rebind_map: BTreeMap<FaceId, FaceId>,
    /// Old solid `FaceId`s that could not be matched without violating geometric or normal consistency.
    pub unmatched: Vec<FaceId>,
}

impl AnyCadRebindReport {
    /// Returns the fraction of old faces successfully rebound (`1.0` when `total_faces == 0`).
    #[must_use]
    pub fn match_ratio(&self) -> f64 {
        if self.total_faces == 0 {
            1.0
        } else {
            (self.matched_faces as f64) / (self.total_faces as f64)
        }
    }
}

struct RawFaceEntry {
    fid: FaceId,
    surface_kind: SurfaceKind,
    centroid: [f64; 3],
    area: f64,
    oriented_normal: [f64; 3],
    unit_axis: Option<[f64; 3]>,
    raw_radius: Option<f64>,
    same_sense: bool,
}

/// Extracts scale-invariant [`AnyCadFaceSignature`] entries for every face of `solid` in `model`.
#[must_use]
pub fn extract_solid_face_signatures(
    model: &BrepModel,
    solid: SolidId,
) -> BTreeMap<FaceId, AnyCadFaceSignature> {
    let face_ids = collect_solid_faces(model, solid);
    if face_ids.is_empty() {
        return BTreeMap::new();
    }

    let mut raw_entries: Vec<RawFaceEntry> = Vec::with_capacity(face_ids.len());
    let mut sum_area = 0.0_f64;
    let mut fallback_min = [f64::INFINITY; 3];
    let mut fallback_max = [f64::NEG_INFINITY; 3];

    for fid in face_ids {
        let Some(face) = model.faces.get(fid) else {
            continue;
        };
        let (surface_kind, centroid, area, oriented_normal) =
            match FaceSignature::from_model(model, fid) {
                Ok(sig) => {
                    let oriented = match &face.surface {
                        Surface::Plane { .. } => face.face_normal_at(0.0, 0.0),
                        _ => sig.normal,
                    };
                    (sig.kind, sig.centroid, sig.area, oriented)
                }
                Err(_) => {
                    let kind = surface_kind_of(&face.surface);
                    let centroid = fallback_face_centroid(model, face);
                    let oriented = face.face_normal_at(0.0, 0.0);
                    (kind, centroid, 0.0, oriented)
                }
            };
        sum_area += area.max(0.0);
        for k in 0..3 {
            fallback_min[k] = fallback_min[k].min(centroid[k]);
            fallback_max[k] = fallback_max[k].max(centroid[k]);
        }
        let (unit_axis, raw_radius) = match &face.surface {
            Surface::Plane { .. } | Surface::Nurbs(_) => (None, None),
            Surface::Cylinder { axis, radius, .. } => (
                Some(normalize_or_default(*axis, [0.0, 0.0, 1.0])),
                Some(*radius),
            ),
            Surface::Cone { axis, .. } => {
                (Some(normalize_or_default(*axis, [0.0, 0.0, 1.0])), None)
            }
            Surface::Sphere { radius, .. } => (None, Some(*radius)),
            Surface::Torus {
                axis, major_radius, ..
            } => (
                Some(normalize_or_default(*axis, [0.0, 0.0, 1.0])),
                Some(*major_radius),
            ),
        };
        raw_entries.push(RawFaceEntry {
            fid,
            surface_kind,
            centroid,
            area,
            oriented_normal,
            unit_axis,
            raw_radius,
            same_sense: face.sense,
        });
    }

    if raw_entries.is_empty() {
        return BTreeMap::new();
    }

    let (bmin, bmax, total_area) = match model.mass_properties(solid, 1.0) {
        Ok(mp) if mp.surface_area.is_finite() && mp.surface_area > 0.0 => {
            (mp.bounding_box.0, mp.bounding_box.1, mp.surface_area)
        }
        _ => (fallback_min, fallback_max, sum_area.max(1e-12)),
    };

    let extent = [
        (bmax[0] - bmin[0]).max(1e-12),
        (bmax[1] - bmin[1]).max(1e-12),
        (bmax[2] - bmin[2]).max(1e-12),
    ];
    let diag = norm3(sub3(bmax, bmin)).max(1e-12);

    let mut norm_centroids: Vec<[f64; 3]> = Vec::with_capacity(raw_entries.len());
    for entry in &raw_entries {
        norm_centroids.push([
            ((entry.centroid[0] - bmin[0]) / extent[0]).clamp(0.0, 1.0),
            ((entry.centroid[1] - bmin[1]) / extent[1]).clamp(0.0, 1.0),
            ((entry.centroid[2] - bmin[2]) / extent[2]).clamp(0.0, 1.0),
        ]);
    }

    let ranks = compute_centroid_ranks(&norm_centroids);
    let mut out = BTreeMap::new();
    for (idx, entry) in raw_entries.into_iter().enumerate() {
        let unit_normal = if norm3(entry.oriented_normal) > 1e-6 {
            normalize_or_default(entry.oriented_normal, [0.0, 0.0, 1.0])
        } else if let Some(ax) = entry.unit_axis {
            if entry.same_sense {
                ax
            } else {
                [-ax[0], -ax[1], -ax[2]]
            }
        } else {
            [0.0, 0.0, 1.0]
        };

        out.insert(
            entry.fid,
            AnyCadFaceSignature {
                surface_kind: entry.surface_kind,
                unit_normal,
                unit_axis: entry.unit_axis,
                normalized_centroid: norm_centroids[idx],
                centroid_rank: ranks[idx],
                relative_area: (entry.area.max(0.0) / total_area.max(1e-12)).clamp(0.0, 1.0),
                relative_radius: entry.raw_radius.map(|r| (r.max(0.0)) / diag),
                same_sense: entry.same_sense,
            },
        );
    }
    out
}

/// Rebinds faces from `(old_model, old_solid)` onto `(new_model, new_solid)` using deterministic
/// signature-based optimal assignment with strict normal-orientation consistency checks.
///
/// Candidate pairs with `dot(old_normal, new_normal) <= 0.5` (or inverted axial `same_sense`) are
/// never silently rebound; instead they are rejected and tallied in [`AnyCadRebindReport::flipped_normals`].
#[must_use]
pub fn rebind_external_step_solids(
    old_model: &BrepModel,
    old_solid: SolidId,
    new_model: &BrepModel,
    new_solid: SolidId,
) -> AnyCadRebindReport {
    let old_sigs = extract_solid_face_signatures(old_model, old_solid);
    let new_sigs = extract_solid_face_signatures(new_model, new_solid);
    let total_faces = old_sigs.len();

    let mut old_buckets: BTreeMap<u8, Vec<(FaceId, AnyCadFaceSignature)>> = BTreeMap::new();
    for (fid, sig) in old_sigs {
        old_buckets
            .entry(surface_kind_key(sig.surface_kind))
            .or_default()
            .push((fid, sig));
    }

    let mut new_buckets: BTreeMap<u8, Vec<(FaceId, AnyCadFaceSignature)>> = BTreeMap::new();
    for (fid, sig) in new_sigs {
        new_buckets
            .entry(surface_kind_key(sig.surface_kind))
            .or_default()
            .push((fid, sig));
    }

    let mut rebind_map: BTreeMap<FaceId, FaceId> = BTreeMap::new();
    let mut unmatched: Vec<FaceId> = Vec::new();
    let mut flipped_normals = 0usize;

    for (kind_key, old_list) in old_buckets {
        let new_list = new_buckets.get(&kind_key).map(Vec::as_slice).unwrap_or(&[]);
        if new_list.is_empty() {
            for (old_fid, _) in old_list {
                unmatched.push(old_fid);
            }
            continue;
        }

        let m = old_list.len();
        let n = new_list.len();
        let size = m + n;
        let mut cost = vec![vec![0.0_f64; size]; size];

        for (i, (_, old_sig)) in old_list.iter().enumerate() {
            for (j, (_, new_sig)) in new_list.iter().enumerate() {
                cost[i][j] = signature_match_cost(old_sig, new_sig).unwrap_or(FORBIDDEN_COST);
            }
            for val in cost[i].iter_mut().take(size).skip(n) {
                *val = UNMATCHED_COST;
            }
        }
        for row in cost.iter_mut().take(size).skip(m) {
            for val in row.iter_mut().take(n) {
                *val = UNMATCHED_COST;
            }
        }

        let assignment = solve_hungarian(&cost);
        let mut matched_new = BTreeSet::new();
        let mut unmatched_old_indices = Vec::new();

        for (i, &(old_fid, old_sig)) in old_list.iter().enumerate() {
            let j = assignment[i];
            if j < n {
                let (new_fid, new_sig) = new_list[j];
                if cost[i][j] < UNMATCHED_COST && is_normal_consistent(&old_sig, &new_sig) {
                    rebind_map.insert(old_fid, new_fid);
                    matched_new.insert(j);
                    continue;
                }
            }
            unmatched_old_indices.push(i);
            unmatched.push(old_fid);
        }

        for i in unmatched_old_indices {
            let (_, old_sig) = old_list[i];
            let has_flipped_counterpart = new_list.iter().enumerate().any(|(j, &(_, new_sig))| {
                !matched_new.contains(&j)
                    && !is_normal_consistent(&old_sig, &new_sig)
                    && norm3(sub3(
                        old_sig.normalized_centroid,
                        new_sig.normalized_centroid,
                    )) <= FLIP_CENTROID_PROXIMITY_TOL
            });
            if has_flipped_counterpart {
                flipped_normals += 1;
            }
        }
    }

    unmatched.sort();
    let matched_faces = rebind_map.len();
    AnyCadRebindReport {
        matched_faces,
        total_faces,
        flipped_normals,
        rebind_map,
        unmatched,
    }
}

fn surface_kind_of(surface: &Surface) -> SurfaceKind {
    match surface {
        Surface::Plane { .. } => SurfaceKind::Plane,
        Surface::Cylinder { .. } => SurfaceKind::Cylinder,
        Surface::Cone { .. } => SurfaceKind::Cone,
        Surface::Sphere { .. } => SurfaceKind::Sphere,
        Surface::Torus { .. } => SurfaceKind::Torus,
        Surface::Nurbs(_) => SurfaceKind::Nurbs,
    }
}

fn fallback_face_centroid(model: &BrepModel, face: &cadr::brep::Face) -> [f64; 3] {
    let Ok(ces) = model.loop_coedges(face.outer_loop) else {
        return [0.0, 0.0, 0.0];
    };
    let mut sum = [0.0, 0.0, 0.0];
    let mut count = 0usize;
    for ce_id in ces {
        let Some(ce) = model.coedges.get(ce_id) else {
            continue;
        };
        let Some(edge) = model.edges.get(ce.edge) else {
            continue;
        };
        let vid = if ce.sense { edge.start } else { edge.end };
        if let Some(v) = model.vertices.get(vid) {
            sum[0] += v.point[0];
            sum[1] += v.point[1];
            sum[2] += v.point[2];
            count += 1;
        }
    }
    if count > 0 {
        let inv = 1.0 / (count as f64);
        [sum[0] * inv, sum[1] * inv, sum[2] * inv]
    } else {
        [0.0, 0.0, 0.0]
    }
}

fn collect_solid_faces(model: &BrepModel, solid_id: SolidId) -> Vec<FaceId> {
    let Some(solid) = model.solids.get(solid_id) else {
        return Vec::new();
    };
    let mut set = BTreeSet::new();
    if let Some(shell) = model.shells.get(solid.outer_shell) {
        for &fid in &shell.faces {
            set.insert(fid);
        }
    }
    for &sh_id in &solid.inner_shells {
        if let Some(shell) = model.shells.get(sh_id) {
            for &fid in &shell.faces {
                set.insert(fid);
            }
        }
    }
    set.into_iter().collect()
}

fn compute_centroid_ranks(centroids: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let n = centroids.len();
    let mut ranks = vec![[0.5; 3]; n];
    if n <= 1 {
        return ranks;
    }
    let denom = (n - 1) as f64;
    for axis in 0..3 {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            centroids[a][axis]
                .total_cmp(&centroids[b][axis])
                .then_with(|| a.cmp(&b))
        });

        let mut start = 0usize;
        while start < n {
            let base = centroids[order[start]][axis];
            let mut end = start + 1;
            while end < n && (centroids[order[end]][axis] - base).abs() <= 1e-9 {
                end += 1;
            }
            let avg_rank = 0.5 * ((start + end - 1) as f64) / denom;
            for &idx in &order[start..end] {
                ranks[idx][axis] = avg_rank;
            }
            start = end;
        }
    }
    ranks
}

fn surface_kind_key(kind: SurfaceKind) -> u8 {
    match kind {
        SurfaceKind::Plane => 0,
        SurfaceKind::Cylinder => 1,
        SurfaceKind::Cone => 2,
        SurfaceKind::Sphere => 3,
        SurfaceKind::Torus => 4,
        SurfaceKind::Nurbs => 5,
    }
}

fn is_normal_consistent(old_sig: &AnyCadFaceSignature, new_sig: &AnyCadFaceSignature) -> bool {
    let normal_dot = dot3(old_sig.unit_normal, new_sig.unit_normal);
    if !normal_dot.is_finite() || normal_dot <= NORMAL_CONSISTENCY_DOT_MIN {
        return false;
    }
    if matches!(
        old_sig.surface_kind,
        SurfaceKind::Cylinder | SurfaceKind::Cone | SurfaceKind::Sphere | SurfaceKind::Torus
    ) && old_sig.same_sense != new_sig.same_sense
    {
        return false;
    }
    if let (Some(ax_a), Some(ax_b)) = (old_sig.unit_axis, new_sig.unit_axis)
        && dot3(ax_a, ax_b).abs() <= NORMAL_CONSISTENCY_DOT_MIN
    {
        return false;
    }
    true
}

fn signature_match_cost(
    old_sig: &AnyCadFaceSignature,
    new_sig: &AnyCadFaceSignature,
) -> Option<f64> {
    if !is_normal_consistent(old_sig, new_sig) {
        return None;
    }
    let normal_dot = dot3(old_sig.unit_normal, new_sig.unit_normal).clamp(-1.0, 1.0);
    let centroid_dist = norm3(sub3(
        old_sig.normalized_centroid,
        new_sig.normalized_centroid,
    ));
    let rank_dist = norm3(sub3(old_sig.centroid_rank, new_sig.centroid_rank));
    let normal_err = 1.0 - normal_dot;
    let axis_err = match (old_sig.unit_axis, new_sig.unit_axis) {
        (Some(a), Some(b)) => 1.0 - dot3(a, b).abs().clamp(0.0, 1.0),
        _ => 0.0,
    };
    let area_scale = old_sig.relative_area.max(new_sig.relative_area).max(1.0e-6);
    let area_err = (old_sig.relative_area - new_sig.relative_area).abs() / area_scale;
    let radius_err = match (old_sig.relative_radius, new_sig.relative_radius) {
        (Some(ra), Some(rb)) => (ra - rb).abs() / ra.max(rb).max(1.0e-6),
        _ => 0.0,
    };

    Some(
        4.0 * centroid_dist
            + 1.5 * rank_dist
            + 3.0 * normal_err
            + 2.0 * axis_err
            + 1.5 * area_err
            + 1.5 * radius_err,
    )
}

/// Deterministic `O(n^3)` Kuhn-Munkres (Hungarian) minimum-cost assignment solver.
fn solve_hungarian(cost: &[Vec<f64>]) -> Vec<usize> {
    let n = cost.len();
    if n == 0 {
        return Vec::new();
    }
    let mut u = vec![0.0_f64; n + 1];
    let mut v = vec![0.0_f64; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];

        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    let cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            if !delta.is_finite() || j1 == 0 {
                break;
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }

        while j0 != 0 {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        }
    }

    let mut assignment = vec![0usize; n];
    for j in 1..=n {
        if p[j] != 0 && p[j] <= n {
            assignment[p[j] - 1] = j - 1;
        }
    }
    assignment
}
