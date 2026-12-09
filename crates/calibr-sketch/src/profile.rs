//! Planar half-edge arrangement, loop extraction, and hole-nesting into `cadr::brep::Profile2d`.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{PI, TAU};

use cadr::brep::{BooleanOp, Profile2d, ProfileLoop2d, ProfileSegment2d, boolean_profiles_2d};
use cadr::nurbs::NurbsCurve2d;
use cadr::predicates::{Orientation, orient2d, segments_intersect_2d};

use crate::error::SketchError;
use crate::geometry::{
    DEGEN_LEN_TOL, Sketch2d, SketchSegmentKind, dist2, ellipse_to_nurbs, polygon_boundary_segments,
    slot_boundary_segments,
};
use crate::ids::{ProfileRegionId, SketchSegmentId};

pub(crate) const SNAP_TOL: f64 = 1e-8;
const PARAM_TOL: f64 = 1e-9;
const MIN_FACE_AREA: f64 = 1e-12;

/// Closed 2D profile region extracted from a [`Sketch2d`] and validated for 3D feature generation.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedProfile {
    /// Deterministic persistent region identifier derived from canonical outer-loop segment IDs.
    pub region_id: ProfileRegionId,
    /// Validated `cadr::brep` profile ready for extrusion or revolution.
    pub profile: Profile2d,
    /// Net positive area of the region (`outer_area - sum(hole_areas)`).
    pub area: f64,
}

/// Evaluates an exact 2D planar Boolean operation (`Union`, `Intersection`, or `Difference`)
/// between two coplanar extracted sketch profiles.
pub fn boolean_sketch_profiles(
    lhs: &ExtractedProfile,
    rhs: &ExtractedProfile,
    op: BooleanOp,
) -> Result<Vec<Profile2d>, SketchError> {
    Ok(boolean_profiles_2d(&lhs.profile, &rhs.profile, op)?)
}

/// Extracts `lhs_region` and `rhs_region` from `sketch`, runs [`boolean_profiles_2d`], replaces
/// segments belonging exclusively to those two regions with the resulting `Line`/`Arc`/`Circle`
/// boundary segments, and returns the inserted [`SketchSegmentId`]s.
pub fn apply_profile_boolean_to_sketch(
    sketch: &mut Sketch2d,
    lhs_region: ProfileRegionId,
    rhs_region: ProfileRegionId,
    op: BooleanOp,
) -> Result<Vec<SketchSegmentId>, SketchError> {
    let extracted = extract_profiles_with_sources(sketch)?;
    let (lhs, lhs_sources) = extracted
        .iter()
        .find(|(ep, _)| ep.region_id == lhs_region)
        .ok_or_else(|| SketchError::UnknownEntity(format!("{lhs_region}")))?;
    let (rhs, rhs_sources) = extracted
        .iter()
        .find(|(ep, _)| ep.region_id == rhs_region)
        .ok_or_else(|| SketchError::UnknownEntity(format!("{rhs_region}")))?;

    let results = boolean_profiles_2d(&lhs.profile, &rhs.profile, op)?;

    let mut preserved_sources: BTreeSet<SketchSegmentId> = BTreeSet::new();
    for (ep, sources) in &extracted {
        if ep.region_id != lhs_region && ep.region_id != rhs_region {
            preserved_sources.extend(sources.iter().copied());
        }
    }

    let mut kinds_to_insert = Vec::new();
    for profile in &results {
        for seg in &profile.outer.segments {
            kinds_to_insert.push(profile_segment_to_sketch_kind(seg)?);
        }
        for hole in &profile.holes {
            for seg in &hole.segments {
                kinds_to_insert.push(profile_segment_to_sketch_kind(seg)?);
            }
        }
    }
    for kind in &kinds_to_insert {
        kind.validate()?;
    }

    for &sid in lhs_sources.union(rhs_sources) {
        if !preserved_sources.contains(&sid) && sketch.segments.contains_key(&sid) {
            let _ = sketch.remove_segment(sid)?;
        }
    }

    let mut inserted = Vec::with_capacity(kinds_to_insert.len());
    for kind in kinds_to_insert {
        let id = sketch.add_segment(kind, false, false)?;
        inserted.push(id);
    }
    sketch.mark_dirty();
    Ok(inserted)
}

fn profile_segment_to_sketch_kind(
    seg: &ProfileSegment2d,
) -> Result<SketchSegmentKind, SketchError> {
    match seg {
        ProfileSegment2d::Line { start, end } => Ok(SketchSegmentKind::Line {
            start: *start,
            end: *end,
        }),
        ProfileSegment2d::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => Ok(SketchSegmentKind::Arc {
            center: *center,
            radius: *radius,
            start_angle: *start_angle,
            sweep: *sweep,
        }),
        ProfileSegment2d::Circle { center, radius, .. } => Ok(SketchSegmentKind::Circle {
            center: *center,
            radius: *radius,
        }),
        ProfileSegment2d::Nurbs(nc) => Ok(SketchSegmentKind::Nurbs(nc.clone())),
    }
}

fn persistent_region_id(sorted_source_ids: &[u32], used: &mut BTreeSet<u32>) -> ProfileRegionId {
    const FNV_OFFSET_BASIS: u32 = 0x811c_9dc5;
    const FNV_PRIME: u32 = 0x0100_0193;

    let mut base = FNV_OFFSET_BASIS;
    for &seg_id in sorted_source_ids {
        for byte in seg_id.to_le_bytes() {
            base ^= u32::from(byte);
            base = base.wrapping_mul(FNV_PRIME);
        }
    }

    let mut suffix = 0_u32;
    loop {
        let candidate = if suffix == 0 {
            base
        } else {
            let mut h = base;
            for byte in suffix.to_le_bytes() {
                h ^= u32::from(byte);
                h = h.wrapping_mul(FNV_PRIME);
            }
            h
        };
        if used.insert(candidate) {
            return ProfileRegionId(candidate);
        }
        suffix = suffix.wrapping_add(1);
    }
}

/// Extracts all closed non-construction 2D profile regions (with nested holes) from `sketch`.
///
/// Splits intersecting curves at exact intersection points, prunes dangling tails, traces minimal
/// CCW faces on a deterministic half-edge graph, classifies outer/hole loops by point-in-loop
/// nesting, and returns validated [`ExtractedProfile`] regions ordered deterministically.
pub fn extract_profiles(sketch: &Sketch2d) -> Result<Vec<ExtractedProfile>, SketchError> {
    Ok(extract_profiles_with_sources(sketch)?
        .into_iter()
        .map(|(ep, _)| ep)
        .collect())
}

fn extract_profiles_with_sources(
    sketch: &Sketch2d,
) -> Result<Vec<(ExtractedProfile, BTreeSet<SketchSegmentId>)>, SketchError> {
    let mut active_segs: Vec<(SketchSegmentId, SketchSegmentKind)> = Vec::new();
    let mut max_seg_id: u32 = 0;

    for (&sid, seg) in &sketch.segments {
        max_seg_id = max_seg_id.max(sid.0);
        if seg.is_construction {
            continue;
        }
        seg.kind.validate()?;
        match &seg.kind {
            SketchSegmentKind::Ellipse {
                center,
                major_end,
                minor_radius,
            } => {
                let nc = ellipse_to_nurbs(*center, *major_end, *minor_radius)?;
                active_segs.push((sid, SketchSegmentKind::Nurbs(nc)));
            }
            SketchSegmentKind::Slot {
                center_a,
                center_b,
                radius,
            } => {
                for piece in slot_boundary_segments(*center_a, *center_b, *radius)? {
                    active_segs.push((sid, piece));
                }
            }
            SketchSegmentKind::Polygon {
                center,
                radius,
                sides,
                rotation,
            } => {
                for piece in polygon_boundary_segments(*center, *radius, *sides, *rotation)? {
                    active_segs.push((sid, piece));
                }
            }
            other => {
                active_segs.push((sid, other.clone()));
            }
        }
    }

    if active_segs.is_empty() {
        return Err(SketchError::NoClosedProfile);
    }

    let mut splits: Vec<Vec<f64>> = active_segs
        .iter()
        .map(|(_, kind)| match kind {
            SketchSegmentKind::Circle { .. } => Vec::new(),
            _ => vec![0.0, 1.0],
        })
        .collect();

    let aabbs: Vec<([f64; 2], [f64; 2])> = active_segs
        .iter()
        .map(|(_, kind)| segment_aabb(kind))
        .collect();
    let candidate_pairs = collect_spatial_grid_pairs(&aabbs);
    for (i, j) in candidate_pairs {
        let hits = segment_intersections(&active_segs[i].1, &active_segs[j].1)?;
        for (ta, tb, _) in hits {
            splits[i].push(ta);
            splits[j].push(tb);
        }
    }

    let mut isolated_loops: Vec<Vec<(ProfileSegment2d, SketchSegmentId)>> = Vec::new();
    let mut raw_pieces: Vec<(SketchSegmentId, ProfileSegment2d)> = Vec::new();

    for (idx, (sid, kind)) in active_segs.iter().enumerate() {
        let sid = *sid;
        match kind {
            SketchSegmentKind::Circle { center, radius } => {
                let mut params = dedup_circle_params(&splits[idx], *radius);
                if params.len() <= 1 {
                    isolated_loops.push(vec![(
                        ProfileSegment2d::Circle {
                            center: *center,
                            radius: *radius,
                            ccw: true,
                        },
                        sid,
                    )]);
                } else {
                    params.sort_by(f64::total_cmp);
                    let m = params.len();
                    for k in 0..m {
                        let t0 = params[k];
                        let t1 = if k + 1 < m {
                            params[k + 1]
                        } else {
                            params[0] + 1.0
                        };
                        let start_angle = (t0 * TAU).rem_euclid(TAU);
                        let sweep = (t1 - t0) * TAU;
                        if sweep > DEGEN_LEN_TOL / radius.max(1.0) {
                            raw_pieces.push((
                                sid,
                                ProfileSegment2d::Arc {
                                    center: *center,
                                    radius: *radius,
                                    start_angle,
                                    sweep,
                                },
                            ));
                        }
                    }
                }
            }
            SketchSegmentKind::Line { start, end } => {
                let len = dist2(*start, *end);
                let params = dedup_unit_params(&splits[idx], len);
                for w in params.windows(2) {
                    let p0 = kind.eval(w[0])?;
                    let p1 = kind.eval(w[1])?;
                    if dist2(p0, p1) > SNAP_TOL {
                        raw_pieces.push((sid, ProfileSegment2d::Line { start: p0, end: p1 }));
                    }
                }
            }
            SketchSegmentKind::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                let len = radius * sweep.abs();
                let params = dedup_unit_params(&splits[idx], len);
                for w in params.windows(2) {
                    let sub_sweep = (w[1] - w[0]) * sweep;
                    if (radius * sub_sweep.abs()) > SNAP_TOL {
                        raw_pieces.push((
                            sid,
                            ProfileSegment2d::Arc {
                                center: *center,
                                radius: *radius,
                                start_angle: start_angle + w[0] * sweep,
                                sweep: sub_sweep,
                            },
                        ));
                    }
                }
            }
            SketchSegmentKind::Nurbs(nc) => {
                let len = kind.length()?;
                let params = dedup_unit_params(&splits[idx], len);
                if params.len() == 2 && dist2(kind.start_point()?, kind.end_point()?) <= SNAP_TOL {
                    isolated_loops.push(vec![(ProfileSegment2d::Nurbs(nc.clone()), sid)]);
                } else {
                    for w in params.windows(2) {
                        let sub = slice_nurbs_2d(nc, w[0], w[1])?;
                        if sub.length()? > SNAP_TOL {
                            raw_pieces.push((sid, sub));
                        }
                    }
                }
            }
            SketchSegmentKind::Ellipse { .. }
            | SketchSegmentKind::Slot { .. }
            | SketchSegmentKind::Polygon { .. } => {}
        }
    }

    let mut vertices: Vec<[f64; 2]> = Vec::new();
    let mut vertex_grid = VertexSpatialGrid::new(SNAP_TOL * 4.0);
    let mut undirected_edges: Vec<GraphEdge> = Vec::new();
    let mut edges_by_endpoints: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    let mut dup_sources: BTreeMap<SketchSegmentId, Vec<SketchSegmentId>> = BTreeMap::new();

    for (sid, seg) in raw_pieces {
        let p0 = seg.start_point()?;
        let p1 = seg.end_point()?;
        let pm = seg.eval(mid_param(&seg))?;
        let u = vertex_grid.intern(&mut vertices, p0);
        let v = vertex_grid.intern(&mut vertices, p1);
        if u == v {
            continue;
        }
        let snapped_seg = snap_segment_endpoints(seg, vertices[u], vertices[v]);
        if snapped_seg.length()? <= SNAP_TOL {
            continue;
        }
        let ep_key = if u < v { (u, v) } else { (v, u) };
        let dup_edge = edges_by_endpoints.get(&ep_key).and_then(|idxs| {
            idxs.iter()
                .copied()
                .find(|&ei| dist2(undirected_edges[ei].mid, pm) <= SNAP_TOL)
        });
        if let Some(ei) = dup_edge {
            dup_sources
                .entry(undirected_edges[ei].source_id)
                .or_default()
                .push(sid);
        } else {
            let edge_idx = undirected_edges.len();
            undirected_edges.push(GraphEdge {
                u,
                v,
                mid: pm,
                source_id: sid,
                seg: snapped_seg,
                alive: true,
            });
            edges_by_endpoints.entry(ep_key).or_default().push(edge_idx);
        }
    }

    prune_dangling_tails(vertices.len(), &mut undirected_edges);

    let mut raw_loops = isolated_loops;
    let traced = trace_planar_faces(&vertices, &undirected_edges)?;
    raw_loops.extend(traced);

    let mut next_fresh_id = max_seg_id.saturating_add(1);
    let mut ccw_loops: Vec<(f64, ProfileLoop2d, Vec<u32>, BTreeSet<SketchSegmentId>)> = Vec::new();

    for loop_items in raw_loops {
        let coalesced = coalesce_loop_segments(loop_items)?;
        if coalesced.is_empty() {
            continue;
        }
        let mut outer_source_ids: Vec<u32> = Vec::with_capacity(coalesced.len());
        let mut loop_source_set: BTreeSet<SketchSegmentId> = BTreeSet::new();
        for &(_, sid) in &coalesced {
            outer_source_ids.push(sid.0);
            loop_source_set.insert(sid);
        }
        outer_source_ids.sort_unstable();
        outer_source_ids.dedup();
        let Some(lp) = build_deduped_profile_loop(coalesced, &mut next_fresh_id)? else {
            continue;
        };
        let area = lp.signed_area()?;
        if area > MIN_FACE_AREA {
            ccw_loops.push((area, lp, outer_source_ids, loop_source_set));
        }
    }

    if ccw_loops.is_empty() {
        return Err(SketchError::NoClosedProfile);
    }

    ccw_loops.sort_by(|(a0, l0, _, _), (a1, l1, _, _)| {
        cmp_area_then_start(*a0, &l0.segments[0], *a1, &l1.segments[0])
    });

    let count = ccw_loops.len();
    let mut direct_parent: Vec<Option<usize>> = vec![None; count];
    let mut depth: Vec<usize> = vec![0; count];

    let loop_aabbs: Vec<[f64; 4]> = ccw_loops
        .iter()
        .map(|(_, lp, _, _)| profile_loop_aabb(lp))
        .collect();
    let mut probes: Vec<[f64; 2]> = Vec::with_capacity(count);
    for (_, lp, _, _) in &ccw_loops {
        probes.push(loop_interior_probe(lp)?);
    }

    // Sweep along X: sort candidate parent loops by min_x and query probes by probe.x.
    let mut by_min_x: Vec<usize> = (0..count).collect();
    by_min_x.sort_by(|&a, &b| {
        loop_aabbs[a][0]
            .total_cmp(&loop_aabbs[b][0])
            .then_with(|| a.cmp(&b))
    });
    let mut by_probe_x: Vec<usize> = (0..count).collect();
    by_probe_x.sort_by(|&a, &b| {
        probes[a][0]
            .total_cmp(&probes[b][0])
            .then_with(|| a.cmp(&b))
    });

    // Active set of candidate loops whose X interval overlaps the current probe X,
    // ordered by max_x so expired loops leave in O(log L) amortized time.
    let mut active_by_max_x: BTreeSet<(u64, usize)> = BTreeSet::new();
    let mut insert_cursor = 0usize;

    for i in by_probe_x {
        let probe = probes[i];
        let px = probe[0];
        let py = probe[1];
        if !px.is_finite() || !py.is_finite() {
            continue;
        }

        while insert_cursor < count {
            let j = by_min_x[insert_cursor];
            let min_x = loop_aabbs[j][0];
            let max_x = loop_aabbs[j][2];
            if min_x.is_nan() || max_x.is_nan() {
                insert_cursor += 1;
                continue;
            }
            if min_x > px + SNAP_TOL {
                break;
            }
            if max_x >= px - SNAP_TOL {
                active_by_max_x.insert((f64_order_key(max_x), j));
            }
            insert_cursor += 1;
        }

        while let Some(&(_, j)) = active_by_max_x.first() {
            let max_x = loop_aabbs[j][2];
            if max_x.is_nan() || max_x < px - SNAP_TOL {
                let _ = active_by_max_x.pop_first();
            } else {
                break;
            }
        }

        let area_i = ccw_loops[i].0;
        let mut enclosing_count = 0usize;
        let mut best_parent: Option<usize> = None;

        for &(_, j) in &active_by_max_x {
            if j >= i {
                continue;
            }
            if ccw_loops[j].0 <= area_i + MIN_FACE_AREA {
                continue;
            }
            let b = loop_aabbs[j];
            if py < b[1] - SNAP_TOL || py > b[3] + SNAP_TOL {
                continue;
            }
            if point_in_loop_strict(probe, &ccw_loops[j].1)? {
                enclosing_count += 1;
                best_parent = Some(best_parent.map_or(j, |prev| prev.max(j)));
            }
        }

        depth[i] = enclosing_count;
        direct_parent[i] = best_parent;
    }

    let mut children_holes: BTreeMap<usize, Vec<(ProfileLoop2d, BTreeSet<SketchSegmentId>)>> =
        BTreeMap::new();
    for i in 0..count {
        if !depth[i].is_multiple_of(2)
            && let Some(parent) = direct_parent[i]
        {
            children_holes
                .entry(parent)
                .or_default()
                .push((ccw_loops[i].1.reversed(), ccw_loops[i].3.clone()));
        }
    }

    let mut used_region_ids: BTreeSet<u32> = BTreeSet::new();
    let mut regions: Vec<(ExtractedProfile, BTreeSet<SketchSegmentId>)> = Vec::new();
    for (idx, (outer_area, outer, outer_source_ids, mut region_sources)) in
        ccw_loops.into_iter().enumerate()
    {
        if !depth[idx].is_multiple_of(2) {
            continue;
        }
        let hole_entries = children_holes.remove(&idx).unwrap_or_default();
        let mut holes = Vec::with_capacity(hole_entries.len());
        let mut net_area = outer_area;
        for (hole, hole_sources) in hole_entries {
            net_area += hole.signed_area()?;
            region_sources.extend(hole_sources);
            holes.push(hole);
        }
        if net_area <= MIN_FACE_AREA {
            continue;
        }
        let region_id = persistent_region_id(&outer_source_ids, &mut used_region_ids);
        let profile = Profile2d::new(
            sketch.plane.origin,
            sketch.plane.u_axis,
            sketch.plane.v_axis,
            outer,
            holes,
        )?;
        let base_sources: Vec<SketchSegmentId> = region_sources.iter().copied().collect();
        for sid in base_sources {
            if let Some(extras) = dup_sources.get(&sid) {
                region_sources.extend(extras.iter().copied());
            }
        }
        regions.push((
            ExtractedProfile {
                region_id,
                profile,
                area: net_area,
            },
            region_sources,
        ));
    }

    if regions.is_empty() {
        return Err(SketchError::NoClosedProfile);
    }

    regions.sort_by(|(e0, _), (e1, _)| {
        cmp_area_then_start(
            e0.area,
            &e0.profile.outer.segments[0],
            e1.area,
            &e1.profile.outer.segments[0],
        )
    });

    Ok(regions)
}

#[derive(Debug, Clone)]
struct GraphEdge {
    u: usize,
    v: usize,
    mid: [f64; 2],
    source_id: SketchSegmentId,
    seg: ProfileSegment2d,
    alive: bool,
}

#[derive(Debug, Clone)]
struct HalfEdge {
    origin: usize,
    edge_idx: usize,
    dir: [f64; 2],
    curvature: f64,
    seg: ProfileSegment2d,
    source_id: SketchSegmentId,
}

struct VertexSpatialGrid {
    cell_size: f64,
    cells: BTreeMap<(i64, i64), Vec<usize>>,
}

impl VertexSpatialGrid {
    fn new(cell_size: f64) -> Self {
        Self {
            cell_size: cell_size.max(SNAP_TOL * 2.0),
            cells: BTreeMap::new(),
        }
    }

    #[inline]
    fn cell_coords(&self, pt: [f64; 2]) -> (i64, i64) {
        (
            (pt[0] / self.cell_size).floor() as i64,
            (pt[1] / self.cell_size).floor() as i64,
        )
    }

    fn intern(&mut self, vertices: &mut Vec<[f64; 2]>, pt: [f64; 2]) -> usize {
        let (cx, cy) = self.cell_coords(pt);
        let mut best: Option<usize> = None;
        for dx in -1_i64..=1_i64 {
            for dy in -1_i64..=1_i64 {
                if let Some(bucket) = self.cells.get(&(cx + dx, cy + dy)) {
                    for &idx in bucket {
                        if dist2(vertices[idx], pt) <= SNAP_TOL {
                            best = Some(best.map_or(idx, |prev| prev.min(idx)));
                        }
                    }
                }
            }
        }
        if let Some(idx) = best {
            return idx;
        }
        let idx = vertices.len();
        vertices.push(pt);
        self.cells.entry((cx, cy)).or_default().push(idx);
        idx
    }
}

fn arc_aabb(center: [f64; 2], radius: f64, start_angle: f64, sweep: f64) -> [f64; 4] {
    let (s0, c0) = start_angle.sin_cos();
    let end_angle = start_angle + sweep;
    let (s1, c1) = end_angle.sin_cos();
    let p0 = [center[0] + radius * c0, center[1] + radius * s0];
    let p1 = [center[0] + radius * c1, center[1] + radius * s1];
    let mut min_x = p0[0].min(p1[0]);
    let mut min_y = p0[1].min(p1[1]);
    let mut max_x = p0[0].max(p1[0]);
    let mut max_y = p0[1].max(p1[1]);
    let abs_sw = sweep.abs();
    const CARDINALS: [(f64, f64, f64); 4] = [
        (0.0, 1.0, 0.0),
        (std::f64::consts::FRAC_PI_2, 0.0, 1.0),
        (PI, -1.0, 0.0),
        (1.5 * PI, 0.0, -1.0),
    ];
    for (cardinal, cs, sn) in CARDINALS {
        let delta = if sweep >= 0.0 {
            (cardinal - start_angle).rem_euclid(TAU)
        } else {
            (start_angle - cardinal).rem_euclid(TAU)
        };
        if delta <= abs_sw + 1e-9 {
            let x = center[0] + radius * cs;
            let y = center[1] + radius * sn;
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
    }
    [min_x, min_y, max_x, max_y]
}

fn nurbs_aabb(nc: &NurbsCurve2d) -> [f64; 4] {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &[wx, wy, w] in nc.control_points() {
        if w.is_finite() && w.abs() > 1e-15 {
            let x = wx / w;
            let y = wy / w;
            if x.is_finite() && y.is_finite() {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    if !(min_x.is_finite() && min_y.is_finite() && max_x.is_finite() && max_y.is_finite()) {
        [0.0, 0.0, 0.0, 0.0]
    } else {
        [min_x, min_y, max_x, max_y]
    }
}

fn segment_aabb(kind: &SketchSegmentKind) -> ([f64; 2], [f64; 2]) {
    match kind {
        SketchSegmentKind::Line { start, end } => (
            [start[0].min(end[0]), start[1].min(end[1])],
            [start[0].max(end[0]), start[1].max(end[1])],
        ),
        SketchSegmentKind::Circle { center, radius } => {
            let r = radius.abs();
            (
                [center[0] - r, center[1] - r],
                [center[0] + r, center[1] + r],
            )
        }
        SketchSegmentKind::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => {
            let b = arc_aabb(*center, *radius, *start_angle, *sweep);
            ([b[0], b[1]], [b[2], b[3]])
        }
        SketchSegmentKind::Nurbs(nc) => {
            let b = nurbs_aabb(nc);
            ([b[0], b[1]], [b[2], b[3]])
        }
        SketchSegmentKind::Ellipse {
            center,
            major_end,
            minor_radius,
        } => {
            let r = dist2(*center, *major_end).max(minor_radius.abs());
            (
                [center[0] - r, center[1] - r],
                [center[0] + r, center[1] + r],
            )
        }
        SketchSegmentKind::Slot {
            center_a,
            center_b,
            radius,
        } => {
            let r = radius.abs();
            (
                [
                    center_a[0].min(center_b[0]) - r,
                    center_a[1].min(center_b[1]) - r,
                ],
                [
                    center_a[0].max(center_b[0]) + r,
                    center_a[1].max(center_b[1]) + r,
                ],
            )
        }
        SketchSegmentKind::Polygon { center, radius, .. } => {
            let r = radius.abs();
            (
                [center[0] - r, center[1] - r],
                [center[0] + r, center[1] + r],
            )
        }
    }
}

#[inline]
fn f64_order_key(v: f64) -> u64 {
    if v.is_nan() {
        return u64::MAX;
    }
    let normalized = if v == 0.0 { 0.0 } else { v };
    let bits = normalized.to_bits();
    if (bits >> 63) != 0 {
        !bits
    } else {
        bits ^ (1_u64 << 63)
    }
}

fn profile_segment_aabb(seg: &ProfileSegment2d) -> [f64; 4] {
    match seg {
        ProfileSegment2d::Line { start, end } => [
            start[0].min(end[0]),
            start[1].min(end[1]),
            start[0].max(end[0]),
            start[1].max(end[1]),
        ],
        ProfileSegment2d::Circle { center, radius, .. } => {
            let r = radius.abs();
            [center[0] - r, center[1] - r, center[0] + r, center[1] + r]
        }
        ProfileSegment2d::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => arc_aabb(*center, *radius, *start_angle, *sweep),
        ProfileSegment2d::Nurbs(nc) => nurbs_aabb(nc),
    }
}

fn profile_loop_aabb(lp: &ProfileLoop2d) -> [f64; 4] {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for seg in &lp.segments {
        let b = profile_segment_aabb(seg);
        min_x = min_x.min(b[0]);
        min_y = min_y.min(b[1]);
        max_x = max_x.max(b[2]);
        max_y = max_y.max(b[3]);
    }
    if !(min_x.is_finite() && min_y.is_finite() && max_x.is_finite() && max_y.is_finite()) {
        [0.0, 0.0, 0.0, 0.0]
    } else {
        [min_x, min_y, max_x, max_y]
    }
}

#[inline]
fn aabb_overlaps_2d(a: ([f64; 2], [f64; 2]), b: ([f64; 2], [f64; 2]), pad: f64) -> bool {
    a.0[0] <= b.1[0] + pad
        && b.0[0] <= a.1[0] + pad
        && a.0[1] <= b.1[1] + pad
        && b.0[1] <= a.1[1] + pad
}

fn collect_spatial_grid_pairs(aabbs: &[([f64; 2], [f64; 2])]) -> BTreeSet<(usize, usize)> {
    let n = aabbs.len();
    let mut pairs = BTreeSet::new();
    if n < 2 {
        return pairs;
    }

    let pad = SNAP_TOL * 4.0;
    let mut sum_ext = 0.0_f64;
    for &(mn, mx) in aabbs {
        let ext = (mx[0] - mn[0]).max(mx[1] - mn[1]);
        if ext.is_finite() && ext > 0.0 {
            sum_ext += ext;
        }
    }
    let cell_size = ((sum_ext / (n as f64)) * 2.0).clamp(SNAP_TOL * 1000.0, 1e6);

    let mut grid: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
    let mut overflow: Vec<usize> = Vec::new();

    for (idx, &(mn, mx)) in aabbs.iter().enumerate() {
        let x0 = ((mn[0] - pad) / cell_size).floor() as i64;
        let x1 = ((mx[0] + pad) / cell_size).floor() as i64;
        let y0 = ((mn[1] - pad) / cell_size).floor() as i64;
        let y1 = ((mx[1] + pad) / cell_size).floor() as i64;
        let span_x = x1.saturating_sub(x0).saturating_add(1);
        let span_y = y1.saturating_sub(y0).saturating_add(1);
        if span_x <= 0 || span_y <= 0 || span_x > 64 || span_y > 64 || span_x * span_y > 512 {
            overflow.push(idx);
            continue;
        }
        for cx in x0..=x1 {
            for cy in y0..=y1 {
                grid.entry((cx, cy)).or_default().push(idx);
            }
        }
    }

    for bucket in grid.values() {
        let m = bucket.len();
        for a in 0..m {
            let i = bucket[a];
            for &j in &bucket[(a + 1)..] {
                if aabb_overlaps_2d(aabbs[i], aabbs[j], pad) {
                    let pair = if i < j { (i, j) } else { (j, i) };
                    pairs.insert(pair);
                }
            }
        }
    }

    for &ov in &overflow {
        for other in 0..n {
            if other == ov {
                continue;
            }
            if aabb_overlaps_2d(aabbs[ov], aabbs[other], pad) {
                let pair = if ov < other { (ov, other) } else { (other, ov) };
                pairs.insert(pair);
            }
        }
    }

    pairs
}

fn snap_segment_endpoints(seg: ProfileSegment2d, p0: [f64; 2], p1: [f64; 2]) -> ProfileSegment2d {
    match seg {
        ProfileSegment2d::Line { .. } => ProfileSegment2d::Line { start: p0, end: p1 },
        other => other,
    }
}

fn mid_param(seg: &ProfileSegment2d) -> f64 {
    let (t0, t1) = seg.domain();
    0.5 * (t0 + t1)
}

fn prune_dangling_tails(num_verts: usize, edges: &mut [GraphEdge]) {
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); num_verts];
    for (ei, edge) in edges.iter().enumerate() {
        if edge.alive {
            adj[edge.u].insert(ei);
            adj[edge.v].insert(ei);
        }
    }

    let mut leaves: BTreeSet<usize> = BTreeSet::new();
    for (v, inc) in adj.iter().enumerate() {
        if inc.len() == 1 {
            leaves.insert(v);
        }
    }

    while let Some(v) = leaves.pop_first() {
        if adj[v].len() != 1 {
            continue;
        }
        let Some(ei) = adj[v].iter().next().copied() else {
            continue;
        };
        adj[v].remove(&ei);
        edges[ei].alive = false;
        let w = if edges[ei].u == v {
            edges[ei].v
        } else {
            edges[ei].u
        };
        adj[w].remove(&ei);
        if adj[w].len() == 1 {
            leaves.insert(w);
        }
    }
}

fn trace_planar_faces(
    vertices: &[[f64; 2]],
    edges: &[GraphEdge],
) -> Result<Vec<Vec<(ProfileSegment2d, SketchSegmentId)>>, SketchError> {
    let mut half_edges = Vec::new();
    for (ei, edge) in edges.iter().enumerate() {
        if !edge.alive {
            continue;
        }
        let (dir_fwd, curv_fwd) = outgoing_tangent_and_curvature(&edge.seg, true)?;
        let rev_seg = edge.seg.reversed();
        let (dir_rev, curv_rev) = outgoing_tangent_and_curvature(&rev_seg, true)?;
        half_edges.push(HalfEdge {
            origin: edge.u,
            edge_idx: ei,
            dir: dir_fwd,
            curvature: curv_fwd,
            seg: edge.seg.clone(),
            source_id: edge.source_id,
        });
        half_edges.push(HalfEdge {
            origin: edge.v,
            edge_idx: ei,
            dir: dir_rev,
            curvature: curv_rev,
            seg: rev_seg,
            source_id: edge.source_id,
        });
    }

    let num_he = half_edges.len();
    if num_he == 0 {
        return Ok(Vec::new());
    }

    let mut outgoing: Vec<Vec<usize>> = vec![Vec::new(); vertices.len()];
    for (hi, he) in half_edges.iter().enumerate() {
        outgoing[he.origin].push(hi);
    }

    let mut sort_err: Option<SketchError> = None;
    for fan in &mut outgoing {
        fan.sort_by(|&a, &b| {
            cmp_half_edges_ccw(&half_edges[a], &half_edges[b], a, b, &mut sort_err)
        });
        if let Some(err) = sort_err.take() {
            return Err(err);
        }
    }

    let mut pos_in_fan = vec![0usize; num_he];
    for fan in &outgoing {
        for (pos, &hi) in fan.iter().enumerate() {
            pos_in_fan[hi] = pos;
        }
    }

    let mut visited = vec![false; num_he];
    let mut loops = Vec::new();

    for start_he in 0..num_he {
        if visited[start_he] {
            continue;
        }
        let mut cycle = Vec::new();
        let mut cur = start_he;
        let mut closed = false;

        for _ in 0..=num_he {
            if visited[cur] {
                break;
            }
            visited[cur] = true;
            cycle.push(cur);

            let twin = cur ^ 1;
            let dest_v = half_edges[twin].origin;
            let fan = &outgoing[dest_v];
            if fan.is_empty() {
                break;
            }
            let pos = pos_in_fan[twin];
            let next_he = fan[(pos + fan.len() - 1) % fan.len()];
            if next_he == start_he {
                closed = true;
                break;
            }
            cur = next_he;
        }

        if !closed || cycle.is_empty() {
            continue;
        }

        // Skip cycles traversing both directions of the same bridge edge.
        let mut edge_counts: BTreeMap<usize, usize> = BTreeMap::new();
        for &hi in &cycle {
            *edge_counts.entry(half_edges[hi].edge_idx).or_insert(0) += 1;
        }
        if edge_counts.values().any(|&c| c > 1) {
            continue;
        }

        let seg_items: Vec<(ProfileSegment2d, SketchSegmentId)> = cycle
            .into_iter()
            .map(|hi| (half_edges[hi].seg.clone(), half_edges[hi].source_id))
            .collect();
        loops.push(seg_items);
    }

    Ok(loops)
}

fn outgoing_tangent_and_curvature(
    seg: &ProfileSegment2d,
    at_start: bool,
) -> Result<([f64; 2], f64), SketchError> {
    let (t0, t1) = seg.domain();
    let t = if at_start { t0 } else { t1 };
    let d = seg.derivative(t)?;
    let len = d[0].hypot(d[1]);
    if !len.is_finite() || len <= DEGEN_LEN_TOL {
        return Err(SketchError::DegenerateGeometry(
            "half-edge has zero tangent length".to_string(),
        ));
    }
    let dir = [d[0] / len, d[1] / len];
    let curvature = match seg {
        ProfileSegment2d::Line { .. } => 0.0,
        ProfileSegment2d::Arc { radius, sweep, .. } => {
            if *sweep >= 0.0 {
                1.0 / *radius
            } else {
                -1.0 / *radius
            }
        }
        ProfileSegment2d::Circle { radius, ccw, .. } => {
            if *ccw {
                1.0 / *radius
            } else {
                -1.0 / *radius
            }
        }
        ProfileSegment2d::Nurbs(_) => 0.0,
    };
    Ok((dir, curvature))
}

#[inline]
fn is_upper_half_plane(dir: [f64; 2], curvature: f64) -> bool {
    if dir[1] > 0.0 {
        true
    } else if dir[1] < 0.0 {
        false
    } else if dir[0] > 0.0 {
        curvature >= 0.0
    } else {
        curvature < 0.0
    }
}

fn cmp_half_edges_ccw(
    a: &HalfEdge,
    b: &HalfEdge,
    ia: usize,
    ib: usize,
    err_out: &mut Option<SketchError>,
) -> Ordering {
    let up_a = is_upper_half_plane(a.dir, a.curvature);
    let up_b = is_upper_half_plane(b.dir, b.curvature);
    match (up_a, up_b) {
        (true, false) => return Ordering::Less,
        (false, true) => return Ordering::Greater,
        _ => {}
    }

    match orient2d([0.0, 0.0], a.dir, b.dir) {
        Ok(Orientation::Positive) => Ordering::Less,
        Ok(Orientation::Negative) => Ordering::Greater,
        Ok(Orientation::Zero) => a
            .curvature
            .total_cmp(&b.curvature)
            .then_with(|| ia.cmp(&ib)),
        Err(e) => {
            if err_out.is_none() {
                *err_out = Some(SketchError::Predicate(e));
            }
            ia.cmp(&ib)
        }
    }
}

fn coalesce_loop_segments(
    mut items: Vec<(ProfileSegment2d, SketchSegmentId)>,
) -> Result<Vec<(ProfileSegment2d, SketchSegmentId)>, SketchError> {
    loop {
        let mut merged = false;
        if items.len() < 2 {
            break;
        }
        let n = items.len();
        for i in 0..n {
            let next = (i + 1) % n;
            if items[i].1 == items[next].1
                && let Some(combined) = try_merge_pair(&items[i].0, &items[next].0)?
            {
                if next == 0 {
                    items[0].0 = combined;
                    items.pop();
                } else {
                    items[i].0 = combined;
                    items.remove(next);
                }
                merged = true;
                break;
            }
        }
        if !merged {
            break;
        }
    }
    Ok(items)
}

fn try_merge_pair(
    a: &ProfileSegment2d,
    b: &ProfileSegment2d,
) -> Result<Option<ProfileSegment2d>, SketchError> {
    match (a, b) {
        (
            ProfileSegment2d::Line { start: a0, end: a1 },
            ProfileSegment2d::Line { start: b0, end: b1 },
        ) => {
            if dist2(*a1, *b0) > SNAP_TOL {
                return Ok(None);
            }
            let da = [a1[0] - a0[0], a1[1] - a0[1]];
            let db = [b1[0] - b0[0], b1[1] - b0[1]];
            let la = da[0].hypot(da[1]);
            let lb = db[0].hypot(db[1]);
            if la <= DEGEN_LEN_TOL || lb <= DEGEN_LEN_TOL {
                return Ok(None);
            }
            let cross = (da[0] * db[1] - da[1] * db[0]).abs();
            let dot = da[0] * db[0] + da[1] * db[1];
            if cross <= 1e-8 * la * lb && dot > 0.0 {
                return Ok(Some(ProfileSegment2d::Line {
                    start: *a0,
                    end: *b1,
                }));
            }
            Ok(None)
        }
        (
            ProfileSegment2d::Arc {
                center: c1,
                radius: r1,
                start_angle: a1,
                sweep: s1,
            },
            ProfileSegment2d::Arc {
                center: c2,
                radius: r2,
                start_angle: a2,
                sweep: s2,
            },
        ) => {
            if dist2(*c1, *c2) > SNAP_TOL || (r1 - r2).abs() > SNAP_TOL || s1 * s2 <= 0.0 {
                return Ok(None);
            }
            let end1 = *a1 + *s1;
            let ang_diff = (end1 - *a2).rem_euclid(TAU);
            if ang_diff.min(TAU - ang_diff) > 1e-7 {
                return Ok(None);
            }
            let total_sweep = *s1 + *s2;
            if total_sweep.abs() > TAU + 1e-9 {
                return Ok(None);
            }
            if (total_sweep.abs() - TAU).abs() <= 1e-9 {
                return Ok(Some(ProfileSegment2d::Circle {
                    center: *c1,
                    radius: *r1,
                    ccw: *s1 > 0.0,
                }));
            }
            Ok(Some(ProfileSegment2d::Arc {
                center: *c1,
                radius: *r1,
                start_angle: *a1,
                sweep: total_sweep,
            }))
        }
        _ => Ok(None),
    }
}

fn build_deduped_profile_loop(
    items: Vec<(ProfileSegment2d, SketchSegmentId)>,
    next_fresh_id: &mut u32,
) -> Result<Option<ProfileLoop2d>, SketchError> {
    let mut segments = Vec::with_capacity(items.len());
    let mut segment_ids = Vec::with_capacity(items.len());
    let mut used = BTreeSet::new();

    for (seg, sid) in items {
        let id = if used.insert(sid.0) {
            sid.0
        } else {
            while !used.insert(*next_fresh_id) {
                *next_fresh_id = next_fresh_id.checked_add(1).ok_or_else(|| {
                    SketchError::InvalidOperation("profile segment ID overflow".to_string())
                })?;
            }
            let assigned = *next_fresh_id;
            *next_fresh_id = next_fresh_id.saturating_add(1);
            assigned
        };
        segments.push(seg);
        segment_ids.push(id);
    }

    match ProfileLoop2d::new(segments, segment_ids) {
        Ok(lp) => Ok(Some(lp)),
        Err(_) => Ok(None),
    }
}

fn loop_interior_probe(lp: &ProfileLoop2d) -> Result<[f64; 2], SketchError> {
    if let [ProfileSegment2d::Circle { center, .. }] = lp.segments.as_slice() {
        return Ok(*center);
    }
    let seg = &lp.segments[0];
    let (t0, t1) = seg.domain();
    let tm = 0.5 * (t0 + t1);
    let mid = seg.eval(tm)?;
    let d = seg.derivative(tm)?;
    let len = d[0].hypot(d[1]);
    if len <= DEGEN_LEN_TOL {
        return Ok(mid);
    }
    // Slight inward step along left-hand normal for CCW loop to stay off shared boundaries.
    let area = lp.signed_area()?;
    let side = if area >= 0.0 { 1.0 } else { -1.0 };
    let n = [-side * d[1] / len, side * d[0] / len];
    let base_eps = (area.abs().sqrt() * 1e-4).clamp(1e-7, 1e-3);
    for scale in [1.0, 0.1, 0.01] {
        let eps = base_eps * scale;
        let candidate = [mid[0] + eps * n[0], mid[1] + eps * n[1]];
        if point_in_loop_strict(candidate, lp)? {
            return Ok(candidate);
        }
    }
    Ok(mid)
}

fn point_in_loop_strict(pt: [f64; 2], lp: &ProfileLoop2d) -> Result<bool, SketchError> {
    if let [ProfileSegment2d::Circle { center, radius, .. }] = lp.segments.as_slice() {
        return Ok(dist2(pt, *center) < *radius - SNAP_TOL);
    }

    let mut wn = 0_isize;
    for seg in &lp.segments {
        let pts = sample_loop_chords(seg)?;
        for pair in pts.windows(2) {
            let a = pair[0];
            let b = pair[1];
            if point_to_segment_dist(pt, a, b) <= SNAP_TOL {
                return Ok(false);
            }
            if a[1] <= pt[1] {
                if b[1] > pt[1] && orient2d(a, b, pt)? == Orientation::Positive {
                    wn += 1;
                }
            } else if b[1] <= pt[1] && orient2d(a, b, pt)? == Orientation::Negative {
                wn -= 1;
            }
        }
    }
    Ok(wn != 0)
}

fn sample_loop_chords(seg: &ProfileSegment2d) -> Result<Vec<[f64; 2]>, SketchError> {
    let n = match seg {
        ProfileSegment2d::Line { .. } => 1,
        ProfileSegment2d::Arc { sweep, .. } => {
            ((sweep.abs() / (PI / 16.0)).ceil() as usize).clamp(8, 64)
        }
        ProfileSegment2d::Circle { .. } => 64,
        ProfileSegment2d::Nurbs(_) => 32,
    };
    let (t0, t1) = seg.domain();
    let mut pts = Vec::with_capacity(n + 1);
    for k in 0..=n {
        let u = t0 + (t1 - t0) * ((k as f64) / (n as f64));
        pts.push(seg.eval(u)?);
    }
    Ok(pts)
}

#[inline]
fn point_to_segment_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    if len2 <= 0.0 {
        return dist2(p, a);
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0);
    dist2(p, [a[0] + t * dx, a[1] + t * dy])
}

fn cmp_area_then_start(a0: f64, s0: &ProfileSegment2d, a1: f64, s1: &ProfileSegment2d) -> Ordering {
    a1.total_cmp(&a0).then_with(|| {
        let p0 = s0.start_point().unwrap_or([0.0, 0.0]);
        let p1 = s1.start_point().unwrap_or([0.0, 0.0]);
        p0[0]
            .total_cmp(&p1[0])
            .then_with(|| p0[1].total_cmp(&p1[1]))
    })
}

pub(crate) fn dedup_sorted_params(sorted: Vec<f64>, tol: f64) -> Vec<f64> {
    let mut out: Vec<f64> = Vec::with_capacity(sorted.len());
    for t in sorted {
        if let Some(&last) = out.last()
            && (t - last).abs() <= tol
        {
            continue;
        }
        out.push(t);
    }
    out
}

fn dedup_unit_params(raw: &[f64], len: f64) -> Vec<f64> {
    let tol = (SNAP_TOL / len.max(1.0)).max(PARAM_TOL);
    let mut sorted = Vec::with_capacity(raw.len() + 2);
    sorted.push(0.0);
    sorted.push(1.0);
    for &t in raw {
        if t.is_finite() {
            sorted.push(t.clamp(0.0, 1.0));
        }
    }
    sorted.sort_by(f64::total_cmp);
    let mut out = dedup_sorted_params(sorted, tol);
    if let Some(last) = out.last_mut()
        && (*last - 1.0).abs() <= tol
    {
        *last = 1.0;
    }
    out
}

pub(crate) fn dedup_circle_params(raw: &[f64], radius: f64) -> Vec<f64> {
    let tol = (SNAP_TOL / (TAU * radius).max(1.0)).max(PARAM_TOL);
    let mut sorted: Vec<f64> = raw
        .iter()
        .filter(|t| t.is_finite())
        .map(|&t| t.rem_euclid(1.0))
        .collect();
    sorted.sort_by(f64::total_cmp);
    let mut out = dedup_sorted_params(sorted, tol);
    if out.len() >= 2
        && let (Some(&first), Some(&last)) = (out.first(), out.last())
        && (1.0 - last + first) <= tol
    {
        out.pop();
    }
    out
}

fn slice_nurbs_2d(
    nc: &NurbsCurve2d,
    t0_norm: f64,
    t1_norm: f64,
) -> Result<ProfileSegment2d, SketchError> {
    let (d0, d1) = nc.domain();
    let u0 = (d0 + t0_norm * (d1 - d0)).clamp(d0, d1);
    let u1 = (d0 + t1_norm * (d1 - d0)).clamp(d0, d1);
    let tol = PARAM_TOL * (d1 - d0).max(1.0);
    let mut piece = nc.clone();
    if u0 > d0 + tol {
        let (_, right) = piece
            .split(u0)
            .map_err(|e| SketchError::DegenerateGeometry(e.to_string()))?;
        piece = right;
    }
    let (pd0, pd1) = piece.domain();
    if u1 < pd1 - tol && u1 > pd0 + tol {
        let (left, _) = piece
            .split(u1)
            .map_err(|e| SketchError::DegenerateGeometry(e.to_string()))?;
        piece = left;
    }
    Ok(ProfileSegment2d::Nurbs(piece))
}

/// Computes exact intersection parameters `(ta, tb, point)` in `[0.0, 1.0]` for any two segments.
pub(crate) fn segment_intersections(
    a: &SketchSegmentKind,
    b: &SketchSegmentKind,
) -> Result<Vec<(f64, f64, [f64; 2])>, SketchError> {
    match (a, b) {
        (
            SketchSegmentKind::Line { start: a0, end: a1 },
            SketchSegmentKind::Line { start: b0, end: b1 },
        ) => intersect_line_line(*a0, *a1, *b0, *b1),
        (
            SketchSegmentKind::Line { start: a0, end: a1 },
            SketchSegmentKind::Arc {
                center,
                radius,
                start_angle,
                sweep,
            },
        ) => Ok(intersect_line_circle_or_arc(
            *a0,
            *a1,
            *center,
            *radius,
            Some((*start_angle, *sweep)),
        )),
        (
            SketchSegmentKind::Arc {
                center,
                radius,
                start_angle,
                sweep,
            },
            SketchSegmentKind::Line { start: b0, end: b1 },
        ) => Ok(intersect_line_circle_or_arc(
            *b0,
            *b1,
            *center,
            *radius,
            Some((*start_angle, *sweep)),
        )
        .into_iter()
        .map(|(tb, ta, pt)| (ta, tb, pt))
        .collect()),
        (
            SketchSegmentKind::Line { start: a0, end: a1 },
            SketchSegmentKind::Circle { center, radius },
        ) => Ok(intersect_line_circle_or_arc(
            *a0, *a1, *center, *radius, None,
        )),
        (
            SketchSegmentKind::Circle { center, radius },
            SketchSegmentKind::Line { start: b0, end: b1 },
        ) => Ok(
            intersect_line_circle_or_arc(*b0, *b1, *center, *radius, None)
                .into_iter()
                .map(|(tb, ta, pt)| (ta, tb, pt))
                .collect(),
        ),
        (ca, cb) => {
            if let (Some(arc_a), Some(arc_b)) = (as_circle_arc(ca), as_circle_arc(cb)) {
                return Ok(intersect_circle_circle(arc_a, arc_b));
            }
            intersect_sampled_curves(a, b)
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct CircleArcSpec {
    center: [f64; 2],
    radius: f64,
    arc: Option<(f64, f64)>,
}

fn as_circle_arc(kind: &SketchSegmentKind) -> Option<CircleArcSpec> {
    match kind {
        SketchSegmentKind::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => Some(CircleArcSpec {
            center: *center,
            radius: *radius,
            arc: Some((*start_angle, *sweep)),
        }),
        SketchSegmentKind::Circle { center, radius } => Some(CircleArcSpec {
            center: *center,
            radius: *radius,
            arc: None,
        }),
        _ => None,
    }
}

fn intersect_line_line(
    a0: [f64; 2],
    a1: [f64; 2],
    b0: [f64; 2],
    b1: [f64; 2],
) -> Result<Vec<(f64, f64, [f64; 2])>, SketchError> {
    let dax = a1[0] - a0[0];
    let day = a1[1] - a0[1];
    let dbx = b1[0] - b0[0];
    let dby = b1[1] - b0[1];
    let la = dax.hypot(day);
    let lb = dbx.hypot(dby);
    if la <= DEGEN_LEN_TOL || lb <= DEGEN_LEN_TOL {
        return Ok(Vec::new());
    }
    let denom = dax * dby - day * dbx;
    let mut hits = Vec::new();

    if denom.abs() > 1e-12 * la * lb {
        let rx = b0[0] - a0[0];
        let ry = b0[1] - a0[1];
        let ta = (rx * dby - ry * dbx) / denom;
        let tb = (rx * day - ry * dax) / denom;
        let eps_a = SNAP_TOL / la;
        let eps_b = SNAP_TOL / lb;
        let exact = segments_intersect_2d(a0, a1, b0, b1)?;
        if exact || (ta >= -eps_a && ta <= 1.0 + eps_a && tb >= -eps_b && tb <= 1.0 + eps_b) {
            let tac = ta.clamp(0.0, 1.0);
            let tbc = tb.clamp(0.0, 1.0);
            let pt = [a0[0] + tac * dax, a0[1] + tac * day];
            let pt_b = [b0[0] + tbc * dbx, b0[1] + tbc * dby];
            if dist2(pt, pt_b) <= SNAP_TOL * 4.0 {
                hits.push((tac, tbc, pt));
            }
        }
        return Ok(hits);
    }

    // Collinear overlap or endpoint touch: split at overlapping endpoints.
    let check_pt_on_seg = |pt: [f64; 2], p0: [f64; 2], p1: [f64; 2], len: f64| -> Option<f64> {
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let t = ((pt[0] - p0[0]) * dx + (pt[1] - p0[1]) * dy) / (len * len);
        let eps = SNAP_TOL / len;
        if t < -eps || t > 1.0 + eps {
            return None;
        }
        let tc = t.clamp(0.0, 1.0);
        let proj = [p0[0] + tc * dx, p0[1] + tc * dy];
        (dist2(pt, proj) <= SNAP_TOL).then_some(tc)
    };

    if let Some(ta) = check_pt_on_seg(b0, a0, a1, la) {
        hits.push((ta, 0.0, b0));
    }
    if let Some(ta) = check_pt_on_seg(b1, a0, a1, la) {
        hits.push((ta, 1.0, b1));
    }
    if let Some(tb) = check_pt_on_seg(a0, b0, b1, lb) {
        hits.push((0.0, tb, a0));
    }
    if let Some(tb) = check_pt_on_seg(a1, b0, b1, lb) {
        hits.push((1.0, tb, a1));
    }
    Ok(hits)
}

fn intersect_line_circle_or_arc(
    a0: [f64; 2],
    a1: [f64; 2],
    center: [f64; 2],
    radius: f64,
    arc: Option<(f64, f64)>,
) -> Vec<(f64, f64, [f64; 2])> {
    let dx = a1[0] - a0[0];
    let dy = a1[1] - a0[1];
    let dd = dx * dx + dy * dy;
    let len = dd.sqrt();
    if len <= DEGEN_LEN_TOL {
        return Vec::new();
    }
    let mx = a0[0] - center[0];
    let my = a0[1] - center[1];
    let b_half = mx * dx + my * dy;
    let c = mx * mx + my * my - radius * radius;
    let disc = b_half * b_half - dd * c;
    let tol_disc = 2.0 * SNAP_TOL * dd * radius.max(1.0);
    if disc < -tol_disc {
        return Vec::new();
    }
    let sd = disc.max(0.0).sqrt();
    let eps_t = SNAP_TOL / len;
    let roots = if sd <= SNAP_TOL * len {
        vec![-b_half / dd]
    } else {
        vec![(-b_half - sd) / dd, (-b_half + sd) / dd]
    };

    let mut out = Vec::new();
    for t in roots {
        if t >= -eps_t && t <= 1.0 + eps_t {
            let tc = t.clamp(0.0, 1.0);
            let pt = [a0[0] + tc * dx, a0[1] + tc * dy];
            if let Some(tb) = point_on_circle_arc_param(pt, center, radius, arc) {
                out.push((tc, tb, pt));
            }
        }
    }
    out
}

fn intersect_circle_circle(a: CircleArcSpec, b: CircleArcSpec) -> Vec<(f64, f64, [f64; 2])> {
    let d = dist2(a.center, b.center);
    let mut out = Vec::new();

    if d <= SNAP_TOL {
        if (a.radius - b.radius).abs() <= SNAP_TOL {
            let eval_spec = |spec: CircleArcSpec, t: f64| -> [f64; 2] {
                let ang = match spec.arc {
                    Some((s, sw)) => s + t * sw,
                    None => t * TAU,
                };
                let (sn, cs) = ang.sin_cos();
                [
                    spec.center[0] + spec.radius * cs,
                    spec.center[1] + spec.radius * sn,
                ]
            };
            if a.arc.is_some() {
                for ta in [0.0, 1.0] {
                    let pt = eval_spec(a, ta);
                    if let Some(tb) = point_on_circle_arc_param(pt, b.center, b.radius, b.arc) {
                        out.push((ta, tb, pt));
                    }
                }
            }
            if b.arc.is_some() {
                for tb in [0.0, 1.0] {
                    let pt = eval_spec(b, tb);
                    if let Some(ta) = point_on_circle_arc_param(pt, a.center, a.radius, a.arc) {
                        out.push((ta, tb, pt));
                    }
                }
            }
        }
        return out;
    }

    if d > a.radius + b.radius + SNAP_TOL || d < (a.radius - b.radius).abs() - SNAP_TOL {
        return out;
    }

    let ux = (b.center[0] - a.center[0]) / d;
    let uy = (b.center[1] - a.center[1]) / d;
    let x = ((d * d + a.radius * a.radius - b.radius * b.radius) / (2.0 * d))
        .clamp(-a.radius, a.radius);
    let h = (a.radius * a.radius - x * x).max(0.0).sqrt();
    let signs: &[f64] = if h <= SNAP_TOL { &[0.0] } else { &[-1.0, 1.0] };

    for &sign in signs {
        let pt = [
            a.center[0] + x * ux - sign * h * uy,
            a.center[1] + x * uy + sign * h * ux,
        ];
        if let (Some(ta), Some(tb)) = (
            point_on_circle_arc_param(pt, a.center, a.radius, a.arc),
            point_on_circle_arc_param(pt, b.center, b.radius, b.arc),
        ) {
            out.push((ta, tb, pt));
        }
    }
    out
}

pub(crate) fn point_on_circle_arc_param(
    pt: [f64; 2],
    center: [f64; 2],
    radius: f64,
    arc: Option<(f64, f64)>,
) -> Option<f64> {
    let ang = (pt[1] - center[1]).atan2(pt[0] - center[0]);
    let Some((start_angle, sweep)) = arc else {
        return Some(ang.rem_euclid(TAU) / TAU);
    };
    let eps_ang = SNAP_TOL / radius.max(1.0);
    let abs_sw = sweep.abs();
    let delta = if sweep >= 0.0 {
        (ang - start_angle).rem_euclid(TAU)
    } else {
        (start_angle - ang).rem_euclid(TAU)
    };
    if delta <= abs_sw + eps_ang {
        Some((delta / abs_sw).clamp(0.0, 1.0))
    } else if TAU - delta <= eps_ang {
        Some(0.0)
    } else {
        None
    }
}

fn intersect_sampled_curves(
    a: &SketchSegmentKind,
    b: &SketchSegmentKind,
) -> Result<Vec<(f64, f64, [f64; 2])>, SketchError> {
    const N: usize = 32;
    let mut pts_a = Vec::with_capacity(N + 1);
    let mut pts_b = Vec::with_capacity(N + 1);
    for k in 0..=N {
        let t = (k as f64) / (N as f64);
        pts_a.push(a.eval(t)?);
        pts_b.push(b.eval(t)?);
    }

    let mut out = Vec::new();
    for ia in 0..N {
        for ib in 0..N {
            if segments_intersect_2d(pts_a[ia], pts_a[ia + 1], pts_b[ib], pts_b[ib + 1])? {
                let ta0 = (ia as f64) / (N as f64);
                let ta1 = ((ia + 1) as f64) / (N as f64);
                let tb0 = (ib as f64) / (N as f64);
                let tb1 = ((ib + 1) as f64) / (N as f64);
                let (ta, tb, pt) = refine_pair_intersection(a, b, (ta0, ta1), (tb0, tb1))?;
                if dist2(a.eval(ta)?, b.eval(tb)?) <= SNAP_TOL * 100.0 {
                    out.push((ta, tb, pt));
                }
            }
        }
    }
    Ok(out)
}

fn refine_pair_intersection(
    a: &SketchSegmentKind,
    b: &SketchSegmentKind,
    range_a: (f64, f64),
    range_b: (f64, f64),
) -> Result<(f64, f64, [f64; 2]), SketchError> {
    let mut ta = 0.5 * (range_a.0 + range_a.1);
    let mut tb = 0.5 * (range_b.0 + range_b.1);
    let mut ha = 0.5 * (range_a.1 - range_a.0);
    let mut hb = 0.5 * (range_b.1 - range_b.0);

    for _ in 0..12 {
        let mut best = (ta, tb, dist2(a.eval(ta)?, b.eval(tb)?));
        for da in [-0.5, 0.0, 0.5] {
            for db in [-0.5, 0.0, 0.5] {
                let cand_a = (ta + da * ha).clamp(range_a.0, range_a.1);
                let cand_b = (tb + db * hb).clamp(range_b.0, range_b.1);
                let d = dist2(a.eval(cand_a)?, b.eval(cand_b)?);
                if d < best.2 {
                    best = (cand_a, cand_b, d);
                }
            }
        }
        ta = best.0;
        tb = best.1;
        ha *= 0.5;
        hb *= 0.5;
    }
    let pt = a.eval(ta)?;
    Ok((ta, tb, pt))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use cadr::brep::{BooleanOp, BrepModel, ExtrudeConfig, OriginFeature, extrude_profile};

    use super::{apply_profile_boolean_to_sketch, boolean_sketch_profiles, extract_profiles};
    use crate::error::SketchError;
    use crate::geometry::Sketch2d;

    #[test]
    fn extract_profiles_hole_and_t_junction_with_dangling_tails_and_extrude()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut sk = Sketch2d::xy();
        // Outer rectangle [0, 10] x [0, 6].
        sk.add_line([0.0, 0.0], [10.0, 0.0], false, false)?;
        sk.add_line([10.0, 0.0], [10.0, 6.0], false, false)?;
        sk.add_line([10.0, 6.0], [0.0, 6.0], false, false)?;
        sk.add_line([0.0, 6.0], [0.0, 0.0], false, false)?;
        // Circular hole inside the first rectangle.
        sk.add_circle([5.0, 3.0], 1.2, false, false)?;
        // Dangling T-junction tail sticking down from the bottom edge (must split + prune).
        sk.add_line([5.0, 0.0], [5.0, -2.5], false, false)?;
        // Second rectangle forming a T-junction at [10, 4] along [10, 0]..[10, 6], plus tail.
        sk.add_line([10.0, 0.0], [15.0, 0.0], false, false)?;
        sk.add_line([15.0, 0.0], [15.0, 4.0], false, false)?;
        sk.add_line([15.0, 4.0], [10.0, 4.0], false, false)?;
        sk.add_line([15.0, 4.0], [18.0, 4.0], false, false)?;
        // Construction line ignored by extraction.
        sk.add_line([-1.0, 3.0], [16.0, 3.0], true, true)?;

        let regions = extract_profiles(&sk)?;
        assert_eq!(regions.len(), 2);

        let expected_area_0 = 60.0 - PI * 1.2 * 1.2;
        let expected_area_1 = 20.0;
        assert!((regions[0].area - expected_area_0).abs() < 1e-9);
        assert!((regions[1].area - expected_area_1).abs() < 1e-9);
        assert_eq!(regions[0].profile.holes.len(), 1);
        assert!(regions[1].profile.holes.is_empty());

        let mut model = BrepModel::new();
        let depth = 3.0;
        let (solid0, _) = extrude_profile(
            &mut model,
            &regions[0].profile,
            ExtrudeConfig::new(depth, false, OriginFeature::new(1, 0)),
        )?;
        let topo0 = model.check_manifold_and_euler(solid0)?;
        assert_eq!(topo0.genus, 1);
        let props0 = model.mass_properties(solid0, 1.0)?;
        assert!((props0.volume - expected_area_0 * depth).abs() < 1e-9);

        let (solid1, _) = extrude_profile(
            &mut model,
            &regions[1].profile,
            ExtrudeConfig::new(depth, false, OriginFeature::new(2, 0)),
        )?;
        let topo1 = model.check_manifold_and_euler(solid1)?;
        assert_eq!(topo1.genus, 0);
        let props1 = model.mass_properties(solid1, 1.0)?;
        assert!((props1.volume - expected_area_1 * depth).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn open_sketch_returns_no_closed_profile() -> Result<(), SketchError> {
        let mut sk = Sketch2d::xy();
        sk.add_line([0.0, 0.0], [5.0, 0.0], false, false)?;
        sk.add_line([5.0, 0.0], [5.0, 4.0], false, false)?;
        let res = extract_profiles(&sk);
        assert!(matches!(res, Err(SketchError::NoClosedProfile)));
        Ok(())
    }

    #[test]
    fn extract_profiles_ellipse_slot_polygon_exact_area_and_winding()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::f64::consts::TAU;

        // 1. Rotated ellipse: area = pi * a * b.
        let a = 4.0_f64;
        let b = 2.25_f64;
        let rot = 0.6_f64;
        let (sr, cr) = rot.sin_cos();
        let center = [2.0, -1.0];
        let major_end = [center[0] + a * cr, center[1] + a * sr];
        let mut sk_ell = Sketch2d::xy();
        sk_ell.add_ellipse(center, major_end, b, false, false)?;
        let ell_regions = extract_profiles(&sk_ell)?;
        assert_eq!(ell_regions.len(), 1);
        let expected_ell = PI * a * b;
        assert!(ell_regions[0].profile.outer.signed_area()? > 0.0);
        assert!((ell_regions[0].area - expected_ell).abs() < 1e-6);

        let mut model = BrepModel::new();
        let depth = 2.5;
        let (solid_ell, _) = extrude_profile(
            &mut model,
            &ell_regions[0].profile,
            ExtrudeConfig::new(depth, false, OriginFeature::new(10, 0)),
        )?;
        assert_eq!(model.check_manifold_and_euler(solid_ell)?.genus, 0);
        let props_ell = model.mass_properties(solid_ell, 1.0)?;
        assert!((props_ell.volume - expected_ell * depth).abs() < 1e-6);

        // 2. Angled straight obround slot: area = 2 * L * r + pi * r^2.
        let ca = [1.0_f64, 2.0_f64];
        let cb = [7.0_f64, 5.0_f64];
        let r = 1.4_f64;
        let l_slot = (cb[0] - ca[0]).hypot(cb[1] - ca[1]);
        let mut sk_slot = Sketch2d::xy();
        sk_slot.add_slot(ca, cb, r, false, false)?;
        let slot_regions = extract_profiles(&sk_slot)?;
        assert_eq!(slot_regions.len(), 1);
        assert_eq!(slot_regions[0].profile.outer.segments.len(), 4);
        let expected_slot = 2.0 * l_slot * r + PI * r * r;
        assert!(slot_regions[0].profile.outer.signed_area()? > 0.0);
        assert!((slot_regions[0].area - expected_slot).abs() < 1e-6);

        let (solid_slot, _) = extrude_profile(
            &mut model,
            &slot_regions[0].profile,
            ExtrudeConfig::new(depth, false, OriginFeature::new(11, 0)),
        )?;
        assert_eq!(model.check_manifold_and_euler(solid_slot)?.genus, 0);
        let props_slot = model.mass_properties(solid_slot, 1.0)?;
        assert!((props_slot.volume - expected_slot * depth).abs() < 1e-6);

        // 3. Regular polygons (pentagon & hexagon): area = 0.5 * n * R^2 * sin(2*pi/n).
        for sides in [5_u32, 6_u32] {
            let radius = 3.5_f64;
            let mut sk_poly = Sketch2d::xy();
            sk_poly.add_polygon([-1.5, 2.5], radius, sides, 0.35, false, false)?;
            let poly_regions = extract_profiles(&sk_poly)?;
            assert_eq!(poly_regions.len(), 1);
            assert_eq!(poly_regions[0].profile.outer.segments.len(), sides as usize);
            let n = sides as f64;
            let expected_poly = 0.5 * n * radius * radius * (TAU / n).sin();
            assert!(poly_regions[0].profile.outer.signed_area()? > 0.0);
            assert!((poly_regions[0].area - expected_poly).abs() < 1e-6);
        }

        // 4. Nested hole: rotated ellipse inside a regular hexagon.
        let hex_r = 10.0_f64;
        let mut sk_nested = Sketch2d::xy();
        sk_nested.add_polygon([0.0, 0.0], hex_r, 6, 0.2, false, false)?;
        sk_nested.add_ellipse([0.0, 0.0], [3.0, 0.0], 1.5, false, false)?;
        let nested_regions = extract_profiles(&sk_nested)?;
        assert_eq!(nested_regions.len(), 1);
        assert_eq!(nested_regions[0].profile.holes.len(), 1);
        assert!(nested_regions[0].profile.holes[0].signed_area()? < 0.0);
        let expected_nested = 0.5 * 6.0 * hex_r * hex_r * (TAU / 6.0).sin() - PI * 3.0 * 1.5;
        assert!((nested_regions[0].area - expected_nested).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn extract_profiles_dense_grid_scales_with_spatial_hash()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut sk = Sketch2d::xy();
        let grid_n = 12usize;
        // 13 horizontal + 13 vertical lines spanning [0, 12] x [0, 12] -> 144 unit cells.
        for i in 0..=grid_n {
            let v = i as f64;
            sk.add_line([0.0, v], [grid_n as f64, v], false, false)?;
            sk.add_line([v, 0.0], [v, grid_n as f64], false, false)?;
        }
        let regions = extract_profiles(&sk)?;
        assert_eq!(regions.len(), grid_n * grid_n);
        let total_area: f64 = regions.iter().map(|r| r.area).sum();
        assert!((total_area - (grid_n * grid_n) as f64).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn extract_profiles_1000_disjoint_and_nested_loops_aabb_indexed()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut sk = Sketch2d::xy();
        let cols = 40usize;
        let rows = 20usize;
        let outer_count = cols * rows; // 800 outer rectangles
        let nested_count = 200usize; // 200 nested hole rectangles -> 1,000 loops total
        let spacing = 10.0_f64;

        let mut add_rect = |x0: f64, y0: f64, w: f64, h: f64| -> Result<(), SketchError> {
            sk.add_line([x0, y0], [x0 + w, y0], false, false)?;
            sk.add_line([x0 + w, y0], [x0 + w, y0 + h], false, false)?;
            sk.add_line([x0 + w, y0 + h], [x0, y0 + h], false, false)?;
            sk.add_line([x0, y0 + h], [x0, y0], false, false)?;
            Ok(())
        };

        for idx in 0..outer_count {
            let col = idx % cols;
            let row = idx / cols;
            let x0 = (col as f64) * spacing;
            let y0 = (row as f64) * spacing;
            add_rect(x0, y0, 6.0, 6.0)?;
            if idx < nested_count {
                add_rect(x0 + 1.5, y0 + 1.5, 3.0, 3.0)?;
            }
        }

        let t0 = std::time::Instant::now();
        let regions = extract_profiles(&sk)?;
        let elapsed = t0.elapsed();

        assert_eq!(regions.len(), outer_count);
        let total_holes: usize = regions.iter().map(|r| r.profile.holes.len()).sum();
        assert_eq!(total_holes, nested_count);
        let with_hole_count = regions
            .iter()
            .filter(|r| r.profile.holes.len() == 1)
            .count();
        assert_eq!(with_hole_count, nested_count);
        let without_hole_count = regions
            .iter()
            .filter(|r| r.profile.holes.is_empty())
            .count();
        assert_eq!(without_hole_count, outer_count - nested_count);

        let total_area: f64 = regions.iter().map(|r| r.area).sum();
        let expected_area =
            ((outer_count - nested_count) as f64) * 36.0 + (nested_count as f64) * 27.0;
        assert!((total_area - expected_area).abs() < 1e-6);
        assert!(
            elapsed.as_secs_f64() < 10.0,
            "1,000-loop AABB-indexed nesting took too long: {elapsed:?}"
        );
        Ok(())
    }

    #[test]
    fn persistent_region_id_survives_adding_and_editing_inner_hole()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut sk = Sketch2d::xy();
        // Primary 10 x 10 mm square (area 100).
        sk.add_line([0.0, 0.0], [10.0, 0.0], false, false)?;
        sk.add_line([10.0, 0.0], [10.0, 10.0], false, false)?;
        sk.add_line([10.0, 10.0], [0.0, 10.0], false, false)?;
        sk.add_line([0.0, 10.0], [0.0, 0.0], false, false)?;
        // Secondary disjoint 8 x 8 mm square (area 64) to verify invariance even across sort-order changes.
        sk.add_line([20.0, 0.0], [28.0, 0.0], false, false)?;
        sk.add_line([28.0, 0.0], [28.0, 8.0], false, false)?;
        sk.add_line([28.0, 8.0], [20.0, 8.0], false, false)?;
        sk.add_line([20.0, 8.0], [20.0, 0.0], false, false)?;

        let before = extract_profiles(&sk)?;
        assert_eq!(before.len(), 2);
        let square_id_before = before[0].region_id;
        let second_id_before = before[1].region_id;
        assert_ne!(square_id_before, second_id_before);

        // Add large inner circular hole (r = 4 -> area ~50.27), dropping net area below 64 so sort order flips.
        let hole_id = sk.add_circle([5.0, 5.0], 4.0, false, false)?;
        let with_hole = extract_profiles(&sk)?;
        assert_eq!(with_hole.len(), 2);
        let square_with_hole = with_hole
            .iter()
            .find(|r| r.profile.holes.len() == 1)
            .ok_or("expected square profile with 1 hole")?;
        assert_eq!(square_with_hole.region_id, square_id_before);
        let second_after = with_hole
            .iter()
            .find(|r| r.profile.holes.is_empty())
            .ok_or("expected second square profile without holes")?;
        assert_eq!(second_after.region_id, second_id_before);

        // Modifying the inner hole radius also preserves the outer square's ProfileRegionId.
        sk.set_segment_kind(
            hole_id,
            crate::geometry::SketchSegmentKind::Circle {
                center: [5.0, 5.0],
                radius: 1.5,
            },
        )?;
        let modified = extract_profiles(&sk)?;
        let square_modified = modified
            .iter()
            .find(|r| r.profile.holes.len() == 1)
            .ok_or("expected square profile after hole edit")?;
        assert_eq!(square_modified.region_id, square_id_before);
        Ok(())
    }

    #[test]
    fn boolean_sketch_profiles_overlapping_squares_yield_exact_areas()
    -> Result<(), Box<dyn std::error::Error>> {
        let add_square =
            |sk: &mut Sketch2d, x0: f64, y0: f64, side: f64| -> Result<(), SketchError> {
                sk.add_line([x0, y0], [x0 + side, y0], false, false)?;
                sk.add_line([x0 + side, y0], [x0 + side, y0 + side], false, false)?;
                sk.add_line([x0 + side, y0 + side], [x0, y0 + side], false, false)?;
                sk.add_line([x0, y0 + side], [x0, y0], false, false)?;
                Ok(())
            };

        let mut sk_lhs = Sketch2d::xy();
        add_square(&mut sk_lhs, 0.0, 0.0, 20.0)?;
        let lhs = &extract_profiles(&sk_lhs)?[0];

        let mut sk_rhs = Sketch2d::xy();
        add_square(&mut sk_rhs, 10.0, 0.0, 20.0)?;
        let rhs = &extract_profiles(&sk_rhs)?[0];

        let total_area =
            |profiles: &[cadr::brep::Profile2d]| -> Result<f64, Box<dyn std::error::Error>> {
                let mut sum = 0.0_f64;
                for p in profiles {
                    let mut a = p.outer.signed_area()?;
                    for h in &p.holes {
                        a += h.signed_area()?;
                    }
                    sum += a;
                }
                Ok(sum)
            };

        let inter = boolean_sketch_profiles(lhs, rhs, BooleanOp::Intersection)?;
        assert_eq!(inter.len(), 1);
        assert!((total_area(&inter)? - 200.0).abs() < 1e-6);

        let union = boolean_sketch_profiles(lhs, rhs, BooleanOp::Union)?;
        assert_eq!(union.len(), 1);
        assert!((total_area(&union)? - 600.0).abs() < 1e-6);

        let diff = boolean_sketch_profiles(lhs, rhs, BooleanOp::Difference)?;
        assert_eq!(diff.len(), 1);
        assert!((total_area(&diff)? - 200.0).abs() < 1e-6);

        // Single-sketch boolean roundtrip: two edge-touching 20x20 squares merge to 800 mm^2.
        let mut sk_single = Sketch2d::xy();
        add_square(&mut sk_single, 0.0, 0.0, 20.0)?;
        add_square(&mut sk_single, 20.0, 0.0, 20.0)?;
        let regs = extract_profiles(&sk_single)?;
        assert_eq!(regs.len(), 2);
        let inserted = apply_profile_boolean_to_sketch(
            &mut sk_single,
            regs[0].region_id,
            regs[1].region_id,
            BooleanOp::Union,
        )?;
        assert_eq!(inserted.len(), 4);
        let merged = extract_profiles(&sk_single)?;
        assert_eq!(merged.len(), 1);
        assert!((merged[0].area - 800.0).abs() < 1e-6);
        Ok(())
    }
}
