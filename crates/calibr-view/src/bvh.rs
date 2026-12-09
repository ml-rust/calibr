//! Scene picking over B-Rep triangles, edges, and vertices for ray picking and box selection.
//!
//! Triangles are indexed by [`cadr::brep::TriangleBvh`]; B-Rep edge segments and vertices,
//! which are picked by ray distance rather than ray intersection, use a 12-bin SAH BVH here.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{
    BvhAabb, BvhTriangleHit, EdgeId, FaceId, ParallelTest, RayCull, RayOptions, TriangleBvh,
    VertexId,
};
use calibr_model::BodyId;

use crate::camera::{
    OrbitCamera, add3, cross3, dot3, is_finite3, norm3, normalize_or, scale3, sub3,
};
use crate::scene::CadScene;

const SAH_BINS: usize = 12;
const LEAF_MAX_PRIMS: usize = 4;
const LEAF_FORCE_SPLIT_LIMIT: usize = 16;
/// Barycentric slack accepted outside triangle edges by every scene ray query.
const TRI_BARY_EPS: f64 = 1e-9;
/// Two-sided ray-triangle test with `1e-9` edge slack and an absolute `1e-14` parallel cutoff.
const TRI_RAY_OPTIONS: RayOptions = RayOptions {
    cull: RayCull::None,
    bary_eps: TRI_BARY_EPS,
    parallel: ParallelTest::Absolute(1e-14),
};

/// Sub-element topological entity kind returned by [`SceneBvh::pick_ray`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PickEntity {
    /// Topological vertex hit (highest selection priority).
    Vertex(VertexId),
    /// Topological edge hit (higher priority than faces).
    Edge(EdgeId),
    /// Topological face hit.
    Face(FaceId),
}

impl PickEntity {
    #[inline]
    const fn priority_rank(self) -> u8 {
        match self {
            Self::Vertex(_) => 0,
            Self::Edge(_) => 1,
            Self::Face(_) => 2,
        }
    }
}

/// Ray-pick intersection hit returned in priority and depth order for "Select Other" cycling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PickHit {
    /// Owning scene body identifier.
    pub body_id: BodyId,
    /// Picked topological vertex, edge, or face.
    pub entity: PickEntity,
    /// Closest 3D world-space hit position.
    pub point: [f64; 3],
    /// Geometric face normal (or radial/view normal for edges and vertices) in 3D world space.
    pub normal: [f64; 3],
    /// Smooth shading normal interpolated from triangle corner normals (equals `normal` for edges and vertices).
    pub shading_normal: [f64; 3],
    /// Ray parameter distance from ray origin.
    pub distance: f64,
}

/// Closest surface triangle intersection returned by [`SceneBvh::closest_hit`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayHit {
    /// Owning scene body identifier.
    pub body_id: BodyId,
    /// Owning topological face identifier.
    pub face_id: FaceId,
    /// Ray parameter distance from ray origin along the input ray direction.
    pub t: f64,
    /// World-space intersection point (`origin + dir * t`).
    pub point: [f64; 3],
    /// Unit geometric triangle normal oriented to oppose the incoming ray.
    pub geometric_normal: [f64; 3],
    /// Unit smooth shading normal interpolated from triangle corner normals, oriented to oppose the incoming ray.
    pub shading_normal: [f64; 3],
    /// `true` when the ray strikes the outward front face (`dot(dir, tri.normal) < 0.0`).
    pub front_face: bool,
}

/// Triangle primitive stored in [`SceneBvh`] with geometric and per-corner shading normals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BvhTriangle {
    /// Owning scene body identifier.
    pub body_id: BodyId,
    /// Owning topological face identifier.
    pub face_id: FaceId,
    /// World-space triangle corner positions `[p0, p1, p2]`.
    pub v: [[f64; 3]; 3],
    /// Geometric unit triangle normal.
    pub normal: [f64; 3],
    /// Per-corner shading normals `[n0, n1, n2]` from tessellation (falling back to `[normal; 3]`).
    pub corner_normals: [[f64; 3]; 3],
}

#[derive(Debug, Clone, Copy)]
enum FeatureKind {
    EdgeSegment {
        body_id: BodyId,
        edge_id: EdgeId,
        a: [f64; 3],
        b: [f64; 3],
    },
    Vertex {
        body_id: BodyId,
        vertex_id: VertexId,
        pos: [f64; 3],
    },
}

/// Edge segment or vertex primitive stored in the feature BVH.
#[derive(Debug, Clone, Copy)]
struct FeaturePrim {
    aabb: BvhAabb,
    centroid: [f64; 3],
    kind: FeatureKind,
}

#[derive(Debug, Clone, Copy)]
struct BvhNode {
    aabb: BvhAabb,
    first_or_left: u32,
    right_or_count: u32,
    is_leaf: bool,
}

#[derive(Debug, Clone)]
struct BodyPickData {
    vertices: Vec<[f64; 3]>,
    edges: Vec<([f64; 3], [f64; 3])>,
    triangles: Vec<[[f64; 3]; 3]>,
}

/// Exact `f64` picking structure over all visible scene triangles, B-Rep edges, and vertices.
#[derive(Debug, Clone)]
pub struct SceneBvh {
    /// Triangle BVH; its triangle indices address `triangles`.
    triangle_bvh: TriangleBvh,
    triangles: Vec<BvhTriangle>,
    /// Flat-array SAH BVH over `features`.
    nodes: Vec<BvhNode>,
    features: Vec<FeaturePrim>,
    body_data: BTreeMap<BodyId, BodyPickData>,
}

impl SceneBvh {
    /// Builds an exact `f64` picking structure across all visible bodies in `scene`.
    pub fn build(scene: &CadScene) -> Self {
        let mut triangles = Vec::new();
        let mut features = Vec::new();
        let mut body_data = BTreeMap::new();

        for (&body_id, body) in &scene.bodies {
            if !body.visible {
                continue;
            }

            let mut tris_for_box = Vec::with_capacity(body.mesh.welded_triangles.len());
            for (tri_idx, &[ia, ib, ic]) in body.mesh.welded_triangles.iter().enumerate() {
                let (Some(&p0), Some(&p1), Some(&p2), Some(&face_id)) = (
                    body.mesh.welded_positions.get(ia),
                    body.mesh.welded_positions.get(ib),
                    body.mesh.welded_positions.get(ic),
                    body.mesh.triangle_faces.get(tri_idx),
                ) else {
                    continue;
                };
                if !is_finite3(p0) || !is_finite3(p1) || !is_finite3(p2) {
                    continue;
                }
                tris_for_box.push([p0, p1, p2]);

                let geo_normal = normalize_or(cross3(sub3(p1, p0), sub3(p2, p0)), [0.0, 0.0, 1.0]);
                let corner_normals = body
                    .mesh
                    .face_normals
                    .get(tri_idx)
                    .copied()
                    .unwrap_or([geo_normal; 3]);
                triangles.push(BvhTriangle {
                    body_id,
                    face_id,
                    v: [p0, p1, p2],
                    normal: geo_normal,
                    corner_normals,
                });
            }

            let mut edges_for_box = Vec::new();
            for edge in &body.mesh.edges {
                for pair in edge.vertex_indices.windows(2) {
                    let (Some(&a), Some(&b)) = (
                        pair.first()
                            .and_then(|&i| body.mesh.welded_positions.get(i)),
                        pair.get(1).and_then(|&i| body.mesh.welded_positions.get(i)),
                    ) else {
                        continue;
                    };
                    if !is_finite3(a) || !is_finite3(b) {
                        continue;
                    }
                    edges_for_box.push((a, b));
                    features.push(FeaturePrim {
                        aabb: BvhAabb::from_points(&[a, b]),
                        centroid: scale3(add3(a, b), 0.5),
                        kind: FeatureKind::EdgeSegment {
                            body_id,
                            edge_id: edge.edge,
                            a,
                            b,
                        },
                    });
                }
            }

            for (&vertex_id, &v_idx) in &body.mesh.vertices {
                let Some(&pos) = body.mesh.welded_positions.get(v_idx) else {
                    continue;
                };
                if !is_finite3(pos) {
                    continue;
                }
                features.push(FeaturePrim {
                    aabb: BvhAabb::from_point(pos),
                    centroid: pos,
                    kind: FeatureKind::Vertex {
                        body_id,
                        vertex_id,
                        pos,
                    },
                });
            }

            body_data.insert(
                body_id,
                BodyPickData {
                    vertices: body.mesh.welded_positions.clone(),
                    edges: edges_for_box,
                    triangles: tris_for_box,
                },
            );
        }

        let tri_coords: Vec<[[f64; 3]; 3]> = triangles.iter().map(|t| t.v).collect();
        let triangle_bvh = TriangleBvh::build(&tri_coords);

        let feature_count = features.len();
        let mut nodes = Vec::with_capacity(feature_count.saturating_mul(2));
        if feature_count > 0 {
            build_recursive(&mut features, 0, feature_count, &mut nodes);
        }

        Self {
            triangle_bvh,
            triangles,
            nodes,
            features,
            body_data,
        }
    }

    /// Returns the total number of primitives (triangles, edge segments, and vertices) indexed.
    #[inline]
    pub fn primitive_count(&self) -> usize {
        self.triangles.len() + self.features.len()
    }

    /// Finds the closest surface triangle intersection along ray `(origin, dir)` within
    /// `[t_min, t_max)`.
    ///
    /// Hits before the ray origin (`t < 0`) are ignored. Equal-`t` hits resolve to the triangle
    /// built first (lowest body, then tessellation order). [`BvhTriangle::corner_normals`] are
    /// interpolated barycentrically for a smooth `shading_normal`.
    pub fn closest_hit(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        t_min: f64,
        t_max: f64,
    ) -> Option<RayHit> {
        if !valid_ray_query(origin, dir, t_min, t_max) {
            return None;
        }
        let hit = self.triangle_bvh.ray_intersect_filtered(
            origin,
            dir,
            t_min.max(0.0),
            t_max,
            TRI_RAY_OPTIONS,
            |_| true,
        )?;
        // The interval is half-open: a hit exactly at `t_max` is excluded.
        if hit.t >= t_max {
            return None;
        }
        let tri = self.triangles.get(hit.triangle_index)?;
        let t = hit.t;
        let [u, v_bary] = hit.barycentric;
        let point = add3(origin, scale3(dir, t));
        let raw_shading = interpolate_shading_normal(tri, u, v_bary);
        let front_face = dot3(dir, tri.normal) < 0.0;
        let geometric_normal = if front_face {
            tri.normal
        } else {
            scale3(tri.normal, -1.0)
        };
        let shading_normal = if front_face {
            raw_shading
        } else {
            scale3(raw_shading, -1.0)
        };
        Some(RayHit {
            body_id: tri.body_id,
            face_id: tri.face_id,
            t,
            point,
            geometric_normal,
            shading_normal,
            front_face,
        })
    }

    /// Returns `true` if any surface triangle intersects ray `(origin, dir)` within the closed
    /// interval `[t_min, t_max]`.
    ///
    /// Hits before the ray origin (`t < 0`) are ignored. Unlike [`Self::closest_hit`], whose
    /// interval is half-open, a hit exactly at `t_max` counts. Stops at the first hit found.
    /// Used for shadow and ambient-occlusion queries.
    pub fn any_hit(&self, origin: [f64; 3], dir: [f64; 3], t_min: f64, t_max: f64) -> bool {
        valid_ray_query(origin, dir, t_min, t_max)
            && self.triangle_bvh.ray_occluded(
                origin,
                dir,
                t_min.max(0.0),
                t_max,
                TRI_RAY_OPTIONS,
                |_| true,
            )
    }

    /// Finds the closest surface point on any visible scene triangle to `point`.
    ///
    /// Returns `(body_id, closest_point, distance)`. Equal-distance ties resolve to the triangle
    /// built first (lowest body, then tessellation order).
    pub fn closest_point(&self, point: [f64; 3]) -> Option<(BodyId, [f64; 3], f64)> {
        let closest = self.triangle_bvh.point_distance_sq(point)?;
        let tri = self.triangles.get(closest.triangle_index)?;
        Some((tri.body_id, closest.point, closest.distance_sq.sqrt()))
    }

    /// Casts a ray `(origin, dir)` and returns all hits sorted for "Select Other" cycling,
    /// prioritizing `Vertex > Edge > Face` within screen tolerance `(edge_tol, vertex_tol)`.
    pub fn pick_ray(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        edge_tol: f64,
        vertex_tol: f64,
    ) -> Vec<PickHit> {
        if !is_finite3(origin) || !is_finite3(dir) {
            return Vec::new();
        }
        let d_len = norm3(dir);
        if !d_len.is_finite() || d_len <= 1e-12 {
            return Vec::new();
        }
        let unit_dir = scale3(dir, 1.0 / d_len);
        let edge_tol = if edge_tol.is_finite() && edge_tol > 0.0 {
            edge_tol
        } else {
            0.0
        };
        let vertex_tol = if vertex_tol.is_finite() && vertex_tol > 0.0 {
            vertex_tol
        } else {
            0.0
        };
        let pad = edge_tol.max(vertex_tol);

        let mut raw_hits = Vec::new();
        self.face_pick_hits(origin, unit_dir, pad, &mut raw_hits);
        self.feature_pick_hits(origin, unit_dir, edge_tol, vertex_tol, &mut raw_hits);
        dedup_and_sort_hits(raw_hits, pad.max(1e-5))
    }

    /// Appends every face hit along the ray with `t >= 0` to `out`, in ascending triangle order.
    fn face_pick_hits(
        &self,
        origin: [f64; 3],
        unit_dir: [f64; 3],
        pad: f64,
        out: &mut Vec<(PickHit, f64)>,
    ) {
        let hits = self.triangle_bvh.ray_intersect_all(
            origin,
            unit_dir,
            0.0,
            f64::INFINITY,
            TRI_BARY_EPS,
            pad.max(TRI_BARY_EPS),
        );
        out.extend(
            hits.iter()
                .filter(|hit| hit.t.is_finite())
                .filter_map(|hit| self.face_pick_hit(origin, unit_dir, hit)),
        );
    }

    fn face_pick_hit(
        &self,
        origin: [f64; 3],
        unit_dir: [f64; 3],
        hit: &BvhTriangleHit,
    ) -> Option<(PickHit, f64)> {
        let tri = self.triangles.get(hit.triangle_index)?;
        let [u, v_bary] = hit.barycentric;
        let pick = PickHit {
            body_id: tri.body_id,
            entity: PickEntity::Face(tri.face_id),
            point: add3(origin, scale3(unit_dir, hit.t)),
            normal: tri.normal,
            shading_normal: interpolate_shading_normal(tri, u, v_bary),
            distance: hit.t,
        };
        Some((pick, 0.0))
    }

    /// Appends edge and vertex hits within `edge_tol` / `vertex_tol` of the ray to `out`.
    fn feature_pick_hits(
        &self,
        origin: [f64; 3],
        unit_dir: [f64; 3],
        edge_tol: f64,
        vertex_tol: f64,
        out: &mut Vec<(PickHit, f64)>,
    ) {
        if self.nodes.is_empty() {
            return;
        }
        let pad = edge_tol.max(vertex_tol);
        let inv_dir = [1.0 / unit_dir[0], 1.0 / unit_dir[1], 1.0 / unit_dir[2]];
        let mut stack = Vec::with_capacity(64);
        stack.push(0usize);

        while let Some(node_idx) = stack.pop() {
            let Some(node) = self.nodes.get(node_idx) else {
                continue;
            };
            if node
                .aabb
                .expanded(pad)
                .ray_intersect(origin, inv_dir, 0.0, f64::INFINITY)
                .is_none()
            {
                continue;
            }
            if !node.is_leaf {
                stack.push(node.first_or_left as usize);
                stack.push(node.right_or_count as usize);
                continue;
            }
            let start = node.first_or_left as usize;
            let end = start + node.right_or_count as usize;
            for prim in self.features.get(start..end).unwrap_or_default() {
                let hit = match prim.kind {
                    FeatureKind::EdgeSegment {
                        body_id,
                        edge_id,
                        a,
                        b,
                    } => edge_pick_hit(origin, unit_dir, edge_tol, body_id, edge_id, a, b),
                    FeatureKind::Vertex {
                        body_id,
                        vertex_id,
                        pos,
                    } => vertex_pick_hit(origin, unit_dir, vertex_tol, body_id, vertex_id, pos),
                };
                out.extend(hit);
            }
        }
    }

    /// Selects bodies enclosed within (`crossing == false`) or crossing (`crossing == true`)
    /// the NDC selection rectangle `rect_ndc`.
    pub fn pick_box(
        &self,
        camera: &OrbitCamera,
        rect_ndc: ([f64; 2], [f64; 2]),
        crossing: bool,
        aspect: f64,
    ) -> BTreeSet<BodyId> {
        let rx0 = rect_ndc.0[0].min(rect_ndc.1[0]);
        let rx1 = rect_ndc.0[0].max(rect_ndc.1[0]);
        let ry0 = rect_ndc.0[1].min(rect_ndc.1[1]);
        let ry1 = rect_ndc.0[1].max(rect_ndc.1[1]);
        if !rx0.is_finite() || !rx1.is_finite() || !ry0.is_finite() || !ry1.is_finite() {
            return BTreeSet::new();
        }

        let mut selected = BTreeSet::new();
        for (&body_id, data) in &self.body_data {
            if data.vertices.is_empty() {
                continue;
            }
            if !crossing {
                let all_inside = data.vertices.iter().all(|&p| {
                    camera.project_ndc_f64(p, aspect).is_some_and(|ndc| {
                        (0.0..=1.0).contains(&ndc[2])
                            && ndc[0] >= rx0
                            && ndc[0] <= rx1
                            && ndc[1] >= ry0
                            && ndc[1] <= ry1
                    })
                });
                if all_inside {
                    selected.insert(body_id);
                }
            } else if body_crosses_rect(camera, data, [rx0, ry0], [rx1, ry1], aspect) {
                selected.insert(body_id);
            }
        }
        selected
    }
}

/// Rejects non-finite rays, empty or NaN intervals, and near-zero directions.
#[inline]
fn valid_ray_query(origin: [f64; 3], dir: [f64; 3], t_min: f64, t_max: f64) -> bool {
    is_finite3(origin)
        && is_finite3(dir)
        && t_min.is_finite()
        && !t_max.is_nan()
        && t_max >= t_min
        && dot3(dir, dir) > 1e-24
}

fn edge_pick_hit(
    origin: [f64; 3],
    unit_dir: [f64; 3],
    edge_tol: f64,
    body_id: BodyId,
    edge_id: EdgeId,
    a: [f64; 3],
    b: [f64; 3],
) -> Option<(PickHit, f64)> {
    if edge_tol <= 0.0 {
        return None;
    }
    let (t_ray, seg_pt, perp) = ray_segment_closest(origin, unit_dir, a, b)?;
    if perp > edge_tol {
        return None;
    }
    let ray_pt = add3(origin, scale3(unit_dir, t_ray));
    let nrm = normalize_or(sub3(ray_pt, seg_pt), scale3(unit_dir, -1.0));
    let hit = PickHit {
        body_id,
        entity: PickEntity::Edge(edge_id),
        point: seg_pt,
        normal: nrm,
        shading_normal: nrm,
        distance: t_ray,
    };
    Some((hit, perp))
}

fn vertex_pick_hit(
    origin: [f64; 3],
    unit_dir: [f64; 3],
    vertex_tol: f64,
    body_id: BodyId,
    vertex_id: VertexId,
    pos: [f64; 3],
) -> Option<(PickHit, f64)> {
    if vertex_tol <= 0.0 {
        return None;
    }
    let t_ray = dot3(sub3(pos, origin), unit_dir).max(0.0);
    let closest = add3(origin, scale3(unit_dir, t_ray));
    let perp = norm3(sub3(pos, closest));
    if perp > vertex_tol {
        return None;
    }
    let nrm = scale3(unit_dir, -1.0);
    let hit = PickHit {
        body_id,
        entity: PickEntity::Vertex(vertex_id),
        point: pos,
        normal: nrm,
        shading_normal: nrm,
        distance: t_ray,
    };
    Some((hit, perp))
}

/// Surface area of `aabb`, the SAH cost weight.
#[inline]
fn surface_area(aabb: &BvhAabb) -> f64 {
    2.0 * aabb.half_surface_area()
}

fn build_recursive(
    prims: &mut [FeaturePrim],
    start: usize,
    end: usize,
    nodes: &mut Vec<BvhNode>,
) -> usize {
    let count = end - start;
    let mut aabb = BvhAabb::empty();
    let mut centroid_aabb = BvhAabb::empty();
    let range = prims.get(start..end).unwrap_or_default();
    for p in range {
        aabb = aabb.union(p.aabb);
        centroid_aabb = centroid_aabb.union(BvhAabb::from_point(p.centroid));
    }

    let node_idx = nodes.len();
    nodes.push(BvhNode {
        aabb,
        first_or_left: start as u32,
        right_or_count: count as u32,
        is_leaf: true,
    });

    if count <= LEAF_MAX_PRIMS {
        return node_idx;
    }

    let (best_axis, best_split, best_cost) = best_sah_split(range, &aabb, &centroid_aabb);

    let mut mid = None;
    if let Some(axis) = best_axis {
        if best_cost < (count as f64) || count > LEAF_FORCE_SPLIT_LIMIT {
            let part = prims.get_mut(start..end).map_or(0, |slice| {
                partition_in_place(slice, |p| p.centroid[axis] < best_split)
            });
            if part > 0 && part < count {
                mid = Some(start + part);
            }
        }
    } else if count > LEAF_FORCE_SPLIT_LIMIT {
        let mid_local = count / 2;
        mid = Some(start + mid_local);
    }

    let Some(mid_idx) = mid else {
        return node_idx;
    };

    let left_idx = build_recursive(prims, start, mid_idx, nodes);
    let right_idx = build_recursive(prims, mid_idx, end, nodes);
    if let Some(node) = nodes.get_mut(node_idx) {
        node.first_or_left = left_idx as u32;
        node.right_or_count = right_idx as u32;
        node.is_leaf = false;
    }
    node_idx
}

/// Returns `(axis, split position, cost)` of the cheapest 12-bin SAH split of `prims`.
fn best_sah_split(
    prims: &[FeaturePrim],
    aabb: &BvhAabb,
    centroid_aabb: &BvhAabb,
) -> (Option<usize>, f64, f64) {
    let mut best_axis = None;
    let mut best_split = 0.0_f64;
    let mut best_cost = f64::INFINITY;
    let parent_area = surface_area(aabb).max(1e-18);

    for axis in 0..3 {
        let c_min = centroid_aabb.min[axis];
        let c_max = centroid_aabb.max[axis];
        let span = c_max - c_min;
        if span <= 1e-12 {
            continue;
        }

        let mut bin_counts = [0usize; SAH_BINS];
        let mut bin_aabbs = [BvhAabb::empty(); SAH_BINS];
        for p in prims {
            let norm_pos = ((p.centroid[axis] - c_min) / span).clamp(0.0, 0.999_999);
            let bin = ((norm_pos * (SAH_BINS as f64)) as usize).min(SAH_BINS - 1);
            bin_counts[bin] += 1;
            bin_aabbs[bin] = bin_aabbs[bin].union(p.aabb);
        }

        let mut left_area = [0.0_f64; SAH_BINS - 1];
        let mut left_cnt = [0usize; SAH_BINS - 1];
        let mut acc_box = BvhAabb::empty();
        let mut acc_n = 0usize;
        for b in 0..(SAH_BINS - 1) {
            acc_box = acc_box.union(bin_aabbs[b]);
            acc_n += bin_counts[b];
            left_area[b] = surface_area(&acc_box);
            left_cnt[b] = acc_n;
        }

        acc_box = BvhAabb::empty();
        acc_n = 0;
        for b in (1..SAH_BINS).rev() {
            acc_box = acc_box.union(bin_aabbs[b]);
            acc_n += bin_counts[b];
            let l_n = left_cnt[b - 1];
            if l_n == 0 || acc_n == 0 {
                continue;
            }
            let cost = 0.125
                + (left_area[b - 1] * (l_n as f64) + surface_area(&acc_box) * (acc_n as f64))
                    / parent_area;
            if cost < best_cost {
                best_cost = cost;
                best_axis = Some(axis);
                best_split = c_min + span * ((b as f64) / (SAH_BINS as f64));
            }
        }
    }
    (best_axis, best_split, best_cost)
}

fn partition_in_place<T, F>(slice: &mut [T], mut pred: F) -> usize
where
    F: FnMut(&T) -> bool,
{
    let mut left = 0usize;
    let mut right = slice.len();
    while left < right {
        if pred(&slice[left]) {
            left += 1;
        } else {
            right -= 1;
            slice.swap(left, right);
        }
    }
    left
}

#[inline]
fn interpolate_shading_normal(tri: &BvhTriangle, u: f64, v_bary: f64) -> [f64; 3] {
    let w = 1.0 - u - v_bary;
    let interp_n = add3(
        add3(
            scale3(tri.corner_normals[0], w),
            scale3(tri.corner_normals[1], u),
        ),
        scale3(tri.corner_normals[2], v_bary),
    );
    normalize_or(interp_n, tri.normal)
}

pub(crate) fn ray_segment_closest(
    origin: [f64; 3],
    unit_dir: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
) -> Option<(f64, [f64; 3], f64)> {
    let e = sub3(b, a);
    let c = dot3(e, e);
    let w0 = sub3(origin, a);
    let d_dot = dot3(unit_dir, w0);

    if c <= 1e-24 {
        let t = (-d_dot).max(0.0);
        let r_pt = add3(origin, scale3(unit_dir, t));
        let dist = norm3(sub3(r_pt, a));
        return Some((t, a, dist));
    }

    let b_dot = dot3(unit_dir, e);
    let e_dot = dot3(e, w0);
    let denom = c - b_dot * b_dot;

    let mut best_sq = f64::INFINITY;
    let mut best_t = 0.0_f64;
    let mut best_u = 0.0_f64;

    let mut eval_cand = |t: f64, u: f64| {
        let r_pt = add3(origin, scale3(unit_dir, t));
        let s_pt = add3(a, scale3(e, u));
        let diff = sub3(r_pt, s_pt);
        let sq = dot3(diff, diff);
        if sq < best_sq - 1e-18 || ((sq - best_sq).abs() <= 1e-18 && t < best_t) {
            best_sq = sq;
            best_t = t;
            best_u = u;
        }
    };

    if denom > 1e-18 {
        let t_unc = (b_dot * e_dot - c * d_dot) / denom;
        let u_unc = (e_dot - b_dot * d_dot) / denom;
        if t_unc >= 0.0 && (0.0..=1.0).contains(&u_unc) {
            eval_cand(t_unc, u_unc);
        }
    }
    eval_cand((-d_dot).max(0.0), 0.0);
    eval_cand((b_dot - d_dot).max(0.0), 1.0);
    eval_cand(0.0, (-e_dot / c).clamp(0.0, 1.0));

    let seg_pt = add3(a, scale3(e, best_u));
    Some((best_t, seg_pt, best_sq.sqrt()))
}

fn dedup_and_sort_hits(raw: Vec<(PickHit, f64)>, cluster_tol: f64) -> Vec<PickHit> {
    if raw.is_empty() {
        return Vec::new();
    }

    let mut best_vertices: BTreeMap<(BodyId, VertexId), (PickHit, f64)> = BTreeMap::new();
    let mut best_edges: BTreeMap<(BodyId, EdgeId), (PickHit, f64)> = BTreeMap::new();
    let mut face_hits: BTreeMap<(BodyId, FaceId), Vec<PickHit>> = BTreeMap::new();

    for (hit, perp) in raw {
        match hit.entity {
            PickEntity::Vertex(vid) => {
                best_vertices
                    .entry((hit.body_id, vid))
                    .and_modify(|prev| {
                        if perp < prev.1 || (perp == prev.1 && hit.distance < prev.0.distance) {
                            *prev = (hit, perp);
                        }
                    })
                    .or_insert((hit, perp));
            }
            PickEntity::Edge(eid) => {
                best_edges
                    .entry((hit.body_id, eid))
                    .and_modify(|prev| {
                        if perp < prev.1 || (perp == prev.1 && hit.distance < prev.0.distance) {
                            *prev = (hit, perp);
                        }
                    })
                    .or_insert((hit, perp));
            }
            PickEntity::Face(fid) => {
                let bucket = face_hits.entry((hit.body_id, fid)).or_default();
                let is_dup = bucket
                    .iter()
                    .any(|existing| (existing.distance - hit.distance).abs() <= 1e-4);
                if !is_dup {
                    bucket.push(hit);
                }
            }
        }
    }

    let mut combined: Vec<PickHit> = best_vertices
        .into_values()
        .map(|(h, _)| h)
        .chain(best_edges.into_values().map(|(h, _)| h))
        .chain(face_hits.into_values().flatten())
        .collect();

    combined.sort_by(|a, b| {
        a.distance
            .total_cmp(&b.distance)
            .then_with(|| a.entity.priority_rank().cmp(&b.entity.priority_rank()))
            .then_with(|| a.body_id.cmp(&b.body_id))
            .then_with(|| a.entity.cmp(&b.entity))
    });

    let Some(first) = combined.first() else {
        return Vec::new();
    };

    // Assign monotonic depth clusters so Vertex > Edge > Face holds within `cluster_tol`
    // while strictly preserving strict weak ordering across occluded back hits.
    let mut clustered: Vec<(usize, PickHit)> = Vec::with_capacity(combined.len());
    let mut cluster_id = 0usize;
    let mut cluster_anchor = first.distance;
    for hit in combined {
        if hit.distance - cluster_anchor > cluster_tol {
            cluster_id += 1;
            cluster_anchor = hit.distance;
        }
        clustered.push((cluster_id, hit));
    }

    clustered.sort_by(|(ca, ha), (cb, hb)| {
        ca.cmp(cb)
            .then_with(|| ha.entity.priority_rank().cmp(&hb.entity.priority_rank()))
            .then_with(|| ha.distance.total_cmp(&hb.distance))
            .then_with(|| ha.body_id.cmp(&hb.body_id))
            .then_with(|| ha.entity.cmp(&hb.entity))
    });

    clustered.into_iter().map(|(_, h)| h).collect()
}

fn body_crosses_rect(
    camera: &OrbitCamera,
    data: &BodyPickData,
    rmin: [f64; 2],
    rmax: [f64; 2],
    aspect: f64,
) -> bool {
    for &p in &data.vertices {
        if let Some(ndc) = camera.project_ndc_f64(p, aspect)
            && (0.0..=1.0).contains(&ndc[2])
            && ndc[0] >= rmin[0]
            && ndc[0] <= rmax[0]
            && ndc[1] >= rmin[1]
            && ndc[1] <= rmax[1]
        {
            return true;
        }
    }

    for &(a, b) in &data.edges {
        if let Some((pa, pb)) = clip_segment_near_ndc(camera, a, b, aspect)
            && segment_intersects_rect_2d(pa, pb, rmin, rmax)
        {
            return true;
        }
    }

    let rect_corners = [
        [rmin[0], rmin[1]],
        [rmax[0], rmin[1]],
        [rmax[0], rmax[1]],
        [rmin[0], rmax[1]],
    ];
    for &[v0, v1, v2] in &data.triangles {
        let Some(p0) = camera.project_ndc_f64(v0, aspect) else {
            continue;
        };
        let Some(p1) = camera.project_ndc_f64(v1, aspect) else {
            continue;
        };
        let Some(p2) = camera.project_ndc_f64(v2, aspect) else {
            continue;
        };
        if !(0.0..=1.0).contains(&p0[2])
            || !(0.0..=1.0).contains(&p1[2])
            || !(0.0..=1.0).contains(&p2[2])
        {
            continue;
        }
        let a2 = [p0[0], p0[1]];
        let b2 = [p1[0], p1[1]];
        let c2 = [p2[0], p2[1]];
        if segment_intersects_rect_2d(a2, b2, rmin, rmax)
            || segment_intersects_rect_2d(b2, c2, rmin, rmax)
            || segment_intersects_rect_2d(c2, a2, rmin, rmax)
            || rect_corners
                .iter()
                .any(|&pt| point_in_tri_2d(pt, a2, b2, c2))
        {
            return true;
        }
    }
    false
}

fn clip_segment_near_ndc(
    camera: &OrbitCamera,
    a: [f64; 3],
    b: [f64; 3],
    aspect: f64,
) -> Option<([f64; 2], [f64; 2])> {
    let mut ca = camera.project_clip_f64(a, aspect);
    let mut cb = camera.project_clip_f64(b, aspect);
    let eps = 1e-6;
    if ca[3] < eps && cb[3] < eps {
        return None;
    }
    if ca[3] < eps {
        let t = (eps - ca[3]) / (cb[3] - ca[3]);
        ca = lerp4(ca, cb, t);
    } else if cb[3] < eps {
        let t = (eps - cb[3]) / (ca[3] - cb[3]);
        cb = lerp4(cb, ca, t);
    }
    let za = ca[2] / ca[3];
    let zb = cb[2] / cb[3];
    if (za < 0.0 && zb < 0.0) || (za > 1.0 && zb > 1.0) {
        return None;
    }
    Some((
        [ca[0] / ca[3], ca[1] / ca[3]],
        [cb[0] / cb[3], cb[1] / cb[3]],
    ))
}

#[inline]
fn lerp4(a: [f64; 4], b: [f64; 4], t: f64) -> [f64; 4] {
    [
        a[0] + t * (b[0] - a[0]),
        a[1] + t * (b[1] - a[1]),
        a[2] + t * (b[2] - a[2]),
        a[3] + t * (b[3] - a[3]),
    ]
}

fn segment_intersects_rect_2d(a: [f64; 2], b: [f64; 2], rmin: [f64; 2], rmax: [f64; 2]) -> bool {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;

    for (p, q) in [
        (-dx, a[0] - rmin[0]),
        (dx, rmax[0] - a[0]),
        (-dy, a[1] - rmin[1]),
        (dy, rmax[1] - a[1]),
    ] {
        if p.abs() <= 1e-15 {
            if q < 0.0 {
                return false;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                t0 = t0.max(r);
            } else {
                t1 = t1.min(r);
            }
            if t0 > t1 {
                return false;
            }
        }
    }
    true
}

#[inline]
fn point_in_tri_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let e0 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    let e1 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0]);
    let e2 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0]);
    (e0 >= -1e-12 && e1 >= -1e-12 && e2 >= -1e-12) || (e0 <= 1e-12 && e1 <= 1e-12 && e2 <= 1e-12)
}

#[cfg(test)]
mod tests {
    use cadr::brep::{BrepModel, TessellationLod};

    use super::*;
    use crate::camera::StandardView;
    use crate::error::ViewError;
    use crate::scene::DisplayMaterial;

    #[test]
    fn bvh_ray_pick_priority_select_other_and_box_modes() -> Result<(), ViewError> {
        let mut model = BrepModel::new();
        let box_a = model.make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
        let box_b = model.make_box([30.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;

        let mut scene = CadScene::new();
        scene.add_solid(
            BodyId(1),
            "BoxA",
            &model,
            box_a,
            TessellationLod::Fine,
            DisplayMaterial::aluminum(),
        )?;
        scene.add_solid(
            BodyId(2),
            "BoxB",
            &model,
            box_b,
            TessellationLod::Fine,
            DisplayMaterial::steel(),
        )?;

        let bvh = SceneBvh::build(&scene);
        assert!(bvh.primitive_count() > 20);

        // Ray near corner vertex (0, 0, 10) from above: Vertex > Edge > Face, followed by bottom face.
        let hits = bvh.pick_ray([0.1, 0.1, 25.0], [0.0, 0.0, -1.0], 0.3, 0.3);
        assert!(hits.len() >= 4);
        assert!(matches!(hits[0].entity, PickEntity::Vertex(_)));
        assert!(hits.iter().any(|h| matches!(h.entity, PickEntity::Edge(_))));
        let face_count = hits
            .iter()
            .filter(|h| matches!(h.entity, PickEntity::Face(_)))
            .count();
        assert!(face_count >= 2);
        // Furthest face hit (z = 0) comes after top cluster.
        let last_face = hits
            .iter()
            .rfind(|h| matches!(h.entity, PickEntity::Face(_)))
            .ok_or(ViewError::EmptyScene)?;
        assert!((last_face.point[2] - 0.0).abs() < 1e-6);

        // Box selection: enclose BoxA tightly in Front view, partially cross BoxB.
        scene.camera.snap_view(
            StandardView::Front,
            Some(([0.0, 0.0, 0.0], [40.0, 10.0, 10.0])),
        );
        let aspect = 1.6;
        let mut ax_min = f64::INFINITY;
        let mut ax_max = f64::NEG_INFINITY;
        let mut ay_min = f64::INFINITY;
        let mut ay_max = f64::NEG_INFINITY;
        for cx in [0.0, 10.0] {
            for cy in [0.0, 10.0] {
                for cz in [0.0, 10.0] {
                    let ndc = scene
                        .camera
                        .project_ndc_f64([cx, cy, cz], aspect)
                        .ok_or(ViewError::EmptyScene)?;
                    ax_min = ax_min.min(ndc[0]);
                    ax_max = ax_max.max(ndc[0]);
                    ay_min = ay_min.min(ndc[1]);
                    ay_max = ay_max.max(ndc[1]);
                }
            }
        }
        let b_mid = scene
            .camera
            .project_ndc_f64([32.0, 5.0, 5.0], aspect)
            .ok_or(ViewError::EmptyScene)?;

        // Enclosed box covers BoxA completely and only part of BoxB -> only BoxA selected.
        let pad = 0.02;
        let rect_enclose_a = ([ax_min - pad, ay_min - pad], [ax_max + pad, ay_max + pad]);
        let enclosed = bvh.pick_box(&scene.camera, rect_enclose_a, false, aspect);
        assert_eq!(enclosed.len(), 1);
        assert!(enclosed.contains(&BodyId(1)));

        // Crossing box slicing across BoxA's center and touching BoxB's left edge -> both selected.
        let rect_cross_both = ([0.5 * (ax_min + ax_max), ay_min], [b_mid[0], ay_max]);
        let crossed = bvh.pick_box(&scene.camera, rect_cross_both, true, aspect);
        assert_eq!(crossed.len(), 2);
        assert!(crossed.contains(&BodyId(1)));
        assert!(crossed.contains(&BodyId(2)));
        Ok(())
    }

    #[test]
    fn bvh_smooth_corner_normal_interpolation_on_cylinder() -> Result<(), ViewError> {
        let mut model = BrepModel::new();
        let cyl = model.make_cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0, 20.0)?;

        let mut scene = CadScene::new();
        scene.add_solid(
            BodyId(1),
            "Cylinder",
            &model,
            cyl,
            TessellationLod::Drag,
            DisplayMaterial::aluminum(),
        )?;

        let bvh = SceneBvh::build(&scene);

        // Cast two slightly offset rays at mid-height hitting the same cylindrical triangle.
        let hit_a = bvh
            .pick_ray([20.0, 0.4, 10.0], [-1.0, 0.0, 0.0], 0.0, 0.0)
            .into_iter()
            .find(|h| matches!(h.entity, PickEntity::Face(_)))
            .ok_or(ViewError::EmptyScene)?;
        let hit_b = bvh
            .pick_ray([20.0, 1.2, 10.0], [-1.0, 0.0, 0.0], 0.0, 0.0)
            .into_iter()
            .find(|h| matches!(h.entity, PickEntity::Face(_)))
            .ok_or(ViewError::EmptyScene)?;

        for hit in [hit_a, hit_b] {
            let radial = normalize_or([hit.point[0], hit.point[1], 0.0], [1.0, 0.0, 0.0]);
            let align = dot3(hit.shading_normal, radial);
            assert!(
                align > 0.995,
                "expected shading_normal {:?} to match radial {:?}, dot={align}",
                hit.shading_normal,
                radial
            );
            assert!(
                hit.shading_normal[2].abs() < 1e-4,
                "expected near-zero Z on cylinder radial normal, got {:?}",
                hit.shading_normal
            );
        }

        // Smooth shading normal varies across the curved surface even within a single facet.
        let delta_smooth = norm3(sub3(hit_a.shading_normal, hit_b.shading_normal));
        assert!(
            delta_smooth > 0.05,
            "expected shading_normal to vary across curved cylinder, delta={delta_smooth}"
        );
        // Geometric normal remains a valid unit vector.
        assert!((norm3(hit_a.normal) - 1.0).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn bvh_closest_hit_and_any_hit_respect_intervals_and_orientation() -> Result<(), ViewError> {
        let mut model = BrepModel::new();
        let box_s = model.make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
        let mut scene = CadScene::new();
        scene.add_solid(
            BodyId(1),
            "UnitBox",
            &model,
            box_s,
            TessellationLod::Fine,
            DisplayMaterial::aluminum(),
        )?;
        let bvh = SceneBvh::build(&scene);

        // Outside ray hitting +Z top face at z = 10 from z = 25 (t = 15).
        let hit = bvh
            .closest_hit([5.0, 5.0, 25.0], [0.0, 0.0, -1.0], 1e-4, 100.0)
            .ok_or(ViewError::EmptyScene)?;
        assert_eq!(hit.body_id, BodyId(1));
        assert!((hit.t - 15.0).abs() < 1e-6);
        assert!(hit.front_face);
        assert!((hit.geometric_normal[2] - 1.0).abs() < 1e-6);
        assert!((hit.shading_normal[2] - 1.0).abs() < 1e-6);

        // Interval excluding t = 15 returns None / false.
        assert!(
            bvh.closest_hit([5.0, 5.0, 25.0], [0.0, 0.0, -1.0], 1e-4, 10.0)
                .is_none()
        );
        assert!(!bvh.any_hit([5.0, 5.0, 25.0], [0.0, 0.0, -1.0], 1e-4, 10.0));
        assert!(bvh.any_hit([5.0, 5.0, 25.0], [0.0, 0.0, -1.0], 1e-4, 20.0));

        // Inside ray hitting +Z top face from below: front_face == false, normal flipped inward (-Z).
        let inside = bvh
            .closest_hit([5.0, 5.0, 5.0], [0.0, 0.0, 1.0], 1e-4, 100.0)
            .ok_or(ViewError::EmptyScene)?;
        assert!(!inside.front_face);
        assert!((inside.t - 5.0).abs() < 1e-6);
        assert!((inside.geometric_normal[2] + 1.0).abs() < 1e-6);
        Ok(())
    }
}
