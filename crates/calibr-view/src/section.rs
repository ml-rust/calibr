//! Multi-plane 3D section clipping (Sutherland-Hodgman) and exact cap contour extraction.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::TessellatedMesh;
use serde::{Deserialize, Serialize};

use crate::camera::{add3, cross3, dot3, is_finite3, norm3, normalize_or, scale3, sub3};
use crate::error::ViewError;

const CLIP_EPS: f64 = 1e-9;
const CAP_SNAP_SCALE: f64 = 1e7;

/// 3D half-space section plane.
///
/// Points satisfying `dot(p - origin, normal) <= 0` remain visible; points with positive
/// signed distance are clipped away. The exposed cross-section cap outward normal equals `normal`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SectionPlane {
    /// Anchor point lying on the section plane in 3D world space.
    pub origin: [f64; 3],
    /// Unit normal pointing into the clipped-away half-space.
    pub normal: [f64; 3],
    /// When `true`, this plane actively clips geometry.
    pub enabled: bool,
    /// Optional custom RGB cap fill override (`None` uses the active theme `section_cap` token).
    pub cap_color: Option<[f32; 3]>,
}

impl SectionPlane {
    /// Creates an enabled [`SectionPlane`] after normalizing `normal` and checking finiteness.
    pub fn new(origin: [f64; 3], normal: [f64; 3]) -> Result<Self, ViewError> {
        if !is_finite3(origin) || !is_finite3(normal) {
            return Err(ViewError::InvalidSectionPlane(
                "section plane origin and normal must be finite".to_string(),
            ));
        }
        let len = norm3(normal);
        if !len.is_finite() || len <= 1e-12 {
            return Err(ViewError::InvalidSectionPlane(
                "section plane normal has zero length".to_string(),
            ));
        }
        Ok(Self {
            origin,
            normal: [normal[0] / len, normal[1] / len, normal[2] / len],
            enabled: true,
            cap_color: None,
        })
    }

    /// Assigns a custom RGB cap color and returns the updated [`SectionPlane`].
    #[inline]
    pub const fn with_cap_color(mut self, rgb: [f32; 3]) -> Self {
        self.cap_color = Some(rgb);
        self
    }

    /// Evaluates the signed distance `dot(p - self.origin, unit_normal)`.
    #[inline]
    pub fn signed_distance(&self, p: [f64; 3]) -> f64 {
        let n = normalize_or(self.normal, [0.0, 0.0, 1.0]);
        dot3(sub3(p, self.origin), n)
    }

    /// Packs this plane into an RTE `vec4<f32>` `[nx, ny, nz, d_rte]` relative to `origin_shift`.
    #[inline]
    pub fn to_rte_vec4(&self, origin_shift: [f64; 3]) -> [f32; 4] {
        let n = normalize_or(self.normal, [0.0, 0.0, 1.0]);
        let rel_origin = sub3(self.origin, origin_shift);
        let d_rte = -dot3(n, rel_origin);
        [n[0] as f32, n[1] as f32, n[2] as f32, d_rte as f32]
    }
}

/// Multi-plane section state supporting up to 6 active planes for viewport and GPU clipping.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SectionSet {
    /// Configured section planes (the first 6 enabled planes are packed into uniforms).
    pub planes: Vec<SectionPlane>,
    /// When `true`, bodies tagged `is_fastener` remain unclipped across section views.
    pub exclude_fasteners: bool,
    /// Enables solid cap fill at section plane intersections.
    pub show_caps: bool,
    /// Enables diagonal engineering cross-hatching across section caps.
    pub hatch_caps: bool,
}

impl Default for SectionSet {
    #[inline]
    fn default() -> Self {
        Self {
            planes: Vec::new(),
            exclude_fasteners: true,
            show_caps: true,
            hatch_caps: true,
        }
    }
}

impl SectionSet {
    /// Returns up to 6 enabled [`SectionPlane`] entries with valid unit normals.
    pub fn active_planes(&self) -> Vec<SectionPlane> {
        self.planes
            .iter()
            .filter(|p| p.enabled && is_finite3(p.origin) && norm3(p.normal) > 1e-12)
            .take(6)
            .copied()
            .collect()
    }

    /// Packs active planes into `(section_planes, section_mask)` for [`crate::uniforms::FrameUniforms`].
    pub fn pack_uniforms(&self, origin_shift: [f64; 3]) -> ([[f32; 4]; 6], u32) {
        let mut packed = [[0.0_f32; 4]; 6];
        let mut mask = 0_u32;
        for (slot, plane) in self.active_planes().into_iter().enumerate() {
            packed[slot] = plane.to_rte_vec4(origin_shift);
            mask |= 1_u32 << slot;
        }
        (packed, mask)
    }
}

/// Triangulated sub-triangle `(positions, normals)` produced by [`clip_triangle_against_planes`].
pub type ClippedTriangle = ([[f64; 3]; 3], [[f64; 3]; 3]);

/// Clips a single 3D triangle `(tri, normals)` against all enabled `planes` using exact
/// Sutherland-Hodgman polygon clipping and returns triangulated surviving sub-triangles.
pub fn clip_triangle_against_planes(
    tri: [[f64; 3]; 3],
    normals: [[f64; 3]; 3],
    planes: &[SectionPlane],
) -> Vec<ClippedTriangle> {
    clip_triangle_core(
        [
            (tri[0], normals[0]),
            (tri[1], normals[1]),
            (tri[2], normals[2]),
        ],
        planes,
        |v| v.0,
        lerp_vert,
        |v0, v1, v2| ([v0.0, v1.0, v2.0], [v0.1, v1.1, v2.1]),
    )
}

/// Triangulated sub-triangle `(positions, normals, scalars)` produced by
/// [`clip_triangle_against_planes_with_scalars`].
pub(crate) type ClippedScalarTriangle = ([[f64; 3]; 3], [[f64; 3]; 3], [f32; 3]);

/// Clips a 3D triangle with per-vertex normals and FEA scalars against all enabled `planes`,
/// preserving interpolated scalar values along clipped edges.
pub(crate) fn clip_triangle_against_planes_with_scalars(
    tri: [[f64; 3]; 3],
    normals: [[f64; 3]; 3],
    scalars: [f32; 3],
    planes: &[SectionPlane],
) -> Vec<ClippedScalarTriangle> {
    clip_triangle_core(
        [
            (tri[0], normals[0], scalars[0]),
            (tri[1], normals[1], scalars[1]),
            (tri[2], normals[2], scalars[2]),
        ],
        planes,
        |v| v.0,
        lerp_vert_scalar,
        |v0, v1, v2| ([v0.0, v1.0, v2.0], [v0.1, v1.1, v2.1], [v0.2, v1.2, v2.2]),
    )
}

fn clip_triangle_core<V: Copy, T>(
    init: [V; 3],
    planes: &[SectionPlane],
    pos: impl Fn(V) -> [f64; 3],
    lerp: impl Fn(V, V, f64) -> V,
    pack_tri: impl Fn(V, V, V) -> T,
) -> Vec<T> {
    let mut poly = Vec::with_capacity(8);
    let mut out = Vec::with_capacity(8);
    poly.extend_from_slice(&init);

    for plane in planes {
        if !plane.enabled || norm3(plane.normal) <= 1e-12 {
            continue;
        }
        let n = normalize_or(plane.normal, [0.0, 0.0, 1.0]);
        let len = poly.len();
        if len < 3 {
            return Vec::new();
        }
        out.clear();

        for i in 0..len {
            let curr = poly[i];
            let next = poly[(i + 1) % len];
            let dc = dot3(sub3(pos(curr), plane.origin), n);
            let dn = dot3(sub3(pos(next), plane.origin), n);
            let c_in = dc <= CLIP_EPS;
            let n_in = dn <= CLIP_EPS;

            match (c_in, n_in) {
                (true, true) => {
                    out.push(next);
                }
                (true, false) => {
                    let denom = dc - dn;
                    if denom.abs() > 1e-15 {
                        let t = (dc / denom).clamp(0.0, 1.0);
                        out.push(lerp(curr, next, t));
                    }
                }
                (false, true) => {
                    let denom = dc - dn;
                    if denom.abs() > 1e-15 {
                        let t = (dc / denom).clamp(0.0, 1.0);
                        out.push(lerp(curr, next, t));
                    }
                    out.push(next);
                }
                (false, false) => {}
            }
        }

        if out.len() < 3 {
            return Vec::new();
        }
        std::mem::swap(&mut poly, &mut out);
    }

    let mut tris = Vec::with_capacity(poly.len().saturating_sub(2));
    let Some(&v0) = poly.first() else {
        return tris;
    };
    let p0 = pos(v0);
    for i in 1..(poly.len().saturating_sub(1)) {
        let v1 = poly[i];
        let v2 = poly[i + 1];
        let area2 = norm3(cross3(sub3(pos(v1), p0), sub3(pos(v2), p0)));
        if area2 > 1e-18 {
            tris.push(pack_tri(v0, v1, v2));
        }
    }
    tris
}

/// Collects `(world_point, interpolated_scalar)` samples where `plane` cuts edges of `mesh`.
pub(crate) fn collect_section_scalar_samples(
    mesh: &TessellatedMesh,
    scalars: &[f32],
    plane: &SectionPlane,
) -> Vec<([f64; 3], f32)> {
    if !plane.enabled || norm3(plane.normal) <= 1e-12 || scalars.is_empty() {
        return Vec::new();
    }
    let plane_n = normalize_or(plane.normal, [0.0, 0.0, 1.0]);
    let mut samples = Vec::new();
    for &[ia, ib, ic] in &mesh.welded_triangles {
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            mesh.welded_positions.get(ia),
            mesh.welded_positions.get(ib),
            mesh.welded_positions.get(ic),
        ) else {
            continue;
        };
        let p = [p0, p1, p2];
        let s = [
            scalars.get(ia).copied().unwrap_or(0.0),
            scalars.get(ib).copied().unwrap_or(0.0),
            scalars.get(ic).copied().unwrap_or(0.0),
        ];
        let d = [
            dot3(sub3(p[0], plane.origin), plane_n),
            dot3(sub3(p[1], plane.origin), plane_n),
            dot3(sub3(p[2], plane.origin), plane_n),
        ];
        for e in 0..3 {
            let u = e;
            let v = (e + 1) % 3;
            if d[u].abs() <= CLIP_EPS {
                samples.push((p[u], s[u]));
            } else if (d[u] > CLIP_EPS && d[v] < -CLIP_EPS) || (d[u] < -CLIP_EPS && d[v] > CLIP_EPS)
            {
                let t = (d[u] / (d[u] - d[v])).clamp(0.0, 1.0);
                let pt = add3(p[u], scale3(sub3(p[v], p[u]), t));
                let sv = s[u] + (t as f32) * (s[v] - s[u]);
                samples.push((pt, sv));
            }
        }
    }
    samples
}

/// Evaluates an inverse-distance-weighted scalar value at `pt` from section boundary `samples`.
#[inline]
pub(crate) fn sample_section_scalar_idw(pt: [f64; 3], samples: &[([f64; 3], f32)]) -> Option<f32> {
    if samples.is_empty() {
        return None;
    }
    let mut w_sum = 0.0_f64;
    let mut v_sum = 0.0_f64;
    for &(sp, sv) in samples {
        let d = sub3(pt, sp);
        let d2 = dot3(d, d);
        if d2 <= 1e-12 {
            return Some(sv);
        }
        let w = 1.0 / (d2 + 1e-6);
        w_sum += w;
        v_sum += w * f64::from(sv);
    }
    if w_sum > 0.0 {
        Some((v_sum / w_sum) as f32)
    } else {
        None
    }
}

/// Extracts clean, collinear-coalesced 3D intersection segments where `plane` slices `mesh`.
///
/// Segments are oriented counter-clockwise around the solid interior when viewed from `+plane.normal`.
pub fn compute_section_cap_segments(
    mesh: &TessellatedMesh,
    plane: &SectionPlane,
) -> Vec<([f64; 3], [f64; 3])> {
    if !plane.enabled || norm3(plane.normal) <= 1e-12 {
        return Vec::new();
    }
    let plane_n = normalize_or(plane.normal, [0.0, 0.0, 1.0]);
    let mut raw_segments: Vec<([f64; 3], [f64; 3])> = Vec::new();

    for &[ia, ib, ic] in &mesh.welded_triangles {
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            mesh.welded_positions.get(ia),
            mesh.welded_positions.get(ib),
            mesh.welded_positions.get(ic),
        ) else {
            continue;
        };
        let p = [p0, p1, p2];
        let d = [
            dot3(sub3(p[0], plane.origin), plane_n),
            dot3(sub3(p[1], plane.origin), plane_n),
            dot3(sub3(p[2], plane.origin), plane_n),
        ];

        // Skip triangles coplanar with the cut plane or strictly on one side.
        let on_plane = [
            d[0].abs() <= CLIP_EPS,
            d[1].abs() <= CLIP_EPS,
            d[2].abs() <= CLIP_EPS,
        ];
        let on_count =
            usize::from(on_plane[0]) + usize::from(on_plane[1]) + usize::from(on_plane[2]);
        if on_count == 3 {
            continue;
        }

        let mut pts = Vec::with_capacity(2);
        if on_count == 2 {
            // Only emit an edge lying on the plane from the kept-side triangle (`d < 0`).
            let off_idx = if !on_plane[0] {
                0
            } else if !on_plane[1] {
                1
            } else {
                2
            };
            if d[off_idx] < -CLIP_EPS {
                pts.push(p[(off_idx + 1) % 3]);
                pts.push(p[(off_idx + 2) % 3]);
            }
        } else if on_count == 1 {
            let k = if on_plane[0] {
                0
            } else if on_plane[1] {
                1
            } else {
                2
            };
            let i1 = (k + 1) % 3;
            let i2 = (k + 2) % 3;
            if (d[i1] > CLIP_EPS && d[i2] < -CLIP_EPS) || (d[i1] < -CLIP_EPS && d[i2] > CLIP_EPS) {
                let t = d[i1] / (d[i1] - d[i2]);
                pts.push(p[k]);
                pts.push(add3(p[i1], scale3(sub3(p[i2], p[i1]), t)));
            }
        } else {
            for e in 0..3 {
                let u = e;
                let v = (e + 1) % 3;
                if (d[u] > CLIP_EPS && d[v] < -CLIP_EPS) || (d[u] < -CLIP_EPS && d[v] > CLIP_EPS) {
                    let t = d[u] / (d[u] - d[v]);
                    pts.push(add3(p[u], scale3(sub3(p[v], p[u]), t)));
                }
            }
        }

        if pts.len() == 2 && norm3(sub3(pts[1], pts[0])) > 1e-10 {
            let tri_n = normalize_or(cross3(sub3(p[1], p[0]), sub3(p[2], p[0])), [0.0, 0.0, 1.0]);
            let ccw_dir = cross3(plane_n, tri_n);
            let seg_dir = sub3(pts[1], pts[0]);
            if dot3(seg_dir, ccw_dir) >= 0.0 {
                raw_segments.push((pts[0], pts[1]));
            } else {
                raw_segments.push((pts[1], pts[0]));
            }
        }
    }

    coalesce_cap_segments(raw_segments)
}

#[inline]
fn lerp_vert(a: ([f64; 3], [f64; 3]), b: ([f64; 3], [f64; 3]), t: f64) -> ([f64; 3], [f64; 3]) {
    let p = add3(a.0, scale3(sub3(b.0, a.0), t));
    let n = normalize_or(add3(scale3(a.1, 1.0 - t), scale3(b.1, t)), a.1);
    (p, n)
}

#[inline]
fn lerp_vert_scalar(
    a: ([f64; 3], [f64; 3], f32),
    b: ([f64; 3], [f64; 3], f32),
    t: f64,
) -> ([f64; 3], [f64; 3], f32) {
    let p = add3(a.0, scale3(sub3(b.0, a.0), t));
    let n = normalize_or(add3(scale3(a.1, 1.0 - t), scale3(b.1, t)), a.1);
    let s = a.2 + (t as f32) * (b.2 - a.2);
    (p, n, s)
}

#[inline]
fn quantize_point(p: [f64; 3]) -> [i64; 3] {
    [
        (p[0] * CAP_SNAP_SCALE).round() as i64,
        (p[1] * CAP_SNAP_SCALE).round() as i64,
        (p[2] * CAP_SNAP_SCALE).round() as i64,
    ]
}

#[derive(Debug, Clone, Copy)]
struct CapSeg {
    u: usize,
    v: usize,
    alive: bool,
}

fn coalesce_cap_segments(raw: Vec<([f64; 3], [f64; 3])>) -> Vec<([f64; 3], [f64; 3])> {
    if raw.is_empty() {
        return Vec::new();
    }

    let mut vert_map: BTreeMap<[i64; 3], usize> = BTreeMap::new();
    let mut positions: Vec<[f64; 3]> = Vec::new();
    let mut directed: BTreeSet<(usize, usize)> = BTreeSet::new();

    let mut intern = |p: [f64; 3]| -> usize {
        let key = quantize_point(p);
        if let Some(&idx) = vert_map.get(&key) {
            return idx;
        }
        let idx = positions.len();
        positions.push(p);
        vert_map.insert(key, idx);
        idx
    };

    for (a, b) in raw {
        let u = intern(a);
        let v = intern(b);
        if u == v {
            continue;
        }
        // Cancel opposite half-edges on shared interior facets; keep directed boundary.
        if !directed.remove(&(v, u)) {
            directed.insert((u, v));
        }
    }

    let mut segs: Vec<CapSeg> = directed
        .into_iter()
        .map(|(u, v)| CapSeg { u, v, alive: true })
        .collect();

    let n_verts = positions.len();
    let mut in_deg = vec![0usize; n_verts];
    let mut in_edge = vec![0usize; n_verts];
    let mut out_deg = vec![0usize; n_verts];
    let mut out_edge = vec![0usize; n_verts];

    loop {
        in_deg.fill(0);
        out_deg.fill(0);
        for (idx, seg) in segs.iter().enumerate() {
            if seg.alive {
                out_deg[seg.u] += 1;
                out_edge[seg.u] = idx;
                in_deg[seg.v] += 1;
                in_edge[seg.v] = idx;
            }
        }

        let mut merged_any = false;
        for v in 0..n_verts {
            if in_deg[v] != 1 || out_deg[v] != 1 {
                continue;
            }
            let e_in = in_edge[v];
            let e_out = out_edge[v];
            if e_in == e_out || !segs[e_in].alive || !segs[e_out].alive {
                continue;
            }
            let u = segs[e_in].u;
            let w = segs[e_out].v;
            if u == w {
                continue;
            }
            let d1 = sub3(positions[v], positions[u]);
            let d2 = sub3(positions[w], positions[v]);
            let l1 = norm3(d1);
            let l2 = norm3(d2);
            if l1 <= 1e-12 || l2 <= 1e-12 {
                continue;
            }
            let cross_norm = norm3(cross3(d1, d2));
            if cross_norm <= 1e-7 * l1 * l2 && dot3(d1, d2) > 0.0 {
                segs[e_in].v = w;
                segs[e_out].alive = false;
                in_deg[v] = 0;
                out_deg[v] = 0;
                if in_deg[w] == 1 {
                    in_edge[w] = e_in;
                }
                merged_any = true;
            }
        }
        if !merged_any {
            break;
        }
    }

    segs.into_iter()
        .filter(|s| s.alive)
        .map(|s| (positions[s.u], positions[s.v]))
        .collect()
}

#[cfg(test)]
mod tests {
    use cadr::brep::{BrepModel, TessellationLod};

    use super::*;

    #[test]
    fn clip_triangle_and_box_section_cap_perimeter() -> Result<(), ViewError> {
        let plane = SectionPlane::new([0.0, 0.0, 5.0], [0.0, 0.0, 1.0])?;
        assert!((plane.signed_distance([1.0, 2.0, 7.0]) - 2.0).abs() < 1e-12);
        assert!((plane.signed_distance([1.0, 2.0, 3.0]) + 2.0).abs() < 1e-12);

        // Clip a triangle straddling z = 5: bottom edge kept, top vertex sliced off -> quad = 2 tris.
        let tri = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 0.0, 10.0]];
        let nrm = [[0.0, -1.0, 0.0]; 3];
        let clipped = clip_triangle_against_planes(tri, nrm, &[plane]);
        assert_eq!(clipped.len(), 2);
        for (c_tri, _) in &clipped {
            for pt in c_tri {
                assert!(pt[2] <= 5.0 + 1e-9);
            }
        }

        // Box [0, 10]^3 cut at z = 5 must produce an exact 4-edge square perimeter.
        let mut model = BrepModel::new();
        let box_s = model.make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
        let mesh = model.tessellate_solid(box_s, TessellationLod::Fine)?;
        let segs = compute_section_cap_segments(&mesh, &plane);
        assert_eq!(segs.len(), 4);

        let mut total_perim = 0.0_f64;
        for (a, b) in &segs {
            assert!((a[2] - 5.0).abs() < 1e-9);
            assert!((b[2] - 5.0).abs() < 1e-9);
            let seg_len = norm3(sub3(*b, *a));
            assert!((seg_len - 10.0).abs() < 1e-7);
            total_perim += seg_len;
        }
        assert!((total_perim - 40.0).abs() < 1e-6);
        Ok(())
    }
}
