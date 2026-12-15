//! Pickable 3D direct-manipulation gizmo handles and 3D overlay geometry builders.

use std::f64::consts::TAU;

use serde::{Deserialize, Serialize};

use crate::bvh::ray_segment_closest;
use crate::camera::{add3, dot3, is_finite3, norm3, normalize_or, orthonormal_basis, scale3, sub3};
use crate::scene::OverlayLine3d;

const RING_SEGMENTS: usize = 32;
const CONE_SPOKES: usize = 8;

/// Visual and interaction kind of a 3D direct-manipulation [`GizmoHandle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum GizmoKind {
    /// Push/pull extrusion or face-offset arrow handle.
    PushPullArrow,
    /// Fillet radius drag handle along an edge bisector.
    FilletRadiusHandle,
    /// Chamfer distance drag handle along an edge bisector.
    ChamferDistanceHandle,
    /// Circular rotation ring handle for draft angle adjustment.
    DraftAngleRing,
    /// Translation arrow aligned with the `+X` axis.
    TranslateAxisX,
    /// Translation arrow aligned with the `+Y` axis.
    TranslateAxisY,
    /// Translation arrow aligned with the `+Z` axis.
    TranslateAxisZ,
}

/// Interactive 3D gizmo handle with ray-pick hit cone and overlay line geometry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GizmoHandle {
    /// Stable caller-assigned handle identifier.
    pub id: u32,
    /// Visual and interaction kind of this handle.
    pub kind: GizmoKind,
    /// World-space base origin in mm.
    pub origin: [f64; 3],
    /// World-space unit direction (arrow shaft axis, or ring plane normal).
    pub axis: [f64; 3],
    /// Physical arrow length or ring radius in mm.
    pub length_mm: f64,
    /// Touch-friendly hit radius in logical pixels.
    pub hit_radius_px: f32,
    /// Highlights this handle as actively hovered or dragged when `true`.
    pub active: bool,
}

/// Picks the closest [`GizmoHandle`] intersected by ray `(ray_origin, ray_dir)` using exact
/// ray-segment distance and an enlarged touch-friendly hit cone scaled by `pixel_tol_world`.
#[must_use]
pub fn pick_gizmo_handle(
    handles: &[GizmoHandle],
    ray_origin: [f64; 3],
    ray_dir: [f64; 3],
    pixel_tol_world: f64,
) -> Option<u32> {
    if handles.is_empty()
        || !is_finite3(ray_origin)
        || !is_finite3(ray_dir)
        || !pixel_tol_world.is_finite()
        || pixel_tol_world < 0.0
    {
        return None;
    }

    let d_len = norm3(ray_dir);
    if !d_len.is_finite() || d_len <= 1e-12 {
        return None;
    }
    let unit_dir = scale3(ray_dir, 1.0 / d_len);

    // Track best hit as (t_ray, perp_dist, handle_id).
    let mut best: Option<(f64, f64, u32)> = None;

    for handle in handles {
        if !is_finite3(handle.origin)
            || !is_finite3(handle.axis)
            || !handle.length_mm.is_finite()
            || handle.length_mm <= 1e-9
        {
            continue;
        }
        let hit_radius_world = f64::from(handle.hit_radius_px.max(1.0)) * pixel_tol_world;
        if !hit_radius_world.is_finite() || hit_radius_world <= 0.0 {
            continue;
        }

        let axis = normalize_or(handle.axis, [0.0, 0.0, 1.0]);
        let hit = match handle.kind {
            GizmoKind::DraftAngleRing => pick_ring_handle(
                handle.origin,
                axis,
                handle.length_mm,
                hit_radius_world,
                ray_origin,
                unit_dir,
            ),
            GizmoKind::PushPullArrow
            | GizmoKind::FilletRadiusHandle
            | GizmoKind::ChamferDistanceHandle
            | GizmoKind::TranslateAxisX
            | GizmoKind::TranslateAxisY
            | GizmoKind::TranslateAxisZ => pick_arrow_handle(
                handle.origin,
                axis,
                handle.length_mm,
                hit_radius_world,
                ray_origin,
                unit_dir,
            ),
        };

        if let Some((t_ray, perp)) = hit {
            let is_better = match best {
                None => true,
                Some((best_t, best_perp, best_id)) => {
                    if (t_ray - best_t).abs() > 1e-6 {
                        t_ray < best_t
                    } else if (perp - best_perp).abs() > 1e-9 {
                        perp < best_perp
                    } else {
                        handle.id < best_id
                    }
                }
            };
            if is_better {
                best = Some((t_ray, perp, handle.id));
            }
        }
    }

    best.map(|(_, _, id)| id)
}

fn pick_arrow_handle(
    origin: [f64; 3],
    axis: [f64; 3],
    length_mm: f64,
    hit_radius_world: f64,
    ray_origin: [f64; 3],
    unit_dir: [f64; 3],
) -> Option<(f64, f64)> {
    let tip = add3(origin, scale3(axis, length_mm));
    let (t_ray, seg_pt, perp) = ray_segment_closest(ray_origin, unit_dir, origin, tip)?;
    let u = (dot3(sub3(seg_pt, origin), axis) / length_mm).clamp(0.0, 1.0);
    // Enlarged touch-friendly hit cone widening toward the arrowhead tip.
    let cone_tol = hit_radius_world * (1.0 + 0.35 * u);
    if perp <= cone_tol {
        Some((t_ray, perp))
    } else {
        None
    }
}

fn pick_ring_handle(
    origin: [f64; 3],
    axis: [f64; 3],
    radius_mm: f64,
    hit_radius_world: f64,
    ray_origin: [f64; 3],
    unit_dir: [f64; 3],
) -> Option<(f64, f64)> {
    let (u_ax, v_ax) = orthonormal_basis(axis);
    let mut best: Option<(f64, f64)> = None;
    let ring_tol = hit_radius_world * 1.15;

    for i in 0..RING_SEGMENTS {
        let a0 = (i as f64) * TAU / (RING_SEGMENTS as f64);
        let a1 = ((i + 1) as f64) * TAU / (RING_SEGMENTS as f64);
        let p0 = ring_point(origin, u_ax, v_ax, radius_mm, a0);
        let p1 = ring_point(origin, u_ax, v_ax, radius_mm, a1);
        if let Some((t_ray, _, perp)) = ray_segment_closest(ray_origin, unit_dir, p0, p1)
            && perp <= ring_tol
        {
            let replace = match best {
                None => true,
                Some((bt, bp)) => {
                    if (t_ray - bt).abs() > 1e-6 {
                        t_ray < bt
                    } else {
                        perp < bp
                    }
                }
            };
            if replace {
                best = Some((t_ray, perp));
            }
        }
    }
    best
}

/// Converts a slice of [`GizmoHandle`]s into 3D world-space [`OverlayLine3d`] segments
/// emitting crisp arrow shafts, cone heads, and rotation rings in high-contrast accent colors.
#[must_use]
pub fn gizmo_handles_to_overlay_lines(handles: &[GizmoHandle]) -> Vec<OverlayLine3d> {
    let mut lines = Vec::new();
    for handle in handles {
        if !is_finite3(handle.origin)
            || !is_finite3(handle.axis)
            || !handle.length_mm.is_finite()
            || handle.length_mm <= 1e-9
        {
            continue;
        }
        let axis = normalize_or(handle.axis, [0.0, 0.0, 1.0]);
        let color = gizmo_accent_color(handle.kind, handle.active);

        match handle.kind {
            GizmoKind::DraftAngleRing => {
                emit_ring_lines(handle.origin, axis, handle.length_mm, color, &mut lines);
            }
            GizmoKind::ChamferDistanceHandle => {
                emit_chamfer_bevel_lines(handle.origin, axis, handle.length_mm, color, &mut lines);
            }
            GizmoKind::PushPullArrow
            | GizmoKind::FilletRadiusHandle
            | GizmoKind::TranslateAxisX
            | GizmoKind::TranslateAxisY
            | GizmoKind::TranslateAxisZ => {
                emit_arrow_lines(handle.origin, axis, handle.length_mm, color, &mut lines);
            }
        }
    }
    lines
}

fn gizmo_accent_color(kind: GizmoKind, active: bool) -> [f32; 4] {
    let base = match kind {
        GizmoKind::TranslateAxisX => [0.95_f32, 0.28, 0.28, 1.0],
        GizmoKind::TranslateAxisY => [0.24_f32, 0.85, 0.42, 1.0],
        GizmoKind::TranslateAxisZ => [0.28_f32, 0.60, 0.98, 1.0],
        GizmoKind::PushPullArrow => [0.12_f32, 0.78, 0.96, 1.0],
        GizmoKind::FilletRadiusHandle => [0.98_f32, 0.68, 0.16, 1.0],
        GizmoKind::ChamferDistanceHandle => [0.98_f32, 0.58, 0.12, 1.0],
        GizmoKind::DraftAngleRing => [0.86_f32, 0.36, 0.96, 1.0],
    };
    if active {
        let gold = [1.0_f32, 0.96, 0.42];
        [
            base[0] + 0.55 * (gold[0] - base[0]),
            base[1] + 0.55 * (gold[1] - base[1]),
            base[2] + 0.55 * (gold[2] - base[2]),
            1.0,
        ]
    } else {
        base
    }
}

fn emit_arrow_lines(
    origin: [f64; 3],
    axis: [f64; 3],
    length_mm: f64,
    color: [f32; 4],
    out: &mut Vec<OverlayLine3d>,
) {
    let tip = add3(origin, scale3(axis, length_mm));
    // Shaft line.
    out.push(OverlayLine3d {
        start: origin,
        end: tip,
        color,
    });

    // Crisp cone arrowhead (spokes + base ring).
    let head_len = length_mm * 0.24;
    let head_r = length_mm * 0.10;
    let base_center = sub3(tip, scale3(axis, head_len));
    let (u_ax, v_ax) = orthonormal_basis(axis);

    let mut ring_pts = [[0.0_f64; 3]; CONE_SPOKES];
    for (i, pt) in ring_pts.iter_mut().enumerate() {
        let ang = (i as f64) * TAU / (CONE_SPOKES as f64);
        *pt = ring_point(base_center, u_ax, v_ax, head_r, ang);
    }
    push_cone_fan(tip, &ring_pts, color, out);
}

fn emit_chamfer_bevel_lines(
    origin: [f64; 3],
    axis: [f64; 3],
    length_mm: f64,
    color: [f32; 4],
    out: &mut Vec<OverlayLine3d>,
) {
    let tip = add3(origin, scale3(axis, length_mm));
    // Shaft line.
    out.push(OverlayLine3d {
        start: origin,
        end: tip,
        color,
    });

    // Bevel chevron head and 4-sided diamond collar at the tip.
    let head_len = length_mm * 0.24;
    let head_r = length_mm * 0.18;
    let base_center = sub3(tip, scale3(axis, head_len));
    let (u_ax, v_ax) = orthonormal_basis(axis);
    let corners = [
        add3(base_center, scale3(u_ax, head_r)),
        add3(base_center, scale3(v_ax, head_r)),
        sub3(base_center, scale3(u_ax, head_r)),
        sub3(base_center, scale3(v_ax, head_r)),
    ];
    push_cone_fan(tip, &corners, color, out);
    // Trailing bevel chevron tick distinguishing chamfer handles from round fillet cones.
    let tick_tip = sub3(tip, scale3(axis, head_len * 0.65));
    let tick_base = sub3(tick_tip, scale3(axis, head_len * 0.7));
    let tick_r = head_r * 0.85;
    for sign in [-1.0_f64, 1.0_f64] {
        out.push(OverlayLine3d {
            start: tick_tip,
            end: add3(tick_base, scale3(u_ax, sign * tick_r)),
            color,
        });
    }
}

fn push_cone_fan(tip: [f64; 3], ring: &[[f64; 3]], color: [f32; 4], out: &mut Vec<OverlayLine3d>) {
    let n = ring.len();
    for i in 0..n {
        let p0 = ring[i];
        let p1 = ring[(i + 1) % n];
        out.push(OverlayLine3d {
            start: tip,
            end: p0,
            color,
        });
        out.push(OverlayLine3d {
            start: p0,
            end: p1,
            color,
        });
    }
}

fn emit_ring_lines(
    origin: [f64; 3],
    axis: [f64; 3],
    radius_mm: f64,
    color: [f32; 4],
    out: &mut Vec<OverlayLine3d>,
) {
    let (u_ax, v_ax) = orthonormal_basis(axis);
    for i in 0..RING_SEGMENTS {
        let a0 = (i as f64) * TAU / (RING_SEGMENTS as f64);
        let a1 = ((i + 1) as f64) * TAU / (RING_SEGMENTS as f64);
        let p0 = ring_point(origin, u_ax, v_ax, radius_mm, a0);
        let p1 = ring_point(origin, u_ax, v_ax, radius_mm, a1);
        out.push(OverlayLine3d {
            start: p0,
            end: p1,
            color,
        });
    }
    // Small tangent direction chevron at angle 0 so the ring reads as an interactive dial.
    let anchor = add3(origin, scale3(u_ax, radius_mm));
    let tick = radius_mm * 0.14;
    let back_tan = scale3(v_ax, -tick);
    let in_rad = scale3(u_ax, -tick * 0.6);
    let out_rad = scale3(u_ax, tick * 0.6);
    out.push(OverlayLine3d {
        start: anchor,
        end: add3(anchor, add3(back_tan, in_rad)),
        color,
    });
    out.push(OverlayLine3d {
        start: anchor,
        end: add3(anchor, add3(back_tan, out_rad)),
        color,
    });
}

#[inline]
fn ring_point(
    center: [f64; 3],
    u_ax: [f64; 3],
    v_ax: [f64; 3],
    radius: f64,
    angle: f64,
) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    add3(
        center,
        add3(scale3(u_ax, radius * c), scale3(v_ax, radius * s)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gizmo_ray_pick_hits_closest_handle_with_touch_cone() {
        let handles = vec![
            GizmoHandle {
                id: 10,
                kind: GizmoKind::PushPullArrow,
                origin: [0.0, 0.0, 0.0],
                axis: [0.0, 0.0, 1.0],
                length_mm: 20.0,
                hit_radius_px: 14.0,
                active: false,
            },
            GizmoHandle {
                id: 20,
                kind: GizmoKind::TranslateAxisZ,
                origin: [0.0, 40.0, 0.0],
                axis: [0.0, 0.0, 1.0],
                length_mm: 20.0,
                hit_radius_px: 14.0,
                active: true,
            },
            GizmoHandle {
                id: 30,
                kind: GizmoKind::DraftAngleRing,
                origin: [50.0, 0.0, 0.0],
                axis: [0.0, 0.0, 1.0],
                length_mm: 15.0,
                hit_radius_px: 12.0,
                active: false,
            },
        ];

        // Ray along +Y passing slightly off-axis (x = 1.6 mm) near the tip (z = 19 mm).
        // With pixel_tol_world = 0.1 mm/px and hit_radius_px = 14 px, base radius = 1.4 mm,
        // widened by the touch cone at the tip (~1.89 mm), so 1.6 mm hits handle 10 (closer) over 20.
        let hit = pick_gizmo_handle(&handles, [1.6, -50.0, 19.0], [0.0, 1.0, 0.0], 0.1);
        assert_eq!(hit, Some(10));

        // Ray far outside the touch cone misses all handles.
        let miss = pick_gizmo_handle(&handles, [8.0, -50.0, 10.0], [0.0, 1.0, 0.0], 0.1);
        assert_eq!(miss, None);

        // Ray aimed directly at the DraftAngleRing perimeter (x = 65, y = 0, z = 0) hits ring 30.
        let ring_hit = pick_gizmo_handle(&handles, [65.0, -40.0, 0.0], [0.0, 1.0, 0.0], 0.1);
        assert_eq!(ring_hit, Some(30));

        // Overlay builder emits shaft + cone head for arrows and ring + chevron for DraftAngleRing.
        let lines = gizmo_handles_to_overlay_lines(&handles);
        assert_eq!(lines.len(), (1 + 2 * CONE_SPOKES) * 2 + (RING_SEGMENTS + 2));
    }

    #[test]
    fn chamfer_distance_handle_ray_pick_and_amber_bevel_lines() {
        let handles = vec![GizmoHandle {
            id: 40,
            kind: GizmoKind::ChamferDistanceHandle,
            origin: [10.0, 0.0, 15.0],
            axis: [
                0.0,
                -std::f64::consts::FRAC_1_SQRT_2,
                std::f64::consts::FRAC_1_SQRT_2,
            ],
            length_mm: 16.0,
            hit_radius_px: 14.0,
            active: false,
        }];
        let hit = pick_gizmo_handle(&handles, [10.0, -30.0, 21.0], [0.0, 1.0, 0.0], 0.1);
        assert_eq!(hit, Some(40));

        let miss = pick_gizmo_handle(&handles, [30.0, -30.0, 21.0], [0.0, 1.0, 0.0], 0.1);
        assert_eq!(miss, None);

        let lines = gizmo_handles_to_overlay_lines(&handles);
        assert_eq!(lines.len(), 11);
        for line in &lines {
            assert!(is_finite3(line.start) && is_finite3(line.end));
            assert!(line.color[0] > 0.9 && line.color[1] > 0.4 && line.color[2] < 0.3);
        }
    }
}
