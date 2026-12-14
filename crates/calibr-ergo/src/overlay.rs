//! 3D viewport overlay line generation for ergonomic manikins, reach envelopes, and sightlines.

use std::f64::consts::TAU;

use calibr_view::OverlayLine3d;

use crate::kinematics::{ArmSide, ManikinSkeleton, evaluate_reach};

/// Builds 3D viewport [`OverlayLine3d`] segments for `skeleton`, optional risk coloring,
/// primary/secondary reach envelopes, and a binocular sightline ray.
#[must_use]
pub fn build_manikin_overlays(
    skeleton: &ManikinSkeleton,
    active_arm: ArmSide,
    rula_score: Option<u8>,
    show_reach_envelope: bool,
    sightline_target: Option<[f64; 3]>,
    sightline_visible: bool,
) -> Vec<OverlayLine3d> {
    let body_color = match rula_score {
        Some(1..=2) => [0.18, 0.78, 0.42, 1.0],
        Some(3..=4) => [0.95, 0.78, 0.16, 1.0],
        Some(5..=6) => [0.96, 0.48, 0.12, 1.0],
        Some(_) => [0.92, 0.18, 0.18, 1.0],
        None => [0.22, 0.72, 0.94, 1.0],
    };

    let links: [([f64; 3], [f64; 3]); 18] = [
        // Spine and head
        (skeleton.pelvis, skeleton.lumbar),
        (skeleton.lumbar, skeleton.thorax),
        (skeleton.thorax, skeleton.neck),
        (skeleton.neck, skeleton.head),
        (skeleton.left_eye, skeleton.right_eye),
        // Shoulder girdle
        (skeleton.l_shoulder, skeleton.thorax),
        (skeleton.thorax, skeleton.r_shoulder),
        // Left arm
        (skeleton.l_shoulder, skeleton.l_elbow),
        (skeleton.l_elbow, skeleton.l_wrist),
        (skeleton.l_wrist, skeleton.l_hand),
        // Right arm
        (skeleton.r_shoulder, skeleton.r_elbow),
        (skeleton.r_elbow, skeleton.r_wrist),
        (skeleton.r_wrist, skeleton.r_hand),
        // Pelvis & legs
        (skeleton.l_hip, skeleton.r_hip),
        (skeleton.l_hip, skeleton.l_knee),
        (skeleton.l_knee, skeleton.l_ankle),
        (skeleton.r_hip, skeleton.r_knee),
        (skeleton.r_knee, skeleton.r_ankle),
    ];

    let mut lines = Vec::with_capacity(if show_reach_envelope { 163 } else { 19 });
    for (start, end) in links {
        lines.push(OverlayLine3d {
            start,
            end,
            color: body_color,
        });
    }

    if show_reach_envelope {
        let hand_pos = match active_arm {
            ArmSide::Left => skeleton.l_hand,
            ArmSide::Right => skeleton.r_hand,
        };
        let env = evaluate_reach(skeleton, active_arm, hand_pos);
        append_sphere_wireframe(
            &mut lines,
            env.shoulder_mm,
            env.primary_radius_mm,
            [0.18, 0.80, 0.45, 0.55],
            24,
        );
        append_sphere_wireframe(
            &mut lines,
            env.shoulder_mm,
            env.secondary_radius_mm,
            [0.95, 0.68, 0.16, 0.40],
            24,
        );
    }

    if let Some(target) = sightline_target
        && is_finite3(target)
    {
        let eye_mid = skeleton.eye_midpoint();
        if is_finite3(eye_mid) {
            let color = if sightline_visible {
                [0.16, 0.86, 0.48, 0.95]
            } else {
                [0.94, 0.20, 0.20, 0.95]
            };
            lines.push(OverlayLine3d {
                start: eye_mid,
                end: target,
                color,
            });
        }
    }

    lines
}

#[inline]
fn is_finite3(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

fn append_sphere_wireframe(
    out: &mut Vec<OverlayLine3d>,
    center: [f64; 3],
    radius: f64,
    color: [f32; 4],
    segments: usize,
) {
    if !is_finite3(center) || !radius.is_finite() || radius <= 0.0 || segments < 4 {
        return;
    }
    let axes: [([f64; 3], [f64; 3]); 3] = [
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
    ];

    for (u, v) in axes {
        for i in 0..segments {
            let a0 = TAU * (i as f64) / (segments as f64);
            let a1 = TAU * ((i + 1) as f64) / (segments as f64);
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let start = [
                center[0] + radius * (c0 * u[0] + s0 * v[0]),
                center[1] + radius * (c0 * u[1] + s0 * v[1]),
                center[2] + radius * (c0 * u[2] + s0 * v[2]),
            ];
            let end = [
                center[0] + radius * (c1 * u[0] + s1 * v[0]),
                center[1] + radius * (c1 * u[1] + s1 * v[1]),
                center[2] + radius * (c1 * u[2] + s1 * v[2]),
            ];
            out.push(OverlayLine3d { start, end, color });
        }
    }
}
