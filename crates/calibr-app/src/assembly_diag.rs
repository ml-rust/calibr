//! 3D viewport diagnostic overlay builders for assembly mate conflicts and B-Rep interferences.

use std::collections::BTreeMap;

use calibr::assembly::{InstanceId, InterferenceReport, MateDiagnostic, MateStatus};
use calibr::view::OverlayLine3d;

/// Bright red RGBA highlight for conflicting mates and B-Rep interference hits.
pub const CONFLICT_RED_RGBA: [f32; 4] = [1.0, 0.18, 0.18, 1.0];

/// Amber RGBA highlight for redundantly over-constrained mates.
pub const OVERCONSTRAINED_AMBER_RGBA: [f32; 4] = [1.0, 0.72, 0.12, 1.0];

const CROSSHAIR_HALF_MM: f64 = 5.0;

/// Builds 3D viewport overlay line segments highlighting conflicting mates, over-constrained mates,
/// and B-Rep interference hits.
///
/// - [`MateStatus::Conflicting`]: bright red 3D axis crosshairs at `world_frame_a` and
///   `world_frame_b` plus a red connector line between them.
/// - [`MateStatus::OverConstrained`]: amber 3D axis crosshairs at `world_frame_a` and
///   `world_frame_b`.
/// - `InterferenceHit`: bright red 3D wireframe box and center crosshair at the collision location.
#[must_use]
pub fn build_assembly_diagnostic_overlays(
    mate_diags: &[MateDiagnostic],
    interference: Option<&InterferenceReport>,
) -> Vec<OverlayLine3d> {
    build_assembly_diagnostic_overlays_with_bounds(mate_diags, interference, &BTreeMap::new())
}

/// Builds 3D viewport diagnostic overlays using optional per-instance world AABBs to place
/// exact overlapping wireframe boxes for [`calibr::assembly::InterferenceHit`] entries.
#[must_use]
pub fn build_assembly_diagnostic_overlays_with_bounds(
    mate_diags: &[MateDiagnostic],
    interference: Option<&InterferenceReport>,
    instance_bounds: &BTreeMap<InstanceId, ([f64; 3], [f64; 3])>,
) -> Vec<OverlayLine3d> {
    let mut lines = Vec::new();

    for diag in mate_diags {
        match diag.status {
            MateStatus::Conflicting => {
                push_crosshair(
                    &mut lines,
                    diag.world_frame_a,
                    CROSSHAIR_HALF_MM,
                    CONFLICT_RED_RGBA,
                );
                push_crosshair(
                    &mut lines,
                    diag.world_frame_b,
                    CROSSHAIR_HALF_MM,
                    CONFLICT_RED_RGBA,
                );
                if is_finite3(diag.world_frame_a) && is_finite3(diag.world_frame_b) {
                    lines.push(OverlayLine3d {
                        start: diag.world_frame_a,
                        end: diag.world_frame_b,
                        color: CONFLICT_RED_RGBA,
                    });
                }
            }
            MateStatus::OverConstrained => {
                push_crosshair(
                    &mut lines,
                    diag.world_frame_a,
                    CROSSHAIR_HALF_MM,
                    OVERCONSTRAINED_AMBER_RGBA,
                );
                push_crosshair(
                    &mut lines,
                    diag.world_frame_b,
                    CROSSHAIR_HALF_MM,
                    OVERCONSTRAINED_AMBER_RGBA,
                );
            }
            MateStatus::Satisfied => {}
        }
    }

    if let Some(report) = interference {
        for hit in &report.interferences {
            let overlap_box = if let (Some(&(a_min, a_max)), Some(&(b_min, b_max))) = (
                instance_bounds.get(&hit.instance_a),
                instance_bounds.get(&hit.instance_b),
            ) && is_finite3(a_min)
                && is_finite3(a_max)
                && is_finite3(b_min)
                && is_finite3(b_max)
            {
                let lo = [
                    a_min[0].max(b_min[0]),
                    a_min[1].max(b_min[1]),
                    a_min[2].max(b_min[2]),
                ];
                let hi = [
                    a_max[0].min(b_max[0]),
                    a_max[1].min(b_max[1]),
                    a_max[2].min(b_max[2]),
                ];
                if lo[0] <= hi[0] && lo[1] <= hi[1] && lo[2] <= hi[2] {
                    let mut exp_lo = lo;
                    let mut exp_hi = hi;
                    for k in 0..3 {
                        if (exp_hi[k] - exp_lo[k]) < 1e-3 {
                            exp_lo[k] -= 1.0;
                            exp_hi[k] += 1.0;
                        }
                    }
                    Some((exp_lo, exp_hi))
                } else {
                    None
                }
            } else {
                None
            };

            let (bmin, bmax) = overlap_box.unwrap_or_else(|| {
                let center = mate_diags
                    .iter()
                    .find(|d| {
                        ((d.instance_a == hit.instance_a && d.instance_b == hit.instance_b)
                            || (d.instance_a == hit.instance_b && d.instance_b == hit.instance_a))
                            && is_finite3(d.world_frame_a)
                            && is_finite3(d.world_frame_b)
                    })
                    .map_or([0.0, 0.0, 0.0], |d| {
                        let mid = [
                            0.5 * (d.world_frame_a[0] + d.world_frame_b[0]),
                            0.5 * (d.world_frame_a[1] + d.world_frame_b[1]),
                            0.5 * (d.world_frame_a[2] + d.world_frame_b[2]),
                        ];
                        if is_finite3(mid) {
                            mid
                        } else {
                            [0.0, 0.0, 0.0]
                        }
                    });
                let half = (0.5 * hit.overlap_volume_mm3.max(0.0).cbrt()).clamp(2.5, 25.0);
                (
                    [center[0] - half, center[1] - half, center[2] - half],
                    [center[0] + half, center[1] + half, center[2] + half],
                )
            });

            push_wireframe_box(&mut lines, bmin, bmax, CONFLICT_RED_RGBA);
            let center = [
                0.5 * (bmin[0] + bmax[0]),
                0.5 * (bmin[1] + bmax[1]),
                0.5 * (bmin[2] + bmax[2]),
            ];
            let half = ((bmax[0] - bmin[0])
                .max(bmax[1] - bmin[1])
                .max(bmax[2] - bmin[2])
                * 0.35)
                .clamp(2.0, 15.0);
            push_crosshair(&mut lines, center, half, CONFLICT_RED_RGBA);
        }
    }

    lines
}

#[inline]
fn is_finite3(p: [f64; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

fn push_crosshair(out: &mut Vec<OverlayLine3d>, center: [f64; 3], half: f64, color: [f32; 4]) {
    if !is_finite3(center) || !half.is_finite() {
        return;
    }
    out.push(OverlayLine3d {
        start: [center[0] - half, center[1], center[2]],
        end: [center[0] + half, center[1], center[2]],
        color,
    });
    out.push(OverlayLine3d {
        start: [center[0], center[1] - half, center[2]],
        end: [center[0], center[1] + half, center[2]],
        color,
    });
    out.push(OverlayLine3d {
        start: [center[0], center[1], center[2] - half],
        end: [center[0], center[1], center[2] + half],
        color,
    });
}

fn push_wireframe_box(
    out: &mut Vec<OverlayLine3d>,
    bmin: [f64; 3],
    bmax: [f64; 3],
    color: [f32; 4],
) {
    let corners = [
        [bmin[0], bmin[1], bmin[2]],
        [bmax[0], bmin[1], bmin[2]],
        [bmax[0], bmax[1], bmin[2]],
        [bmin[0], bmax[1], bmin[2]],
        [bmin[0], bmin[1], bmax[2]],
        [bmax[0], bmin[1], bmax[2]],
        [bmax[0], bmax[1], bmax[2]],
        [bmin[0], bmax[1], bmax[2]],
    ];
    let edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    for (i, j) in edges {
        out.push(OverlayLine3d {
            start: corners[i],
            end: corners[j],
            color,
        });
    }
}

#[cfg(test)]
mod tests {
    use calibr::assembly::{
        InterferenceHit, InterferenceReport, MateFrame, MateId, MateKind, MateSpec,
    };

    use super::*;
    use crate::state::StudioState;

    #[test]
    fn conflicting_mate_emits_red_crosshairs_and_connector() {
        let diag = MateDiagnostic {
            mate_id: MateId(7),
            instance_a: InstanceId(1),
            instance_b: InstanceId(2),
            translation_err_mm: 15.0,
            angle_err_deg: 0.0,
            world_frame_a: [0.0, 0.0, 0.0],
            world_frame_b: [25.0, 0.0, 0.0],
            status: MateStatus::Conflicting,
        };

        let lines = build_assembly_diagnostic_overlays(&[diag], None);
        assert_eq!(lines.len(), 7);
        assert!(lines.iter().all(|l| l.color == CONFLICT_RED_RGBA));
        assert!(
            lines
                .iter()
                .any(|l| l.start == [0.0, 0.0, 0.0] && l.end == [25.0, 0.0, 0.0])
        );
    }

    #[test]
    fn overconstrained_mate_emits_amber_crosshairs_only() {
        let diag = MateDiagnostic {
            mate_id: MateId(8),
            instance_a: InstanceId(1),
            instance_b: InstanceId(2),
            translation_err_mm: 0.0,
            angle_err_deg: 0.0,
            world_frame_a: [1.0, 2.0, 3.0],
            world_frame_b: [1.0, 2.0, 3.0],
            status: MateStatus::OverConstrained,
        };

        let lines = build_assembly_diagnostic_overlays(&[diag], None);
        assert_eq!(lines.len(), 6);
        assert!(lines.iter().all(|l| l.color == OVERCONSTRAINED_AMBER_RGBA));
    }

    #[test]
    fn interference_hit_emits_red_wireframe_box_and_crosshair() {
        let report = InterferenceReport {
            broad_phase_pairs: 1,
            interferences: vec![InterferenceHit {
                instance_a: InstanceId(1),
                instance_b: InstanceId(2),
                overlap_volume_mm3: 125.0,
            }],
            clearance_violations: Vec::new(),
        };
        let mut bounds = BTreeMap::new();
        bounds.insert(InstanceId(1), ([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]));
        bounds.insert(InstanceId(2), ([5.0, 0.0, 0.0], [15.0, 10.0, 10.0]));

        let lines = build_assembly_diagnostic_overlays_with_bounds(&[], Some(&report), &bounds);
        assert_eq!(lines.len(), 15);
        assert!(lines.iter().all(|l| l.color == CONFLICT_RED_RGBA));
    }

    #[test]
    fn studio_state_assembly_diagnose_mates_populates_red_overlays() {
        let mut state = StudioState::default();
        let frame_a = MateFrame {
            origin: [0.0, 0.0, 0.0],
            axis: [1.0, 0.0, 0.0],
        };
        let frame_b = MateFrame {
            origin: [10.0, 0.0, 0.0],
            axis: [1.0, 0.0, 0.0],
        };
        state.assembly_mates.push(MateSpec {
            id: MateId(1),
            name: "DistanceConflict".to_string(),
            instance_a: InstanceId(1),
            frame_a,
            instance_b: InstanceId(2),
            frame_b,
            kind: MateKind::Distance {
                distance_mm: 25.0,
                flipped: false,
            },
            enabled: true,
        });

        let diags = state.assembly_diagnose_mates();
        assert_eq!(diags.len(), 1);
        assert_eq!(diags[0].status, MateStatus::Conflicting);
        assert!((diags[0].translation_err_mm - 15.0).abs() < 1e-9);
        assert!(!state.scene.overlays.is_empty());
        assert!(
            state
                .scene
                .overlays
                .iter()
                .all(|l| l.color == CONFLICT_RED_RGBA)
        );
        assert!(
            state
                .scene
                .overlays
                .iter()
                .any(|l| l.start == [0.0, 0.0, 0.0] && l.end == [10.0, 0.0, 0.0])
        );
    }

    #[test]
    fn non_finite_frames_and_bounds_do_not_emit_nan_overlays() {
        let diag = MateDiagnostic {
            mate_id: MateId(9),
            instance_a: InstanceId(1),
            instance_b: InstanceId(2),
            translation_err_mm: f64::NAN,
            angle_err_deg: f64::NAN,
            world_frame_a: [f64::NAN, 0.0, 0.0],
            world_frame_b: [1.0, 2.0, 3.0],
            status: MateStatus::Conflicting,
        };
        let report = InterferenceReport {
            broad_phase_pairs: 1,
            interferences: vec![InterferenceHit {
                instance_a: InstanceId(1),
                instance_b: InstanceId(2),
                overlap_volume_mm3: f64::NAN,
            }],
            clearance_violations: Vec::new(),
        };
        let mut bounds = BTreeMap::new();
        bounds.insert(InstanceId(1), ([f64::NAN, 0.0, 0.0], [10.0, 10.0, 10.0]));
        bounds.insert(InstanceId(2), ([5.0, 0.0, 0.0], [15.0, 10.0, 10.0]));

        let lines = build_assembly_diagnostic_overlays_with_bounds(&[diag], Some(&report), &bounds);
        assert_eq!(lines.len(), 18);
        assert!(lines.iter().all(|l| {
            l.start.iter().all(|v| v.is_finite()) && l.end.iter().all(|v| v.is_finite())
        }));
    }
}
