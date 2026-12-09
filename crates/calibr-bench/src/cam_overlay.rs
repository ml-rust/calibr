//! Converts `calibr::cam` 3-axis and 3+2 indexed operations into 3D viewport overlays.

use std::f64::consts::TAU;

use calibr::cam::{
    IndexedOperation, MachiningPlane, ToolMove, ToolpathOperation, build_indexed_world_operations,
};
use calibr::view::{
    OverlayLine3d, ToolpathMoveKind, ToolpathSegment3d, build_toolpath_overlay_lines,
};

use crate::error::BenchError;

/// Extracts world-space [`ToolpathSegment3d`] entries from a single [`ToolpathOperation`].
#[must_use]
pub fn toolpath_operation_segments(op: &ToolpathOperation) -> Vec<ToolpathSegment3d> {
    let mut segments = Vec::with_capacity(op.moves.len());
    let mut prev: Option<[f64; 3]> = None;

    for mv in &op.moves {
        match *mv {
            ToolMove::Rapid { target, .. } => {
                if let Some(start) = prev {
                    segments.push(ToolpathSegment3d {
                        start,
                        end: target,
                        kind: ToolpathMoveKind::Rapid,
                    });
                }
                prev = Some(target);
            }
            ToolMove::Linear { target, .. } => {
                if let Some(start) = prev {
                    let dx = target[0] - start[0];
                    let dy = target[1] - start[1];
                    let dz = target[2] - start[2];
                    let is_plunge = dz < -1.0e-3 && dx.hypot(dy) <= 0.25;
                    segments.push(ToolpathSegment3d {
                        start,
                        end: target,
                        kind: if is_plunge {
                            ToolpathMoveKind::Plunge
                        } else {
                            ToolpathMoveKind::Feed
                        },
                    });
                }
                prev = Some(target);
            }
            ToolMove::ArcCw {
                target,
                center_offset,
                ..
            }
            | ToolMove::ArcCcw {
                target,
                center_offset,
                ..
            } => {
                let clockwise = matches!(mv, ToolMove::ArcCw { .. });
                if let Some(start) = prev {
                    discretize_arc_segments(
                        op.plane,
                        start,
                        target,
                        center_offset,
                        clockwise,
                        &mut segments,
                    );
                }
                prev = Some(target);
            }
            ToolMove::DrillCycle {
                x,
                y,
                z_bottom,
                retract_z,
                ..
            } => {
                let top = [x, y, retract_z];
                let bot = [x, y, z_bottom];
                if let Some(start) = prev {
                    segments.push(ToolpathSegment3d {
                        start,
                        end: top,
                        kind: ToolpathMoveKind::Rapid,
                    });
                }
                segments.push(ToolpathSegment3d {
                    start: top,
                    end: bot,
                    kind: ToolpathMoveKind::Plunge,
                });
                segments.push(ToolpathSegment3d {
                    start: bot,
                    end: top,
                    kind: ToolpathMoveKind::Rapid,
                });
                prev = Some(top);
            }
        }
    }

    segments
}

/// Transforms 3+2 [`IndexedOperation`] entries into world space via [`build_indexed_world_operations`]
/// and returns ordered [`ToolpathSegment3d`] segments including indexing clearance rapids.
pub fn indexed_operations_segments(
    ops: &[IndexedOperation],
    sphere_center_mm: [f64; 3],
) -> Result<Vec<ToolpathSegment3d>, BenchError> {
    let world_ops = build_indexed_world_operations(ops, sphere_center_mm)?;
    let mut segments = Vec::new();
    for wop in &world_ops {
        segments.extend(toolpath_operation_segments(wop));
    }
    Ok(segments)
}

/// Converts 3+2 [`IndexedOperation`] entries into colored viewport [`OverlayLine3d`] segments.
pub fn indexed_operations_overlay_lines(
    ops: &[IndexedOperation],
    sphere_center_mm: [f64; 3],
) -> Result<Vec<OverlayLine3d>, BenchError> {
    let segments = indexed_operations_segments(ops, sphere_center_mm)?;
    Ok(build_toolpath_overlay_lines(&segments))
}

/// Converts a slice of world-space [`ToolpathOperation`] entries into colored [`OverlayLine3d`]s.
#[must_use]
pub fn toolpath_operations_overlay_lines(ops: &[ToolpathOperation]) -> Vec<OverlayLine3d> {
    let mut segments = Vec::new();
    for op in ops {
        segments.extend(toolpath_operation_segments(op));
    }
    build_toolpath_overlay_lines(&segments)
}

fn discretize_arc_segments(
    plane: MachiningPlane,
    start: [f64; 3],
    end: [f64; 3],
    center_offset: [f64; 2],
    clockwise: bool,
    out: &mut Vec<ToolpathSegment3d>,
) {
    let (u0, v0, u1, v1, w0, w1) = match plane {
        MachiningPlane::Xy => (start[0], start[1], end[0], end[1], start[2], end[2]),
        MachiningPlane::Xz => (start[0], start[2], end[0], end[2], start[1], end[1]),
    };

    let cu = u0 + center_offset[0];
    let cv = v0 + center_offset[1];
    let radius = (u0 - cu).hypot(v0 - cv);
    if !radius.is_finite() || radius <= 1.0e-9 {
        out.push(ToolpathSegment3d {
            start,
            end,
            kind: ToolpathMoveKind::Feed,
        });
        return;
    }

    let a0 = (v0 - cv).atan2(u0 - cu);
    let a1 = (v1 - cv).atan2(u1 - cu);
    let mut sweep = if clockwise { a0 - a1 } else { a1 - a0 }.rem_euclid(TAU);
    if sweep <= 1.0e-9 {
        sweep = TAU;
    }

    let steps = ((sweep / 0.15).ceil() as usize).clamp(4, 32);
    let sign = if clockwise { -1.0 } else { 1.0 };
    let mut prev_pt = start;
    for i in 1..=steps {
        let t = (i as f64) / (steps as f64);
        let next_pt = if i == steps {
            end
        } else {
            let ang = a0 + sign * sweep * t;
            let u = cu + radius * ang.cos();
            let v = cv + radius * ang.sin();
            let w = w0 + (w1 - w0) * t;
            match plane {
                MachiningPlane::Xy => [u, v, w],
                MachiningPlane::Xz => [u, w, v],
            }
        };
        out.push(ToolpathSegment3d {
            start: prev_pt,
            end: next_pt,
            kind: ToolpathMoveKind::Feed,
        });
        prev_pt = next_pt;
    }
}
