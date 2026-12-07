//! 4/5-axis indexed CNC CAM (3+2 positioning): orthonormal tilted workplane frames,
//! world-space toolpath transformation, and collision-free clearance sphere retract transitions.

use serde::{Deserialize, Serialize};

use crate::error::{
    CamError, add3, check_finite, check_positive, check_vec3_finite, norm3, scale3, sub3,
};
use crate::toolpath::{MachiningPlane, ToolMove, ToolpathOperation, Z_AXIS, arc_sweep_rad};

/// Indexed 3+2 machining workplane defined by a world-space origin and Euler `A`/`B`/`C`
/// rotary angles (in degrees) about the world `X`, `Y`, and `Z` axes.
///
/// The local-to-world rotation matrix is `R = R_z(c_deg) * R_y(b_deg) * R_x(a_deg)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexedWorkPlane {
    /// Human-readable workplane name (emitted as a G-code comment).
    pub name: String,
    /// Workplane origin `[x, y, z]` in world coordinates (millimeters).
    pub origin_mm: [f64; 3],
    /// Rotary tilt angle about the X axis in degrees.
    pub a_deg: f64,
    /// Rotary tilt angle about the Y axis in degrees.
    pub b_deg: f64,
    /// Rotary index angle about the Z axis in degrees.
    pub c_deg: f64,
}

impl IndexedWorkPlane {
    /// Default vertical 3-axis workplane aligned with the world frame.
    #[must_use]
    pub fn top() -> Self {
        Self {
            name: "TOP".to_string(),
            origin_mm: [0.0, 0.0, 0.0],
            a_deg: 0.0,
            b_deg: 0.0,
            c_deg: 0.0,
        }
    }

    /// Validates that origin coordinates and rotary angles are finite.
    pub fn validate(&self) -> Result<(), CamError> {
        check_vec3_finite(self.origin_mm, "workplane.origin_mm")?;
        check_finite(self.a_deg, "workplane.a_deg")?;
        check_finite(self.b_deg, "workplane.b_deg")?;
        check_finite(self.c_deg, "workplane.c_deg")?;
        Ok(())
    }

    /// Returns `true` when any rotary angle is non-zero (`> 1e-6` degrees).
    #[must_use]
    pub fn is_tilted(&self) -> bool {
        self.a_deg.abs() > 1.0e-6 || self.b_deg.abs() > 1.0e-6 || self.c_deg.abs() > 1.0e-6
    }

    /// Computes the exact 3x3 orthonormal rotation matrix `R = R_z(c) * R_y(b) * R_x(a)`
    /// mapping workplane-local vectors into world coordinates.
    #[must_use]
    pub fn rotation_matrix(&self) -> [[f64; 3]; 3] {
        let (sa, ca) = self.a_deg.to_radians().sin_cos();
        let (sb, cb) = self.b_deg.to_radians().sin_cos();
        let (sc, cc) = self.c_deg.to_radians().sin_cos();

        [
            [cc * cb, cc * sb * sa - sc * ca, cc * sb * ca + sc * sa],
            [sc * cb, sc * sb * sa + cc * ca, sc * sb * ca - cc * sa],
            [-sb, cb * sa, cb * ca],
        ]
    }

    /// Transforms a workplane-local 3D vector into world coordinates (`R * v_local`).
    #[must_use]
    pub fn local_to_world_vector(&self, v_local: [f64; 3]) -> [f64; 3] {
        let r = self.rotation_matrix();
        [
            r[0][0] * v_local[0] + r[0][1] * v_local[1] + r[0][2] * v_local[2],
            r[1][0] * v_local[0] + r[1][1] * v_local[1] + r[1][2] * v_local[2],
            r[2][0] * v_local[0] + r[2][1] * v_local[1] + r[2][2] * v_local[2],
        ]
    }

    /// Transforms a world-space 3D vector into workplane-local coordinates (`R^T * v_world`).
    #[must_use]
    pub fn world_to_local_vector(&self, v_world: [f64; 3]) -> [f64; 3] {
        let r = self.rotation_matrix();
        [
            r[0][0] * v_world[0] + r[1][0] * v_world[1] + r[2][0] * v_world[2],
            r[0][1] * v_world[0] + r[1][1] * v_world[1] + r[2][1] * v_world[2],
            r[0][2] * v_world[0] + r[1][2] * v_world[1] + r[2][2] * v_world[2],
        ]
    }

    /// Transforms a workplane-local 3D point into world coordinates (`origin + R * p_local`).
    #[must_use]
    pub fn local_to_world_point(&self, p_local: [f64; 3]) -> [f64; 3] {
        add3(self.origin_mm, self.local_to_world_vector(p_local))
    }

    /// Transforms a world-space 3D point into workplane-local coordinates (`R^T * (p_world - origin)`).
    #[must_use]
    pub fn world_to_local_point(&self, p_world: [f64; 3]) -> [f64; 3] {
        self.world_to_local_vector(sub3(p_world, self.origin_mm))
    }

    /// Returns the unit spindle tool axis (`+Z_local`) expressed in world coordinates.
    #[must_use]
    pub fn tool_axis_world(&self) -> [f64; 3] {
        self.local_to_world_vector(Z_AXIS)
    }
}

/// 3+2 indexed machining operation pairing an [`IndexedWorkPlane`] with a local 3-axis
/// [`ToolpathOperation`] and a clearance sphere radius for collision-free re-indexing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexedOperation {
    /// Tilted 3+2 workplane datum and rotary orientation.
    pub workplane: IndexedWorkPlane,
    /// Local 3-axis roughing, finishing, or drilling operation in `workplane` coordinates.
    pub local_operation: ToolpathOperation,
    /// Safe clearance sphere radius in millimeters used when transitioning between workplanes.
    pub clearance_sphere_radius_mm: f64,
}

impl IndexedOperation {
    /// Validates the workplane, local operation, and clearance sphere radius.
    pub fn validate(&self) -> Result<(), CamError> {
        self.workplane.validate()?;
        self.local_operation.validate()?;
        check_positive(
            self.clearance_sphere_radius_mm,
            "indexed.clearance_sphere_radius_mm",
        )?;
        if self.local_operation.plane != MachiningPlane::Xy {
            return Err(CamError::InvalidParameter(
                "3+2 indexed operations require G17 XY local milling/drilling toolpaths"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// Transforms the local 3-axis toolpath moves into world-space 5-axis coordinates with
    /// each move's tool axis aligned to [`IndexedWorkPlane::tool_axis_world`].
    ///
    /// Local circular arcs (`ArcCw`/`ArcCcw`) on tilted planes are discretized into world-space
    /// linear segments lying exactly on the tilted circular arc, and local `DrillCycle` moves
    /// are expanded along the tilted workplane `+Z` axis.
    pub fn to_world_operation(&self) -> Result<ToolpathOperation, CamError> {
        self.validate()?;
        let wp = &self.workplane;
        let mut world_moves = Vec::with_capacity(self.local_operation.moves.len());
        let mut prev_local_pos: Option<[f64; 3]> = None;

        for mv in &self.local_operation.moves {
            match *mv {
                ToolMove::Rapid { target, axis } => {
                    world_moves.push(ToolMove::Rapid {
                        target: wp.local_to_world_point(target),
                        axis: normalize_unit(wp.local_to_world_vector(axis)),
                    });
                    prev_local_pos = Some(target);
                }
                ToolMove::Linear {
                    target,
                    feed_mm_min,
                    axis,
                } => {
                    world_moves.push(ToolMove::Linear {
                        target: wp.local_to_world_point(target),
                        feed_mm_min,
                        axis: normalize_unit(wp.local_to_world_vector(axis)),
                    });
                    prev_local_pos = Some(target);
                }
                ToolMove::ArcCw {
                    target,
                    center_offset,
                    feed_mm_min,
                    axis,
                } => {
                    let start = prev_local_pos.unwrap_or(target);
                    let w_axis = normalize_unit(wp.local_to_world_vector(axis));
                    discretize_local_arc_to_world(
                        wp,
                        start,
                        target,
                        center_offset,
                        true,
                        feed_mm_min,
                        w_axis,
                        &mut world_moves,
                    );
                    prev_local_pos = Some(target);
                }
                ToolMove::ArcCcw {
                    target,
                    center_offset,
                    feed_mm_min,
                    axis,
                } => {
                    let start = prev_local_pos.unwrap_or(target);
                    let w_axis = normalize_unit(wp.local_to_world_vector(axis));
                    discretize_local_arc_to_world(
                        wp,
                        start,
                        target,
                        center_offset,
                        false,
                        feed_mm_min,
                        w_axis,
                        &mut world_moves,
                    );
                    prev_local_pos = Some(target);
                }
                ToolMove::DrillCycle {
                    x,
                    y,
                    z_bottom,
                    retract_z,
                    peck_depth_mm,
                    feed_mm_min,
                    axis,
                } => {
                    let w_axis = normalize_unit(wp.local_to_world_vector(axis));
                    let retract_pt = wp.local_to_world_point([x, y, retract_z]);
                    world_moves.push(ToolMove::Rapid {
                        target: retract_pt,
                        axis: w_axis,
                    });
                    match peck_depth_mm {
                        Some(q) => {
                            let mut cur_z = retract_z;
                            while cur_z > z_bottom + 1.0e-6 {
                                cur_z = (cur_z - q).max(z_bottom);
                                world_moves.push(ToolMove::Linear {
                                    target: wp.local_to_world_point([x, y, cur_z]),
                                    feed_mm_min,
                                    axis: w_axis,
                                });
                                world_moves.push(ToolMove::Rapid {
                                    target: retract_pt,
                                    axis: w_axis,
                                });
                            }
                        }
                        None => {
                            world_moves.push(ToolMove::Linear {
                                target: wp.local_to_world_point([x, y, z_bottom]),
                                feed_mm_min,
                                axis: w_axis,
                            });
                            world_moves.push(ToolMove::Rapid {
                                target: retract_pt,
                                axis: w_axis,
                            });
                        }
                    }
                    prev_local_pos = Some([x, y, retract_z]);
                }
            }
        }

        let op_name = if self.workplane.name.trim().is_empty() {
            self.local_operation.name.clone()
        } else {
            format!("{} [{}]", self.local_operation.name, self.workplane.name)
        };

        Ok(ToolpathOperation {
            name: op_name,
            kind: self.local_operation.kind,
            plane: MachiningPlane::Xy,
            tool: self.local_operation.tool.clone(),
            coolant: self.local_operation.coolant,
            safe_z_mm: self.clearance_sphere_radius_mm,
            moves: world_moves,
        })
    }
}

/// Generates collision-free clearance sphere retract and re-indexing rapid moves between two
/// [`IndexedWorkPlane`] orientations centered on `sphere_center_mm`.
pub fn safe_retract_transition(
    from: &IndexedWorkPlane,
    to: &IndexedWorkPlane,
    clearance_sphere_radius_mm: f64,
    sphere_center_mm: [f64; 3],
) -> Result<Vec<ToolMove>, CamError> {
    from.validate()?;
    to.validate()?;
    check_positive(
        clearance_sphere_radius_mm,
        "transition.clearance_sphere_radius_mm",
    )?;
    check_vec3_finite(sphere_center_mm, "transition.sphere_center_mm")?;

    let from_axis = normalize_unit(from.tool_axis_world());
    let to_axis = normalize_unit(to.tool_axis_world());

    let p_retract = add3(
        sphere_center_mm,
        scale3(from_axis, clearance_sphere_radius_mm),
    );
    let p_approach = add3(
        sphere_center_mm,
        scale3(to_axis, clearance_sphere_radius_mm),
    );

    let mut moves = Vec::with_capacity(4);
    moves.push(ToolMove::Rapid {
        target: p_retract,
        axis: from_axis,
    });

    // If the two axes are nearly antiparallel or widely separated, insert an intermediate
    // clearance-sphere waypoint so the rapid chord never dips inside the part envelope.
    let cos_angle =
        (from_axis[0] * to_axis[0] + from_axis[1] * to_axis[1] + from_axis[2] * to_axis[2])
            .clamp(-1.0, 1.0);
    if cos_angle < std::f64::consts::FRAC_1_SQRT_2 {
        let mid_raw = add3(from_axis, to_axis);
        let mid_axis = if norm3(mid_raw) > 1.0e-6 {
            normalize_unit(mid_raw)
        } else {
            // Antiparallel axes: swing via an orthogonal meridian vector.
            let ref_v = if from_axis[2].abs() < 0.9 {
                [0.0, 0.0, 1.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let orth = [
                from_axis[1] * ref_v[2] - from_axis[2] * ref_v[1],
                from_axis[2] * ref_v[0] - from_axis[0] * ref_v[2],
                from_axis[0] * ref_v[1] - from_axis[1] * ref_v[0],
            ];
            normalize_unit(orth)
        };
        let p_mid = add3(
            sphere_center_mm,
            scale3(mid_axis, clearance_sphere_radius_mm),
        );
        moves.push(ToolMove::Rapid {
            target: p_mid,
            axis: mid_axis,
        });
    }

    moves.push(ToolMove::Rapid {
        target: p_approach,
        axis: to_axis,
    });
    Ok(moves)
}

/// Transforms a sequence of [`IndexedOperation`]s into world-space [`ToolpathOperation`]s,
/// inserting safe clearance-sphere retract transitions whenever the workplane changes.
pub fn build_indexed_world_operations(
    ops: &[IndexedOperation],
    sphere_center_mm: [f64; 3],
) -> Result<Vec<ToolpathOperation>, CamError> {
    check_vec3_finite(sphere_center_mm, "indexed.sphere_center_mm")?;
    if ops.is_empty() {
        return Err(CamError::Toolpath(
            "indexed operation list must be non-empty".to_string(),
        ));
    }

    let mut world_ops = Vec::with_capacity(ops.len());
    for (idx, op) in ops.iter().enumerate() {
        let mut world_op = op.to_world_operation()?;
        if idx > 0 {
            let prev = &ops[idx - 1];
            let radius = prev
                .clearance_sphere_radius_mm
                .max(op.clearance_sphere_radius_mm);
            let mut transition =
                safe_retract_transition(&prev.workplane, &op.workplane, radius, sphere_center_mm)?;
            transition.append(&mut world_op.moves);
            world_op.moves = transition;
        }
        world_ops.push(world_op);
    }
    Ok(world_ops)
}

#[allow(clippy::too_many_arguments)]
fn discretize_local_arc_to_world(
    wp: &IndexedWorkPlane,
    start: [f64; 3],
    end: [f64; 3],
    center_offset: [f64; 2],
    clockwise: bool,
    feed_mm_min: f64,
    world_axis: [f64; 3],
    out: &mut Vec<ToolMove>,
) {
    let (radius, a0, sweep, center) = arc_sweep_rad(
        [start[0], start[1]],
        [end[0], end[1]],
        center_offset,
        clockwise,
    );
    let segments = ((sweep / 0.15).ceil() as usize).clamp(4, 64);
    let sign = if clockwise { -1.0 } else { 1.0 };
    for step in 1..=segments {
        let t = (step as f64) / (segments as f64);
        let ang = a0 + sign * sweep * t;
        let local_pt = [
            center[0] + radius * ang.cos(),
            center[1] + radius * ang.sin(),
            start[2] + (end[2] - start[2]) * t,
        ];
        out.push(ToolMove::Linear {
            target: wp.local_to_world_point(local_pt),
            feed_mm_min,
            axis: world_axis,
        });
    }
}

fn normalize_unit(v: [f64; 3]) -> [f64; 3] {
    let n = norm3(v);
    if n > 1.0e-12 {
        scale3(v, n.recip())
    } else {
        Z_AXIS
    }
}

#[cfg(test)]
mod tests {
    use super::{
        IndexedOperation, IndexedWorkPlane, build_indexed_world_operations, safe_retract_transition,
    };
    use crate::error::norm3;
    use crate::post::{PostDialect, post_process_indexed_gcode, validate_gcode};
    use crate::toolpath::{
        Contour2dConfig, ContourSide, DrillCycleConfig, DrillHole, generate_contour_2d,
        generate_drill_cycles,
    };
    use crate::tools::{ToolSpec, WorkCoordinateSystem};

    #[test]
    fn indexed_workplane_orthonormal_roundtrip_and_tilted_drill()
    -> Result<(), Box<dyn std::error::Error>> {
        // Tilt 90 deg about Y so local +Z points along world +X (side-face drilling).
        let wp = IndexedWorkPlane {
            name: "RIGHT_FACE".to_string(),
            origin_mm: [50.0, 20.0, 10.0],
            a_deg: 0.0,
            b_deg: 90.0,
            c_deg: 0.0,
        };
        wp.validate()?;

        let axis = wp.tool_axis_world();
        assert!((axis[0] - 1.0).abs() < 1e-12);
        assert!(axis[1].abs() < 1e-12);
        assert!(axis[2].abs() < 1e-12);

        // Exact world <-> local roundtrip.
        let p_local = [12.5, -7.25, 4.0];
        let p_world = wp.local_to_world_point(p_local);
        let p_back = wp.world_to_local_point(p_world);
        for d in 0..3 {
            assert!((p_back[d] - p_local[d]).abs() < 1e-11);
        }

        // Local drill at (0, 0) from top_z = 0 to depth = 10 (z_bottom = -10) in tilted frame.
        let drill = ToolSpec::twist_drill(2, 6.0, 30.0, 3200.0, 200.0);
        let drill_op = generate_drill_cycles(
            &drill,
            &DrillCycleConfig {
                name: "SIDE_HOLE".to_string(),
                holes: vec![DrillHole {
                    center_xy: [0.0, 0.0],
                    top_z_mm: 0.0,
                    depth_mm: 10.0,
                }],
                retract_clearance_mm: 5.0,
                safe_z_mm: 15.0,
                peck_depth_mm: None,
            },
        )?;
        let indexed = IndexedOperation {
            workplane: wp,
            local_operation: drill_op,
            clearance_sphere_radius_mm: 120.0,
        };
        let world_op = indexed.to_world_operation()?;
        world_op.validate()?;

        // Verify the plunge reaches world X = 50 - 10 = 40 mm along tool axis +X.
        let min_x = world_op
            .moves
            .iter()
            .map(|m| m.target()[0])
            .fold(f64::INFINITY, f64::min);
        assert!(
            (min_x - 40.0).abs() < 1e-9,
            "tilted drill bottom X should be 40.0 mm, got {min_x}"
        );
        for mv in &world_op.moves {
            let a = mv.axis();
            assert!((a[0] - 1.0).abs() < 1e-9 && a[1].abs() < 1e-9 && a[2].abs() < 1e-9);
        }
        Ok(())
    }

    #[test]
    fn indexed_retract_transitions_and_gcode_emission() -> Result<(), Box<dyn std::error::Error>> {
        let wp_top = IndexedWorkPlane::top();
        let wp_tilt = IndexedWorkPlane {
            name: "ANGLED_45".to_string(),
            origin_mm: [20.0, 10.0, 15.0],
            a_deg: 30.0,
            b_deg: 45.0,
            c_deg: 15.0,
        };

        let sphere_r = 150.0;
        let center = [0.0, 0.0, 0.0];
        let trans = safe_retract_transition(&wp_top, &wp_tilt, sphere_r, center)?;
        assert!(trans.len() >= 2);
        for mv in &trans {
            let r = norm3(mv.target());
            assert!(
                (r - sphere_r).abs() < 1e-9,
                "transition move must lie on clearance sphere R={sphere_r}, got {r}"
            );
        }

        let endmill = ToolSpec::flat_endmill(1, 8.0, 24.0, 10_000.0, 1200.0, 300.0);
        let contour = generate_contour_2d(
            &endmill,
            &Contour2dConfig {
                name: "FACE_CONTOUR".to_string(),
                profile_xy: vec![[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]],
                side: ContourSide::Outer,
                top_z_mm: 5.0,
                bottom_z_mm: 0.0,
                safe_z_mm: 15.0,
                stepdown_mm: 5.0,
                lead_radius_mm: 2.0,
                stock_to_leave_mm: 0.0,
            },
        )?;
        let op1 = IndexedOperation {
            workplane: wp_top,
            local_operation: contour.clone(),
            clearance_sphere_radius_mm: sphere_r,
        };
        let op2 = IndexedOperation {
            workplane: wp_tilt,
            local_operation: contour,
            clearance_sphere_radius_mm: sphere_r,
        };

        let world_ops = build_indexed_world_operations(&[op1.clone(), op2.clone()], center)?;
        assert_eq!(world_ops.len(), 2);
        for wop in &world_ops {
            wop.validate()?;
        }

        let wcs = WorkCoordinateSystem::default();
        for dialect in [
            PostDialect::Fanuc,
            PostDialect::Haas,
            PostDialect::Siemens,
            PostDialect::LinuxCnc,
            PostDialect::Grbl,
        ] {
            let gcode = post_process_indexed_gcode(
                2001,
                "INDEXED_PART",
                &wcs,
                &[op1.clone(), op2.clone()],
                dialect,
            )?;
            let summary = validate_gcode(&gcode)?;
            assert!(summary.has_percent_framing);
            assert!(summary.has_program_end);
            assert!(summary.has_safe_retract);
            match dialect {
                PostDialect::Fanuc | PostDialect::Haas => {
                    assert!(
                        summary.g_codes.contains("G68.2"),
                        "dialect {dialect:?} missing G68.2 tilted workplane activation"
                    );
                    assert!(
                        summary.g_codes.contains("G53.1"),
                        "dialect {dialect:?} missing G53.1 tilted workplane orientation"
                    );
                    assert!(
                        summary.g_codes.contains("G69"),
                        "dialect {dialect:?} missing G69 tilted workplane cancel"
                    );
                    assert!(gcode.contains("A30.000 B45.000 C15.000"));
                }
                PostDialect::Siemens => {
                    assert!(gcode.contains("CYCLE800(1,\"TABLE\",100000,57,"));
                    assert!(gcode.contains("CYCLE800()"));
                }
                PostDialect::LinuxCnc => {
                    assert!(gcode.contains("G10 L2 P1"));
                    assert!(gcode.contains("A30.000 B45.000 C15.000"));
                }
                PostDialect::Grbl => {
                    assert!(gcode.contains("A30.000 B45.000 C15.000"));
                }
            }
        }
        Ok(())
    }
}
