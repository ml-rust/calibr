//! Safety-gate verification tests for `calibr-cam`:
//! tool shank/stickout validation, 3+2 tilted dexel verification and tilted ball-flute stamping,
//! cylindrical flute/shank/holder collision checking, and G-code safety linting.

use std::f64::consts::PI;

use cadr::brep::{BooleanOp, BrepModel, SolidId, TessellationLod, boolean_solids};
use calibr_cam::{
    AdaptivePocketConfig, CamError, CamProgram, Contour2dConfig, ContourSide,
    DEFAULT_HOLDER_LENGTH_MM, DexelGrid, DrillCycleConfig, DrillHole, IndexedOperation,
    IndexedWorkPlane, OperationKind, PostDialect, StockSpec, ToolMove, ToolSpec, ToolpathOperation,
    TriangleSurface, WorkCoordinateSystem, Z_AXIS, check_indexed_collisions,
    check_toolpath_collisions, generate_adaptive_pocket, generate_contour_2d,
    generate_drill_cycles, lint_gcode_safety, post_process_gcode, post_process_indexed_gcode,
    verify_indexed_operation_gouges, verify_indexed_operation_gouges_with_runtime,
};
use numr::dtype::DType;
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuDevice, CpuRuntime};

fn first_solid(model: &BrepModel) -> Result<SolidId, CamError> {
    model
        .solids
        .iter()
        .next()
        .map(|(id, _)| id)
        .ok_or_else(|| CamError::InvalidGeometry("boolean produced no solid".to_string()))
}

fn build_chamfered_block_45_surface() -> Result<TriangleSurface, CamError> {
    // Closed pentagonal prism on [0, 60] x [0, 40] x [0, 40] with 45-deg chamfer plane x + z = 70.
    let positions = vec![
        [0.0, 0.0, 0.0],    // 0
        [60.0, 0.0, 0.0],   // 1
        [60.0, 0.0, 10.0],  // 2
        [30.0, 0.0, 40.0],  // 3
        [0.0, 0.0, 40.0],   // 4
        [0.0, 40.0, 0.0],   // 5
        [60.0, 40.0, 0.0],  // 6
        [60.0, 40.0, 10.0], // 7
        [30.0, 40.0, 40.0], // 8
        [0.0, 40.0, 40.0],  // 9
    ];
    let triangles = vec![
        // Front (y = 0, normal -Y)
        [0, 1, 2],
        [0, 2, 3],
        [0, 3, 4],
        // Back (y = 40, normal +Y)
        [5, 9, 8],
        [5, 8, 7],
        [5, 7, 6],
        // Bottom (z = 0, normal -Z)
        [0, 5, 6],
        [0, 6, 1],
        // Left (x = 0, normal -X)
        [0, 4, 9],
        [0, 9, 5],
        // Top (z = 40, normal +Z)
        [4, 3, 8],
        [4, 8, 9],
        // Right lower (x = 60, normal +X)
        [1, 6, 7],
        [1, 7, 2],
        // 45-degree chamfer face (x + z = 70, outward normal [1/sqrt(2), 0, 1/sqrt(2)])
        [2, 7, 8],
        [2, 8, 3],
    ];
    TriangleSurface::new(positions, triangles)
}

fn build_side_pocket_solid() -> Result<(BrepModel, SolidId), CamError> {
    let mut base_model = BrepModel::new();
    let base_solid = base_model.make_box([0.0, 0.0, 0.0], [60.0, 60.0, 40.0])?;

    // Pocket on right face (X = 60): X in [50, 60], Y in [15, 45], Z in [10, 30].
    let mut pocket_model = BrepModel::new();
    let pocket_solid = pocket_model.make_box([50.0, 15.0, 10.0], [12.0, 30.0, 20.0])?;

    let (diff_model, _) = boolean_solids(
        &base_model,
        base_solid,
        &pocket_model,
        pocket_solid,
        BooleanOp::Difference,
    )?;
    let solid = first_solid(&diff_model)?;
    Ok((diff_model, solid))
}

fn build_two_setup_indexed_solid() -> Result<(BrepModel, SolidId), CamError> {
    let mut base_model = BrepModel::new();
    let base_solid = base_model.make_box([0.0, 0.0, 0.0], [60.0, 60.0, 40.0])?;

    // Top pocket: X in [15, 45], Y in [15, 45], Z in [34, 40].
    let mut top_pkt = BrepModel::new();
    let top_pkt_solid = top_pkt.make_box([15.0, 15.0, 34.0], [30.0, 30.0, 8.0])?;
    let (m1, _) = boolean_solids(
        &base_model,
        base_solid,
        &top_pkt,
        top_pkt_solid,
        BooleanOp::Difference,
    )?;
    let s1 = first_solid(&m1)?;

    // Side pocket on X = 60 face: X in [54, 60], Y in [15, 45], Z in [10, 30].
    let mut side_pkt = BrepModel::new();
    let side_pkt_solid = side_pkt.make_box([54.0, 15.0, 10.0], [8.0, 30.0, 20.0])?;
    let (m2, _) = boolean_solids(&m1, s1, &side_pkt, side_pkt_solid, BooleanOp::Difference)?;
    let s2 = first_solid(&m2)?;
    Ok((m2, s2))
}

#[test]
fn tool_shank_stickout_builders_and_validation() -> Result<(), CamError> {
    let flat = ToolSpec::flat_endmill(1, 8.0, 20.0, 10_000.0, 1200.0, 300.0);
    assert!((flat.shank_diameter_mm - 8.0).abs() < 1.0e-12);
    assert!((flat.stickout_mm - 30.0).abs() < 1.0e-12);
    flat.validate()?;

    let long_flute_ball = ToolSpec::ball_endmill(2, 10.0, 30.0, 12_000.0, 1400.0, 350.0);
    assert!((long_flute_ball.shank_diameter_mm - 10.0).abs() < 1.0e-12);
    assert!((long_flute_ball.stickout_mm - 45.0).abs() < 1.0e-12);
    long_flute_ball.validate()?;

    let bull = ToolSpec::bull_nose_endmill(3, 12.0, 24.0, 2.0, 9_000.0, 1100.0, 250.0);
    assert!((bull.shank_diameter_mm - 12.0).abs() < 1.0e-12);
    assert!((bull.stickout_mm - 36.0).abs() < 1.0e-12);
    bull.validate()?;

    let drill = ToolSpec::twist_drill(4, 6.0, 18.0, 3_500.0, 220.0);
    assert!((drill.shank_diameter_mm - 6.0).abs() < 1.0e-12);
    assert!((drill.stickout_mm - 28.0).abs() < 1.0e-12);
    drill.validate()?;

    let insert = ToolSpec::lathe_insert(5, 0.8, 1_800.0, 200.0);
    assert!((insert.shank_diameter_mm - 1.6).abs() < 1.0e-12);
    assert!((insert.stickout_mm - 22.0).abs() < 1.0e-12);
    insert.validate()?;

    // Builder customization.
    let custom = flat
        .clone()
        .with_shank_and_stickout(10.0, 42.0)
        .with_holder_diameter(32.0);
    assert!((custom.shank_diameter_mm - 10.0).abs() < 1.0e-12);
    assert!((custom.stickout_mm - 42.0).abs() < 1.0e-12);
    assert!((custom.holder_diameter_mm - 32.0).abs() < 1.0e-12);
    custom.validate()?;

    // Validation rejections.
    let short_stickout = flat.clone().with_shank_and_stickout(8.0, 19.5);
    assert!(short_stickout.validate().is_err());

    let zero_stickout = flat.clone().with_shank_and_stickout(8.0, 0.0);
    assert!(zero_stickout.validate().is_err());

    let neg_shank = flat.clone().with_shank_and_stickout(-1.0, 30.0);
    assert!(neg_shank.validate().is_err());

    let non_finite_shank = flat.clone().with_shank_and_stickout(f64::NAN, 30.0);
    assert!(non_finite_shank.validate().is_err());

    let small_holder = flat.with_holder_diameter(4.0);
    assert!(small_holder.validate().is_err());

    Ok(())
}

#[test]
fn tilted_ball_endmill_stamps_cylindrical_flute_above_hemisphere() -> Result<(), CamError> {
    let stock = StockSpec::BoxStock {
        min_mm: [-25.0, -25.0, 0.0],
        max_mm: [35.0, 25.0, 20.0],
    };
    let tilt_rad = 60.0_f64.to_radians();
    let axis = [tilt_rad.sin(), 0.0, tilt_rad.cos()];
    let tip = [0.0, 0.0, 10.0];
    let ball = ToolSpec::ball_endmill(1, 10.0, 25.0, 12_000.0, 800.0, 300.0);
    let op = ToolpathOperation {
        name: "TILTED_BALL_FLUTE".to_string(),
        kind: OperationKind::ParallelSurfaceFinish,
        plane: calibr_cam::MachiningPlane::Xy,
        tool: ball,
        coolant: false,
        safe_z_mm: 30.0,
        moves: vec![
            ToolMove::Rapid { target: tip, axis },
            ToolMove::Linear {
                target: tip,
                feed_mm_min: 800.0,
                axis,
            },
        ],
    };

    let mut grid = DexelGrid::from_stock(&stock, 0.25)?;
    grid.simulate_operation(&op)?;

    // At a cell near (13.0, 0.0) — strictly outside the hemisphere (c_x + r = 9.33 < 12.5) —
    // the exact lower cylindrical flute flank satisfies:
    //   z(cx, cy) = tip_z + (cx - tip_x) / tan(tilt) - sqrt(r^2 - cy^2) / sin(tilt).
    let r = 5.0_f64;
    let mut best_cell: Option<(f64, f64, f64)> = None;
    let mut best_dist2 = f64::INFINITY;
    for iy in 0..grid.ny {
        for ix in 0..grid.nx {
            let [cx, cy] = grid.cell_center_xy(ix, iy);
            let d2 = (cx - 13.0) * (cx - 13.0) + cy * cy;
            if d2 < best_dist2 {
                best_dist2 = d2;
                best_cell = Some((cx, cy, grid.z_top[iy * grid.nx + ix]));
            }
        }
    }
    let (cx, cy, actual_z) = best_cell.ok_or_else(|| {
        CamError::Simulation("dexel grid contained no cells near (13.0, 0.0)".to_string())
    })?;
    assert!(cx > r * tilt_rad.sin() + r + 1.0);
    let expected_z =
        tip[2] + (cx - tip[0]) / tilt_rad.tan() - (r * r - cy * cy).sqrt() / tilt_rad.sin();
    assert!(
        actual_z < 14.0 && (actual_z - expected_z).abs() < 1.0e-4,
        "tilted ball flute at ({cx:.3}, {cy:.3}) should cut to {expected_z:.4}, got {actual_z:.4}"
    );
    Ok(())
}

#[test]
fn dexel_from_stock_in_workplane_matches_analytical_stock_volumes() -> Result<(), CamError> {
    let wp = IndexedWorkPlane {
        name: "TILTED".to_string(),
        origin_mm: [10.0, -5.0, 8.0],
        a_deg: 25.0,
        b_deg: 35.0,
        c_deg: 15.0,
    };

    let box_stock = StockSpec::BoxStock {
        min_mm: [0.0, 0.0, 0.0],
        max_mm: [40.0, 30.0, 20.0],
    };
    let box_grid = DexelGrid::from_stock_in_workplane(&box_stock, &wp, 0.5)?;
    let box_vol = box_grid.initial_volume_mm3()?;
    let box_expected = box_stock.volume_mm3()?;
    let box_err = (box_vol - box_expected).abs() / box_expected;
    assert!(
        box_err < 0.02,
        "tilted BoxStock dexel volume {box_vol:.2} vs analytical {box_expected:.2} (err {:.2}%)",
        box_err * 100.0
    );

    let cyl_stock = StockSpec::CylinderStock {
        center_mm: [0.0, 0.0, 0.0],
        radius_mm: 15.0,
        height_mm: 30.0,
        axis: [0.0, 0.0, 1.0],
    };
    let cyl_grid = DexelGrid::from_stock_in_workplane(&cyl_stock, &wp, 0.4)?;
    let cyl_vol = cyl_grid.initial_volume_mm3()?;
    let cyl_expected = PI * 15.0 * 15.0 * 30.0;
    let cyl_err = (cyl_vol - cyl_expected).abs() / cyl_expected;
    assert!(
        cyl_err < 0.02,
        "tilted CylinderStock dexel volume {cyl_vol:.2} vs analytical {cyl_expected:.2} (err {:.2}%)",
        cyl_err * 100.0
    );

    Ok(())
}

#[test]
fn indexed_dexel_gouge_verification_90_deg_side_face_and_45_deg_plane() -> Result<(), CamError> {
    // 1. 90-degree side-face pocket verification (clean pass + overcut fail + F32 runtime check).
    let (side_model, side_solid) = build_side_pocket_solid()?;
    let side_surface =
        TriangleSurface::from_brep_solid(&side_model, side_solid, TessellationLod::Fine)?;
    let side_stock = StockSpec::BoxStock {
        min_mm: [0.0, 0.0, 0.0],
        max_mm: [60.0, 60.0, 40.0],
    };
    let wp_90 = IndexedWorkPlane {
        name: "RIGHT_90".to_string(),
        origin_mm: [60.0, 30.0, 20.0],
        a_deg: 0.0,
        b_deg: 90.0,
        c_deg: 0.0,
    };
    let endmill = ToolSpec::flat_endmill(1, 6.0, 20.0, 10_000.0, 1_200.0, 300.0);
    let clean_pocket = generate_adaptive_pocket(
        &endmill,
        &AdaptivePocketConfig {
            name: "SIDE_POCKET_CLEAN".to_string(),
            boundary_xy: vec![[-10.0, -15.0], [10.0, -15.0], [10.0, 15.0], [-10.0, 15.0]],
            top_z_mm: 0.0,
            bottom_z_mm: -10.0,
            safe_z_mm: 10.0,
            stepover_mm: 2.5,
            stepdown_mm: 5.0,
            stock_to_leave_mm: 0.0,
            trochoidal_pitch_mm: None,
        },
    )?;
    let clean_90 = IndexedOperation {
        workplane: wp_90.clone(),
        local_operation: clean_pocket,
        clearance_sphere_radius_mm: 100.0,
    };
    let report_90 =
        verify_indexed_operation_gouges(&clean_90, &side_stock, &side_surface, 0.5, 0.02)?;
    assert!(
        report_90.passed,
        "90-deg side pocket clean op gouged: max_gouge={:.4}",
        report_90.max_gouge_mm
    );
    assert!(report_90.removed_volume_mm3 > 5_000.0);

    // Explicit runtime + DType::F32 check (no silent CPU F64 fallback).
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let report_90_f32 = verify_indexed_operation_gouges_with_runtime::<CpuRuntime>(
        &clean_90,
        &side_stock,
        &side_surface,
        0.5,
        0.02,
        &client,
        DType::F32,
    )?;
    assert!(report_90_f32.passed);

    // Intentional 0.40 mm overcut on 90-degree side pocket.
    let overcut_pocket = generate_adaptive_pocket(
        &endmill,
        &AdaptivePocketConfig {
            name: "SIDE_POCKET_OVERCUT".to_string(),
            boundary_xy: vec![[-10.0, -15.0], [10.0, -15.0], [10.0, 15.0], [-10.0, 15.0]],
            top_z_mm: 0.0,
            bottom_z_mm: -10.4,
            safe_z_mm: 10.0,
            stepover_mm: 2.5,
            stepdown_mm: 5.2,
            stock_to_leave_mm: 0.0,
            trochoidal_pitch_mm: None,
        },
    )?;
    let bad_90 = IndexedOperation {
        workplane: wp_90,
        local_operation: overcut_pocket,
        clearance_sphere_radius_mm: 100.0,
    };
    let bad_report_90 =
        verify_indexed_operation_gouges(&bad_90, &side_stock, &side_surface, 0.5, 0.02)?;
    assert!(!bad_report_90.passed);
    assert!(
        (bad_report_90.max_gouge_mm - 0.4).abs() < 0.05,
        "expected ~0.4 mm overcut on 90-deg pocket, got {:.4}",
        bad_report_90.max_gouge_mm
    );
    assert!(bad_report_90.gouge_cell_count > 10);

    // 2. Tilted 45-degree plane verification (clean pass + overcut fail).
    let chamfer_surface = build_chamfered_block_45_surface()?;
    let chamfer_stock = StockSpec::BoxStock {
        min_mm: [0.0, 0.0, 0.0],
        max_mm: [60.0, 40.0, 40.0],
    };
    let wp_45 = IndexedWorkPlane {
        name: "CHAMFER_45".to_string(),
        origin_mm: [45.0, 20.0, 25.0],
        a_deg: 0.0,
        b_deg: 45.0,
        c_deg: 0.0,
    };
    let face_clean = generate_adaptive_pocket(
        &endmill,
        &AdaptivePocketConfig {
            name: "CHAMFER_FACE_CLEAN".to_string(),
            boundary_xy: vec![[-18.0, -18.0], [18.0, -18.0], [18.0, 18.0], [-18.0, 18.0]],
            top_z_mm: 22.0,
            bottom_z_mm: 0.0,
            safe_z_mm: 26.0,
            stepover_mm: 3.0,
            stepdown_mm: 11.0,
            stock_to_leave_mm: 0.0,
            trochoidal_pitch_mm: None,
        },
    )?;
    let clean_45 = IndexedOperation {
        workplane: wp_45.clone(),
        local_operation: face_clean,
        clearance_sphere_radius_mm: 100.0,
    };
    let report_45 =
        verify_indexed_operation_gouges(&clean_45, &chamfer_stock, &chamfer_surface, 0.5, 0.02)?;
    assert!(
        report_45.passed,
        "45-deg chamfer clean op gouged: max_gouge={:.4}",
        report_45.max_gouge_mm
    );
    assert!(report_45.removed_volume_mm3 > 2_000.0);

    let face_overcut = generate_adaptive_pocket(
        &endmill,
        &AdaptivePocketConfig {
            name: "CHAMFER_FACE_OVERCUT".to_string(),
            boundary_xy: vec![[-18.0, -18.0], [18.0, -18.0], [18.0, 18.0], [-18.0, 18.0]],
            top_z_mm: 22.0,
            bottom_z_mm: -0.35,
            safe_z_mm: 26.0,
            stepover_mm: 3.0,
            stepdown_mm: 12.0,
            stock_to_leave_mm: 0.0,
            trochoidal_pitch_mm: None,
        },
    )?;
    let bad_45 = IndexedOperation {
        workplane: wp_45,
        local_operation: face_overcut,
        clearance_sphere_radius_mm: 100.0,
    };
    let bad_report_45 =
        verify_indexed_operation_gouges(&bad_45, &chamfer_stock, &chamfer_surface, 0.5, 0.02)?;
    assert!(!bad_report_45.passed);
    assert!(
        (bad_report_45.max_gouge_mm - 0.35).abs() < 0.05,
        "expected ~0.35 mm overcut on 45-deg plane, got {:.4}",
        bad_report_45.max_gouge_mm
    );
    assert!(bad_report_45.gouge_cell_count > 10);

    Ok(())
}

#[test]
fn collision_checker_catches_shank_holder_rapid_and_indexed_sphere_crashes() -> Result<(), CamError>
{
    // Base block [0, 80] x [0, 60] x [0, 20] with pocket [20, 60] x [15, 45] x [5, 20]
    // and two 6 mm drilled through-holes at (10, 10) and (70, 50).
    let mut base_model = BrepModel::new();
    let base_solid = base_model.make_box([0.0, 0.0, 0.0], [80.0, 60.0, 20.0])?;
    let mut pocket_model = BrepModel::new();
    let pocket_solid = pocket_model.make_box([20.0, 15.0, 5.0], [40.0, 30.0, 17.0])?;
    let (m1, _) = boolean_solids(
        &base_model,
        base_solid,
        &pocket_model,
        pocket_solid,
        BooleanOp::Difference,
    )?;
    let s1 = first_solid(&m1)?;
    let mut h1_model = BrepModel::new();
    let h1_solid = h1_model.make_cylinder([10.0, 10.0, -1.0], [0.0, 0.0, 1.0], 3.0, 22.0)?;
    let (m2, _) = boolean_solids(&m1, s1, &h1_model, h1_solid, BooleanOp::Difference)?;
    let s2 = first_solid(&m2)?;
    let mut h2_model = BrepModel::new();
    let h2_solid = h2_model.make_cylinder([70.0, 50.0, -1.0], [0.0, 0.0, 1.0], 3.0, 22.0)?;
    let (final_model, _) = boolean_solids(&m2, s2, &h2_model, h2_solid, BooleanOp::Difference)?;
    let final_solid = first_solid(&final_model)?;
    let target =
        TriangleSurface::from_brep_solid(&final_model, final_solid, TessellationLod::Fine)?;

    // 1. Clean 3-axis pass (outer contour + drill cycle + explicit drill rapid retract at safe_z = top_z + 2.0).
    let top_z = 20.0;
    let safe_z = top_z + 2.0;
    let clean_endmill = ToolSpec::flat_endmill(1, 6.0, 25.0, 10_000.0, 1_200.0, 300.0);
    let clean_contour = generate_contour_2d(
        &clean_endmill,
        &Contour2dConfig {
            name: "CLEAN_OUTER_CONTOUR".to_string(),
            profile_xy: vec![[0.0, 0.0], [80.0, 0.0], [80.0, 60.0], [0.0, 60.0]],
            side: ContourSide::Outer,
            top_z_mm: top_z,
            bottom_z_mm: 0.0,
            safe_z_mm: safe_z,
            stepdown_mm: 10.0,
            lead_radius_mm: 3.0,
            stock_to_leave_mm: 0.0,
        },
    )?;
    let clean_contour_report = check_toolpath_collisions(&clean_contour, &target, 0.01)?;
    assert!(
        clean_contour_report.passed,
        "clean 3-axis contour failed: {clean_contour_report:?}"
    );
    assert!(
        (clean_contour_report.min_clearance_mm - 2.0).abs() <= 0.1
            || clean_contour_report.min_clearance_mm >= 0.0,
        "unexpected clearance {:.4}",
        clean_contour_report.min_clearance_mm
    );

    let clean_drill = ToolSpec::twist_drill(2, 6.0, 25.0, 3_200.0, 220.0);
    let clean_drill_op = generate_drill_cycles(
        &clean_drill,
        &DrillCycleConfig {
            name: "CLEAN_DRILL".to_string(),
            holes: vec![
                DrillHole {
                    center_xy: [10.0, 10.0],
                    top_z_mm: top_z,
                    depth_mm: 20.0,
                },
                DrillHole {
                    center_xy: [70.0, 50.0],
                    top_z_mm: top_z,
                    depth_mm: 20.0,
                },
            ],
            safe_z_mm: safe_z,
            retract_clearance_mm: 2.0,
            peck_depth_mm: None,
        },
    )?;
    let clean_drill_report = check_toolpath_collisions(&clean_drill_op, &target, 0.01)?;
    assert!(
        clean_drill_report.passed,
        "clean 3-axis drill cycle failed: {clean_drill_report:?}"
    );
    assert!(clean_drill_report.min_clearance_mm > 1.5);

    // Explicit Linear plunge + axial Rapid retract out of the 6 mm hole at safe_z = top_z + 2.0.
    let explicit_drill_retract = ToolpathOperation {
        name: "EXPLICIT_DRILL_RAPID_RETRACT".to_string(),
        kind: OperationKind::DrillCycle,
        plane: calibr_cam::MachiningPlane::Xy,
        tool: clean_drill,
        coolant: false,
        safe_z_mm: safe_z,
        moves: vec![
            ToolMove::Rapid {
                target: [10.0, 10.0, safe_z],
                axis: Z_AXIS,
            },
            ToolMove::Linear {
                target: [10.0, 10.0, 0.0],
                feed_mm_min: 220.0,
                axis: Z_AXIS,
            },
            ToolMove::Rapid {
                target: [10.0, 10.0, safe_z],
                axis: Z_AXIS,
            },
        ],
    };
    let explicit_retract_report =
        check_toolpath_collisions(&explicit_drill_retract, &target, 0.01)?;
    assert!(
        explicit_retract_report.passed,
        "explicit drill rapid retract failed: {explicit_retract_report:?}"
    );
    assert!(explicit_retract_report.min_clearance_mm > 1.5);

    // 2. Deliberate shank collision: 8 mm flute on 15 mm deep pocket with 10 mm shank diameter.
    let short_flute_fat_shank = ToolSpec::flat_endmill(3, 6.0, 8.0, 10_000.0, 1_000.0, 300.0)
        .with_shank_and_stickout(10.0, 30.0);
    let shank_crash_op = generate_contour_2d(
        &short_flute_fat_shank,
        &Contour2dConfig {
            name: "SHANK_CRASH".to_string(),
            profile_xy: vec![[20.0, 15.0], [60.0, 15.0], [60.0, 45.0], [20.0, 45.0]],
            side: ContourSide::Inner,
            top_z_mm: 20.0,
            bottom_z_mm: 5.0,
            safe_z_mm: 25.0,
            stepdown_mm: 15.0,
            lead_radius_mm: 2.0,
            stock_to_leave_mm: 0.0,
        },
    )?;
    let shank_report = check_toolpath_collisions(&shank_crash_op, &target, 0.01)?;
    assert!(!shank_report.passed);
    assert!(shank_report.shank_collision_count > 0);
    assert_eq!(shank_report.holder_collision_count, 0);
    assert_eq!(shank_report.rapid_collision_count, 0);
    assert!(shank_report.min_clearance_mm < -1.5);

    // 3. Deliberate holder collision: stickout 12 mm inside 15 mm deep pocket with 24 mm holder.
    let short_stickout_tool = ToolSpec::flat_endmill(4, 6.0, 10.0, 10_000.0, 1_000.0, 300.0)
        .with_shank_and_stickout(6.0, 12.0)
        .with_holder_diameter(24.0);
    assert!(short_stickout_tool.stickout_mm + DEFAULT_HOLDER_LENGTH_MM > 20.0);
    let holder_crash_op = generate_contour_2d(
        &short_stickout_tool,
        &Contour2dConfig {
            name: "HOLDER_CRASH".to_string(),
            profile_xy: vec![[20.0, 15.0], [60.0, 15.0], [60.0, 45.0], [20.0, 45.0]],
            side: ContourSide::Inner,
            top_z_mm: 20.0,
            bottom_z_mm: 5.0,
            safe_z_mm: 25.0,
            stepdown_mm: 15.0,
            lead_radius_mm: 2.0,
            stock_to_leave_mm: 0.0,
        },
    )?;
    let holder_report = check_toolpath_collisions(&holder_crash_op, &target, 0.01)?;
    assert!(!holder_report.passed);
    assert!(holder_report.holder_collision_count > 0);
    assert!(holder_report.min_clearance_mm < -1.0);

    // 4. Deliberate G0 rapid wall crash.
    let rapid_crash_op = ToolpathOperation {
        name: "RAPID_WALL_CRASH".to_string(),
        kind: OperationKind::Contour2d,
        plane: calibr_cam::MachiningPlane::Xy,
        tool: clean_endmill.clone(),
        coolant: false,
        safe_z_mm: 25.0,
        moves: vec![
            ToolMove::Rapid {
                target: [-10.0, 30.0, 10.0],
                axis: Z_AXIS,
            },
            ToolMove::Rapid {
                target: [90.0, 30.0, 10.0],
                axis: Z_AXIS,
            },
        ],
    };
    let rapid_report = check_toolpath_collisions(&rapid_crash_op, &target, 0.01)?;
    assert!(!rapid_report.passed);
    assert!(rapid_report.rapid_collision_count > 0);
    assert!(rapid_report.min_clearance_mm < -2.0);

    // 5. 3+2 check_indexed_collisions: pass with safe clearance sphere + fail when too small.
    let (idx_model, idx_solid) = build_two_setup_indexed_solid()?;
    let idx_surface =
        TriangleSurface::from_brep_solid(&idx_model, idx_solid, TessellationLod::Fine)?;
    let wp_top = IndexedWorkPlane {
        name: "TOP".to_string(),
        origin_mm: [30.0, 30.0, 40.0],
        a_deg: 0.0,
        b_deg: 0.0,
        c_deg: 0.0,
    };
    let wp_right = IndexedWorkPlane {
        name: "RIGHT_90".to_string(),
        origin_mm: [60.0, 30.0, 20.0],
        a_deg: 0.0,
        b_deg: 90.0,
        c_deg: 0.0,
    };
    let top_pocket = generate_adaptive_pocket(
        &clean_endmill,
        &AdaptivePocketConfig {
            name: "TOP_POCKET".to_string(),
            boundary_xy: vec![[-15.0, -15.0], [15.0, -15.0], [15.0, 15.0], [-15.0, 15.0]],
            top_z_mm: 0.0,
            bottom_z_mm: -6.0,
            safe_z_mm: 10.0,
            stepover_mm: 3.0,
            stepdown_mm: 6.0,
            stock_to_leave_mm: 0.0,
            trochoidal_pitch_mm: None,
        },
    )?;
    let side_pocket = generate_adaptive_pocket(
        &clean_endmill,
        &AdaptivePocketConfig {
            name: "SIDE_POCKET".to_string(),
            boundary_xy: vec![[-10.0, -15.0], [10.0, -15.0], [10.0, 15.0], [-10.0, 15.0]],
            top_z_mm: 0.0,
            bottom_z_mm: -6.0,
            safe_z_mm: 10.0,
            stepover_mm: 3.0,
            stepdown_mm: 6.0,
            stock_to_leave_mm: 0.0,
            trochoidal_pitch_mm: None,
        },
    )?;

    let sphere_center = [30.0, 30.0, 20.0];
    let safe_ops = vec![
        IndexedOperation {
            workplane: wp_top.clone(),
            local_operation: top_pocket.clone(),
            clearance_sphere_radius_mm: 120.0,
        },
        IndexedOperation {
            workplane: wp_right.clone(),
            local_operation: side_pocket.clone(),
            clearance_sphere_radius_mm: 120.0,
        },
    ];
    let safe_indexed_report =
        check_indexed_collisions(&safe_ops, sphere_center, &idx_surface, 0.02)?;
    assert!(
        safe_indexed_report.passed,
        "safe 3+2 indexed collision check failed: {safe_indexed_report:?}"
    );

    let tiny_sphere_ops = vec![
        IndexedOperation {
            workplane: wp_top,
            local_operation: top_pocket,
            clearance_sphere_radius_mm: 10.0,
        },
        IndexedOperation {
            workplane: wp_right,
            local_operation: side_pocket,
            clearance_sphere_radius_mm: 10.0,
        },
    ];
    let bad_indexed_report =
        check_indexed_collisions(&tiny_sphere_ops, sphere_center, &idx_surface, 0.02)?;
    assert!(!bad_indexed_report.passed);
    assert!(bad_indexed_report.rapid_collision_count > 0);
    assert!(bad_indexed_report.min_clearance_mm < -1.0);

    Ok(())
}

#[test]
fn gcode_safety_linter_passes_valid_dialects_and_rejects_defects() -> Result<(), CamError> {
    let endmill = ToolSpec::flat_endmill(1, 6.0, 20.0, 10_000.0, 1_200.0, 300.0);
    let contour = generate_contour_2d(
        &endmill,
        &Contour2dConfig {
            name: "SAFE_CONTOUR".to_string(),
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

    let stock = StockSpec::BoxStock {
        min_mm: [0.0, 0.0, 0.0],
        max_mm: [20.0, 20.0, 5.0],
    };
    let wcs = WorkCoordinateSystem::default();
    let program = CamProgram {
        program_number: 1001,
        name: "THREE_AXIS_SAFE".to_string(),
        wcs,
        stock,
        operations: vec![contour.clone()],
    };

    let all_dialects = [
        PostDialect::Fanuc,
        PostDialect::Haas,
        PostDialect::Siemens,
        PostDialect::LinuxCnc,
        PostDialect::Grbl,
    ];

    for dialect in all_dialects {
        let gcode = post_process_gcode(&program, dialect)?;
        let report = lint_gcode_safety(&gcode, 10.0, false)?;
        assert!(
            report.passed,
            "3-axis lint failed for {dialect:?}: {:?}",
            report.warnings
        );
        assert_eq!(report.min_observed_rapid_z_mm, Some(15.0));
    }

    let indexed_ops = vec![
        IndexedOperation {
            workplane: IndexedWorkPlane::top(),
            local_operation: contour.clone(),
            clearance_sphere_radius_mm: 120.0,
        },
        IndexedOperation {
            workplane: IndexedWorkPlane {
                name: "TILTED_30_45".to_string(),
                origin_mm: [12.0, 8.0, 5.0],
                a_deg: 30.0,
                b_deg: 45.0,
                c_deg: 15.0,
            },
            local_operation: contour,
            clearance_sphere_radius_mm: 120.0,
        },
    ];

    for dialect in all_dialects {
        let gcode = post_process_indexed_gcode(2002, "INDEXED_SAFE", &wcs, &indexed_ops, dialect)?;
        let report = lint_gcode_safety(&gcode, 10.0, true)?;
        assert!(
            report.passed,
            "indexed lint failed for {dialect:?}: {:?}",
            report.warnings
        );
        assert_eq!(report.min_observed_rapid_z_mm, Some(15.0));
    }

    // Synthetic defect 1a: explicit low G00 below min_rapid_z_mm.
    let low_rapid =
        "%\nG90 G21 G54\nG53 G00 Z0.000\nS10000 M03\nG00 X10.000 Y10.000 Z2.000\nM05\nM30\n%\n";
    let r_low = lint_gcode_safety(low_rapid, 10.0, false)?;
    assert!(!r_low.passed);
    assert_eq!(r_low.low_rapid_count, 1);
    assert_eq!(r_low.min_observed_rapid_z_mm, Some(2.0));

    // Synthetic defect 1b: lateral modal G00 XY while current Z is below min_rapid_z_mm.
    let low_modal_xy = "%\nG90 G21 G54\nG53 G00 Z0.000\nS10000 M03\nG00 X0.000 Y0.000 Z15.000\nG01 Z-2.000 F300.0\nG00 X20.000 Y20.000\nM05\nM30\n%\n";
    let r_modal_xy = lint_gcode_safety(low_modal_xy, 10.0, false)?;
    assert!(!r_modal_xy.passed);
    assert_eq!(r_modal_xy.low_rapid_count, 1);
    assert_eq!(r_modal_xy.min_observed_rapid_z_mm, Some(-2.0));

    // Synthetic defect 2: spindle-off G01.
    let spindle_off_cut =
        "%\nG90 G21 G54\nG53 G00 Z0.000\nG00 X0.000 Y0.000 Z15.000\nG01 X10.000 F500.0\nM30\n%\n";
    let r_spindle_off = lint_gcode_safety(spindle_off_cut, 10.0, false)?;
    assert!(!r_spindle_off.passed);
    assert_eq!(r_spindle_off.spindle_off_cut_count, 1);

    // Synthetic defect 3a: unbalanced G68.2 without G69.
    let unbalanced_g68 = "%\nG90 G21 G54\nG28 G91 Z0.000\nG90\nG68.2 X0 Y0 Z0 I30 J0 K0\nS10000 M03\nG00 X0 Y0 Z15\nG01 X10 F500\nM05\nM30\n%\n";
    let r_g68 = lint_gcode_safety(unbalanced_g68, 10.0, true)?;
    assert!(!r_g68.passed);
    assert_eq!(r_g68.unbalanced_workplane_count, 1);

    // Synthetic defect 3b: unbalanced CYCLE800(...) without CYCLE800().
    let unbalanced_cycle800 = "%\nG90 G21 G54\nSUPA G00 Z0.000 D0\nCYCLE800(1,\"TABLE\",100000,57,0,0,0,30,0,0,0,0,0,-1)\nS10000 M03\nG00 X0 Y0 Z15\nG01 X10 F500\nM05\nM30\n%\n";
    let r_c800 = lint_gcode_safety(unbalanced_cycle800, 10.0, true)?;
    assert!(!r_c800.passed);
    assert_eq!(r_c800.unbalanced_workplane_count, 1);

    // Synthetic defect 4: missing safe retract before rotary indexing.
    let missing_retract_idx = "%\nG90 G21 G54\nG53 G00 Z0.000\nS10000 M03\nG00 X0 Y0 Z15\nG01 X10 F500\nM05\nG68.2 X0 Y0 Z0 I30 J0 K0\nG00 A30.000\nG69\nM30\n%\n";
    let r_no_retract = lint_gcode_safety(missing_retract_idx, 10.0, true)?;
    assert!(!r_no_retract.passed);
    assert!(r_no_retract.missing_safe_retract_before_index_count >= 1);

    // Synthetic defect 5a: missing M05 before M30.
    let missing_m05 =
        "%\nG90 G21 G54\nG53 G00 Z0.000\nS10000 M03\nG00 X0 Y0 Z15\nG01 X10 F500\nM30\n%\n";
    let r_no_m05 = lint_gcode_safety(missing_m05, 10.0, false)?;
    assert!(!r_no_m05.passed);
    assert!(r_no_m05.missing_spindle_stop);

    // Synthetic defect 5b: missing M09 before M30.
    let missing_m09 = "%\nG90 G21 G54\nG53 G00 Z0.000\nS10000 M03\nM08\nG00 X0 Y0 Z15\nG01 X10 F500\nM05\nM30\n%\n";
    let r_no_m09 = lint_gcode_safety(missing_m09, 10.0, false)?;
    assert!(!r_no_m09.passed);
    assert!(r_no_m09.missing_coolant_off);

    Ok(())
}
