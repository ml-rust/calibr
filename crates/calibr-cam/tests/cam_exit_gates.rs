//! Analytical and exit-gate tests for `calibr-cam`.

use std::f64::consts::PI;

use cadr::brep::{BooleanOp, BrepModel, SolidId, TessellationLod, boolean_solids, make_sphere};
use calibr_cam::{
    AdaptivePocketConfig, CamError, CamProgram, Contour2dConfig, ContourSide, DexelGrid,
    DrillCycleConfig, DrillHole, LatheProfilePoint, LatheTurningConfig, MachiningPlane,
    ParallelFinishConfig, PostDialect, StockSpec, ToolKind, ToolMove, ToolSpec, TriangleSurface,
    WorkCoordinateSystem, WorkOffset, generate_adaptive_pocket, generate_contour_2d,
    generate_drill_cycles, generate_lathe_turning, generate_parallel_surface_finish,
    post_process_gcode, validate_gcode, verify_toolpath_gouges,
};

fn first_solid(model: &BrepModel) -> Result<SolidId, CamError> {
    model
        .solids
        .iter()
        .next()
        .map(|(id, _)| id)
        .ok_or_else(|| CamError::InvalidGeometry("boolean produced no solid".to_string()))
}

fn build_machined_bracket_solid() -> Result<(BrepModel, SolidId), CamError> {
    // Base block: 80 x 60 x 20 mm (x in [0, 80], y in [0, 60], z in [0, 20]).
    let mut base_model = BrepModel::new();
    let base_solid = base_model.make_box([0.0, 0.0, 0.0], [80.0, 60.0, 20.0])?;

    // Pocket cutter volume: 40 x 30 x 12 mm (x in [20, 60], y in [15, 45], z in [10, 22]).
    let mut pocket_model = BrepModel::new();
    let pocket_solid = pocket_model.make_box([20.0, 15.0, 10.0], [40.0, 30.0, 12.0])?;

    let (with_pocket_model, _) = boolean_solids(
        &base_model,
        base_solid,
        &pocket_model,
        pocket_solid,
        BooleanOp::Difference,
    )?;
    let with_pocket_solid = first_solid(&with_pocket_model)?;

    // Two mounting through-holes of diameter 6 mm at (10, 10) and (70, 50).
    let mut hole1_model = BrepModel::new();
    let hole1_solid = hole1_model.make_cylinder([10.0, 10.0, -1.0], [0.0, 0.0, 1.0], 3.0, 22.0)?;
    let (m1, _) = boolean_solids(
        &with_pocket_model,
        with_pocket_solid,
        &hole1_model,
        hole1_solid,
        BooleanOp::Difference,
    )?;
    let s1 = first_solid(&m1)?;

    let mut hole2_model = BrepModel::new();
    let hole2_solid = hole2_model.make_cylinder([70.0, 50.0, -1.0], [0.0, 0.0, 1.0], 3.0, 22.0)?;
    let (final_model, _) =
        boolean_solids(&m1, s1, &hole2_model, hole2_solid, BooleanOp::Difference)?;
    let final_solid = first_solid(&final_model)?;

    Ok((final_model, final_solid))
}

#[test]
fn bracket_pocket_contour_drill_zero_gouges_and_volume_accuracy() -> Result<(), CamError> {
    let (bracket_model, bracket_solid) = build_machined_bracket_solid()?;
    let target_surface =
        TriangleSurface::from_brep_solid(&bracket_model, bracket_solid, TessellationLod::Fine)?;

    let endmill = ToolSpec::flat_endmill(1, 6.0, 24.0, 12_000.0, 1_500.0, 350.0);
    let drill = ToolSpec::twist_drill(2, 6.0, 30.0, 3_200.0, 220.0);

    let pocket_op = generate_adaptive_pocket(
        &endmill,
        &AdaptivePocketConfig {
            name: "BRACKET POCKET".to_string(),
            boundary_xy: vec![[20.0, 15.0], [60.0, 15.0], [60.0, 45.0], [20.0, 45.0]],
            top_z_mm: 20.0,
            bottom_z_mm: 10.0,
            safe_z_mm: 30.0,
            stepover_mm: 2.5,
            stepdown_mm: 5.0,
            stock_to_leave_mm: 0.0,
            trochoidal_pitch_mm: Some(6.0),
        },
    )?;

    let contour_op = generate_contour_2d(
        &endmill,
        &Contour2dConfig {
            name: "BRACKET OUTER CONTOUR".to_string(),
            profile_xy: vec![[0.0, 0.0], [80.0, 0.0], [80.0, 60.0], [0.0, 60.0]],
            side: ContourSide::Outer,
            top_z_mm: 20.0,
            bottom_z_mm: 0.0,
            safe_z_mm: 30.0,
            stepdown_mm: 10.0,
            lead_radius_mm: 4.0,
            stock_to_leave_mm: 0.0,
        },
    )?;

    let drill_op = generate_drill_cycles(
        &drill,
        &DrillCycleConfig {
            name: "MOUNTING HOLES PECK".to_string(),
            holes: vec![
                DrillHole {
                    center_xy: [10.0, 10.0],
                    top_z_mm: 20.0,
                    depth_mm: 20.0,
                },
                DrillHole {
                    center_xy: [70.0, 50.0],
                    top_z_mm: 20.0,
                    depth_mm: 20.0,
                },
            ],
            safe_z_mm: 30.0,
            retract_clearance_mm: 2.0,
            peck_depth_mm: Some(4.0),
        },
    )?;

    // 1. Pocket-only material removal volume accuracy (< 2% against 40 x 30 x 10 = 12,000 mm^3).
    let pocket_stock = StockSpec::BoxStock {
        min_mm: [0.0, 0.0, 0.0],
        max_mm: [80.0, 60.0, 20.0],
    };
    let mut pocket_dexel = DexelGrid::from_stock(&pocket_stock, 0.5)?;
    pocket_dexel.simulate_operation(&pocket_op)?;
    let removed_pocket = pocket_dexel.removed_volume_mm3()?;
    let analytical_pocket_vol = 40.0 * 30.0 * 10.0;
    let rel_err = (removed_pocket - analytical_pocket_vol).abs() / analytical_pocket_vol;
    assert!(
        rel_err < 0.02,
        "pocket removed volume {removed_pocket:.2} mm^3 vs analytical {analytical_pocket_vol:.2} mm^3 (err {:.3}% >= 2%)",
        rel_err * 100.0
    );

    // 2. Full bracket program (pocket + outer contour + peck drill) gouge verification.
    let full_stock = StockSpec::BoxStock {
        min_mm: [-6.0, -6.0, 0.0],
        max_mm: [86.0, 66.0, 20.0],
    };
    let program = CamProgram {
        program_number: 1001,
        name: "MACHINED BRACKET".to_string(),
        wcs: WorkCoordinateSystem {
            offset: WorkOffset::G54,
            origin_mm: [0.0, 0.0, 0.0],
            orientation_deg: [0.0, 0.0, 0.0],
        },
        stock: full_stock,
        operations: vec![pocket_op, contour_op, drill_op],
    };

    let mut dexel = DexelGrid::from_stock(&full_stock, 0.5)?;
    dexel.simulate_program(&program)?;
    let report = verify_toolpath_gouges(&dexel, &target_surface, 0.01)?;

    assert!(
        report.passed,
        "bracket gouge check failed: max_gouge_mm = {:.6}, gouge_cells = {}",
        report.max_gouge_mm, report.gouge_cell_count
    );
    assert!(
        report.max_gouge_mm <= 0.01,
        "expected max_gouge_mm <= 0.01, got {:.6}",
        report.max_gouge_mm
    );
    assert_eq!(report.gouge_cell_count, 0);
    assert!(report.removed_volume_mm3 > analytical_pocket_vol);

    // 3. Post-process across all 4 controller dialects and validate syntax.
    for dialect in [
        PostDialect::Fanuc,
        PostDialect::Haas,
        PostDialect::Siemens,
        PostDialect::Grbl,
    ] {
        let gcode = post_process_gcode(&program, dialect)?;
        let summary = validate_gcode(&gcode)?;
        assert!(summary.has_percent_framing, "{dialect:?} missing % framing");
        assert!(summary.has_program_end, "{dialect:?} missing M30");
        assert!(summary.has_safe_retract, "{dialect:?} missing safe retract");
        assert!(summary.g_codes.contains("G90"), "{dialect:?} missing G90");
        assert!(summary.g_codes.contains("G21"), "{dialect:?} missing G21");
        assert!(summary.g_codes.contains("G54"), "{dialect:?} missing G54");
        assert!(summary.g_codes.contains("G00"), "{dialect:?} missing G00");
        assert!(summary.g_codes.contains("G01"), "{dialect:?} missing G01");
        assert!(
            summary.g_codes.contains("G02") || summary.g_codes.contains("G03"),
            "{dialect:?} missing arc code G02/G03"
        );
        assert!(summary.m_codes.contains("M03"), "{dialect:?} missing M03");
        assert!(summary.m_codes.contains("M05"), "{dialect:?} missing M05");
        assert!(summary.m_codes.contains("M06"), "{dialect:?} missing M06");
        assert!(summary.m_codes.contains("M08"), "{dialect:?} missing M08");
        assert!(summary.m_codes.contains("M09"), "{dialect:?} missing M09");
        assert!(summary.m_codes.contains("M30"), "{dialect:?} missing M30");

        if dialect != PostDialect::Grbl {
            assert!(
                summary.g_codes.contains("G83"),
                "{dialect:?} missing peck drill cycle G83"
            );
            assert!(
                summary.g_codes.contains("G80"),
                "{dialect:?} missing drill cycle cancel G80"
            );
        }
    }

    Ok(())
}

#[test]
fn five_axis_dome_ball_endmill_finishing_zero_gouges_and_unit_vectors() -> Result<(), CamError> {
    let radius = 20.0;
    let (sphere_model, sphere_solid) = make_sphere(radius)?;
    let dome_surface =
        TriangleSurface::from_brep_solid(&sphere_model, sphere_solid, TessellationLod::Fine)?;

    let ball_mill = ToolSpec::ball_endmill(3, 6.0, 20.0, 16_000.0, 1_800.0, 400.0);
    let finish_op = generate_parallel_surface_finish(
        &ball_mill,
        &dome_surface,
        &ParallelFinishConfig {
            name: "FIVE AXIS DOME FINISH".to_string(),
            stepover_mm: 2.0,
            sample_step_mm: 1.5,
            scan_angle_deg: 0.0,
            safe_z_mm: 30.0,
            stock_to_leave_mm: 0.0,
            lead_angle_deg: 8.0,
            tilt_angle_deg: 4.0,
            five_axis_normal_follow: true,
            min_z_mm: Some(0.0),
        },
    )?;

    // Check every tool-axis vector is unit length and 5-axis tilting actually occurs.
    let mut tilted_count = 0_usize;
    for mv in &finish_op.moves {
        let a = mv.axis();
        let norm = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        assert!(
            (norm - 1.0).abs() < 1.0e-6,
            "tool axis {a:?} is not unit length (norm = {norm})"
        );
        if a[2] < 0.98 {
            tilted_count += 1;
        }
    }
    assert!(
        tilted_count > 10,
        "expected 5-axis tilted vectors over curved dome, got only {tilted_count}"
    );

    // Dexel simulation over upper hemisphere dome stock.
    let dome_stock = StockSpec::BoxStock {
        min_mm: [-22.0, -22.0, 0.0],
        max_mm: [22.0, 22.0, 22.0],
    };
    let mut dexel = DexelGrid::from_stock(&dome_stock, 0.5)?;
    dexel.simulate_operation(&finish_op)?;
    let report = verify_toolpath_gouges(&dexel, &dome_surface, 0.01)?;

    assert!(
        report.passed,
        "5-axis dome gouge check failed: max_gouge_mm = {:.6}, gouge_cells = {}",
        report.max_gouge_mm, report.gouge_cell_count
    );
    assert!(report.max_gouge_mm <= 0.01);
    assert_eq!(report.gouge_cell_count, 0);
    assert!(report.removed_volume_mm3 > 5_000.0);

    // Post-process 5-axis program and confirm B/C rotary words appear with zero NaNs.
    let program = CamProgram {
        program_number: 2002,
        name: "FIVE AXIS DOME".to_string(),
        wcs: WorkCoordinateSystem::default(),
        stock: dome_stock,
        operations: vec![finish_op],
    };
    let gcode = post_process_gcode(&program, PostDialect::Haas)?;
    let summary = validate_gcode(&gcode)?;
    assert!(summary.has_percent_framing);
    assert!(summary.has_program_end);
    assert!(gcode.contains(" B"), "expected 5-axis B rotary word");
    assert!(gcode.contains(" C"), "expected 5-axis C rotary word");

    Ok(())
}

#[test]
fn lathe_stepped_shaft_emits_valid_g18_xz_gcode() -> Result<(), CamError> {
    let insert = ToolSpec::lathe_insert(4, 0.4, 1_800.0, 180.0);
    let lathe_op = generate_lathe_turning(
        &insert,
        &LatheTurningConfig {
            name: "STEPPED SHAFT OD TURN".to_string(),
            profile: vec![
                LatheProfilePoint {
                    z_mm: 0.0,
                    radius_mm: 10.0,
                },
                LatheProfilePoint {
                    z_mm: -25.0,
                    radius_mm: 10.0,
                },
                LatheProfilePoint {
                    z_mm: -25.0,
                    radius_mm: 15.0,
                },
                LatheProfilePoint {
                    z_mm: -55.0,
                    radius_mm: 15.0,
                },
                LatheProfilePoint {
                    z_mm: -55.0,
                    radius_mm: 20.0,
                },
                LatheProfilePoint {
                    z_mm: -80.0,
                    radius_mm: 20.0,
                },
            ],
            stock_radius_mm: 22.0,
            stock_z_min_mm: -85.0,
            stock_z_max_mm: 0.0,
            depth_of_cut_mm: 2.0,
            finish_allowance_mm: 0.5,
            retract_clearance_mm: 2.0,
            rough_feed_mm_min: 220.0,
            finish_feed_mm_min: 110.0,
        },
    )?;

    assert_eq!(lathe_op.plane, MachiningPlane::Xz);
    let cutting_moves = lathe_op.moves.iter().filter(|m| m.is_cutting()).count();
    assert!(cutting_moves >= 12, "expected rough + finish lathe moves");

    let stock = StockSpec::CylinderStock {
        center_mm: [0.0, 0.0, -85.0],
        radius_mm: 22.0,
        height_mm: 85.0,
        axis: [0.0, 0.0, 1.0],
    };
    let program = CamProgram {
        program_number: 3003,
        name: "STEPPED SHAFT".to_string(),
        wcs: WorkCoordinateSystem::default(),
        stock,
        operations: vec![lathe_op],
    };

    for dialect in [
        PostDialect::Fanuc,
        PostDialect::Haas,
        PostDialect::Siemens,
        PostDialect::Grbl,
    ] {
        let gcode = post_process_gcode(&program, dialect)?;
        let summary = validate_gcode(&gcode)?;
        assert!(summary.g_codes.contains("G18"), "{dialect:?} missing G18");
        assert!(summary.has_program_end);
        assert!(summary.has_safe_retract);
        // Lathe G18 XZ blocks must not contain Y coordinates.
        for line in gcode.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("G00") || trimmed.starts_with("G01") {
                assert!(
                    !trimmed.contains(" Y"),
                    "unexpected Y coordinate in G18 lathe move: {trimmed}"
                );
            }
        }
    }

    Ok(())
}

#[test]
fn intentional_gouge_is_detected_by_dexel_verifier() -> Result<(), CamError> {
    let mut model = BrepModel::new();
    let solid = model.make_box([0.0, 0.0, 0.0], [40.0, 40.0, 10.0])?;
    let target = TriangleSurface::from_brep_solid(&model, solid, TessellationLod::Fine)?;

    let stock = StockSpec::BoxStock {
        min_mm: [0.0, 0.0, 0.0],
        max_mm: [40.0, 40.0, 12.0],
    };
    let tool = ToolSpec::flat_endmill(1, 6.0, 20.0, 10_000.0, 1_000.0, 300.0);

    // Intentionally plunge 0.25 mm into the top face (z = 9.75 < 10.0).
    let gouging_op = calibr_cam::ToolpathOperation {
        name: "INTENTIONAL GOUGE".to_string(),
        kind: calibr_cam::OperationKind::AdaptivePocket,
        plane: MachiningPlane::Xy,
        tool,
        coolant: false,
        safe_z_mm: 20.0,
        moves: vec![
            ToolMove::Rapid {
                target: [15.0, 20.0, 20.0],
                axis: [0.0, 0.0, 1.0],
            },
            ToolMove::Linear {
                target: [15.0, 20.0, 9.75],
                feed_mm_min: 300.0,
                axis: [0.0, 0.0, 1.0],
            },
            ToolMove::Linear {
                target: [25.0, 20.0, 9.75],
                feed_mm_min: 1_000.0,
                axis: [0.0, 0.0, 1.0],
            },
        ],
    };

    let mut dexel = DexelGrid::from_stock(&stock, 0.5)?;
    dexel.simulate_operation(&gouging_op)?;
    let report = verify_toolpath_gouges(&dexel, &target, 0.01)?;

    assert!(!report.passed);
    assert!(
        (report.max_gouge_mm - 0.25).abs() < 1.0e-3,
        "expected ~0.25 mm gouge, got {:.6}",
        report.max_gouge_mm
    );
    assert!(report.gouge_cell_count > 10);

    Ok(())
}

#[test]
fn tool_tip_profiles_and_stock_volumes_match_analytical_formulas() -> Result<(), CamError> {
    let flat = ToolSpec::flat_endmill(1, 10.0, 25.0, 8_000.0, 1_000.0, 250.0);
    assert_eq!(flat.tip_z_offset(0.0), Some(0.0));
    assert_eq!(flat.tip_z_offset(5.0), Some(0.0));
    assert_eq!(flat.tip_z_offset(5.1), None);

    let ball = ToolSpec::ball_endmill(2, 10.0, 25.0, 12_000.0, 1_200.0, 300.0);
    assert_eq!(ball.tip_z_offset(0.0), Some(0.0));
    let mid_dz = ball.tip_z_offset(3.0).ok_or_else(|| {
        CamError::InvalidParameter("expected valid ball offset at r=3".to_string())
    })?;
    assert!((mid_dz - 1.0).abs() < 1.0e-9);
    assert_eq!(ball.tip_z_offset(5.0), Some(5.0));

    let bull = ToolSpec::bull_nose_endmill(3, 10.0, 25.0, 2.0, 10_000.0, 1_100.0, 250.0);
    assert_eq!(bull.tip_z_offset(3.0), Some(0.0));
    let rim_dz = bull.tip_z_offset(5.0).ok_or_else(|| {
        CamError::InvalidParameter("expected valid bull-nose offset at r=5".to_string())
    })?;
    assert!((rim_dz - 2.0).abs() < 1.0e-9);

    let drill = ToolSpec::twist_drill(4, 8.0, 40.0, 2_800.0, 180.0);
    let drill_rim = drill.tip_z_offset(4.0).ok_or_else(|| {
        CamError::InvalidParameter("expected valid drill offset at r=4".to_string())
    })?;
    let expected_point_len = 4.0 / 59.0_f64.to_radians().tan();
    assert!((drill_rim - expected_point_len).abs() < 1.0e-9);

    let cyl_stock = StockSpec::CylinderStock {
        center_mm: [0.0, 0.0, 0.0],
        radius_mm: 15.0,
        height_mm: 40.0,
        axis: [0.0, 0.0, 1.0],
    };
    let expected_cyl_vol = PI * 15.0 * 15.0 * 40.0;
    assert!((cyl_stock.volume_mm3()? - expected_cyl_vol).abs() < 1.0e-6);

    // Invalid corner radius on flat endmill must be rejected.
    let mut bad_tool = flat;
    bad_tool.corner_radius_mm = 1.0;
    assert_eq!(bad_tool.kind, ToolKind::FlatEndMill);
    assert!(bad_tool.validate().is_err());

    Ok(())
}

#[test]
fn inner_contour_and_spot_drill_with_g56_offset() -> Result<(), CamError> {
    let endmill = ToolSpec::flat_endmill(5, 6.0, 20.0, 10_000.0, 1_200.0, 300.0);
    let drill = ToolSpec::twist_drill(6, 5.0, 25.0, 3_600.0, 200.0);

    let inner_op = generate_contour_2d(
        &endmill,
        &Contour2dConfig {
            name: "INNER WINDOW CONTOUR".to_string(),
            profile_xy: vec![[10.0, 10.0], [50.0, 10.0], [50.0, 40.0], [10.0, 40.0]],
            side: ContourSide::Inner,
            top_z_mm: 15.0,
            bottom_z_mm: 5.0,
            safe_z_mm: 25.0,
            stepdown_mm: 5.0,
            lead_radius_mm: 3.0,
            stock_to_leave_mm: 0.0,
        },
    )?;

    let spot_op = generate_drill_cycles(
        &drill,
        &DrillCycleConfig {
            name: "SPOT DRILL HOLES".to_string(),
            holes: vec![DrillHole {
                center_xy: [30.0, 25.0],
                top_z_mm: 15.0,
                depth_mm: 4.0,
            }],
            safe_z_mm: 25.0,
            retract_clearance_mm: 2.0,
            peck_depth_mm: None,
        },
    )?;

    let stock = StockSpec::BoxStock {
        min_mm: [0.0, 0.0, 0.0],
        max_mm: [60.0, 50.0, 15.0],
    };
    let program = CamProgram {
        program_number: 4004,
        name: "INNER CONTOUR AND SPOT".to_string(),
        wcs: WorkCoordinateSystem {
            offset: WorkOffset::G56,
            origin_mm: [100.0, 50.0, 0.0],
            orientation_deg: [0.0, 0.0, 0.0],
        },
        stock,
        operations: vec![inner_op, spot_op],
    };

    let gcode = post_process_gcode(&program, PostDialect::Fanuc)?;
    let summary = validate_gcode(&gcode)?;
    assert!(summary.g_codes.contains("G56"));
    assert!(summary.g_codes.contains("G81"));
    assert!(summary.g_codes.contains("G80"));
    assert!(summary.g_codes.contains("G02"));
    assert!(summary.has_percent_framing);
    assert!(summary.has_program_end);

    // Negative test: validate_gcode must reject NaN literals and invalid addresses.
    assert!(validate_gcode("%\nG01 XNaN Y0.0\nM30\n%").is_err());
    assert!(validate_gcode("%\nG01 W10.0\nM30\n%").is_err());

    Ok(())
}
