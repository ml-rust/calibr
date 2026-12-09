//! 3+2 indexed CNC CAM toolpath generation, `numr` dexel gouge verification,
//! tool/holder collision checks, and Haas G-code post-processing + safety linting.

use std::f64::consts::TAU;
use std::fs;
use std::path::{Path, PathBuf};

use cadr::brep::TessellationLod;
use calibr::cam::{
    AdaptivePocketConfig, CollisionReport, Contour2dConfig, ContourSide, DrillCycleConfig,
    DrillHole, GcodeLintReport, GougeReport, IndexedOperation, IndexedWorkPlane, MachiningPlane,
    OperationKind, ParallelFinishConfig, PostDialect, StockSpec, ToolMove, ToolpathOperation,
    TriangleSurface, WorkCoordinateSystem, Z_AXIS, check_indexed_collisions,
    generate_adaptive_pocket, generate_contour_2d, generate_drill_cycles,
    generate_parallel_surface_finish, lint_gcode_safety, post_process_indexed_gcode,
    verify_indexed_operation_gouges_with_runtime,
};
use numr::dtype::DType;
use numr::ops::{BinaryOps, ReduceOps, ScalarOps};
use numr::runtime::Runtime;
use serde::{Deserialize, Serialize};

use super::geometry::{
    ImpellerEvalResult, PumpAssemblyResult, blade_radial_bounds, eval_blade_camber_at_twist,
};
use super::params::{HousingParams, ImpellerParams, ImpellerToolLibrary};
use crate::error::BenchError;

/// Complete CAM verification, collision, G-code lint, and exported NC program output.
#[derive(Debug, Clone)]
pub struct CamSetupResult {
    /// Impeller indexed operations (`T1` adaptive channel pockets + `T2` 3+2 ball finishing).
    pub impeller_ops: Vec<IndexedOperation>,
    /// Housing indexed operations (`T3` O-ring groove + `T4` 8xM8 bolt circle + `T1` flipped bearing bore).
    pub housing_ops: Vec<IndexedOperation>,
    /// Impeller target surface mesh used for gouge and collision verification.
    pub impeller_surface: TriangleSurface,
    /// Housing target surface mesh used for gouge and collision verification.
    pub housing_surface: TriangleSurface,
    /// Maximum dexel gouge depth across all impeller operations (mm).
    pub impeller_max_gouge_mm: f64,
    /// Maximum dexel gouge depth across all housing operations (mm).
    pub housing_max_gouge_mm: f64,
    /// Total gouge cells across both setups (`0` required).
    pub total_gouge_cells: usize,
    /// Tool/shank/holder/rapid collision report for the impeller setup.
    pub impeller_collision: CollisionReport,
    /// Tool/shank/holder/rapid collision report for the housing setup.
    pub housing_collision: CollisionReport,
    /// Generated Haas 5-axis indexed G-code for the impeller.
    pub impeller_gcode: String,
    /// Generated Haas 3+2 G-code for the bolted housing.
    pub housing_gcode: String,
    /// Safety lint report on [`Self::impeller_gcode`].
    pub impeller_lint: GcodeLintReport,
    /// Safety lint report on [`Self::housing_gcode`].
    pub housing_lint: GcodeLintReport,
    /// Written impeller `.nc` path, if `out_dir` was supplied.
    pub impeller_nc_path: Option<PathBuf>,
    /// Written housing `.nc` path, if `out_dir` was supplied.
    pub housing_nc_path: Option<PathBuf>,
}

/// Compact serializable CAM summary recorded in `benchmark-report.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CamSummaryMetrics {
    /// Number of indexed CAM operations across impeller and housing setups.
    pub total_operations: usize,
    /// Worst-case dexel gouge across all operations in millimeters.
    pub max_gouge_mm: f64,
    /// Total gouged dexel grid cells (`0` target).
    pub total_gouge_cells: usize,
    /// Total shank, holder, and rapid collisions across both setups (`0` target).
    pub total_collisions: usize,
    /// Minimum observed tool/holder clearance in millimeters.
    pub min_clearance_mm: f64,
    /// Total post-processed Haas G-code line count.
    pub total_gcode_lines: usize,
    /// True when both Haas NC programs passed `lint_gcode_safety`.
    pub lint_all_passed: bool,
}

/// Input bundle for generating, verifying, and post-processing impeller and housing CAM setups.
pub struct CamSuiteInput<'a> {
    /// Impeller dimensions for the active design step.
    pub imp_params: &'a ImpellerParams,
    /// Bolted volute housing and bearing seat dimensions.
    pub housing_params: &'a HousingParams,
    /// Configured CNC endmill and drill magazine (`T1..T4`).
    pub tools: &'a ImpellerToolLibrary,
    /// Evaluated impeller B-Rep body and provenance.
    pub imp_eval: &'a ImpellerEvalResult,
    /// Evaluated pump assembly containing the housing solid.
    pub assembly: &'a PumpAssemblyResult,
    /// Optional output directory for exported Haas `.nc` files.
    pub out_dir: Option<&'a Path>,
    /// File and program tag identifying the workflow step (e.g. `"step1"`).
    pub tag: &'a str,
}

/// Generates, dexel-verifies, collision-checks, post-processes, and safety-lints all CAM
/// toolpaths for the impeller (`T1` adaptive + `T2` 3+2 parallel ball) and housing
/// (`T3` O-ring groove + `T4` peck drilling + `T1` flipped bearing bore).
pub fn run_impeller_cam_suite<R>(
    input: &CamSuiteInput<'_>,
    client: &R::Client,
    dtype: DType,
) -> Result<CamSetupResult, BenchError>
where
    R: Runtime<DType = DType>,
    R::Client: BinaryOps<R> + ReduceOps<R> + ScalarOps<R>,
{
    let imp_params = input.imp_params;
    let housing_params = input.housing_params;
    let tools = input.tools;
    let imp_eval = input.imp_eval;
    let assembly = input.assembly;
    let out_dir = input.out_dir;
    let tag = input.tag;
    let impeller_surface = TriangleSurface::from_brep_solid(
        &imp_eval.body.solid.model,
        imp_eval.body.solid.solid,
        TessellationLod::Fine,
    )?;
    let housing_surface = TriangleSurface::from_brep_solid(
        &assembly.housing.solid.model,
        assembly.housing.solid.solid,
        TessellationLod::Fine,
    )?;

    let impeller_ops = build_impeller_indexed_ops(imp_params, tools, &impeller_surface)?;
    let housing_ops = build_housing_indexed_ops(imp_params, housing_params, tools)?;

    let imp_stock = StockSpec::CylinderStock {
        center_mm: [0.0, 0.0, 0.0],
        radius_mm: 0.5 * imp_params.od_mm + 1.5,
        height_mm: imp_params.hub_len_mm + 1.5,
        axis: [0.0, 0.0, 1.0],
    };

    let z_mate = imp_params.backplate_t_mm + imp_params.blade_height_inlet_mm + 2.5;
    let z_rear_end = -housing_params.impeller_clearance_mm - 11.5 - housing_params.bearing_depth_mm;
    let hsg_stock = StockSpec::CylinderStock {
        center_mm: [0.0, 0.0, z_rear_end - 0.5],
        radius_mm: 0.5 * housing_params.flange_od_mm + 1.5,
        height_mm: z_mate - z_rear_end + 1.5,
        axis: [0.0, 0.0, 1.0],
    };

    let mut impeller_max_gouge_mm = 0.0_f64;
    let mut housing_max_gouge_mm = 0.0_f64;
    let mut total_gouge_cells = 0_usize;

    for op in &impeller_ops {
        let rep: GougeReport = verify_indexed_operation_gouges_with_runtime::<R>(
            op,
            &imp_stock,
            &impeller_surface,
            1.0,
            0.05,
            client,
            dtype,
        )?;
        impeller_max_gouge_mm = impeller_max_gouge_mm.max(rep.max_gouge_mm);
        total_gouge_cells += rep.gouge_cell_count;
    }

    for op in &housing_ops {
        let rep: GougeReport = verify_indexed_operation_gouges_with_runtime::<R>(
            op,
            &hsg_stock,
            &housing_surface,
            1.0,
            0.05,
            client,
            dtype,
        )?;
        housing_max_gouge_mm = housing_max_gouge_mm.max(rep.max_gouge_mm);
        total_gouge_cells += rep.gouge_cell_count;
    }

    let impeller_collision =
        check_indexed_collisions(&impeller_ops, [0.0, 0.0, 16.0], &impeller_surface, 0.05)?;
    let housing_collision =
        check_indexed_collisions(&housing_ops, [0.0, 0.0, 5.0], &housing_surface, 0.05)?;

    let wcs = WorkCoordinateSystem::default();
    let impeller_gcode = post_process_indexed_gcode(
        1001,
        &format!("IMPELLER-{tag}-{}B", imp_params.blade_count),
        &wcs,
        &impeller_ops,
        PostDialect::Haas,
    )?;
    let housing_gcode = post_process_indexed_gcode(
        1002,
        &format!("HOUSING-{tag}"),
        &wcs,
        &housing_ops,
        PostDialect::Haas,
    )?;

    let impeller_lint = lint_gcode_safety(&impeller_gcode, 18.0, true)?;
    let housing_lint = lint_gcode_safety(&housing_gcode, 18.0, true)?;

    let (impeller_nc_path, housing_nc_path) = if let Some(dir) = out_dir {
        fs::create_dir_all(dir)?;
        let imp_file = dir.join(format!("impeller-{tag}.nc"));
        let hsg_file = dir.join(format!("housing-{tag}.nc"));
        fs::write(&imp_file, &impeller_gcode)?;
        fs::write(&hsg_file, &housing_gcode)?;
        (Some(imp_file), Some(hsg_file))
    } else {
        (None, None)
    };

    Ok(CamSetupResult {
        impeller_ops,
        housing_ops,
        impeller_surface,
        housing_surface,
        impeller_max_gouge_mm,
        housing_max_gouge_mm,
        total_gouge_cells,
        impeller_collision,
        housing_collision,
        impeller_gcode,
        housing_gcode,
        impeller_lint,
        housing_lint,
        impeller_nc_path,
        housing_nc_path,
    })
}

fn camber_rail_point(
    params: &ImpellerParams,
    u: f64,
    twist_rad: f64,
    normal_offset_mm: f64,
    rot_ang_rad: f64,
) -> [f64; 2] {
    let (pos, tang) = eval_blade_camber_at_twist(params, u, twist_rad);
    // +normal points toward +theta (suction side); -normal points toward -theta (pressure side).
    let pt = [
        pos[0] + normal_offset_mm * (-tang[1]),
        pos[1] + normal_offset_mm * tang[0],
    ];
    let (sa, ca) = rot_ang_rad.sin_cos();
    [pt[0] * ca - pt[1] * sa, pt[0] * sa + pt[1] * ca]
}

fn build_impeller_indexed_ops(
    params: &ImpellerParams,
    tools: &ImpellerToolLibrary,
    surface: &TriangleSurface,
) -> Result<Vec<IndexedOperation>, BenchError> {
    let mut ops = Vec::with_capacity(params.blade_count * 2);
    let step_angle = TAU / (params.blade_count as f64);
    let (_, r_te) = blade_radial_bounds(params);
    let wrap_rad = params.wrap_angle_deg.to_radians();
    let angle_bias = ((params.inlet_angle_deg - params.outlet_angle_deg) / 90.0).clamp(-0.25, 0.25);
    let twist_max_rad = 6.0_f64.to_radians();
    // Clear half-blade thickness + root fillet radius + 1.0 mm wall stock so straight chords stay
    // outside twisted upper blade walls and concave root fillets while keeping inward miters valid.
    let rail_offset = 0.5 * params.blade_thickness_mm + params.root_fillet_mm + 1.0;
    let r_rim = 0.5 * params.od_mm - 2.5;
    let u_lo = 0.25_f64;
    let u_mid = 0.62_f64;

    // 1. T1 Ø8 Flat Endmill: 3-axis adaptive channel pockets over all blade_count flow channels.
    for k in 0..params.blade_count {
        let base_ang = (k as f64) * step_angle;
        let next_ang = ((k + 1) as f64) * step_angle;

        let p_lo0 = camber_rail_point(params, u_lo, twist_max_rad, rail_offset, base_ang);
        let p_lo1 = camber_rail_point(params, u_mid, twist_max_rad, rail_offset, base_ang);
        let p_hi1 = camber_rail_point(params, u_mid, 0.0, -rail_offset, next_ang);
        let p_hi0 = camber_rail_point(params, u_lo, 0.0, -rail_offset, next_ang);

        let a_out_lo = base_ang + twist_max_rad - wrap_rad + (rail_offset + 0.5) / r_te + 0.03;
        let a_out_hi = next_ang - wrap_rad - (rail_offset + 0.5) / r_te - 0.02;
        let a_out_mid = 0.5 * (a_out_lo + a_out_hi);
        let polar_rim = |ang: f64| [r_rim * ang.cos(), r_rim * ang.sin()];

        let boundary_xy = vec![
            p_lo0,
            p_lo1,
            polar_rim(a_out_lo),
            polar_rim(a_out_mid),
            polar_rim(a_out_hi),
            p_hi1,
            p_hi0,
        ];

        let pocket = generate_adaptive_pocket(
            &tools.t1_flat_8mm,
            &AdaptivePocketConfig {
                name: format!("ChannelRough_T1_{k}"),
                boundary_xy,
                top_z_mm: params.backplate_t_mm + params.blade_height_inlet_mm,
                bottom_z_mm: params.backplate_t_mm + 0.5,
                safe_z_mm: 52.0,
                stepover_mm: 3.2,
                stepdown_mm: 11.0,
                stock_to_leave_mm: 0.5,
                trochoidal_pitch_mm: None,
            },
        )?;
        ops.push(IndexedOperation {
            workplane: IndexedWorkPlane::top(),
            local_operation: pocket,
            clearance_sphere_radius_mm: 110.0,
        });
    }

    // 2. T2 Ø4 Ball Endmill: 3+2 tilted parallel finishing per channel.
    for k in 0..params.blade_count {
        let mid_u = 0.55_f64;
        let theta_mid_blade = -wrap_rad * (mid_u + angle_bias * mid_u * (1.0 - mid_u));
        let chan_mid_rad = (k as f64 + 0.5) * step_angle + theta_mid_blade + 0.5 * twist_max_rad;
        let c_deg = chan_mid_rad.to_degrees();

        let wp = IndexedWorkPlane {
            name: format!("CHAN_{k}_B8"),
            origin_mm: [0.0, 0.0, 0.0],
            a_deg: 0.0,
            b_deg: 8.0,
            c_deg,
        };

        let local_positions: Vec<[f64; 3]> = surface
            .positions
            .iter()
            .map(|&p| wp.world_to_local_point(p))
            .collect();
        let local_surf = TriangleSurface::new(local_positions, surface.triangles.clone())?;
        let (_lbmin, lbmax) = local_surf.bounds_mm()?;
        let local_safe_z = (lbmax[2] + 18.0).max(52.0);

        let full_finish = generate_parallel_surface_finish(
            &tools.t2_ball_4mm,
            &local_surf,
            &ParallelFinishConfig {
                name: format!("ChannelFinish3p2_T2_{k}"),
                stepover_mm: 2.8,
                sample_step_mm: 2.8,
                scan_angle_deg: 0.0,
                safe_z_mm: local_safe_z,
                stock_to_leave_mm: 0.05,
                lead_angle_deg: 0.0,
                tilt_angle_deg: 0.0,
                five_axis_normal_follow: false,
                min_z_mm: Some(params.backplate_t_mm - 0.5),
            },
        )?;

        let scoped_finish = scope_finish_to_channel(
            &full_finish,
            &ChannelScopeParams {
                params,
                wp: &wp,
                channel_idx: k,
                step_angle,
                wrap_rad,
                angle_bias,
                twist_max_rad,
                local_safe_z,
            },
        )?;
        ops.push(IndexedOperation {
            workplane: wp,
            local_operation: scoped_finish,
            clearance_sphere_radius_mm: 110.0,
        });
    }

    Ok(ops)
}

struct ChannelScopeParams<'a> {
    params: &'a ImpellerParams,
    wp: &'a IndexedWorkPlane,
    channel_idx: usize,
    step_angle: f64,
    wrap_rad: f64,
    angle_bias: f64,
    twist_max_rad: f64,
    local_safe_z: f64,
}

fn scope_finish_to_channel(
    op: &ToolpathOperation,
    scope: &ChannelScopeParams<'_>,
) -> Result<ToolpathOperation, BenchError> {
    let ChannelScopeParams {
        params,
        wp,
        channel_idx,
        step_angle,
        wrap_rad,
        angle_bias,
        twist_max_rad,
        local_safe_z,
    } = *scope;
    let r_min_keep = 0.5 * params.hub_od_mm + 4.5;
    let r_max_keep = 0.5 * params.od_mm - 1.5;
    let base_ang = (channel_idx as f64) * step_angle;
    let (r_le, r_te) = blade_radial_bounds(params);
    let dr = r_te - r_le;
    let clear_n =
        0.5 * params.blade_thickness_mm + params.root_fillet_mm + op.tool.radius_mm() + 0.25;

    let in_channel = |local_pt: [f64; 3]| -> bool {
        let w = wp.local_to_world_point(local_pt);
        let r = w[0].hypot(w[1]);
        if r < r_min_keep
            || r > r_max_keep
            || w[2] < params.backplate_t_mm - 0.8
            || w[2] > params.backplate_t_mm + params.root_fillet_mm + 0.5
        {
            return false;
        }
        let u = ((r - r_le) / dr).clamp(0.0, 1.0);
        let theta_b = -wrap_rad * (u + angle_bias * u * (1.0 - u));
        let dtheta_du = -wrap_rad * (1.0 + angle_bias * (1.0 - 2.0 * u));
        let cos_beta = dr / dr.hypot(r * dtheta_du);
        let ang_margin = clear_n / (r * cos_beta);
        let ang_lo = base_ang + theta_b + twist_max_rad + ang_margin;
        let ang_hi = base_ang + step_angle + theta_b - ang_margin;
        if ang_lo >= ang_hi {
            return false;
        }
        let ang = w[1].atan2(w[0]);
        wrap_angle_pi(ang - 0.5 * (ang_lo + ang_hi)).abs() <= 0.5 * (ang_hi - ang_lo)
    };

    let mut filtered_moves = Vec::new();
    let mut engaged = false;
    let mut last_local = [0.0_f64, 0.0, local_safe_z];

    for mv in &op.moves {
        match *mv {
            ToolMove::Linear {
                target,
                feed_mm_min,
                axis,
            } => {
                if target[2] < local_safe_z - 1.0 && in_channel(target) {
                    if !engaged {
                        filtered_moves.push(ToolMove::Rapid {
                            target: [target[0], target[1], local_safe_z],
                            axis: Z_AXIS,
                        });
                        filtered_moves.push(ToolMove::Linear {
                            target: [target[0], target[1], target[2]],
                            feed_mm_min: op.tool.plunge_mm_min,
                            axis,
                        });
                        engaged = true;
                    } else {
                        filtered_moves.push(ToolMove::Linear {
                            target,
                            feed_mm_min,
                            axis,
                        });
                    }
                    last_local = target;
                } else if engaged {
                    filtered_moves.push(ToolMove::Rapid {
                        target: [last_local[0], last_local[1], local_safe_z],
                        axis: Z_AXIS,
                    });
                    engaged = false;
                }
            }
            ToolMove::Rapid { .. }
            | ToolMove::ArcCw { .. }
            | ToolMove::ArcCcw { .. }
            | ToolMove::DrillCycle { .. } => {
                if engaged {
                    filtered_moves.push(ToolMove::Rapid {
                        target: [last_local[0], last_local[1], local_safe_z],
                        axis: Z_AXIS,
                    });
                    engaged = false;
                }
            }
        }
    }

    if engaged {
        filtered_moves.push(ToolMove::Rapid {
            target: [last_local[0], last_local[1], local_safe_z],
            axis: Z_AXIS,
        });
    }

    if filtered_moves.is_empty() {
        return Err(BenchError::AssertionFailed(format!(
            "3+2 channel {channel_idx} parallel finish produced 0 in-channel moves"
        )));
    }

    Ok(ToolpathOperation {
        name: op.name.clone(),
        kind: OperationKind::ParallelSurfaceFinish,
        plane: MachiningPlane::Xy,
        tool: op.tool.clone(),
        coolant: true,
        safe_z_mm: local_safe_z,
        moves: filtered_moves,
    })
}

fn wrap_angle_pi(mut a: f64) -> f64 {
    while a > std::f64::consts::PI {
        a -= TAU;
    }
    while a <= -std::f64::consts::PI {
        a += TAU;
    }
    a
}

fn build_housing_indexed_ops(
    imp_params: &ImpellerParams,
    housing_params: &HousingParams,
    tools: &ImpellerToolLibrary,
) -> Result<Vec<IndexedOperation>, BenchError> {
    let z_mate = imp_params.backplate_t_mm + imp_params.blade_height_inlet_mm + 2.5;
    let z_seal_end = -housing_params.impeller_clearance_mm - 11.5;
    let z_rear_end = z_seal_end - housing_params.bearing_depth_mm;

    let oring_outer_poly = circle_polygon(0.5 * housing_params.oring_od_mm - 0.1, 64);
    let oring_contour = generate_contour_2d(
        &tools.t3_flat_3mm,
        &Contour2dConfig {
            name: "ORingFaceGroove_T3".to_string(),
            profile_xy: oring_outer_poly,
            side: ContourSide::Inner,
            top_z_mm: z_mate,
            bottom_z_mm: z_mate - housing_params.oring_d_mm,
            safe_z_mm: 52.0,
            stepdown_mm: 1.0,
            lead_radius_mm: 0.25,
            stock_to_leave_mm: 0.0,
        },
    )?;

    let r_bcd = 0.5 * housing_params.bolt_bcd_mm;
    let mut bolt_holes = Vec::with_capacity(housing_params.bolt_count);
    for k in 0..housing_params.bolt_count {
        let ang = (k as f64) * TAU / (housing_params.bolt_count as f64);
        let (sa, ca) = ang.sin_cos();
        bolt_holes.push(DrillHole {
            center_xy: [r_bcd * ca, r_bcd * sa],
            top_z_mm: z_mate,
            depth_mm: housing_params.flange_t_mm,
        });
    }
    let drill_op = generate_drill_cycles(
        &tools.t4_drill_6_8mm,
        &DrillCycleConfig {
            name: "FlangeBoltCircle_T4_8xM8".to_string(),
            holes: bolt_holes,
            safe_z_mm: 52.0,
            retract_clearance_mm: 3.0,
            peck_depth_mm: Some(4.0),
        },
    )?;

    // Flipped rear bearing bore (`a_deg = 180.0`): local +Z points along -Z_world.
    let rear_bore_poly = circle_polygon(0.5 * housing_params.bearing_bore_mm, 96);
    let bearing_bore_op = generate_contour_2d(
        &tools.t1_flat_8mm,
        &Contour2dConfig {
            name: "BearingBore_52H7_T1".to_string(),
            profile_xy: rear_bore_poly,
            side: ContourSide::Inner,
            top_z_mm: -z_rear_end,
            bottom_z_mm: -z_seal_end,
            safe_z_mm: 52.0,
            stepdown_mm: 4.0,
            lead_radius_mm: 2.5,
            stock_to_leave_mm: 0.0,
        },
    )?;

    Ok(vec![
        IndexedOperation {
            workplane: IndexedWorkPlane::top(),
            local_operation: oring_contour,
            clearance_sphere_radius_mm: 140.0,
        },
        IndexedOperation {
            workplane: IndexedWorkPlane::top(),
            local_operation: drill_op,
            clearance_sphere_radius_mm: 140.0,
        },
        IndexedOperation {
            workplane: IndexedWorkPlane {
                name: "REAR_BEARING_FLIP".to_string(),
                origin_mm: [0.0, 0.0, 0.0],
                a_deg: 180.0,
                b_deg: 0.0,
                c_deg: 0.0,
            },
            local_operation: bearing_bore_op,
            clearance_sphere_radius_mm: 140.0,
        },
    ])
}

fn circle_polygon(radius_mm: f64, sides: usize) -> Vec<[f64; 2]> {
    (0..sides)
        .map(|i| {
            let ang = (i as f64) * TAU / (sides as f64);
            let (s, c) = ang.sin_cos();
            [radius_mm * c, radius_mm * s]
        })
        .collect()
}
