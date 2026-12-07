//! CNC CAM toolpath generation and mechanical design accelerator CLI handlers.

use std::collections::BTreeMap;
use std::path::Path;

use cadr::brep::TessellationLod;
use calibr::accel::{
    BearingKind, BearingLifeResult, BearingSpec, BoltedJointResult, BoltedJointSpec,
    CompressionSpringResult, CompressionSpringSpec, GearGeometry, GearLoadSpec, GearSpec,
    GearStressResult, compute_bearing_life, compute_bolted_joint, compute_compression_spring,
    compute_gear_geometry, compute_gear_stress,
};
use calibr::cam::{
    AdaptivePocketConfig, CamProgram, Contour2dConfig, ContourSide, DexelGrid, GcodeSummary,
    GougeReport, IndexedOperation, IndexedWorkPlane, PostDialect, StockSpec, ToolSpec,
    TriangleSurface, WorkCoordinateSystem, build_indexed_world_operations,
    generate_adaptive_pocket, generate_contour_2d, post_process_gcode, post_process_indexed_gcode,
    validate_gcode, verify_toolpath_gouges_with_runtime,
};
use calibr::features::{EvaluatorConfig, evaluate_document};
use clap::ValueEnum;
use numr::dtype::DType;
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuDevice, CpuRuntime};
use serde::Serialize;

use crate::commands::{CliError, read_and_parse, stem_or_default, write_output_bytes};
use crate::engineering::CliBackend;

/// Supported CNC controller G-code dialects for `calibr cam`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliPostDialect {
    /// Fanuc ISO milling dialect (`Oxxxx`, `G28 G91 Z0`, `G43 Hxx`).
    Fanuc,
    /// Haas NGC dialect (`Oxxxxx`, `G53 G00 Z0`, `G43 Hxx`).
    Haas,
    /// Siemens Sinumerik dialect (`; comments`, `T.. D1`, `SUPA G00 Z0 D0`).
    Siemens,
    /// Grbl lightweight ISO dialect.
    Grbl,
    /// LinuxCNC RS274NGC controller dialect.
    LinuxCnc,
}

impl CliPostDialect {
    const fn to_post_dialect(self) -> PostDialect {
        match self {
            Self::Fanuc => PostDialect::Fanuc,
            Self::Haas => PostDialect::Haas,
            Self::Siemens => PostDialect::Siemens,
            Self::Grbl => PostDialect::Grbl,
            Self::LinuxCnc => PostDialect::LinuxCnc,
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Fanuc => "fanuc",
            Self::Haas => "haas",
            Self::Siemens => "siemens",
            Self::Grbl => "grbl",
            Self::LinuxCnc => "linuxcnc",
        }
    }
}

/// Supported mechanical design accelerator calculators for `calibr accel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliAccelKind {
    /// Involute spur gear geometry and Lewis/AGMA stress calculator.
    Gear,
    /// VDI 2230 concentric bolted joint stiffness, torque, and safety factor calculator.
    Bolt,
    /// ISO 281 rolling-element bearing `L10` / `L10h` rating life calculator.
    Bearing,
    /// Wahl helical compression spring rate, stress, solid height, and buckling calculator.
    Spring,
}

impl CliAccelKind {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Gear => "gear",
            Self::Bolt => "bolt",
            Self::Bearing => "bearing",
            Self::Spring => "spring",
        }
    }
}

/// JSON report emitted by `calibr cam`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CamReport {
    /// Source `.calibr` document path.
    pub input: String,
    /// Destination G-code file path.
    pub output: String,
    /// Selected post-processor controller dialect.
    pub dialect: String,
    /// Active compute backend (`cpu`, `wgpu`, or `cuda`).
    pub backend: String,
    /// `true` when 3+2 indexed workplane post-processing was enabled.
    pub indexed: bool,
    /// Indexed workplane rotary tilt angles `[A, B, C]` in degrees.
    pub tilt_deg: [f64; 3],
    /// Primary evaluated body identifier.
    pub body_id: u64,
    /// Primary evaluated body name.
    pub body_name: String,
    /// Flat endmill cutting diameter in millimeters.
    pub tool_diameter_mm: f64,
    /// Number of generated CAM operations.
    pub operation_count: usize,
    /// Total toolpath moves across all operations.
    pub total_moves: usize,
    /// Dexel stock removal and gouge verification report.
    pub gouge: GougeReport,
    /// Validated G-code summary.
    pub gcode: GcodeSummary,
    /// Total bytes written to `output`.
    pub bytes_written: usize,
}

/// Gear accelerator bundle serialized by `calibr accel gear --json`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct GearAccelReport {
    /// Input gear specification.
    pub spec: GearSpec,
    /// Input load specification.
    pub load: GearLoadSpec,
    /// Exact involute geometry results.
    pub geometry: GearGeometry,
    /// Lewis bending and AGMA contact stress results.
    pub stress: GearStressResult,
}

/// Bolted joint accelerator bundle serialized by `calibr accel bolt --json`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct BoltAccelReport {
    /// Input VDI 2230 bolted joint specification.
    pub spec: BoltedJointSpec,
    /// Computed stiffness, preload, torque, and safety factor results.
    pub result: BoltedJointResult,
}

/// Bearing life accelerator bundle serialized by `calibr accel bearing --json`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct BearingAccelReport {
    /// Input ISO 281 bearing specification.
    pub spec: BearingSpec,
    /// Computed `L10` and `L10h` rating life results.
    pub result: BearingLifeResult,
}

/// Compression spring accelerator bundle serialized by `calibr accel spring --json`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SpringAccelReport {
    /// Input helical compression spring specification.
    pub spec: CompressionSpringSpec,
    /// Computed Wahl rate, stress, solid height, and buckling results.
    pub result: CompressionSpringResult,
}

/// Tagged payload emitted by `calibr accel`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(untagged)]
pub enum AccelPayload {
    /// Involute gear analysis payload.
    Gear(GearAccelReport),
    /// VDI 2230 bolted joint analysis payload.
    Bolt(BoltAccelReport),
    /// ISO 281 bearing life analysis payload.
    Bearing(BearingAccelReport),
    /// Helical compression spring analysis payload.
    Spring(SpringAccelReport),
}

/// JSON report emitted by `calibr accel`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct AccelReport {
    /// Calculator kind (`gear`, `bolt`, `bearing`, or `spring`).
    pub kind: &'static str,
    /// Deterministic calculator specification and results.
    #[serde(flatten)]
    pub payload: AccelPayload,
}

/// Generates 2.5D or 3+2 indexed facing pocket and outer contour toolpaths for `input`, verifies
/// dexel stock removal against the target B-Rep solid on `backend`, and writes post-processed
/// G-code to `output`.
#[allow(clippy::too_many_arguments)]
pub fn cmd_cam(
    input: &Path,
    output: &Path,
    dialect: CliPostDialect,
    tool_dia: f64,
    indexed: bool,
    tilt_a: f64,
    tilt_b: f64,
    tilt_c: f64,
    backend: CliBackend,
    json: bool,
) -> Result<String, CliError> {
    backend.validate_available()?;
    if !tool_dia.is_finite() || tool_dia <= 0.0 {
        return Err(CliError::InvalidArgs(format!(
            "tool-dia must be finite and positive, got {tool_dia}"
        )));
    }
    for (flag, val) in [("tilt-a", tilt_a), ("tilt-b", tilt_b), ("tilt-c", tilt_c)] {
        if !val.is_finite() {
            return Err(CliError::InvalidArgs(format!(
                "{flag} must be finite, got {val}"
            )));
        }
    }

    let doc = read_and_parse(input)?;
    let eval = evaluate_document(&doc, None, &BTreeMap::new(), &EvaluatorConfig::default())?;
    let Some(body) = eval.bodies.values().next() else {
        return Err(CliError::CheckFailed(
            "document produced zero evaluated solid bodies".to_string(),
        ));
    };

    let target_surface = TriangleSurface::from_brep_solid(
        &body.solid.model,
        body.solid.solid,
        TessellationLod::Fine,
    )?;
    let (bmin, bmax) = target_surface.bounds_mm()?;
    let span_x = bmax[0] - bmin[0];
    let span_y = bmax[1] - bmin[1];
    let part_height = bmax[2] - bmin[2];
    if span_x <= 1.0e-6 || span_y <= 1.0e-6 || part_height <= 1.0e-6 {
        return Err(CliError::CheckFailed(
            "evaluated solid bounding box is degenerate for 2.5D CAM".to_string(),
        ));
    }

    let xy_margin = (1.5 * tool_dia).max(4.0);
    let top_allowance = 1.0;
    let stock_min = [bmin[0] - xy_margin, bmin[1] - xy_margin, bmin[2]];
    let stock_max = [
        bmax[0] + xy_margin,
        bmax[1] + xy_margin,
        bmax[2] + top_allowance,
    ];
    let safe_z = stock_max[2] + 10.0;

    let stock = StockSpec::BoxStock {
        min_mm: stock_min,
        max_mm: stock_max,
    };
    let flute_len = (part_height + top_allowance + 6.0).max(2.0 * tool_dia);
    let tool = ToolSpec::flat_endmill(1, tool_dia, flute_len, 8000.0, 600.0, 200.0);

    let stock_boundary_xy = vec![
        [stock_min[0], stock_min[1]],
        [stock_max[0], stock_min[1]],
        [stock_max[0], stock_max[1]],
        [stock_min[0], stock_max[1]],
    ];
    let part_profile_xy = vec![
        [bmin[0], bmin[1]],
        [bmax[0], bmin[1]],
        [bmax[0], bmax[1]],
        [bmin[0], bmax[1]],
    ];

    let pocket_op = generate_adaptive_pocket(
        &tool,
        &AdaptivePocketConfig {
            name: "Top Face Adaptive Pocket".to_string(),
            boundary_xy: stock_boundary_xy,
            top_z_mm: stock_max[2],
            bottom_z_mm: bmax[2],
            safe_z_mm: safe_z,
            stepover_mm: (0.45 * tool_dia).max(0.25),
            stepdown_mm: top_allowance,
            stock_to_leave_mm: 0.0,
            trochoidal_pitch_mm: None,
        },
    )?;

    let stepdown = (0.5 * tool_dia).min(part_height).max(0.5);
    let contour_op = generate_contour_2d(
        &tool,
        &Contour2dConfig {
            name: "Outer Profile 2.5D Contour".to_string(),
            profile_xy: part_profile_xy,
            side: ContourSide::Outer,
            top_z_mm: bmax[2],
            bottom_z_mm: bmin[2],
            safe_z_mm: safe_z,
            stepdown_mm: stepdown,
            lead_radius_mm: (0.5 * tool_dia).max(1.0),
            stock_to_leave_mm: 0.0,
        },
    )?;

    let program_name = if body.name.trim().is_empty() {
        stem_or_default(input)
    } else {
        body.name.clone()
    };
    let program = CamProgram {
        program_number: 1001,
        name: program_name,
        wcs: WorkCoordinateSystem::default(),
        stock,
        operations: vec![pocket_op, contour_op],
    };

    let stock_span = (stock_max[0] - stock_min[0]).max(stock_max[1] - stock_min[1]);
    let dexel_res = (stock_span / 48.0).clamp(0.5, 2.5);
    let mut dexel = DexelGrid::from_stock(&stock, dexel_res)?;

    let gcode_text = if indexed {
        let diag = (span_x * span_x + span_y * span_y + part_height * part_height).sqrt();
        let clearance_r = (diag * 1.5).max(safe_z + 20.0);
        let wp = IndexedWorkPlane {
            name: "INDEXED".to_string(),
            origin_mm: [0.0, 0.0, 0.0],
            a_deg: tilt_a,
            b_deg: tilt_b,
            c_deg: tilt_c,
        };
        let indexed_ops: Vec<IndexedOperation> = program
            .operations
            .iter()
            .cloned()
            .map(|local_operation| IndexedOperation {
                workplane: wp.clone(),
                local_operation,
                clearance_sphere_radius_mm: clearance_r,
            })
            .collect();
        let center = [
            0.5 * (bmin[0] + bmax[0]),
            0.5 * (bmin[1] + bmax[1]),
            0.5 * (bmin[2] + bmax[2]),
        ];
        let world_ops = build_indexed_world_operations(&indexed_ops, center)?;
        for wop in &world_ops {
            dexel.simulate_operation(wop)?;
        }
        post_process_indexed_gcode(
            program.program_number,
            &program.name,
            &program.wcs,
            &indexed_ops,
            dialect.to_post_dialect(),
        )?
    } else {
        dexel.simulate_program(&program)?;
        post_process_gcode(&program, dialect.to_post_dialect())?
    };

    let gouge = verify_gouges_on_backend(backend, &dexel, &target_surface, 0.05)?;
    let gcode = validate_gcode(&gcode_text)?;
    let bytes_written = write_output_bytes(output, gcode_text.as_bytes())?;

    let report = CamReport {
        input: input.display().to_string(),
        output: output.display().to_string(),
        dialect: dialect.as_str().to_string(),
        backend: backend.as_str().to_string(),
        indexed,
        tilt_deg: [tilt_a, tilt_b, tilt_c],
        body_id: body.id.0,
        body_name: body.name.clone(),
        tool_diameter_mm: tool_dia,
        operation_count: program.operations.len(),
        total_moves: program.total_move_count(),
        gouge,
        gcode,
        bytes_written,
    };

    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
    }

    let status = if report.gouge.passed { "PASS" } else { "GOUGE" };
    Ok(format!(
        concat!(
            "cam {} -> {} [{}]: dialect={}, backend={}, indexed={}, tool_dia={:.2} mm, ops={}, moves={}, lines={}, bytes={}\n",
            "  dexel: removed={:.2} mm^3, remaining={:.2} mm^3, max_gouge={:.4} mm, gouge_cells={}\n"
        ),
        report.input,
        report.output,
        status,
        report.dialect,
        report.backend,
        report.indexed,
        report.tool_diameter_mm,
        report.operation_count,
        report.total_moves,
        report.gcode.line_count,
        report.bytes_written,
        report.gouge.removed_volume_mm3,
        report.gouge.remaining_volume_mm3,
        report.gouge.max_gouge_mm,
        report.gouge.gouge_cell_count,
    ))
}

fn verify_gouges_on_backend(
    backend: CliBackend,
    dexel: &DexelGrid,
    target_surface: &TriangleSurface,
    tol_mm: f64,
) -> Result<GougeReport, CliError> {
    match backend {
        CliBackend::Cpu => {
            let device = CpuDevice::new();
            let client = CpuRuntime::default_client(&device);
            Ok(verify_toolpath_gouges_with_runtime::<CpuRuntime>(
                dexel,
                target_surface,
                tol_mm,
                &client,
                DType::F64,
            )?)
        }
        CliBackend::Wgpu => {
            #[cfg(feature = "wgpu")]
            {
                use numr::runtime::wgpu::{WgpuDevice, WgpuRuntime};
                let device = WgpuDevice::new(0);
                let client = WgpuRuntime::default_client(&device);
                Ok(verify_toolpath_gouges_with_runtime::<WgpuRuntime>(
                    dexel,
                    target_surface,
                    tol_mm,
                    &client,
                    DType::F32,
                )?)
            }
            #[cfg(not(feature = "wgpu"))]
            {
                let _ = (dexel, target_surface, tol_mm);
                Err(CliError::InvalidArgs(
                    "backend `wgpu` is not enabled in this build; rebuild with `--features wgpu` or use `--backend cpu`"
                        .to_string(),
                ))
            }
        }
        CliBackend::Cuda => {
            #[cfg(feature = "cuda")]
            {
                use numr::runtime::cuda::{CudaDevice, CudaRuntime};
                let device = CudaDevice::new(0);
                let client = CudaRuntime::default_client(&device);
                Ok(verify_toolpath_gouges_with_runtime::<CudaRuntime>(
                    dexel,
                    target_surface,
                    tol_mm,
                    &client,
                    DType::F64,
                )?)
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (dexel, target_surface, tol_mm);
                Err(CliError::InvalidArgs(
                    "backend `cuda` is not enabled in this build; rebuild with `--features cuda` or use `--backend cpu`"
                        .to_string(),
                ))
            }
        }
    }
}

/// Runs a deterministic textbook mechanical design accelerator calculation.
pub fn cmd_accel(kind: CliAccelKind, json: bool) -> Result<String, CliError> {
    match kind {
        CliAccelKind::Gear => {
            let spec = GearSpec {
                module_mm: 2.0,
                teeth: 20,
                pressure_angle_deg: 20.0,
                helix_angle_deg: 0.0,
                face_width_mm: 20.0,
                profile_shift: 0.0,
                bore_diameter_mm: Some(12.0),
            };
            let load = GearLoadSpec {
                transmitted_torque_nm: 50.0,
                lewis_form_factor_y: 0.320,
                application_factor_ka: 1.0,
                dynamic_factor_kv: 1.15,
                load_distribution_km: 1.10,
                elastic_coeff_cp_sqrt_mpa: 191.0,
                gear_ratio_u: 2.0,
                allowable_bending_mpa: 250.0,
                allowable_contact_mpa: 1200.0,
            };
            let geometry = compute_gear_geometry(&spec)?;
            let stress = compute_gear_stress(&spec, &load)?;
            let report = AccelReport {
                kind: kind.as_str(),
                payload: AccelPayload::Gear(GearAccelReport {
                    spec,
                    load,
                    geometry,
                    stress,
                }),
            };
            if json {
                return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
            }
            Ok(format!(
                concat!(
                    "accel gear (m={:.2} mm, z={}, alpha={:.1} deg, b={:.1} mm, T={:.1} N*m):\n",
                    "  pitch_dia={:.3} mm, base_dia={:.3} mm, tip_dia={:.3} mm, root_dia={:.3} mm\n",
                    "  Wt={:.2} N, sigma_b={:.2} MPa (SF={:.2}), sigma_c={:.2} MPa (SF={:.2})\n"
                ),
                spec.module_mm,
                spec.teeth,
                spec.pressure_angle_deg,
                spec.face_width_mm,
                load.transmitted_torque_nm,
                geometry.pitch_diameter_mm,
                geometry.base_diameter_mm,
                geometry.addendum_diameter_mm,
                geometry.dedendum_diameter_mm,
                stress.tangential_load_n,
                stress.lewis_bending_stress_mpa,
                stress.bending_safety_factor,
                stress.agma_contact_stress_mpa,
                stress.contact_safety_factor,
            ))
        }
        CliAccelKind::Bolt => {
            let spec = BoltedJointSpec {
                nominal_diameter_mm: 12.0,
                thread_pitch_mm: 1.75,
                shank_diameter_mm: 12.0,
                shank_length_mm: 20.0,
                free_thread_length_mm: 10.0,
                bolt_youngs_modulus_mpa: 210_000.0,
                bolt_yield_strength_mpa: 940.0,
                clamp_length_mm: 30.0,
                hole_diameter_mm: 13.0,
                bearing_outer_diameter_mm: 18.0,
                joint_outer_diameter_mm: 36.0,
                part_youngs_modulus_mpa: 210_000.0,
                thread_friction_mu_g: 0.12,
                head_friction_mu_k: 0.12,
                preload_fv_n: 45_000.0,
                working_axial_force_n: 12_000.0,
                embedding_loss_n: 2_500.0,
                load_introduction_factor: 0.7,
            };
            let result = compute_bolted_joint(&spec)?;
            let report = AccelReport {
                kind: kind.as_str(),
                payload: AccelPayload::Bolt(BoltAccelReport { spec, result }),
            };
            if json {
                return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
            }
            Ok(format!(
                concat!(
                    "accel bolt (M{:.0}x{:.2}, Fv={:.0} N, FA={:.0} N):\n",
                    "  As={:.2} mm^2, phi={:.4}, T_A={:.2} N*m, F_KR={:.1} N\n",
                    "  sigma_a={:.2} MPa, yield_SF={:.2}, sep_SF={:.2}\n"
                ),
                spec.nominal_diameter_mm,
                spec.thread_pitch_mm,
                spec.preload_fv_n,
                spec.working_axial_force_n,
                result.tensile_stress_area_mm2,
                result.force_ratio_phi,
                result.installation_torque_nm,
                result.residual_clamp_force_n,
                result.working_axial_stress_mpa,
                result.yield_safety_factor,
                result.separation_safety_factor,
            ))
        }
        CliAccelKind::Bearing => {
            let spec = BearingSpec {
                kind: BearingKind::Ball,
                dynamic_load_rating_c_n: 25_000.0,
                equivalent_load_p_n: 4_000.0,
                speed_rpm: 1_500.0,
                reliability_factor_a1: 1.0,
            };
            let result = compute_bearing_life(&spec)?;
            let report = AccelReport {
                kind: kind.as_str(),
                payload: AccelPayload::Bearing(BearingAccelReport { spec, result }),
            };
            if json {
                return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
            }
            Ok(format!(
                concat!(
                    "accel bearing (Ball, C={:.0} N, P={:.0} N, n={:.0} rpm):\n",
                    "  p={:.2}, L10={:.2} Mrev, L10h={:.1} hr, Lnah={:.1} hr\n"
                ),
                spec.dynamic_load_rating_c_n,
                spec.equivalent_load_p_n,
                spec.speed_rpm,
                result.exponent_p,
                result.l10_million_revs,
                result.l10h_hours,
                result.lnah_hours,
            ))
        }
        CliAccelKind::Spring => {
            let spec = CompressionSpringSpec {
                wire_diameter_d_mm: 2.0,
                mean_coil_diameter_d_mm: 16.0,
                active_coils_na: 8.0,
                total_coils_nt: 10.0,
                free_length_l0_mm: 45.0,
                shear_modulus_g_mpa: 79_300.0,
                allowable_shear_mpa: 650.0,
                working_load_f_n: 80.0,
                end_condition_alpha: 0.5,
            };
            let result = compute_compression_spring(&spec)?;
            let report = AccelReport {
                kind: kind.as_str(),
                payload: AccelPayload::Spring(SpringAccelReport { spec, result }),
            };
            if json {
                return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
            }
            Ok(format!(
                concat!(
                    "accel spring (d={:.1} mm, D={:.1} mm, Na={:.0}, L0={:.1} mm, F={:.1} N):\n",
                    "  C={:.2}, Kw={:.4}, k={:.3} N/mm, delta={:.2} mm, Ls={:.1} mm\n",
                    "  tau={:.2} MPa (SF={:.2}), buckling_safe={}\n"
                ),
                spec.wire_diameter_d_mm,
                spec.mean_coil_diameter_d_mm,
                spec.active_coils_na,
                spec.free_length_l0_mm,
                spec.working_load_f_n,
                result.spring_index_c,
                result.wahl_factor_kw,
                result.spring_rate_n_per_mm,
                result.working_deflection_mm,
                result.solid_height_mm,
                result.shear_stress_mpa,
                result.shear_safety_factor,
                result.buckling_safe,
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use clap::Parser;

    use crate::commands::{Cli, CliUnit, cmd_new, dispatch};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

    struct TempDirGuard(PathBuf);

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_temp_dir(tag: &str) -> Result<TempDirGuard, std::io::Error> {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "calibr_cli_mfg_{tag}_{}_{}",
            std::process::id(),
            id
        ));
        fs::create_dir_all(&dir)?;
        Ok(TempDirGuard(dir))
    }

    #[test]
    fn cli_cam_generates_gcode_and_verifies_gouges() -> Result<(), Box<dyn std::error::Error>> {
        let guard = make_temp_dir("cam")?;
        let part_path = guard.0.join("block.calibr");
        let nc_path = guard.0.join("block.nc");
        cmd_new(&part_path, CliUnit::Mm, "Fixture Block")?;

        let cam_cli = Cli::try_parse_from([
            "calibr",
            "cam",
            &part_path.display().to_string(),
            "--output",
            &nc_path.display().to_string(),
            "--dialect",
            "haas",
            "--tool-dia",
            "6.0",
            "--json",
        ])?;
        let cam_json = dispatch(cam_cli)?;
        let parsed: serde_json::Value = serde_json::from_str(&cam_json)?;
        assert_eq!(parsed["dialect"], serde_json::json!("haas"));
        assert_eq!(parsed["operation_count"], serde_json::json!(2));
        assert!(parsed["total_moves"].as_u64().unwrap_or(0) > 10);
        assert_eq!(parsed["gouge"]["passed"], serde_json::json!(true));
        assert_eq!(parsed["gouge"]["gouge_cell_count"], serde_json::json!(0));
        assert!(
            parsed["gouge"]["removed_volume_mm3"]
                .as_f64()
                .unwrap_or(0.0)
                > 0.0
        );
        assert_eq!(
            parsed["gcode"]["has_percent_framing"],
            serde_json::json!(true)
        );
        assert_eq!(parsed["gcode"]["has_program_end"], serde_json::json!(true));
        assert_eq!(parsed["gcode"]["has_safe_retract"], serde_json::json!(true));

        let gcode_text = fs::read_to_string(&nc_path)?;
        assert!(gcode_text.starts_with('%'));
        assert!(gcode_text.contains("G53 G00 Z0.000"));
        assert!(gcode_text.contains("M30"));

        // Verify human-readable output and Siemens dialect path.
        let siemens_path = guard.0.join("block_siemens.nc");
        let siemens_cli = Cli::try_parse_from([
            "calibr",
            "cam",
            &part_path.display().to_string(),
            "--output",
            &siemens_path.display().to_string(),
            "--dialect",
            "siemens",
        ])?;
        let text = dispatch(siemens_cli)?;
        assert!(text.contains("[PASS]"));
        assert!(text.contains("dialect=siemens"));
        let siemens_gcode = fs::read_to_string(&siemens_path)?;
        assert!(siemens_gcode.contains("SUPA G00 Z0.000 D0"));
        Ok(())
    }

    #[test]
    fn cli_cam_indexed_and_backend_flags_work() -> Result<(), Box<dyn std::error::Error>> {
        let guard = make_temp_dir("cam_indexed")?;
        let part_path = guard.0.join("indexed_block.calibr");
        let fanuc_nc = guard.0.join("indexed_fanuc.nc");
        let siemens_nc = guard.0.join("indexed_siemens.nc");
        cmd_new(&part_path, CliUnit::Mm, "Indexed Block")?;

        let fanuc_cli = Cli::try_parse_from([
            "calibr",
            "cam",
            &part_path.display().to_string(),
            "--output",
            &fanuc_nc.display().to_string(),
            "--dialect",
            "fanuc",
            "--indexed",
            "--tilt-a",
            "15.0",
            "--tilt-b",
            "-10.0",
            "--tilt-c",
            "5.0",
            "--backend",
            "cpu",
            "--json",
        ])?;
        let fanuc_val: serde_json::Value = serde_json::from_str(&dispatch(fanuc_cli)?)?;
        assert_eq!(fanuc_val["indexed"], serde_json::json!(true));
        assert_eq!(fanuc_val["backend"], serde_json::json!("cpu"));
        assert_eq!(fanuc_val["tilt_deg"], serde_json::json!([15.0, -10.0, 5.0]));
        let fanuc_gcode = fs::read_to_string(&fanuc_nc)?;
        assert!(fanuc_gcode.contains("G68.2"));
        assert!(fanuc_gcode.contains("G53.1"));
        assert!(fanuc_gcode.contains("G69"));

        let siemens_cli = Cli::try_parse_from([
            "calibr",
            "cam",
            &part_path.display().to_string(),
            "--output",
            &siemens_nc.display().to_string(),
            "--dialect",
            "siemens",
            "--indexed",
            "--tilt-b",
            "20.0",
        ])?;
        let _ = dispatch(siemens_cli)?;
        let siemens_gcode = fs::read_to_string(&siemens_nc)?;
        assert!(siemens_gcode.contains("CYCLE800(1,\"TABLE\",100000,57,"));
        assert!(siemens_gcode.contains("CYCLE800()"));

        #[cfg(not(feature = "wgpu"))]
        {
            let wgpu_nc = guard.0.join("wgpu.nc");
            let wgpu_cli = Cli::try_parse_from([
                "calibr",
                "cam",
                &part_path.display().to_string(),
                "--output",
                &wgpu_nc.display().to_string(),
                "--backend",
                "wgpu",
            ])?;
            let err = dispatch(wgpu_cli).err().ok_or("expected wgpu cam error")?;
            assert!(err.to_string().contains("--features wgpu"));
        }
        Ok(())
    }

    #[test]
    fn cli_accel_evaluates_all_four_calculators() -> Result<(), Box<dyn std::error::Error>> {
        let gear_cli = Cli::try_parse_from(["calibr", "accel", "gear", "--json"])?;
        let gear_val: serde_json::Value = serde_json::from_str(&dispatch(gear_cli)?)?;
        assert_eq!(gear_val["kind"], serde_json::json!("gear"));
        let pitch_d = gear_val["geometry"]["pitch_diameter_mm"]
            .as_f64()
            .ok_or("missing pitch_diameter_mm")?;
        assert!((pitch_d - 40.0).abs() < 1.0e-9);
        assert!(
            gear_val["stress"]["bending_safety_factor"]
                .as_f64()
                .unwrap_or(0.0)
                > 1.0
        );

        let bolt_cli = Cli::try_parse_from(["calibr", "accel", "bolt", "--json"])?;
        let bolt_val: serde_json::Value = serde_json::from_str(&dispatch(bolt_cli)?)?;
        assert_eq!(bolt_val["kind"], serde_json::json!("bolt"));
        assert!(
            bolt_val["result"]["installation_torque_nm"]
                .as_f64()
                .unwrap_or(0.0)
                > 50.0
        );
        assert!(
            bolt_val["result"]["yield_safety_factor"]
                .as_f64()
                .unwrap_or(0.0)
                > 1.0
        );

        let bearing_cli = Cli::try_parse_from(["calibr", "accel", "bearing", "--json"])?;
        let bearing_val: serde_json::Value = serde_json::from_str(&dispatch(bearing_cli)?)?;
        assert_eq!(bearing_val["kind"], serde_json::json!("bearing"));
        assert!(bearing_val["result"]["l10h_hours"].as_f64().unwrap_or(0.0) > 1000.0);

        let spring_cli = Cli::try_parse_from(["calibr", "accel", "spring", "--json"])?;
        let spring_val: serde_json::Value = serde_json::from_str(&dispatch(spring_cli)?)?;
        assert_eq!(spring_val["kind"], serde_json::json!("spring"));
        assert_eq!(
            spring_val["result"]["buckling_safe"],
            serde_json::json!(true)
        );
        assert!(
            spring_val["result"]["spring_rate_n_per_mm"]
                .as_f64()
                .unwrap_or(0.0)
                > 0.0
        );

        // Verify concise human-readable output mode.
        let text_cli = Cli::try_parse_from(["calibr", "accel", "gear"])?;
        let text = dispatch(text_cli)?;
        assert!(text.contains("accel gear"));
        assert!(text.contains("pitch_dia=40.000 mm"));
        Ok(())
    }
}
