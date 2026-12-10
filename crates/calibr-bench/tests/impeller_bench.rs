//! End-to-end integration test executing the `impeller` benchmark project headlessly.

use std::fs;
use std::path::PathBuf;

use calibr_bench::{BenchError, find_project};

fn pick_test_out_dir() -> PathBuf {
    let base = std::env::var_os("CALIBR_BENCH_OUT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("calibr-bench-test"));
    base.join(format!("impeller-pid-{}", std::process::id()))
}

fn check(cond: bool, msg: impl Into<String>) -> Result<(), BenchError> {
    if cond {
        Ok(())
    } else {
        Err(BenchError::AssertionFailed(msg.into()))
    }
}

#[test]
fn impeller_end_to_end_benchmark_passes_all_gates_and_writes_artifacts() -> Result<(), BenchError> {
    let out_dir = pick_test_out_dir();
    let _ = fs::remove_dir_all(&out_dir);
    fs::create_dir_all(&out_dir)?;

    let project = find_project("impeller")
        .ok_or_else(|| BenchError::UnknownProject("impeller".to_string()))?;
    let run = project.run(&out_dir)?;

    check(
        run.report.all_passed,
        format!(
            "one or more impeller benchmark assertions failed: {:?}",
            run.report
                .assertions
                .iter()
                .filter(|a| !a.passed)
                .map(|a| format!("{}: {} (expected {})", a.name, a.actual, a.threshold))
                .collect::<Vec<_>>()
        ),
    )?;
    check(
        run.shots.len() == 11,
        format!("expected 11 shots, got {}", run.shots.len()),
    )?;
    check(
        run.report.scorecard.total_points > 85.0 && run.report.scorecard.total_points <= 99.0,
        format!(
            "expected honest capped scorecard <= 99, got {}",
            run.report.scorecard.total_points
        ),
    )?;

    let json_path = out_dir.join("benchmark-report.json");
    let md_path = out_dir.join("benchmark-report.md");
    let pdf_path = out_dir.join("impeller-a3-7b.pdf");
    let dxf_path = out_dir.join("impeller-a3-7b.dxf");
    let nc_imp_s1 = out_dir.join("impeller-step1.nc");
    let nc_hsg_s1 = out_dir.join("housing-step1.nc");
    let nc_imp_s4 = out_dir.join("impeller-step4.nc");
    let nc_hsg_s4 = out_dir.join("housing-step4.nc");

    for path in [
        &json_path, &md_path, &pdf_path, &dxf_path, &nc_imp_s1, &nc_hsg_s1, &nc_imp_s4, &nc_hsg_s4,
    ] {
        let meta = fs::metadata(path)?;
        check(
            meta.len() > 0,
            format!("expected non-empty artifact {}", path.display()),
        )?;
    }

    let _ = fs::remove_dir_all(&out_dir);
    Ok(())
}

#[test]
#[ignore = "fast Step 2 CAE-only study (static + modal + bolted flange contact, no Drawing/CAM)"]
fn impeller_step2_cae_fast() -> Result<(), BenchError> {
    use calibr_bench::projects::impeller::cae::{
        run_bolted_flange_preload_fea, run_impeller_modal_fea, run_impeller_static_fea,
    };
    use calibr_bench::projects::impeller::geometry::build_and_evaluate_impeller;
    use calibr_bench::projects::impeller::params::{HousingParams, ImpellerParams};
    use numr::dtype::DType;
    use numr::runtime::Runtime;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let dtype = DType::F64;

    let step1_params = ImpellerParams::baseline();
    let housing_params = HousingParams::default();

    let imp_step1 = build_and_evaluate_impeller(&step1_params)?;
    let cae_step1 =
        run_impeller_static_fea::<CpuRuntime>(&step1_params, &imp_step1, 6.0, &client, dtype)?;
    let cae_modal = run_impeller_modal_fea::<CpuRuntime>(
        &step1_params,
        &imp_step1,
        cae_step1.mesh.clone(),
        &client,
        dtype,
    )?;
    let cae_flange = run_bolted_flange_preload_fea::<CpuRuntime>(&housing_params, &client, dtype)?;

    let f1_hz = cae_modal
        .result
        .frequencies_hz
        .first()
        .copied()
        .unwrap_or(0.0);

    eprintln!(
        "[impeller_step2_cae_fast] static: peak_vm={:.2} MPa, blade_root_vm={:.2} MPa, \
         min_fos={:.2}, max_disp={:.4} mm, rel_dF={:.3e}, rel_dM={:.3e}, elems={}, tris={}",
        cae_step1.result.max_von_mises_mpa,
        cae_step1.blade_root_peak_von_mises_mpa,
        cae_step1.min_fos,
        cae_step1.max_displacement_mm,
        cae_step1.equilibrium.relative_force_imbalance,
        cae_step1.equilibrium.relative_moment_imbalance,
        cae_step1.mesh.elements.len(),
        cae_step1.pressure_triangle_count,
    );
    eprintln!(
        "[impeller_step2_cae_fast] modal: f1={f1_hz:.1} Hz, min_doublet_split={:.3}%, f1..f6={:?}",
        100.0 * cae_modal.min_doublet_rel_diff,
        cae_modal.result.frequencies_hz,
    );
    eprintln!(
        "[impeller_step2_cae_fast] contact: separated={}, residual_clamp={:.1} N, \
         oring_gap={:.6} mm, thrust={:.1} N",
        cae_flange.result.flange_separated,
        cae_flange.result.flange_clamping_force_n,
        cae_flange.oring_max_gap_mm,
        cae_flange.service_axial_thrust_n,
    );

    check(
        cae_step1.equilibrium.relative_force_imbalance < 0.01
            && cae_step1.equilibrium.relative_moment_imbalance < 0.01
            && cae_step1.min_fos >= 1.5,
        format!(
            "step2 static failed: peak_vm={:.2} MPa, min_fos={:.2}, rel_dF={:.3e}, rel_dM={:.3e}",
            cae_step1.result.max_von_mises_mpa,
            cae_step1.min_fos,
            cae_step1.equilibrium.relative_force_imbalance,
            cae_step1.equilibrium.relative_moment_imbalance
        ),
    )?;
    check(
        cae_modal.result.frequencies_hz.len() == 6
            && (2000.0..=6500.0).contains(&f1_hz)
            && cae_modal.min_doublet_rel_diff < 0.015,
        format!(
            "step2 modal failed: n_modes={}, f1={f1_hz:.1} Hz, min_doublet_split={:.3}%",
            cae_modal.result.frequencies_hz.len(),
            100.0 * cae_modal.min_doublet_rel_diff
        ),
    )?;
    check(
        !cae_flange.result.flange_separated
            && cae_flange.result.flange_clamping_force_n > 0.0
            && cae_flange.oring_max_gap_mm <= 1.0e-4,
        format!(
            "step2 contact failed: separated={}, residual_clamp={:.1} N, oring_gap={:.6} mm",
            cae_flange.result.flange_separated,
            cae_flange.result.flange_clamping_force_n,
            cae_flange.oring_max_gap_mm
        ),
    )?;

    Ok(())
}

#[test]
#[ignore = "Step 3 stress-upgrade impeller mesh-only regression gate"]
fn impeller_step3_meshes_cleanly() -> Result<(), BenchError> {
    use calibr::sim::{ElementOrder, generate_tet_mesh_from_solid};
    use calibr_bench::projects::impeller::geometry::build_and_evaluate_impeller;
    use calibr_bench::projects::impeller::params::ImpellerParams;

    let step3_params = ImpellerParams::baseline().with_stress_upgrade();
    let imp_step3 = build_and_evaluate_impeller(&step3_params)?;
    let mesh = generate_tet_mesh_from_solid(
        &imp_step3.body.solid.model,
        imp_step3.body.solid.solid,
        6.0,
        ElementOrder::Tet10Straight,
    )?;

    check(
        !mesh.elements.is_empty() && !mesh.nodes.is_empty(),
        format!(
            "expected non-empty Step 3 mesh, got {} elements and {} nodes",
            mesh.elements.len(),
            mesh.nodes.len()
        ),
    )?;

    Ok(())
}
