//! Scale and peak-RSS gate for `calibr-sim`: a sparse CSR Tet4 static solve at roughly four
//! times the DOF count of `gate_6_sparse_csr_high_dof_scaling` in `sim_gates.rs`.
//!
//! The RSS check reads `VmHWM` from `/proc/self/status`, so it is per process. Run it under
//! `cargo nextest`, which executes each test in its own process; under plain `cargo test` the
//! high-water mark also includes every other test that ran earlier in the same binary.

#![cfg(target_os = "linux")]

use std::collections::BTreeSet;
use std::time::Instant;

use calibr_sim::{
    DirichletBc, ElementOrder, IsotropicMaterial, SurfaceTraction, assemble_tet_stiffness_csr,
    generate_tet_mesh_from_box, solve_tet_static,
};
use numr::dtype::DType;
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuDevice, CpuRuntime};

/// Wall-time budget for the solve, in seconds (about 7x the measured solve). One budget
/// covers debug and release because the workspace builds its solver dependencies optimised.
const TIME_BUDGET_S: f64 = 30.0;
/// Peak resident set size budget for the whole process, in bytes (about 2.8x the measured
/// peak; a dense fallback at this size would need well over 10 GiB).
const RSS_BUDGET_BYTES: u64 = 512 * 1024 * 1024;

/// Reads the process peak resident set size (`VmHWM`) from `/proc/self/status`, in bytes.
fn peak_rss_bytes() -> Result<u64, Box<dyn std::error::Error>> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let line = status
        .lines()
        .find(|l| l.starts_with("VmHWM:"))
        .ok_or("VmHWM missing from /proc/self/status")?;
    let kib: u64 = line
        .split_whitespace()
        .nth(1)
        .ok_or("VmHWM line has no value")?
        .parse()?;
    Ok(kib * 1024)
}

#[test]
fn scale_rss_gate_sparse_csr_4x_dofs() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    let length = 100.0;
    let width = 20.0;
    let height = 20.0;
    let sigma_x = 10.0;
    let mat = IsotropicMaterial::steel();

    // 40 x 20 x 19 = 15,200 nodes -> 45,600 DOFs (~3.9x the 11,700 DOFs of gate 6).
    let mesh = generate_tet_mesh_from_box(
        [0.0, 0.0, 0.0],
        [length, width, height],
        39,
        19,
        18,
        ElementOrder::Tet4,
    )?;
    let n_dof = mesh.nodes.len() * 3;
    assert!(
        n_dof >= 40_000,
        "expected >= 40,000 DOFs for scale gate, got {n_dof}"
    );

    let csr = assemble_tet_stiffness_csr(&mesh, &mat)?;
    let dense_entries = n_dof * n_dof;
    assert!(
        csr.nnz() * 50 < dense_entries,
        "CSR stiffness matrix is not sufficiently sparse: nnz={} vs dense={dense_entries}",
        csr.nnz()
    );

    let x_min = mesh.named_sets.get("x_min").ok_or("missing x_min set")?;
    let x_min_y0: BTreeSet<usize> = x_min
        .iter()
        .copied()
        .filter(|&ni| mesh.nodes[ni][1].abs() < 1e-6)
        .collect();
    let x_min_z0: BTreeSet<usize> = x_min
        .iter()
        .copied()
        .filter(|&ni| mesh.nodes[ni][2].abs() < 1e-6)
        .collect();
    let bcs = vec![
        DirichletBc {
            nodes: x_min.clone(),
            fix_xyz: [true, false, false],
            prescribed_mm: [0.0; 3],
        },
        DirichletBc {
            nodes: x_min_y0,
            fix_xyz: [false, true, false],
            prescribed_mm: [0.0; 3],
        },
        DirichletBc {
            nodes: x_min_z0,
            fix_xyz: [false, false, true],
            prescribed_mm: [0.0; 3],
        },
    ];

    let tip_tris = mesh.boundary_triangles_in_set("x_max");
    assert!(!tip_tris.is_empty());
    let tractions = vec![SurfaceTraction {
        triangles: tip_tris,
        traction_mpa: [sigma_x, 0.0, 0.0],
    }];

    let t0 = Instant::now();
    let sol =
        solve_tet_static::<CpuRuntime>(&mesh, &mat, &bcs, &[], &tractions, &client, DType::F64)?;
    let elapsed_s = t0.elapsed().as_secs_f64();
    let rss_bytes = peak_rss_bytes()?;

    let time_budget_s = TIME_BUDGET_S;
    eprintln!(
        "scale_rss_gate: dofs={n_dof} nnz={} solve_s={elapsed_s:.3} peak_rss_mib={:.1}",
        csr.nnz(),
        rss_bytes as f64 / (1024.0 * 1024.0)
    );

    assert!(
        elapsed_s < time_budget_s,
        "scale solve ({n_dof} DOFs, nnz={}) exceeded {time_budget_s:.0} s budget: {elapsed_s:.3} s",
        csr.nnz()
    );
    assert!(
        rss_bytes < RSS_BUDGET_BYTES,
        "peak RSS {rss_bytes} B exceeded budget {RSS_BUDGET_BYTES} B"
    );
    assert!(
        sol.equilibrium_residual < 1e-5,
        "scale sparse CSR residual too large: {:.3e}",
        sol.equilibrium_residual
    );

    Ok(())
}
