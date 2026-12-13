use std::collections::BTreeSet;
use std::f64::consts::PI;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use numr::dtype::DType;
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuDevice, CpuRuntime};

use super::{
    DirichletBc, HAdaptiveConfig, IsotropicMaterial, NodalLoad, SparsePreconditioner,
    StaticSolverConfig, SurfaceTraction, build_bearing_nodal_loads, build_torque_nodal_loads,
    compute_nodal_fos, probe_point_stress, solve_h_adaptive_static, solve_tet_buckling,
    solve_tet_static, solve_tet_static_with_config,
};
use crate::error::{SimError, add3, cross3, dot3, norm3, scale3, sub3};
use crate::mesher::{ElementOrder, TetMesh, generate_tet_mesh_from_box};

#[test]
fn sparse_preconditioners_match_cantilever_deflection() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    // Slender cantilever beam: L = 100 mm, b = 10 mm, h = 10 mm, F = -100 N at x = L.
    let length = 100.0;
    let width = 10.0;
    let height = 10.0;
    let mesh = generate_tet_mesh_from_box(
        [0.0, 0.0, 0.0],
        [length, width, height],
        8,
        2,
        2,
        ElementOrder::Tet10Straight,
    )?;
    let mat = IsotropicMaterial::steel();

    let fixed_nodes: BTreeSet<usize> = mesh
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, p)| (p[0].abs() < 1e-6).then_some(i))
        .collect();
    let tip_nodes: Vec<usize> = mesh
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, p)| ((p[0] - length).abs() < 1e-6).then_some(i))
        .collect();
    let bcs = vec![DirichletBc {
        nodes: fixed_nodes,
        fix_xyz: [true, true, true],
        prescribed_mm: [0.0, 0.0, 0.0],
    }];
    let total_load = -100.0;
    let per_node = total_load / (tip_nodes.len() as f64);
    let loads: Vec<NodalLoad> = tip_nodes
        .iter()
        .map(|&node| NodalLoad {
            node,
            force_n: [0.0, 0.0, per_node],
        })
        .collect();

    let baseline =
        solve_tet_static::<CpuRuntime>(&mesh, &mat, &bcs, &loads, &[], &client, DType::F64)?;
    let tip_deflection = |disps: &[[f64; 3]]| -> f64 {
        tip_nodes.iter().map(|&n| disps[n][2]).sum::<f64>() / (tip_nodes.len() as f64)
    };
    let base_w = tip_deflection(&baseline.displacements_mm);

    // Euler-Bernoulli analytical tip deflection delta = F * L^3 / (3 * E * I).
    let i_yy = width * height.powi(3) / 12.0;
    let euler_w = total_load * length.powi(3) / (3.0 * mat.youngs_modulus_mpa * i_yy);
    assert!(
        ((base_w - euler_w) / euler_w).abs() < 0.05,
        "baseline cantilever deflection {base_w} should match analytical {euler_w}"
    );

    for precond in [
        SparsePreconditioner::Jacobi,
        SparsePreconditioner::Ic0,
        SparsePreconditioner::Chebyshev,
        SparsePreconditioner::Amg,
    ] {
        let cfg = StaticSolverConfig {
            preconditioner: precond,
            tolerance: 1e-9,
            max_iterations: 6_000,
            cancel: None,
        };
        let res = solve_tet_static_with_config::<CpuRuntime>(
            &mesh,
            &mat,
            &bcs,
            &loads,
            &[],
            &cfg,
            &client,
            DType::F64,
        )?;
        let w = tip_deflection(&res.displacements_mm);
        let rel_diff = ((w - base_w) / base_w).abs();
        assert!(
            rel_diff < 1e-4,
            "preconditioner {precond:?} differed from baseline by {rel_diff:.3e} (w={w}, base={base_w})"
        );
    }
    Ok(())
}

#[test]
fn cantilever_reaction_force_equilibrium() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    let length = 80.0;
    let width = 10.0;
    let height = 10.0;
    let mesh = generate_tet_mesh_from_box(
        [0.0, 0.0, 0.0],
        [length, width, height],
        6,
        2,
        2,
        ElementOrder::Tet4,
    )?;
    let mat = IsotropicMaterial::steel();

    let fixed_nodes: BTreeSet<usize> = mesh
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, p)| (p[0].abs() < 1e-6).then_some(i))
        .collect();
    let tip_nodes: Vec<usize> = mesh
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, p)| ((p[0] - length).abs() < 1e-6).then_some(i))
        .collect();

    let bcs = vec![DirichletBc {
        nodes: fixed_nodes.clone(),
        fix_xyz: [true, true, true],
        prescribed_mm: [0.0, 0.0, 0.0],
    }];
    let total_fx = 50.0;
    let total_fz = -250.0;
    let inv_n = (tip_nodes.len() as f64).recip();
    let loads: Vec<NodalLoad> = tip_nodes
        .iter()
        .map(|&node| NodalLoad {
            node,
            force_n: [total_fx * inv_n, 0.0, total_fz * inv_n],
        })
        .collect();

    let res = solve_tet_static::<CpuRuntime>(&mesh, &mat, &bcs, &loads, &[], &client, DType::F64)?;

    assert_eq!(res.reaction_forces_n.len(), mesh.nodes.len());
    assert!(
        res.reaction_balance_residual_n < 1e-6,
        "reaction balance residual {} >= 1e-6",
        res.reaction_balance_residual_n
    );
    assert!((res.total_applied_load_n[0] - total_fx).abs() < 1e-9);
    assert!(res.total_applied_load_n[1].abs() < 1e-9);
    assert!((res.total_applied_load_n[2] - total_fz).abs() < 1e-9);
    assert!((res.total_reaction_n[0] + total_fx).abs() < 1e-6);
    assert!(res.total_reaction_n[1].abs() < 1e-6);
    assert!((res.total_reaction_n[2] + total_fz).abs() < 1e-6);

    for (ni, &r) in res.reaction_forces_n.iter().enumerate() {
        if !fixed_nodes.contains(&ni) {
            assert_eq!(r, [0.0, 0.0, 0.0], "unconstrained node {ni} had reaction");
        }
    }
    Ok(())
}

#[test]
fn torque_nodal_loads_exact_net_torque_and_zero_force() {
    let n_ring = 24usize;
    let radius = 15.0_f64;
    let mut nodes = Vec::with_capacity(n_ring);
    for i in 0..n_ring {
        let theta = 2.0 * PI * (i as f64) / (n_ring as f64);
        nodes.push([radius * theta.cos(), radius * theta.sin(), 5.0]);
    }
    let mesh = TetMesh {
        nodes,
        elements: Vec::new(),
        order: ElementOrder::Tet4,
        boundary_face_nodes: Default::default(),
        boundary_face_tris: Default::default(),
        boundary_edge_nodes: Default::default(),
        boundary_edge_segs: Default::default(),
        vertex_nodes: Default::default(),
        named_sets: Default::default(),
    };
    let node_indices: Vec<usize> = (0..n_ring).collect();
    let origin = [0.0, 0.0, 5.0];
    let axis = [0.0, 0.0, 1.0];
    let target_torque_nm = 42.5;

    let loads = build_torque_nodal_loads(&mesh, &node_indices, origin, axis, target_torque_nm);
    assert_eq!(loads.len(), n_ring);

    let mut net_force = [0.0_f64; 3];
    let mut net_torque_nmm = 0.0_f64;
    for load in &loads {
        net_force = add3(net_force, load.force_n);
        let r = sub3(mesh.nodes[load.node], origin);
        net_torque_nmm += dot3(cross3(r, load.force_n), axis);
    }
    let net_torque_nm = net_torque_nmm * 1e-3;
    assert!(
        (net_torque_nm - target_torque_nm).abs() < 1e-9,
        "net torque {net_torque_nm} != {target_torque_nm}"
    );
    assert!(
        norm3(net_force) < 1e-9,
        "net force {net_force:?} should be ~0"
    );
}

#[test]
fn bearing_nodal_loads_exact_net_force_along_load_dir() {
    let n_ring = 36usize;
    let radius = 20.0_f64;
    let mut nodes = Vec::with_capacity(n_ring);
    for i in 0..n_ring {
        let theta = 2.0 * PI * (i as f64) / (n_ring as f64);
        nodes.push([radius * theta.cos(), radius * theta.sin(), 0.0]);
    }
    let mesh = TetMesh {
        nodes,
        elements: Vec::new(),
        order: ElementOrder::Tet4,
        boundary_face_nodes: Default::default(),
        boundary_face_tris: Default::default(),
        boundary_edge_nodes: Default::default(),
        boundary_edge_segs: Default::default(),
        vertex_nodes: Default::default(),
        named_sets: Default::default(),
    };
    let node_indices: Vec<usize> = (0..n_ring).collect();
    let origin = [0.0, 0.0, 0.0];
    let axis = [0.0, 0.0, 1.0];
    let load_dir = [1.0, 0.0, 0.0];
    let total_force_n = 1_250.0;

    let loads =
        build_bearing_nodal_loads(&mesh, &node_indices, origin, axis, load_dir, total_force_n);
    assert!(!loads.is_empty());
    assert!(
        loads.len() < n_ring,
        "only loaded half-cylinder should receive loads"
    );

    let mut net_force = [0.0_f64; 3];
    let dir_unit = scale3(load_dir, norm3(load_dir).recip());
    for load in &loads {
        net_force = add3(net_force, load.force_n);
        let p = mesh.nodes[load.node];
        assert!(
            dot3(p, dir_unit) > 0.0,
            "loaded node must lie on cos(theta) > 0 half"
        );
    }
    let along_dir = dot3(net_force, dir_unit);
    assert!(
        (along_dir - total_force_n).abs() < 1e-9,
        "net bearing force along load_dir {along_dir} != {total_force_n}"
    );
    assert!(
        net_force[1].abs() < 1e-9 && net_force[2].abs() < 1e-9,
        "symmetric bearing transverse net force should vanish, got {net_force:?}"
    );
}

#[test]
fn probe_point_stress_recovers_exact_interior_field() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    // Uniaxial tension block: L = 40 mm, cross-section 10x10 mm, sigma_xx = 100 MPa.
    let length = 40.0;
    let width = 10.0;
    let height = 10.0;
    let mesh = generate_tet_mesh_from_box(
        [0.0, 0.0, 0.0],
        [length, width, height],
        4,
        2,
        2,
        ElementOrder::Tet4,
    )?;
    let mat = IsotropicMaterial::steel();
    let sigma_xx = 100.0;

    // Statically determinate roller supports allowing free Poisson contraction (nu = 0.3).
    let x0_nodes: BTreeSet<usize> = mesh
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, p)| (p[0].abs() < 1e-6).then_some(i))
        .collect();
    let y0_nodes: BTreeSet<usize> = mesh
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, p)| (p[1].abs() < 1e-6).then_some(i))
        .collect();
    let z0_nodes: BTreeSet<usize> = mesh
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, p)| (p[2].abs() < 1e-6).then_some(i))
        .collect();
    let bcs = vec![
        DirichletBc {
            nodes: x0_nodes,
            fix_xyz: [true, false, false],
            prescribed_mm: [0.0, 0.0, 0.0],
        },
        DirichletBc {
            nodes: y0_nodes,
            fix_xyz: [false, true, false],
            prescribed_mm: [0.0, 0.0, 0.0],
        },
        DirichletBc {
            nodes: z0_nodes,
            fix_xyz: [false, false, true],
            prescribed_mm: [0.0, 0.0, 0.0],
        },
    ];

    let x_max_tris: Vec<[usize; 3]> = mesh
        .boundary_triangles()
        .into_iter()
        .filter(|tri| {
            tri.iter()
                .all(|&ni| (mesh.nodes[ni][0] - length).abs() < 1e-6)
        })
        .collect();
    let tractions = vec![SurfaceTraction {
        triangles: x_max_tris,
        traction_mpa: [sigma_xx, 0.0, 0.0],
    }];

    let res =
        solve_tet_static::<CpuRuntime>(&mesh, &mat, &bcs, &[], &tractions, &client, DType::F64)?;

    let yield_mpa = 250.0;
    let query = [23.5, 4.2, 6.1];
    let probe = probe_point_stress(&mesh, &res, query, Some(yield_mpa))
        .ok_or("probe_point_stress returned None for interior point")?;

    let expected_ux = (sigma_xx / mat.youngs_modulus_mpa) * query[0];
    let expected_uy = -mat.poisson_ratio * (sigma_xx / mat.youngs_modulus_mpa) * query[1];
    let expected_uz = -mat.poisson_ratio * (sigma_xx / mat.youngs_modulus_mpa) * query[2];

    assert!(
        (probe.displacement_mm[0] - expected_ux).abs() < 1e-6,
        "ux={} vs expected {}",
        probe.displacement_mm[0],
        expected_ux
    );
    assert!(
        (probe.displacement_mm[1] - expected_uy).abs() < 1e-6,
        "uy={} vs expected {}",
        probe.displacement_mm[1],
        expected_uy
    );
    assert!(
        (probe.displacement_mm[2] - expected_uz).abs() < 1e-6,
        "uz={} vs expected {}",
        probe.displacement_mm[2],
        expected_uz
    );
    assert!(
        (probe.von_mises_mpa - sigma_xx).abs() < 1e-4,
        "von_mises={} vs expected {sigma_xx}",
        probe.von_mises_mpa
    );
    let expected_fos = yield_mpa / sigma_xx;
    let fos = probe.factor_of_safety.ok_or("expected Some(fos)")?;
    assert!((fos - expected_fos).abs() < 1e-4);

    let (nodal_fos, min_fos) = compute_nodal_fos(&res, yield_mpa);
    assert_eq!(nodal_fos.len(), mesh.nodes.len());
    assert!((min_fos - expected_fos).abs() < 1e-4);
    Ok(())
}

#[test]
fn h_adaptive_static_converges_and_respects_cancellation() -> Result<(), Box<dyn std::error::Error>>
{
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let mat = IsotropicMaterial::steel();
    let dims = [20.0, 10.0, 10.0];

    let build_mesh = |edge_mm: f64| {
        let nx = (dims[0] / edge_mm).ceil().max(1.0) as usize;
        let ny = (dims[1] / edge_mm).ceil().max(1.0) as usize;
        let nz = (dims[2] / edge_mm).ceil().max(1.0) as usize;
        generate_tet_mesh_from_box([0.0, 0.0, 0.0], dims, nx, ny, nz, ElementOrder::Tet4)
    };
    let build_bcs_and_loads = |mesh: &TetMesh| {
        let x0: BTreeSet<usize> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p[0].abs() < 1e-6).then_some(i))
            .collect();
        let y0: BTreeSet<usize> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p[1].abs() < 1e-6).then_some(i))
            .collect();
        let z0: BTreeSet<usize> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p[2].abs() < 1e-6).then_some(i))
            .collect();
        let bcs = vec![
            DirichletBc {
                nodes: x0,
                fix_xyz: [true, false, false],
                prescribed_mm: [0.0, 0.0, 0.0],
            },
            DirichletBc {
                nodes: y0,
                fix_xyz: [false, true, false],
                prescribed_mm: [0.0, 0.0, 0.0],
            },
            DirichletBc {
                nodes: z0,
                fix_xyz: [false, false, true],
                prescribed_mm: [0.0, 0.0, 0.0],
            },
        ];
        let x_max_tris: Vec<[usize; 3]> = mesh
            .boundary_triangles()
            .into_iter()
            .filter(|tri| {
                tri.iter()
                    .all(|&ni| (mesh.nodes[ni][0] - dims[0]).abs() < 1e-6)
            })
            .collect();
        let tractions = vec![SurfaceTraction {
            triangles: x_max_tris,
            traction_mpa: [50.0, 0.0, 0.0],
        }];
        Ok((bcs, Vec::new(), tractions))
    };

    let cfg = HAdaptiveConfig {
        initial_edge_mm: 10.0,
        max_passes: 3,
        refinement_ratio: 0.6,
        target_rel_change: 0.01,
        cancel: None,
    };
    let solver_cfg = StaticSolverConfig::default();

    let out = solve_h_adaptive_static::<CpuRuntime, _, _>(
        &cfg,
        &solver_cfg,
        &mat,
        build_mesh,
        build_bcs_and_loads,
        &client,
        DType::F64,
    )?;
    assert!(out.converged, "uniform tension block should converge");
    assert!(!out.possible_singularity);
    assert_eq!(out.steps.len(), 2);
    assert!((out.final_result.max_von_mises_mpa - 50.0).abs() < 1e-3);

    // Verify AtomicBool cancellation returns SimError::Cancelled immediately.
    let cancel_flag = Arc::new(AtomicBool::new(true));
    let cancelled_cfg = HAdaptiveConfig {
        cancel: Some(cancel_flag),
        ..cfg
    };
    let err = solve_h_adaptive_static::<CpuRuntime, _, _>(
        &cancelled_cfg,
        &solver_cfg,
        &mat,
        build_mesh,
        build_bcs_and_loads,
        &client,
        DType::F64,
    );
    assert!(
        matches!(err, Err(SimError::Cancelled)),
        "expected Err(SimError::Cancelled), got {err:?}"
    );
    Ok(())
}

#[test]
fn euler_column_buckling_matches_euler_bernoulli_trend() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let mat = IsotropicMaterial::steel();
    let b = 10.0;
    let h = 10.0;
    let ref_load_n = 1_000.0;

    let solve_blf = |length: f64| -> Result<f64, Box<dyn std::error::Error>> {
        let mesh = generate_tet_mesh_from_box(
            [0.0, 0.0, 0.0],
            [length, b, h],
            8,
            2,
            2,
            ElementOrder::Tet10Straight,
        )?;
        let fixed_nodes: BTreeSet<usize> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p[0].abs() < 1e-6).then_some(i))
            .collect();
        let bcs = vec![DirichletBc {
            nodes: fixed_nodes,
            fix_xyz: [true, true, true],
            prescribed_mm: [0.0, 0.0, 0.0],
        }];
        let x_max_tris: Vec<[usize; 3]> = mesh
            .boundary_triangles()
            .into_iter()
            .filter(|tri| {
                tri.iter()
                    .all(|&ni| (mesh.nodes[ni][0] - length).abs() < 1e-6)
            })
            .collect();
        let sigma_comp = -ref_load_n / (b * h);
        let tractions = vec![SurfaceTraction {
            triangles: x_max_tris,
            traction_mpa: [sigma_comp, 0.0, 0.0],
        }];
        let buck = solve_tet_buckling::<CpuRuntime>(
            &mesh,
            &mat,
            &bcs,
            &[],
            &tractions,
            1,
            &client,
            DType::F64,
        )?;
        Ok(buck.critical_load_factors[0])
    };

    let l1 = 100.0;
    let l2 = 150.0;
    let blf1 = solve_blf(l1)?;
    let blf2 = solve_blf(l2)?;

    assert!(
        blf1.is_finite() && blf1 > 0.0,
        "BLF1 must be positive finite"
    );
    assert!(
        blf2.is_finite() && blf2 > 0.0,
        "BLF2 must be positive finite"
    );
    assert!(
        blf1 > blf2,
        "shorter column must have higher BLF: blf1={blf1}, blf2={blf2}"
    );

    // Fixed-free Euler critical load P_cr = pi^2 * E * I / (4 * L^2).
    let i_min = b * h.powi(3) / 12.0;
    let p_cr_1 = PI * PI * mat.youngs_modulus_mpa * i_min / (4.0 * l1 * l1);
    let p_cr_2 = PI * PI * mat.youngs_modulus_mpa * i_min / (4.0 * l2 * l2);
    let rel_err_1 = ((blf1 * ref_load_n - p_cr_1) / p_cr_1).abs();
    let rel_err_2 = ((blf2 * ref_load_n - p_cr_2) / p_cr_2).abs();
    assert!(
        rel_err_1 < 0.10 && rel_err_2 < 0.10,
        "buckling loads should match Euler-Bernoulli trend: rel_err_1={rel_err_1:.3}, rel_err_2={rel_err_2:.3}"
    );
    Ok(())
}
