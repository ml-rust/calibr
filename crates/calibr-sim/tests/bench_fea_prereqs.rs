//! Analytical verification suite for centrifugal loads, reaction equilibrium checks,
//! and multi-material stiffness, stress recovery, contact, and bolt preload solvers.

use std::collections::{BTreeMap, BTreeSet};

use calibr_sim::{
    BoltPreloadSpec, ContactPairSpec, ContactSolverConfig, ContactStatus, DirichletBc,
    ElementOrder, IsotropicMaterial, NodalLoad, SimError, SparsePreconditioner, StaticSolverConfig,
    SurfaceTraction, TetMesh, assemble_tet_stiffness_csr_multimaterial,
    build_centrifugal_nodal_loads, build_torque_nodal_loads, compute_reaction_equilibrium,
    generate_tet_mesh_from_box, solve_bolt_preload_static_multimaterial,
    solve_contact_static_multimaterial, solve_tet_static_with_config,
};
use numr::dtype::DType;
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuDevice, CpuRuntime};

fn vec_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn vec_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn vec_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn vec_norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn element_centroid(mesh: &TetMesh, elem: &[usize]) -> [f64; 3] {
    let mut sum = [0.0_f64; 3];
    for &ni in &elem[..4] {
        sum = vec_add(sum, mesh.nodes[ni]);
    }
    [0.25 * sum[0], 0.25 * sum[1], 0.25 * sum[2]]
}

fn merge_two_tet_meshes(a: &TetMesh, b: &TetMesh) -> (TetMesh, usize) {
    let offset = a.nodes.len();
    let mut nodes = a.nodes.clone();
    nodes.extend_from_slice(&b.nodes);
    let mut elements = a.elements.clone();
    for elem in &b.elements {
        elements.push(elem.iter().map(|&n| n + offset).collect());
    }
    (
        TetMesh {
            order: a.order,
            nodes,
            elements,
            boundary_face_nodes: BTreeMap::new(),
            boundary_face_tris: BTreeMap::new(),
            boundary_edge_nodes: BTreeMap::new(),
            boundary_edge_segs: BTreeMap::new(),
            vertex_nodes: BTreeMap::new(),
            named_sets: BTreeMap::new(),
        },
        offset,
    )
}

fn find_nodes_at_z(mesh: &TetMesh, start: usize, end: usize, z_target: f64) -> Vec<usize> {
    (start..end)
        .filter(|&i| (mesh.nodes[i][2] - z_target).abs() < 1e-6)
        .collect()
}

fn find_surface_tris_at_z(
    mesh: &TetMesh,
    start: usize,
    end: usize,
    z_target: f64,
    outward_z: f64,
) -> Vec<[usize; 3]> {
    let mut tris = Vec::new();
    for [i0, i1, i2] in mesh.boundary_triangles() {
        if i0 < start || i0 >= end || i1 < start || i1 >= end || i2 < start || i2 >= end {
            continue;
        }
        if (mesh.nodes[i0][2] - z_target).abs() < 1e-6
            && (mesh.nodes[i1][2] - z_target).abs() < 1e-6
            && (mesh.nodes[i2][2] - z_target).abs() < 1e-6
        {
            let p0 = mesh.nodes[i0];
            let p1 = mesh.nodes[i1];
            let p2 = mesh.nodes[i2];
            let nz = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
            if nz * outward_z > 0.0 {
                tris.push([i0, i1, i2]);
            } else {
                tris.push([i0, i2, i1]);
            }
        }
    }
    tris
}

fn build_stacked_blocks_contact_pairs(
    mesh: &TetMesh,
    offset: usize,
    z_iface: f64,
    area_total: f64,
    k_n: f64,
) -> Result<Vec<ContactPairSpec>, Box<dyn std::error::Error>> {
    let slave_nodes = find_nodes_at_z(mesh, offset, mesh.nodes.len(), z_iface);
    let master_tris = find_surface_tris_at_z(mesh, 0, offset, z_iface, 1.0);
    if slave_nodes.is_empty() || master_tris.is_empty() {
        return Err("missing contact slave nodes or master triangles".into());
    }
    let area_per_node = area_total / (slave_nodes.len() as f64);

    let mut pairs = Vec::with_capacity(slave_nodes.len());
    for &sn in &slave_nodes {
        let p = mesh.nodes[sn];
        let mut best_tri = master_tris[0];
        let mut best_dist = f64::INFINITY;
        for &tri in &master_tris {
            let c0 = mesh.nodes[tri[0]];
            let c1 = mesh.nodes[tri[1]];
            let c2 = mesh.nodes[tri[2]];
            let cx = (c0[0] + c1[0] + c2[0]) / 3.0;
            let cy = (c0[1] + c1[1] + c2[1]) / 3.0;
            let d = (p[0] - cx).hypot(p[1] - cy);
            if d < best_dist {
                best_dist = d;
                best_tri = tri;
            }
        }
        pairs.push(ContactPairSpec {
            slave_node: sn,
            master_face: best_tri,
            normal_stiffness_n_per_mm: k_n,
            friction_coeff: 0.0,
            contact_area_mm2: area_per_node,
        });
    }
    Ok(pairs)
}

fn compute_compliance(
    mesh: &TetMesh,
    materials: &[IsotropicMaterial],
    mat_ids: &[usize],
    displacements_mm: &[[f64; 3]],
) -> Result<f64, Box<dyn std::error::Error>> {
    let k = assemble_tet_stiffness_csr_multimaterial(mesh, materials, mat_ids)?;
    let mut u_flat = Vec::with_capacity(mesh.nodes.len() * 3);
    for d in displacements_mm {
        u_flat.extend_from_slice(d);
    }
    let mut ku = vec![0.0_f64; u_flat.len()];
    k.matvec(&u_flat, &mut ku)?;
    Ok(u_flat.iter().zip(ku.iter()).map(|(&u, &ku)| u * ku).sum())
}

fn mean_vm_pair(mat_ids: &[usize], elem_vm: &[f64]) -> [f64; 2] {
    let mut sum_vm = [0.0_f64; 2];
    let mut cnt = [0usize; 2];
    for (&mid, &vm) in mat_ids.iter().zip(elem_vm.iter()) {
        sum_vm[mid] += vm;
        cnt[mid] += 1;
    }
    assert!(cnt[0] > 0 && cnt[1] > 0);
    [sum_vm[0] / (cnt[0] as f64), sum_vm[1] / (cnt[1] as f64)]
}

#[test]
fn centrifugal_bar_tet4_and_tet10_matches_analytical_force()
-> Result<(), Box<dyn std::error::Error>> {
    let length = 100.0;
    let width = 10.0;
    let height = 10.0;
    let density = 7_850.0;
    let omega = 250.0;
    let axis_origin = [0.0, 0.0, 0.0];
    let axis_dir = [0.0, 0.0, 1.0];

    let volume_m3 = (length * width * height) * 1e-9;
    let mass_kg = density * volume_m3;
    let expected_fx = mass_kg * omega * omega * (0.5 * length * 1e-3);

    for order in [ElementOrder::Tet4, ElementOrder::Tet10Straight] {
        let mesh = generate_tet_mesh_from_box(
            [0.0, -0.5 * width, -0.5 * height],
            [length, width, height],
            4,
            2,
            2,
            order,
        )?;
        let loads = build_centrifugal_nodal_loads(&mesh, density, axis_origin, axis_dir, omega)?;
        assert!(!loads.is_empty());
        for pair in loads.windows(2) {
            assert!(
                pair[0].node < pair[1].node,
                "centrifugal loads must be emitted in strictly ascending node order"
            );
        }

        let mut net_force = [0.0_f64; 3];
        let mut net_moment = [0.0_f64; 3];
        for load in &loads {
            net_force = vec_add(net_force, load.force_n);
            let r = vec_sub(mesh.nodes[load.node], axis_origin);
            net_moment = vec_add(net_moment, vec_cross(r, load.force_n));
        }

        let rel_fx_err = (net_force[0] - expected_fx).abs() / expected_fx;
        assert!(
            rel_fx_err < 1e-6,
            "order {order:?}: radial force {} vs analytical {expected_fx} (rel_err={rel_fx_err:.3e})",
            net_force[0]
        );
        assert!(
            net_force[1].abs() / expected_fx < 1e-9 && net_force[2].abs() / expected_fx < 1e-9,
            "order {order:?}: expected zero transverse force, got {net_force:?}"
        );
        assert!(
            vec_norm(net_moment) / (expected_fx * length) < 1e-9,
            "order {order:?}: expected zero net torque, got {net_moment:?}"
        );

        let neg_loads =
            build_centrifugal_nodal_loads(&mesh, density, axis_origin, axis_dir, -omega)?;
        assert_eq!(loads.len(), neg_loads.len());
        for (a, b) in loads.iter().zip(neg_loads.iter()) {
            assert_eq!(a.node, b.node);
            assert!(vec_norm(vec_sub(a.force_n, b.force_n)) < 1e-12);
        }

        assert!(
            build_centrifugal_nodal_loads(&mesh, 0.0, axis_origin, axis_dir, omega)?.is_empty()
        );
        assert!(
            build_centrifugal_nodal_loads(&mesh, density, axis_origin, axis_dir, 0.0)?.is_empty()
        );
    }

    let err_mesh = generate_tet_mesh_from_box(
        [0.0, 0.0, 0.0],
        [10.0, 10.0, 10.0],
        1,
        1,
        1,
        ElementOrder::Tet4,
    )?;
    assert!(matches!(
        build_centrifugal_nodal_loads(&err_mesh, -1.0, axis_origin, axis_dir, omega),
        Err(SimError::InvalidParameter(_))
    ));
    assert!(matches!(
        build_centrifugal_nodal_loads(&err_mesh, density, axis_origin, axis_dir, f64::NAN),
        Err(SimError::InvalidParameter(_))
    ));
    assert!(matches!(
        build_centrifugal_nodal_loads(&err_mesh, density, axis_origin, [0.0, 0.0, 0.0], omega),
        Err(SimError::InvalidParameter(_))
    ));
    assert!(matches!(
        build_centrifugal_nodal_loads(
            &err_mesh,
            density,
            [f64::INFINITY, 0.0, 0.0],
            axis_dir,
            omega
        ),
        Err(SimError::InvalidParameter(_))
    ));

    Ok(())
}

#[test]
fn centrifugal_symmetric_cube_oblique_axis_zero_net_force_and_moment()
-> Result<(), Box<dyn std::error::Error>> {
    let side = 20.0;
    let density = 2_700.0;
    let omega = 300.0;
    let axis_origin = [0.0, 0.0, 0.0];
    let axis_dir = [1.0, 1.0, 1.0];

    for order in [ElementOrder::Tet4, ElementOrder::Tet10Straight] {
        let mesh = generate_tet_mesh_from_box(
            [-0.5 * side, -0.5 * side, -0.5 * side],
            [side, side, side],
            2,
            2,
            2,
            order,
        )?;
        let loads = build_centrifugal_nodal_loads(&mesh, density, axis_origin, axis_dir, omega)?;
        assert!(!loads.is_empty());

        let mut net_force = [0.0_f64; 3];
        let mut net_moment = [0.0_f64; 3];
        let mut force_l1 = 0.0_f64;
        for load in &loads {
            net_force = vec_add(net_force, load.force_n);
            force_l1 += vec_norm(load.force_n);
            let r = vec_sub(mesh.nodes[load.node], axis_origin);
            net_moment = vec_add(net_moment, vec_cross(r, load.force_n));
        }

        assert!(force_l1 > 0.0);
        assert!(
            vec_norm(net_force) / force_l1 < 1e-10,
            "order {order:?}: non-zero net force {net_force:?} (l1={force_l1})"
        );
        assert!(
            vec_norm(net_moment) / (force_l1 * side) < 1e-10,
            "order {order:?}: non-zero net moment {net_moment:?}"
        );
    }

    Ok(())
}

#[test]
fn reaction_equilibrium_tet10_cantilever_and_torque_couple()
-> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    let length = 40.0;
    let width = 10.0;
    let height = 10.0;
    let mesh = generate_tet_mesh_from_box(
        [0.0, 0.0, 0.0],
        [length, width, height],
        4,
        2,
        2,
        ElementOrder::Tet10Straight,
    )?;
    let mat = IsotropicMaterial::steel();

    let x_min = mesh.named_sets.get("x_min").ok_or("missing x_min set")?;
    let x_max = mesh.named_sets.get("x_max").ok_or("missing x_max set")?;
    let bcs = vec![DirichletBc {
        nodes: x_min.clone(),
        fix_xyz: [true, true, true],
        prescribed_mm: [0.0, 0.0, 0.0],
    }];

    let tip_corner = mesh
        .nodes
        .iter()
        .position(|p| {
            (p[0] - length).abs() < 1e-6
                && (p[1] - width).abs() < 1e-6
                && (p[2] - height).abs() < 1e-6
        })
        .ok_or("missing tip corner node")?;
    let off_axis_loads = vec![NodalLoad {
        node: tip_corner,
        force_n: [35.0, -45.0, 60.0],
    }];
    let tip_tris = mesh.boundary_triangles_in_set("x_max");
    assert!(!tip_tris.is_empty());
    let tractions = vec![SurfaceTraction {
        triangles: tip_tris,
        traction_mpa: [1.5, 0.8, -1.2],
    }];

    let solver_cfg = StaticSolverConfig {
        preconditioner: SparsePreconditioner::Jacobi,
        tolerance: 1e-12,
        max_iterations: 8_000,
        cancel: None,
    };
    let res = solve_tet_static_with_config::<CpuRuntime>(
        &mesh,
        &mat,
        &bcs,
        &off_axis_loads,
        &tractions,
        &solver_cfg,
        &client,
        DType::F64,
    )?;

    let moment_origin = [12.5, -3.0, 7.0];
    let rep = compute_reaction_equilibrium(
        &mesh,
        &mat,
        &bcs,
        &off_axis_loads,
        &tractions,
        &res,
        moment_origin,
    )?;

    assert!(
        rep.relative_force_imbalance < 1e-8,
        "cantilever relative_force_imbalance={} >= 1e-8",
        rep.relative_force_imbalance
    );
    assert!(
        rep.relative_moment_imbalance < 1e-8,
        "cantilever relative_moment_imbalance={} >= 1e-8",
        rep.relative_moment_imbalance
    );
    assert!(
        rep.free_dof_residual_norm < 1e-7,
        "cantilever free_dof_residual_norm={} >= 1e-7",
        rep.free_dof_residual_norm
    );
    assert!(
        vec_norm(rep.net_applied_moment_nmm) > 100.0,
        "off-axis load should produce substantial moment"
    );

    // Pure torque couple: net_applied_force_n == 0, non-zero net torque.
    let tip_nodes: Vec<usize> = x_max.iter().copied().collect();
    let torque_nm = 12.0;
    let torque_loads = build_torque_nodal_loads(
        &mesh,
        &tip_nodes,
        [length, 0.5 * width, 0.5 * height],
        [1.0, 0.0, 0.0],
        torque_nm,
    );
    let torque_res = solve_tet_static_with_config::<CpuRuntime>(
        &mesh,
        &mat,
        &bcs,
        &torque_loads,
        &[],
        &solver_cfg,
        &client,
        DType::F64,
    )?;
    let torque_origin = [0.0, 0.5 * width, 0.5 * height];
    let torque_rep = compute_reaction_equilibrium(
        &mesh,
        &mat,
        &bcs,
        &torque_loads,
        &[],
        &torque_res,
        torque_origin,
    )?;

    assert!(
        vec_norm(torque_rep.net_applied_force_n) < 1e-9,
        "pure torque couple must have zero net force, got {:?}",
        torque_rep.net_applied_force_n
    );
    assert!(
        (torque_rep.net_applied_moment_nmm[0] - torque_nm * 1e3).abs() < 1e-6,
        "expected torque {} Nmm, got {}",
        torque_nm * 1e3,
        torque_rep.net_applied_moment_nmm[0]
    );
    assert!(
        torque_rep.relative_force_imbalance < 1e-8,
        "torque couple relative_force_imbalance={} >= 1e-8",
        torque_rep.relative_force_imbalance
    );
    assert!(
        torque_rep.relative_moment_imbalance < 1e-8,
        "torque couple relative_moment_imbalance={} >= 1e-8",
        torque_rep.relative_moment_imbalance
    );
    assert!(
        torque_rep.free_dof_residual_norm < 1e-7,
        "torque couple free_dof_residual_norm={} >= 1e-7",
        torque_rep.free_dof_residual_norm
    );

    assert!(matches!(
        compute_reaction_equilibrium(
            &mesh,
            &mat,
            &bcs,
            &torque_loads,
            &[],
            &torque_res,
            [f64::NAN, 0.0, 0.0],
        ),
        Err(SimError::InvalidParameter(_))
    ));
    let mut bad_res = torque_res;
    bad_res.displacements_mm.pop();
    assert!(matches!(
        compute_reaction_equilibrium(
            &mesh,
            &mat,
            &bcs,
            &torque_loads,
            &[],
            &bad_res,
            torque_origin,
        ),
        Err(SimError::InvalidParameter(_))
    ));

    Ok(())
}

#[test]
fn multimaterial_series_and_parallel_bars_analytical() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    let e1 = 210_000.0;
    let e2 = 70_000.0;
    let materials = [
        IsotropicMaterial {
            youngs_modulus_mpa: e1,
            poisson_ratio: 0.0,
            density_kg_m3: 7_850.0,
            thermal_conductivity_w_mk: 50.0,
        },
        IsotropicMaterial {
            youngs_modulus_mpa: e2,
            poisson_ratio: 0.0,
            density_kg_m3: 2_700.0,
            thermal_conductivity_w_mk: 167.0,
        },
    ];
    let contact_cfg = ContactSolverConfig::default();

    // 1. Series bar: [0, 20] uses E1, [20, 40] uses E2.
    let l1 = 20.0;
    let l2 = 20.0;
    let w = 10.0;
    let h = 10.0;
    let area = w * h;
    let series_mesh = generate_tet_mesh_from_box(
        [0.0, 0.0, 0.0],
        [l1 + l2, w, h],
        4,
        1,
        1,
        ElementOrder::Tet4,
    )?;
    let series_mat_ids: Vec<usize> = series_mesh
        .elements
        .iter()
        .map(|elem| usize::from(element_centroid(&series_mesh, elem)[0] >= l1))
        .collect();

    let sx_min = series_mesh
        .named_sets
        .get("x_min")
        .ok_or("missing x_min")?
        .clone();
    let sy_min = series_mesh
        .named_sets
        .get("y_min")
        .ok_or("missing y_min")?
        .clone();
    let sz_min = series_mesh
        .named_sets
        .get("z_min")
        .ok_or("missing z_min")?
        .clone();
    let sx_max = series_mesh.named_sets.get("x_max").ok_or("missing x_max")?;
    let series_bcs = vec![
        DirichletBc {
            nodes: sx_min,
            fix_xyz: [true, false, false],
            prescribed_mm: [0.0; 3],
        },
        DirichletBc {
            nodes: sy_min,
            fix_xyz: [false, true, false],
            prescribed_mm: [0.0; 3],
        },
        DirichletBc {
            nodes: sz_min,
            fix_xyz: [false, false, true],
            prescribed_mm: [0.0; 3],
        },
    ];
    let sigma_0 = 100.0;
    let f_total = sigma_0 * area;
    let series_tractions = vec![SurfaceTraction {
        triangles: series_mesh.boundary_triangles_in_set("x_max"),
        traction_mpa: [sigma_0, 0.0, 0.0],
    }];

    let series_sol = solve_contact_static_multimaterial::<CpuRuntime>(
        &client,
        &series_mesh,
        &materials,
        &series_mat_ids,
        &series_bcs,
        &[],
        &series_tractions,
        &[],
        &contact_cfg,
        DType::F64,
    )?;
    assert!(series_sol.converged);

    let series_compliance = compute_compliance(
        &series_mesh,
        &materials,
        &series_mat_ids,
        &series_sol.static_result.displacements_mm,
    )?;
    let expected_series_delta = f_total * (l1 / (e1 * area) + l2 / (e2 * area));
    let expected_series_compliance = f_total * expected_series_delta;
    assert!(
        (series_compliance - expected_series_compliance).abs() / expected_series_compliance < 1e-6,
        "series compliance {series_compliance} vs analytical {expected_series_compliance}"
    );
    let mean_tip_ux: f64 = sx_max
        .iter()
        .map(|&ni| series_sol.static_result.displacements_mm[ni][0])
        .sum::<f64>()
        / (sx_max.len() as f64);
    assert!(
        (mean_tip_ux - expected_series_delta).abs() / expected_series_delta < 1e-6,
        "series tip ux {mean_tip_ux} vs {expected_series_delta}"
    );

    let [mean_vm_series_0, mean_vm_series_1] = mean_vm_pair(
        &series_mat_ids,
        &series_sol.static_result.element_von_mises_mpa,
    );
    assert!((mean_vm_series_0 - sigma_0).abs() / sigma_0 < 1e-6);
    assert!((mean_vm_series_1 - sigma_0).abs() / sigma_0 < 1e-6);
    assert!(((mean_vm_series_0 / mean_vm_series_1) - 1.0).abs() < 1e-6);

    // 2. Parallel bar: z in [0, 5] uses E1, z in [5, 10] uses E2 under uniform axial strain.
    let par_len = 40.0;
    let par_mesh = generate_tet_mesh_from_box(
        [0.0, 0.0, 0.0],
        [par_len, w, h],
        4,
        1,
        2,
        ElementOrder::Tet4,
    )?;
    let par_mat_ids: Vec<usize> = par_mesh
        .elements
        .iter()
        .map(|elem| usize::from(element_centroid(&par_mesh, elem)[2] >= 0.5 * h))
        .collect();
    let px_min = par_mesh
        .named_sets
        .get("x_min")
        .ok_or("missing x_min")?
        .clone();
    let px_max = par_mesh
        .named_sets
        .get("x_max")
        .ok_or("missing x_max")?
        .clone();
    let py_min = par_mesh
        .named_sets
        .get("y_min")
        .ok_or("missing y_min")?
        .clone();
    let pz_min = par_mesh
        .named_sets
        .get("z_min")
        .ok_or("missing z_min")?
        .clone();
    let delta_0 = 0.04;
    let par_bcs = vec![
        DirichletBc {
            nodes: px_min,
            fix_xyz: [true, false, false],
            prescribed_mm: [0.0; 3],
        },
        DirichletBc {
            nodes: px_max,
            fix_xyz: [true, false, false],
            prescribed_mm: [delta_0, 0.0, 0.0],
        },
        DirichletBc {
            nodes: py_min,
            fix_xyz: [false, true, false],
            prescribed_mm: [0.0; 3],
        },
        DirichletBc {
            nodes: pz_min,
            fix_xyz: [false, false, true],
            prescribed_mm: [0.0; 3],
        },
    ];

    let par_sol = solve_contact_static_multimaterial::<CpuRuntime>(
        &client,
        &par_mesh,
        &materials,
        &par_mat_ids,
        &par_bcs,
        &[],
        &[],
        &[],
        &contact_cfg,
        DType::F64,
    )?;
    assert!(par_sol.converged);

    let par_compliance = compute_compliance(
        &par_mesh,
        &materials,
        &par_mat_ids,
        &par_sol.static_result.displacements_mm,
    )?;
    let a_half = 0.5 * area;
    let expected_par_compliance = ((e1 * a_half + e2 * a_half) / par_len) * delta_0 * delta_0;
    assert!(
        (par_compliance - expected_par_compliance).abs() / expected_par_compliance < 1e-6,
        "parallel compliance {par_compliance} vs analytical {expected_par_compliance}"
    );

    let [mean_vm_par_0, mean_vm_par_1] =
        mean_vm_pair(&par_mat_ids, &par_sol.static_result.element_von_mises_mpa);
    let expected_sig1 = e1 * (delta_0 / par_len);
    let expected_sig2 = e2 * (delta_0 / par_len);
    assert!((mean_vm_par_0 - expected_sig1).abs() / expected_sig1 < 1e-6);
    assert!((mean_vm_par_1 - expected_sig2).abs() / expected_sig2 < 1e-6);
    let stress_ratio = mean_vm_par_0 / mean_vm_par_1;
    assert!(
        (stress_ratio - e1 / e2).abs() / (e1 / e2) < 1e-6,
        "parallel stress ratio {stress_ratio} vs {}",
        e1 / e2
    );

    // 3. Multi-body contact between dissimilar blocks (E1 = 210 GPa bottom, E2 = 70 GPa top).
    let h1 = 10.0;
    let h2 = 10.0;
    let lower =
        generate_tet_mesh_from_box([0.0, 0.0, 0.0], [w, w, h1], 3, 3, 2, ElementOrder::Tet4)?;
    let upper =
        generate_tet_mesh_from_box([0.0, 0.0, h1], [w, w, h2], 3, 3, 2, ElementOrder::Tet4)?;
    let n_lower_elems = lower.elements.len();
    let (contact_mesh, offset) = merge_two_tet_meshes(&lower, &upper);
    let mut contact_mat_ids = vec![0usize; n_lower_elems];
    contact_mat_ids.resize(contact_mesh.elements.len(), 1);
    let pairs = build_stacked_blocks_contact_pairs(&contact_mesh, offset, h1, area, 1e7)?;
    let bottom_nodes: BTreeSet<usize> = find_nodes_at_z(&contact_mesh, 0, offset, 0.0)
        .into_iter()
        .collect();
    let upper_nodes: BTreeSet<usize> = (offset..contact_mesh.nodes.len()).collect();
    let contact_bcs = vec![
        DirichletBc {
            nodes: bottom_nodes,
            fix_xyz: [true, true, true],
            prescribed_mm: [0.0; 3],
        },
        DirichletBc {
            nodes: upper_nodes,
            fix_xyz: [true, true, false],
            prescribed_mm: [0.0; 3],
        },
    ];
    let top_tris = find_surface_tris_at_z(
        &contact_mesh,
        offset,
        contact_mesh.nodes.len(),
        h1 + h2,
        1.0,
    );
    let contact_tractions = vec![SurfaceTraction {
        triangles: top_tris,
        traction_mpa: [0.0, 0.0, -sigma_0],
    }];
    let contact_sol = solve_contact_static_multimaterial::<CpuRuntime>(
        &client,
        &contact_mesh,
        &materials,
        &contact_mat_ids,
        &contact_bcs,
        &[],
        &contact_tractions,
        &pairs,
        &contact_cfg,
        DType::F64,
    )?;
    assert!(contact_sol.converged);
    assert!(
        contact_sol
            .pair_results
            .iter()
            .all(|p| p.status == ContactStatus::Stick)
    );
    let top_nodes_z = find_nodes_at_z(&contact_mesh, offset, contact_mesh.nodes.len(), h1 + h2);
    let mean_top_uz: f64 = top_nodes_z
        .iter()
        .map(|&n| contact_sol.static_result.displacements_mm[n][2])
        .sum::<f64>()
        / (top_nodes_z.len() as f64);
    let expected_contact_uz = -f_total * (h1 / (e1 * area) + h2 / (e2 * area));
    assert!(
        (mean_top_uz - expected_contact_uz).abs() / expected_contact_uz.abs() < 1e-3,
        "dissimilar contact top uz {mean_top_uz} vs {expected_contact_uz}"
    );

    Ok(())
}

#[test]
fn multimaterial_bolted_flange_and_validation_errors() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    // Class 8.8 steel bolt clamping Al 6061-T6 flanges.
    let steel_bolt = IsotropicMaterial {
        youngs_modulus_mpa: 210_000.0,
        poisson_ratio: 0.30,
        density_kg_m3: 7_850.0,
        thermal_conductivity_w_mk: 50.0,
    };
    let al_6061_t6 = IsotropicMaterial {
        youngs_modulus_mpa: 68_900.0,
        poisson_ratio: 0.33,
        density_kg_m3: 2_700.0,
        thermal_conductivity_w_mk: 167.0,
    };
    let materials = [steel_bolt, al_6061_t6];

    let l = 20.0;
    let flange = generate_tet_mesh_from_box(
        [0.0, 0.0, 0.0],
        [10.0, 10.0, l],
        1,
        1,
        1,
        ElementOrder::Tet4,
    )?;
    let bolt =
        generate_tet_mesh_from_box([0.0, 0.0, 0.0], [4.0, 4.0, l], 1, 1, 1, ElementOrder::Tet4)?;
    let n_flange_elems = flange.elements.len();
    let (mesh, bolt_off) = merge_two_tet_meshes(&flange, &bolt);
    let mut elem_mat_ids = vec![1usize; n_flange_elems];
    elem_mat_ids.resize(mesh.elements.len(), 0);

    let flange_bot: BTreeSet<usize> = find_nodes_at_z(&mesh, 0, bolt_off, 0.0)
        .into_iter()
        .collect();
    let bolt_bot: BTreeSet<usize> = find_nodes_at_z(&mesh, bolt_off, mesh.nodes.len(), 0.0)
        .into_iter()
        .collect();
    let mut all_bot = flange_bot;
    all_bot.extend(bolt_bot);
    let all_nodes: BTreeSet<usize> = (0..mesh.nodes.len()).collect();
    let bcs = vec![
        DirichletBc {
            nodes: all_bot,
            fix_xyz: [true, true, true],
            prescribed_mm: [0.0, 0.0, 0.0],
        },
        // Restrain lateral DOFs so exact 3D uniaxial-strain modulus M = E(1-nu)/((1+nu)(1-2nu)) governs.
        DirichletBc {
            nodes: all_nodes,
            fix_xyz: [true, true, false],
            prescribed_mm: [0.0, 0.0, 0.0],
        },
    ];

    let flange_top = find_nodes_at_z(&mesh, 0, bolt_off, l);
    let bolt_top = find_nodes_at_z(&mesh, bolt_off, mesh.nodes.len(), l);
    assert_eq!(flange_top.len(), 4);
    assert_eq!(bolt_top.len(), 4);
    let split_pairs: Vec<(usize, usize)> = flange_top
        .iter()
        .copied()
        .zip(bolt_top.iter().copied())
        .collect();

    let f_preload = 10_000.0;
    let bolt_spec = BoltPreloadSpec {
        pretension_force_n: f_preload,
        bolt_axis: [0.0, 0.0, 1.0],
        split_node_pairs: split_pairs,
        lock_stiffness_n_per_mm: 1e9,
    };
    let contact_cfg = ContactSolverConfig::default();

    let m_mod = |m: IsotropicMaterial| {
        m.youngs_modulus_mpa * (1.0 - m.poisson_ratio)
            / ((1.0 + m.poisson_ratio) * (1.0 - 2.0 * m.poisson_ratio))
    };
    let m_bolt = m_mod(steel_bolt);
    let m_flange = m_mod(al_6061_t6);
    let a_bolt = 16.0;
    let a_flange = 100.0;
    let k_bolt = m_bolt * a_bolt / l;
    let k_flange = m_flange * a_flange / l;
    let exact_flange_comp = -f_preload / k_flange;
    let exact_closure = f_preload * (1.0 / k_flange + 1.0 / k_bolt);

    let res_preload = solve_bolt_preload_static_multimaterial::<CpuRuntime>(
        &client,
        &mesh,
        &materials,
        &elem_mat_ids,
        &bcs,
        std::slice::from_ref(&bolt_spec),
        &[],
        &[],
        &[],
        &contact_cfg,
        DType::F64,
    )?;

    let mean_flange_uz: f64 = flange_top
        .iter()
        .map(|&n| res_preload.service_step.displacements_mm[n][2])
        .sum::<f64>()
        / 4.0;
    assert!(
        ((mean_flange_uz - exact_flange_comp) / exact_flange_comp).abs() < 1e-4,
        "flange compression {mean_flange_uz} vs analytical {exact_flange_comp}"
    );
    assert!(
        ((res_preload.bolt_pretension_closure_mm[0] - exact_closure) / exact_closure).abs() < 1e-4,
        "closure {} vs analytical {exact_closure}",
        res_preload.bolt_pretension_closure_mm[0]
    );
    assert!(
        ((res_preload.bolt_final_axial_force_n[0] - f_preload) / f_preload).abs() < 1e-4,
        "bolt force {} vs {f_preload}",
        res_preload.bolt_final_axial_force_n[0]
    );

    // Check per-material stress recovery: sigma_vm = (E / (1 + nu)) * |eps_zz|.
    let vm_flange_exact = (al_6061_t6.youngs_modulus_mpa / (1.0 + al_6061_t6.poisson_ratio))
        * (f_preload / (m_flange * a_flange));
    let vm_bolt_exact = (steel_bolt.youngs_modulus_mpa / (1.0 + steel_bolt.poisson_ratio))
        * (f_preload / (m_bolt * a_bolt));
    for (ei, &vm) in res_preload
        .service_step
        .element_von_mises_mpa
        .iter()
        .enumerate()
    {
        let expected_vm = if elem_mat_ids[ei] == 1 {
            vm_flange_exact
        } else {
            vm_bolt_exact
        };
        assert!(
            (vm - expected_vm).abs() / expected_vm < 1e-4,
            "element {ei} (mat {}) VM={vm} vs expected {expected_vm}",
            elem_mat_ids[ei]
        );
    }

    // Joint diagram load sharing below separation threshold F_sep = F_p * (1 + k_b / k_f).
    let f_sep = f_preload * (1.0 + k_bolt / k_flange);
    let f_below = 0.5 * f_sep;
    let loads_below: Vec<NodalLoad> = flange_top
        .iter()
        .map(|&n| NodalLoad {
            node: n,
            force_n: [0.0, 0.0, f_below / 4.0],
        })
        .collect();
    let res_below = solve_bolt_preload_static_multimaterial::<CpuRuntime>(
        &client,
        &mesh,
        &materials,
        &elem_mat_ids,
        &bcs,
        std::slice::from_ref(&bolt_spec),
        &loads_below,
        &[],
        &[],
        &contact_cfg,
        DType::F64,
    )?;
    let uz_below: f64 = flange_top
        .iter()
        .map(|&n| res_below.service_step.displacements_mm[n][2])
        .sum::<f64>()
        / 4.0;
    assert!(uz_below < 0.0, "flange must stay compressed below F_sep");
    let expected_fb_below = f_preload + (k_bolt / (k_bolt + k_flange)) * f_below;
    assert!(
        ((res_below.bolt_final_axial_force_n[0] - expected_fb_below) / expected_fb_below).abs()
            < 1e-4,
        "bolt load sharing {} vs analytical {expected_fb_below}",
        res_below.bolt_final_axial_force_n[0]
    );

    let f_above = 1.2 * f_sep;
    let loads_above: Vec<NodalLoad> = flange_top
        .iter()
        .map(|&n| NodalLoad {
            node: n,
            force_n: [0.0, 0.0, f_above / 4.0],
        })
        .collect();
    let res_above = solve_bolt_preload_static_multimaterial::<CpuRuntime>(
        &client,
        &mesh,
        &materials,
        &elem_mat_ids,
        &bcs,
        std::slice::from_ref(&bolt_spec),
        &loads_above,
        &[],
        &[],
        &contact_cfg,
        DType::F64,
    )?;
    let uz_above: f64 = flange_top
        .iter()
        .map(|&n| res_above.service_step.displacements_mm[n][2])
        .sum::<f64>()
        / 4.0;
    assert!(uz_above > 0.0, "flange must lift off above F_sep");

    // Validation error checks: empty materials, mismatched element_material_ids, out-of-range IDs.
    let short_ids = vec![0usize; mesh.elements.len() - 1];
    let mut oob_ids = elem_mat_ids;
    oob_ids[0] = materials.len();

    assert!(matches!(
        assemble_tet_stiffness_csr_multimaterial(&mesh, &[], &[]),
        Err(SimError::InvalidParameter(_))
    ));
    assert!(matches!(
        assemble_tet_stiffness_csr_multimaterial(&mesh, &materials, &short_ids),
        Err(SimError::InvalidParameter(_))
    ));
    assert!(matches!(
        assemble_tet_stiffness_csr_multimaterial(&mesh, &materials, &oob_ids),
        Err(SimError::InvalidParameter(_))
    ));

    assert!(matches!(
        solve_contact_static_multimaterial::<CpuRuntime>(
            &client,
            &mesh,
            &[],
            &[],
            &bcs,
            &[],
            &[],
            &[],
            &contact_cfg,
            DType::F64,
        ),
        Err(SimError::InvalidParameter(_))
    ));
    assert!(matches!(
        solve_contact_static_multimaterial::<CpuRuntime>(
            &client,
            &mesh,
            &materials,
            &short_ids,
            &bcs,
            &[],
            &[],
            &[],
            &contact_cfg,
            DType::F64,
        ),
        Err(SimError::InvalidParameter(_))
    ));
    assert!(matches!(
        solve_contact_static_multimaterial::<CpuRuntime>(
            &client,
            &mesh,
            &materials,
            &oob_ids,
            &bcs,
            &[],
            &[],
            &[],
            &contact_cfg,
            DType::F64,
        ),
        Err(SimError::InvalidParameter(_))
    ));

    assert!(matches!(
        solve_bolt_preload_static_multimaterial::<CpuRuntime>(
            &client,
            &mesh,
            &[],
            &[],
            &bcs,
            std::slice::from_ref(&bolt_spec),
            &[],
            &[],
            &[],
            &contact_cfg,
            DType::F64,
        ),
        Err(SimError::InvalidParameter(_))
    ));
    assert!(matches!(
        solve_bolt_preload_static_multimaterial::<CpuRuntime>(
            &client,
            &mesh,
            &materials,
            &short_ids,
            &bcs,
            std::slice::from_ref(&bolt_spec),
            &[],
            &[],
            &[],
            &contact_cfg,
            DType::F64,
        ),
        Err(SimError::InvalidParameter(_))
    ));
    assert!(matches!(
        solve_bolt_preload_static_multimaterial::<CpuRuntime>(
            &client,
            &mesh,
            &materials,
            &oob_ids,
            &bcs,
            &[bolt_spec],
            &[],
            &[],
            &[],
            &contact_cfg,
            DType::F64,
        ),
        Err(SimError::InvalidParameter(_))
    ));

    Ok(())
}
