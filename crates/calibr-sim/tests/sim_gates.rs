//! Exit gate verification suite for `calibr-sim`.

use std::collections::BTreeSet;
use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::time::Instant;

use cadr::brep::{
    BrepModel, ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d, ProfileSegment2d,
    SurfaceKind, extrude_profile,
};
use cadr::nurbs::NurbsCurve2d;
use calibr_model::{ConfigId, CstDocument, FamilyTable, FeatureId};
use calibr_sim::{
    DfmConfig, DfmFindingKind, DirichletBc, DistributionKind, ElementOrder, FcmBoundaryCondition,
    FcmConfig, FixedTemperatureBc, IsotropicMaterial, NodalLoad, SimError, SimpConfig,
    StackDimension, StackSpec, SurfaceTraction, assemble_tet_stiffness_csr,
    bridge_hex8_static_femr, check_boundary_conditions, compute_rss, defeature_for_fea,
    export_gmsh_msh41, export_inp, generate_tet_mesh_from_box, generate_tet_mesh_from_solid,
    run_dfm_check, run_monte_carlo, solve_immersed_fcm, solve_simp_topology, solve_tet_buckling,
    solve_tet_modal, solve_tet_static, solve_tet_thermal,
};
use numr::dtype::DType;
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuDevice, CpuRuntime};

#[test]
fn gate_1_cantilever_beam_tet10_f64_and_f32() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    let length = 100.0;
    let width = 10.0;
    let height = 10.0;
    let force_n = 100.0;
    let mat = IsotropicMaterial::steel();

    let mesh = generate_tet_mesh_from_box(
        [0.0, 0.0, 0.0],
        [length, width, height],
        8,
        2,
        2,
        ElementOrder::Tet10Straight,
    )?;
    let report = mesh.quality_report();
    assert!(report.is_valid);
    assert!(report.min_gauss_det_j > 0.0);
    assert_eq!(report.inverted_elements, 0);

    let x_min = mesh.named_sets.get("x_min").ok_or("missing x_min set")?;
    let x_max = mesh.named_sets.get("x_max").ok_or("missing x_max set")?;
    // Saint-Venant root support: ux = 0 on root plane, uy = 0 on vertical centerline, uz = 0 on neutral axis.
    let x_min_y_mid: BTreeSet<usize> = x_min
        .iter()
        .copied()
        .filter(|&ni| (mesh.nodes[ni][1] - 0.5 * width).abs() < 1e-6)
        .collect();
    let x_min_z_mid: BTreeSet<usize> = x_min
        .iter()
        .copied()
        .filter(|&ni| (mesh.nodes[ni][2] - 0.5 * height).abs() < 1e-6)
        .collect();
    let bcs = vec![
        DirichletBc {
            nodes: x_min.clone(),
            fix_xyz: [true, false, false],
            prescribed_mm: [0.0, 0.0, 0.0],
        },
        DirichletBc {
            nodes: x_min_y_mid,
            fix_xyz: [false, true, false],
            prescribed_mm: [0.0, 0.0, 0.0],
        },
        DirichletBc {
            nodes: x_min_z_mid,
            fix_xyz: [false, false, true],
            prescribed_mm: [0.0, 0.0, 0.0],
        },
    ];

    let tip_tris = mesh.boundary_triangles_in_set("x_max");
    assert!(!tip_tris.is_empty());
    let tractions = vec![SurfaceTraction {
        triangles: tip_tris,
        traction_mpa: [0.0, 0.0, -force_n / (width * height)],
    }];

    // Euler-Bernoulli + Timoshenko analytical tip deflection.
    let i_yy = width * height.powi(3) / 12.0;
    let g = mat.youngs_modulus_mpa / (2.0 * (1.0 + mat.poisson_ratio));
    let k_shear = 5.0 / 6.0;
    let delta_eb = force_n * length.powi(3) / (3.0 * mat.youngs_modulus_mpa * i_yy);
    let delta_shear = force_n * length / (k_shear * g * width * height);
    let delta_analytical = delta_eb + delta_shear;

    for dtype in [DType::F64, DType::F32] {
        let sol =
            solve_tet_static::<CpuRuntime>(&mesh, &mat, &bcs, &[], &tractions, &client, dtype)?;
        let res_ok = match dtype {
            DType::F64 => sol.equilibrium_residual < 1e-6,
            _ => sol.equilibrium_residual / force_n < 0.05,
        };
        assert!(
            res_ok,
            "equilibrium residual {} failed check for {dtype:?}",
            sol.equilibrium_residual
        );

        let mean_tip_uz: f64 = x_max
            .iter()
            .map(|&ni| sol.displacements_mm[ni][2])
            .sum::<f64>()
            / (x_max.len() as f64);
        let tip_defl = -mean_tip_uz;
        let rel_err = (tip_defl - delta_analytical).abs() / delta_analytical;
        assert!(
            rel_err < 0.01,
            "cantilever Tet10 ({dtype:?}) tip deflection {tip_defl:.6} vs analytical {delta_analytical:.6}, err={rel_err:.4}"
        );
    }

    // Verify BC sanity check rejects under-constrained rigid-body modes.
    let under_one = vec![DirichletBc {
        nodes: BTreeSet::from([0]),
        fix_xyz: [true, true, true],
        prescribed_mm: [0.0; 3],
    }];
    assert!(matches!(
        check_boundary_conditions(mesh.nodes.len(), &under_one),
        Err(SimError::Solver(_))
    ));
    let under_two = vec![DirichletBc {
        nodes: BTreeSet::from([0, 1]),
        fix_xyz: [true, true, true],
        prescribed_mm: [0.0; 3],
    }];
    assert!(matches!(
        check_boundary_conditions(mesh.nodes.len(), &under_two),
        Err(SimError::Solver(_))
    ));

    // Verify active femr Hex8 solver bridge on a statically determinate axial bar (zero shear locking).
    let axial_force_n = 21_000.0;
    let (hex_nodes, hex_elems, hex_fix, hex_loads) =
        build_hex8_axial_bar(4, 1, 1, length, width, height, axial_force_n);
    let hex_res = bridge_hex8_static_femr::<CpuRuntime>(
        &hex_nodes,
        &hex_elems,
        &mat,
        &hex_fix,
        &hex_loads,
        &client,
        DType::F64,
    )?;
    let expected_ux = axial_force_n * length / (mat.youngs_modulus_mpa * width * height);
    let tip_ux = hex_res
        .displacements_mm
        .last()
        .ok_or("missing Hex8 tip displacement")?[0];
    let hex_rel_err = (tip_ux - expected_ux).abs() / expected_ux;
    assert!(
        hex_rel_err < 1e-6,
        "femr Hex8 axial displacement {tip_ux} vs exact {expected_ux}"
    );
    assert!(hex_res.max_displacement_mm >= expected_ux);
    assert!(hex_res.max_von_mises_mpa > 1.5);
    assert!(hex_res.equilibrium_residual < 1e-6);

    Ok(())
}

#[test]
fn gate_2_nafems_le10_elliptic_plate_with_hole_tet10() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    // Exact NAFEMS LE10 quarter-symmetric elliptic plate with elliptic hole.
    let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let outer_ell = NurbsCurve2d::from_cartesian_weights(
        2,
        knots.clone(),
        &[[3250.0, 0.0], [3250.0, 2750.0], [0.0, 2750.0]],
        &[1.0, FRAC_1_SQRT_2, 1.0],
    )?;
    let inner_ell = NurbsCurve2d::from_cartesian_weights(
        2,
        knots,
        &[[2000.0, 0.0], [2000.0, 1000.0], [0.0, 1000.0]],
        &[1.0, FRAC_1_SQRT_2, 1.0],
    )?
    .reverse();

    let outer_loop = ProfileLoop2d::from_segments(vec![
        ProfileSegment2d::Line {
            start: [2000.0, 0.0],
            end: [3250.0, 0.0],
        },
        ProfileSegment2d::Nurbs(outer_ell),
        ProfileSegment2d::Line {
            start: [0.0, 2750.0],
            end: [0.0, 1000.0],
        },
        ProfileSegment2d::Nurbs(inner_ell),
    ])?;
    let profile = Profile2d::xy(outer_loop, vec![])?;

    let mut model = BrepModel::new();
    let (solid, _) = extrude_profile(
        &mut model,
        &profile,
        ExtrudeConfig::new(600.0, false, OriginFeature::new(1, 0)),
    )?;

    let mesh = generate_tet_mesh_from_solid(&model, solid, 300.0, ElementOrder::Tet10Curved)?;
    let rep = mesh.quality_report();
    assert!(rep.is_valid);
    assert_eq!(rep.inverted_elements, 0);
    assert!(rep.min_gauss_det_j > 0.0);

    // Identify outer elliptic wall face (`BCB'C'`) and upper surface (`z = 600`).
    let mut outer_face = None;
    let mut top_face = None;
    for (fid, nodes) in &mesh.boundary_face_nodes {
        let Some(face) = model.faces.get(*fid) else {
            continue;
        };
        if face.surface.kind() == SurfaceKind::Nurbs && !nodes.is_empty() {
            let mut outer_err_sum = 0.0_f64;
            for &ni in nodes {
                let p = mesh.nodes[ni];
                let r_outer = (p[0] / 3250.0).powi(2) + (p[1] / 2750.0).powi(2);
                outer_err_sum += (r_outer - 1.0).abs();
            }
            if outer_err_sum / (nodes.len() as f64) < 1e-2 {
                outer_face = Some(*fid);
            }
        } else if face.surface.kind() == SurfaceKind::Plane
            && !nodes.is_empty()
            && nodes
                .iter()
                .all(|&ni| (mesh.nodes[ni][2] - 600.0).abs() < 1e-2)
        {
            top_face = Some(*fid);
        }
    }
    let outer_fid = outer_face.ok_or("missing outer elliptic wall face")?;
    let top_fid = top_face.ok_or("missing upper plate face z = 600")?;
    let outer_nodes = mesh
        .boundary_face_nodes
        .get(&outer_fid)
        .ok_or("missing outer_fid boundary nodes")?
        .clone();

    // Official NAFEMS LE10 BCs:
    // - x=0 (`ABA'B'`): ux = 0
    // - y=0 (`DCD'C'`): uy = 0
    // - outer elliptic edge (`BCB'C'`): ux = 0, uy = 0
    // - outer mid-plane line (`EE'`, z = 300): uz = 0
    let mut x_sym = BTreeSet::new();
    let mut y_sym = BTreeSet::new();
    let mut z_mid_outer = BTreeSet::new();
    let mut point_d_idx = None;
    let mut best_d_dist = f64::INFINITY;

    for (ni, &p) in mesh.nodes.iter().enumerate() {
        if p[0].abs() < 1e-2 {
            x_sym.insert(ni);
        }
        if p[1].abs() < 1e-2 {
            y_sym.insert(ni);
        }
        if outer_nodes.contains(&ni) && (p[2] - 300.0).abs() < 1e-2 {
            z_mid_outer.insert(ni);
        }
        let d_pt = ((p[0] - 2000.0).powi(2) + p[1].powi(2) + (p[2] - 600.0).powi(2)).sqrt();
        if d_pt < best_d_dist {
            best_d_dist = d_pt;
            point_d_idx = Some(ni);
        }
    }
    let node_d = point_d_idx.ok_or("missing point D node")?;
    assert!(best_d_dist < 1e-3, "missing point D at (2000, 0, 600)");
    assert!(!x_sym.is_empty() && !y_sym.is_empty() && !z_mid_outer.is_empty());

    let bcs = vec![
        DirichletBc {
            nodes: x_sym,
            fix_xyz: [true, false, false],
            prescribed_mm: [0.0; 3],
        },
        DirichletBc {
            nodes: y_sym,
            fix_xyz: [false, true, false],
            prescribed_mm: [0.0; 3],
        },
        DirichletBc {
            nodes: outer_nodes,
            fix_xyz: [true, true, false],
            prescribed_mm: [0.0; 3],
        },
        DirichletBc {
            nodes: z_mid_outer,
            fix_xyz: [false, false, true],
            prescribed_mm: [0.0; 3],
        },
    ];

    // Uniform 1.0 MPa compressive normal pressure on the upper surface (z = 600).
    let top_tris = mesh.boundary_triangles_for_face(top_fid);
    assert!(!top_tris.is_empty());
    let tractions = vec![SurfaceTraction {
        triangles: top_tris,
        traction_mpa: [0.0, 0.0, -1.0],
    }];

    let mat = IsotropicMaterial::steel();
    let res =
        solve_tet_static::<CpuRuntime>(&mesh, &mat, &bcs, &[], &tractions, &client, DType::F64)?;

    let sigma_yy_d = res.nodal_stress_mpa[node_d][1];
    let target = -5.38_f64;
    let rel_err = (sigma_yy_d - target).abs() / target.abs();
    assert!(
        rel_err < 0.01,
        "NAFEMS LE10 sigma_yy at D = {sigma_yy_d:.4} MPa vs target {target:.2} MPa (err={rel_err:.4})"
    );

    Ok(())
}

#[test]
fn gate_3_modal_thermal_and_buckling_benchmarks() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    let length = 100.0;
    let width = 10.0;
    let height = 10.0;
    let mat = IsotropicMaterial::steel();

    let mesh = generate_tet_mesh_from_box(
        [0.0, 0.0, 0.0],
        [length, width, height],
        6,
        1,
        1,
        ElementOrder::Tet10Straight,
    )?;
    let x_min = mesh.named_sets.get("x_min").ok_or("missing x_min")?;
    let x_max = mesh.named_sets.get("x_max").ok_or("missing x_max")?;
    let bcs = vec![DirichletBc {
        nodes: x_min.clone(),
        fix_xyz: [true, true, true],
        prescribed_mm: [0.0; 3],
    }];

    // Modal fundamental bending frequency check (< 2%).
    let modal = solve_tet_modal::<CpuRuntime>(&mesh, &mat, &bcs, 4, &client, DType::F64)?;
    assert_eq!(modal.frequencies_hz.len(), 4);
    assert!(modal.frequencies_hz[0] <= modal.frequencies_hz[1]);

    let l_m = length * 1e-3;
    let b_m = width * 1e-3;
    let h_m = height * 1e-3;
    let i_m4 = b_m * h_m.powi(3) / 12.0;
    let a_m2 = b_m * h_m;
    let e_pa = mat.youngs_modulus_mpa * 1e6;
    let lambda1 = 1.875_104_068_711_961_1_f64;
    let f1_analytical = (lambda1 * lambda1 / (2.0 * PI * l_m * l_m))
        * (e_pa * i_m4 / (mat.density_kg_m3 * a_m2)).sqrt();
    let modal_err = (modal.frequencies_hz[0] - f1_analytical).abs() / f1_analytical;
    assert!(
        modal_err < 0.02,
        "modal f1 = {:.3} Hz vs analytical {:.3} Hz (err={modal_err:.4})",
        modal.frequencies_hz[0],
        f1_analytical
    );

    // Steady-state linear thermal conduction check (< 1e-6).
    let t0 = 20.0;
    let t1 = 120.0;
    let thermal = solve_tet_thermal::<CpuRuntime>(
        &mesh,
        &mat,
        &[
            FixedTemperatureBc {
                nodes: x_min.clone(),
                temperature_c: t0,
            },
            FixedTemperatureBc {
                nodes: x_max.clone(),
                temperature_c: t1,
            },
        ],
        &[],
        &client,
        DType::F64,
    )?;
    for (ni, &temp) in thermal.temperatures_c.iter().enumerate() {
        let x = mesh.nodes[ni][0];
        let expected = t0 + (t1 - t0) * (x / length);
        assert!(
            (temp - expected).abs() < 1e-6,
            "thermal error at node {ni}: {temp} vs {expected}"
        );
    }

    // Linearized compressive buckling smoke check on Tet4 cantilever.
    let buck_mesh = generate_tet_mesh_from_box(
        [0.0, 0.0, 0.0],
        [length, width, height],
        4,
        1,
        1,
        ElementOrder::Tet4,
    )?;
    let bx_min = buck_mesh.named_sets.get("x_min").ok_or("missing x_min")?;
    let buck_bcs = vec![DirichletBc {
        nodes: bx_min.clone(),
        fix_xyz: [true, true, true],
        prescribed_mm: [0.0; 3],
    }];
    let comp_tris = buck_mesh.boundary_triangles_in_set("x_max");
    let buck_res = solve_tet_buckling::<CpuRuntime>(
        &buck_mesh,
        &mat,
        &buck_bcs,
        &[],
        &[SurfaceTraction {
            triangles: comp_tris,
            traction_mpa: [-1.0, 0.0, 0.0],
        }],
        2,
        &client,
        DType::F64,
    )?;
    assert!(!buck_res.critical_load_factors.is_empty());
    assert!(buck_res.critical_load_factors[0] > 0.0);

    Ok(())
}

#[test]
fn gate_4_immersed_fcm_simp_handoff_and_defeature() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let mat = IsotropicMaterial::steel();

    // 1. Tier 1 Immersed FCM over raw B-Rep perforated block (verifies cut cells + deflection).
    let outer = ProfileLoop2d::from_segments(vec![
        ProfileSegment2d::Line {
            start: [0.0, 0.0],
            end: [50.0, 0.0],
        },
        ProfileSegment2d::Line {
            start: [50.0, 0.0],
            end: [50.0, 12.0],
        },
        ProfileSegment2d::Line {
            start: [50.0, 12.0],
            end: [0.0, 12.0],
        },
        ProfileSegment2d::Line {
            start: [0.0, 12.0],
            end: [0.0, 0.0],
        },
    ])?;
    let hole = ProfileLoop2d::circle([25.0, 6.0], 2.5)?;
    let prof = Profile2d::xy(outer, vec![hole])?;
    let mut model = BrepModel::new();
    let (solid, _) = extrude_profile(
        &mut model,
        &prof,
        ExtrudeConfig::new(10.0, false, OriginFeature::new(1, 0)),
    )?;

    let fcm_res = solve_immersed_fcm::<CpuRuntime>(
        &model,
        solid,
        &mat,
        &[
            FcmBoundaryCondition::DirichletBox {
                min_mm: [-0.01, -0.01, -0.01],
                max_mm: [0.01, 12.01, 10.01],
                fix_xyz: [true, true, true],
                prescribed_mm: [0.0; 3],
            },
            FcmBoundaryCondition::ForceBox {
                min_mm: [49.99, -0.01, -0.01],
                max_mm: [50.01, 12.01, 10.01],
                total_force_n: [0.0, 0.0, -50.0],
            },
        ],
        &FcmConfig {
            nx: 6,
            ny: 2,
            nz: 2,
            alpha_void: 1e-6,
            subcell_depth: 2,
        },
        &client,
        DType::F64,
    )?;
    assert!(fcm_res.active_cells > 0);
    assert!(fcm_res.cut_cells > 0);
    assert!(fcm_res.max_displacement_mm > 1e-3);
    assert!(fcm_res.max_von_mises_mpa > 0.0);

    // 2. SIMP topology optimization compliance reduction under volume fraction target.
    let simp_mesh = generate_tet_mesh_from_box(
        [0.0, 0.0, 0.0],
        [40.0, 10.0, 10.0],
        4,
        2,
        1,
        ElementOrder::Tet4,
    )?;
    let sx_min = simp_mesh.named_sets.get("x_min").ok_or("missing x_min")?;
    let sx_max = simp_mesh.named_sets.get("x_max").ok_or("missing x_max")?;
    let s_bcs = vec![DirichletBc {
        nodes: sx_min.clone(),
        fix_xyz: [true, true, true],
        prescribed_mm: [0.0; 3],
    }];
    let force_each = -100.0 / (sx_max.len() as f64);
    let s_loads: Vec<NodalLoad> = sx_max
        .iter()
        .map(|&node| NodalLoad {
            node,
            force_n: [0.0, 0.0, force_each],
        })
        .collect();
    let simp_cfg = SimpConfig {
        volume_fraction: 0.45,
        penalty: 3.0,
        filter_radius_mm: 8.0,
        max_iterations: 15,
        tol: 1e-3,
    };
    let simp_res = solve_simp_topology::<CpuRuntime>(
        &simp_mesh,
        &mat,
        &s_bcs,
        &s_loads,
        &[],
        &simp_cfg,
        &client,
        DType::F64,
    )?;
    assert!(simp_res.final_compliance < simp_res.initial_compliance);
    assert!(simp_res.densities.iter().all(|&r| r > 0.0 && r <= 1.0));
    let mean_density: f64 =
        simp_res.densities.iter().sum::<f64>() / (simp_res.densities.len() as f64);
    assert!((mean_density - simp_cfg.volume_fraction).abs() < 0.05);

    // 3. Tier 3 analyst handoff export (.msh and .inp) preserving named sets.
    let export_mesh = generate_tet_mesh_from_box(
        [0.0, 0.0, 0.0],
        [20.0, 5.0, 5.0],
        2,
        1,
        1,
        ElementOrder::Tet10Straight,
    )?;
    let msh = export_gmsh_msh41(&export_mesh)?;
    assert!(msh.contains("$MeshFormat\n4.1"));
    assert!(msh.contains("$PhysicalNames"));
    assert!(msh.contains("\"x_min\""));
    assert!(msh.contains("\"x_max\""));
    assert!(msh.contains("$Nodes"));
    assert!(msh.contains("$Elements"));
    assert!(msh.contains("3 1 11 "));

    let ex_xmin = export_mesh.named_sets.get("x_min").ok_or("missing x_min")?;
    let inp = export_inp(
        &export_mesh,
        &mat,
        &[DirichletBc {
            nodes: ex_xmin.clone(),
            fix_xyz: [true, true, true],
            prescribed_mm: [0.0; 3],
        }],
    )?;
    assert!(inp.contains("*NODE"));
    assert!(inp.contains("*ELEMENT, TYPE=C3D10"));
    assert!(inp.contains("*NSET, NSET=x_min"));
    assert!(inp.contains("*NSET, NSET=x_max"));
    assert!(inp.contains("*MATERIAL, NAME=MAT1"));
    assert!(inp.contains("*ELASTIC"));
    assert!(inp.contains("*BOUNDARY"));
    assert!(inp.contains("*STEP"));

    // 4. Parametric FEA defeaturing preserves manufacturing configuration untouched.
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "active_config 1\n",
        "body 1 \"Part\"\n",
        "feature 1 sketch \"Base\" body=1\n",
        "feature 2 extrude \"Pad\" body=1 deps=1\n",
        "feature 3 fillet \"Small Cosmetic\" body=1 deps=2 {\n",
        "    radius = 0.8 mm\n",
        "}\n",
        "feature 4 fillet \"Structural Blend\" body=1 deps=2 {\n",
        "    radius = 4.0 mm\n",
        "}\n",
        "config 1 \"Manufacturing\" {\n",
        "    material = \"Steel\"\n",
        "}\n",
        "config 2 \"FEA\" {\n",
        "    bom_excluded = true\n",
        "    fea_defeature_min_radius_mm = 2.0\n",
        "}\n",
    );
    let doc = CstDocument::parse(src)?;
    let (fea_doc, suppressed) = defeature_for_fea(&doc, Some(ConfigId(2)))?;
    assert_eq!(suppressed, BTreeSet::from([FeatureId(3)]));

    let table = FamilyTable::from_document(&fea_doc)?;
    let prod_state = table.resolve(&fea_doc, Some(ConfigId(1)))?;
    assert!(prod_state.plan.suppressed.is_empty());
    let fea_state = table.resolve(&fea_doc, Some(ConfigId(2)))?;
    assert!(fea_state.plan.suppressed.contains(&FeatureId(3)));
    assert!(!fea_state.plan.suppressed.contains(&FeatureId(4)));

    Ok(())
}

#[test]
fn gate_5_dfm_under_50ms_and_100k_monte_carlo_vs_rss() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    // 1. Live GPU/CPU DFM check on a thin plate (0.8 mm) with small internal hole (r = 0.4 mm).
    let outer = ProfileLoop2d::from_segments(vec![
        ProfileSegment2d::Line {
            start: [0.0, 0.0],
            end: [20.0, 0.0],
        },
        ProfileSegment2d::Line {
            start: [20.0, 0.0],
            end: [20.0, 15.0],
        },
        ProfileSegment2d::Line {
            start: [20.0, 15.0],
            end: [0.0, 15.0],
        },
        ProfileSegment2d::Line {
            start: [0.0, 15.0],
            end: [0.0, 0.0],
        },
    ])?;
    let small_hole = ProfileLoop2d::circle([10.0, 7.5], 0.4)?;
    let profile = Profile2d::xy(outer, vec![small_hole])?;
    let mut model = BrepModel::new();
    let (solid, _) = extrude_profile(
        &mut model,
        &profile,
        ExtrudeConfig::new(0.8, false, OriginFeature::new(1, 0)),
    )?;

    let dfm_cfg = DfmConfig {
        min_internal_radius_mm: 1.0,
        max_pocket_ld_ratio: 4.0,
        min_wall_mm: 1.5,
        min_draft_deg: 2.0,
        pull_direction: [0.0, 0.0, 1.0],
        five_axis: false,
    };

    let t0 = Instant::now();
    let report = run_dfm_check::<CpuRuntime>(&model, solid, &dfm_cfg, &client, DType::F64)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let budget_ms = if cfg!(debug_assertions) { 500.0 } else { 50.0 };
    assert!(
        elapsed_ms < budget_ms,
        "DFM check exceeded {budget_ms:.0} ms budget: {elapsed_ms:.2} ms"
    );
    assert!(!report.passed);
    assert!(report.faces_checked >= 7);
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.kind == DfmFindingKind::SmallInternalRadius)
    );
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.kind == DfmFindingKind::ThinWall)
    );
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.kind == DfmFindingKind::InsufficientDraft)
    );

    // 2. 100,000-sample vectorized Monte Carlo vs exact analytical RSS (< 2%).
    let spec = StackSpec {
        name: "HousingGap".to_string(),
        dims: vec![
            StackDimension {
                name: "BaseLength".to_string(),
                nominal_mm: 20.0,
                plus_tol_mm: 0.12,
                minus_tol_mm: 0.12,
                sensitivity: 1.0,
                dist: DistributionKind::Normal { sigma_count: 3.0 },
            },
            StackDimension {
                name: "InsertWidth".to_string(),
                nominal_mm: 10.0,
                plus_tol_mm: 0.06,
                minus_tol_mm: 0.06,
                sensitivity: 1.0,
                dist: DistributionKind::Uniform,
            },
            StackDimension {
                name: "ShimOffset".to_string(),
                nominal_mm: 5.0,
                plus_tol_mm: 0.05,
                minus_tol_mm: 0.05,
                sensitivity: -1.0,
                dist: DistributionKind::Triangular,
            },
        ],
        lsl_mm: 24.75,
        usl_mm: 25.25,
    };

    let rss = compute_rss(&spec)?;
    let mc = run_monte_carlo::<CpuRuntime>(&spec, 100_000, 12345, &client, DType::F64)?;

    let mean_diff = (mc.mean_mm - rss.nominal_mm).abs();
    let std_err = (mc.std_mm - rss.sigma_mm).abs() / rss.sigma_mm;
    let cpk_err = (mc.cpk - rss.cpk).abs() / rss.cpk;
    assert!(mean_diff < 1e-3, "MC mean drift {mean_diff}");
    assert!(std_err < 0.02, "MC std rel err {std_err}");
    assert!(cpk_err < 0.02, "MC Cpk rel err {cpk_err}");
    assert!(mc.yield_pct > 99.0);

    Ok(())
}

#[allow(clippy::type_complexity)]
fn build_hex8_axial_bar(
    nx: usize,
    ny: usize,
    nz: usize,
    lx: f64,
    ly: f64,
    lz: f64,
    axial_force_x: f64,
) -> (
    Vec<[f64; 3]>,
    Vec<[usize; 8]>,
    Vec<DirichletBc>,
    Vec<NodalLoad>,
) {
    let mut nodes = Vec::new();
    let mut fix_x = BTreeSet::new();
    let mut fix_y = BTreeSet::new();
    let mut fix_z = BTreeSet::new();
    let mut tip = Vec::new();
    let sy = nx + 1;
    let sz = (nx + 1) * (ny + 1);
    let nid = |ix: usize, iy: usize, iz: usize| iz * sz + iy * sy + ix;

    for iz in 0..=nz {
        let z = lz * (iz as f64) / (nz as f64);
        for iy in 0..=ny {
            let y = ly * (iy as f64) / (ny as f64);
            for ix in 0..=nx {
                let x = lx * (ix as f64) / (nx as f64);
                let idx = nodes.len();
                nodes.push([x, y, z]);
                if ix == 0 {
                    fix_x.insert(idx);
                    if iy == 0 {
                        fix_y.insert(idx);
                    }
                    if iz == 0 {
                        fix_z.insert(idx);
                    }
                }
                if ix == nx {
                    tip.push(idx);
                }
            }
        }
    }

    let mut elems = Vec::with_capacity(nx * ny * nz);
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                elems.push([
                    nid(ix, iy, iz),
                    nid(ix + 1, iy, iz),
                    nid(ix + 1, iy + 1, iz),
                    nid(ix, iy + 1, iz),
                    nid(ix, iy, iz + 1),
                    nid(ix + 1, iy, iz + 1),
                    nid(ix + 1, iy + 1, iz + 1),
                    nid(ix, iy + 1, iz + 1),
                ]);
            }
        }
    }

    let bcs = vec![
        DirichletBc {
            nodes: fix_x,
            fix_xyz: [true, false, false],
            prescribed_mm: [0.0; 3],
        },
        DirichletBc {
            nodes: fix_y,
            fix_xyz: [false, true, false],
            prescribed_mm: [0.0; 3],
        },
        DirichletBc {
            nodes: fix_z,
            fix_xyz: [false, false, true],
            prescribed_mm: [0.0; 3],
        },
    ];
    let f_each = axial_force_x / (tip.len() as f64);
    let loads = tip
        .into_iter()
        .map(|node| NodalLoad {
            node,
            force_n: [f_each, 0.0, 0.0],
        })
        .collect();
    (nodes, elems, bcs, loads)
}

#[test]
fn gate_6_sparse_csr_high_dof_scaling() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    let length = 100.0;
    let width = 20.0;
    let height = 20.0;
    let sigma_x = 10.0;
    let mat = IsotropicMaterial::steel();

    // 25 x 13 x 12 = 3,900 nodes -> 11,700 DOFs (>= 10,000 DOFs), 15,840 Tet4 elements.
    let mesh = generate_tet_mesh_from_box(
        [0.0, 0.0, 0.0],
        [length, width, height],
        24,
        12,
        11,
        ElementOrder::Tet4,
    )?;
    let n_dof = mesh.nodes.len() * 3;
    assert!(
        n_dof >= 10_000,
        "expected >= 10,000 DOFs for scaling test, got {n_dof}"
    );

    let csr = assemble_tet_stiffness_csr(&mesh, &mat)?;
    let dense_entries = n_dof * n_dof;
    assert!(
        csr.nnz() * 50 < dense_entries,
        "CSR stiffness matrix is not sufficiently sparse: nnz={} vs dense={dense_entries}",
        csr.nnz()
    );

    let x_min = mesh.named_sets.get("x_min").ok_or("missing x_min set")?;
    let x_max = mesh.named_sets.get("x_max").ok_or("missing x_max set")?;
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
    let budget_s = if cfg!(debug_assertions) { 30.0 } else { 5.0 };
    assert!(
        elapsed_s < budget_s,
        "high-DOF ({n_dof} DOFs, nnz={}) sparse CSR solve exceeded {budget_s:.0} s budget: {elapsed_s:.3} s",
        csr.nnz()
    );
    assert!(
        sol.equilibrium_residual < 1e-5,
        "high-DOF sparse CSR residual too large: {:.3e}",
        sol.equilibrium_residual
    );

    let expected_ux = sigma_x * length / mat.youngs_modulus_mpa;
    let mean_tip_ux: f64 = x_max
        .iter()
        .map(|&ni| sol.displacements_mm[ni][0])
        .sum::<f64>()
        / (x_max.len() as f64);
    let rel_err = (mean_tip_ux - expected_ux).abs() / expected_ux;
    assert!(
        rel_err < 1e-4,
        "high-DOF axial deflection {mean_tip_ux:.8} vs exact {expected_ux:.8} (err={rel_err:.3e})"
    );

    Ok(())
}

#[test]
fn gate_7_sparse_modal_above_direct_threshold() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    let length = 100.0;
    let width = 10.0;
    let height = 10.0;
    let mat = IsotropicMaterial::steel();

    // 8 x 2 x 2 Tet10Straight -> > 1,000 free DOFs (> 600 direct-solve threshold),
    // exercising sparse shift-invert generalized Lanczos without dense materialization.
    let mesh = generate_tet_mesh_from_box(
        [0.0, 0.0, 0.0],
        [length, width, height],
        8,
        2,
        2,
        ElementOrder::Tet10Straight,
    )?;
    let x_min = mesh.named_sets.get("x_min").ok_or("missing x_min")?;
    let free_dofs = (mesh.nodes.len() - x_min.len()) * 3;
    assert!(
        free_dofs > 600,
        "expected > 600 free DOFs to exercise sparse modal path, got {free_dofs}"
    );

    let bcs = vec![DirichletBc {
        nodes: x_min.clone(),
        fix_xyz: [true, true, true],
        prescribed_mm: [0.0; 3],
    }];

    let modal = solve_tet_modal::<CpuRuntime>(&mesh, &mat, &bcs, 4, &client, DType::F64)?;
    assert_eq!(modal.frequencies_hz.len(), 4);
    assert_eq!(modal.mode_shapes.len(), 4);
    for w in modal.frequencies_hz.windows(2) {
        assert!(
            w[0] <= w[1] + 1e-9,
            "sparse modal frequencies not sorted: {} > {}",
            w[0],
            w[1]
        );
    }

    let l_m = length * 1e-3;
    let b_m = width * 1e-3;
    let h_m = height * 1e-3;
    let i_m4 = b_m * h_m.powi(3) / 12.0;
    let a_m2 = b_m * h_m;
    let e_pa = mat.youngs_modulus_mpa * 1e6;
    let lambda1 = 1.875_104_068_711_961_1_f64;
    let f1_analytical = (lambda1 * lambda1 / (2.0 * PI * l_m * l_m))
        * (e_pa * i_m4 / (mat.density_kg_m3 * a_m2)).sqrt();
    let modal_err = (modal.frequencies_hz[0] - f1_analytical).abs() / f1_analytical;
    assert!(
        modal_err < 0.02,
        "sparse modal f1 = {:.3} Hz vs analytical {:.3} Hz (err={modal_err:.4})",
        modal.frequencies_hz[0],
        f1_analytical
    );

    Ok(())
}
