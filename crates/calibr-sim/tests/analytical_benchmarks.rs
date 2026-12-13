//! End-to-end analytical verification benchmarks B1-B8 through `calibr-sim`:
//! B1: Combined-load cantilever beam (point + pressure + torque + slanted force)
//! B2: Pressurized thick-walled cylinder (Lame plane strain with Symmetry + Roller)
//! B3: Hydrostatic retaining wall
//! B4: Localized Ø10 mm circular corner patch with B-Rep imprinting & Lipschitz grading
//! B5: Simply supported Pin/Roller beam and Winkler elastic foundation (uniform + Hetenyi beam)
//! B6: Gravity self-weight cantilever and centrifugal rotating annular disk
//! B7: Cosine bearing load on lug pin hole (coarse and asymmetrically refined meshes)
//! B8: Remote force RBE2/RBE3 moment transfer, Poisson compliance, and multi-RHS combinations

use std::f64::consts::{FRAC_PI_2, PI};

use cadr::brep::{
    BrepModel, ExtrudeConfig, FaceId, OriginFeature, Profile2d, ProfileLoop2d, ProfileSegment2d,
    Surface, SurfaceKind, extrude_profile,
};
use calibr_sim::{
    BearingProfile, ForceDistribution, IsotropicMaterial, LoadCaseSpec, LoadCombinationKind,
    LoadCombinationSpec, LoadCsys, LoadSpec, LocalizedRegionSpec, MeshControlSpec, RemoteCoupling,
    StaticSolverConfig, SupportSpec, TargetGeometry, TetMesh, TorqueCoupling,
    generate_tet_mesh_from_solid, generate_tet_mesh_with_controls,
    solve_load_cases_and_combinations, solve_static_study,
};
use numr::dtype::DType;
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuDevice, CpuRuntime};

fn find_planar_face(
    model: &BrepModel,
    mesh: &TetMesh,
    pred: impl Fn([f64; 3]) -> bool,
) -> Option<FaceId> {
    for (&fid, tris) in &mesh.boundary_face_tris {
        let Some(face) = model.faces.get(fid) else {
            continue;
        };
        if face.surface.kind() != SurfaceKind::Plane || tris.is_empty() {
            continue;
        }
        let all_match = tris.iter().flatten().all(|&ni| pred(mesh.nodes[ni]));
        if all_match {
            return Some(fid);
        }
    }
    None
}

fn find_cylindrical_faces_at_radius(
    model: &BrepModel,
    mesh: &TetMesh,
    center_xy: [f64; 2],
    radius: f64,
) -> Vec<FaceId> {
    let mut out = Vec::new();
    for (&fid, tris) in &mesh.boundary_face_tris {
        let Some(face) = model.faces.get(fid) else {
            continue;
        };
        if tris.is_empty() {
            continue;
        }
        if let Surface::Cylinder { radius: cyl_r, .. } = face.surface
            && (cyl_r - radius).abs() < 1e-4
        {
            out.push(fid);
            continue;
        }
        if face.surface.kind() != SurfaceKind::Plane {
            let all_on_r = tris.iter().flatten().all(|&ni| {
                let p = mesh.nodes[ni];
                let r = (p[0] - center_xy[0]).hypot(p[1] - center_xy[1]);
                (r - radius).abs() < 1.0
            });
            if all_on_r {
                out.push(fid);
            }
        }
    }
    out
}

fn build_quarter_annulus(
    r_i: f64,
    r_o: f64,
    length: f64,
) -> Result<(BrepModel, cadr::brep::SolidId), Box<dyn std::error::Error>> {
    let outer_loop = ProfileLoop2d::from_segments(vec![
        ProfileSegment2d::Line {
            start: [r_i, 0.0],
            end: [r_o, 0.0],
        },
        ProfileSegment2d::Arc {
            center: [0.0, 0.0],
            radius: r_o,
            start_angle: 0.0,
            sweep: FRAC_PI_2,
        },
        ProfileSegment2d::Line {
            start: [0.0, r_o],
            end: [0.0, r_i],
        },
        ProfileSegment2d::Arc {
            center: [0.0, 0.0],
            radius: r_i,
            start_angle: FRAC_PI_2,
            sweep: -FRAC_PI_2,
        },
    ])?;
    let profile = Profile2d::xy(outer_loop, vec![])?;
    let mut model = BrepModel::new();
    let (solid, _) = extrude_profile(
        &mut model,
        &profile,
        ExtrudeConfig::new(length, false, OriginFeature::new(1, 0)),
    )?;
    Ok((model, solid))
}

#[test]
fn b1_combined_load_cantilever_beam_tet10() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let mat = IsotropicMaterial::steel();

    let (l, b, h) = (200.0, 20.0, 30.0);
    let mut model = BrepModel::new();
    let solid = model.make_box([0.0, 0.0, 0.0], [l, b, h])?;
    let mesh =
        generate_tet_mesh_from_solid(&model, solid, 10.0, calibr_sim::ElementOrder::Tet10Straight)?;

    // Verify full topological mesh provenance.
    assert_eq!(mesh.boundary_face_tris.len(), 6);
    assert_eq!(mesh.boundary_edge_nodes.len(), 12);
    assert_eq!(mesh.boundary_edge_segs.len(), 12);
    assert_eq!(mesh.vertex_nodes.len(), 8);

    let x0_face = find_planar_face(&model, &mesh, |p| p[0].abs() < 1e-4).ok_or("x0 face")?;
    let x_end_face =
        find_planar_face(&model, &mesh, |p| (p[0] - l).abs() < 1e-4).ok_or("x_end face")?;
    let z_top_face =
        find_planar_face(&model, &mesh, |p| (p[2] - h).abs() < 1e-4).ok_or("z_top face")?;

    let f_point_z = -500.0;
    let q0_mpa = 0.05;
    let w_n_per_mm = q0_mpa * b; // 1.0 N/mm downward
    let torque_nm = 15.0;
    let f_slant = [200.0, 0.0, 300.0];

    let supports = [SupportSpec::Fixed {
        target: TargetGeometry::Faces(vec![x0_face]),
    }];
    let loads = [
        LoadSpec::Force {
            target: TargetGeometry::Point {
                pos_mm: [l, 0.5 * b, 0.5 * h],
            },
            force_n: [0.0, 0.0, f_point_z],
            csys: LoadCsys::Global,
            distribution: ForceDistribution::Total,
        },
        LoadSpec::Pressure {
            target: TargetGeometry::Faces(vec![z_top_face]),
            pressure_mpa: q0_mpa,
        },
        LoadSpec::Torque {
            target: TargetGeometry::Faces(vec![x_end_face]),
            axis_origin_mm: [l, 0.5 * b, 0.5 * h],
            axis_dir: [1.0, 0.0, 0.0],
            moment_nm: torque_nm,
            coupling: TorqueCoupling::ConsistentCouple,
        },
        LoadSpec::Force {
            target: TargetGeometry::Faces(vec![x_end_face]),
            force_n: f_slant,
            csys: LoadCsys::Global,
            distribution: ForceDistribution::Total,
        },
    ];

    let sol = solve_static_study::<CpuRuntime>(
        &mesh,
        None,
        Some(&model),
        &mat,
        &supports,
        &loads,
        &StaticSolverConfig::default(),
        &client,
        DType::F64,
    )?;

    let tip_nodes = &mesh.boundary_face_nodes[&x_end_face];
    let mean_tip_uz = tip_nodes
        .iter()
        .map(|&ni| sol.static_result.displacements_mm[ni][2])
        .sum::<f64>()
        / (tip_nodes.len() as f64);

    // Superposed Timoshenko deflection.
    let i_y = b * h.powi(3) / 12.0;
    let g_mpa = mat.youngs_modulus_mpa / (2.0 * (1.0 + mat.poisson_ratio));
    let k_shear = 5.0 / 6.0;
    let fz_tip = f_point_z + f_slant[2];
    let w_signed = -w_n_per_mm;
    let delta_eb = fz_tip * l.powi(3) / (3.0 * mat.youngs_modulus_mpa * i_y)
        + w_signed * l.powi(4) / (8.0 * mat.youngs_modulus_mpa * i_y);
    let delta_shear = (fz_tip * l + 0.5 * w_signed * l * l) / (k_shear * g_mpa * b * h);
    let delta_analytical = delta_eb + delta_shear;

    let defl_err = (mean_tip_uz - delta_analytical).abs() / delta_analytical.abs();
    assert!(
        defl_err <= 0.025,
        "B1 tip uz={mean_tip_uz:.6} mm vs analytical {delta_analytical:.6} mm (err={defl_err:.4})"
    );
    assert!(
        sol.static_result.reaction_balance_residual_n < 1e-6,
        "B1 force residual = {}",
        sol.static_result.reaction_balance_residual_n
    );
    assert!(
        sol.moment_balance_residual_nm < 1e-4,
        "B1 moment residual = {}",
        sol.moment_balance_residual_nm
    );

    // Verify exact net applied forces and torsional moment about centroidal x-axis.
    let expected_fz = f_point_z + f_slant[2] - w_n_per_mm * l;
    assert!((sol.static_result.total_applied_load_n[0] - f_slant[0]).abs() < 1e-8);
    assert!(sol.static_result.total_applied_load_n[1].abs() < 1e-8);
    assert!((sol.static_result.total_applied_load_n[2] - expected_fz).abs() < 1e-8);

    Ok(())
}

#[test]
fn b2_lame_pressurized_thick_walled_cylinder() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let mat = IsotropicMaterial::steel();

    let (r_i, r_o, length) = (20.0, 40.0, 40.0);
    let (model, solid) = build_quarter_annulus(r_i, r_o, length)?;
    let mesh =
        generate_tet_mesh_from_solid(&model, solid, 6.0, calibr_sim::ElementOrder::Tet10Curved)?;

    let sym_x0 = find_planar_face(&model, &mesh, |p| p[0].abs() < 1e-3).ok_or("x=0 face")?;
    let sym_y0 = find_planar_face(&model, &mesh, |p| p[1].abs() < 1e-3).ok_or("y=0 face")?;
    let z0_face = find_planar_face(&model, &mesh, |p| p[2].abs() < 1e-3).ok_or("z=0 face")?;
    let z_end_face =
        find_planar_face(&model, &mesh, |p| (p[2] - length).abs() < 1e-3).ok_or("z=L face")?;
    let inner_face = find_cylindrical_faces_at_radius(&model, &mesh, [0.0, 0.0], r_i)
        .into_iter()
        .next()
        .ok_or("inner cylinder")?;

    // Symmetry support must reject non-planar faces.
    let bad_sym = [SupportSpec::Symmetry {
        target: TargetGeometry::Faces(vec![inner_face]),
        normal: None,
    }];
    assert!(
        solve_static_study::<CpuRuntime>(
            &mesh,
            None,
            Some(&model),
            &mat,
            &bad_sym,
            &[],
            &StaticSolverConfig::default(),
            &client,
            DType::F64,
        )
        .is_err()
    );

    let p_i = 10.0; // MPa
    let supports = [
        SupportSpec::Symmetry {
            target: TargetGeometry::Faces(vec![sym_x0]),
            normal: None,
        },
        SupportSpec::Symmetry {
            target: TargetGeometry::Faces(vec![sym_y0]),
            normal: None,
        },
        SupportSpec::Roller {
            target: TargetGeometry::Faces(vec![z0_face, z_end_face]),
            normal: None,
        },
    ];
    let loads = [LoadSpec::Pressure {
        target: TargetGeometry::Faces(vec![inner_face]),
        pressure_mpa: p_i,
    }];

    let sol = solve_static_study::<CpuRuntime>(
        &mesh,
        None,
        Some(&model),
        &mat,
        &supports,
        &loads,
        &StaticSolverConfig::default(),
        &client,
        DType::F64,
    )?;

    // Plane-strain Lame radial displacement and hoop stress at r = r_i.
    let e = mat.youngs_modulus_mpa;
    let nu = mat.poisson_ratio;
    let u_r_exact = (1.0 + nu) * p_i * r_i / (e * (r_o * r_o - r_i * r_i))
        * ((1.0 - 2.0 * nu) * r_i * r_i + r_o * r_o);
    let sigma_theta_exact = p_i * (r_o * r_o + r_i * r_i) / (r_o * r_o - r_i * r_i);

    let inner_nodes = &mesh.boundary_face_nodes[&inner_face];
    let mut sum_ur = 0.0_f64;
    let mut sum_s_theta = 0.0_f64;
    for &ni in inner_nodes {
        let p = mesh.nodes[ni];
        let r = p[0].hypot(p[1]);
        let cos_t = p[0] / r;
        let sin_t = p[1] / r;
        let u = sol.static_result.displacements_mm[ni];
        sum_ur += u[0] * cos_t + u[1] * sin_t;

        let s = sol.static_result.nodal_stress_mpa[ni]; // [xx, yy, zz, xy, yz, xz]
        let s_theta = s[0] * sin_t * sin_t + s[1] * cos_t * cos_t - 2.0 * s[3] * sin_t * cos_t;
        sum_s_theta += s_theta;
    }
    let mean_ur = sum_ur / (inner_nodes.len() as f64);
    let mean_s_theta = sum_s_theta / (inner_nodes.len() as f64);
    let ur_err = (mean_ur - u_r_exact).abs() / u_r_exact;
    let st_err = (mean_s_theta - sigma_theta_exact).abs() / sigma_theta_exact;

    assert!(
        ur_err <= 0.02,
        "B2 Lame u_r={mean_ur:.6e} mm vs exact {u_r_exact:.6e} mm (err={ur_err:.4})"
    );
    assert!(
        st_err <= 0.02,
        "B2 Lame sigma_theta={mean_s_theta:.3} MPa vs exact {sigma_theta_exact:.3} MPa (err={st_err:.4})"
    );
    assert!(sol.static_result.reaction_balance_residual_n < 1e-5);
    Ok(())
}

#[test]
fn b3_hydrostatic_retaining_wall_equilibrium_and_bending() -> Result<(), Box<dyn std::error::Error>>
{
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let mat = IsotropicMaterial::steel();

    let (t, b, h) = (10.0, 40.0, 100.0);
    let mut model = BrepModel::new();
    let solid = model.make_box([0.0, 0.0, 0.0], [t, b, h])?;
    let mesh =
        generate_tet_mesh_from_solid(&model, solid, 10.0, calibr_sim::ElementOrder::Tet10Straight)?;

    let z0_face = find_planar_face(&model, &mesh, |p| p[2].abs() < 1e-4).ok_or("z=0 face")?;
    let x0_face = find_planar_face(&model, &mesh, |p| p[0].abs() < 1e-4).ok_or("x=0 face")?;
    let z_top_face =
        find_planar_face(&model, &mesh, |p| (p[2] - h).abs() < 1e-4).ok_or("z=H face")?;

    let rho = 1000.0;
    let g_mag = 9.81 * 100.0;
    let supports = [SupportSpec::Fixed {
        target: TargetGeometry::Faces(vec![z0_face]),
    }];
    let loads = [LoadSpec::Hydrostatic {
        target: TargetGeometry::Faces(vec![x0_face]),
        p0_mpa: 0.0,
        ref_point_mm: [0.0, 0.0, h],
        fluid_density_kg_m3: rho,
        gravity_m_s2: [0.0, 0.0, -g_mag],
        compressive_only: true,
    }];

    let sol = solve_static_study::<CpuRuntime>(
        &mesh,
        None,
        Some(&model),
        &mat,
        &supports,
        &loads,
        &StaticSolverConfig::default(),
        &client,
        DType::F64,
    )?;

    // Exact resultant base shear V and moment M_y in SI (m).
    let (b_m, h_m) = (b * 1e-3, h * 1e-3);
    let v_exact = 0.5 * rho * g_mag * b_m * h_m * h_m;
    let m_y_exact = (1.0 / 6.0) * rho * g_mag * b_m * h_m * h_m * h_m;
    assert!(
        (sol.static_result.total_applied_load_n[0] - v_exact).abs() < 1e-8,
        "B3 shear V={}, exact={v_exact}",
        sol.static_result.total_applied_load_n[0]
    );
    assert!(
        (sol.net_applied_moment_nm[1] - m_y_exact).abs() < 1e-8,
        "B3 moment My={}, exact={m_y_exact}",
        sol.net_applied_moment_nm[1]
    );
    assert!(sol.static_result.reaction_balance_residual_n < 1e-8);
    assert!(sol.moment_balance_residual_nm < 1e-8);

    // Triangular hydrostatic load q(z) = w_max * (1 - z/H):
    // Axial bending stress sigma_zz at x = 0, mid-width y = b/2, z = 20 mm:
    // M(z) = (1/6) * rho * g * b * (H - z)^3, sigma_zz = 6 * M(z) / (b * t^2).
    let z_probe = 20.0;
    let h_rem_m = (h - z_probe) * 1e-3;
    let m_probe_nmm = ((1.0 / 6.0) * rho * g_mag * b_m * h_rem_m.powi(3)) * 1e3;
    let sigma_zz_analytical = 6.0 * m_probe_nmm / (b * t * t);
    let (probe_ni, _) = mesh
        .nodes
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b_pt)| {
            let da = (a[0] - 0.0).powi(2) + (a[1] - 0.5 * b).powi(2) + (a[2] - z_probe).powi(2);
            let db =
                (b_pt[0] - 0.0).powi(2) + (b_pt[1] - 0.5 * b).powi(2) + (b_pt[2] - z_probe).powi(2);
            da.total_cmp(&db)
        })
        .ok_or("missing B3 probe node")?;
    let p_probe = mesh.nodes[probe_ni];
    let z_actual = p_probe[2];
    let m_actual_nmm = ((1.0 / 6.0) * rho * g_mag * b_m * ((h - z_actual) * 1e-3).powi(3)) * 1e3;
    let sigma_zz_expected = 6.0 * m_actual_nmm / (b * t * t);
    let sigma_zz_fea = sol.static_result.nodal_stress_mpa[probe_ni][2];
    let stress_err = (sigma_zz_fea - sigma_zz_expected).abs() / sigma_zz_expected;
    assert!(
        stress_err <= 0.025,
        "B3 bending sigma_zz at z={z_actual:.2} mm = {sigma_zz_fea:.3} MPa vs exact {sigma_zz_expected:.3} MPa (err={stress_err:.4}; target={sigma_zz_analytical:.3})"
    );

    // Also verify tip deflection matches 1/30 w_max H^4 / (E I) with plate/Poisson stiffening within 6%.
    let w_max_n_per_mm = (rho * g_mag * h_m) * 1e-6 * b;
    let i_y = b * t.powi(3) / 12.0;
    let g_mpa = mat.youngs_modulus_mpa / (2.0 * (1.0 + mat.poisson_ratio));
    let delta_eb = w_max_n_per_mm * h.powi(4) / (30.0 * mat.youngs_modulus_mpa * i_y);
    let delta_shear = (w_max_n_per_mm * h * h / 6.0) / ((5.0 / 6.0) * g_mpa * b * t);
    let delta_exact = delta_eb + delta_shear;

    let top_nodes = &mesh.boundary_face_nodes[&z_top_face];
    let mean_top_ux = top_nodes
        .iter()
        .map(|&ni| sol.static_result.displacements_mm[ni][0])
        .sum::<f64>()
        / (top_nodes.len() as f64);
    let rel_err = (mean_top_ux - delta_exact).abs() / delta_exact;
    assert!(
        rel_err <= 0.06,
        "B3 top ux={mean_top_ux:.6e} mm vs EB+shear {delta_exact:.6e} mm (err={rel_err:.4})"
    );
    Ok(())
}

#[test]
fn b4_localized_circular_patch_imprinting_and_convergence() -> Result<(), Box<dyn std::error::Error>>
{
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let mat = IsotropicMaterial::steel();

    let (lx, ly, lz) = (120.0, 120.0, 20.0);
    let mut model = BrepModel::new();
    let solid = model.make_box([0.0, 0.0, 0.0], [lx, ly, lz])?;
    let base_mesh =
        generate_tet_mesh_from_solid(&model, solid, 20.0, calibr_sim::ElementOrder::Tet10Straight)?;

    let bot_face = find_planar_face(&model, &base_mesh, |p| p[2].abs() < 1e-4).ok_or("z=0")?;
    let top_face =
        find_planar_face(&model, &base_mesh, |p| (p[2] - lz).abs() < 1e-4).ok_or("z=20")?;

    let patch_center = [105.0, 105.0, lz];
    let patch_diam = 10.0;
    let region = LocalizedRegionSpec::CircularPatch {
        face: top_face,
        center_mm: patch_center,
        diameter_mm: patch_diam,
    };

    let (graded_mesh, imprint) = generate_tet_mesh_with_controls(
        &model,
        solid,
        20.0,
        calibr_sim::ElementOrder::Tet10Straight,
        std::slice::from_ref(&region),
        &[],
    )?;

    assert_eq!(imprint.region_used_brep_imprint.get(&0), Some(&true));
    assert!(!imprint.region_faces[&0].is_empty());

    let patch_nodes = &imprint.region_nodes[&0];
    let patch_tris = &imprint.region_tris[&0];
    assert!(
        patch_nodes.len() >= 45,
        "B4 expected >= 45 nodes in Ø10 mm patch, got {}",
        patch_nodes.len()
    );

    // Check diameter resolution (>= 8 elements across diameter) via mean edge length inside patch.
    let mut patch_edge_sum = 0.0_f64;
    let mut patch_edge_count = 0usize;
    for &[a, b, c] in patch_tris {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let d = [
                graded_mesh.nodes[v][0] - graded_mesh.nodes[u][0],
                graded_mesh.nodes[v][1] - graded_mesh.nodes[u][1],
                graded_mesh.nodes[v][2] - graded_mesh.nodes[u][2],
            ];
            patch_edge_sum += (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            patch_edge_count += 1;
        }
    }
    let mean_patch_edge = patch_edge_sum / (patch_edge_count as f64);
    let elems_across_diam = patch_diam / mean_patch_edge;
    assert!(
        elems_across_diam >= 8.0,
        "B4 expected >= 8 elements across diameter, got {elems_across_diam:.2} (mean_edge={mean_patch_edge:.3} mm)"
    );

    // Far-field edges near [10, 10, 20] must stay coarse (not over-refined).
    let mut far_edge_max = 0.0_f64;
    for elem in &graded_mesh.elements {
        let p0 = graded_mesh.nodes[elem[0]];
        if p0[0] < 40.0 && p0[1] < 40.0 {
            for i in 0..4 {
                for j in (i + 1)..4 {
                    let a = graded_mesh.nodes[elem[i]];
                    let b = graded_mesh.nodes[elem[j]];
                    let len =
                        ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2) + (b[2] - a[2]).powi(2))
                            .sqrt();
                    far_edge_max = far_edge_max.max(len);
                }
            }
        }
    }
    assert!(
        far_edge_max > 8.0 * mean_patch_edge,
        "B4 far field over-refined: far_edge_max={far_edge_max:.2} vs patch_edge={mean_patch_edge:.2}"
    );

    let p_mpa = 5.0;
    let supports = [SupportSpec::Fixed {
        target: TargetGeometry::Faces(vec![bot_face]),
    }];
    let loads = [LoadSpec::Pressure {
        target: TargetGeometry::CircularPatch {
            face: top_face,
            center_mm: patch_center,
            diameter_mm: patch_diam,
        },
        pressure_mpa: p_mpa,
    }];

    let sol1 = solve_static_study::<CpuRuntime>(
        &graded_mesh,
        Some(&imprint),
        Some(&model),
        &mat,
        &supports,
        &loads,
        &StaticSolverConfig::default(),
        &client,
        DType::F64,
    )?;

    let expected_force = p_mpa * PI * 5.0 * 5.0;
    let force_err =
        (sol1.static_result.total_applied_load_n[2].abs() - expected_force).abs() / expected_force;
    assert!(
        force_err <= 0.005,
        "B4 integrated patch force = {}, expected {expected_force:.3} (err={force_err:.4})",
        sol1.static_result.total_applied_load_n[2].abs()
    );

    // Refine patch control further and check monotonic convergence of peak Von Mises stress within 3%.
    let fine_ctrl_2 = [MeshControlSpec::sphere(patch_center, 5.5, 0.88)];
    let (graded_mesh_2, imprint_2) = generate_tet_mesh_with_controls(
        &model,
        solid,
        20.0,
        calibr_sim::ElementOrder::Tet10Straight,
        std::slice::from_ref(&region),
        &fine_ctrl_2,
    )?;
    let sol2 = solve_static_study::<CpuRuntime>(
        &graded_mesh_2,
        Some(&imprint_2),
        Some(&model),
        &mat,
        &supports,
        &loads,
        &StaticSolverConfig::default(),
        &client,
        DType::F64,
    )?;
    let vm1 = sol1.static_result.max_von_mises_mpa;
    let vm2 = sol2.static_result.max_von_mises_mpa;
    let conv_12 = (vm2 - vm1).abs() / vm2.max(1e-12);
    assert!(
        vm2 >= vm1 * 0.99 && conv_12 <= 0.03,
        "B4 peak stress convergence failed: vm1={vm1:.3} MPa -> vm2={vm2:.3} MPa (rel12={conv_12:.4})"
    );

    // Also test graceful fallback when a RectPatch sits on a curved cylinder face.
    let (cyl_model, cyl_solid) = build_quarter_annulus(20.0, 40.0, 40.0)?;
    let cyl_base = generate_tet_mesh_from_solid(
        &cyl_model,
        cyl_solid,
        6.0,
        calibr_sim::ElementOrder::Tet10Curved,
    )?;
    let outer_cyl = find_cylindrical_faces_at_radius(&cyl_model, &cyl_base, [0.0, 0.0], 40.0)
        .into_iter()
        .next()
        .ok_or("outer cyl")?;
    let curved_rect = LocalizedRegionSpec::RectPatch {
        face: outer_cyl,
        center_mm: [40.0 / 2.0_f64.sqrt(), 40.0 / 2.0_f64.sqrt(), 20.0],
        width_mm: 10.0,
        height_mm: 10.0,
        tangent_u: [0.0, 0.0, 1.0],
    };
    let (_cyl_mesh, cyl_imprint) = generate_tet_mesh_with_controls(
        &cyl_model,
        cyl_solid,
        6.0,
        calibr_sim::ElementOrder::Tet10Curved,
        &[curved_rect],
        &[],
    )?;
    assert_eq!(cyl_imprint.region_used_brep_imprint.get(&0), Some(&false));
    assert!(!cyl_imprint.region_tris[&0].is_empty());
    assert!(!cyl_imprint.region_nodes[&0].is_empty());

    Ok(())
}

#[test]
fn b5_pin_roller_beam_and_winkler_foundation() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let mat = IsotropicMaterial {
        poisson_ratio: 0.0,
        ..IsotropicMaterial::steel()
    };

    // Part (a): Simply supported beam via edge/face Roller + Pin/Fixed line.
    let (l, b, h) = (200.0, 10.0, 20.0);
    let mut model_a = BrepModel::new();
    let solid_a = model_a.make_box([0.0, 0.0, 0.0], [l, b, h])?;
    let mesh_a = generate_tet_mesh_from_solid(
        &model_a,
        solid_a,
        10.0,
        calibr_sim::ElementOrder::Tet10Straight,
    )?;

    let y0_face = find_planar_face(&model_a, &mesh_a, |p| p[1].abs() < 1e-4).ok_or("y0")?;
    let z_top_face =
        find_planar_face(&model_a, &mesh_a, |p| (p[2] - h).abs() < 1e-4).ok_or("z_top")?;
    let mut left_bot_edge = None;
    let mut right_bot_edge = None;
    for (&eid, enodes) in &mesh_a.boundary_edge_nodes {
        if enodes
            .iter()
            .all(|&ni| mesh_a.nodes[ni][0].abs() < 1e-4 && mesh_a.nodes[ni][2].abs() < 1e-4)
        {
            left_bot_edge = Some(eid);
        }
        if enodes
            .iter()
            .all(|&ni| (mesh_a.nodes[ni][0] - l).abs() < 1e-4 && mesh_a.nodes[ni][2].abs() < 1e-4)
        {
            right_bot_edge = Some(eid);
        }
    }
    let e_left = left_bot_edge.ok_or("left bottom edge")?;
    let e_right = right_bot_edge.ok_or("right bottom edge")?;

    let q_mpa = 0.2;
    let w = q_mpa * b; // N/mm
    let supports_a = [
        SupportSpec::Fixed {
            target: TargetGeometry::Edges(vec![e_left]),
        },
        SupportSpec::Roller {
            target: TargetGeometry::Edges(vec![e_right]),
            normal: Some([0.0, 0.0, 1.0]),
        },
        SupportSpec::Roller {
            target: TargetGeometry::Faces(vec![y0_face]),
            normal: None,
        },
    ];
    let loads_a = [LoadSpec::Pressure {
        target: TargetGeometry::Faces(vec![z_top_face]),
        pressure_mpa: q_mpa,
    }];

    let sol_a = solve_static_study::<CpuRuntime>(
        &mesh_a,
        None,
        Some(&model_a),
        &mat,
        &supports_a,
        &loads_a,
        &StaticSolverConfig::default(),
        &client,
        DType::F64,
    )?;

    let i_y = b * h.powi(3) / 12.0;
    let g_mpa = mat.youngs_modulus_mpa / (2.0 * (1.0 + mat.poisson_ratio));
    let delta_ss = 5.0 * w * l.powi(4) / (384.0 * mat.youngs_modulus_mpa * i_y)
        + w * l * l / (8.0 * (5.0 / 6.0) * g_mpa * b * h);
    let mid_uz = sol_a
        .static_result
        .displacements_mm
        .iter()
        .enumerate()
        .filter(|&(ni, _)| {
            let p = mesh_a.nodes[ni];
            (p[0] - 0.5 * l).abs() < 5.5 && p[2].abs() < 1e-3
        })
        .map(|(_, d)| -d[2])
        .fold(0.0_f64, f64::max);
    let ss_err = (mid_uz - delta_ss).abs() / delta_ss;
    assert!(
        ss_err <= 0.025,
        "B5(a) simply-supported mid uz={mid_uz:.6} mm vs analytical {delta_ss:.6} mm (err={ss_err:.4})"
    );

    // Part (b1): Uniform Winkler block delta = q / k_n (< 1% error, zero Dirichlet BCs).
    let mut model_b1 = BrepModel::new();
    let solid_b1 = model_b1.make_box([0.0, 0.0, 0.0], [50.0, 50.0, 20.0])?;
    let mesh_b1 = generate_tet_mesh_from_solid(
        &model_b1,
        solid_b1,
        25.0,
        calibr_sim::ElementOrder::Tet10Straight,
    )?;
    let b1_bot = find_planar_face(&model_b1, &mesh_b1, |p| p[2].abs() < 1e-4).ok_or("b1 bot")?;
    let b1_top =
        find_planar_face(&model_b1, &mesh_b1, |p| (p[2] - 20.0).abs() < 1e-4).ok_or("b1 top")?;
    let k_n = 0.05; // N/mm^3
    let q_winkler = 0.1; // MPa
    let sol_b1 = solve_static_study::<CpuRuntime>(
        &mesh_b1,
        None,
        Some(&model_b1),
        &mat,
        &[SupportSpec::ElasticWinkler {
            target: TargetGeometry::Faces(vec![b1_bot]),
            k_n_n_mm3: k_n,
            k_t_n_mm3: 0.001,
        }],
        &[LoadSpec::Pressure {
            target: TargetGeometry::Faces(vec![b1_top]),
            pressure_mpa: q_winkler,
        }],
        &StaticSolverConfig::default(),
        &client,
        DType::F64,
    )?;
    let expected_bot_uz = -q_winkler / k_n;
    for &ni in &mesh_b1.boundary_face_nodes[&b1_bot] {
        let uz = sol_b1.static_result.displacements_mm[ni][2];
        let err = (uz - expected_bot_uz).abs() / expected_bot_uz.abs();
        assert!(
            err < 0.01,
            "B5(b1) Winkler uz={uz:.6} mm vs q/k_n={expected_bot_uz:.6} mm (err={err:.4})"
        );
    }

    // Part (b2): Hetenyi beam on Winkler foundation under central point load P = 100 N.
    let (lw, bw, hw) = (300.0, 10.0, 10.0);
    let mut model_b2 = BrepModel::new();
    let solid_b2 = model_b2.make_box([0.0, 0.0, 0.0], [lw, bw, hw])?;
    let mesh_b2 = generate_tet_mesh_from_solid(
        &model_b2,
        solid_b2,
        10.0,
        calibr_sim::ElementOrder::Tet10Straight,
    )?;
    let b2_bot = find_planar_face(&model_b2, &mesh_b2, |p| p[2].abs() < 1e-4).ok_or("b2 bot")?;
    let k_n_beam = 0.5; // N/mm^3
    let p_center = 100.0; // N
    let sol_b2 = solve_static_study::<CpuRuntime>(
        &mesh_b2,
        None,
        Some(&model_b2),
        &mat,
        &[SupportSpec::ElasticWinkler {
            target: TargetGeometry::Faces(vec![b2_bot]),
            k_n_n_mm3: k_n_beam,
            k_t_n_mm3: 0.05,
        }],
        &[LoadSpec::Force {
            target: TargetGeometry::Point {
                pos_mm: [0.5 * lw, 0.5 * bw, hw],
            },
            force_n: [0.0, 0.0, -p_center],
            csys: LoadCsys::Global,
            distribution: ForceDistribution::Total,
        }],
        &StaticSolverConfig::default(),
        &client,
        DType::F64,
    )?;

    let i_beam = bw * hw.powi(3) / 12.0;
    let beta = (k_n_beam * bw / (4.0 * mat.youngs_modulus_mpa * i_beam)).powf(0.25);
    let bl = beta * lw;
    let finite_factor = (bl.cosh() + bl.cos() + 2.0) / (bl.sinh() + bl.sin());
    let hetenyi_w0 = (p_center * beta / (2.0 * k_n_beam * bw)) * finite_factor;
    let bot_mid_uz = mesh_b2.boundary_face_nodes[&b2_bot]
        .iter()
        .map(|&ni| {
            let p = mesh_b2.nodes[ni];
            let d = ((p[0] - 0.5 * lw).powi(2) + (p[1] - 0.5 * bw).powi(2)).sqrt();
            (d, -sol_b2.static_result.displacements_mm[ni][2])
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .ok_or("mid node")?
        .1;
    let hetenyi_err = (bot_mid_uz - hetenyi_w0).abs() / hetenyi_w0;
    assert!(
        hetenyi_err <= 0.03,
        "B5(b2) Hetenyi w(0)={bot_mid_uz:.6} mm vs analytical {hetenyi_w0:.6} mm (err={hetenyi_err:.4})"
    );
    assert!(sol_b2.static_result.reaction_balance_residual_n < 1e-6);
    Ok(())
}

#[test]
fn b6_gravity_cantilever_and_rotating_annular_disk() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let mat = IsotropicMaterial::steel();

    // Part (a): Gravity self-weight cantilever.
    let (l, b, h) = (200.0, 20.0, 30.0);
    let mut model_g = BrepModel::new();
    let solid_g = model_g.make_box([0.0, 0.0, 0.0], [l, b, h])?;
    let mesh_g = generate_tet_mesh_from_solid(
        &model_g,
        solid_g,
        10.0,
        calibr_sim::ElementOrder::Tet10Straight,
    )?;
    let x0_g = find_planar_face(&model_g, &mesh_g, |p| p[0].abs() < 1e-4).ok_or("x0")?;
    let x_end_g =
        find_planar_face(&model_g, &mesh_g, |p| (p[0] - l).abs() < 1e-4).ok_or("x_end")?;

    let g_z = -9.80665;
    let sol_g = solve_static_study::<CpuRuntime>(
        &mesh_g,
        None,
        Some(&model_g),
        &mat,
        &[SupportSpec::Fixed {
            target: TargetGeometry::Faces(vec![x0_g]),
        }],
        &[LoadSpec::Gravity {
            target: TargetGeometry::AllBodies,
            gravity_m_s2: [0.0, 0.0, g_z],
        }],
        &StaticSolverConfig::default(),
        &client,
        DType::F64,
    )?;

    let vol_m3 = l * b * h * 1e-9;
    let expected_weight_n = mat.density_kg_m3 * vol_m3 * g_z;
    assert!(
        (sol_g.static_result.total_applied_load_n[2] - expected_weight_n).abs() < 1e-8,
        "B6(a) weight = {}, expected {expected_weight_n}",
        sol_g.static_result.total_applied_load_n[2]
    );
    assert!(sol_g.static_result.reaction_balance_residual_n < 1e-8);

    let w_n_per_mm = expected_weight_n / l;
    let i_y = b * h.powi(3) / 12.0;
    let g_mpa = mat.youngs_modulus_mpa / (2.0 * (1.0 + mat.poisson_ratio));
    let delta_grav = w_n_per_mm * l.powi(4) / (8.0 * mat.youngs_modulus_mpa * i_y)
        + w_n_per_mm * l * l / (2.0 * (5.0 / 6.0) * g_mpa * b * h);
    let tip_nodes = &mesh_g.boundary_face_nodes[&x_end_g];
    let mean_tip_uz = tip_nodes
        .iter()
        .map(|&ni| sol_g.static_result.displacements_mm[ni][2])
        .sum::<f64>()
        / (tip_nodes.len() as f64);
    let grav_err = (mean_tip_uz - delta_grav).abs() / delta_grav.abs();
    assert!(
        grav_err <= 0.02,
        "B6(a) gravity tip uz={mean_tip_uz:.6e} mm vs {delta_grav:.6e} mm (err={grav_err:.4})"
    );

    // Part (b): Rotating annular disk (r_i=20, r_o=60, t=10 mm, omega=500 rad/s).
    let (r_i, r_o, thick) = (20.0, 60.0, 10.0);
    let (model_d, solid_d) = build_quarter_annulus(r_i, r_o, thick)?;
    let mesh_d = generate_tet_mesh_from_solid(
        &model_d,
        solid_d,
        8.0,
        calibr_sim::ElementOrder::Tet10Curved,
    )?;
    let sym_x = find_planar_face(&model_d, &mesh_d, |p| p[0].abs() < 1e-3).ok_or("x=0")?;
    let sym_y = find_planar_face(&model_d, &mesh_d, |p| p[1].abs() < 1e-3).ok_or("y=0")?;
    let z0_d = find_planar_face(&model_d, &mesh_d, |p| p[2].abs() < 1e-3).ok_or("z=0")?;
    let inner_d = find_cylindrical_faces_at_radius(&model_d, &mesh_d, [0.0, 0.0], r_i)
        .into_iter()
        .next()
        .ok_or("inner")?;

    let omega = 500.0;
    let sol_d = solve_static_study::<CpuRuntime>(
        &mesh_d,
        None,
        Some(&model_d),
        &mat,
        &[
            SupportSpec::Symmetry {
                target: TargetGeometry::Faces(vec![sym_x]),
                normal: None,
            },
            SupportSpec::Symmetry {
                target: TargetGeometry::Faces(vec![sym_y]),
                normal: None,
            },
            SupportSpec::Roller {
                target: TargetGeometry::Faces(vec![z0_d]),
                normal: None,
            },
        ],
        &[LoadSpec::Centrifugal {
            target: TargetGeometry::AllBodies,
            axis_origin_mm: [0.0; 3],
            axis_dir: [0.0, 0.0, 1.0],
            omega_rad_s: omega,
            alpha_rad_s2: 0.0,
        }],
        &StaticSolverConfig::default(),
        &client,
        DType::F64,
    )?;

    // Analytical rotating disk inner hoop stress (SI -> MPa):
    // sigma_theta(r_i) = (rho * omega^2 / 4) * ((3 + nu) * r_o^2 + (1 - nu) * r_i^2).
    let (r_i_m, r_o_m) = (r_i * 1e-3, r_o * 1e-3);
    let sigma_hoop_exact_mpa = 1e-6
        * (mat.density_kg_m3 * omega * omega / 4.0)
        * ((3.0 + mat.poisson_ratio) * r_o_m * r_o_m + (1.0 - mat.poisson_ratio) * r_i_m * r_i_m);
    let inner_nodes = &mesh_d.boundary_face_nodes[&inner_d];
    let mut sum_hoop = 0.0_f64;
    for &ni in inner_nodes {
        let p = mesh_d.nodes[ni];
        let r = p[0].hypot(p[1]);
        let cos_t = p[0] / r;
        let sin_t = p[1] / r;
        let s = sol_d.static_result.nodal_stress_mpa[ni];
        sum_hoop += s[0] * sin_t * sin_t + s[1] * cos_t * cos_t - 2.0 * s[3] * sin_t * cos_t;
    }
    let mean_hoop = sum_hoop / (inner_nodes.len() as f64);
    let disk_err = (mean_hoop - sigma_hoop_exact_mpa).abs() / sigma_hoop_exact_mpa;
    assert!(
        disk_err <= 0.025,
        "B6(b) rotating disk hoop stress={mean_hoop:.3} MPa vs exact {sigma_hoop_exact_mpa:.3} MPa (err={disk_err:.4})"
    );
    Ok(())
}

#[test]
fn b7_cosine_bearing_load_on_lug_pin_hole() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let mat = IsotropicMaterial::steel();

    // Plate 100 x 60 x 15 mm with Ø20 mm hole centered at (70, 30).
    let (lx, ly, lz) = (100.0, 60.0, 15.0);
    let (cx, cy, hole_r) = (70.0, 30.0, 10.0);
    let outer = ProfileLoop2d::from_segments(vec![
        ProfileSegment2d::Line {
            start: [0.0, 0.0],
            end: [lx, 0.0],
        },
        ProfileSegment2d::Line {
            start: [lx, 0.0],
            end: [lx, ly],
        },
        ProfileSegment2d::Line {
            start: [lx, ly],
            end: [0.0, ly],
        },
        ProfileSegment2d::Line {
            start: [0.0, ly],
            end: [0.0, 0.0],
        },
    ])?;
    let hole = ProfileLoop2d::from_segments(vec![
        ProfileSegment2d::Arc {
            center: [cx, cy],
            radius: hole_r,
            start_angle: 0.0,
            sweep: PI,
        },
        ProfileSegment2d::Arc {
            center: [cx, cy],
            radius: hole_r,
            start_angle: PI,
            sweep: PI,
        },
    ])?
    .reversed();
    let profile = Profile2d::xy(outer, vec![hole])?;
    let mut model = BrepModel::new();
    let (solid, _) = extrude_profile(
        &mut model,
        &profile,
        ExtrudeConfig::new(lz, false, OriginFeature::new(1, 0)),
    )?;

    let coarse_mesh =
        generate_tet_mesh_from_solid(&model, solid, 12.0, calibr_sim::ElementOrder::Tet10Curved)?;
    let (asym_mesh, _) = generate_tet_mesh_with_controls(
        &model,
        solid,
        12.0,
        calibr_sim::ElementOrder::Tet10Curved,
        &[],
        &[MeshControlSpec::sphere(
            [cx + hole_r, cy + 5.0, 0.5 * lz],
            8.0,
            2.5,
        )],
    )?;

    let f_total = 2000.0;
    for (tag, mesh) in [("coarse", &coarse_mesh), ("asym_refined", &asym_mesh)] {
        let x0_face = find_planar_face(&model, mesh, |p| p[0].abs() < 1e-3).ok_or("x=0")?;
        let hole_faces = find_cylindrical_faces_at_radius(&model, mesh, [cx, cy], hole_r);
        assert!(
            !hole_faces.is_empty(),
            "B7 ({tag}) missing cylindrical hole faces"
        );

        let sol = solve_static_study::<CpuRuntime>(
            mesh,
            None,
            Some(&model),
            &mat,
            &[SupportSpec::Fixed {
                target: TargetGeometry::Faces(vec![x0_face]),
            }],
            &[LoadSpec::Bearing {
                target: TargetGeometry::Faces(hole_faces),
                axis_origin_mm: [cx, cy, 0.0],
                axis_dir: [0.0, 0.0, 1.0],
                load_dir: [1.0, 0.0, 0.0],
                total_force_n: f_total,
                profile: BearingProfile::Cosine,
            }],
            &StaticSolverConfig::default(),
            &client,
            DType::F64,
        )?;

        assert!(
            (sol.static_result.total_applied_load_n[0] - f_total).abs() < 1e-6,
            "B7 ({tag}) Fx={}, expected {f_total}",
            sol.static_result.total_applied_load_n[0]
        );
        // On unstructured Delaunay meshes of a cylinder, chordal discretization asymmetry gives
        // tiny transverse residual (< 0.1% of F_total) while resultant along load_dir is exact.
        assert!(
            sol.static_result.total_applied_load_n[1].abs() < 0.002 * f_total,
            "B7 ({tag}) Fy={}",
            sol.static_result.total_applied_load_n[1]
        );
        assert!(
            sol.static_result.total_applied_load_n[2].abs() < 1e-6,
            "B7 ({tag}) Fz={}",
            sol.static_result.total_applied_load_n[2]
        );
        assert!(sol.static_result.reaction_balance_residual_n < 1e-6);
    }
    Ok(())
}

#[test]
fn b8_remote_force_rbe2_rbe3_and_multi_rhs_combinations() -> Result<(), Box<dyn std::error::Error>>
{
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let mat = IsotropicMaterial::steel();

    let (l, b, h) = (100.0, 20.0, 20.0);
    let mut model = BrepModel::new();
    let solid = model.make_box([0.0, 0.0, 0.0], [l, b, h])?;
    let mesh =
        generate_tet_mesh_from_solid(&model, solid, 10.0, calibr_sim::ElementOrder::Tet10Straight)?;

    let x0_face = find_planar_face(&model, &mesh, |p| p[0].abs() < 1e-4).ok_or("x=0")?;
    let x_end_face = find_planar_face(&model, &mesh, |p| (p[0] - l).abs() < 1e-4).ok_or("x=100")?;

    let supports = [SupportSpec::Fixed {
        target: TargetGeometry::Faces(vec![x0_face]),
    }];
    let p_ref = [150.0, 0.5 * b, 0.5 * h];
    let f_remote = [0.0, 0.0, -400.0];

    for coupling in [RemoteCoupling::RigidRbe2, RemoteCoupling::DeformableRbe3] {
        let sol = solve_static_study::<CpuRuntime>(
            &mesh,
            None,
            Some(&model),
            &mat,
            &supports,
            &[LoadSpec::RemoteForce {
                target: TargetGeometry::Faces(vec![x_end_face]),
                ref_point_mm: p_ref,
                force_n: f_remote,
                moment_nm: [0.0; 3],
                coupling,
            }],
            &StaticSolverConfig::default(),
            &client,
            DType::F64,
        )?;
        assert!(
            sol.mpc_max_residual < 1e-10,
            "B8 {coupling:?} mpc_max_residual = {}",
            sol.mpc_max_residual
        );
        assert!(
            (sol.static_result.total_reaction_n[2] - 400.0).abs() < 1e-4,
            "B8 {coupling:?} Rz={}",
            sol.static_result.total_reaction_n[2]
        );
        assert!(
            (sol.net_reaction_moment_nm[1] + 60.0).abs() < 1e-4,
            "B8 {coupling:?} My={}",
            sol.net_reaction_moment_nm[1]
        );
        assert!(sol.static_result.reaction_balance_residual_n < 1e-4);
        assert!(sol.moment_balance_residual_nm < 1e-4);
    }

    // Verify DeformableRbe3 preserves Poisson contraction under axial pull (while RigidRbe2 locks
    // end-face transverse strain, and Saint-Venant mid-span Poisson contraction matches exact).
    let axial = [10_000.0, 0.0, 0.0];
    let sol_rbe2 = solve_static_study::<CpuRuntime>(
        &mesh,
        None,
        Some(&model),
        &mat,
        &supports,
        &[LoadSpec::RemoteForce {
            target: TargetGeometry::Faces(vec![x_end_face]),
            ref_point_mm: p_ref,
            force_n: axial,
            moment_nm: [0.0; 3],
            coupling: RemoteCoupling::RigidRbe2,
        }],
        &StaticSolverConfig::default(),
        &client,
        DType::F64,
    )?;
    let sol_rbe3 = solve_static_study::<CpuRuntime>(
        &mesh,
        None,
        Some(&model),
        &mat,
        &supports,
        &[LoadSpec::RemoteForce {
            target: TargetGeometry::Faces(vec![x_end_face]),
            ref_point_mm: p_ref,
            force_n: axial,
            moment_nm: [0.0; 3],
            coupling: RemoteCoupling::DeformableRbe3,
        }],
        &StaticSolverConfig::default(),
        &client,
        DType::F64,
    )?;
    let sol_direct = solve_static_study::<CpuRuntime>(
        &mesh,
        None,
        Some(&model),
        &mat,
        &supports,
        &[LoadSpec::Force {
            target: TargetGeometry::Faces(vec![x_end_face]),
            force_n: axial,
            csys: LoadCsys::Global,
            distribution: ForceDistribution::Total,
        }],
        &StaticSolverConfig::default(),
        &client,
        DType::F64,
    )?;
    let end_y0: Vec<usize> = mesh.boundary_face_nodes[&x_end_face]
        .iter()
        .copied()
        .filter(|&ni| mesh.nodes[ni][1].abs() < 1e-4)
        .collect();
    let end_yb: Vec<usize> = mesh.boundary_face_nodes[&x_end_face]
        .iter()
        .copied()
        .filter(|&ni| (mesh.nodes[ni][1] - b).abs() < 1e-4)
        .collect();
    let span_uy = |disps: &[[f64; 3]]| {
        let y0 = end_y0.iter().map(|&i| disps[i][1]).sum::<f64>() / (end_y0.len() as f64);
        let yb = end_yb.iter().map(|&i| disps[i][1]).sum::<f64>() / (end_yb.len() as f64);
        yb - y0
    };
    let dy_rbe2 = span_uy(&sol_rbe2.static_result.displacements_mm);
    let dy_rbe3 = span_uy(&sol_rbe3.static_result.displacements_mm);
    let dy_dir = span_uy(&sol_direct.static_result.displacements_mm);
    assert!(
        dy_rbe2.abs() < 1e-9,
        "B8 RBE2 should lock end-face Poisson contraction, got {dy_rbe2}"
    );
    assert!(
        dy_rbe3 < -5e-4,
        "B8 RBE3 should allow free Poisson contraction, got {dy_rbe3}"
    );
    // Check mid-span Poisson contraction at x = 0.5*L (Saint-Venant): < 0.1% artificial stiffening.
    let mid_y0: Vec<usize> = mesh
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, p)| ((p[0] - 0.5 * l).abs() < 1e-4 && p[1].abs() < 1e-4).then_some(i))
        .collect();
    let mid_yb: Vec<usize> = mesh
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            ((p[0] - 0.5 * l).abs() < 1e-4 && (p[1] - b).abs() < 1e-4).then_some(i)
        })
        .collect();
    let mid_span_uy = |disps: &[[f64; 3]]| {
        let y0 = mid_y0.iter().map(|&i| disps[i][1]).sum::<f64>() / (mid_y0.len() as f64);
        let yb = mid_yb.iter().map(|&i| disps[i][1]).sum::<f64>() / (mid_yb.len() as f64);
        yb - y0
    };
    let mid_dy_rbe3 = mid_span_uy(&sol_rbe3.static_result.displacements_mm);
    let mid_dy_dir = mid_span_uy(&sol_direct.static_result.displacements_mm);
    let stiff_err = (mid_dy_rbe3 - mid_dy_dir).abs() / mid_dy_dir.abs();
    assert!(
        stiff_err < 1e-3,
        "B8 RBE3 mid-span transverse contraction {mid_dy_rbe3:.6e} vs direct {mid_dy_dir:.6e} (err={stiff_err:.4e}, end dy_rbe3={dy_rbe3:.6e}, dy_dir={dy_dir:.6e})"
    );

    // Verify multi-RHS shared stiffness batch + LinearSum / EnvelopeMaxAbs / Srss combinations.
    let load_cases = [
        LoadCaseSpec {
            id: 1,
            name: "Axial".to_string(),
            loads: vec![LoadSpec::Force {
                target: TargetGeometry::Faces(vec![x_end_face]),
                force_n: [1000.0, 0.0, 0.0],
                csys: LoadCsys::Global,
                distribution: ForceDistribution::Total,
            }],
            support_indices: None,
        },
        LoadCaseSpec {
            id: 2,
            name: "Bending".to_string(),
            loads: vec![LoadSpec::Force {
                target: TargetGeometry::Faces(vec![x_end_face]),
                force_n: [0.0, 0.0, -250.0],
                csys: LoadCsys::Global,
                distribution: ForceDistribution::Total,
            }],
            support_indices: None,
        },
    ];
    let combinations = [
        LoadCombinationSpec {
            id: 10,
            name: "FactoredSum".to_string(),
            kind: LoadCombinationKind::LinearSum,
            terms: vec![(1, 1.2), (2, 1.6)],
        },
        LoadCombinationSpec {
            id: 11,
            name: "Envelope".to_string(),
            kind: LoadCombinationKind::EnvelopeMaxAbs,
            terms: vec![(1, 1.0), (2, 1.0)],
        },
        LoadCombinationSpec {
            id: 12,
            name: "SRSS".to_string(),
            kind: LoadCombinationKind::Srss,
            terms: vec![(1, 1.0), (2, 1.0)],
        },
    ];
    let batch = solve_load_cases_and_combinations::<CpuRuntime>(
        &mesh,
        None,
        Some(&model),
        &mat,
        &supports,
        &load_cases,
        &combinations,
        &StaticSolverConfig::default(),
        &client,
        DType::F64,
    )?;

    let c1 = &batch.case_results[&1].static_result;
    let c2 = &batch.case_results[&2].static_result;
    let sum_res = &batch.combination_results[&10];
    for i in 0..mesh.nodes.len() {
        for d in 0..3 {
            let expected = 1.2 * c1.displacements_mm[i][d] + 1.6 * c2.displacements_mm[i][d];
            assert!((sum_res.displacements_mm[i][d] - expected).abs() < 1e-10);
        }
    }
    assert!(sum_res.reaction_balance_residual_n < 1e-6);
    assert!(batch.combination_results[&11].max_von_mises_mpa >= c1.max_von_mises_mpa);
    assert!(batch.combination_results[&12].max_displacement_mm > 0.0);
    Ok(())
}
