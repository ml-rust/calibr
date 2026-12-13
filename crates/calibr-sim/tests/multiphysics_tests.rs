//! Analytical benchmark suite for `calibr-sim` multiphysics FEA extensions:
//! multi-body contact with Coulomb friction, two-step bolt preload, 3D beam and DKT shell
//! elements, and J2 von Mises bilinear elastoplasticity.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use calibr_sim::{
    Beam3dElement, BoltPreloadSpec, ContactPairSpec, ContactSolverConfig, ContactStatus,
    DirichletBc, DirichletBc6, ElastoplasticConfig, ElementOrder, IsotropicMaterial, NodalLoad,
    NodalLoad6, PlasticMaterial, ShellPressureLoad, ShellTri3Element, SurfaceTraction, TetMesh,
    generate_tet_mesh_from_box, solve_beam_shell_static, solve_bolt_preload_static,
    solve_contact_static, solve_tet_elastoplastic,
};
use numr::dtype::DType;
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuDevice, CpuRuntime};

/// Merges two independent `TetMesh` bodies into a single disconnected multi-body mesh,
/// returning `(combined_mesh, offset_of_second_body)`.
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
    mu: f64,
) -> Result<Vec<ContactPairSpec>, Box<dyn std::error::Error>> {
    let slave_nodes = find_nodes_at_z(mesh, offset, mesh.nodes.len(), z_iface);
    let master_tris = find_surface_tris_at_z(mesh, 0, offset, z_iface, 1.0);
    let area_per_node = area_total / (slave_nodes.len() as f64);

    let mut pairs = Vec::with_capacity(slave_nodes.len());
    for &sn in &slave_nodes {
        let p = mesh.nodes[sn];
        // Pick the master triangle whose centroid is closest in XY (or contains p).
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
            friction_coeff: mu,
            contact_area_mm2: area_per_node,
        });
    }
    Ok(pairs)
}

#[test]
fn contact_stacked_blocks_compression_and_tension() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    let w = 10.0;
    let h1 = 10.0;
    let h2 = 10.0;
    let area = w * w;
    let e_mpa = 200_000.0;
    // Zero Poisson ratio isolates exact 1D series-spring analytical solution.
    let mat = IsotropicMaterial {
        youngs_modulus_mpa: e_mpa,
        poisson_ratio: 0.0,
        density_kg_m3: 7850.0,
        thermal_conductivity_w_mk: 50.0,
    };

    let lower =
        generate_tet_mesh_from_box([0.0, 0.0, 0.0], [w, w, h1], 3, 3, 2, ElementOrder::Tet4)?;
    let upper =
        generate_tet_mesh_from_box([0.0, 0.0, h1], [w, w, h2], 3, 3, 2, ElementOrder::Tet4)?;
    let (mesh, offset) = merge_two_tet_meshes(&lower, &upper);

    let bottom_nodes: BTreeSet<usize> =
        find_nodes_at_z(&mesh, 0, offset, 0.0).into_iter().collect();
    let upper_nodes_all: BTreeSet<usize> = (offset..mesh.nodes.len()).collect();
    let bcs_comp = vec![
        DirichletBc {
            nodes: bottom_nodes.clone(),
            fix_xyz: [true, true, true],
            prescribed_mm: [0.0, 0.0, 0.0],
        },
        // Restrain upper block laterally so it slides purely along Z.
        DirichletBc {
            nodes: upper_nodes_all.clone(),
            fix_xyz: [true, true, false],
            prescribed_mm: [0.0, 0.0, 0.0],
        },
    ];

    let top_tris = find_surface_tris_at_z(&mesh, offset, mesh.nodes.len(), h1 + h2, 1.0);
    let p_comp = 100.0; // MPa
    let tractions = vec![SurfaceTraction {
        triangles: top_tris,
        traction_mpa: [0.0, 0.0, -p_comp],
    }];

    let pairs = build_stacked_blocks_contact_pairs(&mesh, offset, h1, area, 1e6, 0.2)?;
    let cfg = ContactSolverConfig {
        max_iterations: 40,
        gap_tol_mm: 1e-6,
        force_tol: 1e-6,
    };

    let res_comp = solve_contact_static::<CpuRuntime>(
        &client,
        &mesh,
        &mat,
        &bcs_comp,
        &[],
        &tractions,
        &pairs,
        &cfg,
        DType::F64,
    )?;
    assert!(res_comp.converged, "compression contact did not converge");

    // Exact series-spring displacement: u_top = -p * (h1 + h2) / E
    let exact_u_top = -p_comp * (h1 + h2) / e_mpa;
    let top_nodes = find_nodes_at_z(&mesh, offset, mesh.nodes.len(), h1 + h2);
    let mean_u_top: f64 = top_nodes
        .iter()
        .map(|&n| res_comp.static_result.displacements_mm[n][2])
        .sum::<f64>()
        / (top_nodes.len() as f64);
    let rel_err = ((mean_u_top - exact_u_top) / exact_u_top).abs();
    assert!(
        rel_err < 0.01,
        "series-spring displacement rel_err={rel_err:.6e} (got {mean_u_top:.6e}, exact {exact_u_top:.6e})"
    );

    let max_pen = res_comp
        .pair_results
        .iter()
        .map(|p| (-p.final_gap_mm).max(0.0))
        .fold(0.0_f64, f64::max);
    assert!(
        max_pen < 1e-4,
        "interpenetration {max_pen:.6e} mm exceeds 1e-4 mm"
    );

    let total_fn: f64 = res_comp.pair_results.iter().map(|p| p.normal_force_n).sum();
    let expected_fn = p_comp * area;
    assert!(
        ((total_fn - expected_fn) / expected_fn).abs() < 0.01,
        "total contact force {total_fn:.3} vs expected {expected_fn:.3}"
    );

    // Tension case: prescribe upward displacement on top of upper block -> clean separation.
    let top_set: BTreeSet<usize> = top_nodes.into_iter().collect();
    let bcs_tens = vec![
        DirichletBc {
            nodes: bottom_nodes,
            fix_xyz: [true, true, true],
            prescribed_mm: [0.0, 0.0, 0.0],
        },
        DirichletBc {
            nodes: upper_nodes_all,
            fix_xyz: [true, true, false],
            prescribed_mm: [0.0, 0.0, 0.0],
        },
        DirichletBc {
            nodes: top_set,
            fix_xyz: [false, false, true],
            prescribed_mm: [0.0, 0.0, 0.5],
        },
    ];
    let res_tens = solve_contact_static::<CpuRuntime>(
        &client,
        &mesh,
        &mat,
        &bcs_tens,
        &[],
        &[],
        &pairs,
        &cfg,
        DType::F64,
    )?;
    assert!(res_tens.converged, "tension separation did not converge");
    for pr in &res_tens.pair_results {
        assert_eq!(pr.status, ContactStatus::Separated);
        assert_eq!(pr.contact_pressure_mpa, 0.0);
        assert!(pr.final_gap_mm > 0.49);
    }

    Ok(())
}

#[test]
fn bolt_preload_clamped_flange_and_separation_threshold() -> Result<(), Box<dyn std::error::Error>>
{
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    // Model a 1D coaxial bolted joint:
    // - Flange block: [0, 10] x [0, 10] x [0, 10], fixed at z=0, k_f = E * 100 / 10 = 10 * E.
    // - Bolt split into lower half z in [0, 5] and upper half z in [5, 10], cross-section 2x2=4 mm^2
    //   positioned adjacent at x in [20, 22], y in [0, 2], with bolt lower base fixed at z=0 and
    //   bolt head (z=10) tied to flange top (z=10) via rigid penalty contact/links.
    // Simpler exact coaxial mesh: flange block [0, 10] x [0, 10] x [0, 10] (fixed at z=0),
    // split bolt shank stacked on top: lower shank z in [10, 15] (bottom tied to flange top via
    // contact pairs) and upper shank z in [15, 20] (top fixed at z=20 representing nut/thread anchor).
    // Wait: if bolt lower half sits on flange top (z=10) and upper half is fixed at z=20:
    // pulling the split at z=15 together pulls the flange UP unless we orient it as a clamp!
    // Exact clamp geometry:
    // - Flange: z in [0, 10], bottom z=0 rests on rigid ground via contact pairs? Even cleaner:
    //   Flange z in [0, 10], bottom z=0 fixed.
    //   Upper bolt shank z in [10, 15] sits on flange top z=10 (contact pairs at z=10 pushing flange DOWN!).
    //   Lower bolt shank z in [15, 20] is fixed at z=20? Wait: pulling z=15 together pulls upper bolt UP
    //   away from flange. Instead, put the flange BETWEEN z=0 and z=10, and the bolt in parallel!
    //   Specifically:
    //   - Lower flange (fixed at z=0): [0, 10] x [0, 10] x [0, 10] -> k_f = E * 100 / 10.
    //   - Split bolt cut at z=5 inside a single coaxial column? Even simpler:
    //     Two stacked blocks: Flange [0, 10] x [0, 10] x [0, 10] (fixed at z=0) + Bolt-head plate
    //     [0, 10] x [0, 10] x [10, 20] (split at z=15, upper half fixed at z=20? No, if bolt pulls
    //     the top of the flange DOWN toward z=0, the split cut must pull flange top toward z=0!).
    //   YES! Put bolt upper half from z=5 to z=10 (tied at z=10 to flange top, wait: shared nodes
    //   or same mesh!). If bolt lower half is z in [0, 5] (fixed at z=0) and bolt upper half is
    //   z in [5, 10] (top at z=10 pushes down on flange top at z=10 via shared nodes or contact):
    //   Let's build:
    //   - Body A (Flange): [0, 10] x [0, 10] x [0, 10], bottom z=0 fixed.
    //   - Body B (Bolt lower): [20, 22] x [0, 2] x [0, 5], bottom z=0 fixed.
    //   - Body C (Bolt upper): [20, 22] x [0, 2] x [5, 10], split cut at z=5 with Body B.
    //   Wait: how does Body C push Body A down? With a rigid washer/contact!
    //   Even simpler and 100% physical:
    //   Single continuous mesh for the flange z in [0, 10] with a bolt split cut at z=10:
    //   If we apply preload F_p pulling upper node (at z=10 on flange top) DOWN (-z) and lower node
    //   (at z=10 on rigid ground anchor) UP (+z):
    //   - Flange top is pulled DOWN by -F_p => flange compresses by exact delta_f = F_p * L_f / (E * A_f)!
    //   - Anchor block (bolt shank) z in [10, 20] (fixed at z=20, bottom at z=10) is pulled UP? No,
    //     anchor block z in [0, 10] (fixed at z=0, top at z=10) is pulled UP by +F_p => bolt stretches
    //     by exact delta_b = F_p * L_b / (E * A_b)!
    //   THAT'S BRILLIANT! Look at that geometry:
    //   - Flange block: [0, 10] x [0, 10] x [0, 10], bottom z=0 fixed -> compresses downward when top z=10 is pulled by -F_p.
    //   - Bolt shank:   [0, 10] x [0, 10] x [0, 10] (separate mesh, e.g. cross-section [0, 4] x [0, 4] x [0, 10]),
    //     bottom z=0 fixed -> stretches upward when top z=10 is pulled by +F_p!
    //   - Split node pairs: (flange_top_node, bolt_top_node) with bolt_axis = [0, 0, 1]:
    //     Step 1 applies -F_p * axis on flange_top (compressing flange!) and +F_p * axis on bolt_top (tensioning bolt!).
    //     Flange compression = F_p * L / (E * A_f) = EXACT!
    //     Bolt tension = F_p, elongation = F_p * L / (E * A_b) = EXACT!
    //     Pretension closure delta_p = (u_bolt_top - u_flange_top) . z = delta_b + delta_f = F_p * (1/k_b + 1/k_f)!
    //   - Step 2 locks (u_flange_top - u_bolt_top).z = -delta_p, and applies external upward separating
    //     force F_ext on flange_top!
    //     At F_ext = 0: flange compression stays exact F_p / k_f!
    //     At F_ext > F_p * (1 + k_b / k_f): flange lifts into tension (`u_flange_top > 0`), separating!

    let l = 10.0;
    let e_mpa = 200_000.0;
    let mat = IsotropicMaterial {
        youngs_modulus_mpa: e_mpa,
        poisson_ratio: 0.0,
        density_kg_m3: 7850.0,
        thermal_conductivity_w_mk: 50.0,
    };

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
    let (mesh, bolt_off) = merge_two_tet_meshes(&flange, &bolt);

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
        // Restrain lateral motion to isolate pure axial clamping.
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

    let f_preload = 10_000.0; // N
    let bolt_spec = BoltPreloadSpec {
        pretension_force_n: f_preload,
        bolt_axis: [0.0, 0.0, 1.0],
        split_node_pairs: split_pairs,
        lock_stiffness_n_per_mm: 1e9,
    };

    let k_flange = e_mpa * (10.0 * 10.0) / l; // 2e6 N/mm
    let k_bolt = e_mpa * (4.0 * 4.0) / l; // 3.2e5 N/mm
    let exact_flange_comp = -f_preload / k_flange; // -0.005 mm
    let exact_closure = f_preload * (1.0 / k_flange + 1.0 / k_bolt);

    let cfg = ContactSolverConfig::default();

    // Case 1: Zero external service load -> flange compression matches exact F_p / k_f.
    let res_preload = solve_bolt_preload_static::<CpuRuntime>(
        &client,
        &mesh,
        &mat,
        &bcs,
        std::slice::from_ref(&bolt_spec),
        &[],
        &[],
        &[],
        &cfg,
        DType::F64,
    )?;

    let mean_flange_uz: f64 = flange_top
        .iter()
        .map(|&n| res_preload.service_step.displacements_mm[n][2])
        .sum::<f64>()
        / (flange_top.len() as f64);
    let comp_err = ((mean_flange_uz - exact_flange_comp) / exact_flange_comp).abs();
    assert!(
        comp_err < 0.01,
        "clamped flange compression rel_err={comp_err:.6e} (got {mean_flange_uz:.6e}, exact {exact_flange_comp:.6e})"
    );
    let closure_err =
        ((res_preload.bolt_pretension_closure_mm[0] - exact_closure) / exact_closure).abs();
    assert!(
        closure_err < 0.01,
        "pretension closure rel_err={closure_err:.6e}"
    );
    let force_err = ((res_preload.bolt_final_axial_force_n[0] - f_preload) / f_preload).abs();
    assert!(force_err < 0.01, "bolt axial force rel_err={force_err:.6e}");

    // Case 2: External service load below vs above separation threshold F_sep = F_p * (1 + k_b / k_f).
    let f_sep = f_preload * (1.0 + k_bolt / k_flange);
    let f_below = 0.5 * f_sep;
    let loads_below: Vec<NodalLoad> = flange_top
        .iter()
        .map(|&n| NodalLoad {
            node: n,
            force_n: [0.0, 0.0, f_below / 4.0],
        })
        .collect();
    let res_below = solve_bolt_preload_static::<CpuRuntime>(
        &client,
        &mesh,
        &mat,
        &bcs,
        std::slice::from_ref(&bolt_spec),
        &loads_below,
        &[],
        &[],
        &cfg,
        DType::F64,
    )?;
    let uz_below: f64 = flange_top
        .iter()
        .map(|&n| res_below.service_step.displacements_mm[n][2])
        .sum::<f64>()
        / 4.0;
    assert!(
        uz_below < 0.0,
        "flange must remain compressed below F_sep, got uz={uz_below:.6e}"
    );

    let f_above = 1.2 * f_sep;
    let loads_above: Vec<NodalLoad> = flange_top
        .iter()
        .map(|&n| NodalLoad {
            node: n,
            force_n: [0.0, 0.0, f_above / 4.0],
        })
        .collect();
    let res_above = solve_bolt_preload_static::<CpuRuntime>(
        &client,
        &mesh,
        &mat,
        &bcs,
        &[bolt_spec],
        &loads_above,
        &[],
        &[],
        &cfg,
        DType::F64,
    )?;
    let uz_above: f64 = flange_top
        .iter()
        .map(|&n| res_above.service_step.displacements_mm[n][2])
        .sum::<f64>()
        / 4.0;
    assert!(
        uz_above > 0.0,
        "flange must cross zero compression above F_sep, got uz={uz_above:.6e}"
    );

    Ok(())
}

#[test]
fn beam3d_cantilever_exact_deflection() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    let l = 1000.0;
    let e = 210_000.0;
    let g = 80_769.230_769_230_77;
    let area = 400.0;
    let iy = 13_333.333_333_333_334;
    let iz = 26_666.666_666_666_668;
    let j = 22_000.0;
    let p_y = 500.0;
    let p_z = -800.0;

    let n_seg = 4usize;
    let nodes: Vec<[f64; 3]> = (0..=n_seg)
        .map(|i| [l * (i as f64) / (n_seg as f64), 0.0, 0.0])
        .collect();
    let beams: Vec<Beam3dElement> = (0..n_seg)
        .map(|i| Beam3dElement {
            nodes: [i, i + 1],
            youngs_modulus_mpa: e,
            shear_modulus_mpa: g,
            area_mm2: area,
            iy_mm4: iy,
            iz_mm4: iz,
            j_mm4: j,
            ref_up: [0.0, 0.0, 1.0],
        })
        .collect();

    let mut fixed = BTreeSet::new();
    fixed.insert(0usize);
    let bcs = vec![DirichletBc6 {
        nodes: fixed,
        fix_dofs: [true; 6],
        prescribed: [0.0; 6],
    }];
    let loads = vec![NodalLoad6 {
        node: n_seg,
        load: [0.0, p_y, p_z, 0.0, 0.0, 0.0],
    }];

    let res = solve_beam_shell_static::<CpuRuntime>(
        &client,
        &nodes,
        &beams,
        &[],
        &bcs,
        &loads,
        &[],
        DType::F64,
    )?;

    let tip = res.displacements[n_seg];
    let exact_uy = p_y * l.powi(3) / (3.0 * e * iz);
    let exact_uz = p_z * l.powi(3) / (3.0 * e * iy);
    let err_y = ((tip[1] - exact_uy) / exact_uy).abs();
    let err_z = ((tip[2] - exact_uz) / exact_uz).abs();
    assert!(
        err_y < 1e-6,
        "cantilever Y deflection rel_err={err_y:.3e} (got {}, exact {exact_uy})",
        tip[1]
    );
    assert!(
        err_z < 1e-6,
        "cantilever Z deflection rel_err={err_z:.3e} (got {}, exact {exact_uz})",
        tip[2]
    );

    Ok(())
}

/// Covers shear moduli below E/3 (timber-like), which the solver must accept.
#[test]
fn beam3d_torsion_low_shear_modulus_timber() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    let l = 2000.0;
    let e = 11_000.0;
    let g = 700.0;
    let area = 20_000.0;
    let iy = 6.0e7;
    let iz = 6.0e7;
    let j = 2.0e6;
    let torque = 1.0e6;

    let n_seg = 4usize;
    let nodes: Vec<[f64; 3]> = (0..=n_seg)
        .map(|i| [l * (i as f64) / (n_seg as f64), 0.0, 0.0])
        .collect();
    let beams: Vec<Beam3dElement> = (0..n_seg)
        .map(|i| Beam3dElement {
            nodes: [i, i + 1],
            youngs_modulus_mpa: e,
            shear_modulus_mpa: g,
            area_mm2: area,
            iy_mm4: iy,
            iz_mm4: iz,
            j_mm4: j,
            ref_up: [0.0, 0.0, 1.0],
        })
        .collect();

    let mut fixed = BTreeSet::new();
    fixed.insert(0usize);
    let bcs = vec![DirichletBc6 {
        nodes: fixed,
        fix_dofs: [true; 6],
        prescribed: [0.0; 6],
    }];
    let loads = vec![NodalLoad6 {
        node: n_seg,
        load: [0.0, 0.0, 0.0, torque, 0.0, 0.0],
    }];

    let res = solve_beam_shell_static::<CpuRuntime>(
        &client,
        &nodes,
        &beams,
        &[],
        &bcs,
        &loads,
        &[],
        DType::F64,
    )?;

    let tip = res.displacements[n_seg];
    let exact_twist = torque * l / (g * j);
    let err = ((tip[3] - exact_twist) / exact_twist).abs();
    assert!(
        err < 1e-9,
        "torsion twist rel_err={err:.3e} (got {}, exact {exact_twist})",
        tip[3]
    );
    for (axis, u) in tip[..3].iter().enumerate() {
        assert!(
            u.abs() < 1e-12,
            "tip translation[{axis}] must vanish under pure torque, got {u:.3e}"
        );
    }

    Ok(())
}

#[test]
fn shell_tri3_simply_supported_square_plate_navier() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    let a = 100.0;
    let t = 1.0;
    let e = 210_000.0;
    let nu = 0.3;
    let q = 0.01; // MPa
    let n = 10usize; // 10x10 grid -> 200 DKT triangles

    let mut nodes = Vec::with_capacity((n + 1) * (n + 1));
    for iy in 0..=n {
        for ix in 0..=n {
            nodes.push([
                a * (ix as f64) / (n as f64),
                a * (iy as f64) / (n as f64),
                0.0,
            ]);
        }
    }
    let idx = |ix: usize, iy: usize| iy * (n + 1) + ix;

    let mut shells = Vec::with_capacity(2 * n * n);
    let mut pressures = Vec::with_capacity(2 * n * n);
    for iy in 0..n {
        for ix in 0..n {
            let n00 = idx(ix, iy);
            let n10 = idx(ix + 1, iy);
            let n11 = idx(ix + 1, iy + 1);
            let n01 = idx(ix, iy + 1);
            // Alternate diagonals for symmetric response.
            let tris = if (ix + iy) % 2 == 0 {
                [[n00, n10, n11], [n00, n11, n01]]
            } else {
                [[n00, n10, n01], [n10, n11, n01]]
            };
            for tri in tris {
                let s_idx = shells.len();
                shells.push(ShellTri3Element {
                    nodes: tri,
                    thickness_mm: t,
                    youngs_modulus_mpa: e,
                    poisson_ratio: nu,
                });
                pressures.push(ShellPressureLoad {
                    shell_index: s_idx,
                    pressure_mpa: q,
                });
            }
        }
    }

    let mut edge_nodes = BTreeSet::new();
    for i in 0..=n {
        edge_nodes.insert(idx(i, 0));
        edge_nodes.insert(idx(i, n));
        edge_nodes.insert(idx(0, i));
        edge_nodes.insert(idx(n, i));
    }
    let bcs = vec![DirichletBc6 {
        nodes: edge_nodes,
        // Soft simple support: fix u, v, w on boundary; rotations rx, ry remain free.
        fix_dofs: [true, true, true, false, false, true],
        prescribed: [0.0; 6],
    }];

    let res = solve_beam_shell_static::<CpuRuntime>(
        &client,
        &nodes,
        &[],
        &shells,
        &bcs,
        &[],
        &pressures,
        DType::F64,
    )?;

    // Exact Navier double-sine series for simply-supported square plate under uniform load q.
    let d_flex = e * t.powi(3) / (12.0 * (1.0 - nu * nu));
    let mut series = 0.0_f64;
    for m_k in 0..25 {
        let m = (2 * m_k + 1) as f64;
        for n_k in 0..25 {
            let nn = (2 * n_k + 1) as f64;
            let sign = if (m_k + n_k) % 2 == 0 { 1.0 } else { -1.0 };
            let denom = m * nn * (m * m + nn * nn).powi(2);
            series += sign / denom;
        }
    }
    let w_exact = (16.0 * q * a.powi(4)) / (PI.powi(6) * d_flex) * series;

    let center_node = idx(n / 2, n / 2);
    let w_fem = res.displacements[center_node][2];
    let rel_err = ((w_fem - w_exact) / w_exact).abs();
    assert!(
        rel_err < 0.02,
        "Navier plate center deflection rel_err={rel_err:.4e} (got {w_fem:.6e}, exact {w_exact:.6e})"
    );

    Ok(())
}

#[test]
fn elastoplastic_j2_uniaxial_bilinear_curve_exact() -> Result<(), Box<dyn std::error::Error>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    let l = 10.0;
    let w = 2.0;
    let e = 200_000.0;
    let nu = 0.3;
    let sigma_y = 250.0; // MPa
    let e_t = 20_000.0; // MPa (10% tangent modulus)
    let eps_y = sigma_y / e; // 0.00125
    let eps_target = 0.005; // 4x yield strain

    let mat = PlasticMaterial {
        elastic: IsotropicMaterial {
            youngs_modulus_mpa: e,
            poisson_ratio: nu,
            density_kg_m3: 7850.0,
            thermal_conductivity_w_mk: 50.0,
        },
        yield_stress_mpa: sigma_y,
        tangent_modulus_mpa: e_t,
    };

    let mesh = generate_tet_mesh_from_box([0.0, 0.0, 0.0], [l, w, w], 1, 1, 1, ElementOrder::Tet4)?;

    let mut x0 = BTreeSet::new();
    let mut x1 = BTreeSet::new();
    let mut y0 = BTreeSet::new();
    let mut z0 = BTreeSet::new();
    for (i, p) in mesh.nodes.iter().enumerate() {
        if p[0].abs() < 1e-9 {
            x0.insert(i);
        }
        if (p[0] - l).abs() < 1e-9 {
            x1.insert(i);
        }
        if p[1].abs() < 1e-9 {
            y0.insert(i);
        }
        if p[2].abs() < 1e-9 {
            z0.insert(i);
        }
    }

    // Symmetry planes on x=0, y=0, z=0 + prescribed axial stretch on x=L -> exact uniaxial stress!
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
        DirichletBc {
            nodes: x1,
            fix_xyz: [true, false, false],
            prescribed_mm: [eps_target * l, 0.0, 0.0],
        },
    ];

    let cfg = ElastoplasticConfig {
        num_load_steps: 10,
        max_nr_iterations: 20,
        tol: 1e-10,
    };

    let res = solve_tet_elastoplastic::<CpuRuntime>(
        &client,
        &mesh,
        &mat,
        &bcs,
        &[],
        &[],
        &cfg,
        DType::F64,
    )?;
    assert!(res.converged, "elastoplastic solve did not converge");

    let sigma_exact = sigma_y + e_t * (eps_target - eps_y);
    let alpha_exact = (eps_target - eps_y) * (1.0 - e_t / e);

    for (ei, &vm) in res.element_von_mises_mpa.iter().enumerate() {
        let s_err = ((vm - sigma_exact) / sigma_exact).abs();
        assert!(
            s_err < 1e-6,
            "elem {ei} von Mises rel_err={s_err:.3e} (got {vm:.6}, exact {sigma_exact:.6})"
        );
        let a_err = ((res.element_equivalent_plastic_strain[ei] - alpha_exact) / alpha_exact).abs();
        assert!(
            a_err < 1e-6,
            "elem {ei} plastic strain rel_err={a_err:.3e} (got {:.6e}, exact {alpha_exact:.6e})",
            res.element_equivalent_plastic_strain[ei]
        );
    }

    Ok(())
}
