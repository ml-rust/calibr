//! Generic `numr::Runtime` FEA studies: `Tet10Straight` static, `Tet10Straight` modal,
//! and multi-material bolted flange preload with contact separation detection.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{PI, TAU};
use std::time::Instant;

use cadr::brep::Surface;
use calibr::sim::{
    BoltPreloadResult, BoltPreloadSpec, ContactPairSpec, ContactSolverConfig, ContactStatus,
    DirichletBc, ElementOrder, ModalFeaResult, NodalLoad, ReactionEquilibriumReport,
    SparsePreconditioner, StaticFeaResult, StaticSolverConfig, SurfaceTraction, TetMesh,
    build_centrifugal_nodal_loads, build_torque_nodal_loads, check_boundary_conditions,
    compute_nodal_fos, compute_reaction_equilibrium, generate_tet_mesh_from_solid,
    solve_bolt_preload_static_multimaterial, solve_tet_modal, solve_tet_static_with_config,
};
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;
use serde::{Deserialize, Serialize};

use super::geometry::ImpellerEvalResult;
use super::params::{HousingParams, ImpellerParams, al_6061_t6, operating, steel_class_8_8};
use crate::error::BenchError;

/// Completed Load Case A (`Tet10Straight` linear static impeller analysis) with equilibrium checks.
#[derive(Debug, Clone)]
pub struct ImpellerStaticStudy {
    /// Conforming `Tet10Straight` finite-element mesh with preserved B-Rep face sets.
    pub mesh: TetMesh,
    /// Solved displacement, element/nodal Cauchy stress, and reaction result.
    pub result: StaticFeaResult,
    /// Global force and moment balance equilibrium check.
    pub equilibrium: ReactionEquilibriumReport,
    /// Per-node Von Mises equivalent stress in MPa extracted from `result.nodal_stress_mpa`.
    pub nodal_von_mises_mpa: Vec<f64>,
    /// Peak element Von Mises stress in the blade + root-fillet zone (`r > hub_od / 2`) in MPa.
    pub blade_root_peak_von_mises_mpa: f64,
    /// Minimum Factor of Safety relative to Al 6061-T6 yield (`276 MPa`).
    pub min_fos: f64,
    /// Maximum nodal displacement magnitude in millimeters.
    pub max_displacement_mm: f64,
    /// Pressure-side surface traction triangle count loaded at `0.35 MPa`.
    pub pressure_triangle_count: usize,
}

/// Completed Load Case B (`Tet10Straight` undamped natural vibration modal study).
#[derive(Debug, Clone)]
pub struct ImpellerModalStudy {
    /// Conforming `Tet10Straight` mesh shared with the static solve.
    pub mesh: TetMesh,
    /// Six lowest natural frequencies (Hz) and mass-normalized mode shapes.
    pub result: ModalFeaResult,
    /// Minimum relative frequency difference across adjacent cyclic mode doublets.
    pub min_doublet_rel_diff: f64,
}

/// Completed Load Case C (multi-material Al 6061-T6 flange + Class 8.8 steel bolt preload FEA).
#[derive(Debug, Clone)]
pub struct BoltedFlangePreloadStudy {
    /// Conforming multi-material `Tet4` mesh covering lower housing flange, upper cover flange, and 8 bolts.
    pub mesh: TetMesh,
    /// Per-element material assignment (`0` = Al 6061-T6, `1` = Class 8.8 Steel).
    pub element_material_ids: Vec<usize>,
    /// Two-step preload + service pressure contact solve output.
    pub result: BoltPreloadResult,
    /// Maximum normal contact gap (`mm`) across interface contact pairs at the O-ring radius (`r = 79 mm`).
    pub oring_max_gap_mm: f64,
    /// Total applied bolt clamping force in Newtons (`8 x 12 kN = 96 kN`).
    pub total_preload_n: f64,
    /// Net axial hydrostatic separation thrust (`0.60 MPa * pi * r_volute^2`) in Newtons.
    pub service_axial_thrust_n: f64,
    /// Per-node Von Mises equivalent stress in MPa from the Step 2 service solution.
    pub service_nodal_von_mises_mpa: Vec<f64>,
}

/// Compact summary metrics exported to reports for the FEA stages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaeSummaryMetrics {
    /// Step 1 global peak Von Mises stress (MPa).
    pub step1_max_von_mises_mpa: f64,
    /// Step 1 blade/root peak Von Mises stress (MPa).
    pub step1_blade_peak_mpa: f64,
    /// Step 3 global peak Von Mises stress (MPa) after `t 3.0 -> 3.8` & `R 1.5 -> 2.5`.
    pub step3_max_von_mises_mpa: f64,
    /// Step 3 blade/root peak Von Mises stress (MPa).
    pub step3_blade_peak_mpa: f64,
    /// Stress reduction ratio `step3 / step1`.
    pub stress_ratio_step3_over_step1: f64,
    /// Lowest natural vibration frequency `f1` (Hz).
    pub mode1_hz: f64,
    /// Relative cyclic mode doublet split.
    pub mode_doublet_rel_diff: f64,
    /// Residual flange clamping force under `0.60 MPa` internal pressure (N).
    pub residual_clamp_force_n: f64,
    /// Max gap at O-ring seal groove (mm).
    pub oring_gap_mm: f64,
}

/// Runs Load Case A on `imp_eval`: `Tet10Straight` static structural FEA at `12,000 RPM` centrifugal,
/// `0.35 MPa` blade normal hydraulic pressure, and `12.0 N*m` shaft torque.
pub fn run_impeller_static_fea<R>(
    params: &ImpellerParams,
    imp_eval: &ImpellerEvalResult,
    target_edge_mm: f64,
    client: &R::Client,
    dtype: DType,
) -> Result<ImpellerStaticStudy, BenchError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let al = al_6061_t6();
    let t_mesh = Instant::now();
    let mesh = generate_tet_mesh_from_solid(
        &imp_eval.body.solid.model,
        imp_eval.body.solid.solid,
        target_edge_mm,
        ElementOrder::Tet10Straight,
    )?;
    let n_nodes = mesh.nodes.len();
    let n_elems = mesh.elements.len();
    let n_dofs = n_nodes * 3;
    eprintln!(
        "[cae] generate_tet_mesh_from_solid(edge={target_edge_mm:.1}mm): nodes={n_nodes}, elems={n_elems}, dofs={n_dofs} in {} ms",
        t_mesh.elapsed().as_millis()
    );

    let t_loads = Instant::now();
    let bcs = build_impeller_bore_keyway_bcs(params, imp_eval, &mesh)?;
    check_boundary_conditions(n_nodes, &bcs)?;

    let mut loads = build_centrifugal_nodal_loads(
        &mesh,
        al.density_kg_m3,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        operating::OMEGA_RAD_S,
    )?;

    let r_hub_outer = 0.5 * params.hub_od_mm + 4.0;
    let torque_nodes: Vec<usize> = collect_blade_nodes(imp_eval, &mesh)
        .into_iter()
        .filter(|&ni| {
            let p = mesh.nodes[ni];
            p[0].hypot(p[1]) >= r_hub_outer
        })
        .collect();
    loads.extend(build_torque_nodal_loads(
        &mesh,
        &torque_nodes,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        -operating::SHAFT_TORQUE_NM,
    ));

    let tractions = build_blade_pressure_tractions(imp_eval, &mesh, operating::BLADE_PRESSURE_MPA);
    let pressure_triangle_count = tractions.len();
    if pressure_triangle_count == 0 {
        return Err(BenchError::AssertionFailed(
            "blade pressure traction matched 0 NURBS blade triangles".to_string(),
        ));
    }
    eprintln!(
        "[cae] BCs/centrifugal/torque/pressure ({pressure_triangle_count} tris) in {} ms",
        t_loads.elapsed().as_millis()
    );

    let solver_cfg = StaticSolverConfig {
        preconditioner: SparsePreconditioner::Jacobi,
        tolerance: 1e-8,
        max_iterations: 25_000,
        ..StaticSolverConfig::default()
    };
    eprintln!(
        "[cae] solve_tet_static_with_config(Jacobi, dofs={n_dofs}, nodes={n_nodes}, elems={n_elems}) starting..."
    );
    let t_solve = Instant::now();
    let result = solve_tet_static_with_config::<R>(
        &mesh,
        &al,
        &bcs,
        &loads,
        &tractions,
        &solver_cfg,
        client,
        dtype,
    )?;
    eprintln!(
        "[cae] solve_tet_static_with_config finished: peak_vm={:.2} MPa, max_disp={:.4} mm, res={:.2e} in {} ms",
        result.max_von_mises_mpa,
        result.max_displacement_mm,
        result.equilibrium_residual,
        t_solve.elapsed().as_millis()
    );

    let t_eq = Instant::now();
    let equilibrium = compute_reaction_equilibrium(
        &mesh,
        &al,
        &bcs,
        &loads,
        &tractions,
        &result,
        [0.0, 0.0, 0.0],
    )?;
    eprintln!(
        "[cae] compute_reaction_equilibrium: rel_dF={:.3e}, rel_dM={:.3e} in {} ms",
        equilibrium.relative_force_imbalance,
        equilibrium.relative_moment_imbalance,
        t_eq.elapsed().as_millis()
    );

    let (_fos_vec, min_fos) = compute_nodal_fos(&result, operating::AL_6061_T6_YIELD_MPA);
    let nodal_von_mises_mpa = nodal_von_mises(&result);

    let r_blade_inner = 0.5 * params.hub_od_mm;
    let mut blade_root_peak_von_mises_mpa = 0.0_f64;
    for (ei, elem) in mesh.elements.iter().enumerate() {
        let vm = result.element_von_mises_mpa.get(ei).copied().unwrap_or(0.0);
        let cx = 0.25
            * (mesh.nodes[elem[0]][0]
                + mesh.nodes[elem[1]][0]
                + mesh.nodes[elem[2]][0]
                + mesh.nodes[elem[3]][0]);
        let cy = 0.25
            * (mesh.nodes[elem[0]][1]
                + mesh.nodes[elem[1]][1]
                + mesh.nodes[elem[2]][1]
                + mesh.nodes[elem[3]][1]);
        if cx.hypot(cy) > r_blade_inner {
            blade_root_peak_von_mises_mpa = blade_root_peak_von_mises_mpa.max(vm);
        }
    }

    Ok(ImpellerStaticStudy {
        max_displacement_mm: result.max_displacement_mm,
        mesh,
        result,
        equilibrium,
        nodal_von_mises_mpa,
        blade_root_peak_von_mises_mpa,
        min_fos,
        pressure_triangle_count,
    })
}

/// Runs Load Case B on `imp_eval`: `Tet10Straight` undamped modal analysis for the lowest 6 modes.
pub fn run_impeller_modal_fea<R>(
    params: &ImpellerParams,
    imp_eval: &ImpellerEvalResult,
    mesh: TetMesh,
    client: &R::Client,
    dtype: DType,
) -> Result<ImpellerModalStudy, BenchError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let al = al_6061_t6();
    let n_nodes = mesh.nodes.len();
    let n_elems = mesh.elements.len();
    let n_dofs = n_nodes * 3;
    let bcs = build_impeller_bore_keyway_bcs(params, imp_eval, &mesh)?;
    check_boundary_conditions(n_nodes, &bcs)?;

    eprintln!(
        "[cae] solve_tet_modal(6 modes, nodes={n_nodes}, elems={n_elems}, dofs={n_dofs}) starting..."
    );
    let t_modal = Instant::now();
    let result = solve_tet_modal::<R>(&mesh, &al, &bcs, 6, client, dtype)?;
    let f1 = result.frequencies_hz.first().copied().unwrap_or(0.0);
    eprintln!(
        "[cae] solve_tet_modal finished: f1={f1:.1} Hz, modes={} in {} ms",
        result.frequencies_hz.len(),
        t_modal.elapsed().as_millis()
    );
    let mut min_doublet_rel_diff = f64::INFINITY;
    for pair in result.frequencies_hz.windows(2) {
        let f_lo = pair[0];
        let f_hi = pair[1];
        if f_lo > 1.0e-6 {
            let rel = (f_hi - f_lo) / f_lo;
            min_doublet_rel_diff = min_doublet_rel_diff.min(rel);
        }
    }

    Ok(ImpellerModalStudy {
        mesh,
        result,
        min_doublet_rel_diff,
    })
}

/// Runs Load Case C: multi-material Al 6061-T6 flanges + 8 × M8 Class 8.8 steel bolts with
/// `12 kN` preload each (`96 kN` clamp) opposing `0.60 MPa` internal volute pressure (`10.6 kN`).
pub fn run_bolted_flange_preload_fea<R>(
    housing: &HousingParams,
    client: &R::Client,
    dtype: DType,
) -> Result<BoltedFlangePreloadStudy, BenchError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let al = al_6061_t6();
    let steel = steel_class_8_8();
    let t_flange_mesh = Instant::now();
    let built = build_bolted_flange_mesh(housing)?;
    let n_nodes = built.mesh.nodes.len();
    let n_elems = built.mesh.elements.len();
    let n_dofs = n_nodes * 3;
    eprintln!(
        "[cae] bolted_flange_mesh: nodes={n_nodes}, elems={n_elems}, dofs={n_dofs}, contacts={} in {} ms",
        built.contact_pairs.len(),
        t_flange_mesh.elapsed().as_millis()
    );

    let mut service_loads = Vec::new();
    let r_volute = 0.5 * housing.volute_id_mm;
    let service_axial_thrust_n = operating::VOLUTE_PRESSURE_MPA * PI * r_volute * r_volute;
    if !built.cover_inner_top_nodes.is_empty() {
        let f_per_node = service_axial_thrust_n / (built.cover_inner_top_nodes.len() as f64);
        for &ni in &built.cover_inner_top_nodes {
            service_loads.push(NodalLoad {
                node: ni,
                force_n: [0.0, 0.0, f_per_node],
            });
        }
    }

    let contact_cfg = ContactSolverConfig {
        max_iterations: 60,
        gap_tol_mm: 1.0e-5,
        force_tol: 1.0e-5,
    };

    eprintln!(
        "[cae] solve_bolt_preload_static_multimaterial(dofs={n_dofs}, nodes={n_nodes}, elems={n_elems}) starting..."
    );
    let t_flange_solve = Instant::now();
    let result = solve_bolt_preload_static_multimaterial::<R>(
        client,
        &built.mesh,
        &[al, steel],
        &built.element_material_ids,
        &built.bcs,
        &built.bolts,
        &service_loads,
        &[],
        &built.contact_pairs,
        &contact_cfg,
        dtype,
    )?;
    eprintln!(
        "[cae] solve_bolt_preload_static_multimaterial finished: clamp={:.1} N, separated={} in {} ms",
        result.flange_clamping_force_n,
        result.flange_separated,
        t_flange_solve.elapsed().as_millis()
    );

    let mut oring_max_gap_mm = 0.0_f64;
    for &pair_idx in &built.oring_pair_indices {
        if let Some(pair_res) = result.contact_results.get(pair_idx) {
            let gap = match pair_res.status {
                ContactStatus::Separated => pair_res.final_gap_mm.max(0.0),
                ContactStatus::Stick | ContactStatus::Slip => pair_res.final_gap_mm.max(0.0),
            };
            oring_max_gap_mm = oring_max_gap_mm.max(gap);
        }
    }

    let service_nodal_von_mises_mpa = nodal_von_mises(&result.service_step);
    let total_preload_n = (housing.bolt_count as f64) * operating::BOLT_PRELOAD_N;

    Ok(BoltedFlangePreloadStudy {
        mesh: built.mesh,
        element_material_ids: built.element_material_ids,
        result,
        oring_max_gap_mm,
        total_preload_n,
        service_axial_thrust_n,
        service_nodal_von_mises_mpa,
    })
}

fn build_impeller_bore_keyway_bcs(
    params: &ImpellerParams,
    imp_eval: &ImpellerEvalResult,
    mesh: &TetMesh,
) -> Result<Vec<DirichletBc>, BenchError> {
    let r_bore = 0.5 * params.hub_bore_mm;
    let half_kw = 0.5 * params.keyway_w_mm;
    let max_kw_x = r_bore + params.keyway_d_mm;
    let mut fixed = BTreeSet::new();

    for (&fid, nodes) in &mesh.boundary_face_nodes {
        let Some(face) = imp_eval.body.solid.model.faces.get(fid) else {
            continue;
        };
        match &face.surface {
            Surface::Cylinder { radius, axis, .. }
                if (radius - r_bore).abs() < 0.3 && axis[2].abs() > 0.9 =>
            {
                fixed.extend(nodes.iter().copied());
            }
            Surface::Plane { origin, normal, .. }
                if normal[2].abs() < 0.2
                    && origin[1].abs() <= half_kw + 0.3
                    && origin[0] >= r_bore - 1.5
                    && origin[0] <= max_kw_x + 0.3 =>
            {
                fixed.extend(nodes.iter().copied());
            }
            _ => {}
        }
    }

    if fixed.is_empty() {
        for (ni, &p) in mesh.nodes.iter().enumerate() {
            let r = p[0].hypot(p[1]);
            let in_bore =
                (r - r_bore).abs() < 0.25 && p[2] >= -0.05 && p[2] <= params.hub_len_mm + 0.05;
            let in_keyway =
                p[1].abs() <= half_kw + 0.2 && p[0] >= r_bore - 0.5 && p[0] <= max_kw_x + 0.2;
            if in_bore || in_keyway {
                fixed.insert(ni);
            }
        }
    }

    if fixed.is_empty() {
        return Err(BenchError::AssertionFailed(
            "failed to match impeller shaft bore / keyway boundary nodes".to_string(),
        ));
    }

    Ok(vec![DirichletBc {
        nodes: fixed,
        fix_xyz: [true, true, true],
        prescribed_mm: [0.0, 0.0, 0.0],
    }])
}

fn collect_blade_nodes(imp_eval: &ImpellerEvalResult, mesh: &TetMesh) -> BTreeSet<usize> {
    let mut out = BTreeSet::new();
    for &fid in &imp_eval.blade_face_ids {
        if let Some(nodes) = mesh.boundary_face_nodes.get(&fid) {
            out.extend(nodes.iter().copied());
        }
    }
    out
}

fn build_blade_pressure_tractions(
    imp_eval: &ImpellerEvalResult,
    mesh: &TetMesh,
    pressure_mpa: f64,
) -> Vec<SurfaceTraction> {
    let blade_nodes = collect_blade_nodes(imp_eval, mesh);
    if blade_nodes.is_empty() {
        return Vec::new();
    }

    let mut boundary_tris: BTreeMap<[usize; 3], (usize, [usize; 3], usize)> = BTreeMap::new();
    for elem in &mesh.elements {
        let tet_corners = [
            ([elem[0], elem[1], elem[2]], elem[3]),
            ([elem[0], elem[1], elem[3]], elem[2]),
            ([elem[1], elem[2], elem[3]], elem[0]),
            ([elem[2], elem[0], elem[3]], elem[1]),
        ];
        for (tri, opp) in tet_corners {
            let mut key = tri;
            key.sort_unstable();
            boundary_tris
                .entry(key)
                .and_modify(|entry| entry.0 += 1)
                .or_insert((1, tri, opp));
        }
    }

    let mut tractions = Vec::new();
    for (_key, (count, tri, opp)) in boundary_tris {
        if count != 1 {
            continue;
        }
        if !tri.iter().all(|ni| blade_nodes.contains(ni)) {
            continue;
        }
        let p0 = mesh.nodes[tri[0]];
        let p1 = mesh.nodes[tri[1]];
        let p2 = mesh.nodes[tri[2]];
        let p_opp = mesh.nodes[opp];

        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let mut n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let n_len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if n_len <= 1.0e-12 {
            continue;
        }
        let c = [
            (p0[0] + p1[0] + p2[0]) / 3.0,
            (p0[1] + p1[1] + p2[1]) / 3.0,
            (p0[2] + p1[2] + p2[2]) / 3.0,
        ];
        let inward = [p_opp[0] - c[0], p_opp[1] - c[1], p_opp[2] - c[2]];
        if n[0] * inward[0] + n[1] * inward[1] + n[2] * inward[2] > 0.0 {
            n = [-n[0] / n_len, -n[1] / n_len, -n[2] / n_len];
        } else {
            n = [n[0] / n_len, n[1] / n_len, n[2] / n_len];
        }

        // Select blade pressure side (+theta facing fluid drive) via tangent projection.
        let r = c[0].hypot(c[1]);
        if r <= 1.0e-6 {
            continue;
        }
        let n_theta = (-c[1] * n[0] + c[0] * n[1]) / r;
        if n_theta > 0.15 {
            tractions.push(SurfaceTraction {
                triangles: vec![tri],
                traction_mpa: [
                    -pressure_mpa * n[0],
                    -pressure_mpa * n[1],
                    -pressure_mpa * n[2],
                ],
            });
        }
    }
    tractions
}

struct BuiltFlangeMesh {
    mesh: TetMesh,
    element_material_ids: Vec<usize>,
    bcs: Vec<DirichletBc>,
    bolts: Vec<BoltPreloadSpec>,
    contact_pairs: Vec<ContactPairSpec>,
    oring_pair_indices: Vec<usize>,
    cover_inner_top_nodes: Vec<usize>,
}

fn build_bolted_flange_mesh(housing: &HousingParams) -> Result<BuiltFlangeMesh, BenchError> {
    let n_ang = 32_usize;
    let r_in = 0.5 * housing.volute_id_mm;
    let r_oring = 0.5 * housing.oring_od_mm;
    let r_bolt_in = 0.5 * housing.bolt_bcd_mm - 3.0;
    let r_bolt_out = 0.5 * housing.bolt_bcd_mm + 3.0;
    let r_out = 0.5 * housing.flange_od_mm;
    let radii = [r_in, r_oring, r_bolt_in, r_bolt_out, r_out];
    let n_r = radii.len();

    let h_t = housing.flange_t_mm;
    let dtheta = TAU / (n_ang as f64);

    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut push_ring_layer = |z: f64| -> Vec<Vec<usize>> {
        let mut grid = vec![vec![0_usize; n_ang]; n_r];
        for (ir, row) in grid.iter_mut().enumerate() {
            for (ia, slot) in row.iter_mut().enumerate().take(n_ang) {
                let ang = (ia as f64 - 0.5) * dtheta;
                let (sa, ca) = ang.sin_cos();
                let idx = nodes.len();
                nodes.push([radii[ir] * ca, radii[ir] * sa, z]);
                *slot = idx;
            }
        }
        grid
    };

    let h_bot = push_ring_layer(0.0);
    let h_top = push_ring_layer(h_t);
    let c_bot = push_ring_layer(h_t);
    let c_top = push_ring_layer(2.0 * h_t);

    // Bolt stations lie in radial ring ir = 2 (r_bolt_in .. r_bolt_out) at angular sectors ia = 0, 4, 8, ...
    let is_bolt_cell = |ir: usize, ia: usize| -> Option<usize> {
        let step = n_ang / housing.bolt_count.max(1);
        if ir == 2 && step > 0 && ia.is_multiple_of(step) {
            Some(ia / step)
        } else {
            None
        }
    };

    let mut elements: Vec<Vec<usize>> = Vec::new();
    let mut element_material_ids: Vec<usize> = Vec::new();

    // Lower Al housing flange (z in [0, h_t]), skipping the 8 bolt shank cells.
    for ir in 0..(n_r - 1) {
        for ia in 0..n_ang {
            if is_bolt_cell(ir, ia).is_some() {
                continue;
            }
            let ia_n = (ia + 1) % n_ang;
            let hex = [
                h_bot[ir][ia],
                h_bot[ir + 1][ia],
                h_bot[ir][ia_n],
                h_bot[ir + 1][ia_n],
                h_top[ir][ia],
                h_top[ir + 1][ia],
                h_top[ir][ia_n],
                h_top[ir + 1][ia_n],
            ];
            push_kuhn_hex_as_6_tet4(&nodes, hex, 0, &mut elements, &mut element_material_ids);
        }
    }

    // Upper Al cover flange (z in [h_t, 2*h_t]), skipping the 8 bolt shank cells.
    for ir in 0..(n_r - 1) {
        for ia in 0..n_ang {
            if is_bolt_cell(ir, ia).is_some() {
                continue;
            }
            let ia_n = (ia + 1) % n_ang;
            let hex = [
                c_bot[ir][ia],
                c_bot[ir + 1][ia],
                c_bot[ir][ia_n],
                c_bot[ir + 1][ia_n],
                c_top[ir][ia],
                c_top[ir + 1][ia],
                c_top[ir][ia_n],
                c_top[ir + 1][ia_n],
            ];
            push_kuhn_hex_as_6_tet4(&nodes, hex, 0, &mut elements, &mut element_material_ids);
        }
    }

    // Steel Class 8.8 bolt shanks (mat = 1) anchored to housing at z=0 and cover head at z=2*h_t, split at z=h_t.
    let mut bolts = Vec::with_capacity(housing.bolt_count);
    for b_idx in 0..housing.bolt_count {
        let step = n_ang / housing.bolt_count;
        let ia = b_idx * step;
        let ia_n = (ia + 1) % n_ang;
        let ir = 2_usize;

        let lo_pts = [
            nodes[h_bot[ir][ia]],
            nodes[h_bot[ir + 1][ia]],
            nodes[h_bot[ir][ia_n]],
            nodes[h_bot[ir + 1][ia_n]],
        ];
        let mut lo_split = [0_usize; 4];
        let mut up_split = [0_usize; 4];
        for (slot, p) in lo_pts.iter().enumerate() {
            lo_split[slot] = nodes.len();
            nodes.push([p[0], p[1], h_t]);
            up_split[slot] = nodes.len();
            nodes.push([p[0], p[1], h_t]);
        }

        let hex_lo = [
            h_bot[ir][ia],
            h_bot[ir + 1][ia],
            h_bot[ir][ia_n],
            h_bot[ir + 1][ia_n],
            lo_split[0],
            lo_split[1],
            lo_split[2],
            lo_split[3],
        ];
        push_kuhn_hex_as_6_tet4(&nodes, hex_lo, 1, &mut elements, &mut element_material_ids);

        let hex_up = [
            up_split[0],
            up_split[1],
            up_split[2],
            up_split[3],
            c_top[ir][ia],
            c_top[ir + 1][ia],
            c_top[ir][ia_n],
            c_top[ir + 1][ia_n],
        ];
        push_kuhn_hex_as_6_tet4(&nodes, hex_up, 1, &mut elements, &mut element_material_ids);

        bolts.push(BoltPreloadSpec {
            pretension_force_n: operating::BOLT_PRELOAD_N,
            bolt_axis: [0.0, 0.0, 1.0],
            split_node_pairs: vec![
                (up_split[0], lo_split[0]),
                (up_split[1], lo_split[1]),
                (up_split[2], lo_split[2]),
                (up_split[3], lo_split[3]),
            ],
            lock_stiffness_n_per_mm: 5.0e6,
        });
    }

    let mesh = TetMesh {
        nodes,
        elements,
        order: ElementOrder::Tet4,
        boundary_face_nodes: BTreeMap::new(),
        boundary_face_tris: BTreeMap::new(),
        boundary_edge_nodes: BTreeMap::new(),
        boundary_edge_segs: BTreeMap::new(),
        vertex_nodes: BTreeMap::new(),
        named_sets: BTreeMap::new(),
    };
    let qr = mesh.quality_report();
    if !qr.is_valid {
        return Err(BenchError::AssertionFailed(format!(
            "bolted flange mesh invalid: inverted={}, min_vol={:.3e}",
            qr.inverted_elements, qr.min_volume_mm3
        )));
    }

    // Clamp lower housing flange bottom face z = 0.0.
    let mut fixed_nodes = BTreeSet::new();
    for row in &h_bot {
        fixed_nodes.extend(row.iter().copied());
    }
    let bcs = vec![DirichletBc {
        nodes: fixed_nodes,
        fix_xyz: [true, true, true],
        prescribed_mm: [0.0, 0.0, 0.0],
    }];

    // Node-to-face flange contact pairs at z = h_t across inner & O-ring & outer rings.
    let mut contact_pairs = Vec::new();
    let mut oring_pair_indices = Vec::new();
    for ir in [0_usize, 1_usize, 3_usize, 4_usize] {
        let master_ir = if ir < n_r - 1 { ir } else { n_r - 2 };
        let r_prev = if ir > 0 { radii[ir - 1] } else { radii[0] };
        let r_next = if ir + 1 < n_r {
            radii[ir + 1]
        } else {
            radii[ir]
        };
        let dr_eff = 0.5 * (r_next - r_prev).max(2.0);
        let trib_area = radii[ir] * dtheta * dr_eff;

        for ia in 0..n_ang {
            let ia_n = (ia + 1) % n_ang;
            let slave_node = c_bot[ir][ia];
            // Winding (+dr x +dtheta = +Z) points outward from Housing toward Cover slave node.
            let m0 = h_top[master_ir][ia];
            let m1 = h_top[master_ir + 1][ia];
            let m2 = h_top[master_ir][ia_n];
            let idx = contact_pairs.len();
            contact_pairs.push(ContactPairSpec {
                slave_node,
                master_face: [m0, m1, m2],
                normal_stiffness_n_per_mm: 2.0e6,
                friction_coeff: 0.15,
                contact_area_mm2: trib_area,
            });
            if ir == 1 {
                oring_pair_indices.push(idx);
            }
        }
    }

    let cover_inner_top_nodes = c_top[0].clone();

    Ok(BuiltFlangeMesh {
        mesh,
        element_material_ids,
        bcs,
        bolts,
        contact_pairs,
        oring_pair_indices,
        cover_inner_top_nodes,
    })
}

fn push_kuhn_hex_as_6_tet4(
    nodes: &[[f64; 3]],
    h: [usize; 8],
    mat_id: usize,
    elements: &mut Vec<Vec<usize>>,
    element_material_ids: &mut Vec<usize>,
) {
    let tets = [
        [h[0], h[1], h[3], h[7]],
        [h[0], h[1], h[7], h[5]],
        [h[0], h[2], h[7], h[3]],
        [h[0], h[2], h[6], h[7]],
        [h[0], h[4], h[5], h[7]],
        [h[0], h[4], h[7], h[6]],
    ];
    for mut t in tets {
        let p0 = nodes[t[0]];
        let p1 = nodes[t[1]];
        let p2 = nodes[t[2]];
        let p3 = nodes[t[3]];
        let a = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let b = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let c = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];
        let det = a[0] * (b[1] * c[2] - b[2] * c[1])
            + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0]);
        if det < 0.0 {
            t.swap(2, 3);
        }
        elements.push(t.to_vec());
        element_material_ids.push(mat_id);
    }
}

/// Computes per-node equivalent Von Mises stress (MPa) from `StaticFeaResult::nodal_stress_mpa`.
#[must_use]
pub fn nodal_von_mises(result: &StaticFeaResult) -> Vec<f64> {
    result
        .nodal_stress_mpa
        .iter()
        .map(|&[sxx, syy, szz, sxy, syz, sxz]| {
            let vm_sq = 0.5 * ((sxx - syy).powi(2) + (syy - szz).powi(2) + (szz - sxx).powi(2))
                + 3.0 * (sxy * sxy + syz * syz + sxz * sxz);
            vm_sq.max(0.0).sqrt()
        })
        .collect()
}

/// Maps nodal FEA scalar values (`mesh.nodes`) onto arbitrary surface vertices by nearest-node lookup.
#[must_use]
pub fn map_tet_scalars_to_surface(
    mesh: &TetMesh,
    nodal_scalars: &[f64],
    surface_positions: &[[f64; 3]],
) -> Vec<f32> {
    if mesh.nodes.is_empty() || nodal_scalars.is_empty() {
        return vec![0.0_f32; surface_positions.len()];
    }
    let n = mesh.nodes.len().min(nodal_scalars.len());
    surface_positions
        .iter()
        .map(|&sp| {
            let mut best_d2 = f64::INFINITY;
            let mut best_val = 0.0_f64;
            for idx in 0..n {
                let mp = mesh.nodes[idx];
                let dx = sp[0] - mp[0];
                let dy = sp[1] - mp[1];
                let dz = sp[2] - mp[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_val = nodal_scalars[idx];
                }
            }
            best_val as f32
        })
        .collect()
}
