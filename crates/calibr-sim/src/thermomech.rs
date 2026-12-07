//! Coupled steady-state thermo-mechanical finite-element analysis with convective (Robin)
//! thermal boundary conditions, exact Gauss-point thermal eigenstrain load assembly, and
//! mechanical stress recovery `sigma = D (eps - eps_th)`.

use std::collections::BTreeMap;

use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;
use serde::{Deserialize, Serialize};

use crate::error::{CsrBuilder, CsrMatrix, SimError, check_float_dtype, cross3, dot3, norm3, sub3};
use crate::fea::{
    DirichletBc, FixedTemperatureBc, IsotropicMaterial, NodalLoad, SurfaceHeatFlux,
    SurfaceTraction, W_M2_TO_W_MM2, W_MK_TO_W_MMK, assemble_structural_loads,
    assemble_tet_stiffness, assemble_thermal_fluxes, b_matrix_at_grads,
    check_geometric_rigid_body_modes, collect_dirichlet_maps, finalize_nodal_stress_average,
    gather_elem_u, min_max_slice, partition_structural_dofs, solve_partitioned_static,
    tet4_linear_grads, validate_mesh_for_fea, von_mises_stress,
};
use crate::mesher::{ElementOrder, TetMesh, sorted_edge_key, tet_gauss4, tet10_eval_jacobian};

/// Thermal expansion specification for coupled thermo-mechanical FEA.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThermalMechanicalSpec {
    /// Isotropic linear coefficient of thermal expansion `alpha` in `1/K`.
    pub cte_per_k: f64,
    /// Stress-free reference temperature `T_ref` in degrees Celsius.
    pub ref_temp_c: f64,
}

impl ThermalMechanicalSpec {
    /// Checks finiteness of thermal expansion parameters.
    pub fn validate(&self) -> Result<(), SimError> {
        if !self.cte_per_k.is_finite() {
            return Err(SimError::InvalidParameter(format!(
                "cte_per_k must be finite, got {}",
                self.cte_per_k
            )));
        }
        if !self.ref_temp_c.is_finite() {
            return Err(SimError::InvalidParameter(format!(
                "ref_temp_c must be finite, got {}",
                self.ref_temp_c
            )));
        }
        Ok(())
    }
}

/// Convective (Robin) surface heat transfer boundary condition `q_n = h (T_ambient - T)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConvectionBc {
    /// Corner triangles `[n0, n1, n2]` on the convecting boundary (`Tet10` midsides resolved automatically).
    pub triangles: Vec<[usize; 3]>,
    /// Convective film coefficient `h` in `W/(m^2*K)` (`>= 0`).
    pub h_w_m2k: f64,
    /// Ambient fluid temperature `T_ambient` in degrees Celsius.
    pub t_ambient_c: f64,
}

/// Outputs of steady-state coupled thermo-mechanical FEA.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermoMechanicalResult {
    /// Nodal steady-state temperatures in degrees Celsius.
    pub temperatures_c: Vec<f64>,
    /// Minimum nodal temperature in degrees Celsius.
    pub min_temp_c: f64,
    /// Maximum nodal temperature in degrees Celsius.
    pub max_temp_c: f64,
    /// Nodal displacements `[ux, uy, uz]` in millimeters.
    pub displacements_mm: Vec<[f64; 3]>,
    /// Maximum Euclidean nodal displacement magnitude in millimeters.
    pub max_displacement_mm: f64,
    /// Representative element thermal eigenstrain `[eps_th, eps_th, eps_th, 0, 0, 0]`.
    pub element_thermal_strain: Vec<[f64; 6]>,
    /// Representative element mechanical Cauchy stress `sigma = D (eps - eps_th)` in MPa.
    pub element_mechanical_stress_mpa: Vec<[f64; 6]>,
    /// Representative element Von Mises mechanical stress in MPa.
    pub element_von_mises_mpa: Vec<f64>,
    /// Extrapolated and averaged nodal mechanical Cauchy stress in MPa.
    pub nodal_stress_mpa: Vec<[f64; 6]>,
    /// Maximum element Von Mises mechanical stress in MPa.
    pub max_von_mises_mpa: f64,
    /// Global free-DOF structural equilibrium residual Euclidean norm `||K_ff u_f - rhs||_2`.
    pub equilibrium_residual: f64,
}

/// Solves weakly coupled steady-state thermo-mechanical FEA on a `Tet4` or `Tet10` mesh:
/// 1. Solves steady-state thermal conduction with prescribed temperatures, heat fluxes, and
///    optional convective (Robin) boundary conditions.
/// 2. Interpolates `T - T_ref` at element Gauss points and assembles the exact thermal
///    eigenstrain load vector `f_th = int B^T D alpha (T - T_ref) m dV`.
/// 3. Solves structural equilibrium `K u = f_mech + f_th` and recovers mechanical stress
///    `sigma = D (eps - eps_th)`.
#[allow(clippy::too_many_arguments)]
pub fn solve_tet_thermomechanical<R>(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    spec: &ThermalMechanicalSpec,
    fixed_temps: &[FixedTemperatureBc],
    heat_fluxes: &[SurfaceHeatFlux],
    convections: &[ConvectionBc],
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    client: &R::Client,
    dtype: DType,
) -> Result<ThermoMechanicalResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_float_dtype::<R>(dtype)?;
    validate_mesh_for_fea(mesh)?;
    spec.validate()?;
    let d_mat = material.elasticity_matrix()?;
    if material.thermal_conductivity_w_mk <= 0.0 {
        return Err(SimError::InvalidParameter(
            "thermo-mechanical analysis requires positive thermal_conductivity_w_mk".to_string(),
        ));
    }
    check_geometric_rigid_body_modes(mesh, bcs)?;

    // 1. Solve steady-state thermal conduction with optional Robin convection BCs.
    let temperatures_c = solve_thermal_with_convection::<R>(
        mesh,
        material.thermal_conductivity_w_mk,
        fixed_temps,
        heat_fluxes,
        convections,
        client,
        dtype,
    )?;
    let (min_temp_c, max_temp_c) = min_max_slice(&temperatures_c);

    // 2. Assemble structural stiffness, mechanical loads, and thermal eigenstrain load vector.
    let n_nodes = mesh.nodes.len();
    let n_dof = n_nodes * 3;
    let k_global = assemble_tet_stiffness(mesh, &d_mat, None)?;
    let mut f_global = assemble_structural_loads(mesh, loads, tractions)?;
    let f_thermal = assemble_thermal_eigenstrain_loads(mesh, &d_mat, &temperatures_c, spec)?;
    for (fg, &ft) in f_global.iter_mut().zip(f_thermal.iter()) {
        *fg += ft;
    }

    // 3. Solve structural equilibrium K u = f_mech + f_th.
    let (fixed_mask, prescribed_vals) = collect_dirichlet_maps(n_nodes, bcs)?;
    let (free_dofs, cons_dofs, u_c) = partition_structural_dofs(&fixed_mask, &prescribed_vals);
    let (full_u, equilibrium_residual) = solve_partitioned_static::<R>(
        client, &k_global, &f_global, &free_dofs, &cons_dofs, &u_c, n_dof, dtype,
    )?;

    let mut displacements_mm = Vec::with_capacity(n_nodes);
    let mut max_displacement_mm = 0.0_f64;
    for ni in 0..n_nodes {
        let disp = [full_u[3 * ni], full_u[3 * ni + 1], full_u[3 * ni + 2]];
        max_displacement_mm = max_displacement_mm.max(norm3(disp));
        displacements_mm.push(disp);
    }

    // 4. Recover thermal strain and mechanical stress sigma = D (eps - eps_th).
    let (
        element_thermal_strain,
        element_mechanical_stress_mpa,
        element_von_mises_mpa,
        nodal_stress_mpa,
    ) = recover_thermomechanical_stresses(mesh, &d_mat, &full_u, &temperatures_c, spec)?;
    let max_von_mises_mpa = element_von_mises_mpa
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);

    Ok(ThermoMechanicalResult {
        temperatures_c,
        min_temp_c,
        max_temp_c,
        displacements_mm,
        max_displacement_mm,
        element_thermal_strain,
        element_mechanical_stress_mpa,
        element_von_mises_mpa,
        nodal_stress_mpa,
        max_von_mises_mpa,
        equilibrium_residual,
    })
}

fn solve_thermal_with_convection<R>(
    mesh: &TetMesh,
    k_w_mk: f64,
    fixed_temps: &[FixedTemperatureBc],
    heat_fluxes: &[SurfaceHeatFlux],
    convections: &[ConvectionBc],
    client: &R::Client,
    dtype: DType,
) -> Result<Vec<f64>, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let n_nodes = mesh.nodes.len();
    let mut is_fixed = vec![false; n_nodes];
    let mut t_prescribed = vec![0.0_f64; n_nodes];
    for bc in fixed_temps {
        if !bc.temperature_c.is_finite() {
            return Err(SimError::InvalidParameter(format!(
                "non-finite prescribed temperature {}",
                bc.temperature_c
            )));
        }
        for &ni in &bc.nodes {
            if ni >= n_nodes {
                return Err(SimError::InvalidParameter(format!(
                    "FixedTemperatureBc references node {ni} >= {n_nodes}"
                )));
            }
            is_fixed[ni] = true;
            t_prescribed[ni] = bc.temperature_c;
        }
    }

    let mut has_positive_convection = false;
    for conv in convections {
        if !conv.h_w_m2k.is_finite() || conv.h_w_m2k < 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "ConvectionBc h_w_m2k must be finite and >= 0, got {}",
                conv.h_w_m2k
            )));
        }
        if !conv.t_ambient_c.is_finite() {
            return Err(SimError::InvalidParameter(format!(
                "ConvectionBc t_ambient_c must be finite, got {}",
                conv.t_ambient_c
            )));
        }
        for &tri in &conv.triangles {
            if tri.iter().any(|&n| n >= n_nodes) {
                return Err(SimError::InvalidParameter(
                    "ConvectionBc triangle references out-of-range node".to_string(),
                ));
            }
        }
        if conv.h_w_m2k > 0.0 && !conv.triangles.is_empty() {
            has_positive_convection = true;
        }
    }

    let free_nodes: Vec<usize> = (0..n_nodes).filter(|&i| !is_fixed[i]).collect();
    let cons_nodes: Vec<usize> = (0..n_nodes).filter(|&i| is_fixed[i]).collect();
    if cons_nodes.is_empty() && !has_positive_convection {
        return Err(SimError::Solver(
            "thermal problem requires at least one fixed temperature or positive convection boundary condition"
                .to_string(),
        ));
    }
    if free_nodes.is_empty() {
        return Ok(t_prescribed);
    }

    let k_mm = k_w_mk * W_MK_TO_W_MMK;
    let mut q_global = assemble_thermal_fluxes(mesh, heat_fluxes)?;
    let k_global = assemble_thermal_matrix_with_convection(mesh, k_mm, convections, &mut q_global)?;

    let u_c: Vec<f64> = cons_nodes.iter().map(|&i| t_prescribed[i]).collect();
    let (temps, _) = solve_partitioned_static::<R>(
        client,
        &k_global,
        &q_global,
        &free_nodes,
        &cons_nodes,
        &u_c,
        n_nodes,
        dtype,
    )?;
    Ok(temps)
}

fn assemble_thermal_matrix_with_convection(
    mesh: &TetMesh,
    k_w_mmk: f64,
    convections: &[ConvectionBc],
    q_global: &mut [f64],
) -> Result<CsrMatrix, SimError> {
    let n_nodes = mesh.nodes.len();
    let mut builder = CsrBuilder::new(n_nodes, n_nodes);

    // Volumetric conduction matrix int k (grad N_i . grad N_j) dV.
    for elem in &mesh.elements {
        match mesh.order {
            ElementOrder::Tet4 => {
                let (vol, grads) = tet4_linear_grads(&[
                    mesh.nodes[elem[0]],
                    mesh.nodes[elem[1]],
                    mesh.nodes[elem[2]],
                    mesh.nodes[elem[3]],
                ])?;
                let c = k_w_mmk * vol;
                for i in 0..4 {
                    for j in 0..4 {
                        builder.add(elem[i], elem[j], c * dot3(grads[i], grads[j]));
                    }
                }
            }
            ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => {
                let mut coords = [[0.0_f64; 3]; 10];
                for (slot, &ni) in coords.iter_mut().zip(elem.iter()) {
                    *slot = mesh.nodes[ni];
                }
                for (l, w_ref) in tet_gauss4() {
                    let (det_j, _, grads) = tet10_eval_jacobian(&coords, l);
                    if !det_j.is_finite() || det_j <= 0.0 {
                        return Err(SimError::MeshQuality(
                            "non-positive Jacobian in Tet10 thermal conductivity".to_string(),
                        ));
                    }
                    let c = k_w_mmk * det_j * w_ref;
                    for i in 0..10 {
                        for j in 0..10 {
                            builder.add(elem[i], elem[j], c * dot3(grads[i], grads[j]));
                        }
                    }
                }
            }
        }
    }

    // Convective (Robin) surface terms: int h N_i N_j dA -> K_th, int h T_amb N_i dA -> Q_th.
    if !convections.is_empty() {
        let mids = mesh.edge_midside_lookup();
        for conv in convections {
            if conv.h_w_m2k == 0.0 {
                continue;
            }
            let h_mm2 = conv.h_w_m2k * W_M2_TO_W_MM2;
            for &tri in &conv.triangles {
                integrate_convection_triangle(
                    mesh,
                    &mids,
                    tri,
                    h_mm2,
                    conv.t_ambient_c,
                    &mut builder,
                    q_global,
                );
            }
        }
    }

    Ok(builder.build())
}

fn integrate_convection_triangle(
    mesh: &TetMesh,
    mids: &BTreeMap<(usize, usize), usize>,
    tri: [usize; 3],
    h_w_mm2k: f64,
    t_ambient_c: f64,
    builder: &mut CsrBuilder,
    q_global: &mut [f64],
) {
    if let (
        ElementOrder::Tet10Straight | ElementOrder::Tet10Curved,
        Some(&m01),
        Some(&m12),
        Some(&m20),
    ) = (
        mesh.order,
        mids.get(&sorted_edge_key(tri[0], tri[1])),
        mids.get(&sorted_edge_key(tri[1], tri[2])),
        mids.get(&sorted_edge_key(tri[2], tri[0])),
    ) {
        let nodes6 = [tri[0], tri[1], tri[2], m01, m12, m20];
        let x6 = [
            mesh.nodes[nodes6[0]],
            mesh.nodes[nodes6[1]],
            mesh.nodes[nodes6[2]],
            mesh.nodes[nodes6[3]],
            mesh.nodes[nodes6[4]],
            mesh.nodes[nodes6[5]],
        ];

        let s35 = (3.0_f64 / 5.0).sqrt();
        let gl_x = [0.5 - 0.5 * s35, 0.5, 0.5 + 0.5 * s35];
        let gl_w = [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0];

        for (&u, &wu) in gl_x.iter().zip(gl_w.iter()) {
            let xi = 1.0 - u;
            for (&v, &wv) in gl_x.iter().zip(gl_w.iter()) {
                let eta = u * v;
                let zeta = u * (1.0 - v);
                let l = [zeta, xi, eta];
                let phi = [
                    l[0] * (2.0 * l[0] - 1.0),
                    l[1] * (2.0 * l[1] - 1.0),
                    l[2] * (2.0 * l[2] - 1.0),
                    4.0 * l[0] * l[1],
                    4.0 * l[1] * l[2],
                    4.0 * l[2] * l[0],
                ];
                let dphi_dxi = [
                    -(4.0 * l[0] - 1.0),
                    4.0 * l[1] - 1.0,
                    0.0,
                    4.0 * (l[0] - l[1]),
                    4.0 * l[2],
                    -4.0 * l[2],
                ];
                let dphi_deta = [
                    -(4.0 * l[0] - 1.0),
                    0.0,
                    4.0 * l[2] - 1.0,
                    -4.0 * l[1],
                    4.0 * l[1],
                    4.0 * (l[0] - l[2]),
                ];

                let mut t_xi = [0.0_f64; 3];
                let mut t_eta = [0.0_f64; 3];
                for a in 0..6 {
                    for d in 0..3 {
                        t_xi[d] += x6[a][d] * dphi_dxi[a];
                        t_eta[d] += x6[a][d] * dphi_deta[a];
                    }
                }
                let h_da = h_w_mm2k * norm3(cross3(t_xi, t_eta)) * (wu * wv * u);
                for a in 0..6 {
                    q_global[nodes6[a]] += h_da * t_ambient_c * phi[a];
                    for b in 0..6 {
                        builder.add(nodes6[a], nodes6[b], h_da * phi[a] * phi[b]);
                    }
                }
            }
        }
        return;
    }

    let p0 = mesh.nodes[tri[0]];
    let p1 = mesh.nodes[tri[1]];
    let p2 = mesh.nodes[tri[2]];
    let area = 0.5 * norm3(cross3(sub3(p1, p0), sub3(p2, p0)));
    let h_area = h_w_m2k_scaled(h_w_mm2k, area);
    let diag = h_area / 6.0;
    let off = h_area / 12.0;
    let q_node = (h_area / 3.0) * t_ambient_c;
    for a in 0..3 {
        q_global[tri[a]] += q_node;
        for b in 0..3 {
            builder.add(tri[a], tri[b], if a == b { diag } else { off });
        }
    }
}

#[inline]
fn h_w_m2k_scaled(h_w_mm2k: f64, area_mm2: f64) -> f64 {
    h_w_mm2k * area_mm2
}

fn thermal_stress_vec(d_mat: &[[f64; 6]; 6], eps_th_scalar: f64) -> [f64; 6] {
    let mut s_th = [0.0_f64; 6];
    for (r, d_row) in d_mat.iter().enumerate() {
        s_th[r] = (d_row[0] + d_row[1] + d_row[2]) * eps_th_scalar;
    }
    s_th
}

fn assemble_thermal_eigenstrain_loads(
    mesh: &TetMesh,
    d_mat: &[[f64; 6]; 6],
    temperatures_c: &[f64],
    spec: &ThermalMechanicalSpec,
) -> Result<Vec<f64>, SimError> {
    let n_nodes = mesh.nodes.len();
    let mut f_th = vec![0.0_f64; n_nodes * 3];
    let max_edof = mesh.elements.iter().map(|e| e.len() * 3).max().unwrap_or(0);
    let mut b = vec![0.0_f64; 6 * max_edof];

    for elem in &mesh.elements {
        let nen = elem.len();
        let edof = nen * 3;
        let b_slice = &mut b[..6 * edof];

        match mesh.order {
            ElementOrder::Tet4 => {
                let (vol, grads) = tet4_linear_grads(&[
                    mesh.nodes[elem[0]],
                    mesh.nodes[elem[1]],
                    mesh.nodes[elem[2]],
                    mesh.nodes[elem[3]],
                ])?;
                let dt_avg = 0.25
                    * (temperatures_c[elem[0]]
                        + temperatures_c[elem[1]]
                        + temperatures_c[elem[2]]
                        + temperatures_c[elem[3]])
                    - spec.ref_temp_c;
                let s_th = thermal_stress_vec(d_mat, spec.cte_per_k * dt_avg);
                b_matrix_at_grads(&grads, b_slice);
                add_bt_sigma_to_global(elem, b_slice, &s_th, vol, edof, &mut f_th);
            }
            ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => {
                let mut coords = [[0.0_f64; 3]; 10];
                for (slot, &ni) in coords.iter_mut().zip(elem.iter()) {
                    *slot = mesh.nodes[ni];
                }
                for (l, w_ref) in tet_gauss4() {
                    let (det_j, n, grads) = tet10_eval_jacobian(&coords, l);
                    if !det_j.is_finite() || det_j <= 0.0 {
                        return Err(SimError::MeshQuality(format!(
                            "non-positive Gauss Jacobian {det_j} in Tet10 thermal load assembly"
                        )));
                    }
                    let mut dt_gp = 0.0_f64;
                    for a in 0..10 {
                        dt_gp += n[a] * (temperatures_c[elem[a]] - spec.ref_temp_c);
                    }
                    let s_th = thermal_stress_vec(d_mat, spec.cte_per_k * dt_gp);
                    b_matrix_at_grads(&grads, b_slice);
                    add_bt_sigma_to_global(elem, b_slice, &s_th, det_j * w_ref, edof, &mut f_th);
                }
            }
        }
    }

    Ok(f_th)
}

fn add_bt_sigma_to_global(
    elem: &[usize],
    b: &[f64],
    sigma: &[f64; 6],
    dv: f64,
    edof: usize,
    f_global: &mut [f64],
) {
    for (a, &na) in elem.iter().enumerate() {
        let g_base = 3 * na;
        for d in 0..3 {
            let col = 3 * a + d;
            let mut val = 0.0_f64;
            for (m, &sm) in sigma.iter().enumerate() {
                val += b[m * edof + col] * sm;
            }
            f_global[g_base + d] += val * dv;
        }
    }
}

fn mechanical_stress_from_b(
    b: &[f64],
    d_mat: &[[f64; 6]; 6],
    u_e: &[f64],
    eps_th_scalar: f64,
    edof: usize,
) -> [f64; 6] {
    let mut eps_mech = [0.0_f64; 6];
    for (r, eps_slot) in eps_mech.iter_mut().enumerate() {
        let off = r * edof;
        let mut s = 0.0_f64;
        for (c, &u_val) in u_e.iter().enumerate().take(edof) {
            s += b[off + c] * u_val;
        }
        *eps_slot = if r < 3 { s - eps_th_scalar } else { s };
    }

    let mut sig = [0.0_f64; 6];
    for (d_row, sig_slot) in d_mat.iter().zip(sig.iter_mut()) {
        let mut s = 0.0_f64;
        for (&d_val, &e_val) in d_row.iter().zip(eps_mech.iter()) {
            s += d_val * e_val;
        }
        *sig_slot = s;
    }
    sig
}

type RecoveredThermoMech = (Vec<[f64; 6]>, Vec<[f64; 6]>, Vec<f64>, Vec<[f64; 6]>);

fn recover_thermomechanical_stresses(
    mesh: &TetMesh,
    d_mat: &[[f64; 6]; 6],
    full_u: &[f64],
    temperatures_c: &[f64],
    spec: &ThermalMechanicalSpec,
) -> Result<RecoveredThermoMech, SimError> {
    let n_nodes = mesh.nodes.len();
    let n_elems = mesh.elements.len();
    let mut elem_eps_th = Vec::with_capacity(n_elems);
    let mut elem_mech_stress = Vec::with_capacity(n_elems);
    let mut elem_vm = Vec::with_capacity(n_elems);
    let mut nodal_sum = vec![[0.0_f64; 6]; n_nodes];
    let mut nodal_cnt = vec![0usize; n_nodes];

    let s5 = 5.0_f64.sqrt();
    let extrap_diag = (1.0 + 3.0 * s5) / 4.0;
    let extrap_off = (1.0 - s5) / 4.0;
    let max_edof = mesh.elements.iter().map(|e| e.len() * 3).max().unwrap_or(0);
    let mut u_e = vec![0.0_f64; max_edof];
    let mut b = vec![0.0_f64; 6 * max_edof];

    for elem in &mesh.elements {
        let nen = elem.len();
        let edof = nen * 3;
        gather_elem_u(elem, full_u, &mut u_e[..edof]);
        let b_slice = &mut b[..6 * edof];

        match mesh.order {
            ElementOrder::Tet4 => {
                let (_, grads) = tet4_linear_grads(&[
                    mesh.nodes[elem[0]],
                    mesh.nodes[elem[1]],
                    mesh.nodes[elem[2]],
                    mesh.nodes[elem[3]],
                ])?;
                let dt_avg = 0.25
                    * (temperatures_c[elem[0]]
                        + temperatures_c[elem[1]]
                        + temperatures_c[elem[2]]
                        + temperatures_c[elem[3]])
                    - spec.ref_temp_c;
                let eth = spec.cte_per_k * dt_avg;
                b_matrix_at_grads(&grads, b_slice);
                let s = mechanical_stress_from_b(b_slice, d_mat, &u_e[..edof], eth, edof);
                elem_eps_th.push([eth, eth, eth, 0.0, 0.0, 0.0]);
                elem_mech_stress.push(s);
                elem_vm.push(von_mises_stress(s));
                for &ni in elem {
                    for k in 0..6 {
                        nodal_sum[ni][k] += s[k];
                    }
                    nodal_cnt[ni] += 1;
                }
            }
            ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => {
                let mut coords = [[0.0_f64; 3]; 10];
                for (slot, &ni) in coords.iter_mut().zip(elem.iter()) {
                    *slot = mesh.nodes[ni];
                }
                let mut gp_sig = [[0.0_f64; 6]; 4];
                let mut avg_sig = [0.0_f64; 6];
                let mut avg_eth = 0.0_f64;
                let mut max_gp_vm = 0.0_f64;
                for (g, (l, _)) in tet_gauss4().iter().enumerate() {
                    let (_, n, grads) = tet10_eval_jacobian(&coords, *l);
                    let mut dt_gp = 0.0_f64;
                    for a in 0..10 {
                        dt_gp += n[a] * (temperatures_c[elem[a]] - spec.ref_temp_c);
                    }
                    let eth = spec.cte_per_k * dt_gp;
                    avg_eth += 0.25 * eth;
                    b_matrix_at_grads(&grads, b_slice);
                    let sig = mechanical_stress_from_b(b_slice, d_mat, &u_e[..edof], eth, edof);
                    gp_sig[g] = sig;
                    for k in 0..6 {
                        avg_sig[k] += 0.25 * sig[k];
                    }
                    max_gp_vm = max_gp_vm.max(von_mises_stress(sig));
                }
                elem_eps_th.push([avg_eth, avg_eth, avg_eth, 0.0, 0.0, 0.0]);
                elem_mech_stress.push(avg_sig);
                elem_vm.push(max_gp_vm);

                let mut corner_sig = [[0.0_f64; 6]; 4];
                for (c, corner_row) in corner_sig.iter_mut().enumerate() {
                    for (k, corner_k) in corner_row.iter_mut().enumerate() {
                        let mut val = 0.0_f64;
                        for (g, gp_row) in gp_sig.iter().enumerate() {
                            let w = if g == c { extrap_diag } else { extrap_off };
                            val += w * gp_row[k];
                        }
                        *corner_k = val;
                        nodal_sum[elem[c]][k] += val;
                    }
                    nodal_cnt[elem[c]] += 1;
                }

                let edge_pairs = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)];
                for (m_off, &(a, b_idx)) in edge_pairs.iter().enumerate() {
                    let ni = elem[4 + m_off];
                    for (sum_k, (&ca, &cb)) in nodal_sum[ni]
                        .iter_mut()
                        .zip(corner_sig[a].iter().zip(corner_sig[b_idx].iter()))
                    {
                        *sum_k += 0.5 * (ca + cb);
                    }
                    nodal_cnt[ni] += 1;
                }
            }
        }
    }

    let nodal_stress_mpa = finalize_nodal_stress_average(nodal_sum, nodal_cnt);
    Ok((elem_eps_th, elem_mech_stress, elem_vm, nodal_stress_mpa))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use numr::dtype::DType;
    use numr::runtime::Runtime;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    use super::{ConvectionBc, ThermalMechanicalSpec, solve_tet_thermomechanical};
    use crate::fea::{DirichletBc, FixedTemperatureBc, IsotropicMaterial};
    use crate::mesher::{ElementOrder, generate_tet_mesh_from_box};

    #[test]
    fn thermomechanical_constrained_bar_matches_exact_thermal_stress_to_1e5()
    -> Result<(), Box<dyn std::error::Error>> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);

        let length = 100.0_f64;
        let width = 10.0_f64;
        let height = 10.0_f64;
        let mesh = generate_tet_mesh_from_box(
            [0.0, 0.0, 0.0],
            [length, width, height],
            6,
            2,
            2,
            ElementOrder::Tet10Straight,
        )?;

        let mat = IsotropicMaterial::steel();
        let cte = 12e-6_f64;
        let ref_temp = 20.0_f64;
        let delta_t = 100.0_f64;
        let hot_temp = ref_temp + delta_t;
        let spec = ThermalMechanicalSpec {
            cte_per_k: cte,
            ref_temp_c: ref_temp,
        };

        let x0_nodes: BTreeSet<usize> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p[0].abs() < 1e-6).then_some(i))
            .collect();
        let xl_nodes: BTreeSet<usize> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, p)| ((p[0] - length).abs() < 1e-6).then_some(i))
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

        // Uniform heating Delta T = 100 K by fixing both ends at hot_temp (insulated lateral faces).
        let fixed_temps = vec![
            FixedTemperatureBc {
                nodes: x0_nodes.clone(),
                temperature_c: hot_temp,
            },
            FixedTemperatureBc {
                nodes: xl_nodes.clone(),
                temperature_c: hot_temp,
            },
        ];

        // 1. Axially constrained bar (ux = 0 at x=0 and x=L; lateral planes y=0, z=0 slide freely
        // to lock rigid-body modes without constraining lateral Poisson expansion).
        let constrained_bcs = vec![
            DirichletBc {
                nodes: x0_nodes.clone(),
                fix_xyz: [true, false, false],
                prescribed_mm: [0.0, 0.0, 0.0],
            },
            DirichletBc {
                nodes: xl_nodes.clone(),
                fix_xyz: [true, false, false],
                prescribed_mm: [0.0, 0.0, 0.0],
            },
            DirichletBc {
                nodes: y0_nodes.clone(),
                fix_xyz: [false, true, false],
                prescribed_mm: [0.0, 0.0, 0.0],
            },
            DirichletBc {
                nodes: z0_nodes.clone(),
                fix_xyz: [false, false, true],
                prescribed_mm: [0.0, 0.0, 0.0],
            },
        ];

        let res_constrained = solve_tet_thermomechanical::<CpuRuntime>(
            &mesh,
            &mat,
            &spec,
            &fixed_temps,
            &[],
            &[],
            &constrained_bcs,
            &[],
            &[],
            &client,
            DType::F64,
        )?;

        let exact_sigma_x = -mat.youngs_modulus_mpa * cte * delta_t;
        for (ei, s) in res_constrained
            .element_mechanical_stress_mpa
            .iter()
            .enumerate()
        {
            let rel_err = ((s[0] - exact_sigma_x) / exact_sigma_x).abs();
            assert!(
                rel_err < 1e-5,
                "element {ei} axial stress {:.6} MPa differed from exact {exact_sigma_x:.6} MPa (rel_err={rel_err:.3e})",
                s[0]
            );
            assert!(
                s[1].abs() < 1e-4 && s[2].abs() < 1e-4,
                "element {ei} lateral stresses ({:.3e}, {:.3e}) should vanish",
                s[1],
                s[2]
            );
        }

        // 2. Free bar (only x=0 fixed in X; free to expand axially and laterally).
        let free_bcs = vec![
            DirichletBc {
                nodes: x0_nodes.clone(),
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

        let res_free = solve_tet_thermomechanical::<CpuRuntime>(
            &mesh,
            &mat,
            &spec,
            &fixed_temps,
            &[],
            &[],
            &free_bcs,
            &[],
            &[],
            &client,
            DType::F64,
        )?;

        let exact_dl = cte * delta_t * length;
        for &ni in &xl_nodes {
            let ux = res_free.displacements_mm[ni][0];
            let rel_err = ((ux - exact_dl) / exact_dl).abs();
            assert!(
                rel_err < 1e-5,
                "free end node {ni} expansion {ux:.8} mm differed from exact {exact_dl:.8} mm (rel_err={rel_err:.3e})"
            );
        }
        assert!(
            res_free.max_von_mises_mpa < 1e-4,
            "free thermal expansion must produce zero mechanical stress, got {:.3e} MPa",
            res_free.max_von_mises_mpa
        );

        // 3. Steady-state 1D conduction + Robin convection BC at x = L.
        let xl_tris: Vec<[usize; 3]> = mesh
            .boundary_triangles()
            .into_iter()
            .filter(|tri| {
                tri.iter()
                    .all(|&n| (mesh.nodes[n][0] - length).abs() < 1e-6)
            })
            .collect();
        let h_conv = 500.0_f64;
        let t_amb = 20.0_f64;
        let conv_res = solve_tet_thermomechanical::<CpuRuntime>(
            &mesh,
            &mat,
            &spec,
            &[FixedTemperatureBc {
                nodes: x0_nodes,
                temperature_c: hot_temp,
            }],
            &[],
            &[ConvectionBc {
                triangles: xl_tris,
                h_w_m2k: h_conv,
                t_ambient_c: t_amb,
            }],
            &free_bcs,
            &[],
            &[],
            &client,
            DType::F64,
        )?;
        let k_over_l = mat.thermal_conductivity_w_mk / (length * 1e-3);
        let exact_t_end = (k_over_l * hot_temp + h_conv * t_amb) / (k_over_l + h_conv);
        let avg_t_end = xl_nodes
            .iter()
            .map(|&n| conv_res.temperatures_c[n])
            .sum::<f64>()
            / (xl_nodes.len() as f64);
        assert!(
            ((avg_t_end - exact_t_end) / exact_t_end).abs() < 1e-5,
            "convection end temp {avg_t_end:.6} C differed from analytical {exact_t_end:.6} C"
        );

        Ok(())
    }
}
