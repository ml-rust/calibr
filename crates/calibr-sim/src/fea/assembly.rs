//! Tet stiffness assembly, element kernels, and strain/stress recovery helpers.

use femr::solver::TetMaterials;

use super::types::IsotropicMaterial;
use crate::error::{CsrBuilder, CsrMatrix, SimError, cross3, scale3, sub3};
use crate::femr_bridge::{self, sim_error};
use crate::mesher::{ElementOrder, TetMesh, tet_det4, tet_gauss4, tet10_eval_jacobian};

/// Assembles the global 3D linear-elastic stiffness matrix (`N/mm`, DOF order
/// `[ux0, uy0, uz0, ux1, ...]`) in Compressed Sparse Row (CSR) format with the `femr` kernel.
pub fn assemble_tet_stiffness_csr(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
) -> Result<CsrMatrix, SimError> {
    let femr_mesh = femr_bridge::femr_mesh(mesh)?;
    let femr_material = femr_bridge::femr_material(material);
    let k =
        femr::solver::assemble_tet_stiffness_csr(&femr_mesh, TetMaterials::Uniform(&femr_material))
            .map_err(sim_error)?;
    Ok(femr_bridge::csr_n_per_mm(k))
}

/// Assembles the global 3D linear-elastic stiffness matrix (`N/mm`) in CSR format with
/// per-element isotropic materials indexed by `element_material_ids`.
pub fn assemble_tet_stiffness_csr_multimaterial(
    mesh: &TetMesh,
    materials: &[IsotropicMaterial],
    element_material_ids: &[usize],
) -> Result<CsrMatrix, SimError> {
    let femr_mesh = femr_bridge::femr_mesh(mesh)?;
    let femr_materials = femr_bridge::femr_materials(materials);
    let k = femr::solver::assemble_tet_stiffness_csr(
        &femr_mesh,
        TetMaterials::PerElement {
            materials: &femr_materials,
            element_material: element_material_ids,
        },
    )
    .map_err(sim_error)?;
    Ok(femr_bridge::csr_n_per_mm(k))
}

fn gather_tet10_coords(nodes: &[[f64; 3]], elem: &[usize]) -> [[f64; 3]; 10] {
    let mut coords = [[0.0_f64; 3]; 10];
    for (slot, &ni) in coords.iter_mut().zip(elem.iter()) {
        *slot = nodes[ni];
    }
    coords
}

pub(super) fn gather_elem_u(elem: &[usize], full_u: &[f64], u_e: &mut [f64]) {
    for (a, &ni) in elem.iter().enumerate() {
        u_e[3 * a] = full_u[3 * ni];
        u_e[3 * a + 1] = full_u[3 * ni + 1];
        u_e[3 * a + 2] = full_u[3 * ni + 2];
    }
}

pub(super) fn finalize_nodal_stress_average(
    nodal_sum: Vec<[f64; 6]>,
    nodal_cnt: Vec<usize>,
) -> Vec<[f64; 6]> {
    let mut nodal_stress_mpa = Vec::with_capacity(nodal_sum.len());
    for (sum, cnt) in nodal_sum.into_iter().zip(nodal_cnt) {
        if cnt > 0 {
            let inv = (cnt as f64).recip();
            nodal_stress_mpa.push([
                sum[0] * inv,
                sum[1] * inv,
                sum[2] * inv,
                sum[3] * inv,
                sum[4] * inv,
                sum[5] * inv,
            ]);
        } else {
            nodal_stress_mpa.push([0.0; 6]);
        }
    }
    nodal_stress_mpa
}

fn tet4_linear_grads(coords: &[[f64; 3]; 4]) -> Result<(f64, [[f64; 3]; 4]), SimError> {
    let det6 = tet_det4(coords[0], coords[1], coords[2], coords[3]);
    let vol = det6 / 6.0;
    if !vol.is_finite() || vol <= 0.0 {
        return Err(SimError::MeshQuality(format!(
            "degenerate or inverted Tet4 element (volume = {vol})"
        )));
    }
    // Column i of J is coords[i+1] - coords[0]; row k of (J^{-T}) gives dN_{k+1}/dx_p,
    // and dN_0/dx_p = -(dN_1 + dN_2 + dN_3)/dx_p.
    let e1 = sub3(coords[1], coords[0]);
    let e2 = sub3(coords[2], coords[0]);
    let e3 = sub3(coords[3], coords[0]);
    let inv_det = det6.recip();
    let g1 = scale3(cross3(e2, e3), inv_det);
    let g2 = scale3(cross3(e3, e1), inv_det);
    let g3 = scale3(cross3(e1, e2), inv_det);
    let g0 = [
        -(g1[0] + g2[0] + g3[0]),
        -(g1[1] + g2[1] + g3[1]),
        -(g1[2] + g2[2] + g3[2]),
    ];
    Ok((vol, [g0, g1, g2, g3]))
}

pub(super) fn b_matrix_at_grads(grads: &[[f64; 3]], b_out: &mut [f64]) {
    let edof = grads.len() * 3;
    b_out.fill(0.0);
    for (a, &[gx, gy, gz]) in grads.iter().enumerate() {
        let c = 3 * a;
        b_out[c] = gx;
        b_out[edof + c + 1] = gy;
        b_out[2 * edof + c + 2] = gz;
        b_out[3 * edof + c] = gy;
        b_out[3 * edof + c + 1] = gx;
        b_out[4 * edof + c + 1] = gz;
        b_out[4 * edof + c + 2] = gy;
        b_out[5 * edof + c] = gz;
        b_out[5 * edof + c + 2] = gx;
    }
}

fn add_bt_d_b(b: &[f64], d_mat: &[[f64; 6]; 6], dv: f64, edof: usize, ke: &mut [f64]) {
    let mut db_stack = [0.0_f64; 6 * 30];
    let mut db_heap;
    let db: &mut [f64] = if edof <= 30 {
        &mut db_stack[..6 * edof]
    } else {
        db_heap = vec![0.0_f64; 6 * edof];
        &mut db_heap
    };
    for (r, d_row) in d_mat.iter().enumerate() {
        let db_off = r * edof;
        for (m, &d_rm) in d_row.iter().enumerate() {
            let drm = d_rm * dv;
            if drm == 0.0 {
                continue;
            }
            let b_off = m * edof;
            for c in 0..edof {
                db[db_off + c] += drm * b[b_off + c];
            }
        }
    }

    for i in 0..edof {
        let ke_off = i * edof;
        for m in 0..6 {
            let b_mi = b[m * edof + i];
            if b_mi == 0.0 {
                continue;
            }
            let db_off = m * edof;
            for j in i..edof {
                ke[ke_off + j] += b_mi * db[db_off + j];
            }
        }
    }
}

fn symmetrize_upper_to_lower(ke: &mut [f64], edof: usize) {
    for i in 0..edof {
        for j in (i + 1)..edof {
            ke[j * edof + i] = ke[i * edof + j];
        }
    }
}

fn tet_element_stiffness_into(
    mesh: &TetMesh,
    elem: &[usize],
    d_mat: &[[f64; 6]; 6],
    b_buf: &mut [f64],
    ke_buf: &mut [f64],
) -> Result<(usize, f64, [f64; 3]), SimError> {
    let c0 = mesh.nodes[elem[0]];
    let c1 = mesh.nodes[elem[1]];
    let c2 = mesh.nodes[elem[2]];
    let c3 = mesh.nodes[elem[3]];
    let centroid = [
        0.25 * (c0[0] + c1[0] + c2[0] + c3[0]),
        0.25 * (c0[1] + c1[1] + c2[1] + c3[1]),
        0.25 * (c0[2] + c1[2] + c2[2] + c3[2]),
    ];

    match mesh.order {
        ElementOrder::Tet4 => {
            let (vol, grads) = tet4_linear_grads(&[c0, c1, c2, c3])?;
            let edof = 12;
            let b = &mut b_buf[..6 * edof];
            let ke = &mut ke_buf[..edof * edof];
            ke.fill(0.0);
            b_matrix_at_grads(&grads, b);
            add_bt_d_b(b, d_mat, vol, edof, ke);
            symmetrize_upper_to_lower(ke, edof);
            Ok((edof, vol, centroid))
        }
        ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => {
            let coords = gather_tet10_coords(&mesh.nodes, elem);
            let edof = 30;
            let b = &mut b_buf[..6 * edof];
            let ke = &mut ke_buf[..edof * edof];
            ke.fill(0.0);
            let mut vol = 0.0_f64;
            for (l, w_ref) in tet_gauss4() {
                let (det_j, _, grads) = tet10_eval_jacobian(&coords, l);
                if !det_j.is_finite() || det_j <= 0.0 {
                    return Err(SimError::MeshQuality(format!(
                        "non-positive Gauss Jacobian determinant {det_j} in Tet10 element"
                    )));
                }
                let dv = det_j * w_ref;
                vol += dv;
                b_matrix_at_grads(&grads, b);
                add_bt_d_b(b, d_mat, dv, edof, ke);
            }
            symmetrize_upper_to_lower(ke, edof);
            Ok((edof, vol, centroid))
        }
    }
}

pub(super) fn tet_element_stiffness(
    mesh: &TetMesh,
    elem: &[usize],
    d_mat: &[[f64; 6]; 6],
) -> Result<(Vec<f64>, f64, [f64; 3]), SimError> {
    let edof = elem.len() * 3;
    let mut b = [0.0_f64; 6 * 30];
    let mut ke = vec![0.0_f64; edof * edof];
    let (_, vol, centroid) = tet_element_stiffness_into(mesh, elem, d_mat, &mut b, &mut ke)?;
    Ok((ke, vol, centroid))
}

pub(super) fn scatter_element_matrix_csr(
    elem: &[usize],
    ke: &[f64],
    scale: f64,
    dofs_per_node: usize,
    builder: &mut CsrBuilder,
) {
    let nen = elem.len();
    let edof = nen * dofs_per_node;
    for (a, &na) in elem.iter().enumerate() {
        let ga_base = na * dofs_per_node;
        for da in 0..dofs_per_node {
            let la = a * dofs_per_node + da;
            let ga = ga_base + da;
            let l_row = la * edof;
            for (b, &nb) in elem.iter().enumerate() {
                let gb_base = nb * dofs_per_node;
                for db in 0..dofs_per_node {
                    let lb = b * dofs_per_node + db;
                    builder.add(ga, gb_base + db, scale * ke[l_row + lb]);
                }
            }
        }
    }
}

fn strain_from_b(b: &[f64], u_e: &[f64], edof: usize) -> [f64; 6] {
    let mut eps = [0.0_f64; 6];
    for (r, eps_slot) in eps.iter_mut().enumerate() {
        let off = r * edof;
        let mut s = 0.0_f64;
        for (c, &u_val) in u_e.iter().enumerate().take(edof) {
            s += b[off + c] * u_val;
        }
        *eps_slot = s;
    }
    eps
}

pub(super) fn stress_from_b(
    b: &[f64],
    d_mat: &[[f64; 6]; 6],
    u_e: &[f64],
    edof: usize,
) -> [f64; 6] {
    let eps = strain_from_b(b, u_e, edof);
    let mut sig = [0.0_f64; 6];
    for (d_row, sig_slot) in d_mat.iter().zip(sig.iter_mut()) {
        let mut s = 0.0_f64;
        for (&d_val, &e_val) in d_row.iter().zip(eps.iter()) {
            s += d_val * e_val;
        }
        *sig_slot = s;
    }
    sig
}

#[inline]
pub(super) fn von_mises_stress(s: [f64; 6]) -> f64 {
    let [sxx, syy, szz, sxy, syz, sxz] = s;
    let term = 0.5
        * ((sxx - syy) * (sxx - syy)
            + (syy - szz) * (syy - szz)
            + (szz - sxx) * (szz - sxx)
            + 6.0 * (sxy * sxy + syz * syz + sxz * sxz));
    term.max(0.0).sqrt()
}

pub(super) fn quadratic_form_slice(mat: &[f64], vec: &[f64], n: usize) -> f64 {
    let mut sum = 0.0_f64;
    for (i, &vi) in vec.iter().enumerate() {
        let row = i * n;
        let mut rdot = 0.0_f64;
        for (j, &vj) in vec.iter().enumerate() {
            rdot += mat[row + j] * vj;
        }
        sum += vi * rdot;
    }
    sum
}
