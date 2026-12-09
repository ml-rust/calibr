//! `femr` Hex8 static bridge and iso-parametric stress recovery.

use std::collections::BTreeMap;

use femr::core::{
    DofMask, Element as FemrElement, ElementId as FemrElementId, ElementKind, LoadCase, LoadCaseId,
    Material as FemrMaterial, MaterialId as FemrMaterialId, MaterialKind,
    NodalLoad as FemrNodalLoad, Node as FemrNode, NodeId as FemrNodeId, StructuralModel,
};
use femr::solver::{MassFormulation, SolverConfig, solve_static, solve_static_with_prescribed};
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;

use super::assembly::{
    b_matrix_at_grads, finalize_nodal_stress_average, stress_from_b, von_mises_stress,
};
use super::bc::{check_boundary_conditions, collect_dirichlet_maps};
use super::types::{DirichletBc, IsotropicMaterial, NodalLoad, StaticFeaResult};
use crate::error::{SimError, add3, check_float_dtype, invert_jac_3x3_t};
use crate::femr_bridge::{self, M_TO_MM, MM_TO_M, MPA_TO_PA};

/// Bridges an 8-node hexahedral mesh (`mm`, `MPa`, `N`) into [`femr::solver::solve_static`] (`m`, `Pa`, `N`)
/// and recovers millimeter displacements and MPa Von Mises stresses.
pub fn bridge_hex8_static_femr<R>(
    nodes_mm: &[[f64; 3]],
    elements: &[[usize; 8]],
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    client: &R::Client,
    dtype: DType,
) -> Result<StaticFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_float_dtype::<R>(dtype)?;
    if nodes_mm.is_empty() || elements.is_empty() {
        return Err(SimError::InvalidParameter(
            "Hex8 femr bridge requires non-empty nodes and elements".to_string(),
        ));
    }
    for elem in elements {
        if elem.iter().any(|&idx| idx >= nodes_mm.len()) {
            return Err(SimError::InvalidParameter(
                "Hex8 element references out-of-range node index".to_string(),
            ));
        }
    }
    check_boundary_conditions(nodes_mm.len(), bcs)?;
    let d_mat = material.elasticity_matrix()?;

    let (model, prescribed_map, has_nonzero_prescribed) =
        build_hex8_model(nodes_mm, elements, material, bcs)?;

    let load_case = build_hex8_load_case(loads, nodes_mm.len())?;

    let solver_cfg = SolverConfig {
        dtype,
        mass_formulation: MassFormulation::Consistent,
    };
    let sol = if has_nonzero_prescribed {
        solve_static_with_prescribed::<R>(
            client,
            &model,
            &load_case,
            Some(&prescribed_map),
            &solver_cfg,
        )?
    } else {
        solve_static::<R>(client, &model, &load_case, &solver_cfg)?
    };

    let mut displacements_mm = Vec::with_capacity(nodes_mm.len());
    for idx in 0..nodes_mm.len() {
        let d = sol.displacement(FemrNodeId::new(idx as u32 + 1))?;
        displacements_mm.push([d[0] * M_TO_MM, d[1] * M_TO_MM, d[2] * M_TO_MM]);
    }

    let (element_von_mises_mpa, nodal_stress_mpa) =
        recover_hex8_stresses(nodes_mm, elements, &displacements_mm, &d_mat)?;

    let max_von_mises_mpa = element_von_mises_mpa
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);

    let mut total_applied_load_n = [0.0_f64; 3];
    for load in loads {
        total_applied_load_n = add3(total_applied_load_n, load.force_n);
    }

    Ok(StaticFeaResult {
        displacements_mm,
        element_von_mises_mpa,
        nodal_stress_mpa,
        max_displacement_mm: sol.max_displacement_m * M_TO_MM,
        max_von_mises_mpa,
        equilibrium_residual: sol.equilibrium_residual,
        reaction_forces_n: vec![[0.0; 3]; nodes_mm.len()],
        total_reaction_n: [0.0; 3],
        total_applied_load_n,
        reaction_balance_residual_n: 0.0,
    })
}

/// Prescribed displacements (`m`) per node and DOF, as `femr` takes them.
type PrescribedDofs = BTreeMap<FemrNodeId, [Option<f64>; 6]>;

/// Builds the `femr` Hex8 structural model plus prescribed-displacement data (`m`).
fn build_hex8_model(
    nodes_mm: &[[f64; 3]],
    elements: &[[usize; 8]],
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
) -> Result<(StructuralModel, PrescribedDofs, bool), SimError> {
    let mut model = StructuralModel::new();
    let mat_id = FemrMaterialId::new(1);
    model.add_material(FemrMaterial::new(
        mat_id,
        "CalibrIsotropic",
        MaterialKind::Isotropic {
            elastic_modulus_pa: material.youngs_modulus_mpa * MPA_TO_PA,
            poisson_ratio: material.poisson_ratio,
            density_kg_m3: material.density_kg_m3,
            thermal_coeff_per_k: 0.0,
        },
    )?)?;

    let (fixed_mask, prescribed_vals) = collect_dirichlet_maps(nodes_mm.len(), bcs)?;
    let mut prescribed_map: BTreeMap<FemrNodeId, [Option<f64>; 6]> = BTreeMap::new();
    let mut has_nonzero_prescribed = false;

    for (idx, &p_mm) in nodes_mm.iter().enumerate() {
        let nid = FemrNodeId::new(idx as u32 + 1);
        let f = fixed_mask[idx];
        let restraint = DofMask {
            ux: f[0],
            uy: f[1],
            uz: f[2],
            rx: false,
            ry: false,
            rz: false,
        };
        model.add_node(FemrNode::with_restraint(
            nid,
            femr_bridge::point_m(p_mm),
            restraint,
        ))?;

        if f[0] || f[1] || f[2] {
            let mut slot = [None; 6];
            for d in 0..3 {
                if f[d] {
                    let v_m = prescribed_vals[idx][d] * MM_TO_M;
                    if v_m != 0.0 {
                        has_nonzero_prescribed = true;
                    }
                    slot[d] = Some(v_m);
                }
            }
            prescribed_map.insert(nid, slot);
        }
    }

    for (eid, elem) in elements.iter().enumerate() {
        let nids = [
            FemrNodeId::new(elem[0] as u32 + 1),
            FemrNodeId::new(elem[1] as u32 + 1),
            FemrNodeId::new(elem[2] as u32 + 1),
            FemrNodeId::new(elem[3] as u32 + 1),
            FemrNodeId::new(elem[4] as u32 + 1),
            FemrNodeId::new(elem[5] as u32 + 1),
            FemrNodeId::new(elem[6] as u32 + 1),
            FemrNodeId::new(elem[7] as u32 + 1),
        ];
        model.add_element(FemrElement::new(
            FemrElementId::new(eid as u32 + 1),
            ElementKind::Hex8 {
                nodes: nids,
                material: mat_id,
            },
        ))?;
    }

    Ok((model, prescribed_map, has_nonzero_prescribed))
}

/// Builds the `femr` load case from nodal loads, rejecting out-of-range node indices.
fn build_hex8_load_case(loads: &[NodalLoad], n_nodes: usize) -> Result<LoadCase, SimError> {
    let mut load_case = LoadCase::new(LoadCaseId::new(1), "CalibrSimStatic");
    for load in loads {
        if load.node >= n_nodes {
            return Err(SimError::InvalidParameter(format!(
                "NodalLoad references node {} >= {}",
                load.node, n_nodes
            )));
        }
        load_case.nodal_loads.push(FemrNodalLoad {
            node: FemrNodeId::new(load.node as u32 + 1),
            forces_nm: [
                load.force_n[0],
                load.force_n[1],
                load.force_n[2],
                0.0,
                0.0,
                0.0,
            ],
        });
    }

    Ok(load_case)
}

/// Recovers per-element centroid Von Mises stress and averaged nodal stress tensors (`MPa`).
fn recover_hex8_stresses(
    nodes_mm: &[[f64; 3]],
    elements: &[[usize; 8]],
    displacements_mm: &[[f64; 3]],
    d_mat: &[[f64; 6]; 6],
) -> Result<(Vec<f64>, Vec<[f64; 6]>), SimError> {
    let mut element_von_mises_mpa = Vec::with_capacity(elements.len());
    let mut nodal_stress_acc = vec![[0.0_f64; 6]; nodes_mm.len()];
    let mut nodal_stress_cnt = vec![0usize; nodes_mm.len()];

    for elem in elements {
        let mut coords = [[0.0_f64; 3]; 8];
        let mut u_elem = [0.0_f64; 24];
        for (a, &ni) in elem.iter().enumerate() {
            coords[a] = nodes_mm[ni];
            u_elem[3 * a] = displacements_mm[ni][0];
            u_elem[3 * a + 1] = displacements_mm[ni][1];
            u_elem[3 * a + 2] = displacements_mm[ni][2];
        }
        let s_center = hex8_element_stress(&coords, &u_elem, d_mat, 0.0, 0.0, 0.0)?;
        element_von_mises_mpa.push(von_mises_stress(s_center));
        for &ni in elem {
            for k in 0..6 {
                nodal_stress_acc[ni][k] += s_center[k];
            }
            nodal_stress_cnt[ni] += 1;
        }
    }

    let nodal_stress_mpa = finalize_nodal_stress_average(nodal_stress_acc, nodal_stress_cnt);

    Ok((element_von_mises_mpa, nodal_stress_mpa))
}

const HEX8_CORNERS: [[f64; 3]; 8] = [
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
];

fn hex8_shape_dref(r: f64, s: f64, t: f64) -> ([f64; 8], [[f64; 3]; 8]) {
    let mut n = [0.0_f64; 8];
    let mut dn = [[0.0_f64; 3]; 8];
    for (i, &[ri, si, ti]) in HEX8_CORNERS.iter().enumerate() {
        let fr = 1.0 + ri * r;
        let fs = 1.0 + si * s;
        let ft = 1.0 + ti * t;
        n[i] = 0.125 * fr * fs * ft;
        dn[i][0] = 0.125 * ri * fs * ft;
        dn[i][1] = 0.125 * fr * si * ft;
        dn[i][2] = 0.125 * fr * fs * ti;
    }
    (n, dn)
}

fn hex8_element_stress(
    coords: &[[f64; 3]; 8],
    u_elem: &[f64; 24],
    d_mat: &[[f64; 6]; 6],
    r: f64,
    s: f64,
    t: f64,
) -> Result<[f64; 6], SimError> {
    let (_, dn_ref) = hex8_shape_dref(r, s, t);
    let mut jac = [[0.0_f64; 3]; 3];
    for (node, dnr) in coords.iter().zip(dn_ref.iter()) {
        for phys in 0..3 {
            for rk in 0..3 {
                jac[phys][rk] += node[phys] * dnr[rk];
            }
        }
    }

    let (det, inv_opt) = invert_jac_3x3_t(jac);
    if !det.is_finite() || det <= 0.0 {
        return Err(SimError::MeshQuality(format!(
            "degenerate Hex8 Jacobian determinant {det}"
        )));
    }
    let Some(inv_jac_t) = inv_opt else {
        return Err(SimError::MeshQuality(format!(
            "degenerate Hex8 Jacobian determinant {det}"
        )));
    };

    let mut grads = [[0.0_f64; 3]; 8];
    for (g_slot, dnr) in grads.iter_mut().zip(dn_ref.iter()) {
        for phys in 0..3 {
            g_slot[phys] = inv_jac_t[phys][0] * dnr[0]
                + inv_jac_t[phys][1] * dnr[1]
                + inv_jac_t[phys][2] * dnr[2];
        }
    }
    let mut b = [0.0_f64; 6 * 24];
    b_matrix_at_grads(&grads, &mut b);
    Ok(stress_from_b(&b, d_mat, u_elem, 24))
}
