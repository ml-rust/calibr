//! Static FEA solve input/output and the solve driver.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use calibr::features::PartEvaluation;
use calibr::model::BodyId;
use calibr::sim::{
    DirichletBc, ElementOrder, FixedTemperatureBc, HAdaptiveConfig, HAdaptiveStep,
    IsotropicMaterial, NodalLoad, OrthotropicMaterial, StaticFeaResult, StaticSolverConfig,
    TetMesh, ThermalMechanicalSpec, generate_tet_mesh_from_solid, solve_h_adaptive_static,
    solve_tet_buckling_with_cancel, solve_tet_modal_with_cancel, solve_tet_orthotropic_static,
    solve_tet_static_with_config, solve_tet_thermomechanical,
};
use calibr::view::CadScene;
use matlr::{ElasticLaw, MaterialRegistry};
use numr::dtype::DType;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

use super::{SimSetupState, SimStudyKind};
use crate::error::AppError;

fn parse_face_set_name(set_name: &str) -> Option<(u32, BodyId)> {
    let trimmed = set_name.trim();
    let rest = trimmed
        .strip_prefix("Face ")
        .or_else(|| trimmed.strip_prefix("face "))?;
    let (face_part, body_part) = rest.split_once("(Body ")?;
    let face_idx = face_part.trim().parse::<u32>().ok()?;
    let body_num = body_part
        .trim()
        .strip_suffix(')')?
        .trim()
        .parse::<u64>()
        .ok()?;
    Some((face_idx, BodyId(body_num)))
}

pub(super) fn face_centroid_from_set_name(scene: &CadScene, set_name: &str) -> Option<[f64; 3]> {
    let (face_idx, bid) = parse_face_set_name(set_name)?;
    let body = scene.bodies.get(&bid)?;
    let mut acc = [0.0_f64; 3];
    let mut count = 0_usize;
    for (tri, fid) in body
        .mesh
        .welded_triangles
        .iter()
        .zip(body.mesh.triangle_faces.iter())
    {
        if fid.index() != face_idx {
            continue;
        }
        for &vi in tri {
            if let Some(&p) = body.mesh.welded_positions.get(vi) {
                acc[0] += p[0];
                acc[1] += p[1];
                acc[2] += p[2];
                count += 1;
            }
        }
    }
    if count == 0 {
        return None;
    }
    let inv = 1.0 / (count as f64);
    Some([acc[0] * inv, acc[1] * inv, acc[2] * inv])
}

/// Self-contained `Send + 'static` input snapshot for synchronous or background FEA execution.
#[derive(Debug, Clone)]
pub(crate) struct FeaSolveInput {
    pub(crate) eval: Arc<PartEvaluation>,
    pub(crate) target_bid: BodyId,
    pub(crate) scene_bbox: ([f64; 3], [f64; 3]),
    pub(crate) fixed_face_box: Option<([f64; 3], [f64; 3])>,
    pub(crate) load_face_box: Option<([f64; 3], [f64; 3])>,
    pub(crate) setup: SimSetupState,
    pub(crate) cancel: Option<Arc<AtomicBool>>,
}

/// Pure solver output returned by [`execute_fea_solve`] and applied onto [`StudioState`].
#[derive(Debug, Clone)]
pub(crate) struct FeaSolveOutput {
    pub(crate) study_title: &'static str,
    pub(crate) backend_label: &'static str,
    pub(crate) elem_tag: &'static str,
    pub(crate) mesh: Arc<TetMesh>,
    pub(crate) static_result: Option<Arc<StaticFeaResult>>,
    pub(crate) nodal_displacement_mag_mm: Vec<f64>,
    pub(crate) total_applied_load_n: Option<[f64; 3]>,
    pub(crate) total_reaction_n: Option<[f64; 3]>,
    pub(crate) reaction_balance_residual_n: Option<f64>,
    pub(crate) buckling_load_factor: Option<f64>,
    pub(crate) modal_frequencies_hz: Vec<f64>,
    pub(crate) h_adaptive_steps: Vec<HAdaptiveStep>,
    pub(crate) possible_singularity: bool,
    pub(crate) setup_snapshot: SimSetupState,
}

impl FeaSolveOutput {
    #[must_use]
    pub(crate) fn peak_metric(&self) -> f32 {
        if let Some(static_res) = &self.static_result {
            static_res
                .nodal_stress_mpa
                .iter()
                .map(|&s| von_mises_stress_mpa(s) as f32)
                .fold(0.0_f32, f32::max)
        } else {
            self.nodal_displacement_mag_mm
                .iter()
                .map(|&v| v as f32)
                .fold(0.0_f32, f32::max)
        }
    }
}

/// Self-contained `Send + 'static` input snapshot for synchronous or background tetrahedral meshing.
#[derive(Debug, Clone)]
pub(crate) struct SimMeshInput {
    pub(crate) eval: Arc<PartEvaluation>,
    pub(crate) target_bid: BodyId,
    pub(crate) scene_bbox: ([f64; 3], [f64; 3]),
    pub(crate) element_order: ElementOrder,
}

/// Pure tetrahedral meshing output returned by [`execute_sim_mesh`] and applied onto [`StudioState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SimMeshOutput {
    pub(crate) node_count: usize,
    pub(crate) element_count: usize,
    pub(crate) order_tag: &'static str,
}

/// Pure tetrahedral mesh generator shared by synchronous tests and non-blocking background UI dispatch.
///
/// # Errors
///
/// Returns [`AppError`] if no solid body exists in `input.eval` or tetrahedral meshing fails.
pub(crate) fn execute_sim_mesh(input: SimMeshInput) -> Result<SimMeshOutput, AppError> {
    let body_state = input
        .eval
        .bodies
        .get(&input.target_bid)
        .or_else(|| input.eval.bodies.values().next())
        .ok_or_else(|| AppError::Render("no solid body in evaluation to mesh".to_string()))?;

    let (bmin, bmax) = input.scene_bbox;
    let max_ext = (bmax[0] - bmin[0])
        .max(bmax[1] - bmin[1])
        .max(bmax[2] - bmin[2])
        .max(1.0);
    let target_edge_mm = (max_ext / 4.0).clamp(4.0, 20.0);

    let tet_mesh = generate_tet_mesh_from_solid(
        &body_state.solid.model,
        body_state.solid.solid,
        target_edge_mm,
        input.element_order,
    )
    .map_err(|e| AppError::Render(format!("tet mesh generation failed: {e}")))?;

    let order_tag = match input.element_order {
        ElementOrder::Tet4 => "Tet4",
        ElementOrder::Tet10Straight => "Tet10",
        ElementOrder::Tet10Curved => "Tet10Curved",
    };

    Ok(SimMeshOutput {
        node_count: tet_mesh.nodes.len(),
        element_count: tet_mesh.elements.len(),
        order_tag,
    })
}

pub(crate) fn build_bcs_and_loads_for_mesh(
    nodes: &[[f64; 3]],
    setup: &SimSetupState,
    fixed_face_box: Option<([f64; 3], [f64; 3])>,
    load_face_box: Option<([f64; 3], [f64; 3])>,
) -> (
    BTreeSet<usize>,
    BTreeSet<usize>,
    DirichletBc,
    Vec<NodalLoad>,
) {
    let fixed_nodes = select_boundary_nodes_with_box(nodes, &setup.fixed_set, true, fixed_face_box);
    let mut load_nodes =
        select_boundary_nodes_with_box(nodes, &setup.load_set, false, load_face_box);
    load_nodes.retain(|ni| !fixed_nodes.contains(ni));
    if load_nodes.is_empty() {
        for ni in 0..nodes.len() {
            if !fixed_nodes.contains(&ni) {
                load_nodes.insert(ni);
            }
        }
    }
    let bc = DirichletBc {
        nodes: fixed_nodes.clone(),
        fix_xyz: [true, true, true],
        prescribed_mm: [0.0, 0.0, 0.0],
    };
    let n_load = load_nodes.len().max(1) as f64;
    let per_node_force = [
        setup.load_force_n[0] / n_load,
        setup.load_force_n[1] / n_load,
        setup.load_force_n[2] / n_load,
    ];
    let loads: Vec<NodalLoad> = load_nodes
        .iter()
        .copied()
        .map(|node| NodalLoad {
            node,
            force_n: per_node_force,
        })
        .collect();
    (fixed_nodes, load_nodes, bc, loads)
}

/// Pure FP64 (`CpuRuntime` `DType::F64`) FEA solver core shared by synchronous tests and
/// non-blocking background UI dispatch (`tokio::runtime::Runtime::spawn_blocking`).
///
/// # Errors
///
/// Returns [`AppError`] if cancelled, meshing fails, or the structural solver fails.
pub(crate) fn execute_fea_solve(input: FeaSolveInput) -> Result<FeaSolveOutput, AppError> {
    if input
        .cancel
        .as_deref()
        .is_some_and(|c| c.load(Ordering::Relaxed))
    {
        return Err(AppError::Render("FEA solve cancelled by user".to_string()));
    }

    let body_state = input
        .eval
        .bodies
        .get(&input.target_bid)
        .or_else(|| input.eval.bodies.values().next())
        .ok_or_else(|| AppError::Render("no solid body in evaluation for FEA".to_string()))?;

    let (bmin, bmax) = input.scene_bbox;
    let max_ext = (bmax[0] - bmin[0])
        .max(bmax[1] - bmin[1])
        .max(bmax[2] - bmin[2])
        .max(1.0);
    let target_edge_mm = (max_ext / 4.0).clamp(4.0, 20.0);

    let setup = input.setup;
    let mat = IsotropicMaterial {
        youngs_modulus_mpa: setup.youngs_modulus_mpa.max(1.0),
        poisson_ratio: setup.poissons_ratio.clamp(0.01, 0.49),
        density_kg_m3: setup.density_kg_m3.max(1.0),
        thermal_conductivity_w_mk: setup.thermal_conductivity_w_mk.max(0.01),
    };
    let elem_tag = match setup.element_order {
        ElementOrder::Tet4 => "Tet4",
        ElementOrder::Tet10Straight => "Tet10",
        ElementOrder::Tet10Curved => "Tet10Curved",
    };
    let solver_cfg = StaticSolverConfig {
        cancel: input.cancel.clone(),
        ..StaticSolverConfig::default()
    };
    let cpu = CpuClient::new(CpuDevice::new());
    let backend_label = "CPU FP64";

    if setup.study_kind == SimStudyKind::HAdaptive {
        let h_cfg = HAdaptiveConfig {
            initial_edge_mm: target_edge_mm,
            max_passes: 3,
            refinement_ratio: 0.72,
            target_rel_change: 0.05,
            cancel: input.cancel.clone(),
        };
        let model = &body_state.solid.model;
        let solid = body_state.solid.solid;
        let order = setup.element_order;
        let setup_ref = &setup;
        let fix_box = input.fixed_face_box;
        let load_box = input.load_face_box;
        let h_res = solve_h_adaptive_static::<CpuRuntime, _, _>(
            &h_cfg,
            &solver_cfg,
            &mat,
            |edge_mm| generate_tet_mesh_from_solid(model, solid, edge_mm, order),
            |mesh| {
                let (_, _, bc, loads) =
                    build_bcs_and_loads_for_mesh(&mesh.nodes, setup_ref, fix_box, load_box);
                Ok((vec![bc], loads, Vec::new()))
            },
            &cpu,
            DType::F64,
        )
        .map_err(|e| AppError::Render(format!("FEA h-adaptive solve failed: {e}")))?;

        let disp_mags = displacement_magnitudes_mm(&h_res.final_result.displacements_mm);
        let total_applied_load_n = Some(h_res.final_result.total_applied_load_n);
        let total_reaction_n = Some(h_res.final_result.total_reaction_n);
        let reaction_balance_residual_n = Some(h_res.final_result.reaction_balance_residual_n);
        return Ok(FeaSolveOutput {
            study_title: "h-Adaptive",
            backend_label,
            elem_tag,
            mesh: Arc::new(h_res.final_mesh),
            static_result: Some(Arc::new(h_res.final_result)),
            nodal_displacement_mag_mm: disp_mags,
            total_applied_load_n,
            total_reaction_n,
            reaction_balance_residual_n,
            buckling_load_factor: None,
            modal_frequencies_hz: Vec::new(),
            h_adaptive_steps: h_res.steps,
            possible_singularity: h_res.possible_singularity,
            setup_snapshot: setup,
        });
    }

    let tet_mesh = generate_tet_mesh_from_solid(
        &body_state.solid.model,
        body_state.solid.solid,
        target_edge_mm,
        setup.element_order,
    )
    .map_err(|e| AppError::Render(format!("FEA tet mesh failed: {e}")))?;

    let (fixed_nodes, load_nodes, bc, loads) = build_bcs_and_loads_for_mesh(
        &tet_mesh.nodes,
        &setup,
        input.fixed_face_box,
        input.load_face_box,
    );

    match setup.study_kind {
        SimStudyKind::Static => {
            let r = solve_tet_static_with_config::<CpuRuntime>(
                &tet_mesh,
                &mat,
                &[bc],
                &loads,
                &[],
                &solver_cfg,
                &cpu,
                DType::F64,
            )
            .map_err(|e| AppError::Render(format!("FEA static solve failed: {e}")))?;
            let disp_mags = displacement_magnitudes_mm(&r.displacements_mm);
            let total_applied_load_n = Some(r.total_applied_load_n);
            let total_reaction_n = Some(r.total_reaction_n);
            let reaction_balance_residual_n = Some(r.reaction_balance_residual_n);
            Ok(FeaSolveOutput {
                study_title: "Static",
                backend_label,
                elem_tag,
                mesh: Arc::new(tet_mesh),
                static_result: Some(Arc::new(r)),
                nodal_displacement_mag_mm: disp_mags,
                total_applied_load_n,
                total_reaction_n,
                reaction_balance_residual_n,
                buckling_load_factor: None,
                modal_frequencies_hz: Vec::new(),
                h_adaptive_steps: Vec::new(),
                possible_singularity: false,
                setup_snapshot: setup,
            })
        }
        SimStudyKind::Modal => {
            let r = solve_tet_modal_with_cancel::<CpuRuntime>(
                &tet_mesh,
                &mat,
                &[bc],
                4,
                input.cancel.clone(),
                &cpu,
                DType::F64,
            )
            .map_err(|e| AppError::Render(format!("FEA modal solve failed: {e}")))?;
            let disp_mags: Vec<f64> = r.mode_shapes.first().map_or_else(
                || vec![0.0; tet_mesh.nodes.len()],
                |mode| displacement_magnitudes_mm(mode),
            );
            Ok(FeaSolveOutput {
                study_title: "Modal",
                backend_label,
                elem_tag,
                mesh: Arc::new(tet_mesh),
                static_result: None,
                nodal_displacement_mag_mm: disp_mags,
                total_applied_load_n: None,
                total_reaction_n: None,
                reaction_balance_residual_n: None,
                buckling_load_factor: None,
                modal_frequencies_hz: r.frequencies_hz,
                h_adaptive_steps: Vec::new(),
                possible_singularity: false,
                setup_snapshot: setup,
            })
        }
        SimStudyKind::Buckling => {
            let static_r = solve_tet_static_with_config::<CpuRuntime>(
                &tet_mesh,
                &mat,
                std::slice::from_ref(&bc),
                &loads,
                &[],
                &solver_cfg,
                &cpu,
                DType::F64,
            )
            .map_err(|e| AppError::Render(format!("FEA pre-buckling static solve failed: {e}")))?;
            let buck_r = solve_tet_buckling_with_cancel::<CpuRuntime>(
                &tet_mesh,
                &mat,
                &[bc],
                &loads,
                &[],
                3,
                input.cancel.clone(),
                &cpu,
                DType::F64,
            )
            .map_err(|e| AppError::Render(format!("FEA buckling solve failed: {e}")))?;
            let disp_mags = displacement_magnitudes_mm(&static_r.displacements_mm);
            let total_applied_load_n = Some(static_r.total_applied_load_n);
            let total_reaction_n = Some(static_r.total_reaction_n);
            let reaction_balance_residual_n = Some(static_r.reaction_balance_residual_n);
            let blf = buck_r.critical_load_factors.first().copied();
            Ok(FeaSolveOutput {
                study_title: "Buckling",
                backend_label,
                elem_tag,
                mesh: Arc::new(tet_mesh),
                static_result: Some(Arc::new(static_r)),
                nodal_displacement_mag_mm: disp_mags,
                total_applied_load_n,
                total_reaction_n,
                reaction_balance_residual_n,
                buckling_load_factor: blf,
                modal_frequencies_hz: Vec::new(),
                h_adaptive_steps: Vec::new(),
                possible_singularity: false,
                setup_snapshot: setup,
            })
        }
        SimStudyKind::Orthotropic => {
            let reg = MaterialRegistry::with_builtin_presets();
            let (ex, ey, ez, nu_xy, nu_yz, nu_xz, g_xy, g_yz, g_xz) = if let Some(m) =
                reg.solid_by_str(&setup.material_id)
                && let ElasticLaw::Orthotropic {
                    ex_pa,
                    ey_pa,
                    ez_pa,
                    nu_xy,
                    nu_yz,
                    nu_xz,
                    g_xy_pa,
                    g_yz_pa,
                    g_xz_pa,
                } = m.elastic
            {
                (
                    (ex_pa / 1e6).max(1.0),
                    (ey_pa / 1e6).max(1.0),
                    (ez_pa / 1e6).max(1.0),
                    nu_xy,
                    nu_yz,
                    nu_xz,
                    (g_xy_pa / 1e6).max(1.0),
                    (g_yz_pa / 1e6).max(1.0),
                    (g_xz_pa / 1e6).max(1.0),
                )
            } else {
                let e = setup.youngs_modulus_mpa.max(1.0);
                let nu = setup.poissons_ratio.clamp(0.05, 0.45);
                let g = e / (2.0 * (1.0 + nu));
                (
                    e,
                    e * 0.9,
                    e * 0.65,
                    nu,
                    nu * 0.85,
                    nu * 0.85,
                    g,
                    g * 0.75,
                    g * 0.75,
                )
            };
            let s = setup.yield_mpa.max(1.0);
            let ortho = OrthotropicMaterial {
                ex_mpa: ex,
                ey_mpa: ey,
                ez_mpa: ez,
                nu_xy,
                nu_yz,
                nu_xz,
                g_xy_mpa: g_xy,
                g_yz_mpa: g_yz,
                g_xz_mpa: g_xz,
                orientation_q: OrthotropicMaterial::identity_orientation(),
                xt_mpa: s,
                xc_mpa: s * 1.2,
                yt_mpa: s * 0.9,
                yc_mpa: s * 1.1,
                zt_mpa: s * 0.6,
                zc_mpa: s * 0.9,
                sxy_mpa: s * 0.55,
                syz_mpa: s * 0.45,
                sxz_mpa: s * 0.45,
            };
            let r = solve_tet_orthotropic_static::<CpuRuntime>(
                &tet_mesh,
                &ortho,
                &[bc],
                &loads,
                &[],
                None,
                &solver_cfg,
                &cpu,
                DType::F64,
            )
            .map_err(|e| AppError::Render(format!("FEA orthotropic solve failed: {e}")))?;
            let disp_mags = displacement_magnitudes_mm(&r.displacements_mm);
            let static_equiv = StaticFeaResult {
                displacements_mm: r.displacements_mm,
                element_von_mises_mpa: r.element_von_mises_mpa,
                nodal_stress_mpa: r.nodal_stress_mpa,
                max_displacement_mm: r.max_displacement_mm,
                max_von_mises_mpa: r.max_von_mises_mpa,
                equilibrium_residual: r.equilibrium_residual,
                reaction_forces_n: Vec::new(),
                total_reaction_n: [0.0; 3],
                total_applied_load_n: setup.load_force_n,
                reaction_balance_residual_n: 0.0,
            };
            Ok(FeaSolveOutput {
                study_title: "Orthotropic",
                backend_label,
                elem_tag,
                mesh: Arc::new(tet_mesh),
                static_result: Some(Arc::new(static_equiv)),
                nodal_displacement_mag_mm: disp_mags,
                total_applied_load_n: Some(setup.load_force_n),
                total_reaction_n: None,
                reaction_balance_residual_n: None,
                buckling_load_factor: None,
                modal_frequencies_hz: Vec::new(),
                h_adaptive_steps: Vec::new(),
                possible_singularity: false,
                setup_snapshot: setup,
            })
        }
        SimStudyKind::ThermoMech => {
            let t_ref = 20.0;
            let t_hot = t_ref + setup.delta_temp_c;
            let fixed_temps = vec![
                FixedTemperatureBc {
                    nodes: fixed_nodes,
                    temperature_c: t_ref,
                },
                FixedTemperatureBc {
                    nodes: load_nodes,
                    temperature_c: t_hot,
                },
            ];
            let spec = ThermalMechanicalSpec {
                cte_per_k: setup.cte_per_k,
                ref_temp_c: t_ref,
            };
            let r = solve_tet_thermomechanical::<CpuRuntime>(
                &tet_mesh,
                &mat,
                &spec,
                &fixed_temps,
                &[],
                &[],
                &[bc],
                &loads,
                &[],
                &cpu,
                DType::F64,
            )
            .map_err(|e| AppError::Render(format!("FEA thermomech solve failed: {e}")))?;
            let disp_mags = displacement_magnitudes_mm(&r.displacements_mm);
            let static_equiv = StaticFeaResult {
                displacements_mm: r.displacements_mm,
                element_von_mises_mpa: r.element_von_mises_mpa,
                nodal_stress_mpa: r.nodal_stress_mpa,
                max_displacement_mm: r.max_displacement_mm,
                max_von_mises_mpa: r.max_von_mises_mpa,
                equilibrium_residual: r.equilibrium_residual,
                reaction_forces_n: Vec::new(),
                total_reaction_n: [0.0; 3],
                total_applied_load_n: setup.load_force_n,
                reaction_balance_residual_n: 0.0,
            };
            Ok(FeaSolveOutput {
                study_title: "Thermo-Mech",
                backend_label,
                elem_tag,
                mesh: Arc::new(tet_mesh),
                static_result: Some(Arc::new(static_equiv)),
                nodal_displacement_mag_mm: disp_mags,
                total_applied_load_n: Some(setup.load_force_n),
                total_reaction_n: None,
                reaction_balance_residual_n: None,
                buckling_load_factor: None,
                modal_frequencies_hz: Vec::new(),
                h_adaptive_steps: Vec::new(),
                possible_singularity: false,
                setup_snapshot: setup,
            })
        }
        SimStudyKind::HAdaptive => Err(AppError::Render(
            "h-adaptive study handled before single-mesh branch".to_string(),
        )),
    }
}

#[inline]
fn displacement_magnitudes_mm(displacements: &[[f64; 3]]) -> Vec<f64> {
    displacements
        .iter()
        .map(|&u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
        .collect()
}

#[inline]
pub(super) fn von_mises_stress_mpa(s: [f64; 6]) -> f64 {
    let [sxx, syy, szz, txy, tyz, txz] = s;
    (0.5 * ((sxx - syy).powi(2)
        + (syy - szz).powi(2)
        + (szz - sxx).powi(2)
        + 6.0 * (txy * txy + tyz * tyz + txz * txz)))
        .max(0.0)
        .sqrt()
}

#[inline]
pub(super) fn max_principal_stress_mpa(s: [f64; 6]) -> f64 {
    let [sxx, syy, szz, sxy, syz, sxz] = s;
    let p1 = sxy * sxy + sxz * sxz + syz * syz;
    if p1 <= 1e-24 {
        return sxx.max(syy).max(szz);
    }
    let q = (sxx + syy + szz) / 3.0;
    let p2 = (sxx - q).powi(2) + (syy - q).powi(2) + (szz - q).powi(2) + 2.0 * p1;
    let p = (p2 / 6.0).sqrt();
    if !p.is_finite() || p <= 1e-18 {
        return q;
    }
    let inv_p = p.recip();
    let b00 = (sxx - q) * inv_p;
    let b11 = (syy - q) * inv_p;
    let b22 = (szz - q) * inv_p;
    let b01 = sxy * inv_p;
    let b02 = sxz * inv_p;
    let b12 = syz * inv_p;
    let det_b = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02)
        + b02 * (b01 * b12 - b11 * b02);
    let r = (0.5 * det_b).clamp(-1.0, 1.0);
    let phi = r.acos() / 3.0;
    q + 2.0 * p * phi.cos()
}

pub(super) fn map_nodal_scalars_to_scene_bodies(
    scene: &mut CadScene,
    tet_nodes: &[[f64; 3]],
    nodal_vals: &[f32],
) {
    if tet_nodes.is_empty() || nodal_vals.len() != tet_nodes.len() {
        return;
    }
    for body in scene.bodies.values_mut() {
        if !body.visible {
            continue;
        }
        let mut v_scalars = Vec::with_capacity(body.mesh.welded_positions.len());
        for &p in &body.mesh.welded_positions {
            let mut best = [(f64::INFINITY, 0.0_f32); 3];
            for (ni, &np) in tet_nodes.iter().enumerate() {
                let d2 = (p[0] - np[0]).powi(2) + (p[1] - np[1]).powi(2) + (p[2] - np[2]).powi(2);
                if d2 < best[2].0 {
                    best[2] = (d2, nodal_vals[ni]);
                    if best[2].0 < best[1].0 {
                        best.swap(1, 2);
                    }
                    if best[1].0 < best[0].0 {
                        best.swap(0, 1);
                    }
                }
            }
            let mut w_sum = 0.0_f64;
            let mut v_sum = 0.0_f64;
            for &(d2, val) in &best {
                if d2.is_finite() {
                    let w = 1.0 / (d2 + 1e-3);
                    w_sum += w;
                    v_sum += w * f64::from(val);
                }
            }
            let mapped = if w_sum > 0.0 {
                (v_sum / w_sum) as f32
            } else {
                0.0
            };
            v_scalars.push(mapped);
        }
        body.vertex_scalars = Some(v_scalars);
    }
}

pub(crate) fn extract_face_boundary_box(
    scene: &CadScene,
    set_name: &str,
) -> Option<([f64; 3], [f64; 3])> {
    let (face_idx, bid) = parse_face_set_name(set_name)?;
    let body = scene.bodies.get(&bid)?;
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    let mut has_pts = false;
    for (tri, fid) in body
        .mesh
        .welded_triangles
        .iter()
        .zip(body.mesh.triangle_faces.iter())
    {
        if fid.index() != face_idx {
            continue;
        }
        for &vi in tri {
            if let Some(&p) = body.mesh.welded_positions.get(vi) {
                has_pts = true;
                for k in 0..3 {
                    bmin[k] = bmin[k].min(p[k]);
                    bmax[k] = bmax[k].max(p[k]);
                }
            }
        }
    }
    has_pts.then_some((bmin, bmax))
}

pub(super) fn select_boundary_nodes_with_box(
    nodes: &[[f64; 3]],
    set_name: &str,
    is_fixed: bool,
    face_box: Option<([f64; 3], [f64; 3])>,
) -> BTreeSet<usize> {
    // 1. Face-mapped boundary conditions: `"Face N (Body M)"` maps picked face bounds to mesh nodes.
    if let Some((fmin, fmax)) = face_box {
        let max_span = (fmax[0] - fmin[0])
            .max(fmax[1] - fmin[1])
            .max(fmax[2] - fmin[2])
            .max(1.0);
        let tol = (max_span * 0.08).clamp(0.5, 4.0);
        let mut selected = BTreeSet::new();
        for (ni, &p) in nodes.iter().enumerate() {
            if p[0] >= fmin[0] - tol
                && p[0] <= fmax[0] + tol
                && p[1] >= fmin[1] - tol
                && p[1] <= fmax[1] + tol
                && p[2] >= fmin[2] - tol
                && p[2] <= fmax[2] + tol
            {
                selected.insert(ni);
            }
        }
        if is_fixed && selected.len() < 3 {
            let centroid = [
                0.5 * (fmin[0] + fmax[0]),
                0.5 * (fmin[1] + fmax[1]),
                0.5 * (fmin[2] + fmax[2]),
            ];
            let mut by_dist: Vec<(usize, f64)> = nodes
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let d2 = (p[0] - centroid[0]).powi(2)
                        + (p[1] - centroid[1]).powi(2)
                        + (p[2] - centroid[2]).powi(2);
                    (i, d2)
                })
                .collect();
            by_dist.sort_by(|a, b| a.1.total_cmp(&b.1));
            for (ni, _) in by_dist.into_iter().take(4) {
                selected.insert(ni);
            }
        }
        if !selected.is_empty() {
            return selected;
        }
    }

    let lower = set_name.trim().to_ascii_lowercase();
    let (axis, want_max) = if lower.contains("y-max") {
        (1_usize, true)
    } else if lower.contains("y-min") {
        (1_usize, false)
    } else if lower.contains("z-max") {
        (2_usize, true)
    } else if lower.contains("z-min") {
        (2_usize, false)
    } else if lower.contains("x-max") {
        (0_usize, true)
    } else if lower.contains("x-min") {
        (0_usize, false)
    } else {
        (0_usize, !is_fixed)
    };

    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &p in nodes {
        lo = lo.min(p[axis]);
        hi = hi.max(p[axis]);
    }
    let span = (hi - lo).max(1e-3);
    let mut selected = BTreeSet::new();
    for (ni, &p) in nodes.iter().enumerate() {
        let hit = if want_max {
            p[axis] >= hi - 0.15 * span
        } else {
            p[axis] <= lo + 0.15 * span
        };
        if hit {
            selected.insert(ni);
        }
    }
    if is_fixed && selected.len() < 3 {
        let mut ordered: Vec<(usize, f64)> = nodes
            .iter()
            .enumerate()
            .map(|(i, p)| (i, p[axis]))
            .collect();
        if want_max {
            ordered.sort_by(|a, b| b.1.total_cmp(&a.1));
        } else {
            ordered.sort_by(|a, b| a.1.total_cmp(&b.1));
        }
        for (ni, _) in ordered.into_iter().take(4) {
            selected.insert(ni);
        }
    }
    selected
}

pub(super) fn mesh_aabb(positions: &[[f64; 3]]) -> Option<([f64; 3], [f64; 3])> {
    if positions.is_empty() {
        return None;
    }
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for &p in positions {
        for k in 0..3 {
            bmin[k] = bmin[k].min(p[k]);
            bmax[k] = bmax[k].max(p[k]);
        }
    }
    Some((bmin, bmax))
}
