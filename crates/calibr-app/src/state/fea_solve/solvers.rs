//! FEA meshing and study solver drivers plus nodal field post-processing.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use calibr::features::{KernelSolid, PartEvaluation};
use calibr::model::BodyId;
use calibr::sim::{
    AnalysisImprintMap, BoltPreloadSpec, ContactPairResult, ContactPairSpec, ContactSolverConfig,
    ConvectionBc, DirichletBc, ElastoplasticConfig, ElementOrder, FixedTemperatureBc,
    HAdaptiveConfig, HAdaptiveStep, OrthotropicMaterial, PlasticMaterial, StaticFeaResult,
    StaticSolverConfig, SurfaceHeatFlux, TargetGeometry, TetMesh, ThermalMechanicalSpec,
    TieConstraint, generate_tet_mesh_from_solid, generate_tet_mesh_with_controls,
    solve_bolt_preload_static_multimaterial, solve_contact_static_multimaterial,
    solve_h_adaptive_static, solve_simp_topology, solve_static_study,
    solve_static_study_multimaterial, solve_tet_buckling_multimaterial,
    solve_tet_buckling_with_cancel, solve_tet_elastoplastic, solve_tet_modal_multimaterial,
    solve_tet_modal_with_cancel, solve_tet_orthotropic_static, solve_tet_static_multimaterial,
    solve_tet_static_with_config, solve_tet_thermal_multimaterial,
    solve_tet_thermal_with_convections, solve_tet_thermomechanical,
};
use calibr::view::CadScene;
use matlr::{ElasticLaw, MaterialRegistry};
use numr::dtype::DType;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

use super::super::{
    SimBoltPreloadItem, SimContactMode, SimSetupState, SimStudyKind, SimTargetRegion,
    SimThermalBcKind,
};
use super::mesh_and_bcs::{
    FaceLoadGeometry, build_bcs_and_loads_for_mesh_inner, extract_mesh_regions_and_controls,
    mesh_aabb, normalize_vec3, select_boundary_nodes_with_mesh_and_box, target_centroid_and_normal,
    target_geometry_for_region,
};
use super::multibody::{
    build_bcs_and_loads_for_multibody_mesh, build_contact_pairs_for_multibody_mesh,
    build_static_study_specs_multibody, collect_solid_bodies, collect_thermal_bcs_multibody,
    mesh_all_solid_bodies,
};
use crate::error::AppError;

#[derive(Debug, Clone)]
pub(crate) struct FeaSolveInput {
    pub(crate) eval: Arc<PartEvaluation>,
    pub(crate) target_bid: BodyId,
    pub(crate) scene_bbox: ([f64; 3], [f64; 3]),
    pub(crate) fixed_face_box: Option<([f64; 3], [f64; 3])>,
    pub(crate) load_face_box: Option<([f64; 3], [f64; 3])>,
    pub(crate) load_face_geom: Option<FaceLoadGeometry>,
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
    pub(crate) net_applied_moment_nm: Option<[f64; 3]>,
    pub(crate) net_reaction_moment_nm: Option<[f64; 3]>,
    pub(crate) moment_balance_residual_n_m: Option<f64>,
    pub(crate) buckling_load_factor: Option<f64>,
    pub(crate) modal_frequencies_hz: Vec<f64>,
    pub(crate) h_adaptive_steps: Vec<HAdaptiveStep>,
    pub(crate) possible_singularity: bool,
    pub(crate) temperatures_c: Option<Vec<f64>>,
    pub(crate) thermal_min_temp_c: Option<f64>,
    pub(crate) thermal_max_temp_c: Option<f64>,
    pub(crate) simp_densities: Vec<f64>,
    pub(crate) simp_initial_compliance: Option<f64>,
    pub(crate) simp_final_compliance: Option<f64>,
    pub(crate) simp_iterations: Option<usize>,
    pub(crate) contact_pair_results: Vec<ContactPairResult>,
    pub(crate) contact_iterations: Option<usize>,
    pub(crate) contact_converged: Option<bool>,
    pub(crate) bolt_closure_mm: Vec<f64>,
    pub(crate) bolt_final_axial_force_n: Vec<f64>,
    pub(crate) flange_clamping_force_n: Option<f64>,
    pub(crate) flange_separated: Option<bool>,
    pub(crate) nodal_plastic_strain: Vec<f64>,
    pub(crate) max_plastic_strain: Option<f64>,
    pub(crate) elastoplastic_converged: Option<bool>,
    pub(crate) setup_snapshot: SimSetupState,
}

impl FeaSolveOutput {
    fn new(
        study_title: &'static str,
        backend_label: &'static str,
        elem_tag: &'static str,
        mesh: Arc<TetMesh>,
        static_result: Option<Arc<StaticFeaResult>>,
        nodal_displacement_mag_mm: Vec<f64>,
        setup_snapshot: SimSetupState,
    ) -> Self {
        Self {
            study_title,
            backend_label,
            elem_tag,
            mesh,
            static_result,
            nodal_displacement_mag_mm,
            total_applied_load_n: None,
            total_reaction_n: None,
            reaction_balance_residual_n: None,
            net_applied_moment_nm: None,
            net_reaction_moment_nm: None,
            moment_balance_residual_n_m: None,
            buckling_load_factor: None,
            modal_frequencies_hz: Vec::new(),
            h_adaptive_steps: Vec::new(),
            possible_singularity: false,
            temperatures_c: None,
            thermal_min_temp_c: None,
            thermal_max_temp_c: None,
            simp_densities: Vec::new(),
            simp_initial_compliance: None,
            simp_final_compliance: None,
            simp_iterations: None,
            contact_pair_results: Vec::new(),
            contact_iterations: None,
            contact_converged: None,
            bolt_closure_mm: Vec::new(),
            bolt_final_axial_force_n: Vec::new(),
            flange_clamping_force_n: None,
            flange_separated: None,
            nodal_plastic_strain: Vec::new(),
            max_plastic_strain: None,
            elastoplastic_converged: None,
            setup_snapshot,
        }
    }

    #[must_use]
    pub(crate) fn peak_metric(&self) -> f32 {
        if let Some(static_res) = &self.static_result {
            static_res
                .nodal_stress_mpa
                .iter()
                .map(|&s| von_mises_stress_mpa(s) as f32)
                .fold(0.0_f32, f32::max)
        } else if let Some(max_t) = self.thermal_max_temp_c {
            max_t as f32
        } else if let Some(comp) = self.simp_final_compliance {
            comp as f32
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
    pub(crate) setup: SimSetupState,
}

/// Pure tetrahedral meshing output returned by [`execute_sim_mesh`] and applied onto [`StudioState`].
#[derive(Debug, Clone)]
pub(crate) struct SimMeshOutput {
    pub(crate) node_count: usize,
    pub(crate) element_count: usize,
    pub(crate) order_tag: &'static str,
    pub(crate) mesh: Arc<TetMesh>,
    pub(crate) surface_wireframe_lines: Vec<([f32; 3], [f32; 3])>,
}

/// Extracts deduplicated boundary surface triangle edges from `tet_mesh` in deterministic order.
fn extract_surface_wireframe_lines(tet_mesh: &TetMesh) -> Vec<([f32; 3], [f32; 3])> {
    let mut face_counts: BTreeMap<[usize; 3], usize> = BTreeMap::new();
    for elem in &tet_mesh.elements {
        if elem.len() < 4 {
            continue;
        }
        let corners = [elem[0], elem[1], elem[2], elem[3]];
        let face_tuples = [
            [corners[0], corners[1], corners[2]],
            [corners[0], corners[1], corners[3]],
            [corners[0], corners[2], corners[3]],
            [corners[1], corners[2], corners[3]],
        ];
        for mut tri in face_tuples {
            tri.sort_unstable();
            *face_counts.entry(tri).or_insert(0) += 1;
        }
    }

    let mut edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    for (tri, count) in face_counts {
        if count == 1 {
            edges.insert((tri[0], tri[1]));
            edges.insert((tri[1], tri[2]));
            edges.insert((tri[0], tri[2]));
        }
    }

    edges
        .into_iter()
        .filter_map(|(u, v)| {
            let a = tet_mesh.nodes.get(u)?;
            let b = tet_mesh.nodes.get(v)?;
            Some((
                [a[0] as f32, a[1] as f32, a[2] as f32],
                [b[0] as f32, b[1] as f32, b[2] as f32],
            ))
        })
        .collect()
}

/// Bounds the nominal tetrahedral target edge size (mm) to resolve thin spans consistently across
/// live Study runs, parametric Design Studies, and Assistant closed-loop optimization.
#[must_use]
pub(crate) fn effective_fea_target_edge_mm(
    sim_target_edge_mm: f64,
    bbox_min: [f64; 3],
    bbox_max: [f64; 3],
) -> f64 {
    let dx = (bbox_max[0] - bbox_min[0]).abs();
    let dy = (bbox_max[1] - bbox_min[1]).abs();
    let dz = (bbox_max[2] - bbox_min[2]).abs();
    let bounded = if dx.is_finite() && dy.is_finite() && dz.is_finite() {
        let min_span = dx.max(1.0).min(dy.max(1.0)).min(dz.max(1.0));
        let max_ext = dx.max(dy).max(dz).max(1.0);
        (min_span * 0.45)
            .max(1.5)
            .min(max_ext * 0.12)
            .clamp(1.5, 16.0)
    } else {
        10.0
    };
    if sim_target_edge_mm.is_finite() && sim_target_edge_mm > 0.0 {
        sim_target_edge_mm.min(bounded)
    } else {
        bounded
    }
}

/// Pure tetrahedral mesh generator shared by synchronous tests and non-blocking background UI dispatch.
///
/// # Errors
///
/// Returns [`AppError`] if no solid body exists in `input.eval` or tetrahedral meshing fails.
pub(crate) fn execute_sim_mesh(input: SimMeshInput) -> Result<SimMeshOutput, AppError> {
    let (bmin, bmax) = input.scene_bbox;
    let target_edge_mm = effective_fea_target_edge_mm(f64::INFINITY, bmin, bmax);

    let mut setup = input.setup;
    setup.element_order = input.element_order;
    setup.reconcile_legacy_sync();
    let multi =
        mesh_all_solid_bodies(&input.eval, input.target_bid, target_edge_mm, &setup, false)?;

    let order_tag = match input.element_order {
        ElementOrder::Tet4 => "Tet4",
        ElementOrder::Tet10Straight => "Tet10",
        ElementOrder::Tet10Curved => "Tet10Curved",
    };

    let surface_wireframe_lines = extract_surface_wireframe_lines(&multi.mesh);

    Ok(SimMeshOutput {
        node_count: multi.mesh.nodes.len(),
        element_count: multi.mesh.elements.len(),
        order_tag,
        mesh: Arc::new(multi.mesh),
        surface_wireframe_lines,
    })
}

#[allow(dead_code)]
pub(crate) fn execute_fea_solve(input: FeaSolveInput) -> Result<FeaSolveOutput, AppError> {
    if input
        .cancel
        .as_deref()
        .is_some_and(|c| c.load(Ordering::Relaxed))
    {
        return Err(AppError::Render("FEA solve cancelled by user".to_string()));
    }

    let solid_bodies = collect_solid_bodies(&input.eval, input.target_bid)?;
    let primary_body = solid_bodies[0].1;

    let (bmin, bmax) = input.scene_bbox;
    let target_edge_mm = effective_fea_target_edge_mm(f64::INFINITY, bmin, bmax);

    let mut setup = input.setup;
    setup.reconcile_legacy_sync();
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
        let body_bid = solid_bodies[0].0;
        let body_mat = setup.effective_material_for_body(body_bid);
        let mat = body_mat.to_isotropic_material();
        let (regions, controls) = extract_mesh_regions_and_controls(&setup, &primary_body.solid)?;
        let h_cfg = HAdaptiveConfig {
            initial_edge_mm: target_edge_mm,
            max_passes: 3,
            refinement_ratio: 0.72,
            target_rel_change: 0.05,
            cancel: input.cancel.clone(),
        };
        let model = &primary_body.solid.model;
        let solid = primary_body.solid.solid;
        let order = setup.element_order;
        let setup_ref = &setup;
        let fix_box = input.fixed_face_box;
        let load_box = input.load_face_box;
        let load_geom = input.load_face_geom.clone();
        let solid_ref = &primary_body.solid;
        let regions_ref = &regions;
        let controls_ref = &controls;
        let h_res = solve_h_adaptive_static::<CpuRuntime, _, _>(
            &h_cfg,
            &solver_cfg,
            &mat,
            |edge_mm| {
                if !regions_ref.is_empty() || !controls_ref.is_empty() {
                    generate_tet_mesh_with_controls(
                        model,
                        solid,
                        edge_mm,
                        order,
                        regions_ref,
                        controls_ref,
                    )
                    .map(|(m, _)| m)
                } else {
                    generate_tet_mesh_from_solid(model, solid, edge_mm, order)
                }
            },
            |mesh| {
                let (_, _, bc, loads) = build_bcs_and_loads_for_mesh_inner(
                    Some(mesh),
                    Some(solid_ref),
                    None,
                    &mesh.nodes,
                    setup_ref,
                    fix_box,
                    load_box,
                    load_geom.clone(),
                );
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
        let mut out = FeaSolveOutput::new(
            "h-Adaptive",
            backend_label,
            elem_tag,
            Arc::new(h_res.final_mesh),
            Some(Arc::new(h_res.final_result)),
            disp_mags,
            setup,
        );
        out.total_applied_load_n = total_applied_load_n;
        out.total_reaction_n = total_reaction_n;
        out.reaction_balance_residual_n = reaction_balance_residual_n;
        out.h_adaptive_steps = h_res.steps;
        out.possible_singularity = h_res.possible_singularity;
        return Ok(out);
    }

    let weld_interfaces = setup.study_kind != SimStudyKind::Contact;
    let multi = mesh_all_solid_bodies(
        &input.eval,
        input.target_bid,
        target_edge_mm,
        &setup,
        weld_interfaces,
    )?;

    if setup.study_kind == SimStudyKind::Static {
        let (support_specs, load_specs, restrained_nodes) =
            build_static_study_specs_multibody(&setup, &multi.parts, &multi.mesh)?;
        let filtered_ties: Vec<TieConstraint> = multi
            .tie_constraints
            .iter()
            .copied()
            .filter(|tie| !restrained_nodes.contains(&tie.slave_node))
            .collect();
        let study_res = if multi.parts.len() == 1 {
            solve_static_study::<CpuRuntime>(
                &multi.mesh,
                multi.parts[0].imprint.as_ref(),
                Some(&multi.parts[0].solid.model),
                &multi.materials[0],
                &support_specs,
                &load_specs,
                &solver_cfg,
                &cpu,
                DType::F64,
            )
        } else {
            solve_static_study_multimaterial::<CpuRuntime>(
                &multi.mesh,
                None,
                None,
                &multi.materials,
                &multi.elem_mat_ids,
                &filtered_ties,
                &support_specs,
                &load_specs,
                &solver_cfg,
                &cpu,
                DType::F64,
            )
        }
        .map_err(|e| AppError::Render(format!("FEA static study solve failed: {e}")))?;
        let r = study_res.static_result;
        let disp_mags = displacement_magnitudes_mm(&r.displacements_mm);
        let total_applied_load_n = Some(r.total_applied_load_n);
        let total_reaction_n = Some(r.total_reaction_n);
        let reaction_balance_residual_n = Some(r.reaction_balance_residual_n);
        let mut out = FeaSolveOutput::new(
            "Static",
            backend_label,
            elem_tag,
            Arc::new(multi.mesh),
            Some(Arc::new(r)),
            disp_mags,
            setup,
        );
        out.total_applied_load_n = total_applied_load_n;
        out.total_reaction_n = total_reaction_n;
        out.reaction_balance_residual_n = reaction_balance_residual_n;
        out.net_applied_moment_nm = Some(study_res.net_applied_moment_nm);
        out.net_reaction_moment_nm = Some(study_res.net_reaction_moment_nm);
        out.moment_balance_residual_n_m = Some(study_res.moment_balance_residual_nm);
        return Ok(out);
    }

    let tet_mesh = multi.mesh;
    let materials = multi.materials;
    let elem_mat_ids = multi.elem_mat_ids;
    let primary_part = &multi.parts[0];
    let mat = materials[0];
    let primary_yield_mpa = primary_part.yield_mpa;
    let primary_cte = primary_part.cte_per_k;
    let (fixed_nodes, load_nodes, bc, loads) = if multi.parts.len() == 1 {
        build_bcs_and_loads_for_mesh_inner(
            Some(&tet_mesh),
            Some(primary_part.solid),
            primary_part.imprint.as_ref(),
            &tet_mesh.nodes,
            &setup,
            input.fixed_face_box,
            input.load_face_box,
            input.load_face_geom,
        )
    } else {
        build_bcs_and_loads_for_multibody_mesh(
            &multi.parts,
            &tet_mesh,
            &setup,
            input.fixed_face_box,
            input.load_face_box,
            input.load_face_geom,
        )
    };
    let net_applied_n = loads.iter().fold([0.0_f64; 3], |acc, l| {
        [
            acc[0] + l.force_n[0],
            acc[1] + l.force_n[1],
            acc[2] + l.force_n[2],
        ]
    });

    match setup.study_kind {
        SimStudyKind::Static => Err(AppError::Render(
            "static study handled by solve_static_study".to_string(),
        )),
        SimStudyKind::Modal => {
            let r = if materials.len() > 1 {
                solve_tet_modal_multimaterial::<CpuRuntime>(
                    &tet_mesh,
                    &materials,
                    &elem_mat_ids,
                    &[bc],
                    4,
                    input.cancel.clone(),
                    &cpu,
                    DType::F64,
                )
            } else {
                solve_tet_modal_with_cancel::<CpuRuntime>(
                    &tet_mesh,
                    &mat,
                    &[bc],
                    4,
                    input.cancel.clone(),
                    &cpu,
                    DType::F64,
                )
            }
            .map_err(|e| AppError::Render(format!("FEA modal solve failed: {e}")))?;
            let disp_mags: Vec<f64> = r.mode_shapes.first().map_or_else(
                || vec![0.0; tet_mesh.nodes.len()],
                |mode| displacement_magnitudes_mm(mode),
            );
            let mut out = FeaSolveOutput::new(
                "Modal",
                backend_label,
                elem_tag,
                Arc::new(tet_mesh),
                None,
                disp_mags,
                setup,
            );
            out.modal_frequencies_hz = r.frequencies_hz;
            Ok(out)
        }
        SimStudyKind::Buckling => {
            let static_r = if materials.len() > 1 {
                solve_tet_static_multimaterial::<CpuRuntime>(
                    &tet_mesh,
                    &materials,
                    &elem_mat_ids,
                    std::slice::from_ref(&bc),
                    &loads,
                    &[],
                    &solver_cfg,
                    &cpu,
                    DType::F64,
                )
            } else {
                solve_tet_static_with_config::<CpuRuntime>(
                    &tet_mesh,
                    &mat,
                    std::slice::from_ref(&bc),
                    &loads,
                    &[],
                    &solver_cfg,
                    &cpu,
                    DType::F64,
                )
            }
            .map_err(|e| AppError::Render(format!("FEA pre-buckling static solve failed: {e}")))?;
            let buck_r = if materials.len() > 1 {
                solve_tet_buckling_multimaterial::<CpuRuntime>(
                    &tet_mesh,
                    &materials,
                    &elem_mat_ids,
                    &[bc],
                    &loads,
                    &[],
                    3,
                    input.cancel.clone(),
                    &cpu,
                    DType::F64,
                )
            } else {
                solve_tet_buckling_with_cancel::<CpuRuntime>(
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
            }
            .map_err(|e| AppError::Render(format!("FEA buckling solve failed: {e}")))?;
            let disp_mags = displacement_magnitudes_mm(&static_r.displacements_mm);
            let total_applied_load_n = Some(static_r.total_applied_load_n);
            let total_reaction_n = Some(static_r.total_reaction_n);
            let reaction_balance_residual_n = Some(static_r.reaction_balance_residual_n);
            let blf = buck_r.critical_load_factors.first().copied();
            let mut out = FeaSolveOutput::new(
                "Buckling",
                backend_label,
                elem_tag,
                Arc::new(tet_mesh),
                Some(Arc::new(static_r)),
                disp_mags,
                setup,
            );
            out.total_applied_load_n = total_applied_load_n;
            out.total_reaction_n = total_reaction_n;
            out.reaction_balance_residual_n = reaction_balance_residual_n;
            out.buckling_load_factor = blf;
            Ok(out)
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
            let s = primary_yield_mpa.max(1.0);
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
                total_applied_load_n: net_applied_n,
                reaction_balance_residual_n: 0.0,
            };
            let mut out = FeaSolveOutput::new(
                "Orthotropic",
                backend_label,
                elem_tag,
                Arc::new(tet_mesh),
                Some(Arc::new(static_equiv)),
                disp_mags,
                setup,
            );
            out.total_applied_load_n = Some(net_applied_n);
            Ok(out)
        }
        SimStudyKind::ThermoMech => {
            let t_ref = 20.0;
            let (mut fixed_temps, heat_fluxes, convections) =
                collect_thermal_bcs_multibody(&setup, &multi.parts, &tet_mesh);
            if fixed_temps.is_empty() && heat_fluxes.is_empty() && convections.is_empty() {
                let t_hot = t_ref + setup.delta_temp_c;
                fixed_temps = vec![
                    FixedTemperatureBc {
                        nodes: fixed_nodes,
                        temperature_c: t_ref,
                    },
                    FixedTemperatureBc {
                        nodes: load_nodes,
                        temperature_c: t_hot,
                    },
                ];
            } else if fixed_temps.is_empty() && !fixed_nodes.is_empty() {
                fixed_temps.push(FixedTemperatureBc {
                    nodes: fixed_nodes,
                    temperature_c: t_ref,
                });
            }
            let spec = ThermalMechanicalSpec {
                cte_per_k: primary_cte,
                ref_temp_c: t_ref,
            };
            let r = solve_tet_thermomechanical::<CpuRuntime>(
                &tet_mesh,
                &mat,
                &spec,
                &fixed_temps,
                &heat_fluxes,
                &convections,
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
                total_applied_load_n: net_applied_n,
                reaction_balance_residual_n: 0.0,
            };
            let mut out = FeaSolveOutput::new(
                "Thermo-Mech",
                backend_label,
                elem_tag,
                Arc::new(tet_mesh),
                Some(Arc::new(static_equiv)),
                disp_mags,
                setup,
            );
            out.total_applied_load_n = Some(net_applied_n);
            out.temperatures_c = Some(r.temperatures_c);
            out.thermal_min_temp_c = Some(r.min_temp_c);
            out.thermal_max_temp_c = Some(r.max_temp_c);
            Ok(out)
        }
        SimStudyKind::Thermal => {
            let t_ref = 20.0;
            let (mut fixed_temps, heat_fluxes, convections) =
                collect_thermal_bcs_multibody(&setup, &multi.parts, &tet_mesh);
            if fixed_temps.is_empty() && !fixed_nodes.is_empty() {
                fixed_temps.push(FixedTemperatureBc {
                    nodes: fixed_nodes,
                    temperature_c: t_ref,
                });
            }
            if heat_fluxes.is_empty()
                && convections.is_empty()
                && fixed_temps.len() < 2
                && !load_nodes.is_empty()
            {
                fixed_temps.push(FixedTemperatureBc {
                    nodes: load_nodes,
                    temperature_c: t_ref + setup.delta_temp_c,
                });
            }
            if fixed_temps.is_empty()
                && convections
                    .iter()
                    .all(|c| c.h_w_m2k <= 0.0 || c.triangles.is_empty())
            {
                return Err(AppError::Cli(
                    "Thermal study requires at least one Fixed Temp or positive Convection boundary condition".to_string(),
                ));
            }
            let r = if materials.len() > 1 {
                solve_tet_thermal_multimaterial::<CpuRuntime>(
                    &tet_mesh,
                    &materials,
                    &elem_mat_ids,
                    &fixed_temps,
                    &heat_fluxes,
                    &convections,
                    &cpu,
                    DType::F64,
                )
            } else {
                solve_tet_thermal_with_convections::<CpuRuntime>(
                    &tet_mesh,
                    &mat,
                    &fixed_temps,
                    &heat_fluxes,
                    &convections,
                    &cpu,
                    DType::F64,
                )
            }
            .map_err(|e| AppError::Render(format!("FEA thermal solve failed: {e}")))?;
            let n_nodes = tet_mesh.nodes.len();
            let mut out = FeaSolveOutput::new(
                "Thermal",
                backend_label,
                elem_tag,
                Arc::new(tet_mesh),
                None,
                vec![0.0; n_nodes],
                setup,
            );
            out.temperatures_c = Some(r.temperatures_c);
            out.thermal_min_temp_c = Some(r.min_temp_c);
            out.thermal_max_temp_c = Some(r.max_temp_c);
            Ok(out)
        }
        SimStudyKind::Simp => {
            let simp_cfg = setup.simp_config.to_solver_config();
            let simp_r = solve_simp_topology::<CpuRuntime>(
                &tet_mesh,
                &mat,
                std::slice::from_ref(&bc),
                &loads,
                &[],
                &simp_cfg,
                &cpu,
                DType::F64,
            )
            .map_err(|e| AppError::Render(format!("FEA SIMP topology solve failed: {e}")))?;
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
            .map_err(|e| AppError::Render(format!("FEA SIMP reference solve failed: {e}")))?;
            let disp_mags = displacement_magnitudes_mm(&static_r.displacements_mm);
            let total_applied_load_n = Some(static_r.total_applied_load_n);
            let total_reaction_n = Some(static_r.total_reaction_n);
            let reaction_balance_residual_n = Some(static_r.reaction_balance_residual_n);
            let mut out = FeaSolveOutput::new(
                "SIMP Topology",
                backend_label,
                elem_tag,
                Arc::new(tet_mesh),
                Some(Arc::new(static_r)),
                disp_mags,
                setup,
            );
            out.total_applied_load_n = total_applied_load_n;
            out.total_reaction_n = total_reaction_n;
            out.reaction_balance_residual_n = reaction_balance_residual_n;
            out.simp_densities = simp_r.densities;
            out.simp_initial_compliance = Some(simp_r.initial_compliance);
            out.simp_final_compliance = Some(simp_r.final_compliance);
            out.simp_iterations = Some(simp_r.iterations);
            Ok(out)
        }
        SimStudyKind::Contact => {
            let contact_pairs =
                build_contact_pairs_for_multibody_mesh(&setup, &multi.parts, &tet_mesh);
            let contact_cfg = ContactSolverConfig::default();
            let r = solve_contact_static_multimaterial::<CpuRuntime>(
                &cpu,
                &tet_mesh,
                &materials,
                &elem_mat_ids,
                &[bc],
                &loads,
                &[],
                &contact_pairs,
                &contact_cfg,
                DType::F64,
            )
            .map_err(|e| AppError::Render(format!("FEA contact solve failed: {e}")))?;
            let disp_mags = displacement_magnitudes_mm(&r.static_result.displacements_mm);
            let total_applied_load_n = Some(r.static_result.total_applied_load_n);
            let total_reaction_n = Some(r.static_result.total_reaction_n);
            let reaction_balance_residual_n = Some(r.static_result.reaction_balance_residual_n);
            let mut out = FeaSolveOutput::new(
                "Contact",
                backend_label,
                elem_tag,
                Arc::new(tet_mesh),
                Some(Arc::new(r.static_result)),
                disp_mags,
                setup,
            );
            out.total_applied_load_n = total_applied_load_n;
            out.total_reaction_n = total_reaction_n;
            out.reaction_balance_residual_n = reaction_balance_residual_n;
            out.contact_pair_results = r.pair_results;
            out.contact_iterations = Some(r.iterations);
            out.contact_converged = Some(r.converged);
            Ok(out)
        }
        SimStudyKind::BoltPreload => {
            let orig_n_nodes = tet_mesh.nodes.len();
            let (work_mesh, bolt_specs) = prepare_bolt_preload_mesh_and_specs(
                &setup,
                &tet_mesh,
                primary_part.solid,
                primary_part.imprint.as_ref(),
                &bc,
            )?;
            let contact_cfg = ContactSolverConfig::default();
            let r = solve_bolt_preload_static_multimaterial::<CpuRuntime>(
                &cpu,
                &work_mesh,
                &materials,
                &elem_mat_ids,
                &[bc],
                &bolt_specs,
                &loads,
                &[],
                &[],
                &contact_cfg,
                DType::F64,
            )
            .map_err(|e| AppError::Render(format!("FEA bolt preload solve failed: {e}")))?;
            let mut service = r.service_step;
            service.displacements_mm.truncate(orig_n_nodes);
            service.nodal_stress_mpa.truncate(orig_n_nodes);
            service.reaction_forces_n.truncate(orig_n_nodes);
            let disp_mags = displacement_magnitudes_mm(&service.displacements_mm);
            let total_applied_load_n = Some(service.total_applied_load_n);
            let total_reaction_n = Some(service.total_reaction_n);
            let reaction_balance_residual_n = Some(service.reaction_balance_residual_n);
            let mut out = FeaSolveOutput::new(
                "Bolt Preload",
                backend_label,
                elem_tag,
                Arc::new(tet_mesh),
                Some(Arc::new(service)),
                disp_mags,
                setup,
            );
            out.total_applied_load_n = total_applied_load_n;
            out.total_reaction_n = total_reaction_n;
            out.reaction_balance_residual_n = reaction_balance_residual_n;
            out.bolt_closure_mm = r.bolt_pretension_closure_mm;
            out.bolt_final_axial_force_n = r.bolt_final_axial_force_n;
            out.flange_clamping_force_n = Some(r.flange_clamping_force_n);
            out.flange_separated = Some(r.flange_separated);
            out.contact_pair_results = r.contact_results;
            Ok(out)
        }
        SimStudyKind::Elastoplastic => {
            let et = if setup.plastic_config.tangent_modulus_mpa.is_finite() {
                setup
                    .plastic_config
                    .tangent_modulus_mpa
                    .clamp(0.0, mat.youngs_modulus_mpa * 0.99)
            } else {
                0.0
            };
            let plastic_mat = PlasticMaterial {
                elastic: mat,
                yield_stress_mpa: primary_yield_mpa.max(1.0),
                tangent_modulus_mpa: et,
            };
            let ep_cfg = ElastoplasticConfig {
                num_load_steps: setup.plastic_config.num_load_steps.clamp(1, 50),
                max_nr_iterations: 25,
                tol: 1e-6,
            };
            let r = solve_tet_elastoplastic::<CpuRuntime>(
                &cpu,
                &tet_mesh,
                &plastic_mat,
                &[bc],
                &loads,
                &[],
                &ep_cfg,
                DType::F64,
            )
            .map_err(|e| AppError::Render(format!("FEA elastoplastic solve failed: {e}")))?;
            let nodal_stress_mpa = average_element_tensors_to_nodes(
                tet_mesh.nodes.len(),
                &tet_mesh.elements,
                &r.element_cauchy_stress_mpa,
            );
            let nodal_plastic_strain = average_element_scalars_to_nodes(
                tet_mesh.nodes.len(),
                &tet_mesh.elements,
                &r.element_equivalent_plastic_strain,
            );
            let disp_mags = displacement_magnitudes_mm(&r.displacements_mm);
            let static_equiv = StaticFeaResult {
                displacements_mm: r.displacements_mm,
                element_von_mises_mpa: r.element_von_mises_mpa,
                nodal_stress_mpa,
                max_displacement_mm: r.max_displacement_mm,
                max_von_mises_mpa: r.max_von_mises_mpa,
                equilibrium_residual: r.load_step_history.last().map_or(0.0, |s| s.residual_norm),
                reaction_forces_n: Vec::new(),
                total_reaction_n: [0.0; 3],
                total_applied_load_n: net_applied_n,
                reaction_balance_residual_n: 0.0,
            };
            let mut out = FeaSolveOutput::new(
                "Elastoplastic",
                backend_label,
                elem_tag,
                Arc::new(tet_mesh),
                Some(Arc::new(static_equiv)),
                disp_mags,
                setup,
            );
            out.total_applied_load_n = Some(net_applied_n);
            out.nodal_plastic_strain = nodal_plastic_strain;
            out.max_plastic_strain = Some(r.max_plastic_strain);
            out.elastoplastic_converged = Some(r.converged);
            Ok(out)
        }
        SimStudyKind::HAdaptive => Err(AppError::Render(
            "h-adaptive study handled before single-mesh branch".to_string(),
        )),
    }
}

pub(super) fn resolve_region_nodes_and_tris(
    tet_mesh: &TetMesh,
    solid: &KernelSolid,
    imprint: Option<&AnalysisImprintMap>,
    region: &SimTargetRegion,
) -> (BTreeSet<usize>, Vec<[usize; 3]>) {
    if let Ok(target) = target_geometry_for_region(region, solid, tet_mesh, imprint) {
        let mut nodes = BTreeSet::new();
        let mut tris = Vec::new();
        match target {
            TargetGeometry::Faces(fids) => {
                for fid in fids {
                    let subfaces = imprint
                        .map(|imp| imp.subfaces_for_face(fid))
                        .unwrap_or_else(|| vec![fid]);
                    for sfid in subfaces {
                        if let Some(ft) = tet_mesh.boundary_face_tris.get(&sfid) {
                            for tri in ft {
                                tris.push(*tri);
                                nodes.extend(tri.iter().copied());
                            }
                        }
                        if let Some(fnodes) = tet_mesh.boundary_face_nodes.get(&sfid) {
                            nodes.extend(fnodes.iter().copied());
                        }
                    }
                }
                if !nodes.is_empty() {
                    return (nodes, tris);
                }
            }
            TargetGeometry::CircularPatch { .. } | TargetGeometry::RectPatch { .. } => {
                if let Some(reg) = target.localized_region()
                    && let Some(imp) = imprint
                    && let Some(idx) = imp.find_region_index(&reg)
                    && let Some(rt) = imp.region_tris.get(&idx)
                {
                    for tri in rt {
                        tris.push(*tri);
                        nodes.extend(tri.iter().copied());
                    }
                    if !nodes.is_empty() {
                        return (nodes, tris);
                    }
                }
            }
            TargetGeometry::Point { pos_mm } => {
                if let Some((ni, _)) = tet_mesh.nodes.iter().enumerate().min_by(|(_, a), (_, b)| {
                    let da = (a[0] - pos_mm[0]).powi(2)
                        + (a[1] - pos_mm[1]).powi(2)
                        + (a[2] - pos_mm[2]).powi(2);
                    let db = (b[0] - pos_mm[0]).powi(2)
                        + (b[1] - pos_mm[1]).powi(2)
                        + (b[2] - pos_mm[2]).powi(2);
                    da.total_cmp(&db)
                }) {
                    nodes.insert(ni);
                }
                return (nodes, tris);
            }
            TargetGeometry::AllBodies | TargetGeometry::Edges(_) | TargetGeometry::Vertices(_) => {
                for ft in tet_mesh.boundary_face_tris.values() {
                    for tri in ft {
                        tris.push(*tri);
                        nodes.extend(tri.iter().copied());
                    }
                }
                return (nodes, tris);
            }
            TargetGeometry::MeshRegion { nodes, triangles } => return (nodes, triangles),
        }
    }

    let label = region.primary_label();
    let nodes = select_boundary_nodes_with_mesh_and_box(
        Some(tet_mesh),
        Some(solid),
        imprint,
        &tet_mesh.nodes,
        &label,
        false,
        None,
    );
    let mut tris = Vec::new();
    for ft in tet_mesh.boundary_face_tris.values() {
        for tri in ft {
            if nodes.contains(&tri[0]) && nodes.contains(&tri[1]) && nodes.contains(&tri[2]) {
                tris.push(*tri);
            }
        }
    }
    (nodes, tris)
}

pub(super) fn collect_thermal_bcs(
    setup: &SimSetupState,
    tet_mesh: &TetMesh,
    solid: &KernelSolid,
    imprint: Option<&AnalysisImprintMap>,
) -> (
    Vec<FixedTemperatureBc>,
    Vec<SurfaceHeatFlux>,
    Vec<ConvectionBc>,
) {
    let mut fixed_temps = Vec::new();
    let mut heat_fluxes = Vec::new();
    let mut convections = Vec::new();
    for item in &setup.thermal_bcs {
        if !item.enabled || item.target.is_empty() {
            continue;
        }
        let (nodes, tris) = resolve_region_nodes_and_tris(tet_mesh, solid, imprint, &item.target);
        match item.kind {
            SimThermalBcKind::FixedTemp => {
                if !nodes.is_empty() {
                    fixed_temps.push(FixedTemperatureBc {
                        nodes,
                        temperature_c: item.temperature_c,
                    });
                }
            }
            SimThermalBcKind::HeatFlux => {
                if !tris.is_empty() {
                    heat_fluxes.push(SurfaceHeatFlux {
                        triangles: tris,
                        flux_w_m2: item.heat_flux_w_m2,
                    });
                }
            }
            SimThermalBcKind::Convection => {
                if !tris.is_empty() {
                    convections.push(ConvectionBc {
                        triangles: tris,
                        h_w_m2k: item.convection_h_w_m2k.max(0.0),
                        t_ambient_c: item.temperature_c,
                    });
                }
            }
        }
    }
    (fixed_temps, heat_fluxes, convections)
}

pub(super) fn build_contact_pairs_for_mesh(
    setup: &SimSetupState,
    tet_mesh: &TetMesh,
    solid: &KernelSolid,
    imprint: Option<&AnalysisImprintMap>,
) -> Vec<ContactPairSpec> {
    let sorted_tri_key = |a: usize, b: usize, c: usize| -> [usize; 3] {
        let mut k = [a, b, c];
        k.sort_unstable();
        k
    };
    let mut boundary_opp_node: BTreeMap<[usize; 3], (usize, usize)> = BTreeMap::new();
    for elem in &tet_mesh.elements {
        if elem.len() < 4 {
            continue;
        }
        let faces = [
            ([elem[0], elem[1], elem[2]], elem[3]),
            ([elem[0], elem[1], elem[3]], elem[2]),
            ([elem[1], elem[2], elem[3]], elem[0]),
            ([elem[2], elem[0], elem[3]], elem[1]),
        ];
        for (tri, opp) in faces {
            let key = sorted_tri_key(tri[0], tri[1], tri[2]);
            boundary_opp_node
                .entry(key)
                .and_modify(|e| e.0 += 1)
                .or_insert((1, opp));
        }
    }

    let mut pairs = Vec::new();
    for item in &setup.contacts {
        if !item.enabled || item.master_target.is_empty() || item.slave_target.is_empty() {
            continue;
        }
        let (_, master_tris) =
            resolve_region_nodes_and_tris(tet_mesh, solid, imprint, &item.master_target);
        let (slave_nodes, _) =
            resolve_region_nodes_and_tris(tet_mesh, solid, imprint, &item.slave_target);
        if master_tris.is_empty() || slave_nodes.is_empty() {
            continue;
        }
        let mut total_area = 0.0_f64;
        let mut tri_centroids = Vec::with_capacity(master_tris.len());
        for &[m0, m1, m2] in &master_tris {
            let mut master_face = [m0, m1, m2];
            let (Some(&p0), Some(&p1), Some(&p2)) = (
                tet_mesh.nodes.get(m0),
                tet_mesh.nodes.get(m1),
                tet_mesh.nodes.get(m2),
            ) else {
                continue;
            };
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let mut cross = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            if let Some(&(1, opp)) = boundary_opp_node.get(&sorted_tri_key(m0, m1, m2))
                && let Some(&p_opp) = tet_mesh.nodes.get(opp)
            {
                let to_opp = [p_opp[0] - p0[0], p_opp[1] - p0[1], p_opp[2] - p0[2]];
                let dot_opp = cross[0] * to_opp[0] + cross[1] * to_opp[1] + cross[2] * to_opp[2];
                if dot_opp > 0.0 {
                    master_face.swap(1, 2);
                    cross = [-cross[0], -cross[1], -cross[2]];
                }
            }
            let area =
                0.5 * (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
            total_area += area;
            let c = [
                (p0[0] + p1[0] + p2[0]) / 3.0,
                (p0[1] + p1[1] + p2[1]) / 3.0,
                (p0[2] + p1[2] + p2[2]) / 3.0,
            ];
            tri_centroids.push((master_face, c));
        }
        if tri_centroids.is_empty() {
            continue;
        }
        let area_per_node = (total_area / (slave_nodes.len() as f64)).max(1e-3);
        let friction_coeff = match item.mode {
            SimContactMode::Frictionless => 0.0,
            SimContactMode::Frictional => item.friction_coeff.max(0.0),
            SimContactMode::Bonded => 10.0,
        };
        let k_n = match item.mode {
            SimContactMode::Bonded => item.normal_stiffness_n_per_mm.max(1e5),
            _ => item.normal_stiffness_n_per_mm.max(1.0),
        };
        for s_node in slave_nodes {
            let Some(&sp) = tet_mesh.nodes.get(s_node) else {
                continue;
            };
            let best = tri_centroids
                .iter()
                .filter(|(m, _)| m[0] != s_node && m[1] != s_node && m[2] != s_node)
                .min_by(|(_, c1), (_, c2)| {
                    let d1 =
                        (sp[0] - c1[0]).powi(2) + (sp[1] - c1[1]).powi(2) + (sp[2] - c1[2]).powi(2);
                    let d2 =
                        (sp[0] - c2[0]).powi(2) + (sp[1] - c2[1]).powi(2) + (sp[2] - c2[2]).powi(2);
                    d1.total_cmp(&d2)
                });
            if let Some(&(master_face, _mc)) = best {
                pairs.push(ContactPairSpec {
                    slave_node: s_node,
                    master_face,
                    normal_stiffness_n_per_mm: k_n,
                    friction_coeff,
                    contact_area_mm2: area_per_node,
                });
            }
        }
    }
    pairs
}

fn prepare_bolt_preload_mesh_and_specs(
    setup: &SimSetupState,
    tet_mesh: &TetMesh,
    solid: &KernelSolid,
    imprint: Option<&AnalysisImprintMap>,
    bc: &DirichletBc,
) -> Result<(TetMesh, Vec<BoltPreloadSpec>), AppError> {
    let mut work_mesh = tet_mesh.clone();
    let active_bolts: Vec<SimBoltPreloadItem> = setup
        .bolt_preloads
        .iter()
        .filter(|b| b.enabled)
        .cloned()
        .collect();
    let effective_bolts = if active_bolts.is_empty() {
        let fallback_label = if setup.load_set.trim().is_empty() {
            "Z-max".to_owned()
        } else {
            setup.load_set.clone()
        };
        vec![SimBoltPreloadItem {
            target: SimTargetRegion::Faces(vec![fallback_label]),
            ..SimBoltPreloadItem::default()
        }]
    } else {
        active_bolts
    };

    let (bmin, bmax) = mesh_aabb(&work_mesh.nodes).unwrap_or(([0.0; 3], [1.0; 3]));
    let mesh_mid = [
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        0.5 * (bmin[2] + bmax[2]),
    ];

    let mut specs = Vec::with_capacity(effective_bolts.len());
    for bolt in effective_bolts {
        let tgt = target_geometry_for_region(&bolt.target, solid, &work_mesh, imprint).ok();
        let (centroid, face_normal) = tgt.as_ref().map_or((mesh_mid, [0.0, 0.0, 1.0]), |t| {
            target_centroid_and_normal(t, &work_mesh, imprint, solid)
        });
        let axis = normalize_vec3(bolt.bolt_axis.unwrap_or(face_normal), [0.0, 0.0, 1.0]);

        let mut upper_elems = Vec::new();
        let mut lower_elems = Vec::new();
        let mut cut_origin = centroid;
        for attempt in 0..2 {
            if attempt == 1 {
                cut_origin = mesh_mid;
            }
            upper_elems.clear();
            lower_elems.clear();
            for (ei, elem) in work_mesh.elements.iter().enumerate() {
                let mut ec = [0.0_f64; 3];
                let cnt = elem.len().max(1) as f64;
                for &ni in elem {
                    if let Some(&p) = work_mesh.nodes.get(ni) {
                        ec[0] += p[0] / cnt;
                        ec[1] += p[1] / cnt;
                        ec[2] += p[2] / cnt;
                    }
                }
                let proj = (ec[0] - cut_origin[0]) * axis[0]
                    + (ec[1] - cut_origin[1]) * axis[1]
                    + (ec[2] - cut_origin[2]) * axis[2];
                if proj >= 0.0 {
                    upper_elems.push(ei);
                } else {
                    lower_elems.push(ei);
                }
            }
            if !upper_elems.is_empty() && !lower_elems.is_empty() {
                break;
            }
        }

        if upper_elems.is_empty() || lower_elems.is_empty() {
            return Err(AppError::Render(
                "Bolt preload requires a mesh with at least 2 elements across the bolt cut plane"
                    .to_string(),
            ));
        }

        let mut upper_nodes = BTreeSet::new();
        let mut lower_nodes = BTreeSet::new();
        for &ei in &upper_elems {
            upper_nodes.extend(work_mesh.elements[ei].iter().copied());
        }
        for &ei in &lower_elems {
            lower_nodes.extend(work_mesh.elements[ei].iter().copied());
        }

        let mut split_map: BTreeMap<usize, usize> = BTreeMap::new();
        let mut split_node_pairs: Vec<(usize, usize)> = Vec::new();
        for &v in upper_nodes.intersection(&lower_nodes) {
            if bc.nodes.contains(&v) {
                continue;
            }
            if let Some(&pos) = work_mesh.nodes.get(v) {
                let v_upper = work_mesh.nodes.len();
                work_mesh.nodes.push(pos);
                split_map.insert(v, v_upper);
                split_node_pairs.push((v_upper, v));
            }
        }
        if split_node_pairs.is_empty() {
            return Err(AppError::Render(
                "Bolt preload cut plane produced zero free split node pairs".to_string(),
            ));
        }

        for &ei in &upper_elems {
            for ni in &mut work_mesh.elements[ei] {
                if let Some(&v_upper) = split_map.get(ni) {
                    *ni = v_upper;
                }
            }
        }

        specs.push(BoltPreloadSpec {
            pretension_force_n: bolt.preload_force_n.max(1.0),
            bolt_axis: axis,
            split_node_pairs,
            lock_stiffness_n_per_mm: bolt.lock_stiffness_n_per_mm.max(1.0),
        });
    }

    Ok((work_mesh, specs))
}

fn average_element_tensors_to_nodes(
    n_nodes: usize,
    elements: &[Vec<usize>],
    elem_tensors: &[[f64; 6]],
) -> Vec<[f64; 6]> {
    let mut sums = vec![[0.0_f64; 6]; n_nodes];
    let mut counts = vec![0_usize; n_nodes];
    for (elem, &tensor) in elements.iter().zip(elem_tensors.iter()) {
        for &ni in elem {
            if ni < n_nodes {
                for k in 0..6 {
                    sums[ni][k] += tensor[k];
                }
                counts[ni] += 1;
            }
        }
    }
    for (sum, &c) in sums.iter_mut().zip(counts.iter()) {
        if c > 0 {
            let inv = 1.0 / (c as f64);
            for v in sum.iter_mut() {
                *v *= inv;
            }
        }
    }
    sums
}

fn average_element_scalars_to_nodes(
    n_nodes: usize,
    elements: &[Vec<usize>],
    elem_scalars: &[f64],
) -> Vec<f64> {
    let mut sums = vec![0.0_f64; n_nodes];
    let mut counts = vec![0_usize; n_nodes];
    for (elem, &val) in elements.iter().zip(elem_scalars.iter()) {
        for &ni in elem {
            if ni < n_nodes {
                sums[ni] += val;
                counts[ni] += 1;
            }
        }
    }
    for (sum, &c) in sums.iter_mut().zip(counts.iter()) {
        if c > 0 {
            *sum /= c as f64;
        }
    }
    sums
}

#[inline]
fn displacement_magnitudes_mm(displacements: &[[f64; 3]]) -> Vec<f64> {
    displacements
        .iter()
        .map(|&u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
        .collect()
}

#[inline]
pub(in crate::state) fn von_mises_stress_mpa(s: [f64; 6]) -> f64 {
    let [sxx, syy, szz, txy, tyz, txz] = s;
    (0.5 * ((sxx - syy).powi(2)
        + (syy - szz).powi(2)
        + (szz - sxx).powi(2)
        + 6.0 * (txy * txy + tyz * tyz + txz * txz)))
        .max(0.0)
        .sqrt()
}

#[inline]
pub(in crate::state) fn max_principal_stress_mpa(s: [f64; 6]) -> f64 {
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

pub(in crate::state) fn map_nodal_scalars_to_scene_bodies(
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
