//! Structural tetrahedral meshing, real FP64 static FEA solving, and contour scalar mapping.

use std::collections::BTreeSet;

use calibr_features::{BodyRole, PartEvaluation};
use calibr_model::{BodyId, CstDocument};
use calibr_sim::{
    DirichletBc, ElementOrder, IsotropicMaterial, NodalLoad, StaticFeaResult, StaticSolverConfig,
    SurfaceTraction, TetMesh, compute_nodal_fos, generate_tet_mesh_from_solid,
    solve_tet_static_with_config,
};
use calibr_view::{CadScene, FeaPlotMode, FeaPostConfig, ScalarColorbar};
use numr::dtype::DType;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use serde::{Deserialize, Serialize};

use crate::error::StudioCoreError;

/// Summary metrics returned by [`crate::StudioCoreSession::run_fea`] for UI and JSON bridges.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebFeaSummary {
    /// Minimum nodal Factor of Safety relative to material yield strength.
    pub min_fos: f64,
    /// Peak nodal Von Mises equivalent stress in MPa.
    pub peak_vm_mpa: f64,
    /// Maximum Euclidean nodal displacement magnitude in millimeters.
    pub max_disp_mm: f64,
    /// Number of tetrahedral volume elements in the FEA mesh.
    pub elements: usize,
    /// Number of nodes in the FEA mesh.
    pub nodes: usize,
    /// Resolved engineering material designation used for the solve.
    pub material: String,
}

/// Serializable FEA contour and summary payload transferred between Web Worker and main-thread sessions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaTransferSnapshot {
    /// Target [`BodyId`] raw index receiving [`Self::vertex_scalars`].
    pub body_id: u64,
    /// Per-vertex contour scalars aligned to `body.mesh.welded_positions`.
    pub vertex_scalars: Vec<f32>,
    /// Active scalar colorbar legend metadata.
    pub scalar_legend: ScalarColorbar,
    /// Active FEA post-processing configuration.
    pub fea_post: FeaPostConfig,
    /// Summary metrics matching the active FEA solve.
    pub summary: WebFeaSummary,
}

#[derive(Debug, Clone)]
pub(crate) struct CachedFeaState {
    pub(crate) body_id: BodyId,
    pub(crate) mesh: TetMesh,
    pub(crate) result: StaticFeaResult,
    pub(crate) yield_mpa: f64,
    pub(crate) summary: WebFeaSummary,
}

/// Parses a canonical FEA contour plot mode name.
///
/// # Errors
///
/// Returns [`StudioCoreError::InvalidInput`] when `mode` is unrecognized.
pub(crate) fn parse_fea_plot_mode(mode: &str) -> Result<FeaPlotMode, StudioCoreError> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "von_mises" | "vonmises" | "vm" => Ok(FeaPlotMode::VonMises),
        "fos" | "factor_of_safety" | "safety_factor" | "sf" => Ok(FeaPlotMode::FactorOfSafety),
        "displacement" | "disp" => Ok(FeaPlotMode::Displacement),
        other => Err(StudioCoreError::InvalidInput(format!(
            "unknown FEA plot mode '{other}' (expected von_mises, fos, displacement)"
        ))),
    }
}

/// Returns the canonical string label for supported web FEA plot modes.
#[must_use]
pub(crate) const fn fea_plot_mode_name(mode: FeaPlotMode) -> &'static str {
    match mode {
        FeaPlotMode::FactorOfSafety => "fos",
        FeaPlotMode::Displacement => "displacement",
        _ => "von_mises",
    }
}

/// Resolves isotropic material constants and yield strength from the active document configuration.
#[must_use]
pub(crate) fn resolve_document_material(doc: &CstDocument) -> (String, IsotropicMaterial, f64) {
    let active_id = doc.header().active_config;
    let raw_material = active_id
        .and_then(|cid| doc.configs().into_iter().find(|c| c.id == cid))
        .and_then(|c| c.material.clone())
        .or_else(|| doc.configs().into_iter().find_map(|c| c.material.clone()));

    let Some(raw) = raw_material else {
        return ("6061-T6 Aluminum".to_string(), al_6061_t6_material(), 276.0);
    };

    let lower = raw.trim().to_ascii_lowercase();
    if lower.contains("5052") {
        (
            "5052-H32 Aluminum".to_string(),
            IsotropicMaterial {
                youngs_modulus_mpa: 70_300.0,
                poisson_ratio: 0.33,
                density_kg_m3: 2_680.0,
                thermal_conductivity_w_mk: 138.0,
            },
            193.0,
        )
    } else if lower.contains("7075") {
        (
            "7075-T6 Aluminum".to_string(),
            IsotropicMaterial {
                youngs_modulus_mpa: 71_700.0,
                poisson_ratio: 0.33,
                density_kg_m3: 2_810.0,
                thermal_conductivity_w_mk: 130.0,
            },
            503.0,
        )
    } else if lower.contains("6061") || lower.contains("aluminum") || lower.starts_with("al") {
        ("6061-T6 Aluminum".to_string(), al_6061_t6_material(), 276.0)
    } else if lower.contains("steel")
        || lower.contains("4140")
        || lower.contains("304")
        || lower.contains("1018")
        || lower.contains("iron")
    {
        (raw, IsotropicMaterial::steel(), 250.0)
    } else if lower.contains("abs")
        || lower.contains("nylon")
        || lower.contains("poly")
        || lower.contains("plastic")
    {
        (
            raw,
            IsotropicMaterial {
                youngs_modulus_mpa: 2_300.0,
                poisson_ratio: 0.37,
                density_kg_m3: 1_050.0,
                thermal_conductivity_w_mk: 0.2,
            },
            42.0,
        )
    } else {
        (raw, al_6061_t6_material(), 276.0)
    }
}

const fn al_6061_t6_material() -> IsotropicMaterial {
    IsotropicMaterial {
        youngs_modulus_mpa: 68_900.0,
        poisson_ratio: 0.33,
        density_kg_m3: 2_700.0,
        thermal_conductivity_w_mk: 167.0,
    }
}

/// Solves a real FP64 linear static tetrahedral FEA study on the primary solid body and applies
/// the requested scalar contour plot to `scene`.
///
/// # Errors
///
/// Returns [`StudioCoreError`] when no closed solid exists, inputs are invalid, meshing fails,
/// or the linear static solver fails.
pub(crate) fn run_fea_study(
    doc: &CstDocument,
    eval: &PartEvaluation,
    scene: &mut CadScene,
    plot_mode_str: &str,
    load_n: f64,
) -> Result<CachedFeaState, StudioCoreError> {
    if !load_n.is_finite() || load_n.abs() <= 1e-12 {
        return Err(StudioCoreError::InvalidInput(
            "FEA load_n must be finite and non-zero".to_string(),
        ));
    }
    let plot_mode = parse_fea_plot_mode(plot_mode_str)?;

    if eval.bodies.is_empty() {
        return Err(StudioCoreError::EmptyScene);
    }
    let Some((&primary_bid, primary_body)) = eval
        .bodies
        .iter()
        .find(|(_, body)| body.open_shell.is_none() && body.role != BodyRole::Hole)
    else {
        return Err(StudioCoreError::InvalidInput(
            "structural FEA requires at least one closed solid body".to_string(),
        ));
    };

    let (bmin, bmax) = scene
        .bodies
        .get(&primary_bid)
        .and_then(|sb| sb.local_aabb)
        .or_else(|| scene.bounding_box())
        .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
    let dx = (bmax[0] - bmin[0]).abs().max(1.0);
    let dy = (bmax[1] - bmin[1]).abs().max(1.0);
    let dz = (bmax[2] - bmin[2]).abs().max(1.0);
    let min_span = dx.min(dy).min(dz);
    let max_ext = dx.max(dy).max(dz);
    let base_edge_mm = (min_span * 0.45)
        .max(3.0)
        .min(max_ext * 0.14)
        .clamp(3.0, 14.0);

    let mut mesh = None;
    let mut last_mesh_err = None;
    for scale in [1.0_f64, 0.75, 0.55] {
        let edge_mm = (base_edge_mm * scale).max(2.0);
        match generate_tet_mesh_from_solid(
            &primary_body.solid.model,
            primary_body.solid.solid,
            edge_mm,
            ElementOrder::Tet4,
        ) {
            Ok(m) => {
                mesh = Some(m);
                break;
            }
            Err(err) => {
                last_mesh_err = Some(err);
            }
        }
    }
    let mesh = match mesh {
        Some(m) => m,
        None => {
            if let Some(err) = last_mesh_err {
                return Err(err.into());
            }
            return Err(StudioCoreError::InvalidInput(
                "tetrahedral meshing failed".to_string(),
            ));
        }
    };

    let (axis, fixed_nodes, load_nodes) = select_cantilever_boundary_sets(&mesh)?;
    let bc = DirichletBc {
        nodes: fixed_nodes.clone(),
        fix_xyz: [true, true, true],
        prescribed_mm: [0.0, 0.0, 0.0],
    };

    let fz = if load_n > 0.0 { -load_n } else { load_n };
    let force_vec = if axis == 0 {
        [0.0, 0.0, fz]
    } else {
        [0.5 * load_n.abs(), 0.0, fz]
    };

    let (loads, tractions) = build_boundary_loads(&mesh, &fixed_nodes, &load_nodes, force_vec);
    let (material_name, material, yield_mpa) = resolve_document_material(doc);

    let cpu = CpuClient::new(CpuDevice::new());
    let solver_cfg = StaticSolverConfig::default();
    let result = solve_tet_static_with_config::<CpuRuntime>(
        &mesh,
        &material,
        &[bc],
        &loads,
        &tractions,
        &solver_cfg,
        &cpu,
        DType::F64,
    )?;

    let (_, min_fos) = compute_nodal_fos(&result, yield_mpa);
    let peak_vm_mpa = result
        .nodal_stress_mpa
        .iter()
        .map(|&s| von_mises_stress_mpa(s))
        .fold(0.0_f64, f64::max)
        .max(result.max_von_mises_mpa);
    let max_disp_mm = result.max_displacement_mm;

    let summary = WebFeaSummary {
        min_fos,
        peak_vm_mpa,
        max_disp_mm,
        elements: mesh.elements.len(),
        nodes: mesh.nodes.len(),
        material: material_name,
    };

    let cached = CachedFeaState {
        body_id: primary_bid,
        mesh,
        result,
        yield_mpa,
        summary,
    };
    apply_fea_plot_to_scene(scene, &cached, plot_mode);
    Ok(cached)
}

pub(crate) fn apply_fea_plot_to_scene(
    scene: &mut CadScene,
    cached: &CachedFeaState,
    plot_mode: FeaPlotMode,
) {
    scene.fea_post.plot_mode = plot_mode;
    let (_, min_fos) = compute_nodal_fos(&cached.result, cached.yield_mpa);
    let sf_badge = Some(min_fos.clamp(0.01, 99.9) as f32);

    let (nodal_vals, colorbar): (Vec<f32>, ScalarColorbar) = match plot_mode {
        FeaPlotMode::FactorOfSafety => {
            let (nodal_fos, _) = compute_nodal_fos(&cached.result, cached.yield_mpa);
            let vals: Vec<f32> = nodal_fos.into_iter().map(|v| v as f32).collect();
            let max_fos = (scene.fea_post.fos_threshold * 2.5).max(5.0) as f32;
            (
                vals,
                ScalarColorbar {
                    title: "FACTOR OF SAFETY".to_string(),
                    unit: "FOS".to_string(),
                    min_val: 0.0,
                    max_val: max_fos,
                    safety_factor: sf_badge,
                },
            )
        }
        FeaPlotMode::Displacement => {
            let vals: Vec<f32> = cached
                .result
                .displacements_mm
                .iter()
                .map(|&u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt() as f32)
                .collect();
            let peak = vals.iter().copied().fold(0.0_f32, f32::max);
            (
                vals,
                ScalarColorbar {
                    title: "DISPLACEMENT".to_string(),
                    unit: "mm".to_string(),
                    min_val: 0.0,
                    max_val: peak.max(1e-6),
                    safety_factor: sf_badge,
                },
            )
        }
        _ => {
            let vals: Vec<f32> = cached
                .result
                .nodal_stress_mpa
                .iter()
                .map(|&s| von_mises_stress_mpa(s) as f32)
                .collect();
            let peak = vals.iter().copied().fold(0.0_f32, f32::max);
            (
                vals,
                ScalarColorbar {
                    title: "VON MISES".to_string(),
                    unit: "MPa".to_string(),
                    min_val: 0.0,
                    max_val: peak.max(1e-3),
                    safety_factor: sf_badge,
                },
            )
        }
    };

    for (&bid, body) in &mut scene.bodies {
        if bid == cached.body_id {
            let mapped =
                map_nodal_scalars_idw(&body.mesh.welded_positions, &cached.mesh.nodes, &nodal_vals);
            body.set_vertex_scalars(Some(mapped));
        } else {
            body.set_vertex_scalars(None);
        }
    }
    scene.scalar_legend = Some(colorbar);
}

pub(crate) fn clear_fea_scene(scene: &mut CadScene) {
    for body in scene.bodies.values_mut() {
        body.set_vertex_scalars(None);
    }
    scene.scalar_legend = None;
    scene.fea_post = FeaPostConfig::default();
}

fn select_cantilever_boundary_sets(
    mesh: &TetMesh,
) -> Result<(usize, BTreeSet<usize>, BTreeSet<usize>), StudioCoreError> {
    if mesh.nodes.len() < 4 {
        return Err(StudioCoreError::InvalidInput(
            "FEA mesh has fewer than 4 nodes".to_string(),
        ));
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &p in &mesh.nodes {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let dx = (hi[0] - lo[0]).max(1e-3);
    let dz = (hi[2] - lo[2]).max(1e-3);
    let axes = if dz > dx * 1.5 { [2, 0] } else { [0, 2] };

    for axis in axes {
        let (lo_a, hi_a) = (lo[axis], hi[axis]);
        if let Some((fixed, loaded)) = pick_axis_boundary_sets(&mesh.nodes, axis, lo_a, hi_a) {
            return Ok((axis, fixed, loaded));
        }
    }

    Err(StudioCoreError::InvalidInput(
        "failed to resolve non-degenerate fixed and loaded FEA boundary faces".to_string(),
    ))
}

fn pick_axis_boundary_sets(
    nodes: &[[f64; 3]],
    axis: usize,
    lo: f64,
    hi: f64,
) -> Option<(BTreeSet<usize>, BTreeSet<usize>)> {
    let span = hi - lo;
    if !span.is_finite() || span <= 1e-6 {
        return None;
    }

    let mut fixed = BTreeSet::new();
    for frac in [0.04, 0.10, 0.18] {
        let tol = (span * frac).max(0.25);
        fixed.clear();
        for (ni, &p) in nodes.iter().enumerate() {
            if p[axis] <= lo + tol {
                fixed.insert(ni);
            }
        }
        if fixed.len() >= 3 && has_2d_spread(nodes, &fixed, axis, span) {
            break;
        }
    }

    if fixed.len() < 3 || !has_2d_spread(nodes, &fixed, axis, span) {
        return None;
    }

    let mut loaded = BTreeSet::new();
    for frac in [0.04, 0.10, 0.18] {
        let tol = (span * frac).max(0.25);
        loaded.clear();
        for (ni, &p) in nodes.iter().enumerate() {
            if !fixed.contains(&ni) && p[axis] >= hi - tol {
                loaded.insert(ni);
            }
        }
        if !loaded.is_empty() {
            break;
        }
    }

    if loaded.is_empty() {
        let mut ordered: Vec<(usize, f64)> = nodes
            .iter()
            .enumerate()
            .filter(|(ni, _)| !fixed.contains(ni))
            .map(|(ni, p)| (ni, p[axis]))
            .collect();
        ordered.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (ni, _) in ordered.into_iter().take(4) {
            loaded.insert(ni);
        }
    }

    if loaded.is_empty() {
        None
    } else {
        Some((fixed, loaded))
    }
}

fn has_2d_spread(nodes: &[[f64; 3]], set: &BTreeSet<usize>, fixed_axis: usize, span: f64) -> bool {
    let a1 = (fixed_axis + 1) % 3;
    let a2 = (fixed_axis + 2) % 3;
    let mut min1 = f64::INFINITY;
    let mut max1 = f64::NEG_INFINITY;
    let mut min2 = f64::INFINITY;
    let mut max2 = f64::NEG_INFINITY;
    for &ni in set {
        if let Some(&p) = nodes.get(ni) {
            min1 = min1.min(p[a1]);
            max1 = max1.max(p[a1]);
            min2 = min2.min(p[a2]);
            max2 = max2.max(p[a2]);
        }
    }
    let min_spread = (span * 1e-3).max(1e-3);
    (max1 - min1) > min_spread && (max2 - min2) > min_spread
}

fn build_boundary_loads(
    mesh: &TetMesh,
    fixed_nodes: &BTreeSet<usize>,
    load_nodes: &BTreeSet<usize>,
    total_force_n: [f64; 3],
) -> (Vec<NodalLoad>, Vec<SurfaceTraction>) {
    let load_tris: Vec<[usize; 3]> = mesh
        .boundary_triangles()
        .into_iter()
        .filter(|tri| {
            tri.iter().all(|ni| load_nodes.contains(ni))
                && tri.iter().all(|ni| !fixed_nodes.contains(ni))
        })
        .collect();

    let mut total_area = 0.0_f64;
    for &[ia, ib, ic] in &load_tris {
        if let (Some(&a), Some(&b), Some(&c)) =
            (mesh.nodes.get(ia), mesh.nodes.get(ib), mesh.nodes.get(ic))
        {
            let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let cx = e1[1] * e2[2] - e1[2] * e2[1];
            let cy = e1[2] * e2[0] - e1[0] * e2[2];
            let cz = e1[0] * e2[1] - e1[1] * e2[0];
            total_area += 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
        }
    }

    if !load_tris.is_empty() && total_area.is_finite() && total_area > 1e-6 {
        let inv = total_area.recip();
        return (
            Vec::new(),
            vec![SurfaceTraction {
                triangles: load_tris,
                traction_mpa: [
                    total_force_n[0] * inv,
                    total_force_n[1] * inv,
                    total_force_n[2] * inv,
                ],
            }],
        );
    }

    let n = load_nodes.len().max(1) as f64;
    let per_node = [
        total_force_n[0] / n,
        total_force_n[1] / n,
        total_force_n[2] / n,
    ];
    let nodal = load_nodes
        .iter()
        .copied()
        .map(|node| NodalLoad {
            node,
            force_n: per_node,
        })
        .collect();
    (nodal, Vec::new())
}

fn map_nodal_scalars_idw(
    surface_positions: &[[f64; 3]],
    tet_nodes: &[[f64; 3]],
    nodal_vals: &[f32],
) -> Vec<f32> {
    if tet_nodes.is_empty() || nodal_vals.len() != tet_nodes.len() {
        return vec![0.0; surface_positions.len()];
    }
    let mut out = Vec::with_capacity(surface_positions.len());
    for &p in surface_positions {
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
        out.push(mapped);
    }
    out
}

#[inline]
pub(crate) fn von_mises_stress_mpa(s: [f64; 6]) -> f64 {
    let [sxx, syy, szz, txy, tyz, txz] = s;
    (0.5 * ((sxx - syy).powi(2)
        + (syy - szz).powi(2)
        + (szz - sxx).powi(2)
        + 6.0 * (txy * txy + tyz * tyz + txz * txz)))
        .max(0.0)
        .sqrt()
}
