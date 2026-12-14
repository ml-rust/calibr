//! Static FEA solve input/output and the solve driver.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cadr::brep::{FaceId, FaceSignature, Surface, SurfaceKind};
use calibr::features::{BodyRole, BodyState, KernelSolid, PartEvaluation};
use calibr::model::{BodyId, EntityAnchor};
use calibr::sim::{
    AnalysisImprintMap, BoltPreloadSpec, ContactPairResult, ContactPairSpec, ContactSolverConfig,
    ConvectionBc, DirichletBc, ElastoplasticConfig, ElementOrder, FixedTemperatureBc,
    HAdaptiveConfig, HAdaptiveStep, IsotropicMaterial, LoadSpec, LocalizedRegionSpec,
    MeshControlSpec, NodalLoad, OrthotropicMaterial, PlasticMaterial, SimError, StaticFeaResult,
    StaticSolverConfig, SupportSpec, SurfaceHeatFlux, SurfaceTraction, TargetGeometry, TetMesh,
    ThermalMechanicalSpec, TieConstraint, generate_tet_mesh_from_solid,
    generate_tet_mesh_with_controls, solve_bolt_preload_static_multimaterial,
    solve_contact_static_multimaterial, solve_h_adaptive_static, solve_simp_topology,
    solve_static_study, solve_static_study_multimaterial, solve_tet_buckling_multimaterial,
    solve_tet_buckling_with_cancel, solve_tet_elastoplastic, solve_tet_modal_multimaterial,
    solve_tet_modal_with_cancel, solve_tet_orthotropic_static, solve_tet_static_multimaterial,
    solve_tet_static_with_config, solve_tet_thermal_multimaterial,
    solve_tet_thermal_with_convections, solve_tet_thermomechanical,
};
use calibr::view::CadScene;
use matlr::{ElasticLaw, MaterialRegistry};
use numr::dtype::DType;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

use super::{
    SimBoltPreloadItem, SimContactMode, SimLoadDirection, SimLoadKind, SimSetupState, SimStudyKind,
    SimSupportKind, SimTargetRegion, SimThermalBcKind,
};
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

fn normalize_vec3(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-12 && len.is_finite() {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        fallback
    }
}

/// Geometric properties of a selected CAD face set for load assembly and 3D glyph placement.
#[derive(Debug, Clone)]
pub(crate) struct FaceLoadGeometry {
    pub(crate) centroid: [f64; 3],
    pub(crate) normal: [f64; 3],
    pub(crate) area_mm2: f64,
    pub(crate) bounds: ([f64; 3], [f64; 3]),
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) perimeter_edges: Vec<([f64; 3], [f64; 3])>,
    pub(crate) triangles: Vec<[[f64; 3]; 3]>,
}

fn collect_boundary_edges_from_indexed_tris(
    positions: &[[f64; 3]],
    indexed_tris: &[[usize; 3]],
) -> Vec<([f64; 3], [f64; 3])> {
    let mut edge_counts: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for tri in indexed_tris {
        for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }
    edge_counts
        .into_iter()
        .filter(|&(_, count)| count == 1)
        .filter_map(|((a, b), _)| Some((*positions.get(a)?, *positions.get(b)?)))
        .collect()
}

/// Evaluates the area-weighted centroid, outward surface normal, surface area (`mm^2`), AABB,
/// perimeter boundary edges, and face triangles for `"Face N (Body M)"` or extremal axis sets.
pub(crate) fn face_geometry_metrics(scene: &CadScene, set_name: &str) -> Option<FaceLoadGeometry> {
    if let Some((face_idx, bid)) = parse_face_set_name(set_name) {
        let body = scene.bodies.get(&bid)?;
        let mut area2_sum = 0.0_f64;
        let mut weighted_c = [0.0_f64; 3];
        let mut weighted_n = [0.0_f64; 3];
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        let mut indexed_tris: Vec<[usize; 3]> = Vec::new();
        let mut triangles: Vec<[[f64; 3]; 3]> = Vec::new();
        for (tri, fid) in body
            .mesh
            .welded_triangles
            .iter()
            .zip(body.mesh.triangle_faces.iter())
        {
            if fid.index() != face_idx {
                continue;
            }
            let (Some(&p0), Some(&p1), Some(&p2)) = (
                body.mesh.welded_positions.get(tri[0]),
                body.mesh.welded_positions.get(tri[1]),
                body.mesh.welded_positions.get(tri[2]),
            ) else {
                continue;
            };
            indexed_tris.push(*tri);
            triangles.push([p0, p1, p2]);
            for p in [p0, p1, p2] {
                for k in 0..3 {
                    bmin[k] = bmin[k].min(p[k]);
                    bmax[k] = bmax[k].max(p[k]);
                }
            }
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let cross = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let area2 = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2])
                .sqrt()
                .max(1e-12);
            let tc = [
                (p0[0] + p1[0] + p2[0]) / 3.0,
                (p0[1] + p1[1] + p2[1]) / 3.0,
                (p0[2] + p1[2] + p2[2]) / 3.0,
            ];
            area2_sum += area2;
            for k in 0..3 {
                weighted_c[k] += tc[k] * area2;
                weighted_n[k] += cross[k];
            }
        }
        if area2_sum <= 0.0 {
            return None;
        }
        let inv = 1.0 / area2_sum;
        let centroid = [
            weighted_c[0] * inv,
            weighted_c[1] * inv,
            weighted_c[2] * inv,
        ];
        let perimeter_edges =
            collect_boundary_edges_from_indexed_tris(&body.mesh.welded_positions, &indexed_tris);
        return Some(FaceLoadGeometry {
            centroid,
            normal: normalize_vec3(weighted_n, [0.0, 0.0, 1.0]),
            area_mm2: 0.5 * area2_sum,
            bounds: (bmin, bmax),
            perimeter_edges,
            triangles,
        });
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
        return None;
    };

    #[derive(Clone)]
    struct FaceAccum {
        area2: f64,
        weighted_c: [f64; 3],
        weighted_n: [f64; 3],
        fmin: [f64; 3],
        fmax: [f64; 3],
        indexed_tris: Vec<[usize; 3]>,
        triangles: Vec<[[f64; 3]; 3]>,
    }

    let mut faces: BTreeMap<(BodyId, u32), FaceAccum> = BTreeMap::new();
    let mut global_min = [f64::INFINITY; 3];
    let mut global_max = [f64::NEG_INFINITY; 3];

    for (&bid, body) in &scene.bodies {
        if !body.visible {
            continue;
        }
        for (tri, fid) in body
            .mesh
            .welded_triangles
            .iter()
            .zip(body.mesh.triangle_faces.iter())
        {
            let (Some(&p0), Some(&p1), Some(&p2)) = (
                body.mesh.welded_positions.get(tri[0]),
                body.mesh.welded_positions.get(tri[1]),
                body.mesh.welded_positions.get(tri[2]),
            ) else {
                continue;
            };
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let cross = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let area2 = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2])
                .sqrt()
                .max(1e-12);
            let tc = [
                (p0[0] + p1[0] + p2[0]) / 3.0,
                (p0[1] + p1[1] + p2[1]) / 3.0,
                (p0[2] + p1[2] + p2[2]) / 3.0,
            ];
            for p in [p0, p1, p2] {
                for k in 0..3 {
                    global_min[k] = global_min[k].min(p[k]);
                    global_max[k] = global_max[k].max(p[k]);
                }
            }
            let entry = faces.entry((bid, fid.index())).or_insert(FaceAccum {
                area2: 0.0,
                weighted_c: [0.0; 3],
                weighted_n: [0.0; 3],
                fmin: [f64::INFINITY; 3],
                fmax: [f64::NEG_INFINITY; 3],
                indexed_tris: Vec::new(),
                triangles: Vec::new(),
            });
            entry.area2 += area2;
            entry.indexed_tris.push(*tri);
            entry.triangles.push([p0, p1, p2]);
            for k in 0..3 {
                entry.weighted_c[k] += tc[k] * area2;
                entry.weighted_n[k] += cross[k];
                for p in [p0, p1, p2] {
                    entry.fmin[k] = entry.fmin[k].min(p[k]);
                    entry.fmax[k] = entry.fmax[k].max(p[k]);
                }
            }
        }
    }

    if faces.is_empty() {
        return None;
    }

    let span = (global_max[axis] - global_min[axis]).max(1.0);
    let tol = (span * 1e-3).max(1e-2);
    let target_ext = if want_max {
        global_max[axis]
    } else {
        global_min[axis]
    };

    let mut flat_area = 0.0_f64;
    let mut flat_c = [0.0_f64; 3];
    let mut flat_n = [0.0_f64; 3];
    let mut flat_min = [f64::INFINITY; 3];
    let mut flat_max = [f64::NEG_INFINITY; 3];
    let mut flat_edges: Vec<([f64; 3], [f64; 3])> = Vec::new();
    let mut flat_tris: Vec<[[f64; 3]; 3]> = Vec::new();
    for ((bid, _), face) in &faces {
        let touches_ext = if want_max {
            face.fmax[axis] >= target_ext - tol
        } else {
            face.fmin[axis] <= target_ext + tol
        };
        let is_planar_at_ext = (face.fmax[axis] - face.fmin[axis]) <= tol;
        if touches_ext && is_planar_at_ext {
            flat_area += face.area2;
            for k in 0..3 {
                flat_c[k] += face.weighted_c[k];
                flat_n[k] += face.weighted_n[k];
                flat_min[k] = flat_min[k].min(face.fmin[k]);
                flat_max[k] = flat_max[k].max(face.fmax[k]);
            }
            if let Some(body) = scene.bodies.get(bid) {
                flat_edges.extend(collect_boundary_edges_from_indexed_tris(
                    &body.mesh.welded_positions,
                    &face.indexed_tris,
                ));
            }
            flat_tris.extend_from_slice(&face.triangles);
        }
    }

    let mut fallback_dir = [0.0_f64; 3];
    fallback_dir[axis] = if want_max { 1.0 } else { -1.0 };

    if flat_area > 0.0 {
        let inv = 1.0 / flat_area;
        let centroid = [flat_c[0] * inv, flat_c[1] * inv, flat_c[2] * inv];
        let mut n = normalize_vec3(flat_n, fallback_dir);
        if n[axis] * fallback_dir[axis] < 0.0 {
            n = [-n[0], -n[1], -n[2]];
        }
        return Some(FaceLoadGeometry {
            centroid,
            normal: n,
            area_mm2: 0.5 * flat_area,
            bounds: (flat_min, flat_max),
            perimeter_edges: flat_edges,
            triangles: flat_tris,
        });
    }

    let mut best: Option<((BodyId, u32), &FaceAccum)> = None;
    for (&key, face) in &faces {
        let touches_ext = if want_max {
            face.fmax[axis] >= target_ext - tol
        } else {
            face.fmin[axis] <= target_ext + tol
        };
        if !touches_ext || face.area2 <= 0.0 {
            continue;
        }
        let c_val = face.weighted_c[axis] / face.area2;
        let replace = match best {
            None => true,
            Some((_, prev)) => {
                let prev_val = prev.weighted_c[axis] / prev.area2;
                if want_max {
                    c_val > prev_val
                } else {
                    c_val < prev_val
                }
            }
        };
        if replace {
            best = Some((key, face));
        }
    }

    best.map(|((bid, _), face)| {
        let inv = 1.0 / face.area2;
        let centroid = [
            face.weighted_c[0] * inv,
            face.weighted_c[1] * inv,
            face.weighted_c[2] * inv,
        ];
        let mut n = normalize_vec3(face.weighted_n, fallback_dir);
        if n[axis] * fallback_dir[axis] < 0.0 {
            n = [-n[0], -n[1], -n[2]];
        }
        let perimeter_edges = scene
            .bodies
            .get(&bid)
            .map(|body| {
                collect_boundary_edges_from_indexed_tris(
                    &body.mesh.welded_positions,
                    &face.indexed_tris,
                )
            })
            .unwrap_or_default();
        FaceLoadGeometry {
            centroid,
            normal: n,
            area_mm2: 0.5 * face.area2,
            bounds: (face.fmin, face.fmax),
            perimeter_edges,
            triangles: face.triangles.clone(),
        }
    })
}

/// Evaluates the area-weighted centroid and outward surface normal for `"Face N (Body M)"`
/// or extremal axis boundary sets (`"X-min"`, `"X-max"`, `"Y-min"`, `"Y-max"`, `"Z-min"`, `"Z-max"`).
#[cfg_attr(not(any(test, feature = "video-export")), allow(dead_code))]
pub(crate) fn face_anchor_and_normal(
    scene: &CadScene,
    set_name: &str,
) -> Option<([f64; 3], [f64; 3])> {
    face_geometry_metrics(scene, set_name).map(|geom| (geom.centroid, geom.normal))
}

/// Self-contained `Send + 'static` input snapshot for synchronous or background FEA execution.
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
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SimMeshOutput {
    pub(crate) node_count: usize,
    pub(crate) element_count: usize,
    pub(crate) order_tag: &'static str,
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

/// Pure tetrahedral mesh generator shared by synchronous tests and non-blocking background UI dispatch.
///
/// # Errors
///
/// Returns [`AppError`] if no solid body exists in `input.eval` or tetrahedral meshing fails.
pub(crate) fn execute_sim_mesh(input: SimMeshInput) -> Result<SimMeshOutput, AppError> {
    let (bmin, bmax) = input.scene_bbox;
    let max_ext = (bmax[0] - bmin[0])
        .max(bmax[1] - bmin[1])
        .max(bmax[2] - bmin[2])
        .max(1.0);
    let target_edge_mm = (max_ext / 4.0).clamp(4.0, 20.0);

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
        surface_wireframe_lines,
    })
}

#[allow(dead_code)]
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
    build_bcs_and_loads_for_mesh_with_geom(nodes, setup, fixed_face_box, load_face_box, None)
}

fn infer_load_geom_from_nodes(
    nodes: &[[f64; 3]],
    load_nodes: &BTreeSet<usize>,
    set_name: &str,
    load_face_box: Option<([f64; 3], [f64; 3])>,
) -> FaceLoadGeometry {
    let mut sum = [0.0_f64; 3];
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    let mut count = 0usize;
    for &ni in load_nodes {
        if let Some(&p) = nodes.get(ni) {
            count += 1;
            for k in 0..3 {
                sum[k] += p[k];
                bmin[k] = bmin[k].min(p[k]);
                bmax[k] = bmax[k].max(p[k]);
            }
        }
    }
    let centroid = if count > 0 {
        let inv = 1.0 / (count as f64);
        [sum[0] * inv, sum[1] * inv, sum[2] * inv]
    } else {
        [0.0; 3]
    };
    let lower = set_name.trim().to_ascii_lowercase();
    let normal = if lower.contains("y-max") {
        [0.0, 1.0, 0.0]
    } else if lower.contains("y-min") {
        [0.0, -1.0, 0.0]
    } else if lower.contains("z-max") {
        [0.0, 0.0, 1.0]
    } else if lower.contains("z-min") {
        [0.0, 0.0, -1.0]
    } else if lower.contains("x-min") {
        [-1.0, 0.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let (eff_min, eff_max) = load_face_box.unwrap_or((bmin, bmax));
    let mut spans = [
        (eff_max[0] - eff_min[0]).max(0.0),
        (eff_max[1] - eff_min[1]).max(0.0),
        (eff_max[2] - eff_min[2]).max(0.0),
    ];
    spans.sort_by(|a, b| b.total_cmp(a));
    let area_mm2 = (spans[0] * spans[1]).max(1.0);
    FaceLoadGeometry {
        centroid,
        normal,
        area_mm2,
        bounds: (eff_min, eff_max),
        perimeter_edges: Vec::new(),
        triangles: Vec::new(),
    }
}

pub(crate) fn build_bcs_and_loads_for_mesh_with_geom(
    nodes: &[[f64; 3]],
    setup: &SimSetupState,
    fixed_face_box: Option<([f64; 3], [f64; 3])>,
    load_face_box: Option<([f64; 3], [f64; 3])>,
    load_face_geom: Option<FaceLoadGeometry>,
) -> (
    BTreeSet<usize>,
    BTreeSet<usize>,
    DirichletBc,
    Vec<NodalLoad>,
) {
    build_bcs_and_loads_for_mesh_inner(
        None,
        None,
        None,
        nodes,
        setup,
        fixed_face_box,
        load_face_box,
        load_face_geom,
    )
}

/// Extracts a persistent PTN [`EntityAnchor`] for `"Face N (Body M)"` from `eval`.
#[must_use]
pub(crate) fn extract_face_anchor_for_set(
    eval: Option<&PartEvaluation>,
    set_name: &str,
) -> Option<EntityAnchor> {
    let eval = eval?;
    let (face_idx, bid) = parse_face_set_name(set_name)?;
    let body = eval
        .bodies
        .get(&bid)
        .or_else(|| eval.bodies.values().next())?;
    let fid = body
        .solid
        .face_ids()
        .into_iter()
        .find(|fid| fid.index() == face_idx)?;
    body.solid.anchor_for_face(&body.history, fid).ok()
}

fn face_load_geometry_from_mesh_tris(
    nodes: &[[f64; 3]],
    tris: &[[usize; 3]],
) -> Option<FaceLoadGeometry> {
    let mut area2_sum = 0.0_f64;
    let mut weighted_c = [0.0_f64; 3];
    let mut weighted_n = [0.0_f64; 3];
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    let mut tri_pts = Vec::with_capacity(tris.len());
    for &[i0, i1, i2] in tris {
        let (Some(&p0), Some(&p1), Some(&p2)) = (nodes.get(i0), nodes.get(i1), nodes.get(i2))
        else {
            continue;
        };
        tri_pts.push([p0, p1, p2]);
        for p in [p0, p1, p2] {
            for k in 0..3 {
                bmin[k] = bmin[k].min(p[k]);
                bmax[k] = bmax[k].max(p[k]);
            }
        }
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cross = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let area2 = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2])
            .sqrt()
            .max(1e-12);
        let tc = [
            (p0[0] + p1[0] + p2[0]) / 3.0,
            (p0[1] + p1[1] + p2[1]) / 3.0,
            (p0[2] + p1[2] + p2[2]) / 3.0,
        ];
        area2_sum += area2;
        for k in 0..3 {
            weighted_c[k] += tc[k] * area2;
            weighted_n[k] += cross[k];
        }
    }
    if area2_sum <= 0.0 {
        return None;
    }
    let inv = area2_sum.recip();
    Some(FaceLoadGeometry {
        centroid: [
            weighted_c[0] * inv,
            weighted_c[1] * inv,
            weighted_c[2] * inv,
        ],
        normal: normalize_vec3(weighted_n, [0.0, 0.0, 1.0]),
        area_mm2: 0.5 * area2_sum,
        bounds: (bmin, bmax),
        perimeter_edges: Vec::new(),
        triangles: tri_pts,
    })
}

/// Resolves candidate boundary conditions and loads on a regenerated `(body, mesh)` using
/// persistent [`EntityAnchor`] references when available, falling back to extremal/box matching
/// only when no persistent reference is present.
///
/// # Errors
///
/// Returns [`SimError`] if an [`EntityAnchor`] fails topological resolution on `body`.
pub(crate) type MeshBcsAndLoads = (Vec<DirichletBc>, Vec<NodalLoad>, Vec<SurfaceTraction>);

pub(crate) fn build_bcs_and_loads_for_candidate(
    body: &BodyState,
    mesh: &TetMesh,
    setup: &SimSetupState,
    fixed_anchor: Option<&EntityAnchor>,
    load_anchor: Option<&EntityAnchor>,
    fixed_face_box_fallback: Option<([f64; 3], [f64; 3])>,
    load_face_box_fallback: Option<([f64; 3], [f64; 3])>,
) -> Result<MeshBcsAndLoads, SimError> {
    let fixed_nodes = if let Some(anchor) = fixed_anchor {
        let fid = calibr_study::resolve_face_anchor_on_body(body, anchor)?;
        let (nodes, _) = calibr_study::collect_face_nodes_and_tris_on_mesh(mesh, fid);
        if nodes.is_empty() {
            return Err(SimError::MeshQuality(format!(
                "resolved fixed face {fid:?} produced zero mesh boundary nodes"
            )));
        }
        nodes
    } else {
        select_boundary_nodes_with_mesh_and_box(
            Some(mesh),
            Some(&body.solid),
            None,
            &mesh.nodes,
            &setup.fixed_set,
            true,
            fixed_face_box_fallback,
        )
    };

    let (mut load_nodes, load_geom) = if let Some(anchor) = load_anchor {
        let fid = calibr_study::resolve_face_anchor_on_body(body, anchor)?;
        let (nodes, tris) = calibr_study::collect_face_nodes_and_tris_on_mesh(mesh, fid);
        if nodes.is_empty() {
            return Err(SimError::MeshQuality(format!(
                "resolved load face {fid:?} produced zero mesh boundary nodes"
            )));
        }
        let geom = face_load_geometry_from_mesh_tris(&mesh.nodes, &tris);
        (nodes, geom)
    } else {
        let nodes = select_boundary_nodes_with_mesh_and_box(
            Some(mesh),
            Some(&body.solid),
            None,
            &mesh.nodes,
            &setup.load_set,
            false,
            load_face_box_fallback,
        );
        let geom = resolve_face_ids_for_label(&body.solid, Some((mesh, None)), &setup.load_set)
            .into_iter()
            .find_map(|fid| {
                let (_, tris) = calibr_study::collect_face_nodes_and_tris_on_mesh(mesh, fid);
                face_load_geometry_from_mesh_tris(&mesh.nodes, &tris)
            });
        (nodes, geom)
    };

    let (_, _, bc, loads) = assemble_bc_and_nodal_loads(
        &mesh.nodes,
        setup,
        fixed_nodes,
        &mut load_nodes,
        load_face_box_fallback,
        load_geom,
    );
    Ok((vec![bc], loads, Vec::new()))
}

#[allow(clippy::too_many_arguments)]
fn build_bcs_and_loads_for_mesh_inner(
    tet_mesh: Option<&TetMesh>,
    solid: Option<&KernelSolid>,
    imprint: Option<&AnalysisImprintMap>,
    nodes: &[[f64; 3]],
    setup: &SimSetupState,
    fixed_face_box: Option<([f64; 3], [f64; 3])>,
    load_face_box: Option<([f64; 3], [f64; 3])>,
    load_face_geom: Option<FaceLoadGeometry>,
) -> (
    BTreeSet<usize>,
    BTreeSet<usize>,
    DirichletBc,
    Vec<NodalLoad>,
) {
    let mut fixed_nodes = BTreeSet::new();
    let has_active_supports = setup
        .supports
        .iter()
        .any(|s| s.enabled && !s.target.is_empty());
    if has_active_supports {
        for (idx, sup) in setup.supports.iter().enumerate() {
            if !sup.enabled || sup.target.is_empty() {
                continue;
            }
            if let (Some(mesh), Some(sol)) = (tet_mesh, solid) {
                let (mut r_nodes, _) =
                    resolve_region_nodes_and_tris(mesh, sol, imprint, &sup.target);
                if r_nodes.is_empty() && !sup.target.primary_label().is_empty() {
                    r_nodes = select_boundary_nodes_with_mesh_and_box(
                        tet_mesh,
                        solid,
                        imprint,
                        nodes,
                        &sup.target.primary_label(),
                        true,
                        if idx == 0 { fixed_face_box } else { None },
                    );
                }
                fixed_nodes.extend(r_nodes);
            } else {
                fixed_nodes.extend(select_boundary_nodes_with_mesh_and_box(
                    tet_mesh,
                    solid,
                    imprint,
                    nodes,
                    &sup.target.primary_label(),
                    true,
                    if idx == 0 { fixed_face_box } else { None },
                ));
            }
        }
    } else {
        fixed_nodes = select_boundary_nodes_with_mesh_and_box(
            tet_mesh,
            solid,
            imprint,
            nodes,
            &setup.fixed_set,
            true,
            fixed_face_box,
        );
    }
    let mut load_nodes = select_boundary_nodes_with_mesh_and_box(
        tet_mesh,
        solid,
        imprint,
        nodes,
        &setup.load_set,
        false,
        load_face_box,
    );
    assemble_bc_and_nodal_loads(
        nodes,
        setup,
        fixed_nodes,
        &mut load_nodes,
        load_face_box,
        load_face_geom,
    )
}

fn assemble_bc_and_nodal_loads(
    nodes: &[[f64; 3]],
    setup: &SimSetupState,
    fixed_nodes: BTreeSet<usize>,
    load_nodes: &mut BTreeSet<usize>,
    load_face_box: Option<([f64; 3], [f64; 3])>,
    load_face_geom: Option<FaceLoadGeometry>,
) -> (
    BTreeSet<usize>,
    BTreeSet<usize>,
    DirichletBc,
    Vec<NodalLoad>,
) {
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
    let geom = load_face_geom.unwrap_or_else(|| {
        infer_load_geom_from_nodes(nodes, load_nodes, &setup.load_set, load_face_box)
    });
    let resolved_force_n = match setup.load_direction {
        SimLoadDirection::NormalToFace => {
            let f = setup.load_force_n;
            let mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
            [
                -geom.normal[0] * mag,
                -geom.normal[1] * mag,
                -geom.normal[2] * mag,
            ]
        }
        _ => setup.load_force_n,
    };
    let loads: Vec<NodalLoad> = match setup.load_kind {
        SimLoadKind::DistributedForce | SimLoadKind::Bearing | SimLoadKind::RemoteForce => {
            let n_load = load_nodes.len().max(1) as f64;
            let per_node_force = [
                resolved_force_n[0] / n_load,
                resolved_force_n[1] / n_load,
                resolved_force_n[2] / n_load,
            ];
            load_nodes
                .iter()
                .copied()
                .map(|node| NodalLoad {
                    node,
                    force_n: per_node_force,
                })
                .collect()
        }
        SimLoadKind::Pressure | SimLoadKind::Hydrostatic => {
            let n_load = load_nodes.len().max(1) as f64;
            let total_mag = setup.load_pressure_mpa * geom.area_mm2.max(1e-6);
            let total_force = [
                -geom.normal[0] * total_mag,
                -geom.normal[1] * total_mag,
                -geom.normal[2] * total_mag,
            ];
            let per_node_force = [
                total_force[0] / n_load,
                total_force[1] / n_load,
                total_force[2] / n_load,
            ];
            load_nodes
                .iter()
                .copied()
                .map(|node| NodalLoad {
                    node,
                    force_n: per_node_force,
                })
                .collect()
        }
        SimLoadKind::Gravity | SimLoadKind::Centrifugal => Vec::new(),
        SimLoadKind::PointForce => {
            let closest = load_nodes
                .iter()
                .copied()
                .filter_map(|ni| {
                    let p = nodes.get(ni)?;
                    let d2 = (p[0] - geom.centroid[0]).powi(2)
                        + (p[1] - geom.centroid[1]).powi(2)
                        + (p[2] - geom.centroid[2]).powi(2);
                    Some((ni, d2))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1));
            closest
                .map(|(node, _)| NodalLoad {
                    node,
                    force_n: resolved_force_n,
                })
                .into_iter()
                .collect()
        }
        SimLoadKind::Torque => {
            let n = normalize_vec3(geom.normal, [1.0, 0.0, 0.0]);
            let mut r_perps: Vec<(usize, [f64; 3])> = Vec::with_capacity(load_nodes.len());
            let mut r_mean = [0.0_f64; 3];
            for &ni in load_nodes.iter() {
                if let Some(&p) = nodes.get(ni) {
                    let r = [
                        p[0] - geom.centroid[0],
                        p[1] - geom.centroid[1],
                        p[2] - geom.centroid[2],
                    ];
                    let r_dot_n = r[0] * n[0] + r[1] * n[1] + r[2] * n[2];
                    let rp = [
                        r[0] - r_dot_n * n[0],
                        r[1] - r_dot_n * n[1],
                        r[2] - r_dot_n * n[2],
                    ];
                    r_mean[0] += rp[0];
                    r_mean[1] += rp[1];
                    r_mean[2] += rp[2];
                    r_perps.push((ni, rp));
                }
            }
            if r_perps.is_empty() {
                Vec::new()
            } else {
                let inv_cnt = 1.0 / (r_perps.len() as f64);
                r_mean[0] *= inv_cnt;
                r_mean[1] *= inv_cnt;
                r_mean[2] *= inv_cnt;
                let mut sum_r2 = 0.0_f64;
                for (_, rp) in &mut r_perps {
                    rp[0] -= r_mean[0];
                    rp[1] -= r_mean[1];
                    rp[2] -= r_mean[2];
                    sum_r2 += rp[0] * rp[0] + rp[1] * rp[1] + rp[2] * rp[2];
                }
                if sum_r2 <= 1e-9 {
                    Vec::new()
                } else {
                    let m_nmm = setup.load_torque_nm * 1000.0;
                    let scale = m_nmm / sum_r2;
                    r_perps
                        .into_iter()
                        .map(|(node, rp)| {
                            let cross = [
                                n[1] * rp[2] - n[2] * rp[1],
                                n[2] * rp[0] - n[0] * rp[2],
                                n[0] * rp[1] - n[1] * rp[0],
                            ];
                            NodalLoad {
                                node,
                                force_n: [scale * cross[0], scale * cross[1], scale * cross[2]],
                            }
                        })
                        .collect()
                }
            }
        }
    };
    (fixed_nodes, load_nodes.clone(), bc, loads)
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

    let solid_bodies = collect_solid_bodies(&input.eval, input.target_bid)?;
    let primary_body = solid_bodies[0].1;

    let (bmin, bmax) = input.scene_bbox;
    let max_ext = (bmax[0] - bmin[0])
        .max(bmax[1] - bmin[1])
        .max(bmax[2] - bmin[2])
        .max(1.0);
    let target_edge_mm = (max_ext / 4.0).clamp(4.0, 20.0);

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

fn resolve_region_nodes_and_tris(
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

fn collect_thermal_bcs(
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

fn build_contact_pairs_for_mesh(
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

pub(super) fn select_boundary_nodes_with_mesh_and_box(
    tet_mesh: Option<&TetMesh>,
    solid: Option<&KernelSolid>,
    imprint: Option<&AnalysisImprintMap>,
    nodes: &[[f64; 3]],
    set_name: &str,
    is_fixed: bool,
    face_box: Option<([f64; 3], [f64; 3])>,
) -> BTreeSet<usize> {
    if let (Some(mesh), Some(sol), Some((face_idx, _))) =
        (tet_mesh, solid, parse_face_set_name(set_name))
        && let Some(orig_fid) = sol
            .face_ids()
            .into_iter()
            .find(|fid| fid.index() == face_idx)
    {
        let subfaces = imprint
            .map(|imp| imp.subfaces_for_face(orig_fid))
            .unwrap_or_else(|| vec![orig_fid]);
        let mut selected = BTreeSet::new();
        for sfid in subfaces {
            if let Some(tris) = mesh.boundary_face_tris.get(&sfid) {
                for tri in tris {
                    selected.extend(tri.iter().copied());
                }
            }
            if let Some(fnodes) = mesh.boundary_face_nodes.get(&sfid) {
                selected.extend(fnodes.iter().copied());
            }
        }
        if !selected.is_empty() {
            return selected;
        }
    }
    select_boundary_nodes_with_box(nodes, set_name, is_fixed, face_box)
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

fn parse_extremal_axis(label: &str) -> Option<(usize, bool)> {
    let lower = label.trim().to_ascii_lowercase();
    if lower.contains("y-max") {
        Some((1, true))
    } else if lower.contains("y-min") {
        Some((1, false))
    } else if lower.contains("z-max") {
        Some((2, true))
    } else if lower.contains("z-min") {
        Some((2, false))
    } else if lower.contains("x-max") {
        Some((0, true))
    } else if lower.contains("x-min") {
        Some((0, false))
    } else {
        None
    }
}

pub(crate) fn resolve_face_ids_for_label(
    solid: &KernelSolid,
    tet_mesh: Option<(&TetMesh, Option<&AnalysisImprintMap>)>,
    label: &str,
) -> Vec<FaceId> {
    resolve_face_ids_for_body_label(None, solid, tet_mesh, label)
}

fn resolve_face_ids_for_body_label(
    body_id: Option<BodyId>,
    solid: &KernelSolid,
    tet_mesh: Option<(&TetMesh, Option<&AnalysisImprintMap>)>,
    label: &str,
) -> Vec<FaceId> {
    let face_ids = solid.face_ids();
    if let Some((face_idx, parsed_bid)) = parse_face_set_name(label) {
        if body_id.is_some_and(|bid| bid != parsed_bid) {
            return Vec::new();
        }
        return face_ids
            .into_iter()
            .find(|fid| fid.index() == face_idx)
            .into_iter()
            .collect();
    }
    let Some((axis, want_max)) = parse_extremal_axis(label) else {
        return Vec::new();
    };

    if let Some((mesh, imprint)) = tet_mesh {
        struct MeshFaceStats {
            fid: FaceId,
            area2: f64,
            weighted_c_axis: f64,
            fmin: [f64; 3],
            fmax: [f64; 3],
        }
        let mut global_min = [f64::INFINITY; 3];
        let mut global_max = [f64::NEG_INFINITY; 3];
        let mut stats: Vec<MeshFaceStats> = Vec::with_capacity(face_ids.len());
        for orig_fid in face_ids {
            let subfaces = imprint
                .map(|imp| imp.subfaces_for_face(orig_fid))
                .unwrap_or_else(|| vec![orig_fid]);
            let mut area2 = 0.0_f64;
            let mut wc_axis = 0.0_f64;
            let mut fmin = [f64::INFINITY; 3];
            let mut fmax = [f64::NEG_INFINITY; 3];
            for sfid in subfaces {
                let Some(tris) = mesh.boundary_face_tris.get(&sfid) else {
                    continue;
                };
                for tri in tris {
                    let (Some(&p0), Some(&p1), Some(&p2)) = (
                        mesh.nodes.get(tri[0]),
                        mesh.nodes.get(tri[1]),
                        mesh.nodes.get(tri[2]),
                    ) else {
                        continue;
                    };
                    for p in [p0, p1, p2] {
                        for k in 0..3 {
                            global_min[k] = global_min[k].min(p[k]);
                            global_max[k] = global_max[k].max(p[k]);
                            fmin[k] = fmin[k].min(p[k]);
                            fmax[k] = fmax[k].max(p[k]);
                        }
                    }
                    let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                    let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                    let cross = [
                        e1[1] * e2[2] - e1[2] * e2[1],
                        e1[2] * e2[0] - e1[0] * e2[2],
                        e1[0] * e2[1] - e1[1] * e2[0],
                    ];
                    let a2 = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2])
                        .sqrt()
                        .max(1e-12);
                    let tc_axis = (p0[axis] + p1[axis] + p2[axis]) / 3.0;
                    area2 += a2;
                    wc_axis += tc_axis * a2;
                }
            }
            if area2 > 0.0 {
                stats.push(MeshFaceStats {
                    fid: orig_fid,
                    area2,
                    weighted_c_axis: wc_axis,
                    fmin,
                    fmax,
                });
            }
        }
        if stats.is_empty() {
            return Vec::new();
        }
        let span = (global_max[axis] - global_min[axis]).max(1.0);
        let tol = (span * 1e-3).max(1e-2);
        let target_ext = if want_max {
            global_max[axis]
        } else {
            global_min[axis]
        };
        let mut flat: Vec<FaceId> = Vec::new();
        for s in &stats {
            let touches = if want_max {
                s.fmax[axis] >= target_ext - tol
            } else {
                s.fmin[axis] <= target_ext + tol
            };
            let planar_at_ext = (s.fmax[axis] - s.fmin[axis]) <= tol;
            if touches && planar_at_ext {
                flat.push(s.fid);
            }
        }
        if !flat.is_empty() {
            return flat;
        }
        let mut best: Option<&MeshFaceStats> = None;
        for s in &stats {
            let touches = if want_max {
                s.fmax[axis] >= target_ext - tol
            } else {
                s.fmin[axis] <= target_ext + tol
            };
            if !touches {
                continue;
            }
            let c_val = s.weighted_c_axis / s.area2;
            let replace = match best {
                None => true,
                Some(prev) => {
                    let prev_val = prev.weighted_c_axis / prev.area2;
                    if want_max {
                        c_val > prev_val
                    } else {
                        c_val < prev_val
                    }
                }
            };
            if replace {
                best = Some(s);
            }
        }
        return best.map(|s| vec![s.fid]).unwrap_or_default();
    }

    // Fallback without TetMesh (e.g. before meshing in execute_sim_mesh).
    let (global_min, global_max) = solid.bounding_box().unwrap_or(([0.0; 3], [1.0; 3]));
    let span = (global_max[axis] - global_min[axis]).max(1.0);
    let tol = (span * 1e-3).max(1e-2);
    let target_ext = if want_max {
        global_max[axis]
    } else {
        global_min[axis]
    };

    let mut flat: Vec<FaceId> = Vec::new();
    let mut best: Option<(FaceId, f64)> = None;
    for fid in face_ids {
        let Ok(sig) = FaceSignature::from_model(&solid.model, fid) else {
            continue;
        };
        let mut fmin = sig.centroid;
        let mut fmax = sig.centroid;
        if let Ok(eids) = solid.face_edge_ids(fid) {
            for eid in eids {
                if let Some(edge) = solid.model.edges.get(eid) {
                    for vid in [edge.start, edge.end] {
                        if let Some(v) = solid.model.vertices.get(vid) {
                            for k in 0..3 {
                                fmin[k] = fmin[k].min(v.point[k]);
                                fmax[k] = fmax[k].max(v.point[k]);
                            }
                        }
                    }
                }
            }
        }
        let touches = if want_max {
            fmax[axis] >= target_ext - tol
        } else {
            fmin[axis] <= target_ext + tol
        };
        let is_planar_at_ext =
            matches!(sig.kind, SurfaceKind::Plane) && (fmax[axis] - fmin[axis]) <= tol;
        if touches && is_planar_at_ext {
            flat.push(fid);
        }
        if touches {
            let c = sig.centroid[axis];
            let replace = match best {
                None => true,
                Some((_, prev)) => {
                    if want_max {
                        c > prev
                    } else {
                        c < prev
                    }
                }
            };
            if replace {
                best = Some((fid, c));
            }
        }
    }
    if !flat.is_empty() {
        flat
    } else {
        best.map(|(fid, _)| vec![fid]).unwrap_or_default()
    }
}

fn push_unique_localized_region(regions: &mut Vec<LocalizedRegionSpec>, reg: LocalizedRegionSpec) {
    if !regions.contains(&reg) {
        regions.push(reg);
    }
}

fn localized_region_from_target(
    target: &SimTargetRegion,
    body_id: Option<BodyId>,
    solid: &KernelSolid,
) -> Option<LocalizedRegionSpec> {
    match target {
        SimTargetRegion::CircularPatch {
            face,
            center_mm,
            diameter_mm,
        } => {
            let fid = resolve_face_ids_for_body_label(body_id, solid, None, face)
                .into_iter()
                .next()?;
            Some(LocalizedRegionSpec::CircularPatch {
                face: fid,
                center_mm: *center_mm,
                diameter_mm: *diameter_mm,
            })
        }
        SimTargetRegion::RectPatch {
            face,
            center_mm,
            width_mm,
            height_mm,
            tangent_u,
        } => {
            let fid = resolve_face_ids_for_body_label(body_id, solid, None, face)
                .into_iter()
                .next()?;
            Some(LocalizedRegionSpec::RectPatch {
                face: fid,
                center_mm: *center_mm,
                width_mm: *width_mm,
                height_mm: *height_mm,
                tangent_u: *tangent_u,
            })
        }
        _ => None,
    }
}

pub(crate) fn extract_mesh_regions_and_controls(
    setup: &SimSetupState,
    solid: &KernelSolid,
) -> Result<(Vec<LocalizedRegionSpec>, Vec<MeshControlSpec>), AppError> {
    extract_mesh_regions_and_controls_for_body(setup, None, solid)
}

fn extract_mesh_regions_and_controls_for_body(
    setup: &SimSetupState,
    body_id: Option<BodyId>,
    solid: &KernelSolid,
) -> Result<(Vec<LocalizedRegionSpec>, Vec<MeshControlSpec>), AppError> {
    let mut regions: Vec<LocalizedRegionSpec> = Vec::new();
    let mut controls: Vec<MeshControlSpec> = Vec::new();

    for sup in &setup.supports {
        if sup.enabled
            && let Some(reg) = localized_region_from_target(&sup.target, body_id, solid)
        {
            push_unique_localized_region(&mut regions, reg);
        }
    }
    for load in &setup.loads {
        if load.enabled
            && let Some(reg) = localized_region_from_target(&load.target, body_id, solid)
        {
            push_unique_localized_region(&mut regions, reg);
        }
    }
    for mc in &setup.mesh_controls {
        if !mc.enabled {
            continue;
        }
        if !mc.target_edge_mm.is_finite() || mc.target_edge_mm <= 0.0 {
            return Err(AppError::Cli(format!(
                "mesh control '{}' target_edge_mm must be finite and > 0, got {}",
                mc.name, mc.target_edge_mm
            )));
        }
        let growth = if mc.growth_rate.is_finite() && mc.growth_rate > 1.0 {
            mc.growth_rate
        } else {
            1.35
        };
        if let Some(reg) = localized_region_from_target(&mc.target, body_id, solid) {
            push_unique_localized_region(&mut regions, reg);
        }
        match &mc.target {
            SimTargetRegion::CircularPatch {
                center_mm,
                diameter_mm,
                ..
            } => {
                let rad = mc
                    .radius_mm
                    .unwrap_or(0.55 * diameter_mm)
                    .max(mc.target_edge_mm);
                controls.push(
                    MeshControlSpec::sphere(*center_mm, rad, mc.target_edge_mm)
                        .with_growth_rate(growth),
                );
            }
            SimTargetRegion::RectPatch {
                center_mm,
                width_mm,
                height_mm,
                ..
            } => {
                let rad = mc
                    .radius_mm
                    .unwrap_or_else(|| 0.55 * width_mm.hypot(*height_mm))
                    .max(mc.target_edge_mm);
                controls.push(
                    MeshControlSpec::sphere(*center_mm, rad, mc.target_edge_mm)
                        .with_growth_rate(growth),
                );
            }
            SimTargetRegion::Point { pos_mm } => {
                let rad = mc
                    .radius_mm
                    .unwrap_or(mc.target_edge_mm * 3.0)
                    .max(mc.target_edge_mm);
                controls.push(
                    MeshControlSpec::sphere(*pos_mm, rad, mc.target_edge_mm)
                        .with_growth_rate(growth),
                );
            }
            SimTargetRegion::Faces(labels) => {
                for label in labels {
                    for fid in resolve_face_ids_for_body_label(body_id, solid, None, label) {
                        if let Ok(sig) = FaceSignature::from_model(&solid.model, fid) {
                            let rad = mc
                                .radius_mm
                                .unwrap_or_else(|| (sig.area / std::f64::consts::PI).sqrt())
                                .max(mc.target_edge_mm * 2.0);
                            controls.push(
                                MeshControlSpec::sphere(sig.centroid, rad, mc.target_edge_mm)
                                    .with_growth_rate(growth),
                            );
                        }
                    }
                }
            }
            SimTargetRegion::AllBodies => {
                if let Ok((bmin, bmax)) = solid.bounding_box() {
                    controls.push(
                        MeshControlSpec::box_region(bmin, bmax, mc.target_edge_mm)
                            .with_growth_rate(growth),
                    );
                }
            }
        }
    }

    Ok((regions, controls))
}

fn target_geometry_for_region(
    region: &SimTargetRegion,
    solid: &KernelSolid,
    tet_mesh: &TetMesh,
    imprint: Option<&AnalysisImprintMap>,
) -> Result<TargetGeometry, AppError> {
    match region {
        SimTargetRegion::Faces(labels) => {
            let mut fids = Vec::new();
            let mut seen = BTreeSet::new();
            for label in labels {
                if label.trim().is_empty() {
                    continue;
                }
                for fid in resolve_face_ids_for_label(solid, Some((tet_mesh, imprint)), label) {
                    if seen.insert(fid) {
                        fids.push(fid);
                    }
                }
            }
            if fids.is_empty() {
                return Err(AppError::Render(format!(
                    "target faces {:?} resolved to zero B-Rep faces",
                    labels
                )));
            }
            Ok(TargetGeometry::Faces(fids))
        }
        SimTargetRegion::CircularPatch {
            face,
            center_mm,
            diameter_mm,
        } => {
            let fid = resolve_face_ids_for_label(solid, Some((tet_mesh, imprint)), face)
                .into_iter()
                .next()
                .ok_or_else(|| {
                    AppError::Render(format!("CircularPatch host face `{face}` not found"))
                })?;
            Ok(TargetGeometry::CircularPatch {
                face: fid,
                center_mm: *center_mm,
                diameter_mm: *diameter_mm,
            })
        }
        SimTargetRegion::RectPatch {
            face,
            center_mm,
            width_mm,
            height_mm,
            tangent_u,
        } => {
            let fid = resolve_face_ids_for_label(solid, Some((tet_mesh, imprint)), face)
                .into_iter()
                .next()
                .ok_or_else(|| {
                    AppError::Render(format!("RectPatch host face `{face}` not found"))
                })?;
            Ok(TargetGeometry::RectPatch {
                face: fid,
                center_mm: *center_mm,
                width_mm: *width_mm,
                height_mm: *height_mm,
                tangent_u: *tangent_u,
            })
        }
        SimTargetRegion::Point { pos_mm } => Ok(TargetGeometry::Point { pos_mm: *pos_mm }),
        SimTargetRegion::AllBodies => Ok(TargetGeometry::AllBodies),
    }
}

fn target_centroid_and_normal(
    target: &TargetGeometry,
    tet_mesh: &TetMesh,
    imprint: Option<&AnalysisImprintMap>,
    solid: &KernelSolid,
) -> ([f64; 3], [f64; 3]) {
    let tris: Vec<[usize; 3]> = match target {
        TargetGeometry::Faces(fids) => {
            let mut out = Vec::new();
            for &fid in fids {
                let subfaces = imprint
                    .map(|imp| imp.subfaces_for_face(fid))
                    .unwrap_or_else(|| vec![fid]);
                for sfid in subfaces {
                    if let Some(ft) = tet_mesh.boundary_face_tris.get(&sfid) {
                        out.extend_from_slice(ft);
                    }
                }
            }
            out
        }
        TargetGeometry::CircularPatch { .. } | TargetGeometry::RectPatch { .. } => {
            if let Some(reg) = target.localized_region()
                && let Some(imp) = imprint
                && let Some(idx) = imp.find_region_index(&reg)
                && let Some(rt) = imp.region_tris.get(&idx)
            {
                rt.clone()
            } else {
                Vec::new()
            }
        }
        TargetGeometry::Point { pos_mm } => return (*pos_mm, [0.0, 0.0, 1.0]),
        TargetGeometry::MeshRegion { triangles, .. } => triangles.clone(),
        _ => Vec::new(),
    };

    let mut area2_sum = 0.0_f64;
    let mut wc = [0.0_f64; 3];
    let mut wn = [0.0_f64; 3];
    for tri in &tris {
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            tet_mesh.nodes.get(tri[0]),
            tet_mesh.nodes.get(tri[1]),
            tet_mesh.nodes.get(tri[2]),
        ) else {
            continue;
        };
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cross = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let a2 = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
        if a2 <= 1e-12 {
            continue;
        }
        let tc = [
            (p0[0] + p1[0] + p2[0]) / 3.0,
            (p0[1] + p1[1] + p2[1]) / 3.0,
            (p0[2] + p1[2] + p2[2]) / 3.0,
        ];
        area2_sum += a2;
        for k in 0..3 {
            wc[k] += tc[k] * a2;
            wn[k] += cross[k];
        }
    }
    if area2_sum > 0.0 {
        let inv = area2_sum.recip();
        return (
            [wc[0] * inv, wc[1] * inv, wc[2] * inv],
            normalize_vec3(wn, [0.0, 0.0, 1.0]),
        );
    }
    match target {
        TargetGeometry::Faces(fids) => {
            if let Some(&fid) = fids.first()
                && let Ok(sig) = FaceSignature::from_model(&solid.model, fid)
            {
                return (sig.centroid, sig.normal);
            }
        }
        TargetGeometry::CircularPatch {
            face, center_mm, ..
        }
        | TargetGeometry::RectPatch {
            face, center_mm, ..
        } => {
            let n = FaceSignature::from_model(&solid.model, *face)
                .map_or([0.0, 0.0, 1.0], |s| s.normal);
            return (*center_mm, n);
        }
        _ => {}
    }
    ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
}

fn resolve_load_force_vector(
    direction: SimLoadDirection,
    force_n: [f64; 3],
    face_normal: [f64; 3],
) -> [f64; 3] {
    match direction {
        SimLoadDirection::NormalToFace => {
            let mag = (force_n[0] * force_n[0] + force_n[1] * force_n[1] + force_n[2] * force_n[2])
                .sqrt();
            [
                -face_normal[0] * mag,
                -face_normal[1] * mag,
                -face_normal[2] * mag,
            ]
        }
        _ => force_n,
    }
}

fn build_static_study_specs(
    setup: &SimSetupState,
    solid: &KernelSolid,
    tet_mesh: &TetMesh,
    imprint: Option<&AnalysisImprintMap>,
) -> Result<(Vec<SupportSpec>, Vec<LoadSpec>), AppError> {
    let mut supports = Vec::new();
    for sup in &setup.supports {
        if !sup.enabled || sup.target.is_empty() {
            continue;
        }
        let target = target_geometry_for_region(&sup.target, solid, tet_mesh, imprint)?;
        let spec = match sup.kind {
            SimSupportKind::Fixed => SupportSpec::Fixed { target },
            SimSupportKind::Roller => SupportSpec::Roller {
                target,
                normal: sup.normal,
            },
            SimSupportKind::Pin => SupportSpec::Pin {
                target,
                radial_fixed: sup.radial_fixed,
                axial_fixed: sup.axial_fixed,
                tangential_fixed: sup.tangential_fixed,
                axis_origin_mm: sup.axis_origin_mm,
                axis_dir: sup.axis_dir,
            },
            SimSupportKind::PrescribedDisplacement => SupportSpec::PrescribedDisplacement {
                target,
                fix_xyz: sup.fix_xyz,
                disp_mm: sup.disp_mm,
                csys: sup.csys,
            },
            SimSupportKind::Symmetry => SupportSpec::Symmetry {
                target,
                normal: sup.normal,
            },
            SimSupportKind::ElasticWinkler => SupportSpec::ElasticWinkler {
                target,
                k_n_n_mm3: sup.k_n_n_mm3,
                k_t_n_mm3: sup.k_t_n_mm3,
            },
        };
        supports.push(spec);
    }

    let mut loads = Vec::new();
    for load in &setup.loads {
        if !load.enabled {
            continue;
        }
        let is_body_load = matches!(load.kind, SimLoadKind::Gravity | SimLoadKind::Centrifugal);
        if !is_body_load && load.target.is_empty() {
            continue;
        }
        let target = if is_body_load {
            TargetGeometry::AllBodies
        } else {
            target_geometry_for_region(&load.target, solid, tet_mesh, imprint)?
        };
        let (centroid, normal) = target_centroid_and_normal(&target, tet_mesh, imprint, solid);
        let spec = match load.kind {
            SimLoadKind::DistributedForce => {
                let resolved_f = resolve_load_force_vector(load.direction, load.force_n, normal);
                LoadSpec::Force {
                    target,
                    force_n: resolved_f,
                    csys: load.csys,
                    distribution: load.distribution,
                }
            }
            SimLoadKind::PointForce => {
                let resolved_f = resolve_load_force_vector(load.direction, load.force_n, normal);
                let pt_target = match target {
                    TargetGeometry::Point { pos_mm } => TargetGeometry::Point { pos_mm },
                    _ => TargetGeometry::Point { pos_mm: centroid },
                };
                LoadSpec::Force {
                    target: pt_target,
                    force_n: resolved_f,
                    csys: load.csys,
                    distribution: load.distribution,
                }
            }
            SimLoadKind::Pressure => LoadSpec::Pressure {
                target,
                pressure_mpa: load.pressure_mpa,
            },
            SimLoadKind::Hydrostatic => LoadSpec::Hydrostatic {
                target,
                p0_mpa: load.pressure_mpa,
                ref_point_mm: load.ref_point_mm,
                fluid_density_kg_m3: load.fluid_density_kg_m3,
                gravity_m_s2: load.gravity_m_s2,
                compressive_only: load.compressive_only,
            },
            SimLoadKind::Bearing => {
                let (default_origin, default_axis) = match &target {
                    TargetGeometry::Faces(fids) => fids
                        .first()
                        .and_then(|&fid| solid.model.faces.get(fid))
                        .and_then(|f| match f.surface {
                            Surface::Cylinder { origin, axis, .. } => Some((origin, axis)),
                            _ => None,
                        })
                        .unwrap_or((centroid, load.axis_dir)),
                    _ => (centroid, load.axis_dir),
                };
                LoadSpec::Bearing {
                    target,
                    axis_origin_mm: load.axis_origin_mm.unwrap_or(default_origin),
                    axis_dir: load.torque_axis_dir.unwrap_or(default_axis),
                    load_dir: load.bearing_load_dir,
                    total_force_n: load.bearing_total_force_n,
                    profile: load.bearing_profile,
                }
            }
            SimLoadKind::Torque => LoadSpec::Torque {
                target,
                axis_origin_mm: load.axis_origin_mm.unwrap_or(centroid),
                axis_dir: load.torque_axis_dir.unwrap_or(normal),
                moment_nm: load.torque_nm,
                coupling: load.torque_coupling,
            },
            SimLoadKind::RemoteForce => LoadSpec::RemoteForce {
                target,
                ref_point_mm: load.ref_point_mm,
                force_n: load.force_n,
                moment_nm: load.remote_moment_nm,
                coupling: load.remote_coupling,
            },
            SimLoadKind::Gravity => LoadSpec::Gravity {
                target: TargetGeometry::AllBodies,
                gravity_m_s2: load.gravity_m_s2,
            },
            SimLoadKind::Centrifugal => LoadSpec::Centrifugal {
                target: TargetGeometry::AllBodies,
                axis_origin_mm: load.axis_origin_mm.unwrap_or(load.ref_point_mm),
                axis_dir: load.axis_dir,
                omega_rad_s: load.omega_rad_s,
                alpha_rad_s2: load.alpha_rad_s2,
            },
        };
        loads.push(spec);
    }

    Ok((supports, loads))
}

struct BodyMeshPart<'a> {
    bid: BodyId,
    solid: &'a KernelSolid,
    mesh: TetMesh,
    imprint: Option<AnalysisImprintMap>,
    yield_mpa: f64,
    cte_per_k: f64,
    node_map: Vec<usize>,
}

struct MultiBodyMeshResult<'a> {
    mesh: TetMesh,
    parts: Vec<BodyMeshPart<'a>>,
    materials: Vec<IsotropicMaterial>,
    elem_mat_ids: Vec<usize>,
    tie_constraints: Vec<TieConstraint>,
}

fn collect_solid_bodies<'a>(
    eval: &'a PartEvaluation,
    target_bid: BodyId,
) -> Result<Vec<(BodyId, &'a BodyState)>, AppError> {
    let mut bodies: Vec<(BodyId, &'a BodyState)> = eval
        .bodies
        .iter()
        .filter(|(_, b)| b.open_shell.is_none() && b.role != BodyRole::Hole)
        .map(|(&bid, b)| (bid, b))
        .collect();
    if bodies.is_empty()
        && let Some((bid, b)) = eval
            .bodies
            .get(&target_bid)
            .map(|b| (target_bid, b))
            .or_else(|| eval.bodies.iter().next().map(|(&id, b)| (id, b)))
    {
        bodies.push((bid, b));
    }
    if bodies.is_empty() {
        return Err(AppError::Render(
            "no solid body in evaluation for FEA".to_string(),
        ));
    }
    Ok(bodies)
}

fn closest_point_barycentric_on_triangle(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> Option<(f64, [f64; 3])> {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let d1 = ab[0] * ap[0] + ab[1] * ap[1] + ab[2] * ap[2];
    let d2 = ac[0] * ap[0] + ac[1] * ap[1] + ac[2] * ap[2];
    let (v, w) = if d1 <= 0.0 && d2 <= 0.0 {
        (0.0, 0.0)
    } else {
        let bp = [p[0] - b[0], p[1] - b[1], p[2] - b[2]];
        let d3 = ab[0] * bp[0] + ab[1] * bp[1] + ab[2] * bp[2];
        let d4 = ac[0] * bp[0] + ac[1] * bp[1] + ac[2] * bp[2];
        if d3 >= 0.0 && d4 <= d3 {
            (1.0, 0.0)
        } else {
            let vc = d1 * d4 - d3 * d2;
            if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
                (d1 / (d1 - d3), 0.0)
            } else {
                let cp = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
                let d5 = ab[0] * cp[0] + ab[1] * cp[1] + ab[2] * cp[2];
                let d6 = ac[0] * cp[0] + ac[1] * cp[1] + ac[2] * cp[2];
                if d6 >= 0.0 && d5 <= d6 {
                    (0.0, 1.0)
                } else {
                    let vb = d5 * d2 - d1 * d6;
                    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
                        (0.0, d2 / (d2 - d6))
                    } else {
                        let va = d3 * d6 - d5 * d4;
                        if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
                            let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
                            (1.0 - w, w)
                        } else {
                            let denom = va + vb + vc;
                            if denom.abs() <= 1e-18 {
                                return None;
                            }
                            let inv = 1.0 / denom;
                            (vb * inv, vc * inv)
                        }
                    }
                }
            }
        }
    };
    let u = 1.0 - v - w;
    let q = [
        u * a[0] + v * b[0] + w * c[0],
        u * a[1] + v * b[1] + w * c[1],
        u * a[2] + v * b[2] + w * c[2],
    ];
    let dist = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt();
    Some((dist, [u, v, w]))
}

fn mesh_all_solid_bodies<'a>(
    eval: &'a PartEvaluation,
    target_bid: BodyId,
    target_edge_mm: f64,
    setup: &SimSetupState,
    weld_interfaces: bool,
) -> Result<MultiBodyMeshResult<'a>, AppError> {
    let solid_bodies = collect_solid_bodies(eval, target_bid)?;
    let mut parts: Vec<BodyMeshPart<'a>> = Vec::with_capacity(solid_bodies.len());
    let mut materials: Vec<IsotropicMaterial> = Vec::with_capacity(solid_bodies.len());

    for (bid, body_state) in solid_bodies {
        let body_mat = setup.effective_material_for_body(bid);
        let iso = body_mat.to_isotropic_material();
        let (regions, controls) =
            extract_mesh_regions_and_controls_for_body(setup, Some(bid), &body_state.solid)?;
        let (mesh, imprint) = if !regions.is_empty() || !controls.is_empty() {
            let (m, imp) = generate_tet_mesh_with_controls(
                &body_state.solid.model,
                body_state.solid.solid,
                target_edge_mm,
                setup.element_order,
                &regions,
                &controls,
            )
            .map_err(|e| AppError::Render(format!("FEA graded tet mesh failed: {e}")))?;
            (m, Some(imp))
        } else {
            let m = generate_tet_mesh_from_solid(
                &body_state.solid.model,
                body_state.solid.solid,
                target_edge_mm,
                setup.element_order,
            )
            .map_err(|e| AppError::Render(format!("FEA tet mesh failed: {e}")))?;
            (m, None)
        };
        let n_nodes = mesh.nodes.len();
        parts.push(BodyMeshPart {
            bid,
            solid: &body_state.solid,
            mesh,
            imprint,
            yield_mpa: body_mat.yield_strength_mpa,
            cte_per_k: body_mat.cte,
            node_map: Vec::with_capacity(n_nodes),
        });
        materials.push(iso);
    }

    if parts.len() == 1 {
        let n_nodes = parts[0].mesh.nodes.len();
        let n_elems = parts[0].mesh.elements.len();
        parts[0].node_map = (0..n_nodes).collect();
        let combined_mesh = parts[0].mesh.clone();
        return Ok(MultiBodyMeshResult {
            mesh: combined_mesh,
            parts,
            materials,
            elem_mat_ids: vec![0_usize; n_elems],
            tie_constraints: Vec::new(),
        });
    }

    let mut combined_nodes: Vec<[f64; 3]> = Vec::new();
    let mut combined_elements: Vec<Vec<usize>> = Vec::new();
    let mut elem_mat_ids: Vec<usize> = Vec::new();
    let mut global_boundary_nodes: Vec<(usize, [f64; 3], usize)> = Vec::new();
    let mut welded_nodes: BTreeSet<usize> = BTreeSet::new();
    let mut part_boundary_sets: Vec<BTreeSet<usize>> = Vec::with_capacity(parts.len());

    for (part_idx, part) in parts.iter_mut().enumerate() {
        let mut bset = BTreeSet::new();
        for fnodes in part.mesh.boundary_face_nodes.values() {
            bset.extend(fnodes.iter().copied());
        }
        for tris in part.mesh.boundary_face_tris.values() {
            for tri in tris {
                bset.extend(tri.iter().copied());
            }
        }
        part.node_map.resize(part.mesh.nodes.len(), 0);
        for (local_ni, &pos) in part.mesh.nodes.iter().enumerate() {
            let is_boundary = bset.contains(&local_ni);
            let mut mapped_gi = None;
            if weld_interfaces && is_boundary {
                for &(prev_gi, prev_pos, prev_part) in &global_boundary_nodes {
                    if prev_part == part_idx {
                        continue;
                    }
                    let d2 = (pos[0] - prev_pos[0]).powi(2)
                        + (pos[1] - prev_pos[1]).powi(2)
                        + (pos[2] - prev_pos[2]).powi(2);
                    if d2 <= 1e-8 {
                        mapped_gi = Some(prev_gi);
                        welded_nodes.insert(prev_gi);
                        break;
                    }
                }
            }
            let gi = if let Some(existing) = mapped_gi {
                existing
            } else {
                let idx = combined_nodes.len();
                combined_nodes.push(pos);
                if is_boundary {
                    global_boundary_nodes.push((idx, pos, part_idx));
                }
                idx
            };
            part.node_map[local_ni] = gi;
        }
        for elem in &part.mesh.elements {
            combined_elements.push(elem.iter().map(|&li| part.node_map[li]).collect());
            elem_mat_ids.push(part_idx);
        }
        part_boundary_sets.push(bset);
    }

    let mut tie_constraints: Vec<TieConstraint> = Vec::new();
    if weld_interfaces {
        let mut part_global_tris: Vec<Vec<[usize; 3]>> = Vec::with_capacity(parts.len());
        for part in &parts {
            let mut tris = Vec::new();
            for ft in part.mesh.boundary_face_tris.values() {
                for &[a, b, c] in ft {
                    tris.push([part.node_map[a], part.node_map[b], part.node_map[c]]);
                }
            }
            part_global_tris.push(tris);
        }

        let mut tied_slaves: BTreeSet<usize> = BTreeSet::new();
        for (part_idx, (part, bset)) in parts.iter().zip(part_boundary_sets.iter()).enumerate() {
            if part_idx == 0 {
                continue;
            }
            for &local_ni in bset {
                let global_ni = part.node_map[local_ni];
                if welded_nodes.contains(&global_ni) || !tied_slaves.insert(global_ni) {
                    continue;
                }
                let Some(&p) = combined_nodes.get(global_ni) else {
                    continue;
                };
                let mut best: Option<(f64, [usize; 3], [f64; 3])> = None;
                for tris in part_global_tris.iter().take(part_idx) {
                    for &tri in tris {
                        if tri.contains(&global_ni) {
                            continue;
                        }
                        let (Some(&a), Some(&b), Some(&c)) = (
                            combined_nodes.get(tri[0]),
                            combined_nodes.get(tri[1]),
                            combined_nodes.get(tri[2]),
                        ) else {
                            continue;
                        };
                        if let Some((dist, bary)) =
                            closest_point_barycentric_on_triangle(p, a, b, c)
                            && dist <= 1e-2
                            && bary.iter().all(|&w| w >= -1e-3)
                            && best.is_none_or(|(bd, _, _)| dist < bd)
                        {
                            best = Some((dist, tri, bary));
                        }
                    }
                }
                if let Some((_, master_tri, bary)) = best {
                    let w = [bary[0].max(0.0), bary[1].max(0.0), bary[2].max(0.0)];
                    let sum = w[0] + w[1] + w[2];
                    if sum > 1e-12 {
                        tie_constraints.push(TieConstraint {
                            slave_node: global_ni,
                            master_tri,
                            weights: [w[0] / sum, w[1] / sum, w[2] / sum],
                        });
                    }
                }
            }
        }
    }

    let combined_mesh = TetMesh {
        nodes: combined_nodes,
        elements: combined_elements,
        order: setup.element_order,
        boundary_face_nodes: BTreeMap::new(),
        boundary_face_tris: BTreeMap::new(),
        boundary_edge_nodes: BTreeMap::new(),
        boundary_edge_segs: BTreeMap::new(),
        vertex_nodes: BTreeMap::new(),
        named_sets: BTreeMap::new(),
    };

    Ok(MultiBodyMeshResult {
        mesh: combined_mesh,
        parts,
        materials,
        elem_mat_ids,
        tie_constraints,
    })
}

fn part_matches_host_face_scope(
    part: &BodyMeshPart<'_>,
    combined_mesh: &TetMesh,
    label: &str,
) -> bool {
    if let Some((_, target_bid)) = parse_face_set_name(label) {
        return part.bid == target_bid;
    }
    if let Some((axis, want_max)) = parse_extremal_axis(label) {
        let Some((gmin, gmax)) = mesh_aabb(&combined_mesh.nodes) else {
            return false;
        };
        let Some((pmin, pmax)) = mesh_aabb(&part.mesh.nodes) else {
            return false;
        };
        let span = (gmax[axis] - gmin[axis]).max(1.0);
        let tol = (span * 1e-3).max(1e-2);
        let target_ext = if want_max { gmax[axis] } else { gmin[axis] };
        return if want_max {
            pmax[axis] >= target_ext - tol
        } else {
            pmin[axis] <= target_ext + tol
        };
    }
    true
}

fn resolve_extremal_label_across_parts(
    parts: &[BodyMeshPart<'_>],
    combined_mesh: &TetMesh,
    label: &str,
) -> (BTreeSet<usize>, Vec<[usize; 3]>) {
    if parse_extremal_axis(label).is_none() {
        return (BTreeSet::new(), Vec::new());
    }

    let mut nodes = BTreeSet::new();
    let mut tris = Vec::new();
    for part in parts {
        if !part_matches_host_face_scope(part, combined_mesh, label) {
            continue;
        }
        let fids = resolve_face_ids_for_body_label(
            Some(part.bid),
            part.solid,
            Some((&part.mesh, part.imprint.as_ref())),
            label,
        );
        for fid in fids {
            let subfaces = part
                .imprint
                .as_ref()
                .map(|imp| imp.subfaces_for_face(fid))
                .unwrap_or_else(|| vec![fid]);
            for sfid in subfaces {
                if let Some(ft) = part.mesh.boundary_face_tris.get(&sfid) {
                    for &[a, b, c] in ft {
                        let ga = part.node_map[a];
                        let gb = part.node_map[b];
                        let gc = part.node_map[c];
                        tris.push([ga, gb, gc]);
                        nodes.insert(ga);
                        nodes.insert(gb);
                        nodes.insert(gc);
                    }
                }
                if let Some(fnodes) = part.mesh.boundary_face_nodes.get(&sfid) {
                    for &li in fnodes {
                        nodes.insert(part.node_map[li]);
                    }
                }
            }
        }
    }
    (nodes, tris)
}

fn resolve_region_in_multibody(
    parts: &[BodyMeshPart<'_>],
    combined_mesh: &TetMesh,
    region: &SimTargetRegion,
) -> (BTreeSet<usize>, Vec<[usize; 3]>) {
    match region {
        SimTargetRegion::Point { pos_mm } => {
            let mut nodes = BTreeSet::new();
            if let Some((ni, _)) =
                combined_mesh
                    .nodes
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| {
                        let da = (a[0] - pos_mm[0]).powi(2)
                            + (a[1] - pos_mm[1]).powi(2)
                            + (a[2] - pos_mm[2]).powi(2);
                        let db = (b[0] - pos_mm[0]).powi(2)
                            + (b[1] - pos_mm[1]).powi(2)
                            + (b[2] - pos_mm[2]).powi(2);
                        da.total_cmp(&db)
                    })
            {
                nodes.insert(ni);
            }
            (nodes, Vec::new())
        }
        SimTargetRegion::AllBodies => {
            let mut nodes = BTreeSet::new();
            let mut tris = Vec::new();
            for part in parts {
                for ft in part.mesh.boundary_face_tris.values() {
                    for &[a, b, c] in ft {
                        tris.push([part.node_map[a], part.node_map[b], part.node_map[c]]);
                    }
                }
                for fnodes in part.mesh.boundary_face_nodes.values() {
                    for &li in fnodes {
                        nodes.insert(part.node_map[li]);
                    }
                }
            }
            (nodes, tris)
        }
        SimTargetRegion::Faces(labels) => {
            let mut nodes = BTreeSet::new();
            let mut tris = Vec::new();
            for label in labels {
                if label.trim().is_empty() {
                    continue;
                }
                if let Some((face_idx, target_bid)) = parse_face_set_name(label) {
                    if let Some(part) = parts.iter().find(|p| p.bid == target_bid)
                        && let Some(fid) = part
                            .solid
                            .face_ids()
                            .into_iter()
                            .find(|f| f.index() == face_idx)
                    {
                        let subfaces = part
                            .imprint
                            .as_ref()
                            .map(|imp| imp.subfaces_for_face(fid))
                            .unwrap_or_else(|| vec![fid]);
                        for sfid in subfaces {
                            if let Some(ft) = part.mesh.boundary_face_tris.get(&sfid) {
                                for &[a, b, c] in ft {
                                    let ga = part.node_map[a];
                                    let gb = part.node_map[b];
                                    let gc = part.node_map[c];
                                    tris.push([ga, gb, gc]);
                                    nodes.insert(ga);
                                    nodes.insert(gb);
                                    nodes.insert(gc);
                                }
                            }
                            if let Some(fnodes) = part.mesh.boundary_face_nodes.get(&sfid) {
                                for &li in fnodes {
                                    nodes.insert(part.node_map[li]);
                                }
                            }
                        }
                    }
                } else {
                    let (n_ext, t_ext) =
                        resolve_extremal_label_across_parts(parts, combined_mesh, label);
                    nodes.extend(n_ext);
                    tris.extend(t_ext);
                }
            }
            (nodes, tris)
        }
        SimTargetRegion::CircularPatch { face, .. } | SimTargetRegion::RectPatch { face, .. } => {
            let mut nodes = BTreeSet::new();
            let mut tris = Vec::new();
            for part in parts {
                if !part_matches_host_face_scope(part, combined_mesh, face) {
                    continue;
                }
                let (ln, lt) = resolve_region_nodes_and_tris(
                    &part.mesh,
                    part.solid,
                    part.imprint.as_ref(),
                    region,
                );
                for &li in &ln {
                    nodes.insert(part.node_map[li]);
                }
                for &[a, b, c] in &lt {
                    tris.push([part.node_map[a], part.node_map[b], part.node_map[c]]);
                }
            }
            (nodes, tris)
        }
    }
}

type StudyBcsAndFixedNodes = (Vec<SupportSpec>, Vec<LoadSpec>, BTreeSet<usize>);

fn build_static_study_specs_multibody(
    setup: &SimSetupState,
    parts: &[BodyMeshPart<'_>],
    combined_mesh: &TetMesh,
) -> Result<StudyBcsAndFixedNodes, AppError> {
    if parts.len() == 1 {
        let (supports, loads) = build_static_study_specs(
            setup,
            parts[0].solid,
            combined_mesh,
            parts[0].imprint.as_ref(),
        )?;
        return Ok((supports, loads, BTreeSet::new()));
    }

    let mut restrained_nodes = BTreeSet::new();
    let mut supports = Vec::new();
    for sup in &setup.supports {
        if !sup.enabled || sup.target.is_empty() {
            continue;
        }
        let (nodes, triangles) = resolve_region_in_multibody(parts, combined_mesh, &sup.target);
        if nodes.is_empty() && triangles.is_empty() {
            return Err(AppError::Render(format!(
                "support '{}' resolved to zero nodes in multi-body mesh",
                sup.name
            )));
        }
        restrained_nodes.extend(nodes.iter().copied());
        let target = match &sup.target {
            SimTargetRegion::Point { pos_mm } => TargetGeometry::Point { pos_mm: *pos_mm },
            SimTargetRegion::AllBodies => TargetGeometry::AllBodies,
            _ => TargetGeometry::MeshRegion { nodes, triangles },
        };
        let spec = match sup.kind {
            SimSupportKind::Fixed => SupportSpec::Fixed { target },
            SimSupportKind::Roller => SupportSpec::Roller {
                target,
                normal: sup.normal,
            },
            SimSupportKind::Pin => SupportSpec::Pin {
                target,
                radial_fixed: sup.radial_fixed,
                axial_fixed: sup.axial_fixed,
                tangential_fixed: sup.tangential_fixed,
                axis_origin_mm: sup.axis_origin_mm,
                axis_dir: sup.axis_dir,
            },
            SimSupportKind::PrescribedDisplacement => SupportSpec::PrescribedDisplacement {
                target,
                fix_xyz: sup.fix_xyz,
                disp_mm: sup.disp_mm,
                csys: sup.csys,
            },
            SimSupportKind::Symmetry => SupportSpec::Symmetry {
                target,
                normal: sup.normal,
            },
            SimSupportKind::ElasticWinkler => SupportSpec::ElasticWinkler {
                target,
                k_n_n_mm3: sup.k_n_n_mm3,
                k_t_n_mm3: sup.k_t_n_mm3,
            },
        };
        supports.push(spec);
    }

    let mut loads = Vec::new();
    for load in &setup.loads {
        if !load.enabled {
            continue;
        }
        let is_body_load = matches!(load.kind, SimLoadKind::Gravity | SimLoadKind::Centrifugal);
        if !is_body_load && load.target.is_empty() {
            continue;
        }
        let target = if is_body_load {
            TargetGeometry::AllBodies
        } else {
            let (nodes, triangles) =
                resolve_region_in_multibody(parts, combined_mesh, &load.target);
            if nodes.is_empty() && triangles.is_empty() {
                return Err(AppError::Render(format!(
                    "load '{}' resolved to zero nodes in multi-body mesh",
                    load.name
                )));
            }
            match &load.target {
                SimTargetRegion::Point { pos_mm } => TargetGeometry::Point { pos_mm: *pos_mm },
                SimTargetRegion::AllBodies => TargetGeometry::AllBodies,
                _ => TargetGeometry::MeshRegion { nodes, triangles },
            }
        };
        let (centroid, normal) = target_centroid_and_normal(
            &target,
            combined_mesh,
            parts[0].imprint.as_ref(),
            parts[0].solid,
        );
        let spec = match load.kind {
            SimLoadKind::DistributedForce => {
                let resolved_f = resolve_load_force_vector(load.direction, load.force_n, normal);
                LoadSpec::Force {
                    target,
                    force_n: resolved_f,
                    csys: load.csys,
                    distribution: load.distribution,
                }
            }
            SimLoadKind::PointForce => {
                let resolved_f = resolve_load_force_vector(load.direction, load.force_n, normal);
                let pt_target = match target {
                    TargetGeometry::Point { pos_mm } => TargetGeometry::Point { pos_mm },
                    _ => TargetGeometry::Point { pos_mm: centroid },
                };
                LoadSpec::Force {
                    target: pt_target,
                    force_n: resolved_f,
                    csys: load.csys,
                    distribution: load.distribution,
                }
            }
            SimLoadKind::Pressure => LoadSpec::Pressure {
                target,
                pressure_mpa: load.pressure_mpa,
            },
            SimLoadKind::Hydrostatic => LoadSpec::Hydrostatic {
                target,
                p0_mpa: load.pressure_mpa,
                ref_point_mm: load.ref_point_mm,
                fluid_density_kg_m3: load.fluid_density_kg_m3,
                gravity_m_s2: load.gravity_m_s2,
                compressive_only: load.compressive_only,
            },
            SimLoadKind::Bearing => LoadSpec::Bearing {
                target,
                axis_origin_mm: load.axis_origin_mm.unwrap_or(centroid),
                axis_dir: load.torque_axis_dir.unwrap_or(load.axis_dir),
                load_dir: load.bearing_load_dir,
                total_force_n: load.bearing_total_force_n,
                profile: load.bearing_profile,
            },
            SimLoadKind::Torque => LoadSpec::Torque {
                target,
                axis_origin_mm: load.axis_origin_mm.unwrap_or(centroid),
                axis_dir: load.torque_axis_dir.unwrap_or(normal),
                moment_nm: load.torque_nm,
                coupling: load.torque_coupling,
            },
            SimLoadKind::RemoteForce => LoadSpec::RemoteForce {
                target,
                ref_point_mm: load.ref_point_mm,
                force_n: load.force_n,
                moment_nm: load.remote_moment_nm,
                coupling: load.remote_coupling,
            },
            SimLoadKind::Gravity => LoadSpec::Gravity {
                target: TargetGeometry::AllBodies,
                gravity_m_s2: load.gravity_m_s2,
            },
            SimLoadKind::Centrifugal => LoadSpec::Centrifugal {
                target: TargetGeometry::AllBodies,
                axis_origin_mm: load.axis_origin_mm.unwrap_or(load.ref_point_mm),
                axis_dir: load.axis_dir,
                omega_rad_s: load.omega_rad_s,
                alpha_rad_s2: load.alpha_rad_s2,
            },
        };
        loads.push(spec);
    }

    Ok((supports, loads, restrained_nodes))
}

fn build_bcs_and_loads_for_multibody_mesh(
    parts: &[BodyMeshPart<'_>],
    combined_mesh: &TetMesh,
    setup: &SimSetupState,
    fixed_face_box: Option<([f64; 3], [f64; 3])>,
    load_face_box: Option<([f64; 3], [f64; 3])>,
    load_face_geom: Option<FaceLoadGeometry>,
) -> (
    BTreeSet<usize>,
    BTreeSet<usize>,
    DirichletBc,
    Vec<NodalLoad>,
) {
    let mut fixed_nodes = BTreeSet::new();
    let has_active_supports = setup
        .supports
        .iter()
        .any(|s| s.enabled && !s.target.is_empty());
    if has_active_supports {
        for sup in &setup.supports {
            if !sup.enabled || sup.target.is_empty() {
                continue;
            }
            let (nodes, _) = resolve_region_in_multibody(parts, combined_mesh, &sup.target);
            fixed_nodes.extend(nodes);
        }
    } else if !setup.fixed_set.trim().is_empty() {
        let (nodes, _) = resolve_region_in_multibody(
            parts,
            combined_mesh,
            &SimTargetRegion::Faces(vec![setup.fixed_set.clone()]),
        );
        fixed_nodes.extend(nodes);
    }
    if fixed_nodes.is_empty() {
        fixed_nodes = select_boundary_nodes_with_box(
            &combined_mesh.nodes,
            &setup.fixed_set,
            true,
            fixed_face_box,
        );
    }

    let mut load_nodes = if !setup.load_set.trim().is_empty() {
        let (nodes, _) = resolve_region_in_multibody(
            parts,
            combined_mesh,
            &SimTargetRegion::Faces(vec![setup.load_set.clone()]),
        );
        nodes
    } else {
        BTreeSet::new()
    };
    if load_nodes.is_empty() {
        load_nodes = select_boundary_nodes_with_box(
            &combined_mesh.nodes,
            &setup.load_set,
            false,
            load_face_box,
        );
    }

    assemble_bc_and_nodal_loads(
        &combined_mesh.nodes,
        setup,
        fixed_nodes,
        &mut load_nodes,
        load_face_box,
        load_face_geom,
    )
}

fn collect_thermal_bcs_multibody(
    setup: &SimSetupState,
    parts: &[BodyMeshPart<'_>],
    combined_mesh: &TetMesh,
) -> (
    Vec<FixedTemperatureBc>,
    Vec<SurfaceHeatFlux>,
    Vec<ConvectionBc>,
) {
    if parts.len() == 1 {
        return collect_thermal_bcs(
            setup,
            combined_mesh,
            parts[0].solid,
            parts[0].imprint.as_ref(),
        );
    }
    let mut fixed_temps = Vec::new();
    let mut heat_fluxes = Vec::new();
    let mut convections = Vec::new();
    for item in &setup.thermal_bcs {
        if !item.enabled || item.target.is_empty() {
            continue;
        }
        let (nodes, tris) = resolve_region_in_multibody(parts, combined_mesh, &item.target);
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

fn build_contact_pairs_for_multibody_mesh(
    setup: &SimSetupState,
    parts: &[BodyMeshPart<'_>],
    combined_mesh: &TetMesh,
) -> Vec<ContactPairSpec> {
    if parts.len() == 1 {
        return build_contact_pairs_for_mesh(
            setup,
            combined_mesh,
            parts[0].solid,
            parts[0].imprint.as_ref(),
        );
    }
    let sorted_tri_key = |a: usize, b: usize, c: usize| -> [usize; 3] {
        let mut k = [a, b, c];
        k.sort_unstable();
        k
    };
    let mut boundary_opp_node: BTreeMap<[usize; 3], (usize, usize)> = BTreeMap::new();
    for elem in &combined_mesh.elements {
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
            resolve_region_in_multibody(parts, combined_mesh, &item.master_target);
        let (slave_nodes, _) =
            resolve_region_in_multibody(parts, combined_mesh, &item.slave_target);
        if master_tris.is_empty() || slave_nodes.is_empty() {
            continue;
        }
        let mut total_area = 0.0_f64;
        let mut tri_centroids = Vec::with_capacity(master_tris.len());
        for &[m0, m1, m2] in &master_tris {
            let mut master_face = [m0, m1, m2];
            let (Some(&p0), Some(&p1), Some(&p2)) = (
                combined_mesh.nodes.get(m0),
                combined_mesh.nodes.get(m1),
                combined_mesh.nodes.get(m2),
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
                && let Some(&p_opp) = combined_mesh.nodes.get(opp)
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
            let Some(&sp) = combined_mesh.nodes.get(s_node) else {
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
            if let Some(&(master_face, _)) = best {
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
