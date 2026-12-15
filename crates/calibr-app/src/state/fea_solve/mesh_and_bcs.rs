//! Face geometry metrics, boundary-node selection, mesh regions, and BC/load assembly.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{FaceId, FaceSignature, Surface, SurfaceKind};
use calibr::features::{BodyState, KernelSolid, PartEvaluation};
use calibr::model::{BodyId, EntityAnchor};
use calibr::sim::{
    AnalysisImprintMap, DirichletBc, LoadSpec, LocalizedRegionSpec, MeshControlSpec, NodalLoad,
    SimError, SupportSpec, SurfaceTraction, TargetGeometry, TetMesh,
};
use calibr::view::CadScene;

use super::super::{SimLoadDirection, SimLoadKind, SimSetupState, SimSupportKind, SimTargetRegion};
use super::solvers::resolve_region_nodes_and_tris;
use crate::error::AppError;

pub(super) fn parse_face_set_name(set_name: &str) -> Option<(u32, BodyId)> {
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

pub(super) fn normalize_vec3(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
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
    pub(crate) perimeter_edges: Vec<([f64; 3], [f64; 3])>,
    pub(crate) triangles: Vec<[[f64; 3]; 3]>,
}

fn quantize_coord_key(p: [f64; 3]) -> [i64; 3] {
    [
        (p[0] * 10_000.0).round() as i64,
        (p[1] * 10_000.0).round() as i64,
        (p[2] * 10_000.0).round() as i64,
    ]
}

type QuantizedEdgeKey = ([i64; 3], [i64; 3]);
type EdgeSegment3d = ([f64; 3], [f64; 3]);

fn collect_boundary_edges_from_tris(tris: &[[[f64; 3]; 3]]) -> Vec<EdgeSegment3d> {
    let mut edge_counts: BTreeMap<QuantizedEdgeKey, (usize, EdgeSegment3d)> = BTreeMap::new();
    for &[p0, p1, p2] in tris {
        for (a, b) in [(p0, p1), (p1, p2), (p2, p0)] {
            let qa = quantize_coord_key(a);
            let qb = quantize_coord_key(b);
            if qa == qb {
                continue;
            }
            let (key, seg) = if qa < qb {
                ((qa, qb), (a, b))
            } else {
                ((qb, qa), (b, a))
            };
            let entry = edge_counts.entry(key).or_insert((0, seg));
            entry.0 += 1;
        }
    }
    edge_counts
        .into_values()
        .filter_map(|(count, seg)| (count == 1).then_some(seg))
        .collect()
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

    let mut fallback_dir = [0.0_f64; 3];
    fallback_dir[axis] = if want_max { 1.0 } else { -1.0 };

    let mut flat_area = 0.0_f64;
    let mut flat_c = [0.0_f64; 3];
    let mut flat_n = [0.0_f64; 3];
    let mut flat_min = [f64::INFINITY; 3];
    let mut flat_max = [f64::NEG_INFINITY; 3];
    let mut flat_tris: Vec<[[f64; 3]; 3]> = Vec::new();
    for face in faces.values() {
        let touches_ext = if want_max {
            face.fmax[axis] >= target_ext - tol
        } else {
            face.fmin[axis] <= target_ext + tol
        };
        let is_planar_at_ext = (face.fmax[axis] - face.fmin[axis]) <= tol;
        let face_n = normalize_vec3(face.weighted_n, fallback_dir);
        let same_outward_normal = face_n[axis] * fallback_dir[axis] >= 0.99;
        if touches_ext && is_planar_at_ext && same_outward_normal {
            flat_area += face.area2;
            for k in 0..3 {
                flat_c[k] += face.weighted_c[k];
                flat_n[k] += face.weighted_n[k];
                flat_min[k] = flat_min[k].min(face.fmin[k]);
                flat_max[k] = flat_max[k].max(face.fmax[k]);
            }
            flat_tris.extend_from_slice(&face.triangles);
        }
    }

    if flat_area > 0.0 {
        let inv = 1.0 / flat_area;
        let centroid = [flat_c[0] * inv, flat_c[1] * inv, flat_c[2] * inv];
        let mut n = normalize_vec3(flat_n, fallback_dir);
        if n[axis] * fallback_dir[axis] < 0.0 {
            n = [-n[0], -n[1], -n[2]];
        }
        let flat_edges = collect_boundary_edges_from_tris(&flat_tris);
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

#[cfg(test)]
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

    let mut load_tris: Vec<[usize; 3]> = Vec::new();
    let (mut load_nodes, load_geom) = if let Some(anchor) = load_anchor {
        let fid = calibr_study::resolve_face_anchor_on_body(body, anchor)?;
        let (nodes, tris) = calibr_study::collect_face_nodes_and_tris_on_mesh(mesh, fid);
        if nodes.is_empty() {
            return Err(SimError::MeshQuality(format!(
                "resolved load face {fid:?} produced zero mesh boundary nodes"
            )));
        }
        let geom = face_load_geometry_from_mesh_tris(&mesh.nodes, &tris);
        load_tris = tris;
        (nodes, geom)
    } else {
        let fids = if load_face_box_fallback.is_none() {
            resolve_face_ids_for_label(&body.solid, Some((mesh, None)), &setup.load_set)
        } else {
            Vec::new()
        };
        let mut nodes = BTreeSet::new();
        for &fid in &fids {
            let (fnodes, ftris) = calibr_study::collect_face_nodes_and_tris_on_mesh(mesh, fid);
            nodes.extend(fnodes);
            load_tris.extend(ftris);
        }
        if nodes.is_empty() {
            load_tris.clear();
            nodes = select_boundary_nodes_with_mesh_and_box(
                Some(mesh),
                Some(&body.solid),
                None,
                &mesh.nodes,
                &setup.load_set,
                false,
                load_face_box_fallback,
            );
        }
        let geom = if !load_tris.is_empty() {
            face_load_geometry_from_mesh_tris(&mesh.nodes, &load_tris)
        } else {
            fids.into_iter().find_map(|fid| {
                let (_, tris) = calibr_study::collect_face_nodes_and_tris_on_mesh(mesh, fid);
                face_load_geometry_from_mesh_tris(&mesh.nodes, &tris)
            })
        };
        (nodes, geom)
    };

    if setup.load_kind == SimLoadKind::DistributedForce
        && !load_tris.is_empty()
        && let Some(ref geom) = load_geom
        && geom.area_mm2 > 1e-9
        && !load_tris
            .iter()
            .all(|tri| tri.iter().all(|ni| fixed_nodes.contains(ni)))
    {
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
        let bc = DirichletBc {
            nodes: fixed_nodes,
            fix_xyz: [true, true, true],
            prescribed_mm: [0.0, 0.0, 0.0],
        };
        let inv_area = geom.area_mm2.recip();
        let traction = SurfaceTraction {
            triangles: load_tris,
            traction_mpa: [
                resolved_force_n[0] * inv_area,
                resolved_force_n[1] * inv_area,
                resolved_force_n[2] * inv_area,
            ],
        };
        return Ok((vec![bc], Vec::new(), vec![traction]));
    }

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
pub(super) fn build_bcs_and_loads_for_mesh_inner(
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

pub(super) fn assemble_bc_and_nodal_loads(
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

fn collect_subface_boundary_nodes(
    mesh: &TetMesh,
    imprint: Option<&AnalysisImprintMap>,
    orig_fid: FaceId,
    selected: &mut BTreeSet<usize>,
) {
    let subfaces = imprint
        .map(|imp| imp.subfaces_for_face(orig_fid))
        .unwrap_or_else(|| vec![orig_fid]);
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
}

pub(in crate::state) fn select_boundary_nodes_with_mesh_and_box(
    tet_mesh: Option<&TetMesh>,
    solid: Option<&KernelSolid>,
    imprint: Option<&AnalysisImprintMap>,
    nodes: &[[f64; 3]],
    set_name: &str,
    is_fixed: bool,
    face_box: Option<([f64; 3], [f64; 3])>,
) -> BTreeSet<usize> {
    if let (Some(mesh), Some(sol)) = (tet_mesh, solid) {
        if let Some((face_idx, _)) = parse_face_set_name(set_name) {
            if let Some(orig_fid) = sol
                .face_ids()
                .into_iter()
                .find(|fid| fid.index() == face_idx)
            {
                let mut selected = BTreeSet::new();
                collect_subface_boundary_nodes(mesh, imprint, orig_fid, &mut selected);
                if !selected.is_empty() {
                    return selected;
                }
            }
        } else if face_box.is_none() && parse_extremal_axis(set_name).is_some() {
            let mut selected = BTreeSet::new();
            for orig_fid in resolve_face_ids_for_label(sol, Some((mesh, imprint)), set_name) {
                collect_subface_boundary_nodes(mesh, imprint, orig_fid, &mut selected);
            }
            if !selected.is_empty() {
                return selected;
            }
        }
    }
    select_boundary_nodes_with_box(nodes, set_name, is_fixed, face_box)
}

pub(in crate::state) fn select_boundary_nodes_with_box(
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

pub(in crate::state) fn mesh_aabb(positions: &[[f64; 3]]) -> Option<([f64; 3], [f64; 3])> {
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

pub(super) fn parse_extremal_axis(label: &str) -> Option<(usize, bool)> {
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

pub(super) fn resolve_face_ids_for_body_label(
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

pub(super) fn extract_mesh_regions_and_controls_for_body(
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

pub(super) fn target_geometry_for_region(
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

pub(super) fn target_centroid_and_normal(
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

pub(super) fn resolve_load_force_vector(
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

pub(super) fn build_static_study_specs(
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
