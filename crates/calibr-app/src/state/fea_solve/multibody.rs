//! Multi-body solid tetrahedral meshing, tie constraints, and multi-body BC/contact assembly.

use std::collections::{BTreeMap, BTreeSet};

use calibr::features::{BodyRole, BodyState, KernelSolid, PartEvaluation};
use calibr::model::BodyId;
use calibr::sim::{
    AnalysisImprintMap, ContactPairSpec, ConvectionBc, DirichletBc, FixedTemperatureBc,
    IsotropicMaterial, LoadSpec, NodalLoad, SupportSpec, SurfaceHeatFlux, TargetGeometry, TetMesh,
    TieConstraint, generate_tet_mesh_from_solid, generate_tet_mesh_with_controls,
};

use super::super::{
    SimContactMode, SimLoadKind, SimSetupState, SimSupportKind, SimTargetRegion, SimThermalBcKind,
};
use super::mesh_and_bcs::{
    FaceLoadGeometry, assemble_bc_and_nodal_loads, build_static_study_specs,
    extract_mesh_regions_and_controls_for_body, mesh_aabb, parse_extremal_axis,
    parse_face_set_name, resolve_face_ids_for_body_label, resolve_load_force_vector,
    select_boundary_nodes_with_box, target_centroid_and_normal,
};
use super::solvers::{
    build_contact_pairs_for_mesh, collect_thermal_bcs, resolve_region_nodes_and_tris,
};
use crate::error::AppError;

pub(super) struct BodyMeshPart<'a> {
    pub(super) bid: BodyId,
    pub(super) solid: &'a KernelSolid,
    pub(super) mesh: TetMesh,
    pub(super) imprint: Option<AnalysisImprintMap>,
    pub(super) yield_mpa: f64,
    pub(super) cte_per_k: f64,
    pub(super) node_map: Vec<usize>,
}

pub(super) struct MultiBodyMeshResult<'a> {
    pub(super) mesh: TetMesh,
    pub(super) parts: Vec<BodyMeshPart<'a>>,
    pub(super) materials: Vec<IsotropicMaterial>,
    pub(super) elem_mat_ids: Vec<usize>,
    pub(super) tie_constraints: Vec<TieConstraint>,
}

pub(super) fn collect_solid_bodies<'a>(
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

pub(super) fn mesh_all_solid_bodies<'a>(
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

pub(super) fn build_static_study_specs_multibody(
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

pub(super) fn build_bcs_and_loads_for_multibody_mesh(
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

pub(super) fn collect_thermal_bcs_multibody(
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

pub(super) fn build_contact_pairs_for_multibody_mesh(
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
