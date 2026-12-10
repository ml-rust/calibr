//! Watertight Tet4/Tet10 meshing, mesh quality checks, and automated FEA defeaturing.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use cadr::brep::{
    BrepError, BrepModel, Curve, FaceId, SolidId, Surface, TessellationConfig, TessellationLod,
    TriangleBvh, tessellate_solid,
};
use cadr::predicates::{Orientation, incircle, insphere, orient2d, orient3d, orient3d_exact_sign};
use calibr_model::{
    ConfigId, CstDocument, CstPatch, Dimension, FamilyTable, FeatureId, PatchOp, Quantity, Unit,
    to_unit,
};
use serde::{Deserialize, Serialize};

use crate::error::{
    SimError, add3, cross3, dot3, invert_jac_3x3_t, norm_sq3, norm3, scale3, solid_angle_winding,
    sub3,
};

/// Supported finite-element study types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StudyKind {
    /// Linear static structural stress and displacement.
    LinearStatic,
    /// Undamped natural frequency modal analysis.
    Modal,
    /// Linear eigenvalue buckling analysis.
    Buckling,
    /// Steady-state thermal conduction.
    Thermal,
}

/// Polynomial interpolation order and boundary curvature mode for tetrahedral elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ElementOrder {
    /// Four-node linear tetrahedron (`[n0, n1, n2, n3]`).
    Tet4,
    /// Ten-node quadratic tetrahedron with straight-sided midside nodes (`C3D10` ordering:
    /// `[n0..n3, (0,1), (1,2), (2,0), (0,3), (1,3), (2,3)]`).
    Tet10Straight,
    /// Ten-node quadratic tetrahedron with boundary midside nodes projected onto curved CAD geometry
    /// and checked for positive Gauss-point Jacobians.
    Tet10Curved,
}

/// Geometric quality metrics for a tetrahedral volume mesh.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshQualityReport {
    /// Total number of tetrahedral elements checked.
    pub element_count: usize,
    /// Total number of nodes referenced by the mesh.
    pub node_count: usize,
    /// Minimum signed element volume in cubic millimeters.
    pub min_volume_mm3: f64,
    /// Maximum signed element volume in cubic millimeters.
    pub max_volume_mm3: f64,
    /// Sum of signed element volumes across all elements in cubic millimeters.
    pub total_volume_mm3: f64,
    /// Minimum normalized corner Jacobian across all elements (`<= 1.0`, must be `> 0.0`).
    pub min_scaled_jacobian: f64,
    /// Count of elements with non-positive volume, missing nodes, or non-positive Gauss `det(J)`.
    pub inverted_elements: usize,
    /// Minimum Jacobian determinant sampled at Gauss integration points (all 4 points for `Tet10`).
    pub min_gauss_det_j: f64,
    /// `true` when the mesh is non-empty and all elements satisfy positive volume and Gauss `det(J)`.
    pub is_valid: bool,
}

/// Conforming 3D tetrahedral finite-element mesh with B-Rep face provenance and named node sets.
#[derive(Debug, Clone, PartialEq)]
pub struct TetMesh {
    /// Nodal 3D coordinates `[x, y, z]` in millimeters.
    pub nodes: Vec<[f64; 3]>,
    /// Element node connectivity (`len == 4` for `Tet4`, `len == 10` for `Tet10*`).
    pub elements: Vec<Vec<usize>>,
    /// Polynomial order and edge curvature configuration.
    pub order: ElementOrder,
    /// Mesh node indices (corners and boundary midsides) lying on each B-Rep [`FaceId`].
    pub boundary_face_nodes: BTreeMap<FaceId, BTreeSet<usize>>,
    /// Named node sets (such as `x_min`, `x_max`, `y_min`, `y_max`, `z_min`, `z_max`).
    pub named_sets: BTreeMap<String, BTreeSet<usize>>,
}

impl TetMesh {
    /// Evaluates volume bounds, scaled corner Jacobians, and 4-point Gauss `det(J)` for `Tet10`.
    pub fn quality_report(&self) -> MeshQualityReport {
        if self.elements.is_empty() || self.nodes.is_empty() {
            return MeshQualityReport {
                element_count: self.elements.len(),
                node_count: self.nodes.len(),
                min_volume_mm3: 0.0,
                max_volume_mm3: 0.0,
                total_volume_mm3: 0.0,
                min_scaled_jacobian: 0.0,
                inverted_elements: self.elements.len(),
                min_gauss_det_j: 0.0,
                is_valid: false,
            };
        }

        let expected_len = match self.order {
            ElementOrder::Tet4 => 4,
            ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => 10,
        };

        let mut min_vol = f64::INFINITY;
        let mut max_vol = f64::NEG_INFINITY;
        let mut total_vol = 0.0_f64;
        let mut min_sj = f64::INFINITY;
        let mut min_det_j = f64::INFINITY;
        let mut inverted = 0usize;

        for elem in &self.elements {
            if elem.len() != expected_len || elem.iter().any(|&idx| idx >= self.nodes.len()) {
                inverted += 1;
                min_vol = min_vol.min(-1.0);
                min_sj = min_sj.min(-1.0);
                min_det_j = min_det_j.min(-1.0);
                continue;
            }

            let c = [
                self.nodes[elem[0]],
                self.nodes[elem[1]],
                self.nodes[elem[2]],
                self.nodes[elem[3]],
            ];
            let linear_det = tet_det4(c[0], c[1], c[2], c[3]);
            let vol = linear_det / 6.0;
            let sj = tet_min_scaled_jacobian(c);

            let elem_min_det_j = match self.order {
                ElementOrder::Tet4 => linear_det,
                ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => {
                    let mut pts10 = [[0.0_f64; 3]; 10];
                    for (slot, &ni) in pts10.iter_mut().zip(elem.iter()) {
                        *slot = self.nodes[ni];
                    }
                    tet10_min_gauss_det_j(&pts10)
                }
            };

            min_vol = min_vol.min(vol);
            max_vol = max_vol.max(vol);
            total_vol += vol;
            min_sj = min_sj.min(sj);
            min_det_j = min_det_j.min(elem_min_det_j);

            if !vol.is_finite()
                || vol <= 0.0
                || !sj.is_finite()
                || sj <= 0.0
                || !elem_min_det_j.is_finite()
                || elem_min_det_j <= 0.0
            {
                inverted += 1;
            }
        }

        let is_valid = inverted == 0
            && min_vol.is_finite()
            && min_vol > 0.0
            && min_sj.is_finite()
            && min_sj > 0.0
            && min_det_j.is_finite()
            && min_det_j > 0.0
            && total_vol.is_finite()
            && total_vol > 0.0;

        MeshQualityReport {
            element_count: self.elements.len(),
            node_count: self.nodes.len(),
            min_volume_mm3: min_vol,
            max_volume_mm3: max_vol,
            total_volume_mm3: total_vol,
            min_scaled_jacobian: min_sj,
            inverted_elements: inverted,
            min_gauss_det_j: min_det_j,
            is_valid,
        }
    }

    /// Returns all outward-oriented corner boundary triangles `[n0, n1, n2]` appearing on the exterior shell.
    pub fn boundary_triangles(&self) -> Vec<[usize; 3]> {
        let mut face_counts: BTreeMap<[usize; 3], (usize, [usize; 3], usize)> = BTreeMap::new();
        for elem in &self.elements {
            if elem.len() < 4 {
                continue;
            }
            let faces = [
                ([elem[0], elem[2], elem[1]], elem[3]),
                ([elem[0], elem[1], elem[3]], elem[2]),
                ([elem[1], elem[2], elem[3]], elem[0]),
                ([elem[2], elem[0], elem[3]], elem[1]),
            ];
            for (tri, opp) in faces {
                let key = sorted_tri_key(tri[0], tri[1], tri[2]);
                face_counts
                    .entry(key)
                    .and_modify(|e| e.0 += 1)
                    .or_insert((1, tri, opp));
            }
        }

        let mut out = Vec::new();
        for (_, (count, tri, opp)) in face_counts {
            if count == 1 && tri.iter().all(|&n| n < self.nodes.len()) && opp < self.nodes.len() {
                let p0 = self.nodes[tri[0]];
                let p1 = self.nodes[tri[1]];
                let p2 = self.nodes[tri[2]];
                let p_opp = self.nodes[opp];
                let cross = cross3(sub3(p1, p0), sub3(p2, p0));
                if dot3(cross, sub3(p_opp, p0)) > 0.0 {
                    out.push([tri[0], tri[2], tri[1]]);
                } else {
                    out.push(tri);
                }
            }
        }
        out
    }

    /// Returns all outward-oriented boundary triangles whose nodes belong to `named_sets[set_name]`.
    pub fn boundary_triangles_in_set(&self, set_name: &str) -> Vec<[usize; 3]> {
        let Some(nodes) = self.named_sets.get(set_name) else {
            return Vec::new();
        };
        let mids = self.edge_midside_lookup();
        self.boundary_triangles()
            .into_iter()
            .filter(|tri| self.triangle_matches_node_set(tri, nodes, &mids))
            .collect()
    }

    /// Returns all outward-oriented boundary triangles belonging to B-Rep `face`.
    pub fn boundary_triangles_for_face(&self, face: FaceId) -> Vec<[usize; 3]> {
        let Some(nodes) = self.boundary_face_nodes.get(&face) else {
            return Vec::new();
        };
        let mids = self.edge_midside_lookup();
        self.boundary_triangles()
            .into_iter()
            .filter(|tri| self.triangle_matches_node_set(tri, nodes, &mids))
            .collect()
    }

    fn triangle_matches_node_set(
        &self,
        tri: &[usize; 3],
        nodes: &BTreeSet<usize>,
        mids: &BTreeMap<(usize, usize), usize>,
    ) -> bool {
        if !tri.iter().all(|n| nodes.contains(n)) {
            return false;
        }
        if matches!(
            self.order,
            ElementOrder::Tet10Straight | ElementOrder::Tet10Curved
        ) {
            for e in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                let key = sorted_edge_key(e.0, e.1);
                if let Some(&m) = mids.get(&key)
                    && !nodes.contains(&m)
                {
                    return false;
                }
            }
        }
        true
    }

    pub(crate) fn edge_midside_lookup(&self) -> BTreeMap<(usize, usize), usize> {
        let mut map = BTreeMap::new();
        if matches!(
            self.order,
            ElementOrder::Tet10Straight | ElementOrder::Tet10Curved
        ) {
            for elem in &self.elements {
                if elem.len() == 10 {
                    let pairs = [
                        (elem[0], elem[1], elem[4]),
                        (elem[1], elem[2], elem[5]),
                        (elem[2], elem[0], elem[6]),
                        (elem[0], elem[3], elem[7]),
                        (elem[1], elem[3], elem[8]),
                        (elem[2], elem[3], elem[9]),
                    ];
                    for (a, b, m) in pairs {
                        map.insert(sorted_edge_key(a, b), m);
                    }
                }
            }
        }
        map
    }
}

/// Suppresses active fillet features with radius `< fea_defeature_min_radius_mm` in a cloned
/// configuration variant without mutating manufacturing configurations or raw feature suppression.
pub fn defeature_for_fea(
    doc: &CstDocument,
    config_id: Option<ConfigId>,
) -> Result<(CstDocument, BTreeSet<FeatureId>), SimError> {
    let table = FamilyTable::from_document(doc)?;
    let resolved = table.resolve(doc, config_id)?;

    let Some(min_radius_mm) = resolved.fea_defeature_min_radius_mm else {
        return Ok((doc.clone(), BTreeSet::new()));
    };
    if !min_radius_mm.is_finite() || min_radius_mm < 0.0 {
        return Err(SimError::Defeature(format!(
            "fea_defeature_min_radius_mm must be finite and non-negative, got {min_radius_mm}"
        )));
    }

    let doc_unit = doc.header().units;
    let mut to_suppress = BTreeSet::new();
    let decl_map: BTreeMap<FeatureId, _> = doc.features().into_iter().map(|d| (d.id, d)).collect();

    for &fid in &resolved.plan.active_order {
        let Some(decl) = decl_map.get(&fid) else {
            continue;
        };
        if !decl.kind.eq_ignore_ascii_case("fillet") {
            continue;
        }
        let radius_mm = eval_fillet_radius_mm(decl, &resolved.parameters, doc_unit)?;
        if radius_mm < min_radius_mm {
            to_suppress.insert(fid);
        }
    }

    let mut out_doc = doc.clone();
    if to_suppress.is_empty() {
        return Ok((out_doc, to_suppress));
    }

    let target_cfg = match resolved.config {
        Some(mut cfg) if cfg.bom_excluded => {
            for &fid in &to_suppress {
                cfg.suppress_overrides.insert(fid, true);
            }
            cfg
        }
        other_opt => {
            let max_id = doc.configs().iter().map(|c| c.id.0).max().unwrap_or(0);
            let mut fea_cfg = match other_opt {
                Some(base) => base,
                None => calibr_model::Configuration::new(ConfigId(max_id + 1), "FEA Defeatured"),
            };
            fea_cfg.id = ConfigId(max_id + 1);
            fea_cfg.name = "FEA Defeatured".to_string();
            fea_cfg.bom_excluded = true;
            fea_cfg.fea_defeature_min_radius_mm = Some(min_radius_mm);
            for &fid in &to_suppress {
                fea_cfg.suppress_overrides.insert(fid, true);
            }
            fea_cfg
        }
    };

    let target_id = target_cfg.id;
    let patch = CstPatch::new(vec![
        PatchOp::UpsertConfig(Box::new(target_cfg)),
        PatchOp::SetActiveConfig(Some(target_id)),
    ]);
    let _inv = out_doc.apply_patch(&patch)?;
    let _verify = FamilyTable::from_document(&out_doc)?.resolve(&out_doc, Some(target_id))?;

    Ok((out_doc, to_suppress))
}

fn eval_fillet_radius_mm(
    decl: &calibr_model::FeatureDecl,
    params: &calibr_model::ParameterTable,
    doc_unit: Unit,
) -> Result<f64, SimError> {
    let raw_radius = decl
        .params
        .get("radius")
        .or_else(|| decl.params.get("r"))
        .ok_or_else(|| {
            SimError::Defeature(format!(
                "fillet feature {} `{}` is missing `radius` or `r` parameter",
                decl.id, decl.name
            ))
        })?;
    let trimmed = raw_radius.trim().trim_matches('"');
    let qty = params.eval_expr(trimmed)?;
    let length_qty = if qty.dim == Dimension::DIMENSIONLESS {
        Quantity::from_unit(qty.value, doc_unit)?
    } else {
        qty
    };
    let radius_mm = to_unit(length_qty, Unit::Mm)?;
    if !radius_mm.is_finite() || radius_mm <= 0.0 {
        return Err(SimError::Defeature(format!(
            "fillet feature {} has invalid radius {radius_mm} mm",
            decl.id
        )));
    }
    Ok(radius_mm)
}

/// Generates a structured, exactly conforming 5-tetrahedra-per-cell `Tet4` or `Tet10` mesh
/// over `[origin, origin + dims]` with boundary sets `x_min`, `x_max`, `y_min`, `y_max`, `z_min`, `z_max`.
pub fn generate_tet_mesh_from_box(
    origin: [f64; 3],
    dims: [f64; 3],
    nx: usize,
    ny: usize,
    nz: usize,
    order: ElementOrder,
) -> Result<TetMesh, SimError> {
    for (label, v) in [("origin", origin), ("dims", dims)] {
        if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
            return Err(SimError::InvalidParameter(format!(
                "{label} contains non-finite coordinates"
            )));
        }
    }
    if dims[0] <= 0.0 || dims[1] <= 0.0 || dims[2] <= 0.0 {
        return Err(SimError::InvalidParameter(format!(
            "box dimensions must be positive, got {dims:?}"
        )));
    }
    if nx == 0 || ny == 0 || nz == 0 {
        return Err(SimError::InvalidParameter(format!(
            "subdivisions (nx, ny, nz) must be >= 1, got ({nx}, {ny}, {nz})"
        )));
    }

    let stride_y = nx + 1;
    let stride_z = (nx + 1) * (ny + 1);
    let node_idx =
        |ix: usize, iy: usize, iz: usize| -> usize { iz * stride_z + iy * stride_y + ix };

    let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
    let mut x_min = BTreeSet::new();
    let mut x_max = BTreeSet::new();
    let mut y_min = BTreeSet::new();
    let mut y_max = BTreeSet::new();
    let mut z_min = BTreeSet::new();
    let mut z_max = BTreeSet::new();

    for iz in 0..=nz {
        let z = origin[2] + dims[2] * (iz as f64) / (nz as f64);
        for iy in 0..=ny {
            let y = origin[1] + dims[1] * (iy as f64) / (ny as f64);
            for ix in 0..=nx {
                let x = origin[0] + dims[0] * (ix as f64) / (nx as f64);
                let id = nodes.len();
                nodes.push([x, y, z]);
                if ix == 0 {
                    x_min.insert(id);
                }
                if ix == nx {
                    x_max.insert(id);
                }
                if iy == 0 {
                    y_min.insert(id);
                }
                if iy == ny {
                    y_max.insert(id);
                }
                if iz == 0 {
                    z_min.insert(id);
                }
                if iz == nz {
                    z_max.insert(id);
                }
            }
        }
    }

    let mut tet4_elems = Vec::with_capacity(nx * ny * nz * 5);
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let v000 = node_idx(ix, iy, iz);
                let v100 = node_idx(ix + 1, iy, iz);
                let v010 = node_idx(ix, iy + 1, iz);
                let v110 = node_idx(ix + 1, iy + 1, iz);
                let v001 = node_idx(ix, iy, iz + 1);
                let v101 = node_idx(ix + 1, iy, iz + 1);
                let v011 = node_idx(ix, iy + 1, iz + 1);
                let v111 = node_idx(ix + 1, iy + 1, iz + 1);

                let cell_tets = if (ix + iy + iz).is_multiple_of(2) {
                    [
                        [v000, v100, v010, v001],
                        [v110, v010, v100, v111],
                        [v101, v100, v001, v111],
                        [v011, v001, v010, v111],
                        [v100, v010, v001, v111],
                    ]
                } else {
                    [
                        [v100, v110, v000, v101],
                        [v010, v000, v110, v011],
                        [v001, v101, v000, v011],
                        [v111, v110, v101, v011],
                        [v000, v110, v011, v101],
                    ]
                };
                for t in cell_tets {
                    tet4_elems.push(t);
                }
            }
        }
    }

    let (nodes, elements, edge_mids) = match order {
        ElementOrder::Tet4 => {
            let elems = tet4_elems.into_iter().map(|t| t.to_vec()).collect();
            (nodes, elems, BTreeMap::new())
        }
        ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => {
            promote_tet4_to_tet10(nodes, &tet4_elems)
        }
    };

    for ((a, b), mid) in &edge_mids {
        for set in [
            &mut x_min, &mut x_max, &mut y_min, &mut y_max, &mut z_min, &mut z_max,
        ] {
            if set.contains(a) && set.contains(b) {
                set.insert(*mid);
            }
        }
    }

    let mut named_sets = BTreeMap::new();
    named_sets.insert("x_min".to_string(), x_min);
    named_sets.insert("x_max".to_string(), x_max);
    named_sets.insert("y_min".to_string(), y_min);
    named_sets.insert("y_max".to_string(), y_max);
    named_sets.insert("z_min".to_string(), z_min);
    named_sets.insert("z_max".to_string(), z_max);

    let mesh = TetMesh {
        nodes,
        elements,
        order,
        boundary_face_nodes: BTreeMap::new(),
        named_sets,
    };

    let report = mesh.quality_report();
    if !report.is_valid {
        return Err(SimError::MeshQuality(format!(
            "generated box mesh failed quality check: inverted={}, min_vol={:.3e}, min_det_j={:.3e}",
            report.inverted_elements, report.min_volume_mm3, report.min_gauss_det_j
        )));
    }
    Ok(mesh)
}

/// Generates a watertight conforming `Tet4` or `Tet10` volumetric mesh from a closed manifold
/// B-Rep `solid`, preserving [`FaceId`] boundary sets and projecting `Tet10Curved` midsides.
pub fn generate_tet_mesh_from_solid(
    model: &BrepModel,
    solid: SolidId,
    target_edge_mm: f64,
    order: ElementOrder,
) -> Result<TetMesh, SimError> {
    if !target_edge_mm.is_finite() || target_edge_mm <= 0.0 {
        return Err(SimError::InvalidParameter(format!(
            "target_edge_mm must be finite and positive, got {target_edge_mm}"
        )));
    }

    let trace = std::env::var_os("CALIBR_SIM_TRACE").is_some();
    let mut t_step = trace.then(std::time::Instant::now);

    match model.check_manifold_and_euler(solid) {
        Ok(_) => {}
        Err(
            e @ (BrepError::OpenShell(_)
            | BrepError::NonManifoldEdge(_)
            | BrepError::EulerMismatch(_)),
        ) => {
            return Err(SimError::NonWatertight(e.to_string()));
        }
        Err(other) => return Err(SimError::Brep(other)),
    }
    if let Some(t) = t_step.as_mut() {
        eprintln!(
            "[mesher] check_manifold_and_euler: {} ms",
            t.elapsed().as_millis()
        );
        *t = std::time::Instant::now();
    }

    let tess_cfg = TessellationConfig {
        chordal_tolerance: (0.03 * target_edge_mm).clamp(1e-3, 6.0),
        angular_tolerance: std::f64::consts::FRAC_PI_4,
        max_edge_length: Some(target_edge_mm),
        min_edge_subdivisions: 1,
    };
    let tess = tessellate_solid(model, solid, TessellationLod::Custom(tess_cfg))?;
    if tess.welded_positions.is_empty() || tess.welded_triangles.is_empty() {
        return Err(SimError::NonWatertight(
            "tessellated solid produced an empty surface mesh".to_string(),
        ));
    }

    let mut pts = tess.welded_positions;
    let mut surf_tris: Vec<([usize; 3], FaceId)> = tess
        .welded_triangles
        .into_iter()
        .zip(tess.triangle_faces)
        .collect();
    if let Some(t) = t_step.as_mut() {
        eprintln!(
            "[mesher] tessellate_solid: pts={}, surf_tris={} in {} ms",
            pts.len(),
            surf_tris.len(),
            t.elapsed().as_millis()
        );
        *t = std::time::Instant::now();
    }

    // Refine large planar face interior triangles before 3D tetrahedralization.
    refine_planar_surface_triangles(model, &mut pts, &mut surf_tris, target_edge_mm)?;
    if let Some(t) = t_step.as_mut() {
        eprintln!(
            "[mesher] refine_planar_surface_triangles: pts={}, surf_tris={} in {} ms",
            pts.len(),
            surf_tris.len(),
            t.elapsed().as_millis()
        );
        *t = std::time::Instant::now();
    }

    let interior_pts = generate_interior_points(&pts, &surf_tris, target_edge_mm);
    if let Some(t) = t_step.as_mut() {
        eprintln!(
            "[mesher] generate_interior_points: interior_pts={} in {} ms",
            interior_pts.len(),
            t.elapsed().as_millis()
        );
        *t = std::time::Instant::now();
    }

    let mut del = Delaunay3d::new(pts.clone(), &surf_tris)?;
    for v in 0..pts.len() {
        del.insert_point(v)?;
    }

    let interior_indices = del.append_points(&interior_pts);
    for v in interior_indices {
        del.insert_point(v)?;
    }
    if let Some(t) = t_step.as_mut() {
        eprintln!(
            "[mesher] Delaunay3d insert_point: tets={} in {} ms",
            del.tets.len(),
            t.elapsed().as_millis()
        );
        *t = std::time::Instant::now();
    }

    // Recover sharp B-Rep ridges and all boundary edges/faces as actual tetrahedral entities.
    let edge_res = del.recover_boundary_edges(32, trace);
    if let Some(t) = t_step.as_mut() {
        let rounds = edge_res.as_ref().map_or(0, |&r| r);
        eprintln!(
            "[mesher] recover_boundary_edges: rounds={rounds}, surf_tris={} in {} ms",
            del.surf_tris.len(),
            t.elapsed().as_millis()
        );
        *t = std::time::Instant::now();
    }
    edge_res?;

    let face_res = del.recover_boundary_faces(64, trace);
    if let Some(t) = t_step.as_mut() {
        let rounds = face_res.as_ref().map_or(0, |&r| r);
        eprintln!(
            "[mesher] recover_boundary_faces: rounds={rounds}, surf_tris={} in {} ms",
            del.surf_tris.len(),
            t.elapsed().as_millis()
        );
        *t = std::time::Instant::now();
    }
    face_res?;

    del.eliminate_interior_slivers(trace)?;
    if let Some(t) = t_step.as_mut() {
        *t = std::time::Instant::now();
    }

    // Extract strictly interior tets inside the closed surface membrane using solid-angle winding.
    let (raw_nodes, raw_tets, raw_surf_tris) = del.extract_interior_mesh()?;
    if raw_tets.is_empty() {
        return Err(SimError::MeshQuality(
            "3D tetrahedralization recovered zero interior elements".to_string(),
        ));
    }

    let (nodes, elements, edge_mids) = match order {
        ElementOrder::Tet4 => (
            raw_nodes,
            raw_tets.into_iter().map(|t| t.to_vec()).collect(),
            BTreeMap::new(),
        ),
        ElementOrder::Tet10Straight => {
            let (n10, e10, mids) = promote_tet4_to_tet10(raw_nodes, &raw_tets);
            (n10, e10, mids)
        }
        ElementOrder::Tet10Curved => {
            let (mut n10, e10, mids) = promote_tet4_to_tet10(raw_nodes, &raw_tets);
            project_and_untangle_curved_midsides(model, &mut n10, &e10, &mids, &raw_surf_tris)?;
            (n10, e10, mids)
        }
    };
    if let Some(t) = t_step {
        eprintln!(
            "[mesher] extract_interior_mesh + promote: nodes={}, elements={} in {} ms",
            nodes.len(),
            elements.len(),
            t.elapsed().as_millis()
        );
    }

    let mut boundary_face_nodes: BTreeMap<FaceId, BTreeSet<usize>> = BTreeMap::new();
    for (tri, fid) in &raw_surf_tris {
        let entry = boundary_face_nodes.entry(*fid).or_default();
        for &vi in tri {
            entry.insert(vi);
        }
        if matches!(
            order,
            ElementOrder::Tet10Straight | ElementOrder::Tet10Curved
        ) {
            for e in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                if let Some(&mid) = edge_mids.get(&sorted_edge_key(e.0, e.1)) {
                    entry.insert(mid);
                }
            }
        }
    }

    let mesh = TetMesh {
        nodes,
        elements,
        order,
        boundary_face_nodes,
        named_sets: BTreeMap::new(),
    };

    let report = mesh.quality_report();
    if !report.is_valid {
        return Err(SimError::MeshQuality(format!(
            "solid mesh failed quality check: inverted={}, min_vol={:.3e}, min_det_j={:.3e}",
            report.inverted_elements, report.min_volume_mm3, report.min_gauss_det_j
        )));
    }
    Ok(mesh)
}

pub(crate) fn sorted_edge_key(a: usize, b: usize) -> (usize, usize) {
    if a <= b { (a, b) } else { (b, a) }
}

fn sorted_tri_key(a: usize, b: usize, c: usize) -> [usize; 3] {
    let mut k = [a, b, c];
    k.sort_unstable();
    k
}

#[inline]
pub(crate) fn tet_det4(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3]) -> f64 {
    let a = sub3(p1, p0);
    let b = sub3(p2, p0);
    let c = sub3(p3, p0);
    dot3(a, cross3(b, c))
}

fn tet_min_scaled_jacobian(c: [[f64; 3]; 4]) -> f64 {
    let signed_det6 = tet_det4(c[0], c[1], c[2], c[3]);
    let corners = [(0, 1, 2, 3), (1, 2, 0, 3), (2, 0, 1, 3), (3, 0, 2, 1)];
    let mut min_j = f64::INFINITY;
    for (v0, v1, v2, v3) in corners {
        let e1 = sub3(c[v1], c[v0]);
        let e2 = sub3(c[v2], c[v0]);
        let e3 = sub3(c[v3], c[v0]);
        let denom = norm3(e1) * norm3(e2) * norm3(e3);
        if denom <= 0.0 || !denom.is_finite() {
            return -1.0;
        }
        // All 4 corner cycles above match det4 sign when multiplied cleanly by signed orientation.
        let det_local = dot3(e1, cross3(e2, e3));
        let sj = if signed_det6 > 0.0 {
            det_local.abs() / denom
        } else {
            -det_local.abs() / denom
        };
        min_j = min_j.min(sj);
    }
    min_j
}

/// 4-point symmetric degree-2 tetrahedral Gauss quadrature `(L0, L1, L2, L3, weight_ref)` where
/// `sum weight_ref = 1/6`.
pub(crate) fn tet_gauss4() -> [([f64; 4], f64); 4] {
    let s5 = 5.0_f64.sqrt();
    let a = (5.0 + 3.0 * s5) / 20.0;
    let b = (5.0 - s5) / 20.0;
    let w = 1.0 / 24.0;
    [
        ([a, b, b, b], w),
        ([b, a, b, b], w),
        ([b, b, a, b], w),
        ([b, b, b, a], w),
    ]
}

/// Evaluates `Tet10` shape functions and reference derivatives `[dN/dr, dN/ds, dN/dt]` at
/// barycentric coordinates `l = [L0, L1, L2, L3]`.
pub(crate) fn tet10_shape_and_dref(l: [f64; 4]) -> ([f64; 10], [[f64; 3]; 10]) {
    let dl_dref = [
        [-1.0_f64, -1.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];

    let mut n = [0.0_f64; 10];
    let mut dn = [[0.0_f64; 3]; 10];
    for i in 0..4 {
        let li = l[i];
        n[i] = li * (2.0 * li - 1.0);
        let factor = 4.0 * li - 1.0;
        for k in 0..3 {
            dn[i][k] = factor * dl_dref[i][k];
        }
    }

    let edge_pairs = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)];
    for (idx, &(a, b)) in edge_pairs.iter().enumerate() {
        let m = 4 + idx;
        n[m] = 4.0 * l[a] * l[b];
        for k in 0..3 {
            dn[m][k] = 4.0 * (l[b] * dl_dref[a][k] + l[a] * dl_dref[b][k]);
        }
    }

    (n, dn)
}

/// Evaluates `det(J)` for a `Tet10` element at barycentric point `l` and returns `det(J)` and
/// the spatial shape-function gradients `[dN/dx, dN/dy, dN/dz]`.
pub(crate) fn tet10_eval_jacobian(
    coords: &[[f64; 3]; 10],
    l: [f64; 4],
) -> (f64, [f64; 10], [[f64; 3]; 10]) {
    let (n, dn_ref) = tet10_shape_and_dref(l);
    // Use translation-invariant displacements (x_i - x_0) since sum_i dN_i/dxi == 0,
    // avoiding O(|x| * eps_f64) cancellation for elements far from the origin.
    let origin = coords[0];
    let mut jac = [[0.0_f64; 3]; 3];
    for (node, dnr) in coords[1..].iter().zip(dn_ref[1..].iter()) {
        let dx = sub3(*node, origin);
        for phys in 0..3 {
            for ref_k in 0..3 {
                jac[phys][ref_k] += dx[phys] * dnr[ref_k];
            }
        }
    }

    let (det_j, inv_opt) = invert_jac_3x3_t(jac);
    let Some(inv_jac_t) = inv_opt else {
        return (det_j, n, [[0.0; 3]; 10]);
    };

    let mut grad = [[0.0_f64; 3]; 10];
    for (g_slot, dnr) in grad.iter_mut().zip(dn_ref.iter()) {
        for phys in 0..3 {
            g_slot[phys] = inv_jac_t[phys][0] * dnr[0]
                + inv_jac_t[phys][1] * dnr[1]
                + inv_jac_t[phys][2] * dnr[2];
        }
    }

    (det_j, n, grad)
}

fn tet10_min_gauss_det_j(coords: &[[f64; 3]; 10]) -> f64 {
    let mut min_d = f64::INFINITY;
    for (l, _) in tet_gauss4() {
        let (det_j, _, _) = tet10_eval_jacobian(coords, l);
        min_d = min_d.min(det_j);
    }
    min_d
}

type PromotedTet10 = (
    Vec<[f64; 3]>,
    Vec<Vec<usize>>,
    BTreeMap<(usize, usize), usize>,
);

fn promote_tet4_to_tet10(mut nodes: Vec<[f64; 3]>, tet4_elems: &[[usize; 4]]) -> PromotedTet10 {
    let mut edge_mids: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut get_or_insert_mid = |a: usize, b: usize| -> usize {
        let key = sorted_edge_key(a, b);
        if let Some(&idx) = edge_mids.get(&key) {
            return idx;
        }
        let pa = nodes[a];
        let pb = nodes[b];
        let mid = [
            0.5 * (pa[0] + pb[0]),
            0.5 * (pa[1] + pb[1]),
            0.5 * (pa[2] + pb[2]),
        ];
        let idx = nodes.len();
        nodes.push(mid);
        edge_mids.insert(key, idx);
        idx
    };

    let mut elements = Vec::with_capacity(tet4_elems.len());
    for &[n0, n1, n2, n3] in tet4_elems {
        let n4 = get_or_insert_mid(n0, n1);
        let n5 = get_or_insert_mid(n1, n2);
        let n6 = get_or_insert_mid(n2, n0);
        let n7 = get_or_insert_mid(n0, n3);
        let n8 = get_or_insert_mid(n1, n3);
        let n9 = get_or_insert_mid(n2, n3);
        elements.push(vec![n0, n1, n2, n3, n4, n5, n6, n7, n8, n9]);
    }
    (nodes, elements, edge_mids)
}

fn project_and_untangle_curved_midsides(
    model: &BrepModel,
    nodes: &mut [[f64; 3]],
    elements: &[Vec<usize>],
    edge_mids: &BTreeMap<(usize, usize), usize>,
    surf_tris: &[([usize; 3], FaceId)],
) -> Result<(), SimError> {
    // Map boundary edge -> incident surface FaceId(s).
    let mut boundary_edge_faces: BTreeMap<(usize, usize), BTreeSet<FaceId>> = BTreeMap::new();
    for (tri, fid) in surf_tris {
        for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            boundary_edge_faces
                .entry(sorted_edge_key(a, b))
                .or_default()
                .insert(*fid);
        }
    }

    // Build reverse lookup: midside node -> list of incident Tet10 elements.
    let mut mid_to_elems: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (ei, elem) in elements.iter().enumerate() {
        for &m in &elem[4..10] {
            mid_to_elems.entry(m).or_default().push(ei);
        }
    }

    // Cache B-Rep edges touching curved faces for curved feature-edge projection.
    let mut brep_curved_edges: Vec<&cadr::brep::Edge> = Vec::new();
    for (_, edge) in model.edges.iter() {
        if !matches!(edge.curve, Curve::Line { .. }) {
            brep_curved_edges.push(edge);
        }
    }

    for (&(va, vb), &mid_idx) in edge_mids {
        let Some(fids) = boundary_edge_faces.get(&(va, vb)) else {
            continue;
        };
        let mut curved_fids: Vec<FaceId> = fids
            .iter()
            .copied()
            .filter(|&fid| {
                model
                    .faces
                    .get(fid)
                    .is_some_and(|f| !matches!(f.surface, Surface::Plane { .. }))
            })
            .collect();
        if curved_fids.is_empty() {
            continue;
        }
        curved_fids.sort();

        let pa = nodes[va];
        let pb = nodes[vb];
        let straight_mid = [
            0.5 * (pa[0] + pb[0]),
            0.5 * (pa[1] + pb[1]),
            0.5 * (pa[2] + pb[2]),
        ];
        let edge_len = norm3(sub3(pb, pa));
        if edge_len <= 1e-12 {
            continue;
        }

        // Choose target projected point on curved B-Rep edge (if shared by 2 faces) or curved face.
        let mut target_mid: Option<[f64; 3]> = None;
        if fids.len() >= 2 {
            let mut best_dist = f64::INFINITY;
            for edge in &brep_curved_edges {
                if let (Ok((_, qa)), Ok((_, qb)), Ok((_, qm))) = (
                    edge.curve.project(pa),
                    edge.curve.project(pb),
                    edge.curve.project(straight_mid),
                ) {
                    let da = norm3(sub3(qa, pa));
                    let db = norm3(sub3(qb, pb));
                    let dm = norm3(sub3(qm, straight_mid));
                    if da <= 1e-3 * edge_len.max(1.0)
                        && db <= 1e-3 * edge_len.max(1.0)
                        && dm <= 0.25 * edge_len
                        && dm < best_dist
                    {
                        best_dist = dm;
                        target_mid = Some(qm);
                    }
                }
            }
        }

        if target_mid.is_none()
            && let Some(&fid) = curved_fids.first()
            && let Some(face) = model.faces.get(fid)
            && let Ok((u, v)) = face.surface.uv_project(straight_mid)
            && let Ok(q) = face.surface.try_eval(u, v)
            && norm3(sub3(q, straight_mid)) <= 0.25 * edge_len
        {
            target_mid = Some(q);
        }

        let Some(projected) = target_mid else {
            continue;
        };
        if norm3(sub3(projected, straight_mid)) <= 1e-12 * edge_len {
            continue;
        }

        // Apply projection with Jacobian untangling backoff (1.0 -> 0.5 -> 0.25 -> 0.0).
        let incident = mid_to_elems.get(&mid_idx).map(Vec::as_slice).unwrap_or(&[]);
        let mut accepted = false;
        for alpha in [1.0_f64, 0.5, 0.25, 0.125] {
            let cand = add3(straight_mid, scale3(sub3(projected, straight_mid), alpha));
            nodes[mid_idx] = cand;
            let all_ok = incident.iter().all(|&ei| {
                let elem = &elements[ei];
                let linear_det = tet_det4(
                    nodes[elem[0]],
                    nodes[elem[1]],
                    nodes[elem[2]],
                    nodes[elem[3]],
                );
                let mut pts10 = [[0.0_f64; 3]; 10];
                for (slot, &ni) in pts10.iter_mut().zip(elem.iter()) {
                    *slot = nodes[ni];
                }
                tet10_min_gauss_det_j(&pts10) > 0.1 * linear_det
            });
            if all_ok {
                accepted = true;
                break;
            }
        }
        if !accepted {
            nodes[mid_idx] = straight_mid;
        }
    }

    Ok(())
}

fn refine_planar_surface_triangles(
    model: &BrepModel,
    pts: &mut Vec<[f64; 3]>,
    surf_tris: &mut Vec<([usize; 3], FaceId)>,
    target_edge_mm: f64,
) -> Result<(), SimError> {
    let mut by_face: BTreeMap<FaceId, Vec<[usize; 3]>> = BTreeMap::new();
    for &(tri, fid) in surf_tris.iter() {
        by_face.entry(fid).or_default().push(tri);
    }

    let mut refined_tris = Vec::with_capacity(surf_tris.len() * 2);
    for (fid, mut tris) in by_face {
        let Some(face) = model.faces.get(fid) else {
            return Err(SimError::Brep(BrepError::InvalidEntityId(format!(
                "missing face {fid:?}"
            ))));
        };
        if let Surface::Plane {
            origin,
            u_axis,
            v_axis,
            ..
        } = face.surface
        {
            let face_normal = face.face_normal_at(0.0, 0.0);
            let n_len = norm3(face_normal);
            let n_unit = if n_len > 0.0 {
                scale3(face_normal, n_len.recip())
            } else {
                [0.0, 0.0, 0.0]
            };
            let project_onto_plane = |p: [f64; 3]| -> [f64; 3] {
                if n_len > 0.0 {
                    sub3(p, scale3(n_unit, dot3(sub3(p, origin), n_unit)))
                } else {
                    p
                }
            };
            for tri in &mut tris {
                *tri = orient_planar_tri(pts, face_normal, *tri);
            }

            let proj_2d = |p: [f64; 3]| -> [f64; 2] {
                let d = sub3(p, origin);
                [dot3(d, u_axis), dot3(d, v_axis)]
            };

            let max_allowed = 1.35 * target_edge_mm;
            for _pass in 0..6 {
                lawson_flip_planar(pts, &mut tris, proj_2d)?;

                let mut edge_to_tris: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
                for (ti, tri) in tris.iter().enumerate() {
                    for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                        edge_to_tris
                            .entry(sorted_edge_key(a, b))
                            .or_default()
                            .push(ti);
                    }
                }

                let mut long_interior_edges: Vec<(f64, usize, usize, usize, usize)> = Vec::new();
                for ((a, b), inc) in &edge_to_tris {
                    if inc.len() == 2 {
                        let len = norm3(sub3(pts[*b], pts[*a]));
                        if len > max_allowed {
                            long_interior_edges.push((len, *a, *b, inc[0], inc[1]));
                        }
                    }
                }
                long_interior_edges.sort_by(|lhs, rhs| rhs.0.total_cmp(&lhs.0));

                let mut touched = vec![false; tris.len()];
                let mut replacements: Vec<([usize; 3], bool)> =
                    tris.iter().map(|&t| (t, true)).collect();
                let mut did_split = false;

                for (_, a, b, t0, t1) in long_interior_edges {
                    if touched[t0] || touched[t1] {
                        continue;
                    }
                    let c0 = third_vertex(tris[t0], a, b);
                    let c1 = third_vertex(tris[t1], a, b);
                    let (Some(opp0), Some(opp1)) = (c0, c1) else {
                        continue;
                    };
                    let pa = pts[a];
                    let pb = pts[b];
                    let mid = project_onto_plane([
                        0.5 * (pa[0] + pb[0]),
                        0.5 * (pa[1] + pb[1]),
                        0.5 * (pa[2] + pb[2]),
                    ]);
                    let m_idx = pts.len();
                    pts.push(mid);
                    touched[t0] = true;
                    touched[t1] = true;
                    replacements[t0].1 = false;
                    replacements[t1].1 = false;

                    for new_t in [
                        orient_planar_tri(pts, face_normal, [a, m_idx, opp0]),
                        orient_planar_tri(pts, face_normal, [m_idx, b, opp0]),
                        orient_planar_tri(pts, face_normal, [b, m_idx, opp1]),
                        orient_planar_tri(pts, face_normal, [m_idx, a, opp1]),
                    ] {
                        replacements.push((new_t, true));
                    }
                    did_split = true;
                }

                if !did_split {
                    // Check for oversized triangles bounded purely by shorter edges; insert centroids.
                    for ti in 0..tris.len() {
                        if touched[ti] {
                            continue;
                        }
                        let [i0, i1, i2] = tris[ti];
                        let p0 = pts[i0];
                        let p1 = pts[i1];
                        let p2 = pts[i2];
                        let area = 0.5 * norm3(cross3(sub3(p1, p0), sub3(p2, p0)));
                        let area_thresh = 0.75 * target_edge_mm * target_edge_mm;
                        let e01 = norm3(sub3(p1, p0));
                        let e12 = norm3(sub3(p2, p1));
                        let e20 = norm3(sub3(p0, p2));
                        let h_min = 2.0 * area / e01.max(e12).max(e20).max(1e-12);
                        if area > area_thresh && h_min > 0.35 * target_edge_mm {
                            let c_pt = project_onto_plane([
                                (p0[0] + p1[0] + p2[0]) / 3.0,
                                (p0[1] + p1[1] + p2[1]) / 3.0,
                                (p0[2] + p1[2] + p2[2]) / 3.0,
                            ]);
                            let c_idx = pts.len();
                            pts.push(c_pt);
                            touched[ti] = true;
                            replacements[ti].1 = false;
                            replacements.push(([i0, i1, c_idx], true));
                            replacements.push(([i1, i2, c_idx], true));
                            replacements.push(([i2, i0, c_idx], true));
                            did_split = true;
                        }
                    }
                }

                tris = replacements
                    .into_iter()
                    .filter_map(|(t, keep)| keep.then_some(t))
                    .collect();

                if !did_split {
                    break;
                }
            }
            lawson_flip_planar(pts, &mut tris, proj_2d)?;
            for tri in &mut tris {
                *tri = orient_planar_tri(pts, face_normal, *tri);
            }
        }

        for tri in tris {
            refined_tris.push((tri, fid));
        }
    }

    *surf_tris = refined_tris;
    Ok(())
}

fn orient_planar_tri(pts: &[[f64; 3]], normal: [f64; 3], mut tri: [usize; 3]) -> [usize; 3] {
    let n = cross3(
        sub3(pts[tri[1]], pts[tri[0]]),
        sub3(pts[tri[2]], pts[tri[0]]),
    );
    if dot3(n, normal) < 0.0 {
        tri.swap(1, 2);
    }
    tri
}

fn third_vertex(tri: [usize; 3], a: usize, b: usize) -> Option<usize> {
    tri.iter().copied().find(|&v| v != a && v != b)
}

fn replace_edge_tri(
    edge_map: &mut BTreeMap<(usize, usize), Vec<usize>>,
    edge: (usize, usize),
    old_tri: usize,
    new_tri: usize,
) {
    if let Some(inc) = edge_map.get_mut(&edge) {
        for slot in inc.iter_mut() {
            if *slot == old_tri {
                *slot = new_tri;
                break;
            }
        }
    }
}

fn lawson_flip_planar(
    pts: &[[f64; 3]],
    tris: &mut [[usize; 3]],
    proj_2d: impl Fn([f64; 3]) -> [f64; 2],
) -> Result<(), SimError> {
    let uv: Vec<[f64; 2]> = pts.iter().map(|&p| proj_2d(p)).collect();
    let max_flips = (tris.len() * 8).max(16);

    let mut edge_map: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (ti, tri) in tris.iter().enumerate() {
        for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            edge_map.entry(sorted_edge_key(a, b)).or_default().push(ti);
        }
    }

    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
    let mut in_queue: BTreeSet<(usize, usize)> = BTreeSet::new();
    for (&ek, inc) in &edge_map {
        if inc.len() == 2 && in_queue.insert(ek) {
            queue.push_back(ek);
        }
    }

    let mut flips = 0usize;
    while let Some((a, b)) = queue.pop_front() {
        in_queue.remove(&(a, b));
        let Some(inc) = edge_map.get(&(a, b)) else {
            continue;
        };
        if inc.len() != 2 {
            continue;
        }
        let (t0, t1) = (inc[0], inc[1]);
        if t0 == t1 {
            continue;
        }
        let (Some(c), Some(d)) = (third_vertex(tris[t0], a, b), third_vertex(tris[t1], a, b))
        else {
            continue;
        };
        if c == d {
            continue;
        }
        let (mut pa, mut pb, pc) = (uv[a], uv[b], uv[c]);
        let (mut va, mut vb) = (a, b);
        if orient2d(pa, pb, pc)? != Orientation::Positive {
            std::mem::swap(&mut pa, &mut pb);
            std::mem::swap(&mut va, &mut vb);
        }
        let pd = uv[d];
        if incircle(pa, pb, pc, pd)? == Orientation::Positive
            && orient2d(pc, pd, uv[vb])? == Orientation::Positive
            && orient2d(pd, pc, uv[va])? == Orientation::Positive
        {
            tris[t0] = [c, d, vb];
            tris[t1] = [d, c, va];
            flips += 1;

            edge_map.remove(&(a, b));
            let ek_cd = sorted_edge_key(c, d);
            let cd_inc = edge_map.entry(ek_cd).or_default();
            cd_inc.push(t0);
            cd_inc.push(t1);
            let ek_c_va = sorted_edge_key(c, va);
            let ek_d_vb = sorted_edge_key(d, vb);
            replace_edge_tri(&mut edge_map, ek_c_va, t0, t1);
            replace_edge_tri(&mut edge_map, ek_d_vb, t1, t0);

            if flips >= max_flips {
                break;
            }
            for quad_edge in [
                sorted_edge_key(c, vb),
                ek_d_vb,
                sorted_edge_key(d, va),
                ek_c_va,
            ] {
                if edge_map.get(&quad_edge).is_some_and(|v| v.len() == 2)
                    && in_queue.insert(quad_edge)
                {
                    queue.push_back(quad_edge);
                }
            }
        }
    }
    Ok(())
}

fn generate_interior_points(
    pts: &[[f64; 3]],
    surf_tris: &[([usize; 3], FaceId)],
    target_edge_mm: f64,
) -> Vec<[f64; 3]> {
    let (mut bmin, mut bmax) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for &p in pts {
        for d in 0..3 {
            bmin[d] = bmin[d].min(p[d]);
            bmax[d] = bmax[d].max(p[d]);
        }
    }
    let dx = (bmax[0] - bmin[0]).max(1e-6);
    let dy = (bmax[1] - bmin[1]).max(1e-6);
    let dz = (bmax[2] - bmin[2]).max(1e-6);

    const MAX_AXIS_DIVS: f64 = 128.0;
    const MAX_INTERIOR_GRID_BUDGET: f64 = 65_536.0;

    let mut nx_f = (dx / target_edge_mm).round().clamp(1.0, MAX_AXIS_DIVS);
    let mut ny_f = (dy / target_edge_mm).round().clamp(1.0, MAX_AXIS_DIVS);
    let mut nz_f = (dz / target_edge_mm).round().clamp(1.0, MAX_AXIS_DIVS);
    let total_cells = nx_f * ny_f * nz_f;
    if total_cells > MAX_INTERIOR_GRID_BUDGET {
        let scale = (MAX_INTERIOR_GRID_BUDGET / total_cells).cbrt();
        nx_f = (nx_f * scale).floor().clamp(1.0, MAX_AXIS_DIVS);
        ny_f = (ny_f * scale).floor().clamp(1.0, MAX_AXIS_DIVS);
        nz_f = (nz_f * scale).floor().clamp(1.0, MAX_AXIS_DIVS);
    }
    let nx = nx_f as usize;
    let ny = ny_f as usize;
    let nz = nz_f as usize;
    if nx <= 1 || ny <= 1 || nz <= 1 {
        return Vec::new();
    }

    let min_clearance_sq = (0.32 * target_edge_mm) * (0.32 * target_edge_mm);
    let raw_tris: Vec<[usize; 3]> = surf_tris.iter().map(|&(tri, _)| tri).collect();
    let bvh = TriangleBvh::from_mesh(pts, &raw_tris);

    let eval_grid_point = |iz: usize, iy: usize, ix: usize| -> Option<[f64; 3]> {
        let z = bmin[2] + dz * (iz as f64) / (nz as f64);
        let y = bmin[1] + dy * (iy as f64) / (ny as f64);
        let x = bmin[0] + dx * (ix as f64) / (nx as f64);
        let p = [x, y, z];

        let too_close = bvh
            .point_distance_sq(p)
            .is_some_and(|hit| hit.distance_sq < min_clearance_sq);
        (!too_close && winding_number(p, pts, surf_tris) > 0.5).then_some(p)
    };

    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        let cz = nz - 1;
        let cy = ny - 1;
        let cx = nx - 1;
        let stride_z = cy * cx;
        let total = cz * stride_z;
        (0..total)
            .into_par_iter()
            .filter_map(|flat_idx| {
                let iz = 1 + flat_idx / stride_z;
                let rem = flat_idx % stride_z;
                let iy = 1 + rem / cx;
                let ix = 1 + rem % cx;
                eval_grid_point(iz, iy, ix)
            })
            .collect()
    }
    #[cfg(not(feature = "rayon"))]
    {
        let mut interior = Vec::new();
        for iz in 1..nz {
            for iy in 1..ny {
                for ix in 1..nx {
                    if let Some(p) = eval_grid_point(iz, iy, ix) {
                        interior.push(p);
                    }
                }
            }
        }
        interior
    }
}

fn winding_number(p: [f64; 3], pts: &[[f64; 3]], surf_tris: &[([usize; 3], FaceId)]) -> f64 {
    solid_angle_winding(p, pts, surf_tris.iter().map(|&(t, _)| t))
}

#[derive(Debug, Clone)]
struct TetCell {
    v: [usize; 4],
    nbr: [Option<usize>; 4],
    alive: bool,
}

#[inline]
fn fea_orient(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> Result<Orientation, SimError> {
    // cadr::predicates::orient3d evaluates -det([b-a, c-a, d-a]); swapping b and c aligns positive
    // FEA volume det([b-a, c-a, d-a]) > 0 with Orientation::Positive.
    let ori = orient3d(a, c, b, d)?;
    if ori == Orientation::Negative && orient3d_exact_sign(a, c, b, d)? == Orientation::Zero {
        return Ok(Orientation::Zero);
    }
    Ok(ori)
}

fn make_positive_tet(pts: &[[f64; 3]], mut v: [usize; 4]) -> Result<Option<[usize; 4]>, SimError> {
    match fea_orient(pts[v[0]], pts[v[1]], pts[v[2]], pts[v[3]])? {
        Orientation::Positive => Ok(Some(v)),
        Orientation::Negative => {
            v.swap(1, 2);
            Ok(Some(v))
        }
        Orientation::Zero => Ok(None),
    }
}

type InteriorTetMeshData = (Vec<[f64; 3]>, Vec<[usize; 4]>, Vec<([usize; 3], FaceId)>);

struct Delaunay3d {
    pts: Vec<[f64; 3]>,
    surf_tris: Vec<([usize; 3], FaceId)>,
    tets: Vec<TetCell>,
    vert_tets: Vec<BTreeSet<usize>>,
    free_tets: Vec<usize>,
    super_start: usize,
    hint_tet: usize,
    visit_marks: Vec<u32>,
    stamp: u32,
}

impl Delaunay3d {
    fn new(mut pts: Vec<[f64; 3]>, surf_tris: &[([usize; 3], FaceId)]) -> Result<Self, SimError> {
        let (mut bmin, mut bmax) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for &p in &pts {
            for d in 0..3 {
                bmin[d] = bmin[d].min(p[d]);
                bmax[d] = bmax[d].max(p[d]);
            }
        }
        let span = (bmax[0] - bmin[0])
            .max(bmax[1] - bmin[1])
            .max(bmax[2] - bmin[2])
            .max(1.0);
        let pad = 6.0 * span;
        let super_start = pts.len();
        pts.push([bmin[0] - pad, bmin[1] - pad, bmin[2] - pad]);
        pts.push([bmin[0] + 6.0 * pad, bmin[1] - pad, bmin[2] - pad]);
        pts.push([bmin[0] - pad, bmin[1] + 6.0 * pad, bmin[2] - pad]);
        pts.push([bmin[0] - pad, bmin[1] - pad, bmin[2] + 6.0 * pad]);

        let root_v = make_positive_tet(
            &pts,
            [
                super_start,
                super_start + 1,
                super_start + 2,
                super_start + 3,
            ],
        )?
        .ok_or_else(|| {
            SimError::MeshQuality("degenerate enclosing super-tetrahedron".to_string())
        })?;

        let mut vert_tets = vec![BTreeSet::new(); pts.len()];
        for &vi in &root_v {
            vert_tets[vi].insert(0);
        }

        Ok(Self {
            pts,
            surf_tris: surf_tris.to_vec(),
            tets: vec![TetCell {
                v: root_v,
                nbr: [None; 4],
                alive: true,
            }],
            vert_tets,
            free_tets: Vec::new(),
            super_start,
            hint_tet: 0,
            visit_marks: vec![0],
            stamp: 1,
        })
    }

    fn push_point(&mut self, p: [f64; 3]) -> usize {
        let idx = self.pts.len();
        self.pts.push(p);
        self.vert_tets.push(BTreeSet::new());
        idx
    }

    fn pop_unused_point(&mut self, idx: usize) {
        if idx + 1 == self.pts.len() && self.vert_tets.get(idx).is_some_and(BTreeSet::is_empty) {
            self.pts.pop();
            self.vert_tets.pop();
        }
    }

    fn try_insert_edge_midpoint(
        &mut self,
        u: usize,
        v: usize,
        locked_faces: Option<&BTreeSet<[usize; 3]>>,
    ) -> Result<Option<usize>, SimError> {
        self.try_insert_edge_midpoint_exempt(u, v, locked_faces, None)
    }

    fn try_insert_edge_midpoint_exempt(
        &mut self,
        u: usize,
        v: usize,
        locked_faces: Option<&BTreeSet<[usize; 3]>>,
        exempt_edge: Option<(usize, usize)>,
    ) -> Result<Option<usize>, SimError> {
        let pu = self.pts[u];
        let pv = self.pts[v];
        let mid = [
            0.5 * (pu[0] + pv[0]),
            0.5 * (pu[1] + pv[1]),
            0.5 * (pu[2] + pv[2]),
        ];
        let m_idx = self.push_point(mid);
        if self.insert_point_with_lock_exempt(m_idx, locked_faces, exempt_edge)? {
            Ok(Some(m_idx))
        } else {
            self.pop_unused_point(m_idx);
            Ok(None)
        }
    }

    fn append_points(&mut self, extra: &[[f64; 3]]) -> Vec<usize> {
        let start = self.pts.len();
        self.pts.extend_from_slice(extra);
        self.vert_tets.resize_with(self.pts.len(), BTreeSet::new);
        (start..self.pts.len()).collect()
    }

    fn next_stamp(&mut self) -> u32 {
        if self.stamp == u32::MAX {
            self.visit_marks.fill(0);
            self.stamp = 1;
        } else {
            self.stamp += 1;
        }
        if self.visit_marks.len() < self.tets.len() {
            self.visit_marks.resize(self.tets.len(), 0);
        }
        self.stamp
    }

    fn alloc_tet(&mut self, v: [usize; 4]) -> usize {
        let idx = if let Some(free_idx) = self.free_tets.pop() {
            self.tets[free_idx] = TetCell {
                v,
                nbr: [None; 4],
                alive: true,
            };
            if let Some(mark) = self.visit_marks.get_mut(free_idx) {
                *mark = 0;
            }
            free_idx
        } else {
            let new_idx = self.tets.len();
            self.tets.push(TetCell {
                v,
                nbr: [None; 4],
                alive: true,
            });
            self.visit_marks.push(0);
            new_idx
        };
        for &vi in &v {
            self.vert_tets[vi].insert(idx);
        }
        self.hint_tet = idx;
        idx
    }

    fn kill_tet(&mut self, idx: usize) {
        if !self.tets[idx].alive {
            return;
        }
        let v = self.tets[idx].v;
        self.tets[idx].alive = false;
        self.tets[idx].nbr = [None; 4];
        for &vi in &v {
            self.vert_tets[vi].remove(&idx);
        }
        self.free_tets.push(idx);
    }

    fn orient_against_tet(
        &self,
        tet_idx: usize,
        p_idx: usize,
    ) -> Result<[Orientation; 4], SimError> {
        let v = self.tets[tet_idx].v;
        let p = self.pts[p_idx];
        let p0 = self.pts[v[0]];
        let p1 = self.pts[v[1]];
        let p2 = self.pts[v[2]];
        let p3 = self.pts[v[3]];
        Ok([
            fea_orient(p, p1, p2, p3)?,
            fea_orient(p0, p, p2, p3)?,
            fea_orient(p0, p1, p, p3)?,
            fea_orient(p0, p1, p2, p)?,
        ])
    }

    fn neg_face_score(&self, v: [usize; 4], k: usize, p: [f64; 3]) -> f64 {
        let p0 = self.pts[v[0]];
        let p1 = self.pts[v[1]];
        let p2 = self.pts[v[2]];
        let p3 = self.pts[v[3]];
        let det = match k {
            0 => tet_det4(p, p1, p2, p3),
            1 => tet_det4(p0, p, p2, p3),
            2 => tet_det4(p0, p1, p, p3),
            _ => tet_det4(p0, p1, p2, p),
        };
        let f = tet_opposite_face_oriented(v, k);
        let area2 = norm3(cross3(
            sub3(self.pts[f[1]], self.pts[f[0]]),
            sub3(self.pts[f[2]], self.pts[f[0]]),
        ));
        let score = if area2 > 1e-30 { det / area2 } else { det };
        if score.is_finite() { score } else { 0.0 }
    }

    fn locate_point(
        &mut self,
        p_idx: usize,
    ) -> Result<Option<(usize, [Orientation; 4])>, SimError> {
        let stamp = self.next_stamp();
        let start = if self.hint_tet < self.tets.len() && self.tets[self.hint_tet].alive {
            self.hint_tet
        } else {
            self.tets.iter().position(|t| t.alive).ok_or_else(|| {
                SimError::MeshQuality("no alive tetrahedron during walk".to_string())
            })?
        };

        let p = self.pts[p_idx];
        let mut stack = vec![start];
        while let Some(cur) = stack.pop() {
            if !self.tets[cur].alive || self.visit_marks[cur] == stamp {
                continue;
            }
            self.visit_marks[cur] = stamp;
            let o = self.orient_against_tet(cur, p_idx)?;
            if !o.contains(&Orientation::Negative) {
                self.hint_tet = cur;
                return Ok(Some((cur, o)));
            }

            let v = self.tets[cur].v;
            let nbr = self.tets[cur].nbr;
            let mut neg_nbrs: [(usize, usize, f64); 4] = [(0, 0, 0.0); 4];
            let mut neg_len = 0usize;
            for (k, (&ori, &nb_opt)) in o.iter().zip(nbr.iter()).enumerate() {
                if ori == Orientation::Negative
                    && let Some(nb) = nb_opt
                    && self.tets[nb].alive
                    && self.visit_marks[nb] != stamp
                {
                    neg_nbrs[neg_len] = (k, nb, 0.0);
                    neg_len += 1;
                }
            }
            if neg_len == 1 {
                stack.push(neg_nbrs[0].1);
            } else if neg_len > 1 {
                for slot in &mut neg_nbrs[..neg_len] {
                    slot.2 = self.neg_face_score(v, slot.0, p);
                }
                neg_nbrs[..neg_len]
                    .sort_by(|lhs, rhs| lhs.2.total_cmp(&rhs.2).then_with(|| lhs.0.cmp(&rhs.0)));
                for &(_, nb, _) in neg_nbrs[..neg_len].iter().rev() {
                    stack.push(nb);
                }
            }
        }

        for idx in 0..self.tets.len() {
            if !self.tets[idx].alive || self.visit_marks[idx] == stamp {
                continue;
            }
            let o = self.orient_against_tet(idx, p_idx)?;
            if !o.contains(&Orientation::Negative) {
                self.hint_tet = idx;
                return Ok(Some((idx, o)));
            }
        }
        Ok(None)
    }

    fn insert_point(&mut self, p_idx: usize) -> Result<bool, SimError> {
        self.insert_point_with_lock(p_idx, None)
    }

    fn insert_point_with_lock(
        &mut self,
        p_idx: usize,
        locked_faces: Option<&BTreeSet<[usize; 3]>>,
    ) -> Result<bool, SimError> {
        self.insert_point_with_lock_exempt(p_idx, locked_faces, None)
    }

    fn insert_point_with_lock_exempt(
        &mut self,
        p_idx: usize,
        locked_faces: Option<&BTreeSet<[usize; 3]>>,
        exempt_edge: Option<(usize, usize)>,
    ) -> Result<bool, SimError> {
        let Some((t0, o)) = self.locate_point(p_idx)? else {
            return Err(SimError::MeshQuality(format!(
                "failed to locate vertex {p_idx} inside enclosing Delaunay domain"
            )));
        };

        let zeros: Vec<usize> = o
            .iter()
            .enumerate()
            .filter_map(|(k, &ori)| (ori == Orientation::Zero).then_some(k))
            .collect();

        let mut seed_set = BTreeSet::new();
        match zeros.as_slice() {
            [] => {
                seed_set.insert(t0);
            }
            &[k_face] => {
                let fk = tet_opposite_face_key(self.tets[t0].v, k_face);
                if is_face_locked(fk, locked_faces, exempt_edge) {
                    return Ok(false);
                }
                seed_set.insert(t0);
                if let Some(t1) = self.tets[t0].nbr[k_face]
                    && self.tets[t1].alive
                {
                    seed_set.insert(t1);
                }
            }
            &[z0, z1] => {
                let v0 = self.tets[t0].v;
                let mut it = (0..4).filter(|&k| k != z0 && k != z1).map(|k| v0[k]);
                let (Some(va), Some(vb)) = (it.next(), it.next()) else {
                    return Ok(false);
                };
                let star = self.collect_edge_star(t0, va, vb);
                if self.star_deletes_locked_face_exempt(&star, va, vb, locked_faces, exempt_edge) {
                    return Ok(false);
                }
                seed_set.extend(star);
            }
            _ => {
                // Point coincides with existing vertex.
                return Ok(false);
            }
        }

        // Expand Bowyer-Watson Delaunay cavity via insphere without crossing locked faces.
        let p_coord = self.pts[p_idx];
        let mut cavity = seed_set.clone();
        let mut bfs: VecDeque<usize> = seed_set.iter().copied().collect();
        while let Some(ct) = bfs.pop_front() {
            let vc = self.tets[ct].v;
            let nbrs = self.tets[ct].nbr;
            for (k, &nb_opt) in nbrs.iter().enumerate() {
                let Some(nb) = nb_opt else {
                    continue;
                };
                if !self.tets[nb].alive || cavity.contains(&nb) {
                    continue;
                }
                let fk = tet_opposite_face_key(vc, k);
                if is_face_locked(fk, locked_faces, exempt_edge) {
                    continue;
                }
                let vn = self.tets[nb].v;
                // Do not allow cavity to wrap around and enclose both sides of any locked face.
                let crosses_locked = locked_faces.is_some()
                    && (0..4).any(|nk| {
                        let f_nb = tet_opposite_face_key(vn, nk);
                        is_face_locked(f_nb, locked_faces, exempt_edge)
                            && self.tets[nb].nbr[nk].is_some_and(|other| cavity.contains(&other))
                    });
                if crosses_locked {
                    continue;
                }
                if insphere(
                    self.pts[vn[0]],
                    self.pts[vn[2]],
                    self.pts[vn[1]],
                    self.pts[vn[3]],
                    p_coord,
                )? == Orientation::Positive
                {
                    cavity.insert(nb);
                    bfs.push_back(nb);
                }
            }
        }

        // Refine cavity: prune non-seed tets with non-positive outer boundary faces and expand
        // across any unlocked Zero-orientation boundary face on seed tets to guarantee non-zero tets.
        loop {
            let mut bad = Vec::new();
            for &ct in &cavity {
                if seed_set.contains(&ct) {
                    continue;
                }
                let o_ct = self.orient_against_tet(ct, p_idx)?;
                let has_non_pos_boundary =
                    self.tets[ct]
                        .nbr
                        .iter()
                        .zip(o_ct.iter())
                        .any(|(&nb_opt, &ori)| {
                            let is_internal = nb_opt
                                .is_some_and(|nb| self.tets[nb].alive && cavity.contains(&nb));
                            !is_internal && ori != Orientation::Positive
                        });
                if has_non_pos_boundary {
                    bad.push(ct);
                }
            }
            if !bad.is_empty() {
                for ct in bad {
                    cavity.remove(&ct);
                }
                let mut reachable: BTreeSet<usize> = seed_set.clone();
                let mut q: VecDeque<usize> = seed_set.iter().copied().collect();
                while let Some(cur) = q.pop_front() {
                    for &nb_opt in &self.tets[cur].nbr {
                        if let Some(nb) = nb_opt
                            && self.tets[nb].alive
                            && cavity.contains(&nb)
                            && reachable.insert(nb)
                        {
                            q.push_back(nb);
                        }
                    }
                }
                cavity = reachable;
                continue;
            }

            let mut expand = Vec::new();
            for &ct in &seed_set {
                let o_ct = self.orient_against_tet(ct, p_idx)?;
                for (k, (&nb_opt, &ori)) in self.tets[ct].nbr.iter().zip(o_ct.iter()).enumerate() {
                    if ori == Orientation::Zero
                        && let Some(nb) = nb_opt
                        && self.tets[nb].alive
                        && !cavity.contains(&nb)
                    {
                        let fk = tet_opposite_face_key(self.tets[ct].v, k);
                        if !is_face_locked(fk, locked_faces, exempt_edge) {
                            expand.push(nb);
                        }
                    }
                }
            }
            if !expand.is_empty() {
                for nb in expand {
                    seed_set.insert(nb);
                    cavity.insert(nb);
                }
                continue;
            }
            break;
        }

        let cavity_vec: Vec<usize> = cavity.iter().copied().collect();
        let mut candidates = Vec::new();
        for &ct in &cavity_vec {
            let vc = self.tets[ct].v;
            for (k, &nb_opt) in self.tets[ct].nbr.iter().enumerate() {
                let is_internal =
                    nb_opt.is_some_and(|nb| self.tets[nb].alive && cavity.contains(&nb));
                if !is_internal {
                    let mut cand = vc;
                    cand[k] = p_idx;
                    candidates.push(cand);
                }
            }
        }
        let mut pos_candidates = Vec::with_capacity(candidates.len());
        for &cand in &candidates {
            if let Some(pos_v) = make_positive_tet(&self.pts, cand)? {
                pos_candidates.push(pos_v);
            } else if locked_faces.is_some() {
                return Ok(false);
            } else {
                return Err(SimError::MeshQuality(format!(
                    "Delaunay cavity replacement dropped degenerate tetrahedron at vertex {p_idx}"
                )));
            }
        }
        let created = self.replace_cavity(&cavity_vec, &pos_candidates)?;
        if created.len() != pos_candidates.len() {
            return Err(SimError::MeshQuality(format!(
                "Delaunay cavity replacement dropped degenerate tetrahedron at vertex {p_idx}"
            )));
        }
        Ok(true)
    }

    fn collect_edge_star(&mut self, seed: usize, va: usize, vb: usize) -> Vec<usize> {
        let stamp = self.next_stamp();
        let mut queue = VecDeque::new();
        let mut star = Vec::new();
        self.visit_marks[seed] = stamp;
        queue.push_back(seed);
        while let Some(cur) = queue.pop_front() {
            star.push(cur);
            for k in 0..4 {
                if let Some(nb) = self.tets[cur].nbr[k]
                    && self.tets[nb].alive
                    && self.visit_marks[nb] != stamp
                {
                    let vn = self.tets[nb].v;
                    if vn.contains(&va) && vn.contains(&vb) {
                        self.visit_marks[nb] = stamp;
                        queue.push_back(nb);
                    }
                }
            }
        }
        star
    }

    fn replace_cavity(
        &mut self,
        cavity: &[usize],
        raw_candidates: &[[usize; 4]],
    ) -> Result<Vec<usize>, SimError> {
        let cavity_set: BTreeSet<usize> = cavity.iter().copied().collect();
        let mut outer_faces: Vec<([usize; 3], usize, usize)> = Vec::new();

        for &ct in cavity {
            let v = self.tets[ct].v;
            let nbrs = self.tets[ct].nbr;
            for (k, &nb_opt) in nbrs.iter().enumerate() {
                if let Some(nb) = nb_opt
                    && !cavity_set.contains(&nb)
                    && self.tets[nb].alive
                {
                    let fk = tet_opposite_face_key(v, k);
                    let nb_opp = (0..4)
                        .find(|&nk| self.tets[nb].nbr[nk] == Some(ct))
                        .ok_or_else(|| {
                            SimError::MeshQuality("broken reciprocal neighbor link".to_string())
                        })?;
                    outer_faces.push((fk, nb, nb_opp));
                }
            }
        }

        for &ct in cavity {
            self.kill_tet(ct);
        }
        for &(_, nb_tet, nb_k) in &outer_faces {
            self.tets[nb_tet].nbr[nb_k] = None;
        }

        let mut created = Vec::with_capacity(raw_candidates.len());
        for &cand in raw_candidates {
            if let Some(pos_v) = make_positive_tet(&self.pts, cand)? {
                created.push(self.alloc_tet(pos_v));
            }
        }

        // Wire internal faces among created tets and boundary faces to surviving outer neighbors.
        let mut face_registry: BTreeMap<[usize; 3], (usize, usize)> = BTreeMap::new();
        for &(fk, nb_tet, nb_k) in &outer_faces {
            face_registry.insert(fk, (nb_tet, nb_k));
        }

        for &nt in &created {
            let v = self.tets[nt].v;
            for k in 0..4 {
                let fk = tet_opposite_face_key(v, k);
                if let Some((other_t, other_k)) = face_registry.remove(&fk) {
                    self.tets[nt].nbr[k] = Some(other_t);
                    self.tets[other_t].nbr[other_k] = Some(nt);
                } else {
                    face_registry.insert(fk, (nt, k));
                }
            }
        }

        if self.tets.get(self.hint_tet).is_none_or(|t| !t.alive) {
            if let Some(&(_, nb_tet, _)) = outer_faces.first() {
                self.hint_tet = nb_tet;
            } else if let Some(live) = self.tets.iter().position(|t| t.alive) {
                self.hint_tet = live;
            }
        }

        Ok(created)
    }

    fn star_deletes_locked_face(
        &self,
        star: &[usize],
        eu: usize,
        ev: usize,
        locked_faces: Option<&BTreeSet<[usize; 3]>>,
    ) -> bool {
        self.star_deletes_locked_face_exempt(star, eu, ev, locked_faces, None)
    }

    fn star_deletes_locked_face_exempt(
        &self,
        star: &[usize],
        eu: usize,
        ev: usize,
        locked_faces: Option<&BTreeSet<[usize; 3]>>,
        exempt_edge: Option<(usize, usize)>,
    ) -> bool {
        if locked_faces.is_none() {
            return false;
        }
        star.iter().any(|&st| {
            let v = self.tets[st].v;
            (0..4).any(|sk| {
                v[sk] != eu
                    && v[sk] != ev
                    && is_face_locked(tet_opposite_face_key(v, sk), locked_faces, exempt_edge)
            })
        })
    }

    fn is_closed_3tet_star(
        &self,
        star: &[usize],
        eu: usize,
        ev: usize,
        expected_ring: Option<[usize; 3]>,
    ) -> bool {
        if star.len() != 3 || star[0] == star[1] || star[1] == star[2] || star[0] == star[2] {
            return false;
        }
        let mut others = BTreeSet::new();
        for &st in star {
            let tet = &self.tets[st];
            if !tet.alive {
                return false;
            }
            let mut non_edge_slots = 0usize;
            for (&vk, &nb_opt) in tet.v.iter().zip(tet.nbr.iter()) {
                if vk == eu || vk == ev {
                    continue;
                }
                non_edge_slots += 1;
                others.insert(vk);
                let Some(nb) = nb_opt else {
                    return false;
                };
                if nb == st || !star.contains(&nb) || !self.tets[nb].alive {
                    return false;
                }
            }
            if non_edge_slots != 2 {
                return false;
            }
        }
        if others.len() != 3 {
            return false;
        }
        match expected_ring {
            Some(exp) => others == BTreeSet::from(exp),
            None => true,
        }
    }

    fn existing_edges(&self) -> BTreeSet<(usize, usize)> {
        let mut edges = BTreeSet::new();
        for t in &self.tets {
            if !t.alive {
                continue;
            }
            for i in 0..4 {
                for j in (i + 1)..4 {
                    edges.insert(sorted_edge_key(t.v[i], t.v[j]));
                }
            }
        }
        edges
    }

    fn existing_faces(&self) -> BTreeSet<[usize; 3]> {
        let mut faces = BTreeSet::new();
        for t in &self.tets {
            if !t.alive {
                continue;
            }
            for k in 0..4 {
                faces.insert(tet_opposite_face_key(t.v, k));
            }
        }
        faces
    }

    fn identify_sharp_ridge_edges(&self) -> BTreeSet<(usize, usize)> {
        type EdgeIncidenceMap = BTreeMap<(usize, usize), Vec<(FaceId, [f64; 3])>>;
        const COS_SHARP_DIHEDRAL: f64 = 0.866_025_403_784_438_6; // cos(30 deg)
        let mut edge_inc: EdgeIncidenceMap = BTreeMap::new();
        for &(tri, fid) in &self.surf_tris {
            let n_raw = cross3(
                sub3(self.pts[tri[1]], self.pts[tri[0]]),
                sub3(self.pts[tri[2]], self.pts[tri[0]]),
            );
            let n_len = norm3(n_raw);
            let normal = if n_len > 1e-15 {
                scale3(n_raw, n_len.recip())
            } else {
                [0.0, 0.0, 0.0]
            };
            for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                edge_inc
                    .entry(sorted_edge_key(a, b))
                    .or_default()
                    .push((fid, normal));
            }
        }

        let mut ridges = BTreeSet::new();
        for (ek, inc) in edge_inc {
            if inc.len() >= 2 {
                let mut is_ridge = false;
                for i in 0..inc.len() {
                    for j in (i + 1)..inc.len() {
                        if inc[i].0 != inc[j].0 || dot3(inc[i].1, inc[j].1) < COS_SHARP_DIHEDRAL {
                            is_ridge = true;
                            break;
                        }
                    }
                    if is_ridge {
                        break;
                    }
                }
                if is_ridge {
                    ridges.insert(ek);
                }
            }
        }
        ridges
    }

    fn try_recover_edge_by_23_flip(
        &mut self,
        a: usize,
        b: usize,
        locked_edges: &BTreeSet<(usize, usize)>,
    ) -> Result<bool, SimError> {
        let pa = self.pts[a];
        let pb = self.pts[b];
        let incident_a: Vec<usize> = if a < self.vert_tets.len() {
            self.vert_tets[a].iter().copied().collect()
        } else {
            Vec::new()
        };
        for t0 in incident_a {
            if !self.tets[t0].alive {
                continue;
            }
            let v0 = self.tets[t0].v;
            let Some(k_a) = v0.iter().position(|&v| v == a) else {
                continue;
            };
            let Some(t1) = self.tets[t0].nbr[k_a] else {
                continue;
            };
            if !self.tets[t1].alive {
                continue;
            }
            let v1 = self.tets[t1].v;
            if !v1.contains(&b) {
                continue;
            }
            let face = tet_opposite_face_oriented(v0, k_a);
            let [p, q, r] = face;
            if v1
                .iter()
                .filter(|&&vx| vx == p || vx == q || vx == r)
                .count()
                != 3
            {
                continue;
            }
            // Do not break any already-locked ridge edge.
            if locked_edges.contains(&sorted_edge_key(p, q))
                || locked_edges.contains(&sorted_edge_key(q, r))
                || locked_edges.contains(&sorted_edge_key(r, p))
            {
                continue;
            }
            // Segment (a, b) must strictly pierce triangle (p, q, r) for a valid 2-3 flip.
            if segment_crosses_triangle(pa, pb, self.pts[p], self.pts[q], self.pts[r])?
                && let Some(pos_cands) =
                    positive_flip_tets(&self.pts, [[a, b, p, q], [a, b, q, r], [a, b, r, p]])?
            {
                let _created = self.replace_cavity(&[t0, t1], &pos_cands)?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn recover_boundary_edges(
        &mut self,
        max_rounds: usize,
        trace: bool,
    ) -> Result<usize, SimError> {
        const MIN_STEINER_EDGE_LEN: f64 = 1e-3;
        let initial_pts = self.pts.len();
        let max_pts = initial_pts.saturating_mul(8).saturating_add(10_000);
        let mut locked_ridges = BTreeSet::new();
        let mut failed_23_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut rounds_done = 0usize;
        let mut best_ridge_missing = usize::MAX;
        let mut ridge_stagnant_rounds = 0usize;
        let mut best_other_missing = usize::MAX;
        let mut other_stagnant_rounds = 0usize;
        let mut ridges_done = false;
        let mut flip_streak = 0usize;

        for round in 0..max_rounds {
            let tet_edges = self.existing_edges();
            let ridge_edges = self.identify_sharp_ridge_edges();
            let mut missing_ridges: Vec<(usize, usize)> = Vec::new();
            let mut missing_other: Vec<(usize, usize)> = Vec::new();
            let mut seen = BTreeSet::new();
            for (tri, _) in &self.surf_tris {
                for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                    let key = sorted_edge_key(a, b);
                    if !seen.insert(key) {
                        continue;
                    }
                    if tet_edges.contains(&key) {
                        if ridge_edges.contains(&key) {
                            locked_ridges.insert(key);
                        }
                    } else if ridge_edges.contains(&key) {
                        missing_ridges.push(key);
                    } else {
                        missing_other.push(key);
                    }
                }
            }
            if missing_ridges.is_empty() && missing_other.is_empty() {
                return Ok(rounds_done);
            }
            if trace {
                eprintln!(
                    "[mesher] recover_edges round={round}: ridges={}, other={}, surf_tris={}",
                    missing_ridges.len(),
                    missing_other.len(),
                    self.surf_tris.len()
                );
            }
            rounds_done += 1;

            let working_on_ridges = !ridges_done && !missing_ridges.is_empty();

            // Constrained 2-3 flip recovery for sharp B-Rep ridges before Steiner midpoint splitting.
            if working_on_ridges && flip_streak < 4 {
                let mut recovered_ridge_by_flip = false;
                for &(a, b) in &missing_ridges {
                    if failed_23_edges.contains(&(a, b)) {
                        continue;
                    }
                    if self.try_recover_edge_by_23_flip(a, b, &locked_ridges)? {
                        locked_ridges.insert((a, b));
                        recovered_ridge_by_flip = true;
                    } else {
                        failed_23_edges.insert((a, b));
                    }
                }
                if recovered_ridge_by_flip {
                    flip_streak += 1;
                    continue;
                }
            }
            flip_streak = 0;

            if working_on_ridges {
                if missing_ridges.len() < best_ridge_missing {
                    best_ridge_missing = missing_ridges.len();
                    ridge_stagnant_rounds = 0;
                } else {
                    ridge_stagnant_rounds += 1;
                    if ridge_stagnant_rounds >= 3 {
                        ridges_done = true;
                        if missing_other.is_empty() {
                            break;
                        }
                        continue;
                    }
                }
            } else {
                if missing_other.is_empty() {
                    break;
                }
                if missing_other.len() < best_other_missing {
                    best_other_missing = missing_other.len();
                    other_stagnant_rounds = 0;
                } else {
                    other_stagnant_rounds += 1;
                    if other_stagnant_rounds >= 3 {
                        break;
                    }
                }
            }

            let to_split = if working_on_ridges {
                missing_ridges
            } else {
                missing_other
            };
            let mut split_map: BTreeMap<(usize, usize), usize> = BTreeMap::new();
            let mut budget_exhausted = false;
            for (a, b) in to_split {
                if self.pts.len() >= max_pts {
                    budget_exhausted = true;
                    break;
                }
                if norm3(sub3(self.pts[b], self.pts[a])) <= MIN_STEINER_EDGE_LEN {
                    continue;
                }
                if let Some(m_idx) = self.try_insert_edge_midpoint(a, b, None)? {
                    split_map.insert(sorted_edge_key(a, b), m_idx);
                }
            }
            if !split_map.is_empty() {
                self.apply_surface_splits(&split_map, &BTreeMap::new());
                failed_23_edges.clear();
            }
            if budget_exhausted {
                return Err(SimError::MeshQuality(format!(
                    "boundary edge recovery exceeded Steiner point budget ({max_pts})"
                )));
            }
            if split_map.is_empty() {
                if working_on_ridges {
                    ridges_done = true;
                } else {
                    break;
                }
            }
        }
        Ok(rounds_done)
    }

    fn apply_surface_splits(
        &mut self,
        split_map: &BTreeMap<(usize, usize), usize>,
        centroid_splits: &BTreeMap<usize, usize>,
    ) {
        let old_surf = std::mem::take(&mut self.surf_tris);
        let mut new_surf =
            Vec::with_capacity(old_surf.len() + split_map.len() * 2 + centroid_splits.len() * 2);

        for (idx, (tri, fid)) in old_surf.into_iter().enumerate() {
            let [v0, v1, v2] = tri;
            let m01 = split_map.get(&sorted_edge_key(v0, v1)).copied();
            let m12 = split_map.get(&sorted_edge_key(v1, v2)).copied();
            let m20 = split_map.get(&sorted_edge_key(v2, v0)).copied();

            if let Some(&c_idx) = centroid_splits.get(&idx) {
                for (ea, eb, m_opt) in [(v0, v1, m01), (v1, v2, m12), (v2, v0, m20)] {
                    if let Some(m) = m_opt {
                        new_surf.push(([ea, m, c_idx], fid));
                        new_surf.push(([m, eb, c_idx], fid));
                    } else {
                        new_surf.push(([ea, eb, c_idx], fid));
                    }
                }
                continue;
            }

            match (m01, m12, m20) {
                (None, None, None) => new_surf.push((tri, fid)),
                (Some(m), None, None) => {
                    new_surf.push(([v0, m, v2], fid));
                    new_surf.push(([m, v1, v2], fid));
                }
                (None, Some(m), None) => {
                    new_surf.push(([v1, m, v0], fid));
                    new_surf.push(([m, v2, v0], fid));
                }
                (None, None, Some(m)) => {
                    new_surf.push(([v2, m, v1], fid));
                    new_surf.push(([m, v0, v1], fid));
                }
                (Some(mab), None, Some(mca)) => {
                    push_quad_split(&self.pts, &mut new_surf, [v0, v1, v2], mab, mca, fid);
                }
                (Some(mab), Some(m12_v), None) => {
                    push_quad_split(&self.pts, &mut new_surf, [v1, v2, v0], m12_v, mab, fid);
                }
                (None, Some(m12_v), Some(mca)) => {
                    push_quad_split(&self.pts, &mut new_surf, [v2, v0, v1], mca, m12_v, fid);
                }
                (Some(ma), Some(mb), Some(mc)) => {
                    new_surf.push(([v0, ma, mc], fid));
                    new_surf.push(([ma, v1, mb], fid));
                    new_surf.push(([mb, v2, mc], fid));
                    new_surf.push(([ma, mb, mc], fid));
                }
            }
        }
        self.surf_tris = new_surf;
    }

    fn recover_boundary_faces(
        &mut self,
        max_rounds: usize,
        trace: bool,
    ) -> Result<usize, SimError> {
        const MIN_STEINER_EDGE_LEN_SQ: f64 = 1e-6;
        let initial_pts = self.pts.len();
        let max_pts = initial_pts.saturating_mul(4).saturating_add(10_000);
        let mut locked_edges_faces = BTreeSet::new();
        let mut seen_flip_states: BTreeSet<Vec<[usize; 3]>> = BTreeSet::new();
        let mut failed_flip_keys: BTreeSet<[usize; 3]> = BTreeSet::new();
        let rounds = max_rounds.min(64);
        let mut rounds_done = 0usize;
        let mut flip_streak = 0usize;
        let mut prev_split_missing = usize::MAX;
        let mut growing_split_rounds = 0usize;

        for round in 0..rounds {
            let tet_faces = self.existing_faces();
            locked_edges_faces.clear();
            let mut missing_indices = Vec::new();
            let mut missing_keys = Vec::new();
            for (idx, &(tri, _)) in self.surf_tris.iter().enumerate() {
                let fk = sorted_tri_key(tri[0], tri[1], tri[2]);
                if tet_faces.contains(&fk) {
                    locked_edges_faces.insert(fk);
                } else {
                    missing_indices.push(idx);
                    missing_keys.push(fk);
                }
            }
            if missing_indices.is_empty() {
                return Ok(rounds_done);
            }
            if trace {
                eprintln!(
                    "[mesher] recover_faces round={round}: missing={}, surf_tris={}",
                    missing_indices.len(),
                    self.surf_tris.len()
                );
            }
            rounds_done += 1;

            if self.swap_missing_same_face_diagonals(&missing_indices, &tet_faces) {
                failed_flip_keys.clear();
                continue;
            }

            missing_keys.sort_unstable();

            // Adaptive 3-2 flip recovery with cycle detection and failed-face caching: cap
            // consecutive flip-only rounds to 4 before falling through to longest-edge splits.
            if flip_streak < 4 && seen_flip_states.insert(missing_keys) {
                let mut recovered_by_flip = false;
                for &mi in &missing_indices {
                    let tri = self.surf_tris[mi].0;
                    let fk = sorted_tri_key(tri[0], tri[1], tri[2]);
                    if failed_flip_keys.contains(&fk) {
                        continue;
                    }
                    if self.try_recover_face_by_32_flip(tri, &locked_edges_faces)? {
                        recovered_by_flip = true;
                    } else {
                        failed_flip_keys.insert(fk);
                    }
                }
                if recovered_by_flip {
                    flip_streak += 1;
                    continue;
                }
            }
            flip_streak = 0;

            let cur_missing = missing_indices.len();
            if cur_missing > prev_split_missing {
                growing_split_rounds += 1;
                if should_abort_face_recovery_divergence(growing_split_rounds, cur_missing) {
                    return Err(SimError::MeshQuality(format!(
                        "boundary face recovery diverged ({cur_missing} unrecovered faces)"
                    )));
                }
            } else {
                growing_split_rounds = 0;
            }
            prev_split_missing = cur_missing;

            // Conforming longest-edge split (only for missing edges) with centroid fallback.
            let tet_edges = self.existing_edges();
            let trace_small = trace && missing_indices.len() <= 8;
            let mut split_map: BTreeMap<(usize, usize), usize> = BTreeMap::new();
            let mut centroid_splits: BTreeMap<usize, usize> = BTreeMap::new();
            let mut blocked_tris: Vec<usize> = Vec::new();
            let mut budget_exhausted = false;

            for &mi in &missing_indices {
                let (tri, fid) = self.surf_tris[mi];
                let edges = tri_edges_by_desc_len_sq(&self.pts, tri);
                if edges
                    .iter()
                    .any(|&(u, v, _)| split_map.contains_key(&(u, v)))
                {
                    if trace_small {
                        let pierce = self.find_face_piercing_point(tri)?;
                        trace_missing_tri(
                            &self.pts,
                            (tri, fid),
                            &tet_edges,
                            pierce,
                            true,
                            "shared_edge_split",
                        );
                    }
                    continue;
                }
                if self.pts.len() >= max_pts {
                    budget_exhausted = true;
                    break;
                }
                let mut split_done = false;
                for &(u, v, len_sq) in &edges {
                    if len_sq <= MIN_STEINER_EDGE_LEN_SQ {
                        break;
                    }
                    if tet_edges.contains(&(u, v)) {
                        continue;
                    }
                    if let Some(m_idx) =
                        self.try_insert_edge_midpoint(u, v, Some(&locked_edges_faces))?
                    {
                        split_map.insert((u, v), m_idx);
                        split_done = true;
                        break;
                    }
                }
                if split_done {
                    if trace_small {
                        let pierce = self.find_face_piercing_point(tri)?;
                        trace_missing_tri(
                            &self.pts,
                            (tri, fid),
                            &tet_edges,
                            pierce,
                            true,
                            "edge_split",
                        );
                    }
                } else {
                    blocked_tris.push(mi);
                }
            }

            if !budget_exhausted {
                for mi in blocked_tris {
                    let (tri, fid) = self.surf_tris[mi];
                    let edges = tri_edges_by_desc_len_sq(&self.pts, tri);
                    if edges
                        .iter()
                        .any(|&(u, v, _)| split_map.contains_key(&(u, v)))
                    {
                        if trace_small {
                            let pierce = self.find_face_piercing_point(tri)?;
                            trace_missing_tri(
                                &self.pts,
                                (tri, fid),
                                &tet_edges,
                                pierce,
                                true,
                                "shared_edge_split",
                            );
                        }
                        continue;
                    }
                    if edges[0].2 <= MIN_STEINER_EDGE_LEN_SQ {
                        if trace_small {
                            trace_missing_tri(
                                &self.pts,
                                (tri, fid),
                                &tet_edges,
                                None,
                                false,
                                "tiny_edge",
                            );
                        }
                        continue;
                    }
                    if self.pts.len() >= max_pts {
                        budget_exhausted = true;
                        break;
                    }
                    if let Some(w) = self.find_coplanar_interior_vertex(tri)? {
                        centroid_splits.insert(mi, w);
                        if trace_small {
                            trace_missing_tri(
                                &self.pts,
                                (tri, fid),
                                &tet_edges,
                                Some(self.pts[w]),
                                true,
                                "coplanar_existing_vertex",
                            );
                        }
                        continue;
                    }
                    let pierce = self.find_face_piercing_point(tri)?;
                    if pierce.is_none() && is_obtuse_tri_edges(edges) {
                        let (u, v, _) = edges[0];
                        if let Some(m_idx) = self.try_insert_edge_midpoint_exempt(
                            u,
                            v,
                            Some(&locked_edges_faces),
                            Some((u, v)),
                        )? {
                            split_map.insert((u, v), m_idx);
                            if trace_small {
                                trace_missing_tri(
                                    &self.pts,
                                    (tri, fid),
                                    &tet_edges,
                                    None,
                                    true,
                                    "obtuse_longest_edge_split",
                                );
                            }
                            continue;
                        }
                    }
                    let pa = self.pts[tri[0]];
                    let pb = self.pts[tri[1]];
                    let pc = self.pts[tri[2]];
                    let centroid = [
                        (pa[0] + pb[0] + pc[0]) / 3.0,
                        (pa[1] + pb[1] + pc[1]) / 3.0,
                        (pa[2] + pb[2] + pc[2]) / 3.0,
                    ];
                    let split_pt = pierce.unwrap_or(centroid);
                    let c_idx = self.push_point(split_pt);
                    if self.insert_point_with_lock(c_idx, Some(&locked_edges_faces))? {
                        centroid_splits.insert(mi, c_idx);
                        if trace_small {
                            trace_missing_tri(
                                &self.pts,
                                (tri, fid),
                                &tet_edges,
                                pierce,
                                true,
                                "locked_point",
                            );
                        }
                        continue;
                    }
                    if let Some(&(u, v, _)) = edges.iter().find(|&&(u, v, lsq)| {
                        lsq > MIN_STEINER_EDGE_LEN_SQ && !tet_edges.contains(&(u, v))
                    }) {
                        self.pop_unused_point(c_idx);
                        let inserted =
                            if let Some(m_idx) = self.try_insert_edge_midpoint(u, v, None)? {
                                split_map.insert((u, v), m_idx);
                                true
                            } else {
                                false
                            };
                        if trace_small {
                            trace_missing_tri(
                                &self.pts,
                                (tri, fid),
                                &tet_edges,
                                pierce,
                                inserted,
                                "unlocked_edge",
                            );
                        }
                        continue;
                    }
                    // All 3 edges already exist in tet_edges: retry split_pt unlocked so
                    // recovered neighbor triangles are never split.
                    let unlocked_ok = self.insert_point_with_lock(c_idx, None)?;
                    if unlocked_ok {
                        centroid_splits.insert(mi, c_idx);
                    } else {
                        self.pop_unused_point(c_idx);
                    }
                    if trace_small {
                        trace_missing_tri(
                            &self.pts,
                            (tri, fid),
                            &tet_edges,
                            pierce,
                            unlocked_ok,
                            "unlocked_point",
                        );
                    }
                }
            }

            if !split_map.is_empty() || !centroid_splits.is_empty() {
                self.apply_surface_splits(&split_map, &centroid_splits);
                failed_flip_keys.clear();
                seen_flip_states.clear();
            }
            if budget_exhausted {
                return Err(SimError::MeshQuality(format!(
                    "boundary face recovery exceeded Steiner point budget ({max_pts})"
                )));
            }
            if split_map.is_empty() && centroid_splits.is_empty() {
                break;
            }
        }

        let tet_faces = self.existing_faces();
        let still_missing = self
            .surf_tris
            .iter()
            .filter(|&&(t, _)| !tet_faces.contains(&sorted_tri_key(t[0], t[1], t[2])))
            .count();
        if still_missing > 0 {
            return Err(SimError::MeshQuality(format!(
                "boundary recovery left {still_missing} unrecovered surface triangles"
            )));
        }
        Ok(rounds_done)
    }

    fn swap_missing_same_face_diagonals(
        &mut self,
        missing_indices: &[usize],
        tet_faces: &BTreeSet<[usize; 3]>,
    ) -> bool {
        let mut edge_to_missing: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for &mi in missing_indices {
            let tri = self.surf_tris[mi].0;
            for &(u, v) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                edge_to_missing
                    .entry(sorted_edge_key(u, v))
                    .or_default()
                    .push(mi);
            }
        }

        let mut swapped: BTreeSet<usize> = BTreeSet::new();
        for ((a, b), inc) in edge_to_missing {
            if inc.len() != 2 {
                continue;
            }
            let (mi1, mi2) = (inc[0], inc[1]);
            if mi1 == mi2 || swapped.contains(&mi1) || swapped.contains(&mi2) {
                continue;
            }
            let (t1, fid1) = self.surf_tris[mi1];
            let (t2, fid2) = self.surf_tris[mi2];
            if fid1 != fid2 {
                continue;
            }
            let Some((va, vb, c)) = directed_edge_and_opp(t1, a, b) else {
                continue;
            };
            let Some(d) = third_vertex(t2, va, vb) else {
                continue;
            };
            if c == d {
                continue;
            }
            let f1 = sorted_tri_key(c, d, vb);
            let f2 = sorted_tri_key(d, c, va);
            if !tet_faces.contains(&f1) || !tet_faces.contains(&f2) {
                continue;
            }

            let n_old1 = cross3(
                sub3(self.pts[vb], self.pts[va]),
                sub3(self.pts[c], self.pts[va]),
            );
            let n_old2 = cross3(
                sub3(self.pts[t2[1]], self.pts[t2[0]]),
                sub3(self.pts[t2[2]], self.pts[t2[0]]),
            );
            let len_old1 = norm3(n_old1);
            let len_old2 = norm3(n_old2);
            if len_old1 <= 1e-15 || len_old2 <= 1e-15 {
                continue;
            }
            let u_old1 = scale3(n_old1, len_old1.recip());
            let u_old2 = scale3(n_old2, len_old2.recip());
            if dot3(u_old1, u_old2) <= 0.9 {
                continue;
            }

            let new_t1 = [c, d, vb];
            let new_t2 = [d, c, va];
            let n_new1 = cross3(
                sub3(self.pts[d], self.pts[c]),
                sub3(self.pts[vb], self.pts[c]),
            );
            let n_new2 = cross3(
                sub3(self.pts[c], self.pts[d]),
                sub3(self.pts[va], self.pts[d]),
            );
            let len_new1 = norm3(n_new1);
            let len_new2 = norm3(n_new2);
            if len_new1 <= 1e-15 || len_new2 <= 1e-15 {
                continue;
            }
            if dot3(n_new1, u_old1) <= 0.0 || dot3(n_new2, u_old1) <= 0.0 {
                continue;
            }
            let u_new1 = scale3(n_new1, len_new1.recip());
            let u_new2 = scale3(n_new2, len_new2.recip());
            if dot3(u_new1, u_new2) <= 0.9 {
                continue;
            }

            self.surf_tris[mi1].0 = new_t1;
            self.surf_tris[mi2].0 = new_t2;
            swapped.insert(mi1);
            swapped.insert(mi2);
        }
        !swapped.is_empty()
    }

    fn tet_overlaps_aabb(&self, tet_idx: usize, bmin: [f64; 3], bmax: [f64; 3]) -> bool {
        let v = self.tets[tet_idx].v;
        let p0 = self.pts[v[0]];
        let p1 = self.pts[v[1]];
        let p2 = self.pts[v[2]];
        let p3 = self.pts[v[3]];
        for d in 0..3 {
            let tmin = p0[d].min(p1[d]).min(p2[d]).min(p3[d]);
            let tmax = p0[d].max(p1[d]).max(p2[d]).max(p3[d]);
            if tmax < bmin[d] || tmin > bmax[d] {
                return false;
            }
        }
        true
    }

    fn collect_local_tets_for_tri(&mut self, tri: [usize; 3]) -> Vec<usize> {
        let [a, b, c] = tri;
        let (tri_min, tri_max) = tri_padded_aabb(self.pts[a], self.pts[b], self.pts[c]);

        let stamp = self.next_stamp();
        let mut queue = VecDeque::new();
        for &v_idx in &tri {
            if let Some(inc) = self.vert_tets.get(v_idx) {
                for &ti in inc {
                    if self.tets[ti].alive && self.visit_marks[ti] != stamp {
                        self.visit_marks[ti] = stamp;
                        queue.push_back(ti);
                    }
                }
            }
        }

        const MAX_FLIP_CANDIDATE_TETS: usize = 256;
        const MAX_FLIP_VISITED_TETS: usize = 512;
        let mut candidate_tets: Vec<usize> = Vec::new();
        let mut visited_count = queue.len();
        while let Some(cur) = queue.pop_front() {
            if !self.tets[cur].alive {
                continue;
            }
            let v_cur = self.tets[cur].v;
            let nbr_cur = self.tets[cur].nbr;
            if !v_cur.contains(&a) && !v_cur.contains(&b) && !v_cur.contains(&c) {
                candidate_tets.push(cur);
                if candidate_tets.len() >= MAX_FLIP_CANDIDATE_TETS {
                    break;
                }
            }
            for &nb_opt in &nbr_cur {
                let Some(nb) = nb_opt else {
                    continue;
                };
                if !self.tets[nb].alive || self.visit_marks[nb] == stamp {
                    continue;
                }
                if visited_count >= MAX_FLIP_VISITED_TETS {
                    break;
                }
                if self.tet_overlaps_aabb(nb, tri_min, tri_max) {
                    self.visit_marks[nb] = stamp;
                    visited_count += 1;
                    queue.push_back(nb);
                }
            }
        }

        candidate_tets.sort_unstable();
        candidate_tets
    }

    fn find_crossing_edges_for_tri(
        &mut self,
        tri: [usize; 3],
    ) -> Result<Vec<(usize, usize, usize)>, SimError> {
        let candidate_tets = self.collect_local_tets_for_tri(tri);
        let [a, b, c] = tri;
        let pa = self.pts[a];
        let pb = self.pts[b];
        let pc = self.pts[c];
        let (tri_min, tri_max) = tri_padded_aabb(pa, pb, pc);

        let mut seen_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut crossing_edges: Vec<(usize, usize, usize)> = Vec::new();
        for ti in candidate_tets {
            let v_arr = self.tets[ti].v;
            for i in 0..4 {
                for j in (i + 1)..4 {
                    let key = sorted_edge_key(v_arr[i], v_arr[j]);
                    if !seen_edges.insert(key) {
                        continue;
                    }
                    let pu = self.pts[key.0];
                    let pv = self.pts[key.1];
                    if !edge_overlaps_aabb(pu, pv, tri_min, tri_max) {
                        continue;
                    }
                    if segment_crosses_triangle(pu, pv, pa, pb, pc)? {
                        crossing_edges.push((key.0, key.1, ti));
                    }
                }
            }
        }
        Ok(crossing_edges)
    }

    fn find_face_piercing_point(&mut self, tri: [usize; 3]) -> Result<Option<[f64; 3]>, SimError> {
        let [a, b, c] = tri;
        let pa = self.pts[a];
        let pb = self.pts[b];
        let pc = self.pts[c];
        let n = cross3(sub3(pb, pa), sub3(pc, pa));
        let n_sq = norm_sq3(n);
        if !n_sq.is_finite() || n_sq <= 1e-24 {
            return Ok(None);
        }
        let (tri_min, tri_max) = tri_padded_aabb(pa, pb, pc);

        let candidate_tets = self.collect_local_tets_for_tri(tri);
        let mut seen_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut coplanar_edges: Vec<(usize, usize)> = Vec::new();
        for &ti in &candidate_tets {
            let v_arr = self.tets[ti].v;
            for i in 0..4 {
                for j in (i + 1)..4 {
                    let key = sorted_edge_key(v_arr[i], v_arr[j]);
                    if !seen_edges.insert(key) {
                        continue;
                    }
                    let pu = self.pts[key.0];
                    let pv = self.pts[key.1];
                    if !edge_overlaps_aabb(pu, pv, tri_min, tri_max) {
                        continue;
                    }
                    if segment_crosses_triangle(pu, pv, pa, pb, pc)? {
                        let dir = sub3(pv, pu);
                        let denom = dot3(dir, n);
                        if denom.abs() > 1e-24 {
                            let t = dot3(sub3(pa, pu), n) / denom;
                            if t.is_finite() && t > 1e-4 && t < 1.0 - 1e-4 {
                                let p_hit = add3(pu, scale3(dir, t));
                                if interior_point_in_tri(p_hit, pa, pb, pc, n, n_sq) {
                                    return Ok(Some(p_hit));
                                }
                            }
                        }
                    } else if fea_orient(pa, pb, pc, pu)? == Orientation::Zero
                        && fea_orient(pa, pb, pc, pv)? == Orientation::Zero
                    {
                        coplanar_edges.push(key);
                    }
                }
            }
        }

        // Fall back to coplanar interior tet edges crossing or subdividing `tri` in its plane.
        for (u, v) in coplanar_edges {
            if let Some(p_hit) =
                clip_coplanar_segment_to_tri(self.pts[u], self.pts[v], pa, pb, pc, n)
            {
                return Ok(Some(p_hit));
            }
        }
        for &vi in &tri {
            if let Some(inc) = self.vert_tets.get(vi) {
                for &ti in inc {
                    if !self.tets[ti].alive {
                        continue;
                    }
                    for &w in &self.tets[ti].v {
                        if w == a || w == b || w == c {
                            continue;
                        }
                        let pw = self.pts[w];
                        if fea_orient(pa, pb, pc, pw)? == Orientation::Zero
                            && let Some(p_hit) =
                                clip_coplanar_segment_to_tri(self.pts[vi], pw, pa, pb, pc, n)
                        {
                            return Ok(Some(p_hit));
                        }
                    }
                }
            }
        }
        Ok(None)
    }

    fn find_coplanar_interior_vertex(&self, tri: [usize; 3]) -> Result<Option<usize>, SimError> {
        let [a, b, c] = tri;
        let pa = self.pts[a];
        let pb = self.pts[b];
        let pc = self.pts[c];
        let n = cross3(sub3(pb, pa), sub3(pc, pa));
        let n_sq = norm_sq3(n);
        if !n_sq.is_finite() || n_sq <= 1e-24 {
            return Ok(None);
        }
        for &vi in &tri {
            if let Some(inc) = self.vert_tets.get(vi) {
                for &ti in inc {
                    if !self.tets[ti].alive {
                        continue;
                    }
                    for &w in &self.tets[ti].v {
                        if w == a
                            || w == b
                            || w == c
                            || (w >= self.super_start && w < self.super_start + 4)
                        {
                            continue;
                        }
                        let pw = self.pts[w];
                        if fea_orient(pa, pb, pc, pw)? == Orientation::Zero
                            && interior_point_in_tri(pw, pa, pb, pc, n, n_sq)
                        {
                            return Ok(Some(w));
                        }
                    }
                }
            }
        }
        Ok(None)
    }

    fn try_recover_face_by_32_flip(
        &mut self,
        tri: [usize; 3],
        locked_faces: &BTreeSet<[usize; 3]>,
    ) -> Result<bool, SimError> {
        let crossing_edges = self.find_crossing_edges_for_tri(tri)?;

        for (u, v, seed) in crossing_edges {
            let star = self.collect_edge_star(seed, u, v);
            if self.is_closed_3tet_star(&star, u, v, None)
                && !self.star_deletes_locked_face(&star, u, v, Some(locked_faces))
            {
                let others: BTreeSet<usize> = star
                    .iter()
                    .flat_map(|&st| self.tets[st].v)
                    .filter(|&vx| vx != u && vx != v)
                    .collect();
                let mut it = others.into_iter();
                if let (Some(o0), Some(o1), Some(o2), None) =
                    (it.next(), it.next(), it.next(), it.next())
                {
                    let o_u = fea_orient(self.pts[o0], self.pts[o1], self.pts[o2], self.pts[u])?;
                    let o_v = fea_orient(self.pts[o0], self.pts[o1], self.pts[o2], self.pts[v])?;
                    if o_u != Orientation::Zero
                        && o_v != Orientation::Zero
                        && o_u != o_v
                        && let Some(pos_cands) =
                            positive_flip_tets(&self.pts, [[o0, o1, o2, u], [o0, o1, o2, v]])?
                    {
                        let _created = self.replace_cavity(&star, &pos_cands)?;
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }

    #[inline]
    fn is_super_vertex(&self, vi: usize) -> bool {
        vi >= self.super_start && vi < self.super_start + 4
    }

    #[inline]
    fn is_valid_mesh_tet(&self, ti: usize) -> bool {
        self.tets[ti].alive && !self.tets[ti].v.iter().any(|&vi| self.is_super_vertex(vi))
    }

    #[inline]
    fn tet_sj(&self, ti: usize) -> f64 {
        tet_sj_for_verts(&self.pts, self.tets[ti].v)
    }

    #[inline]
    fn tet_is_sliver(&self, ti: usize) -> bool {
        is_sliver_verts(&self.pts, self.tets[ti].v)
    }

    fn has_edge(&self, a: usize, b: usize) -> bool {
        self.vert_tets.get(a).is_some_and(|inc| {
            inc.iter()
                .any(|&ti| self.tets[ti].alive && self.tets[ti].v.contains(&b))
        })
    }

    fn has_face_outside(&self, a: usize, b: usize, c: usize, exclude: &[usize]) -> bool {
        self.vert_tets.get(a).is_some_and(|inc| {
            inc.iter().any(|&ti| {
                self.tets[ti].alive
                    && !exclude.contains(&ti)
                    && self.tets[ti].v.contains(&b)
                    && self.tets[ti].v.contains(&c)
            })
        })
    }

    fn classify_interior_tets(&self) -> Vec<bool> {
        let boundary_keys: BTreeSet<[usize; 3]> = self
            .surf_tris
            .iter()
            .map(|&(t, _)| sorted_tri_key(t[0], t[1], t[2]))
            .collect();

        let n_tets = self.tets.len();
        let mut visited = vec![false; n_tets];
        let mut is_interior = vec![false; n_tets];

        for start in 0..n_tets {
            if visited[start] || !self.is_valid_mesh_tet(start) {
                continue;
            }

            let mut comp = Vec::new();
            let mut queue = VecDeque::new();
            visited[start] = true;
            queue.push_back(start);

            while let Some(cur) = queue.pop_front() {
                comp.push(cur);
                let v = self.tets[cur].v;
                for k in 0..4 {
                    let fk = tet_opposite_face_key(v, k);
                    if boundary_keys.contains(&fk) {
                        continue;
                    }
                    if let Some(nb) = self.tets[cur].nbr[k]
                        && !visited[nb]
                        && self.is_valid_mesh_tet(nb)
                    {
                        visited[nb] = true;
                        queue.push_back(nb);
                    }
                }
            }

            // Pick best-shaped tet centroid inside component for unambiguous winding classification.
            let mut best_ti = comp[0];
            let mut best_sj = f64::NEG_INFINITY;
            for &ti in &comp {
                let sj = self.tet_sj(ti);
                if sj > best_sj {
                    best_sj = sj;
                    best_ti = ti;
                }
            }
            let bv = self.tets[best_ti].v;
            let centroid = [
                0.25 * (self.pts[bv[0]][0]
                    + self.pts[bv[1]][0]
                    + self.pts[bv[2]][0]
                    + self.pts[bv[3]][0]),
                0.25 * (self.pts[bv[0]][1]
                    + self.pts[bv[1]][1]
                    + self.pts[bv[2]][1]
                    + self.pts[bv[3]][1]),
                0.25 * (self.pts[bv[0]][2]
                    + self.pts[bv[1]][2]
                    + self.pts[bv[2]][2]
                    + self.pts[bv[3]][2]),
            ];
            if winding_number(centroid, &self.pts, &self.surf_tris) > 0.5 {
                for ti in comp {
                    is_interior[ti] = true;
                }
            }
        }
        is_interior
    }

    fn eliminate_interior_slivers(&mut self, trace: bool) -> Result<(), SimError> {
        const MAX_PASSES: usize = 8;

        let t_start = trace.then(std::time::Instant::now);
        let mut is_interior = self.classify_interior_tets();
        let count_slivers = |del: &Self, interior: &[bool]| -> usize {
            (0..del.tets.len().min(interior.len()))
                .filter(|&ti| interior[ti] && del.is_valid_mesh_tet(ti) && del.tet_is_sliver(ti))
                .count()
        };

        let min_interior_sj = |del: &Self, interior: &[bool]| -> f64 {
            let mut m = f64::INFINITY;
            for (ti, &is_int) in interior.iter().enumerate().take(del.tets.len()) {
                if is_int && del.is_valid_mesh_tet(ti) {
                    let sj = del.tet_sj(ti);
                    if sj < m {
                        m = sj;
                    }
                }
            }
            if m.is_finite() { m } else { 0.0 }
        };

        let before = count_slivers(self, &is_interior);
        if before == 0 {
            if let Some(t) = t_start {
                let min_sj = min_interior_sj(self, &is_interior);
                let ms = t.elapsed().as_millis();
                eprintln!(
                    "[mesher] eliminate_interior_slivers: before=0, after=0, \
                     peeled=0, flipped=0, min_sj={min_sj:.3e} in {ms} ms"
                );
            }
            return Ok(());
        }

        let mut peeled = 0usize;
        let mut flipped = 0usize;

        for pass in 0..MAX_PASSES {
            let slivers: Vec<usize> = (0..self.tets.len().min(is_interior.len()))
                .filter(|&ti| {
                    is_interior[ti] && self.is_valid_mesh_tet(ti) && self.tet_is_sliver(ti)
                })
                .collect();
            if slivers.is_empty() {
                break;
            }

            let mut boundary_face_map: BTreeMap<[usize; 3], usize> = BTreeMap::new();
            let mut locked_faces: BTreeSet<[usize; 3]> = BTreeSet::new();
            let mut surf_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
            self.rebuild_boundary_maps(
                &mut boundary_face_map,
                Some(&mut locked_faces),
                &mut surf_edges,
            );

            let mut pass_peeled = 0usize;
            let mut pass_flipped = 0usize;

            // Pass A: Same-FaceId boundary cap peel (2-2 surface diagonal swap).
            for &ti in &slivers {
                if !self.is_valid_mesh_tet(ti) || !is_interior[ti] || !self.tet_is_sliver(ti) {
                    continue;
                }
                if self.peel_boundary_cap_sliver(
                    ti,
                    &mut boundary_face_map,
                    &mut locked_faces,
                    &mut surf_edges,
                    &mut is_interior,
                    trace,
                ) {
                    peeled += 1;
                    pass_peeled += 1;
                }
            }

            // Pass B: Constrained topological flips (2-3, 3-2, 4-4).
            for &ti in &slivers {
                if !self.is_valid_mesh_tet(ti) || !is_interior[ti] || !self.tet_is_sliver(ti) {
                    continue;
                }
                if self.try_sliver_23_flip(ti, &locked_faces, &mut is_interior)?
                    || self.try_sliver_32_flip(ti, &locked_faces, &surf_edges, &mut is_interior)?
                    || self.try_sliver_44_swap(ti, &locked_faces, &surf_edges, &mut is_interior)?
                {
                    flipped += 1;
                    pass_flipped += 1;
                }
            }

            if trace {
                let remaining = count_slivers(self, &is_interior);
                let min_sj = min_interior_sj(self, &is_interior);
                eprintln!(
                    "[mesher] sliver pass={pass}: slivers={remaining}, peeled={pass_peeled}, \
                     flipped={pass_flipped}, min_sj={min_sj:.3e}"
                );
            }

            if pass_peeled == 0 && pass_flipped == 0 {
                break;
            }
        }

        if let Some(t) = t_start {
            let after = count_slivers(self, &is_interior);
            let min_sj = min_interior_sj(self, &is_interior);
            let ms = t.elapsed().as_millis();
            eprintln!(
                "[mesher] eliminate_interior_slivers: before={before}, after={after}, \
                 peeled={peeled}, flipped={flipped}, min_sj={min_sj:.3e} in {ms} ms"
            );
            if after > 0 {
                let mut boundary_face_map: BTreeMap<[usize; 3], usize> = BTreeMap::new();
                let mut surf_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
                self.rebuild_boundary_maps(&mut boundary_face_map, None, &mut surf_edges);
                let mut worst: Vec<(f64, usize)> = (0..self.tets.len().min(is_interior.len()))
                    .filter(|&ti| {
                        is_interior[ti] && self.is_valid_mesh_tet(ti) && self.tet_is_sliver(ti)
                    })
                    .map(|ti| (self.tet_sj(ti), ti))
                    .collect();
                worst.sort_by(|lhs, rhs| lhs.0.total_cmp(&rhs.0).then_with(|| lhs.1.cmp(&rhs.1)));
                for &(sj, ti) in worst.iter().take(5) {
                    let v = self.tets[ti].v;
                    let vol = tet_det4(
                        self.pts[v[0]],
                        self.pts[v[1]],
                        self.pts[v[2]],
                        self.pts[v[3]],
                    ) / 6.0;
                    let mut n_surf = 0usize;
                    let mut fids = Vec::new();
                    for k in 0..4 {
                        let fk = tet_opposite_face_key(v, k);
                        if let Some(&si) = boundary_face_map.get(&fk) {
                            n_surf += 1;
                            fids.push(self.surf_tris[si].1);
                        }
                    }
                    let edges = [
                        (v[0], v[1]),
                        (v[0], v[2]),
                        (v[0], v[3]),
                        (v[1], v[2]),
                        (v[1], v[3]),
                        (v[2], v[3]),
                    ];
                    let n_surf_edges = edges
                        .iter()
                        .filter(|&&(a, b)| surf_edges.contains(&sorted_edge_key(a, b)))
                        .count();
                    eprintln!(
                        "[mesher] worst sliver: sj={sj:.3e}, vol={vol:.3e}, surf_faces={n_surf}, \
                         face_ids={fids:?}, edges_on_surf={n_surf_edges}"
                    );
                }
            }
        }
        Ok(())
    }

    fn peel_boundary_cap_sliver(
        &mut self,
        ti: usize,
        boundary_face_map: &mut BTreeMap<[usize; 3], usize>,
        locked_faces: &mut BTreeSet<[usize; 3]>,
        surf_edges: &mut BTreeSet<(usize, usize)>,
        is_interior: &mut [bool],
        trace: bool,
    ) -> bool {
        let sj = self.tet_sj(ti);
        let near_coplanar = sj < 1e-10;
        let min_pair_dot = if near_coplanar { 0.1 } else { 0.75 };
        let min_new_dot = if near_coplanar { 0.1 } else { 0.7 };
        let log_skip = |reason: &str| {
            if trace && near_coplanar {
                eprintln!("[mesher] peel skip: ti={ti}, sj={sj:.3e}, reason={reason}");
            }
        };

        let v = self.tets[ti].v;
        let mut b_slots: [(usize, usize, [usize; 3]); 4] = [(0, 0, [0; 3]); 4];
        let mut b_len = 0usize;
        let mut i_slots: [usize; 4] = [0; 4];
        let mut i_len = 0usize;

        for k in 0..4 {
            let fk = tet_opposite_face_key(v, k);
            if let Some(&si) = boundary_face_map.get(&fk) {
                b_slots[b_len] = (k, si, fk);
                b_len += 1;
            } else {
                i_slots[i_len] = k;
                i_len += 1;
            }
        }
        if b_len != 2 || i_len != 2 {
            if trace && near_coplanar {
                eprintln!(
                    "[mesher] peel skip: ti={ti}, sj={sj:.3e}, reason=b_len={b_len},i_len={i_len}"
                );
            }
            return false;
        }

        let (k1, si1, old_fk1) = b_slots[0];
        let (k2, si2, old_fk2) = b_slots[1];
        if si1 == si2 {
            log_skip("same_surf_idx");
            return false;
        }
        let (t1, fid1) = self.surf_tris[si1];
        let (t2, fid2) = self.surf_tris[si2];
        if fid1 != fid2 {
            if trace && near_coplanar {
                eprintln!(
                    "[mesher] peel skip: ti={ti}, sj={sj:.3e}, reason=diff_face_id({fid1:?}!={fid2:?})"
                );
            }
            return false;
        }

        // Both non-boundary faces must lead into alive interior tets so peeling never punches
        // through a 1-tet-thick sheet to an opposite exterior boundary.
        let k3 = i_slots[0];
        let k4 = i_slots[1];
        for k_int in [k3, k4] {
            let Some(nb) = self.tets[ti].nbr[k_int] else {
                log_skip("missing_int_nbr");
                return false;
            };
            if !self.is_valid_mesh_tet(nb) || !is_interior[nb] {
                log_skip("non_interior_nbr");
                return false;
            }
        }

        let b = v[k1];
        let d = v[k2];
        let a = v[k3];
        let c = v[k4];

        // Do not introduce a duplicate/non-manifold edge on the surface mesh.
        let new_diag = sorted_edge_key(b, d);
        if surf_edges.contains(&new_diag) {
            log_skip("surf_edge_exists");
            return false;
        }

        let (Some(u_old1), Some(u_old2)) = (
            unit_tri_normal(&self.pts, t1),
            unit_tri_normal(&self.pts, t2),
        ) else {
            log_skip("degen_old_tri");
            return false;
        };
        let dot_old = dot3(u_old1, u_old2);
        if dot_old <= min_pair_dot {
            if trace && near_coplanar {
                eprintln!(
                    "[mesher] peel skip: ti={ti}, sj={sj:.3e}, reason=old_normal_dot({dot_old:.3})"
                );
            }
            return false;
        }

        let Some((va, vc, opp_t1)) = directed_edge_and_opp(t1, a, c) else {
            log_skip("shared_edge_missing");
            return false;
        };
        if opp_t1 != d || third_vertex(t2, va, vc) != Some(b) {
            log_skip("shared_edge_mismatch");
            return false;
        }

        let new_t1 = [va, b, d];
        let new_t2 = [b, vc, d];
        let (u_new1, u_new2) = match (
            unit_tri_normal(&self.pts, new_t1),
            unit_tri_normal(&self.pts, new_t2),
        ) {
            (Some(u1), Some(u2)) => (u1, u2),
            (None, Some(u_good1)) => {
                let k_degen = if vc == a { k3 } else { k4 };
                let seed = CollinearCapSeed {
                    ti,
                    si1,
                    si2,
                    fid: fid1,
                    m: va,
                    x: vc,
                    b,
                    d,
                    k_degen,
                    good_t1: new_t2,
                    u_old1,
                    u_good1,
                };
                if self.peel_collinear_cap_pair(
                    seed,
                    boundary_face_map,
                    locked_faces,
                    surf_edges,
                    is_interior,
                    trace,
                ) {
                    return true;
                }
                log_skip("degen_new_tri");
                return false;
            }
            (Some(u_good1), None) => {
                let k_degen = if va == a { k3 } else { k4 };
                let seed = CollinearCapSeed {
                    ti,
                    si1,
                    si2,
                    fid: fid1,
                    m: vc,
                    x: va,
                    b,
                    d,
                    k_degen,
                    good_t1: new_t1,
                    u_old1,
                    u_good1,
                };
                if self.peel_collinear_cap_pair(
                    seed,
                    boundary_face_map,
                    locked_faces,
                    surf_edges,
                    is_interior,
                    trace,
                ) {
                    return true;
                }
                log_skip("degen_new_tri");
                return false;
            }
            (None, None) => {
                log_skip("degen_new_tri");
                return false;
            }
        };
        let d1 = dot3(u_new1, u_old1);
        let d2 = dot3(u_new2, u_old1);
        let d12 = dot3(u_new1, u_new2);
        if d1 <= min_new_dot || d2 <= min_new_dot || d12 <= min_pair_dot {
            if trace && near_coplanar {
                eprintln!(
                    "[mesher] peel skip: ti={ti}, sj={sj:.3e}, reason=new_normal_dot(n1={d1:.3},n2={d2:.3},pair={d12:.3})"
                );
            }
            return false;
        }

        let new_fk1 = sorted_tri_key(new_t1[0], new_t1[1], new_t1[2]);
        let new_fk2 = sorted_tri_key(new_t2[0], new_t2[1], new_t2[2]);
        if boundary_face_map.contains_key(&new_fk1) || boundary_face_map.contains_key(&new_fk2) {
            log_skip("new_face_exists");
            return false;
        }

        boundary_face_map.remove(&old_fk1);
        boundary_face_map.remove(&old_fk2);
        boundary_face_map.insert(new_fk1, si1);
        boundary_face_map.insert(new_fk2, si2);
        locked_faces.remove(&old_fk1);
        locked_faces.remove(&old_fk2);
        locked_faces.insert(new_fk1);
        locked_faces.insert(new_fk2);
        surf_edges.remove(&sorted_edge_key(va, vc));
        surf_edges.insert(new_diag);

        self.surf_tris[si1].0 = new_t1;
        self.surf_tris[si2].0 = new_t2;
        is_interior[ti] = false;
        true
    }

    fn peel_collinear_cap_pair(
        &mut self,
        seed: CollinearCapSeed,
        boundary_face_map: &mut BTreeMap<[usize; 3], usize>,
        locked_faces: &mut BTreeSet<[usize; 3]>,
        surf_edges: &mut BTreeSet<(usize, usize)>,
        is_interior: &mut [bool],
        trace: bool,
    ) -> bool {
        if dot3(seed.u_good1, seed.u_old1) <= 0.1 {
            return false;
        }
        let Some(ti2) = self.tets[seed.ti].nbr[seed.k_degen] else {
            return false;
        };
        if ti2 == seed.ti || !self.is_valid_mesh_tet(ti2) || !is_interior[ti2] {
            return false;
        }

        let degen_fk = sorted_tri_key(seed.m, seed.b, seed.d);
        let v2 = self.tets[ti2].v;
        let mut b2_slots: [(usize, usize, [usize; 3]); 4] = [(0, 0, [0; 3]); 4];
        let mut b2_len = 0usize;
        let mut i2_slots: [(usize, [usize; 3]); 4] = [(0, [0; 3]); 4];
        let mut i2_len = 0usize;
        for k in 0..4 {
            let fk = tet_opposite_face_key(v2, k);
            if let Some(&si) = boundary_face_map.get(&fk) {
                b2_slots[b2_len] = (k, si, fk);
                b2_len += 1;
            } else {
                i2_slots[i2_len] = (k, fk);
                i2_len += 1;
            }
        }
        if b2_len != 2 || i2_len != 2 {
            return false;
        }

        let si3 = b2_slots[0].1;
        let si4 = b2_slots[1].1;
        if si3 == si4 || si3 == seed.si1 || si3 == seed.si2 || si4 == seed.si1 || si4 == seed.si2 {
            return false;
        }
        let (t3, fid3) = self.surf_tris[si3];
        let (t4, fid4) = self.surf_tris[si4];
        if fid3 != seed.fid || fid4 != seed.fid {
            return false;
        }

        let (k2_degen, k2_good, good_fk2) = if i2_slots[0].1 == degen_fk {
            (i2_slots[0].0, i2_slots[1].0, i2_slots[1].1)
        } else if i2_slots[1].1 == degen_fk {
            (i2_slots[1].0, i2_slots[0].0, i2_slots[0].1)
        } else {
            return false;
        };
        let y = v2[k2_degen];
        if y == seed.x || v2[k2_good] != seed.m {
            return false;
        }
        let Some(nb2) = self.tets[ti2].nbr[k2_good] else {
            return false;
        };
        if nb2 == seed.ti || nb2 == ti2 || !self.is_valid_mesh_tet(nb2) || !is_interior[nb2] {
            return false;
        }

        let (Some(u_old3), Some(u_old4)) = (
            unit_tri_normal(&self.pts, t3),
            unit_tri_normal(&self.pts, t4),
        ) else {
            return false;
        };
        if dot3(u_old3, u_old4) <= 0.1 {
            return false;
        }

        let cand_t2 = [y, seed.b, seed.d];
        let Some(u_cand) = unit_tri_normal(&self.pts, cand_t2) else {
            return false;
        };
        let dot_cand = dot3(u_cand, u_old3);
        let good_t2 = if dot_cand > 0.1 {
            cand_t2
        } else if dot_cand < -0.1 {
            [y, seed.d, seed.b]
        } else {
            return false;
        };

        let (Some((e1a, e1b, _)), Some((e2a, e2b, _))) = (
            directed_edge_and_opp(seed.good_t1, seed.b, seed.d),
            directed_edge_and_opp(good_t2, seed.b, seed.d),
        ) else {
            return false;
        };
        if e1a != e2b || e1b != e2a {
            return false;
        }

        if surf_edges.contains(&sorted_edge_key(seed.b, seed.d)) {
            return false;
        }
        let good_fk1 = sorted_tri_key(seed.good_t1[0], seed.good_t1[1], seed.good_t1[2]);
        if good_fk1 == good_fk2
            || boundary_face_map.contains_key(&good_fk1)
            || boundary_face_map.contains_key(&good_fk2)
        {
            return false;
        }

        let m_tri_count = self
            .surf_tris
            .iter()
            .filter(|&&(tri, _)| tri[0] == seed.m || tri[1] == seed.m || tri[2] == seed.m)
            .count();
        if m_tri_count != 4 {
            return false;
        }

        self.surf_tris[seed.si1] = (seed.good_t1, seed.fid);
        self.surf_tris[seed.si2] = (good_t2, seed.fid);
        let (hi, lo) = if si3 > si4 { (si3, si4) } else { (si4, si3) };
        self.surf_tris.swap_remove(hi);
        self.surf_tris.swap_remove(lo);

        self.rebuild_boundary_maps(boundary_face_map, Some(locked_faces), surf_edges);

        is_interior[seed.ti] = false;
        is_interior[ti2] = false;
        if trace {
            eprintln!(
                "[mesher] peel_collinear_cap_pair: peeled ti={}, ti2={}, m={}, diag=({},{})",
                seed.ti, ti2, seed.m, seed.b, seed.d
            );
        }
        true
    }

    fn try_sliver_23_flip(
        &mut self,
        ti: usize,
        locked_faces: &BTreeSet<[usize; 3]>,
        is_interior: &mut Vec<bool>,
    ) -> Result<bool, SimError> {
        let v0 = self.tets[ti].v;
        let nbrs = self.tets[ti].nbr;
        let sj0 = self.tet_sj(ti);

        for k in 0..4 {
            let fk = tet_opposite_face_key(v0, k);
            if locked_faces.contains(&fk) {
                continue;
            }
            let Some(t1) = nbrs[k] else {
                continue;
            };
            if !self.is_valid_mesh_tet(t1) || !is_interior[t1] {
                continue;
            }
            let a = v0[k];
            let [p, q, r] = tet_opposite_face_oriented(v0, k);
            let Some(&b) = self.tets[t1]
                .v
                .iter()
                .find(|&&vx| vx != p && vx != q && vx != r)
            else {
                continue;
            };
            if b == a || self.has_edge(a, b) {
                continue;
            }
            if !segment_crosses_triangle(
                self.pts[a],
                self.pts[b],
                self.pts[p],
                self.pts[q],
                self.pts[r],
            )? {
                continue;
            }
            let old_min_sj = sj0.min(self.tet_sj(t1));
            if let Some((pos_cands, _)) = flip_improves_min_sj(
                &self.pts,
                old_min_sj,
                [[a, b, p, q], [a, b, q, r], [a, b, r, p]],
            )? {
                self.replace_interior_cavity(&[ti, t1], &pos_cands, is_interior)?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn try_sliver_32_flip(
        &mut self,
        ti: usize,
        locked_faces: &BTreeSet<[usize; 3]>,
        boundary_edges: &BTreeSet<(usize, usize)>,
        is_interior: &mut Vec<bool>,
    ) -> Result<bool, SimError> {
        let v = self.tets[ti].v;
        let edges = [
            (v[0], v[1]),
            (v[0], v[2]),
            (v[0], v[3]),
            (v[1], v[2]),
            (v[1], v[3]),
            (v[2], v[3]),
        ];

        for (u, w) in edges {
            if boundary_edges.contains(&sorted_edge_key(u, w)) {
                continue;
            }
            let star = self.collect_edge_star(ti, u, w);
            if !self.is_closed_3tet_star(&star, u, w, None)
                || !star
                    .iter()
                    .all(|&st| self.is_valid_mesh_tet(st) && is_interior[st])
                || self.star_deletes_locked_face(&star, u, w, Some(locked_faces))
            {
                continue;
            }

            let others: BTreeSet<usize> = star
                .iter()
                .flat_map(|&st| self.tets[st].v)
                .filter(|&vx| vx != u && vx != w)
                .collect();
            let mut it = others.into_iter();
            let (Some(o0), Some(o1), Some(o2), None) = (it.next(), it.next(), it.next(), it.next())
            else {
                continue;
            };
            if self.has_face_outside(o0, o1, o2, &star) {
                continue;
            }
            let o_u = fea_orient(self.pts[o0], self.pts[o1], self.pts[o2], self.pts[u])?;
            let o_w = fea_orient(self.pts[o0], self.pts[o1], self.pts[o2], self.pts[w])?;
            if o_u == Orientation::Zero || o_w == Orientation::Zero || o_u == o_w {
                continue;
            }

            let old_min_sj = star
                .iter()
                .map(|&st| self.tet_sj(st))
                .fold(f64::INFINITY, f64::min);
            if let Some((pos_cands, _)) =
                flip_improves_min_sj(&self.pts, old_min_sj, [[o0, o1, o2, u], [o0, o1, o2, w]])?
            {
                self.replace_interior_cavity(&star, &pos_cands, is_interior)?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn ordered_4tet_star_ring(&self, star: &[usize], u: usize, v: usize) -> Option<[usize; 4]> {
        if star.len() != 4 {
            return None;
        }
        let mut link_edges: [(usize, usize); 4] = [(0, 0); 4];
        for (idx, &st) in star.iter().enumerate() {
            if !self.tets[st].alive || star[..idx].contains(&st) {
                return None;
            }
            let tet = &self.tets[st];
            let mut pair = [0usize; 2];
            let mut count = 0usize;
            for (&vk, &nb_opt) in tet.v.iter().zip(tet.nbr.iter()) {
                if vk == u || vk == v {
                    continue;
                }
                if count >= 2 {
                    return None;
                }
                let nb = nb_opt?;
                if nb == st || !star.contains(&nb) || !self.tets[nb].alive {
                    return None;
                }
                pair[count] = vk;
                count += 1;
            }
            if count != 2 {
                return None;
            }
            link_edges[idx] = (pair[0], pair[1]);
        }

        let r0 = link_edges[0].0;
        let r1 = link_edges[0].1;
        let mut used = [true, false, false, false];

        let mut next_after = |cur: usize| -> Option<usize> {
            for i in 1..4 {
                if !used[i] {
                    let (a, b) = link_edges[i];
                    if a == cur {
                        used[i] = true;
                        return Some(b);
                    }
                    if b == cur {
                        used[i] = true;
                        return Some(a);
                    }
                }
            }
            None
        };

        let r2 = next_after(r1)?;
        let r3 = next_after(r2)?;
        let closes = next_after(r3)?;
        if closes != r0 {
            return None;
        }
        if r0 == r1 || r0 == r2 || r0 == r3 || r1 == r2 || r1 == r3 || r2 == r3 {
            return None;
        }
        Some([r0, r1, r2, r3])
    }

    fn try_sliver_44_swap(
        &mut self,
        ti: usize,
        locked_faces: &BTreeSet<[usize; 3]>,
        boundary_edges: &BTreeSet<(usize, usize)>,
        is_interior: &mut Vec<bool>,
    ) -> Result<bool, SimError> {
        let v = self.tets[ti].v;
        let edges = [
            (v[0], v[1]),
            (v[0], v[2]),
            (v[0], v[3]),
            (v[1], v[2]),
            (v[1], v[3]),
            (v[2], v[3]),
        ];

        for (u, w) in edges {
            if boundary_edges.contains(&sorted_edge_key(u, w)) {
                continue;
            }
            let star = self.collect_edge_star(ti, u, w);
            if star.len() != 4
                || !star
                    .iter()
                    .all(|&st| self.is_valid_mesh_tet(st) && is_interior[st])
                || self.star_deletes_locked_face(&star, u, w, Some(locked_faces))
            {
                continue;
            }
            let Some([r0, r1, r2, r3]) = self.ordered_4tet_star_ring(&star, u, w) else {
                continue;
            };

            let old_min_sj = star
                .iter()
                .map(|&st| self.tet_sj(st))
                .fold(f64::INFINITY, f64::min);

            let mut best: Option<([[usize; 4]; 4], f64)> = None;
            for [a0, a1, a2, a3] in [[r0, r1, r2, r3], [r1, r2, r3, r0]] {
                if self.has_edge(a0, a2) {
                    continue;
                }
                if let Some(raw_cands) = valid_44_diagonal_cands(&self.pts, u, w, [a0, a1, a2, a3])?
                    && let Some((pos_cands, new_min_sj)) =
                        flip_improves_min_sj(&self.pts, old_min_sj, raw_cands)?
                    && best.as_ref().is_none_or(|&(_, b_sj)| new_min_sj > b_sj)
                {
                    best = Some((pos_cands, new_min_sj));
                }
            }

            if let Some((pos_cands, _)) = best {
                self.replace_interior_cavity(&star, &pos_cands, is_interior)?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn rebuild_boundary_maps(
        &self,
        boundary_face_map: &mut BTreeMap<[usize; 3], usize>,
        mut locked_faces: Option<&mut BTreeSet<[usize; 3]>>,
        surf_edges: &mut BTreeSet<(usize, usize)>,
    ) {
        boundary_face_map.clear();
        if let Some(ref mut locked) = locked_faces {
            locked.clear();
        }
        surf_edges.clear();
        for (si, &(tri, _)) in self.surf_tris.iter().enumerate() {
            let fk = sorted_tri_key(tri[0], tri[1], tri[2]);
            boundary_face_map.insert(fk, si);
            if let Some(ref mut locked) = locked_faces {
                locked.insert(fk);
            }
            for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                surf_edges.insert(sorted_edge_key(a, b));
            }
        }
    }

    fn replace_interior_cavity(
        &mut self,
        removed: &[usize],
        pos_cands: &[[usize; 4]],
        is_interior: &mut Vec<bool>,
    ) -> Result<(), SimError> {
        let created = self.replace_cavity(removed, pos_cands)?;
        if is_interior.len() < self.tets.len() {
            is_interior.resize(self.tets.len(), false);
        }
        for &ot in removed {
            is_interior[ot] = false;
        }
        for &nt in &created {
            is_interior[nt] = true;
        }
        Ok(())
    }

    fn extract_interior_mesh(mut self) -> Result<InteriorTetMeshData, SimError> {
        let is_interior = self.classify_interior_tets();
        let mut kept_tets: Vec<[usize; 4]> = Vec::new();

        for (ti, &inside) in is_interior.iter().enumerate() {
            if inside
                && self.is_valid_mesh_tet(ti)
                && let Some(pos) = make_positive_tet(&self.pts, self.tets[ti].v)?
            {
                kept_tets.push(pos);
            }
        }

        // Compact unused points and super-vertices cleanly.
        let mut old_to_new: BTreeMap<usize, usize> = BTreeMap::new();
        let mut compact_nodes = Vec::new();
        let mut map_idx = |old: usize, pts: &[[f64; 3]]| -> usize {
            if let Some(&new_id) = old_to_new.get(&old) {
                return new_id;
            }
            let new_id = compact_nodes.len();
            compact_nodes.push(pts[old]);
            old_to_new.insert(old, new_id);
            new_id
        };

        let mut compact_tets = Vec::with_capacity(kept_tets.len());
        for t in kept_tets {
            compact_tets.push([
                map_idx(t[0], &self.pts),
                map_idx(t[1], &self.pts),
                map_idx(t[2], &self.pts),
                map_idx(t[3], &self.pts),
            ]);
        }
        self.pts.clear();

        let mut compact_surf = Vec::with_capacity(self.surf_tris.len());
        for (tri, fid) in self.surf_tris {
            if let (Some(&n0), Some(&n1), Some(&n2)) = (
                old_to_new.get(&tri[0]),
                old_to_new.get(&tri[1]),
                old_to_new.get(&tri[2]),
            ) {
                compact_surf.push(([n0, n1, n2], fid));
            }
        }

        Ok((compact_nodes, compact_tets, compact_surf))
    }
}

struct CollinearCapSeed {
    ti: usize,
    si1: usize,
    si2: usize,
    fid: FaceId,
    m: usize,
    x: usize,
    b: usize,
    d: usize,
    k_degen: usize,
    good_t1: [usize; 3],
    u_old1: [f64; 3],
    u_good1: [f64; 3],
}

fn unit_tri_normal(pts: &[[f64; 3]], tri: [usize; 3]) -> Option<[f64; 3]> {
    let n = cross3(
        sub3(pts[tri[1]], pts[tri[0]]),
        sub3(pts[tri[2]], pts[tri[0]]),
    );
    let len = norm3(n);
    if !len.is_finite() || len <= 1e-15 {
        return None;
    }
    Some(scale3(n, len.recip()))
}

#[inline]
fn tet_sj_for_verts(pts: &[[f64; 3]], v: [usize; 4]) -> f64 {
    tet_min_scaled_jacobian([pts[v[0]], pts[v[1]], pts[v[2]], pts[v[3]]])
}

fn is_sliver_verts(pts: &[[f64; 3]], v: [usize; 4]) -> bool {
    const SLIVER_SJ_THRESH: f64 = 1e-4;
    const SLIVER_DET_RATIO_THRESH: f64 = 1e-6;
    let c = [pts[v[0]], pts[v[1]], pts[v[2]], pts[v[3]]];
    let det4 = tet_det4(c[0], c[1], c[2], c[3]);
    if !det4.is_finite() || det4 <= 0.0 {
        return true;
    }
    let sj = tet_min_scaled_jacobian(c);
    if !sj.is_finite() || sj < SLIVER_SJ_THRESH {
        return true;
    }
    let mut max_e_sq = 0.0_f64;
    for i in 0..4 {
        for j in (i + 1)..4 {
            max_e_sq = max_e_sq.max(norm_sq3(sub3(c[j], c[i])));
        }
    }
    let max_e = max_e_sq.sqrt();
    if max_e <= 1e-15 {
        return true;
    }
    det4 / (max_e * max_e * max_e) < SLIVER_DET_RATIO_THRESH
}

type ImprovedFlipTets<const N: usize> = ([[usize; 4]; N], f64);

fn flip_improves_min_sj<const N: usize>(
    pts: &[[f64; 3]],
    old_min_sj: f64,
    cands: [[usize; 4]; N],
) -> Result<Option<ImprovedFlipTets<N>>, SimError> {
    let mut out = [[0usize; 4]; N];
    let mut new_min_sj = f64::INFINITY;
    for (slot, cand) in out.iter_mut().zip(cands) {
        let Some(pos_v) = make_positive_tet(pts, cand)? else {
            return Ok(None);
        };
        let det4 = tet_det4(pts[pos_v[0]], pts[pos_v[1]], pts[pos_v[2]], pts[pos_v[3]]);
        if !det4.is_finite() || det4 <= 0.0 {
            return Ok(None);
        }
        let sj = tet_sj_for_verts(pts, pos_v);
        if !sj.is_finite() {
            return Ok(None);
        }
        new_min_sj = new_min_sj.min(sj);
        *slot = pos_v;
    }
    let threshold = if old_min_sj > 0.0 {
        old_min_sj * 1.05 + 1e-9
    } else {
        1e-9
    };
    if new_min_sj > threshold {
        Ok(Some((out, new_min_sj)))
    } else {
        Ok(None)
    }
}

fn valid_44_diagonal_cands(
    pts: &[[f64; 3]],
    u: usize,
    v: usize,
    ring: [usize; 4],
) -> Result<Option<[[usize; 4]; 4]>, SimError> {
    let [r0, r1, r2, r3] = ring;
    let o_12_u = fea_orient(pts[r0], pts[r1], pts[r2], pts[u])?;
    let o_12_v = fea_orient(pts[r0], pts[r1], pts[r2], pts[v])?;
    let o_23_u = fea_orient(pts[r0], pts[r2], pts[r3], pts[u])?;
    let o_23_v = fea_orient(pts[r0], pts[r2], pts[r3], pts[v])?;
    if o_12_u == Orientation::Zero
        || o_12_v == Orientation::Zero
        || o_12_u == o_12_v
        || o_23_u != o_12_u
        || o_23_v != o_12_v
    {
        return Ok(None);
    }
    let o_u_1 = fea_orient(pts[r0], pts[r2], pts[u], pts[r1])?;
    let o_u_3 = fea_orient(pts[r0], pts[r2], pts[u], pts[r3])?;
    let o_v_1 = fea_orient(pts[r0], pts[r2], pts[v], pts[r1])?;
    let o_v_3 = fea_orient(pts[r0], pts[r2], pts[v], pts[r3])?;
    if o_u_1 == Orientation::Zero
        || o_u_3 == Orientation::Zero
        || o_u_1 == o_u_3
        || o_v_1 == Orientation::Zero
        || o_v_3 == Orientation::Zero
        || o_v_1 == o_v_3
    {
        return Ok(None);
    }
    Ok(Some([
        [r0, r2, r1, u],
        [r0, r2, r1, v],
        [r0, r2, r3, u],
        [r0, r2, r3, v],
    ]))
}

fn tet_opposite_face_oriented(v: [usize; 4], k: usize) -> [usize; 3] {
    match k {
        0 => [v[1], v[2], v[3]],
        1 => [v[0], v[3], v[2]],
        2 => [v[0], v[1], v[3]],
        _ => [v[0], v[2], v[1]],
    }
}

fn tet_opposite_face_key(v: [usize; 4], k: usize) -> [usize; 3] {
    let f = tet_opposite_face_oriented(v, k);
    sorted_tri_key(f[0], f[1], f[2])
}

fn positive_flip_tets<const N: usize>(
    pts: &[[f64; 3]],
    cands: [[usize; 4]; N],
) -> Result<Option<[[usize; 4]; N]>, SimError> {
    const MIN_FLIP_TET_DET4: f64 = 1e-10;
    let mut out = [[0usize; 4]; N];
    for (slot, cand) in out.iter_mut().zip(cands) {
        let Some(pos_v) = make_positive_tet(pts, cand)? else {
            return Ok(None);
        };
        let det4 = tet_det4(pts[pos_v[0]], pts[pos_v[1]], pts[pos_v[2]], pts[pos_v[3]]);
        if !det4.is_finite() || det4 <= MIN_FLIP_TET_DET4 {
            return Ok(None);
        }
        *slot = pos_v;
    }
    Ok(Some(out))
}

fn directed_edge_and_opp(tri: [usize; 3], a: usize, b: usize) -> Option<(usize, usize, usize)> {
    for i in 0..3 {
        let u = tri[i];
        let v = tri[(i + 1) % 3];
        let w = tri[(i + 2) % 3];
        if sorted_edge_key(u, v) == sorted_edge_key(a, b) {
            return Some((u, v, w));
        }
    }
    None
}

fn push_quad_split(
    pts: &[[f64; 3]],
    out: &mut Vec<([usize; 3], FaceId)>,
    tri: [usize; 3],
    mab: usize,
    mca: usize,
    fid: FaceId,
) {
    let [a, b, c] = tri;
    out.push(([a, mab, mca], fid));
    let d1_sq = norm_sq3(sub3(pts[c], pts[mab]));
    let d2_sq = norm_sq3(sub3(pts[mca], pts[b]));
    if d1_sq <= d2_sq {
        out.push(([mab, b, c], fid));
        out.push(([mab, c, mca], fid));
    } else {
        out.push(([mab, b, mca], fid));
        out.push(([b, c, mca], fid));
    }
}

fn tri_edges_by_desc_len_sq(pts: &[[f64; 3]], tri: [usize; 3]) -> [(usize, usize, f64); 3] {
    let mut edges = [
        (tri[0], tri[1], 0.0),
        (tri[1], tri[2], 0.0),
        (tri[2], tri[0], 0.0),
    ];
    for slot in &mut edges {
        let (u, v) = sorted_edge_key(slot.0, slot.1);
        slot.0 = u;
        slot.1 = v;
        slot.2 = norm_sq3(sub3(pts[v], pts[u]));
    }
    edges.sort_by(|lhs, rhs| {
        rhs.2
            .total_cmp(&lhs.2)
            .then_with(|| lhs.0.cmp(&rhs.0))
            .then_with(|| lhs.1.cmp(&rhs.1))
    });
    edges
}

fn trace_missing_tri(
    pts: &[[f64; 3]],
    surf_tri: ([usize; 3], FaceId),
    tet_edges: &BTreeSet<(usize, usize)>,
    pierce: Option<[f64; 3]>,
    insert_ok: bool,
    note: &str,
) {
    let (tri, fid) = surf_tri;
    let len0 = norm3(sub3(pts[tri[1]], pts[tri[0]]));
    let len1 = norm3(sub3(pts[tri[2]], pts[tri[1]]));
    let len2 = norm3(sub3(pts[tri[0]], pts[tri[2]]));
    let edges_in_tets = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])]
        .iter()
        .filter(|&&(u, v)| tet_edges.contains(&sorted_edge_key(u, v)))
        .count();
    let pierce_tag = if pierce.is_some() { "Some" } else { "None" };
    eprintln!(
        "[mesher] missing tri={tri:?} fid={fid:?} lens=[{len0:.4},{len1:.4},{len2:.4}] \
         edges_in_tets={edges_in_tets}/3 pierce={pierce_tag} insert_ok={insert_ok} ({note})"
    );
}

fn interior_point_in_tri(
    p: [f64; 3],
    pa: [f64; 3],
    pb: [f64; 3],
    pc: [f64; 3],
    n: [f64; 3],
    n_sq: f64,
) -> bool {
    if norm3(sub3(p, pa)) <= 1e-4 || norm3(sub3(p, pb)) <= 1e-4 || norm3(sub3(p, pc)) <= 1e-4 {
        return false;
    }
    let wc = dot3(cross3(sub3(pb, pa), sub3(p, pa)), n) / n_sq;
    let wa = dot3(cross3(sub3(pc, pb), sub3(p, pb)), n) / n_sq;
    let wb = dot3(cross3(sub3(pa, pc), sub3(p, pc)), n) / n_sq;
    wa > 1e-5 && wb > 1e-5 && wc > 1e-5
}

fn clip_coplanar_segment_to_tri(
    pu: [f64; 3],
    pv: [f64; 3],
    pa: [f64; 3],
    pb: [f64; 3],
    pc: [f64; 3],
    n: [f64; 3],
) -> Option<[f64; 3]> {
    let n_sq = norm_sq3(n);
    if !n_sq.is_finite() || n_sq <= 1e-24 {
        return None;
    }
    let mut t_lo = 0.0_f64;
    let mut t_hi = 1.0_f64;
    for (v0, v1) in [(pa, pb), (pb, pc), (pc, pa)] {
        let edge = sub3(v1, v0);
        let alpha = dot3(cross3(edge, sub3(pu, v0)), n);
        let beta = dot3(cross3(edge, sub3(pv, v0)), n);
        if alpha <= 0.0 && beta <= 0.0 {
            return None;
        }
        let d = beta - alpha;
        if d > 0.0 && alpha < 0.0 {
            t_lo = t_lo.max(-alpha / d);
        } else if d < 0.0 && beta < 0.0 {
            t_hi = t_hi.min(-alpha / d);
        }
        if t_hi <= t_lo + 1e-4 {
            return None;
        }
    }
    let t_mid = 0.5 * (t_lo + t_hi);
    if !t_mid.is_finite() || t_mid <= 1e-4 || t_mid >= 1.0 - 1e-4 {
        return None;
    }
    let p_hit = add3(pu, scale3(sub3(pv, pu), t_mid));
    interior_point_in_tri(p_hit, pa, pb, pc, n, n_sq).then_some(p_hit)
}

#[inline]
fn edge_overlaps_aabb(pu: [f64; 3], pv: [f64; 3], bmin: [f64; 3], bmax: [f64; 3]) -> bool {
    for d in 0..3 {
        let emin = pu[d].min(pv[d]);
        let emax = pu[d].max(pv[d]);
        if emax < bmin[d] || emin > bmax[d] {
            return false;
        }
    }
    true
}

fn tri_padded_aabb(pa: [f64; 3], pb: [f64; 3], pc: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let tmin = [
        pa[0].min(pb[0]).min(pc[0]),
        pa[1].min(pb[1]).min(pc[1]),
        pa[2].min(pb[2]).min(pc[2]),
    ];
    let tmax = [
        pa[0].max(pb[0]).max(pc[0]),
        pa[1].max(pb[1]).max(pc[1]),
        pa[2].max(pb[2]).max(pc[2]),
    ];
    let span = (tmax[0] - tmin[0])
        .max(tmax[1] - tmin[1])
        .max(tmax[2] - tmin[2])
        .max(1.0);
    let pad = 1e-6 * span;
    (
        [tmin[0] - pad, tmin[1] - pad, tmin[2] - pad],
        [tmax[0] + pad, tmax[1] + pad, tmax[2] + pad],
    )
}

fn segment_crosses_triangle(
    u: [f64; 3],
    v: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> Result<bool, SimError> {
    let ou = fea_orient(a, b, c, u)?;
    let ov = fea_orient(a, b, c, v)?;
    if ou == Orientation::Zero || ov == Orientation::Zero || ou == ov {
        return Ok(false);
    }
    let o1 = fea_orient(a, b, u, v)?;
    let o2 = fea_orient(b, c, u, v)?;
    let o3 = fea_orient(c, a, u, v)?;
    Ok(o1 == o2 && o2 == o3 && o1 != Orientation::Zero)
}

/// Returns `true` when boundary face recovery is genuinely diverging.
///
/// Conforming edge splits on a small local cluster (`<= 32` missing faces)
/// legitimately increase `cur_missing` across several consecutive rounds when
/// splitting shared edges with already-recovered neighbors. True blow-up grows
/// unboundedly past 32 unrecovered faces across many consecutive growth rounds;
/// `max_rounds` and `max_pts` still bound termination in all cases.
fn should_abort_face_recovery_divergence(growing_split_rounds: usize, cur_missing: usize) -> bool {
    growing_split_rounds >= 8 && cur_missing > 32
}

fn is_face_locked(
    fk: [usize; 3],
    locked_faces: Option<&BTreeSet<[usize; 3]>>,
    exempt_edge: Option<(usize, usize)>,
) -> bool {
    let Some(lf) = locked_faces else {
        return false;
    };
    if !lf.contains(&fk) {
        return false;
    }
    if let Some((u, v)) = exempt_edge
        && fk.contains(&u)
        && fk.contains(&v)
    {
        return false;
    }
    true
}

fn is_obtuse_tri_edges(edges: [(usize, usize, f64); 3]) -> bool {
    edges[0].2 > edges[1].2 + edges[2].2
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::{is_face_locked, is_obtuse_tri_edges, should_abort_face_recovery_divergence};

    #[test]
    fn face_recovery_divergence_guard_allows_small_clusters_and_aborts_blowup() {
        assert!(!should_abort_face_recovery_divergence(3, 8));
        assert!(!should_abort_face_recovery_divergence(8, 8));
        assert!(!should_abort_face_recovery_divergence(16, 8));
        assert!(!should_abort_face_recovery_divergence(8, 32));
        assert!(!should_abort_face_recovery_divergence(16, 32));

        assert!(!should_abort_face_recovery_divergence(3, 33));
        assert!(!should_abort_face_recovery_divergence(7, 33));
        assert!(!should_abort_face_recovery_divergence(7, 100));

        assert!(should_abort_face_recovery_divergence(8, 33));
        assert!(should_abort_face_recovery_divergence(8, 100));
        assert!(should_abort_face_recovery_divergence(12, 64));
    }

    #[test]
    fn obtuse_tri_edges_and_exempt_edge_lock_predicates() {
        // Obtuse sliver triangle (edge lengths ~0.7218, 0.3816, 0.3545): a^2 > b^2 + c^2
        let obtuse = [
            (0, 1, 0.7218_f64.powi(2)),
            (1, 2, 0.3816_f64.powi(2)),
            (0, 2, 0.3545_f64.powi(2)),
        ];
        assert!(is_obtuse_tri_edges(obtuse));

        // Right triangle (3-4-5): a^2 == b^2 + c^2
        let right = [(0, 1, 25.0), (1, 2, 16.0), (0, 2, 9.0)];
        assert!(!is_obtuse_tri_edges(right));

        // Acute equilateral triangle: a^2 < b^2 + c^2
        let acute = [(0, 1, 1.0), (1, 2, 1.0), (0, 2, 1.0)];
        assert!(!is_obtuse_tri_edges(acute));

        let mut locked = BTreeSet::new();
        locked.insert([1, 2, 3]);
        locked.insert([1, 2, 4]);
        locked.insert([1, 3, 5]);
        locked.insert([2, 4, 6]);

        // Without exemption, all faces in `locked` are locked; unlisted faces are not.
        assert!(is_face_locked([1, 2, 3], Some(&locked), None));
        assert!(!is_face_locked([7, 8, 9], Some(&locked), None));
        assert!(!is_face_locked([1, 2, 3], None, Some((1, 2))));

        // Exempting edge (1, 2) unlocks only faces containing both 1 and 2.
        assert!(!is_face_locked([1, 2, 3], Some(&locked), Some((1, 2))));
        assert!(!is_face_locked([1, 2, 4], Some(&locked), Some((1, 2))));
        assert!(is_face_locked([1, 3, 5], Some(&locked), Some((1, 2))));
        assert!(is_face_locked([2, 4, 6], Some(&locked), Some((1, 2))));
    }
}
