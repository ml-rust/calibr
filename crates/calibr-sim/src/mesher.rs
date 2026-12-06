//! Watertight Tet4/Tet10 meshing, mesh quality checks, and automated FEA defeaturing.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use cadr::brep::{
    BrepError, BrepModel, Curve, FaceId, SolidId, Surface, TessellationConfig, TessellationLod,
    tessellate_solid,
};
use cadr::predicates::{Orientation, incircle, insphere, orient2d, orient3d, orient3d_exact_sign};
use calibr_model::{
    ConfigId, CstDocument, CstPatch, Dimension, FamilyTable, FeatureId, PatchOp, Quantity, Unit,
    to_unit,
};
use serde::{Deserialize, Serialize};

use crate::error::{
    SimError, add3, cross3, dot3, invert_jac_3x3_t, norm3, point_triangle_dist_sq, scale3,
    solid_angle_winding, sub3,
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

    // Refine large planar face interior triangles before 3D tetrahedralization.
    refine_planar_surface_triangles(model, &mut pts, &mut surf_tris, target_edge_mm)?;

    let interior_pts = generate_interior_points(&pts, &surf_tris, target_edge_mm);
    let mut del = Delaunay3d::new(pts.clone(), &surf_tris)?;
    for v in 0..pts.len() {
        del.insert_point(v)?;
    }

    let interior_indices = del.append_points(&interior_pts);
    for v in interior_indices {
        del.insert_point(v)?;
    }

    // Recover sharp B-Rep ridges and all boundary edges/faces as actual tetrahedral entities.
    del.recover_boundary_edges(32)?;
    del.recover_boundary_faces(64)?;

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
    let mut jac = [[0.0_f64; 3]; 3];
    for (node, dnr) in coords.iter().zip(dn_ref.iter()) {
        for phys in 0..3 {
            for ref_k in 0..3 {
                jac[phys][ref_k] += node[phys] * dnr[ref_k];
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
                    let mid = [
                        0.5 * (pa[0] + pb[0]),
                        0.5 * (pa[1] + pb[1]),
                        0.5 * (pa[2] + pb[2]),
                    ];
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
                            let c_pt = [
                                (p0[0] + p1[0] + p2[0]) / 3.0,
                                (p0[1] + p1[1] + p2[1]) / 3.0,
                                (p0[2] + p1[2] + p2[2]) / 3.0,
                            ];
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

fn lawson_flip_planar(
    pts: &[[f64; 3]],
    tris: &mut [[usize; 3]],
    proj_2d: impl Fn([f64; 3]) -> [f64; 2],
) -> Result<(), SimError> {
    let uv: Vec<[f64; 2]> = pts.iter().map(|&p| proj_2d(p)).collect();
    let max_iters = (tris.len() * 8).max(16);
    for _ in 0..max_iters {
        let mut flipped = false;
        let mut edge_map: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for (ti, tri) in tris.iter().enumerate() {
            for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                edge_map.entry(sorted_edge_key(a, b)).or_default().push(ti);
            }
        }

        for ((a, b), inc) in edge_map {
            if inc.len() != 2 {
                continue;
            }
            let (t0, t1) = (inc[0], inc[1]);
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
                flipped = true;
                break;
            }
        }
        if !flipped {
            break;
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

    let min_clearance_sq = (0.32 * target_edge_mm) * (0.32 * target_edge_mm);
    let tri_boxes: Vec<([f64; 3], [f64; 3])> = surf_tris
        .iter()
        .map(|&(tri, _)| {
            let mut tmin = [f64::INFINITY; 3];
            let mut tmax = [f64::NEG_INFINITY; 3];
            for &vi in &tri {
                let p = pts[vi];
                for d in 0..3 {
                    tmin[d] = tmin[d].min(p[d]);
                    tmax[d] = tmax[d].max(p[d]);
                }
            }
            (tmin, tmax)
        })
        .collect();

    let pad = 0.35 * target_edge_mm;
    let mut interior = Vec::new();
    for iz in 1..nz {
        let z = bmin[2] + dz * (iz as f64) / (nz as f64);
        for iy in 1..ny {
            let y = bmin[1] + dy * (iy as f64) / (ny as f64);
            for ix in 1..nx {
                let x = bmin[0] + dx * (ix as f64) / (nx as f64);
                let p = [x, y, z];

                let mut too_close = false;
                for ((tri, _), (tmin, tmax)) in surf_tris.iter().zip(tri_boxes.iter()) {
                    if p[0] < tmin[0] - pad
                        || p[0] > tmax[0] + pad
                        || p[1] < tmin[1] - pad
                        || p[1] > tmax[1] + pad
                        || p[2] < tmin[2] - pad
                        || p[2] > tmax[2] + pad
                    {
                        continue;
                    }
                    let d2 = point_triangle_dist_sq(p, pts[tri[0]], pts[tri[1]], pts[tri[2]]);
                    if d2 < min_clearance_sq {
                        too_close = true;
                        break;
                    }
                }
                if !too_close && winding_number(p, pts, surf_tris) > 0.5 {
                    interior.push(p);
                }
            }
        }
    }
    interior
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

        Ok(Self {
            pts,
            surf_tris: surf_tris.to_vec(),
            tets: vec![TetCell {
                v: root_v,
                nbr: [None; 4],
                alive: true,
            }],
            super_start,
            hint_tet: 0,
            visit_marks: vec![0],
            stamp: 1,
        })
    }

    fn append_points(&mut self, extra: &[[f64; 3]]) -> Vec<usize> {
        let start = self.pts.len();
        self.pts.extend_from_slice(extra);
        (start..self.pts.len()).collect()
    }

    fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1).max(1);
        if self.visit_marks.len() < self.tets.len() {
            self.visit_marks.resize(self.tets.len(), 0);
        }
        self.stamp
    }

    fn alloc_tet(&mut self, v: [usize; 4]) -> usize {
        let idx = self.tets.len();
        self.tets.push(TetCell {
            v,
            nbr: [None; 4],
            alive: true,
        });
        self.visit_marks.push(0);
        self.hint_tet = idx;
        idx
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

    fn locate_point(
        &mut self,
        p_idx: usize,
    ) -> Result<Option<(usize, [Orientation; 4])>, SimError> {
        let stamp = self.next_stamp();
        let mut cur = if self.hint_tet < self.tets.len() && self.tets[self.hint_tet].alive {
            self.hint_tet
        } else {
            self.tets.iter().position(|t| t.alive).ok_or_else(|| {
                SimError::MeshQuality("no alive tetrahedron during walk".to_string())
            })?
        };

        for _ in 0..=self.tets.len() {
            self.visit_marks[cur] = stamp;
            let o = self.orient_against_tet(cur, p_idx)?;
            if o.contains(&Orientation::Negative) {
                if let Some(next) = o
                    .iter()
                    .enumerate()
                    .filter(|&(_, &ori)| ori == Orientation::Negative)
                    .find_map(|(k, _)| {
                        self.tets[cur].nbr[k]
                            .filter(|&nb| self.tets[nb].alive && self.visit_marks[nb] != stamp)
                    })
                {
                    cur = next;
                    continue;
                }
                break;
            }
            self.hint_tet = cur;
            return Ok(Some((cur, o)));
        }

        for idx in 0..self.tets.len() {
            if !self.tets[idx].alive {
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

    fn insert_point(&mut self, p_idx: usize) -> Result<(), SimError> {
        self.insert_point_with_lock(p_idx, None)
    }

    fn insert_point_with_lock(
        &mut self,
        p_idx: usize,
        locked_faces: Option<&BTreeSet<[usize; 3]>>,
    ) -> Result<(), SimError> {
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
                if locked_faces.is_some_and(|lf| lf.contains(&fk)) {
                    return Ok(());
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
                    return Ok(());
                };
                let star = self.collect_edge_star(t0, va, vb);
                if self.star_deletes_locked_face(&star, va, vb, locked_faces) {
                    return Ok(());
                }
                seed_set.extend(star);
            }
            _ => {
                // Point coincides with existing vertex.
                return Ok(());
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
                if locked_faces.is_some_and(|lf| lf.contains(&fk)) {
                    continue;
                }
                let vn = self.tets[nb].v;
                // Do not allow cavity to wrap around and enclose both sides of any locked face.
                let crosses_locked = locked_faces.is_some_and(|lf| {
                    (0..4).any(|nk| {
                        let f_nb = tet_opposite_face_key(vn, nk);
                        lf.contains(&f_nb)
                            && self.tets[nb].nbr[nk].is_some_and(|other| cavity.contains(&other))
                    })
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
                        if locked_faces.is_none_or(|lf| !lf.contains(&fk)) {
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
        let created = self.replace_cavity(&cavity_vec, &candidates)?;
        if created.len() != candidates.len() {
            return Err(SimError::MeshQuality(format!(
                "Delaunay cavity replacement dropped degenerate tetrahedron at vertex {p_idx}"
            )));
        }
        Ok(())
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
            self.tets[ct].alive = false;
        }

        let mut created = Vec::with_capacity(raw_candidates.len());
        for &cand in raw_candidates {
            if let Some(pos_v) = make_positive_tet(&self.pts, cand)? {
                created.push(self.alloc_tet(pos_v));
            }
        }

        // Wire internal faces among created tets and boundary faces to surviving outer neighbors.
        let mut face_registry: BTreeMap<[usize; 3], (usize, usize)> = BTreeMap::new();
        for (fk, nb_tet, nb_k) in outer_faces {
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

        Ok(created)
    }

    fn star_deletes_locked_face(
        &self,
        star: &[usize],
        eu: usize,
        ev: usize,
        locked_faces: Option<&BTreeSet<[usize; 3]>>,
    ) -> bool {
        let Some(lf) = locked_faces else {
            return false;
        };
        star.iter().any(|&st| {
            let v = self.tets[st].v;
            (0..4)
                .any(|sk| v[sk] != eu && v[sk] != ev && lf.contains(&tet_opposite_face_key(v, sk)))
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
        for t0 in 0..self.tets.len() {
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
            if segment_crosses_triangle(pa, pb, self.pts[p], self.pts[q], self.pts[r])? {
                let cands = [[a, b, p, q], [a, b, q, r], [a, b, r, p]];
                let mut valid = true;
                for &cand in &cands {
                    if make_positive_tet(&self.pts, cand)?.is_none() {
                        valid = false;
                        break;
                    }
                }
                if valid {
                    let _created = self.replace_cavity(&[t0, t1], &cands)?;
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    fn recover_boundary_edges(&mut self, max_rounds: usize) -> Result<(), SimError> {
        let mut locked_ridges = BTreeSet::new();
        for _round in 0..max_rounds {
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
                return Ok(());
            }

            // Constrained 2-3 flip recovery for sharp B-Rep ridges before Steiner midpoint splitting.
            let mut recovered_ridge_by_flip = false;
            for &(a, b) in &missing_ridges {
                if self.try_recover_edge_by_23_flip(a, b, &locked_ridges)? {
                    locked_ridges.insert((a, b));
                    recovered_ridge_by_flip = true;
                }
            }
            if recovered_ridge_by_flip {
                continue;
            }

            let to_split = if !missing_ridges.is_empty() {
                missing_ridges
            } else {
                missing_other
            };
            for (a, b) in to_split {
                let pa = self.pts[a];
                let pb = self.pts[b];
                let mid = [
                    0.5 * (pa[0] + pb[0]),
                    0.5 * (pa[1] + pb[1]),
                    0.5 * (pa[2] + pb[2]),
                ];
                let m_idx = self.pts.len();
                self.pts.push(mid);
                self.split_surface_edge(a, b, m_idx);
                self.insert_point(m_idx)?;
            }
        }
        Ok(())
    }

    fn split_surface_edge(&mut self, a: usize, b: usize, m_idx: usize) {
        let mut next_tris = Vec::with_capacity(self.surf_tris.len() + 2);
        for &(tri, fid) in &self.surf_tris {
            if let Some(split_pair) = split_tri_edge(tri, a, b, m_idx) {
                next_tris.push((split_pair[0], fid));
                next_tris.push((split_pair[1], fid));
            } else {
                next_tris.push((tri, fid));
            }
        }
        self.surf_tris = next_tris;
    }

    fn recover_boundary_faces(&mut self, max_rounds: usize) -> Result<(), SimError> {
        let mut locked_edges_faces = BTreeSet::new();
        let mut seen_flip_states: BTreeSet<Vec<[usize; 3]>> = BTreeSet::new();
        let rounds = max_rounds.min(64);
        for _round in 0..rounds {
            let tet_faces = self.existing_faces();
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
                return Ok(());
            }
            missing_keys.sort_unstable();

            // Adaptive 3-2 flip recovery with cycle detection: if the exact missing-face state
            // repeats after flipping, skip flipping to break the cycle via conforming centroid split.
            if seen_flip_states.insert(missing_keys) {
                let mut recovered_by_flip = false;
                for &mi in &missing_indices {
                    let tri = self.surf_tris[mi].0;
                    if self.try_recover_face_by_32_flip(tri, &locked_edges_faces)? {
                        recovered_by_flip = true;
                    }
                }
                if recovered_by_flip {
                    continue;
                }
            }

            // Conforming midpoint/centroid split on still-missing boundary faces.
            let mut new_surf = Vec::with_capacity(self.surf_tris.len() + missing_indices.len() * 2);
            let missing_set: BTreeSet<usize> = missing_indices.iter().copied().collect();
            let mut to_insert = Vec::new();

            for (idx, &(tri, fid)) in self.surf_tris.iter().enumerate() {
                if !missing_set.contains(&idx) {
                    new_surf.push((tri, fid));
                    continue;
                }
                let pa = self.pts[tri[0]];
                let pb = self.pts[tri[1]];
                let pc = self.pts[tri[2]];
                let centroid = [
                    (pa[0] + pb[0] + pc[0]) / 3.0,
                    (pa[1] + pb[1] + pc[1]) / 3.0,
                    (pa[2] + pb[2] + pc[2]) / 3.0,
                ];
                let c_idx = self.pts.len();
                self.pts.push(centroid);
                to_insert.push(c_idx);
                new_surf.push(([tri[0], tri[1], c_idx], fid));
                new_surf.push(([tri[1], tri[2], c_idx], fid));
                new_surf.push(([tri[2], tri[0], c_idx], fid));
            }
            self.surf_tris = new_surf;
            for p_idx in to_insert {
                self.insert_point_with_lock(p_idx, Some(&locked_edges_faces))?;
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
        Ok(())
    }

    fn try_recover_face_by_32_flip(
        &mut self,
        tri: [usize; 3],
        locked_faces: &BTreeSet<[usize; 3]>,
    ) -> Result<bool, SimError> {
        let [a, b, c] = tri;
        let tri_set = [a, b, c];
        let mut crossing_edges: Vec<(usize, usize)> = Vec::new();
        for t in &self.tets {
            if !t.alive {
                continue;
            }
            if tri_set.iter().any(|x| t.v.contains(x)) {
                continue;
            }
            for i in 0..4 {
                for j in (i + 1)..4 {
                    let (u, v) = (t.v[i], t.v[j]);
                    if segment_crosses_triangle(
                        self.pts[u],
                        self.pts[v],
                        self.pts[a],
                        self.pts[b],
                        self.pts[c],
                    )? {
                        crossing_edges.push(sorted_edge_key(u, v));
                    }
                }
            }
        }
        for (u, v) in crossing_edges {
            if let Some(seed) = self
                .tets
                .iter()
                .position(|t| t.alive && t.v.contains(&u) && t.v.contains(&v))
            {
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
                        let o_u =
                            fea_orient(self.pts[o0], self.pts[o1], self.pts[o2], self.pts[u])?;
                        let o_v =
                            fea_orient(self.pts[o0], self.pts[o1], self.pts[o2], self.pts[v])?;
                        if o_u != Orientation::Zero && o_v != Orientation::Zero && o_u != o_v {
                            let _created =
                                self.replace_cavity(&star, &[[o0, o1, o2, u], [o0, o1, o2, v]])?;
                            return Ok(true);
                        }
                    }
                }
            }
        }
        Ok(false)
    }

    fn extract_interior_mesh(mut self) -> Result<InteriorTetMeshData, SimError> {
        let boundary_keys: BTreeSet<[usize; 3]> = self
            .surf_tris
            .iter()
            .map(|&(t, _)| sorted_tri_key(t[0], t[1], t[2]))
            .collect();

        let n_tets = self.tets.len();
        let mut visited = vec![false; n_tets];
        let mut kept_tets: Vec<[usize; 4]> = Vec::new();

        for start in 0..n_tets {
            if visited[start]
                || !self.tets[start].alive
                || self.tets[start]
                    .v
                    .iter()
                    .any(|&vi| vi >= self.super_start && vi < self.super_start + 4)
            {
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
                        && self.tets[nb].alive
                        && !self.tets[nb]
                            .v
                            .iter()
                            .any(|&vi| vi >= self.super_start && vi < self.super_start + 4)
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
                let v = self.tets[ti].v;
                let sj = tet_min_scaled_jacobian([
                    self.pts[v[0]],
                    self.pts[v[1]],
                    self.pts[v[2]],
                    self.pts[v[3]],
                ]);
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
                    if let Some(pos) = make_positive_tet(&self.pts, self.tets[ti].v)? {
                        kept_tets.push(pos);
                    }
                }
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

fn split_tri_edge(tri: [usize; 3], a: usize, b: usize, mid: usize) -> Option<[[usize; 3]; 2]> {
    for i in 0..3 {
        let u = tri[i];
        let v = tri[(i + 1) % 3];
        let w = tri[(i + 2) % 3];
        if sorted_edge_key(u, v) == sorted_edge_key(a, b) {
            return Some([[u, mid, w], [mid, v, w]]);
        }
    }
    None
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
