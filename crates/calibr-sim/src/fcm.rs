//! Tier 1 real-time immersed Finite Cell Method (FCM) directly over raw B-Rep solids on `numr`.

use std::collections::BTreeSet;

use cadr::brep::{BrepError, BrepModel, SolidId, TessellationLod, tessellate_solid};
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;
use serde::{Deserialize, Serialize};

use crate::error::{
    CsrBuilder, SimError, check_float_dtype, cross3, norm3, solid_angle_winding, sub3,
};
use crate::fea::{
    DirichletBc, IsotropicMaterial, check_boundary_conditions, collect_dirichlet_maps,
    hex8_cartesian_stiffness_subbox, hex8_element_stress, hex8_shape_dref,
    partition_structural_dofs, solve_partitioned_static, von_mises_stress,
};

/// Configuration for the Tier 1 immersed Finite Cell Method solver.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FcmConfig {
    /// Background Cartesian cell count along global `X`.
    pub nx: usize,
    /// Background Cartesian cell count along global `Y`.
    pub ny: usize,
    /// Background Cartesian cell count along global `Z`.
    pub nz: usize,
    /// Fictitious void stiffness stabilization factor `alpha_void` (`0 < alpha_void < 1`, default `1e-6`).
    pub alpha_void: f64,
    /// Adaptive octree quadrature recursion depth for cut cells (`0..=4`).
    pub subcell_depth: u8,
}

impl Default for FcmConfig {
    fn default() -> Self {
        Self {
            nx: 8,
            ny: 4,
            nz: 4,
            alpha_void: 1e-6,
            subcell_depth: 2,
        }
    }
}

/// Boundary condition or external load region applied directly in 3D coordinates to an FCM grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FcmBoundaryCondition {
    /// Fixes displacement components `fix_xyz` to `prescribed_mm` for grid nodes inside an axis-aligned box.
    DirichletBox {
        /// Inclusive minimum `[x, y, z]` corner of selection box in millimeters.
        min_mm: [f64; 3],
        /// Inclusive maximum `[x, y, z]` corner of selection box in millimeters.
        max_mm: [f64; 3],
        /// Restraint flags along `[X, Y, Z]`.
        fix_xyz: [bool; 3],
        /// Prescribed displacement values `[ux, uy, uz]` in millimeters.
        prescribed_mm: [f64; 3],
    },
    /// Distributes a net vector force `total_force_n` equally across active grid nodes in a box.
    ForceBox {
        /// Inclusive minimum `[x, y, z]` corner of load box in millimeters.
        min_mm: [f64; 3],
        /// Inclusive maximum `[x, y, z]` corner of load box in millimeters.
        max_mm: [f64; 3],
        /// Total applied force `[Fx, Fy, Fz]` in Newtons.
        total_force_n: [f64; 3],
    },
    /// Applies a uniform traction vector in MPa (`N/mm^2`) integrated weakly over B-Rep boundary
    /// triangles whose centroids lie inside a box.
    TractionBox {
        /// Inclusive minimum `[x, y, z]` corner of traction box in millimeters.
        min_mm: [f64; 3],
        /// Inclusive maximum `[x, y, z]` corner of traction box in millimeters.
        max_mm: [f64; 3],
        /// Uniform surface traction `[tx, ty, tz]` in MPa (`N/mm^2`).
        traction_mpa: [f64; 3],
    },
}

/// Output of a Tier 1 immersed Finite Cell Method simulation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FcmResult {
    /// Background cell count along `X`.
    pub nx: usize,
    /// Background cell count along `Y`.
    pub ny: usize,
    /// Background cell count along `Z`.
    pub nz: usize,
    /// Number of cells overlapping the solid domain (`Inside` + `Cut`).
    pub active_cells: usize,
    /// Number of cells straddling the B-Rep boundary (`0 < volume_fraction < 1`).
    pub cut_cells: usize,
    /// Maximum Euclidean nodal displacement magnitude across active nodes in millimeters.
    pub max_displacement_mm: f64,
    /// Maximum Von Mises equivalent stress across active cells in MPa.
    pub max_von_mises_mpa: f64,
    /// Nodal displacement vectors `[ux, uy, uz]` in millimeters for all `(nx+1)*(ny+1)*(nz+1)` nodes.
    pub nodal_displacements: Vec<[f64; 3]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CellClass {
    Inside,
    Cut,
    Outside,
}

/// Solves 3D linear elasticity directly on a raw B-Rep `solid` via the immersed Finite Cell
/// Method without defeaturing or generating a body-fitted tetrahedral mesh.
pub fn solve_immersed_fcm<R>(
    model: &BrepModel,
    solid: SolidId,
    material: &IsotropicMaterial,
    bcs: &[FcmBoundaryCondition],
    cfg: &FcmConfig,
    client: &R::Client,
    dtype: DType,
) -> Result<FcmResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_float_dtype::<R>(dtype)?;
    let d_mat = material.elasticity_matrix()?;
    if cfg.nx == 0 || cfg.ny == 0 || cfg.nz == 0 {
        return Err(SimError::InvalidParameter(
            "FcmConfig grid counts (nx, ny, nz) must all be >= 1".to_string(),
        ));
    }
    if !cfg.alpha_void.is_finite() || cfg.alpha_void <= 0.0 || cfg.alpha_void >= 1.0 {
        return Err(SimError::InvalidParameter(format!(
            "FcmConfig alpha_void must lie in (0, 1), got {}",
            cfg.alpha_void
        )));
    }
    if cfg.subcell_depth > 4 {
        return Err(SimError::InvalidParameter(format!(
            "FcmConfig subcell_depth must be <= 4, got {}",
            cfg.subcell_depth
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

    let mass_props = model.mass_properties(solid, 1.0)?;
    let (bmin, bmax) = mass_props.bounding_box;
    let lx = bmax[0] - bmin[0];
    let ly = bmax[1] - bmin[1];
    let lz = bmax[2] - bmin[2];
    if lx <= 0.0 || ly <= 0.0 || lz <= 0.0 {
        return Err(SimError::MeshQuality(
            "B-Rep solid has degenerate bounding box".to_string(),
        ));
    }

    let tess = tessellate_solid(model, solid, TessellationLod::Fine)?;
    let surf_pts = &tess.welded_positions;
    let surf_tris = &tess.welded_triangles;
    if surf_pts.is_empty() || surf_tris.is_empty() {
        return Err(SimError::NonWatertight(
            "solid boundary tessellation is empty".to_string(),
        ));
    }

    let dx = lx / (cfg.nx as f64);
    let dy = ly / (cfg.ny as f64);
    let dz = lz / (cfg.nz as f64);

    let stride_y = cfg.nx + 1;
    let stride_z = (cfg.nx + 1) * (cfg.ny + 1);
    let n_nodes = (cfg.nx + 1) * (cfg.ny + 1) * (cfg.nz + 1);
    let node_id = |ix: usize, iy: usize, iz: usize| -> usize { iz * stride_z + iy * stride_y + ix };

    let mut grid_nodes = Vec::with_capacity(n_nodes);
    for iz in 0..=cfg.nz {
        let z = bmin[2] + (iz as f64) * dz;
        for iy in 0..=cfg.ny {
            let y = bmin[1] + (iy as f64) * dy;
            for ix in 0..=cfg.nx {
                let x = bmin[0] + (ix as f64) * dx;
                grid_nodes.push([x, y, z]);
            }
        }
    }

    let ke_full =
        hex8_cartesian_stiffness_subbox(dx, dy, dz, &d_mat, [-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]);

    let n_cells = cfg.nx * cfg.ny * cfg.nz;
    let n_dof = n_nodes * 3;
    let mut k_builder = CsrBuilder::new(n_dof, n_dof);
    let mut cell_classes = Vec::with_capacity(n_cells);
    let mut cell_conn = Vec::with_capacity(n_cells);
    let mut node_active = vec![false; n_nodes];
    let mut active_cells = 0usize;
    let mut cut_cells = 0usize;

    for iz in 0..cfg.nz {
        let z0 = bmin[2] + (iz as f64) * dz;
        for iy in 0..cfg.ny {
            let y0 = bmin[1] + (iy as f64) * dy;
            for ix in 0..cfg.nx {
                let x0 = bmin[0] + (ix as f64) * dx;
                let conn = [
                    node_id(ix, iy, iz),
                    node_id(ix + 1, iy, iz),
                    node_id(ix + 1, iy + 1, iz),
                    node_id(ix, iy + 1, iz),
                    node_id(ix, iy, iz + 1),
                    node_id(ix + 1, iy, iz + 1),
                    node_id(ix + 1, iy + 1, iz + 1),
                    node_id(ix, iy + 1, iz + 1),
                ];

                let (class, ke_cell) = classify_and_integrate_cell(
                    [x0, y0, z0],
                    [dx, dy, dz],
                    &d_mat,
                    &ke_full,
                    cfg,
                    surf_pts,
                    surf_tris,
                );

                match class {
                    CellClass::Inside => active_cells += 1,
                    CellClass::Cut => {
                        active_cells += 1;
                        cut_cells += 1;
                    }
                    CellClass::Outside => {}
                }
                if class != CellClass::Outside {
                    for &ni in &conn {
                        node_active[ni] = true;
                    }
                }

                scatter_hex8_ke_csr(&conn, &ke_cell, &mut k_builder);
                cell_classes.push(class);
                cell_conn.push(conn);
            }
        }
    }
    let k_global = k_builder.build();

    if active_cells == 0 {
        return Err(SimError::MeshQuality(
            "immersed FCM grid failed to capture any inside or cut cells".to_string(),
        ));
    }

    let box_tol = 1e-6 * dx.min(dy).min(dz).max(1.0);
    let mut dirichlet_bcs = Vec::new();
    let mut f_global = vec![0.0_f64; n_dof];

    for bc in bcs {
        match bc {
            FcmBoundaryCondition::DirichletBox {
                min_mm,
                max_mm,
                fix_xyz,
                prescribed_mm,
            } => {
                let mut matched = BTreeSet::new();
                for (ni, &p) in grid_nodes.iter().enumerate() {
                    if point_in_box(p, *min_mm, *max_mm, box_tol) {
                        matched.insert(ni);
                    }
                }
                dirichlet_bcs.push(DirichletBc {
                    nodes: matched,
                    fix_xyz: *fix_xyz,
                    prescribed_mm: *prescribed_mm,
                });
            }
            FcmBoundaryCondition::ForceBox {
                min_mm,
                max_mm,
                total_force_n,
            } => {
                let mut active_matches: Vec<usize> = grid_nodes
                    .iter()
                    .enumerate()
                    .filter(|&(ni, &p)| {
                        node_active[ni] && point_in_box(p, *min_mm, *max_mm, box_tol)
                    })
                    .map(|(ni, _)| ni)
                    .collect();
                if active_matches.is_empty() {
                    active_matches = grid_nodes
                        .iter()
                        .enumerate()
                        .filter(|&(_, &p)| point_in_box(p, *min_mm, *max_mm, box_tol))
                        .map(|(ni, _)| ni)
                        .collect();
                }
                if active_matches.is_empty() {
                    return Err(SimError::InvalidParameter(
                        "FCM ForceBox matched zero grid nodes".to_string(),
                    ));
                }
                let inv_cnt = (active_matches.len() as f64).recip();
                for ni in active_matches {
                    f_global[3 * ni] += total_force_n[0] * inv_cnt;
                    f_global[3 * ni + 1] += total_force_n[1] * inv_cnt;
                    f_global[3 * ni + 2] += total_force_n[2] * inv_cnt;
                }
            }
            FcmBoundaryCondition::TractionBox {
                min_mm,
                max_mm,
                traction_mpa,
            } => {
                for &[i0, i1, i2] in surf_tris {
                    let p0 = surf_pts[i0];
                    let p1 = surf_pts[i1];
                    let p2 = surf_pts[i2];
                    let cent = [
                        (p0[0] + p1[0] + p2[0]) / 3.0,
                        (p0[1] + p1[1] + p2[1]) / 3.0,
                        (p0[2] + p1[2] + p2[2]) / 3.0,
                    ];
                    if !point_in_box(cent, *min_mm, *max_mm, box_tol) {
                        continue;
                    }
                    let area = 0.5 * norm3(cross3(sub3(p1, p0), sub3(p2, p0)));
                    if area <= 0.0 {
                        continue;
                    }
                    let q_pts = [
                        bary_tri(p0, p1, p2, 2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0),
                        bary_tri(p0, p1, p2, 1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0),
                        bary_tri(p0, p1, p2, 1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0),
                    ];
                    let qw = area / 3.0;
                    for q in q_pts {
                        let ix = (((q[0] - bmin[0]) / dx).floor() as isize)
                            .clamp(0, cfg.nx as isize - 1)
                            as usize;
                        let iy = (((q[1] - bmin[1]) / dy).floor() as isize)
                            .clamp(0, cfg.ny as isize - 1)
                            as usize;
                        let iz = (((q[2] - bmin[2]) / dz).floor() as isize)
                            .clamp(0, cfg.nz as isize - 1)
                            as usize;

                        let rx = 2.0 * ((q[0] - (bmin[0] + (ix as f64) * dx)) / dx) - 1.0;
                        let sy = 2.0 * ((q[1] - (bmin[1] + (iy as f64) * dy)) / dy) - 1.0;
                        let tz = 2.0 * ((q[2] - (bmin[2] + (iz as f64) * dz)) / dz) - 1.0;
                        let (n_hex, _) = hex8_shape_dref(
                            rx.clamp(-1.0, 1.0),
                            sy.clamp(-1.0, 1.0),
                            tz.clamp(-1.0, 1.0),
                        );

                        let conn = [
                            node_id(ix, iy, iz),
                            node_id(ix + 1, iy, iz),
                            node_id(ix + 1, iy + 1, iz),
                            node_id(ix, iy + 1, iz),
                            node_id(ix, iy, iz + 1),
                            node_id(ix + 1, iy, iz + 1),
                            node_id(ix + 1, iy + 1, iz + 1),
                            node_id(ix, iy + 1, iz + 1),
                        ];
                        for (a, &ni) in conn.iter().enumerate() {
                            let w = qw * n_hex[a];
                            f_global[3 * ni] += w * traction_mpa[0];
                            f_global[3 * ni + 1] += w * traction_mpa[1];
                            f_global[3 * ni + 2] += w * traction_mpa[2];
                        }
                    }
                }
            }
        }
    }

    check_boundary_conditions(n_nodes, &dirichlet_bcs)?;

    let (fixed_mask, prescribed) = collect_dirichlet_maps(n_nodes, &dirichlet_bcs)?;
    let (free, cons, u_c) = partition_structural_dofs(&fixed_mask, &prescribed);

    let (full_u, _) = solve_partitioned_static::<R>(
        client, &k_global, &f_global, &free, &cons, &u_c, n_dof, dtype,
    )?;

    let mut nodal_displacements = Vec::with_capacity(n_nodes);
    let mut max_displacement_mm = 0.0_f64;
    for ni in 0..n_nodes {
        let u = [full_u[3 * ni], full_u[3 * ni + 1], full_u[3 * ni + 2]];
        if node_active[ni] {
            max_displacement_mm = max_displacement_mm.max(norm3(u));
        }
        nodal_displacements.push(u);
    }

    let mut max_von_mises_mpa = 0.0_f64;
    for (class, conn) in cell_classes.iter().zip(cell_conn.iter()) {
        if *class == CellClass::Outside {
            continue;
        }
        let mut coords = [[0.0_f64; 3]; 8];
        let mut u_elem = [0.0_f64; 24];
        for (a, &ni) in conn.iter().enumerate() {
            coords[a] = grid_nodes[ni];
            u_elem[3 * a] = full_u[3 * ni];
            u_elem[3 * a + 1] = full_u[3 * ni + 1];
            u_elem[3 * a + 2] = full_u[3 * ni + 2];
        }
        let s = hex8_element_stress(&coords, &u_elem, &d_mat, 0.0, 0.0, 0.0)?;
        max_von_mises_mpa = max_von_mises_mpa.max(von_mises_stress(s));
    }

    Ok(FcmResult {
        nx: cfg.nx,
        ny: cfg.ny,
        nz: cfg.nz,
        active_cells,
        cut_cells,
        max_displacement_mm,
        max_von_mises_mpa,
        nodal_displacements,
    })
}

fn classify_and_integrate_cell(
    origin: [f64; 3],
    dims: [f64; 3],
    d_mat: &[[f64; 6]; 6],
    ke_full: &[f64],
    cfg: &FcmConfig,
    surf_pts: &[[f64; 3]],
    surf_tris: &[[usize; 3]],
) -> (CellClass, Vec<f64>) {
    // Sample 9 strictly interior points in the cell [-0.85, +0.85]^3 + center to detect cuts
    // cleanly without grazing exact boundary faces.
    let probes = [-0.85_f64, 0.85_f64];
    let mut inside_cnt = 0usize;
    let mut total_cnt = 0usize;

    let center = [
        origin[0] + 0.5 * dims[0],
        origin[1] + 0.5 * dims[1],
        origin[2] + 0.5 * dims[2],
    ];
    if point_inside_mesh(center, surf_pts, surf_tris) {
        inside_cnt += 1;
    }
    total_cnt += 1;

    for &rz in &probes {
        for &ry in &probes {
            for &rx in &probes {
                let p = [
                    origin[0] + 0.5 * (1.0 + rx) * dims[0],
                    origin[1] + 0.5 * (1.0 + ry) * dims[1],
                    origin[2] + 0.5 * (1.0 + rz) * dims[2],
                ];
                if point_inside_mesh(p, surf_pts, surf_tris) {
                    inside_cnt += 1;
                }
                total_cnt += 1;
            }
        }
    }

    if inside_cnt == total_cnt {
        return (CellClass::Inside, ke_full.to_vec());
    }
    if inside_cnt == 0 {
        let ke_void = ke_full.iter().map(|&v| v * cfg.alpha_void).collect();
        return (CellClass::Outside, ke_void);
    }

    let mut ke_cut = vec![0.0_f64; 24 * 24];
    integrate_octree_subcell(
        origin,
        dims,
        d_mat,
        cfg.alpha_void,
        0,
        cfg.subcell_depth,
        [-1.0, 1.0],
        [-1.0, 1.0],
        [-1.0, 1.0],
        surf_pts,
        surf_tris,
        &mut ke_cut,
    );
    (CellClass::Cut, ke_cut)
}

#[allow(clippy::too_many_arguments)]
fn integrate_octree_subcell(
    cell_origin: [f64; 3],
    cell_dims: [f64; 3],
    d_mat: &[[f64; 6]; 6],
    alpha_void: f64,
    depth: u8,
    max_depth: u8,
    rb: [f64; 2],
    sb: [f64; 2],
    tb: [f64; 2],
    surf_pts: &[[f64; 3]],
    surf_tris: &[[usize; 3]],
    ke_out: &mut [f64],
) {
    let rc = 0.5 * (rb[0] + rb[1]);
    let sc = 0.5 * (sb[0] + sb[1]);
    let tc = 0.5 * (tb[0] + tb[1]);
    let sub_center = [
        cell_origin[0] + 0.5 * (1.0 + rc) * cell_dims[0],
        cell_origin[1] + 0.5 * (1.0 + sc) * cell_dims[1],
        cell_origin[2] + 0.5 * (1.0 + tc) * cell_dims[2],
    ];

    if depth >= max_depth {
        let scale = if point_inside_mesh(sub_center, surf_pts, surf_tris) {
            1.0
        } else {
            alpha_void
        };
        let ke_sub = hex8_cartesian_stiffness_subbox(
            cell_dims[0],
            cell_dims[1],
            cell_dims[2],
            d_mat,
            rb,
            sb,
            tb,
        );
        for (dst, &val) in ke_out.iter_mut().zip(ke_sub.iter()) {
            *dst += scale * val;
        }
        return;
    }

    // Check if octant children agree cleanly before descending further.
    let mut sub_inside = 0usize;
    let r_halves = [[rb[0], rc], [rc, rb[1]]];
    let s_halves = [[sb[0], sc], [sc, sb[1]]];
    let t_halves = [[tb[0], tc], [tc, tb[1]]];
    for &t_sub in &t_halves {
        for &s_sub in &s_halves {
            for &r_sub in &r_halves {
                let c = [
                    cell_origin[0] + 0.25 * (2.0 + r_sub[0] + r_sub[1]) * cell_dims[0],
                    cell_origin[1] + 0.25 * (2.0 + s_sub[0] + s_sub[1]) * cell_dims[1],
                    cell_origin[2] + 0.25 * (2.0 + t_sub[0] + t_sub[1]) * cell_dims[2],
                ];
                if point_inside_mesh(c, surf_pts, surf_tris) {
                    sub_inside += 1;
                }
            }
        }
    }

    if sub_inside == 8 || sub_inside == 0 {
        let scale = if sub_inside == 8 { 1.0 } else { alpha_void };
        let ke_sub = hex8_cartesian_stiffness_subbox(
            cell_dims[0],
            cell_dims[1],
            cell_dims[2],
            d_mat,
            rb,
            sb,
            tb,
        );
        for (dst, &val) in ke_out.iter_mut().zip(ke_sub.iter()) {
            *dst += scale * val;
        }
        return;
    }

    for &t_sub in &t_halves {
        for &s_sub in &s_halves {
            for &r_sub in &r_halves {
                integrate_octree_subcell(
                    cell_origin,
                    cell_dims,
                    d_mat,
                    alpha_void,
                    depth + 1,
                    max_depth,
                    r_sub,
                    s_sub,
                    t_sub,
                    surf_pts,
                    surf_tris,
                    ke_out,
                );
            }
        }
    }
}

fn point_inside_mesh(p: [f64; 3], surf_pts: &[[f64; 3]], surf_tris: &[[usize; 3]]) -> bool {
    solid_angle_winding(p, surf_pts, surf_tris.iter().copied()) > 0.5
}

fn scatter_hex8_ke_csr(conn: &[usize; 8], ke: &[f64], builder: &mut CsrBuilder) {
    for (a, &na) in conn.iter().enumerate() {
        let ga_base = na * 3;
        for da in 0..3 {
            let la = a * 3 + da;
            let ga = ga_base + da;
            let row_l = la * 24;
            for (b, &nb) in conn.iter().enumerate() {
                let gb_base = nb * 3;
                for db in 0..3 {
                    let lb = b * 3 + db;
                    builder.add(ga, gb_base + db, ke[row_l + lb]);
                }
            }
        }
    }
}

#[inline]
fn point_in_box(p: [f64; 3], min_mm: [f64; 3], max_mm: [f64; 3], tol: f64) -> bool {
    p[0] >= min_mm[0] - tol
        && p[0] <= max_mm[0] + tol
        && p[1] >= min_mm[1] - tol
        && p[1] <= max_mm[1] + tol
        && p[2] >= min_mm[2] - tol
        && p[2] <= max_mm[2] + tol
}

#[inline]
fn bary_tri(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], l0: f64, l1: f64, l2: f64) -> [f64; 3] {
    [
        l0 * p0[0] + l1 * p1[0] + l2 * p2[0],
        l0 * p0[1] + l1 * p1[1] + l2 * p2[1],
        l0 * p0[2] + l1 * p1[2] + l2 * p2[2],
    ]
}
