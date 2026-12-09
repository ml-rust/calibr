//! Immersed finite cell method (FCM) analysis directly over raw B-Rep solids, solved by the
//! `femr` finite cell kernel on `numr`.

use cadr::brep::{BrepError, BrepModel, SolidId, TessellationLod, tessellate_solid};
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;
use serde::{Deserialize, Serialize};

use crate::error::{SimError, check_float_dtype, cross3, norm3, solid_angle_winding, sub3};
use crate::fea::IsotropicMaterial;
use crate::femr_bridge::{self, sim_error};

/// Configuration for the immersed finite cell method solver [`solve_immersed_fcm`].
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
    /// Fixes displacement components `fix_xyz` to `prescribed_mm` for every grid node inside an
    /// axis-aligned box, active or void. The box is inclusive and widened by `1e-6` of the
    /// smallest cell edge.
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
    /// Distributes a net vector force `total_force_n` equally across the active grid nodes in a
    /// box, or across all grid nodes in it when none is active. A box with no grid node is an
    /// error. The box is inclusive and widened by `1e-6` of the smallest cell edge.
    ForceBox {
        /// Inclusive minimum `[x, y, z]` corner of load box in millimeters.
        min_mm: [f64; 3],
        /// Inclusive maximum `[x, y, z]` corner of load box in millimeters.
        max_mm: [f64; 3],
        /// Total applied force `[Fx, Fy, Fz]` in Newtons.
        total_force_n: [f64; 3],
    },
    /// Applies a uniform traction vector in MPa (`N/mm^2`) integrated weakly over B-Rep boundary
    /// triangles whose centroids lie inside a box. The box is inclusive and widened by `1e-6` of
    /// the larger of the smallest cell edge (`mm`) and `1 mm`.
    TractionBox {
        /// Inclusive minimum `[x, y, z]` corner of traction box in millimeters.
        min_mm: [f64; 3],
        /// Inclusive maximum `[x, y, z]` corner of traction box in millimeters.
        max_mm: [f64; 3],
        /// Uniform surface traction `[tx, ty, tz]` in MPa (`N/mm^2`).
        traction_mpa: [f64; 3],
    },
}

/// Output of an immersed finite cell method simulation, in millimeters and MPa.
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

/// Barycentric coordinates of the 3-point triangle rule for [`FcmBoundaryCondition::TractionBox`].
const TRI_RULE: [[f64; 3]; 3] = [
    [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
    [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
    [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
];

/// Solves 3D linear elasticity directly on a raw B-Rep `solid` via the immersed finite cell
/// method without defeaturing or generating a body-fitted tetrahedral mesh.
///
/// A uniform `cfg.nx x cfg.ny x cfg.nz` grid of trilinear `Hex8` cells spans the solid's bounding
/// box. Cells are classified against the fine boundary tessellation by a solid-angle winding
/// test; cut cells are integrated by octree sub-cells and void material keeps `cfg.alpha_void`
/// times the solid stiffness. Box selections in `bcs` are in millimeters, forces in newtons, and
/// tractions in MPa; results are in millimeters and MPa. The linear solve runs in `dtype`
/// (`F64` or `F32`) on the runtime `R`.
///
/// # Errors
///
/// [`SimError::UnsupportedDType`] for a `dtype` the runtime cannot compute,
/// [`SimError::InvalidParameter`] for an invalid material, configuration, or boundary condition,
/// a [`FcmBoundaryCondition::ForceBox`] that selects no grid node, or supports that leave a
/// rigid-body mode free by DOF count, [`SimError::NonWatertight`] for an open, non-manifold, or
/// Euler-inconsistent solid or an empty boundary tessellation, [`SimError::MeshQuality`] for a
/// degenerate bounding box or a grid with no inside or cut cell, [`SimError::Brep`] when the
/// solid's manifold check, mass properties, or tessellation fail, [`SimError::Solver`] when the
/// linear solve fails, and [`SimError::Femr`] for any other kernel error.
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
    material.validate()?;
    let femr_cfg = femr_bridge::fcm_config(cfg, dtype);
    femr_cfg.validate().map_err(sim_error)?;
    check_watertight(model, solid)?;

    let (bmin, bmax) = model.mass_properties(solid, 1.0)?.bounding_box;
    let extent = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];
    if extent.iter().any(|&l| l <= 0.0) {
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

    let min_cell_mm = (extent[0] / cfg.nx as f64)
        .min(extent[1] / cfg.ny as f64)
        .min(extent[2] / cfg.nz as f64);
    let traction_tol_mm = 1e-6 * min_cell_mm.max(1.0);
    let conditions = femr_bridge::femr_fcm_conditions(bcs, |min_mm, max_mm| {
        traction_quadrature_mm(min_mm, max_mm, traction_tol_mm, surf_pts, surf_tris)
    });
    let inside = |p_m: [f64; 3]| point_inside_mesh(femr_bridge::point_mm(p_m), surf_pts, surf_tris);

    let sol = femr::solver::solve_fcm_static::<R>(
        client,
        &inside,
        (femr_bridge::point_m(bmin), femr_bridge::point_m(bmax)),
        &femr_bridge::femr_material(material),
        &conditions,
        &femr_cfg,
        &femr_bridge::solve_options(None),
    )
    .map_err(sim_error)?;
    Ok(femr_bridge::fcm_result(sol))
}

/// Rejects an open, non-manifold, or Euler-inconsistent `solid` with [`SimError::NonWatertight`].
fn check_watertight(model: &BrepModel, solid: SolidId) -> Result<(), SimError> {
    match model.check_manifold_and_euler(solid) {
        Ok(_) => Ok(()),
        Err(
            e @ (BrepError::OpenShell(_)
            | BrepError::NonManifoldEdge(_)
            | BrepError::EulerMismatch(_)),
        ) => Err(SimError::NonWatertight(e.to_string())),
        Err(other) => Err(SimError::Brep(other)),
    }
}

/// Surface quadrature points (mm) and weights (`mm^2`) for a traction box: every boundary
/// triangle whose centroid lies in `[min_mm - tol_mm, max_mm + tol_mm]` contributes the 3-point
/// rule [`TRI_RULE`] with weight `area / 3` per point.
fn traction_quadrature_mm(
    min_mm: [f64; 3],
    max_mm: [f64; 3],
    tol_mm: f64,
    surf_pts: &[[f64; 3]],
    surf_tris: &[[usize; 3]],
) -> (Vec<[f64; 3]>, Vec<f64>) {
    let mut points = Vec::new();
    let mut weights = Vec::new();
    for &[i0, i1, i2] in surf_tris {
        let tri = [surf_pts[i0], surf_pts[i1], surf_pts[i2]];
        let centroid = [0, 1, 2].map(|a| (tri[0][a] + tri[1][a] + tri[2][a]) / 3.0);
        if !point_in_box(centroid, min_mm, max_mm, tol_mm) {
            continue;
        }
        let area = 0.5 * norm3(cross3(sub3(tri[1], tri[0]), sub3(tri[2], tri[0])));
        if area <= 0.0 {
            continue;
        }
        for bary in TRI_RULE {
            points.push(bary_tri(&tri, bary));
            weights.push(area / 3.0);
        }
    }
    (points, weights)
}

/// `true` when the winding number of the closed surface around `p` (mm) exceeds `0.5`.
fn point_inside_mesh(p: [f64; 3], surf_pts: &[[f64; 3]], surf_tris: &[[usize; 3]]) -> bool {
    solid_angle_winding(p, surf_pts, surf_tris.iter().copied()) > 0.5
}

#[inline]
fn point_in_box(p: [f64; 3], min_mm: [f64; 3], max_mm: [f64; 3], tol: f64) -> bool {
    (0..3).all(|a| p[a] >= min_mm[a] - tol && p[a] <= max_mm[a] + tol)
}

/// Point of triangle `tri` at barycentric coordinates `l`.
#[inline]
fn bary_tri(tri: &[[f64; 3]; 3], l: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|a| l[0] * tri[0][a] + l[1] * tri[1][a] + l[2] * tri[2][a])
}
