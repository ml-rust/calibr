//! Public configuration and result types for the FEA solvers.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use cadr::brep::{EdgeId, FaceId, VertexId};
use serde::{Deserialize, Serialize};

use crate::error::SimError;
use crate::mesher::{LocalizedRegionSpec, TetMesh};

/// Linear elastic isotropic material properties in engineering CAD units (`MPa`, `kg/m^3`, `W/(m*K)`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IsotropicMaterial {
    /// Young's modulus `E` in MPa (`N/mm^2`, `> 0`).
    pub youngs_modulus_mpa: f64,
    /// Poisson's ratio `nu` in `(-1, 0.5)`.
    pub poisson_ratio: f64,
    /// Mass density in `kg/m^3` (`>= 0`).
    pub density_kg_m3: f64,
    /// Thermal conductivity `k` in `W/(m*K)` (`> 0` for thermal studies).
    pub thermal_conductivity_w_mk: f64,
}

impl IsotropicMaterial {
    /// Structural steel preset (`E = 210 GPa`, `nu = 0.3`, `rho = 7850 kg/m^3`, `k = 50 W/(m*K)`).
    #[must_use]
    pub const fn steel() -> Self {
        Self {
            youngs_modulus_mpa: 210_000.0,
            poisson_ratio: 0.3,
            density_kg_m3: 7850.0,
            thermal_conductivity_w_mk: 50.0,
        }
    }

    /// Validates elastic and physical bounds for structural analysis.
    pub fn validate(&self) -> Result<(), SimError> {
        if !self.youngs_modulus_mpa.is_finite() || self.youngs_modulus_mpa <= 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "youngs_modulus_mpa must be finite and > 0, got {}",
                self.youngs_modulus_mpa
            )));
        }
        if !self.poisson_ratio.is_finite()
            || self.poisson_ratio <= -1.0
            || self.poisson_ratio >= 0.5
        {
            return Err(SimError::InvalidParameter(format!(
                "poisson_ratio must lie in (-1, 0.5), got {}",
                self.poisson_ratio
            )));
        }
        if !self.density_kg_m3.is_finite() || self.density_kg_m3 < 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "density_kg_m3 must be finite and >= 0, got {}",
                self.density_kg_m3
            )));
        }
        if !self.thermal_conductivity_w_mk.is_finite() || self.thermal_conductivity_w_mk < 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "thermal_conductivity_w_mk must be finite and >= 0, got {}",
                self.thermal_conductivity_w_mk
            )));
        }
        Ok(())
    }

    /// Computes the symmetric 6x6 3D isotropic linear-elastic constitutive matrix `D` in MPa
    /// using Voigt strain ordering `[exx, eyy, ezz, gam_xy, gam_yz, gam_xz]`.
    pub(crate) fn elasticity_matrix(&self) -> Result<[[f64; 6]; 6], SimError> {
        self.validate()?;
        let e = self.youngs_modulus_mpa;
        let nu = self.poisson_ratio;
        let fac = e / ((1.0 + nu) * (1.0 - 2.0 * nu));
        let c11 = fac * (1.0 - nu);
        let c12 = fac * nu;
        let c44 = fac * 0.5 * (1.0 - 2.0 * nu);
        Ok([
            [c11, c12, c12, 0.0, 0.0, 0.0],
            [c12, c11, c12, 0.0, 0.0, 0.0],
            [c12, c12, c11, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, c44, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, c44, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, c44],
        ])
    }
}

/// Essential displacement boundary condition applied to a set of mesh node indices.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DirichletBc {
    /// Mesh node indices restrained by this boundary condition.
    pub nodes: BTreeSet<usize>,
    /// Degrees of freedom restrained along `[X, Y, Z]`.
    pub fix_xyz: [bool; 3],
    /// Prescribed displacements `[ux, uy, uz]` in millimeters for fixed axes.
    pub prescribed_mm: [f64; 3],
}

/// Concentrated nodal force in Newtons applied to a single mesh node.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NodalLoad {
    /// Target mesh node index.
    pub node: usize,
    /// Global force components `[Fx, Fy, Fz]` in Newtons.
    pub force_n: [f64; 3],
}

/// Uniform surface traction vector in MPa (`N/mm^2`) integrated over boundary corner triangles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceTraction {
    /// Corner triangles `[n0, n1, n2]` on the loaded surface (`Tet10` midsides resolved automatically).
    pub triangles: Vec<[usize; 3]>,
    /// Traction vector `[tx, ty, tz]` in MPa (`N/mm^2`).
    pub traction_mpa: [f64; 3],
}

/// Essential prescribed temperature boundary condition in degrees Celsius.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FixedTemperatureBc {
    /// Mesh node indices held at `temperature_c`.
    pub nodes: BTreeSet<usize>,
    /// Prescribed nodal temperature in degrees Celsius.
    pub temperature_c: f64,
}

/// Uniform normal surface heat flux in `W/m^2` integrated over boundary triangles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceHeatFlux {
    /// Corner triangles `[n0, n1, n2]` receiving heat flux.
    pub triangles: Vec<[usize; 3]>,
    /// Heat flux into the solid in `W/m^2`.
    pub flux_w_m2: f64,
}

/// Preconditioner strategy for sparse conjugate-gradient static FEA solves.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum SparsePreconditioner {
    /// Diagonal Jacobi inverse scaling (`M^-1 = diag(A)^-1`).
    #[default]
    Jacobi,
    /// Incomplete Cholesky factorization with zero fill-in (`IC(0)`).
    Ic0,
    /// Polynomial Chebyshev preconditioner using Gershgorin spectral bounds.
    Chebyshev,
    /// Algebraic multigrid (AMG) preconditioner.
    Amg,
}

/// Configuration for [`super::solve_tet_static_with_config`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StaticSolverConfig {
    /// Sparse preconditioner passed to `numr` conjugate gradient.
    pub preconditioner: SparsePreconditioner,
    /// Relative residual convergence tolerance (`> 0`).
    pub tolerance: f64,
    /// Maximum conjugate gradient iterations (`>= 1`).
    pub max_iterations: usize,
    /// Optional cancellation flag checked during assembly and iterative solves.
    #[serde(skip)]
    pub cancel: Option<Arc<AtomicBool>>,
}

impl PartialEq for StaticSolverConfig {
    fn eq(&self, other: &Self) -> bool {
        self.preconditioner == other.preconditioner
            && self.tolerance == other.tolerance
            && self.max_iterations == other.max_iterations
    }
}

impl Default for StaticSolverConfig {
    fn default() -> Self {
        Self {
            preconditioner: SparsePreconditioner::Jacobi,
            tolerance: 1e-10,
            max_iterations: 4_000,
            cancel: None,
        }
    }
}

/// Linear static structural FEA results in millimeters and megapascals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StaticFeaResult {
    /// Nodal displacements `[ux, uy, uz]` in millimeters for every node.
    pub displacements_mm: Vec<[f64; 3]>,
    /// Representative Von Mises equivalent stress per element in MPa.
    pub element_von_mises_mpa: Vec<f64>,
    /// Extrapolated and averaged nodal Cauchy stress `[sxx, syy, szz, sxy, syz, sxz]` in MPa.
    pub nodal_stress_mpa: Vec<[f64; 6]>,
    /// Maximum Euclidean nodal displacement magnitude in millimeters.
    pub max_displacement_mm: f64,
    /// Maximum element Von Mises stress in MPa.
    pub max_von_mises_mpa: f64,
    /// Global free-DOF equilibrium residual Euclidean norm `||K_ff u_f - (f_f - K_fc u_c)||_2` in
    /// Newtons (zero when every DOF is constrained).
    pub equilibrium_residual: f64,
    /// Exact nodal reaction forces `[Rx, Ry, Rz]` in Newtons (`[0, 0, 0]` on unconstrained nodes).
    #[serde(default)]
    pub reaction_forces_n: Vec<[f64; 3]>,
    /// Sum of nodal reaction forces across all constrained nodes in Newtons.
    #[serde(default)]
    pub total_reaction_n: [f64; 3],
    /// Sum of applied nodal and surface-traction loads across all nodes in Newtons.
    #[serde(default)]
    pub total_applied_load_n: [f64; 3],
    /// Global force-balance residual `||total_applied_load_n + total_reaction_n||_2` in Newtons.
    #[serde(default)]
    pub reaction_balance_residual_n: f64,
}

/// Global force, moment, and free-DOF residual equilibrium diagnostics for a static FEA solution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactionEquilibriumReport {
    /// Nodal reaction forces `[Rx, Ry, Rz]` in Newtons (`[0, 0, 0]` on unconstrained nodes).
    pub reaction_forces_n: Vec<[f64; 3]>,
    /// Net applied nodal and surface-traction force `[Fx, Fy, Fz]` in Newtons.
    pub net_applied_force_n: [f64; 3],
    /// Net constrained-DOF reaction force `[Rx, Ry, Rz]` in Newtons.
    pub net_reaction_force_n: [f64; 3],
    /// Net applied moment `[Mx, My, Mz]` about `moment_origin_mm` in `N*mm`.
    pub net_applied_moment_nmm: [f64; 3],
    /// Net reaction moment `[MRx, MRy, MRz]` about `moment_origin_mm` in `N*mm`.
    pub net_reaction_moment_nmm: [f64; 3],
    /// Euclidean norm of force imbalance `||net_applied_force_n + net_reaction_force_n||_2` in Newtons.
    pub force_imbalance_n: f64,
    /// Euclidean norm of moment imbalance `||net_applied_moment_nmm + net_reaction_moment_nmm||_2` in `N*mm`.
    pub moment_imbalance_nmm: f64,
    /// Force imbalance normalized by nodal L1 force reference scale.
    pub relative_force_imbalance: f64,
    /// Moment imbalance normalized by nodal L1 moment reference scale.
    pub relative_moment_imbalance: f64,
    /// Euclidean norm of free-DOF equilibrium residual `||(K u - f)_free||_2` in Newtons.
    pub free_dof_residual_norm: f64,
}

/// Interpolated stress, displacement, and optional safety factor probed at a 3D point.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StressProbeResult {
    /// Queried 3D point `[x, y, z]` in millimeters.
    pub point_mm: [f64; 3],
    /// Index of the containing (or nearest fallback) tetrahedral element.
    pub element_index: usize,
    /// Interpolated Von Mises equivalent stress at `point_mm` in MPa.
    pub von_mises_mpa: f64,
    /// Interpolated displacement vector `[ux, uy, uz]` at `point_mm` in millimeters.
    pub displacement_mm: [f64; 3],
    /// Euclidean magnitude of `displacement_mm` in millimeters.
    pub displacement_mag_mm: f64,
    /// Optional Factor of Safety (`yield_strength_mpa / von_mises_mpa`, clamped to `99.9`).
    pub factor_of_safety: Option<f64>,
}

/// Configuration for h-adaptive mesh convergence studies.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HAdaptiveConfig {
    /// Starting target element edge length in millimeters (`> 0`).
    pub initial_edge_mm: f64,
    /// Maximum number of refinement passes (`>= 2`).
    pub max_passes: usize,
    /// Multiplicative edge-length reduction factor per pass in `(0, 1)`.
    pub refinement_ratio: f64,
    /// Target relative change in peak Von Mises stress for convergence (`> 0`).
    pub target_rel_change: f64,
    /// Optional cancellation flag checked between refinement passes and during solves.
    #[serde(skip)]
    pub cancel: Option<Arc<AtomicBool>>,
}

impl Default for HAdaptiveConfig {
    fn default() -> Self {
        Self {
            initial_edge_mm: 10.0,
            max_passes: 4,
            refinement_ratio: 0.7,
            target_rel_change: 0.02,
            cancel: None,
        }
    }
}

/// Metrics recorded for a single pass of an h-adaptive mesh convergence study.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HAdaptiveStep {
    /// Zero-based refinement pass index.
    pub pass: usize,
    /// Target element edge length in millimeters for this pass.
    pub edge_mm: f64,
    /// Total structural degrees of freedom (`3 * node_count`).
    pub dof_count: usize,
    /// Total tetrahedral element count.
    pub element_count: usize,
    /// Maximum element Von Mises stress in MPa.
    pub max_von_mises_mpa: f64,
    /// Maximum nodal displacement magnitude in millimeters.
    pub max_displacement_mm: f64,
    /// Relative change in peak Von Mises stress from the previous pass (`None` on pass `0`).
    pub rel_stress_change: Option<f64>,
}

/// Aggregate outputs of an h-adaptive mesh convergence study.
#[derive(Debug, Clone, PartialEq)]
pub struct HAdaptiveResult {
    /// Per-pass convergence history ordered from coarsest to finest mesh.
    pub steps: Vec<HAdaptiveStep>,
    /// `true` when `rel_stress_change <= target_rel_change` was reached within `max_passes`.
    pub converged: bool,
    /// `true` when peak stress increased monotonically without converging and jumped by `> 15%` on the final pass.
    pub possible_singularity: bool,
    /// Finest tetrahedral mesh solved in the final pass.
    pub final_mesh: TetMesh,
    /// Static FEA solution on `final_mesh`.
    pub final_result: StaticFeaResult,
}

/// Undamped natural vibration modal results sorted ascending by frequency.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModalFeaResult {
    /// Natural vibration frequencies `f_i = omega_i / (2 pi)` in Hz.
    pub frequencies_hz: Vec<f64>,
    /// Mode shapes `[ux, uy, uz]` per node and mode, normalized to `phi^T M phi = 1` with
    /// displacements in millimeters and the mass matrix `M` in tonnes.
    pub mode_shapes: Vec<Vec<[f64; 3]>>,
}

/// Steady-state thermal conduction temperature field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermalFeaResult {
    /// Nodal temperatures in degrees Celsius.
    pub temperatures_c: Vec<f64>,
    /// Minimum temperature across all mesh nodes in degrees Celsius.
    pub min_temp_c: f64,
    /// Maximum temperature across all mesh nodes in degrees Celsius.
    pub max_temp_c: f64,
}

/// Linearized eigenvalue buckling critical load multipliers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BucklingFeaResult {
    /// Lowest positive critical buckling load multipliers `lambda_i` sorted ascending.
    pub critical_load_factors: Vec<f64>,
}

/// Configuration for density-based SIMP topology optimization.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SimpConfig {
    /// Target material volume fraction in `(0.0, 1.0]`.
    pub volume_fraction: f64,
    /// Penalization exponent `p >= 1.0` (typically `3.0`).
    pub penalty: f64,
    /// Mesh-independent sensitivity filter radius in millimeters (`>= 0.0`).
    pub filter_radius_mm: f64,
    /// Maximum optimality-criteria update iterations.
    pub max_iterations: usize,
    /// Maximum element density change convergence tolerance (`> 0.0`).
    pub tol: f64,
}

/// Outputs of density-based SIMP compliance minimization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimpResult {
    /// Final per-element relative densities in `(0, 1]`.
    pub densities: Vec<f64>,
    /// Initial structural compliance `u^T K u` in `N*mm` at iteration `0`.
    pub initial_compliance: f64,
    /// Final structural compliance `u^T K u` in `N*mm`.
    pub final_compliance: f64,
    /// Number of SIMP optimization iterations executed.
    pub iterations: usize,
}

/// Topological or localized geometric entity targeted by a support or load specification.
#[derive(Debug, Clone, PartialEq)]
pub enum TargetGeometry {
    /// One or more B-Rep faces identified by [`FaceId`].
    Faces(Vec<FaceId>),
    /// One or more B-Rep edges identified by [`EdgeId`].
    Edges(Vec<EdgeId>),
    /// One or more B-Rep vertices identified by [`VertexId`].
    Vertices(Vec<VertexId>),
    /// Circular patch imprinted or classified on a host B-Rep face.
    CircularPatch {
        /// Host B-Rep face handle.
        face: FaceId,
        /// Patch center `[x, y, z]` in millimeters.
        center_mm: [f64; 3],
        /// Patch diameter in millimeters (`> 0`).
        diameter_mm: f64,
    },
    /// Oriented rectangular patch imprinted or classified on a host B-Rep face.
    RectPatch {
        /// Host B-Rep face handle.
        face: FaceId,
        /// Patch center `[x, y, z]` in millimeters.
        center_mm: [f64; 3],
        /// Full width along `tangent_u` in millimeters (`> 0`).
        width_mm: f64,
        /// Full height perpendicular to `tangent_u` in millimeters (`> 0`).
        height_mm: f64,
        /// Preferred in-plane U direction vector.
        tangent_u: [f64; 3],
    },
    /// Concentrated 3D point coordinate `[x, y, z]` in millimeters.
    Point {
        /// 3D point coordinates in millimeters.
        pos_mm: [f64; 3],
    },
    /// Entire solid body / all mesh elements.
    AllBodies,
    /// Pre-resolved mesh node set and boundary triangles (used for multi-body studies).
    MeshRegion {
        /// Global mesh node indices on the target region.
        nodes: BTreeSet<usize>,
        /// Global boundary corner triangles `[n0, n1, n2]` on the target region.
        triangles: Vec<[usize; 3]>,
    },
}

/// Linear multipoint surface-tie constraint coupling a slave node to a master boundary triangle.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TieConstraint {
    /// Slave node index tied to `master_tri`.
    pub slave_node: usize,
    /// Master boundary triangle corner node indices `[m0, m1, m2]`.
    pub master_tri: [usize; 3],
    /// Barycentric weights `[w0, w1, w2]` summing to `1.0`.
    pub weights: [f64; 3],
}

impl TargetGeometry {
    /// Extracts a [`LocalizedRegionSpec`] when this target is a circular or rectangular patch.
    #[must_use]
    pub fn localized_region(&self) -> Option<LocalizedRegionSpec> {
        match self {
            Self::CircularPatch {
                face,
                center_mm,
                diameter_mm,
            } => Some(LocalizedRegionSpec::CircularPatch {
                face: *face,
                center_mm: *center_mm,
                diameter_mm: *diameter_mm,
            }),
            Self::RectPatch {
                face,
                center_mm,
                width_mm,
                height_mm,
                tangent_u,
            } => Some(LocalizedRegionSpec::RectPatch {
                face: *face,
                center_mm: *center_mm,
                width_mm: *width_mm,
                height_mm: *height_mm,
                tangent_u: *tangent_u,
            }),
            _ => None,
        }
    }
}

/// Coordinate frame used to interpret vector loads and displacement supports.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum LoadCsys {
    /// Global Cartesian `(X, Y, Z)` axes.
    Global,
    /// Explicit local Cartesian basis defined by `x_axis` and `z_axis` (`y_axis = z_axis x x_axis`).
    LocalCartesian {
        /// Origin `[x, y, z]` in millimeters.
        origin_mm: [f64; 3],
        /// Local X axis direction vector.
        x_axis: [f64; 3],
        /// Local Z axis direction vector.
        z_axis: [f64; 3],
    },
    /// Cylindrical `(r, theta, z)` basis about `(origin_mm, axis_dir)`.
    Cylindrical {
        /// Point on cylinder axis `[x, y, z]` in millimeters.
        origin_mm: [f64; 3],
        /// Cylinder axis direction vector.
        axis_dir: [f64; 3],
    },
}

/// Rich structural support specification in engineering CAD units (`mm`, `N/mm^3`).
#[derive(Debug, Clone, PartialEq)]
pub enum SupportSpec {
    /// Fully clamped (`ux = uy = uz = 0`) on `target`.
    Fixed {
        /// Target geometry to restrain.
        target: TargetGeometry,
    },
    /// Frictionless roller (`u . n = 0`) on `target` allowing tangential sliding.
    Roller {
        /// Target geometry to restrain along normal.
        target: TargetGeometry,
        /// Optional explicit unit normal override (`None` derives normal from target surface).
        normal: Option<[f64; 3]>,
    },
    /// Cylindrical pin support with independent `[radial, axial, tangential]` restraint toggles.
    Pin {
        /// Target cylindrical face(s) or edge(s).
        target: TargetGeometry,
        /// When `true`, restrains radial displacement `u_r = 0`.
        radial_fixed: bool,
        /// When `true`, restrains axial displacement `u_z = 0`.
        axial_fixed: bool,
        /// When `true`, restrains circumferential displacement `u_theta = 0`.
        tangential_fixed: bool,
        /// Point on pin axis `[x, y, z]` in millimeters.
        axis_origin_mm: [f64; 3],
        /// Pin axis direction vector.
        axis_dir: [f64; 3],
    },
    /// Prescribed displacement along selected axes in `csys`.
    PrescribedDisplacement {
        /// Target geometry receiving prescribed displacements.
        target: TargetGeometry,
        /// Restrained axes `[axis1, axis2, axis3]`.
        fix_xyz: [bool; 3],
        /// Prescribed displacement components in millimeters for restrained axes.
        disp_mm: [f64; 3],
        /// Coordinate system interpreting `fix_xyz` and `disp_mm`.
        csys: LoadCsys,
    },
    /// Planar symmetry boundary condition (`u . n = 0`); rejects non-planar faces unless
    /// an explicit `normal` is given.
    Symmetry {
        /// Planar face(s) lying on the symmetry plane.
        target: TargetGeometry,
        /// Optional explicit plane normal (`None` derives from planar face).
        normal: Option<[f64; 3]>,
    },
    /// Elastic Winkler surface foundation with normal and tangential stiffness (`N/mm^3`).
    ElasticWinkler {
        /// Target surface(s) resting on the elastic foundation.
        target: TargetGeometry,
        /// Normal foundation stiffness `k_n` in `N/mm^3` (`>= 0`).
        k_n_n_mm3: f64,
        /// Tangential foundation stiffness `k_t` in `N/mm^3` (`>= 0`).
        k_t_n_mm3: f64,
    },
}

/// Interpretation of vector magnitude in [`LoadSpec::Force`].
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum ForceDistribution {
    /// Total force vector `F` (N) integrated consistently over target surface area or edge length.
    #[default]
    Total,
    /// Uniform traction intensity (`MPa` on surfaces, `N/mm` on edges).
    TractionMpa,
}

/// Radial pressure profile for [`LoadSpec::Bearing`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum BearingProfile {
    /// Standard cosine distribution `w(theta) = max(0, cos(theta))`.
    Cosine,
    /// Stiffer pin-clearance parabolic distribution `w(theta) = max(0, cos(theta))^2`.
    Parabolic,
    /// Hertzian contact distribution `w(theta) = sqrt(max(0, 1 - (theta / half_angle_rad)^2))`.
    Hertzian {
        /// Contact half-angle in radians (`0 < half_angle_rad <= pi/2`).
        half_angle_rad: f64,
    },
}

/// Formulation for [`LoadSpec::Torque`].
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum TorqueCoupling {
    /// Consistent area-weighted surface couple (`sum(F) = 0`, `sum(r x F) = M`).
    #[default]
    ConsistentCouple,
    /// Rigid RBE2 spider connected to a 6-DOF pilot node carrying `moment_nm`.
    RigidRbe2,
    /// Deformable distributing RBE3 spider connected to a 6-DOF pilot node carrying `moment_nm`.
    DistributingRbe3,
}

/// Formulation for [`LoadSpec::RemoteForce`].
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum RemoteCoupling {
    /// Rigid RBE2 constraint (`u_a = u_ref + theta_ref x (x_a - p_ref)`).
    RigidRbe2,
    /// Deformable RBE3 distributing constraint preserving free transverse Poisson compliance.
    #[default]
    DeformableRbe3,
}

/// Rich structural load specification in engineering CAD units (`mm`, `N`, `MPa`, `N*m`).
#[derive(Debug, Clone, PartialEq)]
pub enum LoadSpec {
    /// Distributed surface/edge force, vertex force, or exact shape-function point force.
    Force {
        /// Target geometry receiving the force.
        target: TargetGeometry,
        /// Force vector `[Fx, Fy, Fz]` in Newtons (or traction in MPa for [`ForceDistribution::TractionMpa`]).
        force_n: [f64; 3],
        /// Coordinate system interpreting `force_n`.
        csys: LoadCsys,
        /// Total resultant vs direct traction intensity.
        distribution: ForceDistribution,
    },
    /// Uniform normal pressure `pressure_mpa` (`MPa`, positive acts inward along `-n_hat`).
    Pressure {
        /// Target surface(s) or localized patch.
        target: TargetGeometry,
        /// Pressure magnitude in MPa.
        pressure_mpa: f64,
    },
    /// Hydrostatic normal pressure `p(x) = p0 + rho * g . (x - ref_point)`.
    Hydrostatic {
        /// Target surface(s) or localized patch.
        target: TargetGeometry,
        /// Reference pressure at `ref_point_mm` in MPa.
        p0_mpa: f64,
        /// Free-surface / reference point `[x, y, z]` in millimeters.
        ref_point_mm: [f64; 3],
        /// Fluid mass density in `kg/m^3` (`>= 0`).
        fluid_density_kg_m3: f64,
        /// Gravitational acceleration vector `[gx, gy, gz]` in `m/s^2`.
        gravity_m_s2: [f64; 3],
        /// Clamps negative suction pressure to zero when `true`.
        compressive_only: bool,
    },
    /// Consistent compression-only bearing load on cylindrical bore/pin faces.
    Bearing {
        /// Target cylindrical face(s).
        target: TargetGeometry,
        /// Point on cylinder axis `[x, y, z]` in millimeters.
        axis_origin_mm: [f64; 3],
        /// Cylinder axis direction vector.
        axis_dir: [f64; 3],
        /// Radial load direction vector orthogonal to `axis_dir`.
        load_dir: [f64; 3],
        /// Net resultant force along `load_dir` in Newtons.
        total_force_n: f64,
        /// Bearing contact pressure profile.
        profile: BearingProfile,
    },
    /// Applied moment/torque `moment_nm` (`N*m`) about `(axis_origin_mm, axis_dir)`.
    Torque {
        /// Target face(s) or patch receiving the torque.
        target: TargetGeometry,
        /// Point on torque axis `[x, y, z]` in millimeters.
        axis_origin_mm: [f64; 3],
        /// Torque axis direction vector.
        axis_dir: [f64; 3],
        /// Applied torque magnitude in `N*m`.
        moment_nm: f64,
        /// Coupling formulation (`ConsistentCouple`, `RigidRbe2`, or `DistributingRbe3`).
        coupling: TorqueCoupling,
    },
    /// Remote force and moment applied at `ref_point_mm` and coupled to `target` via RBE2 or RBE3.
    RemoteForce {
        /// Target surface(s) or patch coupled to `ref_point_mm`.
        target: TargetGeometry,
        /// Reference pilot point `[x, y, z]` in millimeters.
        ref_point_mm: [f64; 3],
        /// Remote force vector `[Fx, Fy, Fz]` in Newtons.
        force_n: [f64; 3],
        /// Remote moment vector `[Mx, My, Mz]` in `N*m`.
        moment_nm: [f64; 3],
        /// Rigid RBE2 or deformable RBE3 coupling.
        coupling: RemoteCoupling,
    },
    /// Volumetric gravitational body load `rho * g` integrated over elements.
    Gravity {
        /// Target bodies (typically [`TargetGeometry::AllBodies`]).
        target: TargetGeometry,
        /// Gravitational acceleration `[gx, gy, gz]` in `m/s^2`.
        gravity_m_s2: [f64; 3],
    },
    /// Volumetric centrifugal and Euler angular-acceleration body load.
    Centrifugal {
        /// Target bodies (typically [`TargetGeometry::AllBodies`]).
        target: TargetGeometry,
        /// Point on rotation axis `[x, y, z]` in millimeters.
        axis_origin_mm: [f64; 3],
        /// Rotation axis direction vector.
        axis_dir: [f64; 3],
        /// Angular velocity in `rad/s`.
        omega_rad_s: f64,
        /// Angular acceleration in `rad/s^2`.
        alpha_rad_s2: f64,
    },
}

/// Named structural load case grouping [`LoadSpec`] items and optional support subset.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadCaseSpec {
    /// Unique load case identifier.
    pub id: u64,
    /// Human-readable case name.
    pub name: String,
    /// Loads active in this load case.
    pub loads: Vec<LoadSpec>,
    /// Optional indices into the study's `supports` slice (`None` activates all supports).
    pub support_indices: Option<Vec<usize>>,
}

/// Combination rule across solved linear load cases.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum LoadCombinationKind {
    /// Factored linear superposition `sum_k alpha_k * q_k` (Cauchy tensors summed before Von Mises).
    #[default]
    LinearSum,
    /// Componentwise/nodal envelope capturing peak absolute magnitude across scaled cases.
    EnvelopeMaxAbs,
    /// Square-root-of-sum-of-squares `sqrt(sum_k (alpha_k * q_k)^2)`.
    Srss,
}

/// Factored combination over solved [`LoadCaseSpec`] identifiers.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadCombinationSpec {
    /// Unique load combination identifier.
    pub id: u64,
    /// Human-readable combination name.
    pub name: String,
    /// Combination algebra rule.
    pub kind: LoadCombinationKind,
    /// Pairs of `(load_case_id, scale_factor)`.
    pub terms: Vec<(u64, f64)>,
}

/// Extended linear static study result including 6-DOF pilot outputs and moment equilibrium.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StaticStudyResult {
    /// Core displacement, stress, reaction, and force-equilibrium results on the solid mesh.
    pub static_result: StaticFeaResult,
    /// Pilot node displacements `[ux_mm, uy_mm, uz_mm, rx_rad, ry_rad, rz_rad]`.
    pub pilot_displacements_mm_rad: Vec<[f64; 6]>,
    /// Pilot node reaction forces and moments `[Rx_N, Ry_N, Rz_N, Mx_Nm, My_Nm, Mz_Nm]`.
    pub pilot_reactions_n_nm: Vec<[f64; 6]>,
    /// Net applied moment about the origin `[Mx, My, Mz]` in `N*m`.
    pub net_applied_moment_nm: [f64; 3],
    /// Net reaction moment about the origin `[Mx, My, Mz]` in `N*m`.
    pub net_reaction_moment_nm: [f64; 3],
    /// Global moment balance residual `||net_applied_moment_nm + net_reaction_moment_nm||_2` in `N*m`.
    pub moment_balance_residual_nm: f64,
    /// Maximum absolute `LinearMpc` constraint residual.
    pub mpc_max_residual: f64,
}

/// Multi-load-case and load-combination study output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchStudyResult {
    /// Solved results keyed by [`LoadCaseSpec::id`].
    pub case_results: BTreeMap<u64, StaticStudyResult>,
    /// Combined results keyed by [`LoadCombinationSpec::id`].
    pub combination_results: BTreeMap<u64, StaticFeaResult>,
}
