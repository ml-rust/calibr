//! Calibr-to-`femr` input conversions: unit factors, error mapping, meshes, materials, supports,
//! loads, contact pairs, bolts, and the converted study inputs.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::AtomicBool;

use cadr::brep::BrepModel;
use femr::FemrError;
use femr::core::{
    FixedTemperature, LinearMpc, LocalFrame, LocalSupport, MpcDof, MpcTerm, PilotNode,
    SolidMaterial, SolidNodalLoad, SolidSupport, SurfaceConvection,
    SurfaceHeatFlux as FemrSurfaceHeatFlux, SurfaceTraction as FemrSurfaceTraction,
    SurfaceTractionField, TetElements, TetMesh as FemrTetMesh, TractionFieldKind, WinklerSupport,
};
use femr::material::{
    FatigueSpec as FemrFatigueSpec, J2Plasticity, MaterialError, MaterialOrientation, Matrix6,
    OrthotropicMaterial as FemrOrthotropicMaterial, TsaiWuStrengths,
};
use femr::solver::{
    BearingProfile as FemrBearingProfile, BoltSpec, ContactPair,
    FcmBoundaryCondition as FemrFcmBoundaryCondition, RbeCoupling as FemrRbeCoupling,
    RigidContactPlane, StaticSolidProblem, TetMaterials, TetStructuralProblem,
    build_bearing_nodal_loads_consistent, build_gravity_nodal_loads, build_remote_force_rbe,
    build_rotational_body_loads, build_torque_nodal_loads_consistent,
};
use numr::dtype::DType;
use numr::runtime::Runtime;

use crate::error::{SimError, add3, check_cancelled, check_float_dtype, norm3, scale3};
use crate::fcm::FcmBoundaryCondition;
use crate::fea::{
    BearingProfile, DirichletBc, FixedTemperatureBc, ForceDistribution, IsotropicMaterial,
    LoadCsys, LoadSpec, NodalLoad, RemoteCoupling, SupportSpec, SurfaceHeatFlux, SurfaceTraction,
    TargetGeometry, TieConstraint, TorqueCoupling, build_edge_force_nodal_loads,
    build_point_force_nodal_loads, cartesian_basis_from_csys, check_geometric_rigid_body_modes,
    compute_nodal_normals_from_triangles, resolve_target_geometry, surface_area_mm2,
    transform_vector_csys,
};
use crate::mesher::{AnalysisImprintMap, ElementOrder, TetMesh};
use crate::multiphysics::{
    BoltPreloadSpec, ContactPairSpec, PlasticMaterial as BilinearPlasticMaterial,
};
use crate::nonlinear::{ContactPlane, PlasticMaterial};
use crate::orthotropic::{FatigueSpec, OrthotropicMaterial};
use crate::thermomech::ConvectionBc;

/// Millimeters to meters.
pub(crate) const MM_TO_M: f64 = 1e-3;
/// Meters to millimeters.
pub(crate) const M_TO_MM: f64 = 1e3;
/// Megapascals (`N/mm^2`) to pascals (`N/m^2`).
pub(crate) const MPA_TO_PA: f64 = 1e6;
/// Pascals (`N/m^2`) to megapascals (`N/mm^2`).
pub(crate) const PA_TO_MPA: f64 = 1e-6;
/// Stiffness `N/m` to `N/mm`.
pub(super) const N_PER_M_TO_N_PER_MM: f64 = 1e-3;
/// Stiffness `N/mm` to `N/m`.
const N_PER_MM_TO_N_PER_M: f64 = 1e3;
/// Square millimeters to square meters.
pub(super) const MM2_TO_M2: f64 = 1e-6;
/// Winkler volumetric foundation stiffness `N/mm^3` to SI `N/m^3`.
pub(crate) const N_PER_MM3_TO_N_PER_M3: f64 = 1e9;
/// Millimeters to the fourth power to meters to the fourth power (second moments of area).
pub(super) const MM4_TO_M4: f64 = 1e-12;
/// Offset from degrees Celsius to kelvin.
pub(super) const CELSIUS_TO_KELVIN: f64 = 273.15;
/// Kilograms per tonne; Calibr's millimeter system measures mass in tonnes (`N*s^2/mm`).
pub(super) const KG_PER_TONNE: f64 = 1e3;

/// Maps a `femr` error onto the matching [`SimError`] variant.
pub(crate) fn sim_error(err: FemrError) -> SimError {
    match err {
        FemrError::InvalidParameter(msg) => SimError::InvalidParameter(msg),
        FemrError::DegenerateGeometry(msg) => SimError::MeshQuality(msg),
        FemrError::Cancelled => SimError::Cancelled,
        FemrError::SolverFailure(msg) => SimError::Solver(msg),
        other => SimError::Femr(other),
    }
}

/// Maps a `femr` material-point error onto [`SimError`]: invalid or inadmissible inputs become
/// [`SimError::InvalidParameter`], and wrapped kernel errors go through [`sim_error`].
pub(crate) fn material_error(err: MaterialError) -> SimError {
    match err {
        MaterialError::InvalidParameter(msg) => SimError::InvalidParameter(msg),
        MaterialError::Core(inner) => sim_error(inner),
        other => SimError::InvalidParameter(other.to_string()),
    }
}

/// Converts a temperature in degrees Celsius to kelvin.
pub(crate) fn kelvin(t_c: f64) -> f64 {
    t_c + CELSIUS_TO_KELVIN
}

/// Converts a 6x6 Voigt stiffness in pascals to megapascals.
pub(crate) fn stiffness_mpa(d_pa: &Matrix6) -> [[f64; 6]; 6] {
    d_pa.map(|row| row.map(|v| v * PA_TO_MPA))
}

/// Converts a Voigt stress `[xx, yy, zz, xy, yz, xz]` in megapascals to pascals.
pub(crate) fn voigt_pa(s_mpa: [f64; 6]) -> [f64; 6] {
    s_mpa.map(|v| v * MPA_TO_PA)
}

/// Converts a point in millimeters to meters.
pub(crate) fn point_m(p_mm: [f64; 3]) -> [f64; 3] {
    p_mm.map(|v| v * MM_TO_M)
}

/// Converts a point in meters to millimeters.
pub(crate) fn point_mm(p_m: [f64; 3]) -> [f64; 3] {
    p_m.map(|v| v * M_TO_MM)
}

/// Converts a Calibr mesh (millimeters) to a `femr` mesh (meters).
///
/// Rejects empty meshes, element arity that does not match the order, out-of-range node indices,
/// and non-finite coordinates with [`SimError::MeshQuality`]. Element quality is checked by `femr`.
pub(crate) fn femr_mesh(mesh: &TetMesh) -> Result<FemrTetMesh, SimError> {
    if mesh.nodes.is_empty() || mesh.elements.is_empty() {
        return Err(SimError::MeshQuality(
            "mesh contains zero nodes or elements".to_string(),
        ));
    }
    if let Some(ni) = mesh
        .nodes
        .iter()
        .position(|p| !p.iter().all(|v| v.is_finite()))
    {
        return Err(SimError::MeshQuality(format!(
            "node {ni} has non-finite coordinates"
        )));
    }
    let elements = match mesh.order {
        ElementOrder::Tet4 => TetElements::Tet4(element_array::<4>(mesh)?),
        ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => {
            TetElements::Tet10(element_array::<10>(mesh)?)
        }
    };
    Ok(FemrTetMesh {
        nodes: mesh.nodes.iter().map(|&p| point_m(p)).collect(),
        elements,
    })
}

/// Collects the element connectivity of `mesh` as fixed-size `N`-node arrays, rejecting any
/// element whose arity differs from `N` or that references a node outside the mesh.
fn element_array<const N: usize>(mesh: &TetMesh) -> Result<Vec<[usize; N]>, SimError> {
    let n_nodes = mesh.nodes.len();
    mesh.elements
        .iter()
        .enumerate()
        .map(|(ei, elem)| {
            <[usize; N]>::try_from(elem.as_slice())
                .ok()
                .filter(|e| e.iter().all(|&n| n < n_nodes))
                .ok_or_else(|| {
                    SimError::MeshQuality(format!(
                        "element {ei} has invalid arity ({} vs {N}) or out-of-range node index",
                        elem.len()
                    ))
                })
        })
        .collect()
}

/// Converts only the nodal coordinates of `mesh` to meters, for `femr` load builders that read
/// node positions and no connectivity.
pub(crate) fn femr_node_cloud(mesh: &TetMesh) -> FemrTetMesh {
    FemrTetMesh {
        nodes: mesh.nodes.iter().map(|&p| point_m(p)).collect(),
        elements: TetElements::Tet4(Vec::new()),
    }
}

/// Converts an isotropic material (`MPa`, `kg/m^3`, `W/(m*K)`) to SI.
pub(crate) fn femr_material(material: &IsotropicMaterial) -> SolidMaterial {
    SolidMaterial {
        elastic_modulus_pa: material.youngs_modulus_mpa * MPA_TO_PA,
        poisson_ratio: material.poisson_ratio,
        density_kg_m3: material.density_kg_m3,
        thermal_conductivity_w_mk: material.thermal_conductivity_w_mk,
    }
}

/// Converts a table of isotropic materials (`MPa`, `kg/m^3`, `W/(m*K)`) to SI, in input order.
pub(crate) fn femr_materials(materials: &[IsotropicMaterial]) -> Vec<SolidMaterial> {
    materials.iter().map(femr_material).collect()
}

/// Converts displacement boundary conditions (`mm`) to `femr` supports (`m`).
pub(crate) fn femr_supports(bcs: &[DirichletBc]) -> Vec<SolidSupport> {
    bcs.iter()
        .map(|bc| SolidSupport {
            nodes: bc.nodes.clone(),
            fixed: bc.fix_xyz,
            prescribed_m: point_m(bc.prescribed_mm),
        })
        .collect()
}

/// Converts nodal forces (`N`, unchanged) to `femr` loads.
pub(crate) fn femr_nodal_loads(loads: &[NodalLoad]) -> Vec<SolidNodalLoad> {
    loads
        .iter()
        .map(|l| SolidNodalLoad {
            node: l.node,
            force_n: l.force_n,
        })
        .collect()
}

/// Converts `femr` nodal forces (`N`, unchanged) back to Calibr loads.
pub(crate) fn calibr_nodal_loads(loads: Vec<SolidNodalLoad>) -> Vec<NodalLoad> {
    loads
        .into_iter()
        .map(|l| NodalLoad {
            node: l.node,
            force_n: l.force_n,
        })
        .collect()
}

/// Converts surface tractions (`MPa`) to `femr` tractions (`Pa`).
pub(crate) fn femr_tractions(tractions: &[SurfaceTraction]) -> Vec<FemrSurfaceTraction> {
    tractions
        .iter()
        .map(|t| FemrSurfaceTraction {
            triangles: t.triangles.clone(),
            traction_pa: t.traction_mpa.map(|v| v * MPA_TO_PA),
        })
        .collect()
}

/// Converts finite cell boundary conditions to `femr` (`mm` to `m`, `MPa` to `Pa`, forces in `N`
/// unchanged), in input order.
///
/// A [`FcmBoundaryCondition::TractionBox`] becomes surface quadrature points: `quadrature_mm`
/// maps the box corners (`mm`) to points (`mm`) and weights (`mm^2`), which go to `m` and `m^2`.
pub(crate) fn femr_fcm_conditions<F>(
    bcs: &[FcmBoundaryCondition],
    mut quadrature_mm: F,
) -> Vec<FemrFcmBoundaryCondition>
where
    F: FnMut([f64; 3], [f64; 3]) -> (Vec<[f64; 3]>, Vec<f64>),
{
    bcs.iter()
        .map(|bc| match bc {
            FcmBoundaryCondition::DirichletBox {
                min_mm,
                max_mm,
                fix_xyz,
                prescribed_mm,
            } => FemrFcmBoundaryCondition::DirichletBox {
                min_m: point_m(*min_mm),
                max_m: point_m(*max_mm),
                fix: *fix_xyz,
                prescribed_m: point_m(*prescribed_mm),
            },
            FcmBoundaryCondition::ForceBox {
                min_mm,
                max_mm,
                total_force_n,
            } => FemrFcmBoundaryCondition::ForceBox {
                min_m: point_m(*min_mm),
                max_m: point_m(*max_mm),
                total_force_n: *total_force_n,
            },
            FcmBoundaryCondition::TractionBox {
                min_mm,
                max_mm,
                traction_mpa,
            } => {
                let (points_mm, weights_mm2) = quadrature_mm(*min_mm, *max_mm);
                FemrFcmBoundaryCondition::TractionPoints {
                    points_m: points_mm.into_iter().map(point_m).collect(),
                    weights_m2: weights_mm2.into_iter().map(|w| w * MM2_TO_M2).collect(),
                    traction_pa: traction_mpa.map(|v| v * MPA_TO_PA),
                }
            }
        })
        .collect()
}

/// Converts prescribed temperatures (`degC`) to `femr` fixed temperatures (`K`).
pub(crate) fn femr_fixed_temperatures(fixed: &[FixedTemperatureBc]) -> Vec<FixedTemperature> {
    fixed
        .iter()
        .map(|bc| FixedTemperature {
            nodes: bc.nodes.clone(),
            temperature_k: kelvin(bc.temperature_c),
        })
        .collect()
}

/// Converts surface heat fluxes; both sides use `W/m^2`, so values pass through unchanged.
pub(crate) fn femr_heat_fluxes(fluxes: &[SurfaceHeatFlux]) -> Vec<FemrSurfaceHeatFlux> {
    fluxes
        .iter()
        .map(|q| FemrSurfaceHeatFlux {
            triangles: q.triangles.clone(),
            flux_w_m2: q.flux_w_m2,
        })
        .collect()
}

/// Converts convective boundaries; film coefficients stay in `W/(m^2*K)`, ambient temperatures
/// go from degrees Celsius to kelvin.
pub(crate) fn femr_convections(convections: &[ConvectionBc]) -> Vec<SurfaceConvection> {
    convections
        .iter()
        .map(|c| SurfaceConvection {
            triangles: c.triangles.clone(),
            film_coefficient_w_m2k: c.h_w_m2k,
            ambient_temperature_k: kelvin(c.t_ambient_c),
        })
        .collect()
}

/// Orthotropic material converted to SI: material-axis elasticity (`Pa`), orientation, and
/// Tsai-Wu strengths (`Pa`).
pub(crate) struct FemrOrthotropic {
    /// Material-axis elastic constants.
    pub(crate) material: FemrOrthotropicMaterial,
    /// Rotation from material to global axes.
    pub(crate) orientation: MaterialOrientation,
    /// Tsai-Wu strengths.
    pub(crate) strengths: TsaiWuStrengths,
}

/// Validates and converts an orthotropic material (`MPa`) to SI. Fails with
/// [`SimError::InvalidParameter`] on non-positive moduli or strengths, a compliance that is not
/// positive definite, or an orientation that is not a proper rotation.
pub(crate) fn femr_orthotropic(m: &OrthotropicMaterial) -> Result<FemrOrthotropic, SimError> {
    let pa = |v: f64| v * MPA_TO_PA;
    let material = FemrOrthotropicMaterial::new(
        [pa(m.ex_mpa), pa(m.ey_mpa), pa(m.ez_mpa)],
        [pa(m.g_xy_mpa), pa(m.g_yz_mpa), pa(m.g_xz_mpa)],
        [m.nu_xy, m.nu_yz, m.nu_xz],
        0.0,
    )
    .map_err(material_error)?;
    let orientation = MaterialOrientation::new(m.orientation_q).map_err(material_error)?;
    let strengths = TsaiWuStrengths {
        xt_pa: pa(m.xt_mpa),
        xc_pa: pa(m.xc_mpa),
        yt_pa: pa(m.yt_mpa),
        yc_pa: pa(m.yc_mpa),
        zt_pa: pa(m.zt_mpa),
        zc_pa: pa(m.zc_mpa),
        s_xy_pa: pa(m.sxy_mpa),
        s_yz_pa: pa(m.syz_mpa),
        s_xz_pa: pa(m.sxz_mpa),
    };
    strengths.validate().map_err(material_error)?;
    Ok(FemrOrthotropic {
        material,
        orientation,
        strengths,
    })
}

/// Converts an S-N and Goodman fatigue specification from `MPa` to `Pa`.
pub(crate) fn femr_fatigue(spec: &FatigueSpec) -> FemrFatigueSpec {
    FemrFatigueSpec {
        ultimate_tensile_pa: spec.ultimate_tensile_mpa * MPA_TO_PA,
        endurance_limit_pa: spec.endurance_limit_mpa * MPA_TO_PA,
        basquin_exponent: spec.basquin_exponent,
        endurance_cycles: spec.endurance_cycles,
        target_cycles: spec.target_cycles,
        stress_ratio_r: spec.stress_ratio_r,
    }
}

/// Converts a J2 plastic material (`MPa`) to a validated `femr` model (`Pa`).
pub(crate) fn femr_j2(material: &PlasticMaterial) -> Result<J2Plasticity, SimError> {
    J2Plasticity::new(
        material.elastic.youngs_modulus_mpa * MPA_TO_PA,
        material.elastic.poisson_ratio,
        material.yield_stress_mpa * MPA_TO_PA,
        material.hardening_modulus_mpa * MPA_TO_PA,
    )
    .map_err(material_error)
}

/// Converts a bilinear J2 material (`MPa`, post-yield tangent modulus `E_t`) to a validated `femr`
/// model (`Pa`) with isotropic hardening `H = E * E_t / (E - E_t)`.
pub(crate) fn femr_j2_bilinear(
    material: &BilinearPlasticMaterial,
) -> Result<J2Plasticity, SimError> {
    J2Plasticity::from_tangent_modulus(
        material.elastic.youngs_modulus_mpa * MPA_TO_PA,
        material.elastic.poisson_ratio,
        material.yield_stress_mpa * MPA_TO_PA,
        material.tangent_modulus_mpa * MPA_TO_PA,
    )
    .map_err(material_error)
}

/// Converts node-to-face contact pairs (`N/mm`, `mm^2`) to `femr` pairs (`N/m`, `m^2`). The
/// Coulomb coefficient passes through unchanged, or is `0` when `frictionless` is set.
pub(crate) fn femr_contact_pairs(
    pairs: &[ContactPairSpec],
    frictionless: bool,
) -> Vec<ContactPair> {
    pairs
        .iter()
        .map(|p| ContactPair {
            slave_node: p.slave_node,
            master_face: p.master_face,
            normal_stiffness_n_per_m: p.normal_stiffness_n_per_mm * N_PER_MM_TO_N_PER_M,
            friction_coefficient: if frictionless { 0.0 } else { p.friction_coeff },
            contact_area_m2: p.contact_area_mm2 * MM2_TO_M2,
        })
        .collect()
}

/// Converts pretension bolts (`N`, `N/mm`) to `femr` bolts (`N`, `N/m`); the axis and split pairs
/// are unchanged.
pub(crate) fn femr_bolts(bolts: &[BoltPreloadSpec]) -> Vec<BoltSpec> {
    bolts
        .iter()
        .map(|b| BoltSpec {
            pretension_force_n: b.pretension_force_n,
            axis: b.bolt_axis,
            split_node_pairs: b.split_node_pairs.clone(),
            lock_stiffness_n_per_m: b.lock_stiffness_n_per_mm * N_PER_MM_TO_N_PER_M,
        })
        .collect()
}

/// Converts a rigid contact plane (`mm`, `N/mm`) to SI (`m`, `N/m`); the normal is unchanged.
pub(crate) fn femr_contact_plane(plane: &ContactPlane) -> RigidContactPlane {
    RigidContactPlane {
        origin_m: point_m(plane.origin_mm),
        normal: plane.normal,
        penalty_stiffness_n_per_m: plane.penalty_stiffness_n_per_mm * N_PER_MM_TO_N_PER_M,
    }
}

/// Converted mesh, supports, and loads of a tetrahedral structural study, for any `femr`
/// material model.
pub(crate) struct FemrBoundary {
    mesh: FemrTetMesh,
    supports: Vec<SolidSupport>,
    loads: Vec<SolidNodalLoad>,
    tractions: Vec<FemrSurfaceTraction>,
}

impl FemrBoundary {
    /// Checks cancellation, `dtype`, and mesh topology, then converts the study to SI without a
    /// rigid-body restraint check (contact planes may carry rigid-body motion).
    pub(crate) fn convert<R: Runtime<DType = DType>>(
        mesh: &TetMesh,
        bcs: &[DirichletBc],
        loads: &[NodalLoad],
        tractions: &[SurfaceTraction],
        cancel: Option<&AtomicBool>,
        dtype: DType,
    ) -> Result<Self, SimError> {
        check_cancelled(cancel)?;
        check_float_dtype::<R>(dtype)?;
        Ok(Self {
            mesh: femr_mesh(mesh)?,
            supports: femr_supports(bcs),
            loads: femr_nodal_loads(loads),
            tractions: femr_tractions(tractions),
        })
    }

    /// As [`Self::convert`], and rejects supports that leave a rigid-body mode free with
    /// [`SimError::Solver`].
    pub(crate) fn prepare<R: Runtime<DType = DType>>(
        mesh: &TetMesh,
        bcs: &[DirichletBc],
        loads: &[NodalLoad],
        tractions: &[SurfaceTraction],
        cancel: Option<&AtomicBool>,
        dtype: DType,
    ) -> Result<Self, SimError> {
        let boundary = Self::convert::<R>(mesh, bcs, loads, tractions, cancel, dtype)?;
        check_geometric_rigid_body_modes(mesh, bcs)?;
        Ok(boundary)
    }

    /// Converted mesh (meters).
    pub(crate) const fn mesh(&self) -> &FemrTetMesh {
        &self.mesh
    }

    /// Single-material `femr` problem with `material` over the converted inputs.
    pub(crate) fn problem<'a, M>(&'a self, material: &'a M) -> TetStructuralProblem<'a, M> {
        TetStructuralProblem::new(&self.mesh, material, &self.supports)
            .with_loads(&self.loads, &self.tractions)
    }

    /// `femr` problem over the converted inputs with `materials[0]` on every element when
    /// `element_material_ids` is `None`, or `materials[element_material_ids[e]]` on element `e`
    /// otherwise. `femr` validates the per-element assignment ([`SimError::InvalidParameter`]
    /// for an empty table, a length mismatch, or an out-of-range index).
    pub(crate) fn problem_with_materials<'a, M>(
        &'a self,
        materials: &'a [M],
        element_material_ids: Option<&'a [usize]>,
    ) -> Result<TetStructuralProblem<'a, M>, SimError> {
        let assignment = match element_material_ids {
            Some(ids) => TetMaterials::PerElement {
                materials,
                element_material: ids,
            },
            None => TetMaterials::Uniform(materials.first().ok_or_else(|| {
                SimError::InvalidParameter("materials slice must be non-empty".to_string())
            })?),
        };
        Ok(TetStructuralProblem {
            mesh: &self.mesh,
            materials: assignment,
            supports: &self.supports,
            nodal_loads: &self.loads,
            tractions: &self.tractions,
        })
    }
}

/// Converted inputs of an isotropic tetrahedral structural study.
pub(crate) struct FemrStructural {
    boundary: FemrBoundary,
    material: SolidMaterial,
}

impl FemrStructural {
    /// Checks cancellation, `dtype`, mesh topology, and rigid-body restraint (an under-constrained
    /// model is [`SimError::Solver`]), then converts the study to SI.
    pub(crate) fn prepare<R: Runtime<DType = DType>>(
        mesh: &TetMesh,
        material: &IsotropicMaterial,
        bcs: &[DirichletBc],
        loads: &[NodalLoad],
        tractions: &[SurfaceTraction],
        cancel: Option<&AtomicBool>,
        dtype: DType,
    ) -> Result<Self, SimError> {
        Ok(Self {
            boundary: FemrBoundary::prepare::<R>(mesh, bcs, loads, tractions, cancel, dtype)?,
            material: femr_material(material),
        })
    }

    /// Single-material `femr` problem over the converted inputs.
    pub(crate) fn problem(&self) -> TetStructuralProblem<'_> {
        self.boundary.problem(&self.material)
    }
}

const fn femr_bearing_profile(profile: BearingProfile) -> FemrBearingProfile {
    match profile {
        BearingProfile::Cosine => FemrBearingProfile::Cosine,
        BearingProfile::Parabolic => FemrBearingProfile::Parabolic,
        BearingProfile::Hertzian { half_angle_rad } => {
            FemrBearingProfile::Hertzian { half_angle_rad }
        }
    }
}

const fn femr_remote_coupling(coupling: RemoteCoupling) -> FemrRbeCoupling {
    match coupling {
        RemoteCoupling::RigidRbe2 => FemrRbeCoupling::RigidRbe2,
        RemoteCoupling::DeformableRbe3 => FemrRbeCoupling::DeformableRbe3,
    }
}

fn unit_vector(v: [f64; 3], label: &str) -> Result<[f64; 3], SimError> {
    if !v.iter().all(|c| c.is_finite()) {
        return Err(SimError::InvalidParameter(format!(
            "{label} must contain finite components"
        )));
    }
    let len = norm3(v);
    if len <= 1e-15 {
        return Err(SimError::InvalidParameter(format!(
            "{label} cannot have zero magnitude"
        )));
    }
    Ok(scale3(v, len.recip()))
}

/// Converted extended structural study inputs (`femr` SI units) supporting local-frame supports,
/// Winkler foundations, RBE2/RBE3 MPCs, and all consistent surface/body loads.
pub(crate) struct FemrStudyInputs {
    pub(crate) mesh: FemrTetMesh,
    pub(crate) materials: Vec<SolidMaterial>,
    pub(crate) element_material_ids: Option<Vec<usize>>,
    pub(crate) supports: Vec<SolidSupport>,
    pub(crate) local_supports: Vec<LocalSupport>,
    pub(crate) winkler_supports: Vec<WinklerSupport>,
    pub(crate) mpcs: Vec<LinearMpc>,
    pub(crate) pilots: Vec<PilotNode>,
    pub(crate) nodal_loads: Vec<SolidNodalLoad>,
    pub(crate) tractions: Vec<FemrSurfaceTraction>,
    pub(crate) traction_fields: Vec<SurfaceTractionField>,
}

impl FemrStudyInputs {
    /// Converts supports and loads into validated SI `femr` inputs without solving yet.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare<R: Runtime<DType = DType>>(
        mesh: &TetMesh,
        imprint: Option<&AnalysisImprintMap>,
        model: Option<&BrepModel>,
        material: &IsotropicMaterial,
        supports: &[SupportSpec],
        loads: &[LoadSpec],
        cancel: Option<&AtomicBool>,
        dtype: DType,
    ) -> Result<Self, SimError> {
        Self::prepare_inner::<R>(
            mesh,
            imprint,
            model,
            std::slice::from_ref(material),
            None,
            &[],
            supports,
            loads,
            cancel,
            dtype,
        )
    }

    /// Converts supports, loads, per-element materials, and surface-tie constraints into
    /// validated SI `femr` inputs without solving yet.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_multimaterial<R: Runtime<DType = DType>>(
        mesh: &TetMesh,
        imprint: Option<&AnalysisImprintMap>,
        model: Option<&BrepModel>,
        materials: &[IsotropicMaterial],
        element_material_ids: &[usize],
        tie_constraints: &[TieConstraint],
        supports: &[SupportSpec],
        loads: &[LoadSpec],
        cancel: Option<&AtomicBool>,
        dtype: DType,
    ) -> Result<Self, SimError> {
        Self::prepare_inner::<R>(
            mesh,
            imprint,
            model,
            materials,
            Some(element_material_ids),
            tie_constraints,
            supports,
            loads,
            cancel,
            dtype,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_inner<R: Runtime<DType = DType>>(
        mesh: &TetMesh,
        imprint: Option<&AnalysisImprintMap>,
        model: Option<&BrepModel>,
        materials: &[IsotropicMaterial],
        element_material_ids: Option<&[usize]>,
        tie_constraints: &[TieConstraint],
        supports: &[SupportSpec],
        loads: &[LoadSpec],
        cancel: Option<&AtomicBool>,
        dtype: DType,
    ) -> Result<Self, SimError> {
        check_cancelled(cancel)?;
        check_float_dtype::<R>(dtype)?;
        let femr_mesh = femr_mesh(mesh)?;
        if materials.is_empty() {
            return Err(SimError::InvalidParameter(
                "materials slice must be non-empty".to_string(),
            ));
        }
        let femr_mats = femr_materials(materials);
        for mat in &femr_mats {
            mat.validate().map_err(sim_error)?;
        }
        let owned_ids = if let Some(ids) = element_material_ids {
            if ids.len() != mesh.elements.len() {
                return Err(SimError::InvalidParameter(format!(
                    "element_material_ids length ({}) must match element count ({})",
                    ids.len(),
                    mesh.elements.len()
                )));
            }
            for (ei, &mid) in ids.iter().enumerate() {
                if mid >= femr_mats.len() {
                    return Err(SimError::InvalidParameter(format!(
                        "element {ei} material index {mid} >= material count ({})",
                        femr_mats.len()
                    )));
                }
            }
            Some(ids.to_vec())
        } else {
            None
        };
        let tet_mats = match owned_ids.as_deref() {
            Some(ids) => TetMaterials::PerElement {
                materials: &femr_mats,
                element_material: ids,
            },
            None => TetMaterials::Uniform(&femr_mats[0]),
        };

        let mut solid_supports = Vec::new();
        let mut local_supports = Vec::new();
        let mut winkler_supports = Vec::new();

        for sup in supports {
            match sup {
                SupportSpec::Fixed { target } => {
                    let resolved = resolve_target_geometry(mesh, imprint, model, target)?;
                    solid_supports.push(SolidSupport::clamped(resolved.nodes));
                }
                SupportSpec::Roller { target, normal } => {
                    let resolved = resolve_target_geometry(mesh, imprint, model, target)?;
                    if let Some(n_override) = normal {
                        let n_unit = unit_vector(*n_override, "roller normal")?;
                        local_supports.push(LocalSupport::roller(resolved.nodes, n_unit));
                    } else if resolved.is_planar
                        && let Some(avg_n) = resolved.average_normal
                    {
                        local_supports.push(LocalSupport::roller(resolved.nodes, avg_n));
                    } else if !resolved.triangles.is_empty() {
                        let nodal_normals =
                            compute_nodal_normals_from_triangles(mesh, &resolved.triangles);
                        for ni in resolved.nodes {
                            let n_i = nodal_normals
                                .get(&ni)
                                .copied()
                                .or(resolved.average_normal)
                                .ok_or_else(|| {
                                    SimError::InvalidParameter(
                                        "roller support failed to determine surface normal"
                                            .to_string(),
                                    )
                                })?;
                            local_supports.push(LocalSupport::roller(BTreeSet::from([ni]), n_i));
                        }
                    } else {
                        return Err(SimError::InvalidParameter(
                            "roller support without explicit normal requires surface triangles"
                                .to_string(),
                        ));
                    }
                }
                SupportSpec::Pin {
                    target,
                    radial_fixed,
                    axial_fixed,
                    tangential_fixed,
                    axis_origin_mm,
                    axis_dir,
                } => {
                    let resolved = resolve_target_geometry(mesh, imprint, model, target)?;
                    let axis_u = unit_vector(*axis_dir, "pin axis_dir")?;
                    if !axis_origin_mm.iter().all(|v| v.is_finite()) {
                        return Err(SimError::InvalidParameter(
                            "pin axis_origin_mm must be finite".to_string(),
                        ));
                    }
                    local_supports.push(LocalSupport::cylindrical(
                        resolved.nodes,
                        point_m(*axis_origin_mm),
                        axis_u,
                        [*radial_fixed, *tangential_fixed, *axial_fixed],
                    ));
                }
                SupportSpec::PrescribedDisplacement {
                    target,
                    fix_xyz,
                    disp_mm,
                    csys,
                } => {
                    if !disp_mm.iter().all(|v| v.is_finite()) {
                        return Err(SimError::InvalidParameter(
                            "PrescribedDisplacement disp_mm must be finite".to_string(),
                        ));
                    }
                    let resolved = resolve_target_geometry(mesh, imprint, model, target)?;
                    let prescribed_m = point_m(*disp_mm);
                    match csys {
                        LoadCsys::Global => {
                            solid_supports.push(SolidSupport {
                                nodes: resolved.nodes,
                                fixed: *fix_xyz,
                                prescribed_m,
                            });
                        }
                        LoadCsys::LocalCartesian { .. } => {
                            let axes = cartesian_basis_from_csys(*csys)?;
                            local_supports.push(LocalSupport {
                                nodes: resolved.nodes,
                                frame: LocalFrame::Cartesian { axes },
                                fixed_local: *fix_xyz,
                                prescribed_local_m: prescribed_m,
                            });
                        }
                        LoadCsys::Cylindrical {
                            origin_mm,
                            axis_dir,
                        } => {
                            let axis_u = unit_vector(*axis_dir, "cylindrical support axis_dir")?;
                            if !origin_mm.iter().all(|v| v.is_finite()) {
                                return Err(SimError::InvalidParameter(
                                    "cylindrical support origin_mm must be finite".to_string(),
                                ));
                            }
                            local_supports.push(LocalSupport {
                                nodes: resolved.nodes,
                                frame: LocalFrame::Cylindrical {
                                    origin_m: point_m(*origin_mm),
                                    axis_dir: axis_u,
                                },
                                fixed_local: *fix_xyz,
                                prescribed_local_m: prescribed_m,
                            });
                        }
                    }
                }
                SupportSpec::Symmetry { target, normal } => {
                    let resolved = resolve_target_geometry(mesh, imprint, model, target)?;
                    let sym_normal = if let Some(n_override) = normal {
                        unit_vector(*n_override, "symmetry normal")?
                    } else {
                        if !resolved.is_planar {
                            return Err(SimError::InvalidParameter(
                                "Symmetry support requires planar target faces".to_string(),
                            ));
                        }
                        resolved.average_normal.ok_or_else(|| {
                            SimError::InvalidParameter(
                                "Symmetry support requires a valid planar surface normal"
                                    .to_string(),
                            )
                        })?
                    };
                    local_supports.push(LocalSupport::symmetry(resolved.nodes, sym_normal));
                }
                SupportSpec::ElasticWinkler {
                    target,
                    k_n_n_mm3,
                    k_t_n_mm3,
                } => {
                    if !k_n_n_mm3.is_finite()
                        || *k_n_n_mm3 < 0.0
                        || !k_t_n_mm3.is_finite()
                        || *k_t_n_mm3 < 0.0
                    {
                        return Err(SimError::InvalidParameter(
                            "ElasticWinkler stiffnesses must be finite and >= 0".to_string(),
                        ));
                    }
                    let resolved = resolve_target_geometry(mesh, imprint, model, target)?;
                    if resolved.triangles.is_empty() {
                        return Err(SimError::InvalidParameter(
                            "ElasticWinkler target requires boundary surface triangles".to_string(),
                        ));
                    }
                    winkler_supports.push(WinklerSupport {
                        triangles: resolved.triangles,
                        k_n_n_m3: k_n_n_mm3 * N_PER_MM3_TO_N_PER_M3,
                        k_t_n_m3: k_t_n_mm3 * N_PER_MM3_TO_N_PER_M3,
                    });
                }
            }
        }

        let mut nodal_loads = Vec::new();
        let mut tractions = Vec::new();
        let mut traction_fields = Vec::new();
        let mut mpcs = Vec::new();
        let mut pilots = Vec::new();

        for load in loads {
            match load {
                LoadSpec::Force {
                    target,
                    force_n,
                    csys,
                    distribution,
                } => {
                    let resolved = resolve_target_geometry(mesh, imprint, model, target)?;
                    match target {
                        TargetGeometry::Point { pos_mm } => {
                            let f_global = transform_vector_csys(*csys, *pos_mm, *force_n)?;
                            let pt_loads = build_point_force_nodal_loads(mesh, *pos_mm, f_global)?;
                            nodal_loads.extend(femr_nodal_loads(&pt_loads));
                        }
                        TargetGeometry::Vertices(_) => {
                            let n_verts = resolved.nodes.len();
                            let scale_each = if *distribution == ForceDistribution::Total {
                                (n_verts as f64).recip()
                            } else {
                                1.0
                            };
                            for ni in resolved.nodes {
                                let f_global =
                                    transform_vector_csys(*csys, mesh.nodes[ni], *force_n)?;
                                nodal_loads.push(SolidNodalLoad {
                                    node: ni,
                                    force_n: scale3(f_global, scale_each),
                                });
                            }
                        }
                        TargetGeometry::Edges(_) => {
                            let avg_pos = if let Some(&ni) = resolved.nodes.first() {
                                mesh.nodes[ni]
                            } else {
                                [0.0; 3]
                            };
                            let f_global = transform_vector_csys(*csys, avg_pos, *force_n)?;
                            let edge_loads = build_edge_force_nodal_loads(
                                mesh,
                                &resolved.edge_segments,
                                f_global,
                                *distribution == ForceDistribution::TractionMpa,
                            )?;
                            nodal_loads.extend(femr_nodal_loads(&edge_loads));
                        }
                        TargetGeometry::Faces(_)
                        | TargetGeometry::CircularPatch { .. }
                        | TargetGeometry::RectPatch { .. }
                        | TargetGeometry::MeshRegion { .. } => {
                            if resolved.triangles.is_empty() {
                                return Err(SimError::InvalidParameter(
                                    "surface force target resolved to zero boundary triangles"
                                        .to_string(),
                                ));
                            }
                            let area = surface_area_mm2(mesh, &resolved.triangles)?;
                            if area <= 1e-15 {
                                return Err(SimError::MeshQuality(
                                    "surface force target has zero area".to_string(),
                                ));
                            }
                            match csys {
                                LoadCsys::Global | LoadCsys::LocalCartesian { .. } => {
                                    let f_global =
                                        transform_vector_csys(*csys, [0.0; 3], *force_n)?;
                                    let t_mpa = if *distribution == ForceDistribution::Total {
                                        scale3(f_global, area.recip())
                                    } else {
                                        f_global
                                    };
                                    tractions.push(FemrSurfaceTraction {
                                        triangles: resolved.triangles,
                                        traction_pa: t_mpa.map(|v| v * MPA_TO_PA),
                                    });
                                }
                                LoadCsys::Cylindrical { .. } => {
                                    let scale_area = if *distribution == ForceDistribution::Total {
                                        area.recip()
                                    } else {
                                        1.0
                                    };
                                    let mut nodal_traction_pa = BTreeMap::new();
                                    for ni in resolved.nodes {
                                        let f_g =
                                            transform_vector_csys(*csys, mesh.nodes[ni], *force_n)?;
                                        nodal_traction_pa
                                            .insert(ni, scale3(f_g, scale_area * MPA_TO_PA));
                                    }
                                    traction_fields.push(SurfaceTractionField {
                                        triangles: resolved.triangles,
                                        field: TractionFieldKind::Spatial { nodal_traction_pa },
                                    });
                                }
                            }
                        }
                        TargetGeometry::AllBodies => {
                            return Err(SimError::InvalidParameter(
                                "LoadSpec::Force does not support TargetGeometry::AllBodies"
                                    .to_string(),
                            ));
                        }
                    }
                }
                LoadSpec::Pressure {
                    target,
                    pressure_mpa,
                } => {
                    if !pressure_mpa.is_finite() {
                        return Err(SimError::InvalidParameter(
                            "LoadSpec::Pressure pressure_mpa must be finite".to_string(),
                        ));
                    }
                    let resolved = resolve_target_geometry(mesh, imprint, model, target)?;
                    if resolved.triangles.is_empty() {
                        return Err(SimError::InvalidParameter(
                            "LoadSpec::Pressure target resolved to zero boundary triangles"
                                .to_string(),
                        ));
                    }
                    traction_fields.push(SurfaceTractionField {
                        triangles: resolved.triangles,
                        field: TractionFieldKind::UniformNormal {
                            pressure_pa: pressure_mpa * MPA_TO_PA,
                        },
                    });
                }
                LoadSpec::Hydrostatic {
                    target,
                    p0_mpa,
                    ref_point_mm,
                    fluid_density_kg_m3,
                    gravity_m_s2,
                    compressive_only,
                } => {
                    if !p0_mpa.is_finite()
                        || !ref_point_mm.iter().all(|v| v.is_finite())
                        || !fluid_density_kg_m3.is_finite()
                        || *fluid_density_kg_m3 < 0.0
                        || !gravity_m_s2.iter().all(|v| v.is_finite())
                    {
                        return Err(SimError::InvalidParameter(
                            "LoadSpec::Hydrostatic parameters must be finite and density >= 0"
                                .to_string(),
                        ));
                    }
                    let resolved = resolve_target_geometry(mesh, imprint, model, target)?;
                    if resolved.triangles.is_empty() {
                        return Err(SimError::InvalidParameter(
                            "LoadSpec::Hydrostatic target resolved to zero boundary triangles"
                                .to_string(),
                        ));
                    }
                    traction_fields.push(SurfaceTractionField {
                        triangles: resolved.triangles,
                        field: TractionFieldKind::Hydrostatic {
                            p0_pa: p0_mpa * MPA_TO_PA,
                            ref_point_m: point_m(*ref_point_mm),
                            fluid_density_kg_m3: *fluid_density_kg_m3,
                            gravity_m_s2: *gravity_m_s2,
                            compressive_only: *compressive_only,
                        },
                    });
                }
                LoadSpec::Bearing {
                    target,
                    axis_origin_mm,
                    axis_dir,
                    load_dir,
                    total_force_n,
                    profile,
                } => {
                    let resolved = resolve_target_geometry(mesh, imprint, model, target)?;
                    let bearing_loads = build_bearing_nodal_loads_consistent(
                        &femr_mesh,
                        &resolved.triangles,
                        point_m(*axis_origin_mm),
                        *axis_dir,
                        *load_dir,
                        *total_force_n,
                        femr_bearing_profile(*profile),
                    )
                    .map_err(sim_error)?;
                    nodal_loads.extend(bearing_loads);
                }
                LoadSpec::Torque {
                    target,
                    axis_origin_mm,
                    axis_dir,
                    moment_nm,
                    coupling,
                } => {
                    let resolved = resolve_target_geometry(mesh, imprint, model, target)?;
                    match coupling {
                        TorqueCoupling::ConsistentCouple => {
                            let torque_loads = build_torque_nodal_loads_consistent(
                                &femr_mesh,
                                &resolved.triangles,
                                point_m(*axis_origin_mm),
                                *axis_dir,
                                *moment_nm,
                            )
                            .map_err(sim_error)?;
                            nodal_loads.extend(torque_loads);
                        }
                        TorqueCoupling::RigidRbe2 | TorqueCoupling::DistributingRbe3 => {
                            let axis_u = unit_vector(*axis_dir, "torque axis_dir")?;
                            if !moment_nm.is_finite() {
                                return Err(SimError::InvalidParameter(
                                    "torque moment_nm must be finite".to_string(),
                                ));
                            }
                            let pilot_idx = pilots.len();
                            let rbe_mode = match coupling {
                                TorqueCoupling::RigidRbe2 => FemrRbeCoupling::RigidRbe2,
                                _ => FemrRbeCoupling::DeformableRbe3,
                            };
                            let rbe = build_remote_force_rbe(
                                &femr_mesh,
                                &resolved.triangles,
                                pilot_idx,
                                point_m(*axis_origin_mm),
                                [0.0; 3],
                                scale3(axis_u, *moment_nm),
                                rbe_mode,
                            )
                            .map_err(sim_error)?;
                            pilots.push(rbe.pilot);
                            mpcs.extend(rbe.mpcs);
                        }
                    }
                }
                LoadSpec::RemoteForce {
                    target,
                    ref_point_mm,
                    force_n,
                    moment_nm,
                    coupling,
                } => {
                    let resolved = resolve_target_geometry(mesh, imprint, model, target)?;
                    let pilot_idx = pilots.len();
                    let rbe = build_remote_force_rbe(
                        &femr_mesh,
                        &resolved.triangles,
                        pilot_idx,
                        point_m(*ref_point_mm),
                        *force_n,
                        *moment_nm,
                        femr_remote_coupling(*coupling),
                    )
                    .map_err(sim_error)?;
                    pilots.push(rbe.pilot);
                    mpcs.extend(rbe.mpcs);
                }
                LoadSpec::Gravity {
                    target,
                    gravity_m_s2,
                } => {
                    if !matches!(target, TargetGeometry::AllBodies) {
                        return Err(SimError::InvalidParameter(
                            "LoadSpec::Gravity requires TargetGeometry::AllBodies".to_string(),
                        ));
                    }
                    let grav = build_gravity_nodal_loads(&femr_mesh, tet_mats, *gravity_m_s2)
                        .map_err(sim_error)?;
                    nodal_loads.extend(grav);
                }
                LoadSpec::Centrifugal {
                    target,
                    axis_origin_mm,
                    axis_dir,
                    omega_rad_s,
                    alpha_rad_s2,
                } => {
                    if !matches!(target, TargetGeometry::AllBodies) {
                        return Err(SimError::InvalidParameter(
                            "LoadSpec::Centrifugal requires TargetGeometry::AllBodies".to_string(),
                        ));
                    }
                    let rot = build_rotational_body_loads(
                        &femr_mesh,
                        tet_mats,
                        point_m(*axis_origin_mm),
                        *axis_dir,
                        *omega_rad_s,
                        *alpha_rad_s2,
                    )
                    .map_err(sim_error)?;
                    nodal_loads.extend(rot);
                }
            }
        }

        // Merge duplicate nodal loads onto unique node indices in canonical ascending order.
        let mut merged_nodal: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
        for nl in nodal_loads {
            let slot = merged_nodal.entry(nl.node).or_insert([0.0; 3]);
            *slot = add3(*slot, nl.force_n);
        }
        let nodal_loads: Vec<SolidNodalLoad> = merged_nodal
            .into_iter()
            .filter_map(|(node, force_n)| {
                (force_n[0] != 0.0 || force_n[1] != 0.0 || force_n[2] != 0.0)
                    .then_some(SolidNodalLoad { node, force_n })
            })
            .collect();

        for tie in tie_constraints {
            for component in 0..3 {
                mpcs.push(LinearMpc {
                    terms: vec![
                        MpcTerm {
                            dof: MpcDof::Node {
                                node: tie.slave_node,
                                component,
                            },
                            coeff: 1.0,
                        },
                        MpcTerm {
                            dof: MpcDof::Node {
                                node: tie.master_tri[0],
                                component,
                            },
                            coeff: -tie.weights[0],
                        },
                        MpcTerm {
                            dof: MpcDof::Node {
                                node: tie.master_tri[1],
                                component,
                            },
                            coeff: -tie.weights[1],
                        },
                        MpcTerm {
                            dof: MpcDof::Node {
                                node: tie.master_tri[2],
                                component,
                            },
                            coeff: -tie.weights[2],
                        },
                    ],
                    rhs: 0.0,
                });
            }
        }

        Ok(Self {
            mesh: femr_mesh,
            materials: femr_mats,
            element_material_ids: owned_ids,
            supports: solid_supports,
            local_supports,
            winkler_supports,
            mpcs,
            pilots,
            nodal_loads,
            tractions,
            traction_fields,
        })
    }

    pub(crate) fn tet_materials(&self) -> TetMaterials<'_> {
        match self.element_material_ids.as_deref() {
            Some(ids) => TetMaterials::PerElement {
                materials: &self.materials,
                element_material: ids,
            },
            None => TetMaterials::Uniform(&self.materials[0]),
        }
    }

    /// Borrows a [`StaticSolidProblem`] over the converted SI inputs.
    pub(crate) fn problem(&self) -> StaticSolidProblem<'_> {
        StaticSolidProblem::new(&self.mesh, &self.materials[0])
            .with_materials(self.tet_materials())
            .with_supports(&self.supports)
            .with_local_supports(&self.local_supports)
            .with_winkler_supports(&self.winkler_supports)
            .with_mpcs(&self.mpcs, &self.pilots)
            .with_loads(&self.nodal_loads, &self.tractions)
            .with_traction_fields(&self.traction_fields)
    }
}
