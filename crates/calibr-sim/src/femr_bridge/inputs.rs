//! Calibr-to-`femr` input conversions: unit factors, error mapping, meshes, materials, supports,
//! loads, contact pairs, bolts, and the converted study inputs.

use std::sync::atomic::AtomicBool;

use femr::FemrError;
use femr::core::{
    FixedTemperature, SolidMaterial, SolidNodalLoad, SolidSupport, SurfaceConvection,
    SurfaceHeatFlux as FemrSurfaceHeatFlux, SurfaceTraction as FemrSurfaceTraction, TetElements,
    TetMesh as FemrTetMesh,
};
use femr::material::{
    FatigueSpec as FemrFatigueSpec, J2Plasticity, MaterialError, MaterialOrientation, Matrix6,
    OrthotropicMaterial as FemrOrthotropicMaterial, TsaiWuStrengths,
};
use femr::solver::{
    BoltSpec, ContactPair, FcmBoundaryCondition as FemrFcmBoundaryCondition, RigidContactPlane,
    TetMaterials, TetStructuralProblem,
};
use numr::dtype::DType;
use numr::runtime::Runtime;

use crate::error::{SimError, check_cancelled, check_float_dtype};
use crate::fcm::FcmBoundaryCondition;
use crate::fea::{
    DirichletBc, FixedTemperatureBc, IsotropicMaterial, NodalLoad, SurfaceHeatFlux,
    SurfaceTraction, check_geometric_rigid_body_modes,
};
use crate::mesher::{ElementOrder, TetMesh};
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
