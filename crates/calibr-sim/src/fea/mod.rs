//! Body-fitted Tet4/Tet10 structural, modal, thermal, buckling, SIMP topology, and `femr` Hex8 FEA solvers.
//!
//! Tet4/Tet10 static, modal, thermal, and buckling solves, stiffness assembly, and the torque,
//! bearing, and centrifugal load builders run on the `femr` kernel in SI units; this module keeps
//! Calibr's millimeter, megapascal, and newton interface.

mod assembly;
mod bc;
mod h_adaptive;
mod hex8;
mod loads;
mod postprocess;
mod simp;
mod solve;
#[cfg(test)]
mod tests;
mod types;

pub use assembly::{assemble_tet_stiffness_csr, assemble_tet_stiffness_csr_multimaterial};
pub use bc::check_boundary_conditions;
pub(crate) use bc::{
    cartesian_basis_from_csys, check_geometric_rigid_body_modes,
    compute_nodal_normals_from_triangles, resolve_target_geometry,
};
pub use h_adaptive::solve_h_adaptive_static;
pub use hex8::bridge_hex8_static_femr;
pub use loads::{
    build_bearing_nodal_loads, build_centrifugal_nodal_loads, build_torque_nodal_loads,
};
pub(crate) use loads::{
    build_edge_force_nodal_loads, build_point_force_nodal_loads, surface_area_mm2,
    transform_vector_csys,
};
pub use postprocess::{compute_nodal_fos, compute_reaction_equilibrium, probe_point_stress};
pub use simp::solve_simp_topology;
pub use solve::{
    solve_load_cases_and_combinations, solve_static_study, solve_static_study_multimaterial,
    solve_tet_buckling, solve_tet_buckling_multimaterial, solve_tet_buckling_with_cancel,
    solve_tet_modal, solve_tet_modal_multimaterial, solve_tet_modal_with_cancel, solve_tet_static,
    solve_tet_static_multimaterial, solve_tet_static_with_config, solve_tet_thermal,
    solve_tet_thermal_multimaterial, solve_tet_thermal_with_convections,
};
pub use types::{
    BatchStudyResult, BearingProfile, BucklingFeaResult, DirichletBc, FixedTemperatureBc,
    ForceDistribution, HAdaptiveConfig, HAdaptiveResult, HAdaptiveStep, IsotropicMaterial,
    LoadCaseSpec, LoadCombinationKind, LoadCombinationSpec, LoadCsys, LoadSpec, ModalFeaResult,
    NodalLoad, ReactionEquilibriumReport, RemoteCoupling, SimpConfig, SimpResult,
    SparsePreconditioner, StaticFeaResult, StaticSolverConfig, StaticStudyResult,
    StressProbeResult, SupportSpec, SurfaceHeatFlux, SurfaceTraction, TargetGeometry,
    ThermalFeaResult, TieConstraint, TorqueCoupling,
};
