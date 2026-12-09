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
pub(crate) use bc::check_geometric_rigid_body_modes;
pub use h_adaptive::solve_h_adaptive_static;
pub use hex8::bridge_hex8_static_femr;
pub use loads::{
    build_bearing_nodal_loads, build_centrifugal_nodal_loads, build_torque_nodal_loads,
};
pub use postprocess::{compute_nodal_fos, compute_reaction_equilibrium, probe_point_stress};
pub use simp::solve_simp_topology;
pub use solve::{
    solve_tet_buckling, solve_tet_buckling_with_cancel, solve_tet_modal,
    solve_tet_modal_with_cancel, solve_tet_static, solve_tet_static_with_config, solve_tet_thermal,
};
pub use types::{
    BucklingFeaResult, DirichletBc, FixedTemperatureBc, HAdaptiveConfig, HAdaptiveResult,
    HAdaptiveStep, IsotropicMaterial, ModalFeaResult, NodalLoad, ReactionEquilibriumReport,
    SimpConfig, SimpResult, SparsePreconditioner, StaticFeaResult, StaticSolverConfig,
    StressProbeResult, SurfaceHeatFlux, SurfaceTraction, ThermalFeaResult,
};
