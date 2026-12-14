//! Three-tier CAD-to-FEA simulation suite for Calibr: immersed GPU Finite Cell Method (FCM),
//! body-fitted `Tet4`/`Tet10` static, modal, thermal, buckling, orthotropic, thermo-mechanical,
//! elastoplastic, plane-contact, multi-body contact, and bolt preload solvers on the `femr`
//! kernel,
//! SIMP topology optimization on `numr`,
//! `femr` Hex8 bridge, Gmsh/Inp analyst handoff, live GPU DFM linter, and Monte Carlo tolerance stack-up.

pub mod constitutive;
pub mod dfm;
pub mod error;
pub mod fcm;
pub mod fea;
mod femr_bridge;
pub mod handoff;
pub mod mesher;
pub mod multiphysics;
pub mod nonlinear;
pub mod orthotropic;
pub mod print_preflight;
pub mod thermomech;
pub mod tolerance;

pub use constitutive::{HyperelasticModel, HyperelasticResponse, evaluate_hyperelastic};

pub use dfm::{
    DfmConfig, DfmFinding, DfmFindingKind, DfmReport, MoldFaceZone, MoldToolingReport,
    PartingLineLoop, analyze_mold_tooling, run_dfm_check,
};
pub use error::{CsrMatrix, SimError};
pub use fcm::{FcmBoundaryCondition, FcmConfig, FcmResult, solve_immersed_fcm};
pub use fea::{
    BatchStudyResult, BearingProfile, BucklingFeaResult, DirichletBc, FixedTemperatureBc,
    ForceDistribution, HAdaptiveConfig, HAdaptiveResult, HAdaptiveStep, IsotropicMaterial,
    LoadCaseSpec, LoadCombinationKind, LoadCombinationSpec, LoadCsys, LoadSpec, ModalFeaResult,
    NodalLoad, ReactionEquilibriumReport, RemoteCoupling, SimpConfig, SimpResult,
    SparsePreconditioner, StaticFeaResult, StaticSolverConfig, StaticStudyResult,
    StressProbeResult, SupportSpec, SurfaceHeatFlux, SurfaceTraction, TargetGeometry,
    ThermalFeaResult, TieConstraint, TorqueCoupling, assemble_tet_stiffness_csr,
    assemble_tet_stiffness_csr_multimaterial, bridge_hex8_static_femr, build_bearing_nodal_loads,
    build_centrifugal_nodal_loads, build_torque_nodal_loads, check_boundary_conditions,
    compute_nodal_fos, compute_reaction_equilibrium, probe_point_stress, solve_h_adaptive_static,
    solve_load_cases_and_combinations, solve_simp_topology, solve_static_study,
    solve_static_study_multimaterial, solve_tet_buckling, solve_tet_buckling_multimaterial,
    solve_tet_buckling_with_cancel, solve_tet_modal, solve_tet_modal_multimaterial,
    solve_tet_modal_with_cancel, solve_tet_static, solve_tet_static_multimaterial,
    solve_tet_static_with_config, solve_tet_thermal, solve_tet_thermal_multimaterial,
    solve_tet_thermal_with_convections,
};
pub use handoff::{export_gmsh_msh41, export_inp};
pub use mesher::{
    AnalysisImprintMap, ElementOrder, LocalizedRegionSpec, MeshControlRegion, MeshControlSpec,
    MeshQualityReport, MeshSizingField, SizingSource, StudyKind, TetMesh, defeature_for_fea,
    generate_tet_mesh_from_box, generate_tet_mesh_from_solid, generate_tet_mesh_with_controls,
};
pub use multiphysics::{
    Beam3dElement, BeamShellStaticResult, BoltPreloadResult, BoltPreloadSpec, ContactPairResult,
    ContactPairSpec, ContactSolverConfig, ContactStaticResult, ContactStatus, DirichletBc6,
    ElastoplasticConfig, ElastoplasticFeaResult, LoadStepSummary, NodalLoad6, PlasticMaterial,
    ShellPressureLoad, ShellTri3Element, solve_beam_shell_static, solve_bolt_preload_static,
    solve_bolt_preload_static_multimaterial, solve_contact_static,
    solve_contact_static_multimaterial, solve_tet_elastoplastic,
};
pub use nonlinear::{
    ContactPlane, ContactResult, ElastoPlasticResult, NonlinearSolverConfig,
    PlasticMaterial as NonlinearPlasticMaterial, solve_tet_contact,
    solve_tet_elastoplastic as solve_tet_elastoplastic_nonlinear,
};
pub use orthotropic::{
    FatigueSpec, OrthotropicFeaResult, OrthotropicMaterial, compute_goodman_safety_factor,
    solve_tet_orthotropic_static,
};
pub use print_preflight::{
    BodyPreflightFinding, PrintBodyInput, PrintPreflightConfig, PrintPreflightReport,
    analyze_print_preflight,
};
pub use thermomech::{
    ConvectionBc, ThermalMechanicalSpec, ThermoMechanicalResult, solve_tet_thermomechanical,
};
pub use tolerance::{
    DistributionKind, MonteCarloResult, RssResult, StackDimension, StackSpec, compute_rss,
    run_monte_carlo,
};
