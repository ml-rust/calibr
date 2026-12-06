//! Instanced assembly scene graph, cluster-parallel `SE(3)` Lie-algebra mate solver,
//! standard hardware library, exact B-Rep interference/clearance, Git-diffable BOMs,
//! exploded views, and URDF kinematics export.

pub mod bom;
pub mod error;
pub mod exploded;
pub mod hardware;
pub mod ids;
pub mod interference;
pub mod mate;
mod math;
pub mod scene;
pub mod solver;
pub mod urdf_export;

pub use bom::{BomDiff, BomKind, BomLine, BomTable, diff_boms, generate_ebom, generate_mbom};
pub use error::AssemblyError;
pub use exploded::{ExplodedResult, ExplodedStep, ExplodedView, compute_exploded_view};
pub use hardware::{HardwareKind, HardwareSpec, auto_size_shcs_for_hole, generate_hardware_solid};
pub use ids::{ComponentId, ExplodedStepId, InstanceId, JointId, MateId};
pub use interference::{
    ClearanceViolation, InterferenceConfig, InterferenceHit, InterferenceReport,
    check_interference_and_clearance,
};
pub use mate::{KinematicJoint, KinematicJointKind, MateFrame, MateKind, MateSpec};
pub use scene::{
    AssemblyScene, ComponentDef, CotsMassOverride, InstanceNode, PartMetadata, RteInstanceMatrix,
    Se3,
};
pub use solver::{
    AssemblySolveReport, MateSolverConfig, SolvedAssembly, solve_assembly, solve_kinematic_motion,
};
pub use urdf_export::export_assembly_urdf;
