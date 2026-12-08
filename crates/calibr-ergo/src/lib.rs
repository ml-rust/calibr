//! CAD ergonomic analysis for Calibr: public-domain ANSUR II multivariate anthropometry,
//! 17-joint skeleton with 7-DOF Levenberg-Marquardt arm IK, SAE J826/J941 eyellipse and BVH
//! sightline occlusion, exact RULA/REBA/Revised NIOSH (1991) scoring, sphere-to-mesh clearance,
//! and 3D viewport overlays.

pub mod anthropometry;
pub mod clearance;
pub mod kinematics;
pub mod overlay;
pub mod scoring;
pub mod vision;

pub use anthropometry::{Anthropometry, ManikinProfile, ManikinSpec, PostureMode, Sex};
pub use clearance::{ClearanceResult, evaluate_sphere_clearance};
pub use kinematics::{
    ArmAngles, ArmIkResult, ArmSide, BalanceResult, ManikinSkeleton, ReachEnvelope,
    evaluate_balance, evaluate_reach, solve_arm_ik,
};
pub use overlay::build_manikin_overlays;
pub use scoring::{
    CouplingQuality, NioshLiftInput, NioshResult, RebaInput, RebaResult, RulaInput, RulaResult,
    evaluate_niosh_lift, evaluate_reba, evaluate_rula,
};
pub use vision::{
    Eyellipse, SaeJ826Package, SightlineResult, compute_sae_j826_eyellipse, evaluate_sightline,
};
