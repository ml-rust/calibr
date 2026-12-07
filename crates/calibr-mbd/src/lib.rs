//! Rigid-body multi-body dynamics (RK4 constrained Newton-Euler DAE solver,
//! exportable `calibr-sim` joint reaction loads) and collision-aware exploded
//! assembly storyboards for Calibr.

pub mod contact;
pub mod dynamics;
pub mod error;
pub mod storyboard;

pub use contact::{
    CatchBinSpec, ContactBodySpec, ContactForceSample, ContactSceneSpec, ContactShape,
    ContactSimConfig, ContactSimResult, ContactTrajectoryStep, JamReport, PoseScale, RampSlot,
    StaticColliderSpec, m_to_mm, mm_to_m, pose_m_to_mm, pose_mm_to_m, simulate_contact_scene,
    so3_exp,
};
pub use dynamics::{
    JointMotorKind, JointMotorSpec, JointReactionForce, MbdSimulationResult, MbdSystem,
    MbdTimeStep, RigidBodySpec, simulate_mbd,
};
pub use error::MbdError;
pub use storyboard::{
    EasingKind, StoryboardKeyframe, StoryboardPartSpec, StoryboardSequence,
    build_collision_aware_exploded_storyboard,
};
