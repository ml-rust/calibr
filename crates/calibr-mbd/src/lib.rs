//! Rigid-body multi-body dynamics (RK4 constrained Newton-Euler DAE solver,
//! exportable `calibr-sim` joint reaction loads) and collision-aware exploded
//! assembly storyboards for Calibr.

pub mod dynamics;
pub mod error;
pub mod storyboard;

pub use dynamics::{
    JointMotorKind, JointMotorSpec, JointReactionForce, MbdSimulationResult, MbdSystem,
    MbdTimeStep, RigidBodySpec, simulate_mbd,
};
pub use error::MbdError;
pub use storyboard::{
    EasingKind, StoryboardKeyframe, StoryboardPartSpec, StoryboardSequence,
    build_collision_aware_exploded_storyboard,
};
