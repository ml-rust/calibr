//! Zero-LLM deterministic trajectory replay compiler emitting CI reports,
//! chaptered VFR video, Markdown guides, voiceover scripts, SRT captions, and `tutorial.json`.

mod artifacts;
mod choreography;
mod compiler;
mod schedule;
#[cfg(test)]
mod tests;

pub use choreography::{project_sketch_uv_to_physical, project_world_to_physical};
pub use compiler::{
    CompileTrajectoryOptions, StepReport, TrajectoryReport, TrajectoryVideoMode,
    compile_trajectory, compile_trajectory_file, validate_no_magic_demo_steps,
};
