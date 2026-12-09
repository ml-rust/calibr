//! Reusable end-to-end CAD/CAE/CAM/Drawing benchmark harness and projects for Calibr.

pub mod cam_overlay;
pub mod draw_render;
pub mod error;
pub mod framework;
pub mod projects;

pub use cam_overlay::{
    indexed_operations_overlay_lines, indexed_operations_segments, toolpath_operation_segments,
    toolpath_operations_overlay_lines,
};
pub use draw_render::{DrawRenderOptions, drawing_sheet_to_render};
pub use error::BenchError;
pub use framework::{
    AssertionResult, BenchProject, BenchReport, BenchRunOutput, BenchShotSpec, BenchWorldCallout,
    RubricCriterion, RubricScorecard, StageTiming, WorkspaceKind, find_project, registry,
};
pub use projects::impeller::ImpellerBenchProject;
