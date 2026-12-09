//! 2D parametric constraint sketcher and planar half-edge profile extractor
//! for Calibr.

pub mod constraints;
pub mod diagnostics;
pub mod error;
pub mod geometry;
pub mod icons;
pub mod ids;
pub mod layers;
pub mod ops;
pub mod profile;
pub mod projection;
pub mod scribble;
pub mod snap;
pub mod solver;

pub use constraints::{
    CompiledSketchSystem, SketchConstraint, SketchConstraintEntry, validate_constraint,
};
pub use diagnostics::{
    ConflictKind, ConstraintDiagnostic, EntityDofStatus, SketchDiagnostics, SketchDof,
    analyze_sketch,
};
pub use error::SketchError;
pub use geometry::{
    RecomputeMode, Sketch2d, SketchPlane, SketchPoint2, SketchSegment2, SketchSegmentKind,
};
pub use icons::{ConstraintIcon, IconCullConfig, IconLodTier, compute_constraint_icons};
pub use ids::{
    PointHandle, ProfileRegionId, SketchConstraintId, SketchEntityRef, SketchPointId,
    SketchSegmentId,
};
pub use layers::{BlockDef, BlockInsert, LayerDef, LayerId, LayerTable, LineType};
pub use ops::{extend_segment, fillet_corner, mirror_entities, offset_segments, trim_segment};
pub use profile::{
    ExtractedProfile, apply_profile_boolean_to_sketch, boolean_sketch_profiles, extract_profiles,
};
pub use projection::{ProjectedEdgeRef, project_brep_edge, update_projected_edges};
pub use scribble::fit_scribble_nurbs;
pub use snap::{OsnapConfig, OsnapKind, SnapCandidate, snap_cursor_2d};
pub use solver::{
    DragTarget, SketchSolveReport, SketchSolverConfig, commit_exit, drag_solve, solve_if_immediate,
    solve_sketch,
};
