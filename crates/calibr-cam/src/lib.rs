//! CNC CAM toolpath generation (2.5D milling, 3+2/5-axis surface finishing, lathe turning),
//! uniform dexel stock removal verification, and modal G-code post-processors for Calibr.

pub mod brep_features;
pub mod collision;
pub mod dexel;
pub mod error;
pub mod indexed;
pub mod post;
pub mod toolpath;
pub mod tools;

pub use brep_features::{
    BrepHoleFeature, BrepMachiningFeatures, BrepPocketFeature, extract_brep_machining_features,
};
pub use collision::{
    CollisionReport, DEFAULT_HOLDER_LENGTH_MM, check_indexed_collisions, check_toolpath_collisions,
};
pub use dexel::{
    DexelGrid, GougeReport, verify_indexed_operation_gouges,
    verify_indexed_operation_gouges_with_runtime, verify_toolpath_gouges,
    verify_toolpath_gouges_with_runtime,
};
pub use error::CamError;
pub use indexed::{
    IndexedOperation, IndexedWorkPlane, build_indexed_world_operations, safe_retract_transition,
};
pub use post::{
    GcodeLintReport, GcodeSummary, PostDialect, lint_gcode_safety, post_process_gcode,
    post_process_indexed_gcode, validate_gcode,
};
pub use toolpath::{
    AdaptivePocketConfig, CamProgram, Contour2dConfig, ContourSide, DrillCycleConfig, DrillHole,
    LatheProfilePoint, LatheTurningConfig, MachiningPlane, OperationKind, ParallelFinishConfig,
    ToolMove, ToolpathOperation, TriangleSurface, Z_AXIS, generate_adaptive_pocket,
    generate_contour_2d, generate_drill_cycles, generate_lathe_turning,
    generate_parallel_surface_finish,
};
pub use tools::{StockSpec, ToolKind, ToolSpec, WorkCoordinateSystem, WorkOffset};
