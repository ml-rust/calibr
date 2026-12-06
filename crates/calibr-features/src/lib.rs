//! Multi-body 3D feature modeling, direct-edit delta operations, patterns, and
//! deterministic configuration evaluation for Calibr.

pub mod direct_edit;
pub mod error;
pub mod evaluator;
pub mod kernel;
pub mod pattern;
pub mod sheet_metal;
pub mod spec;

pub use direct_edit::{DirectEditOp, apply_direct_edit};
pub use error::FeatureError;
pub use evaluator::{
    BodyState, EvaluatorConfig, PartEvaluation, evaluate_document, evaluate_document_with_ops,
};
pub use kernel::{
    HistoryRoleKind, KernelSolid, KernelTransform, bboxes_overlap, enrich_step_history,
    kernel_boolean, kernel_boolean_multi, kernel_chamfer, kernel_combine_mass, kernel_extrude,
    kernel_fillet, kernel_hole, kernel_nurbs_loft, kernel_nurbs_sweep, kernel_offset_solid,
    kernel_revolve, kernel_shell, kernel_variable_fillet, retarget_direct_edit_history,
    shift_profile_along_normal, transform_solid,
};
pub use pattern::{PatternResult, eval_circular_pattern, eval_linear_pattern, eval_mirror_feature};
/// Re-exported `rayon` parallel runtime primitives when feature `rayon` is enabled.
#[cfg(feature = "rayon")]
pub use rayon;
pub use sheet_metal::{
    BendAllowanceModel, BendCalculation, BendCollisionReport, BendDirection, BendLine2d,
    BendStepCollision, BendTable, BendTableEntry, FlangeEdge, FlangeSpec, FlatPattern,
    PunchProfile, ReliefKind, ReliefValidation, SheetMetalPart, VDieProfile,
    build_sheet_metal_solid, compute_bend, preview_press_brake_sequence, unfold_sheet_metal,
    validate_corner_relief,
};
pub use spec::{
    BooleanKind, BooleanOpSpec, ChamferOp, CircularPatternOp, EdgeSelection, EdgeSelector,
    ExtrudeOp, FaceSelector, FeatureOp, FeatureTargetBody, FilletOp, FilletRadiusLaw, HoleKindSpec,
    HoleOp, LinearPatternOp, MirrorOp, NurbsLoftEndCondition, NurbsLoftFeatureSpec,
    NurbsSectionSpec, NurbsSweepFeatureSpec, OffsetSolidSpec, ProfileSource, RevolveOp, ShellSpec,
    SketchFeatureOp, SketchPlaneSpec, VariableFilletSpec, parse_entity_anchor, parse_feature_op,
};
