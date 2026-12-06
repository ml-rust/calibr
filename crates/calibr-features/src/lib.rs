//! Multi-body 3D feature modeling, direct-edit delta operations, patterns, and
//! deterministic configuration evaluation for Calibr.

mod checkpoint;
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
    BodyState, DatumAxis, DatumPlane, DatumPoint, EvaluatorConfig, PartEvaluation, RegenCacheStats,
    evaluate_document, evaluate_document_with_ops, evaluate_document_with_ops_and_store,
    evaluate_document_with_store,
};
pub use kernel::{
    CylinderFaceInfo, HistoryRoleKind, KernelSolid, KernelTransform, bboxes_overlap,
    enrich_step_history, kernel_boolean, kernel_boolean_multi, kernel_chamfer, kernel_combine_mass,
    kernel_cone, kernel_draft, kernel_extrude, kernel_extrude_cylinder_or_ring, kernel_fillet,
    kernel_helix_thread, kernel_hole, kernel_nurbs_loft, kernel_nurbs_sweep, kernel_offset_solid,
    kernel_prism, kernel_revolve, kernel_rib, kernel_shell, kernel_sphere, kernel_text3d,
    kernel_torus, kernel_variable_fillet, kernel_wedge, retarget_direct_edit_history,
    shift_profile_along_normal, text3d_analytical_volume, transform_solid,
};
pub use pattern::{PatternResult, eval_circular_pattern, eval_linear_pattern, eval_mirror_feature};
/// Re-exported `rayon` parallel runtime primitives when feature `rayon` is enabled.
#[cfg(feature = "rayon")]
pub use rayon;
pub use sheet_metal::{
    BendAllowanceModel, BendCalculation, BendCollisionReport, BendDirection, BendLine2d,
    BendStepCollision, BendTable, BendTableEntry, FlangeEdge, FlangeSpec, FlatPattern, HemKind,
    HemSpec, JogSpec, PunchProfile, ReliefKind, ReliefValidation, SheetMetalModel, SheetMetalPart,
    VDieProfile, build_sheet_metal_model_solid, build_sheet_metal_solid, compute_bend,
    preview_press_brake_sequence, unfold_sheet_metal, unfold_sheet_metal_model,
    validate_corner_relief,
};
pub use spec::{
    AlignMode, AlignSpec, BodyRole, BooleanKind, BooleanOpSpec, ChamferOp, CircularPatternOp,
    ConeSpec, DatumAxisSource, DatumAxisSpec, DatumPlaneRef, DatumPlaneSpec, DatumPointSource,
    DatumPointSpec, DraftSpec, DropToWorkplaneSpec, EdgeSelection, EdgeSelector, ExtrudeOp,
    FaceSelector, FeatureOp, FeatureTargetBody, FilletOp, FilletRadiusLaw, GroupSpec,
    HelixThreadSpec, HoleKindSpec, HoleOp, LinearPatternOp, MirrorOp, NurbsLoftEndCondition,
    NurbsLoftFeatureSpec, NurbsSectionSpec, NurbsSweepFeatureSpec, OffsetSolidSpec, PrismSpec,
    ProfileSource, RevolveOp, RibSide, RibSpec, SheetBaseFlangeSpec, SheetEdgeFlangeSpec,
    SheetHemSpec, SheetJogSpec, ShellSpec, SketchFeatureOp, SketchPlaneSpec, SphereSpec,
    Text3dSpec, TorusSpec, VariableFilletSpec, WedgeSpec, parse_entity_anchor, parse_feature_op,
};
