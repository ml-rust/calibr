//! Multi-body 3D feature modeling, direct-edit delta operations, patterns, and
//! deterministic configuration evaluation for Calibr.

mod checkpoint;
pub mod direct_edit;
pub mod error;
pub mod evaluator;
pub mod hole_standards;
pub mod kernel;
pub mod pattern;
pub mod sheet_metal;
pub mod spec;

pub use direct_edit::{DirectEditOp, apply_direct_edit};
pub use error::FeatureError;
pub use evaluator::{
    BodyState, DatumAxis, DatumPlane, DatumPoint, EvaluatorConfig, PartEvaluation, RegenCacheStats,
    TappedHoleMetadata, evaluate_document, evaluate_document_with_ops,
    evaluate_document_with_ops_and_store, evaluate_document_with_store,
};
pub use hole_standards::{
    ANSI_UNIFIED_ROWS, HoleFitClass, HoleStandardKind, HoleStandardRef, HoleStandardRow,
    HoleStandardSystem, ISO_METRIC_ROWS, lookup_row, lookup_row_any, resolve_hole_standard_spec,
    rows_for_system, standard_sizes,
};
pub use kernel::{
    CylinderFaceInfo, HistoryRoleKind, KernelSolid, KernelTransform, bboxes_overlap,
    enrich_step_history, kernel_boolean, kernel_boolean_multi, kernel_boundary_surface,
    kernel_chamfer, kernel_combine_mass, kernel_cone, kernel_draft, kernel_extrude,
    kernel_extrude_cylinder_or_ring, kernel_extrude_drafted, kernel_fillet, kernel_helix_thread,
    kernel_hole, kernel_loft_surface, kernel_nurbs_loft, kernel_nurbs_sweep,
    kernel_offset_curved_face, kernel_offset_open_shell, kernel_offset_solid, kernel_prism,
    kernel_revolve, kernel_rib, kernel_shell, kernel_sphere, kernel_surface_extend,
    kernel_surface_knit, kernel_surface_trim, kernel_sweep_profile_along_chain,
    kernel_sweep_surface, kernel_teardrop_hole, kernel_text3d, kernel_thicken, kernel_torus,
    kernel_variable_fillet, kernel_wedge, make_thin_wall_profile, profile2d_to_nurbs_section,
    propagate_tangent_chain, retarget_direct_edit_history, shift_profile_along_normal,
    text3d_analytical_volume, transform_solid,
};
pub use pattern::{
    PatternResult, eval_circular_pattern, eval_circular_pattern_with_skips, eval_linear_pattern,
    eval_linear_pattern_grid, eval_mirror_feature,
};
/// Re-exported `rayon` parallel runtime primitives when feature `rayon` is enabled.
#[cfg(feature = "rayon")]
pub use rayon;
pub use sheet_metal::{
    BendAllowanceModel, BendCalculation, BendCollisionReport, BendDirection, BendLine2d,
    BendStepCollision, BendTable, BendTableEntry, BendZoneSpan, ChainedFlangeSpec,
    ChainedSheetMetalPart, ContourFlangeSpec, FlangeEdge, FlangeSpec, FlatPattern, HemKind,
    HemSpec, JogSpec, PunchProfile, RebentSheetResult, ReliefKind, ReliefValidation, SheetCutout2d,
    SheetMetalModel, SheetMetalPart, UnbendCutRebendSpec, UnbentSheetState, VDieProfile,
    apply_cutouts_to_unbent_sheet, build_chained_sheet_metal_solid, build_contour_flange_solid,
    build_sheet_metal_model_solid, build_sheet_metal_solid, compute_bend, eval_unbend_cut_rebend,
    preview_press_brake_sequence, rebend_sheet_metal, recognize_sheet_metal_thickness,
    unbend_sheet_metal, unfold_chained_sheet_metal, unfold_contour_flange, unfold_sheet_metal,
    unfold_sheet_metal_model, validate_corner_relief,
};
pub use spec::{
    AlignMode, AlignSpec, BodyRole, BooleanKind, BooleanOpSpec, BoundaryContinuitySpec,
    BoundarySurfaceSpec, ChamferMode, ChamferOp, CircularPatternOp, ConeSpec, DatumAxisSource,
    DatumAxisSpec, DatumPlaneRef, DatumPlaneSpec, DatumPointSource, DatumPointSpec, DraftSpec,
    DropToWorkplaneSpec, EdgeSelection, EdgeSelector, ExtrudeDirection2, ExtrudeEndCondition,
    ExtrudeOp, FaceSelector, FarSideSeatSpec, FeatureOp, FeatureTargetBody, FilletOp,
    FilletRadiusLaw, GroupSpec, HelixThreadSpec, HoleKindSpec, HoleOp, LinearPatternOp,
    LoftSurfaceSpec, MirrorOp, NurbsLoftEndCondition, NurbsLoftFeatureSpec, NurbsSectionSpec,
    NurbsSweepFeatureSpec, OffsetSolidSpec, PrismSpec, ProfileHoleSpec, ProfileSource, RevolveOp,
    RibSide, RibSpec, SheetBaseFlangeSpec, SheetChainedFlangeSpec, SheetContourFlangeSpec,
    SheetEdgeFlangeSpec, SheetHemSpec, SheetJogSpec, ShellSpec, SketchFeatureOp, SketchPlaneSpec,
    SphereSpec, SurfaceExtendSideSpec, SurfaceExtendSpec, SurfaceKnitSpec, SurfaceTrimSpec,
    SweepSurfaceSpec, Text3dSpec, ThickenSpec, ThreadClearancePreset, TorusSpec,
    VariableFilletSpec, VertexSelector, WedgeSpec, parse_entity_anchor, parse_feature_op,
};
