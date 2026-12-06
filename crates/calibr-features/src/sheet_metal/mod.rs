//! V-die press-brake sheet metal modeling, true-arc flat patterns, and tooling checks.

pub mod bend_table;
pub mod flange;
pub mod hem_jog;
pub mod relief;
pub mod tooling;
pub mod unfold;
pub mod v2;

pub use bend_table::{
    BendAllowanceModel, BendCalculation, BendTable, BendTableEntry, compute_bend,
};
pub use flange::{BendDirection, FlangeEdge, FlangeSpec, SheetMetalPart, build_sheet_metal_solid};
pub use hem_jog::{
    HemKind, HemSpec, JogSpec, SheetMetalModel, build_sheet_metal_model_solid,
    unfold_sheet_metal_model,
};
pub use relief::{ReliefKind, ReliefValidation, validate_corner_relief};
pub use tooling::{
    BendCollisionReport, BendStepCollision, PunchProfile, VDieProfile, preview_press_brake_sequence,
};
pub use unfold::{BendLine2d, FlatPattern, unfold_sheet_metal};
pub use v2::{
    BendZoneSpan, ChainedFlangeSpec, ChainedSheetMetalPart, ContourFlangeSpec, RebentSheetResult,
    SheetCutout2d, UnbendCutRebendSpec, UnbentSheetState, apply_cutouts_to_unbent_sheet,
    build_chained_sheet_metal_solid, build_contour_flange_solid, eval_unbend_cut_rebend,
    rebend_sheet_metal, recognize_sheet_metal_thickness, unbend_sheet_metal,
    unfold_chained_sheet_metal, unfold_contour_flange,
};
