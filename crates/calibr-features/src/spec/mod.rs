//! Typed parametric feature specifications and CST-to-feature parser.

mod parse;
mod parse_helpers;
mod sheet_metal;
mod solid;
mod surface;

pub use parse::parse_feature_op;
pub use parse_helpers::parse_entity_anchor;
pub use sheet_metal::{
    SheetBaseFlangeSpec, SheetChainedFlangeSpec, SheetContourFlangeSpec, SheetEdgeFlangeSpec,
    SheetHemSpec, SheetJogSpec,
};
pub use solid::{
    AlignMode, AlignSpec, BodyRole, BooleanKind, BooleanOpSpec, ChamferMode, ChamferOp,
    CircularPatternOp, ConeSpec, DatumAxisSource, DatumAxisSpec, DatumPlaneRef, DatumPlaneSpec,
    DatumPointSource, DatumPointSpec, DraftSpec, DropToWorkplaneSpec, EdgeSelection, EdgeSelector,
    ExtrudeDirection2, ExtrudeEndCondition, ExtrudeOp, FaceSelector, FarSideSeatSpec, FeatureOp,
    FeatureTargetBody, FilletOp, FilletRadiusLaw, GroupSpec, HelixThreadSpec, HoleKindSpec, HoleOp,
    LinearPatternOp, MirrorOp, NurbsLoftEndCondition, NurbsLoftFeatureSpec, NurbsSectionSpec,
    NurbsSweepFeatureSpec, OffsetSolidSpec, PrismSpec, ProfileHoleSpec, ProfileSource, RevolveOp,
    RibSide, RibSpec, ShellSpec, SketchFeatureOp, SketchPlaneSpec, SphereSpec, Text3dSpec,
    ThreadClearancePreset, TorusSpec, VariableFilletSpec, VertexSelector, WedgeSpec,
};
pub use surface::{
    BoundaryContinuitySpec, BoundarySurfaceSpec, LoftSurfaceSpec, SurfaceExtendSideSpec,
    SurfaceExtendSpec, SurfaceKnitSpec, SurfaceTrimSpec, SweepSurfaceSpec, ThickenSpec,
};

#[cfg(test)]
use calibr_model::{BodyId, FeatureId};

#[cfg(test)]
use crate::direct_edit::DirectEditOp;

#[cfg(test)]
#[path = "../spec_tests.rs"]
mod tests;
