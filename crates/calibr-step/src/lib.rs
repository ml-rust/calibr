//! Pure-Rust ISO 10303-21 STEP AP214/AP242 parser, writer, and tolerant
//! vendor geometry healing pipeline for Calibr.

pub mod anycad;
pub mod error;
pub mod export;
pub mod heal;
pub mod import;
mod math;
pub mod model;
pub mod nurbs_norm;
pub mod p21;

pub use anycad::{
    AnyCadFaceSignature, AnyCadRebindReport, NORMAL_CONSISTENCY_DOT_MIN,
    extract_solid_face_signatures, rebind_external_step_solids,
};
pub use error::StepError;
pub use export::{export_solid_step, export_step, export_step_assembly};
pub use heal::{HealResult, heal_imported_faces};
pub use import::import_step;
pub use model::{
    StepAssemblyNode, StepBody, StepBodyKind, StepDocument, StepExportConfig, StepImportConfig,
    StepImportReport, StepImportResult, StepLengthUnit, StepOpaqueMetadata, StepPlacement,
    StepPmiAnnotation, StepPmiKind, StepProtocol, StepRgb,
};
pub use nurbs_norm::{
    StepKnotSpec, StepNurbsCurveSpec, StepNurbsSurfaceSpec, compress_knots_to_step,
    normalize_step_nurbs_curve, normalize_step_nurbs_surface, slice_nurbs_curve_to_range,
};
pub use p21::{
    MAX_ENTITIES, MAX_NESTING, P21Entity, P21File, P21Header, P21Record, P21Value, parse_p21,
    write_p21,
};
