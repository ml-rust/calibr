//! Associative shop-ready 2D manufacturing drawings, ISO 286 fits, hole tables,
//! cosmetic threads, GD&T/MBD, and multi-layer SVG / AC1015 DXF / PDF/A-2b exporters.

pub mod anchor;
pub mod annotations;
pub mod error;
pub mod export_dxf;
pub mod export_pdfa;
pub mod export_svg;
pub mod gdt;
pub mod iso286;
mod util;
pub mod view;

pub use anchor::{DrawingAnchor, ResolvedAnchor2d, resolve_anchor};
pub use annotations::{
    AssociativeDimension, BomBalloon, CosmeticThread, DimensionKind, DrawingSheet, EcoTriangle,
    GdtAnnotation, HoleTable, HoleTableEntry, PartMetadata, ResolvedDimGraphic, ResolvedSheetCache,
    RevisionCloud, RevisionRow, SheetSize, ThreadSide, build_hole_table,
};
pub use error::DrawError;
pub use export_dxf::export_sheet_dxf;
pub use export_pdfa::export_sheet_pdfa2b;
pub use export_svg::export_sheet_svg;
pub use gdt::{DatumRef, FeatureControlFrame, GdtCharacteristic, ToleranceModifier};
pub use iso286::{FitClass, FitKind, FitResult, lookup_iso286_fit};
pub use view::{
    DrawingCurve, DrawingLayer, HlrFilter, OrthoDirection, ProjectedView, ProjectionStandard,
    ViewCurve2d, ViewSpec, project_detail_view, project_view, recommended_ortho_origin_mm,
};
