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
pub mod sheet;
mod util;
pub mod view;
pub mod xref;

pub use anchor::{DrawingAnchor, ResolvedAnchor2d, resolve_anchor};
pub use annotations::{
    AssociativeDimension, BomBalloon, BomTable, BomTableRow, ChainDimension, CosmeticThread,
    DimensionKind, DrawingSheet, EcoTriangle, GdtAnnotation, HoleTable, HoleTableEntry,
    LayDirection, MultiLeader, OrdinateAxis, OrdinateDimension, PartMetadata, ResolvedDimGraphic,
    ResolvedSheetCache, RevisionCloud, RevisionRow, SheetSize, SurfaceFinishCallout, TextAlignment,
    TextNote, ThreadSide, WeldKind, WeldSide, WeldSymbol, build_hole_table,
};
pub use error::DrawError;
pub use export_dxf::export_sheet_dxf;
pub use export_pdfa::{export_sheet_pdfa2b, export_sheets_pdfa2b};
pub use export_svg::export_sheet_svg;
pub use gdt::{
    DatumRef, DatumTargetCallout, FcfCell, FeatureControlFrame, GdtCharacteristic, GdtSymbol,
    MaterialCondition, ToleranceModifier, render_datum_target_dxf, render_datum_target_svg,
    render_fcf_dxf, render_fcf_svg,
};
pub use iso286::{FitClass, FitKind, FitResult, lookup_iso286_fit};
pub use sheet::{CtbPenStyle, CtbPlotStyle, XrefSheet};
pub use view::{
    DrawingCurve, DrawingLayer, HlrFilter, OrthoDirection, ProjectedView, ProjectionStandard,
    ViewCurve2d, ViewSpec, project_detail_view, project_view, recommended_ortho_origin_mm,
};
pub use xref::{
    DraftingEntity, XrefAttachment, XrefError, XrefJsonDocument, XrefStatus, load_xref_from_path,
    reload_changed_xrefs, resolve_xrefs,
};
