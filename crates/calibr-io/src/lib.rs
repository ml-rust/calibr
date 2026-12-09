//! Mesh (STL, 3MF, OBJ, glTF), 2D vector (true-arc DXF, SVG), and URDF interchange
//! for Calibr.

pub mod dxf;
pub mod dxf_import;
pub mod error;
pub mod f3d;
pub mod fcstd;
pub mod gltf;
pub mod iges;
pub mod kicad;
mod math;
pub mod model;
pub mod obj;
pub mod step;
pub mod stl;
pub mod svg;
pub mod three_dm;
pub mod threemf;
pub mod urdf;

pub use dxf::{
    DxfBlockDef, DxfBlockInsert, DxfDocument, DxfEntity, DxfExportConfig, DxfLayerDef,
    DxfLinetypeDef, DxfLwVertex, export_dxf_document, export_dxf_profiles, import_dxf_document,
    import_dxf_profiles,
};
pub use dxf_import::{
    ImportedSketch2d, SketchImportEntity, SketchPolylineVertex, import_dxf_sketch,
    import_svg_sketch,
};
pub use error::IoError;
pub use f3d::{F3dDocument, F3dFeatureEntry, F3dFeatureKind, f3d_to_brep, import_f3d_bytes};
pub use fcstd::{
    FcstdDocument, FcstdObject, FcstdObjectKind, FcstdPlacement, fcstd_to_brep, import_fcstd_bytes,
};
pub use gltf::{GltfSceneNode, export_glb, export_glb_scene, import_glb};
pub use iges::{
    IgesConfig, IgesImportReport, export_iges, export_solid_iges, import_iges,
    import_iges_with_config,
};
pub use kicad::{
    KicadBoard, KicadComponent, KicadCopperPad, KicadDrillHole, KicadKeepoutZone,
    KicadOutlineEntity, import_kicad_pcb, kicad_board_to_brep,
};
pub use model::{ExportFormat, ForeignMetadata, IoColorRgba, IoMesh, IoUnit, PbrMaterial};
pub use obj::{export_obj, import_obj};
pub use step::{
    PmiAnnotationSet, PmiDatum, PmiDatumRef, PmiFaceTarget, PmiMaterialModifier, PmiTolerance,
    PmiToleranceKind, export_step_with_pmi, export_step_with_pmi_anchors, import_step,
};
pub use stl::{
    StlFormat, StlImportReport, export_stl_ascii, export_stl_binary, import_stl,
    import_stl_with_report,
};
pub use svg::{SvgExportConfig, export_svg_profiles, import_svg_profiles};
pub use three_dm::{
    ThreeDmDocument, ThreeDmLayer, export_minimal_3dm, import_3dm_bytes,
    write_minimal_3dm_v7_test_bytes,
};
pub use threemf::{ThreeMfConfig, export_3mf, import_3mf};
pub use urdf::{UrdfBundle, UrdfJointKind, UrdfJointSpec, UrdfLinkSpec, export_urdf_robot};
