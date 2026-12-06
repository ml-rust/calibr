//! Structural steel profile catalog, 3D wireframe frame/weldment solid generator,
//! end treatments, and deterministic cut-list BOM for Calibr.

pub mod error;
pub mod frame;
pub mod profiles;

pub use error::FrameError;
pub use frame::{
    BuiltFrameMember, CutListBom, CutListItem, EndTreatment, FrameAssembly, FrameMemberSpec,
    ProfileBarTotal, build_frame_assembly, generate_cut_list,
};
pub use profiles::{
    STEEL_DENSITY_KG_M3, SectionProperties, SteelProfileDims, SteelProfileKind, SteelProfileSpec,
    build_profile_2d, lookup_profile, standard_profile_catalog,
};
