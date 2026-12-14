//! Strict kernel boundary isolating all `cadr::brep` arena, topology, and transform operations.

mod booleans;
mod helpers;
mod offset_thicken;
mod primitives;
mod sheet_metal;
mod solid;
mod surface;
mod transform;

#[path = "../kernel_fallback.rs"]
mod fallback;

pub use booleans::{
    kernel_boolean, kernel_boolean_multi, kernel_chamfer, kernel_draft, kernel_fillet,
    kernel_helix_thread, kernel_nurbs_loft, kernel_nurbs_sweep, kernel_rib, kernel_shell,
    kernel_sweep_profile_along_chain, kernel_variable_fillet,
};
pub use helpers::{
    HistoryRoleKind, enrich_step_history, kernel_combine_mass, propagate_tangent_chain,
    retarget_direct_edit_history,
};
pub use offset_thicken::{
    kernel_offset_curved_face, kernel_offset_open_shell, kernel_offset_solid, kernel_thicken,
};
pub use primitives::{
    kernel_cone, kernel_extrude, kernel_extrude_cylinder_or_ring, kernel_extrude_drafted,
    kernel_hole, kernel_prism, kernel_revolve, kernel_sphere, kernel_teardrop_hole, kernel_text3d,
    kernel_torus, kernel_wedge, make_thin_wall_profile, profile2d_to_nurbs_section,
    text3d_analytical_volume,
};
pub use solid::{CylinderFaceInfo, KernelSolid, bboxes_overlap, shift_profile_along_normal};
pub use surface::{
    kernel_boundary_surface, kernel_loft_surface, kernel_surface_extend, kernel_surface_knit,
    kernel_surface_trim, kernel_sweep_surface,
};
pub use transform::{KernelTransform, transform_solid};

pub(crate) use booleans::kernel_sweep_profile_chain_solid;
pub(crate) use helpers::hash_mass_properties;
pub(crate) use primitives::{
    build_far_side_seat_cutter_solid, build_hole_cutter_solid, build_teardrop_cutter_solid,
    kernel_far_side_seat,
};
pub(crate) use sheet_metal::{
    SheetBaseEdgeSeg, SheetFlangePatch, kernel_assemble_sheet_metal_solid, kernel_sew_flush_solids,
};

use helpers::{add3, dot3, norm3, orthonormal_basis_from_normal, scale3, sub3};

use crate::error::FeatureError;

#[cfg(test)]
use std::collections::{BTreeMap, BTreeSet};
#[cfg(test)]
use std::f64::consts::TAU;

#[cfg(test)]
use cadr::brep::{
    BooleanOp, BoundaryContinuity, BrepModel, Curve, ExtrudeConfig, OriginFeature, PathChain,
    Profile2d, ProfileLoop2d, ProfileSegment2d, SolidId, Surface, TessellationLod, TriangleBvh,
};
#[cfg(test)]
use calibr_model::BodyId;
#[cfg(test)]
use helpers::{build_spine_nurbs_curve, cross3};
#[cfg(test)]
use surface::{collect_boundary_continuity_constraints, partition_connected_face_components};

#[cfg(test)]
use crate::spec::{
    BoundaryContinuitySpec, BoundarySurfaceSpec, HelixThreadSpec, LoftSurfaceSpec,
    NurbsLoftEndCondition, SurfaceKnitSpec, SurfaceTrimSpec, SweepSurfaceSpec, ThickenSpec,
};

#[cfg(test)]
#[path = "../kernel_tests.rs"]
mod tests;
