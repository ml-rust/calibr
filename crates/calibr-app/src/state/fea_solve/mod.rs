//! Static FEA solve input/output and the solve driver.

mod mesh_and_bcs;
mod multibody;
mod solvers;

#[cfg(test)]
pub(crate) use mesh_and_bcs::build_bcs_and_loads_for_mesh_with_geom;
#[cfg(any(test, feature = "video-export"))]
pub(crate) use mesh_and_bcs::face_anchor_and_normal;
pub(super) use mesh_and_bcs::mesh_aabb;
#[cfg(test)]
pub(super) use mesh_and_bcs::select_boundary_nodes_with_box;
pub(crate) use mesh_and_bcs::{
    FaceLoadGeometry, build_bcs_and_loads_for_candidate, extract_face_anchor_for_set,
    extract_face_boundary_box, face_geometry_metrics,
};
pub(crate) use solvers::{
    FeaSolveInput, FeaSolveOutput, SimMeshInput, SimMeshOutput, effective_fea_target_edge_mm,
    execute_fea_solve, execute_sim_mesh,
};
pub(super) use solvers::{
    map_nodal_scalars_to_scene_bodies, max_principal_stress_mpa, von_mises_stress_mpa,
};
