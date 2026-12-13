//! Conversions between Calibr's engineering units (`mm`, `MPa`, `N`, `N*mm`, `degC`) and the SI
//! `femr` FEA kernel (`m`, `Pa`, `N`, `N*m`, `K`): tetrahedral meshes, beam and shell models,
//! finite cell grids, materials, supports, loads, contact pairs, bolts, solver settings,
//! cancellation, errors, and results.

mod configs;
mod frame;
mod inputs;
mod results;

pub(crate) use configs::{
    bolt_preload_config, elastoplastic_newton_config, fcm_config, femr_static_config,
    femr_static_study_config, frame_solver_config, newton_config, pair_contact_config,
    plane_contact_config, solve_options,
};
pub(crate) use frame::FemrFrame;
pub(crate) use inputs::{
    FemrBoundary, FemrStructural, FemrStudyInputs, M_TO_MM, MM_TO_M, MPA_TO_PA, PA_TO_MPA,
    calibr_nodal_loads, femr_bolts, femr_contact_pairs, femr_contact_plane, femr_convections,
    femr_fatigue, femr_fcm_conditions, femr_fixed_temperatures, femr_heat_fluxes, femr_j2,
    femr_j2_bilinear, femr_material, femr_materials, femr_mesh, femr_node_cloud, femr_orthotropic,
    kelvin, material_error, point_m, point_mm, sim_error, stiffness_mpa, voigt_pa,
};
pub(crate) use results::{
    beam_shell_result, bolt_preload_result, contact_result, contact_static_result, csr_n_per_mm,
    elastoplastic_fea_result, elastoplastic_result, fcm_result, modal_result, orthotropic_result,
    static_result, static_study_result, thermal_result, thermomechanical_result,
};
