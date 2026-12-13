//! `femr` solutions converted back to Calibr's millimeters, megapascals, and newtons.

use femr::solver::{
    BoltPreloadSolution, ContactPairResult as FemrContactPairResult, ContactState, FcmSolution,
    PairContactSolution, PlaneContactSolution, SparseCsrMatrix, StaticSolidSolution,
    StaticSolution, TetElastoplasticSolution, TetModalSolution, TetOrthotropicSolution,
    TetPlasticStepSummary, TetStaticSolution, TetThermalSolution, TetThermoelasticSolution,
};

use super::frame::node_id;
use super::inputs::{
    CELSIUS_TO_KELVIN, KG_PER_TONNE, M_TO_MM, N_PER_M_TO_N_PER_MM, PA_TO_MPA, sim_error,
};
use crate::error::{CsrMatrix, SimError};
use crate::fcm::FcmResult;
use crate::fea::{ModalFeaResult, StaticFeaResult, StaticStudyResult, ThermalFeaResult};
use crate::multiphysics::{
    BeamShellStaticResult, BoltPreloadResult, ContactPairResult, ContactStaticResult,
    ContactStatus, ElastoplasticFeaResult, LoadStepSummary,
};
use crate::nonlinear::{ContactResult, ElastoPlasticResult};
use crate::orthotropic::OrthotropicFeaResult;
use crate::thermomech::ThermoMechanicalResult;

/// Converts displacements in meters to millimeters.
fn displacements_mm(d_m: Vec<[f64; 3]>) -> Vec<[f64; 3]> {
    d_m.into_iter().map(|d| d.map(|v| v * M_TO_MM)).collect()
}

/// Converts scalar stresses in pascals to megapascals.
fn values_mpa(v_pa: Vec<f64>) -> Vec<f64> {
    v_pa.into_iter().map(|v| v * PA_TO_MPA).collect()
}

/// Converts Voigt stresses in pascals to megapascals.
fn stresses_mpa(s_pa: Vec<[f64; 6]>) -> Vec<[f64; 6]> {
    s_pa.into_iter().map(|s| s.map(|v| v * PA_TO_MPA)).collect()
}

/// Converts a `femr` static solution (`m`, `Pa`, `N`) to millimeters and megapascals.
pub(crate) fn static_result(sol: TetStaticSolution) -> StaticFeaResult {
    StaticFeaResult {
        displacements_mm: displacements_mm(sol.displacements_m),
        element_von_mises_mpa: values_mpa(sol.element_von_mises_pa),
        nodal_stress_mpa: stresses_mpa(sol.nodal_stress_pa),
        max_displacement_mm: sol.max_displacement_m * M_TO_MM,
        max_von_mises_mpa: sol.max_von_mises_pa * PA_TO_MPA,
        equilibrium_residual: sol.equilibrium_residual,
        reaction_forces_n: sol.reaction_forces_n,
        total_reaction_n: sol.total_reaction_n,
        total_applied_load_n: sol.total_applied_load_n,
        reaction_balance_residual_n: sol.reaction_balance_residual,
    }
}

/// Converts an extended `femr` `StaticSolidSolution` (`m`, `Pa`, `N`, `N*m`) to [`StaticStudyResult`].
pub(crate) fn static_study_result(sol: StaticSolidSolution) -> StaticStudyResult {
    let pilot_displacements_mm_rad = sol
        .pilot_displacements
        .into_iter()
        .map(|p| {
            [
                p[0] * M_TO_MM,
                p[1] * M_TO_MM,
                p[2] * M_TO_MM,
                p[3],
                p[4],
                p[5],
            ]
        })
        .collect();
    StaticStudyResult {
        static_result: static_result(sol.static_solution),
        pilot_displacements_mm_rad,
        pilot_reactions_n_nm: sol.pilot_reactions,
        net_applied_moment_nm: sol.net_applied_moment_nm,
        net_reaction_moment_nm: sol.net_reaction_moment_nm,
        moment_balance_residual_nm: sol.moment_balance_residual,
        mpc_max_residual: sol.mpc_max_residual,
    }
}

/// Converts a `femr` finite cell solution (`m`, `Pa`) to millimeters and megapascals.
pub(crate) fn fcm_result(sol: FcmSolution) -> FcmResult {
    FcmResult {
        nx: sol.nx,
        ny: sol.ny,
        nz: sol.nz,
        active_cells: sol.active_cells,
        cut_cells: sol.cut_cells,
        max_displacement_mm: sol.max_displacement_m * M_TO_MM,
        max_von_mises_mpa: sol.max_von_mises_pa * PA_TO_MPA,
        nodal_displacements: displacements_mm(sol.nodal_displacements_m),
    }
}

/// Converts `femr` modes (displacements in meters, normalized to `phi^T M phi = 1` with `M` in
/// kilograms) to Calibr's modes (displacements in millimeters, `M` in tonnes). The combined length
/// and mass renormalization is one factor of `sqrt(1000)` per shape.
pub(crate) fn modal_result(sol: TetModalSolution) -> ModalFeaResult {
    let scale = KG_PER_TONNE.sqrt();
    ModalFeaResult {
        frequencies_hz: sol.frequencies_hz,
        mode_shapes: sol
            .mode_shapes
            .into_iter()
            .map(|shape| shape.into_iter().map(|d| d.map(|v| v * scale)).collect())
            .collect(),
    }
}

/// Converts a `femr` temperature field (`K`) to degrees Celsius.
pub(crate) fn thermal_result(sol: TetThermalSolution) -> ThermalFeaResult {
    ThermalFeaResult {
        temperatures_c: sol
            .temperatures_k
            .into_iter()
            .map(|t| t - CELSIUS_TO_KELVIN)
            .collect(),
        min_temp_c: sol.min_temperature_k - CELSIUS_TO_KELVIN,
        max_temp_c: sol.max_temperature_k - CELSIUS_TO_KELVIN,
    }
}

/// Converts a `femr` orthotropic solution (`m`, `Pa`, `N`) to millimeters and megapascals; Tsai-Wu
/// indices and fatigue safety factors are dimensionless.
pub(crate) fn orthotropic_result(sol: TetOrthotropicSolution) -> OrthotropicFeaResult {
    OrthotropicFeaResult {
        displacements_mm: displacements_mm(sol.displacements_m),
        element_von_mises_mpa: values_mpa(sol.element_von_mises_pa),
        element_tsai_wu_index: sol.element_tsai_wu_index.unwrap_or_default(),
        element_fatigue_safety_factor: sol.element_fatigue_safety_factor,
        nodal_stress_mpa: stresses_mpa(sol.nodal_stress_pa),
        max_displacement_mm: sol.max_displacement_m * M_TO_MM,
        max_von_mises_mpa: sol.max_von_mises_pa * PA_TO_MPA,
        max_tsai_wu_index: sol.max_tsai_wu_index.unwrap_or_default(),
        min_fatigue_safety_factor: sol.min_fatigue_safety_factor,
        equilibrium_residual: sol.equilibrium_residual,
    }
}

/// Combines a `femr` temperature field (`K`) and thermoelastic solution (`m`, `Pa`, `N`) into a
/// thermo-mechanical result in degrees Celsius, millimeters, and megapascals.
pub(crate) fn thermomechanical_result(
    thermal: TetThermalSolution,
    sol: TetThermoelasticSolution,
) -> ThermoMechanicalResult {
    let temps = thermal_result(thermal);
    ThermoMechanicalResult {
        temperatures_c: temps.temperatures_c,
        min_temp_c: temps.min_temp_c,
        max_temp_c: temps.max_temp_c,
        displacements_mm: displacements_mm(sol.displacements_m),
        max_displacement_mm: sol.max_displacement_m * M_TO_MM,
        element_thermal_strain: sol.element_thermal_strain,
        element_mechanical_stress_mpa: stresses_mpa(sol.element_stress_pa),
        element_von_mises_mpa: values_mpa(sol.element_von_mises_pa),
        nodal_stress_mpa: stresses_mpa(sol.nodal_stress_pa),
        max_von_mises_mpa: sol.max_von_mises_pa * PA_TO_MPA,
        equilibrium_residual: sol.equilibrium_residual,
    }
}

/// Converts a `femr` J2 elastoplastic solution (`m`, `Pa`, `N`) to millimeters and megapascals.
pub(crate) fn elastoplastic_result(sol: TetElastoplasticSolution) -> ElastoPlasticResult {
    ElastoPlasticResult {
        displacements_mm: displacements_mm(sol.displacements_m),
        von_mises_mpa: values_mpa(sol.element_von_mises_pa),
        equivalent_plastic_strain: sol.element_equivalent_plastic_strain,
        max_equivalent_plastic_strain: sol.max_equivalent_plastic_strain,
        max_von_mises_mpa: sol.max_von_mises_pa * PA_TO_MPA,
        max_displacement_mm: sol.max_displacement_m * M_TO_MM,
        load_step_residuals: sol.load_step_residuals,
        converged: sol.converged,
    }
}

/// Converts a `femr` plane contact solution (`m`, `Pa`, `N`) to millimeters and megapascals.
pub(crate) fn contact_result(sol: PlaneContactSolution) -> ContactResult {
    ContactResult {
        displacements_mm: displacements_mm(sol.displacements_m),
        von_mises_mpa: values_mpa(sol.element_von_mises_pa),
        max_displacement_mm: sol.max_displacement_m * M_TO_MM,
        max_von_mises_mpa: sol.max_von_mises_pa * PA_TO_MPA,
        active_contact_nodes: sol.active_contact_nodes,
        max_penetration_mm: sol.max_penetration_m * M_TO_MM,
        total_contact_reaction_n: sol.total_contact_reaction_n,
        equilibrium_residual: sol.equilibrium_residual,
        iterations: sol.iterations,
        converged: sol.converged,
    }
}

/// Maps a `femr` pair contact state onto [`ContactStatus`].
const fn contact_status(state: ContactState) -> ContactStatus {
    match state {
        ContactState::Separated => ContactStatus::Separated,
        ContactState::Stick => ContactStatus::Stick,
        ContactState::Slip => ContactStatus::Slip,
    }
}

/// Converts `femr` per-pair contact results (`N`, `Pa`, `m`) to newtons, megapascals, and
/// millimeters, in input order.
fn contact_pair_results(pairs: Vec<FemrContactPairResult>) -> Vec<ContactPairResult> {
    pairs
        .into_iter()
        .map(|p| ContactPairResult {
            normal_force_n: p.normal_force_n,
            contact_pressure_mpa: p.contact_pressure_pa * PA_TO_MPA,
            tangential_force_n: p.tangential_force_n,
            final_gap_mm: p.final_gap_m * M_TO_MM,
            slip_mm: p.slip_m * M_TO_MM,
            status: contact_status(p.state),
        })
        .collect()
}

/// Converts a `femr` pair contact solution (`m`, `Pa`, `N`) to millimeters and megapascals. The
/// nested static result carries the support reactions of the last contact iteration.
pub(crate) fn contact_static_result(sol: PairContactSolution) -> ContactStaticResult {
    ContactStaticResult {
        static_result: static_result(sol.structural),
        pair_results: contact_pair_results(sol.pairs),
        iterations: sol.iterations,
        converged: sol.converged,
    }
}

/// Converts a `femr` two-step bolt preload solution (`m`, `Pa`, `N`) to millimeters and
/// megapascals; both step results carry their support reactions.
pub(crate) fn bolt_preload_result(sol: BoltPreloadSolution) -> BoltPreloadResult {
    BoltPreloadResult {
        bolt_pretension_closure_mm: sol
            .bolts
            .iter()
            .map(|b| b.pretension_closure_m * M_TO_MM)
            .collect(),
        bolt_final_axial_force_n: sol.bolts.iter().map(|b| b.final_axial_force_n).collect(),
        flange_clamping_force_n: sol.flange_clamping_force_n,
        flange_separated: sol.flange_separated,
        preload_step: static_result(sol.preload.structural),
        service_step: static_result(sol.service.structural),
        contact_results: contact_pair_results(sol.service.pairs),
    }
}

/// Converts a `femr` elasto-plastic load-step record (`m`, `Pa`, `N`); `nr_iterations` counts
/// residual evaluations, including the converged final one.
fn load_step_summary(step: TetPlasticStepSummary) -> LoadStepSummary {
    LoadStepSummary {
        load_factor: step.newton.load_factor,
        nr_iterations: step.newton.residual_history.len(),
        residual_norm: step.newton.residual_norm,
        max_displacement_mm: step.max_displacement_m * M_TO_MM,
        max_von_mises_mpa: step.max_von_mises_pa * PA_TO_MPA,
        max_plastic_strain: step.max_equivalent_plastic_strain,
    }
}

/// Converts a `femr` J2 elasto-plastic solution (`m`, `Pa`, `N`) to Calibr's incremental result
/// in millimeters and megapascals, with per-step history.
pub(crate) fn elastoplastic_fea_result(sol: TetElastoplasticSolution) -> ElastoplasticFeaResult {
    ElastoplasticFeaResult {
        displacements_mm: displacements_mm(sol.displacements_m),
        element_von_mises_mpa: values_mpa(sol.element_von_mises_pa),
        element_equivalent_plastic_strain: sol.element_equivalent_plastic_strain,
        element_cauchy_stress_mpa: stresses_mpa(sol.element_stress_pa),
        max_displacement_mm: sol.max_displacement_m * M_TO_MM,
        max_von_mises_mpa: sol.max_von_mises_pa * PA_TO_MPA,
        max_plastic_strain: sol.max_equivalent_plastic_strain,
        load_step_history: sol.load_steps.into_iter().map(load_step_summary).collect(),
        converged: sol.converged,
    }
}

/// Converts a `femr` beam and shell solution for nodes `0..n_nodes` from `m` and `rad` to `mm` and
/// `rad`. The equilibrium residual norm stays in `femr`'s SI units (forces in `N`, moments in
/// `N*m`): it mixes both kinds of DOF, so no single factor converts it.
pub(crate) fn beam_shell_result(
    sol: &StaticSolution,
    n_nodes: usize,
) -> Result<BeamShellStaticResult, SimError> {
    let displacements = (0..n_nodes)
        .map(|ni| {
            let d = sol.displacement(node_id(ni)?).map_err(sim_error)?;
            Ok([
                d[0] * M_TO_MM,
                d[1] * M_TO_MM,
                d[2] * M_TO_MM,
                d[3],
                d[4],
                d[5],
            ])
        })
        .collect::<Result<Vec<_>, SimError>>()?;
    Ok(BeamShellStaticResult {
        displacements,
        max_displacement_mm: sol.max_displacement_m * M_TO_MM,
        equilibrium_residual: sol.equilibrium_residual,
    })
}

/// Converts a `femr` stiffness matrix (`N/m`) to a Calibr CSR matrix (`N/mm`).
pub(crate) fn csr_n_per_mm(k: SparseCsrMatrix) -> CsrMatrix {
    CsrMatrix {
        n_rows: k.nrows,
        n_cols: k.ncols,
        row_ptr: k.row_ptrs,
        col_idx: k.col_indices,
        values: k
            .values
            .into_iter()
            .map(|v| v * N_PER_M_TO_N_PER_MM)
            .collect(),
    }
}
