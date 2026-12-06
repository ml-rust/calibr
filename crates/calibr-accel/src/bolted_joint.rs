//! VDI 2230 bolted joint calculator: bolt and clamped-part stiffness, force ratio `phi`,
//! preload, Motosh/VDI installation torque, working axial stress, and yield/separation safety factors.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::error::AccelError;

/// Input specification for a VDI 2230 concentric tension bolted joint.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoltedJointSpec {
    /// Nominal thread major diameter `d` in mm (e.g. `12.0` for M12).
    pub nominal_diameter_mm: f64,
    /// Thread pitch `P` in mm (e.g. `1.75` for M12 coarse).
    pub thread_pitch_mm: f64,
    /// Unthreaded bolt shank diameter `d_shank` in mm (typically `nominal_diameter_mm`).
    pub shank_diameter_mm: f64,
    /// Unthreaded shank length `l_shank` inside the grip in mm (`>= 0`).
    pub shank_length_mm: f64,
    /// Free threaded length `l_thread` inside the grip in mm (`> 0`).
    pub free_thread_length_mm: f64,
    /// Bolt Young's modulus `E_b` in MPa (e.g. `210_000.0`).
    pub bolt_youngs_modulus_mpa: f64,
    /// Bolt 0.2% proof/yield strength `R_p02` in MPa (e.g. `940.0` for Property Class 10.9).
    pub bolt_yield_strength_mpa: f64,
    /// Clamped parts total grip length `l_k` in mm (`> 0`).
    pub clamp_length_mm: f64,
    /// Clearance hole diameter `d_h` in mm (`> nominal_diameter_mm`).
    pub hole_diameter_mm: f64,
    /// Bolt head / washer bearing outer diameter `d_w` in mm (`> hole_diameter_mm`).
    pub bearing_outer_diameter_mm: f64,
    /// Clamped joint outer substitute diameter `d_A` in mm (`>= bearing_outer_diameter_mm`).
    pub joint_outer_diameter_mm: f64,
    /// Clamped parts Young's modulus `E_p` in MPa.
    pub part_youngs_modulus_mpa: f64,
    /// Thread flank friction coefficient `mu_G` (`> 0`, typically `0.12`).
    pub thread_friction_mu_g: f64,
    /// Underhead bearing friction coefficient `mu_K` (`> 0`, typically `0.12`).
    pub head_friction_mu_k: f64,
    /// Applied assembly preload `F_v` in Newtons (`> 0`).
    pub preload_fv_n: f64,
    /// External working axial tensile load `F_A` in Newtons (`>= 0`).
    pub working_axial_force_n: f64,
    /// Embedding preload loss `F_Z` in Newtons (`>= 0`).
    pub embedding_loss_n: f64,
    /// Load introduction factor `n` (`0 < n <= 1.0`, `1.0` when load acts under head/nut).
    pub load_introduction_factor: f64,
}

/// Complete VDI 2230 bolted joint stiffness, preload, torque, stress, and safety factor results.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoltedJointResult {
    /// ISO 898-1 tensile stress area `A_s` in mm^2.
    pub tensile_stress_area_mm2: f64,
    /// Thread pitch diameter `d_2 = d - 0.64952 * P` in mm.
    pub pitch_diameter_mm: f64,
    /// Bolt axial stiffness `c_b` in N/mm.
    pub bolt_stiffness_n_per_mm: f64,
    /// Clamped-parts axial stiffness `c_p` in N/mm.
    pub part_stiffness_n_per_mm: f64,
    /// Elastic force ratio `phi = c_b / (c_b + c_p)`.
    pub force_ratio_phi: f64,
    /// Effective load-introduction force ratio `phi_n = n * phi`.
    pub effective_force_ratio_phi_n: f64,
    /// Additional axial bolt force under working load `F_SA = phi_n * F_A` in N.
    pub bolt_additional_force_n: f64,
    /// Clamped-part unloading force `F_PA = (1 - phi_n) * F_A` in N.
    pub part_unloading_force_n: f64,
    /// Residual clamping force `F_KR = F_v - F_PA - F_Z` in N.
    pub residual_clamp_force_n: f64,
    /// Required installation tightening torque `T_A` in N*m (VDI 2230 / Motosh).
    pub installation_torque_nm: f64,
    /// Maximum working axial bolt stress `sigma_a = (F_v + F_SA) / A_s` in MPa.
    pub working_axial_stress_mpa: f64,
    /// Combined von Mises assembly stress `sigma_red` during tightening in MPa.
    pub tightening_von_mises_mpa: f64,
    /// Safety factor against bolt yield under working axial load `R_p02 / sigma_a`.
    pub yield_safety_factor: f64,
    /// Safety factor against joint separation `(F_v - F_Z) / F_PA` (`inf` if `F_PA == 0`).
    pub separation_safety_factor: f64,
}

fn check_pos(field: &'static str, v: f64) -> Result<(), AccelError> {
    if !v.is_finite() || v <= 0.0 {
        return Err(AccelError::InvalidInput {
            field,
            reason: format!("must be finite and positive, got {v}"),
        });
    }
    Ok(())
}

fn check_nonneg(field: &'static str, v: f64) -> Result<(), AccelError> {
    if !v.is_finite() || v < 0.0 {
        return Err(AccelError::InvalidInput {
            field,
            reason: format!("must be finite and non-negative, got {v}"),
        });
    }
    Ok(())
}

/// Evaluates a concentric bolted joint per VDI 2230.
pub fn compute_bolted_joint(spec: &BoltedJointSpec) -> Result<BoltedJointResult, AccelError> {
    check_pos("nominal_diameter_mm", spec.nominal_diameter_mm)?;
    check_pos("thread_pitch_mm", spec.thread_pitch_mm)?;
    check_pos("shank_diameter_mm", spec.shank_diameter_mm)?;
    check_nonneg("shank_length_mm", spec.shank_length_mm)?;
    check_pos("free_thread_length_mm", spec.free_thread_length_mm)?;
    check_pos("bolt_youngs_modulus_mpa", spec.bolt_youngs_modulus_mpa)?;
    check_pos("bolt_yield_strength_mpa", spec.bolt_yield_strength_mpa)?;
    check_pos("clamp_length_mm", spec.clamp_length_mm)?;
    check_pos("hole_diameter_mm", spec.hole_diameter_mm)?;
    check_pos("bearing_outer_diameter_mm", spec.bearing_outer_diameter_mm)?;
    check_pos("joint_outer_diameter_mm", spec.joint_outer_diameter_mm)?;
    check_pos("part_youngs_modulus_mpa", spec.part_youngs_modulus_mpa)?;
    check_pos("thread_friction_mu_g", spec.thread_friction_mu_g)?;
    check_pos("head_friction_mu_k", spec.head_friction_mu_k)?;
    check_pos("preload_fv_n", spec.preload_fv_n)?;
    check_nonneg("working_axial_force_n", spec.working_axial_force_n)?;
    check_nonneg("embedding_loss_n", spec.embedding_loss_n)?;

    if !spec.load_introduction_factor.is_finite()
        || spec.load_introduction_factor <= 0.0
        || spec.load_introduction_factor > 1.0
    {
        return Err(AccelError::InvalidInput {
            field: "load_introduction_factor",
            reason: format!("must be in (0, 1], got {}", spec.load_introduction_factor),
        });
    }
    if spec.bearing_outer_diameter_mm <= spec.hole_diameter_mm {
        return Err(AccelError::InvalidInput {
            field: "bearing_outer_diameter_mm",
            reason: "must exceed hole_diameter_mm".to_string(),
        });
    }
    if spec.joint_outer_diameter_mm < spec.bearing_outer_diameter_mm {
        return Err(AccelError::InvalidInput {
            field: "joint_outer_diameter_mm",
            reason: "must be >= bearing_outer_diameter_mm".to_string(),
        });
    }

    // ISO 898-1 metric thread geometry.
    let d_2 = spec.nominal_diameter_mm - 0.649_519_05 * spec.thread_pitch_mm;
    let d_s = spec.nominal_diameter_mm - 0.938_194_19 * spec.thread_pitch_mm;
    if d_s <= 0.0 || d_2 <= 0.0 {
        return Err(AccelError::InvalidInput {
            field: "thread_pitch_mm",
            reason: "pitch too large relative to nominal diameter".to_string(),
        });
    }
    let a_s = 0.25 * PI * d_s * d_s;
    let a_shank = 0.25 * PI * spec.shank_diameter_mm * spec.shank_diameter_mm;

    // Bolt axial resilience delta_b (mm/N) and stiffness c_b (N/mm).
    let delta_b = (spec.shank_length_mm / (spec.bolt_youngs_modulus_mpa * a_shank))
        + (spec.free_thread_length_mm / (spec.bolt_youngs_modulus_mpa * a_s));
    let c_b = 1.0 / delta_b;

    // Clamped-parts substitute cross-sectional area A_ers (VDI 2230 compression sleeve/cone).
    let d_w = spec.bearing_outer_diameter_mm;
    let d_h = spec.hole_diameter_mm;
    let d_a = spec.joint_outer_diameter_mm;
    let l_k = spec.clamp_length_mm;

    let a_ers = if d_a <= d_w {
        0.25 * PI * (d_w * d_w - d_h * d_h)
    } else if d_a >= d_w + l_k {
        0.25 * PI * (d_w * d_w - d_h * d_h) + (PI / 8.0) * d_w * l_k * ((l_k / d_w).min(1.0) + 1.0)
    } else {
        let w_ratio = (d_a - d_w) / l_k;
        0.25 * PI * (d_w * d_w - d_h * d_h)
            + (PI / 8.0) * d_w * (d_a - d_w) * (w_ratio.powi(2) + 1.0)
    };
    let c_p = spec.part_youngs_modulus_mpa * a_ers / l_k;

    let phi = c_b / (c_b + c_p);
    let phi_n = spec.load_introduction_factor * phi;

    let f_sa = phi_n * spec.working_axial_force_n;
    let f_pa = (1.0 - phi_n) * spec.working_axial_force_n;
    let f_kr = spec.preload_fv_n - f_pa - spec.embedding_loss_n;

    // VDI 2230 / Motosh tightening torque equation:
    // T_A = F_v * (P / (2*pi) + (d_2 / (2*cos(30 deg))) * mu_G + 0.5 * d_km * mu_K)
    let d_km = 0.5 * (d_w + d_h);
    let thread_term = spec.thread_pitch_mm / (2.0 * PI)
        + (d_2 / (2.0 * 30.0_f64.to_radians().cos())) * spec.thread_friction_mu_g;
    let head_term = 0.5 * d_km * spec.head_friction_mu_k;
    let t_thread_nmm = spec.preload_fv_n * thread_term;
    let t_a_nm = spec.preload_fv_n * (thread_term + head_term) * 1.0e-3;

    // Stresses and safety factors.
    let sigma_v = spec.preload_fv_n / a_s;
    let sigma_a = (spec.preload_fv_n + f_sa) / a_s;
    let w_p = (PI / 16.0) * d_s.powi(3);
    let tau_t = t_thread_nmm / w_p;
    let sigma_red = (sigma_v * sigma_v + 3.0 * tau_t * tau_t).sqrt();

    let yield_sf = spec.bolt_yield_strength_mpa / sigma_a;
    let sep_sf = if f_pa > 1.0e-12 {
        (spec.preload_fv_n - spec.embedding_loss_n) / f_pa
    } else {
        f64::INFINITY
    };

    Ok(BoltedJointResult {
        tensile_stress_area_mm2: a_s,
        pitch_diameter_mm: d_2,
        bolt_stiffness_n_per_mm: c_b,
        part_stiffness_n_per_mm: c_p,
        force_ratio_phi: phi,
        effective_force_ratio_phi_n: phi_n,
        bolt_additional_force_n: f_sa,
        part_unloading_force_n: f_pa,
        residual_clamp_force_n: f_kr,
        installation_torque_nm: t_a_nm,
        working_axial_stress_mpa: sigma_a,
        tightening_von_mises_mpa: sigma_red,
        yield_safety_factor: yield_sf,
        separation_safety_factor: sep_sf,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vdi_2230_m12_bolted_joint_matches_exact_formulas() -> Result<(), AccelError> {
        let spec = BoltedJointSpec {
            nominal_diameter_mm: 12.0,
            thread_pitch_mm: 1.75,
            shank_diameter_mm: 12.0,
            shank_length_mm: 20.0,
            free_thread_length_mm: 20.0,
            bolt_youngs_modulus_mpa: 210_000.0,
            bolt_yield_strength_mpa: 940.0,
            clamp_length_mm: 40.0,
            hole_diameter_mm: 13.0,
            bearing_outer_diameter_mm: 18.0,
            joint_outer_diameter_mm: 18.0, // Cylindrical sleeve case: exact A_ers = pi/4*(18^2 - 13^2).
            part_youngs_modulus_mpa: 210_000.0,
            thread_friction_mu_g: 0.12,
            head_friction_mu_k: 0.12,
            preload_fv_n: 50_000.0,
            working_axial_force_n: 20_000.0,
            embedding_loss_n: 2_000.0,
            load_introduction_factor: 1.0,
        };

        let res = compute_bolted_joint(&spec)?;
        let d_s = 12.0 - 0.938_194_19 * 1.75;
        let a_s = 0.25 * PI * d_s * d_s;
        let a_sh = 0.25 * PI * 144.0;
        let expected_cb = 1.0 / (20.0 / (210_000.0 * a_sh) + 20.0 / (210_000.0 * a_s));
        let expected_cp = 210_000.0 * (0.25 * PI * (18.0 * 18.0 - 13.0 * 13.0)) / 40.0;
        let expected_phi = expected_cb / (expected_cb + expected_cp);

        assert!((res.tensile_stress_area_mm2 - a_s).abs() / a_s < 1.0e-12);
        assert!((res.bolt_stiffness_n_per_mm - expected_cb).abs() / expected_cb < 1.0e-12);
        assert!((res.part_stiffness_n_per_mm - expected_cp).abs() / expected_cp < 1.0e-12);
        assert!((res.force_ratio_phi - expected_phi).abs() < 1.0e-12);

        let d_2 = 12.0 - 0.649_519_05 * 1.75;
        let d_km = 0.5 * (18.0 + 13.0);
        let expected_ta = 50_000.0
            * (1.75 / (2.0 * PI)
                + (d_2 / (2.0 * 30.0_f64.to_radians().cos())) * 0.12
                + 0.5 * d_km * 0.12)
            * 1.0e-3;
        assert!((res.installation_torque_nm - expected_ta).abs() / expected_ta < 1.0e-12);

        let expected_fsa = expected_phi * 20_000.0;
        let expected_fpa = (1.0 - expected_phi) * 20_000.0;
        let expected_sigma_a = (50_000.0 + expected_fsa) / a_s;
        assert!(
            (res.working_axial_stress_mpa - expected_sigma_a).abs() / expected_sigma_a < 1.0e-12
        );
        assert!((res.yield_safety_factor - 940.0 / expected_sigma_a).abs() < 1.0e-12);
        assert!((res.separation_safety_factor - 48_000.0 / expected_fpa).abs() < 1.0e-12);
        Ok(())
    }
}
