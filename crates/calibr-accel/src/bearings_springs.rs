//! ISO 281 rolling-element bearing rating life (`L10` / `L10h`) and Wahl helical
//! compression spring rate, shear stress, solid height, and buckling calculator.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::error::AccelError;

/// Rolling-element bearing contact geometry controlling the ISO 281 life exponent `p`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BearingKind {
    /// Point-contact ball bearing (`p = 3`).
    Ball,
    /// Line-contact roller bearing (`p = 10/3`).
    Roller,
}

impl BearingKind {
    /// Returns the ISO 281 life exponent `p`.
    #[inline]
    pub const fn life_exponent(self) -> f64 {
        match self {
            Self::Ball => 3.0,
            Self::Roller => 10.0 / 3.0,
        }
    }
}

/// Input specification for ISO 281 rolling-element bearing rating life calculation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BearingSpec {
    /// Ball (`p = 3`) or roller (`p = 10/3`) bearing type.
    pub kind: BearingKind,
    /// Basic dynamic load rating `C` in Newtons (`> 0`).
    pub dynamic_load_rating_c_n: f64,
    /// Equivalent dynamic bearing load `P` in Newtons (`> 0`).
    pub equivalent_load_p_n: f64,
    /// Operating shaft rotational speed in RPM (`> 0`).
    pub speed_rpm: f64,
    /// ISO 281 reliability factor `a_1` (`1.0` for 90% reliability, `> 0`).
    pub reliability_factor_a1: f64,
}

/// ISO 281 rolling-element bearing rating life results.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BearingLifeResult {
    /// ISO 281 life exponent `p` (`3.0` or `10/3`).
    pub exponent_p: f64,
    /// Basic rating life `L10 = (C / P)^p` in millions of revolutions.
    pub l10_million_revs: f64,
    /// Basic rating life `L10h = (10^6 / (60 * n)) * L10` in operating hours.
    pub l10h_hours: f64,
    /// Adjusted rating life `Lna = a_1 * L10` in millions of revolutions.
    pub lna_million_revs: f64,
    /// Adjusted rating life `Lnah = a_1 * L10h` in operating hours.
    pub lnah_hours: f64,
}

/// Input specification for a round-wire helical compression spring.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CompressionSpringSpec {
    /// Wire diameter `d` in mm (`> 0`).
    pub wire_diameter_d_mm: f64,
    /// Mean coil diameter `D` in mm (`> wire_diameter_d_mm`).
    pub mean_coil_diameter_d_mm: f64,
    /// Number of active coils `N_a` (`> 0`).
    pub active_coils_na: f64,
    /// Total number of coils `N_t` (`>= active_coils_na`).
    pub total_coils_nt: f64,
    /// Unloaded free length `L_0` in mm (`> N_t * d`).
    pub free_length_l0_mm: f64,
    /// Wire shear modulus `G` in MPa (e.g. `79_300.0` for music wire steel).
    pub shear_modulus_g_mpa: f64,
    /// Allowable corrected shear stress in MPa (`> 0`).
    pub allowable_shear_mpa: f64,
    /// Applied axial working load `F` in Newtons (`>= 0`).
    pub working_load_f_n: f64,
    /// End-condition buckling constant `alpha` (`0.5` fixed-fixed, `0.707` fixed-hinged, `1.0` hinged-hinged).
    pub end_condition_alpha: f64,
}

/// Analytical Wahl helical compression spring results.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CompressionSpringResult {
    /// Spring index `C = D / d`.
    pub spring_index_c: f64,
    /// Wahl stress correction factor `K_w = (4C - 1) / (4C - 4) + 0.615 / C`.
    pub wahl_factor_kw: f64,
    /// Axial spring rate `k = G * d^4 / (8 * D^3 * N_a)` in N/mm.
    pub spring_rate_n_per_mm: f64,
    /// Axial deflection under working load `delta = F / k` in mm.
    pub working_deflection_mm: f64,
    /// Working length `L = L_0 - delta` in mm.
    pub working_length_mm: f64,
    /// Solid height `L_s = N_t * d` in mm.
    pub solid_height_mm: f64,
    /// Force required to compress to solid height `F_s = k * (L_0 - L_s)` in N.
    pub solid_force_n: f64,
    /// Wahl-corrected shear stress `tau = K_w * (8 * F * D) / (pi * d^3)` in MPa.
    pub shear_stress_mpa: f64,
    /// Shear safety factor `allowable_shear_mpa / shear_stress_mpa`.
    pub shear_safety_factor: f64,
    /// Slenderness / buckling ratio `L_0 / D`.
    pub buckling_ratio_l0_over_d: f64,
    /// Steel critical buckling slenderness limit `2.63 / alpha`.
    pub critical_buckling_ratio: f64,
    /// `true` when `L_0 / D <= critical_buckling_ratio` (no buckling guide required).
    pub buckling_safe: bool,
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

/// Computes ISO 281 `L10` and `L10h` rolling-element bearing rating life.
pub fn compute_bearing_life(spec: &BearingSpec) -> Result<BearingLifeResult, AccelError> {
    check_pos("dynamic_load_rating_c_n", spec.dynamic_load_rating_c_n)?;
    check_pos("equivalent_load_p_n", spec.equivalent_load_p_n)?;
    check_pos("speed_rpm", spec.speed_rpm)?;
    check_pos("reliability_factor_a1", spec.reliability_factor_a1)?;

    let p = spec.kind.life_exponent();
    let l10 = (spec.dynamic_load_rating_c_n / spec.equivalent_load_p_n).powf(p);
    let l10h = (1.0e6 / (60.0 * spec.speed_rpm)) * l10;
    let lna = spec.reliability_factor_a1 * l10;
    let lnah = spec.reliability_factor_a1 * l10h;

    Ok(BearingLifeResult {
        exponent_p: p,
        l10_million_revs: l10,
        l10h_hours: l10h,
        lna_million_revs: lna,
        lnah_hours: lnah,
    })
}

/// Computes helical compression spring rate, Wahl stress, solid height, and buckling check.
pub fn compute_compression_spring(
    spec: &CompressionSpringSpec,
) -> Result<CompressionSpringResult, AccelError> {
    check_pos("wire_diameter_d_mm", spec.wire_diameter_d_mm)?;
    check_pos("mean_coil_diameter_d_mm", spec.mean_coil_diameter_d_mm)?;
    check_pos("active_coils_na", spec.active_coils_na)?;
    check_pos("total_coils_nt", spec.total_coils_nt)?;
    check_pos("free_length_l0_mm", spec.free_length_l0_mm)?;
    check_pos("shear_modulus_g_mpa", spec.shear_modulus_g_mpa)?;
    check_pos("allowable_shear_mpa", spec.allowable_shear_mpa)?;
    check_pos("end_condition_alpha", spec.end_condition_alpha)?;
    if !spec.working_load_f_n.is_finite() || spec.working_load_f_n < 0.0 {
        return Err(AccelError::InvalidInput {
            field: "working_load_f_n",
            reason: format!(
                "must be finite and non-negative, got {}",
                spec.working_load_f_n
            ),
        });
    }
    if spec.total_coils_nt < spec.active_coils_na {
        return Err(AccelError::InvalidInput {
            field: "total_coils_nt",
            reason: "total_coils_nt must be >= active_coils_na".to_string(),
        });
    }

    let c = spec.mean_coil_diameter_d_mm / spec.wire_diameter_d_mm;
    if c <= 1.5 {
        return Err(AccelError::InvalidInput {
            field: "mean_coil_diameter_d_mm",
            reason: format!("spring index C = D/d must exceed 1.5, got {c}"),
        });
    }

    let solid_height = spec.total_coils_nt * spec.wire_diameter_d_mm;
    if spec.free_length_l0_mm <= solid_height {
        return Err(AccelError::InvalidInput {
            field: "free_length_l0_mm",
            reason: format!(
                "free_length_l0_mm ({}) must exceed solid height ({solid_height})",
                spec.free_length_l0_mm
            ),
        });
    }

    let k_w = (4.0 * c - 1.0) / (4.0 * c - 4.0) + 0.615 / c;
    let k_rate = (spec.shear_modulus_g_mpa * spec.wire_diameter_d_mm.powi(4))
        / (8.0 * spec.mean_coil_diameter_d_mm.powi(3) * spec.active_coils_na);
    let delta = spec.working_load_f_n / k_rate;
    let working_length = spec.free_length_l0_mm - delta;
    let solid_force = k_rate * (spec.free_length_l0_mm - solid_height);
    let tau = k_w * (8.0 * spec.working_load_f_n * spec.mean_coil_diameter_d_mm)
        / (PI * spec.wire_diameter_d_mm.powi(3));
    let shear_sf = if tau > 1.0e-12 {
        spec.allowable_shear_mpa / tau
    } else {
        f64::INFINITY
    };

    let buckling_ratio = spec.free_length_l0_mm / spec.mean_coil_diameter_d_mm;
    let critical_buckling_ratio = 2.63 / spec.end_condition_alpha;
    let buckling_safe = buckling_ratio <= critical_buckling_ratio;

    Ok(CompressionSpringResult {
        spring_index_c: c,
        wahl_factor_kw: k_w,
        spring_rate_n_per_mm: k_rate,
        working_deflection_mm: delta,
        working_length_mm: working_length,
        solid_height_mm: solid_height,
        solid_force_n: solid_force,
        shear_stress_mpa: tau,
        shear_safety_factor: shear_sf,
        buckling_ratio_l0_over_d: buckling_ratio,
        critical_buckling_ratio,
        buckling_safe,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso_281_ball_and_roller_bearing_life_matches_exact_formulas() -> Result<(), AccelError> {
        // Ball bearing: C = 30 kN, P = 6 kN => C/P = 5 => L10 = 125 million revs.
        // At 1500 rpm => L10h = (1e6 / 90000) * 125 = 1388.888888... hours.
        let ball = compute_bearing_life(&BearingSpec {
            kind: BearingKind::Ball,
            dynamic_load_rating_c_n: 30_000.0,
            equivalent_load_p_n: 6_000.0,
            speed_rpm: 1500.0,
            reliability_factor_a1: 1.0,
        })?;
        assert!((ball.l10_million_revs - 125.0).abs() < 1.0e-12);
        let expected_l10h = (1.0e6 / (60.0 * 1500.0)) * 125.0;
        assert!((ball.l10h_hours - expected_l10h).abs() / expected_l10h < 1.0e-12);

        // Roller bearing: p = 10/3, C/P = 4, a1 = 0.62 (95% reliability).
        let roller = compute_bearing_life(&BearingSpec {
            kind: BearingKind::Roller,
            dynamic_load_rating_c_n: 80_000.0,
            equivalent_load_p_n: 20_000.0,
            speed_rpm: 1000.0,
            reliability_factor_a1: 0.62,
        })?;
        let expected_roller_l10 = 4.0_f64.powf(10.0 / 3.0);
        assert!(
            (roller.l10_million_revs - expected_roller_l10).abs() / expected_roller_l10 < 1.0e-12
        );
        assert!(
            (roller.lna_million_revs - 0.62 * expected_roller_l10).abs()
                / (0.62 * expected_roller_l10)
                < 1.0e-12
        );
        Ok(())
    }

    #[test]
    fn wahl_compression_spring_matches_exact_textbook_formulas() -> Result<(), AccelError> {
        let spec = CompressionSpringSpec {
            wire_diameter_d_mm: 3.0,
            mean_coil_diameter_d_mm: 24.0,
            active_coils_na: 8.0,
            total_coils_nt: 10.0,
            free_length_l0_mm: 75.0,
            shear_modulus_g_mpa: 79_300.0,
            allowable_shear_mpa: 650.0,
            working_load_f_n: 150.0,
            end_condition_alpha: 0.5,
        };
        let res = compute_compression_spring(&spec)?;
        // C = 24 / 3 = 8
        let expected_kw = (4.0 * 8.0 - 1.0) / (4.0 * 8.0 - 4.0) + 0.615 / 8.0;
        let expected_k = (79_300.0 * 3.0_f64.powi(4)) / (8.0 * 24.0_f64.powi(3) * 8.0);
        let expected_tau = expected_kw * (8.0 * 150.0 * 24.0) / (PI * 27.0);

        assert!((res.spring_index_c - 8.0).abs() < 1.0e-12);
        assert!((res.wahl_factor_kw - expected_kw).abs() < 1.0e-12);
        assert!((res.spring_rate_n_per_mm - expected_k).abs() / expected_k < 1.0e-12);
        assert!((res.shear_stress_mpa - expected_tau).abs() / expected_tau < 1.0e-12);
        assert!((res.solid_height_mm - 30.0).abs() < 1.0e-12);
        assert!((res.buckling_ratio_l0_over_d - (75.0 / 24.0)).abs() < 1.0e-12);
        assert!(res.buckling_safe);
        Ok(())
    }
}
