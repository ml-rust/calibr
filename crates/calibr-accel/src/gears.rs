//! Exact involute spur and helical gear geometry, Lewis/AGMA stress analysis,
//! 2D involute [`Profile2d`] builder, and watertight 3D B-Rep gear solid generator.

use std::f64::consts::{PI, TAU};

use cadr::brep::{
    BrepModel, ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d, SolidId, TopologyReport,
    extrude_profile,
};
use serde::{Deserialize, Serialize};

use crate::error::AccelError;

/// Parametric involute spur or helical gear specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GearSpec {
    /// Normal module `m_n` in millimeters (`> 0`).
    pub module_mm: f64,
    /// Number of teeth `z` (`>= 6`).
    pub teeth: u32,
    /// Normal pressure angle `alpha_n` in degrees (typically `20.0`).
    pub pressure_angle_deg: f64,
    /// Helix angle `beta` in degrees (`0.0` for spur gear, `|beta| < 60.0`).
    pub helix_angle_deg: f64,
    /// Face width `b` in millimeters (`> 0`).
    pub face_width_mm: f64,
    /// Profile shift coefficient `x` (dimensionless, typically `0.0`).
    pub profile_shift: f64,
    /// Optional central circular bore diameter in millimeters.
    pub bore_diameter_mm: Option<f64>,
}

/// Exact analytical involute gear pitch, base, addendum, and dedendum geometry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GearGeometry {
    /// Transverse module `m_t = m_n / cos(beta)` in mm.
    pub transverse_module_mm: f64,
    /// Transverse pressure angle `alpha_t = atan(tan(alpha_n) / cos(beta))` in degrees.
    pub transverse_pressure_angle_deg: f64,
    /// Reference pitch diameter `d = m_t * z` in mm.
    pub pitch_diameter_mm: f64,
    /// Base circle diameter `d_b = d * cos(alpha_t)` in mm.
    pub base_diameter_mm: f64,
    /// Addendum `h_a = m_n * (1 + x)` in mm.
    pub addendum_mm: f64,
    /// Dedendum `h_f = m_n * (1.25 - x)` in mm.
    pub dedendum_mm: f64,
    /// Addendum (outside/tip) diameter `d_a = d + 2 * h_a` in mm.
    pub addendum_diameter_mm: f64,
    /// Dedendum (root) diameter `d_f = d - 2 * h_f` in mm.
    pub dedendum_diameter_mm: f64,
    /// Transverse circular pitch `p_t = pi * m_t` in mm.
    pub circular_pitch_mm: f64,
    /// Transverse base pitch `p_b = p_t * cos(alpha_t)` in mm.
    pub base_pitch_mm: f64,
}

/// Operating load and material parameters for Lewis bending and AGMA contact stress checks.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GearLoadSpec {
    /// Transmitted shaft torque `T` in N*m (`> 0`).
    pub transmitted_torque_nm: f64,
    /// Lewis tooth form factor `Y` (dimensionless, `> 0`, e.g. `0.320` for 20-tooth 20 deg).
    pub lewis_form_factor_y: f64,
    /// Overload / application factor `K_a` (`>= 1.0`).
    pub application_factor_ka: f64,
    /// Dynamic factor `K_v` (`>= 1.0`).
    pub dynamic_factor_kv: f64,
    /// Load distribution factor `K_m` (`>= 1.0`).
    pub load_distribution_km: f64,
    /// AGMA elastic coefficient `C_p` in `sqrt(MPa)` (e.g. `191.0` for steel-on-steel).
    pub elastic_coeff_cp_sqrt_mpa: f64,
    /// Mating gear ratio `u = z_gear / z_pinion` (`> 0`).
    pub gear_ratio_u: f64,
    /// Allowable bending stress in MPa (`> 0`).
    pub allowable_bending_mpa: f64,
    /// Allowable contact (pitting) stress in MPa (`> 0`).
    pub allowable_contact_mpa: f64,
}

/// Analytical Lewis bending and AGMA pitting/contact stress results.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GearStressResult {
    /// Transmitted tangential tooth load `W_t = 2000 * T / d` in N.
    pub tangential_load_n: f64,
    /// Radial separating force `W_r = W_t * tan(alpha_t)` in N.
    pub radial_load_n: f64,
    /// Axial thrust force `W_a = W_t * tan(beta)` in N (`0` for spur).
    pub axial_load_n: f64,
    /// Lewis root bending stress `sigma_b = K_a * K_v * K_m * W_t / (b * m_t * Y)` in MPa.
    pub lewis_bending_stress_mpa: f64,
    /// AGMA pitting geometry factor `I = (cos(alpha_t) * sin(alpha_t) / 2) * (u / (u + 1))`.
    pub agma_geometry_factor_i: f64,
    /// AGMA Hertzian contact stress `sigma_c = C_p * sqrt(W_t * K_a * K_v * K_m / (d * b * I))` in MPa.
    pub agma_contact_stress_mpa: f64,
    /// Bending safety factor `allowable_bending_mpa / lewis_bending_stress_mpa`.
    pub bending_safety_factor: f64,
    /// Contact safety factor `allowable_contact_mpa / agma_contact_stress_mpa`.
    pub contact_safety_factor: f64,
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

/// Computes exact involute spur or helical gear geometry from `spec`.
pub fn compute_gear_geometry(spec: &GearSpec) -> Result<GearGeometry, AccelError> {
    check_pos("module_mm", spec.module_mm)?;
    check_pos("face_width_mm", spec.face_width_mm)?;
    if spec.teeth < 6 {
        return Err(AccelError::InvalidInput {
            field: "teeth",
            reason: format!("must be >= 6, got {}", spec.teeth),
        });
    }
    if !spec.pressure_angle_deg.is_finite()
        || spec.pressure_angle_deg <= 5.0
        || spec.pressure_angle_deg >= 45.0
    {
        return Err(AccelError::InvalidInput {
            field: "pressure_angle_deg",
            reason: format!("must be in (5, 45) deg, got {}", spec.pressure_angle_deg),
        });
    }
    if !spec.helix_angle_deg.is_finite() || spec.helix_angle_deg.abs() >= 60.0 {
        return Err(AccelError::InvalidInput {
            field: "helix_angle_deg",
            reason: format!("must be in (-60, 60) deg, got {}", spec.helix_angle_deg),
        });
    }
    if !spec.profile_shift.is_finite() || spec.profile_shift.abs() > 1.0 {
        return Err(AccelError::InvalidInput {
            field: "profile_shift",
            reason: format!("must be in [-1, 1], got {}", spec.profile_shift),
        });
    }

    let alpha_n = spec.pressure_angle_deg.to_radians();
    let beta = spec.helix_angle_deg.to_radians();
    let cos_beta = beta.cos();

    let m_t = spec.module_mm / cos_beta;
    let alpha_t = (alpha_n.tan() / cos_beta).atan();
    let z = f64::from(spec.teeth);

    let d = m_t * z;
    let d_b = d * alpha_t.cos();
    let h_a = spec.module_mm * (1.0 + spec.profile_shift);
    let h_f = spec.module_mm * (1.25 - spec.profile_shift);
    let d_a = d + 2.0 * h_a;
    let d_f = d - 2.0 * h_f;
    if d_f <= 0.0 {
        return Err(AccelError::InvalidInput {
            field: "dedendum_diameter_mm",
            reason: format!("non-positive root diameter {d_f} mm"),
        });
    }
    if let Some(bore) = spec.bore_diameter_mm {
        check_pos("bore_diameter_mm", bore)?;
        if bore >= d_f {
            return Err(AccelError::InvalidInput {
                field: "bore_diameter_mm",
                reason: format!("bore {bore} mm must be smaller than root diameter {d_f} mm"),
            });
        }
    }

    let p_t = PI * m_t;
    let p_b = p_t * alpha_t.cos();

    Ok(GearGeometry {
        transverse_module_mm: m_t,
        transverse_pressure_angle_deg: alpha_t.to_degrees(),
        pitch_diameter_mm: d,
        base_diameter_mm: d_b,
        addendum_mm: h_a,
        dedendum_mm: h_f,
        addendum_diameter_mm: d_a,
        dedendum_diameter_mm: d_f,
        circular_pitch_mm: p_t,
        base_pitch_mm: p_b,
    })
}

/// Evaluates Lewis bending stress and AGMA contact stress for a gear under `load`.
pub fn compute_gear_stress(
    spec: &GearSpec,
    load: &GearLoadSpec,
) -> Result<GearStressResult, AccelError> {
    let geom = compute_gear_geometry(spec)?;
    check_pos("transmitted_torque_nm", load.transmitted_torque_nm)?;
    check_pos("lewis_form_factor_y", load.lewis_form_factor_y)?;
    check_pos("application_factor_ka", load.application_factor_ka)?;
    check_pos("dynamic_factor_kv", load.dynamic_factor_kv)?;
    check_pos("load_distribution_km", load.load_distribution_km)?;
    check_pos("elastic_coeff_cp_sqrt_mpa", load.elastic_coeff_cp_sqrt_mpa)?;
    check_pos("gear_ratio_u", load.gear_ratio_u)?;
    check_pos("allowable_bending_mpa", load.allowable_bending_mpa)?;
    check_pos("allowable_contact_mpa", load.allowable_contact_mpa)?;

    let alpha_t = geom.transverse_pressure_angle_deg.to_radians();
    let beta = spec.helix_angle_deg.to_radians();

    let w_t = 2000.0 * load.transmitted_torque_nm / geom.pitch_diameter_mm;
    let w_r = w_t * alpha_t.tan();
    let w_a = w_t * beta.abs().tan();

    let k_total = load.application_factor_ka * load.dynamic_factor_kv * load.load_distribution_km;
    let sigma_b = (k_total * w_t)
        / (spec.face_width_mm * geom.transverse_module_mm * load.lewis_form_factor_y);

    let i_factor =
        0.5 * alpha_t.cos() * alpha_t.sin() * (load.gear_ratio_u / (load.gear_ratio_u + 1.0));
    let sigma_c = load.elastic_coeff_cp_sqrt_mpa
        * ((w_t * k_total) / (geom.pitch_diameter_mm * spec.face_width_mm * i_factor)).sqrt();

    Ok(GearStressResult {
        tangential_load_n: w_t,
        radial_load_n: w_r,
        axial_load_n: w_a,
        lewis_bending_stress_mpa: sigma_b,
        agma_geometry_factor_i: i_factor,
        agma_contact_stress_mpa: sigma_c,
        bending_safety_factor: load.allowable_bending_mpa / sigma_b,
        contact_safety_factor: load.allowable_contact_mpa / sigma_c,
    })
}

/// Builds an exact 2D involute gear tooth [`Profile2d`] on the XY plane (`z = 0`).
pub fn build_involute_gear_profile(
    spec: &GearSpec,
    involute_samples_per_flank: usize,
) -> Result<Profile2d, AccelError> {
    let geom = compute_gear_geometry(spec)?;
    let n_samples = involute_samples_per_flank.max(2);

    let r_b = 0.5 * geom.base_diameter_mm;
    let r_a = 0.5 * geom.addendum_diameter_mm;
    let r_f = 0.5 * geom.dedendum_diameter_mm;
    let alpha_t = geom.transverse_pressure_angle_deg.to_radians();
    let inv_alpha = alpha_t.tan() - alpha_t;
    let z = f64::from(spec.teeth);

    let psi_p = PI / (2.0 * z) + (2.0 * spec.profile_shift * alpha_t.tan()) / z;
    let psi_b = psi_p + inv_alpha;

    let r_start = r_b.max(r_f);
    let t_start = ((r_start / r_b).powi(2) - 1.0).max(0.0).sqrt();
    let t_tip = ((r_a / r_b).powi(2) - 1.0).max(0.0).sqrt();

    let mut pts: Vec<[f64; 2]> = Vec::with_capacity((spec.teeth as usize) * (2 * n_samples + 4));

    for k in 0..spec.teeth {
        let theta_k = f64::from(k) * TAU / z;

        if r_f < r_b - 1.0e-9 {
            let ang = theta_k - psi_b;
            pts.push([r_f * ang.cos(), r_f * ang.sin()]);
        }

        // Right flank from root/base to tip.
        for s in 0..=n_samples {
            let frac = (s as f64) / (n_samples as f64);
            let t = t_start + frac * (t_tip - t_start);
            let r = r_b * (1.0 + t * t).sqrt();
            let phi = t - t.atan();
            let ang = theta_k - psi_b + phi;
            pts.push([r * ang.cos(), r * ang.sin()]);
        }

        // Left flank from tip down to root/base.
        for s in (0..=n_samples).rev() {
            let frac = (s as f64) / (n_samples as f64);
            let t = t_start + frac * (t_tip - t_start);
            let r = r_b * (1.0 + t * t).sqrt();
            let phi = t - t.atan();
            let ang = theta_k + psi_b - phi;
            pts.push([r * ang.cos(), r * ang.sin()]);
        }

        if r_f < r_b - 1.0e-9 {
            let ang = theta_k + psi_b;
            pts.push([r_f * ang.cos(), r_f * ang.sin()]);
        }
    }

    let outer = ProfileLoop2d::polygon(&pts)?;
    let holes = match spec.bore_diameter_mm {
        Some(d_bore) => vec![ProfileLoop2d::circle([0.0, 0.0], 0.5 * d_bore)?],
        None => Vec::new(),
    };
    Ok(Profile2d::xy(outer, holes)?)
}

/// Builds a watertight 3D B-Rep gear solid extruded along `+Z` by `spec.face_width_mm`.
pub fn build_gear_solid(
    spec: &GearSpec,
    involute_samples_per_flank: usize,
) -> Result<(BrepModel, SolidId, TopologyReport), AccelError> {
    let profile = build_involute_gear_profile(spec, involute_samples_per_flank)?;
    let mut model = BrepModel::new();
    let (solid_id, _) = extrude_profile(
        &mut model,
        &profile,
        ExtrudeConfig::new(spec.face_width_mm, false, OriginFeature::new(1, 0)),
    )?;
    let report = model.check_manifold_and_euler(solid_id)?;
    Ok((model, solid_id, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spur_gear_geometry_lewis_agma_and_3d_solid() -> Result<(), AccelError> {
        let spec = GearSpec {
            module_mm: 3.0,
            teeth: 20,
            pressure_angle_deg: 20.0,
            helix_angle_deg: 0.0,
            face_width_mm: 25.0,
            profile_shift: 0.0,
            bore_diameter_mm: Some(20.0),
        };
        let geom = compute_gear_geometry(&spec)?;
        // Textbook spur values: d = 3*20 = 60 mm, d_b = 60*cos(20 deg), d_a = 66 mm, d_f = 52.5 mm.
        assert!((geom.pitch_diameter_mm - 60.0).abs() < 1.0e-12);
        let expected_db = 60.0 * 20.0_f64.to_radians().cos();
        assert!((geom.base_diameter_mm - expected_db).abs() < 1.0e-12);
        assert!((geom.addendum_diameter_mm - 66.0).abs() < 1.0e-12);
        assert!((geom.dedendum_diameter_mm - 52.5).abs() < 1.0e-12);

        let load = GearLoadSpec {
            transmitted_torque_nm: 60.0,
            lewis_form_factor_y: 0.320,
            application_factor_ka: 1.25,
            dynamic_factor_kv: 1.10,
            load_distribution_km: 1.15,
            elastic_coeff_cp_sqrt_mpa: 191.0,
            gear_ratio_u: 2.0,
            allowable_bending_mpa: 250.0,
            allowable_contact_mpa: 900.0,
        };
        let stress = compute_gear_stress(&spec, &load)?;
        // W_t = 2000 * 60 / 60 = 2000 N.
        assert!((stress.tangential_load_n - 2000.0).abs() < 1.0e-9);
        assert!(stress.axial_load_n.abs() < 1.0e-12);
        let k_tot = 1.25 * 1.10 * 1.15;
        let expected_sigma_b = (k_tot * 2000.0) / (25.0 * 3.0 * 0.320);
        assert!(
            (stress.lewis_bending_stress_mpa - expected_sigma_b).abs() / expected_sigma_b < 1.0e-12
        );
        let a = 20.0_f64.to_radians();
        let expected_i = 0.5 * a.cos() * a.sin() * (2.0 / 3.0);
        let expected_sigma_c = 191.0 * ((2000.0 * k_tot) / (60.0 * 25.0 * expected_i)).sqrt();
        assert!(
            (stress.agma_contact_stress_mpa - expected_sigma_c).abs() / expected_sigma_c < 1.0e-12
        );

        let (_model, _solid, topo) = build_gear_solid(&spec, 4)?;
        assert!(topo.volume > 0.0);
        assert_eq!(topo.genus, 1); // Bore hole gives genus 1.
        Ok(())
    }

    #[test]
    fn helical_gear_transverse_geometry_matches_textbook() -> Result<(), AccelError> {
        let spec = GearSpec {
            module_mm: 2.5,
            teeth: 24,
            pressure_angle_deg: 20.0,
            helix_angle_deg: 15.0,
            face_width_mm: 30.0,
            profile_shift: 0.0,
            bore_diameter_mm: None,
        };
        let geom = compute_gear_geometry(&spec)?;
        let cos_b = 15.0_f64.to_radians().cos();
        let expected_mt = 2.5 / cos_b;
        let expected_d = expected_mt * 24.0;
        let expected_at = (20.0_f64.to_radians().tan() / cos_b).atan().to_degrees();
        assert!((geom.transverse_module_mm - expected_mt).abs() / expected_mt < 1.0e-12);
        assert!((geom.pitch_diameter_mm - expected_d).abs() / expected_d < 1.0e-12);
        assert!((geom.transverse_pressure_angle_deg - expected_at).abs() < 1.0e-12);
        Ok(())
    }
}
