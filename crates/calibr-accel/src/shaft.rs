//! Stepped shaft Euler-Bernoulli deflection, shear/bending moment diagram, Rayleigh
//! critical speed, von Mises safety factor, and revolved 3D B-Rep solid generator.

use std::f64::consts::{PI, TAU};

use cadr::brep::{
    BrepModel, OriginFeature, Profile2d, ProfileLoop2d, RevolveConfig, SolidId, TopologyReport,
    revolve_profile,
};
use serde::{Deserialize, Serialize};

use crate::error::AccelError;

const GRAVITY_MM_S2: f64 = 9806.65;

/// Single cylindrical (solid or hollow) axial step of a shaft.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShaftSegment {
    /// Axial length of this step in millimeters (`> 0`).
    pub length_mm: f64,
    /// Outer diameter in millimeters (`> 0`).
    pub outer_diameter_mm: f64,
    /// Inner bore diameter in millimeters (`0.0` for solid, `< outer_diameter_mm`).
    pub inner_diameter_mm: f64,
}

impl ShaftSegment {
    /// Cross-sectional area `A = pi/4 * (d_o^2 - d_i^2)` in mm^2.
    pub fn area_mm2(&self) -> f64 {
        0.25 * PI * (self.outer_diameter_mm.powi(2) - self.inner_diameter_mm.powi(2))
    }

    /// Second moment of area `I = pi/64 * (d_o^4 - d_i^4)` in mm^4.
    pub fn inertia_mm4(&self) -> f64 {
        (PI / 64.0) * (self.outer_diameter_mm.powi(4) - self.inner_diameter_mm.powi(4))
    }

    /// Polar second moment of area `J = 2 * I` in mm^4.
    pub fn polar_inertia_mm4(&self) -> f64 {
        2.0 * self.inertia_mm4()
    }
}

/// Transverse radial point load applied at axial coordinate `position_mm`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RadialLoad {
    /// Axial coordinate measured from shaft left end (`0..=total_length_mm`) in mm.
    pub position_mm: f64,
    /// Downward transverse force in Newtons.
    pub force_n: f64,
}

/// Simple radial bearing support at axial coordinate `position_mm`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BearingSupport {
    /// Axial coordinate measured from shaft left end (`0..=total_length_mm`) in mm.
    pub position_mm: f64,
}

/// Complete stepped shaft specification for analytical beam analysis and 3D solid generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShaftSpec {
    /// Ordered axial segments from `x = 0` to `x = total_length_mm`.
    pub segments: Vec<ShaftSegment>,
    /// Two radial bearing supports (`supports[0].position_mm < supports[1].position_mm`).
    pub supports: [BearingSupport; 2],
    /// Transverse point loads along the shaft.
    pub loads: Vec<RadialLoad>,
    /// Constant transmitted shaft torque in N*m.
    pub torque_nm: f64,
    /// Young's modulus `E` in MPa (N/mm^2, e.g. `210_000.0` for steel).
    pub youngs_modulus_mpa: f64,
    /// Material density in kg/m^3 (e.g. `7850.0` for steel).
    pub density_kg_m3: f64,
    /// Material yield strength `S_y` in MPa.
    pub yield_strength_mpa: f64,
}

/// Beam response evaluated at an axial station `x_mm`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShaftStationResult {
    /// Axial coordinate in mm.
    pub x_mm: f64,
    /// Shear force `V(x)` in N (evaluated immediately to the right of `x_mm`).
    pub shear_n: f64,
    /// Bending moment `M(x)` in N*mm.
    pub bending_moment_nmm: f64,
    /// Slope `dy/dx` in radians.
    pub slope_rad: f64,
    /// Downward deflection `y(x)` in mm.
    pub deflection_mm: f64,
    /// Outer fiber bending stress `sigma_b` in MPa.
    pub bending_stress_mpa: f64,
    /// Outer fiber torsional shear stress `tau_t` in MPa.
    pub torsional_stress_mpa: f64,
    /// Equivalent von Mises stress `sqrt(sigma_b^2 + 3 * tau_t^2)` in MPa.
    pub von_mises_mpa: f64,
}

/// Complete stepped shaft analytical solution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShaftAnalysisResult {
    /// Total axial shaft length in mm.
    pub total_length_mm: f64,
    /// Total shaft mass in kg.
    pub total_mass_kg: f64,
    /// Reaction force at left and right bearings `[R_A, R_B]` in N.
    pub bearing_reactions_n: [f64; 2],
    /// Maximum absolute bending moment in N*mm.
    pub max_bending_moment_nmm: f64,
    /// Maximum absolute transverse deflection in mm.
    pub max_deflection_mm: f64,
    /// Maximum outer-fiber von Mises stress in MPa.
    pub max_von_mises_mpa: f64,
    /// Static von Mises safety factor `yield_strength_mpa / max_von_mises_mpa`.
    pub safety_factor: f64,
    /// First lateral critical speed via Rayleigh's method in RPM.
    pub critical_speed_rpm: f64,
    /// Evaluated stations along the shaft (all event points plus segment midpoints).
    pub stations: Vec<ShaftStationResult>,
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

#[derive(Debug, Clone, Copy)]
struct ShaftSpan {
    x0: f64,
    x1: f64,
    seg: ShaftSegment,
}

fn validate_shaft(spec: &ShaftSpec) -> Result<(f64, Vec<ShaftSpan>), AccelError> {
    if spec.segments.is_empty() {
        return Err(AccelError::InvalidInput {
            field: "segments",
            reason: "shaft must contain at least one segment".to_string(),
        });
    }
    check_pos("youngs_modulus_mpa", spec.youngs_modulus_mpa)?;
    check_pos("density_kg_m3", spec.density_kg_m3)?;
    check_pos("yield_strength_mpa", spec.yield_strength_mpa)?;
    if !spec.torque_nm.is_finite() {
        return Err(AccelError::InvalidInput {
            field: "torque_nm",
            reason: "must be finite".to_string(),
        });
    }

    let mut spans = Vec::with_capacity(spec.segments.len());
    let mut x = 0.0_f64;
    for seg in &spec.segments {
        check_pos("segment.length_mm", seg.length_mm)?;
        check_pos("segment.outer_diameter_mm", seg.outer_diameter_mm)?;
        if !seg.inner_diameter_mm.is_finite()
            || seg.inner_diameter_mm < 0.0
            || seg.inner_diameter_mm >= seg.outer_diameter_mm
        {
            return Err(AccelError::InvalidInput {
                field: "segment.inner_diameter_mm",
                reason: format!(
                    "must be in [0, outer_diameter_mm), got {}",
                    seg.inner_diameter_mm
                ),
            });
        }
        spans.push(ShaftSpan {
            x0: x,
            x1: x + seg.length_mm,
            seg: *seg,
        });
        x += seg.length_mm;
    }

    let x_a = spec.supports[0].position_mm;
    let x_b = spec.supports[1].position_mm;
    if !x_a.is_finite() || !x_b.is_finite() || x_a < 0.0 || x_b > x || x_b - x_a <= 1.0e-9 {
        return Err(AccelError::InvalidInput {
            field: "supports",
            reason: format!("supports [{x_a}, {x_b}] must satisfy 0 <= x_a < x_b <= {x}"),
        });
    }

    for load in &spec.loads {
        if !load.position_mm.is_finite()
            || load.position_mm < 0.0
            || load.position_mm > x
            || !load.force_n.is_finite()
        {
            return Err(AccelError::InvalidInput {
                field: "loads",
                reason: format!(
                    "load ({}, {}) out of bounds [0, {x}]",
                    load.position_mm, load.force_n
                ),
            });
        }
    }

    Ok((x, spans))
}

fn segment_at(spans: &[ShaftSpan], x_mid: f64) -> ShaftSegment {
    for span in spans {
        if x_mid >= span.x0 - 1.0e-9 && x_mid <= span.x1 + 1.0e-9 {
            return span.seg;
        }
    }
    spans[spans.len() - 1].seg
}

struct BeamSolve {
    reactions: [f64; 2],
    xs: Vec<f64>,
    shear: Vec<f64>,
    moment: Vec<f64>,
    slope: Vec<f64>,
    deflection: Vec<f64>,
}

fn solve_euler_bernoulli(
    spans: &[ShaftSpan],
    supports: [f64; 2],
    loads: &[(f64, f64)],
    youngs_modulus_mpa: f64,
    extra_stations: &[f64],
) -> BeamSolve {
    let x_a = supports[0];
    let x_b = supports[1];
    let total_force: f64 = loads.iter().map(|(_, f)| *f).sum();
    let moment_about_a: f64 = loads.iter().map(|(x, f)| f * (x - x_a)).sum();
    let r_b = moment_about_a / (x_b - x_a);
    let r_a = total_force - r_b;

    let mut xs: Vec<f64> = Vec::new();
    for span in spans {
        xs.push(span.x0);
        xs.push(0.5 * (span.x0 + span.x1));
        xs.push(span.x1);
    }
    xs.push(x_a);
    xs.push(x_b);
    for &(xl, _) in loads {
        xs.push(xl);
    }
    for &xe in extra_stations {
        xs.push(xe);
    }
    xs.sort_by(f64::total_cmp);
    xs.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-9);

    let eval_moment = |x: f64| -> f64 {
        let mut m = r_a * (x - x_a).max(0.0) + r_b * (x - x_b).max(0.0);
        for &(xl, fl) in loads {
            m -= fl * (x - xl).max(0.0);
        }
        m
    };

    let eval_shear_right = |x: f64| -> f64 {
        let mut v = 0.0;
        if x >= x_a - 1.0e-12 {
            v += r_a;
        }
        if x >= x_b - 1.0e-12 {
            v += r_b;
        }
        for &(xl, fl) in loads {
            if x >= xl - 1.0e-12 {
                v -= fl;
            }
        }
        v
    };

    let n = xs.len();
    let mut moment = Vec::with_capacity(n);
    let mut shear = Vec::with_capacity(n);
    for &x in &xs {
        moment.push(eval_moment(x));
        shear.push(eval_shear_right(x));
    }

    // Exact analytical piecewise-cubic integration of E*I(x) * y''(x) = -M(x).
    let mut theta_p = vec![0.0_f64; n];
    let mut y_p = vec![0.0_f64; n];
    for i in 0..(n - 1) {
        let x0 = xs[i];
        let x1 = xs[i + 1];
        let h = x1 - x0;
        let seg = segment_at(spans, 0.5 * (x0 + x1));
        let ei = youngs_modulus_mpa * seg.inertia_mm4();
        let m0 = moment[i];
        let m1 = moment[i + 1];
        let dm = (m1 - m0) / h;

        let d_theta = -(m0 * h + 0.5 * dm * h * h) / ei;
        let d_y = theta_p[i] * h - (0.5 * m0 * h * h + (1.0 / 6.0) * dm * h.powi(3)) / ei;
        theta_p[i + 1] = theta_p[i] + d_theta;
        y_p[i + 1] = y_p[i] + d_y;
    }

    let idx_a = xs
        .iter()
        .position(|&x| (x - x_a).abs() <= 1.0e-9)
        .unwrap_or(0);
    let idx_b = xs
        .iter()
        .position(|&x| (x - x_b).abs() <= 1.0e-9)
        .unwrap_or(n - 1);

    let c1 = -(y_p[idx_b] - y_p[idx_a]) / (x_b - x_a);
    let c0 = -y_p[idx_a] - c1 * x_a;

    let mut slope = Vec::with_capacity(n);
    let mut deflection = Vec::with_capacity(n);
    for i in 0..n {
        slope.push(theta_p[i] + c1);
        deflection.push(y_p[i] + c1 * xs[i] + c0);
    }

    BeamSolve {
        reactions: [r_a, r_b],
        xs,
        shear,
        moment,
        slope,
        deflection,
    }
}

/// Performs exact analytical stepped-shaft beam, stress, and Rayleigh critical-speed analysis.
pub fn analyze_shaft(spec: &ShaftSpec) -> Result<ShaftAnalysisResult, AccelError> {
    let (total_length_mm, spans) = validate_shaft(spec)?;
    let supports = [spec.supports[0].position_mm, spec.supports[1].position_mm];
    let loads: Vec<(f64, f64)> = spec
        .loads
        .iter()
        .map(|l| (l.position_mm, l.force_n))
        .collect();

    let solved = solve_euler_bernoulli(&spans, supports, &loads, spec.youngs_modulus_mpa, &[]);

    let torque_nmm = spec.torque_nm * 1000.0;
    let mut stations = Vec::with_capacity(solved.xs.len());
    let mut max_bending_moment_nmm = 0.0_f64;
    let mut max_deflection_mm = 0.0_f64;
    let mut max_von_mises_mpa = 0.0_f64;

    for i in 0..solved.xs.len() {
        let x = solved.xs[i];
        let m = solved.moment[i];
        let y = solved.deflection[i];

        // At a step junction, evaluate the smaller (higher-stress) adjacent section.
        let mut worst_sigma_b = 0.0_f64;
        let mut worst_tau_t = 0.0_f64;
        let mut worst_vm = 0.0_f64;
        for span in &spans {
            if x >= span.x0 - 1.0e-9 && x <= span.x1 + 1.0e-9 {
                let seg = span.seg;
                let r_out = 0.5 * seg.outer_diameter_mm;
                let sigma_b = (m.abs() * r_out) / seg.inertia_mm4();
                let tau_t = (torque_nmm.abs() * r_out) / seg.polar_inertia_mm4();
                let vm = (sigma_b * sigma_b + 3.0 * tau_t * tau_t).sqrt();
                if vm >= worst_vm {
                    worst_vm = vm;
                    worst_sigma_b = sigma_b;
                    worst_tau_t = tau_t;
                }
            }
        }

        max_bending_moment_nmm = max_bending_moment_nmm.max(m.abs());
        max_deflection_mm = max_deflection_mm.max(y.abs());
        max_von_mises_mpa = max_von_mises_mpa.max(worst_vm);

        stations.push(ShaftStationResult {
            x_mm: x,
            shear_n: solved.shear[i],
            bending_moment_nmm: m,
            slope_rad: solved.slope[i],
            deflection_mm: y,
            bending_stress_mpa: worst_sigma_b,
            torsional_stress_mpa: worst_tau_t,
            von_mises_mpa: worst_vm,
        });
    }

    // Rayleigh first critical speed using lumped self-weight slices (8 slices per segment).
    let mut weight_loads: Vec<(f64, f64)> = Vec::new();
    let mut station_xs: Vec<f64> = Vec::new();
    let mut total_mass_kg = 0.0_f64;
    let slices_per_seg = 8usize;
    for span in &spans {
        let seg = span.seg;
        let seg_mass_kg = seg.area_mm2() * seg.length_mm * 1.0e-9 * spec.density_kg_m3;
        total_mass_kg += seg_mass_kg;
        let dm_kg = seg_mass_kg / (slices_per_seg as f64);
        let dw_n = dm_kg * (GRAVITY_MM_S2 * 1.0e-3);
        let dx = (span.x1 - span.x0) / (slices_per_seg as f64);
        for k in 0..slices_per_seg {
            let x_mid = span.x0 + (k as f64 + 0.5) * dx;
            weight_loads.push((x_mid, dw_n));
            station_xs.push(x_mid);
        }
    }

    let grav_solve = solve_euler_bernoulli(
        &spans,
        supports,
        &weight_loads,
        spec.youngs_modulus_mpa,
        &station_xs,
    );

    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for &(x_mid, dw_n) in &weight_loads {
        if let Some(idx) = grav_solve
            .xs
            .iter()
            .position(|&x| (x - x_mid).abs() <= 1.0e-9)
        {
            let y_i = grav_solve.deflection[idx].abs();
            num += dw_n * y_i;
            den += dw_n * y_i * y_i;
        }
    }

    let critical_speed_rpm = if den > 1.0e-24 && num > 0.0 {
        let omega_rad_s = (GRAVITY_MM_S2 * num / den).sqrt();
        omega_rad_s * (30.0 / PI)
    } else {
        f64::INFINITY
    };

    let safety_factor = if max_von_mises_mpa > 1.0e-12 {
        spec.yield_strength_mpa / max_von_mises_mpa
    } else {
        f64::INFINITY
    };

    Ok(ShaftAnalysisResult {
        total_length_mm,
        total_mass_kg,
        bearing_reactions_n: solved.reactions,
        max_bending_moment_nmm,
        max_deflection_mm,
        max_von_mises_mpa,
        safety_factor,
        critical_speed_rpm,
        stations,
    })
}

/// Builds a watertight revolved 3D B-Rep solid for a stepped shaft around the `+X` axis.
pub fn build_shaft_solid(
    spec: &ShaftSpec,
) -> Result<(BrepModel, SolidId, TopologyReport), AccelError> {
    let (_total_len, spans) = validate_shaft(spec)?;

    let mut pts: Vec<[f64; 2]> = Vec::new();
    // Forward along outer stepped contour.
    for (idx, span) in spans.iter().enumerate() {
        let r_out = 0.5 * span.seg.outer_diameter_mm;
        if idx == 0 {
            pts.push([span.x0, r_out]);
        } else {
            let prev_r = 0.5 * spans[idx - 1].seg.outer_diameter_mm;
            if (r_out - prev_r).abs() > 1.0e-9 {
                pts.push([span.x0, r_out]);
            }
        }
        pts.push([span.x1, r_out]);
    }

    // Backward along inner bore / axis contour.
    for (idx, span) in spans.iter().enumerate().rev() {
        let r_in = 0.5 * span.seg.inner_diameter_mm;
        if idx == spans.len() - 1 {
            pts.push([span.x1, r_in]);
        } else {
            let next_r = 0.5 * spans[idx + 1].seg.inner_diameter_mm;
            if (r_in - next_r).abs() > 1.0e-9 {
                pts.push([span.x1, r_in]);
            }
        }
        pts.push([span.x0, r_in]);
    }

    // Remove consecutive duplicate points if any.
    pts.dedup_by(|a, b| (a[0] - b[0]).abs() <= 1.0e-12 && (a[1] - b[1]).abs() <= 1.0e-12);

    let outer = ProfileLoop2d::polygon(&pts)?;
    let profile = Profile2d::xy(outer, Vec::new())?;
    let mut model = BrepModel::new();
    let (solid_id, _) = revolve_profile(
        &mut model,
        &profile,
        RevolveConfig::new(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            TAU,
            OriginFeature::new(1, 0),
        ),
    )?;
    let report = model.check_manifold_and_euler(solid_id)?;
    Ok((model, solid_id, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_simply_supported_shaft_matches_exact_textbook_formulas() -> Result<(), AccelError> {
        // Uniform solid shaft: L = 400 mm, d = 40 mm, central load F = 2000 N, T = 100 N*m.
        let l = 400.0;
        let d = 40.0;
        let f = 2000.0;
        let t_nm = 100.0;
        let e_mpa = 210_000.0;
        let rho = 7850.0;
        let sy = 400.0;

        let spec = ShaftSpec {
            segments: vec![ShaftSegment {
                length_mm: l,
                outer_diameter_mm: d,
                inner_diameter_mm: 0.0,
            }],
            supports: [
                BearingSupport { position_mm: 0.0 },
                BearingSupport { position_mm: l },
            ],
            loads: vec![RadialLoad {
                position_mm: 0.5 * l,
                force_n: f,
            }],
            torque_nm: t_nm,
            youngs_modulus_mpa: e_mpa,
            density_kg_m3: rho,
            yield_strength_mpa: sy,
        };

        let res = analyze_shaft(&spec)?;
        let i_mm4 = PI * d.powi(4) / 64.0;
        let expected_m_max = f * l / 4.0;
        let expected_y_max = (f * l.powi(3)) / (48.0 * e_mpa * i_mm4);
        let expected_sigma_b = (expected_m_max * 0.5 * d) / i_mm4;
        let expected_tau_t = (t_nm * 1000.0 * 0.5 * d) / (2.0 * i_mm4);
        let expected_vm =
            (expected_sigma_b * expected_sigma_b + 3.0 * expected_tau_t * expected_tau_t).sqrt();

        assert!((res.bearing_reactions_n[0] - 1000.0).abs() < 1.0e-9);
        assert!((res.bearing_reactions_n[1] - 1000.0).abs() < 1.0e-9);
        assert!((res.max_bending_moment_nmm - expected_m_max).abs() / expected_m_max < 1.0e-12);
        assert!((res.max_deflection_mm - expected_y_max).abs() / expected_y_max < 1.0e-12);
        assert!((res.max_von_mises_mpa - expected_vm).abs() / expected_vm < 1.0e-12);
        assert!((res.safety_factor - (sy / expected_vm)).abs() / (sy / expected_vm) < 1.0e-12);

        // Analytical first natural frequency of a simply supported uniform Euler-Bernoulli beam:
        // omega_1 = (pi / L)^2 * sqrt(E * I / (rho * A)) (in consistent SI units).
        let a_m2 = 0.25 * PI * (d * 1.0e-3_f64).powi(2);
        let i_m4 = i_mm4 * 1.0e-12;
        let e_pa = e_mpa * 1.0e6;
        let l_m = l * 1.0e-3;
        let omega_exact = (PI / l_m).powi(2) * (e_pa * i_m4 / (rho * a_m2)).sqrt();
        let rpm_exact = omega_exact * 30.0 / PI;
        let rpm_rel_err = (res.critical_speed_rpm - rpm_exact).abs() / rpm_exact;
        assert!(
            rpm_rel_err < 1.0e-2,
            "Rayleigh critical speed rel err = {rpm_rel_err:.3e}"
        );
        Ok(())
    }

    #[test]
    fn stepped_shaft_revolved_3d_solid_is_watertight_with_exact_volume() -> Result<(), AccelError> {
        let spec = ShaftSpec {
            segments: vec![
                ShaftSegment {
                    length_mm: 60.0,
                    outer_diameter_mm: 30.0,
                    inner_diameter_mm: 0.0,
                },
                ShaftSegment {
                    length_mm: 120.0,
                    outer_diameter_mm: 45.0,
                    inner_diameter_mm: 0.0,
                },
                ShaftSegment {
                    length_mm: 60.0,
                    outer_diameter_mm: 30.0,
                    inner_diameter_mm: 0.0,
                },
            ],
            supports: [
                BearingSupport { position_mm: 30.0 },
                BearingSupport { position_mm: 210.0 },
            ],
            loads: vec![RadialLoad {
                position_mm: 120.0,
                force_n: 3000.0,
            }],
            torque_nm: 80.0,
            youngs_modulus_mpa: 210_000.0,
            density_kg_m3: 7850.0,
            yield_strength_mpa: 450.0,
        };

        let (_model, _solid, topo) = build_shaft_solid(&spec)?;
        let expected_vol: f64 = spec
            .segments
            .iter()
            .map(|s| s.area_mm2() * s.length_mm)
            .sum();
        let rel_err = (topo.volume - expected_vol).abs() / expected_vol;
        assert!(
            rel_err < 1.0e-6,
            "revolved stepped shaft volume rel err = {rel_err:.3e}"
        );
        Ok(())
    }
}
