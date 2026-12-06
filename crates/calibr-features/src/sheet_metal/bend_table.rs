//! V-die bend allowance, outside setback, bend deduction, and empirical press-brake bend tables.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::error::FeatureError;

const ANGLE_EPS_RAD: f64 = 1e-9;
const GROUP_TOL: f64 = 1e-9;

/// Method used to compute flat-pattern bend allowance and bend deduction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BendAllowanceModel {
    /// Constant neutral-axis K-factor model (`BA = theta * (R + K * t)`).
    KFactor {
        /// Neutral-axis ratio `K` in `[0.0, 1.0]`.
        k: f64,
    },
    /// DIN 6935 empirical bend-allowance formula (`k_din = (0.65 + 0.5 * log10(R / t)).clamp(0.65, 1.0)`).
    Din6935,
    /// Empirical V-die press-brake bend deduction table with piecewise-linear interpolation.
    Table(BendTable),
}

/// Single measured press-brake bend deduction entry for a tooling and sheet combination.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BendTableEntry {
    /// Included bend angle in degrees (`0 < angle_deg < 180`).
    pub angle_deg: f64,
    /// Sheet thickness in millimeters (`> 0`).
    pub thickness_mm: f64,
    /// Formed inside bend radius in millimeters (`>= 0`).
    pub inner_radius_mm: f64,
    /// Empirical bend deduction in millimeters (`BD = 2 * OSSB - BA`).
    pub bend_deduction_mm: f64,
    /// V-die opening width in millimeters (`> 0`).
    pub v_die_opening_mm: f64,
}

/// Press-brake V-die bend deduction table with JSON persistence and interpolation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BendTable {
    /// Human-readable table identifier.
    pub name: String,
    /// Sheet material grade description.
    pub material: String,
    /// Nominal punch tip radius in millimeters.
    pub punch_radius_mm: f64,
    /// Minimum supported flange length in millimeters for the smallest die in the table.
    pub min_flange_mm: f64,
    /// Empirical bend deduction entries.
    pub entries: Vec<BendTableEntry>,
}

impl BendTable {
    /// Parses and validates a [`BendTable`] from JSON text.
    pub fn from_json(json: &str) -> Result<Self, FeatureError> {
        let table: Self = serde_json::from_str(json).map_err(|err| {
            FeatureError::InvalidParameter(format!("invalid bend table JSON: {err}"))
        })?;
        table.validate()?;
        Ok(table)
    }

    /// Serializes this [`BendTable`] to formatted JSON after validation.
    pub fn to_json(&self) -> Result<String, FeatureError> {
        self.validate()?;
        serde_json::to_string_pretty(self).map_err(|err| {
            FeatureError::InvalidParameter(format!("failed to serialize bend table: {err}"))
        })
    }

    /// Returns a standard mild-steel V12 / V16 / V24 air-bending press-brake table for
    /// 1.5 mm, 2.0 mm, and 3.0 mm sheet thicknesses.
    pub fn standard_mild_steel_v_die() -> Self {
        let specs = [
            (1.5_f64, 12.0_f64, 1.5_f64, 0.40_f64),
            (1.5_f64, 12.0_f64, 2.0_f64, 0.41_f64),
            (2.0_f64, 16.0_f64, 2.0_f64, 0.42_f64),
            (2.0_f64, 16.0_f64, 2.5_f64, 0.43_f64),
            (3.0_f64, 24.0_f64, 3.0_f64, 0.42_f64),
            (3.0_f64, 24.0_f64, 4.0_f64, 0.44_f64),
        ];
        let angles = [30.0_f64, 45.0, 60.0, 90.0, 120.0, 135.0];
        let mut entries = Vec::with_capacity(specs.len() * angles.len());

        for &(thickness_mm, v_die_opening_mm, inner_radius_mm, k) in &specs {
            for &angle_deg in &angles {
                let theta = angle_deg.to_radians();
                let ossb = (inner_radius_mm + thickness_mm) * (0.5 * theta).tan();
                let ba = theta * (inner_radius_mm + k * thickness_mm);
                let bend_deduction_mm = 2.0 * ossb - ba;
                entries.push(BendTableEntry {
                    angle_deg,
                    thickness_mm,
                    inner_radius_mm,
                    bend_deduction_mm,
                    v_die_opening_mm,
                });
            }
        }

        Self {
            name: "Mild Steel Air-Bend V12/V16/V24".to_string(),
            material: "Cold-Rolled Mild Steel".to_string(),
            punch_radius_mm: 1.5,
            min_flange_mm: 8.4,
            entries,
        }
    }

    /// Validates all table metadata and entries.
    pub fn validate(&self) -> Result<(), FeatureError> {
        if !self.punch_radius_mm.is_finite() || self.punch_radius_mm < 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "punch_radius_mm must be finite and non-negative, got {}",
                self.punch_radius_mm
            )));
        }
        if !self.min_flange_mm.is_finite() || self.min_flange_mm <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "min_flange_mm must be finite and positive, got {}",
                self.min_flange_mm
            )));
        }
        if self.entries.is_empty() {
            return Err(FeatureError::InvalidParameter(
                "bend table must contain at least one entry".to_string(),
            ));
        }
        for (idx, e) in self.entries.iter().enumerate() {
            if !e.angle_deg.is_finite() || e.angle_deg <= 0.0 || e.angle_deg >= 180.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "bend table entry {idx} has invalid angle_deg {}",
                    e.angle_deg
                )));
            }
            if !e.thickness_mm.is_finite() || e.thickness_mm <= 0.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "bend table entry {idx} has invalid thickness_mm {}",
                    e.thickness_mm
                )));
            }
            if !e.inner_radius_mm.is_finite() || e.inner_radius_mm < 0.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "bend table entry {idx} has invalid inner_radius_mm {}",
                    e.inner_radius_mm
                )));
            }
            if !e.bend_deduction_mm.is_finite() {
                return Err(FeatureError::InvalidParameter(format!(
                    "bend table entry {idx} has non-finite bend_deduction_mm"
                )));
            }
            if !e.v_die_opening_mm.is_finite() || e.v_die_opening_mm <= 0.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "bend table entry {idx} has invalid v_die_opening_mm {}",
                    e.v_die_opening_mm
                )));
            }
        }
        Ok(())
    }

    /// Interpolates bend deduction deterministically over `(thickness_mm, inner_radius_mm, angle_deg)`.
    pub fn lookup_deduction(
        &self,
        angle_deg: f64,
        thickness_mm: f64,
        inner_radius_mm: f64,
    ) -> Result<f64, FeatureError> {
        self.validate()?;
        if !angle_deg.is_finite() || angle_deg <= 0.0 || angle_deg >= 180.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "lookup angle_deg must be finite in (0, 180), got {angle_deg}"
            )));
        }
        if !thickness_mm.is_finite() || thickness_mm <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "lookup thickness_mm must be finite and positive, got {thickness_mm}"
            )));
        }
        if !inner_radius_mm.is_finite() || inner_radius_mm < 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "lookup inner_radius_mm must be finite and non-negative, got {inner_radius_mm}"
            )));
        }

        let mut sorted: Vec<&BendTableEntry> = self.entries.iter().collect();
        sorted.sort_by(|a, b| {
            a.thickness_mm
                .total_cmp(&b.thickness_mm)
                .then_with(|| a.inner_radius_mm.total_cmp(&b.inner_radius_mm))
                .then_with(|| a.angle_deg.total_cmp(&b.angle_deg))
        });

        let thickness_groups = group_sorted_by(&sorted, |e| e.thickness_mm);
        let mut t_samples = Vec::with_capacity(thickness_groups.len());
        let mut a_pts = Vec::new();
        for t_slice in thickness_groups {
            let t_val = t_slice[0].thickness_mm;
            let radius_groups = group_sorted_by(t_slice, |e| e.inner_radius_mm);
            let mut r_samples = Vec::with_capacity(radius_groups.len());
            for r_slice in radius_groups {
                let r_val = r_slice[0].inner_radius_mm;
                a_pts.clear();
                a_pts.extend(r_slice.iter().map(|e| (e.angle_deg, e.bend_deduction_mm)));
                let bd_at_angle = interp_1d_piecewise(&a_pts, angle_deg);
                r_samples.push((r_val, bd_at_angle));
            }
            let bd_at_radius = interp_1d_piecewise(&r_samples, inner_radius_mm);
            t_samples.push((t_val, bd_at_radius));
        }

        Ok(interp_1d_piecewise(&t_samples, thickness_mm))
    }
}

/// Analytical bend parameters computed for one flange bend.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BendCalculation {
    /// Neutral-axis arc length along the bend in millimeters.
    pub bend_allowance_mm: f64,
    /// Outside setback from the bend tangent line to the outside mold line intersection.
    pub outside_setback_mm: f64,
    /// Total length deducted from the sum of outside mold line leg lengths (`2 * OSSB - BA`).
    pub bend_deduction_mm: f64,
    /// Effective neutral-axis K-factor corresponding to `bend_allowance_mm`.
    pub effective_k_factor: f64,
}

/// Computes exact bend allowance, outside setback, bend deduction, and effective K-factor.
pub fn compute_bend(
    model: &BendAllowanceModel,
    thickness_mm: f64,
    inner_radius_mm: f64,
    angle_rad: f64,
) -> Result<BendCalculation, FeatureError> {
    if !thickness_mm.is_finite() || thickness_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "thickness_mm must be finite and positive, got {thickness_mm}"
        )));
    }
    if !inner_radius_mm.is_finite() || inner_radius_mm < 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "inner_radius_mm must be finite and non-negative, got {inner_radius_mm}"
        )));
    }
    if !angle_rad.is_finite() || angle_rad <= ANGLE_EPS_RAD || angle_rad >= PI - ANGLE_EPS_RAD {
        return Err(FeatureError::InvalidParameter(format!(
            "angle_rad must be finite and strictly inside (0, PI), got {angle_rad}"
        )));
    }

    let ossb = (inner_radius_mm + thickness_mm) * (0.5 * angle_rad).tan();

    match model {
        BendAllowanceModel::KFactor { k } => {
            if !(0.0..=1.0).contains(k) {
                return Err(FeatureError::InvalidParameter(format!(
                    "K-factor must be finite in [0.0, 1.0], got {k}"
                )));
            }
            let ba = angle_rad * (inner_radius_mm + (*k) * thickness_mm);
            let bd = 2.0 * ossb - ba;
            Ok(BendCalculation {
                bend_allowance_mm: ba,
                outside_setback_mm: ossb,
                bend_deduction_mm: bd,
                effective_k_factor: *k,
            })
        }
        BendAllowanceModel::Din6935 => {
            if inner_radius_mm <= 0.0 {
                return Err(FeatureError::InvalidParameter(
                    "DIN 6935 bend model requires inner_radius_mm > 0".to_string(),
                ));
            }
            let ratio = inner_radius_mm / thickness_mm;
            let k_din = if ratio <= 5.0 {
                (0.65 + 0.5 * ratio.log10()).clamp(0.65, 1.0)
            } else {
                1.0
            };
            let ba = angle_rad * (inner_radius_mm + 0.5 * thickness_mm * k_din);
            let bd = 2.0 * ossb - ba;
            Ok(BendCalculation {
                bend_allowance_mm: ba,
                outside_setback_mm: ossb,
                bend_deduction_mm: bd,
                effective_k_factor: 0.5 * k_din,
            })
        }
        BendAllowanceModel::Table(table) => {
            let angle_deg = angle_rad.to_degrees();
            let bd = table.lookup_deduction(angle_deg, thickness_mm, inner_radius_mm)?;
            let ba = 2.0 * ossb - bd;
            let effective_k_factor = (ba / angle_rad - inner_radius_mm) / thickness_mm;
            Ok(BendCalculation {
                bend_allowance_mm: ba,
                outside_setback_mm: ossb,
                bend_deduction_mm: bd,
                effective_k_factor,
            })
        }
    }
}

fn group_sorted_by<T, F>(slice: &[T], key: F) -> Vec<&[T]>
where
    F: Fn(&T) -> f64,
{
    if slice.is_empty() {
        return Vec::new();
    }
    let mut groups = Vec::new();
    let mut start = 0usize;
    let mut anchor = key(&slice[0]);
    for (idx, item) in slice.iter().enumerate().skip(1) {
        let cur = key(item);
        if (cur - anchor).abs() > GROUP_TOL {
            groups.push(&slice[start..idx]);
            start = idx;
            anchor = cur;
        }
    }
    groups.push(&slice[start..]);
    groups
}

fn interp_1d_piecewise(pts: &[(f64, f64)], x: f64) -> f64 {
    if pts.len() == 1 {
        return pts[0].1;
    }
    if x <= pts[0].0 {
        return pts[0].1;
    }
    let last = pts.len() - 1;
    if x >= pts[last].0 {
        return pts[last].1;
    }
    for w in pts.windows(2) {
        let (x0, y0) = w[0];
        let (x1, y1) = w[1];
        if x <= x1 {
            let span = x1 - x0;
            if span.abs() <= 1e-12 {
                return y0;
            }
            let frac = (x - x0) / span;
            return y0 + frac * (y1 - y0);
        }
    }
    pts[last].1
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI};

    use super::*;

    #[test]
    fn k_factor_and_din6935_analytical_values() -> Result<(), FeatureError> {
        let calc = compute_bend(&BendAllowanceModel::KFactor { k: 0.4 }, 2.0, 2.0, FRAC_PI_2)?;
        let expected_ba = FRAC_PI_2 * (2.0 + 0.4 * 2.0);
        let expected_ossb = 4.0;
        let expected_bd = 8.0 - expected_ba;
        assert!((calc.bend_allowance_mm - expected_ba).abs() < 1e-12);
        assert!((calc.outside_setback_mm - expected_ossb).abs() < 1e-12);
        assert!((calc.bend_deduction_mm - expected_bd).abs() < 1e-12);
        assert!((calc.effective_k_factor - 0.4).abs() < 1e-12);

        // DIN 6935 at R/t = 1.0 -> k_din = 0.65, effective K = 0.325.
        let din_eq = compute_bend(&BendAllowanceModel::Din6935, 2.0, 2.0, FRAC_PI_2)?;
        let expected_din_ba = FRAC_PI_2 * (2.0 + 0.5 * 2.0 * 0.65);
        assert!((din_eq.bend_allowance_mm - expected_din_ba).abs() < 1e-12);
        assert!((din_eq.outside_setback_mm - 4.0).abs() < 1e-12);
        assert!((din_eq.bend_deduction_mm - (8.0 - expected_din_ba)).abs() < 1e-12);
        assert!((din_eq.effective_k_factor - 0.325).abs() < 1e-12);

        // DIN 6935 at R/t > 5.0 -> k_din = 1.0, effective K = 0.5.
        let din_large = compute_bend(&BendAllowanceModel::Din6935, 2.0, 12.0, FRAC_PI_2)?;
        let expected_large_ba = FRAC_PI_2 * (12.0 + 1.0);
        assert!((din_large.bend_allowance_mm - expected_large_ba).abs() < 1e-12);
        assert!((din_large.effective_k_factor - 0.5).abs() < 1e-12);

        // Invalid angles rejected cleanly.
        assert!(compute_bend(&BendAllowanceModel::Din6935, 2.0, 2.0, 0.0).is_err());
        assert!(compute_bend(&BendAllowanceModel::Din6935, 2.0, 2.0, PI).is_err());
        assert!(compute_bend(&BendAllowanceModel::Din6935, 2.0, 0.0, FRAC_PI_2).is_err());
        Ok(())
    }

    #[test]
    fn bend_table_json_roundtrip_and_piecewise_interpolation() -> Result<(), FeatureError> {
        let table = BendTable::standard_mild_steel_v_die();
        let json = table.to_json()?;
        let parsed = BendTable::from_json(&json)?;
        assert_eq!(parsed.name, table.name);
        assert_eq!(parsed.material, table.material);
        assert!((parsed.punch_radius_mm - table.punch_radius_mm).abs() < 1e-12);
        assert!((parsed.min_flange_mm - table.min_flange_mm).abs() < 1e-12);
        assert_eq!(parsed.entries.len(), table.entries.len());
        for (orig, dec) in table.entries.iter().zip(&parsed.entries) {
            assert!((dec.angle_deg - orig.angle_deg).abs() < 1e-12);
            assert!((dec.thickness_mm - orig.thickness_mm).abs() < 1e-12);
            assert!((dec.inner_radius_mm - orig.inner_radius_mm).abs() < 1e-12);
            assert!((dec.bend_deduction_mm - orig.bend_deduction_mm).abs() < 1e-12);
            assert!((dec.v_die_opening_mm - orig.v_die_opening_mm).abs() < 1e-12);
        }

        // Exact table lookup at 2.0 mm, R=2.0 mm, 90 deg.
        let bd_90 = parsed.lookup_deduction(90.0, 2.0, 2.0)?;
        let expected_90 = 8.0 - FRAC_PI_2 * (2.0 + 0.42 * 2.0);
        assert!((bd_90 - expected_90).abs() < 1e-12);

        // Piecewise-linear midpoint in angle between 60 deg and 90 deg at t=2.0, R=2.0.
        let bd_60 = parsed.lookup_deduction(60.0, 2.0, 2.0)?;
        let bd_75 = parsed.lookup_deduction(75.0, 2.0, 2.0)?;
        assert!((bd_75 - 0.5 * (bd_60 + bd_90)).abs() < 1e-12);

        // Piecewise-linear midpoint in thickness between t=1.5 (R=2.0) and t=2.0 (R=2.0) at 90 deg.
        let bd_t15 = parsed.lookup_deduction(90.0, 1.5, 2.0)?;
        let bd_t175 = parsed.lookup_deduction(90.0, 1.75, 2.0)?;
        assert!((bd_t175 - 0.5 * (bd_t15 + bd_90)).abs() < 1e-12);

        // Table-driven compute_bend matches lookup_deduction and exact OSSB/BA relation.
        let calc = compute_bend(&BendAllowanceModel::Table(parsed), 2.0, 2.0, FRAC_PI_2)?;
        assert!((calc.bend_deduction_mm - bd_90).abs() < 1e-12);
        assert!(
            (calc.bend_allowance_mm + calc.bend_deduction_mm - 2.0 * calc.outside_setback_mm).abs()
                < 1e-12
        );
        Ok(())
    }
}
