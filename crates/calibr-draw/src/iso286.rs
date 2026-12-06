//! ISO 286-1 / ISO 286-2 limits, fits, IT grades (`IT5`..`IT11`), and fundamental deviations.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::DrawError;

/// Upper nominal diameter bounds in millimeters for the 13 main ISO 286 size steps (`0 < d <= 500`).
const MAIN_STEP_UPPER_MM: [f64; 13] = [
    3.0, 6.0, 10.0, 18.0, 30.0, 50.0, 80.0, 120.0, 180.0, 250.0, 315.0, 400.0, 500.0,
];

/// ISO 286-1 standard tolerance values in micrometers for grades `IT4..=IT11` (`index = grade - 4`).
/// `IT4` is included to compute `Delta = IT_n - IT_{n-1}` for `K5`, `M5`, `N5`, and `P5`.
const IT_GRADES_UM: [[i32; 8]; 13] = [
    // IT4, IT5, IT6, IT7, IT8, IT9, IT10, IT11
    [3, 4, 6, 10, 14, 25, 40, 60],       // (0, 3]
    [4, 5, 8, 12, 18, 30, 48, 75],       // (3, 6]
    [4, 6, 9, 15, 22, 36, 58, 90],       // (6, 10]
    [5, 8, 11, 18, 27, 43, 70, 110],     // (10, 18]
    [6, 9, 13, 21, 33, 52, 84, 130],     // (18, 30]
    [7, 11, 16, 25, 39, 62, 100, 160],   // (30, 50]
    [8, 13, 19, 30, 46, 74, 120, 190],   // (50, 80]
    [10, 15, 22, 35, 54, 87, 140, 220],  // (80, 120]
    [12, 18, 25, 40, 63, 100, 160, 250], // (120, 180]
    [14, 20, 29, 46, 72, 115, 185, 290], // (180, 250]
    [16, 23, 32, 52, 81, 130, 210, 320], // (250, 315]
    [18, 25, 36, 57, 89, 140, 230, 360], // (315, 400]
    [20, 27, 40, 63, 97, 155, 250, 400], // (400, 500]
];

/// Shaft `f` upper fundamental deviations `es` (negative, micrometers).
const SHAFT_F_ES_UM: [i32; 13] = [
    -6, -10, -13, -16, -20, -25, -30, -36, -43, -50, -56, -62, -68,
];

/// Shaft `g` upper fundamental deviations `es` (negative, micrometers).
const SHAFT_G_ES_UM: [i32; 13] = [-2, -4, -5, -6, -7, -9, -10, -12, -14, -15, -17, -18, -20];

/// Shaft `k` (`IT4..=IT7`) lower fundamental deviations `ei` (non-negative, micrometers).
const SHAFT_K_EI_LOW_GRADE_UM: [i32; 13] = [0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5];

/// Shaft `m` lower fundamental deviations `ei` (positive, micrometers).
const SHAFT_M_EI_UM: [i32; 13] = [2, 4, 6, 7, 8, 9, 11, 13, 15, 17, 20, 21, 23];

/// Shaft `n` lower fundamental deviations `ei` (positive, micrometers).
const SHAFT_N_EI_UM: [i32; 13] = [4, 8, 10, 12, 15, 17, 20, 23, 27, 31, 34, 37, 40];

/// Shaft `p` lower fundamental deviations `ei` (positive, micrometers).
const SHAFT_P_EI_UM: [i32; 13] = [6, 12, 15, 18, 22, 26, 32, 37, 43, 50, 56, 62, 68];

/// Subdivided upper bounds and lower fundamental deviations `ei` (micrometers) for shaft class `s`.
const SHAFT_S_SUBSTEPS: [(f64, i32); 22] = [
    (3.0, 14),
    (6.0, 19),
    (10.0, 23),
    (18.0, 28),
    (30.0, 35),
    (50.0, 43),
    (65.0, 53),
    (80.0, 59),
    (100.0, 71),
    (120.0, 79),
    (140.0, 92),
    (160.0, 100),
    (180.0, 108),
    (200.0, 122),
    (225.0, 130),
    (250.0, 140),
    (280.0, 158),
    (315.0, 170),
    (355.0, 190),
    (400.0, 208),
    (450.0, 232),
    (500.0, 252),
];

/// Parsed ISO 286 tolerance class combining fundamental deviation letter(s) and IT grade.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FitClass {
    /// Fundamental deviation code (`"H"`, `"G"`, `"F"`, `"JS"`, `"K"`, `"M"`, `"N"`, `"P"` for
    /// holes; `"g"`, `"f"`, `"h"`, `"js"`, `"k"`, `"m"`, `"n"`, `"p"`, `"s"` for shafts).
    pub letter: String,
    /// International Tolerance grade number (`5..=11`).
    pub grade: u8,
}

impl FitClass {
    /// Parses an ISO 286 tolerance class string such as `"H7"`, `"JS7"`, or `"g6"`.
    pub fn parse(spec: &str) -> Result<Self, DrawError> {
        let trimmed = spec.trim();
        if trimmed.is_empty() || !trimmed.is_ascii() {
            return Err(DrawError::Iso286Lookup(format!(
                "invalid ISO 286 tolerance class `{spec}`"
            )));
        }
        let split_idx = trimmed.find(|c: char| c.is_ascii_digit()).ok_or_else(|| {
            DrawError::Iso286Lookup(format!(
                "ISO 286 class `{spec}` must end with IT grade `5..=11`"
            ))
        })?;
        let (letter_raw, grade_raw) = trimmed.split_at(split_idx);
        if letter_raw.is_empty() || !letter_raw.chars().all(|c| c.is_ascii_alphabetic()) {
            return Err(DrawError::Iso286Lookup(format!(
                "invalid ISO 286 fundamental deviation letter in `{spec}`"
            )));
        }
        if grade_raw.is_empty() || !grade_raw.chars().all(|c| c.is_ascii_digit()) {
            return Err(DrawError::Iso286Lookup(format!(
                "invalid IT grade suffix in `{spec}`"
            )));
        }
        let grade = grade_raw
            .parse::<u8>()
            .map_err(|_| DrawError::Iso286Lookup(format!("IT grade out of range in `{spec}`")))?;
        if !(5..=11).contains(&grade) {
            return Err(DrawError::Iso286Lookup(format!(
                "unsupported IT grade `IT{grade}` in `{spec}` (supported: IT5..=IT11)"
            )));
        }
        validate_class_letter(letter_raw)?;
        Ok(Self {
            letter: letter_raw.to_string(),
            grade,
        })
    }

    /// Returns `true` when this tolerance class uses uppercase hole deviation notation.
    #[inline]
    pub fn is_hole(&self) -> bool {
        matches!(
            self.letter.as_str(),
            "H" | "G" | "F" | "JS" | "K" | "M" | "N" | "P"
        )
    }

    /// Returns `true` when this tolerance class uses lowercase shaft deviation notation.
    #[inline]
    pub fn is_shaft(&self) -> bool {
        matches!(
            self.letter.as_str(),
            "g" | "f" | "h" | "js" | "k" | "m" | "n" | "p" | "s"
        )
    }
}

impl fmt::Display for FitClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.letter, self.grade)
    }
}

impl FromStr for FitClass {
    type Err = DrawError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Functional fit classification derived from extreme clearance bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FitKind {
    /// Positive minimum and maximum clearance (`min_clearance_um >= 0`).
    Clearance,
    /// Negative minimum clearance and positive maximum clearance.
    Transition,
    /// Non-positive maximum and minimum clearance (`max_clearance_um <= 0`).
    Interference,
}

impl fmt::Display for FitKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Clearance => f.write_str("Clearance"),
            Self::Transition => f.write_str("Transition"),
            Self::Interference => f.write_str("Interference"),
        }
    }
}

/// Complete ISO 286 hole/shaft limit and fit evaluation result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitResult {
    /// Nominal basic diameter in millimeters.
    pub nominal_mm: f64,
    /// Upper hole deviation `ES` in micrometers.
    pub hole_upper_um: i32,
    /// Lower hole deviation `EI` in micrometers.
    pub hole_lower_um: i32,
    /// Upper shaft deviation `es` in micrometers.
    pub shaft_upper_um: i32,
    /// Lower shaft deviation `ei` in micrometers.
    pub shaft_lower_um: i32,
    /// Minimum clearance in micrometers (`hole_lower_um - shaft_upper_um`).
    pub min_clearance_um: i32,
    /// Maximum clearance in micrometers (`hole_upper_um - shaft_lower_um`).
    pub max_clearance_um: i32,
    /// Resulting fit behavior classification.
    pub kind: FitKind,
    /// Evaluated hole tolerance class.
    pub hole: FitClass,
    /// Evaluated shaft tolerance class.
    pub shaft: FitClass,
}

impl FitResult {
    /// Formats a shop callout such as `Ø20 H7/g6 (+0.021/0 | -0.007/-0.020)`.
    pub fn format_callout(&self) -> String {
        format!(
            "Ø{} {}/{} ({}/{} | {}/{})",
            format_nominal_mm(self.nominal_mm),
            self.hole,
            self.shaft,
            format_um_as_mm(self.hole_upper_um),
            format_um_as_mm(self.hole_lower_um),
            format_um_as_mm(self.shaft_upper_um),
            format_um_as_mm(self.shaft_lower_um),
        )
    }
}

/// Evaluates an ISO 286-1 / ISO 286-2 hole-shaft fit at `nominal_mm` (`0 < d <= 500 mm`).
pub fn lookup_iso286_fit(
    nominal_mm: f64,
    hole: &FitClass,
    shaft: &FitClass,
) -> Result<FitResult, DrawError> {
    let step_idx = main_step_index(nominal_mm)?;
    if !hole.is_hole() {
        return Err(DrawError::Iso286Lookup(format!(
            "`{hole}` is not a supported ISO 286 hole class (expected H, G, F, JS, K, M, N, or P)"
        )));
    }
    if !shaft.is_shaft() {
        return Err(DrawError::Iso286Lookup(format!(
            "`{shaft}` is not a supported ISO 286 shaft class (expected g, f, h, js, k, m, n, p, or s)"
        )));
    }

    let (hole_upper_um, hole_lower_um) = lookup_hole_limits_um(step_idx, hole)?;
    let (shaft_upper_um, shaft_lower_um) = lookup_shaft_limits_um(nominal_mm, step_idx, shaft)?;

    let min_clearance_um = hole_lower_um - shaft_upper_um;
    let max_clearance_um = hole_upper_um - shaft_lower_um;
    let kind = if min_clearance_um >= 0 {
        FitKind::Clearance
    } else if max_clearance_um <= 0 {
        FitKind::Interference
    } else {
        FitKind::Transition
    };

    Ok(FitResult {
        nominal_mm,
        hole_upper_um,
        hole_lower_um,
        shaft_upper_um,
        shaft_lower_um,
        min_clearance_um,
        max_clearance_um,
        kind,
        hole: hole.clone(),
        shaft: shaft.clone(),
    })
}

fn validate_class_letter(letter: &str) -> Result<(), DrawError> {
    match letter {
        "H" | "G" | "F" | "JS" | "K" | "M" | "N" | "P" | "g" | "f" | "h" | "js" | "k" | "m"
        | "n" | "p" | "s" => Ok(()),
        other => Err(DrawError::Iso286Lookup(format!(
            "unsupported ISO 286 tolerance zone `{other}`"
        ))),
    }
}

fn main_step_index(nominal_mm: f64) -> Result<usize, DrawError> {
    if !nominal_mm.is_finite() || nominal_mm <= 0.0 || nominal_mm > 500.0 {
        return Err(DrawError::Iso286Lookup(format!(
            "ISO 286 nominal diameter must satisfy 0 < d <= 500 mm, got {nominal_mm}"
        )));
    }
    for (idx, &upper) in MAIN_STEP_UPPER_MM.iter().enumerate() {
        if nominal_mm <= upper {
            return Ok(idx);
        }
    }
    Err(DrawError::Iso286Lookup(format!(
        "nominal diameter {nominal_mm} exceeds 500 mm ISO 286 table limit"
    )))
}

fn it_grade_um(step_idx: usize, grade: u8) -> Result<i32, DrawError> {
    if !(4..=11).contains(&grade) {
        return Err(DrawError::Iso286Lookup(format!(
            "IT{grade} is outside supported range IT5..=IT11"
        )));
    }
    IT_GRADES_UM
        .get(step_idx)
        .and_then(|row| row.get(usize::from(grade - 4)))
        .copied()
        .ok_or_else(|| {
            DrawError::Iso286Lookup(format!(
                "ISO 286 step index {step_idx} out of range for IT{grade}"
            ))
        })
}

fn check_grade_5_to_11(class: &FitClass) -> Result<(), DrawError> {
    if !(5..=11).contains(&class.grade) {
        return Err(DrawError::Iso286Lookup(format!(
            "unsupported IT grade IT{} in `{class}` (supported: IT5..=IT11)",
            class.grade
        )));
    }
    Ok(())
}

fn lookup_hole_limits_um(step_idx: usize, hole: &FitClass) -> Result<(i32, i32), DrawError> {
    check_grade_5_to_11(hole)?;
    let it = it_grade_um(step_idx, hole.grade)?;
    let delta = if step_idx == 0 {
        0
    } else {
        it - it_grade_um(step_idx, hole.grade - 1)?
    };

    match hole.letter.as_str() {
        "H" => Ok((it, 0)),
        "G" => {
            let ei = -SHAFT_G_ES_UM[step_idx];
            Ok((ei + it, ei))
        }
        "F" => {
            let ei = -SHAFT_F_ES_UM[step_idx];
            Ok((ei + it, ei))
        }
        "JS" => {
            let half = it / 2;
            Ok((half, -half))
        }
        "K" => {
            let es = if hole.grade <= 8 {
                if step_idx == 0 {
                    0
                } else {
                    -SHAFT_K_EI_LOW_GRADE_UM[step_idx] + delta
                }
            } else {
                0
            };
            Ok((es, es - it))
        }
        "M" => {
            let es = if hole.grade <= 8 {
                if step_idx == 0 {
                    -SHAFT_M_EI_UM[step_idx]
                } else {
                    -SHAFT_M_EI_UM[step_idx] + delta
                }
            } else {
                -SHAFT_M_EI_UM[step_idx]
            };
            Ok((es, es - it))
        }
        "N" => {
            let es = if hole.grade <= 8 {
                if step_idx == 0 {
                    -SHAFT_N_EI_UM[step_idx]
                } else {
                    -SHAFT_N_EI_UM[step_idx] + delta
                }
            } else if step_idx == 0 {
                -SHAFT_N_EI_UM[step_idx]
            } else {
                0
            };
            Ok((es, es - it))
        }
        "P" => {
            let es = if hole.grade <= 7 {
                if step_idx == 0 {
                    -SHAFT_P_EI_UM[step_idx]
                } else {
                    -SHAFT_P_EI_UM[step_idx] + delta
                }
            } else {
                -SHAFT_P_EI_UM[step_idx]
            };
            Ok((es, es - it))
        }
        other => Err(DrawError::Iso286Lookup(format!(
            "unsupported hole tolerance class `{other}`"
        ))),
    }
}

fn lookup_shaft_limits_um(
    nominal_mm: f64,
    step_idx: usize,
    shaft: &FitClass,
) -> Result<(i32, i32), DrawError> {
    check_grade_5_to_11(shaft)?;
    let it = it_grade_um(step_idx, shaft.grade)?;
    match shaft.letter.as_str() {
        "h" => Ok((0, -it)),
        "g" => {
            let es = SHAFT_G_ES_UM[step_idx];
            Ok((es, es - it))
        }
        "f" => {
            let es = SHAFT_F_ES_UM[step_idx];
            Ok((es, es - it))
        }
        "js" => {
            let half = it / 2;
            Ok((half, -half))
        }
        "k" => {
            let ei = if shaft.grade <= 7 {
                SHAFT_K_EI_LOW_GRADE_UM[step_idx]
            } else {
                0
            };
            Ok((ei + it, ei))
        }
        "m" => {
            let ei = SHAFT_M_EI_UM[step_idx];
            Ok((ei + it, ei))
        }
        "n" => {
            let ei = SHAFT_N_EI_UM[step_idx];
            Ok((ei + it, ei))
        }
        "p" => {
            let ei = SHAFT_P_EI_UM[step_idx];
            Ok((ei + it, ei))
        }
        "s" => {
            let ei = lookup_shaft_s_ei_um(nominal_mm)?;
            Ok((ei + it, ei))
        }
        other => Err(DrawError::Iso286Lookup(format!(
            "unsupported shaft tolerance class `{other}`"
        ))),
    }
}

fn lookup_shaft_s_ei_um(nominal_mm: f64) -> Result<i32, DrawError> {
    for &(upper, ei) in &SHAFT_S_SUBSTEPS {
        if nominal_mm <= upper {
            return Ok(ei);
        }
    }
    Err(DrawError::Iso286Lookup(format!(
        "nominal diameter {nominal_mm} out of ISO 286 `s` range (0 < d <= 500 mm)"
    )))
}

fn format_nominal_mm(d: f64) -> String {
    let clean = if d == 0.0 { 0.0 } else { d };
    if (clean - clean.round()).abs() <= 1e-9 {
        format!("{}", clean.round() as i64)
    } else {
        let s = format!("{clean:.3}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn format_um_as_mm(um: i32) -> String {
    if um == 0 {
        "0".to_string()
    } else if um > 0 {
        format!("+{:.3}", f64::from(um) / 1000.0)
    } else {
        format!("-{:.3}", f64::from(-um) / 1000.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_book_20mm_h7_g6_and_25mm_h7_p6() -> Result<(), DrawError> {
        let h7 = FitClass::parse("H7")?;
        let g6 = FitClass::parse("g6")?;
        let fit = lookup_iso286_fit(20.0, &h7, &g6)?;
        assert_eq!(fit.hole_upper_um, 21);
        assert_eq!(fit.hole_lower_um, 0);
        assert_eq!(fit.shaft_upper_um, -7);
        assert_eq!(fit.shaft_lower_um, -20);
        assert_eq!(fit.min_clearance_um, 7);
        assert_eq!(fit.max_clearance_um, 41);
        assert_eq!(fit.kind, FitKind::Clearance);
        assert_eq!(fit.format_callout(), "Ø20 H7/g6 (+0.021/0 | -0.007/-0.020)");

        let p6 = FitClass::parse("p6")?;
        let press = lookup_iso286_fit(25.0, &h7, &p6)?;
        assert_eq!(press.hole_upper_um, 21);
        assert_eq!(press.hole_lower_um, 0);
        assert_eq!(press.shaft_upper_um, 35);
        assert_eq!(press.shaft_lower_um, 22);
        assert_eq!(press.min_clearance_um, -35);
        assert_eq!(press.max_clearance_um, -1);
        assert_eq!(press.kind, FitKind::Interference);
        Ok(())
    }

    #[test]
    fn transition_hole_delta_and_shaft_s_substeps() -> Result<(), DrawError> {
        let h7 = FitClass::parse("H7")?;
        let k6 = FitClass::parse("k6")?;
        let trans = lookup_iso286_fit(20.0, &h7, &k6)?;
        assert_eq!(trans.shaft_upper_um, 15);
        assert_eq!(trans.shaft_lower_um, 2);
        assert_eq!(trans.kind, FitKind::Transition);

        let k7_hole = FitClass::parse("K7")?;
        let h6_shaft = FitClass::parse("h6")?;
        let k7_fit = lookup_iso286_fit(20.0, &k7_hole, &h6_shaft)?;
        assert_eq!(k7_fit.hole_upper_um, 6);
        assert_eq!(k7_fit.hole_lower_um, -15);

        let s6 = FitClass::parse("s6")?;
        let s100 = lookup_iso286_fit(100.0, &h7, &s6)?;
        assert_eq!(s100.shaft_lower_um, 71);
        assert_eq!(s100.shaft_upper_um, 93);
        let s110 = lookup_iso286_fit(110.0, &h7, &s6)?;
        assert_eq!(s110.shaft_lower_um, 79);
        assert_eq!(s110.shaft_upper_um, 101);
        Ok(())
    }

    #[test]
    fn invalid_classes_and_out_of_range_diameters_fail_explicitly() -> Result<(), DrawError> {
        assert!(FitClass::parse("X7").is_err());
        assert!(FitClass::parse("H4").is_err());
        assert!(FitClass::parse("H12").is_err());
        let h7 = FitClass::parse("H7")?;
        let g6 = FitClass::parse("g6")?;
        assert!(lookup_iso286_fit(0.0, &h7, &g6).is_err());
        assert!(lookup_iso286_fit(500.1, &h7, &g6).is_err());
        assert!(lookup_iso286_fit(20.0, &g6, &h7).is_err());
        Ok(())
    }
}
