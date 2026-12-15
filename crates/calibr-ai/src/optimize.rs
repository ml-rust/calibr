//! Typed design-optimization goals, FEA metric snapshots, and prompt goal parsing.
//!
//! Kept `wasm32`-clean with zero numerical-solver or meshing dependencies so UI,
//! AXP schema layers, and FEA optimization drivers share one canonical schema.

use std::fmt::Write as _;

use calibr_model::CstPatch;
use serde::{Deserialize, Serialize};

/// Default minimum Factor of Safety enforced when optimizing without an explicit FOS limit.
pub const DEFAULT_OPTIMIZE_MIN_FOS: f64 = 2.5;

/// Default maximum optimizer evaluation budget.
pub const DEFAULT_OPTIMIZE_MAX_ITERATIONS: usize = 8;

/// Minimum allowed closed-loop optimizer iterations.
pub const MIN_OPTIMIZE_ITERATIONS: usize = 1;

/// Maximum allowed closed-loop optimizer iterations.
pub const MAX_OPTIMIZE_ITERATIONS: usize = 24;

/// Structural optimization targets and bounds driving closed-loop CAD-FEA optimization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizeGoal {
    /// Minimum required Factor of Safety (`min_fos >= target`).
    #[serde(default)]
    pub min_fos: Option<f64>,
    /// Maximum allowable nodal displacement magnitude in millimeters (`max_disp_mm <= limit`).
    #[serde(default)]
    pub max_disp_mm: Option<f64>,
    /// Maximum allowable solid mass in grams (`mass_g <= limit`).
    #[serde(default)]
    pub max_mass_g: Option<f64>,
    /// Optional ordered candidate parameter names prioritized during optimization.
    #[serde(default)]
    pub target_params: Vec<String>,
    /// Maximum evaluation budget (clamped via [`OptimizeGoal::clamped_iterations`] to `1..=24`).
    #[serde(default = "default_max_iterations")]
    pub max_iterations: usize,
}

const fn default_max_iterations() -> usize {
    DEFAULT_OPTIMIZE_MAX_ITERATIONS
}

impl Default for OptimizeGoal {
    fn default() -> Self {
        Self {
            min_fos: Some(DEFAULT_OPTIMIZE_MIN_FOS),
            max_disp_mm: None,
            max_mass_g: None,
            target_params: Vec::new(),
            max_iterations: DEFAULT_OPTIMIZE_MAX_ITERATIONS,
        }
    }
}

impl OptimizeGoal {
    /// Clamps [`Self::max_iterations`] into the supported `1..=24` range.
    #[must_use]
    pub fn clamped_iterations(&self) -> usize {
        self.max_iterations
            .clamp(MIN_OPTIMIZE_ITERATIONS, MAX_OPTIMIZE_ITERATIONS)
    }

    /// Validates that configured bounds are finite and positive and at least one constraint exists.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic message when any active constraint is invalid or no constraint is set.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(fos) = self.min_fos
            && (!fos.is_finite() || fos <= 0.0)
        {
            return Err(format!("min_fos must be finite and positive, got {fos}"));
        }
        if let Some(disp) = self.max_disp_mm
            && (!disp.is_finite() || disp <= 0.0)
        {
            return Err(format!(
                "max_disp_mm must be finite and positive, got {disp}"
            ));
        }
        if let Some(mass) = self.max_mass_g
            && (!mass.is_finite() || mass <= 0.0)
        {
            return Err(format!(
                "max_mass_g must be finite and positive, got {mass}"
            ));
        }
        if self.min_fos.is_none() && self.max_disp_mm.is_none() && self.max_mass_g.is_none() {
            return Err(
                "at least one optimization constraint (min_fos, max_disp_mm, or max_mass_g) is required"
                    .to_owned(),
            );
        }
        Ok(())
    }

    /// Evaluates `metrics` against all active constraints in this goal.
    #[must_use]
    pub fn check(&self, metrics: &FeaMetricSnapshot) -> OptimizeGoalCheck {
        let fos_ok = self
            .min_fos
            .is_none_or(|target| metrics.min_fos.is_finite() && metrics.min_fos >= target);
        let disp_ok = self
            .max_disp_mm
            .is_none_or(|limit| metrics.max_disp_mm.is_finite() && metrics.max_disp_mm <= limit);
        let mass_ok = self
            .max_mass_g
            .is_none_or(|limit| metrics.mass_g.is_finite() && metrics.mass_g <= limit);
        OptimizeGoalCheck {
            feasible: fos_ok && disp_ok && mass_ok && metrics.is_finite(),
            fos_ok,
            disp_ok,
            mass_ok,
        }
    }

    /// Formats a concise human-readable summary of the active optimization constraints.
    #[must_use]
    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        if let Some(fos) = self.min_fos {
            parts.push(format!("Min FOS >= {fos:.2}"));
        }
        if let Some(disp) = self.max_disp_mm {
            parts.push(format!("Max Disp <= {disp:.3} mm"));
        }
        if let Some(mass) = self.max_mass_g {
            parts.push(format!("Mass <= {mass:.1} g"));
        }
        if parts.is_empty() {
            "Unconstrained design check".to_owned()
        } else {
            parts.join(" · ")
        }
    }
}

/// Deterministic structural and mass snapshot produced by a CAD + FP64 FEA evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FeaMetricSnapshot {
    /// Minimum nodal Factor of Safety (`yield_strength_mpa / max_von_mises_mpa`).
    pub min_fos: f64,
    /// Peak nodal/element Von Mises stress in megapascals (`MPa`).
    pub peak_vm_mpa: f64,
    /// Maximum nodal displacement magnitude in millimeters (`mm`).
    pub max_disp_mm: f64,
    /// Evaluated solid mass in grams (`g`).
    pub mass_g: f64,
    /// Evaluated solid volume in cubic millimeters (`mm^3`).
    pub volume_mm3: f64,
}

impl FeaMetricSnapshot {
    /// Returns `true` when every field in the snapshot is finite.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.min_fos.is_finite()
            && self.peak_vm_mpa.is_finite()
            && self.max_disp_mm.is_finite()
            && self.mass_g.is_finite()
            && self.volume_mm3.is_finite()
    }
}

/// Constraint satisfaction breakdown for one [`FeaMetricSnapshot`] under [`OptimizeGoal`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptimizeGoalCheck {
    /// `true` when all active constraints are satisfied and metrics are finite.
    pub feasible: bool,
    /// `true` when `min_fos` is disabled or satisfied.
    pub fos_ok: bool,
    /// `true` when `max_disp_mm` is disabled or satisfied.
    pub disp_ok: bool,
    /// `true` when `max_mass_g` is disabled or satisfied.
    pub mass_ok: bool,
}

/// Single evaluated design point recorded during closed-loop CAD-FEA optimization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizeIteration {
    /// Zero-based evaluation index (`0` = baseline).
    pub iteration: usize,
    /// Parameter or feature-property name varied at this step (`"baseline"` for `0`).
    pub param_name: String,
    /// Numeric value applied for `param_name` in document/feature units.
    pub param_value: f64,
    /// Evaluated CAD + FP64 FEA metrics at this design point.
    pub metrics: FeaMetricSnapshot,
    /// Whether this design point satisfied all active constraints.
    pub feasible: bool,
}

/// Complete closed-loop optimization outcome and optional atomic CST patch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizeOutcome {
    /// `true` when the returned `after` state satisfies all active constraints.
    pub converged: bool,
    /// `true` when the baseline state already satisfied all constraints with no edit required.
    pub already_satisfied: bool,
    /// Number of candidate iterations executed (excluding baseline).
    pub iterations: usize,
    /// Baseline structural/mass metrics before optimization.
    pub before: FeaMetricSnapshot,
    /// Best (or baseline if unchanged) structural/mass metrics after optimization.
    pub after: FeaMetricSnapshot,
    /// Validated atomic CST patch realizing the optimal design (`None` when already satisfied or infeasible).
    pub patch: Option<CstPatch>,
    /// Chronological evaluation trace starting at baseline iteration `0`.
    pub history: Vec<OptimizeIteration>,
    /// Primary optimized variable name, when an edit was proposed.
    pub target_param: Option<String>,
    /// Baseline numeric value of the primary variable.
    pub param_before: Option<f64>,
    /// Optimized numeric value of the primary variable.
    pub param_after: Option<f64>,
    /// Unit string associated with the primary variable (e.g. `"mm"` or `""`).
    pub param_unit: String,
}

impl OptimizeOutcome {
    /// Formats a concise human-readable before/after summary string.
    #[must_use]
    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        let _ = write!(
            out,
            "Min FOS {:.2} -> {:.2}, Peak VM {:.1} -> {:.1} MPa, Max Disp {:.3} -> {:.3} mm, Mass {:.1} -> {:.1} g",
            self.before.min_fos,
            self.after.min_fos,
            self.before.peak_vm_mpa,
            self.after.peak_vm_mpa,
            self.before.max_disp_mm,
            self.after.max_disp_mm,
            self.before.mass_g,
            self.after.mass_g,
        );
        out
    }
}

/// Extracts a deterministic [`OptimizeGoal`] from a natural-language CAD/FEA prompt when present.
#[must_use]
pub fn parse_optimize_goal_from_prompt(prompt: &str) -> Option<OptimizeGoal> {
    let trimmed = prompt.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower: String = trimmed
        .chars()
        .map(|c| match c {
            '\u{00b5}' | '\u{03bc}' => 'u',
            _ => c.to_ascii_lowercase(),
        })
        .collect();
    let tokens = tokenize_words_and_numbers(&lower);

    let min_fos = extract_fos_target(&tokens).ok()?;
    let max_mass_g = extract_mass_limit_g(&tokens).ok()?;
    let max_disp_mm = extract_disp_limit_mm(&tokens).ok()?;

    let has_opt_single_verb = tokens.iter().any(|t| {
        matches!(
            t.as_str(),
            "optimize"
                | "optimise"
                | "optimization"
                | "optimisation"
                | "reinforce"
                | "redesign"
                | "strengthen"
                | "stiffen"
                | "lightweight"
                | "minimize"
                | "minimise"
        )
    });
    let has_opt_phrase = tokens.windows(2).any(|w| {
        matches!(
            (w[0].as_str(), w[1].as_str()),
            ("reduce", "mass" | "weight")
                | ("increase", "fos" | "sf")
                | ("raise", "fos" | "sf")
                | ("target", "fos" | "sf")
                | ("design", "for")
        )
    }) || tokens.windows(3).any(|w| {
        matches!(
            (w[0].as_str(), w[1].as_str(), w[2].as_str()),
            ("increase" | "raise" | "target", "safety", "factor")
        )
    });
    let has_explicit_kv = tokens.windows(2).any(|w| {
        matches!(
            w[0].as_str(),
            "min_fos" | "min_sf" | "max_mass" | "max_mass_g" | "max_disp" | "max_disp_mm"
        ) && w[1] == "="
    });

    if !has_opt_single_verb && !has_opt_phrase && !has_explicit_kv {
        return None;
    }

    let has_constraint = min_fos.is_some() || max_mass_g.is_some() || max_disp_mm.is_some();
    let has_opt_context = tokens.iter().any(|t| {
        matches!(
            t.as_str(),
            "fos"
                | "sf"
                | "safety"
                | "factor"
                | "stress"
                | "fea"
                | "mass"
                | "weight"
                | "disp"
                | "displacement"
                | "deflection"
                | "stiffness"
                | "cantilever"
                | "beam"
                | "bracket"
                | "design"
                | "part"
                | "height"
                | "thickness"
                | "wall"
                | "wall_thickness"
                | "rib_height"
                | "rib_thickness"
                | "width"
                | "radius"
                | "depth"
                | "distance"
                | "flange_h"
                | "flange_t"
        )
    });

    if !has_constraint && !has_opt_context {
        return None;
    }

    let final_min_fos = if has_constraint {
        min_fos
    } else {
        Some(DEFAULT_OPTIMIZE_MIN_FOS)
    };
    let target_params = extract_target_params(&tokens);

    Some(OptimizeGoal {
        min_fos: final_min_fos,
        max_disp_mm,
        max_mass_g,
        target_params,
        max_iterations: DEFAULT_OPTIMIZE_MAX_ITERATIONS,
    })
}

fn tokenize_words_and_numbers(lower: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = lower.char_indices().peekable();
    while let Some(&(start, ch)) = chars.peek() {
        if ch.is_whitespace() || matches!(ch, ',' | ';' | '(' | ')' | '[' | ']') {
            chars.next();
            continue;
        }
        if matches!(ch, '>' | '<' | '=' | ':') {
            chars.next();
            let mut end = start + ch.len_utf8();
            if let Some(&(_, '=')) = chars.peek() {
                chars.next();
                end += '='.len_utf8();
            }
            out.push(lower[start..end].to_owned());
            continue;
        }
        let next_is_digit = lower[start + ch.len_utf8()..]
            .chars()
            .next()
            .is_some_and(|n| n.is_ascii_digit());
        if ch.is_ascii_digit() || (matches!(ch, '-' | '+') && next_is_digit) {
            let mut end = start;
            if matches!(ch, '-' | '+') {
                chars.next();
                end += ch.len_utf8();
            }
            let mut seen_dot = false;
            let mut has_digit = false;
            while let Some(&(idx, c)) = chars.peek() {
                if c.is_ascii_digit() {
                    has_digit = true;
                    chars.next();
                    end = idx + c.len_utf8();
                } else if c == '.' && !seen_dot {
                    seen_dot = true;
                    chars.next();
                    end = idx + c.len_utf8();
                } else {
                    break;
                }
            }
            if has_digit && let Some(&(e_idx, 'e')) = chars.peek() {
                let after_e = &lower[e_idx + 1..];
                let exp_digit_offset = usize::from(after_e.starts_with(['+', '-']));
                if after_e
                    .as_bytes()
                    .get(exp_digit_offset)
                    .is_some_and(u8::is_ascii_digit)
                {
                    chars.next();
                    end = e_idx + 1;
                    if exp_digit_offset == 1
                        && let Some((s_idx, s_ch)) = chars.next()
                    {
                        end = s_idx + s_ch.len_utf8();
                    }
                    while let Some(&(d_idx, d_ch)) = chars.peek() {
                        if d_ch.is_ascii_digit() {
                            chars.next();
                            end = d_idx + d_ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                }
            }
            let num_slice = lower[start..end].trim_end_matches('.');
            if !num_slice.is_empty() {
                out.push(num_slice.to_owned());
            }
            // Split immediately attached alphabetic unit (e.g. `120g`, `0.5mm`, `0.5e-3m`).
            let unit_start = end;
            let mut unit_end = unit_start;
            while let Some(&(idx, c)) = chars.peek() {
                if c.is_ascii_alphabetic() {
                    chars.next();
                    unit_end = idx + c.len_utf8();
                } else {
                    break;
                }
            }
            if unit_end > unit_start {
                out.push(lower[unit_start..unit_end].to_owned());
            }
            continue;
        }
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            let mut end = start;
            while let Some(&(idx, c)) = chars.peek() {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    chars.next();
                    end = idx + c.len_utf8();
                } else {
                    break;
                }
            }
            out.push(lower[start..end].to_owned());
            continue;
        }
        chars.next();
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum ParsedBound<'a> {
    NotFound,
    Valid(f64, Option<&'a str>),
    Invalid,
}

fn parse_positive_after<'a>(tokens: &'a [String], idx: usize) -> ParsedBound<'a> {
    let mut cursor = idx;
    let limit = (idx + 5).min(tokens.len());
    while cursor < limit {
        let tok = tokens[cursor].as_str();
        if matches!(
            tok,
            ">=" | "<="
                | ">"
                | "<"
                | "="
                | ":"
                | "of"
                | "to"
                | "is"
                | "be"
                | "at"
                | "least"
                | "most"
                | "under"
                | "below"
                | "max"
                | "min"
                | "target"
        ) {
            cursor += 1;
            continue;
        }
        if let Ok(val) = tok.parse::<f64>() {
            if !val.is_finite() || val <= 0.0 {
                return ParsedBound::Invalid;
            }
            let unit = tokens.get(cursor + 1).map(String::as_str);
            return ParsedBound::Valid(val, unit);
        }
        return ParsedBound::NotFound;
    }
    ParsedBound::NotFound
}

fn extract_fos_target(tokens: &[String]) -> Result<Option<f64>, ()> {
    for idx in 0..tokens.len() {
        let tok = tokens[idx].as_str();
        let after = if matches!(tok, "fos" | "min_fos" | "sf" | "min_sf") {
            Some(idx + 1)
        } else if tok == "safety" && tokens.get(idx + 1).map(String::as_str) == Some("factor") {
            Some(idx + 2)
        } else if tok == "factor"
            && tokens.get(idx + 1).map(String::as_str) == Some("of")
            && tokens.get(idx + 2).map(String::as_str) == Some("safety")
        {
            Some(idx + 3)
        } else {
            None
        };
        if let Some(start) = after {
            match parse_positive_after(tokens, start) {
                ParsedBound::Invalid => return Err(()),
                ParsedBound::Valid(val, _unit) => {
                    if (0.1..=100.0).contains(&val) {
                        return Ok(Some(val));
                    }
                }
                ParsedBound::NotFound => {}
            }
        }
    }
    Ok(None)
}

fn extract_mass_limit_g(tokens: &[String]) -> Result<Option<f64>, ()> {
    for idx in 0..tokens.len() {
        let tok = tokens[idx].as_str();
        if !matches!(tok, "mass" | "max_mass" | "max_mass_g" | "weight") {
            continue;
        }
        match parse_positive_after(tokens, idx + 1) {
            ParsedBound::Invalid => return Err(()),
            ParsedBound::Valid(val, unit) => {
                let scale = match unit {
                    Some("kg" | "kilogram" | "kilograms") => 1000.0,
                    Some("mg" | "milligram" | "milligrams") => 0.001,
                    Some("lb" | "lbs" | "pound" | "pounds") => 453.592_37,
                    _ => 1.0,
                };
                let g = val * scale;
                if g.is_finite() && g > 0.0 {
                    return Ok(Some(g));
                }
                return Err(());
            }
            ParsedBound::NotFound => {}
        }
    }
    Ok(None)
}

fn extract_disp_limit_mm(tokens: &[String]) -> Result<Option<f64>, ()> {
    for idx in 0..tokens.len() {
        let tok = tokens[idx].as_str();
        if !matches!(
            tok,
            "disp" | "max_disp" | "max_disp_mm" | "displacement" | "deflection"
        ) {
            continue;
        }
        match parse_positive_after(tokens, idx + 1) {
            ParsedBound::Invalid => return Err(()),
            ParsedBound::Valid(val, unit) => {
                let scale = match unit {
                    Some("cm") => 10.0,
                    Some("m") => 1000.0,
                    Some("um") => 0.001,
                    Some("in" | "inch" | "inches") => 25.4,
                    _ => 1.0,
                };
                let mm = val * scale;
                if mm.is_finite() && mm > 0.0 {
                    return Ok(Some(mm));
                }
                return Err(());
            }
            ParsedBound::NotFound => {}
        }
    }
    Ok(None)
}

fn is_structural_param_keyword(tok: &str) -> bool {
    matches!(
        tok,
        "height"
            | "thickness"
            | "wall"
            | "wall_thickness"
            | "rib_height"
            | "rib_thickness"
            | "width"
            | "radius"
            | "depth"
            | "distance"
            | "flange_h"
            | "flange_t"
    )
}

fn extract_target_params(tokens: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for idx in 0..tokens.len() {
        let tok = tokens[idx].as_str();
        if matches!(
            tok,
            "param"
                | "parameter"
                | "parameters"
                | "params"
                | "vary"
                | "varying"
                | "adjust"
                | "optimize"
                | "optimise"
                | "increase"
                | "target_param"
        ) {
            let mut cursor = idx + 1;
            if tokens.get(cursor).map(String::as_str) == Some("the")
                || matches!(
                    tokens.get(cursor).map(String::as_str),
                    Some("=" | ":") if matches!(tok, "param" | "parameter" | "target_param")
                )
            {
                cursor += 1;
            }
            let mut found_in_clause = false;
            while let Some(cand) = tokens.get(cursor) {
                if is_structural_param_keyword(cand) {
                    if !out.contains(cand) {
                        out.push(cand.clone());
                    }
                    found_in_clause = true;
                    cursor += 1;
                } else if found_in_clause && matches!(cand.as_str(), "and" | "or") {
                    cursor += 1;
                } else {
                    break;
                }
            }
        } else if matches!(tok, "rib_height" | "rib_thickness" | "wall_thickness")
            && !out.iter().any(|p| p == tok)
        {
            out.push(tok.to_owned());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_optimize_goal_extracts_fos_mass_disp_and_param() -> Result<(), String> {
        let g1 = parse_optimize_goal_from_prompt(
            "Optimize height so FOS >= 2.5, mass < 120g, disp < 0.5mm",
        )
        .ok_or_else(|| "expected optimize goal to parse".to_owned())?;
        assert_eq!(g1.min_fos, Some(2.5));
        assert_eq!(g1.max_mass_g, Some(120.0));
        assert_eq!(g1.max_disp_mm, Some(0.5));
        assert_eq!(g1.target_params, vec!["height".to_owned()]);

        let g2 = parse_optimize_goal_from_prompt(
            "Reinforce bracket for safety factor 3.0 and max weight 0.25 kg",
        )
        .ok_or_else(|| "expected safety factor goal to parse".to_owned())?;
        assert_eq!(g2.min_fos, Some(3.0));
        assert_eq!(g2.max_mass_g, Some(250.0));
        assert_eq!(g2.max_disp_mm, None);

        let g3 = parse_optimize_goal_from_prompt("Optimize cantilever beam design")
            .ok_or_else(|| "expected generic optimize prompt to parse".to_owned())?;
        assert_eq!(g3.min_fos, Some(DEFAULT_OPTIMIZE_MIN_FOS));

        assert!(parse_optimize_goal_from_prompt("Set height parameter h to 25 mm").is_none());
        assert!(parse_optimize_goal_from_prompt("Generate 2D SVG drawing").is_none());
        assert!(parse_optimize_goal_from_prompt("Run static FEA at 500 N").is_none());
        Ok(())
    }

    #[test]
    fn parse_optimize_goal_normalizes_units_and_scientific_notation() -> Result<(), String> {
        let g_micro = parse_optimize_goal_from_prompt("Optimize bracket so disp <= 500µm")
            .ok_or_else(|| "expected micro sign um prompt to parse".to_owned())?;
        assert_eq!(g_micro.max_disp_mm, Some(0.5));
        assert_eq!(g_micro.min_fos, None);

        let g_greek_mu = parse_optimize_goal_from_prompt("Stiffen beam deflection <= 500μm")
            .ok_or_else(|| "expected Greek mu um prompt to parse".to_owned())?;
        assert_eq!(g_greek_mu.max_disp_mm, Some(0.5));

        let g_sci_m = parse_optimize_goal_from_prompt("Design for displacement <= 0.5e-3 m")
            .ok_or_else(|| "expected scientific meter displacement to parse".to_owned())?;
        assert!((g_sci_m.max_disp_mm.unwrap_or(0.0) - 0.5).abs() < 1e-12);

        let g_sci_inch = parse_optimize_goal_from_prompt("Minimize deflection <= 1e-4 inches")
            .ok_or_else(|| "expected scientific inch displacement to parse".to_owned())?;
        assert!((g_sci_inch.max_disp_mm.unwrap_or(0.0) - 0.002_54).abs() < 1e-12);

        let g_mg = parse_optimize_goal_from_prompt("Reduce mass <= 500 mg")
            .ok_or_else(|| "expected milligram mass limit to parse".to_owned())?;
        assert!((g_mg.max_mass_g.unwrap_or(0.0) - 0.5).abs() < 1e-12);

        let g_lb = parse_optimize_goal_from_prompt("Lightweight bracket weight <= 2 lbs")
            .ok_or_else(|| "expected pound mass limit to parse".to_owned())?;
        assert!((g_lb.max_mass_g.unwrap_or(0.0) - 907.184_74).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn parse_optimize_goal_rejects_analysis_queries_and_invalid_numbers() -> Result<(), String> {
        assert!(parse_optimize_goal_from_prompt("Run static FEA for safety factor 2.0").is_none());
        assert!(parse_optimize_goal_from_prompt("Check safety factor").is_none());
        assert!(parse_optimize_goal_from_prompt("Inspect deflection < 0.5 mm").is_none());

        assert!(parse_optimize_goal_from_prompt("Optimize mass <= 0g").is_none());
        assert!(parse_optimize_goal_from_prompt("Optimize mass <= -2.5 kg").is_none());
        assert!(parse_optimize_goal_from_prompt("Optimize FOS >= -2.5").is_none());
        assert!(parse_optimize_goal_from_prompt("Optimize disp <= NaN mm").is_none());
        assert!(parse_optimize_goal_from_prompt("Optimize FOS >= inf").is_none());
        assert!(parse_optimize_goal_from_prompt("Optimize FOS >= 2.5 and mass <= 0g").is_none());

        let g_kv = parse_optimize_goal_from_prompt("min_fos=3.0 max_mass=120g max_disp=0.5in")
            .ok_or_else(|| "expected key=val optimization syntax to parse".to_owned())?;
        assert_eq!(g_kv.min_fos, Some(3.0));
        assert_eq!(g_kv.max_mass_g, Some(120.0));
        assert!((g_kv.max_disp_mm.unwrap_or(0.0) - 12.7).abs() < 1e-12);

        let g_verb = parse_optimize_goal_from_prompt("Increase FOS >= 3.2 and stiffen beam")
            .ok_or_else(|| "expected increase fos phrase to parse".to_owned())?;
        assert_eq!(g_verb.min_fos, Some(3.2));
        Ok(())
    }

    #[test]
    fn parse_optimize_goal_extracts_multi_params_and_distance() -> Result<(), String> {
        let g_multi = parse_optimize_goal_from_prompt("Optimize height and width")
            .ok_or_else(|| "expected multi-param optimize prompt to parse".to_owned())?;
        assert_eq!(g_multi.min_fos, Some(DEFAULT_OPTIMIZE_MIN_FOS));
        assert_eq!(
            g_multi.target_params,
            vec!["height".to_owned(), "width".to_owned()]
        );

        let g_dist = parse_optimize_goal_from_prompt(
            "Optimize distance, thickness, and depth so target FOS 2.8",
        )
        .ok_or_else(|| "expected distance multi-param prompt to parse".to_owned())?;
        assert_eq!(g_dist.min_fos, Some(2.8));
        assert_eq!(
            g_dist.target_params,
            vec![
                "distance".to_owned(),
                "thickness".to_owned(),
                "depth".to_owned()
            ]
        );
        Ok(())
    }

    #[test]
    fn optimize_goal_check_and_clamp_enforce_bounds() {
        let goal = OptimizeGoal {
            min_fos: Some(2.5),
            max_disp_mm: Some(0.5),
            max_mass_g: Some(200.0),
            target_params: Vec::new(),
            max_iterations: 99,
        };
        assert_eq!(goal.clamped_iterations(), MAX_OPTIMIZE_ITERATIONS);

        let zero_iters = OptimizeGoal {
            max_iterations: 0,
            ..OptimizeGoal::default()
        };
        assert_eq!(zero_iters.clamped_iterations(), MIN_OPTIMIZE_ITERATIONS);

        let fail_fos = FeaMetricSnapshot {
            min_fos: 1.8,
            peak_vm_mpa: 150.0,
            max_disp_mm: 0.3,
            mass_g: 100.0,
            volume_mm3: 37_000.0,
        };
        let chk_fail = goal.check(&fail_fos);
        assert!(!chk_fail.feasible);
        assert!(!chk_fail.fos_ok);
        assert!(chk_fail.disp_ok);
        assert!(chk_fail.mass_ok);

        let ok = FeaMetricSnapshot {
            min_fos: 2.6,
            peak_vm_mpa: 105.0,
            max_disp_mm: 0.2,
            mass_g: 140.0,
            volume_mm3: 51_000.0,
        };
        let chk_ok = goal.check(&ok);
        assert!(chk_ok.feasible);
        assert!(chk_ok.fos_ok && chk_ok.disp_ok && chk_ok.mass_ok);
    }
}
