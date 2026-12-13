//! Deterministic dogfood scenario specifications and oracle loaders.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

const fn default_true() -> bool {
    true
}

const fn default_bbox_tol_mm() -> f64 {
    0.5
}

/// Axis-aligned bounding box oracle in millimeters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BboxOracleSpec {
    /// Expected minimum `[x, y, z]` corner in millimeters.
    pub min: [f64; 3],
    /// Expected maximum `[x, y, z]` corner in millimeters.
    pub max: [f64; 3],
    /// Maximum allowed per-axis deviation in millimeters.
    #[serde(default = "default_bbox_tol_mm")]
    pub tol_mm: f64,
}

/// Deterministic pass/fail oracle assertions evaluated by the independent auditor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OracleSpec {
    /// Whether exported solid bodies must be watertight.
    #[serde(default = "default_true")]
    pub watertight: bool,
    /// Minimum required body count in the final evaluated document.
    #[serde(default)]
    pub min_bodies: Option<usize>,
    /// Maximum allowed body count in the final evaluated document.
    #[serde(default)]
    pub max_bodies: Option<usize>,
    /// Inclusive `[min, max]` total solid volume bounds in cubic millimeters.
    #[serde(default)]
    pub volume_mm3: Option<[f64; 2]>,
    /// Optional overall axis-aligned bounding box oracle in millimeters.
    #[serde(default)]
    pub bbox_mm: Option<BboxOracleSpec>,
    /// Whether `calibr.hygiene.audit` must report zero topological, xref, or naming errors.
    #[serde(default = "default_true")]
    pub require_hygiene_clean: bool,
    /// Maximum allowed linear static FEA equilibrium residual (`calibr.sim.fea`).
    #[serde(default)]
    pub max_fea_residual: Option<f64>,
    /// Whether a 2D engineering drawing must validate or generate cleanly.
    #[serde(default)]
    pub require_drawing: bool,
    /// Export formats (`step`, `3mf`, `stl`, `obj`) verified via `calibr.io.export`.
    #[serde(default)]
    pub export_formats: Vec<String>,
    /// Camera preset angles (`iso`, `front`, `top`, etc.) verified via PNG screenshot capture.
    #[serde(default)]
    pub screenshot_angles: Vec<String>,
    /// Maximum allowed failed/retried actor tool calls.
    #[serde(default)]
    pub max_retries: Option<usize>,
}

impl Default for OracleSpec {
    fn default() -> Self {
        Self {
            watertight: true,
            min_bodies: None,
            max_bodies: None,
            volume_mm3: None,
            bbox_mm: None,
            require_hygiene_clean: true,
            max_fea_residual: None,
            require_drawing: false,
            export_formats: Vec::new(),
            screenshot_angles: Vec::new(),
            max_retries: None,
        }
    }
}

/// Complete TOML scenario specification for one blind dogfooding run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScenarioSpec {
    /// Stable scenario identifier matching the file slug.
    pub id: String,
    /// Plain-English engineering task brief presented to the blind actor.
    pub brief: String,
    /// Optional initial `.calibr` CST document applied before actor steps run.
    #[serde(default)]
    pub initial_cst: Option<String>,
    /// Deterministic oracle checks enforced after the actor completes.
    pub checks: OracleSpec,
}

/// Errors produced when reading or validating a scenario specification.
#[derive(Debug, Error)]
pub enum ScenarioError {
    /// File system error while reading a scenario file or directory.
    #[error("scenario I/O error at `{path}`: {source}")]
    Io {
        /// Path that failed to read.
        path: PathBuf,
        /// Underlying OS error.
        source: std::io::Error,
    },
    /// TOML deserialization error.
    #[error("failed to parse scenario TOML `{path}`: {source}")]
    Parse {
        /// Path of the invalid TOML file.
        path: PathBuf,
        /// TOML parser error.
        source: toml::de::Error,
    },
    /// Scenario spec failed semantic validation.
    #[error("invalid scenario `{id}`: {reason}")]
    Validation {
        /// Scenario identifier (or file path fallback when `id` is empty).
        id: String,
        /// Human-readable validation failure reason.
        reason: String,
    },
}

impl ScenarioSpec {
    /// Checks structural and numeric invariants on this scenario specification.
    ///
    /// # Errors
    ///
    /// Returns [`ScenarioError::Validation`] if any field or oracle bound is invalid.
    pub fn validate(&self) -> Result<(), ScenarioError> {
        let id = self.id.trim();
        if id.is_empty() {
            return Err(ScenarioError::Validation {
                id: "<empty>".to_owned(),
                reason: "scenario id must not be empty".to_owned(),
            });
        }
        if self.brief.trim().is_empty() {
            return Err(ScenarioError::Validation {
                id: id.to_owned(),
                reason: "scenario brief must not be empty".to_owned(),
            });
        }
        if let (Some(min_b), Some(max_b)) = (self.checks.min_bodies, self.checks.max_bodies)
            && min_b > max_b
        {
            return Err(ScenarioError::Validation {
                id: id.to_owned(),
                reason: format!("min_bodies ({min_b}) exceeds max_bodies ({max_b})"),
            });
        }
        if let Some([min_v, max_v]) = self.checks.volume_mm3
            && (!min_v.is_finite() || !max_v.is_finite() || min_v < 0.0 || min_v > max_v)
        {
            return Err(ScenarioError::Validation {
                id: id.to_owned(),
                reason: format!("invalid volume_mm3 bounds [{min_v}, {max_v}]"),
            });
        }
        if let Some(bbox) = &self.checks.bbox_mm {
            if !bbox.tol_mm.is_finite() || bbox.tol_mm < 0.0 {
                return Err(ScenarioError::Validation {
                    id: id.to_owned(),
                    reason: format!("invalid bbox_mm tol_mm ({})", bbox.tol_mm),
                });
            }
            for axis in 0..3 {
                let lo = bbox.min[axis];
                let hi = bbox.max[axis];
                if !lo.is_finite() || !hi.is_finite() || lo > hi {
                    return Err(ScenarioError::Validation {
                        id: id.to_owned(),
                        reason: format!("invalid bbox_mm axis {axis}: [{lo}, {hi}]"),
                    });
                }
            }
        }
        if let Some(res) = self.checks.max_fea_residual
            && (!res.is_finite() || res < 0.0)
        {
            return Err(ScenarioError::Validation {
                id: id.to_owned(),
                reason: format!("invalid max_fea_residual ({res})"),
            });
        }
        for fmt in &self.checks.export_formats {
            if fmt.trim().is_empty() {
                return Err(ScenarioError::Validation {
                    id: id.to_owned(),
                    reason: "export_formats entries must not be empty".to_owned(),
                });
            }
        }
        for angle in &self.checks.screenshot_angles {
            if angle.trim().is_empty() {
                return Err(ScenarioError::Validation {
                    id: id.to_owned(),
                    reason: "screenshot_angles entries must not be empty".to_owned(),
                });
            }
        }
        Ok(())
    }
}

/// Loads and validates one scenario TOML specification from `path`.
///
/// # Errors
///
/// Returns [`ScenarioError`] if reading, TOML decoding, or validation fails.
pub fn load_scenario(path: &Path) -> Result<ScenarioSpec, ScenarioError> {
    let raw = std::fs::read_to_string(path).map_err(|source| ScenarioError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let spec: ScenarioSpec = toml::from_str(&raw).map_err(|source| ScenarioError::Parse {
        path: path.to_path_buf(),
        source,
    })?;
    spec.validate()?;
    Ok(spec)
}

/// Loads and validates all `.toml` scenarios in `dir`, sorted deterministically by file path.
///
/// # Errors
///
/// Returns [`ScenarioError`] if reading, parsing, validation, or duplicate `id` detection fails.
pub fn load_scenarios_dir(dir: &Path) -> Result<Vec<ScenarioSpec>, ScenarioError> {
    let mut paths = Vec::new();
    let read_dir = std::fs::read_dir(dir).map_err(|source| ScenarioError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    for entry_res in read_dir {
        let entry = entry_res.map_err(|source| ScenarioError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("toml") {
            paths.push(path);
        }
    }
    paths.sort();

    let mut seen_ids = BTreeSet::new();
    let mut specs = Vec::with_capacity(paths.len());
    for path in paths {
        let spec = load_scenario(&path)?;
        if !seen_ids.insert(spec.id.clone()) {
            return Err(ScenarioError::Validation {
                id: spec.id,
                reason: format!("duplicate scenario id in `{}`", path.display()),
            });
        }
        specs.push(spec);
    }
    Ok(specs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_validate_scenario_toml() -> Result<(), Box<dyn std::error::Error>> {
        let raw = r#"
id = "sample_part"
brief = "Build an aluminum block with one through hole."

[checks]
watertight = true
min_bodies = 1
max_bodies = 1
volume_mm3 = [950.0, 1050.0]
require_hygiene_clean = true
max_fea_residual = 1e-6
require_drawing = true
export_formats = ["step", "3mf"]
screenshot_angles = ["iso", "front", "top"]
max_retries = 2

[checks.bbox_mm]
min = [0.0, 0.0, 0.0]
max = [10.0, 10.0, 10.0]
tol_mm = 0.2
"#;
        let spec: ScenarioSpec = toml::from_str(raw)?;
        spec.validate()?;
        assert_eq!(spec.id, "sample_part");
        assert_eq!(spec.checks.export_formats, vec!["step", "3mf"]);
        Ok(())
    }

    #[test]
    fn reject_inverted_volume_bounds() -> Result<(), Box<dyn std::error::Error>> {
        let raw = r#"
id = "bad_bounds"
brief = "Test inverted bounds."

[checks]
volume_mm3 = [200.0, 100.0]
"#;
        let spec: ScenarioSpec = toml::from_str(raw)?;
        let err = spec.validate();
        assert!(err.is_err());
        Ok(())
    }
}
