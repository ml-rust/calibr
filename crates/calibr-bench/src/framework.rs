//! Core traits, deterministic report structures, weighted rubric, and project registry.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use calibr::view::{CadScene, OverlayLine3d};
use serde::{Deserialize, Serialize};

use crate::error::BenchError;
use crate::projects::impeller::ImpellerBenchProject;

/// Calibr workspace mode represented by a benchmark visual shot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum WorkspaceKind {
    /// Parametric 3D part modeling workspace.
    Part,
    /// Multi-part assembly mate and interference workspace.
    Assembly,
    /// Associative 2D engineering drawing sheet workspace.
    Drawing,
    /// Structural/modal/contact finite-element analysis workspace.
    Sim,
    /// CNC CAM toolpath simulation and post-processing workspace.
    Cam,
}

impl WorkspaceKind {
    /// Short human-readable workspace label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Part => "Part",
            Self::Assembly => "Assembly",
            Self::Drawing => "Drawing",
            Self::Sim => "Sim",
            Self::Cam => "CAM",
        }
    }
}

/// Anchored world-space dimension callout `(anchor_a, anchor_b, text_pos, label)`.
pub type BenchWorldCallout = ([f64; 3], [f64; 3], [f64; 3], String);

/// Complete scene and overlay payload for a benchmark showcase or inspection view.
#[derive(Debug, Clone)]
pub struct BenchShotSpec {
    /// Filename-safe shot identifier (e.g. `"01-impeller-3d-pbr"`).
    pub slug: String,
    /// Concise shot title.
    pub title: String,
    /// Detailed caption describing what the shot checks visually.
    pub description: String,
    /// Title-bar document name displayed in viewport chrome.
    pub doc_title: String,
    /// Target Calibr workspace mode.
    pub workspace: WorkspaceKind,
    /// Prepared 3D CAD/FEA/Drawing [`CadScene`].
    pub scene: CadScene,
    /// 3D world-space overlay segments (toolpaths, curvature combs, reaction arrows).
    pub overlay_3d_lines: Vec<OverlayLine3d>,
    /// Marks Class-A surface curvature comb inspection state.
    pub show_curvature_combs: bool,
    /// Marks exploded assembly state.
    pub exploded_view: bool,
    /// Dashed world-space dimension witness lines `(start, end, rgba)`.
    pub witness_lines: Vec<([f64; 3], [f64; 3], [f32; 4])>,
    /// Anchored world-space dimension callouts `(anchor_a, anchor_b, text_pos, label)`.
    pub world_callouts: Vec<BenchWorldCallout>,
    /// Key-value HUD diagnostics displayed in the screenshot overlay.
    pub hud_rows: Vec<(String, String)>,
    /// Left status-bar summary string.
    pub status_left: String,
    /// Right status-bar summary string.
    pub status_right: String,
}

/// Elapsed wall-clock execution duration for one named benchmark stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageTiming {
    /// Stage identifier in execution order.
    pub stage: String,
    /// Measured wall-clock runtime in milliseconds.
    pub duration_ms: f64,
}

/// Pass/fail record for one quantitative engineering benchmark gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssertionResult {
    /// Gate name.
    pub name: String,
    /// `true` when the measured solver output satisfies the threshold.
    pub passed: bool,
    /// Formatted observed value from real solver output.
    pub actual: String,
    /// Required quantitative pass threshold.
    pub threshold: String,
    /// Additional technical context or physical units.
    pub notes: String,
}

/// Single scored criterion within the weighted 100-point benchmark rubric.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RubricCriterion {
    /// Rubric category (`"CAD"`, `"CAM"`, `"CAE"`, or `"Workflow"`).
    pub category: String,
    /// Specific engineering capability evaluated.
    pub criterion: String,
    /// Maximum point allocation for this criterion.
    pub max_points: f64,
    /// Awarded score in `[0.0, max_points]`.
    pub score: f64,
    /// Evidence-backed justification referencing real solver behavior.
    pub rationale: String,
}

/// Weighted 100-point engineering scorecard (`CAD 30%`, `CAM 30%`, `CAE 25%`, `Workflow 15%`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RubricScorecard {
    /// Points scored in Parametric CAD & Drawing (`max 30.0`).
    pub cad_points: f64,
    /// Points scored in CNC CAM (`max 30.0`).
    pub cam_points: f64,
    /// Points scored in Finite-Element Analysis (`max 25.0`).
    pub cae_points: f64,
    /// Points scored in Parametric/Associative Workflow (`max 15.0`).
    pub workflow_points: f64,
    /// Sum of category points out of `100.0`.
    pub total_points: f64,
    /// Detailed per-criterion breakdown.
    pub criteria: Vec<RubricCriterion>,
}

impl RubricScorecard {
    /// Builds a [`RubricScorecard`] by summing `criteria` across the four weighted categories.
    pub fn from_criteria(criteria: Vec<RubricCriterion>) -> Result<Self, BenchError> {
        let mut cad_points = 0.0_f64;
        let mut cam_points = 0.0_f64;
        let mut cae_points = 0.0_f64;
        let mut workflow_points = 0.0_f64;
        let mut cad_max = 0.0_f64;
        let mut cam_max = 0.0_f64;
        let mut cae_max = 0.0_f64;
        let mut workflow_max = 0.0_f64;

        for c in &criteria {
            if !c.score.is_finite()
                || !c.max_points.is_finite()
                || c.score < 0.0
                || c.score > c.max_points + 1.0e-9
            {
                return Err(BenchError::AssertionFailed(format!(
                    "rubric criterion `{}` has invalid score {}/{}",
                    c.criterion, c.score, c.max_points
                )));
            }
            match c.category.as_str() {
                "CAD" => {
                    cad_points += c.score;
                    cad_max += c.max_points;
                }
                "CAM" => {
                    cam_points += c.score;
                    cam_max += c.max_points;
                }
                "CAE" => {
                    cae_points += c.score;
                    cae_max += c.max_points;
                }
                "Workflow" => {
                    workflow_points += c.score;
                    workflow_max += c.max_points;
                }
                other => {
                    return Err(BenchError::AssertionFailed(format!(
                        "unknown rubric category `{other}`"
                    )));
                }
            }
        }

        if (cad_max - 30.0).abs() > 1.0e-6
            || (cam_max - 30.0).abs() > 1.0e-6
            || (cae_max - 25.0).abs() > 1.0e-6
            || (workflow_max - 15.0).abs() > 1.0e-6
        {
            return Err(BenchError::AssertionFailed(format!(
                "rubric category weights must sum to CAD=30, CAM=30, CAE=25, Workflow=15; got ({cad_max}, {cam_max}, {cae_max}, {workflow_max})"
            )));
        }

        let total_points = cad_points + cam_points + cae_points + workflow_points;
        Ok(Self {
            cad_points,
            cam_points,
            cae_points,
            workflow_points,
            total_points,
            criteria,
        })
    }
}

/// Complete serializable engineering benchmark report written to JSON and Markdown.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchReport {
    /// Benchmark project slug identifier.
    pub project_slug: String,
    /// Human-readable project title.
    pub project_title: String,
    /// `true` when every entry in [`Self::assertions`] passed.
    pub all_passed: bool,
    /// Total end-to-end execution duration in milliseconds.
    pub total_duration_ms: f64,
    /// Stage-by-stage timing breakdown.
    pub timings: Vec<StageTiming>,
    /// Quantitative engineering assertions checked during the run.
    pub assertions: Vec<AssertionResult>,
    /// Deterministic solver output metrics keyed by metric name.
    pub metrics: BTreeMap<String, String>,
    /// Generated file artifacts (`kind -> absolute or relative file path`).
    pub artifacts: BTreeMap<String, String>,
    /// Weighted 100-point capability scorecard.
    pub scorecard: RubricScorecard,
}

impl BenchReport {
    /// Serializes this report as pretty-printed JSON at `path`.
    pub fn write_json(&self, path: &Path) -> Result<(), BenchError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let body = serde_json::to_string_pretty(self)?;
        fs::write(path, body)?;
        Ok(())
    }

    /// Formats this report as deterministic Markdown tables and writes it to `path`.
    pub fn write_markdown(&self, path: &Path) -> Result<(), BenchError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut md = String::with_capacity(4096);
        let status = if self.all_passed { "PASS" } else { "FAIL" };
        let _ = writeln!(md, "# {} (`{}`)", self.project_title, self.project_slug);
        let _ = writeln!(md);
        let _ = writeln!(
            md,
            "- **Status:** {status}\n- **Total Runtime:** {:.1} ms\n- **Scorecard:** {:.2} / 100.00 (CAD {:.2}/30, CAM {:.2}/30, CAE {:.2}/25, Workflow {:.2}/15)",
            self.total_duration_ms,
            self.scorecard.total_points,
            self.scorecard.cad_points,
            self.scorecard.cam_points,
            self.scorecard.cae_points,
            self.scorecard.workflow_points,
        );
        let _ = writeln!(md);

        let _ = writeln!(md, "## Assertions");
        let _ = writeln!(md, "| Gate | Passed | Actual | Threshold | Notes |");
        let _ = writeln!(md, "| --- | --- | --- | --- | --- |");
        for a in &self.assertions {
            let pass_label = if a.passed { "PASS" } else { "FAIL" };
            let _ = writeln!(
                md,
                "| {} | {} | {} | {} | {} |",
                a.name, pass_label, a.actual, a.threshold, a.notes
            );
        }
        let _ = writeln!(md);

        let _ = writeln!(md, "## Scorecard Breakdown");
        let _ = writeln!(md, "| Category | Criterion | Score | Max | Rationale |");
        let _ = writeln!(md, "| --- | --- | --- | --- | --- |");
        for c in &self.scorecard.criteria {
            let _ = writeln!(
                md,
                "| {} | {} | {:.2} | {:.2} | {} |",
                c.category, c.criterion, c.score, c.max_points, c.rationale
            );
        }
        let _ = writeln!(md);

        let _ = writeln!(md, "## Stage Timings");
        let _ = writeln!(md, "| Stage | Duration (ms) |");
        let _ = writeln!(md, "| --- | --- |");
        for t in &self.timings {
            let _ = writeln!(md, "| {} | {:.2} |", t.stage, t.duration_ms);
        }
        let _ = writeln!(md);

        let _ = writeln!(md, "## Solver Metrics");
        let _ = writeln!(md, "| Metric | Value |");
        let _ = writeln!(md, "| --- | --- |");
        for (k, v) in &self.metrics {
            let _ = writeln!(md, "| `{k}` | {v} |");
        }
        let _ = writeln!(md);

        let _ = writeln!(md, "## Artifacts");
        for (k, v) in &self.artifacts {
            let _ = writeln!(md, "- `{k}`: `{v}`");
        }

        fs::write(path, md)?;
        Ok(())
    }
}

/// Complete output produced by running a registered [`BenchProject`].
#[derive(Debug, Clone)]
pub struct BenchRunOutput {
    /// Quantitative engineering report and scorecard.
    pub report: BenchReport,
    /// Ordered viewport shot specifications ready for studio rendering or inspection.
    pub shots: Vec<BenchShotSpec>,
}

/// Runnable end-to-end engineering benchmark project covering CAD, Drawing, CAE, and CAM.
pub trait BenchProject {
    /// Short lowercase CLI identifier slug (e.g. `"impeller"`).
    fn slug(&self) -> &'static str;

    /// Descriptive engineering title for reports and headers.
    fn title(&self) -> &'static str;

    /// Executes the full workflow writing artifacts to `out_dir`.
    fn run(&self, out_dir: &Path) -> Result<BenchRunOutput, BenchError>;
}

/// Returns all registered benchmark projects in deterministic order.
#[must_use]
pub fn registry() -> Vec<Box<dyn BenchProject>> {
    vec![Box::new(ImpellerBenchProject)]
}

/// Looks up a registered benchmark project by CLI slug.
#[must_use]
pub fn find_project(slug: &str) -> Option<Box<dyn BenchProject>> {
    registry().into_iter().find(|p| p.slug() == slug)
}
