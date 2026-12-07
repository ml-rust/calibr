//! Thread-safe authoritative CAD session engine with optimistic revision checking,
//! dry-run patch previews, single-transaction commits, undo/redo history, and live
//! AXP `HostStateStore` snapshot publishing.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use axp_core::{CancellationToken, HostStateStore, JobEmitter};
use cadr::brep::TessellationLod;
use calibr::ai::{
    CadHygieneReport, HeadlessViewportHost, ModelDiff, ViewportHost, diff_documents,
    preview_patch_diff,
};
use calibr::draw::DrawingSheet;
use calibr::features::{
    EvaluatorConfig, FeatureOp, PartEvaluation, ProfileSource, evaluate_document, parse_feature_op,
};
use calibr::io::{IoMesh, ThreeMfConfig, export_3mf, export_obj, export_stl_binary};
use calibr::model::{
    BodyId, ConfigId, CstDocument, CstPatch, FamilyTable, FeatureDecl, FeatureId, PatchOp,
};
use calibr::sim::{
    DirichletBc, ElementOrder, IsotropicMaterial, NodalLoad, generate_tet_mesh_from_solid,
    solve_tet_static,
};
use calibr::sketch::{Sketch2d, analyze_sketch};
use calibr::step::{StepExportConfig, export_solid_step};
use numr::dtype::DType;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::Mutex;

use crate::error::CalibrAxpError;
use crate::review::{
    DrawingReviewReport, ToolingReviewReport, TutorDiagnosisReport, audit_hygiene, diagnose_model,
    review_drawing, review_mold_tooling,
};

/// State URI for project summary metadata (revision, hash, body count, mass).
pub const STATE_URI_PROJECT_SUMMARY: &str = "state://project/summary";
/// State URI for active viewport/tree selection summary.
pub const STATE_URI_SELECTION_ACTIVE: &str = "state://selection/active";
/// State URI for ordered parametric feature timeline.
pub const STATE_URI_FEATURES_TIMELINE: &str = "state://features/timeline";
/// State URI for live 2D sketch constraint and DOF diagnostics.
pub const STATE_URI_SKETCH_DIAGNOSTICS: &str = "state://sketch/diagnostics";
/// State URI for pre-release drawing review findings.
pub const STATE_URI_DRAWING_REVIEW: &str = "state://drawing/review";
/// State URI for sketch/feature/FEA solver status.
pub const STATE_URI_SOLVER_STATUS: &str = "state://solver/status";
/// State URI for active viewport camera snapshot.
pub const STATE_URI_VIEWPORT_CAMERA: &str = "state://viewport/camera";
/// State URI for mold tooling and surface continuity review findings.
pub const STATE_URI_TOOLING_REVIEW: &str = "state://tooling/review";

/// Active viewport or feature-tree selection snapshot.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectionSummary {
    /// Selected feature identifiers.
    pub feature_ids: Vec<u64>,
    /// Selected body identifiers.
    pub body_ids: Vec<u64>,
    /// Selected persistent topological entity labels.
    pub entity_labels: Vec<String>,
}

/// Live status summary of the parametric and simulation solvers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolverStatus {
    /// Whether the most recent model rebuild succeeded without errors.
    pub rebuild_ok: bool,
    /// Last rebuild error message, if any.
    pub last_error: Option<String>,
    /// Number of active solid bodies produced by the last rebuild.
    pub body_count: usize,
    /// Last static FEA summary, if a study has been run.
    pub last_fea: Option<FeaSummary>,
}

impl Default for SolverStatus {
    fn default() -> Self {
        Self {
            rebuild_ok: true,
            last_error: None,
            body_count: 0,
            last_fea: None,
        }
    }
}

/// Compact result summary emitted by `calibr.sim.fea`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaSummary {
    /// Target body identifier analyzed.
    pub body_id: u64,
    /// Number of tetrahedral mesh nodes.
    pub node_count: usize,
    /// Number of tetrahedral elements.
    pub element_count: usize,
    /// Maximum nodal displacement magnitude in millimeters.
    pub max_displacement_mm: f64,
    /// Maximum element Von Mises stress in megapascals.
    pub max_von_mises_mpa: f64,
    /// Global free-DOF equilibrium residual norm.
    pub equilibrium_residual: f64,
}

/// Single invertible entry in [`CommandHistory`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistoryEntry {
    /// Unique opaque undo token identifying this transaction.
    pub undo_token: String,
    /// Human-readable summary of the committed mutation.
    pub summary: String,
    /// Exact inverse patch restoring the prior CST document state.
    pub inverse_patch: CstPatch,
    /// Revision number produced by this entry.
    pub revision: u64,
}

/// Deterministic linear undo/redo stack owned by [`CadSessionEngine`].
#[derive(Debug, Clone, Default)]
pub struct CommandHistory {
    undo_stack: Vec<HistoryEntry>,
    redo_stack: Vec<HistoryEntry>,
}

impl CommandHistory {
    /// Creates an empty command history.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a committed entry on the undo stack and clears redo history.
    pub fn push(&mut self, entry: HistoryEntry) {
        self.undo_stack.push(entry);
        self.redo_stack.clear();
    }

    /// Number of available undo steps.
    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    /// Number of available redo steps.
    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }
}

/// Non-mutating dry-run preview returned before committing a [`CstPatch`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DryRunPreview {
    /// Authoritative revision that was previewed against (unchanged).
    pub current_revision: u64,
    /// Authoritative revision tag (`"rev-<n>"`).
    pub revision_tag: String,
    /// Full semantic and 3D volumetric/mass diff.
    pub diff: ModelDiff,
    /// Signed solid mass delta in kilograms.
    pub mass_delta_kg: f64,
    /// Signed solid volume delta in cubic millimeters.
    pub volume_delta_mm3: f64,
}

/// Outcome returned by a single-transaction [`CstPatch`] commit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommitOutcome {
    /// New authoritative revision number.
    pub revision: u64,
    /// New revision tag (`"rev-<n>"`).
    pub revision_tag: String,
    /// Opaque undo token identifying this transaction.
    pub undo_token: String,
    /// Full semantic and 3D volumetric/mass diff produced by the commit.
    pub diff: ModelDiff,
    /// Signed solid mass delta in kilograms.
    pub mass_delta_kg: f64,
}

struct SessionInner {
    doc: CstDocument,
    sketches: BTreeMap<String, Sketch2d>,
    evaluation: Option<PartEvaluation>,
    history: CommandHistory,
    revision: u64,
    drawing_sheet: Option<DrawingSheet>,
    selection_summary: SelectionSummary,
    solver_status: SolverStatus,
    viewport: Arc<dyn ViewportHost>,
    config: EvaluatorConfig,
    active_config: Option<ConfigId>,
    next_undo_seq: u64,
}

struct StateSnapshots {
    project_summary: Value,
    selection_active: Value,
    features_timeline: Value,
    sketch_diagnostics: Value,
    drawing_review: Value,
    solver_status: Value,
    viewport_camera: Value,
}

/// Thread-safe authoritative CAD session engine backing in-process AXP capabilities.
///
/// Mutex guards are never held across `.await` points; heavy B-Rep, DFM, FEA, and
/// interchange export work runs inside `tokio::task::spawn_blocking`.
#[derive(Clone)]
pub struct CadSessionEngine {
    inner: Arc<Mutex<SessionInner>>,
    state_store: HostStateStore,
}

impl CadSessionEngine {
    /// Creates a new session engine for `doc`, evaluates its initial 3D state, and publishes
    /// all 7 live snapshots into `state_store`.
    pub fn new(
        doc: CstDocument,
        state_store: HostStateStore,
        viewport: Option<Arc<dyn ViewportHost>>,
    ) -> Result<Self, CalibrAxpError> {
        let config = EvaluatorConfig::default();
        let sketches = extract_inline_sketches(&doc, None);
        let (evaluation, solver_status) = match evaluate_document(&doc, None, &sketches, &config) {
            Ok(eval) => {
                let status = SolverStatus {
                    rebuild_ok: true,
                    last_error: None,
                    body_count: eval.bodies.len(),
                    last_fea: None,
                };
                (Some(eval), status)
            }
            Err(err) => {
                let status = SolverStatus {
                    rebuild_ok: false,
                    last_error: Some(err.to_string()),
                    body_count: 0,
                    last_fea: None,
                };
                (None, status)
            }
        };

        let inner = SessionInner {
            doc,
            sketches,
            evaluation,
            history: CommandHistory::new(),
            revision: 0,
            drawing_sheet: None,
            selection_summary: SelectionSummary::default(),
            solver_status,
            viewport: viewport.unwrap_or_else(|| Arc::new(HeadlessViewportHost)),
            config,
            active_config: None,
            next_undo_seq: 1,
        };

        let snapshots = build_snapshots(&inner);
        publish_snapshots(&state_store, snapshots);

        Ok(Self {
            inner: Arc::new(Mutex::new(inner)),
            state_store,
        })
    }

    /// Formats numeric revision `rev` as canonical revision tag `"rev-<rev>"`.
    pub fn format_revision(rev: u64) -> String {
        format!("rev-{rev}")
    }

    /// Parses a revision tag (`"rev-<n>"` or plain integer `"<n>"`) into `u64`.
    pub fn parse_revision(raw: &str) -> Result<u64, CalibrAxpError> {
        let trimmed = raw.trim();
        let digits = trimmed.strip_prefix("rev-").unwrap_or(trimmed);
        digits
            .parse::<u64>()
            .map_err(|_| CalibrAxpError::InvalidInput(format!("invalid revision string `{raw}`")))
    }

    /// Returns the current authoritative revision number.
    pub async fn revision(&self) -> u64 {
        let guard = self.inner.lock().await;
        guard.revision
    }

    /// Returns the current authoritative revision tag (`"rev-<n>"`).
    pub async fn revision_tag(&self) -> String {
        Self::format_revision(self.revision().await)
    }

    /// Returns a cloned copy of the active [`CstDocument`].
    pub async fn document(&self) -> CstDocument {
        let guard = self.inner.lock().await;
        guard.doc.clone()
    }

    /// Attaches or replaces the active [`DrawingSheet`] and republishes state snapshots.
    pub async fn set_drawing_sheet(&self, sheet: Option<DrawingSheet>) {
        let snapshots = {
            let mut guard = self.inner.lock().await;
            guard.drawing_sheet = sheet;
            build_snapshots(&guard)
        };
        publish_snapshots(&self.state_store, snapshots);
    }

    /// Inserts or updates a named 2D [`Sketch2d`] used for diagnostics and evaluation,
    /// then republishes state snapshots.
    pub async fn set_sketch(&self, name: impl Into<String>, sketch: Sketch2d) {
        let snapshots = {
            let mut guard = self.inner.lock().await;
            guard.sketches.insert(name.into(), sketch);
            build_snapshots(&guard)
        };
        publish_snapshots(&self.state_store, snapshots);
    }

    /// Updates the active selection summary and republishes state snapshots.
    pub async fn set_selection(&self, selection: SelectionSummary) {
        let snapshots = {
            let mut guard = self.inner.lock().await;
            guard.selection_summary = selection;
            build_snapshots(&guard)
        };
        publish_snapshots(&self.state_store, snapshots);
    }

    /// Evaluates `patch` non-destructively on a background blocking thread without mutating
    /// session state or bumping revision.
    pub async fn preview_patch(
        &self,
        patch: CstPatch,
        expected_revision: Option<u64>,
    ) -> Result<DryRunPreview, CalibrAxpError> {
        let (doc, current_revision, active_config, config) = {
            let guard = self.inner.lock().await;
            check_expected_revision(expected_revision, guard.revision)?;
            (
                guard.doc.clone(),
                guard.revision,
                guard.active_config,
                guard.config,
            )
        };

        let diff = tokio::task::spawn_blocking(move || -> Result<ModelDiff, CalibrAxpError> {
            match preview_patch_diff(&doc, &patch, active_config, &config) {
                Ok(diff) => Ok(diff),
                Err(_) => {
                    let mut staged = doc.clone();
                    let _inverse = staged.apply_patch(&patch)?;
                    let inline = extract_inline_sketches(&staged, active_config);
                    let new_eval = evaluate_document(&staged, active_config, &inline, &config)?;
                    diff_against_empty_base(&doc, &staged, &new_eval, active_config, &config)
                }
            }
        })
        .await
        .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))??;

        let mass_delta_kg = diff.summary.mass_delta_kg;
        let volume_delta_mm3 = diff.summary.volume_delta_mm3;
        Ok(DryRunPreview {
            current_revision,
            revision_tag: Self::format_revision(current_revision),
            diff,
            mass_delta_kg,
            volume_delta_mm3,
        })
    }

    /// Validates, evaluates, and commits `patch` atomically as a single transaction.
    ///
    /// Performs optimistic revision checking both before spawning blocking B-Rep evaluation
    /// and again before committing the result so concurrent writers never clobber each other.
    pub async fn commit_patch(
        &self,
        patch: CstPatch,
        summary: impl Into<String>,
        expected_revision: Option<u64>,
    ) -> Result<CommitOutcome, CalibrAxpError> {
        let summary = summary.into();
        let (base_doc, base_revision, mut base_sketches, active_config, config) = {
            let guard = self.inner.lock().await;
            check_expected_revision(expected_revision, guard.revision)?;
            (
                guard.doc.clone(),
                guard.revision,
                guard.sketches.clone(),
                guard.active_config,
                guard.config,
            )
        };

        let (staged_doc, inverse_patch, new_eval, diff, merged_sketches) =
            tokio::task::spawn_blocking(move || -> Result<_, CalibrAxpError> {
                let mut staged = base_doc.clone();
                let inverse = staged.apply_patch(&patch)?;
                let inline = extract_inline_sketches(&staged, active_config);
                for (k, v) in inline {
                    base_sketches.insert(k, v);
                }
                let eval = evaluate_document(&staged, active_config, &base_sketches, &config)?;
                let diff = match diff_documents(&base_doc, &staged, active_config, &config) {
                    Ok(diff) => diff,
                    Err(_) => {
                        diff_against_empty_base(&base_doc, &staged, &eval, active_config, &config)?
                    }
                };
                Ok((staged, inverse, eval, diff, base_sketches))
            })
            .await
            .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))??;

        let (outcome, snapshots) = {
            let mut guard = self.inner.lock().await;
            if guard.revision != base_revision {
                return Err(CalibrAxpError::RevisionConflict {
                    expected: expected_revision.unwrap_or(base_revision),
                    actual: guard.revision,
                });
            }
            let new_revision = guard.revision.saturating_add(1);
            let seq = guard.next_undo_seq;
            guard.next_undo_seq = guard.next_undo_seq.saturating_add(1);
            let undo_token = format!("undo_{seq}");

            guard.doc = staged_doc;
            guard.sketches = merged_sketches;
            guard.solver_status.rebuild_ok = true;
            guard.solver_status.last_error = None;
            guard.solver_status.body_count = new_eval.bodies.len();
            guard.evaluation = Some(new_eval);
            guard.revision = new_revision;
            guard.history.push(HistoryEntry {
                undo_token: undo_token.clone(),
                summary,
                inverse_patch,
                revision: new_revision,
            });

            let mass_delta_kg = diff.summary.mass_delta_kg;
            let outcome = CommitOutcome {
                revision: new_revision,
                revision_tag: Self::format_revision(new_revision),
                undo_token,
                diff,
                mass_delta_kg,
            };
            let snapshots = build_snapshots(&guard);
            (outcome, snapshots)
        };

        publish_snapshots(&self.state_store, snapshots);
        Ok(outcome)
    }

    /// Reverts the most recent committed edit (or previews it when `dry_run` is `true`).
    pub async fn undo(
        &self,
        dry_run: bool,
        expected_revision: Option<u64>,
    ) -> Result<Value, CalibrAxpError> {
        let (base_doc, base_revision, entry, mut base_sketches, active_config, config) = {
            let guard = self.inner.lock().await;
            check_expected_revision(expected_revision, guard.revision)?;
            let Some(last) = guard.history.undo_stack.last().cloned() else {
                return Err(CalibrAxpError::HistoryEmpty(
                    "no committed edits available to undo".to_string(),
                ));
            };
            (
                guard.doc.clone(),
                guard.revision,
                last,
                guard.sketches.clone(),
                guard.active_config,
                guard.config,
            )
        };

        if dry_run {
            let preview = self
                .preview_patch(entry.inverse_patch, expected_revision)
                .await?;
            return Ok(json!({
                "dry_run": true,
                "action": "undo",
                "target_undo_token": entry.undo_token,
                "preview": preview,
            }));
        }

        let inverse = entry.inverse_patch.clone();
        let (staged_doc, redo_patch, new_eval, diff, merged_sketches) =
            tokio::task::spawn_blocking(move || -> Result<_, CalibrAxpError> {
                let mut staged = base_doc.clone();
                let redo = staged.apply_patch(&inverse)?;
                let inline = extract_inline_sketches(&staged, active_config);
                for (k, v) in inline {
                    base_sketches.insert(k, v);
                }
                let eval = evaluate_document(&staged, active_config, &base_sketches, &config)?;
                let diff = diff_documents(&base_doc, &staged, active_config, &config)?;
                Ok((staged, redo, eval, diff, base_sketches))
            })
            .await
            .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))??;

        let (result, snapshots) = {
            let mut guard = self.inner.lock().await;
            if guard.revision != base_revision {
                return Err(CalibrAxpError::RevisionConflict {
                    expected: expected_revision.unwrap_or(base_revision),
                    actual: guard.revision,
                });
            }
            let popped = guard.history.undo_stack.pop().ok_or_else(|| {
                CalibrAxpError::HistoryEmpty("undo stack became empty before commit".to_string())
            })?;
            let new_revision = guard.revision.saturating_add(1);
            guard.history.redo_stack.push(HistoryEntry {
                undo_token: popped.undo_token.clone(),
                summary: popped.summary.clone(),
                inverse_patch: redo_patch,
                revision: new_revision,
            });
            guard.doc = staged_doc;
            guard.sketches = merged_sketches;
            guard.solver_status.rebuild_ok = true;
            guard.solver_status.last_error = None;
            guard.solver_status.body_count = new_eval.bodies.len();
            guard.evaluation = Some(new_eval);
            guard.revision = new_revision;

            let val = json!({
                "action": "undo",
                "reverted_token": popped.undo_token,
                "revision": new_revision,
                "revision_tag": Self::format_revision(new_revision),
                "diff": diff,
            });
            let snapshots = build_snapshots(&guard);
            (val, snapshots)
        };

        publish_snapshots(&self.state_store, snapshots);
        Ok(result)
    }

    /// Reapplies the most recently undone edit (or previews it when `dry_run` is `true`).
    pub async fn redo(
        &self,
        dry_run: bool,
        expected_revision: Option<u64>,
    ) -> Result<Value, CalibrAxpError> {
        let (base_doc, base_revision, entry, mut base_sketches, active_config, config) = {
            let guard = self.inner.lock().await;
            check_expected_revision(expected_revision, guard.revision)?;
            let Some(last) = guard.history.redo_stack.last().cloned() else {
                return Err(CalibrAxpError::HistoryEmpty(
                    "no reverted edits available to redo".to_string(),
                ));
            };
            (
                guard.doc.clone(),
                guard.revision,
                last,
                guard.sketches.clone(),
                guard.active_config,
                guard.config,
            )
        };

        if dry_run {
            let preview = self
                .preview_patch(entry.inverse_patch, expected_revision)
                .await?;
            return Ok(json!({
                "dry_run": true,
                "action": "redo",
                "target_undo_token": entry.undo_token,
                "preview": preview,
            }));
        }

        let patch = entry.inverse_patch.clone();
        let (staged_doc, undo_patch, new_eval, diff, merged_sketches) =
            tokio::task::spawn_blocking(move || -> Result<_, CalibrAxpError> {
                let mut staged = base_doc.clone();
                let undo = staged.apply_patch(&patch)?;
                let inline = extract_inline_sketches(&staged, active_config);
                for (k, v) in inline {
                    base_sketches.insert(k, v);
                }
                let eval = evaluate_document(&staged, active_config, &base_sketches, &config)?;
                let diff = diff_documents(&base_doc, &staged, active_config, &config)?;
                Ok((staged, undo, eval, diff, base_sketches))
            })
            .await
            .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))??;

        let (result, snapshots) = {
            let mut guard = self.inner.lock().await;
            if guard.revision != base_revision {
                return Err(CalibrAxpError::RevisionConflict {
                    expected: expected_revision.unwrap_or(base_revision),
                    actual: guard.revision,
                });
            }
            let popped = guard.history.redo_stack.pop().ok_or_else(|| {
                CalibrAxpError::HistoryEmpty("redo stack became empty before commit".to_string())
            })?;
            let new_revision = guard.revision.saturating_add(1);
            guard.history.undo_stack.push(HistoryEntry {
                undo_token: popped.undo_token.clone(),
                summary: popped.summary.clone(),
                inverse_patch: undo_patch,
                revision: new_revision,
            });
            guard.doc = staged_doc;
            guard.sketches = merged_sketches;
            guard.solver_status.rebuild_ok = true;
            guard.solver_status.last_error = None;
            guard.solver_status.body_count = new_eval.bodies.len();
            guard.evaluation = Some(new_eval);
            guard.revision = new_revision;

            let val = json!({
                "action": "redo",
                "restored_token": popped.undo_token,
                "revision": new_revision,
                "revision_tag": Self::format_revision(new_revision),
                "diff": diff,
            });
            let snapshots = build_snapshots(&guard);
            (val, snapshots)
        };

        publish_snapshots(&self.state_store, snapshots);
        Ok(result)
    }

    /// Resets the document to a clean empty template, clearing undo/redo history and bumping revision.
    pub async fn reset_document(&self) -> Result<(u64, String), CalibrAxpError> {
        let blank_src = "calibr 1\nunits mm\nlifecycle in_work\n";
        let blank_doc = CstDocument::parse(blank_src)?;
        let (new_rev, snapshots) = {
            let mut guard = self.inner.lock().await;
            let next_rev = guard.revision.saturating_add(1);
            guard.doc = blank_doc;
            guard.sketches.clear();
            guard.evaluation = None;
            guard.drawing_sheet = None;
            guard.history = CommandHistory::new();
            guard.selection_summary = SelectionSummary::default();
            guard.solver_status = SolverStatus::default();
            guard.revision = next_rev;
            let snapshots = build_snapshots(&guard);
            (next_rev, snapshots)
        };
        publish_snapshots(&self.state_store, snapshots);
        Ok((new_rev, Self::format_revision(new_rev)))
    }

    /// Runs deterministic pre-release drawing review against the active 3D model.
    pub async fn review_drawing(&self) -> DrawingReviewReport {
        let guard = self.inner.lock().await;
        review_drawing(
            &guard.doc,
            guard.evaluation.as_ref(),
            guard.drawing_sheet.as_ref(),
        )
    }

    /// Runs deterministic sketch constraint and feature-rebuild tutor diagnosis on a blocking thread.
    pub async fn diagnose_model(&self) -> Result<TutorDiagnosisReport, CalibrAxpError> {
        let (doc, sketches, active_config, config) = {
            let guard = self.inner.lock().await;
            (
                guard.doc.clone(),
                guard.sketches.clone(),
                guard.active_config,
                guard.config,
            )
        };
        tokio::task::spawn_blocking(move || diagnose_model(&doc, &sketches, active_config, &config))
            .await
            .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))
    }

    /// Runs topology, DFM, and feature-naming hygiene checks on a blocking thread.
    pub async fn audit_hygiene(&self) -> Result<CadHygieneReport, CalibrAxpError> {
        let (doc, evaluation) = {
            let guard = self.inner.lock().await;
            (guard.doc.clone(), guard.evaluation.clone())
        };
        tokio::task::spawn_blocking(move || audit_hygiene(&doc, evaluation.as_ref()))
            .await
            .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))
    }

    /// Runs surface continuity and two-half mold tooling review on a blocking thread,
    /// optionally generating STEP AP242 bytes for the primary solid body.
    pub async fn review_tooling(
        &self,
        pull_dir: [f64; 3],
        min_draft_deg: f64,
        export_step: bool,
    ) -> Result<(ToolingReviewReport, Option<Vec<u8>>), CalibrAxpError> {
        if !pull_dir.iter().all(|v| v.is_finite()) {
            return Err(CalibrAxpError::InvalidInput(
                "pull_dir components must be finite".to_string(),
            ));
        }
        let pull_len =
            (pull_dir[0] * pull_dir[0] + pull_dir[1] * pull_dir[1] + pull_dir[2] * pull_dir[2])
                .sqrt();
        if !pull_len.is_finite() || pull_len <= 1e-12 {
            return Err(CalibrAxpError::InvalidInput(
                "pull_dir must have non-zero norm".to_string(),
            ));
        }
        if !min_draft_deg.is_finite() || !(0.0..90.0).contains(&min_draft_deg) {
            return Err(CalibrAxpError::InvalidInput(
                "min_draft_deg must be finite and in [0, 90)".to_string(),
            ));
        }

        let eval = {
            let guard = self.inner.lock().await;
            guard.evaluation.clone().ok_or_else(|| {
                CalibrAxpError::InvalidInput(
                    "no evaluated 3D bodies available for tooling review".to_string(),
                )
            })?
        };

        tokio::task::spawn_blocking(
            move || -> Result<(ToolingReviewReport, Option<Vec<u8>>), CalibrAxpError> {
                let report = review_mold_tooling(&eval, pull_dir, min_draft_deg);
                let step_bytes = if export_step {
                    let body = eval.bodies.values().next().ok_or_else(|| {
                        CalibrAxpError::InvalidInput(
                            "no evaluated 3D bodies available for STEP AP242 export".to_string(),
                        )
                    })?;
                    let step_cfg = StepExportConfig {
                        name: body.name.clone(),
                        ..StepExportConfig::default()
                    };
                    let text = export_solid_step(&body.solid.model, body.solid.solid, &step_cfg)?;
                    Some(text.into_bytes())
                } else {
                    None
                };
                Ok((report, step_bytes))
            },
        )
        .await
        .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))?
    }

    /// Publishes the latest [`ToolingReviewReport`] snapshot into `state://tooling/review`.
    pub fn publish_tooling_review(&self, report: &ToolingReviewReport) {
        let value = serde_json::to_value(report).unwrap_or_else(|_| json!({}));
        self.state_store
            .set(STATE_URI_TOOLING_REVIEW, "application/json", value);
    }

    /// Captures a PNG screenshot via the configured [`ViewportHost`] on a blocking thread.
    pub async fn capture_screenshot(
        &self,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, CalibrAxpError> {
        if width == 0 || height == 0 {
            return Err(CalibrAxpError::InvalidInput(
                "screenshot width and height must be positive".to_string(),
            ));
        }
        let viewport = {
            let guard = self.inner.lock().await;
            Arc::clone(&guard.viewport)
        };
        tokio::task::spawn_blocking(move || {
            viewport
                .capture_png(width, height)
                .map_err(CalibrAxpError::Viewport)
        })
        .await
        .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))?
    }

    /// Allocates the next unused [`FeatureId`] and builds an insert-feature [`CstPatch`].
    pub async fn build_insert_feature_patch(
        &self,
        kind: &str,
        name: String,
        body_id: Option<u64>,
        params: BTreeMap<String, String>,
    ) -> CstPatch {
        let guard = self.inner.lock().await;
        let next_id = guard
            .doc
            .features()
            .into_iter()
            .map(|f| f.id.0)
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        let default_body = body_id.or_else(|| guard.doc.bodies().first().map(|b| b.id.0));
        let mut ops = Vec::new();
        if let Some(bid) = default_body {
            let has_body = guard.doc.bodies().iter().any(|b| b.id.0 == bid);
            if !has_body {
                ops.push(PatchOp::UpsertBody {
                    id: BodyId(bid),
                    name: format!("Body_{bid}"),
                });
            }
        }
        let decl = FeatureDecl::new(FeatureId(next_id), kind, name)
            .with_body(default_body.map(BodyId))
            .with_params(params);
        ops.push(PatchOp::InsertFeature {
            before: None,
            feature: Box::new(decl),
        });
        CstPatch::new(ops)
    }

    /// Runs a linear static tetrahedral FEA study on the selected body with cooperative
    /// cancellation and progress emission.
    pub async fn run_static_fea(
        &self,
        body_id: Option<u64>,
        target_edge_mm: f64,
        load_newtons: f64,
        emitter: Option<JobEmitter>,
        cancel: CancellationToken,
    ) -> Result<FeaSummary, CalibrAxpError> {
        if !target_edge_mm.is_finite() || target_edge_mm <= 0.0 {
            return Err(CalibrAxpError::InvalidInput(
                "target_edge_mm must be finite and positive".to_string(),
            ));
        }
        if !load_newtons.is_finite() {
            return Err(CalibrAxpError::InvalidInput(
                "load_newtons must be finite".to_string(),
            ));
        }

        if cancel.is_cancelled() {
            return Err(CalibrAxpError::Cancelled);
        }
        if let Some(em) = &emitter {
            em.emit_progress(10.0, "Preparing B-Rep solid for FEA meshing", None);
        }

        let body_state = {
            let guard = self.inner.lock().await;
            let eval = guard.evaluation.as_ref().ok_or_else(|| {
                CalibrAxpError::InvalidInput("no evaluated 3D bodies available for FEA".to_string())
            })?;
            let target = match body_id {
                Some(id) => eval.bodies.get(&BodyId(id)).cloned(),
                None => eval.bodies.values().next().cloned(),
            };
            target.ok_or_else(|| {
                CalibrAxpError::InvalidInput(
                    "requested body_id not found in evaluation".to_string(),
                )
            })?
        };

        let target_body_id = body_state.id.0;
        let em_clone = emitter.clone();
        let cancel_clone = cancel.clone();

        let summary = tokio::task::spawn_blocking(move || -> Result<FeaSummary, CalibrAxpError> {
            if cancel_clone.is_cancelled() {
                return Err(CalibrAxpError::Cancelled);
            }
            if let Some(em) = &em_clone {
                em.emit_progress(35.0, "Generating conforming Tet4 volume mesh", None);
            }
            let mesh = generate_tet_mesh_from_solid(
                &body_state.solid.model,
                body_state.solid.solid,
                target_edge_mm,
                ElementOrder::Tet4,
            )?;

            if cancel_clone.is_cancelled() {
                return Err(CalibrAxpError::Cancelled);
            }
            if let Some(em) = &em_clone {
                em.emit_progress(
                    65.0,
                    "Assembling stiffness matrix and solving linear static system",
                    Some(json!({
                        "nodes": mesh.nodes.len(),
                        "elements": mesh.elements.len(),
                    })),
                );
            }

            let fixed_nodes: BTreeSet<usize> = mesh
                .named_sets
                .get("z_min")
                .or_else(|| mesh.named_sets.get("x_min"))
                .cloned()
                .unwrap_or_default();
            let loaded_nodes: Vec<usize> = mesh
                .named_sets
                .get("z_max")
                .or_else(|| mesh.named_sets.get("x_max"))
                .map(|set| set.iter().copied().collect())
                .unwrap_or_default();

            let bcs = vec![DirichletBc {
                nodes: fixed_nodes,
                fix_xyz: [true, true, true],
                prescribed_mm: [0.0, 0.0, 0.0],
            }];
            let per_node_force = if loaded_nodes.is_empty() {
                0.0
            } else {
                load_newtons / (loaded_nodes.len() as f64)
            };
            let loads: Vec<NodalLoad> = loaded_nodes
                .into_iter()
                .map(|node| NodalLoad {
                    node,
                    force_n: [0.0, 0.0, -per_node_force],
                })
                .collect();

            let device = CpuDevice::new();
            let client = CpuClient::new(device);
            let res = solve_tet_static::<CpuRuntime>(
                &mesh,
                &IsotropicMaterial::steel(),
                &bcs,
                &loads,
                &[],
                &client,
                DType::F64,
            )?;

            if cancel_clone.is_cancelled() {
                return Err(CalibrAxpError::Cancelled);
            }
            if let Some(em) = &em_clone {
                em.emit_progress(
                    100.0,
                    "Static FEA completed",
                    Some(json!({
                        "max_displacement_mm": res.max_displacement_mm,
                        "max_von_mises_mpa": res.max_von_mises_mpa,
                    })),
                );
            }

            Ok(FeaSummary {
                body_id: target_body_id,
                node_count: mesh.nodes.len(),
                element_count: mesh.elements.len(),
                max_displacement_mm: res.max_displacement_mm,
                max_von_mises_mpa: res.max_von_mises_mpa,
                equilibrium_residual: res.equilibrium_residual,
            })
        })
        .await
        .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))??;

        let snapshots = {
            let mut guard = self.inner.lock().await;
            guard.solver_status.last_fea = Some(summary.clone());
            build_snapshots(&guard)
        };
        publish_snapshots(&self.state_store, snapshots);
        Ok(summary)
    }

    /// Exports the active evaluated solid to `output_path` in `"stl"`, `"obj"`, `"3mf"`, or `"step"`.
    pub async fn export_file(
        &self,
        format: &str,
        output_path: &Path,
        body_id: Option<u64>,
    ) -> Result<usize, CalibrAxpError> {
        let body_state = {
            let guard = self.inner.lock().await;
            let eval = guard.evaluation.as_ref().ok_or_else(|| {
                CalibrAxpError::InvalidInput(
                    "no evaluated 3D bodies available to export".to_string(),
                )
            })?;
            let target = match body_id {
                Some(id) => eval.bodies.get(&BodyId(id)).cloned(),
                None => eval.bodies.values().next().cloned(),
            };
            target.ok_or_else(|| {
                CalibrAxpError::InvalidInput("requested body_id not found for export".to_string())
            })?
        };

        let fmt = format.trim().to_ascii_lowercase();
        let path_owned = output_path.to_path_buf();

        tokio::task::spawn_blocking(move || -> Result<usize, CalibrAxpError> {
            let bytes = match fmt.as_str() {
                "stl" => {
                    let mesh = IoMesh::from_solid(
                        body_state.name.clone(),
                        &body_state.solid.model,
                        body_state.solid.solid,
                        TessellationLod::Fine,
                        None,
                    )?;
                    export_stl_binary(&mesh)?
                }
                "obj" => {
                    let mesh = IoMesh::from_solid(
                        body_state.name.clone(),
                        &body_state.solid.model,
                        body_state.solid.solid,
                        TessellationLod::Fine,
                        None,
                    )?;
                    export_obj(&[mesh])?.into_bytes()
                }
                "3mf" => {
                    let mesh = IoMesh::from_solid(
                        body_state.name.clone(),
                        &body_state.solid.model,
                        body_state.solid.solid,
                        TessellationLod::Fine,
                        None,
                    )?;
                    export_3mf(&[mesh], &ThreeMfConfig::default())?
                }
                "step" | "stp" => {
                    let text = export_solid_step(
                        &body_state.solid.model,
                        body_state.solid.solid,
                        &StepExportConfig::default(),
                    )?;
                    text.into_bytes()
                }
                other => {
                    return Err(CalibrAxpError::InvalidInput(format!(
                        "unsupported export format `{other}`; expected stl, obj, 3mf, or step"
                    )));
                }
            };

            std::fs::write(&path_owned, &bytes).map_err(|err| {
                CalibrAxpError::Filesystem(format!(
                    "failed to write `{}`: {err}",
                    path_owned.display()
                ))
            })?;
            Ok(bytes.len())
        })
        .await
        .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))?
    }
}

fn check_expected_revision(expected: Option<u64>, actual: u64) -> Result<(), CalibrAxpError> {
    if let Some(exp) = expected
        && exp != actual
    {
        return Err(CalibrAxpError::RevisionConflict {
            expected: exp,
            actual,
        });
    }
    Ok(())
}

fn diff_against_empty_base(
    broken_base: &CstDocument,
    staged: &CstDocument,
    _new_eval: &PartEvaluation,
    active_config: Option<ConfigId>,
    config: &EvaluatorConfig,
) -> Result<ModelDiff, CalibrAxpError> {
    let empty = CstDocument::parse("calibr 1\nunits mm\nlifecycle in_work\n")?;
    let mut diff = diff_documents(&empty, staged, active_config, config)?;
    diff.old_hash = broken_base.content_hash();
    Ok(diff)
}

fn extract_inline_sketches(
    doc: &CstDocument,
    config_id: Option<ConfigId>,
) -> BTreeMap<String, Sketch2d> {
    let mut sketches = BTreeMap::new();
    let Ok(table) = FamilyTable::from_document(doc) else {
        return sketches;
    };
    let Ok(resolved) = table.resolve(doc, config_id) else {
        return sketches;
    };
    for decl in doc.features() {
        if decl.suppressed || !decl.kind.trim().eq_ignore_ascii_case("sketch") {
            continue;
        }
        let Ok(FeatureOp::Sketch(sk_op)) = parse_feature_op(decl, &resolved.parameters) else {
            continue;
        };
        let Some(source) = sk_op.inline_profile else {
            continue;
        };
        if let Some(sketch) = profile_to_sketch(&source) {
            if decl.name != sk_op.name && !sketches.contains_key(&decl.name) {
                sketches.insert(decl.name.clone(), sketch.clone());
            }
            sketches.insert(sk_op.name, sketch);
        }
    }
    sketches
}

fn profile_to_sketch(source: &ProfileSource) -> Option<Sketch2d> {
    match source {
        ProfileSource::Sketch { .. } => None,
        ProfileSource::Rect {
            plane,
            origin_uv_mm,
            width_mm,
            height_mm,
        } => {
            if !width_mm.is_finite()
                || !height_mm.is_finite()
                || *width_mm <= 0.0
                || *height_mm <= 0.0
            {
                return None;
            }
            let sp = plane.to_sketch_plane().ok()?;
            let mut sk = Sketch2d::new(sp);
            let [u0, v0] = *origin_uv_mm;
            let u1 = u0 + width_mm;
            let v1 = v0 + height_mm;
            let _ = sk.add_line([u0, v0], [u1, v0], true, false);
            let _ = sk.add_line([u1, v0], [u1, v1], true, false);
            let _ = sk.add_line([u1, v1], [u0, v1], true, false);
            let _ = sk.add_line([u0, v1], [u0, v0], true, false);
            Some(sk)
        }
        ProfileSource::Circle {
            plane,
            center_uv_mm,
            radius_mm,
        } => {
            if !radius_mm.is_finite() || *radius_mm <= 0.0 {
                return None;
            }
            let sp = plane.to_sketch_plane().ok()?;
            let mut sk = Sketch2d::new(sp);
            let _ = sk.add_circle(*center_uv_mm, *radius_mm, true, false);
            Some(sk)
        }
        ProfileSource::Polygon {
            plane,
            points_uv_mm,
        } => {
            if points_uv_mm.len() < 3 {
                return None;
            }
            let sp = plane.to_sketch_plane().ok()?;
            let mut sk = Sketch2d::new(sp);
            for idx in 0..points_uv_mm.len() {
                let a = points_uv_mm[idx];
                let b = points_uv_mm[(idx + 1) % points_uv_mm.len()];
                let _ = sk.add_line(a, b, true, false);
            }
            Some(sk)
        }
    }
}

fn build_snapshots(inner: &SessionInner) -> StateSnapshots {
    let total_mass_kg = inner
        .evaluation
        .as_ref()
        .and_then(|e| e.combined_mass.as_ref())
        .map_or(0.0, |m| m.mass);
    let total_volume_mm3 = inner
        .evaluation
        .as_ref()
        .and_then(|e| e.combined_mass.as_ref())
        .map_or(0.0, |m| m.volume);

    let project_summary = json!({
        "revision": inner.revision,
        "revision_tag": CadSessionEngine::format_revision(inner.revision),
        "doc_hash": inner.doc.content_hash().to_hex(),
        "units": format!("{:?}", inner.doc.header().units),
        "lifecycle": format!("{:?}", inner.doc.header().lifecycle),
        "param_count": inner.doc.params().len(),
        "feature_count": inner.doc.features().len(),
        "body_count": inner.evaluation.as_ref().map_or(0, |e| e.bodies.len()),
        "total_volume_mm3": total_volume_mm3,
        "total_mass_kg": total_mass_kg,
        "undo_depth": inner.history.undo_len(),
        "redo_depth": inner.history.redo_len(),
    });

    let selection_active =
        serde_json::to_value(&inner.selection_summary).unwrap_or_else(|_| json!({}));

    let timeline_entries: Vec<Value> = inner
        .doc
        .features()
        .into_iter()
        .map(|f| {
            json!({
                "id": f.id.0,
                "kind": f.kind,
                "name": f.name,
                "suppressed": f.suppressed,
                "body": f.body.map(|b| b.0),
            })
        })
        .collect();
    let features_timeline = json!({
        "revision": inner.revision,
        "features": timeline_entries,
    });

    let mut sketch_entries = BTreeMap::new();
    for (name, sk) in &inner.sketches {
        match analyze_sketch(sk, 1e-6) {
            Ok(diag) => {
                sketch_entries.insert(
                    name.clone(),
                    json!({
                        "remaining_dof": diag.dof.remaining,
                        "over_constrained": diag.dof.over_constrained,
                        "conflict_count": diag.conflicts.len(),
                        "under_constrained_count": diag.under_constrained_entities.len(),
                    }),
                );
            }
            Err(err) => {
                sketch_entries.insert(name.clone(), json!({ "error": err.to_string() }));
            }
        }
    }
    let sketch_diagnostics = json!({
        "revision": inner.revision,
        "sketches": sketch_entries,
    });

    let drawing_report = review_drawing(
        &inner.doc,
        inner.evaluation.as_ref(),
        inner.drawing_sheet.as_ref(),
    );
    let drawing_review = serde_json::to_value(&drawing_report).unwrap_or_else(|_| json!({}));

    let solver_status = serde_json::to_value(&inner.solver_status).unwrap_or_else(|_| json!({}));
    let viewport_camera = inner.viewport.camera_snapshot();

    StateSnapshots {
        project_summary,
        selection_active,
        features_timeline,
        sketch_diagnostics,
        drawing_review,
        solver_status,
        viewport_camera,
    }
}

fn publish_snapshots(store: &HostStateStore, snaps: StateSnapshots) {
    store.set(
        STATE_URI_PROJECT_SUMMARY,
        "application/json",
        snaps.project_summary,
    );
    store.set(
        STATE_URI_SELECTION_ACTIVE,
        "application/json",
        snaps.selection_active,
    );
    store.set(
        STATE_URI_FEATURES_TIMELINE,
        "application/json",
        snaps.features_timeline,
    );
    store.set(
        STATE_URI_SKETCH_DIAGNOSTICS,
        "application/json",
        snaps.sketch_diagnostics,
    );
    store.set(
        STATE_URI_DRAWING_REVIEW,
        "application/json",
        snaps.drawing_review,
    );
    store.set(
        STATE_URI_SOLVER_STATUS,
        "application/json",
        snaps.solver_status,
    );
    store.set(
        STATE_URI_VIEWPORT_CAMERA,
        "application/json",
        snaps.viewport_camera,
    );
}
