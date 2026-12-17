//! Assistant (copilot) UI state types and persistent runtime handle.

use std::collections::BTreeMap;
use std::path::PathBuf;

#[cfg(not(target_arch = "wasm32"))]
use axp_proto::SessionId;
use calibr::ai::FeaMetricSnapshot;
use calibr::model::{BodyId, CstPatch};
use calibr::view::SceneBody;
#[cfg(not(target_arch = "wasm32"))]
use calibr_axp::{AssistantHarness, CalibrAxpHost};
use serde::{Deserialize, Serialize};

use crate::settings::{MIN_CONTEXT_WINDOW_TOKENS, PopupGeometry, UserSettings};

/// Active tab inside the built-in AI-native Assistant popup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CopilotTab {
    /// Interactive prompt with `@mention` context chips and BYOK/AXP execution.
    #[default]
    Chat,
    /// One-click deterministic engineering workflow playbooks.
    Playbooks,
    /// Multi-profile BYOK provider setup, masked API key storage, and connection test.
    Settings,
}

/// One collapsible tool-call execution pill attached to an Assistant turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolTraceEntry {
    /// Tool label (for example `read_state` or `run_tool:calibr.review.dfm`).
    pub tool: String,
    /// Compact argument preview string.
    pub detail: String,
    /// Whether tool execution has finished.
    pub done: bool,
    /// Whether tool execution succeeded without error.
    pub ok: bool,
    /// Wall-clock duration in milliseconds when finished.
    pub elapsed_ms: u64,
    /// Compact result summary string.
    pub summary: String,
    /// Whether the collapsible detail drawer is expanded in the UI.
    #[serde(default)]
    pub expanded: bool,
}

/// One message entry in the Assistant conversation transcript.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopilotMessage {
    /// `true` for user prompts, `false` for Assistant responses and diagnostics.
    pub is_user: bool,
    /// Message text content.
    pub text: String,
    /// Collapsible tool-call traces executed during this turn.
    #[serde(default)]
    pub tool_traces: Vec<ToolTraceEntry>,
    /// Whether the collapsible activity step list is expanded in the UI.
    #[serde(default)]
    pub traces_expanded: bool,
    /// Total wall-clock duration of this turn in milliseconds (LLM + tools), when known.
    #[serde(default)]
    pub turn_elapsed_ms: Option<u64>,
}

/// Before/after CAD + FP64 FEA metric comparison attached to a staged optimization review card.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CopilotFeaComparison {
    /// Baseline CAD + FP64 FEA snapshot before applying the proposed edit.
    pub before: FeaMetricSnapshot,
    /// Post-optimization CAD + FP64 FEA snapshot achieved by the proposed edit.
    pub after: FeaMetricSnapshot,
    /// Candidate evaluation iterations executed by the closed-loop optimizer.
    pub iterations: usize,
    /// Whether all active optimization constraints were satisfied.
    pub converged: bool,
    /// Concise summary of the enforced goal constraints (for example `"Min FOS >= 2.50"`).
    pub goal_summary: String,
}

/// Staged `dry_run` CST patch previewed as a 3D ghost diff awaiting Approve or Discard.
#[derive(Debug, Clone, PartialEq)]
pub struct CopilotPendingPatch {
    /// Short action title displayed in the approval card.
    pub title: String,
    /// Human-readable summary of proposed changes.
    pub summary: String,
    /// Atomic CST patch to commit on Approve.
    pub patch: CstPatch,
    /// Signed volume delta in `mm^3` computed by `preview_patch_diff`.
    pub volume_delta_mm3: f64,
    /// Signed mass delta in grams (`g`) computed by `preview_patch_diff`.
    pub mass_delta_g: f64,
    /// DFM impact summary string.
    pub dfm_delta: String,
    /// Structural safety factor impact summary string.
    pub sf_delta: String,
    /// Optional structured before/after FP64 FEA comparison rendered in the review card.
    pub fea_comparison: Option<CopilotFeaComparison>,
    /// Document revision when this preview was staged.
    pub doc_revision: u64,
    /// Content hash hex of `CstDocument` when this preview was staged.
    pub expected_doc_hash: String,
    /// `true` when the document mutated after preview staging, requiring Re-preview or Discard.
    pub revision_conflict: bool,
}

/// Live status of the asynchronous `Test Connection` probe on the Settings tab.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ConnectionStatus {
    /// No probe has run for the current profile edits.
    #[default]
    Idle,
    /// Probe is currently running on the background Tokio runtime.
    Testing,
    /// Probe succeeded with HTTP status code, latency, and summary message.
    Connected {
        /// HTTP status code returned by the endpoint (for example `200`).
        status_code: u16,
        /// Round-trip latency in milliseconds.
        latency_ms: u64,
        /// Human-readable status summary.
        message: String,
    },
    /// Probe failed with an exact diagnostic error message.
    Failed(String),
}

/// Deterministic built-in engineering playbooks exposed in the Copilot Library tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CopilotPlaybookKind {
    /// Audit drawing annotations, hole callouts, and title block completeness.
    PreReleaseDrawingReview,
    /// Analyze active sketch DOF, conflicts, and rebuild root causes with repair preview.
    SketchAndRebuildTutor,
    /// Run live DFM lint and stage an automated geometry fix preview.
    DfmCheckAndFix,
    /// Run live FEA and stage a wall/thickness reinforcement patch when SF < 2.0.
    RunFeaAndReinforce,
    /// Repair, smooth, and analytically convert an imported scan mesh to STEP/IGES B-Rep.
    CleanScanStlToBrep,
    /// Knit open surface shells or thicken into a watertight solid.
    KnitSurfaceToSolid,
    /// Auto-orient part onto the Z=0 print bed and export multi-body 3MF.
    SendTo3dPrinter,
    /// Audit B-Rep manifoldness, naming hygiene, and DFM readiness via `CalibrAxpHost`.
    HygieneAudit,
    /// Analyze two-half mold draft, undercuts, and parting-line loops via `calibr.review.tooling`.
    ToolingReview,
}

impl CopilotPlaybookKind {
    /// All 9 deterministic Copilot playbooks in canonical Library order.
    pub const ALL: [Self; 9] = [
        Self::PreReleaseDrawingReview,
        Self::SketchAndRebuildTutor,
        Self::HygieneAudit,
        Self::ToolingReview,
        Self::DfmCheckAndFix,
        Self::RunFeaAndReinforce,
        Self::CleanScanStlToBrep,
        Self::KnitSurfaceToSolid,
        Self::SendTo3dPrinter,
    ];

    /// Human-readable playbook title.
    #[must_use]
    pub const fn title(self) -> &'static str {
        match self {
            Self::PreReleaseDrawingReview => "Pre-Release Drawing Review",
            Self::SketchAndRebuildTutor => "Sketch & Rebuild Tutor",
            Self::HygieneAudit => "Hygiene Audit",
            Self::ToolingReview => "Tooling Review",
            Self::DfmCheckAndFix => "DFM Check & Fix",
            Self::RunFeaAndReinforce => "Run FEA & Reinforce",
            Self::CleanScanStlToBrep => "Clean Scan STL → STEP/IGES",
            Self::KnitSurfaceToSolid => "Knit Surface to Solid",
            Self::SendTo3dPrinter => "Send to 3D Printer (3MF)",
        }
    }

    /// Concise playbook subtitle describing its deterministic action.
    #[must_use]
    pub const fn subtitle(self) -> &'static str {
        match self {
            Self::PreReleaseDrawingReview => "Dangling annotations, holes, title block",
            Self::SketchAndRebuildTutor => "DOF/conflicts + rebuild root cause",
            Self::HygieneAudit => "AXP manifold, naming & DFM hygiene audit",
            Self::ToolingReview => "AXP mold draft, undercuts & parting line",
            Self::DfmCheckAndFix => "Wall/draft lint + ghost-diff fix",
            Self::RunFeaAndReinforce => "Von Mises solve + reinforce preview",
            Self::CleanScanStlToBrep => "Repair, smooth, analytic B-Rep fit",
            Self::KnitSurfaceToSolid => "Sew open shells or thicken solid",
            Self::SendTo3dPrinter => "Auto bed-face drop + multi-body 3MF",
        }
    }
}

/// Persistent in-process AXP host and stateful [`AssistantHarness`] held across Assistant turns.
#[cfg(not(target_arch = "wasm32"))]
pub struct PersistentAssistantRuntime {
    /// Shared in-process AXP host owning the authoritative CAD session engine.
    pub host: std::sync::Arc<CalibrAxpHost>,
    /// Active AXP session identifier opened on `host`.
    pub session_id: SessionId,
    /// Stateful blackboard, specialist worker, compaction, and `rkyv` persistence harness.
    pub harness: AssistantHarness,
    /// On-disk `rkyv` session archive path (`~/.config/calibr/sessions/default.rkyv`).
    pub session_path: PathBuf,
    /// Workspace root directory currently configured on `host`.
    pub workspace_root: PathBuf,
    /// Canonical `.calibr` CST source text last synchronized with `StudioState`.
    pub last_synced_cst: String,
}

#[cfg(not(target_arch = "wasm32"))]
impl std::fmt::Debug for PersistentAssistantRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PersistentAssistantRuntime")
            .field("session_id", &self.session_id)
            .field("session_path", &self.session_path)
            .field("workspace_root", &self.workspace_root)
            .field("turns", &self.harness.turns.len())
            .finish()
    }
}

/// Formats a token count into a compact human-readable label (for example `4.2k`, `32k`, `512`).
#[must_use]
pub fn format_token_count(tokens: usize) -> String {
    if tokens >= 1_000_000 {
        let m = (tokens as f64) / 1_000_000.0;
        return format!("{m:.1}M");
    }
    if tokens < 1_000 {
        return tokens.to_string();
    }
    let k = (tokens as f64) / 1_000.0;
    if tokens.is_multiple_of(1_000) || (k - k.round()).abs() < 0.05 {
        format!("{:.0}k", k.round())
    } else {
        format!("{k:.1}k")
    }
}

/// Shutdown handle for a detached loopback AXP server spawned by the Assistant.
///
/// Dropping the last [`std::sync::Arc`] reference triggers graceful `oneshot` shutdown.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub struct DetachedAxpServerHandle {
    shutdown_tx: std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl DetachedAxpServerHandle {
    /// Wraps a `oneshot::Sender<()>` shutdown trigger.
    #[must_use]
    pub fn new(shutdown_tx: tokio::sync::oneshot::Sender<()>) -> Self {
        Self {
            shutdown_tx: std::sync::Mutex::new(Some(shutdown_tx)),
        }
    }

    /// Signals graceful shutdown to the detached loopback server if not already sent.
    pub fn shutdown(&self) {
        if let Ok(mut guard) = self.shutdown_tx.lock()
            && let Some(tx) = guard.take()
        {
            let _ = tx.send(());
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for DetachedAxpServerHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Complete state of the floating / detachable AI-native Assistant panel.
#[derive(Debug, Clone)]
pub struct CopilotState {
    /// Whether the floating Assistant popup is currently visible in-app.
    pub open: bool,
    /// Active Assistant tab (`Chat`, `Playbooks`, or `Settings`).
    pub active_tab: CopilotTab,
    /// Current draft prompt text inside the Assistant input box.
    pub prompt_input: String,
    /// Ordered conversation and diagnostic messages.
    pub messages: Vec<CopilotMessage>,
    /// Optional staged `dry_run` patch preview awaiting user Approve or Discard.
    pub pending_patch: Option<CopilotPendingPatch>,
    /// Temporary ghost-diff preview bodies rendered over the scene while a `dry_run` patch is staged.
    pub preview_ghost_bodies: BTreeMap<BodyId, SceneBody>,
    /// Floating popup position and dimensions (`x, y, width, height, open`).
    pub popup: PopupGeometry,
    /// Whether the Assistant is currently detached into a separate native OS window.
    pub detached: bool,
    /// Loopback AXP endpoint URL when detached (`http://127.0.0.1:<port>`).
    pub detached_endpoint: Option<String>,
    /// Graceful shutdown handle for the detached loopback AXP server, if running.
    #[cfg(not(target_arch = "wasm32"))]
    pub detached_server_handle: Option<std::sync::Arc<DetachedAxpServerHandle>>,
    /// Whether an asynchronous BYOK LLM turn is currently running.
    pub is_running: bool,
    /// Whether an asynchronous manual context compaction is currently running.
    pub is_compacting: bool,
    /// Live tool-call trace pills emitted during an in-flight turn.
    pub active_tool_traces: Vec<ToolTraceEntry>,
    /// Whether the `@mention` picker popover above the input bar is open.
    pub mention_picker_open: bool,
    /// Submitted prompt history for `Up`/`Down` recall.
    pub prompt_history: Vec<String>,
    /// Current index into `prompt_history` while recalling (`None` = live draft).
    pub prompt_history_idx: Option<usize>,
    /// Preserved unsent draft saved when starting `Up` history recall.
    pub unsent_draft: String,
    /// Persisted user settings, provider profiles, and popup geometry.
    pub settings: UserSettings,
    /// Whether the user is actively entering a replacement API key in the Settings tab.
    pub api_key_editing: bool,
    /// Temporary draft text while replacing the API key.
    pub api_key_draft: String,
    /// Draft string for the Settings `Context Limit (tokens)` numeric input.
    pub context_limit_draft: String,
    /// Asynchronous `Test Connection` status displayed in the Settings tab.
    pub connection_status: ConnectionStatus,
    /// Inline feedback banner `(is_error, message)` in the Settings tab.
    pub settings_feedback: Option<(bool, String)>,
    /// Clickable `@mention` chips attached to the active chat context via sidebar drag or `@` click.
    pub attached_mentions: Vec<String>,
    /// Current estimated or provider-reported context tokens used in the active thread.
    pub context_used_tokens: usize,
    /// Configured context window limit in tokens for the active provider profile.
    pub context_limit_tokens: usize,
    /// Current context window utilization percentage (`0..=100`).
    pub context_percent: u8,
    /// Total number of context compactions completed in the active thread.
    pub compacted_count: u32,
    /// Subtle status note displayed after automatic or manual context compaction.
    pub context_note: Option<String>,
    /// Current plain-language live status label while an Assistant turn is running.
    pub live_status_label: Option<String>,
    /// Wall-clock start timestamp of the active Assistant turn (runtime-only).
    pub turn_started_at: Option<std::time::Instant>,
}

impl Default for CopilotState {
    fn default() -> Self {
        let settings = UserSettings::default();
        let limit = settings
            .profiles
            .get(&settings.active_profile_id)
            .map_or(MIN_CONTEXT_WINDOW_TOKENS, |p| {
                p.context_window_tokens.max(MIN_CONTEXT_WINDOW_TOKENS)
            });
        Self {
            open: false,
            active_tab: CopilotTab::Chat,
            prompt_input: String::new(),
            messages: Vec::new(),
            pending_patch: None,
            preview_ghost_bodies: BTreeMap::new(),
            popup: PopupGeometry::default(),
            detached: false,
            detached_endpoint: None,
            #[cfg(not(target_arch = "wasm32"))]
            detached_server_handle: None,
            is_running: false,
            is_compacting: false,
            active_tool_traces: Vec::new(),
            mention_picker_open: false,
            prompt_history: Vec::new(),
            prompt_history_idx: None,
            unsent_draft: String::new(),
            settings,
            api_key_editing: false,
            api_key_draft: String::new(),
            context_limit_draft: String::new(),
            connection_status: ConnectionStatus::Idle,
            settings_feedback: None,
            attached_mentions: Vec::new(),
            context_used_tokens: 0,
            context_limit_tokens: limit,
            context_percent: 0,
            compacted_count: 0,
            context_note: None,
            live_status_label: None,
            turn_started_at: None,
        }
    }
}

impl CopilotState {
    /// Formats the compact live context meter label (for example `"4.2k / 32k · 13%"`).
    #[must_use]
    pub fn context_meter_label(&self) -> String {
        format!(
            "{} / {} · {}%",
            format_token_count(self.context_used_tokens),
            format_token_count(self.context_limit_tokens.max(MIN_CONTEXT_WINDOW_TOKENS)),
            self.context_percent,
        )
    }

    /// Formats the ultra-compact composer token meter (for example `"1.2k / 32k"`).
    #[must_use]
    pub fn context_meter_compact(&self) -> String {
        format!(
            "{} / {}",
            format_token_count(self.context_used_tokens),
            format_token_count(self.context_limit_tokens.max(MIN_CONTEXT_WINDOW_TOKENS)),
        )
    }

    /// Updates live context window utilization metrics and clamps `context_percent` to `0..=100`.
    pub fn update_context_budget(
        &mut self,
        used_tokens: usize,
        limit_tokens: usize,
        compacted_count: u32,
    ) {
        let limit = limit_tokens.max(MIN_CONTEXT_WINDOW_TOKENS);
        let pct = used_tokens.saturating_mul(100) / limit;
        self.context_used_tokens = used_tokens;
        self.context_limit_tokens = limit;
        self.context_percent = u8::try_from(pct.min(100)).unwrap_or(100);
        self.compacted_count = compacted_count;
    }

    /// Synchronizes `context_limit_tokens` and `context_percent` from the active settings profile.
    pub fn sync_context_limit_from_settings(&mut self) {
        let limit = self
            .settings
            .profiles
            .get(&self.settings.active_profile_id)
            .map_or(MIN_CONTEXT_WINDOW_TOKENS, |p| {
                p.context_window_tokens.max(MIN_CONTEXT_WINDOW_TOKENS)
            });
        self.update_context_budget(self.context_used_tokens, limit, self.compacted_count);
    }
}
