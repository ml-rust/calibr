//! Thread-safe authoritative CAD session engine with optimistic revision checking,
//! dry-run patch previews, single-transaction commits, undo/redo history, and live
//! AXP `HostStateStore` snapshot publishing.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use axp_core::{CancellationToken, HostStateStore, JobEmitter};
use cadr::brep::{BrepModel, Curve2d, EdgeId, LoopId, ShellId, SolidId, TessellationLod, VertexId};
use calibr::ai::{
    CadHygieneReport, HeadlessViewportHost, ModelDiff, ViewportHost, diff_evaluations,
};
use calibr::draw::DrawingSheet;
use calibr::features::{
    EvaluatorConfig, FeatureOp, PartEvaluation, ProfileHoleSpec, ProfileSource, evaluate_document,
    parse_feature_op,
};
use calibr::io::{IoMesh, ThreeMfConfig, export_3mf, export_obj, export_stl_binary};
use calibr::model::{
    BodyId, ConfigId, ContentHash, CstDocument, CstPatch, FamilyTable, FeatureDecl, FeatureId,
    PatchOp,
};
use calibr::sim::{
    DirichletBc, ElementOrder, IsotropicMaterial, NodalLoad, generate_tet_mesh_from_solid,
    solve_tet_static,
};
use calibr::sketch::Sketch2d;
use calibr::step::{
    StepBody, StepBodyKind, StepError, StepExportConfig, StepPlacement, export_solid_step,
    export_step,
};
use numr::dtype::DType;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::controller::LiveStudioController;
use crate::error::CalibrAxpError;
use crate::review::{
    DrawingReviewReport, ToolingReviewReport, TutorDiagnosisReport, audit_hygiene, diagnose_model,
    review_drawing, review_mold_tooling,
};
use crate::state_provider::{
    CadEngineStateProvider, DOC_MUTATION_URIS, ENGINE_STATE_PROVIDER_ID, RESET_MUTATION_URIS,
    UriRevisions,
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
/// State URI for full document feature tree, parameter table, active summary, and undo/redo depth.
pub const STATE_URI_DOCUMENT_HISTORY: &str = "state://document/history";
/// State URI for bounded deterministic CAD file listing inside the session workspace.
pub const STATE_URI_WORKSPACE_FILES: &str = "state://workspace/files";
/// State URI for the live canonical `.calibr` CST document source text.
pub const STATE_URI_DOCUMENT_CST: &str = "state://document/cst";
/// State URI for live B-Rep topology summary (bodies, faces, edges, geometric signatures, and PTN tags).
pub const STATE_URI_MODEL_TOPOLOGY: &str = "state://model/topology";
/// State URI for live FEA simulation study setup, multi-item supports/loads, mesh controls, and solver results.
pub const STATE_URI_SIM_STUDY: &str = "state://studio/sim_study";

/// Default maximum number of undo entries retained in [`CommandHistory`].
pub const DEFAULT_UNDO_CAPACITY: usize = 128;
/// Default maximum total byte budget for full-document CST snapshots retained in memory (64 MiB).
pub const DEFAULT_DOC_SNAPSHOT_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Maximum number of workspace file entries exposed in `state://workspace/files` and `calibr.fs.list_files`.
pub(crate) const MAX_WORKSPACE_FILES: usize = 200;

/// Supported CAD and project file extensions for workspace discovery.
pub(crate) const CAD_FILE_EXTENSIONS: &[&str] = &[
    "calibr", "step", "stp", "fcstd", "3dm", "f3d", "f3z", "stl", "obj", "3mf",
];

/// Verified metadata returned by [`CadSessionEngine::export_file`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportSummary {
    /// Serialized output size in bytes.
    pub byte_len: usize,
    /// Unit system encoded in the exported file (`"mm"`).
    pub units: String,
    /// Number of solid bodies included in the export.
    pub body_count: usize,
    /// Total exported triangle count for tessellated formats (`stl`, `obj`, `3mf`).
    pub triangle_count: Option<usize>,
    /// Axis-aligned bounding-box dimensions `[dx, dy, dz]` in millimeters for tessellated exports.
    pub bbox_mm: Option<[f64; 3]>,
    /// Tessellation level used (`"fine"` for mesh formats, `"exact_brep"` for STEP).
    pub lod: String,
    /// Whether all exported solid bodies passed B-Rep manifold/watertight validation.
    pub watertight: Option<bool>,
}

/// Active viewport or feature-tree selection snapshot.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectionSummary {
    /// Selected feature identifiers.
    pub feature_ids: Vec<u64>,
    /// Selected body identifiers.
    pub body_ids: Vec<u64>,
    /// Selected persistent topological entity labels.
    pub entity_labels: Vec<String>,
    /// Selected B-Rep faces as `[body_id, face_index]` pairs.
    #[serde(default)]
    pub faces: Vec<[u64; 2]>,
    /// Selected B-Rep edges as `[body_id, edge_index]` pairs.
    #[serde(default)]
    pub edges: Vec<[u64; 2]>,
}

fn default_profile_name() -> String {
    "MCAD".to_owned()
}

fn default_viewer_name() -> String {
    "3D Viewport".to_owned()
}

fn default_workspace_name() -> String {
    "Modeling".to_owned()
}

fn default_shading_name() -> String {
    "ShadedWithEdges".to_owned()
}

fn default_view_label() -> String {
    "Isometric".to_owned()
}

fn default_projection_name() -> String {
    "Perspective".to_owned()
}

const fn default_eye_mm() -> [f64; 3] {
    [120.0, -120.0, 100.0]
}

const fn default_up_vec() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}

fn parse_vec3_json(val: &Value, keys: &[&str]) -> Option<[f64; 3]> {
    for key in keys {
        if let Some(arr) = val.get(*key).and_then(Value::as_array)
            && arr.len() == 3
        {
            let x = arr[0].as_f64()?;
            let y = arr[1].as_f64()?;
            let z = arr[2].as_f64()?;
            if x.is_finite() && y.is_finite() && z.is_finite() {
                return Some([x, y, z]);
            }
        }
    }
    None
}

/// Live Studio viewport, workspace profile, viewer mode, and active UI state published to `state://viewport/camera`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActiveViewSnapshot {
    /// Active workspace profile (`"MCAD"`, `"Maker"`, `"Drafting 2D"`, `"Sim / CAM"`, `"Viz"`).
    #[serde(default = "default_profile_name")]
    pub profile: String,
    /// Active workbench tab (`"Modeling"`, `"Surface"`, `"Sketch"`, `"Assembly"`,
    /// `"Drawing"`, `"SheetMetal"`, `"Simulation"`, `"Inspect"`).
    #[serde(default = "default_workspace_name")]
    pub workspace: String,
    /// Active canvas/viewer type (`"3D Viewport"`, `"2D Sketch"`, `"2D Drawing Sheet"`,
    /// `"Sheet Metal Flat Pattern"`, `"Simulation Contours"`, `"Inspection View"`).
    #[serde(default = "default_viewer_name")]
    pub active_viewer: String,
    /// Active viewport shading mode (e.g. `"ShadedWithEdges"`, `"Shaded"`, `"Wireframe"`,
    /// `"XRay"`, `"Technical"`).
    #[serde(default = "default_shading_name")]
    pub shading: String,
    /// Canonical or inferred camera orientation label (`"Isometric"`, `"Front"`, `"Back"`,
    /// `"Left"`, `"Right"`, `"Top"`, `"Bottom"`, `"Custom"`).
    #[serde(default = "default_view_label")]
    pub view_label: String,
    /// Active camera projection mode (`"Perspective"` or `"Orthographic"`).
    #[serde(default = "default_projection_name")]
    pub projection: String,
    /// Active section cut plane description (e.g. `"YZ @ 0.0 mm"`), if enabled.
    #[serde(default)]
    pub section_plane: Option<String>,
    /// Assembly exploded view percentage (`0.0..=100.0`).
    #[serde(default)]
    pub exploded_pct: f32,
    /// Currently open contextual inspector panel name (e.g. `"ExplodedView"`), if any.
    #[serde(default)]
    pub open_panel: Option<String>,
    /// Remaining degrees of freedom of the active 2D sketch, if editing a sketch.
    #[serde(default)]
    pub active_sketch_dof: Option<usize>,
    /// Active simulation study name, if configured or open.
    #[serde(default)]
    pub active_sim_study: Option<String>,
    /// Active 2D drawing sheet name, if a drawing sheet is active.
    #[serde(default)]
    pub active_drawing_sheet: Option<String>,
    /// Camera eye position in world millimeters `[x, y, z]`.
    #[serde(default = "default_eye_mm")]
    pub eye_mm: [f64; 3],
    /// Camera look-at target position in world millimeters `[x, y, z]`.
    #[serde(default)]
    pub target_mm: [f64; 3],
    /// Camera up unit vector `[x, y, z]`.
    #[serde(default = "default_up_vec")]
    pub up: [f64; 3],
}

impl Default for ActiveViewSnapshot {
    fn default() -> Self {
        Self {
            profile: default_profile_name(),
            workspace: default_workspace_name(),
            active_viewer: default_viewer_name(),
            shading: default_shading_name(),
            view_label: default_view_label(),
            projection: default_projection_name(),
            section_plane: None,
            exploded_pct: 0.0,
            open_panel: None,
            active_sketch_dof: None,
            active_sim_study: None,
            active_drawing_sheet: None,
            eye_mm: default_eye_mm(),
            target_mm: [0.0, 0.0, 0.0],
            up: default_up_vec(),
        }
    }
}

impl ActiveViewSnapshot {
    /// Builds an [`ActiveViewSnapshot`] initialized from a [`ViewportHost::camera_snapshot`] JSON object.
    #[must_use]
    pub fn from_viewport_json(val: &Value) -> Self {
        let mut snap = Self::default();
        if let Some(eye) = parse_vec3_json(val, &["eye_mm", "eye"]) {
            snap.eye_mm = eye;
        }
        if let Some(target) = parse_vec3_json(val, &["target_mm", "target"]) {
            snap.target_mm = target;
        }
        if let Some(up) = parse_vec3_json(val, &["up"]) {
            snap.up = up;
        }
        snap
    }
}

/// Queued camera adjustment emitted by `calibr.view.camera` for the UI host to execute.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraCommand {
    /// Optional standard view preset (`"iso"`, `"front"`, `"back"`, `"left"`, `"right"`,
    /// `"top"`, `"bottom"`, `"fit"`).
    #[serde(default)]
    pub preset: Option<String>,
    /// Optional relative horizontal orbit angle in degrees.
    #[serde(default)]
    pub orbit_yaw_deg: Option<f64>,
    /// Optional relative vertical orbit angle in degrees.
    #[serde(default)]
    pub orbit_pitch_deg: Option<f64>,
    /// Optional zoom multiplier (`> 1.0` zooms in, `< 1.0` zooms out, clamped to `0.2..=5.0`).
    #[serde(default)]
    pub zoom_factor: Option<f64>,
    /// Optional target body identifier to frame/focus in the viewport.
    #[serde(default)]
    pub focus_body_id: Option<u64>,
    /// Optional short explanation of why the camera was adjusted.
    #[serde(default)]
    pub reason: Option<String>,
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

/// Deterministic bounded linear undo/redo stack owned by [`CadSessionEngine`].
#[derive(Debug, Clone)]
pub struct CommandHistory {
    pub(crate) undo_stack: VecDeque<HistoryEntry>,
    pub(crate) redo_stack: Vec<HistoryEntry>,
    pub(crate) max_undo_entries: usize,
}

impl Default for CommandHistory {
    fn default() -> Self {
        Self {
            undo_stack: VecDeque::new(),
            redo_stack: Vec::new(),
            max_undo_entries: DEFAULT_UNDO_CAPACITY,
        }
    }
}

impl CommandHistory {
    /// Creates an empty command history with [`DEFAULT_UNDO_CAPACITY`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a committed entry on the undo stack, clears redo history, and enforces `max_undo_entries`.
    pub fn push(&mut self, entry: HistoryEntry) {
        self.redo_stack.clear();
        self.undo_stack.push_back(entry);
        let cap = self.max_undo_entries.max(1);
        while self.undo_stack.len() > cap {
            self.undo_stack.pop_front();
        }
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

/// Coalesced live Studio state payload consumed by [`CadSessionEngine::sync_from_live_state`].
#[derive(Debug, Clone)]
pub struct LiveEngineSync {
    /// Live authoritative CST document.
    pub doc: CstDocument,
    /// Pre-evaluated 3D B-Rep state shared via `Arc`, if available.
    pub evaluation: Option<Arc<PartEvaluation>>,
    /// Live 2D sketches keyed deterministically by name.
    pub sketches: BTreeMap<String, Sketch2d>,
    /// Active 2D manufacturing drawing sheet, if any.
    pub drawing_sheet: Option<DrawingSheet>,
    /// Active viewport camera, workspace, shading, and UI state snapshot.
    pub active_view: ActiveViewSnapshot,
    /// Active viewport or feature-tree selection summary.
    pub selection_summary: SelectionSummary,
    /// Live Studio undo stack depth.
    pub undo_depth: usize,
    /// Live Studio redo stack depth.
    pub redo_depth: usize,
    /// Canonical BLAKE3 content hash of `doc`.
    pub doc_hash: ContentHash,
    /// Monotonic live evaluation/geometry revision stamp.
    pub eval_revision: u64,
    /// Monotonic live scene/viewport revision stamp.
    pub scene_revision: u64,
    /// Optional serialized live FEA simulation study snapshot for `state://studio/sim_study`.
    pub sim_study: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LiveSyncStamp {
    doc_hash: ContentHash,
    eval_digest: Option<ContentHash>,
    eval_revision: u64,
    scene_revision: u64,
    undo_depth: usize,
    redo_depth: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct StoredMate {
    pub(crate) part_a: String,
    pub(crate) part_b: String,
    pub(crate) mate_kind: String,
    pub(crate) offset_mm: f64,
}

pub(crate) struct SessionInner {
    pub(crate) doc: CstDocument,
    pub(crate) sketches: BTreeMap<String, Sketch2d>,
    pub(crate) evaluation: Option<Arc<PartEvaluation>>,
    pub(crate) history: CommandHistory,
    pub(crate) revision: u64,
    pub(crate) drawing_sheet: Option<DrawingSheet>,
    pub(crate) selection_summary: SelectionSummary,
    pub(crate) active_view: ActiveViewSnapshot,
    pub(crate) solver_status: SolverStatus,
    pub(crate) viewport: Arc<dyn ViewportHost>,
    pub(crate) config: EvaluatorConfig,
    pub(crate) active_config: Option<ConfigId>,
    pub(crate) next_undo_seq: u64,
    pub(crate) workspace_root: Option<PathBuf>,
    pub(crate) body_materials: BTreeMap<u64, String>,
    pub(crate) assembly_mates: Vec<StoredMate>,
    pub(crate) doc_snapshots: BTreeMap<String, (CstDocument, usize)>,
    pub(crate) doc_snapshot_total_bytes: usize,
    pub(crate) max_snapshot_bytes: usize,
    pub(crate) uri_revs: UriRevisions,
    pub(crate) live_undo_depth: Option<usize>,
    pub(crate) live_redo_depth: Option<usize>,
    pub(crate) last_live_sync_stamp: Option<LiveSyncStamp>,
    pub(crate) sim_study: Option<Value>,
}

impl SessionInner {
    pub(crate) fn effective_undo_depth(&self) -> usize {
        self.live_undo_depth
            .unwrap_or_else(|| self.history.undo_len())
    }

    pub(crate) fn effective_redo_depth(&self) -> usize {
        self.live_redo_depth
            .unwrap_or_else(|| self.history.redo_len())
    }

    pub(crate) fn insert_doc_snapshot(&mut self, token: String, doc: CstDocument) {
        let bytes = doc.to_canonical_text().len();
        if let Some((_, prev_bytes)) = self.doc_snapshots.insert(token, (doc, bytes)) {
            self.doc_snapshot_total_bytes =
                self.doc_snapshot_total_bytes.saturating_sub(prev_bytes);
        }
        self.doc_snapshot_total_bytes = self.doc_snapshot_total_bytes.saturating_add(bytes);
    }

    pub(crate) fn remove_doc_snapshot(&mut self, token: &str) {
        if let Some((_, bytes)) = self.doc_snapshots.remove(token) {
            self.doc_snapshot_total_bytes = self.doc_snapshot_total_bytes.saturating_sub(bytes);
        }
    }

    pub(crate) fn enforce_snapshot_budget(&mut self) {
        if self.doc_snapshot_total_bytes <= self.max_snapshot_bytes || self.doc_snapshots.len() <= 1
        {
            return;
        }
        let mut undo_tokens: Vec<String> = self
            .history
            .undo_stack
            .iter()
            .map(|e| e.undo_token.clone())
            .collect();
        for token in undo_tokens.drain(..) {
            if self.doc_snapshot_total_bytes <= self.max_snapshot_bytes
                || self.doc_snapshots.len() <= 1
            {
                break;
            }
            self.remove_doc_snapshot(&token);
        }
        if self.doc_snapshot_total_bytes > self.max_snapshot_bytes && self.doc_snapshots.len() > 1 {
            let redo_tokens: Vec<String> = self
                .history
                .redo_stack
                .iter()
                .map(|e| e.undo_token.clone())
                .collect();
            for token in redo_tokens {
                if self.doc_snapshot_total_bytes <= self.max_snapshot_bytes
                    || self.doc_snapshots.len() <= 1
                {
                    break;
                }
                self.remove_doc_snapshot(&token);
            }
        }
    }

    pub(crate) fn push_history_entry(
        &mut self,
        entry: HistoryEntry,
        snapshot_doc: Option<CstDocument>,
    ) {
        let redo_entries = std::mem::take(&mut self.history.redo_stack);
        for redo in redo_entries {
            self.remove_doc_snapshot(&redo.undo_token);
        }
        if let Some(doc) = snapshot_doc {
            self.insert_doc_snapshot(entry.undo_token.clone(), doc);
        }
        self.history.undo_stack.push_back(entry);
        let cap = self.history.max_undo_entries.max(1);
        while self.history.undo_stack.len() > cap {
            if let Some(evicted) = self.history.undo_stack.pop_front() {
                self.remove_doc_snapshot(&evicted.undo_token);
            }
        }
        self.enforce_snapshot_budget();
    }
}

/// Thread-safe authoritative CAD session engine backing in-process AXP capabilities.
///
/// State locks use `std::sync::RwLock` and are never held across `.await` points,
/// `spawn_blocking`, or `HostStateStore::notify_changed` calls; heavy B-Rep, DFM, FEA,
/// and interchange work runs inside `tokio::task::spawn_blocking`.
#[derive(Clone)]
pub struct CadSessionEngine {
    pub(crate) inner: Arc<RwLock<SessionInner>>,
    pub(crate) camera_commands: Arc<std::sync::Mutex<Vec<CameraCommand>>>,
    pub(crate) live_controller: Arc<std::sync::Mutex<Option<LiveStudioController>>>,
    pub(crate) state_store: HostStateStore,
}

impl CadSessionEngine {
    pub(crate) fn read_inner(&self) -> RwLockReadGuard<'_, SessionInner> {
        self.inner.read().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn write_inner(&self) -> RwLockWriteGuard<'_, SessionInner> {
        self.inner.write().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn notify_uris(&self, changes: &[(&'static str, &'static str, u64)]) {
        for &(uri, content_type, rev) in changes {
            self.state_store.notify_changed(uri, content_type, rev);
        }
    }

    /// Creates a new session engine for `doc`, evaluates its initial 3D state, and registers
    /// the lazy `CadEngineStateProvider` on `state_store`.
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
                (Some(Arc::new(eval)), status)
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

        let viewport_host: Arc<dyn ViewportHost> =
            viewport.unwrap_or_else(|| Arc::new(HeadlessViewportHost));
        let active_view = ActiveViewSnapshot::from_viewport_json(&viewport_host.camera_snapshot());

        let inner = Arc::new(RwLock::new(SessionInner {
            doc,
            sketches,
            evaluation,
            history: CommandHistory::new(),
            revision: 0,
            drawing_sheet: None,
            selection_summary: SelectionSummary::default(),
            active_view,
            solver_status,
            viewport: viewport_host,
            config,
            active_config: None,
            next_undo_seq: 1,
            workspace_root: None,
            body_materials: BTreeMap::new(),
            assembly_mates: Vec::new(),
            doc_snapshots: BTreeMap::new(),
            doc_snapshot_total_bytes: 0,
            max_snapshot_bytes: DEFAULT_DOC_SNAPSHOT_MAX_BYTES,
            uri_revs: UriRevisions::default(),
            live_undo_depth: None,
            live_redo_depth: None,
            last_live_sync_stamp: None,
            sim_study: None,
        }));

        state_store.register_provider(
            ENGINE_STATE_PROVIDER_ID,
            Arc::new(CadEngineStateProvider::new(Arc::downgrade(&inner))),
        );

        Ok(Self {
            inner,
            camera_commands: Arc::new(std::sync::Mutex::new(Vec::new())),
            live_controller: Arc::new(std::sync::Mutex::new(None)),
            state_store,
        })
    }

    /// Creates a new session engine directly from pre-evaluated live Studio state without
    /// running any B-Rep evaluation during construction.
    pub fn from_live_state(
        doc: CstDocument,
        evaluation: Option<Arc<PartEvaluation>>,
        state_store: HostStateStore,
        viewport: Option<Arc<dyn ViewportHost>>,
    ) -> Self {
        let config = EvaluatorConfig::default();
        let sketches = extract_inline_sketches(&doc, None);
        let solver_status = match &evaluation {
            Some(eval) => SolverStatus {
                rebuild_ok: true,
                last_error: None,
                body_count: eval.bodies.len(),
                last_fea: None,
            },
            None => SolverStatus::default(),
        };

        let viewport_host: Arc<dyn ViewportHost> =
            viewport.unwrap_or_else(|| Arc::new(HeadlessViewportHost));
        let active_view = ActiveViewSnapshot::from_viewport_json(&viewport_host.camera_snapshot());

        let inner = Arc::new(RwLock::new(SessionInner {
            doc,
            sketches,
            evaluation,
            history: CommandHistory::new(),
            revision: 0,
            drawing_sheet: None,
            selection_summary: SelectionSummary::default(),
            active_view,
            solver_status,
            viewport: viewport_host,
            config,
            active_config: None,
            next_undo_seq: 1,
            workspace_root: None,
            body_materials: BTreeMap::new(),
            assembly_mates: Vec::new(),
            doc_snapshots: BTreeMap::new(),
            doc_snapshot_total_bytes: 0,
            max_snapshot_bytes: DEFAULT_DOC_SNAPSHOT_MAX_BYTES,
            uri_revs: UriRevisions::default(),
            live_undo_depth: None,
            live_redo_depth: None,
            last_live_sync_stamp: None,
            sim_study: None,
        }));

        state_store.register_provider(
            ENGINE_STATE_PROVIDER_ID,
            Arc::new(CadEngineStateProvider::new(Arc::downgrade(&inner))),
        );

        Self {
            inner,
            camera_commands: Arc::new(std::sync::Mutex::new(Vec::new())),
            live_controller: Arc::new(std::sync::Mutex::new(None)),
            state_store,
        }
    }

    /// Applies a stamp-gated live Studio state sync in O(1) when unchanged, updating only modified
    /// fields, bumping [`Self::revision`] only on model/evaluation/drawing changes, and notifying
    /// subscribers only for changed state URIs.
    pub fn sync_from_live_state(&self, sync: LiveEngineSync) -> bool {
        let new_eval_digest = sync.evaluation.as_ref().map(|e| e.digest);
        let new_stamp = LiveSyncStamp {
            doc_hash: sync.doc_hash,
            eval_digest: new_eval_digest,
            eval_revision: sync.eval_revision,
            scene_revision: sync.scene_revision,
            undo_depth: sync.undo_depth,
            redo_depth: sync.redo_depth,
        };

        let changes = {
            let mut guard = self.write_inner();
            if guard.last_live_sync_stamp.as_ref() == Some(&new_stamp) {
                return false;
            }

            let (doc_changed, eval_changed) = match &guard.last_live_sync_stamp {
                Some(prev) => (
                    prev.doc_hash != sync.doc_hash,
                    prev.eval_revision != sync.eval_revision || prev.eval_digest != new_eval_digest,
                ),
                None => (
                    guard.doc.content_hash() != sync.doc_hash,
                    guard.evaluation.as_ref().map(|e| e.digest) != new_eval_digest,
                ),
            };

            let sketches_changed = doc_changed || eval_changed || guard.sketches != sync.sketches;
            let drawing_changed =
                sync.drawing_sheet.is_some() && guard.drawing_sheet != sync.drawing_sheet;
            let view_changed = guard.active_view != sync.active_view;
            let selection_changed = guard.selection_summary != sync.selection_summary;
            let depth_changed = guard.live_undo_depth != Some(sync.undo_depth)
                || guard.live_redo_depth != Some(sync.redo_depth);
            let sim_study_changed = sync.sim_study.is_some() && guard.sim_study != sync.sim_study;

            if !doc_changed
                && !eval_changed
                && !sketches_changed
                && !drawing_changed
                && !view_changed
                && !selection_changed
                && !depth_changed
                && !sim_study_changed
            {
                guard.last_live_sync_stamp = Some(new_stamp);
                return false;
            }

            if doc_changed {
                guard.doc = sync.doc;
            }
            if eval_changed {
                if let Some(eval) = &sync.evaluation {
                    guard.solver_status.rebuild_ok = true;
                    guard.solver_status.last_error = None;
                    guard.solver_status.body_count = eval.bodies.len();
                } else {
                    guard.solver_status.body_count = 0;
                }
                guard.evaluation = sync.evaluation;
            }
            if sketches_changed {
                guard.sketches = sync.sketches;
            }
            if drawing_changed {
                guard.drawing_sheet = sync.drawing_sheet;
            }
            if view_changed {
                guard.active_view = sync.active_view;
            }
            if selection_changed {
                guard.selection_summary = sync.selection_summary;
            }
            if sim_study_changed {
                guard.sim_study = sync.sim_study;
            }
            guard.live_undo_depth = Some(sync.undo_depth);
            guard.live_redo_depth = Some(sync.redo_depth);
            guard.last_live_sync_stamp = Some(new_stamp);

            if doc_changed || eval_changed || drawing_changed {
                guard.revision = guard.revision.saturating_add(1);
            }

            let mut dirty = BTreeSet::new();
            if doc_changed {
                dirty.insert(STATE_URI_DOCUMENT_CST);
                dirty.insert(STATE_URI_FEATURES_TIMELINE);
                dirty.insert(STATE_URI_PROJECT_SUMMARY);
                dirty.insert(STATE_URI_DOCUMENT_HISTORY);
                dirty.insert(STATE_URI_SKETCH_DIAGNOSTICS);
                dirty.insert(STATE_URI_DRAWING_REVIEW);
                dirty.insert(STATE_URI_MODEL_TOPOLOGY);
            }
            if eval_changed {
                dirty.insert(STATE_URI_PROJECT_SUMMARY);
                dirty.insert(STATE_URI_SOLVER_STATUS);
                dirty.insert(STATE_URI_DOCUMENT_HISTORY);
                dirty.insert(STATE_URI_DRAWING_REVIEW);
                dirty.insert(STATE_URI_MODEL_TOPOLOGY);
            }
            if sketches_changed {
                dirty.insert(STATE_URI_SKETCH_DIAGNOSTICS);
            }
            if drawing_changed {
                dirty.insert(STATE_URI_DRAWING_REVIEW);
            }
            if view_changed {
                dirty.insert(STATE_URI_VIEWPORT_CAMERA);
            }
            if selection_changed {
                dirty.insert(STATE_URI_SELECTION_ACTIVE);
                dirty.insert(STATE_URI_DOCUMENT_HISTORY);
            }
            if depth_changed {
                dirty.insert(STATE_URI_PROJECT_SUMMARY);
                dirty.insert(STATE_URI_DOCUMENT_HISTORY);
            }
            if sim_study_changed {
                dirty.insert(STATE_URI_SIM_STUDY);
            }
            let uris: Vec<&str> = dirty.into_iter().collect();
            guard.uri_revs.bump_many(&uris)
        };

        self.notify_uris(&changes);
        true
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
        let guard = self.read_inner();
        guard.revision
    }

    /// Returns the current authoritative revision tag (`"rev-<n>"`).
    pub async fn revision_tag(&self) -> String {
        Self::format_revision(self.revision().await)
    }

    /// Returns a cloned copy of the active [`CstDocument`].
    pub async fn document(&self) -> CstDocument {
        let guard = self.read_inner();
        guard.doc.clone()
    }

    /// Returns the live canonical `.calibr` CST source text for the active document.
    pub async fn current_cst_source(&self) -> String {
        let doc = {
            let guard = self.read_inner();
            guard.doc.clone()
        };
        doc.to_canonical_text()
    }

    /// Attaches or replaces the active [`DrawingSheet`] and notifies `state://drawing/review`.
    pub async fn set_drawing_sheet(&self, sheet: Option<DrawingSheet>) {
        let changes = {
            let mut guard = self.write_inner();
            guard.drawing_sheet = sheet;
            guard.uri_revs.bump_many(&[STATE_URI_DRAWING_REVIEW])
        };
        self.notify_uris(&changes);
    }

    /// Inserts or updates a named 2D [`Sketch2d`] used for diagnostics and evaluation,
    /// then notifies `state://sketch/diagnostics`.
    pub async fn set_sketch(&self, name: impl Into<String>, sketch: Sketch2d) {
        let changes = {
            let mut guard = self.write_inner();
            guard.sketches.insert(name.into(), sketch);
            guard.uri_revs.bump_many(&[STATE_URI_SKETCH_DIAGNOSTICS])
        };
        self.notify_uris(&changes);
    }

    /// Updates the active selection summary and notifies selection/history URIs.
    pub async fn set_selection(&self, selection: SelectionSummary) {
        let changes = {
            let mut guard = self.write_inner();
            guard.selection_summary = selection;
            guard
                .uri_revs
                .bump_many(&[STATE_URI_SELECTION_ACTIVE, STATE_URI_DOCUMENT_HISTORY])
        };
        self.notify_uris(&changes);
    }

    /// Updates the active viewport/UI view snapshot and notifies `state://viewport/camera`.
    pub async fn set_active_view(&self, view: ActiveViewSnapshot) {
        let changes = {
            let mut guard = self.write_inner();
            guard.active_view = view;
            guard.uri_revs.bump_many(&[STATE_URI_VIEWPORT_CAMERA])
        };
        self.notify_uris(&changes);
    }

    /// Returns a cloned copy of the active viewport/UI view snapshot.
    pub async fn active_view(&self) -> ActiveViewSnapshot {
        let guard = self.read_inner();
        guard.active_view.clone()
    }

    /// Attaches or replaces the [`ViewportHost`] backing ray picking and screenshot capture.
    pub fn set_viewport(&self, viewport: Arc<dyn ViewportHost>) {
        let mut guard = self.write_inner();
        guard.viewport = viewport;
    }

    /// Attaches or detaches a [`LiveStudioController`] for live GUI action forwarding.
    pub fn set_live_controller(&self, controller: Option<LiveStudioController>) {
        let mut guard = self
            .live_controller
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = controller;
    }

    /// Returns a cloned handle to the attached [`LiveStudioController`], if any.
    #[must_use]
    pub fn live_controller(&self) -> Option<LiveStudioController> {
        let guard = self
            .live_controller
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.clone()
    }

    /// Drains and returns all queued [`CameraCommand`] items emitted by `calibr.view.camera`.
    pub fn drain_camera_commands(&self) -> Vec<CameraCommand> {
        let mut guard = self
            .camera_commands
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        std::mem::take(&mut *guard)
    }

    /// Validates and queues a [`CameraCommand`], updates `active_view.view_label` if applicable,
    /// and republishes `state://viewport/camera`.
    pub async fn apply_camera_command(
        &self,
        mut cmd: CameraCommand,
    ) -> Result<Value, CalibrAxpError> {
        let mut new_label: Option<&'static str> = None;
        if let Some(ref raw_preset) = cmd.preset {
            let norm = raw_preset.trim().to_ascii_lowercase();
            let label = match norm.as_str() {
                "iso" => Some("Isometric"),
                "front" => Some("Front"),
                "back" => Some("Back"),
                "left" => Some("Left"),
                "right" => Some("Right"),
                "top" => Some("Top"),
                "bottom" => Some("Bottom"),
                "fit" => None,
                other => {
                    return Err(CalibrAxpError::InvalidInput(format!(
                        "unsupported camera preset `{other}`; expected iso, front, back, left, right, top, bottom, or fit"
                    )));
                }
            };
            cmd.preset = Some(norm);
            new_label = label;
        }

        if let Some(yaw) = cmd.orbit_yaw_deg
            && !yaw.is_finite()
        {
            return Err(CalibrAxpError::InvalidInput(
                "orbit_yaw_deg must be finite".to_owned(),
            ));
        }
        if let Some(pitch) = cmd.orbit_pitch_deg
            && !pitch.is_finite()
        {
            return Err(CalibrAxpError::InvalidInput(
                "orbit_pitch_deg must be finite".to_owned(),
            ));
        }
        if let Some(zoom) = cmd.zoom_factor {
            if !zoom.is_finite() || zoom <= 0.0 {
                return Err(CalibrAxpError::InvalidInput(
                    "zoom_factor must be finite and positive".to_owned(),
                ));
            }
            cmd.zoom_factor = Some(zoom.clamp(0.2, 5.0));
        }
        if let Some(bid) = cmd.focus_body_id
            && bid == 0
        {
            return Err(CalibrAxpError::InvalidInput(
                "focus_body_id must be >= 1".to_owned(),
            ));
        }

        if cmd.preset.is_none()
            && cmd.orbit_yaw_deg.is_none()
            && cmd.orbit_pitch_deg.is_none()
            && cmd.zoom_factor.is_none()
            && cmd.focus_body_id.is_none()
        {
            return Err(CalibrAxpError::InvalidInput(
                "calibr.view.camera requires at least one of preset, orbit_yaw_deg, orbit_pitch_deg, zoom_factor, or focus_body_id".to_owned(),
            ));
        }

        {
            let mut q = self
                .camera_commands
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            q.push(cmd.clone());
        }

        let changes = {
            let mut guard = self.write_inner();
            if let Some(label) = new_label {
                guard.active_view.view_label = label.to_owned();
            } else if cmd.orbit_yaw_deg.is_some() || cmd.orbit_pitch_deg.is_some() {
                guard.active_view.view_label = "Custom".to_owned();
            }
            guard.uri_revs.bump_many(&[STATE_URI_VIEWPORT_CAMERA])
        };
        self.notify_uris(&changes);

        Ok(json!({
            "applied": true,
            "preset": cmd.preset,
            "orbit_yaw_deg": cmd.orbit_yaw_deg,
            "orbit_pitch_deg": cmd.orbit_pitch_deg,
            "zoom_factor": cmd.zoom_factor,
            "focus_body_id": cmd.focus_body_id,
            "reason": cmd.reason,
        }))
    }

    /// Sets the active workspace root used to populate `state://workspace/files` and
    /// notifies `state://workspace/files`.
    pub async fn set_workspace_root(&self, root: PathBuf) {
        let changes = {
            let mut guard = self.write_inner();
            guard.workspace_root = Some(root);
            guard.uri_revs.bump_many(&[STATE_URI_WORKSPACE_FILES])
        };
        self.notify_uris(&changes);
    }

    /// Evaluates `patch` non-destructively on a background blocking thread without mutating
    /// session state or bumping revision.
    pub async fn preview_patch(
        &self,
        patch: CstPatch,
        expected_revision: Option<u64>,
    ) -> Result<DryRunPreview, CalibrAxpError> {
        let (doc, old_eval, mut base_sketches, current_revision, active_config, config) = {
            let guard = self.read_inner();
            check_expected_revision(expected_revision, guard.revision)?;
            (
                guard.doc.clone(),
                guard.evaluation.clone(),
                guard.sketches.clone(),
                guard.revision,
                guard.active_config,
                guard.config,
            )
        };

        let diff = tokio::task::spawn_blocking(move || -> Result<ModelDiff, CalibrAxpError> {
            let mut staged = doc.clone();
            let _inverse = staged.apply_patch(&patch)?;
            let inline = extract_inline_sketches(&staged, active_config);
            for (k, v) in inline {
                base_sketches.insert(k, v);
            }
            let new_eval = evaluate_document(&staged, active_config, &base_sketches, &config)?;
            Ok(diff_evaluations(
                &doc,
                old_eval.as_deref(),
                &staged,
                &new_eval,
            )?)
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
        let (base_doc, base_eval, base_revision, mut base_sketches, active_config, config) = {
            let guard = self.read_inner();
            check_expected_revision(expected_revision, guard.revision)?;
            (
                guard.doc.clone(),
                guard.evaluation.clone(),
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
                let diff = diff_evaluations(&base_doc, base_eval.as_deref(), &staged, &eval)?;
                Ok((staged, inverse, eval, diff, base_sketches))
            })
            .await
            .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))??;

        let (outcome, changes) = {
            let mut guard = self.write_inner();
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
            guard.evaluation = Some(Arc::new(new_eval));
            guard.revision = new_revision;
            guard.live_undo_depth = None;
            guard.live_redo_depth = None;
            guard.last_live_sync_stamp = None;
            guard.push_history_entry(
                HistoryEntry {
                    undo_token: undo_token.clone(),
                    summary,
                    inverse_patch,
                    revision: new_revision,
                },
                None,
            );

            let mass_delta_kg = diff.summary.mass_delta_kg;
            let outcome = CommitOutcome {
                revision: new_revision,
                revision_tag: Self::format_revision(new_revision),
                undo_token,
                diff,
                mass_delta_kg,
            };
            let changes = guard.uri_revs.bump_many(DOC_MUTATION_URIS);
            (outcome, changes)
        };

        self.notify_uris(&changes);
        Ok(outcome)
    }

    /// Reverts the most recent committed edit (or previews it when `dry_run` is `true`).
    pub async fn undo(
        &self,
        dry_run: bool,
        expected_revision: Option<u64>,
    ) -> Result<Value, CalibrAxpError> {
        let (
            base_doc,
            base_eval,
            base_revision,
            entry,
            snapshot_doc,
            mut base_sketches,
            active_config,
            config,
        ) = {
            let guard = self.read_inner();
            check_expected_revision(expected_revision, guard.revision)?;
            let Some(last) = guard.history.undo_stack.back().cloned() else {
                return Err(CalibrAxpError::HistoryEmpty(
                    "no committed edits available to undo".to_string(),
                ));
            };
            let snap = guard
                .doc_snapshots
                .get(&last.undo_token)
                .map(|(doc, _)| doc.clone());
            (
                guard.doc.clone(),
                guard.evaluation.clone(),
                guard.revision,
                last,
                snap,
                guard.sketches.clone(),
                guard.active_config,
                guard.config,
            )
        };

        if dry_run {
            if let Some(target_doc) = snapshot_doc {
                let diff =
                    tokio::task::spawn_blocking(move || -> Result<ModelDiff, CalibrAxpError> {
                        let inline = extract_inline_sketches(&target_doc, active_config);
                        let eval = evaluate_document(&target_doc, active_config, &inline, &config)?;
                        Ok(diff_evaluations(
                            &base_doc,
                            base_eval.as_deref(),
                            &target_doc,
                            &eval,
                        )?)
                    })
                    .await
                    .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))??;
                return Ok(json!({
                    "dry_run": true,
                    "action": "undo",
                    "target_undo_token": entry.undo_token,
                    "mass_delta_kg": diff.summary.mass_delta_kg,
                    "volume_delta_mm3": diff.summary.volume_delta_mm3,
                    "diff": diff,
                }));
            }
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
        let is_snapshot = snapshot_doc.is_some();
        let (staged_doc, redo_patch, redo_snapshot, new_eval, diff, merged_sketches) =
            tokio::task::spawn_blocking(move || -> Result<_, CalibrAxpError> {
                let (staged, redo, redo_snap) = if let Some(target_doc) = snapshot_doc {
                    (
                        target_doc,
                        CstPatch::new(Vec::new()),
                        Some(base_doc.clone()),
                    )
                } else {
                    let mut staged = base_doc.clone();
                    let redo = staged.apply_patch(&inverse)?;
                    (staged, redo, None)
                };
                let inline = extract_inline_sketches(&staged, active_config);
                if is_snapshot {
                    base_sketches = inline;
                } else {
                    for (k, v) in inline {
                        base_sketches.insert(k, v);
                    }
                }
                let eval = evaluate_document(&staged, active_config, &base_sketches, &config)?;
                let diff = diff_evaluations(&base_doc, base_eval.as_deref(), &staged, &eval)?;
                Ok((staged, redo, redo_snap, eval, diff, base_sketches))
            })
            .await
            .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))??;

        let (result, changes) = {
            let mut guard = self.write_inner();
            if guard.revision != base_revision {
                return Err(CalibrAxpError::RevisionConflict {
                    expected: expected_revision.unwrap_or(base_revision),
                    actual: guard.revision,
                });
            }
            let popped = guard.history.undo_stack.pop_back().ok_or_else(|| {
                CalibrAxpError::HistoryEmpty("undo stack became empty before commit".to_string())
            })?;
            let new_revision = guard.revision.saturating_add(1);
            guard.remove_doc_snapshot(&popped.undo_token);
            if let Some(rsnap) = redo_snapshot {
                guard.insert_doc_snapshot(popped.undo_token.clone(), rsnap);
                guard.enforce_snapshot_budget();
            }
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
            guard.evaluation = Some(Arc::new(new_eval));
            guard.revision = new_revision;
            guard.live_undo_depth = None;
            guard.live_redo_depth = None;
            guard.last_live_sync_stamp = None;

            let val = json!({
                "action": "undo",
                "reverted_token": popped.undo_token,
                "revision": new_revision,
                "revision_tag": Self::format_revision(new_revision),
                "diff": diff,
            });
            let changes = guard.uri_revs.bump_many(DOC_MUTATION_URIS);
            (val, changes)
        };

        self.notify_uris(&changes);
        Ok(result)
    }

    /// Reapplies the most recently undone edit (or previews it when `dry_run` is `true`).
    pub async fn redo(
        &self,
        dry_run: bool,
        expected_revision: Option<u64>,
    ) -> Result<Value, CalibrAxpError> {
        let (
            base_doc,
            base_eval,
            base_revision,
            entry,
            snapshot_doc,
            mut base_sketches,
            active_config,
            config,
        ) = {
            let guard = self.read_inner();
            check_expected_revision(expected_revision, guard.revision)?;
            let Some(last) = guard.history.redo_stack.last().cloned() else {
                return Err(CalibrAxpError::HistoryEmpty(
                    "no reverted edits available to redo".to_string(),
                ));
            };
            let snap = guard
                .doc_snapshots
                .get(&last.undo_token)
                .map(|(doc, _)| doc.clone());
            (
                guard.doc.clone(),
                guard.evaluation.clone(),
                guard.revision,
                last,
                snap,
                guard.sketches.clone(),
                guard.active_config,
                guard.config,
            )
        };

        if dry_run {
            if let Some(target_doc) = snapshot_doc {
                let diff =
                    tokio::task::spawn_blocking(move || -> Result<ModelDiff, CalibrAxpError> {
                        let inline = extract_inline_sketches(&target_doc, active_config);
                        let eval = evaluate_document(&target_doc, active_config, &inline, &config)?;
                        Ok(diff_evaluations(
                            &base_doc,
                            base_eval.as_deref(),
                            &target_doc,
                            &eval,
                        )?)
                    })
                    .await
                    .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))??;
                return Ok(json!({
                    "dry_run": true,
                    "action": "redo",
                    "target_undo_token": entry.undo_token,
                    "mass_delta_kg": diff.summary.mass_delta_kg,
                    "volume_delta_mm3": diff.summary.volume_delta_mm3,
                    "diff": diff,
                }));
            }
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
        let is_snapshot = snapshot_doc.is_some();
        let (staged_doc, undo_patch, undo_snapshot, new_eval, diff, merged_sketches) =
            tokio::task::spawn_blocking(move || -> Result<_, CalibrAxpError> {
                let (staged, undo, undo_snap) = if let Some(target_doc) = snapshot_doc {
                    (
                        target_doc,
                        CstPatch::new(Vec::new()),
                        Some(base_doc.clone()),
                    )
                } else {
                    let mut staged = base_doc.clone();
                    let undo = staged.apply_patch(&patch)?;
                    (staged, undo, None)
                };
                let inline = extract_inline_sketches(&staged, active_config);
                if is_snapshot {
                    base_sketches = inline;
                } else {
                    for (k, v) in inline {
                        base_sketches.insert(k, v);
                    }
                }
                let eval = evaluate_document(&staged, active_config, &base_sketches, &config)?;
                let diff = diff_evaluations(&base_doc, base_eval.as_deref(), &staged, &eval)?;
                Ok((staged, undo, undo_snap, eval, diff, base_sketches))
            })
            .await
            .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))??;

        let (result, changes) = {
            let mut guard = self.write_inner();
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
            guard.remove_doc_snapshot(&popped.undo_token);
            if let Some(usnap) = undo_snapshot {
                guard.insert_doc_snapshot(popped.undo_token.clone(), usnap);
                guard.enforce_snapshot_budget();
            }
            guard.history.undo_stack.push_back(HistoryEntry {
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
            guard.evaluation = Some(Arc::new(new_eval));
            guard.revision = new_revision;
            guard.live_undo_depth = None;
            guard.live_redo_depth = None;
            guard.last_live_sync_stamp = None;

            let val = json!({
                "action": "redo",
                "restored_token": popped.undo_token,
                "revision": new_revision,
                "revision_tag": Self::format_revision(new_revision),
                "diff": diff,
            });
            let changes = guard.uri_revs.bump_many(DOC_MUTATION_URIS);
            (val, changes)
        };

        self.notify_uris(&changes);
        Ok(result)
    }

    /// Resets the document to a clean empty template, clearing undo/redo history and bumping revision.
    pub async fn reset_document(&self) -> Result<(u64, String), CalibrAxpError> {
        let blank_src = "calibr 1\nunits mm\nlifecycle in_work\n";
        let blank_doc = CstDocument::parse(blank_src)?;
        let (new_rev, changes) = {
            let mut guard = self.write_inner();
            let next_rev = guard.revision.saturating_add(1);
            let max_undo_entries = guard.history.max_undo_entries;
            guard.doc = blank_doc;
            guard.sketches.clear();
            guard.evaluation = None;
            guard.drawing_sheet = None;
            guard.history = CommandHistory {
                undo_stack: VecDeque::new(),
                redo_stack: Vec::new(),
                max_undo_entries,
            };
            guard.selection_summary = SelectionSummary::default();
            guard.solver_status = SolverStatus::default();
            guard.body_materials.clear();
            guard.assembly_mates.clear();
            guard.doc_snapshots.clear();
            guard.doc_snapshot_total_bytes = 0;
            guard.live_undo_depth = None;
            guard.live_redo_depth = None;
            guard.last_live_sync_stamp = None;
            guard.revision = next_rev;
            let changes = guard.uri_revs.bump_many(RESET_MUTATION_URIS);
            (next_rev, changes)
        };
        self.notify_uris(&changes);
        Ok((new_rev, Self::format_revision(new_rev)))
    }

    /// Runs deterministic pre-release drawing review against the active 3D model.
    pub async fn review_drawing(&self) -> DrawingReviewReport {
        let (doc, evaluation, drawing_sheet) = {
            let guard = self.read_inner();
            (
                guard.doc.clone(),
                guard.evaluation.clone(),
                guard.drawing_sheet.clone(),
            )
        };
        review_drawing(&doc, evaluation.as_deref(), drawing_sheet.as_ref())
    }

    /// Runs deterministic sketch constraint and feature-rebuild tutor diagnosis on a blocking thread.
    pub async fn diagnose_model(&self) -> Result<TutorDiagnosisReport, CalibrAxpError> {
        let (doc, sketches, active_config, config) = {
            let guard = self.read_inner();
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
            let guard = self.read_inner();
            (guard.doc.clone(), guard.evaluation.clone())
        };
        tokio::task::spawn_blocking(move || audit_hygiene(&doc, evaluation.as_deref()))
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
            let guard = self.read_inner();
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

    /// Captures a PNG screenshot via the configured [`ViewportHost`] in `mode`
    /// (`"viewport"` or `"studio"`) on a blocking thread.
    pub async fn capture_screenshot(
        &self,
        width: u32,
        height: u32,
        mode: &str,
    ) -> Result<Vec<u8>, CalibrAxpError> {
        if width == 0 || height == 0 {
            return Err(CalibrAxpError::InvalidInput(
                "screenshot width and height must be positive".to_string(),
            ));
        }
        let normalized_mode = match mode {
            "viewport" => "viewport",
            "studio" => "studio",
            other => {
                return Err(CalibrAxpError::InvalidInput(format!(
                    "unsupported screenshot mode `{other}`; expected \"viewport\" or \"studio\""
                )));
            }
        };
        let viewport = {
            let guard = self.read_inner();
            Arc::clone(&guard.viewport)
        };
        tokio::task::spawn_blocking(move || {
            viewport
                .capture_png_with_mode(width, height, normalized_mode)
                .map_err(|err| {
                    if err.contains("exceed") || err.contains("must be positive") {
                        CalibrAxpError::InvalidInput(err)
                    } else {
                        CalibrAxpError::Viewport(err)
                    }
                })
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
        let guard = self.read_inner();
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
            let guard = self.read_inner();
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

            let mut fixed_nodes: BTreeSet<usize> = mesh
                .named_sets
                .get("z_min")
                .or_else(|| mesh.named_sets.get("x_min"))
                .cloned()
                .unwrap_or_default();
            let mut loaded_nodes: Vec<usize> = mesh
                .named_sets
                .get("z_max")
                .or_else(|| mesh.named_sets.get("x_max"))
                .map(|set| set.iter().copied().collect())
                .unwrap_or_default();

            if fixed_nodes.is_empty() || loaded_nodes.is_empty() {
                let mut z_min = f64::INFINITY;
                let mut z_max = f64::NEG_INFINITY;
                for n in &mesh.nodes {
                    z_min = z_min.min(n[2]);
                    z_max = z_max.max(n[2]);
                }
                let span_z = (z_max - z_min).abs();
                let tol = (span_z * 1e-3).max(1e-4);
                if fixed_nodes.is_empty() {
                    for (idx, n) in mesh.nodes.iter().enumerate() {
                        if (n[2] - z_min).abs() <= tol {
                            fixed_nodes.insert(idx);
                        }
                    }
                }
                if loaded_nodes.is_empty() {
                    for (idx, n) in mesh.nodes.iter().enumerate() {
                        if (n[2] - z_max).abs() <= tol && !fixed_nodes.contains(&idx) {
                            loaded_nodes.push(idx);
                        }
                    }
                }
            }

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

        let changes = {
            let mut guard = self.write_inner();
            guard.solver_status.last_fea = Some(summary.clone());
            guard.uri_revs.bump_many(&[STATE_URI_SOLVER_STATUS])
        };
        self.notify_uris(&changes);
        Ok(summary)
    }

    /// Exports the active evaluated solid to `output_path` in `"stl"`, `"obj"`, `"3mf"`, or `"step"`.
    pub async fn export_file(
        &self,
        format: &str,
        output_path: &Path,
        body_id: Option<u64>,
    ) -> Result<ExportSummary, CalibrAxpError> {
        let body_states: Vec<_> = {
            let guard = self.read_inner();
            let eval = guard.evaluation.as_ref().ok_or_else(|| {
                CalibrAxpError::InvalidInput(
                    "no evaluated 3D bodies available to export".to_string(),
                )
            })?;
            match body_id {
                Some(id) => {
                    let found = eval.bodies.get(&BodyId(id)).cloned().ok_or_else(|| {
                        CalibrAxpError::InvalidInput(
                            "requested body_id not found for export".to_string(),
                        )
                    })?;
                    vec![found]
                }
                None => {
                    let all: Vec<_> = eval.bodies.values().cloned().collect();
                    if all.is_empty() {
                        return Err(CalibrAxpError::InvalidInput(
                            "no evaluated 3D bodies available to export".to_string(),
                        ));
                    }
                    all
                }
            }
        };

        let fmt = format.trim().to_ascii_lowercase();
        let path_owned = output_path.to_path_buf();

        let body_count = body_states.len();
        let summary =
            tokio::task::spawn_blocking(move || -> Result<ExportSummary, CalibrAxpError> {
                let tessellate_all = || -> Result<Vec<IoMesh>, CalibrAxpError> {
                    let mut meshes = Vec::with_capacity(body_states.len());
                    for bs in &body_states {
                        meshes.push(IoMesh::from_solid(
                            bs.name.clone(),
                            &bs.solid.model,
                            bs.solid.solid,
                            TessellationLod::Fine,
                            None,
                        )?);
                    }
                    Ok(meshes)
                };

                let compute_mesh_stats = |meshes: &[IoMesh]| -> (usize, Option<[f64; 3]>) {
                    let tri_count: usize = meshes.iter().map(|m| m.triangles.len()).sum();
                    let mut min = [f64::INFINITY; 3];
                    let mut max = [f64::NEG_INFINITY; 3];
                    let mut any = false;
                    for m in meshes {
                        for p in &m.positions {
                            any = true;
                            for k in 0..3 {
                                min[k] = min[k].min(p[k]);
                                max[k] = max[k].max(p[k]);
                            }
                        }
                    }
                    let bbox = if any {
                        Some([
                            ((max[0] - min[0]) * 100.0).round() / 100.0,
                            ((max[1] - min[1]) * 100.0).round() / 100.0,
                            ((max[2] - min[2]) * 100.0).round() / 100.0,
                        ])
                    } else {
                        None
                    };
                    (tri_count, bbox)
                };

                let (bytes, triangle_count, bbox_mm, lod) = match fmt.as_str() {
                    "stl" => {
                        let meshes = tessellate_all()?;
                        let (tris, bbox) = compute_mesh_stats(&meshes);
                        let raw = if meshes.len() == 1 {
                            export_stl_binary(&meshes[0])?
                        } else {
                            let mut positions = Vec::new();
                            let mut triangles = Vec::new();
                            for mesh in meshes {
                                let base = positions.len();
                                positions.extend_from_slice(&mesh.positions);
                                for tri in mesh.triangles {
                                    triangles.push([tri[0] + base, tri[1] + base, tri[2] + base]);
                                }
                            }
                            let combined = IoMesh {
                                name: "CalibrAssembly".to_string(),
                                positions,
                                normals: None,
                                triangles,
                                triangle_faces: Vec::new(),
                                color: None,
                                uvs: Vec::new(),
                                material: None,
                                foreign_metadata: None,
                            };
                            export_stl_binary(&combined)?
                        };
                        (raw, Some(tris), bbox, "fine".to_owned())
                    }
                    "obj" => {
                        let meshes = tessellate_all()?;
                        let (tris, bbox) = compute_mesh_stats(&meshes);
                        (
                            export_obj(&meshes)?.into_bytes(),
                            Some(tris),
                            bbox,
                            "fine".to_owned(),
                        )
                    }
                    "3mf" => {
                        let meshes = tessellate_all()?;
                        let (tris, bbox) = compute_mesh_stats(&meshes);
                        (
                            export_3mf(&meshes, &ThreeMfConfig::default())?,
                            Some(tris),
                            bbox,
                            "fine".to_owned(),
                        )
                    }
                    "step" | "stp" => {
                        let text = if body_states.len() == 1 {
                            let primary = &body_states[0];
                            let step_cfg = StepExportConfig {
                                name: primary.name.clone(),
                                ..StepExportConfig::default()
                            };
                            export_solid_step(&primary.solid.model, primary.solid.solid, &step_cfg)?
                        } else {
                            let mut combined = BrepModel::new();
                            let mut step_bodies = Vec::with_capacity(body_states.len());
                            for bs in &body_states {
                                let new_solid = copy_solid_into_model(
                                    &bs.solid.model,
                                    bs.solid.solid,
                                    &mut combined,
                                )?;
                                step_bodies.push(StepBody {
                                    name: bs.name.clone(),
                                    kind: StepBodyKind::ClosedSolid(new_solid),
                                    color: None,
                                    face_colors: BTreeMap::new(),
                                    placement: StepPlacement::identity(),
                                });
                            }
                            export_step(&combined, &step_bodies, &StepExportConfig::default())?
                        };
                        (text.into_bytes(), None, None, "exact_brep".to_owned())
                    }
                    other => {
                        return Err(CalibrAxpError::InvalidInput(format!(
                            "unsupported export format `{other}`; expected stl, obj, 3mf, or step"
                        )));
                    }
                };

                let watertight = Some(body_states.iter().all(|bs| {
                    bs.solid
                        .model
                        .check_manifold_and_euler(bs.solid.solid)
                        .is_ok()
                }));

                if let Some(parent) = path_owned.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent).map_err(|err| {
                        CalibrAxpError::Filesystem(format!(
                            "failed to create directory `{}`: {err}",
                            parent.display()
                        ))
                    })?;
                }
                std::fs::write(&path_owned, &bytes).map_err(|err| {
                    CalibrAxpError::Filesystem(format!(
                        "failed to write `{}`: {err}",
                        path_owned.display()
                    ))
                })?;
                Ok(ExportSummary {
                    byte_len: bytes.len(),
                    units: "mm".to_owned(),
                    body_count,
                    triangle_count,
                    bbox_mm,
                    lod,
                    watertight,
                })
            })
            .await
            .map_err(|err| CalibrAxpError::TaskJoin(err.to_string()))??;

        let changes = {
            let mut guard = self.write_inner();
            if guard.workspace_root.is_some() {
                guard.uri_revs.bump_many(&[STATE_URI_WORKSPACE_FILES])
            } else {
                Vec::new()
            }
        };
        if !changes.is_empty() {
            self.notify_uris(&changes);
        }
        Ok(summary)
    }

    #[cfg(test)]
    pub(crate) fn set_history_limits_for_test(
        &self,
        max_undo_entries: usize,
        max_snapshot_bytes: usize,
    ) {
        let mut guard = self.write_inner();
        guard.history.max_undo_entries = max_undo_entries.max(1);
        guard.max_snapshot_bytes = max_snapshot_bytes;
    }

    #[cfg(test)]
    pub(crate) fn snapshot_stats_for_test(&self) -> (usize, usize, Vec<String>) {
        let guard = self.read_inner();
        (
            guard.doc_snapshots.len(),
            guard.doc_snapshot_total_bytes,
            guard.doc_snapshots.keys().cloned().collect(),
        )
    }

    #[cfg(test)]
    pub(crate) fn history_depths_for_test(&self) -> (usize, usize) {
        let guard = self.read_inner();
        (guard.history.undo_len(), guard.history.redo_len())
    }
}

pub(crate) fn check_expected_revision(
    expected: Option<u64>,
    actual: u64,
) -> Result<(), CalibrAxpError> {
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

fn copy_solid_into_model(
    src: &BrepModel,
    solid_id: SolidId,
    dst: &mut BrepModel,
) -> Result<SolidId, StepError> {
    let solid = src
        .solids
        .get(solid_id)
        .ok_or_else(|| StepError::Export(format!("missing solid {solid_id:?}")))?;

    let mut v_map: BTreeMap<VertexId, VertexId> = BTreeMap::new();
    let mut e_map: BTreeMap<EdgeId, EdgeId> = BTreeMap::new();

    let (new_solid, new_outer_shell) = dst.create_solid_shell();
    copy_shell_faces(
        src,
        solid.outer_shell,
        new_outer_shell,
        dst,
        &mut v_map,
        &mut e_map,
    )?;

    for &void_sh in &solid.inner_shells {
        let new_void_shell = dst.add_void_shell(new_solid)?;
        copy_shell_faces(src, void_sh, new_void_shell, dst, &mut v_map, &mut e_map)?;
    }

    Ok(new_solid)
}

fn copy_shell_faces(
    src: &BrepModel,
    src_shell_id: ShellId,
    dst_shell_id: ShellId,
    dst: &mut BrepModel,
    v_map: &mut BTreeMap<VertexId, VertexId>,
    e_map: &mut BTreeMap<EdgeId, EdgeId>,
) -> Result<(), StepError> {
    let shell = src
        .shells
        .get(src_shell_id)
        .ok_or_else(|| StepError::Export(format!("missing shell {src_shell_id:?}")))?;

    for &fid in &shell.faces {
        let face = src
            .faces
            .get(fid)
            .ok_or_else(|| StepError::Export(format!("missing face {fid:?}")))?;
        let outer_ces = copy_loop_coedges(src, face.outer_loop, dst, v_map, e_map)?;
        let mut inner_loops = Vec::with_capacity(face.inner_loops.len());
        for &in_lid in &face.inner_loops {
            inner_loops.push(copy_loop_coedges(src, in_lid, dst, v_map, e_map)?);
        }
        let new_fid = dst.add_face_with_loops(
            dst_shell_id,
            face.surface.clone(),
            face.sense,
            &outer_ces,
            &inner_loops,
        )?;
        if let Some(new_face) = dst.faces.get_mut(new_fid) {
            new_face.exact_plane = face.exact_plane.clone();
        }
    }
    Ok(())
}

fn copy_loop_coedges(
    src: &BrepModel,
    loop_id: LoopId,
    dst: &mut BrepModel,
    v_map: &mut BTreeMap<VertexId, VertexId>,
    e_map: &mut BTreeMap<EdgeId, EdgeId>,
) -> Result<Vec<(EdgeId, bool, Option<Curve2d>)>, StepError> {
    let ces = src.loop_coedges(loop_id)?;
    let mut out = Vec::with_capacity(ces.len());
    for ce_id in ces {
        let ce = src
            .coedges
            .get(ce_id)
            .ok_or_else(|| StepError::Export(format!("missing coedge {ce_id:?}")))?;
        let new_eid = if let Some(&eid) = e_map.get(&ce.edge) {
            eid
        } else {
            let edge = src
                .edges
                .get(ce.edge)
                .ok_or_else(|| StepError::Export(format!("missing edge {:?}", ce.edge)))?;
            let new_start = copy_vertex(src, edge.start, dst, v_map)?;
            let new_end = copy_vertex(src, edge.end, dst, v_map)?;
            let eid = dst.add_edge(new_start, new_end, edge.curve.clone(), edge.t_range);
            e_map.insert(ce.edge, eid);
            eid
        };
        out.push((new_eid, ce.sense, ce.pcurve.clone()));
    }
    Ok(out)
}

fn copy_vertex(
    src: &BrepModel,
    vid: VertexId,
    dst: &mut BrepModel,
    v_map: &mut BTreeMap<VertexId, VertexId>,
) -> Result<VertexId, StepError> {
    if let Some(&new_vid) = v_map.get(&vid) {
        return Ok(new_vid);
    }
    let v = src
        .vertices
        .get(vid)
        .ok_or_else(|| StepError::Export(format!("missing vertex {vid:?}")))?;
    let new_vid = dst.vertices.insert(v.clone());
    v_map.insert(vid, new_vid);
    Ok(new_vid)
}

pub(crate) fn extract_inline_sketches(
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
        ProfileSource::WithHoles { outer, holes } => {
            let mut sk = profile_to_sketch(outer)?;
            for hole in holes {
                match hole {
                    ProfileHoleSpec::Circle {
                        center_uv_mm,
                        radius_mm,
                    } => {
                        let _ = sk.add_circle(*center_uv_mm, *radius_mm, true, false);
                    }
                    ProfileHoleSpec::Polygon { points_uv_mm } => {
                        for idx in 0..points_uv_mm.len() {
                            let a = points_uv_mm[idx];
                            let b = points_uv_mm[(idx + 1) % points_uv_mm.len()];
                            let _ = sk.add_line(a, b, true, false);
                        }
                    }
                }
            }
            Some(sk)
        }
    }
}
