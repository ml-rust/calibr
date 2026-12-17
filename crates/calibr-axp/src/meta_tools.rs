//! `CalibrAxpHost` exposing the 6 thin LLM meta-tools (`find_tools`, `inspect_tools`,
//! `read_state`, `run_tool`, `approve_job`, `read_artifact`) and scoped session management.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use axp_core::{AxpRuntime, CapToken, CapabilitySet};
use axp_proto::{
    ApprovalDecision, Capability, DescribeBatchResponse, EnforcementTier, IndexResponse, JobId,
    JobRespondResponse, JobStartResponse, SessionId, StateListResponse, StateReadBatchResponse,
};
pub use axp_studio::ArtifactSlice;
use axp_studio::{RunTool, StudioHost};
use calibr::ai::ViewportHost;
use calibr::features::PartEvaluation;
use calibr::model::CstDocument;
use serde_json::Value;

use crate::activity::{ActivityBus, StudioActivityStateProvider};
use crate::controller::LiveStudioController;
use crate::engine::{ActiveViewSnapshot, CadSessionEngine, CameraCommand};
use crate::error::CalibrAxpError;
use crate::provider::{
    PathConfinement, all_calibr_session_capabilities, build_calibr_provider_with_options,
    build_calibr_provider_with_roots,
};

/// In-process Calibr AXP host combining [`StudioHost`] and [`CadSessionEngine`] behind
/// the 6 thin LLM meta-tools and scoped session lifecycle APIs.
#[derive(Clone)]
pub struct CalibrAxpHost {
    host: StudioHost,
    engine: Arc<CadSessionEngine>,
}

impl std::fmt::Debug for CalibrAxpHost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CalibrAxpHost").finish_non_exhaustive()
    }
}

impl CalibrAxpHost {
    /// Creates a new in-process [`CalibrAxpHost`] for `doc`, registers the `"calibr"`
    /// in-process capability provider, and publishes initial host state snapshots.
    pub fn new(
        doc: CstDocument,
        viewport: Option<Arc<dyn ViewportHost>>,
    ) -> Result<Self, CalibrAxpError> {
        Self::with_path_confinement(doc, viewport, PathConfinement::default())
    }

    /// Creates a new in-process [`CalibrAxpHost`] for `doc` with explicit read/write root
    /// confinement overrides for filesystem capabilities.
    pub fn with_path_confinement(
        doc: CstDocument,
        viewport: Option<Arc<dyn ViewportHost>>,
        confinement: PathConfinement,
    ) -> Result<Self, CalibrAxpError> {
        Self::with_fs_grant_enforcement(doc, viewport, confinement, false)
    }

    /// Creates a new in-process [`CalibrAxpHost`] with explicit `PathConfinement` and
    /// configurable `fs.read` / `fs.write` capability grant enforcement.
    pub fn with_fs_grant_enforcement(
        doc: CstDocument,
        viewport: Option<Arc<dyn ViewportHost>>,
        confinement: PathConfinement,
        enforce_fs_grants: bool,
    ) -> Result<Self, CalibrAxpError> {
        Self::with_options(doc, viewport, confinement, enforce_fs_grants, None)
    }

    /// Creates a new in-process [`CalibrAxpHost`] with optional on-disk artifact storage and
    /// durable `redb` session persistence under `state_dir`.
    pub fn with_options(
        doc: CstDocument,
        viewport: Option<Arc<dyn ViewportHost>>,
        confinement: PathConfinement,
        enforce_fs_grants: bool,
        state_dir: Option<&Path>,
    ) -> Result<Self, CalibrAxpError> {
        Self::with_durable_options(
            doc,
            viewport,
            confinement,
            enforce_fs_grants,
            state_dir,
            std::time::Duration::ZERO,
        )
    }

    /// Creates a new in-process [`CalibrAxpHost`] with optional on-disk artifact storage,
    /// durable `redb` session persistence under `state_dir`, and `reattach_window`.
    pub fn with_durable_options(
        doc: CstDocument,
        viewport: Option<Arc<dyn ViewportHost>>,
        confinement: PathConfinement,
        enforce_fs_grants: bool,
        state_dir: Option<&Path>,
        reattach_window: std::time::Duration,
    ) -> Result<Self, CalibrAxpError> {
        let mut runtime = AxpRuntime::new();
        if let Some(dir) = state_dir {
            let artifacts =
                axp_core::ArtifactStore::on_disk(dir.join("artifacts"), 512 * 1024 * 1024)?;
            runtime = runtime.with_artifacts(artifacts);
            let durable = axp_core::durable::DurableStore::open(dir, "calibr-axp")?;
            let keeper_exe = if reattach_window.is_zero() {
                None
            } else {
                std::env::current_exe().ok()
            };
            let _restored = runtime.enable_durable_with_reattach_and_policy(
                durable,
                reattach_window,
                0,
                keeper_exe,
                axp_core::RestorePolicy::default(),
            )?;
        }
        let runtime = Arc::new(runtime);
        let engine = Arc::new(CadSessionEngine::new(
            doc,
            runtime.state().clone(),
            viewport,
        )?);
        let provider = build_calibr_provider_with_options(
            engine.as_ref().clone(),
            confinement,
            enforce_fs_grants,
        )?;
        runtime.register_provider(provider)?;
        let host = StudioHost::new(runtime);
        Ok(Self { host, engine })
    }

    /// Creates a new in-process [`CalibrAxpHost`] for `doc` with an optional
    /// [`LiveStudioController`] attached for live Studio GUI action execution and sync.
    pub fn with_live_controller(
        doc: CstDocument,
        viewport: Option<Arc<dyn ViewportHost>>,
        controller: impl Into<Option<LiveStudioController>>,
    ) -> Result<Self, CalibrAxpError> {
        let host = Self::new(doc, viewport)?;
        host.attach_live_controller(controller);
        Ok(host)
    }

    /// Creates a new in-process [`CalibrAxpHost`] directly from live Studio state without
    /// re-evaluating B-Rep geometry on construction, attaching `controller` for live actions.
    pub fn from_live_state(
        doc: CstDocument,
        evaluation: Option<Arc<PartEvaluation>>,
        viewport: Option<Arc<dyn ViewportHost>>,
        controller: impl Into<Option<LiveStudioController>>,
    ) -> Result<Self, CalibrAxpError> {
        let runtime = Arc::new(AxpRuntime::new());
        let engine = Arc::new(CadSessionEngine::from_live_state(
            doc,
            evaluation,
            runtime.state().clone(),
            viewport,
        ));
        engine.set_live_controller(controller.into());
        let provider =
            build_calibr_provider_with_roots(engine.as_ref().clone(), PathConfinement::default())?;
        runtime.register_provider(provider)?;
        let host = StudioHost::new(runtime);
        Ok(Self { host, engine })
    }

    /// Attaches or replaces the [`ViewportHost`] on this host's [`CadSessionEngine`].
    pub fn attach_viewport(&self, viewport: Arc<dyn ViewportHost>) {
        self.engine.set_viewport(viewport);
    }

    /// Attaches or replaces the [`LiveStudioController`] on this host's [`CadSessionEngine`].
    pub fn attach_live_controller(&self, controller: impl Into<Option<LiveStudioController>>) {
        self.engine.set_live_controller(controller.into());
    }

    /// Attaches an [`ActivityBus`] to this host's [`axp_core::HostStateStore`] for live
    /// `state.subscribe` notifications and registers a lazy [`StudioActivityStateProvider`]
    /// serving `state://studio/*` and `state://host/presence`.
    pub fn attach_activity_bus(&self, bus: Arc<ActivityBus>) {
        let store = self.host.runtime().state().clone();
        bus.attach_state_store(store.clone());
        store.register_provider(
            axp_studio::ACTIVITY_STATE_PROVIDER_ID,
            Arc::new(StudioActivityStateProvider::from_bus(&bus)),
        );
    }

    /// Borrows the underlying [`StudioHost`].
    pub fn studio_host(&self) -> &StudioHost {
        &self.host
    }

    /// Borrows the underlying [`AxpRuntime`].
    pub fn runtime(&self) -> &AxpRuntime {
        self.host.runtime().as_ref()
    }

    /// Borrows the authoritative [`CadSessionEngine`].
    pub fn engine(&self) -> &CadSessionEngine {
        self.engine.as_ref()
    }

    /// Returns the live canonical `.calibr` CST source text for the active document.
    pub async fn current_cst_source(&self) -> String {
        self.engine.current_cst_source().await
    }

    /// Sets the active workspace root on the underlying engine and refreshes host state snapshots.
    pub async fn set_workspace_root(&self, root: PathBuf) {
        self.engine.set_workspace_root(root).await;
    }

    /// Updates the live active viewport/UI view snapshot and republishes `state://viewport/camera`.
    pub async fn set_active_view(&self, view: ActiveViewSnapshot) {
        self.engine.set_active_view(view).await;
    }

    /// Drains and returns all queued [`CameraCommand`] items emitted by `calibr.view.camera`.
    pub fn drain_camera_commands(&self) -> Vec<CameraCommand> {
        self.engine.drain_camera_commands()
    }

    /// Opens a scoped AI session with `allow_in_process_providers: true`.
    ///
    /// When `capabilities` is `None`, grants all registered Calibr in-process capabilities.
    pub async fn open_ai_session(
        &self,
        workspace: impl AsRef<Path>,
        tier: EnforcementTier,
        capabilities: Option<CapabilitySet>,
    ) -> Result<(SessionId, CapToken), CalibrAxpError> {
        let caps =
            capabilities.unwrap_or_else(|| CapabilitySet::new(all_calibr_session_capabilities()));
        let workspace_path = workspace.as_ref().to_path_buf();
        let (sid, token) = self.host.open_session(&workspace_path, tier, caps)?;
        self.engine.set_workspace_root(workspace_path).await;
        let rev_tag = self.engine.revision_tag().await;
        self.host.set_session_revision(&sid, rev_tag);
        Ok((sid, token))
    }

    /// Delegates an attenuated child subagent session linked to `parent_id`.
    pub async fn delegate_subagent_session(
        &self,
        parent_id: &SessionId,
        capabilities: &[Capability],
        ttl_secs: Option<u64>,
        allow_in_process_providers: Option<bool>,
    ) -> Result<(SessionId, EnforcementTier, CapToken), CalibrAxpError> {
        let (child_id, tier, token) = self.host.delegate_session(
            parent_id,
            capabilities,
            ttl_secs,
            allow_in_process_providers,
        )?;
        let rev_tag = self.engine.revision_tag().await;
        self.host.set_session_revision(&child_id, rev_tag);
        Ok((child_id, tier, token))
    }

    /// Closes a live session and all delegated child sessions recursively, cancelling
    /// any running jobs and returning the number of cancelled jobs.
    pub fn close_session(&self, session_id: &SessionId) -> Result<usize, CalibrAxpError> {
        Ok(self.host.close_session(session_id)?)
    }

    /// Lists available host state URIs for `session_id`, optionally filtered by `prefix`.
    pub fn list_state(
        &self,
        session_id: &SessionId,
        prefix: Option<&str>,
    ) -> Result<StateListResponse, CalibrAxpError> {
        Ok(self.host.list_state(session_id, prefix)?)
    }

    // ── The 6 Thin LLM Meta-Tools ────────────────────────────────────────────

    /// Meta-tool 1 (`find_tools`): discovers session-visible capabilities by namespace and keyword.
    pub fn find_tools(
        &self,
        session_id: &SessionId,
        namespace: Option<&str>,
        query: Option<&str>,
        cursor: Option<&str>,
        limit: Option<usize>,
    ) -> Result<IndexResponse, CalibrAxpError> {
        Ok(self
            .host
            .find_tools(session_id, namespace, query, cursor, limit)?)
    }

    /// Meta-tool 2 (`inspect_tools`): fetches signatures, JSON Schemas, and annotations on demand.
    pub fn inspect_tools(
        &self,
        session_id: &SessionId,
        names: &[String],
    ) -> Result<DescribeBatchResponse, CalibrAxpError> {
        Ok(self.host.inspect_tools(session_id, names)?)
    }

    /// Meta-tool 3 (`read_state`): reads one or more live host state snapshots by URI.
    pub fn read_state(
        &self,
        session_id: &SessionId,
        uris: &[String],
    ) -> Result<StateReadBatchResponse, CalibrAxpError> {
        Ok(self.host.read_state(session_id, uris)?)
    }

    /// Meta-tool 4 (`run_tool`): invokes a named capability with optional dry-run,
    /// optimistic revision guard, and bounded synchronous wait.
    pub async fn run_tool(
        &self,
        session_id: &SessionId,
        name: impl Into<String>,
        params: Value,
        dry_run: bool,
        expected_revision: Option<String>,
        wait_ms: Option<u64>,
    ) -> Result<JobStartResponse, CalibrAxpError> {
        let call = RunTool {
            name: name.into(),
            params,
            dry_run,
            expected_revision,
            wait_ms,
        };
        Ok(self.host.run_tool(session_id, call).await?)
    }

    /// Meta-tool 5 (`approve_job`): resolves a pending approval prompt on a paused destructive job.
    pub fn approve_job(
        &self,
        session_id: &SessionId,
        job_id: &JobId,
        approval_id: impl Into<String>,
        decision: ApprovalDecision,
        input: Option<Value>,
    ) -> Result<JobRespondResponse, CalibrAxpError> {
        Ok(self
            .host
            .approve_job(session_id, job_id, approval_id, decision, input)?)
    }

    /// Meta-tool 6 (`read_artifact`): reads a content-addressed binary artifact or byte range
    /// `[start, end_exclusive)` from the runtime's [`axp_core::ArtifactStore`].
    pub fn read_artifact(
        &self,
        artifact_id: &str,
        start: Option<u64>,
        end_exclusive: Option<u64>,
    ) -> Result<ArtifactSlice, CalibrAxpError> {
        Ok(self.host.read_artifact(artifact_id, start, end_exclusive)?)
    }
}
