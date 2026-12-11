//! `CalibrAxpHost` exposing the 6 thin LLM meta-tools (`find_tools`, `inspect_tools`,
//! `read_state`, `run_tool`, `approve_job`, `read_artifact`) and scoped session management.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use axp_core::{AxpRuntime, CapToken, CapabilitySet, SessionOptions};
use axp_proto::{
    ApprovalDecision, Capability, DescribeBatchResponse, EnforcementTier, IndexResponse, JobId,
    JobPayload, JobRespondResponse, JobStartRequest, JobStartResponse, SessionId,
    StateListResponse, StateReadBatchResponse,
};
use bytes::Bytes;
use calibr::ai::ViewportHost;
use calibr::model::CstDocument;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::activity::{ActivityBus, StudioActivityStateProvider};
use crate::controller::LiveStudioController;
use crate::engine::{ActiveViewSnapshot, CadSessionEngine, CameraCommand};
use crate::error::CalibrAxpError;
use crate::provider::{PathConfinement, all_calibr_capabilities, build_calibr_provider_with_roots};

/// Content-addressed artifact metadata paired with a zero-copy byte range slice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactSlice {
    /// Content-addressed lowercase SHA-256 hex digest.
    pub artifact_id: String,
    /// Media / MIME type (for example `"image/png"`).
    pub media_type: String,
    /// Total byte length of the stored artifact.
    pub total_byte_len: u64,
    /// Inclusive start byte offset of this slice.
    pub start: u64,
    /// Exclusive end byte offset of this slice.
    pub end_exclusive: u64,
    /// Raw bytes for `[start, end_exclusive)`.
    pub bytes: Vec<u8>,
}

/// In-process Calibr AXP host combining [`AxpRuntime`] and [`CadSessionEngine`] behind
/// the 6 thin LLM meta-tools and scoped session lifecycle APIs.
#[derive(Clone)]
pub struct CalibrAxpHost {
    runtime: AxpRuntime,
    engine: CadSessionEngine,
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
        let runtime = AxpRuntime::new();
        let engine = CadSessionEngine::new(doc, runtime.state().clone(), viewport)?;
        let provider = build_calibr_provider_with_roots(engine.clone(), confinement)?;
        runtime.register_provider(provider)?;
        Ok(Self { runtime, engine })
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

    /// Attaches or replaces the [`LiveStudioController`] on this host's [`CadSessionEngine`].
    pub fn attach_live_controller(&self, controller: impl Into<Option<LiveStudioController>>) {
        self.engine.set_live_controller(controller.into());
    }

    /// Attaches an [`ActivityBus`] to this host's [`axp_core::HostStateStore`] for live
    /// `state.subscribe` notifications and registers a lazy [`StudioActivityStateProvider`]
    /// serving `state://studio/*` and `state://host/presence`.
    pub fn attach_activity_bus(&self, bus: Arc<ActivityBus>) {
        let store = self.runtime.state().clone();
        bus.attach_state_store(store.clone());
        store.register_provider(
            "calibr.studio.activity",
            Arc::new(StudioActivityStateProvider::new(bus)),
        );
    }

    /// Borrows the underlying [`AxpRuntime`].
    pub fn runtime(&self) -> &AxpRuntime {
        &self.runtime
    }

    /// Borrows the authoritative [`CadSessionEngine`].
    pub fn engine(&self) -> &CadSessionEngine {
        &self.engine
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
        let caps = capabilities.unwrap_or_else(|| CapabilitySet::new(all_calibr_capabilities()));
        let workspace_path = workspace.as_ref().to_path_buf();
        let (sid, token) = self.runtime.open_session(
            &workspace_path,
            tier,
            caps,
            SessionOptions {
                allow_in_process_providers: true,
            },
        )?;
        self.engine.set_workspace_root(workspace_path).await;
        let rev_tag = self.engine.revision_tag().await;
        if let Some(session_arc) = self.runtime.sessions().get(&sid) {
            let mut guard = session_arc.write().unwrap_or_else(|p| p.into_inner());
            guard.current_revision = Some(rev_tag);
        }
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
        let (child_id, tier, token) = self.runtime.delegate_session(
            parent_id,
            capabilities,
            ttl_secs,
            allow_in_process_providers,
        )?;
        let rev_tag = self.engine.revision_tag().await;
        if let Some(session_arc) = self.runtime.sessions().get(&child_id) {
            let mut guard = session_arc.write().unwrap_or_else(|p| p.into_inner());
            guard.current_revision = Some(rev_tag);
        }
        Ok((child_id, tier, token))
    }

    /// Closes a live session and all delegated child sessions recursively, cancelling
    /// any running jobs and returning the number of cancelled jobs.
    pub fn close_session(&self, session_id: &SessionId) -> Result<usize, CalibrAxpError> {
        Ok(self.runtime.close_session(session_id)?)
    }

    /// Lists available host state URIs for `session_id`, optionally filtered by `prefix`.
    pub fn list_state(
        &self,
        session_id: &SessionId,
        prefix: Option<&str>,
    ) -> Result<StateListResponse, CalibrAxpError> {
        Ok(self.runtime.list_state(session_id, prefix)?)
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
            .runtime
            .index_filtered_with_query(session_id, namespace, query, cursor, limit)?)
    }

    /// Meta-tool 2 (`inspect_tools`): fetches signatures, JSON Schemas, and annotations on demand.
    pub fn inspect_tools(
        &self,
        session_id: &SessionId,
        names: &[String],
    ) -> Result<DescribeBatchResponse, CalibrAxpError> {
        Ok(self.runtime.describe_batch(session_id, names)?)
    }

    /// Meta-tool 3 (`read_state`): reads one or more live host state snapshots by URI.
    pub fn read_state(
        &self,
        session_id: &SessionId,
        uris: &[String],
    ) -> Result<StateReadBatchResponse, CalibrAxpError> {
        Ok(self.runtime.read_state_batch(session_id, uris)?)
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
        let req = JobStartRequest {
            session_id: session_id.clone(),
            cap_token: String::new(),
            payload: JobPayload::Capability {
                name: name.into(),
                params,
            },
            cwd: None,
            capabilities: Vec::new(),
            idempotency_key: None,
            dry_run,
            expected_revision,
            wait_ms,
        };
        Ok(self.runtime.start_job_response(&req).await?)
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
            .runtime
            .respond_approval(session_id, job_id, approval_id, decision, input)?)
    }

    /// Meta-tool 6 (`read_artifact`): reads a content-addressed binary artifact or byte range
    /// `[start, end_exclusive)` from the runtime's [`axp_core::ArtifactStore`].
    pub fn read_artifact(
        &self,
        artifact_id: &str,
        start: Option<u64>,
        end_exclusive: Option<u64>,
    ) -> Result<ArtifactSlice, CalibrAxpError> {
        let store = self.runtime.artifacts();
        let artifact = store
            .get(artifact_id)
            .ok_or_else(|| CalibrAxpError::ArtifactNotFound(artifact_id.to_owned()))?;
        let total = artifact.meta.byte_len;
        let range_start = start.unwrap_or(0);
        let range_end = end_exclusive.unwrap_or(total);
        let slice: Bytes = store
            .get_range(artifact_id, range_start, range_end)
            .ok_or_else(|| {
                CalibrAxpError::ArtifactNotFound(format!(
                    "invalid range [{range_start}, {range_end}) for artifact `{artifact_id}` (len {total})"
                ))
            })?;

        Ok(ArtifactSlice {
            artifact_id: artifact.meta.id,
            media_type: artifact.meta.media_type,
            total_byte_len: total,
            start: range_start,
            end_exclusive: range_end,
            bytes: slice.to_vec(),
        })
    }
}
