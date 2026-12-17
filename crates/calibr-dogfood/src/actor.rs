//! Pure AXP `1.0.0` blind actor session and scripted driver.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;

use axp_client::Client;
use axp_proto::{
    ArtifactRef, CapabilityDetail, ErrorDetail, ErrorKind, IndexEntry, IndexRequest,
    JobAttachRequest, JobEventFrame, JobStartResponse, JobStatusProto, PROFILE_ARTIFACT,
    PROFILE_CORE, PROFILE_EXECUTION, PROFILE_STATE, PROTOCOL_VERSION_0_2, SessionAuditEvent,
    SessionAuditRequest, SessionAuditResponse, SessionCloseRequest, SessionId, SessionOpenRequest,
    StateListRequest, StateListResponse, StateReadRequest, parse_v1_minor,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

use crate::scenario::ScenarioSpec;

const CALIBR_CAD_PROFILE: &str = "x-calibr.cad";
const CALIBR_CAD_PROFILE_VERSION: &str = "1.0";
const DEFAULT_TOOL_TIMEOUT_MS: u64 = 30_000;

/// Errors raised during blind AXP `1.0.0` discovery, handshake, or tool execution.
#[derive(Debug, Error)]
pub enum ActorError {
    /// HTTP or JSON-RPC transport error from `axp-client`.
    #[error("AXP client error: {0}")]
    Client(#[from] axp_client::Error),
    /// Discovery or session negotiation rejected incompatible AXP capabilities.
    #[error("AXP handshake error: {0}")]
    Handshake(String),
    /// Tool execution or protocol payload violated expected AXP semantics.
    #[error("AXP protocol error: {0}")]
    Protocol(String),
    /// Blind actor driver failed to produce a valid trace.
    #[error("actor driver error: {0}")]
    Driver(String),
}

/// Recorded outcome of a single AXP capability invocation by a blind actor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCallRecord {
    /// Capability name passed to `job.start`.
    pub capability: String,
    /// JSON parameters sent to the capability.
    pub params: Value,
    /// `true` when the job exited cleanly with code `0`.
    pub ok: bool,
    /// Terminal job status or error summary.
    pub summary: String,
    /// Structured AXP error detail when the job failed with `JobStatusProto::Failed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_detail: Option<ErrorDetail>,
    /// Emitted AXP artifact identifiers returned by the job.
    pub artifacts: Vec<String>,
}

/// Complete deterministic trace emitted by a blind actor run over AXP `0.2.0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActorRunTrace {
    /// AXP session identifier assigned during `session.open`.
    pub session_id: SessionId,
    /// Scenario identifier executed during this run.
    pub scenario_id: String,
    /// Sorted capability names discovered via `axp.index`.
    pub discovered_capabilities: Vec<String>,
    /// Sorted host state URIs discovered via `state.list`.
    pub state_uris: Vec<String>,
    /// Ordered capability invocations performed by the actor.
    pub calls: Vec<ToolCallRecord>,
    /// Count of failed or non-zero-exit tool invocations during the run.
    pub retry_count: usize,
    /// Server-side `session.audit` events recorded for the actor session before closing.
    pub session_audit_events: Vec<SessionAuditEvent>,
}

/// Live AXP `0.2.0` protocol-only session handle with zero access to host internals.
#[derive(Clone)]
pub struct BlindActorSession {
    client: Client,
    session_id: SessionId,
    cap_token: String,
    discovery_title: String,
}

impl std::fmt::Debug for BlindActorSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlindActorSession")
            .field("session_id", &self.session_id)
            .field("cap_token", &"[REDACTED]")
            .field("discovery_title", &self.discovery_title)
            .finish()
    }
}

impl BlindActorSession {
    /// Connects to an AXP `0.2.0` endpoint at `base_url` and negotiates CAD profiles.
    ///
    /// # Errors
    ///
    /// Returns [`ActorError`] if endpoint discovery, session open, or profile negotiation fails.
    pub async fn connect(
        base_url: &str,
        bootstrap_token: Option<&str>,
    ) -> Result<Self, ActorError> {
        let client = Client::new(base_url)?;
        let discovery = client.discover().await?;
        if discovery.protocol != "axp" {
            return Err(ActorError::Handshake(format!(
                "unexpected discovery protocol `{}`, expected `axp`",
                discovery.protocol
            )));
        }

        let negotiated_version = axp_client::select_protocol_version_from_discovery(&discovery)
            .ok_or_else(|| {
                ActorError::Handshake(format!(
                    "discovery at `{base_url}` did not advertise a supported AXP protocol version (protocol_version={}, supported_versions={:?})",
                    discovery.protocol_version, discovery.supported_versions
                ))
            })?;
        let req = build_actor_session_open_request(&negotiated_version)?;

        let opened = match bootstrap_token {
            Some(token) => client.open_session_with_token(&req, token).await?,
            None => client.open_session(&req).await?,
        };

        if opened.protocol_version.as_deref() != Some(negotiated_version.as_str()) {
            return Err(ActorError::Handshake(format!(
                "negotiated protocol_version {:?}, expected {:?}",
                opened.protocol_version, negotiated_version
            )));
        }
        if !opened
            .profiles
            .as_ref()
            .is_some_and(|p| p.contains_key(CALIBR_CAD_PROFILE))
        {
            return Err(ActorError::Handshake(format!(
                "session.open did not negotiate required profile `{CALIBR_CAD_PROFILE}`"
            )));
        }

        Ok(Self {
            client,
            session_id: opened.session_id,
            cap_token: opened.cap_token,
            discovery_title: discovery.title,
        })
    }

    /// Returns the active AXP session identifier.
    #[must_use]
    pub const fn session_id(&self) -> &SessionId {
        &self.session_id
    }

    /// Returns the server title reported during AXP discovery.
    #[must_use]
    pub fn discovery_title(&self) -> &str {
        &self.discovery_title
    }

    /// Lists capabilities in the session catalog via paginated `axp.index`.
    ///
    /// # Errors
    ///
    /// Returns [`ActorError`] if `axp.index` fails.
    pub async fn index_capabilities(
        &self,
        namespace: Option<&str>,
        query: Option<&str>,
    ) -> Result<Vec<IndexEntry>, ActorError> {
        let mut entries = Vec::new();
        let mut cursor: Option<String> = None;
        loop {
            let mut req = IndexRequest::new(self.session_id.clone(), &self.cap_token);
            if let Some(ns) = namespace {
                req = req.with_namespace(ns);
            }
            if let Some(q) = query {
                req = req.with_query(q);
            }
            if let Some(c) = cursor {
                req = req.with_cursor(c);
            }
            let resp = self.client.index(&req).await?;
            entries.extend(resp.entries);
            match resp.next_cursor {
                Some(next) if !next.is_empty() => cursor = Some(next),
                _ => break,
            }
        }
        Ok(entries)
    }

    /// Fetches full signatures and JSON schemas for `names` via `axp.describe_batch`.
    ///
    /// # Errors
    ///
    /// Returns [`ActorError`] if `axp.describe_batch` fails.
    pub async fn describe_batch(
        &self,
        names: Vec<String>,
    ) -> Result<BTreeMap<String, CapabilityDetail>, ActorError> {
        let resp = self
            .client
            .describe_batch(&self.session_id, &self.cap_token, names)
            .await?;
        Ok(resp.capabilities)
    }

    /// Lists available host state URIs via `state.list`.
    ///
    /// # Errors
    ///
    /// Returns [`ActorError`] if `state.list` fails.
    pub async fn list_state(&self, prefix: Option<&str>) -> Result<StateListResponse, ActorError> {
        let mut req = StateListRequest::new(self.session_id.clone(), &self.cap_token);
        if let Some(p) = prefix {
            req = req.with_prefix(p);
        }
        let resp = self.client.list_state(&req).await?;
        Ok(resp)
    }

    /// Reads one host state JSON payload via `state.read`.
    ///
    /// # Errors
    ///
    /// Returns [`ActorError`] if `state.read` fails.
    pub async fn read_state(&self, uri: &str) -> Result<Value, ActorError> {
        let resp = self
            .client
            .read_state(&StateReadRequest::new(
                self.session_id.clone(),
                &self.cap_token,
                uri,
            ))
            .await?;
        Ok(resp.value)
    }

    /// Invokes one AXP capability synchronously via `job.start` with `wait_ms`,
    /// attaching to the `job.attach` SSE stream if the server returns a non-terminal status.
    ///
    /// # Errors
    ///
    /// Returns [`ActorError`] if transport submission or event streaming fails.
    pub async fn call_tool(
        &self,
        capability: &str,
        params: Value,
        timeout_ms: Option<u64>,
    ) -> Result<JobStartResponse, ActorError> {
        let resp = self
            .client
            .run_tool_sync(
                &self.session_id,
                &self.cap_token,
                capability,
                params,
                timeout_ms.unwrap_or(DEFAULT_TOOL_TIMEOUT_MS),
            )
            .await?;
        await_terminal_job_response(&self.client, &self.session_id, &self.cap_token, resp).await
    }

    /// Downloads raw artifact bytes and media type via `GET /artifacts/{id}`.
    ///
    /// # Errors
    ///
    /// Returns [`ActorError`] if artifact retrieval fails.
    pub async fn get_artifact(&self, artifact_id: &str) -> Result<(String, Vec<u8>), ActorError> {
        let artifact = self
            .client
            .get_artifact(&self.session_id, &self.cap_token, artifact_id)
            .await?;
        Ok(artifact)
    }

    /// Retrieves ordered server-side audit events via `session.audit`.
    ///
    /// # Errors
    ///
    /// Returns [`ActorError`] if `session.audit` fails.
    pub async fn session_audit(&self) -> Result<SessionAuditResponse, ActorError> {
        let audit = self
            .client
            .session_audit(&SessionAuditRequest::new(
                self.session_id.clone(),
                &self.cap_token,
            ))
            .await?;
        Ok(audit)
    }

    /// Closes this live AXP session cleanly via `session.close`.
    ///
    /// # Errors
    ///
    /// Returns [`ActorError`] if closing the session fails.
    pub async fn close(self) -> Result<(), ActorError> {
        let _ = self
            .client
            .close_session(&SessionCloseRequest::new(self.session_id, self.cap_token))
            .await?;
        Ok(())
    }
}

/// Pluggable blind actor strategy operating strictly through [`BlindActorSession`].
pub trait BlindActorDriver {
    /// Executes the scenario workflow against `session` and returns its recorded trace.
    fn run(
        &mut self,
        session: &BlindActorSession,
        scenario: &ScenarioSpec,
    ) -> impl Future<Output = Result<ActorRunTrace, ActorError>> + Send;
}

/// Single deterministic capability step in a [`ScriptedBlindActor`] plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScriptedStep {
    /// Capability name to invoke via AXP.
    pub capability: String,
    /// JSON parameter payload for the capability.
    pub params: Value,
    /// Whether to require `axp.describe_batch` inspection for this capability first.
    #[serde(default)]
    pub describe_first: bool,
}

/// Offline reproducible blind actor executing a pre-planned capability sequence over AXP.
#[derive(Debug, Clone, Default)]
pub struct ScriptedBlindActor {
    steps: Vec<ScriptedStep>,
}

impl ScriptedBlindActor {
    /// Creates a scripted blind actor from an ordered list of tool steps.
    #[must_use]
    pub const fn new(steps: Vec<ScriptedStep>) -> Self {
        Self { steps }
    }
}

impl BlindActorDriver for ScriptedBlindActor {
    async fn run(
        &mut self,
        session: &BlindActorSession,
        scenario: &ScenarioSpec,
    ) -> Result<ActorRunTrace, ActorError> {
        let index = session.index_capabilities(Some("calibr"), None).await?;
        let discovered_capabilities: BTreeSet<String> =
            index.into_iter().map(|entry| entry.name).collect();

        let state_list = session.list_state(None).await?;
        let state_uris: BTreeSet<String> = state_list.entries.into_iter().map(|s| s.uri).collect();

        let mut to_describe = BTreeSet::new();
        if scenario.initial_cst.is_some() {
            to_describe.insert("calibr.doc.apply_cst".to_owned());
        }
        for step in &self.steps {
            if step.describe_first || !discovered_capabilities.contains(&step.capability) {
                to_describe.insert(step.capability.clone());
            }
        }
        if !to_describe.is_empty() {
            let names: Vec<String> = to_describe.iter().cloned().collect();
            let details = session.describe_batch(names).await?;
            for required in &to_describe {
                if !details.contains_key(required) {
                    return Err(ActorError::Protocol(format!(
                        "capability `{required}` missing from axp.describe_batch response"
                    )));
                }
            }
        }

        let mut calls = Vec::new();
        let mut retry_count = 0usize;

        if let Some(initial_cst) = &scenario.initial_cst {
            let params = json!({
                "cst": initial_cst,
                "dry_run": false,
            });
            let record = execute_and_record(session, "calibr.doc.apply_cst", params).await?;
            if !record.ok {
                retry_count += 1;
            }
            calls.push(record);
        }

        for step in &self.steps {
            let record = execute_and_record(session, &step.capability, step.params.clone()).await?;
            if !record.ok {
                retry_count += 1;
            }
            calls.push(record);
        }

        let audit = session.session_audit().await?;

        Ok(ActorRunTrace {
            session_id: session.session_id().clone(),
            scenario_id: scenario.id.clone(),
            discovered_capabilities: discovered_capabilities.into_iter().collect(),
            state_uris: state_uris.into_iter().collect(),
            calls,
            retry_count,
            session_audit_events: audit.events,
        })
    }
}

/// Connects a [`BlindActorSession`], executes `driver`, and closes the session cleanly.
///
/// # Errors
///
/// Returns [`ActorError`] if connection, driver execution, or session close fails.
pub async fn run_blind_actor<D: BlindActorDriver>(
    base_url: &str,
    bootstrap_token: Option<&str>,
    scenario: &ScenarioSpec,
    driver: &mut D,
) -> Result<ActorRunTrace, ActorError> {
    let session = BlindActorSession::connect(base_url, bootstrap_token).await?;
    let run_result = driver.run(&session, scenario).await;
    let close_result = session.close().await;
    let trace = run_result?;
    close_result?;
    Ok(trace)
}

async fn execute_and_record(
    session: &BlindActorSession,
    capability: &str,
    params: Value,
) -> Result<ToolCallRecord, ActorError> {
    match session.call_tool(capability, params.clone(), None).await {
        Ok(resp) => {
            let artifacts = resp
                .artifacts
                .iter()
                .map(|artifact| artifact.artifact_id.clone())
                .collect();
            let (ok, summary, error_detail) = summarize_job_response(&resp);
            Ok(ToolCallRecord {
                capability: capability.to_owned(),
                params,
                ok,
                summary,
                error_detail,
                artifacts,
            })
        }
        Err(ActorError::Client(axp_client::Error::Rpc {
            code,
            message,
            data,
        })) => {
            let error_detail = extract_rpc_error_detail(data.as_ref());
            let summary = match &error_detail {
                Some(d) => format!(
                    "json-rpc error {code}: {message} ({})",
                    format_error_detail(d)
                ),
                None => format!("json-rpc error {code}: {message}"),
            };
            Ok(ToolCallRecord {
                capability: capability.to_owned(),
                params,
                ok: false,
                summary,
                error_detail,
                artifacts: Vec::new(),
            })
        }
        Err(err) => Err(err),
    }
}

async fn await_terminal_job_response(
    client: &Client,
    session_id: &SessionId,
    cap_token: &str,
    mut resp: JobStartResponse,
) -> Result<JobStartResponse, ActorError> {
    if !matches!(
        resp.status,
        None | Some(JobStatusProto::Pending | JobStatusProto::Running)
    ) {
        return Ok(resp);
    }

    let req = JobAttachRequest::new(session_id.clone(), cap_token, resp.job_id.clone());
    let mut stream = client.attach_job_events_stream(&req).await?;
    while let Some(frame) = stream.next_event().await? {
        if apply_job_event_frame(&mut resp, frame) {
            break;
        }
    }
    Ok(resp)
}

fn apply_job_event_frame(resp: &mut JobStartResponse, frame: JobEventFrame) -> bool {
    match frame {
        JobEventFrame::Result {
            value,
            revision,
            undo_token,
            ..
        } => {
            resp.result = Some(value);
            resp.revision = revision;
            resp.undo_token = undo_token;
            false
        }
        JobEventFrame::Artifact {
            artifact_id,
            media_type,
            byte_len,
            ..
        } => {
            if !resp.artifacts.iter().any(|a| a.artifact_id == artifact_id) {
                resp.artifacts
                    .push(ArtifactRef::new(artifact_id, media_type, byte_len));
            }
            false
        }
        JobEventFrame::AwaitingApproval {
            approval_id,
            summary,
            ..
        } => {
            resp.status = Some(JobStatusProto::AwaitingApproval {
                approval_id,
                summary,
            });
            true
        }
        JobEventFrame::Terminal { status, .. } => {
            resp.status = Some(status);
            true
        }
        JobEventFrame::Progress { .. } | JobEventFrame::Log { .. } | _ => false,
    }
}

fn extract_rpc_error_detail(data: Option<&Value>) -> Option<ErrorDetail> {
    let val = data?;
    if let Ok(detail) = serde_json::from_value::<ErrorDetail>(val.clone()) {
        return Some(detail);
    }
    if let Some(detail_val) = val.get("detail")
        && let Ok(detail) = serde_json::from_value::<ErrorDetail>(detail_val.clone())
    {
        return Some(detail);
    }
    if val.get("reason").and_then(Value::as_str).is_some() {
        let mut detail = ErrorDetail::new(ErrorKind::InvalidParams);
        detail.field_path = val
            .get("field_path")
            .and_then(Value::as_str)
            .map(str::to_owned);
        detail.details = Some(val.clone());
        return Some(detail);
    }
    None
}

fn build_actor_session_open_request(
    protocol_version: &str,
) -> Result<SessionOpenRequest, ActorError> {
    let (base, profile_version) = if parse_v1_minor(protocol_version).is_some() {
        (SessionOpenRequest::v1_0(), CALIBR_CAD_PROFILE_VERSION)
    } else if protocol_version == PROTOCOL_VERSION_0_2 {
        (SessionOpenRequest::v0_2(), "0.2")
    } else {
        return Err(ActorError::Handshake(format!(
            "unsupported AXP protocol_version `{protocol_version}`"
        )));
    };

    let required_profiles = vec![
        PROFILE_CORE.to_owned(),
        PROFILE_EXECUTION.to_owned(),
        PROFILE_STATE.to_owned(),
        PROFILE_ARTIFACT.to_owned(),
        CALIBR_CAD_PROFILE.to_owned(),
    ];
    let mut profiles = BTreeMap::new();
    for profile in &required_profiles {
        profiles.insert(profile.clone(), vec![profile_version.to_owned()]);
    }
    Ok(base
        .with_profiles(profiles)
        .with_required_profiles(required_profiles))
}

fn format_error_detail(detail: &ErrorDetail) -> String {
    let mut parts = vec![
        format!("kind={:?}", detail.kind),
        format!("retryable={}", detail.retryable),
    ];
    if let Some(field_path) = detail.field_path.as_deref() {
        parts.push(format!("field_path={field_path}"));
    }
    if let Some(reason) = detail
        .details
        .as_ref()
        .and_then(|v| v.get("reason"))
        .and_then(Value::as_str)
    {
        parts.push(format!("details.reason={reason}"));
    }
    parts.join(", ")
}

fn summarize_job_response(resp: &JobStartResponse) -> (bool, String, Option<ErrorDetail>) {
    match &resp.status {
        Some(JobStatusProto::Exited { code: 0 }) => {
            let summary = resp
                .result
                .as_ref()
                .and_then(|val| val.get("summary").and_then(Value::as_str))
                .unwrap_or("exited with code 0")
                .to_owned();
            (true, summary, None)
        }
        Some(JobStatusProto::Exited { code }) => {
            let detail = resp
                .result
                .as_ref()
                .and_then(|val| val.get("summary").and_then(Value::as_str))
                .map(str::to_owned)
                .unwrap_or_else(|| format!("exited with code {code}"));
            (false, detail, None)
        }
        Some(JobStatusProto::Failed { reason, detail }) => {
            let summary = match detail {
                Some(d) => format!("{reason} ({})", format_error_detail(d)),
                None => reason.clone(),
            };
            (false, summary, detail.clone())
        }
        Some(JobStatusProto::Killed) => (false, "job killed".to_owned(), None),
        Some(JobStatusProto::AwaitingApproval {
            approval_id,
            summary,
        }) => (
            false,
            format!("awaiting approval ({approval_id}): {summary}"),
            None,
        ),
        other => (false, format!("non-terminal job status: {other:?}"), None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axp_proto::{ErrorKind, JobId};

    #[test]
    fn actor_session_open_request_supports_v1_and_v0_2_fallback() -> Result<(), ActorError> {
        let v1 = build_actor_session_open_request("1.0.0")?;
        assert_eq!(v1.protocol_version.as_deref(), Some("1.0.0"));
        assert!(v1.resources.is_none());
        assert_eq!(
            v1.profiles
                .as_ref()
                .and_then(|p| p.get(CALIBR_CAD_PROFILE))
                .map(Vec::as_slice),
            Some(&["1.0".to_owned()][..])
        );

        let v02 = build_actor_session_open_request("0.2.0")?;
        assert_eq!(v02.protocol_version.as_deref(), Some("0.2.0"));
        assert_eq!(
            v02.profiles
                .as_ref()
                .and_then(|p| p.get(CALIBR_CAD_PROFILE))
                .map(Vec::as_slice),
            Some(&["0.2".to_owned()][..])
        );
        assert!(build_actor_session_open_request("0.1.0").is_err());
        Ok(())
    }

    #[test]
    fn summarize_job_response_captures_structured_error_detail() {
        let mut detail = ErrorDetail::new(ErrorKind::InvalidParams);
        detail.field_path = Some("/params/extra".to_owned());
        detail.details = Some(json!({ "reason": "unknown_field" }));
        let mut resp = JobStartResponse::new(JobId("job_1".to_owned()));
        resp.status = Some(JobStatusProto::Failed {
            reason: "strict validation failed".to_owned(),
            detail: Some(detail),
        });
        let (ok, summary, captured) = summarize_job_response(&resp);
        assert!(!ok);
        assert!(summary.contains("kind=InvalidParams"));
        assert!(summary.contains("field_path=/params/extra"));
        assert!(summary.contains("details.reason=unknown_field"));
        assert!(captured.is_some());
    }

    #[test]
    fn extract_rpc_error_detail_handles_strict_validate_and_error_detail_shapes() {
        let strict_data = json!({
            "reason": "unknown_field",
            "field_path": "/params/extra"
        });
        let extracted = extract_rpc_error_detail(Some(&strict_data));
        assert!(extracted.is_some());
        if let Some(d) = extracted {
            assert_eq!(d.kind, ErrorKind::InvalidParams);
            assert_eq!(d.field_path.as_deref(), Some("/params/extra"));
            assert_eq!(
                d.details
                    .as_ref()
                    .and_then(|v| v.get("reason"))
                    .and_then(Value::as_str),
                Some("unknown_field")
            );
        }

        let mut direct = ErrorDetail::new(ErrorKind::Forbidden);
        direct.field_path = Some("/capabilities".to_owned());
        if let Ok(direct_val) = serde_json::to_value(&direct) {
            let parsed = extract_rpc_error_detail(Some(&direct_val));
            assert_eq!(parsed.as_ref().map(|d| d.kind), Some(ErrorKind::Forbidden));
        }
    }

    #[test]
    fn apply_job_event_frame_collects_result_artifact_and_terminal_status() {
        let job_id = JobId("job_stream".to_owned());
        let mut resp = JobStartResponse::new(job_id.clone());
        resp.status = Some(JobStatusProto::Running);

        assert!(!apply_job_event_frame(
            &mut resp,
            JobEventFrame::Progress {
                job_id: job_id.clone(),
                seq: 1,
                ts_millis: 10,
                percent: 50.0,
                message: "halfway".to_owned(),
                metrics: None,
            }
        ));
        assert!(!apply_job_event_frame(
            &mut resp,
            JobEventFrame::Result {
                job_id: job_id.clone(),
                seq: 2,
                ts_millis: 20,
                value: json!({ "summary": "done" }),
                revision: Some("rev_1".to_owned()),
                undo_token: None,
            }
        ));
        assert!(!apply_job_event_frame(
            &mut resp,
            JobEventFrame::Artifact {
                job_id: job_id.clone(),
                seq: 3,
                ts_millis: 30,
                artifact_id: "a".repeat(64),
                media_type: "image/png".to_owned(),
                byte_len: 128,
                inline_base64: None,
            }
        ));
        assert!(apply_job_event_frame(
            &mut resp,
            JobEventFrame::Terminal {
                job_id,
                seq: 4,
                ts_millis: 40,
                status: JobStatusProto::Exited { code: 0 },
            }
        ));
        assert_eq!(resp.status, Some(JobStatusProto::Exited { code: 0 }));
        assert_eq!(resp.artifacts.len(), 1);
        assert_eq!(resp.revision.as_deref(), Some("rev_1"));
    }
}
