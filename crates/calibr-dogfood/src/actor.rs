//! Pure AXP `0.2.0` blind actor session and scripted driver.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;

use axp_client::Client;
use axp_proto::{
    CapabilityDetail, IndexEntry, IndexRequest, JobStartResponse, JobStatusProto, PROFILE_ARTIFACT,
    PROFILE_CORE, PROFILE_EXECUTION, PROFILE_STATE, PROTOCOL_VERSION, SessionAuditEvent,
    SessionAuditRequest, SessionAuditResponse, SessionCloseRequest, SessionId, SessionOpenRequest,
    StateListRequest, StateListResponse, StateReadRequest,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

use crate::scenario::ScenarioSpec;

const CALIBR_CAD_PROFILE: &str = "x-calibr.cad";
const CALIBR_CAD_PROFILE_VERSION: &str = "0.2";
const DEFAULT_TOOL_TIMEOUT_MS: u64 = 30_000;

/// Errors raised during blind AXP `0.2.0` discovery, handshake, or tool execution.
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

        let required_profiles = vec![
            PROFILE_CORE.to_owned(),
            PROFILE_EXECUTION.to_owned(),
            PROFILE_STATE.to_owned(),
            PROFILE_ARTIFACT.to_owned(),
            CALIBR_CAD_PROFILE.to_owned(),
        ];
        let mut profiles = BTreeMap::new();
        for profile in &required_profiles {
            profiles.insert(profile.clone(), vec![CALIBR_CAD_PROFILE_VERSION.to_owned()]);
        }

        let req = SessionOpenRequest {
            protocol_version: Some(PROTOCOL_VERSION.to_owned()),
            resources: None,
            profiles: Some(profiles),
            required_profiles: Some(required_profiles),
            ..SessionOpenRequest::default()
        };

        let opened = match bootstrap_token {
            Some(token) => client.open_session_with_token(&req, token).await?,
            None => client.open_session(&req).await?,
        };

        if opened.protocol_version.as_deref() != Some(PROTOCOL_VERSION) {
            return Err(ActorError::Handshake(format!(
                "negotiated protocol_version {:?}, expected {:?}",
                opened.protocol_version, PROTOCOL_VERSION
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
            let resp = self
                .client
                .index(&IndexRequest {
                    session_id: self.session_id.clone(),
                    cap_token: self.cap_token.clone(),
                    namespace: namespace.map(str::to_owned),
                    query: query.map(str::to_owned),
                    limit: None,
                    cursor,
                })
                .await?;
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
        let resp = self
            .client
            .list_state(&StateListRequest {
                session_id: self.session_id.clone(),
                cap_token: self.cap_token.clone(),
                prefix: prefix.map(str::to_owned),
            })
            .await?;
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
            .read_state(&StateReadRequest {
                session_id: self.session_id.clone(),
                cap_token: self.cap_token.clone(),
                uri: uri.to_owned(),
            })
            .await?;
        Ok(resp.value)
    }

    /// Invokes one AXP capability synchronously via `job.start` with `wait_ms`.
    ///
    /// # Errors
    ///
    /// Returns [`ActorError`] if transport submission fails.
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
        Ok(resp)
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
            .session_audit(&SessionAuditRequest {
                session_id: self.session_id.clone(),
                cap_token: self.cap_token.clone(),
            })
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
            .close_session(&SessionCloseRequest {
                session_id: self.session_id,
                cap_token: self.cap_token,
            })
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
    let resp = session.call_tool(capability, params.clone(), None).await?;
    let artifacts = resp
        .artifacts
        .iter()
        .map(|artifact| artifact.artifact_id.clone())
        .collect();
    let (ok, summary) = summarize_job_response(&resp);
    Ok(ToolCallRecord {
        capability: capability.to_owned(),
        params,
        ok,
        summary,
        artifacts,
    })
}

fn summarize_job_response(resp: &JobStartResponse) -> (bool, String) {
    match &resp.status {
        Some(JobStatusProto::Exited { code: 0 }) => {
            let summary = resp
                .result
                .as_ref()
                .and_then(|val| val.get("summary").and_then(Value::as_str))
                .unwrap_or("exited with code 0")
                .to_owned();
            (true, summary)
        }
        Some(JobStatusProto::Exited { code }) => {
            let detail = resp
                .result
                .as_ref()
                .and_then(|val| val.get("summary").and_then(Value::as_str))
                .map(str::to_owned)
                .unwrap_or_else(|| format!("exited with code {code}"));
            (false, detail)
        }
        Some(JobStatusProto::Failed { reason, .. }) => (false, reason.clone()),
        Some(JobStatusProto::Killed) => (false, "job killed".to_owned()),
        Some(JobStatusProto::AwaitingApproval {
            approval_id,
            summary,
        }) => (
            false,
            format!("awaiting approval ({approval_id}): {summary}"),
        ),
        other => (false, format!("non-terminal job status: {other:?}")),
    }
}
