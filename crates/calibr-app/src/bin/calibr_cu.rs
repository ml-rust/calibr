//! Closed-loop computer-use CLI (`calibr-cu`) speaking pure AXP `0.2.0`
//! (`GET /` discovery, `POST /` JSON-RPC 2.0, `GET /state/subscribe` SSE, and
//! `calibr.ui.action` 1-RTT jobs) against a running `calibr-app --automation` instance.

use std::io::Write;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Duration, Instant};

use axp_proto::{
    ArtifactRef, DiscoveryDocument, ErrorDetail, JobAttachRequest, JobEventFrame, JobStartResponse,
    JobStatusProto, LocalEndpointManifest, SessionCloseRequest, SessionId, SessionOpenRequest,
    StateReadRequest, StateSubscribeRequest,
};
use calibr_app::CALIBR_LOCAL_APP_NAME;
use calibr_axp::{
    ActivitySnapshot, HOST_PRESENCE_URI, HostActor, HostPresence, STATE_URI_STUDIO_ACTIVITY,
    STATE_URI_STUDIO_STATE, STATE_URI_STUDIO_UI_TREE, StudioAction, StudioActionResult,
    StudioAutomationState, UiElementRect, UiTreeSnapshot,
};
use clap::{Args, Parser, Subcommand};
use serde::de::DeserializeOwned;
use serde_json::json;

const DEFAULT_ACTION_TIMEOUT_MS: u64 = 15_000;
const HEAVY_ACTION_TIMEOUT_MS: u64 = 120_000;

/// Closed-loop computer-use CLI for a running `calibr-app --automation` AXP endpoint.
#[derive(Debug, Parser)]
#[command(name = "calibr-cu", version, about)]
struct Cli {
    /// Optional path to a local AXP endpoint manifest JSON (defaults to AXP local discovery for `calibr`).
    #[arg(long, global = true)]
    manifest: Option<PathBuf>,

    /// Emit JSON output on stdout (enabled by default for all structured commands).
    #[arg(long, default_value_t = false)]
    json: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Fetch unauthenticated RFC 0000 L0 endpoint discovery metadata (`GET /`).
    Discover,
    /// Fetch cooperative host presence (`state://host/presence`).
    Presence,
    /// Fetch the live activity snapshot (`state://studio/activity`) and host presence (`state://host/presence`).
    Activity,
    /// Stream real-time AXP state change notifications as NDJSON (`GET /state/subscribe`).
    Watch {
        /// Optional starting sequence cursor (`from_seq`).
        #[arg(long)]
        since: Option<u64>,
        /// Optional state URI prefix filter (for example `state://studio/`).
        #[arg(long)]
        prefix: Option<String>,
    },
    /// Block until both human and AI actors are idle (optionally waiting for an Assistant response).
    WaitIdle {
        /// Maximum seconds to wait before timing out.
        #[arg(long, default_value_t = 180)]
        timeout_s: u64,
        /// Require an Assistant response update before returning.
        #[arg(long, default_value_t = false)]
        require_responded: bool,
        /// Optional starting activity sequence number (for example `before_seq` returned by `type --submit`).
        #[arg(long)]
        since: Option<u64>,
    },
    /// Capture a live viewport or full studio PNG screenshot via AXP `calibr.view.screenshot`.
    Screenshot {
        /// Output image file path.
        #[arg(long)]
        path: PathBuf,
        /// Capture target (`viewport` or `studio`).
        #[arg(long, default_value = "viewport", value_parser = ["viewport", "studio"])]
        mode: String,
        /// Optional screenshot width in pixels (defaults to 640).
        #[arg(long)]
        width: Option<u32>,
        /// Optional screenshot height in pixels (defaults to 480).
        #[arg(long)]
        height: Option<u32>,
    },
    /// Fetch the live semantic UI geometry tree (`state://studio/ui-tree`).
    UiTree,
    /// Fetch the current studio automation state (`state://studio/state`).
    State,
    /// Smoothly move the pointer to a semantic UI element and click it.
    Click {
        /// Semantic UI element identifier (for example `assistant.toggle` or `hud.iso`).
        semantic_id: String,
        /// Bypass the `state://host/presence` human-active safety check.
        #[arg(long, default_value_t = false)]
        force: bool,
    },
    /// Click a semantic UI input element, type text smoothly, and optionally press Return.
    Type {
        /// Semantic UI element identifier (for example `assistant.input`).
        semantic_id: String,
        /// Text to type into the focused element.
        text: String,
        /// Press `Return` after typing.
        #[arg(long, default_value_t = false)]
        submit: bool,
        /// Bypass the `state://host/presence` human-active safety check.
        #[arg(long, default_value_t = false)]
        force: bool,
    },
    /// Perform a smooth eased 3D viewport orbit drag anchored at `safe_open_center`.
    Orbit {
        /// Horizontal drag delta in physical pixels.
        #[arg(long, allow_hyphen_values = true)]
        dx: i32,
        /// Vertical drag delta in physical pixels.
        #[arg(long, allow_hyphen_values = true)]
        dy: i32,
        /// Number of interpolated pointer motion steps.
        #[arg(long, default_value_t = 24)]
        steps: u32,
        /// Bypass the `state://host/presence` human-active safety check.
        #[arg(long, default_value_t = false)]
        force: bool,
    },
    /// Perform a smooth eased 3D viewport pan drag anchored at `safe_open_center`.
    Pan {
        /// Horizontal drag delta in physical pixels.
        #[arg(long, allow_hyphen_values = true)]
        dx: i32,
        /// Vertical drag delta in physical pixels.
        #[arg(long, allow_hyphen_values = true)]
        dy: i32,
        /// Number of interpolated pointer motion steps.
        #[arg(long, default_value_t = 16)]
        steps: u32,
        /// Bypass the `state://host/presence` human-active safety check.
        #[arg(long, default_value_t = false)]
        force: bool,
    },
    /// Dispatch a live `StudioAction` via 1-RTT AXP `job.start` (`calibr.ui.action`).
    Action(ActionArgs),
}

#[derive(Debug, Args)]
struct ActionArgs {
    /// Raw JSON payload for any `StudioAction` variant.
    #[arg(long = "json", value_name = "RAW_JSON")]
    raw_json: Option<String>,
    /// Switch active workspace tab (`StudioAction::WorkspaceSet`).
    #[arg(long)]
    workspace: Option<String>,
    /// Switch active workflow profile (`StudioAction::ProfileSet`).
    #[arg(long)]
    profile: Option<String>,
    /// Invoke a Row 2 toolbar button by label (`StudioAction::ToolInvoke`).
    #[arg(long)]
    tool: Option<String>,
    /// Create a clean blank document initialized for a workspace (`StudioAction::DocNew`).
    #[arg(long)]
    new: Option<String>,
    /// Open a curated Start Hub sample by ID (`StudioAction::DocOpenSample`).
    #[arg(long)]
    sample: Option<String>,
    /// Open the right-inspector Feature Builder for a feature kind (`StudioAction::FeatureBuilderOpen`).
    #[arg(long)]
    feature: Option<String>,
    /// Apply the currently open Feature Builder (`StudioAction::FeatureBuilderApply`).
    #[arg(long, default_value_t = false)]
    feature_apply: bool,
    /// Close the currently open Feature Builder (`StudioAction::FeatureBuilderClose`).
    #[arg(long, default_value_t = false)]
    feature_close: bool,
    /// Execute a 2D drafting or 3D command-line string (`StudioAction::DraftingCommand`).
    #[arg(long)]
    drafting: Option<String>,
    /// Undo the most recent document mutation (`StudioAction::DocUndo`).
    #[arg(long, default_value_t = false)]
    undo: bool,
    /// Redo the most recently undone document mutation (`StudioAction::DocRedo`).
    #[arg(long, default_value_t = false)]
    redo: bool,
    /// Fit all visible geometry into the viewport (`StudioAction::ViewFit`).
    #[arg(long, default_value_t = false)]
    fit: bool,
    /// Open the Start / Home Hub overlay (`StudioAction::HubOpen`).
    #[arg(long, default_value_t = false)]
    hub_open: bool,
    /// Dismiss the Start / Home Hub overlay (`StudioAction::HubDismiss`).
    #[arg(long, default_value_t = false)]
    hub_dismiss: bool,
    /// Bypass the `state://host/presence` human-active safety check.
    #[arg(long, default_value_t = false)]
    force: bool,
    /// Action execution and HTTP request timeout in milliseconds (defaults to 120000 for heavy compute actions, 15000 otherwise).
    #[arg(long, value_name = "MS")]
    timeout_ms: Option<u64>,
}

fn resolve_action_args(args: &ActionArgs) -> Result<StudioAction, String> {
    let mut selected = Vec::new();
    if let Some(raw) = &args.raw_json {
        let parsed: StudioAction = serde_json::from_str(raw)
            .map_err(|err| format!("invalid --json StudioAction payload: {err}"))?;
        selected.push(parsed);
    }
    if let Some(workspace) = &args.workspace {
        selected.push(StudioAction::WorkspaceSet {
            workspace: workspace.clone(),
        });
    }
    if let Some(profile) = &args.profile {
        selected.push(StudioAction::ProfileSet {
            profile: profile.clone(),
        });
    }
    if let Some(label) = &args.tool {
        selected.push(StudioAction::ToolInvoke {
            label: label.clone(),
        });
    }
    if let Some(workspace) = &args.new {
        selected.push(StudioAction::DocNew {
            workspace: workspace.clone(),
        });
    }
    if let Some(sample_id) = &args.sample {
        selected.push(StudioAction::DocOpenSample {
            sample_id: sample_id.clone(),
        });
    }
    if let Some(kind) = &args.feature {
        selected.push(StudioAction::FeatureBuilderOpen { kind: kind.clone() });
    }
    if args.feature_apply {
        selected.push(StudioAction::FeatureBuilderApply);
    }
    if args.feature_close {
        selected.push(StudioAction::FeatureBuilderClose);
    }
    if let Some(command) = &args.drafting {
        selected.push(StudioAction::DraftingCommand {
            command: command.clone(),
        });
    }
    if args.undo {
        selected.push(StudioAction::DocUndo);
    }
    if args.redo {
        selected.push(StudioAction::DocRedo);
    }
    if args.fit {
        selected.push(StudioAction::ViewFit);
    }
    if args.hub_open {
        selected.push(StudioAction::HubOpen);
    }
    if args.hub_dismiss {
        selected.push(StudioAction::HubDismiss);
    }

    match selected.len() {
        0 => Err(concat!(
            "action requires exactly one flag: --json, --workspace, --profile, --tool, ",
            "--new, --sample, --feature, --feature-apply, --feature-close, --drafting, ",
            "--undo, --redo, --fit, --hub-open, or --hub-dismiss"
        )
        .to_owned()),
        1 => selected
            .into_iter()
            .next()
            .ok_or_else(|| "missing resolved action".to_owned()),
        count => Err(format!(
            "action flags are mutually exclusive; received {count} action selectors"
        )),
    }
}

const fn is_heavy_compute_action(action: &StudioAction) -> bool {
    matches!(
        action,
        StudioAction::SimGenerateMesh
            | StudioAction::SimRunFea
            | StudioAction::DesignStudyRun
            | StudioAction::RenderStudioRun { .. }
            | StudioAction::ExportExecute { .. }
            | StudioAction::CamGenerate { .. }
            | StudioAction::CamSimulateStock
            | StudioAction::SimRunCfd { .. }
            | StudioAction::SimRunMbd { .. }
            | StudioAction::MotionSimulate { .. }
            | StudioAction::DrawingGenerate { .. }
    )
}

fn resolve_action_timeout_ms(
    action: &StudioAction,
    timeout_ms: Option<u64>,
) -> Result<u64, String> {
    match timeout_ms {
        Some(0) => Err("--timeout-ms must be greater than 0".to_owned()),
        Some(ms) => Ok(ms),
        None => Ok(if is_heavy_compute_action(action) {
            HEAVY_ACTION_TIMEOUT_MS
        } else {
            DEFAULT_ACTION_TIMEOUT_MS
        }),
    }
}

fn validate_loopback_url(raw_url: &str) -> Result<(), String> {
    let rest = raw_url
        .strip_prefix("http://")
        .or_else(|| raw_url.strip_prefix("https://"))
        .ok_or_else(|| {
            format!("refusing non-HTTP(S) AXP endpoint URL '{raw_url}' before sending bearer token")
        })?;
    let authority = rest.split('/').next().unwrap_or("");
    if authority.is_empty()
        || authority.contains('@')
        || authority.contains('?')
        || authority.contains('#')
        || authority.contains('\\')
        || authority.chars().any(char::is_whitespace)
    {
        return Err(format!(
            "refusing AXP endpoint URL with invalid authority or credentials: '{raw_url}'"
        ));
    }
    let check_port = |port_str: &str| -> Result<(), String> {
        if port_str.is_empty()
            || !port_str.bytes().all(|b| b.is_ascii_digit())
            || port_str.parse::<u16>().is_err()
        {
            return Err(format!("invalid port in AXP endpoint URL '{raw_url}'"));
        }
        Ok(())
    };
    let host = if let Some(after_open) = authority.strip_prefix('[') {
        let Some((ipv6, suffix)) = after_open.split_once(']') else {
            return Err(format!(
                "malformed IPv6 host in AXP endpoint URL '{raw_url}'"
            ));
        };
        if let Some(port) = suffix.strip_prefix(':') {
            check_port(port)?;
        } else if !suffix.is_empty() {
            return Err(format!(
                "unexpected suffix after IPv6 host in AXP endpoint URL '{raw_url}'"
            ));
        }
        ipv6
    } else if let Some((h, port)) = authority.rsplit_once(':') {
        if h.contains(':') {
            return Err(format!(
                "unbracketed IPv6 host in AXP endpoint URL '{raw_url}'"
            ));
        }
        check_port(port)?;
        h
    } else {
        authority
    };
    let is_loopback = host.eq_ignore_ascii_case("localhost")
        || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback());
    if !is_loopback {
        return Err(format!(
            "refusing non-loopback AXP endpoint URL '{raw_url}' (host '{host}' is not loopback)"
        ));
    }
    Ok(())
}

fn validate_manifest(manifest: &LocalEndpointManifest) -> Result<(), String> {
    if manifest.protocol != "axp" {
        return Err(format!(
            "unsupported manifest protocol {:?}: expected \"axp\"",
            manifest.protocol
        ));
    }
    validate_loopback_url(&manifest.url)
}

#[derive(Clone)]
struct CuClient {
    client: axp_client::Client,
    manifest: LocalEndpointManifest,
}

#[derive(Clone)]
struct CuSession {
    client: axp_client::Client,
    session_id: SessionId,
    cap_token: String,
}

impl CuClient {
    fn from_manifest_with_timeout(
        manifest: LocalEndpointManifest,
        timeout_ms: Option<u64>,
    ) -> Result<Self, String> {
        validate_manifest(&manifest)?;
        let client = match timeout_ms {
            Some(ms) => axp_client::Client::builder(&manifest.url).and_then(|builder| {
                builder
                    .timeout(Duration::from_millis(ms.saturating_add(5_000)))
                    .build()
            }),
            None => axp_client::Client::new(&manifest.url),
        }
        .map_err(|err| format!("failed to build AXP client for '{}': {err}", manifest.url))?;
        Ok(Self { client, manifest })
    }

    fn from_manifest_path(path: &Path, timeout_ms: Option<u64>) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path).map_err(|err| {
            format!(
                "failed to read AXP manifest '{}': {err} (is calibr-app running with --automation?)",
                path.display()
            )
        })?;
        let manifest: LocalEndpointManifest = serde_json::from_str(&raw)
            .map_err(|err| format!("failed to parse AXP manifest '{}': {err}", path.display()))?;
        Self::from_manifest_with_timeout(manifest, timeout_ms)
    }

    fn discover_default(timeout_ms: Option<u64>) -> Result<Self, String> {
        let manifest = axp_client::discover_local(CALIBR_LOCAL_APP_NAME).map_err(|err| {
            format!(
                "failed to discover running Calibr AXP endpoint: {err} (is calibr-app running with --automation?)"
            )
        })?;
        Self::from_manifest_with_timeout(manifest, timeout_ms)
    }

    #[cfg(test)]
    fn discover_in(run_dir: &Path) -> Result<Self, String> {
        let manifest =
            axp_client::discover_local_in(run_dir, CALIBR_LOCAL_APP_NAME).map_err(|err| {
                format!(
                    "failed to discover Calibr AXP endpoint in '{}': {err}",
                    run_dir.display()
                )
            })?;
        Self::from_manifest_with_timeout(manifest, None)
    }

    fn resolve(manifest_path: Option<&Path>) -> Result<Self, String> {
        Self::resolve_with_timeout(manifest_path, None)
    }

    fn resolve_with_timeout(
        manifest_path: Option<&Path>,
        timeout_ms: Option<u64>,
    ) -> Result<Self, String> {
        match manifest_path {
            Some(path) => Self::from_manifest_path(path, timeout_ms),
            None => Self::discover_default(timeout_ms),
        }
    }

    async fn discover(&self) -> Result<DiscoveryDocument, String> {
        self.client
            .discover()
            .await
            .map_err(|err| format!("GET {} discovery failed: {err}", self.manifest.url))
    }

    async fn open_session(&self) -> Result<CuSession, String> {
        let negotiated_version = match axp_client::select_protocol_version_from_manifest(
            &self.manifest,
        ) {
            Some(version) => version,
            None => {
                let discovery = self.discover().await?;
                axp_client::select_protocol_version_from_discovery(&discovery).ok_or_else(|| {
                    format!(
                        "server at {} does not advertise a supported AXP protocol version (manifest={:?}, discovery={:?})",
                        self.manifest.url,
                        self.manifest.supported_versions,
                        discovery.supported_versions
                    )
                })?
            }
        };
        let req = build_session_open_request(&negotiated_version)?;
        let opened = match self.manifest.bootstrap_token.as_deref() {
            Some(token) => self.client.open_session_with_token(&req, token).await,
            None => self.client.open_session(&req).await,
        }
        .map_err(|err| format!("session.open failed against {}: {err}", self.manifest.url))?;
        if opened.protocol_version.as_deref() != Some(negotiated_version.as_str()) {
            return Err(format!(
                "session.open negotiated unsupported protocol_version {:?}, expected {:?}",
                opened.protocol_version, negotiated_version
            ));
        }
        if !opened
            .profiles
            .as_ref()
            .is_some_and(|p| p.contains_key(calibr_axp::CALIBR_CAD_PROFILE))
        {
            return Err(format!(
                "session.open did not negotiate required profile `{}`",
                calibr_axp::CALIBR_CAD_PROFILE
            ));
        }
        Ok(CuSession {
            client: self.client.clone(),
            session_id: opened.session_id,
            cap_token: opened.cap_token,
        })
    }

    async fn with_session<T, F, Fut>(&self, f: F) -> Result<T, String>
    where
        F: FnOnce(CuSession) -> Fut,
        Fut: Future<Output = Result<T, String>>,
    {
        let session = self.open_session().await?;
        let close_handle = session.clone();
        let outcome = f(session).await;
        let _ = close_handle.close().await;
        outcome
    }

    #[cfg(test)]
    async fn state(&self) -> Result<StudioAutomationState, String> {
        self.with_session(|sess| async move { sess.state().await })
            .await
    }

    #[cfg(test)]
    async fn presence(&self) -> Result<HostPresence, String> {
        self.with_session(|sess| async move { sess.presence().await })
            .await
    }

    #[cfg(test)]
    async fn post_action(&self, action: &StudioAction) -> Result<StudioActionResult, String> {
        let action = action.clone();
        let timeout_ms = resolve_action_timeout_ms(&action, None)?;
        self.with_session(|sess| async move { sess.post_action(&action, timeout_ms).await })
            .await
    }
}

impl CuSession {
    async fn close(&self) -> Result<(), String> {
        self.client
            .close_session(&SessionCloseRequest::new(
                self.session_id.clone(),
                self.cap_token.clone(),
            ))
            .await
            .map(|_| ())
            .map_err(|err| format!("session.close failed: {err}"))
    }

    async fn read_state_json<T: DeserializeOwned>(&self, uri: &str) -> Result<T, String> {
        let entry = self
            .client
            .read_state(&StateReadRequest::new(
                self.session_id.clone(),
                &self.cap_token,
                uri,
            ))
            .await
            .map_err(|err| format!("state.read `{uri}` failed: {err}"))?;
        serde_json::from_value(entry.value)
            .map_err(|err| format!("failed to decode state `{uri}` JSON: {err}"))
    }

    async fn state(&self) -> Result<StudioAutomationState, String> {
        self.read_state_json(STATE_URI_STUDIO_STATE).await
    }

    async fn ui_tree(&self) -> Result<UiTreeSnapshot, String> {
        self.read_state_json(STATE_URI_STUDIO_UI_TREE).await
    }

    async fn activity(&self) -> Result<ActivitySnapshot, String> {
        self.read_state_json(STATE_URI_STUDIO_ACTIVITY).await
    }

    async fn presence(&self) -> Result<HostPresence, String> {
        self.read_state_json(HOST_PRESENCE_URI).await
    }

    async fn subscribe_state(
        &self,
        prefix: Option<String>,
        from_seq: u64,
    ) -> Result<axp_client::StateSubscription, String> {
        let mut req = StateSubscribeRequest::new(self.session_id.clone(), &self.cap_token)
            .with_from_seq(from_seq);
        if let Some(prefix) = prefix {
            req = req.with_prefix(prefix);
        }
        self.client
            .subscribe_state(&req)
            .await
            .map_err(|err| format!("state.subscribe failed: {err}"))
    }

    async fn post_action(
        &self,
        action: &StudioAction,
        timeout_ms: u64,
    ) -> Result<StudioActionResult, String> {
        let params = serde_json::to_value(action)
            .map_err(|err| format!("failed to serialize StudioAction: {err}"))?;
        let resp = self
            .client
            .run_tool_sync(
                &self.session_id,
                &self.cap_token,
                "calibr.ui.action",
                params,
                timeout_ms,
            )
            .await
            .map_err(|err| format!("job.start calibr.ui.action failed: {err}"))?;
        let resp =
            await_terminal_job_response(&self.client, &self.session_id, &self.cap_token, resp)
                .await
                .map_err(|err| format!("job.attach calibr.ui.action failed: {err}"))?;

        match resp.status {
            Some(JobStatusProto::Exited { code: 0 }) => {
                let value = resp.result.ok_or_else(|| {
                    "calibr.ui.action exited cleanly without structured result".to_owned()
                })?;
                serde_json::from_value::<StudioActionResult>(value)
                    .map_err(|err| format!("failed to decode StudioActionResult: {err}"))
            }
            Some(JobStatusProto::Exited { code }) => {
                let detail = resp
                    .result
                    .as_ref()
                    .and_then(|v| serde_json::from_value::<StudioActionResult>(v.clone()).ok())
                    .map(|r| r.summary)
                    .unwrap_or_default();
                if detail.is_empty() {
                    Err(format!("calibr.ui.action exited with code {code}"))
                } else {
                    Err(format!(
                        "calibr.ui.action exited with code {code}: {detail}"
                    ))
                }
            }
            Some(JobStatusProto::Failed { reason, detail }) => Err(format_job_failed_error(
                "calibr.ui.action",
                &reason,
                detail.as_ref(),
            )),
            Some(JobStatusProto::Killed) => Err("calibr.ui.action job was killed".to_owned()),
            Some(JobStatusProto::AwaitingApproval {
                approval_id,
                summary,
            }) => Err(format!(
                "calibr.ui.action awaiting approval ({approval_id}): {summary}"
            )),
            other => Err(format!(
                "unexpected non-terminal status for calibr.ui.action: {other:?}"
            )),
        }
    }

    async fn capture_screenshot_to_writer<W: std::io::Write>(
        &self,
        mode: &str,
        width: Option<u32>,
        height: Option<u32>,
        timeout_ms: u64,
        writer: &mut W,
    ) -> Result<(serde_json::Value, String, u64), String> {
        if width == Some(0) || height == Some(0) {
            return Err("screenshot --width and --height must be greater than 0".to_owned());
        }
        let mut params = serde_json::Map::new();
        params.insert(
            "mode".to_owned(),
            serde_json::Value::String(mode.to_owned()),
        );
        if let Some(w) = width {
            params.insert("width".to_owned(), json!(w));
        }
        if let Some(h) = height {
            params.insert("height".to_owned(), json!(h));
        }
        let resp = self
            .client
            .run_tool_sync(
                &self.session_id,
                &self.cap_token,
                "calibr.view.screenshot",
                serde_json::Value::Object(params),
                timeout_ms,
            )
            .await
            .map_err(|err| format!("job.start calibr.view.screenshot failed: {err}"))?;
        let resp =
            await_terminal_job_response(&self.client, &self.session_id, &self.cap_token, resp)
                .await
                .map_err(|err| format!("job.attach calibr.view.screenshot failed: {err}"))?;

        match resp.status {
            Some(JobStatusProto::Exited { code: 0 }) => {
                let result = resp.result.ok_or_else(|| {
                    "calibr.view.screenshot exited cleanly without structured result".to_owned()
                })?;
                let artifact_id = result
                    .get("artifact_id")
                    .and_then(serde_json::Value::as_str)
                    .or_else(|| resp.artifacts.first().map(|a| a.artifact_id.as_str()))
                    .ok_or_else(|| "calibr.view.screenshot result missing artifact_id".to_owned())?
                    .to_owned();
                let (media_type, byte_len) = self
                    .client
                    .download_artifact_to_writer(
                        &self.session_id,
                        &self.cap_token,
                        &artifact_id,
                        writer,
                    )
                    .await
                    .map_err(|err| format!("GET /artifacts/{artifact_id} failed: {err}"))?;
                Ok((result, media_type, byte_len))
            }
            Some(JobStatusProto::Exited { code }) => {
                Err(format!("calibr.view.screenshot exited with code {code}"))
            }
            Some(JobStatusProto::Failed { reason, detail }) => Err(format_job_failed_error(
                "calibr.view.screenshot",
                &reason,
                detail.as_ref(),
            )),
            Some(JobStatusProto::Killed) => Err("calibr.view.screenshot job was killed".to_owned()),
            Some(JobStatusProto::AwaitingApproval {
                approval_id,
                summary,
            }) => Err(format!(
                "calibr.view.screenshot awaiting approval ({approval_id}): {summary}"
            )),
            other => Err(format!(
                "unexpected non-terminal status for calibr.view.screenshot: {other:?}"
            )),
        }
    }
}

fn build_session_open_request(protocol_version: &str) -> Result<SessionOpenRequest, String> {
    let (base, profile_version) = if axp_proto::parse_v1_minor(protocol_version).is_some() {
        (SessionOpenRequest::v1_0(), "1.0")
    } else if protocol_version == axp_proto::PROTOCOL_VERSION_0_2 {
        (SessionOpenRequest::v0_2(), "0.2")
    } else {
        return Err(format!(
            "unsupported AXP protocol_version `{protocol_version}`"
        ));
    };

    let required_profiles = vec![
        "axp.core".to_owned(),
        "axp.execution".to_owned(),
        "axp.state".to_owned(),
        "axp.artifact".to_owned(),
        calibr_axp::CALIBR_CAD_PROFILE.to_owned(),
    ];
    let mut profiles = std::collections::BTreeMap::new();
    for profile in &required_profiles {
        profiles.insert(profile.clone(), vec![profile_version.to_owned()]);
    }
    Ok(base
        .with_profiles(profiles)
        .with_required_profiles(required_profiles))
}

async fn await_terminal_job_response(
    client: &axp_client::Client,
    session_id: &SessionId,
    cap_token: &str,
    mut resp: JobStartResponse,
) -> Result<JobStartResponse, axp_client::Error> {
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

fn format_job_failed_error(capability: &str, reason: &str, detail: Option<&ErrorDetail>) -> String {
    let Some(detail) = detail else {
        return format!("{capability} failed: {reason}");
    };
    let mut parts = vec![
        format!("kind={:?}", detail.kind),
        format!("retryable={}", detail.retryable),
    ];
    if let Some(field_path) = detail.field_path.as_deref() {
        parts.push(format!("field_path={field_path}"));
    }
    if let Some(detail_reason) = detail
        .details
        .as_ref()
        .and_then(|v| v.get("reason"))
        .and_then(serde_json::Value::as_str)
    {
        parts.push(format!("details.reason={detail_reason}"));
    }
    format!("{capability} failed: {reason} ({})", parts.join(", "))
}

fn print_pretty_json<T: serde::Serialize>(value: &T) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|err| format!("JSON serialization failed: {err}"))?;
    println!("{text}");
    Ok(())
}

fn ensure_human_idle(presence: &HostPresence, force: bool) -> Result<(), String> {
    if presence.actor == HostActor::Human && presence.busy && !force {
        return Err(
            "human user is currently active (state://host/presence actor=human); wait until idle or pass --force"
                .to_owned(),
        );
    }
    Ok(())
}

fn resolve_element<'a>(
    tree: &'a UiTreeSnapshot,
    semantic_id: &str,
) -> Result<&'a UiElementRect, String> {
    let elem = tree
        .elements
        .iter()
        .find(|el| el.id == semantic_id)
        .ok_or_else(|| {
            format!("semantic element '{semantic_id}' not found in {STATE_URI_STUDIO_UI_TREE}")
        })?;
    if !elem.visible {
        return Err(format!("semantic element '{semantic_id}' is not visible"));
    }
    if !elem.enabled {
        return Err(format!("semantic element '{semantic_id}' is disabled"));
    }
    Ok(elem)
}

fn rect_center(rect: [i32; 4]) -> [i32; 2] {
    [rect[0] + rect[2] / 2, rect[1] + rect[3] / 2]
}

fn ease_in_out_cubic(t: f64) -> f64 {
    let clamped = t.clamp(0.0, 1.0);
    if clamped < 0.5 {
        4.0 * clamped * clamped * clamped
    } else {
        1.0 - (-2.0 * clamped + 2.0).powi(3) / 2.0
    }
}

fn run_xdotool(args: &[&str]) -> Result<String, String> {
    let output = Command::new("xdotool")
        .args(args)
        .output()
        .map_err(|err| format!("failed to execute xdotool {args:?}: {err}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "xdotool {args:?} exited with {}: {}",
            output.status,
            stderr.trim()
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn current_mouse_pos() -> Option<[i32; 2]> {
    let out = run_xdotool(&["getmouselocation", "--shell"]).ok()?;
    let mut x = None;
    let mut y = None;
    for line in out.lines() {
        if let Some(v) = line.strip_prefix("X=") {
            x = v.trim().parse::<i32>().ok();
        } else if let Some(v) = line.strip_prefix("Y=") {
            y = v.trim().parse::<i32>().ok();
        }
    }
    Some([x?, y?])
}

async fn smooth_move_pointer(target: [i32; 2], steps: u32) -> Result<(), String> {
    let start = current_mouse_pos().unwrap_or(target);
    let total_steps = steps.max(1);
    for i in 1..=total_steps {
        let t = ease_in_out_cubic(f64::from(i) / f64::from(total_steps));
        let x = (f64::from(start[0]) + f64::from(target[0] - start[0]) * t).round() as i32;
        let y = (f64::from(start[1]) + f64::from(target[1] - start[1]) * t).round() as i32;
        let xs = x.to_string();
        let ys = y.to_string();
        run_xdotool(&["mousemove", &xs, &ys])?;
        tokio::time::sleep(Duration::from_millis(8)).await;
    }
    Ok(())
}

/// Resolves `(mouse_button, optional_x11_modifier)` for orbit or pan under `nav_preset`.
fn resolve_nav_drag_binding(
    nav_preset: &str,
    is_pan: bool,
) -> (&'static str, Option<&'static str>) {
    if is_pan {
        match nav_preset {
            "Calibr" | "RightDrag" | "ShiftMiddleOrbit" => ("2", None),
            "ClassicCad" => ("2", Some("Control_L")),
            "AltLeftOrbit" => ("2", Some("Alt_L")),
            _ => ("2", Some("Shift_L")),
        }
    } else {
        match nav_preset {
            "Calibr" | "RightDrag" => ("3", None),
            "ShiftMiddleOrbit" => ("2", Some("Shift_L")),
            "AltLeftOrbit" => ("1", Some("Alt_L")),
            _ => ("2", None),
        }
    }
}

async fn smooth_drag(
    origin: [i32; 2],
    dx: i32,
    dy: i32,
    steps: u32,
    button: &str,
    modifier: Option<&str>,
) -> Result<(), String> {
    smooth_move_pointer(origin, 10).await?;
    if let Some(mod_key) = modifier {
        run_xdotool(&["keydown", mod_key])?;
    }
    let mut button_down = false;
    let drag_res = async {
        run_xdotool(&["mousedown", button])?;
        button_down = true;
        let total_steps = steps.max(1);
        for i in 1..=total_steps {
            let t = ease_in_out_cubic(f64::from(i) / f64::from(total_steps));
            let x = (f64::from(origin[0]) + f64::from(dx) * t).round() as i32;
            let y = (f64::from(origin[1]) + f64::from(dy) * t).round() as i32;
            let xs = x.to_string();
            let ys = y.to_string();
            run_xdotool(&["mousemove", &xs, &ys])?;
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        Ok::<(), String>(())
    }
    .await;
    let up_res = if button_down {
        run_xdotool(&["mouseup", button]).map(|_| ())
    } else {
        Ok(())
    };
    if let Some(mod_key) = modifier {
        let _ = run_xdotool(&["keyup", mod_key]);
    }
    drag_res.and(up_res)
}

fn screenshot_timeout_ms(mode: &str) -> u64 {
    if mode == "studio" {
        HEAVY_ACTION_TIMEOUT_MS
    } else {
        DEFAULT_ACTION_TIMEOUT_MS
    }
}

async fn capture_screenshot_to_path(
    session: &CuSession,
    path: &Path,
    mode: &str,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<serde_json::Value, String> {
    let timeout_ms = screenshot_timeout_ms(mode);
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|err| {
            format!(
                "failed to create screenshot directory '{}': {err}",
                parent.display()
            )
        })?;
    }
    let file = std::fs::File::create(path)
        .map_err(|err| format!("failed to create screenshot '{}': {err}", path.display()))?;
    let mut writer = std::io::BufWriter::new(file);
    let (meta, media_type, byte_len) = session
        .capture_screenshot_to_writer(mode, width, height, timeout_ms, &mut writer)
        .await?;
    std::io::Write::flush(&mut writer)
        .map_err(|err| format!("failed to flush screenshot '{}': {err}", path.display()))?;
    Ok(json!({
        "ok": true,
        "action": "screenshot",
        "path": path,
        "mode": meta.get("mode").and_then(serde_json::Value::as_str).unwrap_or(mode),
        "artifact_id": meta.get("artifact_id"),
        "media_type": media_type,
        "byte_len": byte_len,
        "width": meta.get("width"),
        "height": meta.get("height"),
    }))
}

async fn cmd_screenshot(
    session: &CuSession,
    path: &Path,
    mode: &str,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<(), String> {
    let summary = capture_screenshot_to_path(session, path, mode, width, height).await?;
    print_pretty_json(&summary)
}

async fn cmd_watch(
    session: &CuSession,
    since: Option<u64>,
    prefix: Option<String>,
) -> Result<(), String> {
    let mut stream = session.subscribe_state(prefix, since.unwrap_or(0)).await?;
    let mut stdout = std::io::stdout();
    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                return Ok(());
            }
            evt = stream.next_event() => {
                match evt {
                    Ok(Some(change)) => {
                        let line = serde_json::to_string(&change)
                            .map_err(|err| format!("failed to serialize state event: {err}"))?;
                        writeln!(stdout, "{line}")
                            .map_err(|err| format!("stdout write failed: {err}"))?;
                        let _ = stdout.flush();
                    }
                    Ok(None) => return Ok(()),
                    Err(err) => return Err(format!("state.subscribe SSE stream failed: {err}")),
                }
            }
        }
    }
}

async fn sample_idle_state(
    session: &CuSession,
    initial_reply: Option<&str>,
    baseline_activity_seq: u64,
) -> Result<(HostPresence, ActivitySnapshot, StudioAutomationState, bool), String> {
    let presence = session.presence().await?;
    let activity = session.activity().await?;
    let state = session.state().await?;
    let responded_now = (state.last_assistant_reply.as_deref() != initial_reply
        && state.last_assistant_reply.is_some())
        || (activity.last_seq > baseline_activity_seq && !activity.ai_active && !presence.busy);
    Ok((presence, activity, state, responded_now))
}

async fn cmd_wait_idle(
    session: &CuSession,
    timeout_s: u64,
    require_responded: bool,
    since: Option<u64>,
) -> Result<(), String> {
    let deadline = Instant::now() + Duration::from_secs(timeout_s);
    let initial_presence = session.presence().await?;
    let initial_activity = session.activity().await?;
    let initial_state = session.state().await?;

    if !require_responded
        && !initial_presence.busy
        && !initial_activity.ai_active
        && !initial_activity.human_active
    {
        return print_pretty_json(&json!({
            "presence": initial_presence,
            "activity": initial_activity,
            "state": initial_state,
        }));
    }

    let initial_reply = initial_state.last_assistant_reply.clone();
    let baseline_activity_seq = since.unwrap_or(initial_activity.last_seq);
    let mut seen_responded = false;
    let mut stream = session.subscribe_state(None, 0).await?;
    let mut poll_interval = tokio::time::interval(Duration::from_millis(400));

    loop {
        let now = Instant::now();
        if now >= deadline {
            return Err(format!("timed out after {timeout_s}s waiting for idle"));
        }
        let remaining = deadline.saturating_duration_since(now);

        let stream_ended = tokio::select! {
            _ = tokio::time::sleep(remaining) => {
                return Err(format!("timed out after {timeout_s}s waiting for idle"));
            }
            _ = poll_interval.tick() => false,
            evt = stream.next_event() => match evt {
                Ok(Some(_)) => false,
                Ok(None) => true,
                Err(err) => return Err(format!("state.subscribe SSE stream failed: {err}")),
            }
        };

        let (presence, activity, state, responded_now) =
            sample_idle_state(session, initial_reply.as_deref(), baseline_activity_seq).await?;
        if responded_now {
            seen_responded = true;
        }
        if (!require_responded || seen_responded)
            && !presence.busy
            && !activity.ai_active
            && !activity.human_active
        {
            return print_pretty_json(&json!({
                "presence": presence,
                "activity": activity,
                "state": state,
            }));
        }
        if stream_ended {
            return Err("state.subscribe SSE stream closed before studio became idle".to_owned());
        }
    }
}

async fn run() -> Result<(), String> {
    let cli = Cli::parse();
    let manifest_opt = cli.manifest.as_deref();

    match cli.command {
        Commands::Screenshot {
            path,
            mode,
            width,
            height,
        } => {
            let client =
                CuClient::resolve_with_timeout(manifest_opt, Some(screenshot_timeout_ms(&mode)))?;
            client
                .with_session(|sess| async move {
                    cmd_screenshot(&sess, &path, &mode, width, height).await
                })
                .await
        }
        Commands::Discover => {
            let client = CuClient::resolve(manifest_opt)?;
            let doc = client.discover().await?;
            print_pretty_json(&doc)
        }
        Commands::Presence => {
            let client = CuClient::resolve(manifest_opt)?;
            let presence = client
                .with_session(|sess| async move { sess.presence().await })
                .await?;
            print_pretty_json(&presence)
        }
        Commands::Activity => {
            let client = CuClient::resolve(manifest_opt)?;
            let payload = client
                .with_session(|sess| async move {
                    let activity = sess.activity().await?;
                    let presence = sess.presence().await?;
                    Ok(json!({
                        "activity": activity,
                        "presence": presence,
                    }))
                })
                .await?;
            print_pretty_json(&payload)
        }
        Commands::Watch { since, prefix } => {
            let client = CuClient::resolve(manifest_opt)?;
            client
                .with_session(|sess| async move { cmd_watch(&sess, since, prefix).await })
                .await
        }
        Commands::WaitIdle {
            timeout_s,
            require_responded,
            since,
        } => {
            let client = CuClient::resolve(manifest_opt)?;
            client
                .with_session(|sess| async move {
                    cmd_wait_idle(&sess, timeout_s, require_responded, since).await
                })
                .await
        }
        Commands::UiTree => {
            let client = CuClient::resolve(manifest_opt)?;
            let tree = client
                .with_session(|sess| async move { sess.ui_tree().await })
                .await?;
            print_pretty_json(&tree)
        }
        Commands::State => {
            let client = CuClient::resolve(manifest_opt)?;
            let state = client
                .with_session(|sess| async move { sess.state().await })
                .await?;
            print_pretty_json(&state)
        }
        Commands::Click { semantic_id, force } => {
            let client = CuClient::resolve(manifest_opt)?;
            let pt = client
                .with_session(|sess| {
                    let target_id = semantic_id.clone();
                    async move {
                        let presence = sess.presence().await?;
                        ensure_human_idle(&presence, force)?;
                        let tree = sess.ui_tree().await?;
                        let elem = resolve_element(&tree, &target_id)?;
                        Ok(rect_center(elem.rect_physical))
                    }
                })
                .await?;
            smooth_move_pointer(pt, 14).await?;
            run_xdotool(&["click", "1"])?;
            print_pretty_json(&json!({
                "ok": true,
                "action": "click",
                "target_id": semantic_id,
                "point": pt,
            }))
        }
        Commands::Type {
            semantic_id,
            text,
            submit,
            force,
        } => {
            let client = CuClient::resolve(manifest_opt)?;
            client
                .with_session(|sess| async move {
                    let presence = sess.presence().await?;
                    ensure_human_idle(&presence, force)?;
                    let tree = sess.ui_tree().await?;
                    let elem = resolve_element(&tree, &semantic_id)?;
                    let pt = rect_center(elem.rect_physical);
                    smooth_move_pointer(pt, 14).await?;
                    run_xdotool(&["click", "1"])?;
                    tokio::time::sleep(Duration::from_millis(60)).await;
                    let before_seq = sess.activity().await?.last_seq;
                    run_xdotool(&["type", "--delay", "18", "--clearmodifiers", "--", &text])?;
                    if submit {
                        tokio::time::sleep(Duration::from_millis(40)).await;
                        run_xdotool(&["key", "Return"])?;
                    }
                    print_pretty_json(&json!({
                        "ok": true,
                        "action": "type",
                        "target_id": semantic_id,
                        "point": pt,
                        "submitted": submit,
                        "before_seq": before_seq,
                    }))
                })
                .await
        }
        Commands::Orbit {
            dx,
            dy,
            steps,
            force,
        } => {
            let client = CuClient::resolve(manifest_opt)?;
            let (nav_preset, origin) = client
                .with_session(|sess| async move {
                    let presence = sess.presence().await?;
                    ensure_human_idle(&presence, force)?;
                    let state = sess.state().await?;
                    let tree = sess.ui_tree().await?;
                    Ok((state.nav_preset, tree.safe_open_center))
                })
                .await?;
            let (button, modifier) = resolve_nav_drag_binding(&nav_preset, false);
            smooth_drag(origin, dx, dy, steps, button, modifier).await?;
            print_pretty_json(&json!({
                "ok": true,
                "action": "orbit",
                "nav_preset": nav_preset,
                "origin": origin,
                "dx": dx,
                "dy": dy,
                "steps": steps,
            }))
        }
        Commands::Pan {
            dx,
            dy,
            steps,
            force,
        } => {
            let client = CuClient::resolve(manifest_opt)?;
            let (nav_preset, origin) = client
                .with_session(|sess| async move {
                    let presence = sess.presence().await?;
                    ensure_human_idle(&presence, force)?;
                    let state = sess.state().await?;
                    let tree = sess.ui_tree().await?;
                    Ok((state.nav_preset, tree.safe_open_center))
                })
                .await?;
            let (button, modifier) = resolve_nav_drag_binding(&nav_preset, true);
            smooth_drag(origin, dx, dy, steps, button, modifier).await?;
            print_pretty_json(&json!({
                "ok": true,
                "action": "pan",
                "nav_preset": nav_preset,
                "origin": origin,
                "dx": dx,
                "dy": dy,
                "steps": steps,
            }))
        }
        Commands::Action(args) => {
            let action = resolve_action_args(&args)?;
            let timeout_ms = resolve_action_timeout_ms(&action, args.timeout_ms)?;
            let client = CuClient::resolve_with_timeout(manifest_opt, Some(timeout_ms))?;
            let result = client
                .with_session(|sess| async move {
                    let presence = sess.presence().await?;
                    ensure_human_idle(&presence, args.force)?;
                    sess.post_action(&action, timeout_ms).await
                })
                .await?;
            print_pretty_json(&result)
        }
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("calibr-cu error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_manifest(protocol: &str, url: &str) -> LocalEndpointManifest {
        LocalEndpointManifest::new(
            protocol,
            axp_proto::PROTOCOL_VERSION,
            CALIBR_LOCAL_APP_NAME,
            std::process::id(),
            1,
            url,
        )
        .with_supported_versions(vec![
            axp_proto::PROTOCOL_VERSION_0_2.to_owned(),
            axp_proto::PROTOCOL_VERSION.to_owned(),
        ])
        .with_bootstrap_token("ct_test_token")
        .with_title("Calibr Studio")
    }

    #[test]
    fn validate_manifest_accepts_loopback_axp_and_rejects_invalid() {
        assert!(validate_manifest(&sample_manifest("axp", "http://127.0.0.1:41234")).is_ok());
        assert!(validate_manifest(&sample_manifest("axp", "http://localhost:8080/")).is_ok());
        assert!(validate_manifest(&sample_manifest("axp", "http://[::1]:8080")).is_ok());

        assert!(validate_manifest(&sample_manifest("http", "http://127.0.0.1:41234")).is_err());
        assert!(validate_manifest(&sample_manifest("axp", "http://192.168.1.10:8080")).is_err());
        assert!(
            validate_manifest(&sample_manifest("axp", "http://evil.example.com:8080")).is_err()
        );
        assert!(
            validate_manifest(&sample_manifest("axp", "http://127.0.0.1.evil.com:8080")).is_err()
        );
        assert!(
            validate_manifest(&sample_manifest("axp", "http://user:pass@127.0.0.1:8080")).is_err()
        );
        assert!(validate_manifest(&sample_manifest("axp", "file:///etc/passwd")).is_err());
    }

    #[test]
    fn protocol_negotiation_and_error_detail_formatting_cover_v1_and_v0_2() -> Result<(), String> {
        let v1_manifest = sample_manifest("axp", "http://127.0.0.1:41234");
        assert_eq!(
            axp_client::select_protocol_version_from_manifest(&v1_manifest).as_deref(),
            Some("1.0.0")
        );
        let v1_req = build_session_open_request("1.0.0")?;
        assert_eq!(v1_req.protocol_version.as_deref(), Some("1.0.0"));
        assert_eq!(
            v1_req
                .profiles
                .as_ref()
                .and_then(|p| p.get(calibr_axp::CALIBR_CAD_PROFILE))
                .map(Vec::as_slice),
            Some(&["1.0".to_owned()][..])
        );

        let v02_manifest = LocalEndpointManifest::new(
            "axp",
            axp_proto::PROTOCOL_VERSION_0_2,
            CALIBR_LOCAL_APP_NAME,
            std::process::id(),
            1,
            "http://127.0.0.1:41234",
        )
        .with_supported_versions(vec![axp_proto::PROTOCOL_VERSION_0_2.to_owned()]);
        assert_eq!(
            axp_client::select_protocol_version_from_manifest(&v02_manifest).as_deref(),
            Some("0.2.0")
        );
        let v02_req = build_session_open_request("0.2.0")?;
        assert_eq!(v02_req.protocol_version.as_deref(), Some("0.2.0"));
        assert_eq!(
            v02_req
                .profiles
                .as_ref()
                .and_then(|p| p.get(calibr_axp::CALIBR_CAD_PROFILE))
                .map(Vec::as_slice),
            Some(&["0.2".to_owned()][..])
        );
        assert!(build_session_open_request("0.1.0").is_err());

        let mut detail = ErrorDetail::new(axp_proto::ErrorKind::InvalidParams);
        detail.retryable = false;
        detail.field_path = Some("/params/extra".to_owned());
        detail.details = Some(json!({ "reason": "unknown_field" }));
        let msg = format_job_failed_error("calibr.ui.action", "validation failed", Some(&detail));
        assert!(msg.contains("kind=InvalidParams"));
        assert!(msg.contains("retryable=false"));
        assert!(msg.contains("field_path=/params/extra"));
        assert!(msg.contains("details.reason=unknown_field"));

        let job_id = axp_proto::JobId("job_cu".to_owned());
        let mut resp = JobStartResponse::new(job_id.clone());
        resp.status = Some(JobStatusProto::Running);
        assert!(!apply_job_event_frame(
            &mut resp,
            JobEventFrame::Result {
                job_id: job_id.clone(),
                seq: 1,
                ts_millis: 10,
                value: json!({ "summary": "ok" }),
                revision: None,
                undo_token: None,
            }
        ));
        assert!(apply_job_event_frame(
            &mut resp,
            JobEventFrame::Terminal {
                job_id,
                seq: 2,
                ts_millis: 20,
                status: JobStatusProto::Exited { code: 0 },
            }
        ));
        assert_eq!(resp.status, Some(JobStatusProto::Exited { code: 0 }));
        Ok(())
    }

    fn parse_action_args(argv: &[&str]) -> Result<StudioAction, String> {
        let cli = Cli::try_parse_from(argv).map_err(|err| err.to_string())?;
        match cli.command {
            Commands::Action(args) => resolve_action_args(&args),
            other => Err(format!("expected Action subcommand, got {other:?}")),
        }
    }

    #[test]
    fn action_cli_flags_resolve_to_expected_studio_actions() -> Result<(), String> {
        assert!(matches!(
            Cli::try_parse_from(["calibr-cu", "discover"])
                .map_err(|err| err.to_string())?
                .command,
            Commands::Discover
        ));
        assert!(matches!(
            Cli::try_parse_from(["calibr-cu", "presence"])
                .map_err(|err| err.to_string())?
                .command,
            Commands::Presence
        ));
        assert_eq!(
            parse_action_args(&["calibr-cu", "action", "--workspace", "sketch"])?,
            StudioAction::WorkspaceSet {
                workspace: "sketch".to_owned(),
            }
        );
        assert_eq!(
            parse_action_args(&["calibr-cu", "action", "--tool", "Extrude"])?,
            StudioAction::ToolInvoke {
                label: "Extrude".to_owned(),
            }
        );
        assert_eq!(
            parse_action_args(&["calibr-cu", "action", "--feature", "fillet"])?,
            StudioAction::FeatureBuilderOpen {
                kind: "fillet".to_owned(),
            }
        );
        assert_eq!(
            parse_action_args(&["calibr-cu", "action", "--feature-apply"])?,
            StudioAction::FeatureBuilderApply
        );
        assert_eq!(
            parse_action_args(&["calibr-cu", "action", "--feature-close"])?,
            StudioAction::FeatureBuilderClose
        );
        assert_eq!(
            parse_action_args(&["calibr-cu", "action", "--profile", "direct"])?,
            StudioAction::ProfileSet {
                profile: "direct".to_owned(),
            }
        );
        assert_eq!(
            parse_action_args(&["calibr-cu", "action", "--new", "part"])?,
            StudioAction::DocNew {
                workspace: "part".to_owned(),
            }
        );
        assert_eq!(
            parse_action_args(&["calibr-cu", "action", "--sample", "mounting-bracket"])?,
            StudioAction::DocOpenSample {
                sample_id: "mounting-bracket".to_owned(),
            }
        );
        assert_eq!(
            parse_action_args(&["calibr-cu", "action", "--drafting", "LINE 40"])?,
            StudioAction::DraftingCommand {
                command: "LINE 40".to_owned(),
            }
        );
        assert_eq!(
            parse_action_args(&["calibr-cu", "action", "--undo"])?,
            StudioAction::DocUndo
        );
        assert_eq!(
            parse_action_args(&["calibr-cu", "action", "--redo"])?,
            StudioAction::DocRedo
        );
        assert_eq!(
            parse_action_args(&["calibr-cu", "action", "--fit"])?,
            StudioAction::ViewFit
        );
        assert_eq!(
            parse_action_args(&["calibr-cu", "action", "--hub-open"])?,
            StudioAction::HubOpen
        );
        assert_eq!(
            parse_action_args(&["calibr-cu", "action", "--hub-dismiss"])?,
            StudioAction::HubDismiss
        );
        assert_eq!(
            parse_action_args(&["calibr-cu", "action", "--json", r#"{"action":"view_fit"}"#,])?,
            StudioAction::ViewFit
        );

        let missing = parse_action_args(&["calibr-cu", "action"]);
        assert!(missing.is_err(), "expected error when no action flag given");
        let conflict = parse_action_args(&["calibr-cu", "action", "--undo", "--redo"]);
        assert!(
            conflict.is_err(),
            "expected error when multiple action flags are passed"
        );
        Ok(())
    }

    fn parse_action_with_timeout(argv: &[&str]) -> Result<(StudioAction, u64), String> {
        let cli = Cli::try_parse_from(argv).map_err(|err| err.to_string())?;
        match cli.command {
            Commands::Action(args) => {
                let action = resolve_action_args(&args)?;
                let timeout_ms = resolve_action_timeout_ms(&action, args.timeout_ms)?;
                Ok((action, timeout_ms))
            }
            other => Err(format!("expected Action subcommand, got {other:?}")),
        }
    }

    #[test]
    fn action_timeout_ms_parses_rejects_zero_and_uses_action_aware_defaults() -> Result<(), String>
    {
        // Standard lightweight actions default to 15_000 ms.
        let (_, fit_ms) = parse_action_with_timeout(&["calibr-cu", "action", "--fit"])?;
        assert_eq!(fit_ms, 15_000);

        // Explicit --timeout-ms overrides lightweight default.
        let (_, custom_fit_ms) =
            parse_action_with_timeout(&["calibr-cu", "action", "--fit", "--timeout-ms", "45000"])?;
        assert_eq!(custom_fit_ms, 45_000);

        // Heavy compute actions default to 120_000 ms.
        for payload in [
            r#"{"action":"sim_generate_mesh"}"#,
            r#"{"action":"sim_run_fea"}"#,
            r#"{"action":"design_study_run"}"#,
            r#"{"action":"render_studio_run","output_path":null}"#,
            r#"{"action":"export_execute","format":"STEP","path":"out.step"}"#,
        ] {
            let (_, heavy_ms) =
                parse_action_with_timeout(&["calibr-cu", "action", "--json", payload])?;
            assert_eq!(heavy_ms, 120_000, "unexpected default for {payload}");
        }

        // Explicit --timeout-ms overrides heavy default too.
        let (_, custom_heavy_ms) = parse_action_with_timeout(&[
            "calibr-cu",
            "action",
            "--json",
            r#"{"action":"sim_run_fea"}"#,
            "--timeout-ms",
            "5000",
        ])?;
        assert_eq!(custom_heavy_ms, 5_000);

        // --timeout-ms 0 is rejected cleanly.
        let zero_err =
            parse_action_with_timeout(&["calibr-cu", "action", "--fit", "--timeout-ms", "0"]);
        assert!(zero_err.is_err(), "expected --timeout-ms 0 to be rejected");
        Ok(())
    }

    #[tokio::test]
    async fn cu_client_discovers_and_round_trips_pure_axp_loopback_router() -> Result<(), String> {
        use std::sync::Arc;

        use axp_transport::LocalEndpointGuard;
        use calibr_app::{StudioState, blank_cst_document};
        use calibr_axp::{
            ActivityBus, CalibrAxpHost, LiveStudioController, build_loopback_router, now_unix_ms,
        };

        let run_dir = std::env::temp_dir().join(format!(
            "calibr_cu_axp_test_{}_{}",
            std::process::id(),
            now_unix_ms()
        ));
        let workspace_dir = run_dir.join("workspace");
        std::fs::create_dir_all(&workspace_dir)
            .map_err(|err| format!("create workspace dir failed: {err}"))?;

        let bus = Arc::new(ActivityBus::new());
        let (controller, mut rx) = LiveStudioController::channel();
        let token = axp_core::CapToken::generate()
            .map_err(|err| format!("token gen failed: {err}"))?
            .expose()
            .to_owned();

        let host =
            CalibrAxpHost::with_live_controller(blank_cst_document(), None, controller.clone())
                .map_err(|err| format!("host init failed: {err}"))?;
        host.attach_activity_bus(Arc::clone(&bus));

        let router = build_loopback_router(host.runtime().clone(), &token, &workspace_dir)
            .map_err(|err| format!("router init failed: {err}"))?;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(|err| format!("bind failed: {err}"))?;
        let addr = listener
            .local_addr()
            .map_err(|err| format!("local_addr failed: {err}"))?;

        let server_handle = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        let bus_pump = Arc::clone(&bus);
        let pump_handle = tokio::spawn(async move {
            let mut state = StudioState::blank();
            state.activity_bus = bus_pump;
            state.automation_enabled = true;
            state.sync_automation();
            while let Some(env) = rx.recv().await {
                let reply = state
                    .dispatch_action(&env.action)
                    .map_err(|err| err.to_string());
                let _ = env.reply_tx.send(reply);
            }
        });

        let endpoint_guard = LocalEndpointGuard::publish_in(
            &run_dir,
            CALIBR_LOCAL_APP_NAME,
            format!("http://{addr}"),
            Some(token),
            Some("Calibr Studio".to_owned()),
            axp_proto::PROTOCOL_VERSION_0_2,
        )
        .map_err(|err| format!("publish_in failed: {err}"))?;

        // 1. Discover via axp_client::discover_local_in
        let client = CuClient::discover_in(&run_dir)?;

        // 2. Unauthenticated RFC 0000 L0 discovery
        let discovery = client.discover().await?;
        assert_eq!(discovery.protocol, "axp");
        assert_eq!(discovery.title, "Calibr Studio");

        // 3. Authenticated state & presence reads
        let presence = client.presence().await?;
        assert_eq!(presence.actor, HostActor::Idle);
        assert!(!presence.busy);

        let initial_state = client.state().await?;
        assert_eq!(initial_state.body_count, 0);

        // 4. 1-RTT calibr.ui.action round-trips
        let res = client
            .post_action(&StudioAction::WorkspaceSet {
                workspace: "sketch".to_owned(),
            })
            .await?;
        assert!(res.ok);
        assert_eq!(
            res.state.as_ref().map(|s| s.active_view.workspace.as_str()),
            Some("Sketch")
        );

        let rect_res = client
            .post_action(&StudioAction::SketchDrawRect {
                min: [0.0, 0.0],
                max: [40.0, 20.0],
            })
            .await?;
        assert!(rect_res.ok);

        let updated_state = client.state().await?;
        assert_eq!(updated_state.active_view.workspace, "Sketch");

        let err = client
            .post_action(&StudioAction::WorkspaceSet {
                workspace: "nonexistent".to_owned(),
            })
            .await;
        assert!(err.is_err(), "expected clean failure on invalid workspace");

        drop(endpoint_guard);
        server_handle.abort();
        pump_handle.abort();
        let _ = std::fs::remove_dir_all(&run_dir);
        Ok(())
    }

    #[test]
    fn screenshot_cli_parses_mode_and_dimensions() -> Result<(), String> {
        let default_cli = Cli::try_parse_from(["calibr-cu", "screenshot", "--path", "out.png"])
            .map_err(|err| err.to_string())?;
        assert!(matches!(
            default_cli.command,
            Commands::Screenshot {
                ref mode,
                width: None,
                height: None,
                ..
            } if mode == "viewport"
        ));

        let studio_cli = Cli::try_parse_from([
            "calibr-cu",
            "screenshot",
            "--path",
            "studio.png",
            "--mode",
            "studio",
            "--width",
            "800",
            "--height",
            "600",
        ])
        .map_err(|err| err.to_string())?;
        assert!(matches!(
            studio_cli.command,
            Commands::Screenshot {
                ref mode,
                width: Some(800),
                height: Some(600),
                ..
            } if mode == "studio"
        ));

        let bad_mode = Cli::try_parse_from([
            "calibr-cu",
            "screenshot",
            "--path",
            "bad.png",
            "--mode",
            "desktop",
        ]);
        assert!(bad_mode.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn cu_client_screenshots_viewport_and_studio_via_axp_artifacts() -> Result<(), String> {
        use std::sync::Arc;

        use axp_transport::LocalEndpointGuard;
        use calibr::ai::ViewportHost;
        use calibr_app::{LiveViewportHost, StudioState, new_shared_bridge};
        use calibr_axp::{ActivityBus, CalibrAxpHost, build_loopback_router, now_unix_ms};

        let run_dir = std::env::temp_dir().join(format!(
            "calibr_cu_screenshot_test_{}_{}",
            std::process::id(),
            now_unix_ms()
        ));
        let workspace_dir = run_dir.join("workspace");
        std::fs::create_dir_all(&workspace_dir)
            .map_err(|err| format!("create workspace dir failed: {err}"))?;

        let mut state = StudioState::blank();
        state
            .open_sample("mounting-bracket")
            .map_err(|err| format!("open_sample failed: {err}"))?;
        let bridge = new_shared_bridge(&state);
        let viewport: Arc<dyn ViewportHost> = Arc::new(LiveViewportHost::new(bridge));

        let bus = Arc::new(ActivityBus::new());
        let token = axp_core::CapToken::generate()
            .map_err(|err| format!("token gen failed: {err}"))?
            .expose()
            .to_owned();

        let host = CalibrAxpHost::from_live_state(
            state.history.doc.clone(),
            state.last_eval.clone(),
            Some(viewport),
            None,
        )
        .map_err(|err| format!("host init failed: {err}"))?;
        host.attach_activity_bus(Arc::clone(&bus));

        let router = build_loopback_router(host.runtime().clone(), &token, &workspace_dir)
            .map_err(|err| format!("router init failed: {err}"))?;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(|err| format!("bind failed: {err}"))?;
        let addr = listener
            .local_addr()
            .map_err(|err| format!("local_addr failed: {err}"))?;

        let server_handle = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        let endpoint_guard = LocalEndpointGuard::publish_in(
            &run_dir,
            CALIBR_LOCAL_APP_NAME,
            format!("http://{addr}"),
            Some(token),
            Some("Calibr Studio".to_owned()),
            axp_proto::PROTOCOL_VERSION_0_2,
        )
        .map_err(|err| format!("publish_in failed: {err}"))?;

        let client = CuClient::discover_in(&run_dir)?;
        let vp_path = run_dir.join("nested").join("viewport.png");
        let studio_path = run_dir.join("nested").join("studio.png");

        let (vp_summary, studio_summary) = client
            .with_session(|sess| {
                let vp_out = vp_path.clone();
                let st_out = studio_path.clone();
                async move {
                    let vp_summary = capture_screenshot_to_path(
                        &sess,
                        &vp_out,
                        "viewport",
                        Some(320),
                        Some(240),
                    )
                    .await?;
                    let st_summary =
                        capture_screenshot_to_path(&sess, &st_out, "studio", Some(640), Some(400))
                            .await?;
                    Ok((vp_summary, st_summary))
                }
            })
            .await?;

        assert_eq!(vp_summary["ok"], json!(true));
        assert_eq!(vp_summary["mode"], json!("viewport"));
        assert_eq!(vp_summary["media_type"], json!("image/png"));
        assert_eq!(vp_summary["width"], json!(320));
        assert_eq!(vp_summary["height"], json!(240));
        assert_eq!(studio_summary["ok"], json!(true));
        assert_eq!(studio_summary["mode"], json!("studio"));
        assert_eq!(studio_summary["media_type"], json!("image/png"));
        assert_eq!(studio_summary["width"], json!(640));
        assert_eq!(studio_summary["height"], json!(400));

        let vp_bytes =
            std::fs::read(&vp_path).map_err(|err| format!("read viewport PNG failed: {err}"))?;
        let st_bytes =
            std::fs::read(&studio_path).map_err(|err| format!("read studio PNG failed: {err}"))?;
        assert!(!vp_bytes.is_empty());
        assert!(!st_bytes.is_empty());
        assert!(vp_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(st_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
        let vp_info = png::Decoder::new(std::io::Cursor::new(&vp_bytes))
            .read_info()
            .map_err(|err| format!("decode viewport PNG failed: {err}"))?;
        assert_eq!((vp_info.info().width, vp_info.info().height), (320, 240));
        let st_info = png::Decoder::new(std::io::Cursor::new(&st_bytes))
            .read_info()
            .map_err(|err| format!("decode studio PNG failed: {err}"))?;
        assert_eq!((st_info.info().width, st_info.info().height), (640, 400));
        assert_ne!(vp_bytes, st_bytes);

        drop(endpoint_guard);
        server_handle.abort();
        let _ = std::fs::remove_dir_all(&run_dir);
        Ok(())
    }
}
