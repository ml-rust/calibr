//! BYOK OpenAI-compatible LLM configuration, provider presets, and 6-meta-tool
//! agent loop over [`CalibrAxpHost`].

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use axp_proto::{ApprovalDecision, JobId, SessionId};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::mpsc::UnboundedSender;

use crate::error::CalibrAxpError;
use crate::meta_tools::CalibrAxpHost;

/// Default maximum number of tool-calling rounds per chat turn.
const DEFAULT_MAX_TOOL_ROUNDS: usize = 8;

/// Default sampling temperature for CAD engineering copilot turns.
const DEFAULT_TEMPERATURE: f32 = 0.2;

/// Default synchronous wait duration (ms) when the model invokes `run_tool`.
const DEFAULT_RUN_TOOL_WAIT_MS: u64 = 10_000;

/// TCP/TLS connect timeout for outbound BYOK LLM HTTP requests.
const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Total request timeout for BYOK `/chat/completions` rounds.
const HTTP_CHAT_TIMEOUT: Duration = Duration::from_secs(120);

/// Total request timeout for [`test_connection`] probes.
const HTTP_TEST_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum HTTP response body size (8 MiB) accepted from an LLM endpoint.
const MAX_HTTP_BODY_BYTES: usize = 8 * 1024 * 1024;

/// Maximum UTF-8 character length for streaming tool summary/detail strings.
const MAX_STREAM_PREVIEW_CHARS: usize = 240;

/// System prompt instructing the BYOK model to operate through the 6 AXP meta-tools.
const COPILOT_SYSTEM_PROMPT: &str = "\
You are Calibr's A-to-Z CAD, FEA, CFD, MBD, Drawing, and CAM engineering Assistant.
Use the 6 AXP meta-tools (`find_tools`, `inspect_tools`, `read_state`, `run_tool`, \
`approve_job`, `read_artifact`) to run complete engineering workflows.
Exact `read_state` URIs:
- `state://project/summary`
- `state://document/history`
- `state://workspace/files`
- `state://selection/active`
- `state://sketch/diagnostics`
- `state://solver/status`
Key `run_tool` capabilities (inspect schema if unsure):
- Inspect: `calibr.doc.history`, `calibr.fs.list_files`, `calibr.hygiene.audit`, `calibr.tutor.diagnose`, `calibr.review.drawing`, `calibr.review.tooling`, `calibr.view.screenshot`.
- Model: `calibr.doc.apply_cst`, `calibr.param.set`, `calibr.feature.extrude`, `calibr.feature.hole`, `calibr.feature.fillet`, `calibr.doc.undo`, `calibr.doc.redo`.
- Material & Assembly: `calibr.material.assign`, `calibr.assembly.mate`, `calibr.assembly.interference`.
- Simulate: `calibr.sim.fea`, `calibr.sim.cfd`, `calibr.sim.mbd`.
- Manufacture & I/O: `calibr.drawing.generate`, `calibr.cam.generate`, `calibr.io.import`, `calibr.io.export`.
Rules:
1. Always include units on length parameters (e.g. `\"20 mm\"`, `\"8 mm\"`, never bare numbers).
2. When the user asks you to make a change, commit it with `dry_run: false` (omit `expected_revision` or use the exact latest revision).
3. Exact `.calibr` CST syntax for `calibr.doc.apply_cst`:
calibr 1
units mm
lifecycle in_work
param w = 60 mm
param d = 40 mm
param h = 20 mm
body 1 \"Block\"
feature 1 box \"Base\" body=1 {
    width = w
    depth = d
    height = h
}
feature 2 hole \"CenterHole\" body=1 deps=1 {
    diameter = 8 mm
    entry_point = (30 mm, 20 mm, 20 mm)
    direction = (0, 0, -1)
}
Reply concisely in the user's language (English or Bahasa Malaysia).";

/// Preconfigured OpenAI-compatible LLM endpoint preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LlmProviderPreset {
    /// Ollama Cloud endpoint (`https://ollama.com/v1`).
    OllamaCloud,
    /// Local Ollama daemon (`http://localhost:11434/v1`).
    OllamaLocal,
    /// OpenAI API endpoint (`https://api.openai.com/v1`).
    OpenAi,
    /// Local Blazr inference server (`http://127.0.0.1:8080/v1`).
    BlazrLocal,
    /// User-supplied OpenAI-compatible endpoint.
    Custom,
}

impl LlmProviderPreset {
    /// Returns the default OpenAI-compatible base URL for this preset.
    pub const fn default_base_url(self) -> &'static str {
        match self {
            Self::OllamaCloud => "https://ollama.com/v1",
            Self::OllamaLocal => "http://localhost:11434/v1",
            Self::OpenAi => "https://api.openai.com/v1",
            Self::BlazrLocal | Self::Custom => "http://127.0.0.1:8080/v1",
        }
    }

    /// Returns the default model identifier for this preset.
    pub const fn default_model(self) -> &'static str {
        match self {
            Self::OllamaCloud => "gpt-oss:20b",
            Self::OllamaLocal => "qwen2.5-coder:14b",
            Self::OpenAi => "gpt-4o",
            Self::BlazrLocal | Self::Custom => "default",
        }
    }

    /// Detects a known preset from a base URL, falling back to [`Self::Custom`].
    fn detect_from_url(base_url: &str) -> Self {
        let trimmed = base_url.trim().trim_end_matches('/');
        if trimmed == Self::OllamaCloud.default_base_url() {
            Self::OllamaCloud
        } else if trimmed == Self::OllamaLocal.default_base_url() {
            Self::OllamaLocal
        } else if trimmed == Self::OpenAi.default_base_url() {
            Self::OpenAi
        } else if trimmed == Self::BlazrLocal.default_base_url() {
            Self::BlazrLocal
        } else {
            Self::Custom
        }
    }
}

/// Secret credential wrapper that always redacts itself in `Debug` and `Display` output.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RedactedSecret(String);

impl RedactedSecret {
    /// Wraps a secret string so it is never accidentally formatted in logs or errors.
    pub fn new(secret: impl Into<String>) -> Self {
        Self(secret.into())
    }

    /// Exposes the raw secret string solely for constructing outbound auth headers.
    pub fn expose(&self) -> &str {
        &self.0
    }

    /// Returns `true` if the underlying secret string is empty.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl From<String> for RedactedSecret {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for RedactedSecret {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl fmt::Debug for RedactedSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[REDACTED]")
    }
}

impl fmt::Display for RedactedSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[REDACTED]")
    }
}

/// Returns `true` when `host` refers to the local loopback interface.
fn is_loopback_host(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost")
        || host == "127.0.0.1"
        || host == "[::1]"
        || host == "::1"
}

/// Validates and normalizes an OpenAI-compatible LLM base URL.
///
/// Requires `https://` for all non-loopback hosts. Allows `http://` only for
/// `localhost`, `127.0.0.1`, or `[::1]`. Rejects empty, malformed, credentialed,
/// or non-HTTP(S) URLs.
pub fn validate_base_url(url: &str) -> Result<String, CalibrAxpError> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err(CalibrAxpError::InvalidInput(
            "LLM base_url must not be empty".to_owned(),
        ));
    }

    let parsed = reqwest::Url::parse(trimmed).map_err(|err| {
        CalibrAxpError::InvalidInput(format!("malformed LLM base_url `{trimmed}`: {err}"))
    })?;

    let scheme = parsed.scheme();
    if scheme != "https" && scheme != "http" {
        return Err(CalibrAxpError::InvalidInput(format!(
            "unsupported LLM base_url scheme `{scheme}`: only https:// (or loopback http://) is allowed"
        )));
    }

    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(CalibrAxpError::InvalidInput(
            "LLM base_url must not contain embedded userinfo credentials".to_owned(),
        ));
    }

    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(CalibrAxpError::InvalidInput(
            "LLM base_url must not contain query parameters or fragments".to_owned(),
        ));
    }

    let host = parsed.host_str().filter(|h| !h.is_empty()).ok_or_else(|| {
        CalibrAxpError::InvalidInput("LLM base_url is missing a valid host".to_owned())
    })?;

    if scheme == "http" && !is_loopback_host(host) {
        return Err(CalibrAxpError::InvalidInput(format!(
            "insecure http:// base_url is only allowed for loopback hosts (localhost, 127.0.0.1, [::1]), got `{host}`"
        )));
    }

    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Builds a hardened HTTP client with redirects disabled and explicit timeouts.
fn build_http_client(timeout: Duration) -> Result<reqwest::Client, CalibrAxpError> {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(HTTP_CONNECT_TIMEOUT)
        .timeout(timeout)
        .build()
        .map_err(|err| CalibrAxpError::Llm(format!("failed to build HTTP client: {err}")))
}

/// Reads an HTTP response body as UTF-8 while enforcing an upper byte limit.
async fn read_bounded_body(
    mut resp: reqwest::Response,
    max_bytes: usize,
) -> Result<String, CalibrAxpError> {
    if let Some(content_len) = resp.content_length()
        && content_len > max_bytes as u64
    {
        return Err(CalibrAxpError::Llm(format!(
            "HTTP response body exceeds {max_bytes} byte limit (Content-Length: {content_len})"
        )));
    }

    let mut buf = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|err| CalibrAxpError::Llm(format!("failed to read HTTP body: {err}")))?
    {
        if buf.len().saturating_add(chunk.len()) > max_bytes {
            return Err(CalibrAxpError::Llm(format!(
                "HTTP response body exceeds {max_bytes} byte limit"
            )));
        }
        buf.extend_from_slice(&chunk);
    }

    String::from_utf8(buf)
        .map_err(|err| CalibrAxpError::Llm(format!("HTTP response body is not valid UTF-8: {err}")))
}

/// Configuration for a BYOK OpenAI-compatible LLM endpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmConfig {
    /// Active provider preset.
    pub preset: LlmProviderPreset,
    /// OpenAI-compatible API base URL (without `/chat/completions`).
    pub base_url: String,
    /// Optional bearer API key sent in `Authorization: Bearer <key>`.
    pub api_key: Option<RedactedSecret>,
    /// Model name passed in the `model` request field.
    pub model: String,
    /// Maximum number of tool-execution rounds before aborting the loop.
    pub max_tool_rounds: usize,
    /// Sampling temperature passed to `/chat/completions`.
    pub temperature: f32,
    /// Whether `api_key` was populated from environment variables and must not
    /// be persisted to disk by [`Self::save_to_disk`].
    #[serde(skip)]
    pub api_key_from_env: bool,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self::from_preset(LlmProviderPreset::OllamaLocal)
    }
}

impl LlmConfig {
    /// Builds a configuration populated with defaults for `preset`.
    pub fn from_preset(preset: LlmProviderPreset) -> Self {
        Self {
            preset,
            base_url: preset.default_base_url().to_owned(),
            api_key: None,
            model: preset.default_model().to_owned(),
            max_tool_rounds: DEFAULT_MAX_TOOL_ROUNDS,
            temperature: DEFAULT_TEMPERATURE,
            api_key_from_env: false,
        }
    }

    /// Builds a configuration from process environment variables.
    ///
    /// Reads `CALIBR_LLM_BASE_URL`, `CALIBR_LLM_MODEL`, and strictly scoped API
    /// keys: `CALIBR_LLM_API_KEY` applies to any preset, `OLLAMA_API_KEY` applies
    /// only to [`LlmProviderPreset::OllamaCloud`], and `OPENAI_API_KEY` applies
    /// only to [`LlmProviderPreset::OpenAi`]. Keys sourced from environment
    /// variables are flagged with `api_key_from_env = true` and never written to
    /// disk by [`Self::save_to_disk`].
    pub fn from_env() -> Self {
        Self::from_env_lookup(|key| std::env::var(key).ok())
    }

    /// Builds a configuration using a custom environment-variable lookup function.
    pub fn from_env_lookup<F>(mut lookup: F) -> Self
    where
        F: FnMut(&str) -> Option<String>,
    {
        let non_empty = |val: Option<String>| -> Option<String> {
            val.and_then(|s| {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_owned())
                }
            })
        };

        let calibr_url = non_empty(lookup("CALIBR_LLM_BASE_URL"));
        let calibr_key = non_empty(lookup("CALIBR_LLM_API_KEY"));
        let ollama_key = non_empty(lookup("OLLAMA_API_KEY"));
        let openai_key = non_empty(lookup("OPENAI_API_KEY"));
        let calibr_model = non_empty(lookup("CALIBR_LLM_MODEL"));

        let preset = if let Some(ref url) = calibr_url {
            LlmProviderPreset::detect_from_url(url)
        } else if ollama_key.is_some() {
            LlmProviderPreset::OllamaCloud
        } else if openai_key.is_some() {
            LlmProviderPreset::OpenAi
        } else {
            LlmProviderPreset::OllamaLocal
        };

        let base_url = calibr_url.unwrap_or_else(|| preset.default_base_url().to_owned());
        let api_key = match preset {
            LlmProviderPreset::OllamaCloud => calibr_key.or(ollama_key),
            LlmProviderPreset::OpenAi => calibr_key.or(openai_key),
            LlmProviderPreset::OllamaLocal
            | LlmProviderPreset::BlazrLocal
            | LlmProviderPreset::Custom => calibr_key,
        }
        .map(RedactedSecret::new);
        let api_key_from_env = api_key.is_some();
        let model = calibr_model.unwrap_or_else(|| preset.default_model().to_owned());

        Self {
            preset,
            base_url,
            api_key,
            model,
            max_tool_rounds: DEFAULT_MAX_TOOL_ROUNDS,
            temperature: DEFAULT_TEMPERATURE,
            api_key_from_env,
        }
    }

    /// Returns the trimmed bearer API key slice if configured and non-empty.
    fn bearer_token(&self) -> Option<&str> {
        self.api_key
            .as_ref()
            .map(|secret| secret.expose().trim())
            .filter(|s| !s.is_empty())
    }

    /// Returns the default on-disk config path (`~/.config/calibr/copilot.json`).
    pub fn default_config_path() -> Result<PathBuf, CalibrAxpError> {
        let home = std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .ok_or_else(|| {
                CalibrAxpError::Filesystem(
                    "could not resolve user home directory from HOME or USERPROFILE".to_owned(),
                )
            })?;
        Ok(PathBuf::from(home)
            .join(".config")
            .join("calibr")
            .join("copilot.json"))
    }

    /// Loads an [`LlmConfig`] JSON file from `path`.
    pub fn load_from_disk(path: impl AsRef<Path>) -> Result<Self, CalibrAxpError> {
        let path = path.as_ref();
        let raw = std::fs::read_to_string(path).map_err(|err| {
            CalibrAxpError::Filesystem(format!("failed to read `{}`: {err}", path.display()))
        })?;
        serde_json::from_str(&raw).map_err(|err| {
            CalibrAxpError::Filesystem(format!(
                "failed to parse LLM config `{}`: {err}",
                path.display()
            ))
        })
    }

    /// Saves this [`LlmConfig`] as formatted JSON to `path`, creating parent directories as needed.
    ///
    /// Environment-sourced API keys (`api_key_from_env == true`) are stripped before
    /// serialization and are never written to disk.
    pub fn save_to_disk(&self, path: impl AsRef<Path>) -> Result<(), CalibrAxpError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|err| {
                CalibrAxpError::Filesystem(format!(
                    "failed to create directory `{}`: {err}",
                    parent.display()
                ))
            })?;
        }
        let mut to_save = self.clone();
        if to_save.api_key_from_env {
            to_save.api_key = None;
        }
        let encoded = serde_json::to_string_pretty(&to_save).map_err(|err| {
            CalibrAxpError::Filesystem(format!("failed to serialize LLM config: {err}"))
        })?;
        std::fs::write(path, encoded).map_err(|err| {
            CalibrAxpError::Filesystem(format!("failed to write `{}`: {err}", path.display()))
        })
    }
}

/// Real-time progress events emitted during a BYOK LLM copilot turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CopilotStreamEvent {
    /// A meta-tool invocation has started.
    ToolStarted {
        /// Tool label being invoked (e.g. `read_state` or `run_tool:calibr.review.drawing`).
        tool: String,
        /// Compact preview of the tool arguments.
        detail: String,
    },
    /// A meta-tool invocation has finished.
    ToolFinished {
        /// Tool label that completed.
        tool: String,
        /// Whether the tool completed without returning an error payload.
        ok: bool,
        /// Wall-clock execution duration in milliseconds.
        elapsed_ms: u64,
        /// Compact summary of the tool result.
        summary: String,
    },
    /// The assistant produced a final text reply.
    AssistantReply {
        /// Final assistant reply text.
        reply: String,
        /// Number of LLM completion rounds executed (1-based).
        rounds: usize,
    },
    /// An error occurred during the copilot turn.
    Error(String),
    /// The copilot turn was cooperatively cancelled via the cancel flag.
    Cancelled,
}

/// Result of probing an OpenAI-compatible BYOK LLM endpoint via [`test_connection`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConnectionTestResult {
    /// Whether the endpoint is reachable and accepted the configured credentials.
    pub ok: bool,
    /// HTTP status code returned by the decisive probe request.
    pub status_code: u16,
    /// Total probe latency in milliseconds.
    pub latency_ms: u64,
    /// Human-readable status or diagnostic message.
    pub message: String,
    /// Number of models reported by `/models` or `/api/tags`, if available.
    pub models_found: usize,
}

/// Counts models listed in an OpenAI `/models` or Ollama `/api/tags` JSON body.
fn count_models_in_payload(raw_body: &str) -> usize {
    let Ok(val) = serde_json::from_str::<Value>(raw_body) else {
        return 0;
    };
    if let Some(arr) = val.get("data").and_then(Value::as_array) {
        arr.len()
    } else if let Some(arr) = val.get("models").and_then(Value::as_array) {
        arr.len()
    } else {
        0
    }
}

/// Formats a clear diagnostic message for HTTP 401/403 auth failures.
fn auth_failure_message(status_code: u16) -> String {
    if status_code == 401 {
        "401 Unauthorized — check API key".to_owned()
    } else {
        format!("{status_code} Forbidden — check API key")
    }
}

/// Probes connectivity and authentication for `config` with a 10-second timeout.
///
/// Validates `config.base_url` first, sends `GET {base_url}/models`, falls back
/// to `GET {origin}/api/tags` on HTTP 404 for loopback/Ollama endpoints, and on
/// remote hosts follows a `200 OK` from `/models` with a minimal `max_tokens: 1`
/// `POST {base_url}/chat/completions` probe to check authentication.
pub async fn test_connection(config: &LlmConfig) -> Result<ConnectionTestResult, CalibrAxpError> {
    let base_url = validate_base_url(&config.base_url)?;
    let parsed = reqwest::Url::parse(&base_url)
        .map_err(|err| CalibrAxpError::InvalidInput(format!("malformed LLM base_url: {err}")))?;
    let is_loopback = parsed.host_str().is_some_and(is_loopback_host);

    let client = build_http_client(HTTP_TEST_TIMEOUT)?;
    let auth_key = config.bearer_token();
    let started = Instant::now();

    let models_url = format!("{base_url}/models");
    let mut models_req = client.get(&models_url);
    if let Some(key) = auth_key {
        models_req = models_req.bearer_auth(key);
    }
    let models_resp = models_req
        .send()
        .await
        .map_err(|err| CalibrAxpError::Llm(format!("connection test request failed: {err}")))?;
    let status = models_resp.status();
    let raw_body = read_bounded_body(models_resp, MAX_HTTP_BODY_BYTES).await?;

    let elapsed_ms =
        |start: Instant| u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);

    if status.as_u16() == 401 || status.as_u16() == 403 {
        return Ok(ConnectionTestResult {
            ok: false,
            status_code: status.as_u16(),
            latency_ms: elapsed_ms(started),
            message: auth_failure_message(status.as_u16()),
            models_found: 0,
        });
    }

    if status.as_u16() == 404 && (is_loopback || config.preset == LlmProviderPreset::OllamaLocal) {
        let origin = parsed.origin().ascii_serialization();
        let tags_url = format!("{origin}/api/tags");
        let mut tags_req = client.get(&tags_url);
        if let Some(key) = auth_key {
            tags_req = tags_req.bearer_auth(key);
        }
        let tags_resp = tags_req
            .send()
            .await
            .map_err(|err| CalibrAxpError::Llm(format!("Ollama /api/tags probe failed: {err}")))?;
        let tags_status = tags_resp.status();
        let tags_body = read_bounded_body(tags_resp, MAX_HTTP_BODY_BYTES).await?;
        let latency_ms = elapsed_ms(started);

        if tags_status.is_success() {
            let models_found = count_models_in_payload(&tags_body);
            return Ok(ConnectionTestResult {
                ok: true,
                status_code: tags_status.as_u16(),
                latency_ms,
                message: format!("Connected via /api/tags ({models_found} models)"),
                models_found,
            });
        }

        let msg = if tags_status.as_u16() == 401 || tags_status.as_u16() == 403 {
            auth_failure_message(tags_status.as_u16())
        } else {
            format!("HTTP {} from /api/tags", tags_status.as_u16())
        };
        return Ok(ConnectionTestResult {
            ok: false,
            status_code: tags_status.as_u16(),
            latency_ms,
            message: msg,
            models_found: 0,
        });
    }

    if !status.is_success() {
        return Ok(ConnectionTestResult {
            ok: false,
            status_code: status.as_u16(),
            latency_ms: elapsed_ms(started),
            message: format!("HTTP {} from /models", status.as_u16()),
            models_found: 0,
        });
    }

    let models_found = count_models_in_payload(&raw_body);

    if !is_loopback {
        let chat_url = format!("{base_url}/chat/completions");
        let ping_body = json!({
            "model": config.model,
            "messages": [{ "role": "user", "content": "ping" }],
            "max_tokens": 1,
        });
        let mut chat_req = client.post(&chat_url).json(&ping_body);
        if let Some(key) = auth_key {
            chat_req = chat_req.bearer_auth(key);
        }
        let chat_resp = chat_req
            .send()
            .await
            .map_err(|err| CalibrAxpError::Llm(format!("auth probe request failed: {err}")))?;
        let chat_status = chat_resp.status();
        let _chat_body = read_bounded_body(chat_resp, MAX_HTTP_BODY_BYTES).await?;
        let latency_ms = elapsed_ms(started);

        if chat_status.as_u16() == 401 || chat_status.as_u16() == 403 {
            return Ok(ConnectionTestResult {
                ok: false,
                status_code: chat_status.as_u16(),
                latency_ms,
                message: auth_failure_message(chat_status.as_u16()),
                models_found,
            });
        }
        if !chat_status.is_success() {
            return Ok(ConnectionTestResult {
                ok: false,
                status_code: chat_status.as_u16(),
                latency_ms,
                message: format!("HTTP {} from /chat/completions", chat_status.as_u16()),
                models_found,
            });
        }
    }

    Ok(ConnectionTestResult {
        ok: true,
        status_code: status.as_u16(),
        latency_ms: elapsed_ms(started),
        message: format!("Connected ({models_found} models)"),
        models_found,
    })
}

/// A single prior chat turn passed into [`CalibrAxpHost::chat_with_byok_llm`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatTurn {
    /// OpenAI chat message role (`"user"`, `"assistant"`, or `"system"`).
    pub role: String,
    /// Message text content.
    pub content: String,
}

/// Final response returned by [`CalibrAxpHost::chat_with_byok_llm`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmChatResponse {
    /// Final assistant reply text after tool execution completes.
    pub reply: String,
    /// Ordered list of meta-tool invocations executed during the turn.
    pub tool_calls_made: Vec<String>,
    /// Authoritative document revision on the session engine after the turn.
    pub revision: u64,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionsResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: AssistantMessage,
}

#[derive(Debug, Deserialize)]
struct AssistantMessage {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<IncomingToolCall>>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct IncomingToolCall {
    #[serde(default)]
    pub(crate) id: Option<String>,
    #[serde(rename = "type", default = "default_function_type")]
    pub(crate) kind: String,
    pub(crate) function: IncomingFunctionCall,
}

#[derive(Debug, Deserialize)]
pub(crate) struct IncomingFunctionCall {
    pub(crate) name: String,
    pub(crate) arguments: Value,
}

pub(crate) fn resolve_tool_call_id(raw_id: Option<&str>, round: usize, idx: usize) -> String {
    match raw_id.map(str::trim).filter(|s| !s.is_empty()) {
        Some(id) => id.to_owned(),
        None => format!("call_{round}_{idx}"),
    }
}

fn emit_stream_event(tx: Option<&UnboundedSender<CopilotStreamEvent>>, event: CopilotStreamEvent) {
    if let Some(sender) = tx {
        let _ = sender.send(event);
    }
}

fn truncate_preview(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let preview: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{preview}…")
    } else {
        preview
    }
}

fn preview_tool_label(tool_name: &str, raw_args: &Value) -> String {
    if tool_name == "run_tool"
        && let Ok(parsed) = parse_tool_arguments(raw_args)
        && let Some(cap_name) = parsed.get("name").and_then(Value::as_str)
    {
        return format!("run_tool:{cap_name}");
    }
    tool_name.to_owned()
}

fn default_function_type() -> String {
    "function".to_owned()
}

/// Returns the strictly bounded 6 AXP meta-tool definitions in OpenAI function-calling schema.
fn axp_meta_tools_schema() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "find_tools",
                "description": "Discover session-visible Calibr AXP capabilities by namespace and keyword.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "namespace": { "type": "string", "description": "Optional namespace prefix such as 'calibr'." },
                        "query": { "type": "string", "description": "Optional keyword filter." },
                        "cursor": { "type": "string", "description": "Optional pagination cursor." },
                        "limit": { "type": "integer", "minimum": 1, "description": "Maximum number of entries to return." }
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "inspect_tools",
                "description": "Fetch full signatures, JSON Schemas, and annotations for named capabilities.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "names": {
                            "type": "array",
                            "items": { "type": "string" },
                            "description": "Capability names to inspect."
                        }
                    },
                    "required": ["names"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "read_state",
                "description": "Read one or more live HostStateStore snapshots by URI.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "uris": {
                            "type": "array",
                            "items": { "type": "string" },
                            "description": "State URIs such as 'state://project/summary'."
                        }
                    },
                    "required": ["uris"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "run_tool",
                "description": "Invoke a named Calibr AXP capability with optional dry_run preview and optimistic revision guard.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string", "description": "Registered capability name, e.g. 'calibr.review.drawing'." },
                        "params": { "type": "object", "description": "Capability input parameters." },
                        "dry_run": { "type": "boolean", "description": "Preview diff without mutating document revision." },
                        "expected_revision": { "type": "string", "description": "Optional optimistic revision tag such as 'rev-0'." },
                        "wait_ms": { "type": "integer", "minimum": 0, "description": "Bounded synchronous wait time in milliseconds." }
                    },
                    "required": ["name"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "approve_job",
                "description": "Resolve a pending approval prompt on a paused destructive job.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "job_id": { "type": "string", "description": "Paused job identifier." },
                        "approval_id": { "type": "string", "description": "Approval prompt identifier." },
                        "decision": { "type": "string", "enum": ["approve", "deny"], "description": "Approval decision." },
                        "input": { "type": "object", "description": "Optional structured approval input." }
                    },
                    "required": ["job_id", "approval_id", "decision"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "read_artifact",
                "description": "Read a content-addressed binary artifact or byte range from the runtime ArtifactStore.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "artifact_id": { "type": "string", "description": "SHA-256 hex artifact identifier." },
                        "start": { "type": "integer", "minimum": 0, "description": "Inclusive start byte offset." },
                        "end_exclusive": { "type": "integer", "minimum": 0, "description": "Exclusive end byte offset." }
                    },
                    "required": ["artifact_id"]
                }
            }
        }),
    ]
}

fn parse_tool_arguments(raw: &Value) -> Result<Value, CalibrAxpError> {
    match raw {
        Value::String(text) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                Ok(json!({}))
            } else {
                serde_json::from_str(trimmed).map_err(|err| {
                    CalibrAxpError::InvalidInput(format!("invalid JSON tool arguments: {err}"))
                })
            }
        }
        Value::Null => Ok(json!({})),
        other => Ok(other.clone()),
    }
}

fn format_arguments_string(raw: &Value) -> String {
    match raw {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

fn extract_string_vec(args: &Value, field: &str) -> Result<Vec<String>, CalibrAxpError> {
    let arr = args
        .get(field)
        .and_then(Value::as_array)
        .ok_or_else(|| CalibrAxpError::InvalidInput(format!("missing array field `{field}`")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item.as_str().ok_or_else(|| {
            CalibrAxpError::InvalidInput(format!("non-string element in `{field}`"))
        })?;
        out.push(s.to_owned());
    }
    Ok(out)
}

fn parse_approval_decision(args: &Value) -> Result<ApprovalDecision, CalibrAxpError> {
    let val = args
        .get("decision")
        .ok_or_else(|| CalibrAxpError::InvalidInput("missing field `decision`".to_owned()))?;
    if let Some(s) = val.as_str() {
        match s.to_ascii_lowercase().as_str() {
            "approve" | "approved" => return Ok(ApprovalDecision::Approve),
            "deny" | "denied" | "reject" => return Ok(ApprovalDecision::Reject),
            _ => {}
        }
    }
    serde_json::from_value::<ApprovalDecision>(val.clone())
        .map_err(|err| CalibrAxpError::InvalidInput(format!("invalid `decision`: {err}")))
}

impl CalibrAxpHost {
    /// Runs an OpenAI-compatible BYOK LLM agent loop bound to the 6 AXP meta-tools.
    ///
    /// Dispatches every returned tool call in-process against `self` for `session_id`,
    /// appends `role: "tool"` messages, and loops up to `config.max_tool_rounds` rounds
    /// until the model returns a final assistant message.
    pub async fn chat_with_byok_llm(
        &self,
        session_id: &SessionId,
        config: &LlmConfig,
        history: &[ChatTurn],
        user_message: &str,
    ) -> Result<LlmChatResponse, CalibrAxpError> {
        let cancel = AtomicBool::new(false);
        self.chat_with_byok_llm_stream(session_id, config, history, user_message, &cancel, None)
            .await
    }

    /// Runs an OpenAI-compatible BYOK LLM agent loop with cooperative cancellation
    /// and non-blocking [`CopilotStreamEvent`] progress reporting.
    ///
    /// Checks `cancel` before each HTTP round and before each meta-tool invocation,
    /// emitting [`CopilotStreamEvent::Cancelled`] and returning
    /// [`CalibrAxpError::Cancelled`] when triggered.
    pub async fn chat_with_byok_llm_stream(
        &self,
        session_id: &SessionId,
        config: &LlmConfig,
        history: &[ChatTurn],
        user_prompt: &str,
        cancel: &AtomicBool,
        tx: Option<&UnboundedSender<CopilotStreamEvent>>,
    ) -> Result<LlmChatResponse, CalibrAxpError> {
        let base_url = match validate_base_url(&config.base_url) {
            Ok(url) => url,
            Err(err) => {
                emit_stream_event(tx, CopilotStreamEvent::Error(err.to_string()));
                return Err(err);
            }
        };
        let client = match build_http_client(HTTP_CHAT_TIMEOUT) {
            Ok(c) => c,
            Err(err) => {
                emit_stream_event(tx, CopilotStreamEvent::Error(err.to_string()));
                return Err(err);
            }
        };

        let endpoint = format!("{base_url}/chat/completions");
        let tools = axp_meta_tools_schema();

        let mut messages = Vec::with_capacity(history.len() + 2);
        messages.push(json!({
            "role": "system",
            "content": COPILOT_SYSTEM_PROMPT,
        }));
        for turn in history {
            messages.push(json!({
                "role": turn.role,
                "content": turn.content,
            }));
        }
        messages.push(json!({
            "role": "user",
            "content": user_prompt,
        }));

        let mut tool_calls_made = Vec::new();
        let auth_key = config.bearer_token();

        for round in 0..=config.max_tool_rounds {
            if cancel.load(Ordering::Relaxed) {
                emit_stream_event(tx, CopilotStreamEvent::Cancelled);
                return Err(CalibrAxpError::Cancelled);
            }

            let body = json!({
                "model": config.model,
                "temperature": config.temperature,
                "messages": messages,
                "tools": tools,
            });

            let mut req = client.post(&endpoint).json(&body);
            if let Some(key) = auth_key {
                req = req.bearer_auth(key);
            }

            let resp = match req.send().await {
                Ok(r) => r,
                Err(err) => {
                    let axp_err = CalibrAxpError::Llm(format!("HTTP request failed: {err}"));
                    emit_stream_event(tx, CopilotStreamEvent::Error(axp_err.to_string()));
                    return Err(axp_err);
                }
            };

            let status = resp.status();
            let raw_text = match read_bounded_body(resp, MAX_HTTP_BODY_BYTES).await {
                Ok(text) => text,
                Err(err) => {
                    emit_stream_event(tx, CopilotStreamEvent::Error(err.to_string()));
                    return Err(err);
                }
            };

            if !status.is_success() {
                let err = CalibrAxpError::Llm(format!(
                    "LLM endpoint `{endpoint}` returned HTTP {status}: {}",
                    truncate_preview(&raw_text, 512)
                ));
                emit_stream_event(tx, CopilotStreamEvent::Error(err.to_string()));
                return Err(err);
            }

            let parsed: ChatCompletionsResponse = match serde_json::from_str(&raw_text) {
                Ok(p) => p,
                Err(err) => {
                    let axp_err =
                        CalibrAxpError::Llm(format!("invalid chat completion JSON: {err}"));
                    emit_stream_event(tx, CopilotStreamEvent::Error(axp_err.to_string()));
                    return Err(axp_err);
                }
            };

            let Some(choice) = parsed.choices.into_iter().next() else {
                let err = CalibrAxpError::Llm("LLM response contained no choices".to_owned());
                emit_stream_event(tx, CopilotStreamEvent::Error(err.to_string()));
                return Err(err);
            };

            let incoming_calls = choice.message.tool_calls.unwrap_or_default();
            if incoming_calls.is_empty() {
                let reply = choice.message.content.unwrap_or_default();
                let revision = self.engine().revision().await;
                emit_stream_event(
                    tx,
                    CopilotStreamEvent::AssistantReply {
                        reply: reply.clone(),
                        rounds: round + 1,
                    },
                );
                return Ok(LlmChatResponse {
                    reply,
                    tool_calls_made,
                    revision,
                });
            }

            if round == config.max_tool_rounds {
                let err = CalibrAxpError::Llm(format!(
                    "exceeded max_tool_rounds ({})",
                    config.max_tool_rounds
                ));
                emit_stream_event(tx, CopilotStreamEvent::Error(err.to_string()));
                return Err(err);
            }

            let normalized_calls: Vec<(String, IncomingToolCall)> = incoming_calls
                .into_iter()
                .enumerate()
                .map(|(idx, call)| {
                    let call_id = resolve_tool_call_id(call.id.as_deref(), round, idx);
                    (call_id, call)
                })
                .collect();

            let assistant_tool_calls: Vec<Value> = normalized_calls
                .iter()
                .map(|(call_id, call)| {
                    json!({
                        "id": call_id,
                        "type": call.kind,
                        "function": {
                            "name": call.function.name,
                            "arguments": format_arguments_string(&call.function.arguments),
                        }
                    })
                })
                .collect();

            messages.push(json!({
                "role": "assistant",
                "content": choice.message.content,
                "tool_calls": assistant_tool_calls,
            }));

            for (call_id, call) in normalized_calls {
                if cancel.load(Ordering::Relaxed) {
                    emit_stream_event(tx, CopilotStreamEvent::Cancelled);
                    return Err(CalibrAxpError::Cancelled);
                }

                let start_label = preview_tool_label(&call.function.name, &call.function.arguments);
                let detail = truncate_preview(
                    &format_arguments_string(&call.function.arguments),
                    MAX_STREAM_PREVIEW_CHARS,
                );
                emit_stream_event(
                    tx,
                    CopilotStreamEvent::ToolStarted {
                        tool: start_label,
                        detail,
                    },
                );

                let started = Instant::now();
                let (label, ok, output) = self
                    .dispatch_meta_tool(session_id, &call.function.name, &call.function.arguments)
                    .await;
                let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

                emit_stream_event(
                    tx,
                    CopilotStreamEvent::ToolFinished {
                        tool: label.clone(),
                        ok,
                        elapsed_ms,
                        summary: truncate_preview(&output, MAX_STREAM_PREVIEW_CHARS),
                    },
                );

                tool_calls_made.push(label);
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": output,
                }));
            }
        }

        let err = CalibrAxpError::Llm(format!(
            "exceeded max_tool_rounds ({})",
            config.max_tool_rounds
        ));
        emit_stream_event(tx, CopilotStreamEvent::Error(err.to_string()));
        Err(err)
    }

    async fn dispatch_meta_tool(
        &self,
        session_id: &SessionId,
        tool_name: &str,
        raw_args: &Value,
    ) -> (String, bool, String) {
        let args = match parse_tool_arguments(raw_args) {
            Ok(v) => v,
            Err(err) => {
                return (
                    tool_name.to_owned(),
                    false,
                    json!({ "error": err.to_string() }).to_string(),
                );
            }
        };

        let mut label = tool_name.to_owned();
        let result: Result<Value, CalibrAxpError> = match tool_name {
            "find_tools" => {
                let namespace = args.get("namespace").and_then(Value::as_str);
                let query = args.get("query").and_then(Value::as_str);
                let cursor = args.get("cursor").and_then(Value::as_str);
                let limit = args
                    .get("limit")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok());
                self.find_tools(session_id, namespace, query, cursor, limit)
                    .and_then(|resp| {
                        serde_json::to_value(resp)
                            .map_err(|err| CalibrAxpError::Llm(err.to_string()))
                    })
            }
            "inspect_tools" => extract_string_vec(&args, "names").and_then(|names| {
                self.inspect_tools(session_id, &names).and_then(|resp| {
                    serde_json::to_value(resp).map_err(|err| CalibrAxpError::Llm(err.to_string()))
                })
            }),
            "read_state" => extract_string_vec(&args, "uris").and_then(|uris| {
                self.read_state(session_id, &uris).and_then(|resp| {
                    serde_json::to_value(resp).map_err(|err| CalibrAxpError::Llm(err.to_string()))
                })
            }),
            "run_tool" => match args.get("name").and_then(Value::as_str) {
                Some(cap_name) => {
                    label = format!("run_tool:{cap_name}");
                    let params = args.get("params").cloned().unwrap_or_else(|| json!({}));
                    let dry_run = args
                        .get("dry_run")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let expected_revision = args
                        .get("expected_revision")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                    let wait_ms = args
                        .get("wait_ms")
                        .and_then(Value::as_u64)
                        .or(Some(DEFAULT_RUN_TOOL_WAIT_MS));
                    self.run_tool(
                        session_id,
                        cap_name,
                        params,
                        dry_run,
                        expected_revision,
                        wait_ms,
                    )
                    .await
                    .and_then(|resp| {
                        serde_json::to_value(resp)
                            .map_err(|err| CalibrAxpError::Llm(err.to_string()))
                    })
                }
                None => Err(CalibrAxpError::InvalidInput(
                    "missing string field `name` for `run_tool`".to_owned(),
                )),
            },
            "approve_job" => {
                let parsed_req = (|| -> Result<(JobId, String, ApprovalDecision, Option<Value>), CalibrAxpError> {
                    let job_id_val = args
                        .get("job_id")
                        .cloned()
                        .ok_or_else(|| CalibrAxpError::InvalidInput("missing field `job_id`".to_owned()))?;
                    let job_id: JobId = serde_json::from_value(job_id_val).map_err(|err| {
                        CalibrAxpError::InvalidInput(format!("invalid `job_id`: {err}"))
                    })?;
                    let approval_id = args
                        .get("approval_id")
                        .and_then(Value::as_str)
                        .ok_or_else(|| {
                            CalibrAxpError::InvalidInput("missing string field `approval_id`".to_owned())
                        })?
                        .to_owned();
                    let decision = parse_approval_decision(&args)?;
                    let input = args.get("input").cloned();
                    Ok((job_id, approval_id, decision, input))
                })();
                parsed_req.and_then(|(job_id, approval_id, decision, input)| {
                    self.approve_job(session_id, &job_id, approval_id, decision, input)
                        .and_then(|resp| {
                            serde_json::to_value(resp)
                                .map_err(|err| CalibrAxpError::Llm(err.to_string()))
                        })
                })
            }
            "read_artifact" => match args.get("artifact_id").and_then(Value::as_str) {
                Some(artifact_id) => {
                    let start = args.get("start").and_then(Value::as_u64);
                    let end_exclusive = args.get("end_exclusive").and_then(Value::as_u64);
                    self.read_artifact(artifact_id, start, end_exclusive)
                        .and_then(|slice| {
                            serde_json::to_value(slice)
                                .map_err(|err| CalibrAxpError::Llm(err.to_string()))
                        })
                }
                None => Err(CalibrAxpError::InvalidInput(
                    "missing string field `artifact_id` for `read_artifact`".to_owned(),
                )),
            },
            unknown => Err(CalibrAxpError::InvalidInput(format!(
                "unsupported meta-tool `{unknown}`"
            ))),
        };

        let (ok, content) = match result {
            Ok(val) => (true, val.to_string()),
            Err(err) => (false, json!({ "error": err.to_string() }).to_string()),
        };
        (label, ok, content)
    }
}
