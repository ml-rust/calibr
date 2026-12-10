//! Blackboard + fast direct path + 2 aligned workers + calibrated context compaction
//! + `rkyv` session persistence harness over [`CalibrAxpHost`].

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use axp_proto::{Capability, JobStatusProto, SessionId};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::mpsc::UnboundedSender;

use crate::engine::{
    STATE_URI_DOCUMENT_HISTORY, STATE_URI_PROJECT_SUMMARY, STATE_URI_SELECTION_ACTIVE,
    STATE_URI_SOLVER_STATUS, STATE_URI_VIEWPORT_CAMERA,
};
use crate::error::CalibrAxpError;
use crate::llm::{
    ChatCompletionsResponse, CopilotStreamEvent, DEFAULT_RUN_TOOL_WAIT_MS, HTTP_CHAT_TIMEOUT,
    LlmChatResponse, LlmConfig, LlmUsage, MAX_HTTP_BODY_BYTES, MAX_STREAM_PREVIEW_CHARS,
    build_http_client, emit_stream_event, format_arguments_string, parse_tool_arguments,
    read_bounded_body, resolve_tool_call_id, send_chat_completion_request, truncate_preview,
    validate_base_url,
};
use crate::meta_tools::CalibrAxpHost;
use crate::provider::CALIBR_CAPABILITY_NAMES;

/// Capability excluded from autonomous LLM execution (requires explicit human approval).
const AUTONOMOUS_EXCLUDED_CAPABILITY: &str = "calibr.doc.reset";

/// Maximum LLM completion rounds allowed inside a delegated worker.
pub const WORKER_MAX_ROUNDS: usize = 4;

/// Shared maximum number of tool calls permitted across a single user turn (including workers).
pub const SHARED_TURN_TOOL_BUDGET: usize = 20;

/// Context utilization percentage at which automatic compaction triggers.
pub const COMPACTION_TRIGGER_PERCENT: usize = 80;

/// Target context utilization percentage after compaction completes.
pub const COMPACTION_TARGET_PERCENT: usize = 55;

/// Binary magic header prefixing persisted `rkyv` session archives.
pub const SESSION_MAGIC: &[u8; 8] = b"CALRSES1";

/// Schema version stored in [`PersistedSession::version`].
pub const PERSISTED_SESSION_VERSION: u32 = 1;

/// Fixed token overhead accounting for base system prompt and active tool schemas.
const FIXED_SCHEMA_OVERHEAD_TOKENS: usize = 420;

/// Built-in Calibr CAD engineering skill prompt teaching exact `.calibr` CST primitives,
/// A-to-Z tool order, and mandatory live tool execution.
pub const CALIBR_CAD_SKILL: &str = "\
Calibr CAD assistant. Use tools or delegate_worker (modeler|analyst_and_mfg).
1. Consult first on open-ended requests or pure questions; do NOT mutate until specs are given/confirmed.
2. Never print CST; call calibr_doc_apply_cst (dry_run:false, skip dry runs). Put mm on EVERY number/point, 1 key=value/line.
3. Never put 2 boxes on 1 body. Use distinct body IDs or ONE extrude polygon (plane=\"yz\"/\"xz\"/\"xy\"). On plane=\"xz\" (-Y normal), cut needs symmetric=true and origin_uv=(x,z).
CST:
calibr 1
units mm
lifecycle in_work
body 1 \"Stand\"
feature 1 extrude \"Profile\" body=1 {
  plane = \"yz\"
  points = \"[(0 mm,0 mm),(90 mm,0 mm),(90 mm,22 mm),(82 mm,22 mm),(82 mm,10 mm),(66 mm,10 mm),(38 mm,92 mm),(28 mm,92 mm),(56 mm,10 mm),(0 mm,10 mm)]\"
  distance = 76 mm
}
feature 2 cut \"Slot\" body=1 deps=1 {
  plane = \"xz\"
  origin_uv = (30 mm,16 mm)
  width = 16 mm
  height = 26 mm
  distance = 120 mm
  symmetric = true
}
Reply concisely (<120 words, EN/BM) as one assistant (\"I built...\"). Never mention internal workers, tools, jobs, dry runs, or unasked-for caveats.";

/// System prompt for a fresh-context delegated specialist worker.
const WORKER_SYSTEM_PROMPT: &str = "\
You are a focused Calibr engineering specialist worker.
Execute ONLY the assigned task using your scoped typed tools, then return a concise summary \
with exact revision tags, numeric results, and output paths.
Inside `.calibr` CST `{ ... }` blocks, put ONE `key = value` per line and always include units (e.g. `origin = (0 mm, 58 mm, 10 mm)`, `width = 80 mm`).";

/// Modeler specialist worker capability scope.
pub const MODELER_CAPABILITIES: &[&str] = &[
    "calibr.doc.apply_cst",
    "calibr.param.set",
    "calibr.feature.extrude",
    "calibr.feature.hole",
    "calibr.feature.fillet",
    "calibr.doc.undo",
    "calibr.doc.redo",
    "calibr.doc.history",
    "calibr.tutor.diagnose",
    "calibr.io.import",
    "calibr.material.assign",
    "calibr.view.camera",
    "calibr.ui.action",
];

/// Analyst and manufacturing specialist worker capability scope.
pub const ANALYST_AND_MFG_CAPABILITIES: &[&str] = &[
    "calibr.sim.fea",
    "calibr.sim.cfd",
    "calibr.sim.mbd",
    "calibr.assembly.mate",
    "calibr.assembly.interference",
    "calibr.hygiene.audit",
    "calibr.review.drawing",
    "calibr.review.tooling",
    "calibr.drawing.generate",
    "calibr.cam.generate",
    "calibr.io.export",
    "calibr.fs.list_files",
    "calibr.view.screenshot",
    "calibr.view.camera",
];

/// Specialist worker scope aligned to Calibr's modeling vs. analysis/manufacturing domains.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerKind {
    /// Parametric CST modeling, features, sketch diagnosis, import, and material assignment.
    Modeler,
    /// FEA/CFD/MBD simulation, assembly, hygiene/reviews, 2D drawings, CAM, and export.
    AnalystAndMfg,
}

impl WorkerKind {
    /// Returns the canonical snake_case identifier for this worker.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Modeler => "modeler",
            Self::AnalystAndMfg => "analyst_and_mfg",
        }
    }

    /// Parses a worker identifier (`"modeler"` or `"analyst_and_mfg"`).
    pub fn from_str_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "modeler" => Some(Self::Modeler),
            "analyst_and_mfg" => Some(Self::AnalystAndMfg),
            _ => None,
        }
    }

    /// Returns the exact list of Calibr AXP capabilities granted to this worker.
    pub const fn capabilities(self) -> &'static [&'static str] {
        match self {
            Self::Modeler => MODELER_CAPABILITIES,
            Self::AnalystAndMfg => ANALYST_AND_MFG_CAPABILITIES,
        }
    }
}

/// Converts a dotted AXP capability name (e.g. `calibr.param.set`) to an OpenAI
/// function identifier (`calibr_param_set`).
pub fn capability_to_openai_name(cap_name: &str) -> String {
    cap_name.replace('.', "_")
}

/// Resolves an OpenAI function identifier (`calibr_param_set`) back to its registered
/// AXP capability name (`calibr.param.set`), excluding destructive `calibr.doc.reset`.
pub fn openai_to_capability_name(openai_name: &str) -> Option<&'static str> {
    for &cap in CALIBR_CAPABILITY_NAMES {
        if cap == AUTONOMOUS_EXCLUDED_CAPABILITY {
            continue;
        }
        if cap.len() == openai_name.len()
            && cap
                .bytes()
                .zip(openai_name.bytes())
                .all(|(a, b)| (a == b'.' && b == b'_') || a == b)
        {
            return Some(cap);
        }
    }
    None
}

/// Projects `capabilities` into OpenAI function-calling tool schemas using live
/// session-scoped descriptions and JSON Schemas from `host`.
///
/// Always excludes `calibr.doc.reset` so autonomous turns cannot trigger destructive resets.
pub fn project_capabilities_to_openai_tools(
    host: &CalibrAxpHost,
    session_id: &SessionId,
    capabilities: &[&str],
) -> Result<Vec<Value>, CalibrAxpError> {
    let filtered: Vec<String> = capabilities
        .iter()
        .copied()
        .filter(|cap| *cap != AUTONOMOUS_EXCLUDED_CAPABILITY)
        .map(str::to_owned)
        .collect();
    if filtered.is_empty() {
        return Ok(Vec::new());
    }

    let index = host.find_tools(session_id, Some("calibr"), None, None, None)?;
    let desc_map: BTreeMap<String, String> = index
        .entries
        .into_iter()
        .map(|entry| (entry.name, entry.desc))
        .collect();

    let visible: Vec<String> = filtered
        .into_iter()
        .filter(|name| desc_map.contains_key(name))
        .collect();
    if visible.is_empty() {
        return Ok(Vec::new());
    }

    let details = host.inspect_tools(session_id, &visible)?;
    let mut tools = Vec::with_capacity(visible.len());
    for cap_name in visible {
        let Some(detail) = details.capabilities.get(&cap_name) else {
            continue;
        };
        let description = desc_map
            .get(&cap_name)
            .cloned()
            .filter(|d| !d.is_empty())
            .unwrap_or_else(|| detail.signature.clone());
        tools.push(json!({
            "type": "function",
            "function": {
                "name": capability_to_openai_name(&cap_name),
                "description": description,
                "parameters": detail.schema,
            }
        }));
    }
    Ok(tools)
}

/// Returns the OpenAI function schema for `delegate_worker`.
pub fn delegate_worker_tool_schema() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "delegate_worker",
            "description": "Delegate a focused sub-task to a fresh-context specialist worker ('modeler' for CST/geometry/materials, 'analyst_and_mfg' for FEA/CFD/MBD/assembly/drawing/CAM/export).",
            "parameters": {
                "type": "object",
                "properties": {
                    "worker": {
                        "type": "string",
                        "enum": ["modeler", "analyst_and_mfg"],
                        "description": "Target specialist worker scope."
                    },
                    "task": {
                        "type": "string",
                        "description": "Self-contained engineering sub-task for the worker."
                    }
                },
                "required": ["worker", "task"],
                "additionalProperties": false
            }
        }
    })
}

/// System 1 deterministic turn-intent classification gating which AXP tools the LLM may see.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnIntent {
    /// Open-ended design request or pure advice question: strip all tools so the model consults first.
    ConsultOnly,
    /// Read-only inspection / strength / DFM question: expose only non-mutating analysis tools.
    AnalyzeReadOnly,
    /// Explicit specs, edit/export command, or user confirmation: unlock full modeling & export tools.
    ExecuteWrite,
}

/// Non-mutating read and analysis capabilities allowed under [`TurnIntent::AnalyzeReadOnly`].
const READ_ONLY_ANALYSIS_CAPABILITIES: &[&str] = &[
    "calibr.doc.history",
    "calibr.sim.fea",
    "calibr.sim.cfd",
    "calibr.sim.mbd",
    "calibr.hygiene.audit",
    "calibr.tutor.diagnose",
    "calibr.review.drawing",
    "calibr.review.tooling",
    "calibr.assembly.interference",
    "calibr.fs.list_files",
];

/// Extracts the raw user request text when `calibr-app` prepends `[Active Context]...\n\n[User Request]\n`.
fn extract_raw_user_request(prompt: &str) -> &str {
    prompt
        .rsplit_once("[User Request]")
        .map(|(_, tail)| tail.trim())
        .unwrap_or_else(|| prompt.trim())
}

fn is_cad_unit(unit: &str) -> bool {
    matches!(
        unit,
        "mm" | "cm"
            | "m"
            | "in"
            | "inch"
            | "inches"
            | "deg"
            | "degree"
            | "degrees"
            | "°"
            | "n"
            | "kg"
            | "g"
            | "mpa"
            | "kpa"
            | "pa"
            | "bar"
            | "rpm"
            | "%"
    )
}

fn has_numeric_spec(lower: &str) -> bool {
    let raw_tokens: Vec<&str> = lower
        .split(|c: char| !(c.is_alphanumeric() || matches!(c, '.' | '°' | '%' | '×' | '-')))
        .map(|s| s.trim_matches(|c: char| matches!(c, '.' | '-')))
        .filter(|s| !s.is_empty())
        .collect();

    for (idx, tok) in raw_tokens.iter().enumerate() {
        if !tok.chars().next().is_some_and(|c| c.is_ascii_digit()) {
            continue;
        }
        let mut saw_dot = false;
        let mut split_at = 0;
        for (byte_idx, ch) in tok.char_indices() {
            if ch.is_ascii_digit() {
                split_at = byte_idx + ch.len_utf8();
            } else if ch == '.' && !saw_dot {
                saw_dot = true;
                split_at = byte_idx + ch.len_utf8();
            } else {
                break;
            }
        }
        let suffix = &tok[split_at..];
        if !suffix.is_empty() {
            if is_cad_unit(suffix) {
                return true;
            }
            if let Some(rest) = suffix
                .strip_prefix('x')
                .or_else(|| suffix.strip_prefix('×'))
                && rest.chars().next().is_some_and(|c| c.is_ascii_digit())
            {
                return true;
            }
        } else if let Some(next_tok) = raw_tokens.get(idx + 1)
            && (is_cad_unit(next_tok) || matches!(*next_tok, "x" | "×"))
        {
            return true;
        }
    }
    false
}

/// Deterministic System 1 intent gate classifying a user prompt before tool schemas are exposed.
#[must_use]
pub fn classify_turn_intent(prompt: &str) -> TurnIntent {
    let raw = extract_raw_user_request(prompt);
    let lower = raw.to_ascii_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect();
    let has_any_word = |needles: &[&str]| needles.iter().any(|n| words.contains(n));
    let has_any_phrase = |phrases: &[&[&str]]| {
        phrases
            .iter()
            .any(|p| !p.is_empty() && words.windows(p.len()).any(|win| win == *p))
    };

    let has_explicit_write_verb = has_any_word(&[
        // English CAD write/export/modeling commands
        "export", "stl", "3mf", "step", "stp", "svg", "dxf", "drawing", "cam", "gcode", "toolpath",
        "add", "cut", "cutout", "hole", "slot", "fillet", "chamfer", "extrude", "revolve", "box",
        "cylinder", "switch", "change", "set", "assign", "apply", "update", "modify", "resize",
        "widen", "deepen", "move", "delete", "remove", "undo", "redo", "import", "mate", "rename",
        "param", // Bahasa Malaysia CAD write/confirm commands
        "tambah", "buang", "ubah", "tukar", "eksport", "potong", "lubang", "teruskan", "buatkan",
        "bina", "setuju",
    ]) || has_any_phrase(&[&["g", "code"], &["re", "export"]]);

    let is_question = lower.trim_end().ends_with('?');
    let trimmed_standalone = lower.trim().trim_end_matches(['!', '.']);
    let has_leading_confirm = !is_question
        && words
            .first()
            .is_some_and(|w| matches!(*w, "yes" | "yep" | "ok" | "okay" | "sure" | "ya"));
    let has_confirmation = has_any_phrase(&[
        &["go", "ahead"],
        &["sounds", "good"],
        &["looks", "good"],
        &["build", "it"],
        &["do", "it"],
        &["make", "it"],
    ]) || has_any_word(&["proceed", "confirm", "approve"])
        || has_leading_confirm
        || matches!(
            trimmed_standalone,
            "yes"
                | "yep"
                | "ok"
                | "okay"
                | "sure"
                | "go"
                | "build"
                | "proceed"
                | "ya"
                | "setuju"
                | "teruskan"
        );

    if has_numeric_spec(&lower) || has_explicit_write_verb || has_confirmation {
        return TurnIntent::ExecuteWrite;
    }

    let has_analysis_intent = has_any_word(&[
        // English read-only analysis & inspection
        "strong",
        "strength",
        "break",
        "stress",
        "fea",
        "deflect",
        "deflection",
        "cfd",
        "flow",
        "fluid",
        "mbd",
        "dynamics",
        "dfm",
        "audit",
        "hygiene",
        "diagnose",
        "interference",
        "collision",
        "inspect",
        "check",
        "review",
        "history",
        // Bahasa Malaysia analysis & inspection
        "semak",
        "kuat",
        "tebal",
        "ketebalan",
        "selamat",
        "periksa",
    ]) || has_any_phrase(&[
        &["hold", "a"],
        &["hold", "my"],
        &["von", "mises"],
        &["safety", "factor"],
        &["wall", "thickness"],
        &["list", "files"],
    ]);
    if has_analysis_intent {
        return TurnIntent::AnalyzeReadOnly;
    }

    TurnIntent::ConsultOnly
}

/// Intent-selects 5–7 direct typed capabilities for `prompt` (never `calibr.doc.reset`).
pub fn select_direct_tools_for_prompt(prompt: &str) -> Vec<&'static str> {
    let lower = prompt.to_ascii_lowercase();
    let has_any = |needles: &[&str]| needles.iter().any(|n| lower.contains(n));

    let sim_match = has_any(&[
        "fea",
        "stress",
        "von mises",
        "load",
        "mesh",
        "cfd",
        "fluid",
        "flow",
        "pipe",
        "aero",
        "thermal",
        "mbd",
        "dynamics",
        "gravity",
        "simulat",
    ]);
    let mfg_match = has_any(&[
        "drawing",
        "svg",
        "dxf",
        "pdf",
        "cam",
        "gcode",
        "g-code",
        "cnc",
        "toolpath",
        "export",
        "stl",
        "step",
        "3mf",
        "obj",
        "screenshot",
        "file",
    ]);
    let review_match = has_any(&[
        "mate",
        "assembly",
        "interference",
        "clearance",
        "mold",
        "draft",
        "tooling",
        "hygiene",
        "audit",
        "diagnose",
        "sketch",
        "dof",
        "review",
    ]);

    let mut selected: Vec<&'static str> = Vec::with_capacity(7);
    let mut push_unique = |cap: &'static str| {
        if cap != AUTONOMOUS_EXCLUDED_CAPABILITY && !selected.contains(&cap) && selected.len() < 7 {
            selected.push(cap);
        }
    };

    if sim_match {
        for cap in [
            "calibr.sim.fea",
            "calibr.sim.cfd",
            "calibr.sim.mbd",
            "calibr.material.assign",
            "calibr.doc.history",
            "calibr.hygiene.audit",
            "calibr.view.camera",
        ] {
            push_unique(cap);
        }
    } else if mfg_match {
        for cap in [
            "calibr.drawing.generate",
            "calibr.cam.generate",
            "calibr.io.export",
            "calibr.review.drawing",
            "calibr.fs.list_files",
            "calibr.view.screenshot",
            "calibr.view.camera",
        ] {
            push_unique(cap);
        }
    } else if review_match {
        for cap in [
            "calibr.assembly.mate",
            "calibr.assembly.interference",
            "calibr.review.tooling",
            "calibr.hygiene.audit",
            "calibr.tutor.diagnose",
            "calibr.doc.history",
            "calibr.view.camera",
        ] {
            push_unique(cap);
        }
    } else {
        for cap in [
            "calibr.doc.apply_cst",
            "calibr.param.set",
            "calibr.feature.extrude",
            "calibr.feature.hole",
            "calibr.feature.fillet",
            "calibr.material.assign",
            "calibr.view.camera",
        ] {
            push_unique(cap);
        }
    }

    selected
}

/// Deterministic session facts updated directly from engine state and tool outputs.
#[derive(
    Debug,
    Clone,
    Default,
    PartialEq,
    Eq,
    Serialize,
    Deserialize,
    rkyv::Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
#[rkyv(derive(Debug))]
pub struct PinnedFacts {
    /// Latest authoritative document revision tag (for example `"rev-2"`).
    pub revision_tag: String,
    /// Active body identifier or label, if present.
    pub active_body: Option<String>,
    /// Active feature identifier or label, if present.
    pub active_feature: Option<String>,
    /// Assigned engineering material preset slug, if any.
    pub material: Option<String>,
    /// Workspace paths exported or generated during this session.
    pub exported_paths: Vec<String>,
    /// Content-addressed AXP artifact identifiers produced during this session.
    pub artifact_ids: Vec<String>,
}

impl PinnedFacts {
    /// Refreshes deterministic facts from the live blackboard snapshots on `host`.
    pub fn refresh_from_blackboard(&mut self, host: &CalibrAxpHost, session_id: &SessionId) {
        let uris = vec![
            STATE_URI_PROJECT_SUMMARY.to_owned(),
            STATE_URI_SELECTION_ACTIVE.to_owned(),
            STATE_URI_DOCUMENT_HISTORY.to_owned(),
        ];
        let Ok(batch) = host.read_state(session_id, &uris) else {
            return;
        };
        if let Some(summary) = batch.entries.get(STATE_URI_PROJECT_SUMMARY)
            && let Some(rev) = summary.value.get("revision_tag").and_then(Value::as_str)
        {
            self.revision_tag = rev.to_owned();
        }
        if let Some(history) = batch.entries.get(STATE_URI_DOCUMENT_HISTORY) {
            if let Some(body_id) = history.value.get("active_body_id").and_then(Value::as_u64) {
                self.active_body = Some(format!("body:{body_id}"));
            }
            if let Some(feat_id) = history
                .value
                .get("active_feature_id")
                .and_then(Value::as_u64)
            {
                self.active_feature = Some(format!("feature:{feat_id}"));
            }
            if let Some(bodies) = history.value.get("bodies").and_then(Value::as_array) {
                for body in bodies {
                    if let Some(mat) = body.get("material").and_then(Value::as_str)
                        && !mat.trim().is_empty()
                    {
                        self.material = Some(mat.to_owned());
                        break;
                    }
                }
            }
        }
    }

    /// Updates pinned facts deterministically from a completed tool result payload.
    pub fn record_tool_output(
        &mut self,
        cap_name: &str,
        result: Option<&Value>,
        revision: Option<&str>,
        artifact_ids: &[String],
    ) {
        if let Some(rev) = revision {
            self.revision_tag = rev.to_owned();
        }
        for aid in artifact_ids {
            if !aid.is_empty() && !self.artifact_ids.contains(aid) {
                self.artifact_ids.push(aid.clone());
            }
        }
        let Some(val) = result else {
            return;
        };
        if let Some(rev) = val.get("revision_tag").and_then(Value::as_str) {
            self.revision_tag = rev.to_owned();
        }
        if cap_name == "calibr.material.assign"
            && let Some(preset) = val.get("preset").and_then(Value::as_str)
        {
            self.material = Some(preset.to_owned());
        }
        if let Some(path) = val.get("path").and_then(Value::as_str)
            && !path.trim().is_empty()
            && !self.exported_paths.iter().any(|p| p == path)
        {
            self.exported_paths.push(path.to_owned());
        }
        for key in ["artifact_id", "step_artifact_id"] {
            if let Some(aid) = val.get(key).and_then(Value::as_str)
                && !aid.trim().is_empty()
                && !self.artifact_ids.iter().any(|existing| existing == aid)
            {
                self.artifact_ids.push(aid.to_owned());
            }
        }
    }
}

/// Compact narrative summary of session intent, constraints, and decisions.
#[derive(
    Debug,
    Clone,
    Default,
    PartialEq,
    Eq,
    Serialize,
    Deserialize,
    rkyv::Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
#[rkyv(derive(Debug))]
pub struct NarrativeMemory {
    /// High-level engineering objective of the session.
    pub goal: String,
    /// Persistent design constraints (dimensions, materials, tolerances, PTNs).
    pub constraints: Vec<String>,
    /// Completed engineering decisions and outcomes.
    pub decisions: Vec<String>,
}

/// Combined deterministic pinned facts and compact narrative memory.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionMemory {
    /// Deterministic facts synchronized from engine state and tool outputs.
    pub pinned: PinnedFacts,
    /// Narrative goal, constraints, and decisions folded from compacted turns.
    pub narrative: NarrativeMemory,
}

impl SessionMemory {
    /// Renders a compact plain-text representation suitable for system-context injection.
    pub fn render_compact(&self) -> String {
        let mut lines = Vec::new();
        lines.push(format!(
            "PinnedFacts: rev={}, body={}, feature={}, material={}",
            if self.pinned.revision_tag.is_empty() {
                "rev-0"
            } else {
                &self.pinned.revision_tag
            },
            self.pinned.active_body.as_deref().unwrap_or("none"),
            self.pinned.active_feature.as_deref().unwrap_or("none"),
            self.pinned.material.as_deref().unwrap_or("default"),
        ));
        if !self.pinned.exported_paths.is_empty() {
            lines.push(format!("Paths: {}", self.pinned.exported_paths.join(", ")));
        }
        if !self.pinned.artifact_ids.is_empty() {
            lines.push(format!(
                "Artifacts: {}",
                self.pinned.artifact_ids.join(", ")
            ));
        }
        if !self.narrative.goal.trim().is_empty() {
            lines.push(format!("Goal: {}", self.narrative.goal.trim()));
        }
        if !self.narrative.constraints.is_empty() {
            lines.push(format!(
                "Constraints: {}",
                self.narrative.constraints.join(" | ")
            ));
        }
        if !self.narrative.decisions.is_empty() {
            lines.push(format!(
                "Decisions: {}",
                self.narrative.decisions.join(" | ")
            ));
        }
        lines.join("\n")
    }
}

/// Single persisted chat turn stored inside [`PersistedSession`].
#[derive(
    Debug,
    Clone,
    PartialEq,
    Eq,
    Serialize,
    Deserialize,
    rkyv::Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
#[rkyv(derive(Debug))]
pub struct PersistedTurn {
    /// OpenAI chat message role (`"user"` or `"assistant"`).
    pub role: String,
    /// Message text content.
    pub content: String,
}

/// Versioned `rkyv` session archive storing pinned facts, narrative memory,
/// retained turns, and token accounting.
#[derive(
    Debug,
    Clone,
    PartialEq,
    Eq,
    Serialize,
    Deserialize,
    rkyv::Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
#[rkyv(derive(Debug))]
pub struct PersistedSession {
    /// Archive format version ([`PERSISTED_SESSION_VERSION`]).
    pub version: u32,
    /// Deterministic pinned facts.
    pub pinned: PinnedFacts,
    /// Compact narrative memory.
    pub narrative: NarrativeMemory,
    /// Retained conversation turns.
    pub turns: Vec<PersistedTurn>,
    /// Last provider-reported prompt token count (`0` when unavailable).
    pub last_prompt_tokens: u32,
    /// Number of completed context compactions in this session.
    pub compacted_count: u32,
}

/// Current context window utilization metrics for an [`AssistantHarness`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextBudgetStatus {
    /// Estimated or provider-anchored tokens currently occupying the context window.
    pub used_tokens: usize,
    /// Configured context window limit in tokens.
    pub limit_tokens: usize,
    /// Integer utilization percentage (`used_tokens * 100 / limit_tokens`).
    pub percent: usize,
    /// Number of context compactions performed in this session.
    pub compacted_count: u32,
}

/// Report returned by [`AssistantHarness::compact_now`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionReport {
    /// Estimated context tokens before compaction.
    pub before_tokens: usize,
    /// Estimated context tokens after compaction.
    pub after_tokens: usize,
    /// Number of older turns folded into narrative memory.
    pub turns_folded: usize,
    /// `true` when compaction was skipped (for example, zero uncompacted turns).
    pub skipped: bool,
}

/// Estimates token count for `text` using the calibrated character-class formula:
/// `ceil(ascii_alnum / 3.5 + punct_or_digits / 1.8 + non_ascii_bytes / 1.5)`.
pub fn estimate_tokens(text: &str) -> usize {
    let mut ascii_alnum = 0_usize;
    let mut punct_or_digits = 0_usize;
    let mut non_ascii_bytes = 0_usize;
    for ch in text.chars() {
        if ch.is_ascii_digit() || ch.is_ascii_punctuation() {
            punct_or_digits += 1;
        } else if ch.is_ascii() {
            ascii_alnum += 1;
        } else {
            non_ascii_bytes += ch.len_utf8();
        }
    }
    let raw = (ascii_alnum as f64) / 3.5
        + (punct_or_digits as f64) / 1.8
        + (non_ascii_bytes as f64) / 1.5;
    raw.ceil() as usize
}

/// Persists `session` to `path` with the `CALRSES1` magic header, `rkyv` binary encoding,
/// `0o600` Unix permissions, `sync_all()`, and atomic `rename`.
pub fn save_persisted_session_rkyv(
    session: &PersistedSession,
    path: &Path,
) -> Result<(), CalibrAxpError> {
    let encoded = rkyv::to_bytes::<rkyv::rancor::Error>(session).map_err(|err| {
        CalibrAxpError::Filesystem(format!("failed to encode rkyv session: {err}"))
    })?;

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

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("session.rkyv");
    let tmp_name = format!(".{file_name}.tmp.{}", std::process::id());
    let tmp_path = path.with_file_name(tmp_name);

    let write_res = (|| -> Result<(), CalibrAxpError> {
        let mut file = open_private_temp_file(&tmp_path)?;
        file.write_all(SESSION_MAGIC).map_err(|err| {
            CalibrAxpError::Filesystem(format!("failed to write session magic header: {err}"))
        })?;
        file.write_all(encoded.as_slice()).map_err(|err| {
            CalibrAxpError::Filesystem(format!("failed to write rkyv session payload: {err}"))
        })?;
        file.sync_all().map_err(|err| {
            CalibrAxpError::Filesystem(format!("failed to sync session temp file: {err}"))
        })?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }

    std::fs::rename(&tmp_path, path).map_err(|err| {
        let _ = std::fs::remove_file(&tmp_path);
        CalibrAxpError::Filesystem(format!(
            "failed to atomically rename `{}` to `{}`: {err}",
            tmp_path.display(),
            path.display()
        ))
    })
}

#[cfg(unix)]
fn open_private_temp_file(path: &Path) -> Result<std::fs::File, CalibrAxpError> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)
        .map_err(|err| {
            CalibrAxpError::Filesystem(format!(
                "failed to create session temp file `{}`: {err}",
                path.display()
            ))
        })
}

#[cfg(not(unix))]
fn open_private_temp_file(path: &Path) -> Result<std::fs::File, CalibrAxpError> {
    std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .map_err(|err| {
            CalibrAxpError::Filesystem(format!(
                "failed to create session temp file `{}`: {err}",
                path.display()
            ))
        })
}

/// Reads and bytecheck-validates a [`PersistedSession`] archive from `path`.
pub fn load_persisted_session_rkyv(path: &Path) -> Result<PersistedSession, CalibrAxpError> {
    let raw = std::fs::read(path).map_err(|err| {
        CalibrAxpError::Filesystem(format!("failed to read `{}`: {err}", path.display()))
    })?;
    if raw.len() < SESSION_MAGIC.len() || &raw[..SESSION_MAGIC.len()] != SESSION_MAGIC {
        return Err(CalibrAxpError::InvalidInput(format!(
            "corrupt or unrecognized session magic header in `{}`",
            path.display()
        )));
    }
    let payload = &raw[SESSION_MAGIC.len()..];
    let mut aligned: rkyv::util::AlignedVec<16> =
        rkyv::util::AlignedVec::with_capacity(payload.len());
    aligned.extend_from_slice(payload);

    let archived = rkyv::access::<ArchivedPersistedSession, rkyv::rancor::Error>(
        aligned.as_slice(),
    )
    .map_err(|err| {
        CalibrAxpError::InvalidInput(format!(
            "rkyv bytecheck validation failed for `{}`: {err}",
            path.display()
        ))
    })?;

    let version = archived.version.to_native();
    if version != PERSISTED_SESSION_VERSION {
        return Err(CalibrAxpError::InvalidInput(format!(
            "unsupported persisted session version {version} (expected {PERSISTED_SESSION_VERSION})"
        )));
    }

    rkyv::deserialize::<PersistedSession, rkyv::rancor::Error>(archived).map_err(|err| {
        CalibrAxpError::InvalidInput(format!(
            "failed to deserialize rkyv session `{}`: {err}",
            path.display()
        ))
    })
}

/// Stateful assistant harness combining blackboard pre-injection, fast direct typed tools,
/// 2 aligned specialist workers, calibrated compaction with hysteresis, and `rkyv` persistence.
#[derive(Debug, Clone, Default)]
pub struct AssistantHarness {
    /// Combined pinned facts and narrative memory.
    pub memory: SessionMemory,
    /// Retained conversation turns.
    pub turns: Vec<PersistedTurn>,
    /// Last provider-reported prompt token count (cleared upon compaction).
    last_prompt_tokens: Option<usize>,
    /// Number of completed context compactions.
    compacted_count: u32,
}

impl AssistantHarness {
    /// Creates an empty [`AssistantHarness`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Exports the current harness state into a versioned [`PersistedSession`].
    pub fn to_persisted_session(&self) -> PersistedSession {
        PersistedSession {
            version: PERSISTED_SESSION_VERSION,
            pinned: self.memory.pinned.clone(),
            narrative: self.memory.narrative.clone(),
            turns: self.turns.clone(),
            last_prompt_tokens: u32::try_from(self.last_prompt_tokens.unwrap_or(0))
                .unwrap_or(u32::MAX),
            compacted_count: self.compacted_count,
        }
    }

    /// Reconstructs an [`AssistantHarness`] from a [`PersistedSession`].
    pub fn from_persisted_session(session: PersistedSession) -> Self {
        Self {
            memory: SessionMemory {
                pinned: session.pinned,
                narrative: session.narrative,
            },
            turns: session.turns,
            last_prompt_tokens: if session.last_prompt_tokens == 0 {
                None
            } else {
                Some(session.last_prompt_tokens as usize)
            },
            compacted_count: session.compacted_count,
        }
    }

    /// Saves this session atomically to `path` in `rkyv` binary format.
    pub fn save_session_rkyv(&self, path: &Path) -> Result<(), CalibrAxpError> {
        let persisted = self.to_persisted_session();
        save_persisted_session_rkyv(&persisted, path)
    }

    /// Loads and validates an [`AssistantHarness`] from an `rkyv` archive at `path`.
    pub fn load_session_rkyv(path: &Path) -> Result<Self, CalibrAxpError> {
        let persisted = load_persisted_session_rkyv(path)?;
        Ok(Self::from_persisted_session(persisted))
    }

    /// Appends a user or assistant turn to the retained conversation history.
    pub fn push_turn(&mut self, role: impl Into<String>, content: impl Into<String>) {
        self.turns.push(PersistedTurn {
            role: role.into(),
            content: content.into(),
        });
    }

    /// Records the latest provider-reported token usage to anchor future budget estimates.
    pub fn record_usage(&mut self, usage: LlmUsage) {
        if usage.prompt_tokens > 0 {
            self.last_prompt_tokens = Some(usage.prompt_tokens);
        }
    }

    /// Estimates current context tokens from system prompt + memory + schemas + retained turns.
    fn estimate_local_tokens(&self) -> usize {
        let mut total = FIXED_SCHEMA_OVERHEAD_TOKENS
            .saturating_add(estimate_tokens(CALIBR_CAD_SKILL))
            .saturating_add(estimate_tokens(&self.memory.render_compact()));
        for turn in &self.turns {
            total = total
                .saturating_add(4)
                .saturating_add(estimate_tokens(&turn.content));
        }
        total
    }

    /// Returns current context window utilization anchored to provider `usage.prompt_tokens`
    /// when available.
    pub fn context_usage(&self, config: &LlmConfig) -> ContextBudgetStatus {
        let limit_tokens = config.context_window_tokens.max(1);
        let local = self.estimate_local_tokens();
        let used_tokens = match self.last_prompt_tokens {
            Some(reported) => local.max(reported),
            None => local,
        };
        let percent = used_tokens.saturating_mul(100) / limit_tokens;
        ContextBudgetStatus {
            used_tokens,
            limit_tokens,
            percent,
            compacted_count: self.compacted_count,
        }
    }

    /// Compacts older conversation turns into [`NarrativeMemory`] down to `<= 55%` of
    /// `config.context_window_tokens` while preserving [`PinnedFacts`] verbatim.
    ///
    /// Prunes verbose tool blobs first, keeps the latest 4 turns (shrinking to 2 if still
    /// above target), and requests a `tools: []` LLM narrative summary with a deterministic
    /// fallback if the summary HTTP call fails.
    pub async fn compact_now(
        &mut self,
        config: &LlmConfig,
    ) -> Result<CompactionReport, CalibrAxpError> {
        let status_before = self.context_usage(config);
        let before_tokens = status_before.used_tokens;
        let limit_tokens = status_before.limit_tokens;
        let target_tokens = limit_tokens.saturating_mul(COMPACTION_TARGET_PERCENT) / 100;

        if self.turns.is_empty() {
            return Ok(CompactionReport {
                before_tokens,
                after_tokens: before_tokens,
                turns_folded: 0,
                skipped: true,
            });
        }

        // Phase 1: prune verbose tool output blobs in older turns first.
        let mut pruned_any = false;
        let keep_unpruned_tail = 2_usize;
        let prune_limit = self.turns.len().saturating_sub(keep_unpruned_tail);
        for turn in self.turns.iter_mut().take(prune_limit) {
            if turn.content.len() > 600 {
                let compact = truncate_preview(&turn.content, 240);
                turn.content = format!("{compact} [pruned]");
                pruned_any = true;
            }
        }

        // Re-evaluate local budget after pruning.
        let after_prune = self.estimate_local_tokens();
        if pruned_any && after_prune <= target_tokens {
            self.last_prompt_tokens = None;
            self.compacted_count = self.compacted_count.saturating_add(1);
            return Ok(CompactionReport {
                before_tokens,
                after_tokens: after_prune,
                turns_folded: 0,
                skipped: false,
            });
        }

        // Phase 2: fold older turns into NarrativeMemory, keeping latest 4 turns (or 2 if needed).
        let mut keep_count = if self.turns.len() > 4 {
            4
        } else if self.turns.len() > 2 {
            2
        } else {
            0
        };

        if keep_count == 4 {
            let tail_tokens: usize = self.turns[self.turns.len() - 4..]
                .iter()
                .map(|t| estimate_tokens(&t.content) + 4)
                .sum();
            let projected = FIXED_SCHEMA_OVERHEAD_TOKENS
                .saturating_add(estimate_tokens(CALIBR_CAD_SKILL))
                .saturating_add(estimate_tokens(&self.memory.render_compact()))
                .saturating_add(tail_tokens);
            if projected > target_tokens {
                keep_count = 2;
            }
        }

        let fold_len = self.turns.len().saturating_sub(keep_count);
        if fold_len == 0 && !pruned_any {
            return Ok(CompactionReport {
                before_tokens,
                after_tokens: before_tokens,
                turns_folded: 0,
                skipped: true,
            });
        }

        let folded: Vec<PersistedTurn> = self.turns.drain(..fold_len).collect();
        let turns_folded = folded.len();

        if !folded.is_empty() {
            let summarized =
                summarize_turns_with_fallback(config, &self.memory.narrative, &folded).await;
            self.memory.narrative = summarized;
        }

        // If retained tail + narrative is still above target, shrink tail to 2 turns,
        // trim oversized retained blobs, and bound overflow narrative decisions.
        if self.estimate_local_tokens() > target_tokens && self.turns.len() > 2 {
            let extra = self.turns.len() - 2;
            self.turns.drain(..extra);
        }
        if self.estimate_local_tokens() > target_tokens {
            for turn in &mut self.turns {
                if turn.content.len() > 200 {
                    turn.content = format!("{} [compacted]", truncate_preview(&turn.content, 120));
                }
            }
        }
        while self.estimate_local_tokens() > target_tokens
            && self.memory.narrative.decisions.len() > 1
        {
            self.memory.narrative.decisions.pop();
        }

        self.last_prompt_tokens = None;
        self.compacted_count = self.compacted_count.saturating_add(1);
        let after_tokens = self.estimate_local_tokens();

        Ok(CompactionReport {
            before_tokens,
            after_tokens,
            turns_folded,
            skipped: false,
        })
    }

    /// Executes one user turn using the blackboard + fast direct path + optional specialist
    /// worker delegation, with auto-compaction, shared 12-call tool budget, and cooperative cancel.
    pub async fn chat_turn(
        &mut self,
        host: &CalibrAxpHost,
        session_id: &SessionId,
        config: &LlmConfig,
        user_prompt: &str,
        cancel: &AtomicBool,
        tx: Option<&UnboundedSender<CopilotStreamEvent>>,
    ) -> Result<LlmChatResponse, CalibrAxpError> {
        if cancel.load(Ordering::Relaxed) {
            emit_stream_event(tx, CopilotStreamEvent::Cancelled);
            return Err(CalibrAxpError::Cancelled);
        }

        emit_stream_event(
            tx,
            CopilotStreamEvent::StatusUpdate {
                label: "Thinking...".to_owned(),
            },
        );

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

        // Sync pinned facts from live blackboard and check auto-compaction trigger (>= 80%).
        self.memory.pinned.refresh_from_blackboard(host, session_id);
        let budget = self.context_usage(config);
        if budget.used_tokens.saturating_mul(100)
            >= budget
                .limit_tokens
                .saturating_mul(COMPACTION_TRIGGER_PERCENT)
        {
            let report = self.compact_now(config).await?;
            if !report.skipped {
                emit_stream_event(
                    tx,
                    CopilotStreamEvent::ContextCompacted {
                        before_tokens: report.before_tokens,
                        after_tokens: report.after_tokens,
                        turns_folded: report.turns_folded,
                    },
                );
            }
        }

        let blackboard_snippet = build_blackboard_context(host, session_id);
        let turn_intent = classify_turn_intent(user_prompt);
        let (tools, gate_directive) = match turn_intent {
            TurnIntent::ConsultOnly => (
                Vec::new(),
                "\n\n[System 1 Gate: CONSULT_ONLY — No write tools are enabled. Answer the question or ask 2-3 brief clarifying questions with sensible defaults before building.]",
            ),
            TurnIntent::AnalyzeReadOnly => (
                project_capabilities_to_openai_tools(
                    host,
                    session_id,
                    READ_ONLY_ANALYSIS_CAPABILITIES,
                )?,
                "\n\n[System 1 Gate: ANALYZE_READ_ONLY — Read-only analysis tools are enabled. Do NOT mutate the model or assign materials; discuss options and ask before changing anything.]",
            ),
            TurnIntent::ExecuteWrite => {
                let direct_caps = select_direct_tools_for_prompt(user_prompt);
                let mut t = project_capabilities_to_openai_tools(host, session_id, &direct_caps)?;
                t.push(delegate_worker_tool_schema());
                (t, "")
            }
        };

        let system_content = format!(
            "{CALIBR_CAD_SKILL}{gate_directive}\n\n[SessionMemory]\n{}\n\n[Blackboard]\n{blackboard_snippet}",
            self.memory.render_compact()
        );

        let mut messages = Vec::with_capacity(self.turns.len() + 2);
        messages.push(json!({
            "role": "system",
            "content": system_content,
        }));
        for turn in &self.turns {
            messages.push(json!({
                "role": turn.role,
                "content": turn.content,
            }));
        }
        messages.push(json!({
            "role": "user",
            "content": user_prompt,
        }));

        let endpoint = format!("{base_url}/chat/completions");
        let auth_key = config.bearer_token();
        let mut tool_calls_made = Vec::new();
        let mut tool_budget_remaining = SHARED_TURN_TOOL_BUDGET;
        let mut last_usage: Option<LlmUsage> = None;
        let mut nudged_cst_retry = false;

        for round in 0..=config.max_tool_rounds {
            if cancel.load(Ordering::Relaxed) {
                emit_stream_event(tx, CopilotStreamEvent::Cancelled);
                return Err(CalibrAxpError::Cancelled);
            }
            if round > 0 {
                emit_stream_event(
                    tx,
                    CopilotStreamEvent::StatusUpdate {
                        label: "Reviewing results...".to_owned(),
                    },
                );
            }

            let parsed = match post_chat_completion(
                &client, &endpoint, auth_key, config, &messages, &tools, cancel, tx,
            )
            .await
            {
                Ok(p) => p,
                Err(CalibrAxpError::Cancelled) => {
                    emit_stream_event(tx, CopilotStreamEvent::Cancelled);
                    return Err(CalibrAxpError::Cancelled);
                }
                Err(err) => return Err(err),
            };

            if let Some(usage) = parsed.usage {
                last_usage = Some(usage);
                self.record_usage(usage);
            }

            let Some(choice) = parsed.choices.into_iter().next() else {
                let err = CalibrAxpError::Llm("LLM response contained no choices".to_owned());
                emit_stream_event(tx, CopilotStreamEvent::Error(err.to_string()));
                return Err(err);
            };

            let incoming_calls = choice.message.tool_calls.unwrap_or_default();
            if incoming_calls.is_empty() {
                let reply = choice.message.content.unwrap_or_default();
                if !nudged_cst_retry
                    && round == 0
                    && tool_calls_made.is_empty()
                    && round < config.max_tool_rounds
                    && should_nudge_cst_tool_execution(user_prompt, &reply)
                {
                    nudged_cst_retry = true;
                    messages.push(json!({
                        "role": "assistant",
                        "content": reply,
                    }));
                    messages.push(json!({
                        "role": "user",
                        "content": "Do not show CST code in prose. Call calibr_doc_apply_cst now to apply that geometry live.",
                    }));
                    continue;
                }
                self.memory.pinned.refresh_from_blackboard(host, session_id);
                self.push_turn("user", user_prompt);
                self.push_turn("assistant", &reply);
                let revision = host.engine().revision().await;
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
                    usage: last_usage,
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

            let normalized_calls: Vec<(String, _)> = incoming_calls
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

            let mut chain_aborted_reason: Option<String> = None;

            for (call_id, call) in normalized_calls {
                if cancel.load(Ordering::Relaxed) {
                    emit_stream_event(tx, CopilotStreamEvent::Cancelled);
                    return Err(CalibrAxpError::Cancelled);
                }

                if let Some(ref reason) = chain_aborted_reason {
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json!({ "aborted": true, "reason": reason }).to_string(),
                    }));
                    continue;
                }

                if tool_budget_remaining == 0 {
                    let msg = json!({
                        "error": format!("shared turn tool budget ({SHARED_TURN_TOOL_BUDGET}) exhausted")
                    })
                    .to_string();
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": msg,
                    }));
                    chain_aborted_reason = Some("shared turn tool budget exhausted".to_owned());
                    continue;
                }

                if call.function.name == "delegate_worker" {
                    let args = match parse_tool_arguments(&call.function.arguments) {
                        Ok(v) => v,
                        Err(err) => {
                            let output = json!({ "error": err.to_string() }).to_string();
                            messages.push(json!({
                                "role": "tool",
                                "tool_call_id": call_id,
                                "content": output,
                            }));
                            chain_aborted_reason = Some(err.to_string());
                            continue;
                        }
                    };
                    let worker_name = args
                        .get("worker")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    let task = args
                        .get("task")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .trim();

                    let Some(worker_kind) = WorkerKind::from_str_name(worker_name) else {
                        let output = json!({
                            "error": format!("unsupported worker `{worker_name}`; expected `modeler` or `analyst_and_mfg`")
                        })
                        .to_string();
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": output,
                        }));
                        chain_aborted_reason = Some("invalid worker kind".to_owned());
                        continue;
                    };
                    if task.is_empty() {
                        let output =
                            json!({ "error": "missing non-empty `task` for `delegate_worker`" })
                                .to_string();
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": output,
                        }));
                        chain_aborted_reason = Some("empty worker task".to_owned());
                        continue;
                    }

                    let worker_outcome = self
                        .run_delegated_worker(
                            host,
                            session_id,
                            &client,
                            &endpoint,
                            config,
                            worker_kind,
                            task,
                            &mut tool_budget_remaining,
                            &mut tool_calls_made,
                            cancel,
                            tx,
                        )
                        .await;

                    match worker_outcome {
                        Ok((ok, summary)) => {
                            tool_calls_made
                                .push(format!("delegate_worker:{}", worker_kind.as_str()));
                            messages.push(json!({
                                "role": "tool",
                                "tool_call_id": call_id,
                                "content": json!({
                                    "worker": worker_kind.as_str(),
                                    "ok": ok,
                                    "summary": summary,
                                }).to_string(),
                            }));
                            if !ok {
                                chain_aborted_reason = Some(format!(
                                    "worker `{}` reported failure",
                                    worker_kind.as_str()
                                ));
                            }
                        }
                        Err(CalibrAxpError::Cancelled) => {
                            emit_stream_event(tx, CopilotStreamEvent::Cancelled);
                            return Err(CalibrAxpError::Cancelled);
                        }
                        Err(err) => {
                            let reason = err.to_string();
                            messages.push(json!({
                                "role": "tool",
                                "tool_call_id": call_id,
                                "content": json!({
                                    "worker": worker_kind.as_str(),
                                    "ok": false,
                                    "error": reason,
                                }).to_string(),
                            }));
                            chain_aborted_reason = Some(reason);
                        }
                    }
                    continue;
                }

                tool_budget_remaining = tool_budget_remaining.saturating_sub(1);
                let (label, ok, dry_run_hit, output) = dispatch_direct_tool(
                    host,
                    session_id,
                    &mut self.memory.pinned,
                    &call.function.name,
                    &call.function.arguments,
                    tx,
                )
                .await;

                tool_calls_made.push(label);
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": output,
                }));

                if !ok {
                    chain_aborted_reason = Some(format!("tool `{}` failed", call.function.name));
                } else if dry_run_hit {
                    chain_aborted_reason = Some(format!(
                        "tool `{}` ran with dry_run=true; stopping downstream chain",
                        call.function.name
                    ));
                }
            }
        }

        let err = CalibrAxpError::Llm(format!(
            "exceeded max_tool_rounds ({})",
            config.max_tool_rounds
        ));
        emit_stream_event(tx, CopilotStreamEvent::Error(err.to_string()));
        Err(err)
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_delegated_worker(
        &mut self,
        host: &CalibrAxpHost,
        parent_sid: &SessionId,
        client: &reqwest::Client,
        endpoint: &str,
        config: &LlmConfig,
        worker_kind: WorkerKind,
        task: &str,
        tool_budget_remaining: &mut usize,
        tool_calls_made: &mut Vec<String>,
        cancel: &AtomicBool,
        tx: Option<&UnboundedSender<CopilotStreamEvent>>,
    ) -> Result<(bool, String), CalibrAxpError> {
        emit_stream_event(
            tx,
            CopilotStreamEvent::StatusUpdate {
                label: "Delegating engineering task...".to_owned(),
            },
        );
        emit_stream_event(
            tx,
            CopilotStreamEvent::WorkerStarted {
                worker: worker_kind.as_str().to_owned(),
                task: truncate_preview(task, MAX_STREAM_PREVIEW_CHARS),
            },
        );

        let caps: Vec<Capability> = worker_kind
            .capabilities()
            .iter()
            .map(|c| Capability(format!("tool:{c}")))
            .collect();

        let (child_sid, _tier, _child_token) = host
            .delegate_subagent_session(parent_sid, &caps, Some(300), Some(true))
            .await?;

        let worker_result = self
            .run_worker_loop(
                host,
                &child_sid,
                client,
                endpoint,
                config,
                worker_kind,
                task,
                tool_budget_remaining,
                tool_calls_made,
                cancel,
                tx,
            )
            .await;

        // Always close the attenuated child session on completion, error, or cancellation.
        let _ = host.close_session(&child_sid);

        match worker_result {
            Ok((ok, summary)) => {
                emit_stream_event(
                    tx,
                    CopilotStreamEvent::WorkerFinished {
                        worker: worker_kind.as_str().to_owned(),
                        ok,
                        summary: truncate_preview(&summary, MAX_STREAM_PREVIEW_CHARS),
                    },
                );
                Ok((ok, summary))
            }
            Err(err) => {
                emit_stream_event(
                    tx,
                    CopilotStreamEvent::WorkerFinished {
                        worker: worker_kind.as_str().to_owned(),
                        ok: false,
                        summary: truncate_preview(&err.to_string(), MAX_STREAM_PREVIEW_CHARS),
                    },
                );
                Err(err)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_worker_loop(
        &mut self,
        host: &CalibrAxpHost,
        child_sid: &SessionId,
        client: &reqwest::Client,
        endpoint: &str,
        config: &LlmConfig,
        worker_kind: WorkerKind,
        task: &str,
        tool_budget_remaining: &mut usize,
        tool_calls_made: &mut Vec<String>,
        cancel: &AtomicBool,
        tx: Option<&UnboundedSender<CopilotStreamEvent>>,
    ) -> Result<(bool, String), CalibrAxpError> {
        let tools =
            project_capabilities_to_openai_tools(host, child_sid, worker_kind.capabilities())?;
        let blackboard = build_blackboard_context(host, child_sid);
        let auth_key = config.bearer_token();

        let mut messages = vec![
            json!({
                "role": "system",
                "content": format!(
                    "{WORKER_SYSTEM_PROMPT}\n\n[PinnedFacts]\n{}\n\n[Blackboard]\n{blackboard}",
                    self.memory.render_compact()
                ),
            }),
            json!({
                "role": "user",
                "content": task,
            }),
        ];

        for round in 0..=WORKER_MAX_ROUNDS {
            if cancel.load(Ordering::Relaxed) {
                return Err(CalibrAxpError::Cancelled);
            }
            if round > 0 {
                emit_stream_event(
                    tx,
                    CopilotStreamEvent::StatusUpdate {
                        label: "Reviewing results...".to_owned(),
                    },
                );
            }

            let parsed = post_chat_completion(
                client, endpoint, auth_key, config, &messages, &tools, cancel, tx,
            )
            .await?;

            let Some(choice) = parsed.choices.into_iter().next() else {
                return Ok((false, "worker received no LLM choices".to_owned()));
            };

            let incoming_calls = choice.message.tool_calls.unwrap_or_default();
            if incoming_calls.is_empty() {
                let summary = choice.message.content.unwrap_or_default();
                self.memory.pinned.refresh_from_blackboard(host, child_sid);
                return Ok((true, summary));
            }

            if round == WORKER_MAX_ROUNDS {
                return Ok((
                    false,
                    format!("worker exceeded max rounds ({WORKER_MAX_ROUNDS})"),
                ));
            }

            let normalized_calls: Vec<(String, _)> = incoming_calls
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

            let mut aborted_reason: Option<String> = None;

            for (call_id, call) in normalized_calls {
                if cancel.load(Ordering::Relaxed) {
                    return Err(CalibrAxpError::Cancelled);
                }
                if let Some(ref reason) = aborted_reason {
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json!({ "aborted": true, "reason": reason }).to_string(),
                    }));
                    continue;
                }
                if *tool_budget_remaining == 0 {
                    return Ok((
                        false,
                        format!("shared turn tool budget ({SHARED_TURN_TOOL_BUDGET}) exhausted"),
                    ));
                }

                *tool_budget_remaining = tool_budget_remaining.saturating_sub(1);
                let (label, ok, dry_run_hit, output) = dispatch_direct_tool(
                    host,
                    child_sid,
                    &mut self.memory.pinned,
                    &call.function.name,
                    &call.function.arguments,
                    tx,
                )
                .await;

                tool_calls_made.push(label);
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": output,
                }));

                if !ok {
                    aborted_reason = Some(format!("worker tool `{}` failed", call.function.name));
                } else if dry_run_hit {
                    aborted_reason = Some(format!(
                        "worker tool `{}` executed dry_run=true; stopping downstream chain",
                        call.function.name
                    ));
                }
            }
        }

        Ok((
            false,
            format!("worker exceeded max rounds ({WORKER_MAX_ROUNDS})"),
        ))
    }
}

/// Builds the compact pre-injected blackboard context from
/// `state://project/summary`, `state://selection/active`, `state://solver/status`,
/// and `state://viewport/camera`.
pub fn build_blackboard_context(host: &CalibrAxpHost, session_id: &SessionId) -> String {
    let uris = vec![
        STATE_URI_PROJECT_SUMMARY.to_owned(),
        STATE_URI_SELECTION_ACTIVE.to_owned(),
        STATE_URI_SOLVER_STATUS.to_owned(),
        STATE_URI_VIEWPORT_CAMERA.to_owned(),
    ];
    let Ok(batch) = host.read_state(session_id, &uris) else {
        return "{}".to_owned();
    };
    let mut compact = BTreeMap::new();
    for uri in uris {
        if let Some(entry) = batch.entries.get(&uri) {
            compact.insert(uri, entry.value.clone());
        }
    }
    serde_json::to_string(&compact).unwrap_or_else(|_| "{}".to_owned())
}

#[allow(clippy::too_many_arguments)]
async fn post_chat_completion(
    client: &reqwest::Client,
    endpoint: &str,
    auth_key: Option<&str>,
    config: &LlmConfig,
    messages: &[Value],
    tools: &[Value],
    cancel: &AtomicBool,
    tx: Option<&UnboundedSender<CopilotStreamEvent>>,
) -> Result<ChatCompletionsResponse, CalibrAxpError> {
    send_chat_completion_request(
        client, endpoint, auth_key, config, messages, tools, cancel, tx,
    )
    .await
}

fn executing_tool_status_label(cap_name: &str) -> &'static str {
    match cap_name {
        "calibr.doc.apply_cst"
        | "calibr.feature.extrude"
        | "calibr.feature.hole"
        | "calibr.feature.fillet"
        | "calibr.param.set" => "Updating 3D model...",
        "calibr.sim.fea" | "calibr.sim.cfd" | "calibr.sim.mbd" => "Running strength check...",
        "calibr.io.export" => "Exporting 3D files...",
        "calibr.io.import" => "Importing CAD file...",
        "calibr.material.assign" => "Assigning material...",
        "calibr.hygiene.audit"
        | "calibr.review.tooling"
        | "calibr.review.drawing"
        | "calibr.tutor.diagnose" => "Checking printability...",
        "calibr.drawing.generate" => "Generating 2D drawing...",
        "calibr.cam.generate" => "Generating CNC toolpath...",
        "calibr.view.camera" => "Adjusting camera view...",
        "calibr.doc.history" | "calibr.fs.list_files" => "Checking project...",
        _ => "Running action...",
    }
}

async fn dispatch_direct_tool(
    host: &CalibrAxpHost,
    session_id: &SessionId,
    pinned: &mut PinnedFacts,
    openai_name: &str,
    raw_args: &Value,
    tx: Option<&UnboundedSender<CopilotStreamEvent>>,
) -> (String, bool, bool, String) {
    let Some(cap_name) = openai_to_capability_name(openai_name) else {
        let err_json = json!({
            "error": format!("unsupported or disallowed tool `{openai_name}`")
        })
        .to_string();
        return (openai_name.to_owned(), false, false, err_json);
    };

    emit_stream_event(
        tx,
        CopilotStreamEvent::StatusUpdate {
            label: executing_tool_status_label(cap_name).to_owned(),
        },
    );
    let detail = truncate_preview(&format_arguments_string(raw_args), MAX_STREAM_PREVIEW_CHARS);
    emit_stream_event(
        tx,
        CopilotStreamEvent::ToolStarted {
            tool: cap_name.to_owned(),
            detail,
        },
    );

    let started = Instant::now();
    let args = match parse_tool_arguments(raw_args) {
        Ok(v) => v,
        Err(err) => {
            let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            let output = json!({ "error": err.to_string() }).to_string();
            emit_stream_event(
                tx,
                CopilotStreamEvent::ToolFinished {
                    tool: cap_name.to_owned(),
                    ok: false,
                    elapsed_ms,
                    summary: truncate_preview(&output, MAX_STREAM_PREVIEW_CHARS),
                },
            );
            return (cap_name.to_owned(), false, false, output);
        }
    };

    let dry_run = args
        .get("dry_run")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    // In-process AssistantHarness holds exclusive session ownership; passing None avoids
    // false revision mismatches between engine revisions and AXP session counters.
    let expected_revision: Option<String> = None;

    let run_res = host
        .run_tool(
            session_id,
            cap_name,
            args,
            dry_run,
            expected_revision,
            Some(DEFAULT_RUN_TOOL_WAIT_MS),
        )
        .await;

    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

    let (ok, output) = match run_res {
        Ok(resp) => {
            let exited_ok = matches!(resp.status, Some(JobStatusProto::Exited { code: 0 }));
            let artifact_ids: Vec<String> = resp
                .artifacts
                .iter()
                .map(|a| a.artifact_id.clone())
                .collect();
            pinned.record_tool_output(
                cap_name,
                resp.result.as_ref(),
                resp.revision.as_deref(),
                &artifact_ids,
            );
            let serialized = serde_json::to_value(&resp)
                .map(|v| v.to_string())
                .unwrap_or_else(|err| json!({ "error": err.to_string() }).to_string());
            (exited_ok, serialized)
        }
        Err(err) => (false, json!({ "error": err.to_string() }).to_string()),
    };

    emit_stream_event(
        tx,
        CopilotStreamEvent::ToolFinished {
            tool: cap_name.to_owned(),
            ok,
            elapsed_ms,
            summary: truncate_preview(&output, MAX_STREAM_PREVIEW_CHARS),
        },
    );

    (cap_name.to_owned(), ok, dry_run, output)
}

async fn summarize_turns_with_fallback(
    config: &LlmConfig,
    existing: &NarrativeMemory,
    folded: &[PersistedTurn],
) -> NarrativeMemory {
    if let Ok(summary) = try_llm_narrative_summary(config, existing, folded).await {
        return summary;
    }
    deterministic_narrative_fallback(existing, folded)
}

async fn try_llm_narrative_summary(
    config: &LlmConfig,
    existing: &NarrativeMemory,
    folded: &[PersistedTurn],
) -> Result<NarrativeMemory, CalibrAxpError> {
    let base_url = validate_base_url(&config.base_url)?;
    let client = build_http_client(std::time::Duration::from_secs(15))?;
    let endpoint = format!("{base_url}/chat/completions");

    let mut transcript = String::new();
    for turn in folded {
        transcript.push_str(&turn.role);
        transcript.push_str(": ");
        transcript.push_str(&truncate_preview(&turn.content, 300));
        transcript.push('\n');
    }

    let existing_json = serde_json::to_string(existing).unwrap_or_else(|_| "{}".to_owned());
    let body = json!({
        "model": config.model,
        "temperature": 0.0,
        "tools": [],
        "messages": [
            {
                "role": "system",
                "content": "Fold the conversation turns into a compact JSON object with exact keys: {\"goal\": string, \"constraints\": [string], \"decisions\": [string]}. Preserve exact dimensions, material slugs, and part/drawing numbers. Return JSON only."
            },
            {
                "role": "user",
                "content": format!("Existing memory:\n{existing_json}\n\nTurns to fold:\n{transcript}")
            }
        ]
    });

    let mut req = client.post(&endpoint).json(&body);
    if let Some(key) = config.bearer_token() {
        req = req.bearer_auth(key);
    }
    let resp = req
        .send()
        .await
        .map_err(|err| CalibrAxpError::Llm(err.to_string()))?;
    if !resp.status().is_success() {
        return Err(CalibrAxpError::Llm(format!(
            "compaction summary HTTP {}",
            resp.status()
        )));
    }
    let raw = read_bounded_body(resp, MAX_HTTP_BODY_BYTES).await?;
    let parsed: ChatCompletionsResponse =
        serde_json::from_str(&raw).map_err(|err| CalibrAxpError::Llm(err.to_string()))?;
    let content = parsed
        .choices
        .into_iter()
        .next()
        .and_then(|c| c.message.content)
        .ok_or_else(|| CalibrAxpError::Llm("empty compaction summary".to_owned()))?;

    let trimmed = content
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();
    serde_json::from_str::<NarrativeMemory>(trimmed)
        .map_err(|err| CalibrAxpError::Llm(format!("invalid narrative JSON: {err}")))
}

fn deterministic_narrative_fallback(
    existing: &NarrativeMemory,
    folded: &[PersistedTurn],
) -> NarrativeMemory {
    let mut goal = existing.goal.clone();
    let mut constraints: BTreeSet<String> = existing.constraints.iter().cloned().collect();
    let mut decisions: Vec<String> = existing.decisions.clone();

    for turn in folded {
        let preview = truncate_preview(turn.content.trim(), 96);
        if preview.is_empty() {
            continue;
        }
        if turn.role == "user" {
            if goal.is_empty() {
                goal = preview;
            } else if constraints.len() < 4 {
                constraints.insert(preview);
            }
        } else if turn.role == "assistant" && decisions.len() < 4 {
            decisions.push(preview);
        }
    }

    NarrativeMemory {
        goal,
        constraints: constraints.into_iter().collect(),
        decisions,
    }
}

/// Returns `true` when the first completion round printed raw `.calibr` CST prose instead of
/// invoking `calibr_doc_apply_cst` for a user prompt asking to create or modify geometry.
pub(crate) fn should_nudge_cst_tool_execution(user_prompt: &str, reply: &str) -> bool {
    let has_cst_prose = reply.contains("```calibr")
        || reply.contains("calibr 1\n")
        || reply.contains("calibr 1\r\n");
    if !has_cst_prose {
        return false;
    }
    let lower = user_prompt.to_ascii_lowercase();
    [
        "build", "create", "make", "add", "update", "modify", "change", "resize", "cut", "drill",
        "hole", "fillet", "extrude", "box", "cylinder", "bracket", "plate", "flange", "model",
        "geometry", "part",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}
