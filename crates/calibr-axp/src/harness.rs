//! Calibr domain profile and [`StudioDomain`] implementation driving `axp-studio`'s
//! shared [`AssistantHarness`] (blackboard pre-injection, intent gating, direct typed tools,
//! 2 aligned specialist workers, context compaction, and `rkyv` session persistence).

use std::collections::BTreeMap;

pub use axp_studio::{
    AssistantHarness, AssistantProfile, COMPACTION_TARGET_PERCENT, COMPACTION_TRIGGER_PERCENT,
    CompactionReport, ContextBudgetStatus, NarrativeMemory, PERSISTED_SESSION_VERSION,
    PersistedSession, PersistedTurn, PinnedFacts, SHARED_TURN_TOOL_BUDGET, SessionMemory,
    TurnIntent, TurnIo, WORKER_MAX_ROUNDS, build_blackboard_context, capability_to_openai_name,
    classify_turn_intent, delegate_worker_tool_schema, estimate_tokens,
    load_persisted_session_rkyv, openai_to_capability_name, project_capabilities_to_openai_tools,
    refresh_pinned_facts, save_persisted_session_rkyv,
};
use axp_studio::{
    CompactionMode, HarnessLabels, IntentLexicon, PinnedSlot, StudioDomain, StudioHost, WorkerSpec,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::activity::ActorKind;
use crate::engine::{
    STATE_URI_DOCUMENT_HISTORY, STATE_URI_PROJECT_SUMMARY, STATE_URI_SELECTION_ACTIVE,
    STATE_URI_SOLVER_STATUS, STATE_URI_VIEWPORT_CAMERA,
};
use crate::llm::COPILOT_SYSTEM_PROMPT;
use crate::meta_tools::CalibrAxpHost;
use crate::provider::CALIBR_CAPABILITY_NAMES;

/// Capability excluded from autonomous LLM execution (requires explicit human approval).
const AUTONOMOUS_EXCLUDED_CAPABILITY: &str = "calibr.doc.reset";

/// Binary magic header prefixing persisted `rkyv` session archives (schema v2).
pub const SESSION_MAGIC: &[u8; 8] = b"CALRSES2";

/// Built-in Calibr CAD engineering skill prompt teaching exact `.calibr` CST primitives,
/// A-to-Z tool order, and mandatory live tool execution.
pub const CALIBR_CAD_SKILL: &str = "\
Calibr CAD assistant. Use tools or delegate_worker (modeler|analyst_and_mfg).
1. Consult first on open-ended requests or pure questions; do NOT mutate until specs are given/confirmed.
2. Never print CST; call calibr_doc_apply_cst (dry_run:false, skip dry runs).
3. Additive primitives or extrudes targeting the same `body=N` auto-union; use `merge=false` or distinct `body=N` for separate bodies.
CST:
calibr 1
units mm
lifecycle in_work
body 1 \"Stand\"
feature 1 extrude \"Profile\" body=1 {
  plane = \"yz\"
  points = \"[(0,0),(90,0),(90,22),(82,22),(82,10),(66,10),(38,92),(28,92),(56,10),(0,10)]\"
  distance = 76
}
feature 2 cut \"Slot\" body=1 deps=1 {
  plane = \"xz\"
  origin_uv = (30, 16)
  width = 16
  height = 26
  distance = 120
}
Reply concisely (<120 words, EN/BM) as one assistant (\"I built...\"). Never mention internal workers, tools, jobs, dry runs, or unasked-for caveats.";

/// System prompt for a fresh-context delegated specialist worker.
const WORKER_SYSTEM_PROMPT: &str = "\
You are a focused Calibr engineering specialist worker.
Execute ONLY the assigned task using your scoped typed tools, then return a concise summary \
with exact revision tags, numeric results, and output paths.
Inside `.calibr` CST `{ ... }` blocks, bare numbers inherit the document `units` header and multiple `key = value` pairs may be separated by newlines, `;`, or `,`.";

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
    "calibr.sim.optimize",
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

/// Non-mutating read and analysis capabilities allowed under [`TurnIntent::AnalyzeReadOnly`].
const READ_ONLY_ANALYSIS_CAPABILITIES: &[&str] = &[
    "calibr.doc.history",
    "calibr.sim.fea",
    "calibr.sim.optimize",
    "calibr.sim.cfd",
    "calibr.sim.mbd",
    "calibr.hygiene.audit",
    "calibr.tutor.diagnose",
    "calibr.review.drawing",
    "calibr.review.tooling",
    "calibr.assembly.interference",
    "calibr.fs.list_files",
];

const CALIBR_WORKERS: &[WorkerSpec] = &[
    WorkerSpec {
        name: "modeler",
        capabilities: MODELER_CAPABILITIES,
    },
    WorkerSpec {
        name: "analyst_and_mfg",
        capabilities: ANALYST_AND_MFG_CAPABILITIES,
    },
];

const CALIBR_PINNED_SLOTS: &[PinnedSlot] = &[
    PinnedSlot {
        key: "body",
        fallback: "none",
    },
    PinnedSlot {
        key: "feature",
        fallback: "none",
    },
    PinnedSlot {
        key: "material",
        fallback: "default",
    },
];

const CALIBR_INTENT_LEXICON: IntentLexicon = IntentLexicon {
    units: &[
        "mm", "cm", "m", "in", "inch", "inches", "deg", "degree", "degrees", "°", "n", "kg", "g",
        "mpa", "kpa", "pa", "bar", "rpm", "%",
    ],
    write_words: &[
        // English CAD write/export/modeling commands
        "export", "stl", "3mf", "step", "stp", "svg", "dxf", "drawing", "cam", "gcode", "toolpath",
        "add", "cut", "cutout", "hole", "slot", "fillet", "chamfer", "extrude", "revolve", "box",
        "cylinder", "switch", "change", "set", "assign", "apply", "update", "modify", "resize",
        "widen", "deepen", "move", "delete", "remove", "undo", "redo", "import", "mate", "rename",
        "param", // Bahasa Malaysia CAD write/confirm commands
        "tambah", "buang", "ubah", "tukar", "eksport", "potong", "lubang", "teruskan", "buatkan",
        "bina", "setuju",
    ],
    write_phrases: &[&["g", "code"], &["re", "export"]],
    analysis_words: &[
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
        "optimize",
        "optimise",
        "fos",
        "reinforce",
        // Bahasa Malaysia analysis & inspection
        "semak",
        "kuat",
        "tebal",
        "ketebalan",
        "selamat",
        "periksa",
    ],
    analysis_phrases: &[
        &["hold", "a"],
        &["hold", "my"],
        &["von", "mises"],
        &["safety", "factor"],
        &["wall", "thickness"],
        &["list", "files"],
    ],
};

/// Static [`AssistantProfile`] describing Calibr's prompts, capabilities, workers,
/// intent vocabulary, pinned-fact slots, and `rkyv` session magic header.
pub const CALIBR_ASSISTANT_PROFILE: AssistantProfile = AssistantProfile {
    namespace: "calibr",
    capability_names: CALIBR_CAPABILITY_NAMES,
    approval_gated_capabilities: &[AUTONOMOUS_EXCLUDED_CAPABILITY],
    camera_capability: Some("calibr.view.camera"),
    read_only_capabilities: READ_ONLY_ANALYSIS_CAPABILITIES,
    workers: CALIBR_WORKERS,
    skill_prompt: CALIBR_CAD_SKILL,
    worker_prompt: WORKER_SYSTEM_PROMPT,
    meta_tool_prompt: COPILOT_SYSTEM_PROMPT,
    delegate_description: "Delegate a focused sub-task to a fresh-context specialist worker ('modeler' for CST/geometry/materials, 'analyst_and_mfg' for FEA/CFD/MBD/assembly/drawing/CAM/export).",
    consult_directive: "\n\n[System 1 Gate: CONSULT_ONLY — No write tools are enabled. Answer the question or ask 2-3 brief clarifying questions with sensible defaults before building.]",
    analyze_directive: "\n\n[System 1 Gate: ANALYZE_READ_ONLY — Read-only analysis tools are enabled. Do NOT mutate the model or assign materials; discuss options and ask before changing anything.]",
    blackboard_uris: &[
        STATE_URI_PROJECT_SUMMARY,
        STATE_URI_SELECTION_ACTIVE,
        STATE_URI_SOLVER_STATUS,
        STATE_URI_VIEWPORT_CAMERA,
    ],
    pinned_fact_uris: &[
        STATE_URI_PROJECT_SUMMARY,
        STATE_URI_SELECTION_ACTIVE,
        STATE_URI_DOCUMENT_HISTORY,
    ],
    pinned_slots: CALIBR_PINNED_SLOTS,
    default_revision_tag: "rev-0",
    fixed_overhead_tokens: 420,
    session_magic: *SESSION_MAGIC,
    compaction: CompactionMode::LlmSummary,
    lexicon: CALIBR_INTENT_LEXICON,
    labels: HarnessLabels {
        thinking: "Thinking...",
        reviewing: "Reviewing results...",
        reviewing_worker: "Reviewing results...",
        delegating: "Delegating engineering task...",
        reasoning: "Thinking through design...",
        writing_reply: "Writing reply...",
    },
};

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
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Modeler => "modeler",
            Self::AnalystAndMfg => "analyst_and_mfg",
        }
    }

    /// Parses a worker identifier (`"modeler"` or `"analyst_and_mfg"`).
    #[must_use]
    pub fn from_str_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "modeler" => Some(Self::Modeler),
            "analyst_and_mfg" => Some(Self::AnalystAndMfg),
            _ => None,
        }
    }

    /// Returns the exact list of Calibr AXP capabilities granted to this worker.
    #[must_use]
    pub const fn capabilities(self) -> &'static [&'static str] {
        match self {
            Self::Modeler => MODELER_CAPABILITIES,
            Self::AnalystAndMfg => ANALYST_AND_MFG_CAPABILITIES,
        }
    }
}

/// Intent-selects 5–7 direct typed capabilities for `prompt` (never `calibr.doc.reset`).
#[must_use]
pub fn select_direct_tools_for_prompt(prompt: &str) -> Vec<&'static str> {
    let lower = prompt.to_ascii_lowercase();
    let has_any = |needles: &[&str]| needles.iter().any(|n| lower.contains(n));

    let sim_match = has_any(&[
        "fea",
        "stress",
        "optimize",
        "optimise",
        "fos",
        "safety factor",
        "reinforce",
        "mass",
        "weight",
        "deflection",
        "displacement",
        "stiffness",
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
            "calibr.sim.optimize",
            "calibr.sim.cfd",
            "calibr.sim.mbd",
            "calibr.material.assign",
            "calibr.doc.history",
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

fn executing_tool_status_label(cap_name: &str) -> &'static str {
    match cap_name {
        "calibr.doc.apply_cst"
        | "calibr.feature.extrude"
        | "calibr.feature.hole"
        | "calibr.feature.fillet"
        | "calibr.param.set" => "Updating 3D model...",
        "calibr.sim.fea" | "calibr.sim.cfd" | "calibr.sim.mbd" => "Running strength check...",
        "calibr.sim.optimize" => "Optimizing design...",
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

fn streaming_tool_status_label(tool_name: &str) -> &'static str {
    match tool_name.trim() {
        "calibr_doc_apply_cst"
        | "calibr.doc.apply_cst"
        | "calibr_feature_extrude"
        | "calibr_feature_hole"
        | "calibr_feature_fillet"
        | "calibr_param_set" => "Building 3D geometry...",
        "calibr_sim_fea" | "calibr_sim_cfd" | "calibr_sim_mbd" => "Preparing strength check...",
        "calibr_sim_optimize" | "calibr.sim.optimize" => "Optimizing design...",
        "calibr_io_export" => "Preparing 3D export...",
        "calibr_material_assign" => "Selecting material...",
        "calibr_hygiene_audit"
        | "calibr_review_tooling"
        | "calibr_review_drawing"
        | "calibr_tutor_diagnose" => "Checking printability...",
        "calibr_drawing_generate" => "Preparing 2D drawing...",
        "calibr_cam_generate" => "Preparing CNC toolpath...",
        "delegate_worker" => "Delegating engineering task...",
        _ => "Preparing action...",
    }
}

/// Returns `true` when the first completion round printed raw `.calibr` CST prose instead of
/// invoking `calibr_doc_apply_cst` for a user prompt asking to create or modify geometry.
fn should_nudge_cst_tool_execution(user_prompt: &str, reply: &str) -> bool {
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

/// Calibr's [`StudioDomain`] adapter binding a [`CalibrAxpHost`] to `axp-studio`'s
/// shared [`AssistantHarness`] and meta-tool loop.
#[derive(Clone, Copy)]
pub struct CalibrDomain<'a> {
    host: &'a CalibrAxpHost,
}

impl<'a> CalibrDomain<'a> {
    /// Creates a [`CalibrDomain`] view borrowing `host`.
    #[must_use]
    pub const fn new(host: &'a CalibrAxpHost) -> Self {
        Self { host }
    }
}

impl StudioDomain for CalibrDomain<'_> {
    type Actor = ActorKind;

    fn host(&self) -> &StudioHost {
        self.host.studio_host()
    }

    fn profile(&self) -> &AssistantProfile {
        &CALIBR_ASSISTANT_PROFILE
    }

    fn revision(&self) -> impl Future<Output = u64> + Send {
        self.host.engine().revision()
    }

    fn revision_tag(&self) -> impl Future<Output = String> + Send {
        self.host.engine().revision_tag()
    }

    fn worker_actor(&self, worker: &str) -> Self::Actor {
        match WorkerKind::from_str_name(worker) {
            Some(WorkerKind::Modeler) => ActorKind::WorkerModeler,
            Some(WorkerKind::AnalystAndMfg) | None => ActorKind::WorkerAnalystMfg,
        }
    }

    fn select_direct_tools(&self, prompt: &str) -> Vec<&'static str> {
        select_direct_tools_for_prompt(prompt)
    }

    fn tool_status_label(&self, capability: &str) -> &'static str {
        executing_tool_status_label(capability)
    }

    fn streaming_tool_label(&self, tool_name: &str) -> &'static str {
        streaming_tool_status_label(tool_name)
    }

    fn refresh_pinned_facts(&self, facts: &mut PinnedFacts, snapshots: &BTreeMap<String, Value>) {
        if let Some(history) = snapshots.get(STATE_URI_DOCUMENT_HISTORY) {
            if let Some(body_id) = history.get("active_body_id").and_then(Value::as_u64) {
                facts.set_slot("body", format!("body:{body_id}"));
            }
            if let Some(feat_id) = history.get("active_feature_id").and_then(Value::as_u64) {
                facts.set_slot("feature", format!("feature:{feat_id}"));
            }
            if let Some(bodies) = history.get("bodies").and_then(Value::as_array) {
                for body in bodies {
                    if let Some(mat) = body.get("material").and_then(Value::as_str)
                        && !mat.trim().is_empty()
                    {
                        facts.set_slot("material", mat);
                        break;
                    }
                }
            }
        }
    }

    fn record_tool_facts(&self, facts: &mut PinnedFacts, capability: &str, result: &Value) {
        if capability == "calibr.material.assign"
            && let Some(preset) = result.get("preset").and_then(Value::as_str)
        {
            facts.set_slot("material", preset);
        }
    }

    fn nudge_after_reply(&self, prompt: &str, reply: &str) -> Option<String> {
        should_nudge_cst_tool_execution(prompt, reply).then(|| {
            "Do not show CST code in prose. Call calibr_doc_apply_cst now to apply that geometry live."
                .to_owned()
        })
    }
}
