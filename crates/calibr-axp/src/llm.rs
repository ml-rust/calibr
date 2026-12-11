//! BYOK OpenAI-compatible LLM configuration, provider presets, and 5-meta-tool
//! agent loop over [`CalibrAxpHost`], delegating transport and loop mechanics to `axp-studio`.

use std::sync::atomic::AtomicBool;

use axp_proto::SessionId;
pub use axp_studio::{
    ChatTurn, ConnectionTestResult, LlmChatResponse, LlmConfig, LlmProviderPreset, LlmUsage,
    RedactedSecret, test_connection, validate_base_url,
};
use axp_studio::{TurnIo, meta_tool_chat};
use tokio::sync::mpsc::UnboundedSender;

use crate::error::CalibrAxpError;
use crate::harness::CalibrDomain;
use crate::meta_tools::CalibrAxpHost;

/// Real-time progress events emitted during a BYOK LLM copilot turn.
pub type CopilotStreamEvent = axp_studio::AssistantStreamEvent;

/// System prompt instructing the BYOK model to operate through the 5 AXP meta-tools.
pub(crate) const COPILOT_SYSTEM_PROMPT: &str = "\
You are Calibr's A-to-Z CAD, FEA, CFD, MBD, Drawing, and CAM engineering Assistant.
Use the 5 AXP meta-tools (`find_tools`, `inspect_tools`, `read_state`, `run_tool`, \
`read_artifact`) to run complete engineering workflows.
Exact `read_state` URIs:
- `state://project/summary`
- `state://document/history`
- `state://document/cst`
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

impl CalibrAxpHost {
    /// Runs an OpenAI-compatible BYOK LLM agent loop bound to the 5 AXP meta-tools.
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
        let domain = CalibrDomain::new(self);
        let mut io = TurnIo::new(cancel);
        if let Some(events) = tx {
            io = io.with_events(events);
        }
        Ok(meta_tool_chat(&domain, session_id, config, history, user_prompt, io).await?)
    }
}
