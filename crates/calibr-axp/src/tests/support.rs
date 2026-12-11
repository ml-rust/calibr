//! Shared test support utilities and fixtures for `calibr-axp` tests.

pub(super) use std::collections::{BTreeMap, BTreeSet};
pub(super) use std::sync::Arc;
pub(super) use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
pub(super) use std::time::Duration;

pub(super) use axp_proto::{ApprovalDecision, Capability, EnforcementTier, JobStatusProto};
pub(super) use axp_studio::{ToolCall, meta_tools_schema, resolve_tool_call_id};
pub(super) use axum::Json;
pub(super) use axum::Router;
pub(super) use axum::body::Body;
pub(super) use axum::extract::State;
pub(super) use axum::http::{HeaderMap, Method, Request, StatusCode, header};
pub(super) use axum::routing::{get, post};
pub(super) use calibr::ai::ViewportHost;
pub(super) use calibr::draw::{
    DrawingSheet, HoleTable, HoleTableEntry, PartMetadata, ProjectionStandard, SheetSize,
};
pub(super) use calibr::model::CstDocument;
pub(super) use calibr::sketch::{PointHandle, Sketch2d, SketchConstraint, SketchPlane};
pub(super) use serde_json::{Value, json};
pub(super) use tower::ServiceExt;

pub(super) use crate::{
    ActiveViewSnapshot, AssistantHarness, CALIBR_ASSISTANT_PROFILE, CALIBR_CAPABILITY_NAMES,
    CalibrAxpError, CalibrAxpHost, CalibrDomain, CameraCommand, ChatTurn, CopilotStreamEvent,
    DrawingFindingCategory, DrawingReviewReport, LiveEngineSync, LiveStudioController, LlmConfig,
    LlmProviderPreset, LlmUsage, NarrativeMemory, PersistedSession, PersistedTurn, PinnedFacts,
    RedactedSecret, SESSION_MAGIC, STATE_URI_DOCUMENT_CST, STATE_URI_DOCUMENT_HISTORY,
    STATE_URI_DRAWING_REVIEW, STATE_URI_FEATURES_TIMELINE, STATE_URI_MODEL_TOPOLOGY,
    STATE_URI_PROJECT_SUMMARY, STATE_URI_SELECTION_ACTIVE, STATE_URI_SKETCH_DIAGNOSTICS,
    STATE_URI_SOLVER_STATUS, STATE_URI_TOOLING_REVIEW, STATE_URI_VIEWPORT_CAMERA,
    STATE_URI_WORKSPACE_FILES, SelectionSummary, ToolingReviewReport, TurnIo, TutorDiagnosisReport,
    WorkerKind, build_blackboard_context, build_loopback_router, capability_to_openai_name,
    estimate_tokens, load_persisted_session_rkyv, openai_to_capability_name,
    project_capabilities_to_openai_tools, save_persisted_session_rkyv,
    select_direct_tools_for_prompt, test_connection, validate_base_url,
};
pub(super) type TestResult = Result<(), Box<dyn std::error::Error>>;

pub(super) const SAMPLE_BOX_DOC: &str = concat!(
    "calibr 1\n",
    "units mm\n",
    "lifecycle in_work\n",
    "param h = 10 mm\n",
    "body 1 \"Block\"\n",
    "feature 1 box \"Base\" body=1 {\n",
    "    width = 20 mm\n",
    "    depth = 10 mm\n",
    "    height = h\n",
    "}\n",
);

pub(super) const SAMPLE_HOLE_DOC: &str = concat!(
    "calibr 1\n",
    "units mm\n",
    "lifecycle in_work\n",
    "body 1 \"Plate\"\n",
    "feature 1 box \"PlateBase\" body=1 {\n",
    "    width = 40 mm\n",
    "    depth = 40 mm\n",
    "    height = 10 mm\n",
    "}\n",
    "feature 2 hole \"MountingBore\" body=1 deps=1 {\n",
    "    diameter = 8 mm\n",
    "    entry_point = (20 mm, 20 mm, 10 mm)\n",
    "    direction = (0, 0, -1)\n",
    "}\n",
);

pub(super) const BROKEN_REBUILD_DOC: &str = concat!(
    "calibr 1\n",
    "units mm\n",
    "lifecycle in_work\n",
    "body 1 \"Block\"\n",
    "feature 1 box \"InvalidBase\" body=1 {\n",
    "    width = -10 mm\n",
    "    depth = 10 mm\n",
    "    height = 10 mm\n",
    "}\n",
);

pub(super) struct StubPngViewportHost {
    pub(super) png_bytes: Vec<u8>,
}

impl ViewportHost for StubPngViewportHost {
    fn pick_ray(&self, _origin: [f64; 3], _dir: [f64; 3]) -> Option<Value> {
        None
    }

    fn camera_snapshot(&self) -> Value {
        json!({
            "headless": false,
            "eye": [50.0, 50.0, 50.0],
            "target": [0.0, 0.0, 0.0],
            "up": [0.0, 0.0, 1.0]
        })
    }

    fn capture_png(&self, _width: u32, _height: u32) -> Result<Vec<u8>, String> {
        Ok(self.png_bytes.clone())
    }
}
