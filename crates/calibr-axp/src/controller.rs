//! Unified live Studio action protocol and async command channel bridging
//! loopback HTTP (`POST /v1/action`), in-process AXP capabilities (`calibr.ui.action`),
//! and the interactive desktop GUI without depending on `calibr-app`.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};

use crate::activity::StudioAutomationState;

/// Exhaustive, serializable Studio GUI and modeling action protocol dispatched
/// over `POST /v1/action`, `calibr.ui.action`, and desktop UI controls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum StudioAction {
    /// Switches the active workbench tab
    /// (`"part"|"surface"|"sketch"|"assembly"|"drawing"|"sheetmetal"|"sim"|"inspect"|"render"`).
    WorkspaceSet {
        /// Target workspace identifier.
        workspace: String,
    },
    /// Switches the active workflow profile
    /// (`"mcad"|"direct"|"maker"|"drafting2d"|"simcam"|"viz"`).
    ProfileSet {
        /// Target workflow profile identifier.
        profile: String,
    },
    /// Cycles to the next workflow profile in canonical top-bar order.
    ProfileCycle,
    /// Cycles to the next active FamilyTable configuration.
    ConfigCycle,
    /// Invokes a Row 2 context-sensitive toolbar button by its exact label.
    ToolInvoke {
        /// Visible toolbar button label (for example `"Extrude"`, `"Fillet"`, `"Zebra"`).
        label: String,
    },
    /// Enters an interactive 2D sketch draw tool (`"line"|"rect"|"circle"|"arc"|"spline"`).
    SketchEnterTool {
        /// Sketch draw tool identifier.
        tool: String,
    },
    /// Draws a 2D line segment in the active sketch plane between `start` and `end` (mm).
    SketchDrawLine {
        /// Line start point `[u, v]` in sketch plane millimeters.
        start: [f64; 2],
        /// Line end point `[u, v]` in sketch plane millimeters.
        end: [f64; 2],
    },
    /// Draws a closed constrained 2D rectangle between opposite corners `min` and `max` (mm).
    SketchDrawRect {
        /// First corner `[u, v]` in sketch plane millimeters.
        min: [f64; 2],
        /// Opposite corner `[u, v]` in sketch plane millimeters.
        max: [f64; 2],
    },
    /// Draws a 2D circle in the active sketch plane.
    SketchDrawCircle {
        /// Circle center `[u, v]` in sketch plane millimeters.
        center: [f64; 2],
        /// Positive circle radius in millimeters.
        radius: f64,
    },
    /// Draws a 2D circular arc in the active sketch plane.
    SketchDrawArc {
        /// Arc center `[u, v]` in sketch plane millimeters.
        center: [f64; 2],
        /// Positive arc radius in millimeters.
        radius: f64,
        /// Starting angle in radians.
        start_angle: f64,
        /// Signed angular sweep in radians (non-zero).
        sweep_angle: f64,
    },
    /// Cancels an active sketch draw anchor/stroke or exits the active sketch tool.
    SketchCancel,
    /// Opens the interactive right-inspector Feature Builder for `kind`
    /// (`"extrude"|"cut"|"revolve"|"hole"|"fillet"|"chamfer"|"shell"|"draft"`).
    FeatureBuilderOpen {
        /// Target feature builder kind identifier.
        kind: String,
    },
    /// Updates one parameter on the currently open Feature Builder inspector
    /// (`"primary"|"secondary"|"tertiary"|"symmetric"|"through_all"|"edge_mode"`).
    FeatureBuilderSetParam {
        /// Parameter slot key.
        key: String,
        /// New parameter value or expression string.
        value: String,
    },
    /// Evaluates and commits the currently open Feature Builder into the live CST document.
    FeatureBuilderApply,
    /// Closes the currently open Feature Builder without mutating the document.
    FeatureBuilderClose,
    /// Creates a clean blank document initialized for `workspace` and dismisses the Start Hub.
    DocNew {
        /// Target workspace identifier for the new document.
        workspace: String,
    },
    /// Opens a curated Start Hub sample by `sample_id` and evaluates it live.
    DocOpenSample {
        /// Sample identifier (for example `"mounting-bracket"`).
        sample_id: String,
    },
    /// Reverts the most recent undoable document mutation.
    DocUndo,
    /// Reapplies the most recently undone document mutation.
    DocRedo,
    /// Resets the active document to a clean blank state.
    DocReset,
    /// Replaces and evaluates the active document from canonical `.calibr` CST source text.
    DocApplyCst {
        /// Full canonical `.calibr` CST source text.
        cst_source: String,
    },
    /// Updates or inserts a named parametric expression and triggers live regeneration.
    ParamSet {
        /// Parameter identifier.
        name: String,
        /// Parameter expression or value string (for example `"25 mm"`).
        value: String,
    },
    /// Snaps the 3D viewport camera to a standard view
    /// (`"front"|"back"|"left"|"right"|"top"|"bottom"|"iso"`).
    ViewStandard {
        /// Standard view preset name.
        view: String,
    },
    /// Fits all visible 3D bodies into the viewport frame.
    ViewFit,
    /// Switches the 3D viewport shading mode.
    ViewShading {
        /// Shading mode identifier (for example `"ShadedWithEdges"`, `"RealisticPbr"`, `"Wireframe"`, `"Zebra"`).
        mode: String,
    },
    /// Toggles the 3D viewport camera between Perspective and Orthographic projection.
    ViewProjectionToggle,
    /// Positions the 3D viewport camera explicitly at `eye` looking toward `target` (mm).
    ViewCamera {
        /// Camera eye position `[x, y, z]` in millimeters.
        eye: [f64; 3],
        /// Camera look-at target `[x, y, z]` in millimeters.
        target: [f64; 3],
    },
    /// Opens the full-overlay Start / Home Hub.
    HubOpen,
    /// Dismisses the Start / Home Hub overlay.
    HubDismiss,
    /// Toggles Dark / Light UI and viewport color theme.
    ThemeToggle,
    /// Toggles Zen mode (`>= 94%` viewport area).
    ZenToggle,
    /// Toggles the floating AI Assistant popup.
    CopilotToggle,
    /// Toggles the `Ctrl+K` fuzzy command palette overlay.
    PaletteToggle,
    /// Closes the currently open contextual right inspector panel.
    InspectorClose,
    /// Parses and executes a 2D drafting or 3D command-line string (for example `"LINE 40"`).
    DraftingCommand {
        /// Raw drafting/CLI command string.
        command: String,
    },
    /// Selects a feature row in the Left Sidebar feature tree by `feature_id`.
    SidebarSelectFeature {
        /// Numeric feature identifier.
        feature_id: u64,
    },
    /// Toggles viewport visibility of a body row in the Left Sidebar by `body_id`.
    SidebarToggleBodyVisibility {
        /// Numeric body identifier.
        body_id: u64,
    },
}

impl StudioAction {
    /// Returns the canonical `snake_case` discriminant name for this action.
    #[must_use]
    pub const fn action_name(&self) -> &'static str {
        match self {
            Self::WorkspaceSet { .. } => "workspace_set",
            Self::ProfileSet { .. } => "profile_set",
            Self::ProfileCycle => "profile_cycle",
            Self::ConfigCycle => "config_cycle",
            Self::ToolInvoke { .. } => "tool_invoke",
            Self::SketchEnterTool { .. } => "sketch_enter_tool",
            Self::SketchDrawLine { .. } => "sketch_draw_line",
            Self::SketchDrawRect { .. } => "sketch_draw_rect",
            Self::SketchDrawCircle { .. } => "sketch_draw_circle",
            Self::SketchDrawArc { .. } => "sketch_draw_arc",
            Self::SketchCancel => "sketch_cancel",
            Self::FeatureBuilderOpen { .. } => "feature_builder_open",
            Self::FeatureBuilderSetParam { .. } => "feature_builder_set_param",
            Self::FeatureBuilderApply => "feature_builder_apply",
            Self::FeatureBuilderClose => "feature_builder_close",
            Self::DocNew { .. } => "doc_new",
            Self::DocOpenSample { .. } => "doc_open_sample",
            Self::DocUndo => "doc_undo",
            Self::DocRedo => "doc_redo",
            Self::DocReset => "doc_reset",
            Self::DocApplyCst { .. } => "doc_apply_cst",
            Self::ParamSet { .. } => "param_set",
            Self::ViewStandard { .. } => "view_standard",
            Self::ViewFit => "view_fit",
            Self::ViewShading { .. } => "view_shading",
            Self::ViewProjectionToggle => "view_projection_toggle",
            Self::ViewCamera { .. } => "view_camera",
            Self::HubOpen => "hub_open",
            Self::HubDismiss => "hub_dismiss",
            Self::ThemeToggle => "theme_toggle",
            Self::ZenToggle => "zen_toggle",
            Self::CopilotToggle => "copilot_toggle",
            Self::PaletteToggle => "palette_toggle",
            Self::InspectorClose => "inspector_close",
            Self::DraftingCommand { .. } => "drafting_command",
            Self::SidebarSelectFeature { .. } => "sidebar_select_feature",
            Self::SidebarToggleBodyVisibility { .. } => "sidebar_toggle_body_visibility",
        }
    }
}

/// Structured outcome returned after executing a [`StudioAction`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StudioActionResult {
    /// `true` when the action completed successfully.
    pub ok: bool,
    /// Concise human-readable summary of the executed action or failure reason.
    pub summary: String,
    /// Active Studio status toast text after execution, if any.
    pub toast: Option<String>,
    /// Fresh [`StudioAutomationState`] snapshot captured immediately after execution.
    pub state: Option<StudioAutomationState>,
    /// Optional structured JSON payload with action-specific metadata.
    pub data: Value,
}

impl StudioActionResult {
    /// Constructs a failure [`StudioActionResult`] with `ok: false` and null `data`.
    #[must_use]
    pub fn error(summary: impl Into<String>) -> Self {
        Self {
            ok: false,
            summary: summary.into(),
            toast: None,
            state: None,
            data: Value::Null,
        }
    }
}

/// Action request paired with its single-use reply channel for live UI-thread dispatch.
#[derive(Debug)]
pub struct LiveActionEnvelope {
    /// Requested Studio action to execute on the live GUI state.
    pub action: StudioAction,
    /// One-shot reply sender resolved after the GUI finishes mutating and syncing state.
    pub reply_tx: oneshot::Sender<Result<StudioActionResult, String>>,
}

/// Cloneable async sender handle dispatching [`StudioAction`] requests onto the live Studio UI loop.
#[derive(Clone, Debug)]
pub struct LiveStudioController {
    tx: mpsc::UnboundedSender<LiveActionEnvelope>,
}

/// Receiving end consumed by the live Studio UI pump loop to execute incoming [`StudioAction`] requests.
#[derive(Debug)]
pub struct LiveActionReceiver {
    rx: mpsc::UnboundedReceiver<LiveActionEnvelope>,
}

impl LiveStudioController {
    /// Creates a paired `(LiveStudioController, LiveActionReceiver)` unbounded async channel.
    #[must_use]
    pub fn channel() -> (Self, LiveActionReceiver) {
        let (tx, rx) = mpsc::unbounded_channel();
        (Self { tx }, LiveActionReceiver { rx })
    }

    /// Dispatches `action` to the live Studio receiver and awaits its execution result.
    ///
    /// # Errors
    ///
    /// Returns an error string if the live receiver has been dropped, the reply channel
    /// closed unexpectedly, or the action handler reported an error.
    pub async fn dispatch(&self, action: StudioAction) -> Result<StudioActionResult, String> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(LiveActionEnvelope { action, reply_tx })
            .map_err(|_| "live studio controller receiver is closed".to_owned())?;
        reply_rx
            .await
            .map_err(|_| "live studio action handler dropped reply channel".to_owned())?
    }

    /// Returns `true` when the paired [`LiveActionReceiver`] has been dropped.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }
}

impl LiveActionReceiver {
    /// Awaits the next [`LiveActionEnvelope`] sent by any [`LiveStudioController`] clone,
    /// returning `None` once all controllers have been dropped.
    pub async fn recv(&mut self) -> Option<LiveActionEnvelope> {
        self.rx.recv().await
    }

    /// Attempts to receive the next [`LiveActionEnvelope`] without awaiting.
    ///
    /// # Errors
    ///
    /// Returns [`mpsc::error::TryRecvError`] when the channel is empty or disconnected.
    pub fn try_recv(&mut self) -> Result<LiveActionEnvelope, mpsc::error::TryRecvError> {
        self.rx.try_recv()
    }
}
