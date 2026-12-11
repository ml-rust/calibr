//! Real-time activity stream, presence snapshot, semantic UI tree, and studio
//! automation state types for Calibr's loopback automation protocol.

pub use axp_proto::{HOST_PRESENCE_URI, HostActor, HostPresence};
pub use axp_studio::{
    ACTIVITY_RING_CAPACITY, ActivityPhase, HUMAN_ACTIVE_TTL_MS, STATE_URI_STUDIO_ACTIVITY,
    STATE_URI_STUDIO_STATE, STATE_URI_STUDIO_UI_TREE, UiElementRect, UiTreeSnapshot,
    WindowGeometry, now_unix_ms,
};
use serde::{Deserialize, Serialize};

use crate::engine::ActiveViewSnapshot;
/// Actor emitting a studio activity event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActorKind {
    /// Local interactive desktop user typing or manipulating the viewport.
    Human,
    /// Primary in-app AI Assistant orchestrator.
    Assistant,
    /// Delegated parametric modeling subagent worker.
    WorkerModeler,
    /// Delegated analysis, simulation, and manufacturing subagent worker.
    WorkerAnalystMfg,
    /// External automation or computer-use controller.
    ExternalController,
}

impl ActorKind {
    /// Returns `true` when this actor is an AI orchestrator or delegated AI worker.
    #[must_use]
    pub const fn is_ai(self) -> bool {
        matches!(
            self,
            Self::Assistant | Self::WorkerModeler | Self::WorkerAnalystMfg
        )
    }

    /// Returns `true` when this actor is a delegated AI worker.
    #[must_use]
    pub const fn is_worker(self) -> bool {
        matches!(self, Self::WorkerModeler | Self::WorkerAnalystMfg)
    }
}

impl axp_studio::StudioActor for ActorKind {
    const HUMAN: Self = Self::Human;
    const ASSISTANT: Self = Self::Assistant;

    fn is_ai(self) -> bool {
        Self::is_ai(self)
    }

    fn is_worker(self) -> bool {
        Self::is_worker(self)
    }
}

/// Monotonically sequenced real-time activity event published on [`ActivityBus`].
pub type ActivityEvent = axp_studio::ActivityEvent<ActorKind>;

/// Point-in-time presence and activity summary served at `state://studio/activity`.
pub type ActivitySnapshot = axp_studio::ActivitySnapshot<ActorKind>;

/// High-level studio automation state snapshot served at `state://studio/state`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StudioAutomationState {
    /// Active document title or filename.
    pub doc_title: String,
    /// Monotonic studio scene revision counter.
    pub revision: u64,
    /// Active body count in the scene.
    pub body_count: usize,
    /// Active viewport camera, shading, projection, and workspace snapshot.
    pub active_view: ActiveViewSnapshot,
    /// Active viewport navigation preset name (for example `"Calibr"`).
    pub nav_preset: String,
    /// Whether the floating Assistant panel is open.
    pub assistant_open: bool,
    /// Most recent non-user Assistant reply text, if any.
    pub last_assistant_reply: Option<String>,
    /// Active status toast message, if any.
    pub toast: Option<String>,
}

/// Thread-safe in-process activity event bus with bounded replay ring, presence tracking,
/// semantic UI tree storage, studio state snapshots, and AXP `HostStateStore` change notifications.
pub type ActivityBus = axp_studio::ActivityBus<ActorKind, StudioAutomationState>;

/// Lazy AXP [`axp_core::StateProvider`] backed by a weak reference to [`ActivityBus`].
///
/// Materializes JSON payloads on demand for:
/// - [`STATE_URI_STUDIO_STATE`] (`state://studio/state`)
/// - [`STATE_URI_STUDIO_UI_TREE`] (`state://studio/ui-tree`)
/// - [`STATE_URI_STUDIO_ACTIVITY`] (`state://studio/activity`)
/// - [`HOST_PRESENCE_URI`] (`state://host/presence`)
pub type StudioActivityStateProvider =
    axp_studio::ActivityStateProvider<ActorKind, StudioAutomationState>;
