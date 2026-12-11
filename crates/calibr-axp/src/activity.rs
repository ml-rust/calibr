//! Real-time activity stream, presence snapshot, semantic UI tree, and studio
//! automation state types for Calibr's loopback automation protocol.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use axp_core::{HostStateStore, StateProvider};
pub use axp_proto::{HOST_PRESENCE_URI, HostActor, HostPresence};
use axp_proto::{StateEntry, StateSummary};
pub use axp_studio::{
    ACTIVITY_RING_CAPACITY, ActivityPhase, HUMAN_ACTIVE_TTL_MS, UiElementRect, UiTreeSnapshot,
    WindowGeometry, now_unix_ms,
};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

use crate::engine::ActiveViewSnapshot;

/// Well-known host state URI for the high-level [`StudioAutomationState`] snapshot.
pub const STATE_URI_STUDIO_STATE: &str = "state://studio/state";

/// Well-known host state URI for the live semantic [`UiTreeSnapshot`].
pub const STATE_URI_STUDIO_UI_TREE: &str = "state://studio/ui-tree";

/// Well-known host state URI for the real-time [`ActivitySnapshot`].
pub const STATE_URI_STUDIO_ACTIVITY: &str = "state://studio/activity";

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

/// Thread-safe in-process activity event bus with bounded SSE replay ring,
/// presence tracking, semantic UI tree storage, and studio state snapshots.
#[derive(Debug)]
pub struct ActivityBus {
    inner: axp_studio::ActivityBus<ActorKind, StudioAutomationState>,
    state_store: RwLock<Option<HostStateStore>>,
    studio_state_rev: AtomicU64,
    ui_tree_rev: AtomicU64,
    activity_rev: AtomicU64,
    presence_rev: AtomicU64,
}

impl Default for ActivityBus {
    fn default() -> Self {
        Self::new()
    }
}

impl ActivityBus {
    /// Creates a new [`ActivityBus`] using [`HUMAN_ACTIVE_TTL_MS`] (`2000 ms`).
    #[must_use]
    pub fn new() -> Self {
        Self::with_human_ttl_ms(HUMAN_ACTIVE_TTL_MS)
    }

    /// Creates a new [`ActivityBus`] with a custom human inactivity expiry window in milliseconds.
    #[must_use]
    pub fn with_human_ttl_ms(human_ttl_ms: u64) -> Self {
        Self {
            inner: axp_studio::ActivityBus::with_human_ttl_ms(human_ttl_ms),
            state_store: RwLock::new(None),
            studio_state_rev: AtomicU64::new(1),
            ui_tree_rev: AtomicU64::new(1),
            activity_rev: AtomicU64::new(1),
            presence_rev: AtomicU64::new(1),
        }
    }

    /// Attaches an AXP [`HostStateStore`] so activity, studio state, and UI tree mutations
    /// immediately emit lightweight `state.subscribe` change notifications.
    pub fn attach_state_store(&self, store: HostStateStore) {
        let mut guard = self
            .state_store
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(store);
    }

    fn notify_state(&self, uri: &str, revision: u64) {
        let store = self
            .state_store
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(store) = store {
            let _ = store.notify_changed(uri, "application/json", revision);
        }
    }

    /// Publishes an [`ActivityEvent`] with the current Unix timestamp in milliseconds,
    /// appends it to the replay ring, updates actor presence, and broadcasts to SSE subscribers.
    pub fn publish(
        &self,
        actor: ActorKind,
        phase: ActivityPhase,
        detail: Option<String>,
    ) -> ActivityEvent {
        self.publish_at(actor, phase, detail, now_unix_ms())
    }

    /// Publishes an [`ActivityEvent`] at an explicit Unix millisecond timestamp `ts_ms`.
    pub fn publish_at(
        &self,
        actor: ActorKind,
        phase: ActivityPhase,
        detail: Option<String>,
        ts_ms: u64,
    ) -> ActivityEvent {
        let event = self.inner.publish_at(actor, phase, detail, ts_ms);
        let activity_rev = self.activity_rev.fetch_add(1, Ordering::AcqRel) + 1;
        let presence_rev = self.presence_rev.fetch_add(1, Ordering::AcqRel) + 1;
        self.notify_state(STATE_URI_STUDIO_ACTIVITY, activity_rev);
        self.notify_state(HOST_PRESENCE_URI, presence_rev);
        event
    }

    /// Subscribes to live [`ActivityEvent`] broadcasts.
    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<ActivityEvent> {
        self.inner.subscribe()
    }

    /// Returns all buffered events with `event.seq > last_seq` in ascending sequence order.
    #[must_use]
    pub fn replay_since(&self, last_seq: u64) -> Vec<ActivityEvent> {
        self.inner.replay_since(last_seq)
    }

    /// Returns the sequence number of the most recent published event (`0` if none).
    #[must_use]
    pub fn last_seq(&self) -> u64 {
        self.inner.last_seq()
    }

    /// Computes a live [`ActivitySnapshot`] evaluated at the current wall-clock time.
    #[must_use]
    pub fn snapshot(&self) -> ActivitySnapshot {
        self.inner.snapshot()
    }

    /// Computes an [`ActivitySnapshot`] evaluated at an explicit Unix millisecond timestamp `now_ms`.
    #[must_use]
    pub fn snapshot_at(&self, now_ms: u64) -> ActivitySnapshot {
        self.inner.snapshot_at(now_ms)
    }

    /// Computes a cooperative [`HostPresence`] snapshot evaluated at the current wall-clock time.
    #[must_use]
    pub fn host_presence(&self) -> HostPresence {
        self.host_presence_at(now_unix_ms())
    }

    /// Computes a cooperative [`HostPresence`] snapshot evaluated at `now_ms`.
    #[must_use]
    pub fn host_presence_at(&self, now_ms: u64) -> HostPresence {
        let snap = self.snapshot_at(now_ms);
        let actor = if snap.human_active {
            HostActor::Human
        } else if snap.ai_active {
            HostActor::Agent
        } else {
            HostActor::Idle
        };
        HostPresence {
            actor,
            busy: snap.any_active,
            updated_at_millis: now_ms.saturating_sub(snap.silent_ms),
            reason: snap.current_step,
        }
    }

    /// Updates the stored desktop [`WindowGeometry`].
    pub fn set_window_geometry(&self, geom: WindowGeometry) {
        self.inner.set_window_geometry(geom);
    }

    /// Replaces the stored semantic [`UiTreeSnapshot`] and synchronizes `window_geometry`.
    pub fn set_ui_tree(&self, tree: UiTreeSnapshot) {
        self.inner.set_ui_tree(tree);
        let rev = self.ui_tree_rev.fetch_add(1, Ordering::AcqRel) + 1;
        self.notify_state(STATE_URI_STUDIO_UI_TREE, rev);
    }

    /// Returns the latest semantic [`UiTreeSnapshot`].
    #[must_use]
    pub fn ui_tree(&self) -> UiTreeSnapshot {
        self.inner.ui_tree()
    }

    /// Replaces the stored [`StudioAutomationState`].
    pub fn set_studio_state(&self, studio_state: StudioAutomationState) {
        self.inner.set_studio_state(studio_state);
        let rev = self.studio_state_rev.fetch_add(1, Ordering::AcqRel) + 1;
        self.notify_state(STATE_URI_STUDIO_STATE, rev);
    }

    /// Returns the latest [`StudioAutomationState`].
    #[must_use]
    pub fn studio_state(&self) -> StudioAutomationState {
        self.inner.studio_state()
    }
}

impl axp_studio::ActivitySink<ActorKind> for ActivityBus {
    fn publish_activity(&self, actor: ActorKind, phase: ActivityPhase, detail: Option<String>) {
        let _ = self.publish(actor, phase, detail);
    }
}

/// Lazy AXP [`StateProvider`] backed by an [`ActivityBus`].
///
/// Materializes JSON payloads on demand for:
/// - [`STATE_URI_STUDIO_STATE`] (`state://studio/state`)
/// - [`STATE_URI_STUDIO_UI_TREE`] (`state://studio/ui-tree`)
/// - [`STATE_URI_STUDIO_ACTIVITY`] (`state://studio/activity`)
/// - [`HOST_PRESENCE_URI`] (`state://host/presence`)
#[derive(Debug, Clone)]
pub struct StudioActivityStateProvider {
    bus: Arc<ActivityBus>,
}

impl StudioActivityStateProvider {
    /// Creates a new lazy [`StudioActivityStateProvider`] backed by `bus`.
    #[must_use]
    pub fn new(bus: Arc<ActivityBus>) -> Self {
        Self { bus }
    }
}

impl StateProvider for StudioActivityStateProvider {
    fn list(&self, prefix: Option<&str>) -> Vec<StateSummary> {
        let candidates = [
            (
                HOST_PRESENCE_URI,
                self.bus.presence_rev.load(Ordering::Acquire),
            ),
            (
                STATE_URI_STUDIO_ACTIVITY,
                self.bus.activity_rev.load(Ordering::Acquire),
            ),
            (
                STATE_URI_STUDIO_STATE,
                self.bus.studio_state_rev.load(Ordering::Acquire),
            ),
            (
                STATE_URI_STUDIO_UI_TREE,
                self.bus.ui_tree_rev.load(Ordering::Acquire),
            ),
        ];
        candidates
            .into_iter()
            .filter(|(uri, _)| prefix.is_none_or(|p| uri.starts_with(p)))
            .map(|(uri, revision)| StateSummary {
                uri: uri.to_owned(),
                content_type: "application/json".to_owned(),
                revision,
            })
            .collect()
    }

    fn read(&self, uri: &str) -> Option<StateEntry> {
        let (revision, value) = match uri {
            STATE_URI_STUDIO_STATE => (
                self.bus.studio_state_rev.load(Ordering::Acquire),
                serde_json::to_value(self.bus.studio_state()).ok()?,
            ),
            STATE_URI_STUDIO_UI_TREE => (
                self.bus.ui_tree_rev.load(Ordering::Acquire),
                serde_json::to_value(self.bus.ui_tree()).ok()?,
            ),
            STATE_URI_STUDIO_ACTIVITY => (
                self.bus.activity_rev.load(Ordering::Acquire),
                serde_json::to_value(self.bus.snapshot()).ok()?,
            ),
            HOST_PRESENCE_URI => (
                self.bus.presence_rev.load(Ordering::Acquire),
                serde_json::to_value(self.bus.host_presence()).ok()?,
            ),
            _ => return None,
        };
        Some(StateEntry {
            uri: uri.to_owned(),
            content_type: "application/json".to_owned(),
            revision,
            value,
        })
    }
}
