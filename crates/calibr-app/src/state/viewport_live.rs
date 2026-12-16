//! Off-VDOM 60–120 Hz viewport interaction slice isolated from reactive `Signal<StudioState>`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use cadr::brep::{FaceId, TessellationLod};
use calibr::features::EvaluatorConfig;
use calibr::model::{BodyId, ConfigId, FeatureId};
use calibr::sketch::{IconCullConfig, Sketch2d, SketchConstraintId, SketchPlane};
use calibr::view::{
    CadScene, DisplayMaterial, GizmoHandle, HoverState, NavAction, OrbitCamera, SceneBody, SceneBvh,
};

use super::core::{orbit_camera_by, pan_camera_by, zoom_camera_by};
use super::explode::translate_scene_body_delta;
use super::gizmo::{
    build_gizmo_patch_with, compute_gizmo_delta, format_length_mm_in_unit,
    resolve_explode_drag_axis, step_feature_builder_gizmo_drag,
};
use super::picking::{hover_pick_with_bvh, pixel_pick_tolerance_for};
use super::sketch::{
    is_sketch_draw_tool_active_parts, pick_sketch_constraint_hover_at_parts,
    step_sketch_drag_solve_move, step_sketch_pointer_move,
};
use super::{
    ActiveGizmoDrag, ActiveSketchDrag, StudioState, WorkspaceMode, WorkspaceProfile,
    collect_coplanar_extremal_faces, explode_axis_label,
};
use crate::components::icons::CadIcon;
use crate::viewport_bridge::SharedViewportBridge;

/// Mouse button tracked during an interactive viewport pointer drag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointerButtonKind {
    /// Left/primary mouse button.
    Primary,
    /// Right/secondary mouse button.
    Secondary,
    /// Middle/auxiliary mouse button.
    Auxiliary,
}

/// Pending ViewCube click recorded on pointer press until drag deadzone or release resolves it.
#[derive(Debug, Clone, Copy)]
pub struct PendingViewCubeClick {
    /// Resolved ViewCube region, camera direction, and up hint at press time.
    pub hit: calibr::view::ViewCubeHit,
    /// Pointer X coordinate at press time in viewport-local pixels.
    pub start_x: f64,
    /// Pointer Y coordinate at press time in viewport-local pixels.
    pub start_y: f64,
}

/// Active viewport pointer drag state stored off-VDOM so `viewport` and `root` handlers share it.
#[derive(Debug, Clone, Copy, Default)]
pub struct PointerDragState {
    /// Resolved navigation drag mode (`Orbit`, `Pan`, `Zoom`), if any.
    pub action: Option<NavAction>,
    /// Mouse button that initiated the press.
    pub button: Option<PointerButtonKind>,
    /// Last pointer X coordinate in viewport-local pixels.
    pub last_x: f64,
    /// Last pointer Y coordinate in viewport-local pixels.
    pub last_y: f64,
    /// Cumulative pointer travel distance in pixels since press.
    pub moved_px: f64,
    /// `true` once drag engagement threshold has been crossed.
    pub drag_engaged: bool,
    /// Deferred ViewCube click pending deadzone check for click-vs-orbit disambiguation.
    pub pending_viewcube: Option<PendingViewCubeClick>,
}

/// Captured invariant context for off-VDOM 60 Hz gizmo drag preview evaluation.
#[derive(Debug, Clone)]
pub struct LiveGizmoContext {
    /// Next feature identifier to assign in preview CST patches.
    pub next_fid: FeatureId,
    /// Upstream dependency feature identifiers for the dragged body.
    pub deps: Vec<FeatureId>,
    /// Target feature before which preview features insert when rollback is active.
    pub before: Option<FeatureId>,
    /// Pre-resolved persistent reference anchor for the dragged face, if any.
    pub resolved_face_anchor: Option<String>,
    /// Pre-resolved midpoint for the dragged edge, if any.
    pub resolved_edge_midpoint: Option<[f64; 3]>,
    /// Active document configuration identifier at drag start.
    pub active_config_id: Option<ConfigId>,
    /// Active 2D sketches map at drag start.
    pub active_sketches: BTreeMap<String, Sketch2d>,
    /// Scene pull direction at drag start.
    pub pull_direction: [f32; 3],
    /// Display materials keyed by body identifier.
    pub base_materials: BTreeMap<BodyId, DisplayMaterial>,
    /// Base `SceneBody` snapshot when dragging an assembly explode step.
    pub explode_base_body: Option<SceneBody>,
    /// Explode factor captured at drag start.
    pub explode_factor: f64,
}

/// Plain mutable state for high-frequency pointer hover, orbit/pan/zoom, sketch preview, and gizmo drags.
#[derive(Debug, Clone)]
pub struct ViewportLiveData {
    /// Cached viewport pixel dimensions `(width, height)`.
    pub viewport_size: (u32, u32),
    /// Live viewport orbit camera.
    pub camera: OrbitCamera,
    /// `true` when `camera` has live drag edits not yet flushed into `StudioState`.
    pub camera_dirty: bool,
    /// Live hovered entity under the pointer.
    pub hover: HoverState,
    /// Coplanar planar faces expanded from `hover` when in Simulation mode.
    pub hovered_faces: BTreeSet<(BodyId, FaceId)>,
    /// `true` when `hover` differs from the last synced `StudioState` hover.
    pub hover_dirty: bool,
    /// `true` when Simulation workspace or a Sim face collector is active.
    pub in_sim: bool,
    /// Active CAD toolbar tool mirrored for off-VDOM sketch checks.
    pub active_tool: Option<CadIcon>,
    /// `true` when 2D sketch or `Drafting2d` interaction is active.
    pub in_sketch_2d: bool,
    /// Mirrors `StudioState::osnap_enabled`.
    pub osnap_enabled: bool,
    /// Mirrors `StudioState::ortho_enabled`.
    pub ortho_enabled: bool,
    /// Active 2D sketch mirrored for off-VDOM ray-to-plane snap math.
    pub active_sketch: Option<(Sketch2d, IconCullConfig)>,
    /// First-click anchor point `[u, v]` for interactive sketch rubber-band preview.
    pub sketch_draw_anchor: Option<[f64; 2]>,
    /// Live 2D cursor hover coordinate `[u, v]` on the active sketch plane.
    pub sketch_hover_point: Option<[f64; 2]>,
    /// Accumulated freehand spline stroke samples `[u, v]` during live drag.
    pub sketch_scribble_points: Vec<[f64; 2]>,
    /// Live hovered 2D sketch constraint badge or dimension callout identifier.
    pub hovered_sketch_constraint: Option<SketchConstraintId>,
    /// Active interactive 2D sketch point drag session (`drag_solve`).
    pub active_sketch_drag: Option<ActiveSketchDrag>,
    /// `true` when live sketch hover/scribble/drag differs from `StudioState`.
    pub sketch_dirty: bool,
    /// Active interactive 3D gizmo drag session, if any.
    pub active_gizmo_drag: Option<ActiveGizmoDrag>,
    /// Mirrored pickable 3D gizmo handles for off-VDOM Feature Builder visual tracking.
    pub active_gizmo_handles: Vec<GizmoHandle>,
    /// Invariant evaluation context captured when gizmo drag started.
    pub gizmo_context: Option<LiveGizmoContext>,
    /// Most recent screen coordinate `[x, y]` during a gizmo drag.
    pub last_gizmo_screen: Option<[f64; 2]>,
    /// Staged preview meshes produced during off-VDOM gizmo drag.
    pub preview_bodies: Option<BTreeMap<BodyId, SceneBody>>,
    /// Live formatted `dim_hud` delta readout produced during gizmo drag.
    pub gizmo_dim_label: Option<String>,
    /// Active display length unit label mirrored from `StudioState::unit_label`.
    pub unit_label: String,
    /// `true` when a gizmo drag preview updated ahead of `StudioState`.
    pub gizmo_dirty: bool,
    /// Live ViewCube hover highlight flag updated off-VDOM without cloning `CadScene`.
    pub viewcube_hovered: bool,
    /// `true` when `viewcube_hovered` differs from the last synced `StudioState`.
    pub viewcube_hover_dirty: bool,
    /// Cached SAH BVH paired with the `geometry_revision` it was built for.
    pub bvh_cache: Option<(u64, Arc<SceneBvh>)>,
    /// `StudioState::geometry_revision` currently tracked by this live slice.
    pub bvh_geometry_revision: u64,
    /// Last `StudioState::scene_revision` synchronized into this slice.
    pub synced_scene_revision: u64,
    /// Last `StudioState::sketch_revision` synchronized into this slice.
    pub synced_sketch_revision: u64,
    /// Last `StudioState::geometry_revision` synchronized into this slice.
    pub synced_geometry_revision: u64,
    /// Last `StudioState::layout_revision` synchronized into this slice.
    pub synced_layout_revision: u64,
    /// Active document tab identifier synchronized into this slice.
    pub synced_active_tab_id: u64,
    /// Shared viewport pointer drag state cleared on release inside or outside the canvas.
    pub pointer_drag: PointerDragState,
}

fn active_tab_id_for_state(state: &StudioState) -> u64 {
    state
        .open_tabs
        .get(state.active_tab_idx)
        .map_or(1, |tab| tab.id)
}

impl ViewportLiveData {
    /// Captures an initial [`ViewportLiveData`] snapshot from `state`.
    #[must_use]
    pub fn from_state(state: &StudioState) -> Self {
        Self {
            viewport_size: state.viewport_size,
            camera: state.scene.camera,
            camera_dirty: false,
            hover: state.scene.hover,
            hovered_faces: state.scene.selection.hovered_faces.clone(),
            hover_dirty: false,
            in_sim: state.workspace == WorkspaceMode::Sim || state.active_sim_collector.is_some(),
            active_tool: state.active_tool,
            in_sketch_2d: state.in_sketch_session()
                || matches!(state.active_profile, WorkspaceProfile::Drafting2d),
            osnap_enabled: state.osnap_enabled,
            ortho_enabled: state.ortho_enabled,
            active_sketch: state.active_sketch.clone(),
            sketch_draw_anchor: state.sketch_draw_anchor,
            sketch_hover_point: state.sketch_hover_point,
            sketch_scribble_points: state.sketch_scribble_points.clone(),
            hovered_sketch_constraint: state.hovered_sketch_constraint,
            active_sketch_drag: state.active_sketch_drag.clone(),
            sketch_dirty: false,
            active_gizmo_drag: state.active_gizmo_drag.clone(),
            active_gizmo_handles: state.active_gizmo_handles.clone(),
            gizmo_context: None,
            last_gizmo_screen: None,
            preview_bodies: None,
            gizmo_dim_label: None,
            unit_label: state.unit_label.clone(),
            gizmo_dirty: false,
            viewcube_hovered: state.viewcube_hovered || state.scene.viewcube_hovered,
            viewcube_hover_dirty: false,
            bvh_cache: state.bvh_cache.clone(),
            bvh_geometry_revision: state.geometry_revision,
            synced_scene_revision: state.scene_revision,
            synced_sketch_revision: state.sketch_revision,
            synced_geometry_revision: state.geometry_revision,
            synced_layout_revision: state.layout_revision,
            synced_active_tab_id: active_tab_id_for_state(state),
            pointer_drag: PointerDragState::default(),
        }
    }
}

/// Extracted live overrides applied by `sync_bridge_live` without nesting mutex locks.
#[derive(Debug, Clone)]
pub struct LiveBridgeDelta {
    /// Monotonic `ViewportLiveSlice` revision.
    pub live_revision: u64,
    /// Updated camera when `camera_dirty` was set.
    pub camera: Option<OrbitCamera>,
    /// Updated hover highlight when `hover_dirty` was set.
    pub hover: Option<HoverState>,
    /// Updated sketch state when `sketch_dirty` was set.
    pub sketch_override: Option<LiveSketchDelta>,
    /// Staged body mesh overrides when `gizmo_dirty` produced preview meshes.
    pub preview_bodies: Option<BTreeMap<BodyId, SceneBody>>,
    /// Updated 3D gizmo handles when a Feature Builder handle moves live during drag.
    pub gizmo_handles: Option<Vec<GizmoHandle>>,
    /// Updated ViewCube hover flag when `viewcube_hover_dirty` was set.
    pub viewcube_hovered: Option<bool>,
}

/// Sketch overlay fields transferred by [`LiveBridgeDelta`].
#[derive(Debug, Clone)]
pub struct LiveSketchDelta {
    /// Active sketch if initialized lazily off-VDOM.
    pub active_sketch: Option<(Sketch2d, IconCullConfig)>,
    /// Live cursor hover coordinate `[u, v]` on the active sketch plane.
    pub sketch_hover_point: Option<[f64; 2]>,
    /// Live freehand spline samples `[u, v]`.
    pub sketch_scribble_points: Vec<[f64; 2]>,
    /// Live hovered 2D sketch constraint badge or dimension callout identifier.
    pub hovered_sketch_constraint: Option<SketchConstraintId>,
}

/// Thread-safe, non-reactive off-VDOM viewport slice provided via Dioxus context (`use_context_provider`)
/// without subscribing `StudioRoot` or other VDOM components to 60–120 Hz pointer updates.
#[derive(Clone, Debug)]
pub struct ViewportLiveSlice {
    data: Arc<Mutex<ViewportLiveData>>,
    revision: Arc<AtomicU64>,
}

impl ViewportLiveSlice {
    /// Creates a new [`ViewportLiveSlice`] initialized from `state`.
    #[must_use]
    pub fn new(state: &StudioState) -> Self {
        Self {
            data: Arc::new(Mutex::new(ViewportLiveData::from_state(state))),
            revision: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Returns the monotonic off-VDOM live revision counter.
    #[must_use]
    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    /// Increments and returns the off-VDOM live revision counter.
    pub fn bump_revision(&self) -> u64 {
        self.revision
            .fetch_add(1, Ordering::AcqRel)
            .saturating_add(1)
    }

    /// Updates cached viewport pixel dimensions without touching `Signal<StudioState>`.
    pub fn set_viewport_size(&self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        if let Ok(mut data) = self.data.lock() {
            data.viewport_size = (width, height);
        }
    }

    /// Returns `true` when any off-VDOM live viewport field has unflushed edits.
    #[must_use]
    pub fn is_dirty(&self) -> bool {
        let Ok(data) = self.data.lock() else {
            return false;
        };
        data.camera_dirty
            || data.hover_dirty
            || data.sketch_dirty
            || data.gizmo_dirty
            || data.viewcube_hover_dirty
    }

    /// Refreshes live fields from `state`, clearing dirty live overrides when external revisions
    /// (`scene_revision`, `sketch_revision`, `geometry_revision`, `layout_revision`, or active tab) change.
    pub fn sync_from_state_if_needed(&self, state: &StudioState) {
        let Ok(mut data) = self.data.lock() else {
            return;
        };
        let in_2d = state.in_sketch_session()
            || matches!(state.active_profile, WorkspaceProfile::Drafting2d);
        let in_sim = state.workspace == WorkspaceMode::Sim || state.active_sim_collector.is_some();
        let vc_hovered = state.viewcube_hovered || state.scene.viewcube_hovered;
        let tab_id = active_tab_id_for_state(state);
        let tab_or_layout_changed = data.synced_layout_revision != state.layout_revision
            || data.synced_active_tab_id != tab_id;
        let external_rev_changed = tab_or_layout_changed
            || data.synced_scene_revision != state.scene_revision
            || data.synced_sketch_revision != state.sketch_revision
            || data.synced_geometry_revision != state.geometry_revision;
        if !external_rev_changed
            && data.viewport_size == state.viewport_size
            && data.active_tool == state.active_tool
            && data.in_sketch_2d == in_2d
            && data.in_sim == in_sim
            && data.osnap_enabled == state.osnap_enabled
            && data.ortho_enabled == state.ortho_enabled
            && data.hovered_sketch_constraint == state.hovered_sketch_constraint
            && data.viewcube_hovered == vc_hovered
            && data.unit_label == state.unit_label
        {
            return;
        }
        if external_rev_changed {
            data.camera_dirty = false;
            data.hover_dirty = false;
            data.sketch_dirty = false;
            data.gizmo_dirty = false;
            data.viewcube_hover_dirty = false;
            data.preview_bodies = None;
            data.gizmo_context = None;
            data.last_gizmo_screen = None;
            data.gizmo_dim_label = None;
            if tab_or_layout_changed {
                data.pointer_drag = PointerDragState::default();
            }
        }
        data.viewport_size = state.viewport_size;
        if !data.camera_dirty {
            data.camera = state.scene.camera;
        }
        if !data.hover_dirty {
            data.hover = state.scene.hover;
            data.hovered_faces = state.scene.selection.hovered_faces.clone();
        }
        if !data.viewcube_hover_dirty {
            data.viewcube_hovered = vc_hovered;
        }
        data.active_tool = state.active_tool;
        data.in_sketch_2d = in_2d;
        data.in_sim = in_sim;
        data.osnap_enabled = state.osnap_enabled;
        data.ortho_enabled = state.ortho_enabled;
        data.unit_label.clone_from(&state.unit_label);
        if !data.sketch_dirty {
            data.active_sketch = state.active_sketch.clone();
            data.sketch_draw_anchor = state.sketch_draw_anchor;
            data.sketch_hover_point = state.sketch_hover_point;
            data.sketch_scribble_points = state.sketch_scribble_points.clone();
            data.hovered_sketch_constraint = state.hovered_sketch_constraint;
            data.active_sketch_drag = state.active_sketch_drag.clone();
        }
        if !data.gizmo_dirty {
            data.active_gizmo_drag = state.active_gizmo_drag.clone();
            data.active_gizmo_handles = state.active_gizmo_handles.clone();
        }
        if state.geometry_revision != data.bvh_geometry_revision
            || data.synced_active_tab_id != tab_id
        {
            data.bvh_cache = state.bvh_cache.clone();
            data.bvh_geometry_revision = state.geometry_revision;
            data.hover = state.scene.hover;
            data.hovered_faces = state.scene.selection.hovered_faces.clone();
            data.hover_dirty = false;
        } else if data.bvh_cache.is_none() && state.bvh_cache.is_some() {
            data.bvh_cache = state.bvh_cache.clone();
        }
        data.synced_scene_revision = state.scene_revision;
        data.synced_sketch_revision = state.sketch_revision;
        data.synced_geometry_revision = state.geometry_revision;
        data.synced_layout_revision = state.layout_revision;
        data.synced_active_tab_id = tab_id;
    }

    /// Returns a snapshot of the shared pointer drag state.
    #[must_use]
    pub fn pointer_drag(&self) -> PointerDragState {
        self.data
            .lock()
            .ok()
            .map_or_else(PointerDragState::default, |d| d.pointer_drag)
    }

    /// Replaces the shared pointer drag state.
    pub fn set_pointer_drag(&self, drag: PointerDragState) {
        if let Ok(mut data) = self.data.lock() {
            data.pointer_drag = drag;
        }
    }

    /// Takes and resets the shared pointer drag state.
    pub fn take_pointer_drag(&self) -> PointerDragState {
        self.data
            .lock()
            .ok()
            .map_or_else(PointerDragState::default, |mut d| {
                std::mem::take(&mut d.pointer_drag)
            })
    }

    /// Returns `true` when a viewport pointer press or navigation drag is currently in flight.
    #[must_use]
    pub fn has_active_pointer_drag(&self) -> bool {
        self.data.lock().ok().is_some_and(|d| {
            d.pointer_drag.action.is_some()
                || d.pointer_drag.button.is_some()
                || d.pointer_drag.drag_engaged
                || d.pointer_drag.pending_viewcube.is_some()
        })
    }

    /// Returns the live ViewCube hover highlight flag currently stored in this slice.
    #[must_use]
    pub fn viewcube_hovered(&self) -> bool {
        self.data.lock().ok().is_some_and(|d| d.viewcube_hovered)
    }

    /// Updates the live ViewCube hover highlight flag off-VDOM, returning `true` when changed.
    pub fn set_viewcube_hovered_live(&self, hovered: bool) -> bool {
        let Ok(mut data) = self.data.lock() else {
            return false;
        };
        if data.viewcube_hovered == hovered {
            return false;
        }
        data.viewcube_hovered = hovered;
        data.viewcube_hover_dirty = true;
        drop(data);
        self.bump_revision();
        true
    }

    /// Returns the live formatted gizmo dimension HUD readout, if any.
    #[must_use]
    pub fn gizmo_dim_label(&self) -> Option<String> {
        self.data
            .lock()
            .ok()
            .and_then(|d| d.gizmo_dim_label.clone())
    }

    /// Unconditionally resets all live fields and dirty flags from `state` after `StudioState` syncs.
    pub fn reset_from_state(&self, state: &StudioState) {
        let Ok(mut data) = self.data.lock() else {
            return;
        };
        let preserved_bvh = if data.bvh_geometry_revision == state.geometry_revision {
            state.bvh_cache.clone().or_else(|| data.bvh_cache.clone())
        } else {
            state.bvh_cache.clone()
        };
        *data = ViewportLiveData::from_state(state);
        data.bvh_cache = preserved_bvh;
    }

    /// Captures invariant gizmo evaluation context after `StudioState::begin_gizmo_drag` succeeds.
    pub fn seed_gizmo_context_from_state(&self, state: &StudioState) {
        let Some(ref drag) = state.active_gizmo_drag else {
            return;
        };
        let fid = state.next_feature_id();
        let deps: Vec<FeatureId> = state
            .latest_feature_id_for_body(drag.target_body)
            .into_iter()
            .collect();
        let resolved_face_anchor = drag
            .target_face
            .and_then(|f| state.resolve_face_ptn_anchor(drag.target_body, f));
        let resolved_edge_midpoint = drag
            .target_edge
            .and_then(|e| state.resolve_edge_midpoint(drag.target_body, e));
        let base_materials = state
            .scene
            .bodies
            .iter()
            .map(|(&bid, b)| (bid, b.material))
            .collect();
        let explode_base_body = if drag.explode_base_steps.is_some() {
            state.scene.bodies.get(&drag.target_body).cloned()
        } else {
            None
        };
        let ctx = LiveGizmoContext {
            next_fid: fid,
            deps,
            before: state.insert_before_feature(),
            resolved_face_anchor,
            resolved_edge_midpoint,
            active_config_id: state.active_config_id,
            active_sketches: state.active_sketches_map(),
            pull_direction: state.scene.pull_direction,
            base_materials,
            explode_base_body,
            explode_factor: state.explode_factor,
        };
        if let Ok(mut data) = self.data.lock() {
            data.active_gizmo_drag = Some(drag.clone());
            data.active_gizmo_handles = state.active_gizmo_handles.clone();
            data.gizmo_context = Some(ctx);
            data.last_gizmo_screen = Some(drag.start_screen);
            data.preview_bodies = None;
            data.gizmo_dim_label = None;
            data.gizmo_dirty = false;
        }
    }

    /// Returns `true` when an interactive gizmo drag, spline stroke, or 2D sketch draw tool is active.
    #[must_use]
    pub fn is_gizmo_or_sketch_active(&self, nav_action_none: bool) -> bool {
        let Ok(data) = self.data.lock() else {
            return false;
        };
        data.active_gizmo_drag.is_some()
            || data.active_sketch_drag.is_some()
            || !data.sketch_scribble_points.is_empty()
            || (nav_action_none
                && (is_sketch_draw_tool_active_parts(data.in_sketch_2d, data.active_tool)
                    || (data.in_sketch_2d
                        && data.active_tool.is_none()
                        && (data.active_sketch.is_some()
                            || data.hovered_sketch_constraint.is_some()))))
    }

    /// Returns `true` when a 2D sketch draw tool is currently active in the live slice.
    #[must_use]
    pub fn is_sketch_draw_tool_active(&self) -> bool {
        let Ok(data) = self.data.lock() else {
            return false;
        };
        is_sketch_draw_tool_active_parts(data.in_sketch_2d, data.active_tool)
    }

    /// Returns `true` when an interactive gizmo drag is currently active in the live slice.
    #[must_use]
    pub fn has_active_gizmo_drag(&self) -> bool {
        self.data
            .lock()
            .ok()
            .is_some_and(|data| data.active_gizmo_drag.is_some())
    }

    /// Returns `true` when an interactive 2D sketch point drag (`drag_solve`) is active.
    #[must_use]
    pub fn has_active_sketch_drag(&self) -> bool {
        self.data
            .lock()
            .ok()
            .is_some_and(|data| data.active_sketch_drag.is_some())
    }

    /// Returns the live hovered entity currently stored in this slice.
    #[must_use]
    pub fn hover(&self) -> HoverState {
        self.data
            .lock()
            .ok()
            .map_or_else(HoverState::default, |d| d.hover)
    }

    /// Returns the live camera currently stored in this slice.
    #[must_use]
    pub fn camera(&self) -> Option<OrbitCamera> {
        self.data.lock().ok().map(|d| d.camera)
    }

    /// Orbits the live camera by pixel deltas `(dx, dy)` without writing `Signal<StudioState>`.
    pub fn orbit_by_live(&self, dx: f64, dy: f64) {
        if let Ok(mut data) = self.data.lock() {
            orbit_camera_by(&mut data.camera, dx, dy);
            data.camera_dirty = true;
            self.bump_revision();
        }
    }

    /// Pans the live camera by pixel deltas `(dx, dy)` without writing `Signal<StudioState>`.
    pub fn pan_by_live(&self, dx: f64, dy: f64) {
        if let Ok(mut data) = self.data.lock() {
            let h = data.viewport_size.1;
            pan_camera_by(&mut data.camera, h, dx, dy);
            data.camera_dirty = true;
            self.bump_revision();
        }
    }

    /// Zooms the live camera toward pixel cursor `(cursor_x, cursor_y)` without writing `Signal<StudioState>`.
    pub fn zoom_by_live(&self, delta_y: f64, cursor_x: f64, cursor_y: f64) {
        if let Ok(mut data) = self.data.lock() {
            let (w, h) = data.viewport_size;
            let ndc_x = (cursor_x / f64::from(w.max(1))) * 2.0 - 1.0;
            let ndc_y = 1.0 - (cursor_y / f64::from(h.max(1))) * 2.0;
            zoom_camera_by(&mut data.camera, delta_y, ndc_x, ndc_y);
            data.camera_dirty = true;
            self.bump_revision();
        }
    }

    /// Runs cached SAH BVH hover picking at `(px, py)` off-VDOM, returning `true` when hover changed.
    pub fn hover_at_live(&self, bridge: &SharedViewportBridge, px: f64, py: f64) -> bool {
        let (cached_bvh, rev_key, camera, vp_size, prev_hover, in_sim) = {
            let Ok(data) = self.data.lock() else {
                return false;
            };
            let bvh = data
                .bvh_cache
                .as_ref()
                .filter(|(rev, _)| *rev == data.bvh_geometry_revision)
                .map(|(_, b)| Arc::clone(b));
            (
                bvh,
                data.bvh_geometry_revision,
                data.camera,
                data.viewport_size,
                data.hover,
                data.in_sim,
            )
        };

        let mut cached_scene: Option<(Arc<CadScene>, bool)> = None;
        let bvh = match cached_bvh {
            Some(b) => b,
            None => {
                let (scene, bridge_in_sim) = match bridge.lock() {
                    Ok(guard) => (
                        Arc::clone(&guard.latest.scene),
                        guard.latest.in_sim_workspace,
                    ),
                    Err(_) => return false,
                };
                let built = Arc::new(SceneBvh::build(&scene));
                cached_scene = Some((scene, bridge_in_sim));
                if let Ok(mut data) = self.data.lock()
                    && data.bvh_geometry_revision == rev_key
                {
                    data.bvh_cache = Some((rev_key, Arc::clone(&built)));
                }
                built
            }
        };

        let next_hover = hover_pick_with_bvh(&bvh, &camera, vp_size, px, py);
        if next_hover == prev_hover {
            return false;
        }
        let next_hovered_faces =
            if let (Some(bid), Some(fid)) = (next_hover.body_id, next_hover.face_id) {
                let scene_for_expand = if let Some((scene, bridge_in_sim)) = cached_scene {
                    (in_sim || bridge_in_sim).then_some(scene)
                } else {
                    bridge.lock().ok().and_then(|guard| {
                        (in_sim || guard.latest.in_sim_workspace)
                            .then(|| Arc::clone(&guard.latest.scene))
                    })
                };
                scene_for_expand.map_or_else(BTreeSet::new, |scene| {
                    collect_coplanar_extremal_faces(&scene, bid, fid)
                })
            } else {
                BTreeSet::new()
            };
        if let Ok(mut data) = self.data.lock() {
            if data.hover == next_hover && data.hovered_faces == next_hovered_faces {
                return false;
            }
            data.hover = next_hover;
            data.hovered_faces = next_hovered_faces;
            data.hover_dirty = true;
            self.bump_revision();
            true
        } else {
            false
        }
    }

    /// Updates live sketch hover point, freehand spline samples, and interactive `drag_solve`
    /// off-VDOM, returning `true` on change.
    pub fn sketch_pointer_move_live(&self, px: f64, py: f64) -> bool {
        let Ok(mut data) = self.data.lock() else {
            return false;
        };
        if let Some(mut drag) = data.active_sketch_drag.clone() {
            let camera = data.camera;
            let viewport_size = data.viewport_size;
            let ortho_enabled = data.ortho_enabled;
            let mut next_hover = data.sketch_hover_point;
            let solved = {
                let Some((ref mut sketch, _)) = data.active_sketch else {
                    return false;
                };
                step_sketch_drag_solve_move(
                    &mut drag,
                    sketch,
                    &camera,
                    viewport_size,
                    ortho_enabled,
                    &mut next_hover,
                    px,
                    py,
                )
            };
            if solved {
                data.active_sketch_drag = Some(drag);
                data.sketch_hover_point = next_hover;
                data.sketch_dirty = true;
                self.bump_revision();
                return true;
            }
            return false;
        }
        if data.in_sketch_2d && data.active_tool.is_none() {
            let camera = data.camera;
            let viewport_size = data.viewport_size;
            let next_hover = data.active_sketch.as_ref().and_then(|(sketch, icon_cfg)| {
                pick_sketch_constraint_hover_at_parts(
                    sketch,
                    icon_cfg,
                    &camera,
                    viewport_size,
                    px,
                    py,
                )
            });
            if next_hover != data.hovered_sketch_constraint {
                data.hovered_sketch_constraint = next_hover;
                data.sketch_dirty = true;
                self.bump_revision();
                return true;
            }
            return false;
        }
        if !is_sketch_draw_tool_active_parts(data.in_sketch_2d, data.active_tool) {
            return false;
        }
        let active_tool = data.active_tool;
        let camera = data.camera;
        let viewport_size = data.viewport_size;
        let draw_anchor = data.sketch_draw_anchor;
        let osnap_enabled = data.osnap_enabled;
        let ortho_enabled = data.ortho_enabled;
        let data_ref = &mut *data;
        let (sketch, _) = data_ref
            .active_sketch
            .get_or_insert_with(|| (Sketch2d::new(SketchPlane::xy()), IconCullConfig::default()));

        let changed = step_sketch_pointer_move(
            active_tool,
            sketch,
            &camera,
            viewport_size,
            draw_anchor,
            osnap_enabled,
            ortho_enabled,
            &mut data_ref.sketch_hover_point,
            &mut data_ref.sketch_scribble_points,
            px,
            py,
        );
        if changed {
            data_ref.sketch_dirty = true;
            self.bump_revision();
        }
        changed
    }

    /// Updates the live gizmo drag delta and stages preview body meshes off-VDOM with zero undo pushes.
    pub fn update_gizmo_drag_live(&self, screen_x: f64, screen_y: f64) -> bool {
        let (explode_work, cst_work) = {
            let Ok(mut data) = self.data.lock() else {
                return false;
            };
            let mm_per_px =
                pixel_pick_tolerance_for(&data.camera, data.viewport_size, 1.0).max(0.15);
            let camera = data.camera;
            let viewport_size = data.viewport_size;
            let unit_label = data.unit_label.clone();
            let data_ref = &mut *data;
            let Some(ref mut drag) = data_ref.active_gizmo_drag else {
                return false;
            };
            if drag.feature_builder_target.is_some() {
                let next_val = step_feature_builder_gizmo_drag(
                    drag,
                    &mut data_ref.active_gizmo_handles,
                    &camera,
                    viewport_size,
                    screen_x,
                    screen_y,
                    mm_per_px,
                );
                data_ref.last_gizmo_screen = Some([screen_x, screen_y]);
                data_ref.gizmo_dim_label = Some(format_length_mm_in_unit(next_val, &unit_label));
                data_ref.gizmo_dirty = true;
                drop(data);
                self.bump_revision();
                return true;
            }
            let delta =
                compute_gizmo_delta(drag.kind, drag.start_screen, screen_x, screen_y, mm_per_px);
            drag.current_delta_mm = delta;
            let unit = if drag.kind == calibr::view::GizmoKind::DraftAngleRing {
                "deg"
            } else {
                "mm"
            };
            data_ref.last_gizmo_screen = Some([screen_x, screen_y]);
            data_ref.gizmo_dim_label = Some(format!("{delta:+.2} {unit}"));
            data_ref.gizmo_dirty = true;
            if let Some(ctx) = data_ref.gizmo_context.as_ref() {
                if drag.explode_base_steps.is_some() {
                    (
                        Some((
                            drag.kind,
                            drag.explode_base_offset,
                            drag.explode_base_factor,
                            drag.target_body,
                            delta,
                            ctx.explode_factor,
                            ctx.explode_base_body.clone(),
                            camera.eye,
                        )),
                        None,
                    )
                } else {
                    (None, Some((drag.clone(), ctx.clone())))
                }
            } else {
                (None, None)
            }
        };

        if let Some((
            kind,
            base_offset,
            base_factor,
            target_body,
            delta_mm,
            explode_factor,
            explode_base_body,
            camera_eye,
        )) = explode_work
        {
            let (unit_axis, abs_dist) = resolve_explode_drag_axis(kind, base_offset, delta_mm);
            let factor = if base_factor <= 1e-6 {
                1.0
            } else {
                explode_factor.max(1e-6)
            };
            let full_dist = abs_dist / factor;
            let target_offset = [
                unit_axis[0] * abs_dist,
                unit_axis[1] * abs_dist,
                unit_axis[2] * abs_dist,
            ];
            let delta = [
                target_offset[0] - base_offset[0],
                target_offset[1] - base_offset[1],
                target_offset[2] - base_offset[2],
            ];
            if let Ok(mut data) = self.data.lock() {
                data.gizmo_dim_label = Some(format!(
                    "{full_dist:.1} mm ({})",
                    explode_axis_label(unit_axis)
                ));
                if let Some(mut body) = explode_base_body {
                    translate_scene_body_delta(&mut body, delta, camera_eye);
                    let mut bodies = BTreeMap::new();
                    bodies.insert(target_body, body);
                    data.preview_bodies = Some(bodies);
                }
                self.bump_revision();
            }
            return true;
        }

        if let Some((drag_snap, ctx)) = cst_work
            && let Some((patch, _)) = build_gizmo_patch_with(
                &drag_snap,
                &drag_snap.base_cst,
                ctx.next_fid,
                ctx.deps,
                ctx.before,
                ctx.resolved_face_anchor.as_deref(),
                ctx.resolved_edge_midpoint,
                ctx.pull_direction,
            )
        {
            let mut preview_doc = drag_snap.base_cst;
            if preview_doc.apply_patch(&patch).is_ok()
                && let Ok(eval) = calibr::features::evaluate_document(
                    &preview_doc,
                    ctx.active_config_id,
                    &ctx.active_sketches,
                    &EvaluatorConfig::default(),
                )
            {
                let mut preview_scene = CadScene::default();
                for (&bid, body_state) in &eval.bodies {
                    let mat = ctx
                        .base_materials
                        .get(&bid)
                        .copied()
                        .unwrap_or_else(DisplayMaterial::aluminum);
                    let _ = preview_scene.add_solid(
                        bid,
                        body_state.name.clone(),
                        &body_state.solid.model,
                        body_state.solid.solid,
                        TessellationLod::Drag,
                        mat,
                    );
                }
                if let Ok(mut data) = self.data.lock() {
                    data.preview_bodies = Some(preview_scene.bodies);
                    self.bump_revision();
                }
                return true;
            }
        }
        self.bump_revision();
        true
    }

    /// Captures dirty overrides for `sync_bridge_live` without holding `self.data` across bridge locks.
    #[must_use]
    pub fn snapshot_delta_for_bridge(&self) -> Option<LiveBridgeDelta> {
        let rev = self.revision();
        if rev == 0 {
            return None;
        }
        let Ok(data) = self.data.lock() else {
            return None;
        };
        if !data.camera_dirty
            && !data.hover_dirty
            && !data.sketch_dirty
            && !data.gizmo_dirty
            && !data.viewcube_hover_dirty
        {
            return None;
        }
        let sketch_override = if data.sketch_dirty {
            Some(LiveSketchDelta {
                active_sketch: data.active_sketch.clone(),
                sketch_hover_point: data.sketch_hover_point,
                sketch_scribble_points: data.sketch_scribble_points.clone(),
                hovered_sketch_constraint: data.hovered_sketch_constraint,
            })
        } else {
            None
        };
        let gizmo_handles = if data.gizmo_dirty
            && data
                .active_gizmo_drag
                .as_ref()
                .is_some_and(|d| d.feature_builder_target.is_some())
        {
            Some(data.active_gizmo_handles.clone())
        } else {
            None
        };
        Some(LiveBridgeDelta {
            live_revision: rev,
            camera: data.camera_dirty.then_some(data.camera),
            hover: data.hover_dirty.then_some(data.hover),
            sketch_override,
            preview_bodies: if data.gizmo_dirty {
                data.preview_bodies.clone()
            } else {
                None
            },
            gizmo_handles,
            viewcube_hovered: data.viewcube_hover_dirty.then_some(data.viewcube_hovered),
        })
    }

    /// Flushes any dirty live camera, hover, sketch, or gizmo delta back into `StudioState`.
    pub fn flush_to_state(&self, state: &mut StudioState) {
        let Ok(mut data) = self.data.lock() else {
            return;
        };
        if data.viewport_size.0 > 0 && data.viewport_size.1 > 0 {
            state.set_viewport_size(data.viewport_size.0, data.viewport_size.1);
        }
        if data.camera_dirty {
            state.scene.camera = data.camera;
            state.invalidate_render_preview_if_active();
            state.bump_scene_revision();
            data.camera_dirty = false;
        }
        if data.hover_dirty {
            let in_sim =
                state.workspace == WorkspaceMode::Sim || state.active_sim_collector.is_some();
            let next_hovered_faces = if in_sim == data.in_sim {
                data.hovered_faces.clone()
            } else if in_sim
                && let (Some(bid), Some(fid)) = (data.hover.body_id, data.hover.face_id)
            {
                collect_coplanar_extremal_faces(&state.scene, bid, fid)
            } else {
                BTreeSet::new()
            };
            if state.scene.hover != data.hover
                || state.scene.selection.hovered_faces != next_hovered_faces
            {
                state.scene.hover = data.hover;
                state.scene.selection.hovered_faces = next_hovered_faces;
                state.bump_scene_revision();
            }
            data.in_sim = in_sim;
            data.hover_dirty = false;
        }
        if data.viewcube_hover_dirty {
            if state.viewcube_hovered != data.viewcube_hovered
                || state.scene.viewcube_hovered != data.viewcube_hovered
            {
                state.viewcube_hovered = data.viewcube_hovered;
                state.scene.viewcube_hovered = data.viewcube_hovered;
                state.bump_scene_revision();
            }
            data.viewcube_hover_dirty = false;
        }
        if data.sketch_dirty {
            if (state.active_sketch.is_none() || data.active_sketch_drag.is_some())
                && data.active_sketch.is_some()
            {
                state.active_sketch = data.active_sketch.clone();
            }
            if let Some(ref drag) = data.active_sketch_drag {
                state.active_sketch_drag = Some(drag.clone());
            }
            state.sketch_hover_point = data.sketch_hover_point;
            state.sketch_scribble_points = data.sketch_scribble_points.clone();
            state.hovered_sketch_constraint = data.hovered_sketch_constraint;
            state.bump_sketch_revision();
            data.sketch_dirty = false;
        }
        let explode_screen = if data.gizmo_dirty {
            let (is_explode, is_fb) = data.active_gizmo_drag.as_ref().map_or((false, false), |d| {
                (
                    d.explode_base_steps.is_some(),
                    d.feature_builder_target.is_some(),
                )
            });
            if let (Some(s_drag), Some(l_drag)) = (
                state.active_gizmo_drag.as_mut(),
                data.active_gizmo_drag.as_ref(),
            ) {
                s_drag.current_delta_mm = l_drag.current_delta_mm;
            }
            if is_fb {
                state.active_gizmo_handles = data.active_gizmo_handles.clone();
            }
            if let (Some(hud), Some(lbl)) = (state.dim_hud.as_mut(), data.gizmo_dim_label.as_ref())
                && let Some(slot) = hud.fields.first_mut()
            {
                slot.1 = lbl.clone();
            }
            data.preview_bodies = None;
            data.gizmo_dirty = false;
            if is_explode {
                data.last_gizmo_screen
            } else {
                None
            }
        } else {
            None
        };
        drop(data);
        if let Some([sx, sy]) = explode_screen {
            state.update_gizmo_drag(sx, sy);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ViewportLiveSlice;
    use crate::state::{StudioState, WorkspaceMode};
    use crate::viewport_bridge::{new_shared_bridge, sync_bridge_live};
    use calibr::sketch::SketchConstraint;
    use calibr::view::{ProjectionMode, StandardView};

    #[test]
    fn sketch_pointer_move_live_updates_hovered_constraint_and_syncs_bridge()
    -> Result<(), crate::error::AppError> {
        let mut state = StudioState::blank();
        state.set_workspace(WorkspaceMode::Sketch);
        state.sketch_start_with_offset(Some("xy"), Some(0.0), None)?;
        state.set_viewport_size(800, 600);
        state.scene.camera.projection = ProjectionMode::Orthographic;
        state.snap_view(StandardView::Top);
        state.active_tool = None;

        let glyph_cid = {
            let (sk, _) = state.active_sketch.as_mut().ok_or_else(|| {
                crate::error::AppError::Render("missing active_sketch".to_owned())
            })?;
            let seg = sk.add_line([0.0, 0.0], [20.0, 0.0], false, false)?;
            sk.add_constraint(SketchConstraint::Horizontal(seg))?
        };
        state.bump_sketch_revision();

        let glyphs = state.sketch_constraint_glyph_hits();
        let (_, g_pos) = glyphs
            .into_iter()
            .find(|(cid, _)| *cid == glyph_cid)
            .ok_or_else(|| {
                crate::error::AppError::Render("missing constraint glyph hit".to_owned())
            })?;

        let bridge = new_shared_bridge(&state);
        let live = ViewportLiveSlice::new(&state);
        assert!(live.is_gizmo_or_sketch_active(true));

        assert!(live.sketch_pointer_move_live(g_pos[0], g_pos[1]));
        assert!(sync_bridge_live(&bridge, &live));
        let hovered_on_bridge = bridge
            .lock()
            .map_err(|e| crate::error::AppError::Render(e.to_string()))?
            .latest
            .hovered_sketch_constraint;
        assert_eq!(hovered_on_bridge, Some(glyph_cid));

        // Repeating move at the same spot does not churn revisions.
        assert!(!live.sketch_pointer_move_live(g_pos[0], g_pos[1]));

        // Moving away clears hovered_sketch_constraint and flushes cleanly to StudioState.
        assert!(live.sketch_pointer_move_live(2.0, 2.0));
        assert!(sync_bridge_live(&bridge, &live));
        let cleared_on_bridge = bridge
            .lock()
            .map_err(|e| crate::error::AppError::Render(e.to_string()))?
            .latest
            .hovered_sketch_constraint;
        assert_eq!(cleared_on_bridge, None);

        // Hover again and flush into StudioState.
        assert!(live.sketch_pointer_move_live(g_pos[0], g_pos[1]));
        live.flush_to_state(&mut state);
        assert_eq!(state.hovered_sketch_constraint, Some(glyph_cid));
        Ok(())
    }
}
