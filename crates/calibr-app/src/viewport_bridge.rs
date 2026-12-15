//! Custom `dioxus-native` 3D CAD viewport bridge supporting zero-readback `wgpu` rendering
//! and headless CPU compositing via `VelloCpuImageRenderer`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use anyrender::{AntiAliasing, Paint, PaintScene, RenderContext, ResourceId, Scene};
use anyrender_vello_gpu::wgpu;
use blitz_dom::node::ComputedStyles;
use cadr::brep::FaceId;
use calibr::model::{BodyId, LifecycleState};
use calibr::sketch::{
    ConflictKind, EntityDofStatus, IconCullConfig, Sketch2d, SketchConstraintId, SketchEntityRef,
    SketchSegmentId, SketchSegmentKind, analyze_sketch,
};
use calibr::view::{
    CadScene, GizmoHandle, GpuOverlayLine3d, HoverState, LiveFrameOverrides, MeasurePrecision,
    MeasureResult, OrbitCamera, OverlayLine3d, OverlayPrimitive, OverlayScene, ProjectionMode,
    RenderConfig, SceneBody, ThemeMode, ThemePalette, WgpuViewportPipeline,
    gizmo_handles_to_overlay_lines, render_scene,
};
use dioxus_native::Widget;
use kurbo::{Affine, Rect};
use numr::runtime::wgpu::{WgpuClient, WgpuError};
use peniko::{Blob, Color, Fill, ImageAlphaType, ImageBrush, ImageData, ImageFormat, ImageSampler};
use wgpu_context::DeviceHandle;

use crate::components::icons::CadIcon;
use crate::state::{
    StudioState, WorkspaceMode, WorldCallout, collect_coplanar_extremal_faces,
    sketch_constraint_glyph_hits_parts, sketch_dim_callout_hits_parts,
};

const DARK_CLEAR_RGBA_U8: [u8; 4] = [17, 20, 25, 255];
const LIGHT_CLEAR_RGBA_U8: [u8; 4] = [243, 245, 248, 255];

static SHARED_NUMR_WGPU_CLIENT: OnceLock<Option<Arc<WgpuClient>>> = OnceLock::new();
static SHARED_RENDER_GPU_DEVICE: OnceLock<Mutex<Option<DeviceHandle>>> = OnceLock::new();

/// Returns the shared `wgpu` [`DeviceHandle`] captured from the live GPU viewport, if available.
#[must_use]
pub fn shared_render_gpu_device() -> Option<DeviceHandle> {
    SHARED_RENDER_GPU_DEVICE
        .get()
        .and_then(|lock| lock.lock().ok().and_then(|guard| guard.clone()))
}

fn store_shared_render_gpu_device(handle: &DeviceHandle) {
    let lock = SHARED_RENDER_GPU_DEVICE.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = lock.lock() {
        *guard = Some(handle.clone());
    }
}

/// Returns the shared `numr` WebGPU client installed on the viewport's `wgpu::Device`,
/// if a GPU viewport context has been acquired and satisfies compute shader limits.
#[must_use]
pub fn shared_numr_wgpu_client() -> Option<Arc<WgpuClient>> {
    SHARED_NUMR_WGPU_CLIENT
        .get()
        .and_then(|opt| opt.as_ref().map(Arc::clone))
}

fn install_shared_numr_wgpu_client(handle: &DeviceHandle) {
    let _ = SHARED_NUMR_WGPU_CLIENT.get_or_init(|| {
        match WgpuClient::install(
            0,
            &handle.adapter,
            handle.device.clone(),
            handle.queue.clone(),
        ) {
            Ok(client) => Some(Arc::new(client)),
            Err(WgpuError::IndexInUse { .. }) => WgpuClient::from_raw_device_queue(
                Arc::new(handle.device.clone()),
                Arc::new(handle.queue.clone()),
                &handle.adapter,
            )
            .ok()
            .map(Arc::new),
            Err(_) => None,
        }
    });
}

/// Immutable frame snapshot synchronized from [`StudioState`] into [`CalibrViewportWidget`].
#[derive(Debug, Clone)]
pub struct ViewportSnapshot {
    /// Reference-counted 3D CAD scene graph, camera, shading mode, section planes, and highlights.
    pub scene: Arc<CadScene>,
    /// Temporary ghost-diff preview bodies overlaid on top of `scene.bodies` during staged AI patch previews.
    pub preview_bodies: BTreeMap<BodyId, SceneBody>,
    /// Pre-populated custom 2D viewport overlay primitives.
    pub overlay: OverlayScene,
    /// Active UI and viewport color theme.
    pub theme: ThemeMode,
    /// `true` when the active workbench is [`WorkspaceMode::Drawing`].
    pub in_drawing_workspace: bool,
    /// `true` when the active workbench is [`WorkspaceMode::Render`].
    pub in_render_workspace: bool,
    /// `true` when the active workbench is [`WorkspaceMode::Sim`] or a Sim collector is active.
    pub in_sim_workspace: bool,
    /// Active progressive path-traced RGBA8 preview `(width, height, rgba_blob)` in Render workspace.
    pub render_frame_rgba: Option<(u32, u32, Blob<u8>)>,
    /// Number of progressive path-traced samples completed in Render workspace.
    pub render_samples_completed: u32,
    /// Document lifecycle state (controls ViewCube visibility in read-only released mode).
    pub lifecycle: LifecycleState,
    /// Optional live `Sketch2d` projected onto the viewport.
    pub active_sketch: Option<(Sketch2d, IconCullConfig)>,
    /// `true` when Sketch mode is awaiting 3D datum-plane selection (`XY`/`XZ`/`YZ`).
    pub pending_sketch_plane_pick: bool,
    /// Signed datum-plane normal offset in millimetres while picking a sketch plane.
    pub sketch_plane_offset_mm: f64,
    /// Active toolbar icon used for live sketch crosshair and rubber-band preview rendering.
    pub active_tool: Option<CadIcon>,
    /// First-click 2D anchor point `[u, v]` for interactive sketch rubber-band preview.
    pub sketch_draw_anchor: Option<[f64; 2]>,
    /// Live 2D cursor hover coordinate `[u, v]` on the active sketch plane.
    pub sketch_hover_point: Option<[f64; 2]>,
    /// Accumulated freehand spline stroke samples `[u, v]` during live drag.
    pub sketch_scribble_points: Vec<[f64; 2]>,
    /// Selected 2D sketch segment IDs for highlight.
    pub selected_sketch_segments: BTreeSet<SketchSegmentId>,
    /// Selected 2D sketch constraint ID for entity highlight.
    pub selected_sketch_constraint: Option<SketchConstraintId>,
    /// Hovered 2D sketch constraint ID for entity highlight.
    pub hovered_sketch_constraint: Option<SketchConstraintId>,
    /// Side count used for interactive Polygon preview.
    pub sketch_polygon_sides: u32,
    /// End radius used for interactive Slot preview.
    pub sketch_slot_radius_mm: f64,
    /// Whether a plane-aligned 2D sketch grid and origin axes should be rendered.
    pub show_sketch_grid: bool,
    /// Optional 3D measurement probes projected onto the viewport.
    pub active_measures: Vec<(MeasureResult, MeasurePrecision)>,
    /// Optional world-space direct-edit triad anchor.
    pub world_triad_anchor: Option<[f64; 3]>,
    /// World-anchored dimension callouts projected at render time.
    pub world_callouts: Vec<WorldCallout>,
    /// World-anchored colored dimension callouts projected at render time.
    pub colored_callouts: Vec<(WorldCallout, [f32; 4])>,
    /// World-space dashed witness line segments.
    pub witness_lines: Vec<([f64; 3], [f64; 3], [f32; 4])>,
    /// Active 3D world-space colored overlay lines (sketch, measure, and FEA load/support arrows).
    pub overlay_3d_lines: Vec<GpuOverlayLine3d>,
    /// Extracted Tet4/Tet10 surface boundary triangle edges rendered while pre-solve FEA mesh is active.
    pub sim_mesh_wireframe_lines: Vec<([f32; 3], [f32; 3])>,
    /// Active pickable 3D direct-manipulation gizmo handles rendered into viewport overlays.
    pub gizmo_handles: Vec<GizmoHandle>,
    /// Monotonic revision counter bumped on every visual change.
    pub scene_revision: u64,
    /// Monotonic revision counter bumped when 2D sketch/overlay geometry changes.
    pub sketch_revision: u64,
}

impl ViewportSnapshot {
    /// Captures a [`ViewportSnapshot`] from `state`.
    #[must_use]
    pub fn from_state(state: &StudioState) -> Self {
        let in_drawing_workspace = state.workspace == WorkspaceMode::Drawing;
        let in_render_workspace = state.workspace == WorkspaceMode::Render;
        let in_sim_workspace =
            state.workspace == WorkspaceMode::Sim || state.active_sim_collector.is_some();
        let render_frame_rgba = if in_render_workspace {
            state
                .render_studio
                .last_frame_rgba
                .as_ref()
                .and_then(|(w, h, bytes)| {
                    let expected = (*w as usize).checked_mul(*h as usize)?.checked_mul(4)?;
                    if *w > 0 && *h > 0 && bytes.len() == expected {
                        Some((*w, *h, Blob::from(bytes.clone())))
                    } else {
                        None
                    }
                })
        } else {
            None
        };
        let mut scene = state.scene.clone();
        scene.theme = state.theme;
        scene.viewcube_hovered = state.viewcube_hovered || state.scene.viewcube_hovered;
        let show_sketch_grid = state.workspace == WorkspaceMode::Sketch
            && scene.show_grid
            && state.active_sketch.is_some();
        if show_sketch_grid {
            scene.show_grid = false;
        }
        let (
            active_sketch,
            active_measures,
            world_triad_anchor,
            world_callouts,
            colored_callouts,
            witness_lines,
            overlay_3d_lines,
            sim_mesh_wireframe_lines,
            gizmo_handles,
        ) = if in_drawing_workspace {
            scene.show_viewcube = false;
            scene.show_triad = false;
            scene.show_grid = false;
            scene.scalar_legend = None;
            scene.overlays.clear();
            scene.overlay_meshes.clear();
            scene.selection.hovered_faces.clear();
            if scene.drawing_sheet.is_none() {
                scene.bodies.clear();
            }
            (
                None,
                Vec::new(),
                None,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        } else {
            scene.drawing_sheet = None;
            if state.lifecycle == LifecycleState::Released && scene.show_viewcube {
                scene.show_viewcube = false;
            }
            if in_sim_workspace
                && let (Some(bid), Some(fid)) = (scene.hover.body_id, scene.hover.face_id)
            {
                scene.selection.hovered_faces = collect_coplanar_extremal_faces(&scene, bid, fid);
            } else {
                scene.selection.hovered_faces.clear();
            }
            if !state.sim_mesh_wireframe_lines.is_empty() {
                let mesh_wire_col = sim_mesh_wire_color(state.theme);
                scene.overlays.reserve(state.sim_mesh_wireframe_lines.len());
                for &(ma, mb) in &state.sim_mesh_wireframe_lines {
                    scene.overlays.push(OverlayLine3d {
                        start: [f64::from(ma[0]), f64::from(ma[1]), f64::from(ma[2])],
                        end: [f64::from(mb[0]), f64::from(mb[1]), f64::from(mb[2])],
                        color: mesh_wire_col,
                    });
                }
            }
            (
                state.active_sketch.clone(),
                state.active_measures.clone(),
                state.world_triad_anchor,
                state.world_callouts.clone(),
                state.colored_callouts.clone(),
                state.witness_lines.clone(),
                state.overlay_3d_lines.clone(),
                state.sim_mesh_wireframe_lines.clone(),
                state.active_gizmo_handles.clone(),
            )
        };
        Self {
            scene: Arc::new(scene),
            preview_bodies: if in_drawing_workspace {
                BTreeMap::new()
            } else {
                state.copilot.preview_ghost_bodies.clone()
            },
            overlay: if in_drawing_workspace {
                OverlayScene::new()
            } else {
                state.overlay.clone()
            },
            theme: state.theme,
            in_drawing_workspace,
            in_render_workspace,
            in_sim_workspace,
            render_frame_rgba,
            render_samples_completed: state.render_studio.samples_completed,
            lifecycle: state.lifecycle,
            active_sketch,
            pending_sketch_plane_pick: if in_drawing_workspace {
                false
            } else {
                state.pending_sketch_plane_pick
            },
            sketch_plane_offset_mm: state.sketch_plane_offset_mm,
            active_tool: if in_drawing_workspace {
                None
            } else {
                state.active_tool
            },
            sketch_draw_anchor: if in_drawing_workspace {
                None
            } else {
                state.sketch_draw_anchor
            },
            sketch_hover_point: if in_drawing_workspace {
                None
            } else {
                state.sketch_hover_point
            },
            sketch_scribble_points: if in_drawing_workspace {
                Vec::new()
            } else {
                state.sketch_scribble_points.clone()
            },
            selected_sketch_segments: if in_drawing_workspace {
                BTreeSet::new()
            } else {
                state.selected_sketch_segments.clone()
            },
            selected_sketch_constraint: if in_drawing_workspace {
                None
            } else {
                state.selected_sketch_constraint
            },
            hovered_sketch_constraint: if in_drawing_workspace {
                None
            } else {
                state.hovered_sketch_constraint
            },
            sketch_polygon_sides: state.sketch_polygon_sides,
            sketch_slot_radius_mm: state.sketch_slot_radius_mm,
            show_sketch_grid,
            active_measures,
            world_triad_anchor,
            world_callouts,
            colored_callouts,
            witness_lines,
            overlay_3d_lines,
            sim_mesh_wireframe_lines,
            gizmo_handles,
            scene_revision: state.scene_revision,
            sketch_revision: state.sketch_revision,
        }
    }
}

/// Sanitizes a HiDPI / UI-zoom scale factor, returning `1.0` for non-finite or non-positive values.
#[inline]
#[must_use]
pub(crate) fn sanitize_scale(scale: f64) -> f64 {
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}

/// Converts physical framebuffer pixel dimensions `(width, height)` into CSS logical dimensions
/// using `scale`, clamping non-zero dimensions to at least `1`.
#[inline]
#[must_use]
pub(crate) fn physical_to_logical_size(width: u32, height: u32, scale: f64) -> (u32, u32) {
    if width == 0 || height == 0 {
        return (0, 0);
    }
    let s = sanitize_scale(scale);
    let lw = (f64::from(width) / s).round().max(1.0) as u32;
    let lh = (f64::from(height) / s).round().max(1.0) as u32;
    (lw, lh)
}

pub(crate) fn snapshot_studio_state(state: &StudioState) -> Arc<StudioState> {
    let mut snap = state.clone();
    #[cfg(not(target_arch = "wasm32"))]
    {
        snap.axp_host = None;
        snap.viewport_bridge = None;
        snap.live_controller = None;
    }
    Arc::new(snap)
}

/// On-demand UI-thread callback capturing a fresh [`StudioState`] snapshot for `"studio"` mode.
pub(crate) type StudioSnapshotProvider =
    Arc<dyn Fn() -> Result<Arc<StudioState>, String> + Send + Sync>;

/// Owned lightweight live orbit, hover, gizmo, and preview overrides applied at render time
/// without mutating or cloning `Arc<CadScene>` or `ViewportSnapshot`.
#[derive(Debug, Clone, Default)]
pub(crate) struct LiveOverridesOwned {
    /// Live camera override during off-VDOM orbit, pan, or zoom.
    pub camera: Option<OrbitCamera>,
    /// Live hover state override during pointer movement.
    pub hover: Option<HoverState>,
    /// Coplanar hovered faces override in Simulation workspace.
    pub hovered_faces: Option<BTreeSet<(BodyId, FaceId)>>,
    /// Staged preview body meshes during interactive gizmo drag.
    pub preview_bodies: Option<BTreeMap<BodyId, SceneBody>>,
    /// Live 3D gizmo handles updated during interactive drag.
    pub gizmo_handles: Option<Vec<GizmoHandle>>,
    /// Live ViewCube hover highlight flag updated off-VDOM.
    pub viewcube_hovered: Option<bool>,
    /// Monotonic revision counter matching `ViewportLiveSlice::revision()`.
    pub live_revision: u64,
    /// Monotonic revision bumped only when `active_sketch` changes during live drag.
    pub sketch_live_revision: u64,
    /// Monotonic revision bumped when live 2D sketch preview cursor/scribble state changes.
    pub sketch_preview_live_revision: u64,
    /// Monotonic revision bumped only when live `gizmo_handles` change.
    pub gizmo_live_revision: u64,
}

impl LiveOverridesOwned {
    /// Returns `true` when any scene override is active.
    #[must_use]
    pub(crate) fn has_scene_overrides(&self) -> bool {
        self.camera.is_some()
            || self.hover.is_some()
            || self.hovered_faces.is_some()
            || self.preview_bodies.is_some()
            || self.viewcube_hovered.is_some()
    }

    /// Borrows this owned override set as a zero-copy [`LiveFrameOverrides`] for GPU rendering.
    #[must_use]
    pub(crate) fn as_frame_overrides(&self) -> LiveFrameOverrides<'_> {
        LiveFrameOverrides {
            camera: self.camera.as_ref(),
            hover: self.hover,
            hovered_faces: self.hovered_faces.as_ref(),
            preview_bodies: self.preview_bodies.as_ref(),
            viewcube_hovered: self.viewcube_hovered,
        }
    }

    /// Returns the effective camera (`self.camera` when overridden, otherwise `base`).
    #[must_use]
    pub(crate) fn effective_camera<'a>(&'a self, base: &'a OrbitCamera) -> &'a OrbitCamera {
        self.camera.as_ref().unwrap_or(base)
    }

    /// Returns the effective gizmo handle slice (`self.gizmo_handles` when overridden, otherwise `base`).
    #[must_use]
    pub(crate) fn effective_gizmo_handles<'a>(
        &'a self,
        base: &'a [GizmoHandle],
    ) -> &'a [GizmoHandle] {
        self.gizmo_handles.as_deref().unwrap_or(base)
    }

    /// Applies any active overrides onto a cloned [`CadScene`] for CPU fallback rendering.
    #[must_use]
    pub(crate) fn apply_to_scene(&self, base: &CadScene) -> CadScene {
        let mut scene = base.clone();
        if let Some(cam) = self.camera {
            scene.camera = cam;
        }
        if let Some(hover) = self.hover {
            scene.hover = hover;
        }
        if let Some(ref hovered_faces) = self.hovered_faces {
            scene.selection.hovered_faces = hovered_faces.clone();
        }
        if let Some(ref preview_bodies) = self.preview_bodies {
            for (bid, body) in preview_bodies {
                scene.bodies.insert(*bid, body.clone());
            }
        }
        if let Some(hovered) = self.viewcube_hovered {
            scene.viewcube_hovered = hovered;
        }
        scene
    }
}

/// Thread-safe shared state between Dioxus reactive components and [`CalibrViewportWidget`].
pub struct ViewportBridgeState {
    /// Latest synchronized [`ViewportSnapshot`] stored behind `Arc` to eliminate per-frame clones.
    pub latest: Arc<ViewportSnapshot>,
    /// Lightweight live orbit, hover, and preview overrides applied without cloning `CadScene`.
    pub(crate) live_overrides: Arc<LiveOverridesOwned>,
    /// Fallback [`StudioState`] snapshot used when no live UI-thread snapshot provider is attached.
    pub studio_state: Option<Arc<StudioState>>,
    /// On-demand UI-thread [`StudioState`] snapshot provider for `"studio"` mode capture.
    pub(crate) studio_snapshot_provider: Option<StudioSnapshotProvider>,
    /// Live shared `wgpu` device handle captured during GPU viewport rendering, if available.
    pub gpu_device: Option<DeviceHandle>,
    /// Last painted CSS logical dimensions `(width, height)` matching DOM pointer coordinates.
    pub last_size: (u32, u32),
    /// Last painted physical framebuffer dimensions `(width, height)` of the viewport widget.
    pub(crate) last_phys_size: (u32, u32),
    /// Active HiDPI / UI-zoom scale factor reported by Blitz layout.
    pub last_scale: f64,
    /// CPU rasterization supersample factor (`1` during motion, `2` for crisp stills).
    pub cpu_supersample: u32,
    /// Optional solid RGBA8 fill override used during black-vs-white DOM overlay extraction.
    pub(crate) solid_bg_override: Option<[u8; 4]>,
    /// Whether a redraw is pending for the next paint cycle.
    pub dirty: bool,
    /// Real measured duration of the most recent viewport render in milliseconds.
    pub last_render_ms: Option<f64>,
}

impl std::fmt::Debug for ViewportBridgeState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ViewportBridgeState")
            .field("scene_revision", &self.latest.scene_revision)
            .field("sketch_revision", &self.latest.sketch_revision)
            .field("live_revision", &self.live_overrides.live_revision)
            .field("has_studio_state", &self.studio_state.is_some())
            .field(
                "has_snapshot_provider",
                &self.studio_snapshot_provider.is_some(),
            )
            .field("has_gpu_device", &self.gpu_device.is_some())
            .field("last_size", &self.last_size)
            .field("last_scale", &self.last_scale)
            .field("cpu_supersample", &self.cpu_supersample)
            .field("dirty", &self.dirty)
            .field("last_render_ms", &self.last_render_ms)
            .finish()
    }
}

/// Shared handle to [`ViewportBridgeState`].
pub type SharedViewportBridge = Arc<Mutex<ViewportBridgeState>>;

/// Creates a [`SharedViewportBridge`] initialized from `state`.
#[must_use]
pub fn new_shared_bridge(state: &StudioState) -> SharedViewportBridge {
    Arc::new(Mutex::new(ViewportBridgeState {
        latest: Arc::new(ViewportSnapshot::from_state(state)),
        live_overrides: Arc::new(LiveOverridesOwned::default()),
        studio_state: Some(snapshot_studio_state(state)),
        studio_snapshot_provider: None,
        gpu_device: None,
        last_size: state.viewport_size,
        last_phys_size: (0, 0),
        last_scale: 1.0,
        cpu_supersample: 2,
        solid_bg_override: None,
        dirty: true,
        last_render_ms: state.last_render_ms,
    }))
}

/// Synchronizes `bridge` with the latest [`ViewportSnapshot`] from `state`.
pub fn sync_bridge(bridge: &SharedViewportBridge, state: &StudioState) {
    #[cfg(not(target_arch = "wasm32"))]
    let mut updated = false;
    if let Ok(mut guard) = bridge.lock()
        && (guard.latest.scene_revision != state.scene_revision
            || guard.latest.sketch_revision != state.sketch_revision
            || guard.latest.theme != state.theme
            || guard.latest.scene.viewcube_hovered
                != (state.viewcube_hovered || state.scene.viewcube_hovered)
            || guard.latest.lifecycle != state.lifecycle
            || guard.latest.in_drawing_workspace != (state.workspace == WorkspaceMode::Drawing)
            || guard.latest.in_render_workspace != (state.workspace == WorkspaceMode::Render)
            || guard.latest.in_sim_workspace
                != (state.workspace == WorkspaceMode::Sim || state.active_sim_collector.is_some())
            || guard.latest.render_frame_rgba.is_some()
                != (state.workspace == WorkspaceMode::Render
                    && state.render_studio.last_frame_rgba.is_some())
            || guard.latest.render_samples_completed != state.render_studio.samples_completed
            || guard.latest.pending_sketch_plane_pick != state.pending_sketch_plane_pick
            || (guard.latest.sketch_plane_offset_mm - state.sketch_plane_offset_mm).abs() > 1e-6)
    {
        guard.latest = Arc::new(ViewportSnapshot::from_state(state));
        guard.live_overrides = Arc::new(LiveOverridesOwned::default());
        guard.dirty = true;
        #[cfg(not(target_arch = "wasm32"))]
        {
            updated = true;
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    if updated {
        let view = state.build_axp_active_view_snapshot();
        let body_count = state.bodies.len().max(state.scene.bodies.len());
        state.publish_activity(
            calibr_axp::ActorKind::ExternalController,
            calibr_axp::ActivityPhase::ViewportUpdated {
                view_label: view.view_label,
                entity_count: body_count,
            },
            None,
        );
        state.sync_automation();
    }
}

/// Applies off-VDOM live camera, hover, sketch, and gizmo overrides from `live` onto `bridge`
/// without reading or writing reactive `Signal<StudioState>`.
pub fn sync_bridge_live(
    bridge: &SharedViewportBridge,
    live: &crate::state::ViewportLiveSlice,
) -> bool {
    let Some(delta) = live.snapshot_delta_for_bridge() else {
        return false;
    };
    let Ok(mut guard) = bridge.lock() else {
        return false;
    };
    if guard.live_overrides.live_revision == delta.live_revision {
        return false;
    }
    let next_hovered_faces = delta.hover.map(|hover| {
        if !guard.latest.in_drawing_workspace
            && guard.latest.in_sim_workspace
            && let (Some(bid), Some(fid)) = (hover.body_id, hover.face_id)
        {
            collect_coplanar_extremal_faces(guard.latest.scene.as_ref(), bid, fid)
        } else {
            BTreeSet::new()
        }
    });
    let active_sketch_changed = delta
        .sketch_override
        .as_ref()
        .is_some_and(|sk| sk.active_sketch.as_ref() != guard.latest.active_sketch.as_ref());
    let should_clear_render_frame =
        delta.camera.is_some() && guard.latest.render_frame_rgba.is_some();
    let current_gizmo_slice = guard
        .live_overrides
        .gizmo_handles
        .as_deref()
        .unwrap_or(&guard.latest.gizmo_handles);
    let gizmo_handles_changed = delta
        .gizmo_handles
        .as_deref()
        .is_some_and(|handles| handles != current_gizmo_slice);
    {
        let live_ov = Arc::make_mut(&mut guard.live_overrides);
        live_ov.live_revision = delta.live_revision;
        if let Some(cam) = delta.camera {
            live_ov.camera = Some(cam);
        }
        if let Some(hover) = delta.hover {
            live_ov.hover = Some(hover);
            live_ov.hovered_faces = next_hovered_faces;
        }
        if let Some(preview_bodies) = delta.preview_bodies {
            live_ov.preview_bodies = Some(preview_bodies);
        }
        if let Some(hovered) = delta.viewcube_hovered {
            live_ov.viewcube_hovered = Some(hovered);
        }
        if gizmo_handles_changed {
            live_ov.gizmo_handles = delta.gizmo_handles;
            live_ov.gizmo_live_revision = live_ov.gizmo_live_revision.saturating_add(1);
        }
        if active_sketch_changed {
            live_ov.sketch_live_revision = live_ov.sketch_live_revision.saturating_add(1);
        }
        if delta.sketch_override.is_some() {
            live_ov.sketch_preview_live_revision =
                live_ov.sketch_preview_live_revision.saturating_add(1);
        }
    }
    if should_clear_render_frame {
        Arc::make_mut(&mut guard.latest).render_frame_rgba = None;
    }
    if let Some(sk) = delta.sketch_override {
        let snap = Arc::make_mut(&mut guard.latest);
        if let Some(active) = sk.active_sketch {
            snap.active_sketch = Some(active);
        }
        snap.sketch_hover_point = sk.sketch_hover_point;
        snap.sketch_scribble_points = sk.sketch_scribble_points;
        if !snap.in_drawing_workspace {
            snap.hovered_sketch_constraint = sk.hovered_sketch_constraint;
        }
    }
    guard.dirty = true;
    true
}

/// Reads the last painted viewport dimensions `(width, height)` from `bridge`.
#[must_use]
pub fn bridge_size(bridge: &SharedViewportBridge) -> Option<(u32, u32)> {
    bridge.lock().ok().map(|guard| guard.last_size)
}

/// Reads the last painted HiDPI / UI-zoom scale factor from `bridge`.
#[must_use]
pub fn bridge_scale(bridge: &SharedViewportBridge) -> Option<f64> {
    bridge.lock().ok().map(|guard| guard.last_scale)
}

/// Reads the last measured viewport render time in milliseconds from `bridge`.
#[must_use]
pub fn bridge_render_ms(bridge: &SharedViewportBridge) -> Option<f64> {
    bridge.lock().ok().and_then(|guard| guard.last_render_ms)
}

/// Builds the combined screen-space [`OverlayScene`] for `snap` at `vp_w x vp_h` with `dpi_scale`.
///
/// Pass `include_sketch_preview = true` for CPU paths and `false` for `wgpu` paths that render
/// sketch preview lines via [`build_overlay_3d_lines`].
pub(crate) fn build_overlay_scene(
    snap: &ViewportSnapshot,
    vp_w: u32,
    vp_h: u32,
    dpi_scale: f32,
    include_sketch_preview: bool,
) -> OverlayScene {
    build_overlay_scene_with_camera(
        snap,
        &snap.scene.camera,
        &snap.gizmo_handles,
        vp_w,
        vp_h,
        dpi_scale,
        include_sketch_preview,
    )
}

fn build_overlay_scene_with_camera(
    snap: &ViewportSnapshot,
    cam: &OrbitCamera,
    gizmo_handles: &[GizmoHandle],
    vp_w: u32,
    vp_h: u32,
    dpi_scale: f32,
    include_sketch_preview: bool,
) -> OverlayScene {
    if snap.in_drawing_workspace || snap.scene.drawing_sheet.is_some() {
        return OverlayScene::new();
    }
    let scale = sanitize_scale(f64::from(dpi_scale)) as f32;
    let scale_strokes = (scale - 1.0).abs() > 1e-4;
    let scale_prim = |prim: &mut OverlayPrimitive| match prim {
        OverlayPrimitive::Circle { radius, width, .. } => {
            *radius *= scale;
            *width *= scale;
        }
        OverlayPrimitive::Line { width, .. } | OverlayPrimitive::Polyline { width, .. } => {
            *width *= scale;
        }
        _ => {}
    };
    let mut combined = OverlayScene::new();

    if snap.show_sketch_grid {
        let aspect = if vp_h > 0 {
            f64::from(vp_w) / f64::from(vp_h)
        } else {
            16.0 / 9.0
        };
        for (g_line, base_width) in build_sketch_plane_grid_lines_with_camera(snap, cam, aspect) {
            if let (Some(pa), Some(pb)) = (
                cam.project_point(g_line.start, vp_w, vp_h),
                cam.project_point(g_line.end, vp_w, vp_h),
            ) {
                combined.push(OverlayPrimitive::Line {
                    start: [pa[0], pa[1]],
                    end: [pb[0], pb[1]],
                    color: g_line.color,
                    width: base_width * scale,
                    dashed: false,
                });
            }
        }
        if let Some((ref sketch, _)) = snap.active_sketch
            && let Some(op) = cam.project_point(sketch.plane.origin, vp_w, vp_h)
        {
            let palette = ThemePalette::for_mode(snap.theme);
            combined.push(OverlayPrimitive::Circle {
                center: [op[0], op[1]],
                radius: 4.0 * scale,
                color: [
                    palette.accent_teal[0],
                    palette.accent_teal[1],
                    palette.accent_teal[2],
                    0.85,
                ],
                width: 1.4 * scale,
                filled: false,
            });
        }
    }

    if let Some((sketch, icon_cfg)) = &snap.active_sketch
        && let Ok(sk_ov) =
            OverlayScene::from_sketch(sketch, cam, vp_w, vp_h, snap.theme, 1e-9, icon_cfg)
    {
        let before = combined.primitives.len();
        combined.primitives.extend(sk_ov.primitives);
        if scale_strokes {
            for prim in combined.primitives.iter_mut().skip(before) {
                scale_prim(prim);
            }
        }
        let palette = ThemePalette::for_mode(snap.theme);
        for (cid_opt, hl_color) in [
            (snap.hovered_sketch_constraint, palette.hover),
            (snap.selected_sketch_constraint, palette.select),
        ] {
            if let Some(cid) = cid_opt {
                if let Some((_, pos)) =
                    sketch_constraint_glyph_hits_parts(sketch, icon_cfg, cam, (vp_w, vp_h))
                        .into_iter()
                        .find(|(id, _)| *id == cid)
                {
                    combined.push(OverlayPrimitive::Circle {
                        center: [pos[0] as f32, pos[1] as f32],
                        radius: 11.0 * scale,
                        color: hl_color,
                        width: 1.8 * scale,
                        filled: false,
                    });
                } else if let Some((_, [x0, y0, x1, y1], _)) =
                    sketch_dim_callout_hits_parts(sketch, cam, (vp_w, vp_h))
                        .into_iter()
                        .find(|(id, _, _)| *id == cid)
                {
                    let (rx0, ry0, rx1, ry1) = (x0 as f32, y0 as f32, x1 as f32, y1 as f32);
                    combined.push(OverlayPrimitive::Polyline {
                        points: vec![[rx0, ry0], [rx1, ry0], [rx1, ry1], [rx0, ry1]],
                        closed: true,
                        color: hl_color,
                        width: 1.5 * scale,
                        dashed: false,
                    });
                }
            }
        }
    }

    for &(res, prec) in &snap.active_measures {
        let before = combined.primitives.len();
        combined.push_measure_callout(&res, prec, cam, vp_w, vp_h, snap.theme);
        for prim in combined.primitives.iter_mut().skip(before) {
            if res.center_distance_mm.is_some()
                && let OverlayPrimitive::DimensionCallout { label, .. } = prim
            {
                *label = format!("Min Gap: {label}");
            }
            if scale_strokes {
                scale_prim(prim);
            }
        }
    }

    if let Some(anchor) = snap.world_triad_anchor
        && let Some(px) = cam.project_point(anchor, vp_w, vp_h)
    {
        combined.push_triad(cam, [px[0], px[1]], 44.0 * scale);
    }

    for (wa, wb, col) in &snap.witness_lines {
        if let (Some(pa), Some(pb)) = (
            cam.project_point(*wa, vp_w, vp_h),
            cam.project_point(*wb, vp_w, vp_h),
        ) {
            combined.push(OverlayPrimitive::Line {
                start: [pa[0], pa[1]],
                end: [pb[0], pb[1]],
                color: *col,
                width: 1.0 * scale,
                dashed: true,
            });
        }
    }

    for g_line in gizmo_handles_to_overlay_lines(gizmo_handles) {
        if let (Some(pa), Some(pb)) = (
            cam.project_point(g_line.start, vp_w, vp_h),
            cam.project_point(g_line.end, vp_w, vp_h),
        ) {
            combined.push(OverlayPrimitive::Line {
                start: [pa[0], pa[1]],
                end: [pb[0], pb[1]],
                color: g_line.color,
                width: 2.0 * scale,
                dashed: false,
            });
        }
    }

    for o_line in &snap.overlay_3d_lines {
        if let (Some(pa), Some(pb)) = (
            cam.project_point(o_line.start, vp_w, vp_h),
            cam.project_point(o_line.end, vp_w, vp_h),
        ) {
            combined.push(OverlayPrimitive::Line {
                start: [pa[0], pa[1]],
                end: [pb[0], pb[1]],
                color: o_line.color,
                width: 1.8 * scale,
                dashed: false,
            });
        }
    }

    if include_sketch_preview {
        for p_line in build_sketch_preview_3d_lines_with_camera(snap, cam) {
            if let (Some(pa), Some(pb)) = (
                cam.project_point(p_line.start, vp_w, vp_h),
                cam.project_point(p_line.end, vp_w, vp_h),
            ) {
                combined.push(OverlayPrimitive::Line {
                    start: [pa[0], pa[1]],
                    end: [pb[0], pb[1]],
                    color: p_line.color,
                    width: 1.8 * scale,
                    dashed: false,
                });
            }
        }
    }

    let callout_col = match snap.theme {
        ThemeMode::Light => [15.0 / 255.0, 23.0 / 255.0, 42.0 / 255.0, 1.0],
        ThemeMode::Dark => [248.0 / 255.0, 250.0 / 255.0, 252.0 / 255.0, 1.0],
    };
    for (wa, wb, wt, label) in &snap.world_callouts {
        if let (Some(pa), Some(pb), Some(pt)) = (
            cam.project_point(*wa, vp_w, vp_h),
            cam.project_point(*wb, vp_w, vp_h),
            cam.project_point(*wt, vp_w, vp_h),
        ) {
            combined.push(OverlayPrimitive::DimensionCallout {
                anchor_a: [pa[0], pa[1]],
                anchor_b: [pb[0], pb[1]],
                text_pos: [pt[0], pt[1]],
                label: label.clone(),
                color: callout_col,
            });
        }
    }

    for ((wa, wb, wt, label), col) in &snap.colored_callouts {
        if let (Some(pa), Some(pb), Some(pt)) = (
            cam.project_point(*wa, vp_w, vp_h),
            cam.project_point(*wb, vp_w, vp_h),
            cam.project_point(*wt, vp_w, vp_h),
        ) {
            combined.push(OverlayPrimitive::DimensionCallout {
                anchor_a: [pa[0], pa[1]],
                anchor_b: [pb[0], pb[1]],
                text_pos: [pt[0], pt[1]],
                label: label.clone(),
                color: *col,
            });
        }
    }

    if snap.pending_sketch_plane_pick {
        for spec in datum_plane_specs(snap) {
            let mut projected = Vec::with_capacity(4);
            for corner in spec.corners {
                if let Some(p) = cam.project_point(corner, vp_w, vp_h) {
                    projected.push([p[0], p[1]]);
                }
            }
            if projected.len() == 4 {
                combined.push(OverlayPrimitive::PolygonFill {
                    outer: projected.clone(),
                    holes: Vec::new(),
                    color: spec.fill_color,
                });
                combined.push(OverlayPrimitive::Polyline {
                    points: projected,
                    closed: true,
                    color: spec.edge_color,
                    width: 1.5 * scale,
                    dashed: false,
                });
            }
            if let Some(lbl_pt) = cam.project_point(spec.label_pos, vp_w, vp_h) {
                combined.push(OverlayPrimitive::DimensionCallout {
                    anchor_a: [lbl_pt[0], lbl_pt[1]],
                    anchor_b: [lbl_pt[0], lbl_pt[1]],
                    text_pos: [lbl_pt[0], lbl_pt[1]],
                    label: spec.label.to_owned(),
                    color: spec.edge_color,
                });
            }
        }
    }

    combined.primitives.extend(snap.overlay.primitives.clone());
    combined
}

struct DatumPlaneSpec {
    label: &'static str,
    corners: [[f64; 3]; 4],
    label_pos: [f64; 3],
    edge_color: [f32; 4],
    fill_color: [f32; 4],
}

fn datum_plane_specs(snap: &ViewportSnapshot) -> [DatumPlaneSpec; 3] {
    let s = StudioState::datum_plane_extent_for_scene(&snap.scene);
    let off = if snap.sketch_plane_offset_mm.is_finite() {
        snap.sketch_plane_offset_mm
    } else {
        0.0
    };
    let has_bodies = !snap.scene.bodies.is_empty();
    let edge_alpha = if has_bodies { 0.50 } else { 0.92 };
    let fill_alpha = if has_bodies { 0.06 } else { 0.14 };
    let (xy_col, xz_col, yz_col) = match snap.theme {
        ThemeMode::Light => (
            [0.10, 0.42, 0.88, edge_alpha],
            [0.06, 0.58, 0.32, edge_alpha],
            [0.80, 0.16, 0.16, edge_alpha],
        ),
        ThemeMode::Dark => (
            [0.32, 0.64, 1.0, edge_alpha],
            [0.24, 0.84, 0.50, edge_alpha],
            [0.96, 0.36, 0.36, edge_alpha],
        ),
    };
    [
        DatumPlaneSpec {
            label: "XY",
            corners: [[0.0, 0.0, off], [s, 0.0, off], [s, s, off], [0.0, s, off]],
            label_pos: [s * 0.72, s * 0.72, off],
            edge_color: xy_col,
            fill_color: [xy_col[0], xy_col[1], xy_col[2], fill_alpha],
        },
        DatumPlaneSpec {
            label: "XZ",
            corners: [[0.0, off, 0.0], [s, off, 0.0], [s, off, s], [0.0, off, s]],
            label_pos: [s * 0.72, off, s * 0.25],
            edge_color: xz_col,
            fill_color: [xz_col[0], xz_col[1], xz_col[2], fill_alpha],
        },
        DatumPlaneSpec {
            label: "YZ",
            corners: [[off, 0.0, 0.0], [off, s, 0.0], [off, s, s], [off, 0.0, s]],
            label_pos: [off, s * 0.25, s * 0.72],
            edge_color: yz_col,
            fill_color: [yz_col[0], yz_col[1], yz_col[2], fill_alpha],
        },
    ]
}

/// Appends `steps` chorded 3D line segments approximating a circular arc on `plane`.
#[allow(clippy::too_many_arguments)]
fn push_sketch_arc_3d_lines(
    lines: &mut Vec<GpuOverlayLine3d>,
    plane: &calibr::sketch::SketchPlane,
    center: [f64; 2],
    radius: f64,
    start_angle: f64,
    sweep: f64,
    steps: usize,
    color: [f32; 4],
) {
    for i in 0..steps {
        let t0 = start_angle + sweep * (i as f64) / (steps as f64);
        let t1 = start_angle + sweep * ((i + 1) as f64) / (steps as f64);
        let p0 = [center[0] + radius * t0.cos(), center[1] + radius * t0.sin()];
        let p1 = [center[0] + radius * t1.cos(), center[1] + radius * t1.sin()];
        lines.push(GpuOverlayLine3d {
            start: plane.lift_point(p0),
            end: plane.lift_point(p1),
            color,
        });
    }
}

fn push_sketch_polyline_3d_lines(
    lines: &mut Vec<GpuOverlayLine3d>,
    plane: &calibr::sketch::SketchPlane,
    pts: &[[f64; 2]],
    closed: bool,
    dashed: bool,
    color: [f32; 4],
) {
    if pts.len() < 2 {
        return;
    }
    let edge_count = if closed { pts.len() } else { pts.len() - 1 };
    if !dashed {
        for i in 0..edge_count {
            let a = pts[i];
            let b = pts[(i + 1) % pts.len()];
            lines.push(GpuOverlayLine3d {
                start: plane.lift_point(a),
                end: plane.lift_point(b),
                color,
            });
        }
        return;
    }
    const DASH_LEN: f64 = 1.6;
    const GAP_LEN: f64 = 1.0;
    const PERIOD: f64 = DASH_LEN + GAP_LEN;
    let mut accum = 0.0_f64;
    for i in 0..edge_count {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let seg_len = dx.hypot(dy);
        if seg_len <= 1e-9 {
            continue;
        }
        let mut s = 0.0_f64;
        while s < seg_len - 1e-9 {
            let phase = (accum + s).rem_euclid(PERIOD);
            if phase < DASH_LEN {
                let take = (DASH_LEN - phase).min(seg_len - s);
                let t0 = s / seg_len;
                let t1 = (s + take) / seg_len;
                let p0 = [a[0] + t0 * dx, a[1] + t0 * dy];
                let p1 = [a[0] + t1 * dx, a[1] + t1 * dy];
                lines.push(GpuOverlayLine3d {
                    start: plane.lift_point(p0),
                    end: plane.lift_point(p1),
                    color,
                });
                s += take;
            } else {
                let skip = (PERIOD - phase).min(seg_len - s);
                s += skip.max(1e-6);
            }
        }
        accum += seg_len;
    }
}

/// Builds 3D world-space sketch tool hover crosshair and rubber-band preview line segments.
#[cfg(test)]
pub(crate) fn build_sketch_preview_3d_lines(snap: &ViewportSnapshot) -> Vec<GpuOverlayLine3d> {
    build_sketch_preview_3d_lines_with_camera(snap, &snap.scene.camera)
}

fn build_sketch_preview_3d_lines_with_camera(
    snap: &ViewportSnapshot,
    cam: &OrbitCamera,
) -> Vec<GpuOverlayLine3d> {
    let mut lines = Vec::new();
    let Some((ref sketch, _)) = snap.active_sketch else {
        return lines;
    };
    let Some(tool) = snap.active_tool else {
        return lines;
    };
    if !matches!(
        tool,
        CadIcon::Line
            | CadIcon::Rectangle
            | CadIcon::Circle
            | CadIcon::Arc
            | CadIcon::Spline
            | CadIcon::Slot
            | CadIcon::Polygon
            | CadIcon::Ellipse
    ) {
        return lines;
    }

    if let Some(hover) = snap.sketch_hover_point {
        let dx = cam.eye[0] - cam.target[0];
        let dy = cam.eye[1] - cam.target[1];
        let dz = cam.eye[2] - cam.target[2];
        let cam_dist = (dx * dx + dy * dy + dz * dz).sqrt();
        let arm = (cam_dist * 0.015).clamp(1.2, 6.0);
        let cross_col = match snap.theme {
            ThemeMode::Light => [3.0 / 255.0, 105.0 / 255.0, 161.0 / 255.0, 0.92],
            ThemeMode::Dark => [0.65, 0.88, 1.0, 0.85],
        };
        lines.push(GpuOverlayLine3d {
            start: sketch.plane.lift_point([hover[0] - arm, hover[1]]),
            end: sketch.plane.lift_point([hover[0] + arm, hover[1]]),
            color: cross_col,
        });
        lines.push(GpuOverlayLine3d {
            start: sketch.plane.lift_point([hover[0], hover[1] - arm]),
            end: sketch.plane.lift_point([hover[0], hover[1] + arm]),
            color: cross_col,
        });
    }

    let preview_col = match snap.theme {
        ThemeMode::Light => [180.0 / 255.0, 83.0 / 255.0, 9.0 / 255.0, 1.0],
        ThemeMode::Dark => [1.0, 0.62, 0.18, 1.0],
    };
    if tool == CadIcon::Spline {
        for pair in snap.sketch_scribble_points.windows(2) {
            lines.push(GpuOverlayLine3d {
                start: sketch.plane.lift_point(pair[0]),
                end: sketch.plane.lift_point(pair[1]),
                color: preview_col,
            });
        }
    } else if let (Some(anchor), Some(hover)) = (snap.sketch_draw_anchor, snap.sketch_hover_point) {
        match tool {
            CadIcon::Line => {
                lines.push(GpuOverlayLine3d {
                    start: sketch.plane.lift_point(anchor),
                    end: sketch.plane.lift_point(hover),
                    color: preview_col,
                });
            }
            CadIcon::Rectangle => {
                let p0 = anchor;
                let p1 = [hover[0], anchor[1]];
                let p2 = hover;
                let p3 = [anchor[0], hover[1]];
                for (a, b) in [(p0, p1), (p1, p2), (p2, p3), (p3, p0)] {
                    lines.push(GpuOverlayLine3d {
                        start: sketch.plane.lift_point(a),
                        end: sketch.plane.lift_point(b),
                        color: preview_col,
                    });
                }
            }
            CadIcon::Circle => {
                let radius = (hover[0] - anchor[0]).hypot(hover[1] - anchor[1]);
                if radius > 1e-6 {
                    push_sketch_arc_3d_lines(
                        &mut lines,
                        &sketch.plane,
                        anchor,
                        radius,
                        0.0,
                        std::f64::consts::TAU,
                        32,
                        preview_col,
                    );
                    lines.push(GpuOverlayLine3d {
                        start: sketch.plane.lift_point(anchor),
                        end: sketch.plane.lift_point(hover),
                        color: preview_col,
                    });
                }
            }
            CadIcon::Arc => {
                let dx = hover[0] - anchor[0];
                let dy = hover[1] - anchor[1];
                let radius = dx.hypot(dy);
                if radius > 1e-6 {
                    push_sketch_arc_3d_lines(
                        &mut lines,
                        &sketch.plane,
                        anchor,
                        radius,
                        dy.atan2(dx),
                        std::f64::consts::FRAC_PI_2,
                        16,
                        preview_col,
                    );
                }
            }
            CadIcon::Slot => {
                let r = snap.sketch_slot_radius_mm.max(0.5);
                if let Ok((pts, closed)) = (SketchSegmentKind::Slot {
                    center_a: anchor,
                    center_b: hover,
                    radius: r,
                })
                .sample_polyline(24)
                {
                    push_sketch_polyline_3d_lines(
                        &mut lines,
                        &sketch.plane,
                        &pts,
                        closed,
                        false,
                        preview_col,
                    );
                }
            }
            CadIcon::Polygon => {
                let dx = hover[0] - anchor[0];
                let dy = hover[1] - anchor[1];
                let radius = dx.hypot(dy);
                if radius > 1e-6 {
                    let kind = SketchSegmentKind::Polygon {
                        center: anchor,
                        radius,
                        sides: snap.sketch_polygon_sides.max(3),
                        rotation: dy.atan2(dx),
                    };
                    if let Ok((pts, closed)) = kind.sample_polyline(16) {
                        push_sketch_polyline_3d_lines(
                            &mut lines,
                            &sketch.plane,
                            &pts,
                            closed,
                            false,
                            preview_col,
                        );
                    }
                }
            }
            CadIcon::Ellipse => {
                let radius = (hover[0] - anchor[0]).hypot(hover[1] - anchor[1]);
                if radius > 1e-6 {
                    let kind = SketchSegmentKind::Ellipse {
                        center: anchor,
                        major_end: hover,
                        minor_radius: (radius * 0.5).max(0.5),
                    };
                    if let Ok((pts, closed)) = kind.sample_polyline(32) {
                        push_sketch_polyline_3d_lines(
                            &mut lines,
                            &sketch.plane,
                            &pts,
                            closed,
                            false,
                            preview_col,
                        );
                    }
                }
            }
            _ => {}
        }
    }

    lines
}

#[inline]
const fn sim_mesh_wire_color(theme: ThemeMode) -> [f32; 4] {
    match theme {
        ThemeMode::Light => [0.10, 0.30, 0.56, 0.58],
        ThemeMode::Dark => [0.55, 0.78, 0.96, 0.50],
    }
}

fn sketch_axis_color(axis: [f64; 3]) -> [f32; 4] {
    let ax = axis[0].abs() as f32;
    let ay = axis[1].abs() as f32;
    let az = axis[2].abs() as f32;
    let norm = (ax + ay + az).max(1e-6);
    let (wx, wy, wz) = (ax / norm, ay / norm, az / norm);
    [
        0.86 * wx + 0.16 * wy + 0.22 * wz,
        0.24 * wx + 0.68 * wy + 0.48 * wz,
        0.24 * wx + 0.34 * wy + 0.90 * wz,
        0.65,
    ]
}

#[cfg_attr(not(test), allow(dead_code))]
fn build_sketch_plane_grid_lines(
    snap: &ViewportSnapshot,
    aspect: f64,
) -> Vec<(GpuOverlayLine3d, f32)> {
    build_sketch_plane_grid_lines_with_camera(snap, &snap.scene.camera, aspect)
}

fn build_sketch_plane_grid_lines_with_camera(
    snap: &ViewportSnapshot,
    cam: &OrbitCamera,
    aspect: f64,
) -> Vec<(GpuOverlayLine3d, f32)> {
    if !snap.show_sketch_grid {
        return Vec::new();
    }
    let Some((ref sketch, _)) = snap.active_sketch else {
        return Vec::new();
    };
    let half_h = if cam.projection == ProjectionMode::Orthographic {
        cam.ortho_half_height.max(5.0)
    } else {
        let dx = cam.target[0] - cam.eye[0];
        let dy = cam.target[1] - cam.eye[1];
        let dz = cam.target[2] - cam.eye[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(1.0);
        dist * (0.5 * cam.fov_y).tan().max(0.2)
    };
    let half_w = half_h * aspect.max(0.25);
    let span = (half_h * 2.0).max(10.0);
    let step_exp = (span * 0.10).log10().floor();
    let minor_step = 10.0_f64.powf(step_exp).max(1.0);

    let p = &sketch.plane;
    let rel = [
        cam.target[0] - p.origin[0],
        cam.target[1] - p.origin[1],
        cam.target[2] - p.origin[2],
    ];
    let u_center = rel[0] * p.u_axis[0] + rel[1] * p.u_axis[1] + rel[2] * p.u_axis[2];
    let v_center = rel[0] * p.v_axis[0] + rel[1] * p.v_axis[1] + rel[2] * p.v_axis[2];

    let u_pad = half_w * 1.25;
    let v_pad = half_h * 1.25;
    let u_min = u_center - u_pad;
    let u_max = u_center + u_pad;
    let v_min = v_center - v_pad;
    let v_max = v_center + v_pad;

    let i_u_min =
        ((u_min / minor_step).floor() as i64).max(((u_center / minor_step).round() as i64) - 40);
    let i_u_max =
        ((u_max / minor_step).ceil() as i64).min(((u_center / minor_step).round() as i64) + 40);
    let i_v_min =
        ((v_min / minor_step).floor() as i64).max(((v_center / minor_step).round() as i64) - 40);
    let i_v_max =
        ((v_max / minor_step).ceil() as i64).min(((v_center / minor_step).round() as i64) + 40);

    let palette = ThemePalette::for_mode(snap.theme);
    let minor_col = [
        palette.grid_minor[0],
        palette.grid_minor[1],
        palette.grid_minor[2],
        palette.grid_minor[3] * 0.60,
    ];
    let major_col = [
        palette.grid_major[0],
        palette.grid_major[1],
        palette.grid_major[2],
        palette.grid_major[3] * 0.78,
    ];

    let mut out = Vec::new();
    for iu in i_u_min..=i_u_max {
        if iu == 0 {
            continue;
        }
        let u = (iu as f64) * minor_step;
        let is_major = iu.rem_euclid(5) == 0;
        let (col, w) = if is_major {
            (major_col, 1.0_f32)
        } else {
            (minor_col, 0.75_f32)
        };
        out.push((
            GpuOverlayLine3d {
                start: p.lift_point([u, v_min]),
                end: p.lift_point([u, v_max]),
                color: col,
            },
            w,
        ));
    }
    for iv in i_v_min..=i_v_max {
        if iv == 0 {
            continue;
        }
        let v = (iv as f64) * minor_step;
        let is_major = iv.rem_euclid(5) == 0;
        let (col, w) = if is_major {
            (major_col, 1.0_f32)
        } else {
            (minor_col, 0.75_f32)
        };
        out.push((
            GpuOverlayLine3d {
                start: p.lift_point([u_min, v]),
                end: p.lift_point([u_max, v]),
                color: col,
            },
            w,
        ));
    }

    // Origin U=0 and V=0 datum axes when visible within the padded plane bounds.
    if (u_min..=u_max).contains(&0.0) {
        out.push((
            GpuOverlayLine3d {
                start: p.lift_point([0.0, v_min]),
                end: p.lift_point([0.0, v_max]),
                color: sketch_axis_color(p.v_axis),
            },
            1.25,
        ));
    }
    if (v_min..=v_max).contains(&0.0) {
        out.push((
            GpuOverlayLine3d {
                start: p.lift_point([u_min, 0.0]),
                end: p.lift_point([u_max, 0.0]),
                color: sketch_axis_color(p.u_axis),
            },
            1.25,
        ));
    }
    out
}

/// Builds 3D world-space overlay line segments (active sketch, measures, witness lines, and FEA arrows)
/// for direct GPU overlay rendering via `WgpuViewportPipeline::render_to_texture_view_with_overrides`.
pub(crate) fn build_overlay_3d_lines(snap: &ViewportSnapshot) -> Vec<GpuOverlayLine3d> {
    build_overlay_3d_lines_with_camera(snap, &snap.scene.camera, &snap.gizmo_handles)
}

fn build_overlay_3d_lines_with_camera(
    snap: &ViewportSnapshot,
    cam: &OrbitCamera,
    gizmo_handles: &[GizmoHandle],
) -> Vec<GpuOverlayLine3d> {
    if snap.in_drawing_workspace || snap.scene.drawing_sheet.is_some() {
        return Vec::new();
    }
    let mut lines = Vec::new();
    if snap.show_sketch_grid {
        for (line, _) in build_sketch_plane_grid_lines_with_camera(snap, cam, 16.0 / 9.0) {
            lines.push(line);
        }
    }
    lines.extend(snap.overlay_3d_lines.iter().cloned());

    for &(wa, wb, color) in &snap.witness_lines {
        lines.push(GpuOverlayLine3d {
            start: wa,
            end: wb,
            color,
        });
    }

    for g_line in gizmo_handles_to_overlay_lines(gizmo_handles) {
        lines.push(GpuOverlayLine3d {
            start: g_line.start,
            end: g_line.end,
            color: g_line.color,
        });
    }

    let measure_col = match snap.theme {
        ThemeMode::Light => [3.0 / 255.0, 105.0 / 255.0, 161.0 / 255.0, 1.0],
        ThemeMode::Dark => [0.16, 0.78, 0.92, 1.0],
    };
    for &(res, _) in &snap.active_measures {
        lines.push(GpuOverlayLine3d {
            start: res.primary_point,
            end: res.secondary_point,
            color: measure_col,
        });
    }

    if let Some((ref sketch, _)) = snap.active_sketch {
        let palette = ThemePalette::for_mode(snap.theme);
        let diag = analyze_sketch(sketch, 1e-9).ok();
        let selected_con = snap
            .selected_sketch_constraint
            .and_then(|cid| sketch.constraints.get(&cid));
        let hovered_con = snap
            .hovered_sketch_constraint
            .and_then(|cid| sketch.constraints.get(&cid));
        for (&sid, seg) in &sketch.segments {
            let is_broken = sketch
                .projected_edges
                .get(&sid)
                .is_some_and(|proj| proj.is_broken);
            let er = SketchEntityRef::Segment(sid);
            let is_selected = snap.selected_sketch_segments.contains(&sid)
                || selected_con.is_some_and(|c| c.constraint.references_entity(er));
            let is_hovered = hovered_con.is_some_and(|c| c.constraint.references_entity(er));
            let color = if is_broken {
                palette.sketch_broken
            } else if is_selected {
                palette.select
            } else if is_hovered {
                palette.hover
            } else if seg.is_construction {
                palette.sketch_construction
            } else {
                match diag
                    .as_ref()
                    .and_then(|d| d.entity_status.get(&er).copied())
                {
                    Some(EntityDofStatus::FullyConstrained) => palette.sketch_full,
                    Some(EntityDofStatus::OverConstrained) => {
                        let is_inconsistent = diag.as_ref().is_some_and(|d| {
                            d.conflicts.iter().any(|c_diag| {
                                c_diag.kind == ConflictKind::Inconsistent
                                    && sketch
                                        .constraints
                                        .get(&c_diag.id)
                                        .is_some_and(|entry| entry.constraint.references_entity(er))
                            })
                        });
                        if is_inconsistent {
                            palette.sketch_inconsistent
                        } else {
                            palette.sketch_redundant
                        }
                    }
                    Some(EntityDofStatus::UnderConstrained) | None => palette.sketch_under,
                }
            };
            if let Ok((pts, closed)) = seg.kind.sample_polyline(32) {
                push_sketch_polyline_3d_lines(
                    &mut lines,
                    &sketch.plane,
                    &pts,
                    closed,
                    seg.is_construction,
                    color,
                );
            }
        }
    }

    lines.extend(build_sketch_preview_3d_lines_with_camera(snap, cam));

    if snap.pending_sketch_plane_pick {
        for spec in datum_plane_specs(snap) {
            for i in 0..4 {
                lines.push(GpuOverlayLine3d {
                    start: spec.corners[i],
                    end: spec.corners[(i + 1) % 4],
                    color: spec.edge_color,
                });
            }
        }
    }

    lines
}

/// Renders `snap` into straight-alpha RGBA8 pixels (`width * height * 4` bytes) for headless CPU compositing.
#[must_use]
pub fn render_snapshot_rgba8(
    snap: &ViewportSnapshot,
    width: u32,
    height: u32,
    supersample: u8,
) -> Option<Vec<u8>> {
    if width == 0 || height == 0 {
        return None;
    }
    let overlay = build_overlay_scene(snap, width, height, 1.0, true);
    render_snapshot_rgba8_with_overlay(snap, &overlay, width, height, supersample)
}

pub(crate) fn render_snapshot_rgba8_with_overlay(
    snap: &ViewportSnapshot,
    overlay: &OverlayScene,
    width: u32,
    height: u32,
    supersample: u8,
) -> Option<Vec<u8>> {
    render_snapshot_rgba8_with_overlay_scaled(snap, overlay, width, height, supersample, 1.0)
}

fn render_snapshot_rgba8_with_overlay_scaled(
    snap: &ViewportSnapshot,
    overlay: &OverlayScene,
    width: u32,
    height: u32,
    supersample: u8,
    dpi_scale: f32,
) -> Option<Vec<u8>> {
    render_snapshot_rgba8_with_overlay_scaled_and_overrides(
        snap,
        None,
        overlay,
        width,
        height,
        supersample,
        dpi_scale,
    )
}

fn render_snapshot_rgba8_with_overlay_scaled_and_overrides(
    snap: &ViewportSnapshot,
    live_overrides: Option<&LiveOverridesOwned>,
    overlay: &OverlayScene,
    width: u32,
    height: u32,
    supersample: u8,
    dpi_scale: f32,
) -> Option<Vec<u8>> {
    if width == 0 || height == 0 {
        return None;
    }
    if snap.in_drawing_workspace && snap.scene.drawing_sheet.is_none() {
        return Some(vec![255_u8; (width as usize) * (height as usize) * 4]);
    }
    let config = RenderConfig {
        width,
        height,
        supersample: supersample.clamp(1, 2),
        dpi_scale: sanitize_scale(f64::from(dpi_scale)) as f32,
    };
    let active_live_overrides = live_overrides.filter(|ov| ov.has_scene_overrides());
    let apply_snap_previews = !snap.preview_bodies.is_empty()
        && !live_overrides.is_some_and(|ov| ov.preview_bodies.is_some());
    let overridden_scene = if active_live_overrides.is_some() || apply_snap_previews {
        let mut scene = match active_live_overrides {
            Some(ov) => ov.apply_to_scene(snap.scene.as_ref()),
            None => (*snap.scene).clone(),
        };
        if apply_snap_previews {
            for (bid, body) in &snap.preview_bodies {
                scene.bodies.insert(*bid, body.clone());
            }
        }
        Some(scene)
    } else {
        None
    };
    let scene_ref = overridden_scene.as_ref().unwrap_or(snap.scene.as_ref());
    let frame = render_scene(scene_ref, Some(overlay), &config).ok()?;
    Some(frame.rgba)
}

/// Zero-readback GPU render target registered with `anyrender_vello_gpu`'s shared `wgpu` device.
struct GpuTextureTarget {
    handle: DeviceHandle,
    pipeline: WgpuViewportPipeline,
    width: u32,
    height: u32,
    #[allow(dead_code)]
    texture: wgpu::Texture,
    render_view: wgpu::TextureView,
    resource_id: ResourceId,
    rendered_revision: u64,
    rendered_sketch_revision: u64,
    rendered_live_revision: u64,
    rendered_theme: ThemeMode,
    rendered_scale_bits: u32,
}

impl GpuTextureTarget {
    fn create_texture_and_views(
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("calibr-app zero-readback viewport texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let sample_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let render_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, sample_view, render_view)
    }

    fn create(
        handle: DeviceHandle,
        render_ctx: &mut dyn RenderContext,
        width: u32,
        height: u32,
    ) -> Option<Self> {
        let color_format = wgpu::TextureFormat::Rgba8Unorm;
        let (texture, sample_view, render_view) =
            Self::create_texture_and_views(&handle.device, width, height);
        let resource_id = render_ctx
            .try_register_custom_resource(Box::new(sample_view))
            .ok()?;
        let pipeline = WgpuViewportPipeline::new(
            &handle.device,
            color_format,
            wgpu::TextureFormat::Depth32Float,
            1,
        );
        Some(Self {
            handle,
            pipeline,
            width,
            height,
            texture,
            render_view,
            resource_id,
            rendered_revision: 0,
            rendered_sketch_revision: 0,
            rendered_live_revision: 0,
            rendered_theme: ThemeMode::Dark,
            rendered_scale_bits: 0,
        })
    }

    fn resize(
        &mut self,
        render_ctx: &mut dyn RenderContext,
        width: u32,
        height: u32,
    ) -> Option<()> {
        render_ctx.unregister_resource(self.resource_id);
        let (texture, sample_view, render_view) =
            Self::create_texture_and_views(&self.handle.device, width, height);
        self.resource_id = render_ctx
            .try_register_custom_resource(Box::new(sample_view))
            .ok()?;
        self.texture = texture;
        self.render_view = render_view;
        self.width = width;
        self.height = height;
        self.rendered_revision = 0;
        self.rendered_sketch_revision = 0;
        self.rendered_live_revision = 0;
        self.rendered_scale_bits = 0;
        Some(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CameraCacheKey {
    eye: [u64; 3],
    target: [u64; 3],
    up: [u64; 3],
    fov_y: u64,
    ortho_half_height: u64,
    near: u64,
    far: u64,
    projection: u8,
}

impl CameraCacheKey {
    fn from_camera(cam: &OrbitCamera) -> Self {
        Self {
            eye: cam.eye.map(f64::to_bits),
            target: cam.target.map(f64::to_bits),
            up: cam.up.map(f64::to_bits),
            fov_y: cam.fov_y.to_bits(),
            ortho_half_height: cam.ortho_half_height.to_bits(),
            near: cam.near.to_bits(),
            far: cam.far.to_bits(),
            projection: match cam.projection {
                ProjectionMode::Perspective => 0,
                ProjectionMode::Orthographic => 1,
            },
        }
    }
}

fn has_sketch_or_callouts(snap: &ViewportSnapshot, gizmo_handles: &[GizmoHandle]) -> bool {
    if snap.in_drawing_workspace || snap.scene.drawing_sheet.is_some() {
        return false;
    }
    snap.show_sketch_grid
        || snap.active_sketch.is_some()
        || !snap.active_measures.is_empty()
        || snap.world_triad_anchor.is_some()
        || !snap.witness_lines.is_empty()
        || !gizmo_handles.is_empty()
        || !snap.overlay_3d_lines.is_empty()
        || !snap.world_callouts.is_empty()
        || !snap.colored_callouts.is_empty()
        || snap.pending_sketch_plane_pick
}

/// Cached screen-space overlay keyed by revisions, viewport size, DPI scale, theme, and
/// optional camera state (only when camera-dependent 2D overlays exist).
struct CachedOverlay {
    sketch_revision: u64,
    scene_revision: u64,
    sketch_live_revision: u64,
    sketch_preview_live_revision: u64,
    gizmo_live_revision: u64,
    hovered_sketch_constraint: Option<SketchConstraintId>,
    size: (u32, u32),
    scale_bits: u32,
    theme: ThemeMode,
    in_drawing: bool,
    include_sketch_preview: bool,
    camera_key: Option<CameraCacheKey>,
    overlay: Arc<OverlayScene>,
}

/// Custom `dioxus-native` [`Widget`] rendering `calibr-view` scenes directly onto GPU textures
/// with zero CPU readback, or onto headless CPU blobs when no GPU context exists.
pub struct CalibrViewportWidget {
    bridge: SharedViewportBridge,
    gpu_target: Option<GpuTextureTarget>,
    pending_unregister: Vec<ResourceId>,
    last_frame_revision: u64,
    last_sketch_revision: u64,
    last_live_revision: u64,
    last_frame_size: (u32, u32),
    last_frame_scale_bits: u32,
    last_frame_theme: ThemeMode,
    last_frame_is_drawing: bool,
    last_frame_in_drawing_workspace: bool,
    last_frame_has_render_image: bool,
    last_cpu_supersample: u8,
    cached_blob: Option<Blob<u8>>,
    cached_overlay: Option<CachedOverlay>,
}

impl CalibrViewportWidget {
    /// Creates a [`CalibrViewportWidget`] bound to `bridge`.
    #[must_use]
    pub fn new(bridge: SharedViewportBridge) -> Self {
        Self {
            bridge,
            gpu_target: None,
            pending_unregister: Vec::new(),
            last_frame_revision: 0,
            last_sketch_revision: 0,
            last_live_revision: 0,
            last_frame_size: (0, 0),
            last_frame_scale_bits: 1.0_f32.to_bits(),
            last_frame_theme: ThemeMode::Dark,
            last_frame_is_drawing: false,
            last_frame_in_drawing_workspace: false,
            last_frame_has_render_image: false,
            last_cpu_supersample: 2,
            cached_blob: None,
            cached_overlay: None,
        }
    }

    fn is_cache_valid(
        &self,
        snap: &ViewportSnapshot,
        live_revision: u64,
        width: u32,
        height: u32,
        scale_bits: u32,
        cpu_supersample: u8,
    ) -> bool {
        self.cached_blob.is_some()
            && self.last_frame_revision == snap.scene_revision
            && self.last_sketch_revision == snap.sketch_revision
            && self.last_live_revision == live_revision
            && self.last_frame_size == (width, height)
            && self.last_frame_scale_bits == scale_bits
            && self.last_frame_theme == snap.theme
            && self.last_frame_is_drawing == snap.scene.drawing_sheet.is_some()
            && self.last_frame_in_drawing_workspace == snap.in_drawing_workspace
            && self.last_cpu_supersample == cpu_supersample
    }

    fn get_or_build_overlay(
        &mut self,
        snap: &ViewportSnapshot,
        live_overrides: &LiveOverridesOwned,
        width: u32,
        height: u32,
        dpi_scale: f32,
        include_sketch_preview: bool,
    ) -> Arc<OverlayScene> {
        let scale_bits = dpi_scale.to_bits();
        let in_drawing = snap.in_drawing_workspace || snap.scene.drawing_sheet.is_some();
        let sketch_live_revision = if snap.active_sketch.is_some() {
            live_overrides.sketch_live_revision
        } else {
            0
        };
        let sketch_preview_live_revision = if include_sketch_preview && snap.active_sketch.is_some()
        {
            live_overrides.sketch_preview_live_revision
        } else {
            0
        };
        let gizmo_live_revision = live_overrides.gizmo_live_revision;
        let hovered_sketch_constraint = if snap.active_sketch.is_some() {
            snap.hovered_sketch_constraint
        } else {
            None
        };
        let gizmo_handles = live_overrides.effective_gizmo_handles(&snap.gizmo_handles);
        let cam = live_overrides.effective_camera(&snap.scene.camera);
        let camera_key =
            has_sketch_or_callouts(snap, gizmo_handles).then(|| CameraCacheKey::from_camera(cam));
        if let Some(c) = self.cached_overlay.as_ref()
            && c.sketch_revision == snap.sketch_revision
            && c.scene_revision == snap.scene_revision
            && c.sketch_live_revision == sketch_live_revision
            && c.sketch_preview_live_revision == sketch_preview_live_revision
            && c.gizmo_live_revision == gizmo_live_revision
            && c.hovered_sketch_constraint == hovered_sketch_constraint
            && c.size == (width, height)
            && c.scale_bits == scale_bits
            && c.theme == snap.theme
            && c.in_drawing == in_drawing
            && c.include_sketch_preview == include_sketch_preview
            && c.camera_key == camera_key
        {
            return Arc::clone(&c.overlay);
        }
        let overlay = Arc::new(build_overlay_scene_with_camera(
            snap,
            cam,
            gizmo_handles,
            width,
            height,
            dpi_scale,
            include_sketch_preview,
        ));
        self.cached_overlay = Some(CachedOverlay {
            sketch_revision: snap.sketch_revision,
            scene_revision: snap.scene_revision,
            sketch_live_revision,
            sketch_preview_live_revision,
            gizmo_live_revision,
            hovered_sketch_constraint,
            size: (width, height),
            scale_bits,
            theme: snap.theme,
            in_drawing,
            include_sketch_preview,
            camera_key,
            overlay: Arc::clone(&overlay),
        });
        overlay
    }

    fn render_gpu_resource(
        &mut self,
        render_ctx: &mut dyn RenderContext,
        snap: &ViewportSnapshot,
        live_overrides: &LiveOverridesOwned,
        width: u32,
        height: u32,
        dpi_scale: f32,
    ) -> Option<(ResourceId, Option<f64>)> {
        if self.gpu_target.is_none() {
            let ctx_any = render_ctx.renderer_specific_context()?;
            let device_handle = ctx_any.downcast::<DeviceHandle>().ok()?;
            install_shared_numr_wgpu_client(&device_handle);
            let handle = *device_handle;
            store_shared_render_gpu_device(&handle);
            if let Ok(mut guard) = self.bridge.lock() {
                guard.gpu_device = Some(handle.clone());
            }
            self.gpu_target = GpuTextureTarget::create(handle, render_ctx, width, height);
        } else if let Some(target) = self.gpu_target.as_mut()
            && (target.width != width || target.height != height)
        {
            target.resize(render_ctx, width, height)?;
        }

        let scale_bits = dpi_scale.to_bits();
        let live_revision = live_overrides.live_revision;
        let needs_gpu_render = self.gpu_target.as_ref().is_some_and(|t| {
            t.rendered_revision != snap.scene_revision
                || t.rendered_sketch_revision != snap.sketch_revision
                || t.rendered_live_revision != live_revision
                || t.rendered_theme != snap.theme
                || t.rendered_scale_bits != scale_bits
        });
        let gpu_overlay = if needs_gpu_render {
            let cam = live_overrides.effective_camera(&snap.scene.camera);
            let gizmo_handles = live_overrides.effective_gizmo_handles(&snap.gizmo_handles);
            Some((
                self.get_or_build_overlay(snap, live_overrides, width, height, dpi_scale, false),
                build_overlay_3d_lines_with_camera(snap, cam, gizmo_handles),
            ))
        } else {
            None
        };

        let target = self.gpu_target.as_mut()?;
        let mut measured_ms = None;
        if let Some((overlay, overlay_3d)) = gpu_overlay {
            let t0 = Instant::now();
            let mut overrides = live_overrides.as_frame_overrides();
            if overrides.preview_bodies.is_none() && !snap.preview_bodies.is_empty() {
                overrides.preview_bodies = Some(&snap.preview_bodies);
            }
            target
                .pipeline
                .render_to_texture_view_with_overrides(
                    &target.handle.device,
                    &target.handle.queue,
                    &target.render_view,
                    width,
                    height,
                    snap.scene.as_ref(),
                    &overrides,
                    snap.theme,
                    Some(overlay.as_ref()),
                    &overlay_3d,
                    dpi_scale,
                )
                .ok()?;
            target.rendered_revision = snap.scene_revision;
            target.rendered_sketch_revision = snap.sketch_revision;
            target.rendered_live_revision = live_revision;
            target.rendered_theme = snap.theme;
            target.rendered_scale_bits = scale_bits;
            measured_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
        }
        self.last_frame_revision = snap.scene_revision;
        self.last_sketch_revision = snap.sketch_revision;
        self.last_live_revision = live_revision;
        self.last_frame_size = (width, height);
        self.last_frame_scale_bits = scale_bits;
        self.last_frame_theme = snap.theme;
        self.last_frame_is_drawing = false;
        self.last_frame_in_drawing_workspace = snap.in_drawing_workspace;
        self.last_frame_has_render_image = false;
        Some((target.resource_id, measured_ms))
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn render_cpu_frame(
        &mut self,
        snap: &ViewportSnapshot,
        width: u32,
        height: u32,
        dpi_scale: f32,
    ) -> Option<(Blob<u8>, Option<f64>)> {
        self.render_cpu_frame_with_overrides(
            snap,
            &LiveOverridesOwned::default(),
            width,
            height,
            dpi_scale,
        )
    }

    fn render_cpu_frame_with_overrides(
        &mut self,
        snap: &ViewportSnapshot,
        live_overrides: &LiveOverridesOwned,
        width: u32,
        height: u32,
        dpi_scale: f32,
    ) -> Option<(Blob<u8>, Option<f64>)> {
        if width == 0 || height == 0 {
            return None;
        }
        let cpu_supersample: u8 = self
            .bridge
            .lock()
            .map(|guard| guard.cpu_supersample.clamp(1, 4) as u8)
            .unwrap_or(2);
        let scale_bits = dpi_scale.to_bits();
        let live_revision = live_overrides.live_revision;
        if self.is_cache_valid(
            snap,
            live_revision,
            width,
            height,
            scale_bits,
            cpu_supersample,
        ) {
            return self.cached_blob.clone().map(|b| (b, None));
        }
        let t0 = Instant::now();
        let overlay =
            self.get_or_build_overlay(snap, live_overrides, width, height, dpi_scale, true);
        let rgba = render_snapshot_rgba8_with_overlay_scaled_and_overrides(
            snap,
            Some(live_overrides),
            overlay.as_ref(),
            width,
            height,
            cpu_supersample,
            dpi_scale,
        )?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let blob = Blob::from(rgba);
        self.cached_blob = Some(blob.clone());
        self.last_frame_revision = snap.scene_revision;
        self.last_sketch_revision = snap.sketch_revision;
        self.last_live_revision = live_revision;
        self.last_frame_size = (width, height);
        self.last_frame_scale_bits = scale_bits;
        self.last_frame_theme = snap.theme;
        self.last_frame_is_drawing = snap.scene.drawing_sheet.is_some();
        self.last_frame_in_drawing_workspace = snap.in_drawing_workspace;
        self.last_frame_has_render_image = false;
        self.last_cpu_supersample = cpu_supersample;
        Some((blob, Some(elapsed_ms)))
    }
}

pub(crate) fn blit_render_frame_to_scene(
    out: &mut Scene,
    theme: ThemeMode,
    viewport_w: u32,
    viewport_h: u32,
    frame_w: u32,
    frame_h: u32,
    data: Blob<u8>,
) {
    let bounds = Rect::new(0.0, 0.0, f64::from(viewport_w), f64::from(viewport_h));
    let bg = match theme {
        ThemeMode::Dark => DARK_CLEAR_RGBA_U8,
        ThemeMode::Light => LIGHT_CLEAR_RGBA_U8,
    };
    out.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        Paint::Solid(Color::from_rgba8(bg[0], bg[1], bg[2], bg[3])),
        None,
        &bounds,
        AntiAliasing::Disabled,
    );
    if viewport_w == 0 || viewport_h == 0 || frame_w == 0 || frame_h == 0 {
        return;
    }
    let sx = f64::from(viewport_w) / f64::from(frame_w);
    let sy = f64::from(viewport_h) / f64::from(frame_h);
    let fit_scale = sx.min(sy);
    let dx = 0.5 * (f64::from(viewport_w) - f64::from(frame_w) * fit_scale);
    let dy = 0.5 * (f64::from(viewport_h) - f64::from(frame_h) * fit_scale);
    let transform = Affine::translate((dx, dy)) * Affine::scale(fit_scale);
    let image = ImageData {
        data,
        format: ImageFormat::Rgba8,
        alpha_type: ImageAlphaType::Alpha,
        width: frame_w,
        height: frame_h,
    };
    let brush = ImageBrush::new(image);
    out.fill(
        Fill::NonZero,
        transform,
        Paint::Image(brush.as_ref()),
        None,
        &Rect::new(0.0, 0.0, f64::from(frame_w), f64::from(frame_h)),
        AntiAliasing::Disabled,
    );
}

impl Widget for CalibrViewportWidget {
    fn destroy_surfaces(&mut self) {
        self.cached_blob = None;
        self.cached_overlay = None;
        if let Some(target) = self.gpu_target.take() {
            self.pending_unregister.push(target.resource_id);
        }
    }

    fn requires_redraw(&self) -> bool {
        self.bridge.lock().ok().is_some_and(|guard| {
            guard.dirty
                || guard.latest.scene_revision != self.last_frame_revision
                || guard.latest.sketch_revision != self.last_sketch_revision
                || guard.live_overrides.live_revision != self.last_live_revision
                || guard.latest.theme != self.last_frame_theme
                || guard.latest.scene.drawing_sheet.is_some() != self.last_frame_is_drawing
                || guard.latest.in_drawing_workspace != self.last_frame_in_drawing_workspace
                || (guard.latest.in_render_workspace && guard.latest.render_frame_rgba.is_some())
                    != self.last_frame_has_render_image
                || (guard.cpu_supersample.clamp(1, 4) as u8) != self.last_cpu_supersample
        })
    }

    fn paint(
        &mut self,
        render_ctx: &mut dyn RenderContext,
        _styles: &ComputedStyles,
        width: u32,
        height: u32,
        scale: f64,
    ) -> Scene {
        for old_id in self.pending_unregister.drain(..) {
            render_ctx.unregister_resource(old_id);
        }

        let mut out = Scene::new();
        if width == 0 || height == 0 {
            return out;
        }

        let scale_f = sanitize_scale(scale);
        let logical_size = physical_to_logical_size(width, height, scale_f);
        let dpi_scale = scale_f as f32;

        // O(1) Arc clones instead of cloning the full CadScene on every paint.
        let (snap, live_overrides, solid_bg_override) = match self.bridge.lock() {
            Ok(mut guard) => {
                guard.last_size = logical_size;
                guard.last_phys_size = (width, height);
                guard.last_scale = scale_f;
                guard.dirty = false;
                (
                    Arc::clone(&guard.latest),
                    Arc::clone(&guard.live_overrides),
                    guard.solid_bg_override,
                )
            }
            Err(_) => return out,
        };

        let bounds = Rect::new(0.0, 0.0, f64::from(width), f64::from(height));

        if let Some(bg) = solid_bg_override {
            out.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Paint::Solid(Color::from_rgba8(bg[0], bg[1], bg[2], bg[3])),
                None,
                &bounds,
                AntiAliasing::Disabled,
            );
            return out;
        }

        if snap.in_drawing_workspace && snap.scene.drawing_sheet.is_none() {
            self.last_frame_revision = snap.scene_revision;
            self.last_sketch_revision = snap.sketch_revision;
            self.last_live_revision = live_overrides.live_revision;
            self.last_frame_size = (width, height);
            self.last_frame_scale_bits = dpi_scale.to_bits();
            self.last_frame_theme = snap.theme;
            self.last_frame_is_drawing = false;
            self.last_frame_in_drawing_workspace = true;
            self.last_frame_has_render_image = false;
            out.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Paint::Solid(Color::from_rgba8(255, 255, 255, 255)),
                None,
                &bounds,
                AntiAliasing::Disabled,
            );
            return out;
        }

        if snap.in_render_workspace
            && let Some((rw, rh, ref blob)) = snap.render_frame_rgba
        {
            self.last_frame_revision = snap.scene_revision;
            self.last_sketch_revision = snap.sketch_revision;
            self.last_live_revision = live_overrides.live_revision;
            self.last_frame_size = (width, height);
            self.last_frame_scale_bits = dpi_scale.to_bits();
            self.last_frame_theme = snap.theme;
            self.last_frame_is_drawing = false;
            self.last_frame_in_drawing_workspace = false;
            self.last_frame_has_render_image = true;
            blit_render_frame_to_scene(&mut out, snap.theme, width, height, rw, rh, blob.clone());
            return out;
        }

        let use_gpu = snap.scene.drawing_sheet.is_none();
        if use_gpu
            && let Some((resource_id, measured_ms)) = self.render_gpu_resource(
                render_ctx,
                &snap,
                &live_overrides,
                width,
                height,
                dpi_scale,
            )
        {
            if let Some(ms) = measured_ms
                && let Ok(mut guard) = self.bridge.lock()
            {
                guard.last_render_ms = Some(ms);
            }
            out.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Paint::Resource(ImageBrush {
                    image: resource_id,
                    sampler: ImageSampler::default(),
                }),
                None,
                &bounds,
                AntiAliasing::Disabled,
            );
            return out;
        }

        // Headless CPU fallback (used only when `renderer_specific_context()` is `None`).
        if let Some((data, measured_ms)) =
            self.render_cpu_frame_with_overrides(&snap, &live_overrides, width, height, dpi_scale)
        {
            if let Some(ms) = measured_ms
                && let Ok(mut guard) = self.bridge.lock()
            {
                guard.last_render_ms = Some(ms);
            }
            let image = ImageData {
                data,
                format: ImageFormat::Rgba8,
                alpha_type: ImageAlphaType::Alpha,
                width,
                height,
            };
            let brush = ImageBrush::new(image);
            out.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Paint::Image(brush.as_ref()),
                None,
                &bounds,
                AntiAliasing::Disabled,
            );
        } else {
            let bg = match snap.theme {
                ThemeMode::Dark => DARK_CLEAR_RGBA_U8,
                ThemeMode::Light => LIGHT_CLEAR_RGBA_U8,
            };
            out.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Paint::Solid(Color::from_rgba8(bg[0], bg[1], bg[2], bg[3])),
                None,
                &bounds,
                AntiAliasing::Disabled,
            );
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_scale_handles_valid_and_invalid_values() {
        assert!((sanitize_scale(1.0) - 1.0).abs() < 1e-12);
        assert!((sanitize_scale(1.5) - 1.5).abs() < 1e-12);
        assert!((sanitize_scale(2.0) - 2.0).abs() < 1e-12);
        assert!((sanitize_scale(0.0) - 1.0).abs() < 1e-12);
        assert!((sanitize_scale(-1.0) - 1.0).abs() < 1e-12);
        assert!((sanitize_scale(f64::NAN) - 1.0).abs() < 1e-12);
        assert!((sanitize_scale(f64::INFINITY) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn physical_to_logical_size_divides_and_clamps() {
        assert_eq!(physical_to_logical_size(1280, 720, 1.0), (1280, 720));
        assert_eq!(physical_to_logical_size(1280, 720, 1.25), (1024, 576));
        assert_eq!(physical_to_logical_size(1500, 900, 1.5), (1000, 600));
        assert_eq!(physical_to_logical_size(1920, 1080, 2.0), (960, 540));
        assert_eq!(physical_to_logical_size(0, 720, 2.0), (0, 0));
        assert_eq!(physical_to_logical_size(1280, 0, 2.0), (0, 0));
        assert_eq!(physical_to_logical_size(0, 0, 2.0), (0, 0));
        assert_eq!(physical_to_logical_size(1, 1, 4.0), (1, 1));
    }

    #[test]
    fn new_shared_bridge_defaults_size_and_scale() {
        let state = StudioState::default();
        let bridge = new_shared_bridge(&state);
        assert_eq!(bridge_size(&bridge), Some(state.viewport_size));
        assert_eq!(bridge_scale(&bridge), Some(1.0));
    }

    #[test]
    fn build_overlay_scene_scales_triad_and_line_widths() {
        let state = StudioState {
            world_triad_anchor: Some([0.0, 0.0, 0.0]),
            witness_lines: vec![([0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0])],
            ..StudioState::default()
        };
        let snap = ViewportSnapshot::from_state(&state);

        let ov_1x = build_overlay_scene(&snap, 1280, 720, 1.0, true);
        let ov_2x = build_overlay_scene(&snap, 1280, 720, 2.0, true);

        let triad_len = |ov: &OverlayScene| -> Option<f32> {
            ov.primitives.iter().find_map(|p| match p {
                OverlayPrimitive::TriadGizmo { origin, x_tip, .. } => {
                    Some((x_tip[0] - origin[0]).hypot(x_tip[1] - origin[1]))
                }
                _ => None,
            })
        };
        let line_width = |ov: &OverlayScene| -> Option<f32> {
            ov.primitives.iter().find_map(|p| match p {
                OverlayPrimitive::Line { width, .. } => Some(*width),
                _ => None,
            })
        };

        let len_1x = triad_len(&ov_1x);
        let len_2x = triad_len(&ov_2x);
        assert!(len_1x.is_some());
        assert!(len_2x.is_some());
        if let (Some(l1), Some(l2)) = (len_1x, len_2x) {
            assert!(l1 > 0.0);
            assert!((l2 - l1 * 2.0).abs() < 1e-3);
        }

        let w_1x = line_width(&ov_1x);
        let w_2x = line_width(&ov_2x);
        assert!(w_1x.is_some());
        assert!(w_2x.is_some());
        if let (Some(w1), Some(w2)) = (w_1x, w_2x) {
            assert!((w1 - 1.0).abs() < 1e-4);
            assert!((w2 - 2.0).abs() < 1e-4);
        }
    }

    #[test]
    fn build_overlay_scene_projects_sketch_preview_rubber_band_lines() {
        let mut state = StudioState::blank();
        state.scene.camera.projection = calibr::view::ProjectionMode::Orthographic;
        state.snap_view(calibr::view::StandardView::Top);
        state.active_sketch = Some((
            Sketch2d::new(calibr::sketch::SketchPlane::xy()),
            IconCullConfig::default(),
        ));
        state.active_tool = Some(CadIcon::Line);
        state.sketch_draw_anchor = Some([0.0, 0.0]);
        state.sketch_hover_point = Some([25.0, 15.0]);

        let snap = ViewportSnapshot::from_state(&state);
        let preview = build_sketch_preview_3d_lines(&snap);
        assert_eq!(preview.len(), 3);

        let ov_cpu = build_overlay_scene(&snap, 800, 600, 2.0, true);
        let preview_prims: Vec<_> = ov_cpu
            .primitives
            .iter()
            .filter_map(|p| match p {
                OverlayPrimitive::Line {
                    width,
                    dashed,
                    color,
                    ..
                } if !dashed && (*color == [1.0, 0.62, 0.18, 1.0]) => Some(*width),
                _ => None,
            })
            .collect();
        assert_eq!(preview_prims.len(), 1);
        assert!((preview_prims[0] - 3.6).abs() < 1e-4);

        let ov_gpu = build_overlay_scene(&snap, 800, 600, 2.0, false);
        assert!(
            !ov_gpu
                .primitives
                .iter()
                .any(|p| matches!(p, OverlayPrimitive::Line { color, .. } if *color == [1.0, 0.62, 0.18, 1.0]))
        );
    }

    #[test]
    fn cpu_frame_cache_invalidates_when_sketch_revision_changes() {
        let mut state = StudioState::blank();
        let bridge = new_shared_bridge(&state);
        let mut widget = CalibrViewportWidget::new(bridge);

        let snap1 = ViewportSnapshot::from_state(&state);
        let first = widget.render_cpu_frame(&snap1, 160, 120, 1.0);
        assert!(matches!(first, Some((_, Some(_)))));
        let cached = widget.render_cpu_frame(&snap1, 160, 120, 1.0);
        assert!(matches!(cached, Some((_, None))));

        state.sketch_revision = state.sketch_revision.saturating_add(1);
        let snap2 = ViewportSnapshot::from_state(&state);
        let refreshed = widget.render_cpu_frame(&snap2, 160, 120, 1.0);
        assert!(matches!(refreshed, Some((_, Some(_)))));
    }

    #[test]
    fn cpu_frame_cache_invalidates_when_supersample_changes() {
        let state = StudioState::blank();
        let bridge = new_shared_bridge(&state);
        let mut widget = CalibrViewportWidget::new(Arc::clone(&bridge));
        let snap = ViewportSnapshot::from_state(&state);

        let first = widget.render_cpu_frame(&snap, 160, 120, 1.0);
        assert!(matches!(first, Some((_, Some(_)))));
        let cached = widget.render_cpu_frame(&snap, 160, 120, 1.0);
        assert!(matches!(cached, Some((_, None))));

        if let Ok(mut guard) = bridge.lock() {
            guard.cpu_supersample = 1;
        }
        assert!(widget.requires_redraw());
        let motion_frame = widget.render_cpu_frame(&snap, 160, 120, 1.0);
        assert!(matches!(motion_frame, Some((_, Some(_)))));
    }

    #[test]
    fn cpu_render_snapshot_rgba8_renders_sketch_rubber_band_parity() -> Result<(), String> {
        let has_non_black = |rgba: &[u8]| {
            rgba.as_chunks::<4>()
                .0
                .iter()
                .any(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
        };
        let has_new_amber = |before: &[u8], after: &[u8]| {
            before
                .as_chunks::<4>()
                .0
                .iter()
                .zip(after.as_chunks::<4>().0.iter())
                .any(|(a, b)| a != b && b[0] > 180 && b[1] > 100 && b[2] < 100 && b[3] > 200)
        };

        let mut state = StudioState::blank();
        state.scene.camera.projection = calibr::view::ProjectionMode::Orthographic;
        state.snap_view(calibr::view::StandardView::Top);
        state.active_sketch = Some((
            Sketch2d::new(calibr::sketch::SketchPlane::xy()),
            IconCullConfig::default(),
        ));

        let base_rgba = render_snapshot_rgba8(&ViewportSnapshot::from_state(&state), 240, 180, 1)
            .ok_or_else(|| "base CPU snapshot render returned None".to_string())?;
        assert_eq!(base_rgba.len(), 240 * 180 * 4);
        assert!(has_non_black(&base_rgba));

        state.active_tool = Some(CadIcon::Line);
        state.sketch_draw_anchor = Some([-20.0, -10.0]);
        state.sketch_hover_point = Some([25.0, 15.0]);
        state.bump_sketch_revision();
        let line_rgba =
            render_snapshot_rgba8(&ViewportSnapshot::from_state(&state), 240, 180, 1)
                .ok_or_else(|| "line rubber-band CPU snapshot render returned None".to_string())?;
        assert_eq!(line_rgba.len(), 240 * 180 * 4);
        assert!(has_non_black(&line_rgba));
        assert!(has_new_amber(&base_rgba, &line_rgba));
        assert_ne!(base_rgba, line_rgba);

        state.active_tool = Some(CadIcon::Rectangle);
        state.bump_sketch_revision();
        let rect_rgba =
            render_snapshot_rgba8(&ViewportSnapshot::from_state(&state), 240, 180, 1)
                .ok_or_else(|| "rect rubber-band CPU snapshot render returned None".to_string())?;
        assert_eq!(rect_rgba.len(), 240 * 180 * 4);
        assert!(has_non_black(&rect_rgba));
        assert!(has_new_amber(&base_rgba, &rect_rgba));
        assert_ne!(base_rgba, rect_rgba);
        assert_ne!(line_rgba, rect_rgba);
        Ok(())
    }

    #[test]
    fn datum_plane_specs_are_positive_quadrant_and_subordinated_with_bodies()
    -> Result<(), crate::error::AppError> {
        let mut empty_st = StudioState::blank();
        empty_st.enter_sketch_session();
        let empty_snap = ViewportSnapshot::from_state(&empty_st);
        let empty_specs = datum_plane_specs(&empty_snap);
        for spec in &empty_specs {
            for corner in spec.corners {
                assert!(
                    corner.iter().all(|&v| v >= 0.0),
                    "datum corner {corner:?} on {} must stay in positive quadrant",
                    spec.label
                );
            }
            assert!(
                spec.label_pos.iter().all(|&v| v >= 0.0),
                "datum label_pos {:?} on {} must stay in positive quadrant",
                spec.label_pos,
                spec.label
            );
        }

        let mut body_st = StudioState::blank();
        body_st.open_sample("mounting-bracket")?;
        body_st.enter_sketch_session();
        let body_snap = ViewportSnapshot::from_state(&body_st);
        let body_specs = datum_plane_specs(&body_snap);
        assert!(
            body_specs[0].edge_color[3] < empty_specs[0].edge_color[3],
            "expected lower datum edge alpha when bodies exist"
        );
        assert!(
            body_specs[0].fill_color[3] < empty_specs[0].fill_color[3],
            "expected lower datum fill alpha when bodies exist"
        );
        Ok(())
    }

    #[test]
    fn build_overlay_3d_lines_distinguishes_redundant_from_inconsistent_conflicts()
    -> Result<(), calibr::sketch::SketchError> {
        use calibr::sketch::{PointHandle, SketchConstraint, SketchPlane};

        let palette = ThemePalette::for_mode(ThemeMode::Dark);

        // Redundant case: segment coincident to two fixed horizontal points + Horizontal constraint (0 residual).
        let mut red_state = StudioState::blank();
        let mut red_sketch = Sketch2d::new(SketchPlane::xy());
        let p0 = red_sketch.add_point([0.0, 0.0], true, false)?;
        let p1 = red_sketch.add_point([10.0, 0.0], true, false)?;
        let seg_red = red_sketch.add_line([0.0, 0.0], [10.0, 0.0], false, false)?;
        red_sketch.add_constraint(SketchConstraint::Coincident(
            PointHandle::Point(p0),
            PointHandle::SegmentStart(seg_red),
        ))?;
        red_sketch.add_constraint(SketchConstraint::Coincident(
            PointHandle::Point(p1),
            PointHandle::SegmentEnd(seg_red),
        ))?;
        red_sketch.add_constraint(SketchConstraint::Horizontal(seg_red))?;
        red_state.active_sketch = Some((red_sketch, IconCullConfig::default()));
        let red_lines = build_overlay_3d_lines(&ViewportSnapshot::from_state(&red_state));
        assert!(
            red_lines
                .iter()
                .any(|l| l.color == palette.sketch_redundant),
            "expected redundant segment to use palette.sketch_redundant"
        );
        assert!(
            !red_lines
                .iter()
                .any(|l| l.color == palette.sketch_inconsistent),
            "redundant-only sketch must not use palette.sketch_inconsistent"
        );

        // Inconsistent case: same fixed endpoints with conflicting Distance constraint.
        let mut inc_state = StudioState::blank();
        let mut inc_sketch = Sketch2d::new(SketchPlane::xy());
        let ip0 = inc_sketch.add_point([0.0, 0.0], true, false)?;
        let ip1 = inc_sketch.add_point([10.0, 0.0], true, false)?;
        let seg_inc = inc_sketch.add_line([0.0, 0.0], [10.0, 0.0], false, false)?;
        inc_sketch.add_constraint(SketchConstraint::Coincident(
            PointHandle::Point(ip0),
            PointHandle::SegmentStart(seg_inc),
        ))?;
        inc_sketch.add_constraint(SketchConstraint::Coincident(
            PointHandle::Point(ip1),
            PointHandle::SegmentEnd(seg_inc),
        ))?;
        inc_sketch.add_constraint(SketchConstraint::Distance(
            PointHandle::SegmentStart(seg_inc),
            PointHandle::SegmentEnd(seg_inc),
            5.0,
        ))?;
        inc_state.active_sketch = Some((inc_sketch, IconCullConfig::default()));
        let inc_lines = build_overlay_3d_lines(&ViewportSnapshot::from_state(&inc_state));
        assert!(
            inc_lines
                .iter()
                .any(|l| l.color == palette.sketch_inconsistent),
            "expected inconsistent segment to use palette.sketch_inconsistent"
        );
        Ok(())
    }

    #[test]
    fn render_workspace_snapshot_captures_and_invalidates_last_frame_rgba() {
        let mut state = StudioState::blank();
        state.open_render_studio();
        state.render_studio.last_frame_rgba = Some((4, 4, vec![210; 64]));

        let snap = ViewportSnapshot::from_state(&state);
        assert!(snap.in_render_workspace);
        assert!(snap.render_frame_rgba.is_some());

        let mut scene = Scene::new();
        if let Some((rw, rh, blob)) = snap.render_frame_rgba {
            blit_render_frame_to_scene(&mut scene, snap.theme, 320, 240, rw, rh, blob);
        }

        let bridge = new_shared_bridge(&state);
        let live = crate::state::ViewportLiveSlice::new(&state);
        live.orbit_by_live(15.0, -5.0);
        assert!(sync_bridge_live(&bridge, &live));
        let cleared = bridge
            .lock()
            .ok()
            .is_some_and(|g| g.latest.render_frame_rgba.is_none());
        assert!(
            cleared,
            "live camera orbit must clear cached render_frame_rgba"
        );
    }

    #[test]
    fn sketch_plane_grid_renders_on_xy_xz_and_yz_planes_with_origin_marker()
    -> Result<(), crate::error::AppError> {
        for plane in ["xy", "xz", "yz"] {
            let mut state = StudioState::blank();
            state.sketch_start_with_offset(Some(plane), Some(0.0), None)?;
            let snap = ViewportSnapshot::from_state(&state);
            assert!(snap.show_sketch_grid);
            assert!(!snap.scene.show_grid);
            let lines_3d = build_overlay_3d_lines(&snap);
            assert!(
                lines_3d.len() >= 10,
                "expected >= 10 sketch grid lines for {plane}, got {}",
                lines_3d.len()
            );
            let ov = build_overlay_scene(&snap, 1280, 720, 2.0, true);
            assert!(
                ov.primitives
                    .iter()
                    .any(|p| matches!(p, OverlayPrimitive::Circle { .. })),
                "expected origin ring primitive on {plane} sketch canvas"
            );
            assert!(
                ov.primitives
                    .iter()
                    .filter(|p| matches!(p, OverlayPrimitive::Line { .. }))
                    .count()
                    >= 10,
                "expected >= 10 projected grid lines on {plane} sketch canvas"
            );

            state.sketch_finish(false)?;
            assert_eq!(state.workspace, WorkspaceMode::Part);
            let part_snap = ViewportSnapshot::from_state(&state);
            assert!(
                !part_snap.show_sketch_grid,
                "sketch grid must disable after sketch_finish() returns to Part mode ({plane})"
            );
            assert!(part_snap.scene.show_grid);
            assert!(
                build_sketch_plane_grid_lines(&part_snap, 16.0 / 9.0).is_empty(),
                "build_sketch_plane_grid_lines must return empty in Part mode ({plane})"
            );
            assert!(
                build_overlay_3d_lines(&part_snap).is_empty(),
                "3D overlay lines must clear sketch grid after sketch_finish() ({plane})"
            );
            let part_ov = build_overlay_scene(&part_snap, 1280, 720, 2.0, true);
            assert!(
                !part_ov
                    .primitives
                    .iter()
                    .any(|p| matches!(p, OverlayPrimitive::Circle { .. })),
                "origin marker must disappear after sketch_finish() ({plane})"
            );
            assert_eq!(
                part_ov
                    .primitives
                    .iter()
                    .filter(|p| matches!(p, OverlayPrimitive::Line { .. }))
                    .count(),
                0,
                "projected sketch grid lines must disappear after sketch_finish() ({plane})"
            );
        }
        Ok(())
    }

    #[test]
    fn sync_bridge_live_preserves_scene_arc_and_clears_on_full_sync() -> Result<(), String> {
        let mut state = StudioState::default();
        let bridge = new_shared_bridge(&state);
        let scene_before = bridge
            .lock()
            .map_err(|e| e.to_string())?
            .latest
            .scene
            .clone();

        let live = crate::state::ViewportLiveSlice::new(&state);
        live.orbit_by_live(12.0, -4.0);
        assert!(sync_bridge_live(&bridge, &live));

        let (scene_after, has_cam_override, live_rev) = {
            let g = bridge.lock().map_err(|e| e.to_string())?;
            (
                Arc::clone(&g.latest.scene),
                g.live_overrides.camera.is_some(),
                g.live_overrides.live_revision,
            )
        };

        assert!(
            Arc::ptr_eq(&scene_before, &scene_after),
            "sync_bridge_live must not clone Arc<CadScene>"
        );
        assert!(has_cam_override);
        assert!(live_rev > 0);

        state.bump_scene_revision();
        sync_bridge(&bridge, &state);
        let cleared = bridge.lock().map_err(|e| e.to_string()).map(|g| {
            !g.live_overrides.has_scene_overrides() && g.live_overrides.live_revision == 0
        })?;
        assert!(cleared, "full sync_bridge must clear live overrides");
        Ok(())
    }

    #[test]
    fn sync_bridge_live_camera_and_hover_preserve_latest_snapshot_arc_ptr_and_overlay_cache()
    -> Result<(), String> {
        let mut state = StudioState::default();
        let _ = state.evaluate_and_sync_scene().map_err(|e| e.to_string())?;
        let _ = state.cached_bvh();
        let bridge = new_shared_bridge(&state);
        let live = crate::state::ViewportLiveSlice::new(&state);

        // Hold an extra Arc clone (strong_count >= 2) just like the paint thread does.
        let snap_before = bridge
            .lock()
            .map_err(|e| e.to_string())
            .map(|g| Arc::clone(&g.latest))?;

        let (w, h) = state.viewport_size;
        for i in 0..8_u32 {
            let px = f64::from(w) * (0.38 + f64::from(i) * 0.02);
            let py = f64::from(h) * (0.42 + f64::from(i) * 0.015);
            let _ = live.hover_at_live(&bridge, px, py);
            live.orbit_by_live(4.0, -2.0);
            assert!(sync_bridge_live(&bridge, &live));
        }

        let (snap_after, live_ov) = bridge
            .lock()
            .map_err(|e| e.to_string())
            .map(|g| (Arc::clone(&g.latest), Arc::clone(&g.live_overrides)))?;
        assert!(
            Arc::ptr_eq(&snap_before, &snap_after),
            "sync_bridge_live camera/hover ticks must not clone guard.latest"
        );
        assert!(live_ov.live_revision >= 8);
        assert!(live_ov.camera.is_some());

        // CachedOverlay returns the same Arc<OverlayScene> across orbit ticks when no
        // camera-dependent 2D overlays are active.
        let mut widget = CalibrViewportWidget::new(Arc::clone(&bridge));
        let ov_before = widget.get_or_build_overlay(
            &snap_after,
            &LiveOverridesOwned::default(),
            800,
            600,
            1.0,
            false,
        );
        let ov_after = widget.get_or_build_overlay(&snap_after, &live_ov, 800, 600, 1.0, false);
        assert!(
            Arc::ptr_eq(&ov_before, &ov_after),
            "CachedOverlay must return the cached Arc<OverlayScene> on camera-only orbit ticks"
        );

        // Updating gizmo_handles bumps gizmo_live_revision and invalidates CachedOverlay while
        // still keeping guard.latest intact.
        state.open_feature_builder(crate::state::FeatureBuilderKind::Chamfer);
        let handle = *state
            .active_gizmo_handles
            .first()
            .ok_or_else(|| "missing Chamfer handle".to_owned())?;
        state.start_gizmo_drag_for_handle(handle.id, handle.kind, [400.0, 400.0]);
        live.reset_from_state(&state);
        live.seed_gizmo_context_from_state(&state);
        assert!(live.update_gizmo_drag_live(400.0, 340.0));
        assert!(sync_bridge_live(&bridge, &live));
        let (snap_gizmo, ov_gizmo_source) = bridge
            .lock()
            .map_err(|e| e.to_string())
            .map(|g| (Arc::clone(&g.latest), Arc::clone(&g.live_overrides)))?;
        assert!(ov_gizmo_source.gizmo_live_revision > live_ov.gizmo_live_revision);
        let ov_after_gizmo =
            widget.get_or_build_overlay(&snap_gizmo, &ov_gizmo_source, 800, 600, 1.0, false);
        assert!(
            !Arc::ptr_eq(&ov_after, &ov_after_gizmo),
            "CachedOverlay must rebuild when gizmo_live_revision advances"
        );
        Ok(())
    }
}
