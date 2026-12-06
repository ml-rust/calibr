//! CAD-first viewport engine, 256-byte GPU uniforms, SAH BVH sub-element picking,
//! engineering measurement, multi-plane sectioning, 2D sketch overlay, and software/WGSL rasterization.

pub mod bvh;
pub mod camera;
pub mod error;
#[cfg(feature = "wgpu")]
pub mod gpu;
pub mod measure;
pub mod overlay;
pub mod raster;
pub mod scene;
pub mod section;
pub mod theme;
pub mod uniforms;

pub use bvh::{PickEntity, PickHit, SceneBvh};
pub use camera::{
    NavAction, NavBindings, NavChord, NavModifiers, NavMouseButton, NavPreset, OrbitCamera,
    ProjectionMode, SpaceMouseDelta, StandardView,
};
pub use error::ViewError;
#[cfg(feature = "wgpu")]
pub use gpu::{CAD_WGSL_SHADER, GpuEdgeVertex, GpuVertex, WgpuViewportPipeline};
pub use measure::{
    MeasurePrecision, MeasureResult, MeasureTarget, format_distance, measure_targets,
};
pub use overlay::{BadgeKind, OverlayPrimitive, OverlayScene};
pub use raster::{RenderConfig, RenderedFrame, render_scene};
pub use scene::{
    CadScene, DiffTag, DisplayMaterial, HoverState, SceneBody, SelectionState, ShadingMode,
};
pub use section::{
    ClippedTriangle, SectionPlane, SectionSet, clip_triangle_against_planes,
    compute_section_cap_segments,
};
pub use theme::{ThemeMode, ThemePalette};
pub use uniforms::{FrameUniforms, GpuBodyStyle, GpuSelectedFace, GridUniforms};
