//! CAD-first viewport engine, 256-byte GPU uniforms, SAH BVH sub-element picking,
//! engineering measurement, multi-plane sectioning, 2D sketch overlay, and software/WGSL rasterization.

pub(crate) mod bitmap_font;
pub mod bvh;
pub mod camera;
pub mod error;
pub mod gizmo;
#[cfg(feature = "wgpu")]
pub mod gpu;
pub mod measure;
pub mod overlay;
pub mod pathtrace;
pub mod pbr;
pub mod raster;
pub mod scene;
pub mod section;
pub mod theme;
pub mod uniforms;

pub use bitmap_font::ORLO_MONO_VARIABLE_TTF;
pub use bvh::{BvhTriangle, PickEntity, PickHit, RayHit, SceneBvh};
pub use camera::{
    NavAction, NavBindings, NavChord, NavModifiers, NavMouseButton, NavPreset, OrbitCamera,
    ProjectionMode, SpaceMouseDelta, StandardView,
};
pub use error::ViewError;
pub use gizmo::{GizmoHandle, GizmoKind, gizmo_handles_to_overlay_lines, pick_gizmo_handle};
#[cfg(feature = "wgpu")]
pub use gpu::types::LiveFrameOverrides;
#[cfg(feature = "wgpu")]
pub use gpu::{
    CAD_WGSL_SHADER, ComputeTilePlan, DynamicVertexBuffer, GpuBvhNode, GpuBvhTri, GpuEdgeVertex,
    GpuOverlayLine3d, GpuOverlayMeshVertex3d, GpuOverlayVertex2d, GpuOverlayVertex3d,
    GpuPtCameraUniform, GpuPtMaterial, GpuSectionCapVertex, GpuVertex, GpuViewport,
    HIDDEN_EDGE_WGSL_SHADER, MAX_UNIFORM_BODIES, MAX_UNIFORM_SELECTED_FACES, OVERLAY_WGSL_SHADER,
    PATHTRACE_COMPUTE_WGSL_SHADER, SECTION_CAP_WGSL_SHADER, SHADOW_WGSL_SHADER, SSAO_WGSL_SHADER,
    WgpuPathTracer, WgpuViewportPipeline, adapter_supports_compute_pathtrace,
    adapter_supports_storage_in_fragment, build_gpu_bvh, build_scene_overlays_gpu,
    build_scene_overlays_gpu_with_rte, cad_wgsl_shader_for_limits, next_dynamic_capacity,
    normalize_sample_count, partition_visible_bodies, plan_tdr_safe_tiles,
};
pub use measure::{
    MeasurePrecision, MeasureResult, MeasureTarget, format_distance, measure_single_target,
    measure_targets,
};
pub use overlay::{
    BadgeKind, OverlayPrimitive, OverlayScene, ToolpathMoveKind, ToolpathSegment3d,
    build_curvature_comb_lines, build_toolpath_overlay_lines, sketch_dimension_callout_geometry,
};
pub use pathtrace::{PathTraceConfig, PathTraceEnv, ProgressivePathTracer, dielectric_f0};
pub use pbr::{
    HdriEnvironment, PbrBsdfParams, aces_tonemap, aces_tonemap_channel, apply_screen_space_ao,
    eval_cook_torrance_brdf, eval_cook_torrance_brdf_ext, eval_cook_torrance_pbr,
    eval_cook_torrance_pbr_ext, fresnel_schlick, fresnel_schlick_roughness, ggx_distribution,
    ground_plane_shadow_attenuation, sample_hdri_irradiance, sample_hdri_specular,
    smith_geometry_ggx,
};
pub use raster::{
    CpuRasterScratch, RenderConfig, RenderedFrame, ViewCubeHit, ViewCubeRegion, hit_test_viewcube,
    hit_test_viewcube_region, render_scene, render_scene_rgba8_into,
};
pub use scene::{
    CadScene, DiffHighlight, DiffTag, DisplayMaterial, DrawingBalloon, DrawingBomTable,
    DrawingDatumTag, DrawingDetailMarker, DrawingDim2d, DrawingGdtFrame, DrawingSectionMarker,
    DrawingSheetRender, DrawingTitleBlock, DrawingViewRender, FeaPlotMode, FeaPostConfig,
    HoverState, OverlayLine3d, OverlayMesh3d, ScalarColorbar, SceneBody, SelectionState,
    ShadingMode, colormap_fos, next_geometry_revision, scalar_colorbar_rect,
};
pub use section::{
    ClippedTriangle, SectionPlane, SectionSet, clip_triangle_against_planes,
    compute_section_cap_segments,
};
pub use theme::{ThemeMode, ThemePalette};
pub use uniforms::{
    FrameUniforms, GpuBodyStyle, GpuSelectedFace, GridUniforms, GroundShadowUniforms,
    OverlayUniforms, SsaoUniforms,
};
