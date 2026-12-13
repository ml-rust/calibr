//! Optional `wgpu` 30 WGSL viewport shaders and multi-pass zero-readback render pipeline for Calibr.
//!
//! Matches CPU PBR/FEA/Section/SSAO/Shadow rendering modes:
//! - Procedural 4-preset Studio HDRI IBL + Cook-Torrance GGX PBR + ACES Filmic tone mapping
//! - Per-vertex FEA Von Mises scalar contour colormap
//! - Analytical 6-plane section clipping, hatched/tinted section caps, and crisp perimeter outlines
//! - Soft ground-plane contact shadow under the scene AABB
//! - 16-tap dual-ring depth-buffer Screen-Space Ambient Occlusion (SSAO) post-pass
//! - 3D overlay lines (sketch/measure/load arrows) and 2D HUD scalar colorbar legend quads

pub mod pathtrace_compute;
mod pipeline;
pub mod types;

pub use pathtrace_compute::{
    ComputeTilePlan, GpuBvhNode, GpuBvhTri, GpuPtCameraUniform, GpuPtMaterial,
    PATHTRACE_COMPUTE_WGSL_SHADER, WgpuPathTracer, adapter_supports_compute_pathtrace,
    build_gpu_bvh, plan_tdr_safe_tiles,
};
pub use pipeline::{
    CAD_WGSL_SHADER, DynamicVertexBuffer, GpuViewport, HIDDEN_EDGE_WGSL_SHADER, MAX_UNIFORM_BODIES,
    MAX_UNIFORM_SELECTED_FACES, OVERLAY_WGSL_SHADER, SECTION_CAP_WGSL_SHADER, SHADOW_WGSL_SHADER,
    SSAO_WGSL_SHADER, WgpuViewportPipeline, adapter_supports_storage_in_fragment,
    cad_wgsl_shader_for_limits, next_dynamic_capacity, normalize_sample_count,
    partition_visible_bodies,
};
pub use types::{
    GpuEdgeVertex, GpuOverlayLine3d, GpuOverlayMeshVertex3d, GpuOverlayVertex2d,
    GpuOverlayVertex3d, GpuSectionCapVertex, GpuVertex, build_overlay_2d_geometry,
    build_overlay_2d_geometry_scaled, build_scene_overlays_gpu, build_scene_overlays_gpu_with_rte,
    build_section_cap_geometry,
};
