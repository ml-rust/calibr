//! Internal `wgpu` 30 render pipeline implementation, buffer management, and WGSL validation tests.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::num::NonZeroU64;

use calibr_model::BodyId;

use crate::camera::{norm3, sub3};
use crate::error::ViewError;
use crate::overlay::OverlayScene;
use crate::scene::{
    CadScene, DiffHighlight, DiffTag, FeaPlotMode, FeaPostConfig, ScalarColorbar, SceneBody,
    ShadingMode,
};
use crate::theme::{ThemeMode, ThemePalette};
use crate::uniforms::{
    BODY_FLAG_FASTENER, BODY_FLAG_HAS_SCALARS, BODY_FLAG_HOVERED, BODY_FLAG_SELECTED,
    BODY_FLAG_XRAY, FrameUniforms, GpuBodyStyle, GpuSelectedFace, GridUniforms,
    GroundShadowUniforms, NO_ENTITY_ID, OverlayUniforms, SsaoUniforms,
};

#[cfg(test)]
use super::types::build_overlay_2d_geometry;
use super::types::{
    EDGE_VERTEX_ATTRS, GpuEdgeVertex, GpuOverlayLine3d, GpuOverlayMeshVertex3d, GpuOverlayVertex2d,
    GpuOverlayVertex3d, GpuSectionCapVertex, GpuVertex, OVERLAY_2D_VERTEX_ATTRS,
    OVERLAY_3D_VERTEX_ATTRS, OVERLAY_MESH_3D_VERTEX_ATTRS, SECTION_CAP_VERTEX_ATTRS,
    SURFACE_VERTEX_ATTRS, build_overlay_2d_geometry_scaled, build_section_cap_geometry,
    sanitize_dpi_scale,
};

/// Main CAD surface, sharp B-Rep crease edge, and infinite metric grid WGSL shader source.
pub const CAD_WGSL_SHADER: &str = include_str!("shaders/pbr.wgsl");

/// Screen-space depth-buffer ambient occlusion (SSAO) post-pass WGSL shader source.
pub const SSAO_WGSL_SHADER: &str = include_str!("shaders/ssao.wgsl");

/// Soft ground-plane contact shadow WGSL shader source.
pub const SHADOW_WGSL_SHADER: &str = include_str!("shaders/shadow.wgsl");

/// Analytical section cap fill and perimeter outline WGSL shader source.
pub const SECTION_CAP_WGSL_SHADER: &str = include_str!("shaders/section_cap.wgsl");

/// 3D overlay line and 2D HUD scalar colorbar legend WGSL shader source.
pub const OVERLAY_WGSL_SHADER: &str = include_str!("shaders/overlay.wgsl");

/// Dashed occluded back-edge WGSL shader source for [`ShadingMode::HiddenLine`].
pub const HIDDEN_EDGE_WGSL_SHADER: &str = include_str!("shaders/hidden_edge.wgsl");

/// Bright magenta (`#FF22DD`) highlight color for open-surface free boundary edges.
const OPEN_BOUNDARY_MAGENTA: [f32; 4] = [1.0, 34.0 / 255.0, 221.0 / 255.0, 1.0];

/// Maximum number of per-body styles supported by the GLES 3.0 / WebGL2 uniform fallback path.
pub const MAX_UNIFORM_BODIES: usize = 256;

/// Maximum number of multi-selected `(body_id, face_id)` pairs supported by the GLES 3.0 / WebGL2
/// uniform fallback path (packed as `MAX_UNIFORM_SELECTED_FACES / 2` `vec4<u32>` entries).
pub const MAX_UNIFORM_SELECTED_FACES: usize = 256;

/// High bit set on [`GpuSelectedFace::face_id`] to distinguish multi-hovered faces from selected faces.
const HOVER_FACE_BIT: u32 = 0x8000_0000;

/// Byte size of the uniform fallback body-style block (`16 + 256 * 48 = 12304` bytes, `<= 16 KiB`).
const BODY_STYLE_UNIFORM_BLOCK_BYTES: u64 =
    16 + (MAX_UNIFORM_BODIES as u64) * (std::mem::size_of::<GpuBodyStyle>() as u64);

/// Byte size of the uniform fallback selected-face block (`128 * 16 = 2048` bytes, `<= 16 KiB`).
const SELECTED_FACE_UNIFORM_BLOCK_BYTES: u64 =
    (MAX_UNIFORM_SELECTED_FACES as u64) * (std::mem::size_of::<GpuSelectedFace>() as u64);

/// Minimum allocation size in bytes for a resizable [`DynamicVertexBuffer`].
const DYNAMIC_VERTEX_BUFFER_MIN_BYTES: u64 = 4096;

const STORAGE_BINDINGS_WGSL: &str = "\
@group(0) @binding(1)
var<storage, read> body_styles: array<GpuBodyStyle>;

@group(0) @binding(2)
var<storage, read> selected_faces: array<GpuSelectedFace>;";

const UNIFORM_BINDINGS_WGSL: &str = "\
struct BodyStyleUniformBlock {
    count_pad: vec4<u32>,
    styles: array<GpuBodyStyle, 256>,
};

struct SelectedFaceUniformBlock {
    pairs: array<vec4<u32>, 128>,
};

@group(0) @binding(1)
var<uniform> body_styles_ubo: BodyStyleUniformBlock;

@group(0) @binding(2)
var<uniform> selected_faces_ubo: SelectedFaceUniformBlock;";

const STORAGE_LOOKUPS_WGSL: &str = "\
fn lookup_body_style(body_id: u32) -> GpuBodyStyle {
    let n = arrayLength(&body_styles);
    for (var i: u32 = 0u; i < n; i = i + 1u) {
        if (body_styles[i].body_meta.x == body_id) {
            return body_styles[i];
        }
    }
    return GpuBodyStyle(frame.base_color, vec4<u32>(body_id, 0u, 0u, 0u), vec4<f32>(1.5, 0.0, 0.0, 0.1));
}

fn lookup_face_multi_flags(body_id: u32, face_id: u32) -> u32 {
    var flags: u32 = 0u;
    let hov_id = face_id | 2147483648u;
    let n = arrayLength(&selected_faces);
    for (var i: u32 = 0u; i < n; i = i + 1u) {
        let sf = selected_faces[i];
        if (sf.body_id == 4294967295u) {
            break;
        }
        if (sf.body_id == body_id) {
            if (sf.face_id == face_id) {
                flags = flags | 1u;
            } else if (sf.face_id == hov_id) {
                flags = flags | 2u;
            }
        }
    }
    return flags;
}";

const UNIFORM_LOOKUPS_WGSL: &str = "\
fn lookup_body_style(body_id: u32) -> GpuBodyStyle {
    let n = min(body_styles_ubo.count_pad.x, 256u);
    for (var i: u32 = 0u; i < n; i = i + 1u) {
        if (body_styles_ubo.styles[i].body_meta.x == body_id) {
            return body_styles_ubo.styles[i];
        }
    }
    return GpuBodyStyle(frame.base_color, vec4<u32>(body_id, 0u, 0u, 0u), vec4<f32>(1.5, 0.0, 0.0, 0.1));
}

fn lookup_face_multi_flags(body_id: u32, face_id: u32) -> u32 {
    var flags: u32 = 0u;
    let hov_id = face_id | 2147483648u;
    for (var i: u32 = 0u; i < 128u; i = i + 1u) {
        let pair = selected_faces_ubo.pairs[i];
        if (pair.x == 4294967295u) {
            break;
        }
        if (pair.x == body_id) {
            if (pair.y == face_id) {
                flags = flags | 1u;
            } else if (pair.y == hov_id) {
                flags = flags | 2u;
            }
        }
        if (pair.z == 4294967295u) {
            break;
        }
        if (pair.z == body_id) {
            if (pair.w == face_id) {
                flags = flags | 1u;
            } else if (pair.w == hov_id) {
                flags = flags | 2u;
            }
        }
    }
    return flags;
}";

/// Returns `true` when `limits` allows binding the fragment-stage read-only storage buffers
/// used for per-body styles and multi-face selection (`>= 2` storage buffers per shader stage).
///
/// Returns `false` on GLES 3.0 / WebGL2 downlevel adapters where fragment storage buffers are
/// unavailable (`max_storage_buffers_per_shader_stage == 0`), selecting the fixed-size uniform
/// buffer fallback path.
#[inline]
#[must_use]
pub const fn adapter_supports_storage_in_fragment(limits: &wgpu::Limits) -> bool {
    limits.max_storage_buffers_per_shader_stage >= 2 && limits.max_storage_buffer_binding_size >= 64
}

/// Returns the main CAD WGSL shader source compatible with `limits`.
///
/// Uses read-only storage buffers when [`adapter_supports_storage_in_fragment`] is `true`, and
/// substitutes fixed-size `var<uniform>` blocks on GLES 3.0 / WebGL2 downlevel devices.
#[must_use]
pub fn cad_wgsl_shader_for_limits(limits: &wgpu::Limits) -> Cow<'static, str> {
    if adapter_supports_storage_in_fragment(limits) {
        Cow::Borrowed(CAD_WGSL_SHADER)
    } else {
        // Normalize CRLF checkouts on Windows before substituting multi-line WGSL blocks.
        let normalized = CAD_WGSL_SHADER.replace("\r\n", "\n");
        Cow::Owned(
            normalized
                .replacen(STORAGE_BINDINGS_WGSL, UNIFORM_BINDINGS_WGSL, 1)
                .replacen(STORAGE_LOOKUPS_WGSL, UNIFORM_LOOKUPS_WGSL, 1),
        )
    }
}

/// Computes the next power-of-two capacity in bytes for a [`DynamicVertexBuffer`].
///
/// Returns `current_capacity` unchanged when `required_bytes <= current_capacity`
/// (avoiding reallocation), otherwise grows monotonically to at least `4096` bytes.
#[inline]
#[must_use]
pub const fn next_dynamic_capacity(required_bytes: u64, current_capacity: u64) -> u64 {
    if required_bytes <= current_capacity {
        return current_capacity;
    }
    let min_req = if required_bytes < DYNAMIC_VERTEX_BUFFER_MIN_BYTES {
        DYNAMIC_VERTEX_BUFFER_MIN_BYTES
    } else {
        required_bytes
    };
    match min_req.checked_next_power_of_two() {
        Some(cap) => cap,
        None => min_req,
    }
}

/// Persistent, monotonically growing GPU vertex buffer updated via `queue.write_buffer`
/// to eliminate per-frame `mapped_at_creation` allocation churn.
#[derive(Default)]
pub struct DynamicVertexBuffer {
    buffer: Option<wgpu::Buffer>,
    capacity_bytes: u64,
}

impl DynamicVertexBuffer {
    /// Creates an empty [`DynamicVertexBuffer`] with zero allocated GPU capacity.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buffer: None,
            capacity_bytes: 0,
        }
    }

    /// Returns the current allocated GPU buffer capacity in bytes.
    #[inline]
    #[must_use]
    pub const fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    /// Returns a reference to the backing GPU buffer if allocated.
    #[inline]
    #[must_use]
    pub fn buffer(&self) -> Option<&wgpu::Buffer> {
        self.buffer.as_ref()
    }

    /// Uploads `data` into a persistent buffer with explicit `usage`, reallocating only when
    /// `self.capacity_bytes < data.len()`.
    pub fn upload_with_usage(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        usage: wgpu::BufferUsages,
        data: &[u8],
    ) -> Option<&wgpu::Buffer> {
        if data.is_empty() {
            return None;
        }
        let aligned_len = (data.len() as u64).div_ceil(4).saturating_mul(4);
        if self.buffer.is_none() || self.capacity_bytes < aligned_len {
            let next_cap = next_dynamic_capacity(aligned_len, self.capacity_bytes);
            self.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: next_cap,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.capacity_bytes = next_cap;
        }
        if let Some(buf) = self.buffer.as_ref() {
            if data.len().is_multiple_of(4) {
                queue.write_buffer(buf, 0, data);
            } else if let Ok(padded_len) = usize::try_from(aligned_len) {
                let mut padded = Vec::with_capacity(padded_len);
                padded.extend_from_slice(data);
                padded.resize(padded_len, 0);
                queue.write_buffer(buf, 0, &padded);
            }
        }
        self.buffer.as_ref()
    }

    /// Uploads `data` into the persistent vertex buffer, reallocating only when
    /// `self.capacity_bytes < data.len()` (rounded up to 4-byte copy alignment).
    ///
    /// Returns `None` when `data` is empty.
    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        data: &[u8],
    ) -> Option<&wgpu::Buffer> {
        self.upload_with_usage(device, queue, label, wgpu::BufferUsages::VERTEX, data)
    }
}

/// Normalizes a requested MSAA `sample_count` to a supported WebGPU value (`1` or `4`).
#[inline]
#[must_use]
pub const fn normalize_sample_count(sample_count: u32) -> u32 {
    if sample_count >= 4 { 4 } else { 1 }
}

/// Partitions visible bodies in `scene` into `(opaque_ids, translucent_ids)` for two-pass
/// depth-writing opaque + alpha-blended translucent rendering (`alpha < 0.99` or X-ray selected).
///
/// Translucent bodies are sorted back-to-front by bounding-box center distance from the camera
/// eye, tie-broken deterministically by [`BodyId`].
#[must_use]
pub fn partition_visible_bodies(scene: &CadScene) -> (Vec<BodyId>, Vec<BodyId>) {
    let mut opaque = Vec::new();
    let mut translucent: Vec<(f64, BodyId)> = Vec::new();

    for (&body_id, body) in &scene.bodies {
        if !body.visible {
            continue;
        }
        let xray_sel =
            scene.selection.xray_selected && scene.selection.selected_bodies.contains(&body_id);
        let transmissive_pbr = scene.shading == ShadingMode::RealisticPbr
            && body.material.transmission > 0.01
            && body.material.metallic < 0.99;
        if body.material.opacity < 0.99
            || transmissive_pbr
            || xray_sel
            || body.diff_highlight != DiffHighlight::None
        {
            let center = body_aabb_center(body);
            let d = sub3(center, scene.camera.eye);
            let dist_sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            translucent.push((dist_sq, body_id));
        } else {
            opaque.push(body_id);
        }
    }

    translucent.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let translucent_ids = translucent.into_iter().map(|(_, id)| id).collect();
    (opaque, translucent_ids)
}

fn body_aabb_center(body: &SceneBody) -> [f64; 3] {
    let Some((bmin, bmax)) = body.local_aabb else {
        return [0.0, 0.0, 0.0];
    };
    if !bmin.iter().all(|v| v.is_finite()) || !bmax.iter().all(|v| v.is_finite()) {
        return [0.0, 0.0, 0.0];
    }
    [
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        0.5 * (bmin[2] + bmax[2]),
    ]
}

fn pack_body_styles(scene: &CadScene, uniform_limit: Option<usize>) -> Vec<GpuBodyStyle> {
    let cap = uniform_limit
        .map_or(scene.bodies.len(), |max| scene.bodies.len().min(max))
        .max(1);
    let mut styles = Vec::with_capacity(cap);
    let take_count = uniform_limit.unwrap_or(usize::MAX);
    for (&body_id, body) in scene.bodies.iter().take(take_count) {
        let mut body_flags = 0_u32;
        if scene.selection.selected_bodies.contains(&body_id) {
            body_flags |= BODY_FLAG_SELECTED;
        }
        if scene.hover.body_id == Some(body_id) {
            body_flags |= BODY_FLAG_HOVERED;
        }
        if body.is_fastener {
            body_flags |= BODY_FLAG_FASTENER;
        }
        if scene.selection.xray_selected && (body_flags & BODY_FLAG_SELECTED) != 0 {
            body_flags |= BODY_FLAG_XRAY;
        }
        if body.vertex_scalars.is_some() {
            body_flags |= BODY_FLAG_HAS_SCALARS;
        }
        let (base_color, diff_u32) = match body.diff_highlight {
            DiffHighlight::Added => ([0.18_f32, 0.82, 0.45, 0.42], 0_u32),
            DiffHighlight::Removed => ([0.92_f32, 0.25, 0.25, 0.35], 0_u32),
            DiffHighlight::None => {
                let tag_u32 = match body.diff_tag {
                    DiffTag::Unchanged => 0,
                    DiffTag::Added => 1,
                    DiffTag::Removed => 2,
                    DiffTag::Modified => 3,
                };
                (
                    [
                        body.material.base_rgb[0],
                        body.material.base_rgb[1],
                        body.material.base_rgb[2],
                        body.material.opacity,
                    ],
                    tag_u32,
                )
            }
        };
        let diff_aniso = GpuBodyStyle::pack_diff_and_aniso_u32(diff_u32, body.material.anisotropy);
        let pbr_packed =
            GpuBodyStyle::pack_pbr_u32(body.material.metallic, body.material.roughness);
        let pbr_ext = GpuBodyStyle::pack_pbr_ext(
            body.material.ior,
            body.material.transmission,
            body.material.clearcoat,
            body.material.clearcoat_roughness,
        );
        styles.push(GpuBodyStyle {
            base_color,
            meta: [
                u32::try_from(body_id.0).unwrap_or(NO_ENTITY_ID),
                body_flags,
                diff_aniso,
                pbr_packed,
            ],
            pbr_ext,
        });
    }
    if styles.is_empty() {
        styles.push(GpuBodyStyle {
            base_color: [0.76, 0.78, 0.81, 1.0],
            meta: [NO_ENTITY_ID, 0, 0, GpuBodyStyle::pack_pbr_u32(0.85, 0.32)],
            pbr_ext: GpuBodyStyle::pack_pbr_ext(1.5, 0.0, 0.0, 0.1),
        });
    }
    styles
}

fn pack_selected_faces(scene: &CadScene, uniform_limit: Option<usize>) -> Vec<GpuSelectedFace> {
    if let Some(0) = uniform_limit {
        return Vec::new();
    }
    let max_faces = uniform_limit.map_or(usize::MAX, |max| max.saturating_sub(1));
    let total_entries = scene
        .selection
        .selected_faces
        .len()
        .saturating_add(scene.selection.hovered_faces.len())
        .min(max_faces);
    let mut sel_faces = Vec::with_capacity(total_entries.max(1) + 1);
    for &(bid, fid) in scene.selection.selected_faces.iter().take(max_faces) {
        sel_faces.push(GpuSelectedFace {
            body_id: u32::try_from(bid.0).unwrap_or(NO_ENTITY_ID),
            face_id: fid.index() & !HOVER_FACE_BIT,
        });
    }
    let remaining = max_faces.saturating_sub(sel_faces.len());
    for &(bid, fid) in scene.selection.hovered_faces.iter().take(remaining) {
        sel_faces.push(GpuSelectedFace {
            body_id: u32::try_from(bid.0).unwrap_or(NO_ENTITY_ID),
            face_id: fid.index() | HOVER_FACE_BIT,
        });
    }
    sel_faces.push(GpuSelectedFace {
        body_id: NO_ENTITY_ID,
        face_id: NO_ENTITY_ID,
    });
    if let Some(max) = uniform_limit
        && !sel_faces.len().is_multiple_of(2)
        && sel_faces.len() < max
    {
        sel_faces.push(GpuSelectedFace {
            body_id: NO_ENTITY_ID,
            face_id: NO_ENTITY_ID,
        });
    }
    sel_faces
}

/// Alias for [`WgpuViewportPipeline`] matching interactive GPU viewport terminology.
pub type GpuViewport = WgpuViewportPipeline;

/// Cache key for FEA post-processing settings that affect uploaded per-body vertex/index buffers.
#[derive(Clone, Copy, PartialEq, Eq)]
struct FeaPostCacheKey {
    plot_mode: FeaPlotMode,
    fos_threshold_bits: u64,
    iso_clip_enabled: bool,
    iso_clip_min_bits: u64,
    iso_clip_max_bits: u64,
}

impl FeaPostCacheKey {
    #[inline]
    fn from_config(cfg: &FeaPostConfig) -> Self {
        Self {
            plot_mode: cfg.plot_mode,
            fos_threshold_bits: cfg.fos_threshold.to_bits(),
            iso_clip_enabled: cfg.iso_clip_enabled,
            iso_clip_min_bits: cfg.iso_clip_min.to_bits(),
            iso_clip_max_bits: cfg.iso_clip_max.to_bits(),
        }
    }
}

/// Cache key for batched 3D overlay triangle meshes (`overlay_meshes`), avoiding per-frame
/// CPU vertex packing and GPU buffer re-uploads during camera navigation.
#[derive(Clone, Copy, PartialEq, Eq)]
struct OverlayMeshCacheKey {
    overlay_revision: u64,
    rte_origin_bits: [u64; 3],
    mesh_count: usize,
    total_vertices: usize,
    total_indices: usize,
    fingerprint: u64,
}

impl OverlayMeshCacheKey {
    fn from_scene(scene: &CadScene, rte_origin: [f64; 3]) -> Self {
        const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
        let mut hash = FNV_OFFSET;
        let mut mix = |v: u64| {
            hash ^= v;
            hash = hash.wrapping_mul(FNV_PRIME);
        };
        let mut total_vertices = 0usize;
        let mut total_indices = 0usize;
        for mesh in &scene.overlay_meshes {
            total_vertices = total_vertices.saturating_add(mesh.positions.len());
            total_indices = total_indices.saturating_add(mesh.indices.len());
            mix(mesh.positions.len() as u64);
            mix(mesh.normals.len() as u64);
            mix(mesh.indices.len() as u64);
            for c in mesh.color {
                mix(u64::from(c.to_bits()));
            }
            if let Some(&first) = mesh.positions.first() {
                for coord in first {
                    mix(coord.to_bits());
                }
            }
            if let Some(&last) = mesh.positions.last() {
                for coord in last {
                    mix(coord.to_bits());
                }
            }
            if let Some(&first_idx) = mesh.indices.first() {
                for idx in first_idx {
                    mix(u64::from(idx));
                }
            }
            if let Some(&last_idx) = mesh.indices.last() {
                for idx in last_idx {
                    mix(u64::from(idx));
                }
            }
        }
        Self {
            overlay_revision: scene.overlay_revision,
            rte_origin_bits: [
                rte_origin[0].to_bits(),
                rte_origin[1].to_bits(),
                rte_origin[2].to_bits(),
            ],
            mesh_count: scene.overlay_meshes.len(),
            total_vertices,
            total_indices,
            fingerprint: hash,
        }
    }
}

/// Cached per-body GPU vertex, index, and edge buffers for zero-rebuild camera navigation.
struct BodyGpuBuffers {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    edge_buffer: Option<wgpu::Buffer>,
    edge_vertex_count: u32,
    open_boundary_buffer: Option<wgpu::Buffer>,
    open_boundary_vertex_count: u32,
    geometry_revision: u64,
    tri_count: usize,
    edge_count: usize,
    open_boundary_edge_count: usize,
    vertex_count: usize,
    has_scalars: bool,
    scalar_range: (u32, u32),
    fea_post_key: FeaPostCacheKey,
}

/// Compiled `wgpu` 30 CAD surface, sharp-edge, infinite-grid, ground-shadow, section-cap,
/// SSAO, and 2D/3D overlay render pipelines supporting zero-readback rendering directly
/// into a target [`wgpu::TextureView`].
pub struct WgpuViewportPipeline {
    /// Compiled main CAD PBR/edge/grid WGSL shader module.
    pub shader: wgpu::ShaderModule,
    /// Compiled SSAO post-pass WGSL shader module.
    pub ssao_shader: wgpu::ShaderModule,
    /// Compiled soft ground-plane contact shadow WGSL shader module.
    pub shadow_shader: wgpu::ShaderModule,
    /// Compiled analytical section cap and outline WGSL shader module.
    pub section_cap_shader: wgpu::ShaderModule,
    /// Compiled 2D/3D overlay and colorbar WGSL shader module.
    pub overlay_shader: wgpu::ShaderModule,
    /// Compiled dashed occluded back-edge WGSL shader module for [`ShadingMode::HiddenLine`].
    pub hidden_edge_shader: wgpu::ShaderModule,
    /// Bind group layout binding [`FrameUniforms`], [`GpuBodyStyle`], [`GpuSelectedFace`], and [`GridUniforms`].
    pub bind_group_layout: wgpu::BindGroupLayout,
    /// Shared pipeline layout for main surface, edge, and grid passes.
    pub pipeline_layout: wgpu::PipelineLayout,
    /// Opaque surface triangle pipeline (`vs_main` / `fs_main`, `depth_write_enabled: true`).
    pub surface_pipeline: wgpu::RenderPipeline,
    /// Translucent surface triangle pipeline (`vs_main` / `fs_main`, `depth_write_enabled: false`, alpha blending).
    pub translucent_surface_pipeline: wgpu::RenderPipeline,
    /// Depth-biased sharp edge line pipeline (`vs_edge` / `fs_edge`).
    pub edge_pipeline: wgpu::RenderPipeline,
    /// Dashed occluded back-edge line pipeline (`vs_hidden_edge` / `fs_hidden_edge`, `CompareFunction::Greater`).
    pub hidden_edge_pipeline: wgpu::RenderPipeline,
    /// Fullscreen vertical studio sky gradient pipeline (`vs_sky` / `fs_sky`).
    pub sky_pipeline: wgpu::RenderPipeline,
    /// Workplane-aligned infinite grid pipeline (`vs_grid` / `fs_grid`).
    pub grid_pipeline: wgpu::RenderPipeline,
    /// Soft ground-plane contact shadow pipeline (`vs_shadow` / `fs_shadow`).
    pub shadow_pipeline: wgpu::RenderPipeline,
    /// Analytical section cap fill pipeline (`vs_section_cap` / `fs_section_cap`).
    pub section_cap_pipeline: wgpu::RenderPipeline,
    /// Analytical section cap perimeter outline pipeline (`vs_section_outline` / `fs_section_outline`).
    pub section_outline_pipeline: wgpu::RenderPipeline,
    /// Screen-space ambient occlusion post-pass pipeline (`vs_ssao` / `fs_ssao`).
    pub ssao_pipeline: wgpu::RenderPipeline,
    /// 3D RTE overlay line pipeline (`vs_overlay_3d` / `fs_overlay`).
    pub overlay_3d_pipeline: wgpu::RenderPipeline,
    /// Opaque 3D RTE shaded overlay mesh pipeline (`vs_overlay_mesh_3d` / `fs_overlay_mesh_3d`).
    pub overlay_mesh_opaque_pipeline: wgpu::RenderPipeline,
    /// Translucent 3D RTE shaded overlay mesh pipeline (`depth_write_enabled: false`, alpha blending).
    pub overlay_mesh_translucent_pipeline: wgpu::RenderPipeline,
    /// 2D pixel-space HUD quad and colorbar pipeline (`vs_overlay_2d` / `fs_overlay`).
    pub overlay_2d_quad_pipeline: wgpu::RenderPipeline,
    /// 2D pixel-space HUD line pipeline (`vs_overlay_2d` / `fs_overlay`).
    pub overlay_2d_line_pipeline: wgpu::RenderPipeline,
    /// Uniform GPU buffer storing the 256-byte [`FrameUniforms`].
    pub uniform_buffer: wgpu::Buffer,
    /// Storage GPU buffer storing per-body [`GpuBodyStyle`] entries.
    pub body_style_buffer: wgpu::Buffer,
    /// Storage GPU buffer storing multi-selected [`GpuSelectedFace`] pairs.
    pub selected_face_buffer: wgpu::Buffer,
    /// Uniform GPU buffer storing the 128-byte [`GridUniforms`].
    pub grid_uniform_buffer: wgpu::Buffer,
    /// Uniform GPU buffer storing the 64-byte [`GroundShadowUniforms`].
    pub shadow_uniform_buffer: wgpu::Buffer,
    /// Uniform GPU buffer storing the 32-byte [`SsaoUniforms`].
    pub ssao_uniform_buffer: wgpu::Buffer,
    /// Uniform GPU buffer storing the 16-byte [`OverlayUniforms`].
    pub overlay_uniform_buffer: wgpu::Buffer,
    /// Bound uniform and storage group for `@group(0)` of the main CAD pipelines.
    pub bind_group: wgpu::BindGroup,
    shadow_bind_group: wgpu::BindGroup,
    section_cap_bind_group: wgpu::BindGroup,
    ssao_bind_group_layout: wgpu::BindGroupLayout,
    ssao_bind_group: Option<wgpu::BindGroup>,
    overlay_bind_group: wgpu::BindGroup,
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    sample_count: u32,
    msaa_color_texture: Option<wgpu::Texture>,
    msaa_color_view: Option<wgpu::TextureView>,
    msaa_size: (u32, u32),
    depth_texture: Option<wgpu::Texture>,
    depth_view: Option<wgpu::TextureView>,
    depth_size: (u32, u32),
    body_style_capacity: usize,
    selected_face_capacity: usize,
    use_storage_buffers: bool,
    rte_origin: [f64; 3],
    body_buffers: BTreeMap<BodyId, BodyGpuBuffers>,
    cap_tri_vbo: DynamicVertexBuffer,
    cap_outline_vbo: DynamicVertexBuffer,
    overlay_3d_vbo: DynamicVertexBuffer,
    overlay_mesh_opaque_vbo: DynamicVertexBuffer,
    overlay_mesh_opaque_ibo: DynamicVertexBuffer,
    overlay_mesh_translucent_vbo: DynamicVertexBuffer,
    overlay_mesh_translucent_ibo: DynamicVertexBuffer,
    overlay_mesh_cache_key: Option<OverlayMeshCacheKey>,
    overlay_mesh_opaque_idx_count: u32,
    overlay_mesh_translucent_idx_count: u32,
    hud_quad_vbo: DynamicVertexBuffer,
    hud_line_vbo: DynamicVertexBuffer,
    dpi_scale: f32,
}

impl WgpuViewportPipeline {
    /// Compiles all WGSL shader modules and builds surface, edge, grid, ground-shadow,
    /// section-cap, SSAO, and 2D/3D overlay pipelines on `device`.
    #[allow(clippy::too_many_lines)]
    pub fn new(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> Self {
        let device_limits = device.limits();
        let use_storage_buffers = adapter_supports_storage_in_fragment(&device_limits);
        let cad_shader_src = cad_wgsl_shader_for_limits(&device_limits);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("calibr_cad_pbr_shader"),
            source: wgpu::ShaderSource::Wgsl(cad_shader_src),
        });
        let ssao_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("calibr_cad_ssao_shader"),
            source: wgpu::ShaderSource::Wgsl(SSAO_WGSL_SHADER.into()),
        });
        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("calibr_cad_shadow_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_WGSL_SHADER.into()),
        });
        let section_cap_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("calibr_cad_section_cap_shader"),
            source: wgpu::ShaderSource::Wgsl(SECTION_CAP_WGSL_SHADER.into()),
        });
        let overlay_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("calibr_cad_overlay_shader"),
            source: wgpu::ShaderSource::Wgsl(OVERLAY_WGSL_SHADER.into()),
        });
        let hidden_edge_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("calibr_cad_hidden_edge_shader"),
            source: wgpu::ShaderSource::Wgsl(HIDDEN_EDGE_WGSL_SHADER.into()),
        });

        let uniform_size = std::mem::size_of::<FrameUniforms>() as u64;
        let body_style_size = std::mem::size_of::<GpuBodyStyle>() as u64;
        let selected_face_size = std::mem::size_of::<GpuSelectedFace>() as u64;
        let grid_uniform_size = std::mem::size_of::<GridUniforms>() as u64;
        let shadow_uniform_size = std::mem::size_of::<GroundShadowUniforms>() as u64;
        let ssao_uniform_size = std::mem::size_of::<SsaoUniforms>() as u64;
        let overlay_uniform_size = std::mem::size_of::<OverlayUniforms>() as u64;

        let (body_style_bgl_entry, selected_face_bgl_entry) = if use_storage_buffers {
            (
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(body_style_size),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(selected_face_size),
                    },
                    count: None,
                },
            )
        } else {
            (
                uniform_bgl_entry(
                    1,
                    wgpu::ShaderStages::FRAGMENT,
                    BODY_STYLE_UNIFORM_BLOCK_BYTES,
                ),
                uniform_bgl_entry(
                    2,
                    wgpu::ShaderStages::FRAGMENT,
                    SELECTED_FACE_UNIFORM_BLOCK_BYTES,
                ),
            )
        };

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("calibr_cad_bgl"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT, uniform_size),
                body_style_bgl_entry,
                selected_face_bgl_entry,
                uniform_bgl_entry(3, wgpu::ShaderStages::VERTEX_FRAGMENT, grid_uniform_size),
            ],
        });

        let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("calibr_cad_shadow_bgl"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT, uniform_size),
                uniform_bgl_entry(1, wgpu::ShaderStages::FRAGMENT, grid_uniform_size),
                uniform_bgl_entry(2, wgpu::ShaderStages::FRAGMENT, shadow_uniform_size),
            ],
        });

        let section_cap_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("calibr_cad_section_cap_bgl"),
            entries: &[uniform_bgl_entry(
                0,
                wgpu::ShaderStages::VERTEX_FRAGMENT,
                uniform_size,
            )],
        });

        let ssao_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("calibr_cad_ssao_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    uniform_bgl_entry(1, wgpu::ShaderStages::FRAGMENT, ssao_uniform_size),
                ],
            });

        let overlay_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("calibr_cad_overlay_bgl"),
            entries: &[
                uniform_bgl_entry(
                    0,
                    wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    uniform_size,
                ),
                uniform_bgl_entry(1, wgpu::ShaderStages::VERTEX, overlay_uniform_size),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("calibr_cad_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let shadow_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("calibr_cad_shadow_pipeline_layout"),
                bind_group_layouts: &[Some(&shadow_bgl)],
                immediate_size: 0,
            });
        let section_cap_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("calibr_cad_section_cap_pipeline_layout"),
                bind_group_layouts: &[Some(&section_cap_bgl)],
                immediate_size: 0,
            });
        let ssao_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("calibr_cad_ssao_pipeline_layout"),
            bind_group_layouts: &[Some(&ssao_bind_group_layout)],
            immediate_size: 0,
        });
        let overlay_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("calibr_cad_overlay_pipeline_layout"),
                bind_group_layouts: &[Some(&overlay_bgl)],
                immediate_size: 0,
            });

        let samples = normalize_sample_count(sample_count);
        let alpha_target = [Some(wgpu::ColorTargetState {
            format: color_format,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        })];

        let surface_pipeline = build_pipeline(
            device,
            "calibr_cad_surface_pipeline",
            &pipeline_layout,
            &shader,
            "vs_main",
            "fs_main",
            &[Some(Self::vertex_layout())],
            wgpu::PrimitiveTopology::TriangleList,
            Some((depth_format, true, wgpu::CompareFunction::LessEqual)),
            samples,
            &alpha_target,
        );
        let translucent_surface_pipeline = build_pipeline(
            device,
            "calibr_cad_translucent_surface_pipeline",
            &pipeline_layout,
            &shader,
            "vs_main",
            "fs_main",
            &[Some(Self::vertex_layout())],
            wgpu::PrimitiveTopology::TriangleList,
            Some((depth_format, false, wgpu::CompareFunction::LessEqual)),
            samples,
            &alpha_target,
        );
        let edge_pipeline = build_pipeline(
            device,
            "calibr_cad_edge_pipeline",
            &pipeline_layout,
            &shader,
            "vs_edge",
            "fs_edge",
            &[Some(Self::edge_vertex_layout())],
            wgpu::PrimitiveTopology::LineList,
            Some((depth_format, false, wgpu::CompareFunction::LessEqual)),
            samples,
            &alpha_target,
        );
        let hidden_edge_pipeline = build_pipeline(
            device,
            "calibr_cad_hidden_edge_pipeline",
            &pipeline_layout,
            &hidden_edge_shader,
            "vs_hidden_edge",
            "fs_hidden_edge",
            &[Some(Self::edge_vertex_layout())],
            wgpu::PrimitiveTopology::LineList,
            Some((depth_format, false, wgpu::CompareFunction::Greater)),
            samples,
            &alpha_target,
        );
        let sky_pipeline = build_pipeline(
            device,
            "calibr_cad_sky_pipeline",
            &pipeline_layout,
            &shader,
            "vs_sky",
            "fs_sky",
            &[],
            wgpu::PrimitiveTopology::TriangleList,
            Some((depth_format, false, wgpu::CompareFunction::Always)),
            samples,
            &alpha_target,
        );
        let grid_pipeline = build_pipeline(
            device,
            "calibr_cad_grid_pipeline",
            &pipeline_layout,
            &shader,
            "vs_grid",
            "fs_grid",
            &[],
            wgpu::PrimitiveTopology::TriangleList,
            Some((depth_format, false, wgpu::CompareFunction::LessEqual)),
            samples,
            &alpha_target,
        );
        let shadow_pipeline = build_pipeline(
            device,
            "calibr_cad_shadow_pipeline",
            &shadow_pipeline_layout,
            &shadow_shader,
            "vs_shadow",
            "fs_shadow",
            &[],
            wgpu::PrimitiveTopology::TriangleList,
            Some((depth_format, false, wgpu::CompareFunction::LessEqual)),
            samples,
            &alpha_target,
        );
        let section_cap_pipeline = build_pipeline(
            device,
            "calibr_cad_section_cap_pipeline",
            &section_cap_pipeline_layout,
            &section_cap_shader,
            "vs_section_cap",
            "fs_section_cap",
            &[Some(Self::section_cap_vertex_layout())],
            wgpu::PrimitiveTopology::TriangleList,
            Some((depth_format, true, wgpu::CompareFunction::LessEqual)),
            samples,
            &alpha_target,
        );
        let section_outline_pipeline = build_pipeline(
            device,
            "calibr_cad_section_outline_pipeline",
            &section_cap_pipeline_layout,
            &section_cap_shader,
            "vs_section_outline",
            "fs_section_outline",
            &[Some(Self::section_cap_vertex_layout())],
            wgpu::PrimitiveTopology::LineList,
            Some((depth_format, false, wgpu::CompareFunction::LessEqual)),
            samples,
            &alpha_target,
        );
        let ssao_pipeline = build_pipeline(
            device,
            "calibr_cad_ssao_pipeline",
            &ssao_pipeline_layout,
            &ssao_shader,
            "vs_ssao",
            "fs_ssao",
            &[],
            wgpu::PrimitiveTopology::TriangleList,
            None,
            samples,
            &alpha_target,
        );
        let overlay_3d_pipeline = build_pipeline(
            device,
            "calibr_cad_overlay_3d_pipeline",
            &overlay_pipeline_layout,
            &overlay_shader,
            "vs_overlay_3d",
            "fs_overlay",
            &[Some(Self::overlay_3d_vertex_layout())],
            wgpu::PrimitiveTopology::LineList,
            Some((depth_format, false, wgpu::CompareFunction::LessEqual)),
            samples,
            &alpha_target,
        );
        let overlay_mesh_opaque_pipeline = build_pipeline(
            device,
            "calibr_cad_overlay_mesh_opaque_pipeline",
            &overlay_pipeline_layout,
            &overlay_shader,
            "vs_overlay_mesh_3d",
            "fs_overlay_mesh_3d",
            &[Some(Self::overlay_mesh_3d_vertex_layout())],
            wgpu::PrimitiveTopology::TriangleList,
            Some((depth_format, true, wgpu::CompareFunction::LessEqual)),
            samples,
            &alpha_target,
        );
        let overlay_mesh_translucent_pipeline = build_pipeline(
            device,
            "calibr_cad_overlay_mesh_translucent_pipeline",
            &overlay_pipeline_layout,
            &overlay_shader,
            "vs_overlay_mesh_3d",
            "fs_overlay_mesh_3d",
            &[Some(Self::overlay_mesh_3d_vertex_layout())],
            wgpu::PrimitiveTopology::TriangleList,
            Some((depth_format, false, wgpu::CompareFunction::LessEqual)),
            samples,
            &alpha_target,
        );
        let overlay_2d_quad_pipeline = build_pipeline(
            device,
            "calibr_cad_overlay_2d_quad_pipeline",
            &overlay_pipeline_layout,
            &overlay_shader,
            "vs_overlay_2d",
            "fs_overlay",
            &[Some(Self::overlay_2d_vertex_layout())],
            wgpu::PrimitiveTopology::TriangleList,
            None,
            samples,
            &alpha_target,
        );
        let overlay_2d_line_pipeline = build_pipeline(
            device,
            "calibr_cad_overlay_2d_line_pipeline",
            &overlay_pipeline_layout,
            &overlay_shader,
            "vs_overlay_2d",
            "fs_overlay",
            &[Some(Self::overlay_2d_vertex_layout())],
            wgpu::PrimitiveTopology::LineList,
            None,
            samples,
            &alpha_target,
        );

        let uniform_buffer =
            create_uniform_buffer(device, "calibr_cad_frame_uniforms", uniform_size);
        let (body_style_capacity, body_style_buffer, selected_face_capacity, selected_face_buffer) =
            if use_storage_buffers {
                let bs_cap = 32;
                let bs_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("calibr_cad_body_styles"),
                    size: (bs_cap as u64) * body_style_size,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let sf_cap = 64;
                let sf_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("calibr_cad_selected_faces"),
                    size: (sf_cap as u64) * selected_face_size,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                (bs_cap, bs_buf, sf_cap, sf_buf)
            } else {
                let bs_buf = create_uniform_buffer(
                    device,
                    "calibr_cad_body_styles_ubo",
                    BODY_STYLE_UNIFORM_BLOCK_BYTES,
                );
                let sf_buf = create_uniform_buffer(
                    device,
                    "calibr_cad_selected_faces_ubo",
                    SELECTED_FACE_UNIFORM_BLOCK_BYTES,
                );
                (
                    MAX_UNIFORM_BODIES,
                    bs_buf,
                    MAX_UNIFORM_SELECTED_FACES,
                    sf_buf,
                )
            };
        let grid_uniform_buffer =
            create_uniform_buffer(device, "calibr_cad_grid_uniforms", grid_uniform_size);
        let shadow_uniform_buffer =
            create_uniform_buffer(device, "calibr_cad_shadow_uniforms", shadow_uniform_size);
        let ssao_uniform_buffer =
            create_uniform_buffer(device, "calibr_cad_ssao_uniforms", ssao_uniform_size);
        let overlay_uniform_buffer =
            create_uniform_buffer(device, "calibr_cad_overlay_uniforms", overlay_uniform_size);

        let bind_group = Self::create_bind_group(
            device,
            &bind_group_layout,
            &uniform_buffer,
            &body_style_buffer,
            &selected_face_buffer,
            &grid_uniform_buffer,
        );
        let shadow_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("calibr_cad_shadow_bg"),
            layout: &shadow_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: grid_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: shadow_uniform_buffer.as_entire_binding(),
                },
            ],
        });
        let section_cap_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("calibr_cad_section_cap_bg"),
            layout: &section_cap_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        let overlay_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("calibr_cad_overlay_bg"),
            layout: &overlay_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: overlay_uniform_buffer.as_entire_binding(),
                },
            ],
        });

        Self {
            shader,
            ssao_shader,
            shadow_shader,
            section_cap_shader,
            overlay_shader,
            hidden_edge_shader,
            bind_group_layout,
            pipeline_layout,
            surface_pipeline,
            translucent_surface_pipeline,
            edge_pipeline,
            hidden_edge_pipeline,
            sky_pipeline,
            grid_pipeline,
            shadow_pipeline,
            section_cap_pipeline,
            section_outline_pipeline,
            ssao_pipeline,
            overlay_3d_pipeline,
            overlay_mesh_opaque_pipeline,
            overlay_mesh_translucent_pipeline,
            overlay_2d_quad_pipeline,
            overlay_2d_line_pipeline,
            uniform_buffer,
            body_style_buffer,
            selected_face_buffer,
            grid_uniform_buffer,
            shadow_uniform_buffer,
            ssao_uniform_buffer,
            overlay_uniform_buffer,
            bind_group,
            shadow_bind_group,
            section_cap_bind_group,
            ssao_bind_group_layout,
            ssao_bind_group: None,
            overlay_bind_group,
            color_format,
            depth_format,
            sample_count: samples,
            msaa_color_texture: None,
            msaa_color_view: None,
            msaa_size: (0, 0),
            depth_texture: None,
            depth_view: None,
            depth_size: (0, 0),
            body_style_capacity,
            selected_face_capacity,
            use_storage_buffers,
            rte_origin: [0.0, 0.0, 0.0],
            body_buffers: BTreeMap::new(),
            cap_tri_vbo: DynamicVertexBuffer::new(),
            cap_outline_vbo: DynamicVertexBuffer::new(),
            overlay_3d_vbo: DynamicVertexBuffer::new(),
            overlay_mesh_opaque_vbo: DynamicVertexBuffer::new(),
            overlay_mesh_opaque_ibo: DynamicVertexBuffer::new(),
            overlay_mesh_translucent_vbo: DynamicVertexBuffer::new(),
            overlay_mesh_translucent_ibo: DynamicVertexBuffer::new(),
            overlay_mesh_cache_key: None,
            overlay_mesh_opaque_idx_count: 0,
            overlay_mesh_translucent_idx_count: 0,
            hud_quad_vbo: DynamicVertexBuffer::new(),
            hud_line_vbo: DynamicVertexBuffer::new(),
            dpi_scale: 1.0,
        }
    }

    /// Sets the HiDPI/UI scale factor applied to screen-space 2D HUD overlays (ViewCube, triad, colorbar, labels).
    pub fn set_dpi_scale(&mut self, scale: f32) {
        self.dpi_scale = sanitize_dpi_scale(scale);
    }

    fn create_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform_buffer: &wgpu::Buffer,
        body_style_buffer: &wgpu::Buffer,
        selected_face_buffer: &wgpu::Buffer,
        grid_uniform_buffer: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("calibr_cad_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: body_style_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: selected_face_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: grid_uniform_buffer.as_entire_binding(),
                },
            ],
        })
    }

    /// Returns the vertex buffer layout matching [`GpuVertex`] (`48`-byte stride).
    #[inline]
    pub const fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &SURFACE_VERTEX_ATTRS,
        }
    }

    /// Returns the vertex buffer layout matching [`GpuEdgeVertex`] (`12`-byte stride).
    #[inline]
    pub const fn edge_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuEdgeVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &EDGE_VERTEX_ATTRS,
        }
    }

    /// Returns the vertex buffer layout matching [`GpuSectionCapVertex`] (`56`-byte stride).
    #[inline]
    pub const fn section_cap_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuSectionCapVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &SECTION_CAP_VERTEX_ATTRS,
        }
    }

    /// Returns the vertex buffer layout matching [`GpuOverlayVertex3d`] (`28`-byte stride).
    #[inline]
    pub const fn overlay_3d_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuOverlayVertex3d>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &OVERLAY_3D_VERTEX_ATTRS,
        }
    }

    /// Returns the vertex buffer layout matching [`GpuOverlayMeshVertex3d`] (`40`-byte stride).
    #[inline]
    pub const fn overlay_mesh_3d_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuOverlayMeshVertex3d>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &OVERLAY_MESH_3D_VERTEX_ATTRS,
        }
    }

    /// Returns the vertex buffer layout matching [`GpuOverlayVertex2d`] (`28`-byte stride).
    #[inline]
    pub const fn overlay_2d_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuOverlayVertex2d>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &OVERLAY_2D_VERTEX_ATTRS,
        }
    }

    /// Uploads the 256-byte `uniforms` struct into `self.uniform_buffer` via `queue`.
    #[inline]
    pub fn write_uniforms(&self, queue: &wgpu::Queue, uniforms: &FrameUniforms) {
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(uniforms));
    }

    /// Returns the active MSAA sample count (`1` or `4`).
    #[inline]
    #[must_use]
    pub const fn sample_count(&self) -> u32 {
        self.sample_count
    }

    /// Returns `true` when this pipeline binds fragment storage buffers for body styles and
    /// multi-face selection, or `false` when using the GLES 3.0 / WebGL2 uniform fallback.
    #[inline]
    #[must_use]
    pub const fn uses_storage_buffers(&self) -> bool {
        self.use_storage_buffers
    }

    /// Ensures the internal multisampled color attachment matches `width x height` when `sample_count == 4`.
    pub fn ensure_msaa_color_texture(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if self.sample_count <= 1 {
            self.msaa_color_texture = None;
            self.msaa_color_view = None;
            self.msaa_size = (0, 0);
            return;
        }
        if self.msaa_size == (width, height) && self.msaa_color_view.is_some() {
            return;
        }
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("calibr_cad_msaa_color_texture"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: self.sample_count,
            dimension: wgpu::TextureDimension::D2,
            format: self.color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.msaa_color_texture = Some(tex);
        self.msaa_color_view = Some(view);
        self.msaa_size = (width, height);
    }

    /// Ensures the internal `Depth32Float` attachment matches `width x height` and updates the SSAO bind group.
    pub fn ensure_depth_texture(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if self.depth_size == (width, height) && self.depth_view.is_some() {
            return;
        }
        let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
        if self.sample_count == 1 {
            usage |= wgpu::TextureUsages::TEXTURE_BINDING;
        }
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("calibr_cad_depth_texture"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: self.sample_count,
            dimension: wgpu::TextureDimension::D2,
            format: self.depth_format,
            usage,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.ssao_bind_group = if self.sample_count == 1 {
            Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("calibr_cad_ssao_bg"),
                layout: &self.ssao_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.ssao_uniform_buffer.as_entire_binding(),
                    },
                ],
            }))
        } else {
            None
        };
        self.depth_texture = Some(tex);
        self.depth_view = Some(view);
        self.depth_size = (width, height);
    }

    /// Drops all cached per-body GPU geometry buffers, forcing re-upload on the next frame.
    pub fn clear_body_buffers(&mut self) {
        self.body_buffers.clear();
        self.overlay_mesh_cache_key = None;
        self.overlay_mesh_opaque_idx_count = 0;
        self.overlay_mesh_translucent_idx_count = 0;
    }

    /// Synchronizes per-body vertex/index/edge buffers and style/selection storage buffers.
    fn sync_scene_buffers(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, scene: &CadScene) {
        let eye_drift = norm3(sub3(scene.camera.eye, self.rte_origin));
        if eye_drift > 10_000.0 {
            self.rte_origin = scene.camera.target;
            self.body_buffers.clear();
        }

        self.body_buffers
            .retain(|id, _| scene.bodies.contains_key(id));

        let legend_bits = scene.scalar_legend.as_ref().map_or((0_u32, 0_u32), |l| {
            (l.min_val.to_bits(), l.max_val.to_bits())
        });
        let fea_post_key = FeaPostCacheKey::from_config(&scene.fea_post);

        for (&body_id, body) in &scene.bodies {
            let has_scalars = body.vertex_scalars.is_some();
            let needs_upload = self.body_buffers.get(&body_id).is_none_or(|buf| {
                buf.geometry_revision != body.geometry_revision
                    || buf.tri_count != body.mesh.welded_triangles.len()
                    || buf.edge_count != body.mesh.edges.len()
                    || buf.open_boundary_edge_count != body.open_boundary_edges.len()
                    || buf.vertex_count != body.mesh.welded_positions.len()
                    || buf.has_scalars != has_scalars
                    || (has_scalars
                        && (buf.scalar_range != legend_bits || buf.fea_post_key != fea_post_key))
            });
            if needs_upload
                && let Some(gpu_buf) = build_body_gpu_buffers(
                    device,
                    body,
                    self.rte_origin,
                    scene.scalar_legend.as_ref(),
                    legend_bits,
                    &scene.fea_post,
                    fea_post_key,
                )
            {
                self.body_buffers.insert(body_id, gpu_buf);
            }
        }

        // Pack per-body material, PBR metallic/roughness, FEA scalar flag, and selection flags,
        // plus selected (body_id, face_id) pairs terminated by a sentinel entry.
        let (style_limit, face_limit) = if self.use_storage_buffers {
            (None, None)
        } else {
            (Some(MAX_UNIFORM_BODIES), Some(MAX_UNIFORM_SELECTED_FACES))
        };
        let styles = pack_body_styles(scene, style_limit);
        let sel_faces = pack_selected_faces(scene, face_limit);

        if self.use_storage_buffers {
            let mut rebuild_bg = false;
            if styles.len() > self.body_style_capacity {
                let next_cap = styles
                    .len()
                    .checked_next_power_of_two()
                    .unwrap_or(styles.len())
                    .max(32);
                self.body_style_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("calibr_cad_body_styles"),
                    size: (next_cap as u64) * (std::mem::size_of::<GpuBodyStyle>() as u64),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.body_style_capacity = next_cap;
                rebuild_bg = true;
            }
            if sel_faces.len() > self.selected_face_capacity {
                let next_cap = sel_faces
                    .len()
                    .checked_next_power_of_two()
                    .unwrap_or(sel_faces.len())
                    .max(64);
                self.selected_face_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("calibr_cad_selected_faces"),
                    size: (next_cap as u64) * (std::mem::size_of::<GpuSelectedFace>() as u64),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.selected_face_capacity = next_cap;
                rebuild_bg = true;
            }
            if rebuild_bg {
                self.bind_group = Self::create_bind_group(
                    device,
                    &self.bind_group_layout,
                    &self.uniform_buffer,
                    &self.body_style_buffer,
                    &self.selected_face_buffer,
                    &self.grid_uniform_buffer,
                );
            }

            queue.write_buffer(&self.body_style_buffer, 0, bytemuck::cast_slice(&styles));
            queue.write_buffer(
                &self.selected_face_buffer,
                0,
                bytemuck::cast_slice(&sel_faces),
            );
        } else {
            let style_count = styles.len().min(MAX_UNIFORM_BODIES);
            let count_pad = [u32::try_from(style_count).unwrap_or(0), 0, 0, 0];
            queue.write_buffer(&self.body_style_buffer, 0, bytemuck::bytes_of(&count_pad));
            queue.write_buffer(
                &self.body_style_buffer,
                16,
                bytemuck::cast_slice(&styles[..style_count]),
            );
            queue.write_buffer(
                &self.selected_face_buffer,
                0,
                bytemuck::cast_slice(&sel_faces),
            );
        }
    }

    /// Encodes and submits a full CAD render pass directly into `target_view` with zero CPU pixel readback.
    ///
    /// # Errors
    ///
    /// Returns [`ViewError::InvalidViewport`] when `width` or `height` is zero.
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_texture_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        scene: &CadScene,
        theme: ThemeMode,
    ) -> Result<(), ViewError> {
        self.render_to_texture_view_with_overlay(
            device,
            queue,
            target_view,
            width,
            height,
            scene,
            theme,
            None,
            &[],
        )
    }

    /// Encodes and submits the full multi-pass CAD viewport (surfaces, analytical section caps,
    /// sharp edges, soft ground shadow, infinite grid, 3D overlay lines, depth-buffer SSAO, and
    /// 2D HUD overlays/colorbar) directly into `target_view`.
    ///
    /// # Errors
    ///
    /// Returns [`ViewError::InvalidViewport`] when `width` or `height` is zero.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn render_to_texture_view_with_overlay(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        scene: &CadScene,
        theme: ThemeMode,
        overlay: Option<&OverlayScene>,
        overlay_3d_lines: &[GpuOverlayLine3d],
    ) -> Result<(), ViewError> {
        if width == 0 || height == 0 {
            return Err(ViewError::InvalidViewport(width, height));
        }

        self.ensure_msaa_color_texture(device, width, height);
        self.ensure_depth_texture(device, width, height);
        self.sync_scene_buffers(device, queue, scene);

        let aspect = f64::from(width) / f64::from(height);
        let mut frame_uniforms =
            FrameUniforms::from_scene_state(scene, self.rte_origin, aspect, None);
        let palette = ThemePalette::for_mode(theme);
        frame_uniforms.wire_color = palette.crease;
        if theme == ThemeMode::Light {
            frame_uniforms.render_params[2] |= crate::uniforms::FLAG_LIGHT_THEME;
            frame_uniforms.light_dir_ambient[3] = 0.30;
        } else {
            frame_uniforms.render_params[2] &= !crate::uniforms::FLAG_LIGHT_THEME;
            frame_uniforms.light_dir_ambient[3] = 0.24;
        }
        self.write_uniforms(queue, &frame_uniforms);

        let grid_uniforms = GridUniforms::from_scene_state(scene, self.rte_origin, aspect, theme);
        queue.write_buffer(
            &self.grid_uniform_buffer,
            0,
            bytemuck::bytes_of(&grid_uniforms),
        );

        let shadow_uniforms = GroundShadowUniforms::from_scene_state(scene, self.rte_origin);
        queue.write_buffer(
            &self.shadow_uniform_buffer,
            0,
            bytemuck::bytes_of(&shadow_uniforms),
        );

        let ssao_uniforms = SsaoUniforms::new(width, height, 4.0, 0.42, scene.enable_ssao);
        queue.write_buffer(
            &self.ssao_uniform_buffer,
            0,
            bytemuck::bytes_of(&ssao_uniforms),
        );

        let overlay_uniforms = OverlayUniforms::new(width, height);
        queue.write_buffer(
            &self.overlay_uniform_buffer,
            0,
            bytemuck::bytes_of(&overlay_uniforms),
        );

        // Upload per-frame analytical section cap buffers into persistent dynamic VBOs.
        let (cap_tris, cap_outlines) = build_section_cap_geometry(scene, self.rte_origin, theme);
        let cap_tri_count = if cap_tris.is_empty() {
            0
        } else {
            self.cap_tri_vbo.upload(
                device,
                queue,
                "calibr_section_cap_tris",
                bytemuck::cast_slice(&cap_tris),
            );
            u32::try_from(cap_tris.len()).unwrap_or(0)
        };
        let cap_outline_count = if cap_outlines.is_empty() {
            0
        } else {
            self.cap_outline_vbo.upload(
                device,
                queue,
                "calibr_section_cap_outlines",
                bytemuck::cast_slice(&cap_outlines),
            );
            u32::try_from(cap_outlines.len()).unwrap_or(0)
        };

        // Upload 3D overlay line buffer (scene.overlays + caller-supplied sketch/measure/load arrows).
        let total_3d_lines = scene.overlays.len() + overlay_3d_lines.len();
        let overlay_3d_count = if total_3d_lines == 0 {
            0
        } else {
            let mut verts = Vec::with_capacity(total_3d_lines * 2);
            for seg in scene.overlays.iter().chain(overlay_3d_lines.iter()) {
                verts.push(GpuOverlayVertex3d {
                    position: [
                        (seg.start[0] - self.rte_origin[0]) as f32,
                        (seg.start[1] - self.rte_origin[1]) as f32,
                        (seg.start[2] - self.rte_origin[2]) as f32,
                    ],
                    color: seg.color,
                });
                verts.push(GpuOverlayVertex3d {
                    position: [
                        (seg.end[0] - self.rte_origin[0]) as f32,
                        (seg.end[1] - self.rte_origin[1]) as f32,
                        (seg.end[2] - self.rte_origin[2]) as f32,
                    ],
                    color: seg.color,
                });
            }
            self.overlay_3d_vbo.upload(
                device,
                queue,
                "calibr_overlay_3d_lines",
                bytemuck::cast_slice(&verts),
            );
            u32::try_from(verts.len()).unwrap_or(0)
        };

        // Upload shaded 3D overlay triangle meshes partitioned into opaque and translucent batches,
        // caching the uploaded VBO/IBOs across frames keyed by overlay revision, mesh fingerprint,
        // and RTE origin so camera orbit/pan/zoom avoids redundant CPU packing and GPU uploads.
        let overlay_mesh_key = OverlayMeshCacheKey::from_scene(scene, self.rte_origin);
        if self.overlay_mesh_cache_key != Some(overlay_mesh_key) {
            let (opq_count, trn_count) = if scene.overlay_meshes.is_empty() {
                (0, 0)
            } else {
                let mut opq_v: Vec<GpuOverlayMeshVertex3d> = Vec::new();
                let mut opq_i: Vec<u32> = Vec::new();
                let mut trn_v: Vec<GpuOverlayMeshVertex3d> = Vec::new();
                let mut trn_i: Vec<u32> = Vec::new();
                for mesh in &scene.overlay_meshes {
                    let n_len = mesh.positions.len().min(mesh.normals.len());
                    if n_len == 0 || mesh.indices.is_empty() {
                        continue;
                    }
                    let is_translucent = mesh.color[3] < 0.99;
                    let (verts, idxs) = if is_translucent {
                        (&mut trn_v, &mut trn_i)
                    } else {
                        (&mut opq_v, &mut opq_i)
                    };
                    let Ok(base) = u32::try_from(verts.len()) else {
                        continue;
                    };
                    for (p, n) in mesh.positions[..n_len]
                        .iter()
                        .zip(mesh.normals[..n_len].iter())
                    {
                        verts.push(GpuOverlayMeshVertex3d {
                            position: [
                                (p[0] - self.rte_origin[0]) as f32,
                                (p[1] - self.rte_origin[1]) as f32,
                                (p[2] - self.rte_origin[2]) as f32,
                            ],
                            normal: *n,
                            color: mesh.color,
                        });
                    }
                    for &[a, b, c] in &mesh.indices {
                        if (a as usize) < n_len && (b as usize) < n_len && (c as usize) < n_len {
                            idxs.push(base + a);
                            idxs.push(base + b);
                            idxs.push(base + c);
                        }
                    }
                }
                let opq_count = if opq_i.is_empty() {
                    0
                } else {
                    self.overlay_mesh_opaque_vbo.upload(
                        device,
                        queue,
                        "calibr_overlay_mesh_opaque_vbo",
                        bytemuck::cast_slice(&opq_v),
                    );
                    self.overlay_mesh_opaque_ibo.upload_with_usage(
                        device,
                        queue,
                        "calibr_overlay_mesh_opaque_ibo",
                        wgpu::BufferUsages::INDEX,
                        bytemuck::cast_slice(&opq_i),
                    );
                    u32::try_from(opq_i.len()).unwrap_or(0)
                };
                let trn_count = if trn_i.is_empty() {
                    0
                } else {
                    self.overlay_mesh_translucent_vbo.upload(
                        device,
                        queue,
                        "calibr_overlay_mesh_translucent_vbo",
                        bytemuck::cast_slice(&trn_v),
                    );
                    self.overlay_mesh_translucent_ibo.upload_with_usage(
                        device,
                        queue,
                        "calibr_overlay_mesh_translucent_ibo",
                        wgpu::BufferUsages::INDEX,
                        bytemuck::cast_slice(&trn_i),
                    );
                    u32::try_from(trn_i.len()).unwrap_or(0)
                };
                (opq_count, trn_count)
            };
            self.overlay_mesh_opaque_idx_count = opq_count;
            self.overlay_mesh_translucent_idx_count = trn_count;
            self.overlay_mesh_cache_key = Some(overlay_mesh_key);
        }
        let opaque_mesh_idx_count = self.overlay_mesh_opaque_idx_count;
        let translucent_mesh_idx_count = self.overlay_mesh_translucent_idx_count;

        // Upload 2D HUD scalar colorbar legend and overlay primitive buffers.
        let (hud_quads, hud_lines) =
            build_overlay_2d_geometry_scaled(scene, overlay, width, height, theme, self.dpi_scale);
        let hud_quad_count = if hud_quads.is_empty() {
            0
        } else {
            self.hud_quad_vbo.upload(
                device,
                queue,
                "calibr_overlay_2d_quads",
                bytemuck::cast_slice(&hud_quads),
            );
            u32::try_from(hud_quads.len()).unwrap_or(0)
        };
        let hud_line_count = if hud_lines.is_empty() {
            0
        } else {
            self.hud_line_vbo.upload(
                device,
                queue,
                "calibr_overlay_2d_lines",
                bytemuck::cast_slice(&hud_lines),
            );
            u32::try_from(hud_lines.len()).unwrap_or(0)
        };

        let bg = palette.bg_bottom;
        let clear_color = wgpu::Color {
            r: f64::from(bg[0]),
            g: f64::from(bg[1]),
            b: f64::from(bg[2]),
            a: 1.0,
        };

        let Some(depth_view) = self.depth_view.as_ref() else {
            return Err(ViewError::InvalidViewport(width, height));
        };
        let (opaque_bodies, translucent_bodies) = partition_visible_bodies(scene);
        let run_ssao = scene.enable_ssao && self.ssao_bind_group.is_some();
        let run_hud = hud_quad_count > 0 || hud_line_count > 0;
        let run_post = run_ssao || run_hud;

        let (pass1_color_view, pass1_resolve_target) = if self.sample_count > 1 {
            let Some(msaa_view) = self.msaa_color_view.as_ref() else {
                return Err(ViewError::InvalidViewport(width, height));
            };
            (msaa_view, if run_post { None } else { Some(target_view) })
        } else {
            (target_view, None)
        };

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("calibr_cad_render_encoder"),
        });

        // Pass 1: 3D Scene (opaque surfaces, section caps, hidden/visible edges, translucent surfaces,
        // ground shadow, infinite grid, and 3D overlay lines).
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("calibr_cad_3d_render_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: pass1_color_view,
                    depth_slice: None,
                    resolve_target: pass1_resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            pass.set_bind_group(0, &self.bind_group, &[]);

            // 1.0 Vertical studio sky gradient background (depth write OFF).
            pass.set_pipeline(&self.sky_pipeline);
            pass.draw(0..3, 0..1);

            // 1a. Pass 1 opaque shaded / PBR / FEA / wireframe / analysis surfaces (depth write ON).
            pass.set_pipeline(&self.surface_pipeline);
            for &body_id in &opaque_bodies {
                if let Some(gpu_buf) = self.body_buffers.get(&body_id)
                    && gpu_buf.index_count > 0
                {
                    pass.set_vertex_buffer(0, gpu_buf.vertex_buffer.slice(..));
                    pass.set_index_buffer(
                        gpu_buf.index_buffer.slice(..),
                        wgpu::IndexFormat::Uint32,
                    );
                    pass.draw_indexed(0..gpu_buf.index_count, 0, 0..1);
                }
            }

            // 1b. Analytical hatched/colored section caps and crisp dark perimeter outlines.
            if cap_tri_count > 0 || cap_outline_count > 0 {
                pass.set_bind_group(0, &self.section_cap_bind_group, &[]);
                if cap_tri_count > 0
                    && let Some(buf) = self.cap_tri_vbo.buffer()
                {
                    pass.set_pipeline(&self.section_cap_pipeline);
                    pass.set_vertex_buffer(0, buf.slice(..));
                    pass.draw(0..cap_tri_count, 0..1);
                }
                if cap_outline_count > 0
                    && let Some(buf) = self.cap_outline_vbo.buffer()
                {
                    pass.set_pipeline(&self.section_outline_pipeline);
                    pass.set_vertex_buffer(0, buf.slice(..));
                    pass.draw(0..cap_outline_count, 0..1);
                }
                pass.set_bind_group(0, &self.bind_group, &[]);
            }

            // 1c. Dashed occluded back-edges (HiddenLine only) + crisp visible B-Rep crease edges.
            if scene.shading == ShadingMode::HiddenLine {
                pass.set_pipeline(&self.hidden_edge_pipeline);
                for (&body_id, body) in &scene.bodies {
                    if !body.visible {
                        continue;
                    }
                    if let Some(gpu_buf) = self.body_buffers.get(&body_id)
                        && let Some(edge_buf) = gpu_buf.edge_buffer.as_ref()
                        && gpu_buf.edge_vertex_count > 0
                    {
                        pass.set_vertex_buffer(0, edge_buf.slice(..));
                        pass.draw(0..gpu_buf.edge_vertex_count, 0..1);
                    }
                }
            }
            let draw_edges = matches!(
                scene.shading,
                ShadingMode::ShadedWithEdges
                    | ShadingMode::HiddenLine
                    | ShadingMode::Wireframe
                    | ShadingMode::Zebra
                    | ShadingMode::Curvature
                    | ShadingMode::DraftAngle
            );
            if draw_edges {
                pass.set_pipeline(&self.edge_pipeline);
                for (&body_id, body) in &scene.bodies {
                    if !body.visible {
                        continue;
                    }
                    if let Some(gpu_buf) = self.body_buffers.get(&body_id)
                        && let Some(edge_buf) = gpu_buf.edge_buffer.as_ref()
                        && gpu_buf.edge_vertex_count > 0
                    {
                        pass.set_vertex_buffer(0, edge_buf.slice(..));
                        pass.draw(0..gpu_buf.edge_vertex_count, 0..1);
                    }
                }
            }

            // Bright magenta (#FF22DD) open-surface free-boundary edges across all shading modes.
            let mut drew_open_edges = false;
            for (&body_id, body) in &scene.bodies {
                if !body.visible {
                    continue;
                }
                if let Some(gpu_buf) = self.body_buffers.get(&body_id)
                    && let Some(open_buf) = gpu_buf.open_boundary_buffer.as_ref()
                    && gpu_buf.open_boundary_vertex_count > 0
                {
                    if !drew_open_edges {
                        pass.set_bind_group(0, &self.overlay_bind_group, &[]);
                        pass.set_pipeline(&self.overlay_3d_pipeline);
                        drew_open_edges = true;
                    }
                    pass.set_vertex_buffer(0, open_buf.slice(..));
                    pass.draw(0..gpu_buf.open_boundary_vertex_count, 0..1);
                }
            }
            if drew_open_edges {
                pass.set_bind_group(0, &self.bind_group, &[]);
            }

            // 1d. Pass 2 translucent / X-ray bodies (depth write OFF, back-to-front alpha blending).
            if !translucent_bodies.is_empty() {
                pass.set_pipeline(&self.translucent_surface_pipeline);
                for &body_id in &translucent_bodies {
                    if let Some(gpu_buf) = self.body_buffers.get(&body_id)
                        && gpu_buf.index_count > 0
                    {
                        pass.set_vertex_buffer(0, gpu_buf.vertex_buffer.slice(..));
                        pass.set_index_buffer(
                            gpu_buf.index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        pass.draw_indexed(0..gpu_buf.index_count, 0, 0..1);
                    }
                }
            }

            // 1e. Soft ground-plane contact shadow pass under the scene AABB.
            if scene.enable_ground_shadow {
                pass.set_bind_group(0, &self.shadow_bind_group, &[]);
                pass.set_pipeline(&self.shadow_pipeline);
                pass.draw(0..3, 0..1);
                pass.set_bind_group(0, &self.bind_group, &[]);
            }

            // 1f. Workplane-aligned infinite metric grid pass (depth-tested against geometry).
            if scene.show_grid {
                pass.set_pipeline(&self.grid_pipeline);
                pass.draw(0..3, 0..1);
            }

            // 1f-bis. Shaded 3D overlay meshes (opaque glyphs first, then translucent face tints).
            if opaque_mesh_idx_count > 0
                && let (Some(vbo), Some(ibo)) = (
                    self.overlay_mesh_opaque_vbo.buffer(),
                    self.overlay_mesh_opaque_ibo.buffer(),
                )
            {
                pass.set_bind_group(0, &self.overlay_bind_group, &[]);
                pass.set_pipeline(&self.overlay_mesh_opaque_pipeline);
                pass.set_vertex_buffer(0, vbo.slice(..));
                pass.set_index_buffer(ibo.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..opaque_mesh_idx_count, 0, 0..1);
            }
            if translucent_mesh_idx_count > 0
                && let (Some(vbo), Some(ibo)) = (
                    self.overlay_mesh_translucent_vbo.buffer(),
                    self.overlay_mesh_translucent_ibo.buffer(),
                )
            {
                pass.set_bind_group(0, &self.overlay_bind_group, &[]);
                pass.set_pipeline(&self.overlay_mesh_translucent_pipeline);
                pass.set_vertex_buffer(0, vbo.slice(..));
                pass.set_index_buffer(ibo.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..translucent_mesh_idx_count, 0, 0..1);
            }

            // 1g. 3D overlay lines (sketch/measure/load arrows).
            if overlay_3d_count > 0
                && let Some(buf) = self.overlay_3d_vbo.buffer()
            {
                pass.set_bind_group(0, &self.overlay_bind_group, &[]);
                pass.set_pipeline(&self.overlay_3d_pipeline);
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.draw(0..overlay_3d_count, 0..1);
            }
        }

        // Pass 2: Screen-Space Ambient Occlusion (SSAO) depth post-pass + 2D HUD overlays/colorbar.
        if run_post {
            let (post_color_view, post_resolve_target) = if self.sample_count > 1 {
                let Some(msaa_view) = self.msaa_color_view.as_ref() else {
                    return Err(ViewError::InvalidViewport(width, height));
                };
                (msaa_view, Some(target_view))
            } else {
                (target_view, None)
            };
            let mut post_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("calibr_cad_post_hud_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: post_color_view,
                    depth_slice: None,
                    resolve_target: post_resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            if run_ssao && let Some(ssao_bg) = self.ssao_bind_group.as_ref() {
                post_pass.set_pipeline(&self.ssao_pipeline);
                post_pass.set_bind_group(0, ssao_bg, &[]);
                post_pass.draw(0..3, 0..1);
            }

            if run_hud {
                post_pass.set_bind_group(0, &self.overlay_bind_group, &[]);
                if hud_quad_count > 0
                    && let Some(buf) = self.hud_quad_vbo.buffer()
                {
                    post_pass.set_pipeline(&self.overlay_2d_quad_pipeline);
                    post_pass.set_vertex_buffer(0, buf.slice(..));
                    post_pass.draw(0..hud_quad_count, 0..1);
                }
                if hud_line_count > 0
                    && let Some(buf) = self.hud_line_vbo.buffer()
                {
                    post_pass.set_pipeline(&self.overlay_2d_line_pipeline);
                    post_pass.set_vertex_buffer(0, buf.slice(..));
                    post_pass.draw(0..hud_line_count, 0..1);
                }
            }
        }

        queue.submit(std::iter::once(encoder.finish()));
        Ok(())
    }
}

fn uniform_bgl_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    size: u64,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(size),
        },
        count: None,
    }
}

fn create_uniform_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    vs_entry: &str,
    fs_entry: &str,
    buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    topology: wgpu::PrimitiveTopology,
    depth: Option<(wgpu::TextureFormat, bool, wgpu::CompareFunction)>,
    sample_count: u32,
    targets: &[Option<wgpu::ColorTargetState>],
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(vs_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers,
        },
        primitive: wgpu::PrimitiveState {
            topology,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: depth.map(|(format, write_enabled, compare)| wgpu::DepthStencilState {
            format,
            depth_write_enabled: Some(write_enabled),
            depth_compare: Some(compare),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: sample_count,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn build_body_gpu_buffers(
    device: &wgpu::Device,
    body: &SceneBody,
    rte_origin: [f64; 3],
    scalar_legend: Option<&ScalarColorbar>,
    scalar_range: (u32, u32),
    fea_post: &FeaPostConfig,
    fea_post_key: FeaPostCacheKey,
) -> Option<BodyGpuBuffers> {
    let tri_count = body.mesh.welded_triangles.len();
    let mut vertices = Vec::with_capacity(tri_count * 3);
    let mut indices = Vec::with_capacity(tri_count * 3);
    let bid_u32 = u32::try_from(body.id.0).unwrap_or(NO_ENTITY_ID);
    let barys = [[1.0_f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let fos_mode = fea_post.plot_mode == FeaPlotMode::FactorOfSafety;
    let fos_thresh = if fea_post.fos_threshold.is_finite() && fea_post.fos_threshold > 1e-6 {
        fea_post.fos_threshold as f32
    } else {
        1.0_f32
    };

    let (s_min, s_span) = if let Some(scalars) = body.vertex_scalars.as_ref() {
        if let Some(leg) = scalar_legend {
            (leg.min_val, (leg.max_val - leg.min_val).max(1e-6))
        } else {
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for &s in scalars {
                if s.is_finite() {
                    mn = mn.min(s);
                    mx = mx.max(s);
                }
            }
            if mn.is_finite() && mx.is_finite() {
                (mn, (mx - mn).max(1e-6))
            } else {
                (0.0, 1.0)
            }
        }
    } else {
        (0.0, 1.0)
    };

    for (ti, &[a, b, c]) in body.mesh.welded_triangles.iter().enumerate() {
        if fea_post.iso_clip_enabled
            && let Some(scalars) = body.vertex_scalars.as_ref()
        {
            let s0 = scalars.get(a).copied().unwrap_or(0.0);
            let s1 = scalars.get(b).copied().unwrap_or(0.0);
            let s2 = scalars.get(c).copied().unwrap_or(0.0);
            let avg_s = (f64::from(s0) + f64::from(s1) + f64::from(s2)) / 3.0;
            if avg_s < fea_post.iso_clip_min || avg_s > fea_post.iso_clip_max {
                continue;
            }
        }
        let face_id = body
            .mesh
            .triangle_faces
            .get(ti)
            .map_or(NO_ENTITY_ID, |f| f.index());
        let normals = body
            .mesh
            .face_normals
            .get(ti)
            .copied()
            .unwrap_or([[0.0, 0.0, 1.0]; 3]);
        let tri_idx = [a, b, c];
        for k in 0..3 {
            let vi = tri_idx[k];
            let p = body.mesh.welded_positions.get(vi).copied()?;
            let n = normals[k];
            let scalar_t = body
                .vertex_scalars
                .as_ref()
                .and_then(|s| s.get(vi).copied())
                .map_or(-1.0_f32, |v| {
                    if fos_mode {
                        if v.is_finite() {
                            (v / fos_thresh).max(0.0)
                        } else if v.is_sign_positive() {
                            4.0
                        } else {
                            0.0
                        }
                    } else {
                        ((v - s_min) / s_span).clamp(0.0, 1.0)
                    }
                });
            let v_idx = u32::try_from(vertices.len()).ok()?;
            vertices.push(GpuVertex {
                position: [
                    (p[0] - rte_origin[0]) as f32,
                    (p[1] - rte_origin[1]) as f32,
                    (p[2] - rte_origin[2]) as f32,
                ],
                normal: [n[0] as f32, n[1] as f32, n[2] as f32],
                body_id: bid_u32,
                face_id,
                barycentric: barys[k],
                scalar_t,
            });
            indices.push(v_idx);
        }
    }

    let mut edge_verts = Vec::new();
    for edge in body.display_edges() {
        for seg in edge.vertex_indices.windows(2) {
            if let (Some(&pa), Some(&pb)) = (
                body.mesh.welded_positions.get(seg[0]),
                body.mesh.welded_positions.get(seg[1]),
            ) {
                edge_verts.push(GpuEdgeVertex {
                    position: [
                        (pa[0] - rte_origin[0]) as f32,
                        (pa[1] - rte_origin[1]) as f32,
                        (pa[2] - rte_origin[2]) as f32,
                    ],
                });
                edge_verts.push(GpuEdgeVertex {
                    position: [
                        (pb[0] - rte_origin[0]) as f32,
                        (pb[1] - rte_origin[1]) as f32,
                        (pb[2] - rte_origin[2]) as f32,
                    ],
                });
            }
        }
    }

    let mut open_boundary_verts = Vec::with_capacity(body.open_boundary_edges.len() * 2);
    for &(pa, pb) in &body.open_boundary_edges {
        open_boundary_verts.push(GpuOverlayVertex3d {
            position: [
                (pa[0] - rte_origin[0]) as f32,
                (pa[1] - rte_origin[1]) as f32,
                (pa[2] - rte_origin[2]) as f32,
            ],
            color: OPEN_BOUNDARY_MAGENTA,
        });
        open_boundary_verts.push(GpuOverlayVertex3d {
            position: [
                (pb[0] - rte_origin[0]) as f32,
                (pb[1] - rte_origin[1]) as f32,
                (pb[2] - rte_origin[2]) as f32,
            ],
            color: OPEN_BOUNDARY_MAGENTA,
        });
    }

    let v_bytes = bytemuck::cast_slice(&vertices);
    let i_bytes = bytemuck::cast_slice(&indices);
    let vertex_buffer = create_buffer_with_data(
        device,
        "calibr_body_vertices",
        v_bytes,
        wgpu::BufferUsages::VERTEX,
    );
    let index_buffer = create_buffer_with_data(
        device,
        "calibr_body_indices",
        i_bytes,
        wgpu::BufferUsages::INDEX,
    );
    let edge_vertex_count = u32::try_from(edge_verts.len()).unwrap_or(0);
    let edge_buffer = if edge_verts.is_empty() {
        None
    } else {
        Some(create_buffer_with_data(
            device,
            "calibr_body_edges",
            bytemuck::cast_slice(&edge_verts),
            wgpu::BufferUsages::VERTEX,
        ))
    };
    let open_boundary_vertex_count = u32::try_from(open_boundary_verts.len()).unwrap_or(0);
    let open_boundary_buffer = if open_boundary_verts.is_empty() {
        None
    } else {
        Some(create_buffer_with_data(
            device,
            "calibr_body_open_boundary_edges",
            bytemuck::cast_slice(&open_boundary_verts),
            wgpu::BufferUsages::VERTEX,
        ))
    };

    Some(BodyGpuBuffers {
        vertex_buffer,
        index_buffer,
        index_count: u32::try_from(indices.len()).unwrap_or(0),
        edge_buffer,
        edge_vertex_count,
        open_boundary_buffer,
        open_boundary_vertex_count,
        geometry_revision: body.geometry_revision,
        tri_count,
        edge_count: body.mesh.edges.len(),
        open_boundary_edge_count: body.open_boundary_edges.len(),
        vertex_count: body.mesh.welded_positions.len(),
        has_scalars: body.vertex_scalars.is_some(),
        scalar_range,
        fea_post_key,
    })
}

fn create_buffer_with_data(
    device: &wgpu::Device,
    label: &str,
    data: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let padded_len = (data.len().max(4) as u64).div_ceil(4) * 4;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: padded_len,
        usage,
        mapped_at_creation: true,
    });
    if !data.is_empty()
        && let Ok(mut view) = buffer.slice(..data.len() as u64).get_mapped_range_mut()
    {
        view.copy_from_slice(data);
    }
    buffer.unmap();
    buffer
}

#[cfg(test)]
mod tests {
    use cadr::brep::{BrepModel, TessellationLod};

    use super::super::types::{build_scene_overlays_gpu, build_section_cap_geometry};
    use super::*;
    use crate::scene::{DisplayMaterial, ScalarColorbar};
    use crate::section::SectionPlane;

    fn validate_wgsl_module_with_caps(
        name: &str,
        source: &str,
        caps: wgpu::naga::valid::Capabilities,
    ) -> Result<(), String> {
        let module = wgpu::naga::front::wgsl::parse_str(source)
            .map_err(|e| format!("{name} WGSL parse error: {}", e.emit_to_string(source)))?;
        let mut validator =
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), caps);
        validator
            .validate(&module)
            .map_err(|e| format!("{name} WGSL validation error: {e:?}"))?;
        Ok(())
    }

    #[test]
    fn all_wgsl_shaders_parse_and_validate_with_naga() -> Result<(), String> {
        let shaders = [
            ("pbr.wgsl", CAD_WGSL_SHADER),
            ("ssao.wgsl", SSAO_WGSL_SHADER),
            ("shadow.wgsl", SHADOW_WGSL_SHADER),
            ("section_cap.wgsl", SECTION_CAP_WGSL_SHADER),
            ("overlay.wgsl", OVERLAY_WGSL_SHADER),
            ("hidden_edge.wgsl", HIDDEN_EDGE_WGSL_SHADER),
        ];
        for (name, src) in shaders {
            validate_wgsl_module_with_caps(name, src, wgpu::naga::valid::Capabilities::all())?;
        }
        let webgl2_src = cad_wgsl_shader_for_limits(&wgpu::Limits::downlevel_webgl2_defaults());
        assert!(
            !webgl2_src.contains("var<storage"),
            "WebGL2 fallback shader must not declare storage buffers"
        );
        assert!(webgl2_src.contains("var<uniform> body_styles_ubo"));
        assert!(webgl2_src.contains("var<uniform> selected_faces_ubo"));
        validate_wgsl_module_with_caps(
            "pbr.wgsl (uniform fallback)",
            &webgl2_src,
            wgpu::naga::valid::Capabilities::empty(),
        )?;
        Ok(())
    }

    #[test]
    fn adapter_supports_storage_in_fragment_detects_downlevel_webgl2_limits() {
        assert!(adapter_supports_storage_in_fragment(
            &wgpu::Limits::default()
        ));
        assert!(adapter_supports_storage_in_fragment(
            &wgpu::Limits::downlevel_defaults()
        ));
        assert!(!adapter_supports_storage_in_fragment(
            &wgpu::Limits::downlevel_webgl2_defaults()
        ));

        let single_storage = wgpu::Limits {
            max_storage_buffers_per_shader_stage: 1,
            ..wgpu::Limits::default()
        };
        assert!(!adapter_supports_storage_in_fragment(&single_storage));

        let two_storage = wgpu::Limits {
            max_storage_buffers_per_shader_stage: 2,
            ..wgpu::Limits::default()
        };
        assert!(adapter_supports_storage_in_fragment(&two_storage));

        // Both uniform fallback blocks fit within the 16 KiB WebGL2 / GLES 3.0 UBO limit.
        const { assert!(BODY_STYLE_UNIFORM_BLOCK_BYTES <= 16_384) };
        const { assert!(SELECTED_FACE_UNIFORM_BLOCK_BYTES <= 16_384) };
    }

    #[test]
    fn dynamic_vertex_buffer_capacity_growth_is_monotonic_power_of_two() {
        assert_eq!(next_dynamic_capacity(0, 0), 0);
        assert_eq!(next_dynamic_capacity(1, 0), 4096);
        assert_eq!(next_dynamic_capacity(4096, 0), 4096);

        // Requests within existing capacity avoid reallocation.
        assert_eq!(next_dynamic_capacity(0, 4096), 4096);
        assert_eq!(next_dynamic_capacity(1024, 4096), 4096);
        assert_eq!(next_dynamic_capacity(4096, 4096), 4096);

        // Overflow grows to the next power of two monotonically.
        assert_eq!(next_dynamic_capacity(4097, 4096), 8192);
        assert_eq!(next_dynamic_capacity(8192, 8192), 8192);
        assert_eq!(next_dynamic_capacity(12_000, 8192), 16_384);

        let mut cap = 0_u64;
        for req in [64_u64, 512, 4096, 4097, 5000, 9000, 32_768, 32_769] {
            let next = next_dynamic_capacity(req, cap);
            assert!(next >= req);
            assert!(next >= cap);
            assert!(next.is_power_of_two());
            cap = next;
        }

        // Huge requests above 2^63 must not overflow u64.
        assert_eq!(next_dynamic_capacity(1_u64 << 63, 0), 1_u64 << 63);
        assert_eq!(
            next_dynamic_capacity((1_u64 << 63) + 1, 0),
            (1_u64 << 63) + 1
        );
        assert_eq!(next_dynamic_capacity(u64::MAX, 0), u64::MAX);
        assert_eq!(next_dynamic_capacity(u64::MAX, u64::MAX), u64::MAX);
    }

    #[test]
    fn uniform_fallback_truncates_excess_bodies_and_selected_faces_safely() -> Result<(), ViewError>
    {
        let mut model = BrepModel::new();
        let solid = model.make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
        let mut scene = CadScene::new();
        scene.add_solid(
            BodyId(0),
            "Seed",
            &model,
            solid,
            TessellationLod::Drag,
            DisplayMaterial::aluminum(),
        )?;
        let template = scene
            .bodies
            .get(&BodyId(0))
            .ok_or(ViewError::EmptyScene)?
            .clone();
        let fid = template
            .mesh
            .triangle_faces
            .first()
            .copied()
            .ok_or(ViewError::EmptyScene)?;

        for i in 1..(MAX_UNIFORM_BODIES + 20) {
            let mut body = template.clone();
            body.id = BodyId(i as u64);
            scene.bodies.insert(body.id, body);
        }
        let styles = pack_body_styles(&scene, Some(MAX_UNIFORM_BODIES));
        assert_eq!(styles.len(), MAX_UNIFORM_BODIES);
        assert_eq!(
            16 + (styles.len() as u64) * (std::mem::size_of::<GpuBodyStyle>() as u64),
            BODY_STYLE_UNIFORM_BLOCK_BYTES
        );

        let empty_faces = pack_selected_faces(&scene, Some(MAX_UNIFORM_SELECTED_FACES));
        assert_eq!(empty_faces.len(), 2);
        assert_eq!(empty_faces[0].body_id, NO_ENTITY_ID);

        for i in 0..(MAX_UNIFORM_SELECTED_FACES + 20) {
            scene
                .selection
                .selected_faces
                .insert((BodyId(i as u64), fid));
        }
        let capped_faces = pack_selected_faces(&scene, Some(MAX_UNIFORM_SELECTED_FACES));
        assert_eq!(capped_faces.len(), MAX_UNIFORM_SELECTED_FACES);
        assert!(capped_faces.len().is_multiple_of(2));
        let last = capped_faces.last().ok_or(ViewError::EmptyScene)?;
        assert_eq!(last.body_id, NO_ENTITY_ID);
        assert_eq!(last.face_id, NO_ENTITY_ID);
        assert_eq!(
            (capped_faces.len() as u64) * (std::mem::size_of::<GpuSelectedFace>() as u64),
            SELECTED_FACE_UNIFORM_BLOCK_BYTES
        );
        Ok(())
    }

    #[test]
    fn gpu_vertex_layouts_strides_offsets_and_uniform_alignment() {
        assert_eq!(std::mem::size_of::<GpuVertex>(), 48);
        assert_eq!(std::mem::align_of::<GpuVertex>(), 4);
        assert_eq!(std::mem::size_of::<GpuEdgeVertex>(), 12);
        assert_eq!(std::mem::align_of::<GpuEdgeVertex>(), 4);
        assert_eq!(std::mem::size_of::<GpuSectionCapVertex>(), 56);
        assert_eq!(std::mem::align_of::<GpuSectionCapVertex>(), 4);
        assert_eq!(std::mem::size_of::<GpuOverlayVertex3d>(), 28);
        assert_eq!(std::mem::size_of::<GpuOverlayVertex2d>(), 28);

        assert_eq!(std::mem::size_of::<FrameUniforms>(), 256);
        assert_eq!(std::mem::size_of::<GpuBodyStyle>(), 48);
        assert_eq!(std::mem::size_of::<GpuSelectedFace>(), 8);
        assert_eq!(std::mem::size_of::<GridUniforms>(), 128);
        assert_eq!(std::mem::size_of::<GroundShadowUniforms>(), 64);
        assert_eq!(std::mem::size_of::<SsaoUniforms>(), 32);
        assert_eq!(std::mem::size_of::<OverlayUniforms>(), 16);

        let v = GpuVertex {
            position: [1.0, 2.0, 3.0],
            normal: [0.0, 0.0, 1.0],
            body_id: 1,
            face_id: 2,
            barycentric: [1.0, 0.0, 0.0],
            scalar_t: 0.75,
        };
        assert_eq!(bytemuck::bytes_of(&v).len(), 48);

        let cap_v = GpuSectionCapVertex {
            position: [0.0, 0.0, 5.0],
            normal: [0.0, 0.0, 1.0],
            uv_plane: [1.0, 2.0],
            color: [0.95, 0.62, 0.05, 1.0],
            plane_idx: 0,
            hatch_pitch: 2.0,
        };
        assert_eq!(bytemuck::bytes_of(&cap_v).len(), 56);

        let surf_layout = WgpuViewportPipeline::vertex_layout();
        assert_eq!(surf_layout.array_stride, 48);
        assert_eq!(surf_layout.attributes.len(), 6);
        assert_eq!(surf_layout.attributes[5].shader_location, 5);
        assert_eq!(surf_layout.attributes[5].offset, 44);

        let edge_layout = WgpuViewportPipeline::edge_vertex_layout();
        assert_eq!(edge_layout.array_stride, 12);
        assert_eq!(edge_layout.attributes.len(), 1);

        let cap_layout = WgpuViewportPipeline::section_cap_vertex_layout();
        assert_eq!(cap_layout.array_stride, 56);
        assert_eq!(cap_layout.attributes.len(), 6);

        let ov3d_layout = WgpuViewportPipeline::overlay_3d_vertex_layout();
        assert_eq!(ov3d_layout.array_stride, 28);
        assert_eq!(ov3d_layout.attributes.len(), 2);

        let ov2d_layout = WgpuViewportPipeline::overlay_2d_vertex_layout();
        assert_eq!(ov2d_layout.array_stride, 28);
        assert_eq!(ov2d_layout.attributes.len(), 3);

        let shadow_u = GroundShadowUniforms::from_scene_state(&CadScene::new(), [0.0; 3]);
        assert_eq!(bytemuck::bytes_of(&shadow_u).len(), 64);

        let ssao_u = SsaoUniforms::new(1280, 720, 4.0, 0.42, true);
        assert_eq!(bytemuck::bytes_of(&ssao_u).len(), 32);

        let ov_u = OverlayUniforms::new(1280, 720);
        assert_eq!(bytemuck::bytes_of(&ov_u).len(), 16);
    }

    #[test]
    fn section_cap_and_colorbar_geometry_builders_produce_valid_primitives() -> Result<(), ViewError>
    {
        let mut model = BrepModel::new();
        let solid = model.make_box([0.0, 0.0, 0.0], [20.0, 20.0, 20.0])?;
        let mut scene = CadScene::new();
        scene.add_solid(
            BodyId(1),
            "Block",
            &model,
            solid,
            TessellationLod::Fine,
            DisplayMaterial::aluminum(),
        )?;
        scene
            .section
            .planes
            .push(SectionPlane::new([0.0, 0.0, 10.0], [0.0, 0.0, 1.0])?);
        scene.scalar_legend = Some(ScalarColorbar {
            title: "VON MISES".to_string(),
            unit: "MPa".to_string(),
            min_val: 0.0,
            max_val: 185.0,
            safety_factor: Some(1.48),
        });

        let (cap_tris, cap_outlines) =
            build_section_cap_geometry(&scene, [0.0; 3], ThemeMode::Dark);
        // Box cut at z=10 yields a square -> 2 triangles (6 vertices) and 4 outline segments (8 vertices).
        assert_eq!(cap_tris.len(), 6);
        assert_eq!(cap_outlines.len(), 8);

        let (hud_quads, hud_lines) =
            build_overlay_2d_geometry(&scene, None, 1280, 720, ThemeMode::Dark);
        // Includes corner triad, ViewCube, colorbar card + gradient + ticks + 5x7 bitmap-quad text.
        assert!(hud_quads.len() > 200);
        assert_eq!(hud_quads.len() % 3, 0);
        assert!(hud_quads.iter().any(|v| (v.scalar_t - 1.0).abs() < 1e-6));
        assert!(hud_quads.iter().any(|v| v.scalar_t.abs() < 1e-6));
        assert_eq!(hud_lines.len() % 2, 0);
        Ok(())
    }

    #[test]
    fn build_scene_overlays_gpu_emits_3d_lines_triad_viewcube_and_colorbar_text() {
        let mut scene = CadScene::new();
        scene.show_triad = true;
        scene.show_viewcube = true;
        scene.scalar_legend = Some(ScalarColorbar {
            title: "VON MISES".to_string(),
            unit: "MPa".to_string(),
            min_val: 0.0,
            max_val: 240.0,
            safety_factor: Some(1.65),
        });
        scene.overlays.push(GpuOverlayLine3d {
            start: [0.0, 0.0, 0.0],
            end: [0.0, 0.0, 25.0],
            color: [0.98, 0.32, 0.24, 1.0],
        });
        scene.overlays.push(GpuOverlayLine3d {
            start: [10.0, 0.0, 0.0],
            end: [10.0, 15.0, 0.0],
            color: [0.18, 0.78, 0.45, 1.0],
        });

        let cam = scene.camera;
        let (verts_3d, verts_2d) = build_scene_overlays_gpu(&scene, &cam, 1280, 720);

        // 2 3D line segments -> 4 vertices.
        assert_eq!(verts_3d.len(), 4);
        assert_eq!(verts_3d[1].position, [0.0, 0.0, 25.0]);
        assert_eq!(verts_3d[3].position, [10.0, 15.0, 0.0]);

        // 2D vertices must be triangles (multiple of 3) and contain:
        // - RGB triad vertices near bottom-left (x < 100, y > 620)
        // - ViewCube vertices near top-right (x > 1180, y < 100)
        // - Colorbar gradient (scalar_t == 1.0 and 0.0) + bitmap-quad text labels (MAX/MIN/SF)
        assert_eq!(verts_2d.len() % 3, 0);
        assert!(verts_2d.len() > 400);

        let has_red_triad = verts_2d.iter().any(|v| {
            v.pos_px[0] < 100.0 && v.pos_px[1] > 620.0 && v.color[0] > 0.8 && v.color[1] < 0.4
        });
        let has_green_triad = verts_2d.iter().any(|v| {
            v.pos_px[0] < 100.0 && v.pos_px[1] > 620.0 && v.color[1] > 0.7 && v.color[0] < 0.4
        });
        let has_blue_triad = verts_2d.iter().any(|v| {
            v.pos_px[0] < 100.0 && v.pos_px[1] > 620.0 && v.color[2] > 0.8 && v.color[0] < 0.4
        });
        assert!(has_red_triad, "expected red X triad vertices");
        assert!(has_green_triad, "expected green Y triad vertices");
        assert!(has_blue_triad, "expected blue Z triad vertices");

        let has_viewcube = verts_2d
            .iter()
            .any(|v| v.pos_px[0] > 1180.0 && v.pos_px[1] < 100.0);
        assert!(has_viewcube, "expected top-right ViewCube vertices");

        assert!(verts_2d.iter().any(|v| (v.scalar_t - 1.0).abs() < 1e-6));
        assert!(verts_2d.iter().any(|v| v.scalar_t.abs() < 1e-6));

        // Compare colorbar vertex count with vs without legend to confirm text quads are emitted.
        let mut scene_no_legend = scene.clone();
        scene_no_legend.scalar_legend = None;
        let (_, verts_2d_no_legend) = build_scene_overlays_gpu(&scene_no_legend, &cam, 1280, 720);
        // Colorbar card + gradient + borders + ticks + 5x7 text ("VON MISES (MPa)", MAX, MIN, SF)
        // must contribute well over 200 vertices beyond the 18 base card/bar/badge quad vertices.
        assert!(verts_2d.len() > verts_2d_no_legend.len() + 200);
    }

    #[test]
    fn msaa_sample_count_and_opaque_translucent_body_partitioning() -> Result<(), ViewError> {
        // MSAA sample count normalization supports 1x and 4x.
        assert_eq!(normalize_sample_count(0), 1);
        assert_eq!(normalize_sample_count(1), 1);
        assert_eq!(normalize_sample_count(2), 1);
        assert_eq!(normalize_sample_count(4), 4);
        assert_eq!(normalize_sample_count(8), 4);

        let mut model = BrepModel::new();
        let s1 = model.make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
        let s2 = model.make_box([20.0, 0.0, 0.0], [30.0, 10.0, 10.0])?;
        let s3 = model.make_box([50.0, 0.0, 0.0], [60.0, 10.0, 10.0])?;
        let s4 = model.make_box([80.0, 0.0, 0.0], [90.0, 10.0, 10.0])?;

        let mut scene = CadScene::new();
        scene.camera.eye = [0.0, 0.0, 100.0];
        scene.add_solid(
            BodyId(1),
            "OpaqueSteel",
            &model,
            s1,
            TessellationLod::Fine,
            DisplayMaterial::steel(),
        )?;
        scene.add_solid(
            BodyId(2),
            "NearGlass",
            &model,
            s2,
            TessellationLod::Fine,
            DisplayMaterial::translucent_xray(),
        )?;
        scene.add_solid(
            BodyId(3),
            "FarGlass",
            &model,
            s3,
            TessellationLod::Fine,
            DisplayMaterial::translucent_xray(),
        )?;
        scene.add_solid(
            BodyId(4),
            "XraySelected",
            &model,
            s4,
            TessellationLod::Fine,
            DisplayMaterial::aluminum(),
        )?;
        scene.selection.selected_bodies.insert(BodyId(4));
        scene.selection.xray_selected = true;

        let (opaque, translucent) = partition_visible_bodies(&scene);
        assert_eq!(opaque, vec![BodyId(1)]);
        // Back-to-front order from eye at [0, 0, 100]: Body 4 (x~85), Body 3 (x~55), Body 2 (x~25).
        assert_eq!(translucent, vec![BodyId(4), BodyId(3), BodyId(2)]);

        // Hidden bodies are excluded from both passes.
        if let Some(b) = scene.bodies.get_mut(&BodyId(1)) {
            b.visible = false;
        }
        let (opaque_after, _) = partition_visible_bodies(&scene);
        assert!(opaque_after.is_empty());
        Ok(())
    }

    #[test]
    fn pack_body_styles_encodes_all_eight_bsdf_params_and_routes_transmission()
    -> Result<(), ViewError> {
        let mut model = cadr::brep::BrepModel::new();
        let solid = model.make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
        let mut scene = CadScene::new();
        scene.shading = ShadingMode::RealisticPbr;
        let mat = DisplayMaterial {
            base_rgb: [0.9, 0.2, 0.1],
            metallic: 0.0,
            roughness: 0.15,
            opacity: 1.0,
            ior: 1.52,
            transmission: 0.9,
            clearcoat: 0.85,
            clearcoat_roughness: 0.05,
            anisotropy: 0.6,
        };
        scene.add_solid(
            BodyId(1),
            "GlassCoat",
            &model,
            solid,
            TessellationLod::Fine,
            mat,
        )?;

        let styles = pack_body_styles(&scene, None);
        assert_eq!(styles.len(), 1);
        let s = styles[0];
        assert_eq!(s.base_color, [0.9, 0.2, 0.1, 1.0]);
        assert!((s.pbr_ext[0] - 1.52).abs() < 1e-6);
        assert!((s.pbr_ext[1] - 0.9).abs() < 1e-6);
        assert!((s.pbr_ext[2] - 0.85).abs() < 1e-6);
        assert!((s.pbr_ext[3] - 0.05).abs() < 1e-6);
        let aniso_i16 = ((s.meta[2] >> 16) & 0xFFFF) as u16 as i16;
        assert!((f32::from(aniso_i16) / 32767.0 - 0.6).abs() < 1e-3);

        let (opaque, translucent) = partition_visible_bodies(&scene);
        assert!(opaque.is_empty());
        assert_eq!(translucent, vec![BodyId(1)]);
        Ok(())
    }
}
