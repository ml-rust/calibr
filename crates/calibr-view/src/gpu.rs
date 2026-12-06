//! Optional `wgpu` 30 WGSL viewport shader and zero-readback render pipeline for Calibr.

use std::collections::BTreeMap;
use std::mem::offset_of;
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use calibr_model::BodyId;

use crate::camera::{norm3, sub3};
use crate::error::ViewError;
use crate::scene::{CadScene, DiffTag, SceneBody, ShadingMode};
use crate::theme::{ThemeMode, ThemePalette};
use crate::uniforms::{
    BODY_FLAG_FASTENER, BODY_FLAG_HOVERED, BODY_FLAG_SELECTED, BODY_FLAG_XRAY, FrameUniforms,
    GpuBodyStyle, GpuSelectedFace, GridUniforms, NO_ENTITY_ID,
};

/// Complete WGSL vertex and fragment shader source consuming [`FrameUniforms`],
/// per-body [`GpuBodyStyle`] storage buffers, multi-selection [`GpuSelectedFace`] buffers,
/// and the workplane-aligned infinite grid pass ([`GridUniforms`]).
pub const CAD_WGSL_SHADER: &str = r#"
struct FrameUniforms {
    view_proj: mat4x4<f32>,
    section_planes: array<vec4<f32>, 6>,
    light_dir_ambient: vec4<f32>,
    base_color: vec4<f32>,
    wire_color: vec4<f32>,
    render_params: vec4<u32>,
    hover_select_ids: vec4<u32>,
    analysis_vec: vec4<f32>,
};

struct GpuBodyStyle {
    base_color: vec4<f32>,
    meta: vec4<u32>,
};

struct GpuSelectedFace {
    body_id: u32,
    face_id: u32,
};

struct GridUniforms {
    inv_view_proj: mat4x4<f32>,
    eye_offset_step: vec4<f32>,
    rte_origin_fade: vec4<f32>,
    grid_minor_color: vec4<f32>,
    grid_major_color: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

@group(0) @binding(1)
var<storage, read> body_styles: array<GpuBodyStyle>;

@group(0) @binding(2)
var<storage, read> selected_faces: array<GpuSelectedFace>;

@group(0) @binding(3)
var<uniform> grid: GridUniforms;

struct SurfaceVertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) body_id: u32,
    @location(3) face_id: u32,
    @location(4) barycentric: vec3<f32>,
};

struct SurfaceVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_rte: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) @interpolate(flat) ids: vec2<u32>,
    @location(3) barycentric: vec3<f32>,
};

struct EdgeVertexIn {
    @location(0) position: vec3<f32>,
};

struct EdgeVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_rte: vec3<f32>,
};

struct GridVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

struct GridFragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@vertex
fn vs_main(in: SurfaceVertexIn) -> SurfaceVertexOut {
    var out: SurfaceVertexOut;
    out.clip_pos = frame.view_proj * vec4<f32>(in.position, 1.0);
    out.world_rte = in.position;
    out.normal = in.normal;
    out.ids = vec2<u32>(in.body_id, in.face_id);
    out.barycentric = in.barycentric;
    return out;
}

fn clip_against_sections(world_rte: vec3<f32>) {
    let mask = frame.render_params.y;
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        if ((mask & (1u << i)) != 0u) {
            let p = frame.section_planes[i];
            if (dot(p.xyz, world_rte) + p.w > 0.0) {
                discard;
            }
        }
    }
}

fn curvature_ramp(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    if (t < 0.25) {
        let u = t / 0.25;
        return vec3<f32>(0.14, 0.34 + 0.42 * u, 0.78 + 0.14 * u);
    } else if (t < 0.55) {
        let u = (t - 0.25) / 0.30;
        return vec3<f32>(0.14 + 0.18 * u, 0.76 + 0.12 * u, 0.92 - 0.56 * u);
    } else if (t < 0.80) {
        let u = (t - 0.55) / 0.25;
        return vec3<f32>(0.32 + 0.62 * u, 0.88 - 0.12 * u, 0.36 - 0.26 * u);
    }
    let u = (t - 0.80) / 0.20;
    return vec3<f32>(0.94, 0.76 - 0.54 * u, 0.10 + 0.10 * u);
}

fn lookup_body_style(body_id: u32) -> GpuBodyStyle {
    let n = arrayLength(&body_styles);
    for (var i: u32 = 0u; i < n; i = i + 1u) {
        if (body_styles[i].meta.x == body_id) {
            return body_styles[i];
        }
    }
    return GpuBodyStyle(frame.base_color, vec4<u32>(body_id, 0u, 0u, 0u));
}

fn is_face_multi_selected(body_id: u32, face_id: u32) -> bool {
    let n = arrayLength(&selected_faces);
    for (var i: u32 = 0u; i < n; i = i + 1u) {
        let sf = selected_faces[i];
        if (sf.body_id == 4294967295u) {
            break;
        }
        if (sf.body_id == body_id && sf.face_id == face_id) {
            return true;
        }
    }
    return false;
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let c = clamp(cos_theta, 0.0, 1.0);
    return f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - c, 5.0);
}

fn ggx_distribution(n_dot_h: f32, roughness: f32) -> f32 {
    let r = clamp(roughness, 0.04, 1.0);
    let a = r * r;
    let a2 = a * a;
    let ndh = clamp(n_dot_h, 0.0, 1.0);
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(3.14159265 * denom * denom, 1e-6);
}

fn smith_geometry_ggx(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    let r = clamp(roughness, 0.04, 1.0);
    let k = (r + 1.0) * (r + 1.0) * 0.125;
    let ndv = clamp(n_dot_v, 0.0, 1.0);
    let ndl = clamp(n_dot_l, 0.0, 1.0);
    let gv = ndv / max(ndv * (1.0 - k) + k, 1e-6);
    let gl = ndl / max(ndl * (1.0 - k) + k, 1e-6);
    return clamp(gv * gl, 0.0, 1.0);
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let v = max(x, vec3<f32>(0.0));
    let num = v * (2.51 * v + vec3<f32>(0.03));
    let den = v * (2.43 * v + vec3<f32>(0.59)) + vec3<f32>(0.14);
    return clamp(num / max(den, vec3<f32>(1e-6)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn eval_cook_torrance_pbr(
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    ambient: f32,
) -> vec3<f32> {
    let n_dot_v = max(dot(n, v), 1e-4);
    let n_dot_l = max(dot(n, l), 0.0);
    let h = normalize(v + l);
    let n_dot_h = max(dot(n, h), 0.0);
    let h_dot_v = clamp(dot(h, v), 0.0, 1.0);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let f = fresnel_schlick(h_dot_v, f0);
    let d = ggx_distribution(n_dot_h, roughness);
    let g = smith_geometry_ggx(n_dot_v, n_dot_l, roughness);
    let spec = f * ((d * g) / max(4.0 * n_dot_v * n_dot_l, 1e-4));
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let direct = (kd * albedo * 0.318309886 + spec) * vec3<f32>(2.6, 2.55, 2.48) * n_dot_l;
    let hemi = 0.5 + 0.5 * n.z;
    let ao = 0.60 + 0.40 * hemi;
    let sky_irr = mix(vec3<f32>(0.22, 0.24, 0.28), vec3<f32>(0.72, 0.76, 0.84), hemi);
    let ibl = (kd * albedo * sky_irr + f * sky_irr * (1.0 - 0.5 * roughness)) * (ambient + 0.35) * ao;
    return aces_tonemap(direct + ibl);
}

@fragment
fn fs_main(in: SurfaceVertexOut) -> @location(0) vec4<f32> {
    // Evaluate screen-space derivatives in uniform control flow prior to section discard.
    let dn_dx = dpdx(in.normal);
    let dn_dy = dpdy(in.normal);
    let db_dx = dpdx(in.barycentric);
    let db_dy = dpdy(in.barycentric);

    let style = lookup_body_style(in.ids.x);
    let body_flags = style.meta.y;
    let diff_tag = style.meta.z;
    let flags = frame.render_params.z;

    let exclude_fastener = ((flags & 16u) != 0u) && ((body_flags & 4u) != 0u);
    if (!exclude_fastener) {
        clip_against_sections(in.world_rte);
    }

    let to_eye = grid.eye_offset_step.xyz - in.world_rte;
    let eye_dist = length(to_eye);
    var v_dir = vec3<f32>(0.0, 0.0, 1.0);
    if (eye_dist > 1e-6) {
        v_dir = normalize(to_eye);
    }
    var n = normalize(in.normal);
    if (dot(n, v_dir) < 0.0) {
        n = -n;
    }

    let key_dir = normalize(frame.light_dir_ambient.xyz);
    let ambient = frame.light_dir_ambient.w;
    let mode = frame.render_params.x;

    var rgb = style.base_color.rgb;
    var alpha = style.base_color.a;

    if (diff_tag == 1u) {
        rgb = mix(rgb, vec3<f32>(0.16, 0.78, 0.44), 0.45);
    } else if (diff_tag == 2u) {
        rgb = mix(rgb, vec3<f32>(0.90, 0.25, 0.28), 0.45);
    } else if (diff_tag == 3u) {
        rgb = mix(rgb, vec3<f32>(0.94, 0.68, 0.16), 0.45);
    }

    if (mode == 1u) {
        // Wireframe via barycentric screen-space distance.
        let fw = abs(db_dx) + abs(db_dy);
        let d_bary = smoothstep(vec3<f32>(0.0), fw * 1.35 + vec3<f32>(1e-5), in.barycentric);
        let edge_f = 1.0 - min(min(d_bary.x, d_bary.y), d_bary.z);
        if (edge_f < 0.12) {
            discard;
        }
        rgb = frame.wire_color.rgb;
        alpha = edge_f;
    } else if (mode == 2u) {
        // HiddenLine matte occlusion fill.
        let is_light = (flags & 1u) != 0u;
        let fill = select(vec3<f32>(0.125, 0.141, 0.173), vec3<f32>(0.973, 0.980, 0.988), is_light);
        let k = 0.92 + 0.08 * max(dot(n, key_dir), 0.0);
        rgb = fill * k;
    } else if (mode == 3u) {
        // Zebra surface continuity stripes.
        let refl = reflect(-v_dir, n);
        let stripe_axis = normalize(vec3<f32>(0.28, 0.48, 0.83));
        let freq = f32(max(frame.render_params.w, 1u));
        let s = sin(dot(refl, stripe_axis) * freq * 3.14159265);
        let band = smoothstep(-0.14, 0.14, s);
        let v = 0.04 + 0.92 * band;
        rgb = vec3<f32>(v, v, v);
    } else if (mode == 4u) {
        // Mean curvature heatmap via screen-space normal derivatives.
        let curv = (length(dn_dx) + length(dn_dy)) * max(frame.analysis_vec.w, 0.01) * 4.0;
        rgb = curvature_ramp(curv);
    } else if (mode == 5u) {
        // Draft angle analysis relative to pull vector.
        let pull = normalize(frame.analysis_vec.xyz);
        let sin_draft = clamp(dot(n, pull), -1.0, 1.0);
        let draft_deg = asin(sin_draft) * 57.2957795;
        var ramp = vec3<f32>(0.14, 0.72, 0.46);
        if (draft_deg < -0.5) {
            ramp = vec3<f32>(0.88, 0.22, 0.28);
        } else if (draft_deg < 3.0) {
            let u = clamp((draft_deg + 0.5) / 3.5, 0.0, 1.0);
            ramp = vec3<f32>(0.94 - 0.14 * u, 0.45 + 0.40 * u, 0.18);
        }
        rgb = ramp * (0.65 + 0.35 * max(dot(n, key_dir), 0.0));
    } else if (mode == 6u) {
        // Cook-Torrance GGX PBR with procedural hemisphere IBL and ACES tone mapping.
        rgb = eval_cook_torrance_pbr(rgb, 0.65, 0.34, n, v_dir, key_dir, ambient);
    } else {
        // Matte dual-lobe PBR with hemisphere AO.
        let hemi = 0.5 + 0.5 * n.z;
        let ao = 0.55 + 0.45 * hemi;
        let n_dot_l = max(dot(n, key_dir), 0.0);
        let h_vec = normalize(key_dir + v_dir);
        let n_dot_h = max(dot(n, h_vec), 0.0);
        let h_safe = max(n_dot_h, 1e-6);
        let spec = (pow(h_safe, 24.0) * 0.22 + pow(h_safe, 88.0) * 0.28) * n_dot_l;
        let fill_dir = normalize(vec3<f32>(-0.60, 0.50, 0.35));
        let n_dot_fill = max(dot(n, fill_dir), 0.0);
        let fresnel_base = max(1.0 - max(dot(n, v_dir), 0.0), 1e-6);
        let fresnel = pow(fresnel_base, 4.0);
        rgb = rgb * (ambient * ao + 0.85 * n_dot_l + 0.28 * n_dot_fill)
            + vec3<f32>(spec + 0.08 * fresnel);
    }

    // Per-body and multi-face selection + hover highlights.
    let body_selected = (body_flags & 1u) != 0u;
    let body_hovered = (body_flags & 2u) != 0u;
    let uniform_selected = (in.ids.x == frame.hover_select_ids.z)
        && (frame.hover_select_ids.w == 4294967295u || in.ids.y == frame.hover_select_ids.w);
    let face_selected = is_face_multi_selected(in.ids.x, in.ids.y);
    let is_selected = body_selected || uniform_selected || face_selected;

    let is_hovered = (in.ids.x == frame.hover_select_ids.x
        && (frame.hover_select_ids.y == 4294967295u || in.ids.y == frame.hover_select_ids.y))
        || (body_hovered && frame.hover_select_ids.y == 4294967295u);

    if (is_selected) {
        rgb = mix(rgb, vec3<f32>(0.055, 0.647, 0.914), 0.36);
        if ((flags & 2u) != 0u || (body_flags & 8u) != 0u) {
            alpha = min(alpha, 0.35);
        }
    } else if (is_hovered) {
        rgb = mix(rgb, vec3<f32>(0.220, 0.741, 0.973), 0.24);
    }

    return vec4<f32>(rgb, alpha);
}

@vertex
fn vs_edge(in: EdgeVertexIn) -> EdgeVertexOut {
    var out: EdgeVertexOut;
    var pos = frame.view_proj * vec4<f32>(in.position, 1.0);
    pos.z = pos.z - 1.5e-4 * pos.w;
    out.clip_pos = pos;
    out.world_rte = in.position;
    return out;
}

@fragment
fn fs_edge(in: EdgeVertexOut) -> @location(0) vec4<f32> {
    clip_against_sections(in.world_rte);
    return frame.wire_color;
}

@vertex
fn vs_grid(@builtin(vertex_index) vid: u32) -> GridVertexOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = pos[vid];
    var out: GridVertexOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.ndc = p;
    return out;
}

@fragment
fn fs_grid(in: GridVertexOut) -> GridFragOut {
    let near_h = grid.inv_view_proj * vec4<f32>(in.ndc, 0.0, 1.0);
    let far_h = grid.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let near_rte = near_h.xyz / max(abs(near_h.w), 1e-6) * sign(near_h.w);
    let far_rte = far_h.xyz / max(abs(far_h.w), 1e-6) * sign(far_h.w);
    let dir = far_rte - near_rte;

    let plane_z_rte = -grid.rte_origin_fade.z;
    let denom = dir.z;
    if (abs(denom) < 1e-6) {
        discard;
    }
    let t = (plane_z_rte - near_rte.z) / denom;
    if (t <= 0.0 || t >= 1.0) {
        discard;
    }

    let hit_rte = near_rte + dir * t;
    let world_xy = hit_rte.xy + grid.rte_origin_fade.xy;

    let step_minor = max(grid.eye_offset_step.w, 0.1);
    let step_major = step_minor * 10.0;

    let coord_minor = world_xy / step_minor;
    let fw_minor = max(fwidth(coord_minor), vec2<f32>(1e-5, 1e-5));
    let grid_m = abs(fract(coord_minor - 0.5) - 0.5) / fw_minor;
    let minor_line = 1.0 - min(min(grid_m.x, grid_m.y), 1.0);

    let coord_major = world_xy / step_major;
    let fw_major = max(fwidth(coord_major), vec2<f32>(1e-5, 1e-5));
    let grid_M = abs(fract(coord_major - 0.5) - 0.5) / fw_major;
    let major_line = 1.0 - min(min(grid_M.x, grid_M.y), 1.0);

    let fw_world = max(fwidth(world_xy), vec2<f32>(1e-5, 1e-5));
    let x_axis = 1.0 - clamp(abs(world_xy.y) / (fw_world.y * 1.4), 0.0, 1.0);
    let y_axis = 1.0 - clamp(abs(world_xy.x) / (fw_world.x * 1.4), 0.0, 1.0);

    let fade_r = max(grid.rte_origin_fade.w, 10.0);
    let cam_dist = length(hit_rte - grid.eye_offset_step.xyz);
    let fade = clamp(1.0 - cam_dist / fade_r, 0.0, 1.0);
    let fade_sq = fade * fade;

    var col = grid.grid_minor_color;
    var alpha = minor_line * grid.grid_minor_color.a * 0.7;

    if (major_line > 0.01) {
        let ma = major_line * grid.grid_major_color.a;
        if (ma >= alpha) {
            col = grid.grid_major_color;
            alpha = ma;
        }
    }
    if (x_axis > 0.05) {
        col = vec4<f32>(0.85, 0.28, 0.30, 0.72);
        alpha = max(alpha, x_axis * 0.72);
    }
    if (y_axis > 0.05) {
        col = vec4<f32>(0.24, 0.74, 0.42, 0.72);
        alpha = max(alpha, y_axis * 0.72);
    }

    alpha = alpha * fade_sq;
    if (alpha < 0.01) {
        discard;
    }

    let clip = frame.view_proj * vec4<f32>(hit_rte, 1.0);
    let depth = clip.z / clip.w;
    if (depth < 0.0 || depth > 1.0) {
        discard;
    }

    return GridFragOut(vec4<f32>(col.rgb, alpha), depth);
}
"#;

/// GPU vertex record uploaded for shaded B-Rep triangle meshes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuVertex {
    /// RTE-shifted 3D vertex position (`position_world - rte_origin`).
    pub position: [f32; 3],
    /// Outward surface normal.
    pub normal: [f32; 3],
    /// Owning [`calibr_model::BodyId`] raw index.
    pub body_id: u32,
    /// Owning [`cadr::brep::FaceId`] raw index.
    pub face_id: u32,
    /// Triangle corner barycentric coordinates (`[1,0,0]`, `[0,1,0]`, `[0,0,1]`).
    pub barycentric: [f32; 3],
}

/// GPU line vertex record uploaded for sharp B-Rep crease and boundary edges.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuEdgeVertex {
    /// RTE-shifted 3D edge polyline position (`position_world - rte_origin`).
    pub position: [f32; 3],
}

const SURFACE_VERTEX_ATTRS: [wgpu::VertexAttribute; 5] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: offset_of!(GpuVertex, position) as u64,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: offset_of!(GpuVertex, normal) as u64,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Uint32,
        offset: offset_of!(GpuVertex, body_id) as u64,
        shader_location: 2,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Uint32,
        offset: offset_of!(GpuVertex, face_id) as u64,
        shader_location: 3,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: offset_of!(GpuVertex, barycentric) as u64,
        shader_location: 4,
    },
];

const EDGE_VERTEX_ATTRS: [wgpu::VertexAttribute; 1] = [wgpu::VertexAttribute {
    format: wgpu::VertexFormat::Float32x3,
    offset: offset_of!(GpuEdgeVertex, position) as u64,
    shader_location: 0,
}];

/// Cached per-body GPU vertex, index, and edge buffers for zero-rebuild camera navigation.
struct BodyGpuBuffers {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    edge_buffer: Option<wgpu::Buffer>,
    edge_vertex_count: u32,
    tri_count: usize,
    edge_count: usize,
    vertex_count: usize,
}

/// Compiled `wgpu` 30 CAD surface, sharp-edge, and infinite-grid render pipelines
/// supporting zero-readback rendering directly into a target [`wgpu::TextureView`].
pub struct WgpuViewportPipeline {
    /// Compiled WGSL shader module.
    pub shader: wgpu::ShaderModule,
    /// Bind group layout binding [`FrameUniforms`], [`GpuBodyStyle`], [`GpuSelectedFace`], and [`GridUniforms`].
    pub bind_group_layout: wgpu::BindGroupLayout,
    /// Shared pipeline layout.
    pub pipeline_layout: wgpu::PipelineLayout,
    /// Surface triangle pipeline (`vs_main` / `fs_main`).
    pub surface_pipeline: wgpu::RenderPipeline,
    /// Depth-biased sharp edge line pipeline (`vs_edge` / `fs_edge`).
    pub edge_pipeline: wgpu::RenderPipeline,
    /// Workplane-aligned infinite grid pipeline (`vs_grid` / `fs_grid`).
    pub grid_pipeline: wgpu::RenderPipeline,
    /// Uniform GPU buffer storing the 256-byte [`FrameUniforms`].
    pub uniform_buffer: wgpu::Buffer,
    /// Storage GPU buffer storing per-body [`GpuBodyStyle`] entries.
    pub body_style_buffer: wgpu::Buffer,
    /// Storage GPU buffer storing multi-selected [`GpuSelectedFace`] pairs.
    pub selected_face_buffer: wgpu::Buffer,
    /// Uniform GPU buffer storing the 128-byte [`GridUniforms`].
    pub grid_uniform_buffer: wgpu::Buffer,
    /// Bound uniform and storage group for `@group(0)`.
    pub bind_group: wgpu::BindGroup,
    depth_format: wgpu::TextureFormat,
    sample_count: u32,
    depth_texture: Option<wgpu::Texture>,
    depth_view: Option<wgpu::TextureView>,
    depth_size: (u32, u32),
    body_style_capacity: usize,
    selected_face_capacity: usize,
    rte_origin: [f64; 3],
    body_buffers: BTreeMap<BodyId, BodyGpuBuffers>,
}

impl WgpuViewportPipeline {
    /// Compiles [`CAD_WGSL_SHADER`] and builds surface, edge, and infinite-grid pipelines on `device`.
    pub fn new(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("calibr_cad_shader"),
            source: wgpu::ShaderSource::Wgsl(CAD_WGSL_SHADER.into()),
        });

        let uniform_size = std::mem::size_of::<FrameUniforms>() as u64;
        let body_style_size = std::mem::size_of::<GpuBodyStyle>() as u64;
        let selected_face_size = std::mem::size_of::<GpuSelectedFace>() as u64;
        let grid_uniform_size = std::mem::size_of::<GridUniforms>() as u64;

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("calibr_cad_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(uniform_size),
                    },
                    count: None,
                },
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
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(grid_uniform_size),
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("calibr_cad_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let samples = sample_count.max(1);
        let surface_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("calibr_cad_surface_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(Self::vertex_layout())],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let edge_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("calibr_cad_edge_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_edge"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(Self::edge_vertex_layout())],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_edge"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let grid_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("calibr_cad_grid_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_grid"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_grid"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("calibr_cad_frame_uniforms"),
            size: uniform_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let body_style_capacity = 32;
        let body_style_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("calibr_cad_body_styles"),
            size: (body_style_capacity as u64) * body_style_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let selected_face_capacity = 64;
        let selected_face_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("calibr_cad_selected_faces"),
            size: (selected_face_capacity as u64) * selected_face_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let grid_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("calibr_cad_grid_uniforms"),
            size: grid_uniform_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = Self::create_bind_group(
            device,
            &bind_group_layout,
            &uniform_buffer,
            &body_style_buffer,
            &selected_face_buffer,
            &grid_uniform_buffer,
        );

        Self {
            shader,
            bind_group_layout,
            pipeline_layout,
            surface_pipeline,
            edge_pipeline,
            grid_pipeline,
            uniform_buffer,
            body_style_buffer,
            selected_face_buffer,
            grid_uniform_buffer,
            bind_group,
            depth_format,
            sample_count: samples,
            depth_texture: None,
            depth_view: None,
            depth_size: (0, 0),
            body_style_capacity,
            selected_face_capacity,
            rte_origin: [0.0, 0.0, 0.0],
            body_buffers: BTreeMap::new(),
        }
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

    /// Returns the vertex buffer layout matching [`GpuVertex`].
    #[inline]
    pub const fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &SURFACE_VERTEX_ATTRS,
        }
    }

    /// Returns the vertex buffer layout matching [`GpuEdgeVertex`].
    #[inline]
    pub const fn edge_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuEdgeVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &EDGE_VERTEX_ATTRS,
        }
    }

    /// Uploads the 256-byte `uniforms` struct into `self.uniform_buffer` via `queue`.
    #[inline]
    pub fn write_uniforms(&self, queue: &wgpu::Queue, uniforms: &FrameUniforms) {
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(uniforms));
    }

    /// Ensures the internal `Depth32Float` attachment matches `width x height`.
    pub fn ensure_depth_texture(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if self.depth_size == (width, height) && self.depth_view.is_some() {
            return;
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
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.depth_texture = Some(tex);
        self.depth_view = Some(view);
        self.depth_size = (width, height);
    }

    /// Drops all cached per-body GPU geometry buffers, forcing re-upload on the next frame.
    pub fn clear_body_buffers(&mut self) {
        self.body_buffers.clear();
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

        for (&body_id, body) in &scene.bodies {
            let needs_upload = self.body_buffers.get(&body_id).is_none_or(|buf| {
                buf.tri_count != body.mesh.welded_triangles.len()
                    || buf.edge_count != body.mesh.edges.len()
                    || buf.vertex_count != body.mesh.welded_positions.len()
            });
            if needs_upload
                && let Some(gpu_buf) = build_body_gpu_buffers(device, body, self.rte_origin)
            {
                self.body_buffers.insert(body_id, gpu_buf);
            }
        }

        // Pack per-body material and selection flags into the storage buffer.
        let mut styles: Vec<GpuBodyStyle> = Vec::with_capacity(scene.bodies.len().max(1));
        for (&body_id, body) in &scene.bodies {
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
            if scene.selection.xray_selected && scene.selection.selected_bodies.contains(&body_id) {
                body_flags |= BODY_FLAG_XRAY;
            }
            let diff_u32 = match body.diff_tag {
                DiffTag::Unchanged => 0,
                DiffTag::Added => 1,
                DiffTag::Removed => 2,
                DiffTag::Modified => 3,
            };
            styles.push(GpuBodyStyle {
                base_color: [
                    body.material.base_rgb[0],
                    body.material.base_rgb[1],
                    body.material.base_rgb[2],
                    body.material.opacity,
                ],
                meta: [
                    u32::try_from(body_id.0).unwrap_or(NO_ENTITY_ID),
                    body_flags,
                    diff_u32,
                    0,
                ],
            });
        }
        if styles.is_empty() {
            styles.push(GpuBodyStyle {
                base_color: [0.76, 0.78, 0.81, 1.0],
                meta: [NO_ENTITY_ID, 0, 0, 0],
            });
        }

        // Pack all selected (body_id, face_id) pairs terminated by a sentinel entry.
        let mut sel_faces: Vec<GpuSelectedFace> =
            Vec::with_capacity(scene.selection.selected_faces.len() + 1);
        for &(bid, fid) in &scene.selection.selected_faces {
            sel_faces.push(GpuSelectedFace {
                body_id: u32::try_from(bid.0).unwrap_or(NO_ENTITY_ID),
                face_id: fid.index(),
            });
        }
        sel_faces.push(GpuSelectedFace {
            body_id: NO_ENTITY_ID,
            face_id: NO_ENTITY_ID,
        });

        let mut rebuild_bg = false;
        if styles.len() > self.body_style_capacity {
            let next_cap = styles.len().next_power_of_two().max(32);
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
            let next_cap = sel_faces.len().next_power_of_two().max(64);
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
        if width == 0 || height == 0 {
            return Err(ViewError::InvalidViewport(width, height));
        }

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

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("calibr_cad_render_encoder"),
        });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("calibr_cad_render_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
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

            // 1. Shaded / wireframe / analysis surface pass per visible body.
            pass.set_pipeline(&self.surface_pipeline);
            for (&body_id, body) in &scene.bodies {
                if !body.visible {
                    continue;
                }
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

            // 2. Depth-biased B-Rep crease edge line-list pass.
            let draw_edges = matches!(
                scene.shading,
                ShadingMode::ShadedWithEdges | ShadingMode::HiddenLine | ShadingMode::Wireframe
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

            // 3. Workplane-aligned infinite metric grid pass (depth-tested against geometry).
            if scene.show_grid {
                pass.set_pipeline(&self.grid_pipeline);
                pass.draw(0..3, 0..1);
            }
        }

        queue.submit(std::iter::once(encoder.finish()));
        Ok(())
    }
}

fn build_body_gpu_buffers(
    device: &wgpu::Device,
    body: &SceneBody,
    rte_origin: [f64; 3],
) -> Option<BodyGpuBuffers> {
    let tri_count = body.mesh.welded_triangles.len();
    let mut vertices = Vec::with_capacity(tri_count * 3);
    let mut indices = Vec::with_capacity(tri_count * 3);
    let bid_u32 = u32::try_from(body.id.0).unwrap_or(NO_ENTITY_ID);
    let barys = [[1.0_f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    for (ti, &[a, b, c]) in body.mesh.welded_triangles.iter().enumerate() {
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
            let p = body.mesh.welded_positions.get(tri_idx[k]).copied()?;
            let n = normals[k];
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

    Some(BodyGpuBuffers {
        vertex_buffer,
        index_buffer,
        index_count: u32::try_from(indices.len()).unwrap_or(0),
        edge_buffer,
        edge_vertex_count,
        tri_count,
        edge_count: body.mesh.edges.len(),
        vertex_count: body.mesh.welded_positions.len(),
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
    use super::*;

    #[test]
    fn gpu_vertex_layouts_and_wgsl_entry_points() {
        assert_eq!(std::mem::size_of::<GpuVertex>(), 44);
        assert_eq!(std::mem::align_of::<GpuVertex>(), 4);
        assert_eq!(std::mem::size_of::<GpuEdgeVertex>(), 12);
        assert_eq!(std::mem::align_of::<GpuEdgeVertex>(), 4);
        assert_eq!(std::mem::size_of::<GpuBodyStyle>(), 32);
        assert_eq!(std::mem::size_of::<GpuSelectedFace>(), 8);
        assert_eq!(std::mem::size_of::<GridUniforms>(), 128);

        let v = GpuVertex {
            position: [1.0, 2.0, 3.0],
            normal: [0.0, 0.0, 1.0],
            body_id: 1,
            face_id: 2,
            barycentric: [1.0, 0.0, 0.0],
        };
        assert_eq!(bytemuck::bytes_of(&v).len(), 44);

        let e = GpuEdgeVertex {
            position: [0.0, 1.0, 2.0],
        };
        assert_eq!(bytemuck::bytes_of(&e).len(), 12);

        let surf_layout = WgpuViewportPipeline::vertex_layout();
        assert_eq!(surf_layout.array_stride, 44);
        assert_eq!(surf_layout.attributes.len(), 5);

        let edge_layout = WgpuViewportPipeline::edge_vertex_layout();
        assert_eq!(edge_layout.array_stride, 12);
        assert_eq!(edge_layout.attributes.len(), 1);

        assert!(CAD_WGSL_SHADER.contains("struct FrameUniforms"));
        assert!(CAD_WGSL_SHADER.contains("struct GpuBodyStyle"));
        assert!(CAD_WGSL_SHADER.contains("struct GpuSelectedFace"));
        assert!(CAD_WGSL_SHADER.contains("struct GridUniforms"));
        assert!(CAD_WGSL_SHADER.contains("fn vs_main("));
        assert!(CAD_WGSL_SHADER.contains("fn fs_main("));
        assert!(CAD_WGSL_SHADER.contains("fn vs_edge("));
        assert!(CAD_WGSL_SHADER.contains("fn fs_edge("));
        assert!(CAD_WGSL_SHADER.contains("fn vs_grid("));
        assert!(CAD_WGSL_SHADER.contains("fn fs_grid("));
    }
}
