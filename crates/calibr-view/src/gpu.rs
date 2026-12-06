//! Optional `wgpu` 30 WGSL viewport shader and render pipeline bindings for Calibr.

use std::mem::offset_of;
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};

use crate::uniforms::FrameUniforms;

/// Complete WGSL vertex and fragment shader source consuming the 256-byte [`FrameUniforms`].
///
/// Assumes vertex positions are Relative-To-Eye (RTE) shifted by `camera.eye` so the eye
/// sits at `[0.0, 0.0, 0.0]` in shader space.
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

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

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

@fragment
fn fs_main(in: SurfaceVertexOut) -> @location(0) vec4<f32> {
    // Evaluate screen-space derivatives in uniform control flow prior to section discard.
    let dn_dx = dpdx(in.normal);
    let dn_dy = dpdy(in.normal);
    let db_dx = dpdx(in.barycentric);
    let db_dy = dpdy(in.barycentric);

    clip_against_sections(in.world_rte);

    let eye_dist = length(in.world_rte);
    var v_dir = vec3<f32>(0.0, 0.0, 1.0);
    if (eye_dist > 1e-6) {
        v_dir = normalize(-in.world_rte);
    }
    var n = normalize(in.normal);
    if (dot(n, v_dir) < 0.0) {
        n = -n;
    }

    let key_dir = normalize(frame.light_dir_ambient.xyz);
    let ambient = frame.light_dir_ambient.w;
    let mode = frame.render_params.x;
    let flags = frame.render_params.z;

    var rgb = frame.base_color.rgb;
    var alpha = frame.base_color.a;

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

    // Hover and active selection highlights.
    let is_selected = (in.ids.x == frame.hover_select_ids.z)
        && (frame.hover_select_ids.w == 4294967295u || in.ids.y == frame.hover_select_ids.w);
    let is_hovered = (in.ids.x == frame.hover_select_ids.x)
        && (frame.hover_select_ids.y == 4294967295u || in.ids.y == frame.hover_select_ids.y);

    if (is_selected) {
        rgb = mix(rgb, vec3<f32>(0.055, 0.647, 0.914), 0.36);
        if ((flags & 2u) != 0u) {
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
"#;

/// GPU vertex record uploaded for shaded B-Rep triangle meshes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuVertex {
    /// RTE-shifted 3D vertex position (`position_world - camera.eye`).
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
    /// RTE-shifted 3D edge polyline position (`position_world - camera.eye`).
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

/// Compiled `wgpu` 30 CAD surface and sharp-edge render pipelines sharing a 256-byte [`FrameUniforms`] binding.
pub struct WgpuViewportPipeline {
    /// Compiled WGSL shader module.
    pub shader: wgpu::ShaderModule,
    /// Bind group layout binding [`FrameUniforms`] at `@group(0) @binding(0)`.
    pub bind_group_layout: wgpu::BindGroupLayout,
    /// Shared pipeline layout.
    pub pipeline_layout: wgpu::PipelineLayout,
    /// Surface triangle pipeline (`vs_main` / `fs_main`).
    pub surface_pipeline: wgpu::RenderPipeline,
    /// Depth-biased sharp edge line pipeline (`vs_edge` / `fs_edge`).
    pub edge_pipeline: wgpu::RenderPipeline,
    /// Uniform GPU buffer storing the 256-byte [`FrameUniforms`].
    pub uniform_buffer: wgpu::Buffer,
    /// Bound uniform group for `@group(0)`.
    pub bind_group: wgpu::BindGroup,
}

impl WgpuViewportPipeline {
    /// Compiles [`CAD_WGSL_SHADER`] and builds surface + edge render pipelines on `device`.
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
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("calibr_cad_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(uniform_size),
                },
                count: None,
            }],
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

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("calibr_cad_frame_uniforms"),
            size: uniform_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("calibr_cad_bg"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        Self {
            shader,
            bind_group_layout,
            pipeline_layout,
            surface_pipeline,
            edge_pipeline,
            uniform_buffer,
            bind_group,
        }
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
        assert!(CAD_WGSL_SHADER.contains("fn vs_main("));
        assert!(CAD_WGSL_SHADER.contains("fn fs_main("));
        assert!(CAD_WGSL_SHADER.contains("fn vs_edge("));
        assert!(CAD_WGSL_SHADER.contains("fn fs_edge("));
    }
}
