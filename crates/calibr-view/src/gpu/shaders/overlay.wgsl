// GPU 3D overlay lines (sketch/measure/load arrows) and 2D HUD scalar colorbar legend quads.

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

struct OverlayUniforms {
    viewport_size_pad: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

@group(0) @binding(1)
var<uniform> overlay: OverlayUniforms;

struct Overlay3dIn {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct Overlay2dIn {
    @location(0) pos_px: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) scalar_t: f32,
};

struct OverlayOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) scalar_t: f32,
};

fn fea_colormap_srgb(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    if (t <= 0.22) {
        let u = t / 0.22;
        return mix(vec3<f32>(0.11, 0.30, 0.85), vec3<f32>(0.02, 0.72, 0.83), u);
    } else if (t <= 0.46) {
        let u = (t - 0.22) / 0.24;
        return mix(vec3<f32>(0.02, 0.72, 0.83), vec3<f32>(0.13, 0.78, 0.38), u);
    } else if (t <= 0.68) {
        let u = (t - 0.46) / 0.22;
        return mix(vec3<f32>(0.13, 0.78, 0.38), vec3<f32>(0.98, 0.82, 0.10), u);
    } else if (t <= 0.85) {
        let u = (t - 0.68) / 0.17;
        return mix(vec3<f32>(0.98, 0.82, 0.10), vec3<f32>(0.98, 0.45, 0.09), u);
    }
    let u = (t - 0.85) / 0.15;
    return mix(vec3<f32>(0.98, 0.45, 0.09), vec3<f32>(0.92, 0.16, 0.16), u);
}

fn fea_colormap_fos_srgb(ratio_in: f32) -> vec3<f32> {
    let r = max(ratio_in, 0.0);
    if (r < 1.0) {
        return mix(vec3<f32>(0.92, 0.16, 0.16), vec3<f32>(0.96, 0.55, 0.12), clamp(r, 0.0, 1.0));
    } else if (r < 2.0) {
        return mix(vec3<f32>(0.95, 0.78, 0.14), vec3<f32>(0.18, 0.72, 0.36), clamp(r - 1.0, 0.0, 1.0));
    }
    return vec3<f32>(0.14, 0.58, 0.84);
}

@vertex
fn vs_overlay_3d(in: Overlay3dIn) -> OverlayOut {
    var pos = frame.view_proj * vec4<f32>(in.position, 1.0);
    pos.z = pos.z - 2.0e-4 * pos.w;
    var out: OverlayOut;
    out.clip_pos = pos;
    out.color = in.color;
    out.scalar_t = -1.0;
    return out;
}

@vertex
fn vs_overlay_2d(in: Overlay2dIn) -> OverlayOut {
    let vw = max(overlay.viewport_size_pad.x, 1.0);
    let vh = max(overlay.viewport_size_pad.y, 1.0);
    let ndc_x = (in.pos_px.x / vw) * 2.0 - 1.0;
    let ndc_y = 1.0 - (in.pos_px.y / vh) * 2.0;
    var out: OverlayOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.color = in.color;
    out.scalar_t = in.scalar_t;
    return out;
}

@fragment
fn fs_overlay(in: OverlayOut) -> @location(0) vec4<f32> {
    if (in.scalar_t >= 0.0) {
        let is_fos = (frame.render_params.z & 1024u) != 0u;
        let col = select(fea_colormap_srgb(in.scalar_t), fea_colormap_fos_srgb(in.scalar_t), is_fos);
        return vec4<f32>(col, in.color.a);
    }
    return in.color;
}
