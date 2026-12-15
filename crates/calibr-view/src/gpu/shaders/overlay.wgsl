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

struct OverlayMesh3dIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

struct OverlayMesh3dOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_rte: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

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

fn srgb_to_linear_chan(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.04045) {
        return x / 12.92;
    }
    return pow((x + 0.055) / 1.055, 2.4);
}

fn linear_to_srgb_chan(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return 12.92 * x;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear_chan(rgb.r),
        srgb_to_linear_chan(rgb.g),
        srgb_to_linear_chan(rgb.b),
    );
}

fn linear_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_chan(rgb.r),
        linear_to_srgb_chan(rgb.g),
        linear_to_srgb_chan(rgb.b),
    );
}

@vertex
fn vs_overlay_mesh_3d(in: OverlayMesh3dIn) -> OverlayMesh3dOut {
    var pos = frame.view_proj * vec4<f32>(in.position, 1.0);
    pos.z = pos.z - 1.5e-4 * pos.w;
    var out: OverlayMesh3dOut;
    out.clip_pos = pos;
    out.world_rte = in.position;
    out.normal = in.normal;
    out.color = in.color;
    return out;
}

@fragment
fn fs_overlay_mesh_3d(
    in: OverlayMesh3dOut,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec4<f32> {
    clip_against_sections(in.world_rte);
    let n_len = length(in.normal);
    var n = select(vec3<f32>(0.0, 0.0, 1.0), in.normal / max(n_len, 1e-6), n_len > 1e-6);
    if (!front_facing) {
        n = -n;
    }
    let key_dir = normalize(frame.light_dir_ambient.xyz);
    let fill_dir = normalize(vec3<f32>(-0.60, 0.50, 0.35));
    let rim_dir = normalize(vec3<f32>(-0.20, 0.80, 0.40));
    let hemi = 0.5 + 0.5 * n.z;
    let ndotl_key = max(dot(n, key_dir), 0.0);
    let ndotl_fill = max(dot(n, fill_dir), 0.0);
    let ndotl_rim = max(dot(n, rim_dir), 0.0);
    let shade = clamp(0.78 + 0.08 * hemi + 0.16 * ndotl_key + 0.06 * ndotl_fill + 0.04 * ndotl_rim, 0.82, 1.04);
    let albedo_lin = srgb_to_linear(in.color.rgb);
    let lit = linear_to_srgb(albedo_lin * shade);
    return vec4<f32>(lit, in.color.a);
}
