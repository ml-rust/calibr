// Soft ground-plane contact shadow pass matching pbr::ground_plane_shadow_attenuation.
// Projects the scene AABB along key_dir onto z = ground_z and blends a smooth penumbra
// contact shadow with depth testing against scene geometry.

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

struct GridUniforms {
    inv_view_proj: mat4x4<f32>,
    eye_offset_step: vec4<f32>,
    rte_origin_fade: vec4<f32>,
    grid_minor_color: vec4<f32>,
    grid_major_color: vec4<f32>,
};

struct GroundShadowUniforms {
    bounds_min_ground_z: vec4<f32>,
    bounds_max_enabled: vec4<f32>,
    key_dir_opacity: vec4<f32>,
    rte_origin_pad: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

@group(0) @binding(1)
var<uniform> grid: GridUniforms;

@group(0) @binding(2)
var<uniform> shadow: GroundShadowUniforms;

struct ShadowVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

struct ShadowFragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@vertex
fn vs_shadow(@builtin(vertex_index) vid: u32) -> ShadowVertexOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = pos[vid];
    var out: ShadowVertexOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.ndc = p;
    return out;
}

@fragment
fn fs_shadow(in: ShadowVertexOut) -> ShadowFragOut {
    if (shadow.bounds_max_enabled.w < 0.5 || shadow.key_dir_opacity.z <= 1e-4) {
        discard;
    }

    let near_h = grid.inv_view_proj * vec4<f32>(in.ndc, 0.0, 1.0);
    let far_h = grid.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let near_rte = near_h.xyz / max(abs(near_h.w), 1e-6) * sign(near_h.w);
    let far_rte = far_h.xyz / max(abs(far_h.w), 1e-6) * sign(far_h.w);
    let dir = far_rte - near_rte;

    let ground_z = shadow.bounds_min_ground_z.w;
    let plane_z_rte = ground_z - shadow.rte_origin_pad.z;
    if (abs(dir.z) < 1e-6) {
        discard;
    }
    let t_ray = (plane_z_rte - near_rte.z) / dir.z;
    if (t_ray <= 0.0 || t_ray >= 1.0) {
        discard;
    }

    let hit_rte = near_rte + dir * t_ray;
    let world_xy = hit_rte.xy + shadow.rte_origin_pad.xy;

    let bmin = shadow.bounds_min_ground_z.xyz;
    let bmax = shadow.bounds_max_enabled.xyz;
    let key = shadow.key_dir_opacity.xyz;

    let center_z = 0.5 * (bmin.z + bmax.z);
    let height = max(center_z - ground_z, 0.0);
    let shift_x = -height * (key.x / key.z);
    let shift_y = -height * (key.y / key.z);

    let cx = 0.5 * (bmin.x + bmax.x) + shift_x;
    let cy = 0.5 * (bmin.y + bmax.y) + shift_y;
    let hx = max(0.5 * (bmax.x - bmin.x), 1e-3);
    let hy = max(0.5 * (bmax.y - bmin.y), 1e-3);
    let penumbra = max(0.35 * height + 0.18 * length(vec2<f32>(hx, hy)), 1e-2);

    let dx = max(abs(world_xy.x - cx) - hx, 0.0);
    let dy = max(abs(world_xy.y - cy) - hy, 0.0);
    let outside_dist = length(vec2<f32>(dx, dy));
    let t = clamp(outside_dist / penumbra, 0.0, 1.0);
    let smooth_t = t * t * (3.0 - 2.0 * t);

    let elevation_fade = 1.0 / (1.0 + 0.08 * max(bmin.z - ground_z, 0.0));
    let max_darkening = shadow.key_dir_opacity.w * elevation_fade;
    let atten = clamp(1.0 - max_darkening * (1.0 - smooth_t), 0.35, 1.0);
    let alpha = 1.0 - atten;
    if (alpha < 0.004) {
        discard;
    }

    let clip = frame.view_proj * vec4<f32>(hit_rte, 1.0);
    let depth = clip.z / clip.w;
    if (depth < 0.0 || depth > 1.0) {
        discard;
    }

    return ShadowFragOut(vec4<f32>(0.02, 0.03, 0.05, alpha), depth);
}
