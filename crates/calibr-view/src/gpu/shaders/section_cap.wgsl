// Analytical Section Cap fill and crisp perimeter outline shader.
// Renders hatched/colored section cap geometry with distinct per-plane tint,
// alternating +/-45 deg engineering cross-hatching, and multi-plane cross-clipping.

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

struct CapVertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv_plane: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) plane_idx: u32,
    @location(5) hatch_pitch: f32,
};

struct CapVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_rte: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv_plane: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) @interpolate(flat) plane_idx: u32,
    @location(5) hatch_pitch: f32,
};

@vertex
fn vs_section_cap(in: CapVertexIn) -> CapVertexOut {
    var out: CapVertexOut;
    out.clip_pos = frame.view_proj * vec4<f32>(in.position, 1.0);
    out.world_rte = in.position;
    out.normal = in.normal;
    out.uv_plane = in.uv_plane;
    out.color = in.color;
    out.plane_idx = in.plane_idx;
    out.hatch_pitch = in.hatch_pitch;
    return out;
}

@fragment
fn fs_section_cap(in: CapVertexOut) -> @location(0) vec4<f32> {
    // Clip against all OTHER active section planes so multi-plane cuts stay watertight.
    let mask = frame.render_params.y;
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        if (i != in.plane_idx && (mask & (1u << i)) != 0u) {
            let p = frame.section_planes[i];
            if (dot(p.xyz, in.world_rte) + p.w > 1e-4) {
                discard;
            }
        }
    }

    let n = normalize(in.normal);
    let key_dir = normalize(frame.light_dir_ambient.xyz);
    let fill_dir = normalize(vec3<f32>(-0.60, 0.50, 0.35));
    let hemi = 0.5 + 0.5 * n.z;
    let ndotl = max(dot(n, key_dir), 0.0);
    let ndot_fill = max(dot(n, fill_dir), 0.0);
    let shade = clamp(0.34 + 0.30 * hemi + 0.52 * ndotl + 0.16 * ndot_fill, 0.32, 1.08);
    var rgb = in.color.rgb * shade;

    // Alternating +/-45 deg diagonal engineering cross-hatching when FLAG_HATCH_CAPS (1 << 3) is set.
    let flags = frame.render_params.z;
    if ((flags & 8u) != 0u) {
        let pitch = max(in.hatch_pitch, 0.5);
        let h_coord = select(in.uv_plane.x - in.uv_plane.y, in.uv_plane.x + in.uv_plane.y, (in.plane_idx & 1u) == 0u);
        let diag = fract(h_coord / pitch);
        if (diag < 0.18 || diag > 0.82) {
            rgb = rgb * 0.62;
        }
    }

    return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), in.color.a);
}

@vertex
fn vs_section_outline(in: CapVertexIn) -> CapVertexOut {
    var out: CapVertexOut;
    var pos = frame.view_proj * vec4<f32>(in.position, 1.0);
    // Slight forward depth bias so the crisp cap perimeter outline never z-fights with the cap fill.
    pos.z = pos.z - 2.5e-4 * pos.w;
    out.clip_pos = pos;
    out.world_rte = in.position;
    out.normal = in.normal;
    out.uv_plane = in.uv_plane;
    out.color = in.color;
    out.plane_idx = in.plane_idx;
    out.hatch_pitch = in.hatch_pitch;
    return out;
}

@fragment
fn fs_section_outline(in: CapVertexOut) -> @location(0) vec4<f32> {
    let mask = frame.render_params.y;
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        if (i != in.plane_idx && (mask & (1u << i)) != 0u) {
            let p = frame.section_planes[i];
            if (dot(p.xyz, in.world_rte) + p.w > 1e-4) {
                discard;
            }
        }
    }
    return in.color;
}
