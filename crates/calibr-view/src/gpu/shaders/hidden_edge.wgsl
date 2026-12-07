// Dashed occluded back-edge shader for ShadingMode::HiddenLine.
// Rendered with depth_compare = CompareFunction::Greater and depth_write_enabled = false
// so only edge fragments behind opaque surfaces appear as technical dashed hidden lines.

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

struct EdgeVertexIn {
    @location(0) position: vec3<f32>,
};

struct HiddenEdgeOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_rte: vec3<f32>,
};

@vertex
fn vs_hidden_edge(in: EdgeVertexIn) -> HiddenEdgeOut {
    var out: HiddenEdgeOut;
    var pos = frame.view_proj * vec4<f32>(in.position, 1.0);
    // Slight positive depth bias prevents front-surface edges from falsely passing Greater.
    pos.z = pos.z + 2.2e-4 * pos.w;
    out.clip_pos = pos;
    out.world_rte = in.position;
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

@fragment
fn fs_hidden_edge(in: HiddenEdgeOut) -> @location(0) vec4<f32> {
    clip_against_sections(in.world_rte);

    // Screen-space 4 px cell dash pattern via @builtin(position) modulo.
    // Works across horizontal, vertical, and both 45-degree diagonal edge orientations.
    let u = u32(max(in.clip_pos.x, 0.0) * 0.25);
    let v = u32(max(in.clip_pos.y, 0.0) * 0.25);
    if (((u + v * 2u) % 4u) >= 2u) {
        discard;
    }

    return vec4<f32>(frame.wire_color.rgb, 0.45);
}
