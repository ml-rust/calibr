// Screen-Space Ambient Occlusion (SSAO) depth post-pass matching pbr::apply_screen_space_ao.
// Evaluates a 16-tap dual-ring bilateral depth-difference kernel and outputs multiplicative
// darkening alpha composited onto the color buffer with standard alpha blending.

struct SsaoUniforms {
    texel_size_radius_strength: vec4<f32>,
    bias_range_enabled_pad: vec4<f32>,
};

@group(0) @binding(0)
var depth_tex: texture_depth_2d;

@group(0) @binding(1)
var<uniform> ssao: SsaoUniforms;

struct SsaoVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
};

@vertex
fn vs_ssao(@builtin(vertex_index) vid: u32) -> SsaoVertexOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: SsaoVertexOut;
    out.clip_pos = vec4<f32>(pos[vid], 0.0, 1.0);
    return out;
}

@fragment
fn fs_ssao(in: SsaoVertexOut) -> @location(0) vec4<f32> {
    if (ssao.bias_range_enabled_pad.z < 0.5) {
        discard;
    }
    let strength = clamp(ssao.texel_size_radius_strength.w, 0.0, 1.0);
    if (strength <= 0.0) {
        discard;
    }

    let dims = textureDimensions(depth_tex);
    let max_coord = vec2<i32>(i32(dims.x) - 1, i32(dims.y) - 1);
    let center = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0, 0), max_coord);
    let z0 = textureLoad(depth_tex, center, 0);
    if (z0 >= 0.99999) {
        discard;
    }

    let r_f = max(ssao.texel_size_radius_strength.z, 1.0);
    let r = i32(round(r_f));
    let r_diag = max(i32(round(r_f * 0.70710677)), 1);
    let r_in = max(r / 2, 1);
    let r_in_diag = max(r_diag / 2, 1);

    let offsets = array<vec2<i32>, 16>(
        vec2<i32>(r, 0),
        vec2<i32>(-r, 0),
        vec2<i32>(0, r),
        vec2<i32>(0, -r),
        vec2<i32>(r_diag, r_diag),
        vec2<i32>(-r_diag, r_diag),
        vec2<i32>(r_diag, -r_diag),
        vec2<i32>(-r_diag, -r_diag),
        vec2<i32>(r_in, 0),
        vec2<i32>(-r_in, 0),
        vec2<i32>(0, r_in),
        vec2<i32>(0, -r_in),
        vec2<i32>(r_in_diag, r_in_diag),
        vec2<i32>(-r_in_diag, r_in_diag),
        vec2<i32>(r_in_diag, -r_in_diag),
        vec2<i32>(-r_in_diag, -r_in_diag),
    );

    let bias = ssao.bias_range_enabled_pad.x;
    let range = max(ssao.bias_range_enabled_pad.y, 1e-4);

    var occ: f32 = 0.0;
    var valid: f32 = 0.0;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let tap = clamp(center + offsets[i], vec2<i32>(0, 0), max_coord);
        let zn = textureLoad(depth_tex, tap, 0);
        if (zn >= 0.99999) {
            continue;
        }
        // Bilateral weight prioritizes closer inner ring taps and smooth depth discontinuities.
        let ring_w = select(1.0, 0.75, i < 8u);
        valid += ring_w;
        let dz = z0 - zn;
        if (dz > bias && dz < range) {
            let w = (1.0 - (dz / range)) * ring_w;
            occ += w;
        }
    }

    if (valid <= 0.0) {
        discard;
    }

    let ao = clamp(1.0 - strength * (occ / valid), 0.25, 1.0);
    let darken_alpha = clamp(1.0 - ao, 0.0, 0.75);
    if (darken_alpha < 0.004) {
        discard;
    }
    return vec4<f32>(0.0, 0.0, 0.0, darken_alpha);
}
