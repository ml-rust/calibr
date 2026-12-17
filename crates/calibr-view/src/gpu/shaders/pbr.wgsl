// Main CAD surface, sharp B-Rep crease edge, and infinite metric workplane grid shader.
// Includes procedural 4-preset Studio HDRI IBL (L0..L2 SH irradiance + 4-panel specular),
// Cook-Torrance GGX PBR, ACES Filmic tone mapping, per-vertex FEA scalar colormap,
// and analytical 6-plane section clipping.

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
    body_meta: vec4<u32>,
    pbr_ext: vec4<f32>,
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
    @location(5) scalar_t: f32,
};

struct SurfaceVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_rte: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) @interpolate(flat) ids: vec2<u32>,
    @location(3) barycentric: vec3<f32>,
    @location(4) scalar_t: f32,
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

const PI: f32 = 3.14159265359;

@vertex
fn vs_main(in: SurfaceVertexIn) -> SurfaceVertexOut {
    var out: SurfaceVertexOut;
    out.clip_pos = frame.view_proj * vec4<f32>(in.position, 1.0);
    out.world_rte = in.position;
    out.normal = in.normal;
    out.ids = vec2<u32>(in.body_id, in.face_id);
    out.barycentric = in.barycentric;
    out.scalar_t = in.scalar_t;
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

// Engineering FEA contour colormap matching raster::fea_colormap_srgb
// (Deep Blue -> Cyan -> Green -> Yellow -> Orange -> Red).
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

// Factor-of-safety colormap matching scene::colormap_fos (ratio = fos / threshold).
fn fea_colormap_fos_srgb(ratio_in: f32) -> vec3<f32> {
    let r = max(ratio_in, 0.0);
    if (r < 1.0) {
        return mix(vec3<f32>(0.92, 0.16, 0.16), vec3<f32>(0.96, 0.55, 0.12), clamp(r, 0.0, 1.0));
    } else if (r < 2.0) {
        return mix(vec3<f32>(0.95, 0.78, 0.14), vec3<f32>(0.18, 0.72, 0.36), clamp(r - 1.0, 0.0, 1.0));
    }
    return vec3<f32>(0.14, 0.58, 0.84);
}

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
}

// 2nd-order spherical harmonics diffuse irradiance matching pbr::sample_hdri_irradiance.
fn sample_hdri_irradiance(env_id: u32, normal: vec3<f32>) -> vec3<f32> {
    let n = normalize(normal);
    let x = n.x;
    let y = n.y;
    let z = n.z;

    let b0 = 0.886227;
    let b1 = 1.023326 * y;
    let b2 = 1.023326 * z;
    let b3 = 1.023326 * x;
    let b4 = 0.858086 * x * y;
    let b5 = 0.858086 * y * z;
    let b6 = 0.247708 * (3.0 * z * z - 1.0);
    let b7 = 0.858086 * x * z;
    let b8 = 0.429043 * (x * x - y * y);

    var rgb = vec3<f32>(0.0);
    if (env_id == 1u) {
        // Warehouse
        rgb = vec3<f32>(0.42, 0.39, 0.35) * b0
            + vec3<f32>(-0.03, -0.02, -0.02) * b1
            + vec3<f32>(0.26, 0.22, 0.17) * b2
            + vec3<f32>(0.11, 0.09, 0.06) * b3
            + vec3<f32>(-0.02, -0.02, -0.01) * b4
            + vec3<f32>(0.04, 0.03, 0.02) * b5
            + vec3<f32>(0.10, 0.09, 0.07) * b6
            + vec3<f32>(0.06, 0.05, 0.03) * b7
            + vec3<f32>(0.03, 0.02, 0.01) * b8;
    } else if (env_id == 2u) {
        // OvercastOutdoor
        rgb = vec3<f32>(0.56, 0.60, 0.66) * b0
            + vec3<f32>(0.01, 0.01, 0.02) * b1
            + vec3<f32>(0.32, 0.36, 0.42) * b2
            + vec3<f32>(0.02, 0.02, 0.03) * b3
            + vec3<f32>(0.01, 0.01, 0.02) * b5
            + vec3<f32>(0.06, 0.07, 0.09) * b6
            + vec3<f32>(0.01, 0.01, 0.01) * b7;
    } else if (env_id == 3u) {
        // HighContrastLab
        rgb = vec3<f32>(0.36, 0.38, 0.43) * b0
            + vec3<f32>(-0.08, -0.07, -0.06) * b1
            + vec3<f32>(0.22, 0.24, 0.29) * b2
            + vec3<f32>(0.16, 0.17, 0.19) * b3
            + vec3<f32>(0.04, 0.04, 0.05) * b4
            + vec3<f32>(-0.05, -0.04, -0.03) * b5
            + vec3<f32>(0.12, 0.13, 0.15) * b6
            + vec3<f32>(0.10, 0.10, 0.11) * b7
            + vec3<f32>(0.05, 0.05, 0.06) * b8;
    } else {
        // StudioSoftbox (default)
        rgb = vec3<f32>(0.48, 0.50, 0.54) * b0
            + vec3<f32>(0.04, 0.04, 0.05) * b1
            + vec3<f32>(0.24, 0.25, 0.28) * b2
            + vec3<f32>(0.09, 0.08, 0.07) * b3
            + vec3<f32>(0.02, 0.02, 0.02) * b4
            + vec3<f32>(0.03, 0.03, 0.04) * b5
            + vec3<f32>(0.08, 0.08, 0.09) * b6
            + vec3<f32>(0.05, 0.05, 0.04) * b7
            + vec3<f32>(0.02, 0.02, 0.02) * b8;
    }
    return max(rgb, vec3<f32>(0.0));
}

fn eval_env_panel(r: vec3<f32>, dir: vec3<f32>, radiance: vec3<f32>, sharpness: f32, lobe_scale: f32, rough: f32) -> vec3<f32> {
    let d = normalize(dir);
    let cos_a = max(dot(r, d), 0.0);
    let exp_v = clamp(sharpness * lobe_scale * 0.12, 1.0, 256.0);
    let w = pow(max(cos_a, 1e-6), exp_v) * select(0.0, 1.0, cos_a > 0.0) * (1.0 - 0.65 * rough);
    return radiance * w;
}

// Prefiltered procedural HDRI specular reflection matching pbr::sample_hdri_specular.
fn sample_hdri_specular(env_id: u32, reflect_dir: vec3<f32>, roughness: f32) -> vec3<f32> {
    let r = normalize(reflect_dir);
    let rough = clamp(roughness, 0.04, 1.0);
    let diffuse = sample_hdri_irradiance(env_id, r);
    let rough_sq = rough * rough;
    let lobe_scale = max(1.0 - rough_sq, 0.04) / max(rough_sq, 0.01);

    var spec = vec3<f32>(0.0);
    if (env_id == 1u) {
        spec += eval_env_panel(r, vec3<f32>(0.32, -0.20, 0.93), vec3<f32>(1.85, 1.55, 1.15), 24.0, lobe_scale, rough);
        spec += eval_env_panel(r, vec3<f32>(-0.72, -0.35, 0.60), vec3<f32>(1.20, 1.00, 0.78), 16.0, lobe_scale, rough);
        spec += eval_env_panel(r, vec3<f32>(0.25, 0.82, 0.51), vec3<f32>(0.65, 0.72, 0.85), 12.0, lobe_scale, rough);
        spec += eval_env_panel(r, vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.16, 0.15, 0.14), 2.0, lobe_scale, rough);
    } else if (env_id == 2u) {
        spec += eval_env_panel(r, vec3<f32>(0.10, -0.10, 0.99), vec3<f32>(1.25, 1.32, 1.44), 4.0, lobe_scale, rough);
        spec += eval_env_panel(r, vec3<f32>(-0.70, 0.50, 0.51), vec3<f32>(0.75, 0.82, 0.92), 3.0, lobe_scale, rough);
        spec += eval_env_panel(r, vec3<f32>(0.70, 0.50, 0.51), vec3<f32>(0.72, 0.79, 0.88), 3.0, lobe_scale, rough);
        spec += eval_env_panel(r, vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.28, 0.29, 0.30), 2.0, lobe_scale, rough);
    } else if (env_id == 3u) {
        spec += eval_env_panel(r, vec3<f32>(0.58, -0.45, 0.68), vec3<f32>(2.40, 2.45, 2.55), 42.0, lobe_scale, rough);
        spec += eval_env_panel(r, vec3<f32>(-0.75, 0.52, 0.41), vec3<f32>(1.45, 1.65, 1.95), 28.0, lobe_scale, rough);
        spec += eval_env_panel(r, vec3<f32>(0.15, 0.92, 0.36), vec3<f32>(1.10, 1.05, 0.98), 32.0, lobe_scale, rough);
        spec += eval_env_panel(r, vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.09, 0.10, 0.12), 2.0, lobe_scale, rough);
    } else {
        spec += eval_env_panel(r, vec3<f32>(0.48, -0.38, 0.79), vec3<f32>(1.65, 1.62, 1.58), 18.0, lobe_scale, rough);
        spec += eval_env_panel(r, vec3<f32>(-0.62, 0.48, 0.62), vec3<f32>(0.95, 1.02, 1.12), 10.0, lobe_scale, rough);
        spec += eval_env_panel(r, vec3<f32>(0.0, 0.85, 0.52), vec3<f32>(0.80, 0.85, 0.94), 14.0, lobe_scale, rough);
        spec += eval_env_panel(r, vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.22, 0.24, 0.27), 2.0, lobe_scale, rough);
    }

    let blend = rough * rough;
    return max(spec * (1.0 - blend) + diffuse * (0.45 + 0.55 * blend), vec3<f32>(0.0));
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let c = clamp(cos_theta, 0.0, 1.0);
    return f0 + (vec3<f32>(1.0) - f0) * pow(max(1.0 - c, 0.0), 5.0);
}

fn fresnel_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let c = clamp(cos_theta, 0.0, 1.0);
    let one_minus_r = vec3<f32>(1.0 - clamp(roughness, 0.04, 1.0));
    return f0 + (max(one_minus_r, f0) - f0) * pow(max(1.0 - c, 0.0), 5.0);
}

fn ggx_distribution(n_dot_h: f32, roughness: f32) -> f32 {
    let r = clamp(roughness, 0.04, 1.0);
    let a = r * r;
    let a2 = a * a;
    let ndh = clamp(n_dot_h, 0.0, 1.0);
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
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

fn dielectric_f0(ior_in: f32) -> f32 {
    let eta = select(1.5, ior_in, ior_in > 1.0);
    let r = (eta - 1.0) / (eta + 1.0);
    return r * r;
}

fn orthonormal_basis_u(n: vec3<f32>) -> vec3<f32> {
    let seed = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.x) < 0.9);
    let c = cross(seed, n);
    let len_sq = dot(c, c);
    if (len_sq > 1e-12) {
        return c * inverseSqrt(len_sq);
    }
    return vec3<f32>(1.0, 0.0, 0.0);
}

fn ggx_aniso_alphas(roughness: f32, anisotropy: f32) -> vec2<f32> {
    let r = clamp(roughness, 0.04, 1.0);
    let alpha = clamp(r * r, 0.0016, 1.0);
    let aniso = clamp(anisotropy, -0.95, 0.95);
    let aspect = max(sqrt(max(1.0 - 0.9 * abs(aniso), 0.01)), 0.1);
    let a_big = clamp(alpha / aspect, 0.001, 1.0);
    let a_small = clamp(alpha * aspect, 0.001, 1.0);
    if (aniso >= 0.0) {
        return vec2<f32>(a_big, a_small);
    }
    return vec2<f32>(a_small, a_big);
}

fn ggx_aniso_distribution(
    n: vec3<f32>,
    t_u: vec3<f32>,
    t_v: vec3<f32>,
    h: vec3<f32>,
    ax: f32,
    ay: f32,
) -> f32 {
    let ndh = max(dot(n, h), 0.0);
    let h_u = dot(h, t_u);
    let h_v = dot(h, t_v);
    let d_term = (h_u * h_u) / max(ax * ax, 1e-6)
        + (h_v * h_v) / max(ay * ay, 1e-6)
        + ndh * ndh;
    return 1.0 / max(PI * ax * ay * d_term * d_term, 1e-6);
}

fn smith_lambda_aniso(
    w: vec3<f32>,
    t_u: vec3<f32>,
    t_v: vec3<f32>,
    n: vec3<f32>,
    ax: f32,
    ay: f32,
) -> f32 {
    let wz = max(dot(w, n), 1e-4);
    let wx = dot(w, t_u);
    let wy = dot(w, t_v);
    let rx = (ax * wx) / wz;
    let ry = (ay * wy) / wz;
    return 0.5 * (sqrt(1.0 + rx * rx + ry * ry) - 1.0);
}

fn smith_geometry_aniso(
    n: vec3<f32>,
    t_u: vec3<f32>,
    t_v: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    ax: f32,
    ay: f32,
) -> f32 {
    let lv = smith_lambda_aniso(v, t_u, t_v, n, ax, ay);
    let ll = smith_lambda_aniso(l, t_u, t_v, n, ax, ay);
    return clamp(1.0 / max(1.0 + lv + ll, 1e-4), 0.0, 1.0);
}

fn eval_cook_torrance_pbr(
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    ior: f32,
    transmission: f32,
    clearcoat: f32,
    clearcoat_roughness: f32,
    anisotropy: f32,
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    env_id: u32,
) -> vec3<f32> {
    let metal = clamp(metallic, 0.0, 1.0);
    let rough = clamp(roughness, 0.04, 1.0);
    let trans_w = (1.0 - metal) * clamp(transmission, 0.0, 1.0);
    let cc_w = clamp(clearcoat, 0.0, 1.0);
    let cc_r = clamp(clearcoat_roughness, 0.04, 1.0);
    let aniso = clamp(anisotropy, -0.95, 0.95);

    let n_dot_v = max(dot(n, v), 1e-4);
    let n_dot_l = max(dot(n, l), 0.0);
    let h = normalize(v + l);
    let n_dot_h = max(dot(n, h), 0.0);
    let h_dot_v = clamp(dot(h, v), 0.0, 1.0);

    let f0_dielectric = dielectric_f0(ior);
    let f0 = mix(vec3<f32>(f0_dielectric), albedo, metal);
    let f = fresnel_schlick(h_dot_v, f0);

    let t_u = orthonormal_basis_u(n);
    let t_v = normalize(cross(n, t_u));
    let alphas = ggx_aniso_alphas(rough, aniso);
    let d = ggx_aniso_distribution(n, t_u, t_v, h, alphas.x, alphas.y);
    let g = smith_geometry_aniso(n, t_u, t_v, v, l, alphas.x, alphas.y);
    let spec = f * ((d * g) / max(4.0 * n_dot_v * n_dot_l, 1e-4));
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metal) * (1.0 - trans_w);

    let f_cc = fresnel_schlick(h_dot_v, vec3<f32>(0.04)).x;
    let d_cc = ggx_distribution(n_dot_h, cc_r);
    let g_cc = smith_geometry_ggx(n_dot_v, n_dot_l, cc_r);
    let spec_cc = vec3<f32>(cc_w * f_cc * ((d_cc * g_cc) / max(4.0 * n_dot_v * n_dot_l, 1e-4)));
    let cc_atten = 1.0 - cc_w * f_cc;
    let direct = (cc_atten * (kd * albedo * 0.318309886 + spec) + spec_cc)
        * vec3<f32>(2.55, 2.50, 2.42)
        * n_dot_l;

    // Procedural HDRI IBL diffuse irradiance + 4-panel specular reflection matching pbr.rs.
    let f_ibl = fresnel_schlick_roughness(n_dot_v, f0, rough);
    let irradiance = sample_hdri_irradiance(env_id, n);
    let aniso_axis = select(t_v, t_u, aniso >= 0.0);
    let bent_n = normalize(mix(n, normalize(n - aniso_axis * (abs(aniso) * 0.35)), abs(aniso)));
    let refl = reflect(-v, bent_n);
    let prefiltered = sample_hdri_specular(env_id, refl, rough);
    let env_scale = 1.0 - 0.45 * rough;
    let env_bias = 0.04 * (1.0 - rough) * (1.0 - rough);
    let kd_ibl = (vec3<f32>(1.0) - f_ibl) * (1.0 - metal) * (1.0 - trans_w);
    let hemi_ao = 0.65 + 0.35 * (0.5 + 0.5 * n.z);
    let ibl_diff = kd_ibl * irradiance * albedo;
    let ibl_spec = prefiltered * (f_ibl * env_scale + vec3<f32>(env_bias));

    let f_cc_ibl = fresnel_schlick_roughness(n_dot_v, vec3<f32>(0.04), cc_r).x * cc_w;
    let refl_cc = reflect(-v, n);
    let prefiltered_cc = sample_hdri_specular(env_id, refl_cc, cc_r);
    let ibl_cc = prefiltered_cc
        * (f_cc_ibl * (1.0 - 0.45 * cc_r) + 0.04 * (1.0 - cc_r) * (1.0 - cc_r) * cc_w);
    let hdr = direct + ((1.0 - f_cc_ibl) * (ibl_diff + ibl_spec) + ibl_cc) * hemi_ao;
    return aces_tonemap(hdr);
}

@fragment
fn fs_main(in: SurfaceVertexOut) -> @location(0) vec4<f32> {
    // Evaluate screen-space derivatives in uniform control flow prior to section discard.
    let dn_dx = dpdx(in.normal);
    let dn_dy = dpdy(in.normal);
    let db_dx = dpdx(in.barycentric);
    let db_dy = dpdy(in.barycentric);

    let style = lookup_body_style(in.ids.x);
    let body_flags = style.body_meta.y;
    let diff_aniso = style.body_meta.z;
    let diff_tag = diff_aniso & 0xFFFFu;
    let aniso_bits = (diff_aniso >> 16u) & 0xFFFFu;
    let aniso_signed = select(f32(aniso_bits), f32(aniso_bits) - 65536.0, aniso_bits >= 32768u);
    let anisotropy = clamp(aniso_signed / 32767.0, -0.95, 0.95);
    let pbr_packed = style.body_meta.w;
    let ior = select(1.5, style.pbr_ext.x, style.pbr_ext.x > 1.0);
    let transmission = clamp(style.pbr_ext.y, 0.0, 1.0);
    let clearcoat = clamp(style.pbr_ext.z, 0.0, 1.0);
    let clearcoat_roughness = clamp(style.pbr_ext.w, 0.04, 1.0);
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
    let key_dir = normalize(frame.light_dir_ambient.xyz);
    let ambient = frame.light_dir_ambient.w;
    let mode = frame.render_params.x;
    let env_id = (flags >> 8u) & 3u;

    var n = normalize(in.normal);
    if (mode != 5u && dot(n, v_dir) < 0.0) {
        n = -n;
    }

    var metallic = 0.65;
    var roughness = 0.34;
    if (pbr_packed != 0u) {
        let mr = unpack2x16unorm(pbr_packed);
        metallic = mr.x;
        roughness = max(mr.y, 0.04);
    }

    var rgb = style.base_color.rgb;
    var alpha = style.base_color.a;

    if (diff_tag == 1u) {
        rgb = mix(rgb, vec3<f32>(0.16, 0.78, 0.44), 0.45);
    } else if (diff_tag == 2u) {
        rgb = mix(rgb, vec3<f32>(0.90, 0.25, 0.28), 0.45);
    } else if (diff_tag == 3u) {
        rgb = mix(rgb, vec3<f32>(0.94, 0.68, 0.16), 0.45);
    }

    let has_fea_scalar = ((body_flags & 16u) != 0u) && (in.scalar_t >= 0.0);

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
        let s = sin(dot(refl, stripe_axis) * freq * PI);
        let band = smoothstep(-0.14, 0.14, s);
        let v = 0.04 + 0.92 * band;
        rgb = vec3<f32>(v, v, v);
    } else if (mode == 4u) {
        // Curvature heatmap: use analytic per-vertex curvature scalars when available,
        // otherwise fall back to screen-space normal derivatives.
        if (has_fea_scalar) {
            rgb = curvature_ramp(in.scalar_t * max(frame.analysis_vec.w, 0.01));
        } else {
            let curv = (length(dn_dx) + length(dn_dy)) * max(frame.analysis_vec.w, 0.01) * 4.0;
            rgb = curvature_ramp(curv);
        }
    } else if (mode == 5u) {
        // Signed 3-zone mold draft angle analysis relative to pull vector.
        let pull = normalize(frame.analysis_vec.xyz);
        let min_draft = max(frame.analysis_vec.w, 0.1);
        let sin_draft = clamp(dot(n, pull), -1.0, 1.0);
        let draft_deg = asin(sin_draft) * 57.2957795;
        var ramp = vec3<f32>(0.95, 0.76, 0.12);
        if (draft_deg >= min_draft) {
            ramp = vec3<f32>(0.14, 0.72, 0.36);
        } else if (draft_deg <= -min_draft) {
            ramp = vec3<f32>(0.18, 0.48, 0.88);
        }
        rgb = ramp * (0.65 + 0.35 * max(dot(n, key_dir), 0.0));
    } else if (has_fea_scalar) {
        // Per-vertex FEA scalar contour colormap (Von Mises or Factor of Safety) with matte lighting.
        let is_fos = (frame.render_params.z & 1024u) != 0u;
        let cmap = select(fea_colormap_srgb(in.scalar_t), fea_colormap_fos_srgb(in.scalar_t), is_fos);
        let hemi = 0.5 + 0.5 * n.z;
        let n_dot_l = max(dot(n, key_dir), 0.0);
        let fill_dir = normalize(vec3<f32>(-0.60, 0.50, 0.35));
        let n_dot_fill = max(dot(n, fill_dir), 0.0);
        let shade = clamp(0.42 + 0.22 * hemi + 0.48 * n_dot_l + 0.14 * n_dot_fill, 0.38, 1.08);
        rgb = clamp(cmap * shade, vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (mode == 6u) {
        // Cook-Torrance GGX PBR with procedural Studio HDRI IBL, clearcoat, anisotropy, IOR Fresnel,
        // transmission blending, and ACES tone mapping.
        rgb = eval_cook_torrance_pbr(
            rgb,
            metallic,
            roughness,
            ior,
            transmission,
            clearcoat,
            clearcoat_roughness,
            anisotropy,
            n,
            v_dir,
            key_dir,
            env_id,
        );
        let trans_eff = (1.0 - metallic) * transmission;
        if (trans_eff > 0.01) {
            let f0_d = dielectric_f0(ior);
            let fresnel_v = f0_d + (1.0 - f0_d) * pow(1.0 - max(dot(n, v_dir), 0.0), 5.0);
            alpha = alpha * clamp(1.0 - trans_eff * (1.0 - max(fresnel_v, 0.14)), 0.14, 1.0);
        }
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
    let face_flags = lookup_face_multi_flags(in.ids.x, in.ids.y);
    let face_selected = (face_flags & 1u) != 0u;
    let is_selected = body_selected || uniform_selected || face_selected;

    let is_hovered = (in.ids.x == frame.hover_select_ids.x
        && (frame.hover_select_ids.y == 4294967295u || in.ids.y == frame.hover_select_ids.y))
        || (body_hovered && frame.hover_select_ids.y == 4294967295u)
        || ((face_flags & 2u) != 0u);

    let is_light_theme = (flags & 1u) != 0u;
    let select_col = select(
        vec3<f32>(0.05490196, 0.64705884, 0.9137255),
        vec3<f32>(0.14509805, 0.3882353, 0.92156863),
        is_light_theme,
    );
    let hover_col = select(
        vec3<f32>(0.21960784, 0.7411765, 0.972549),
        vec3<f32>(0.007843138, 0.5176471, 0.78039217),
        is_light_theme,
    );

    if (is_selected) {
        rgb = mix(rgb, select_col, 0.36);
        if ((flags & 2u) != 0u || (body_flags & 8u) != 0u) {
            alpha = min(alpha, 0.35);
        }
    } else if (is_hovered) {
        rgb = mix(rgb, hover_col, 0.24);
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
fn vs_sky(@builtin(vertex_index) vid: u32) -> GridVertexOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = pos[vid];
    var out: GridVertexOut;
    out.clip_pos = vec4<f32>(p, 1.0, 1.0);
    out.ndc = p;
    return out;
}

@fragment
fn fs_sky(in: GridVertexOut) -> @location(0) vec4<f32> {
    let is_light = (frame.render_params.z & 1u) != 0u;
    let bg_top = select(
        vec3<f32>(0.10588235, 0.11764706, 0.14117648),
        vec3<f32>(0.9647059, 0.9725490, 0.98039216),
        is_light
    );
    let bg_bot = select(
        vec3<f32>(0.07450981, 0.08235294, 0.09803922),
        vec3<f32>(0.9254902, 0.9372549, 0.95686275),
        is_light
    );
    let t = clamp(0.5 * (1.0 - in.ndc.y), 0.0, 1.0);
    return vec4<f32>(mix(bg_top, bg_bot, t), 1.0);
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
    let hit_denom_ok = abs(denom) >= 1e-6;
    let safe_denom = select(1.0, denom, hit_denom_ok);
    let t = (plane_z_rte - near_rte.z) / safe_denom;
    let hit_rte = near_rte + dir * t;
    let world_xy = hit_rte.xy + grid.rte_origin_fade.xy;

    let step_minor = max(grid.eye_offset_step.w, 0.1);
    let step_major = step_minor * 10.0;

    // Evaluate screen-space derivatives in uniform control flow prior to discard branches.
    let coord_minor = world_xy / step_minor;
    let fw_minor = max(fwidth(coord_minor), vec2<f32>(1e-5, 1e-5));

    let coord_major = world_xy / step_major;
    let fw_major = max(fwidth(coord_major), vec2<f32>(1e-5, 1e-5));

    let fw_world = max(fwidth(world_xy), vec2<f32>(1e-5, 1e-5));

    if (!hit_denom_ok || t <= 0.0 || t >= 1.0) {
        discard;
    }

    let grid_m = abs(fract(coord_minor - 0.5) - 0.5) / fw_minor;
    let minor_line = 1.0 - min(min(grid_m.x, grid_m.y), 1.0);

    let grid_M = abs(fract(coord_major - 0.5) - 0.5) / fw_major;
    let major_line = 1.0 - min(min(grid_M.x, grid_M.y), 1.0);

    let x_axis = 1.0 - clamp(abs(world_xy.y) / (fw_world.y * 1.4), 0.0, 1.0);
    let y_axis = 1.0 - clamp(abs(world_xy.x) / (fw_world.x * 1.4), 0.0, 1.0);

    let fade_r = max(grid.rte_origin_fade.w, 10.0);
    let cam_dist = length(hit_rte - grid.eye_offset_step.xyz);
    let norm_d = clamp(cam_dist / fade_r, 0.0, 1.0);
    let exp_fade = exp(-2.8 * norm_d * norm_d) * (1.0 - smoothstep(0.72, 1.0, norm_d));
    let ray_dir = normalize(dir);
    let horizon_fade = smoothstep(0.02, 0.22, abs(ray_dir.z));
    let total_fade = exp_fade * horizon_fade;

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

    alpha = alpha * total_fade;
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
