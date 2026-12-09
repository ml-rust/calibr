// Progressive BVH Monte Carlo path-tracing compute shader.
// Matches pathtrace.rs BSDF lobes (clearcoat, dielectric transmission, GGX VNDF specular,
// cosine-weighted Lambertian diffuse), procedural 4-preset Studio HDRI / uniform white furnace
// environment, thin-lens depth of field, and progressive linear HDR accumulation.

struct GpuPtCameraUniform {
    eye_fov: vec4<f32>,
    right_aspect: vec4<f32>,
    up_lens: vec4<f32>,
    forward_focus: vec4<f32>,
    dims_tile: vec4<u32>,
    trace_params: vec4<u32>,
    env_params: vec4<f32>,
    scene_counts: vec4<u32>,
};

struct GpuBvhNode {
    aabb_min: vec3<f32>,
    first_or_second: u32,
    aabb_max: vec3<f32>,
    prim_count: u32,
};

struct GpuBvhTri {
    p0: vec3<f32>,
    material_id: u32,
    p1: vec3<f32>,
    pad0: u32,
    p2: vec3<f32>,
    pad1: u32,
    n0: vec3<f32>,
    pad2: u32,
    n1: vec3<f32>,
    pad3: u32,
    n2: vec3<f32>,
    pad4: u32,
};

struct GpuPtMaterial {
    base_color_metallic: vec4<f32>,
    pbr_params: vec4<f32>,
    coat_aniso_pad: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> cam: GpuPtCameraUniform;

@group(0) @binding(1)
var<storage, read> bvh_nodes: array<GpuBvhNode>;

@group(0) @binding(2)
var<storage, read> bvh_tris: array<GpuBvhTri>;

@group(0) @binding(3)
var<storage, read> materials: array<GpuPtMaterial>;

@group(0) @binding(4)
var<storage, read_write> accum_buf: array<vec4<f32>>;

const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;
const RAY_T_MAX: f32 = 1e30;

fn splitmix32(seed: u32) -> u32 {
    var z: u32 = seed + 0x9E3779B9u;
    z = (z ^ (z >> 16u)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13u)) * 0xC2B2AE35u;
    return z ^ (z >> 16u);
}

fn pcg_step(state: u32) -> u32 {
    return state * 747796405u + 2891336453u;
}

fn pcg_output(state: u32) -> u32 {
    let shifted = (state >> 28u) + 4u;
    let word = ((state >> shifted) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand_f32(state: u32) -> f32 {
    return f32(pcg_output(state) >> 8u) * (1.0 / 16777216.0);
}

fn normalize_or(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len_sq = dot(v, v);
    if (len_sq > 1e-12) {
        return v * inverseSqrt(len_sq);
    }
    return fallback;
}

fn orthonormal_basis_u(n: vec3<f32>) -> vec3<f32> {
    let seed = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.x) < 0.9);
    return normalize_or(cross(seed, n), vec3<f32>(1.0, 0.0, 0.0));
}

fn concentric_sample_disk(u: f32, v: f32) -> vec2<f32> {
    let u_off = 2.0 * clamp(u, 0.0, 1.0) - 1.0;
    let v_off = 2.0 * clamp(v, 0.0, 1.0) - 1.0;
    if (u_off == 0.0 && v_off == 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    var r: f32 = 0.0;
    var theta: f32 = 0.0;
    if (abs(u_off) > abs(v_off)) {
        r = u_off;
        theta = (PI * 0.25) * (v_off / u_off);
    } else {
        r = v_off;
        theta = (PI * 0.5) - (PI * 0.25) * (u_off / v_off);
    }
    return vec2<f32>(r * cos(theta), r * sin(theta));
}

fn sample_cosine_hemisphere(normal: vec3<f32>, u1: f32, u2: f32) -> vec3<f32> {
    let r = sqrt(clamp(u1, 0.0, 1.0));
    let phi = TWO_PI * u2;
    let x = r * cos(phi);
    let y = r * sin(phi);
    let z = sqrt(max(1.0 - r * r, 0.0));
    let t_u = orthonormal_basis_u(normal);
    let t_v = normalize_or(cross(normal, t_u), vec3<f32>(0.0, 1.0, 0.0));
    return normalize_or(t_u * x + t_v * y + normal * z, normal);
}

fn dielectric_f0(ior_in: f32) -> f32 {
    let n = select(1.5, ior_in, ior_in > 1.0);
    let r = (n - 1.0) / (n + 1.0);
    return r * r;
}

fn fresnel_schlick_pt(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let c = clamp(cos_theta, 0.0, 1.0);
    let omc = 1.0 - c;
    let omc2 = omc * omc;
    let f = omc2 * omc2 * omc;
    return clamp(f0 + (vec3<f32>(1.0) - f0) * f, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn luma_pt(rgb: vec3<f32>) -> f32 {
    return 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
}

fn ggx_aniso_alphas(roughness: f32, anisotropy: f32) -> vec2<f32> {
    let alpha = clamp(roughness * roughness, 0.001, 1.0);
    let aspect_aniso = max(sqrt(max(1.0 - 0.9 * abs(anisotropy), 0.01)), 0.1);
    let a_big = clamp(alpha / aspect_aniso, 0.001, 1.0);
    let a_small = clamp(alpha * aspect_aniso, 0.001, 1.0);
    if (anisotropy >= 0.0) {
        return vec2<f32>(a_big, a_small);
    }
    return vec2<f32>(a_small, a_big);
}

fn sample_ggx_vndf_half(v_local: vec3<f32>, ax: f32, ay: f32, u1: f32, u2: f32) -> vec3<f32> {
    let vh = normalize_or(
        vec3<f32>(ax * v_local.x, ay * v_local.y, v_local.z),
        vec3<f32>(0.0, 0.0, 1.0),
    );
    let lensq = vh.x * vh.x + vh.y * vh.y;
    var t1: vec3<f32> = vec3<f32>(1.0, 0.0, 0.0);
    if (lensq > 1e-12) {
        let inv = 1.0 / sqrt(lensq);
        t1 = vec3<f32>(-vh.y * inv, vh.x * inv, 0.0);
    }
    let t2 = cross(vh, t1);

    let r = sqrt(clamp(u1, 0.0, 0.999999));
    let phi = TWO_PI * u2;
    let p1 = r * cos(phi);
    var p2: f32 = r * sin(phi);
    let s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * sqrt(max(1.0 - p1 * p1, 0.0)) + s * p2;

    let nz = sqrt(max(1.0 - p1 * p1 - p2 * p2, 0.0));
    let nh = t1 * p1 + t2 * p2 + vh * nz;
    return normalize_or(
        vec3<f32>(ax * nh.x, ay * nh.y, max(nh.z, 0.0)),
        vec3<f32>(0.0, 0.0, 1.0),
    );
}

fn smith_lambda(w: vec3<f32>, ax: f32, ay: f32) -> f32 {
    let wz = max(w.z, 1e-6);
    let rx = (ax * w.x) / wz;
    let ry = (ay * w.y) / wz;
    return 0.5 * (sqrt(1.0 + rx * rx + ry * ry) - 1.0);
}

fn smith_g2_over_g1(v_local: vec3<f32>, l_local: vec3<f32>, ax: f32, ay: f32) -> f32 {
    let lv = smith_lambda(v_local, ax, ay);
    let ll = smith_lambda(l_local, ax, ay);
    return clamp((1.0 + lv) / max(1.0 + lv + ll, 1e-6), 0.0, 1.0);
}

fn sample_hdri_irradiance(env_id: u32, normal: vec3<f32>) -> vec3<f32> {
    let n = normalize_or(normal, vec3<f32>(0.0, 0.0, 1.0));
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

    var rgb: vec3<f32> = vec3<f32>(0.0);
    if (env_id == 1u) {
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
        rgb = vec3<f32>(0.56, 0.60, 0.66) * b0
            + vec3<f32>(0.01, 0.01, 0.02) * b1
            + vec3<f32>(0.32, 0.36, 0.42) * b2
            + vec3<f32>(0.02, 0.02, 0.03) * b3
            + vec3<f32>(0.01, 0.01, 0.02) * b5
            + vec3<f32>(0.06, 0.07, 0.09) * b6
            + vec3<f32>(0.01, 0.01, 0.01) * b7;
    } else if (env_id == 3u) {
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

fn eval_env_panel(
    r: vec3<f32>,
    dir: vec3<f32>,
    radiance: vec3<f32>,
    sharpness: f32,
    lobe_scale: f32,
    rough: f32,
) -> vec3<f32> {
    let d = normalize_or(dir, vec3<f32>(0.0, 0.0, 1.0));
    let cos_a = max(dot(r, d), 0.0);
    let exp_v = clamp(sharpness * lobe_scale * 0.12, 1.0, 256.0);
    let w = pow(max(cos_a, 1e-6), exp_v) * select(0.0, 1.0, cos_a > 0.0) * (1.0 - 0.65 * rough);
    return radiance * w;
}

fn sample_hdri_specular(env_id: u32, reflect_dir: vec3<f32>, roughness: f32) -> vec3<f32> {
    let r = normalize_or(reflect_dir, vec3<f32>(0.0, 0.0, 1.0));
    let rough = clamp(roughness, 0.04, 1.0);
    let diffuse = sample_hdri_irradiance(env_id, r);
    let rough_sq = rough * rough;
    let lobe_scale = max(1.0 - rough_sq, 0.04) / max(rough_sq, 0.01);

    var spec: vec3<f32> = vec3<f32>(0.0);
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

fn eval_environment(dir: vec3<f32>) -> vec3<f32> {
    if (cam.trace_params.z == 1u) {
        let v = max(cam.env_params.x, 0.0);
        return vec3<f32>(v, v, v);
    }
    let rot = cam.env_params.y;
    let s = sin(rot);
    let c = cos(rot);
    let rdir = vec3<f32>(dir.x * c - dir.y * s, dir.x * s + dir.y * c, dir.z);
    let env_id = (cam.trace_params.w >> 2u) & 3u;
    return sample_hdri_specular(env_id, rdir, 0.04);
}

fn safe_inv_comp(v: f32) -> f32 {
    if (abs(v) > 1e-20) {
        return 1.0 / v;
    }
    return select(-1e20, 1e20, v >= 0.0);
}

fn safe_inv_dir(d: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(safe_inv_comp(d.x), safe_inv_comp(d.y), safe_inv_comp(d.z));
}

fn intersect_aabb(
    origin: vec3<f32>,
    inv_dir: vec3<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    t_min_in: f32,
    t_max_in: f32,
) -> f32 {
    let t0 = (bmin - origin) * inv_dir;
    let t1 = (bmax - origin) * inv_dir;
    let t_lo = min(t0, t1);
    let t_hi = max(t0, t1);
    let t_enter = max(max(t_lo.x, t_lo.y), max(t_lo.z, t_min_in));
    let t_exit = min(min(t_hi.x, t_hi.y), min(t_hi.z, t_max_in));
    if (t_enter <= t_exit) {
        return t_enter;
    }
    return -1.0;
}

struct TriHit {
    hit: bool,
    t: f32,
    u: f32,
    v: f32,
};

fn intersect_triangle(
    origin: vec3<f32>,
    dir: vec3<f32>,
    p0: vec3<f32>,
    p1: vec3<f32>,
    p2: vec3<f32>,
) -> TriHit {
    var res: TriHit;
    res.hit = false;
    res.t = 0.0;
    res.u = 0.0;
    res.v = 0.0;

    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let pvec = cross(dir, e2);
    let det = dot(e1, pvec);
    if (abs(det) <= 1e-12) {
        return res;
    }
    let inv_det = 1.0 / det;
    let tvec = origin - p0;
    let u = dot(tvec, pvec) * inv_det;
    if (u < -1e-6 || u > 1.0 + 1e-6) {
        return res;
    }
    let qvec = cross(tvec, e1);
    let v = dot(dir, qvec) * inv_det;
    if (v < -1e-6 || u + v > 1.0 + 1e-6) {
        return res;
    }
    let t = dot(e2, qvec) * inv_det;
    if (t > 0.0) {
        res.hit = true;
        res.t = t;
        res.u = clamp(u, 0.0, 1.0);
        res.v = clamp(v, 0.0, 1.0);
    }
    return res;
}

struct SceneHit {
    hit: bool,
    t: f32,
    point: vec3<f32>,
    geo_normal: vec3<f32>,
    shading_normal: vec3<f32>,
    material_id: u32,
    front_face: bool,
};

fn trace_bvh_closest(origin: vec3<f32>, dir: vec3<f32>, t_min: f32, t_max: f32) -> SceneHit {
    var hit: SceneHit;
    hit.hit = false;
    hit.t = t_max;
    hit.point = vec3<f32>(0.0);
    hit.geo_normal = vec3<f32>(0.0, 0.0, 1.0);
    hit.shading_normal = vec3<f32>(0.0, 0.0, 1.0);
    hit.material_id = 0u;
    hit.front_face = true;

    let node_count = cam.scene_counts.x;
    let tri_count = cam.scene_counts.y;
    if (node_count == 0u || tri_count == 0u) {
        return hit;
    }

    let inv_dir = safe_inv_dir(dir);
    let root = bvh_nodes[0];
    let root_t = intersect_aabb(origin, inv_dir, root.aabb_min, root.aabb_max, t_min, hit.t);
    if (root_t < 0.0) {
        return hit;
    }

    var stack: array<u32, 32>;
    var sp: u32 = 1u;
    stack[0] = 0u;
    var best_tri: u32 = 0u;
    var best_u: f32 = 0.0;
    var best_v: f32 = 0.0;

    while (sp > 0u) {
        sp = sp - 1u;
        let node_idx = stack[sp];
        let node = bvh_nodes[node_idx];
        let box_t = intersect_aabb(origin, inv_dir, node.aabb_min, node.aabb_max, t_min, hit.t);
        if (box_t < 0.0) {
            continue;
        }

        if (node.prim_count > 0u) {
            let first = node.first_or_second;
            let end = min(first + node.prim_count, tri_count);
            for (var i: u32 = first; i < end; i = i + 1u) {
                let tri = bvh_tris[i];
                let th = intersect_triangle(origin, dir, tri.p0, tri.p1, tri.p2);
                if (th.hit && th.t >= t_min && th.t < hit.t) {
                    hit.hit = true;
                    hit.t = th.t;
                    best_tri = i;
                    best_u = th.u;
                    best_v = th.v;
                }
            }
        } else {
            let left_idx = node_idx + 1u;
            let right_idx = node.first_or_second;
            if (left_idx < node_count && right_idx < node_count) {
                let l_node = bvh_nodes[left_idx];
                let r_node = bvh_nodes[right_idx];
                let tl = intersect_aabb(origin, inv_dir, l_node.aabb_min, l_node.aabb_max, t_min, hit.t);
                let tr = intersect_aabb(origin, inv_dir, r_node.aabb_min, r_node.aabb_max, t_min, hit.t);
                if (tl >= 0.0 && tr >= 0.0) {
                    let first_push = select(left_idx, right_idx, tl < tr);
                    let second_push = select(right_idx, left_idx, tl < tr);
                    if (sp < 32u) {
                        stack[sp] = first_push;
                        sp = sp + 1u;
                    }
                    if (sp < 32u) {
                        stack[sp] = second_push;
                        sp = sp + 1u;
                    }
                } else if (tl >= 0.0) {
                    if (sp < 32u) {
                        stack[sp] = left_idx;
                        sp = sp + 1u;
                    }
                } else if (tr >= 0.0) {
                    if (sp < 32u) {
                        stack[sp] = right_idx;
                        sp = sp + 1u;
                    }
                }
            }
        }
    }

    if (!hit.hit) {
        return hit;
    }

    let tri = bvh_tris[best_tri];
    let raw_geo = normalize_or(cross(tri.p1 - tri.p0, tri.p2 - tri.p0), vec3<f32>(0.0, 0.0, 1.0));
    let w_bary = clamp(1.0 - best_u - best_v, 0.0, 1.0);
    let raw_shade = normalize_or(
        tri.n0 * w_bary + tri.n1 * best_u + tri.n2 * best_v,
        raw_geo,
    );
    let front_face = dot(dir, raw_geo) < 0.0;
    hit.point = origin + dir * hit.t;
    hit.front_face = front_face;
    hit.geo_normal = select(-raw_geo, raw_geo, front_face);
    hit.shading_normal = select(-raw_shade, raw_shade, front_face);
    hit.material_id = tri.material_id;
    return hit;
}

fn intersect_ground_plane(origin: vec3<f32>, dir: vec3<f32>, ground_z: f32) -> f32 {
    if (abs(dir.z) <= 1e-7) {
        return -1.0;
    }
    let t = (ground_z - origin.z) / dir.z;
    if (t > 1e-4) {
        return t;
    }
    return -1.0;
}

fn ray_offset_eps(point: vec3<f32>) -> f32 {
    return 1e-4 * (1.0 + length(point) * 1e-3);
}

struct BounceSample {
    valid: bool,
    next_dir: vec3<f32>,
    weight: vec3<f32>,
    is_transmission: bool,
};

fn eval_surface_bounce(
    n: vec3<f32>,
    g_n: vec3<f32>,
    front_face: bool,
    view_dir: vec3<f32>,
    mat: GpuPtMaterial,
    r_cc: f32,
    r_trans: f32,
    r_lobe: f32,
    u1: f32,
    u2: f32,
) -> BounceSample {
    var res: BounceSample;
    res.valid = false;
    res.next_dir = n;
    res.weight = vec3<f32>(0.0);
    res.is_transmission = false;

    let v = normalize_or(view_dir, n);
    let n_dot_v = dot(n, v);
    if (n_dot_v <= 1e-6) {
        return res;
    }

    let albedo = clamp(mat.base_color_metallic.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
    let metallic = clamp(mat.base_color_metallic.w, 0.0, 1.0);
    let roughness = clamp(mat.pbr_params.x, 0.02, 1.0);
    let ior = select(1.5, mat.pbr_params.y, mat.pbr_params.y > 1.0);
    let transmission = clamp(mat.pbr_params.z, 0.0, 1.0);
    let clearcoat = clamp(mat.pbr_params.w, 0.0, 1.0);
    let clearcoat_roughness = clamp(mat.coat_aniso_pad.x, 0.02, 1.0);
    let anisotropy = clamp(mat.coat_aniso_pad.y, -0.95, 0.95);

    let t_u = orthonormal_basis_u(n);
    let t_v = normalize_or(cross(n, t_u), vec3<f32>(0.0, 1.0, 0.0));
    let v_local = vec3<f32>(dot(v, t_u), dot(v, t_v), n_dot_v);

    // 1. Optional dielectric clearcoat layer (front face only).
    if (clearcoat > 0.0 && front_face) {
        let omc = clamp(1.0 - n_dot_v, 0.0, 1.0);
        let omc2 = omc * omc;
        let f_cc = 0.04 + 0.96 * omc2 * omc2 * omc;
        let p_cc = clamp(clearcoat * f_cc, 0.0, 0.95);
        if (r_cc < p_cc) {
            let alpha_cc = clamp(clearcoat_roughness * clearcoat_roughness, 0.001, 1.0);
            let h_local = sample_ggx_vndf_half(v_local, alpha_cc, alpha_cc, u1, u2);
            let v_dot_h = dot(v_local, h_local);
            if (v_dot_h <= 1e-6) {
                return res;
            }
            let l_local = h_local * (2.0 * v_dot_h) - v_local;
            if (l_local.z <= 1e-6) {
                return res;
            }
            let l_dir = normalize_or(t_u * l_local.x + t_v * l_local.y + n * l_local.z, n);
            if (dot(l_dir, g_n) <= 1e-6) {
                return res;
            }
            let g2_g1 = smith_g2_over_g1(v_local, l_local, alpha_cc, alpha_cc);
            res.valid = true;
            res.next_dir = l_dir;
            res.weight = vec3<f32>(g2_g1);
            res.is_transmission = false;
            return res;
        }
    }

    let alphas = ggx_aniso_alphas(roughness, anisotropy);
    let ax = alphas.x;
    let ay = alphas.y;

    // 2. Optional dielectric refraction/transmission lobe.
    let p_trans = (1.0 - metallic) * transmission;
    if (p_trans > 0.0 && r_trans < p_trans) {
        let h_local = sample_ggx_vndf_half(v_local, ax, ay, u1, u2);
        let h = normalize_or(t_u * h_local.x + t_v * h_local.y + n * h_local.z, n);
        let cos_i = clamp(dot(v, h), 0.0, 1.0);
        let eta = select(ior, 1.0 / ior, front_face);
        let sin2_t = eta * eta * (1.0 - cos_i * cos_i);
        let f0_d = dielectric_f0(ior);
        var tir: bool = false;
        var cos_t: f32 = 0.0;
        if (sin2_t >= 1.0) {
            tir = true;
        } else {
            cos_t = sqrt(max(1.0 - sin2_t, 0.0));
        }
        let schlick_cos = select(cos_t, cos_i, front_face);
        let omc = clamp(1.0 - schlick_cos, 0.0, 1.0);
        let omc2 = omc * omc;
        let f_r = select(clamp(f0_d + (1.0 - f0_d) * omc2 * omc2 * omc, 0.0, 1.0), 1.0, tir);

        if (r_lobe < f_r) {
            let l_dir = normalize_or(h * (2.0 * cos_i) - v, n);
            let l_local = vec3<f32>(dot(l_dir, t_u), dot(l_dir, t_v), dot(l_dir, n));
            if (l_local.z <= 1e-6 || dot(l_dir, g_n) <= 1e-6) {
                return res;
            }
            let g2_g1 = smith_g2_over_g1(v_local, l_local, ax, ay);
            res.valid = true;
            res.next_dir = l_dir;
            res.weight = vec3<f32>(g2_g1);
            res.is_transmission = false;
            return res;
        }

        let refr_raw = v * (-eta) + h * (eta * cos_i - cos_t);
        let l_dir = normalize_or(refr_raw, -n);
        if (dot(l_dir, g_n) >= -1e-6) {
            return res;
        }
        res.valid = true;
        res.next_dir = l_dir;
        res.weight = albedo;
        res.is_transmission = true;
        return res;
    }

    // 3. Opaque GGX VNDF specular + cosine-weighted Lambertian diffuse.
    let f0_d = dielectric_f0(ior);
    let f0 = mix(vec3<f32>(f0_d), albedo, metallic);
    let f_nv = fresnel_schlick_pt(n_dot_v, f0);
    let spec_lum = clamp(luma_pt(f_nv), 0.0, 1.0);
    let diff_lum = max((1.0 - metallic) * (1.0 - spec_lum) * luma_pt(albedo), 0.0);
    let total_lum = spec_lum + diff_lum;
    var p_spec: f32 = 0.5;
    if (metallic >= 0.999) {
        p_spec = 1.0;
    } else if (total_lum > 1e-7) {
        p_spec = clamp(spec_lum / total_lum, 0.01, 0.99);
    }

    if (r_lobe < p_spec) {
        let h_local = sample_ggx_vndf_half(v_local, ax, ay, u1, u2);
        let v_dot_h = dot(v_local, h_local);
        if (v_dot_h <= 1e-6) {
            return res;
        }
        let l_local = h_local * (2.0 * v_dot_h) - v_local;
        if (l_local.z <= 1e-6) {
            return res;
        }
        let l_dir = normalize_or(t_u * l_local.x + t_v * l_local.y + n * l_local.z, n);
        if (dot(l_dir, g_n) <= 1e-6) {
            return res;
        }
        let g2_g1 = smith_g2_over_g1(v_local, l_local, ax, ay);
        let f_h = fresnel_schlick_pt(clamp(v_dot_h, 0.0, 1.0), f0);
        let inv_p = 1.0 / p_spec;
        res.valid = true;
        res.next_dir = l_dir;
        res.weight = f_h * (g2_g1 * inv_p);
        res.is_transmission = false;
        return res;
    }

    let l_dir = sample_cosine_hemisphere(n, u1, u2);
    if (dot(l_dir, g_n) <= 1e-6) {
        return res;
    }
    let inv_p = 1.0 / max(1.0 - p_spec, 1e-6);
    let one_minus_m = 1.0 - metallic;
    res.valid = true;
    res.next_dir = l_dir;
    res.weight = (vec3<f32>(1.0) - f_nv) * albedo * (one_minus_m * inv_p);
    res.is_transmission = false;
    return res;
}

@compute @workgroup_size(8, 8, 1)
fn cs_pathtrace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = cam.dims_tile.x;
    let height = cam.dims_tile.y;
    let px = cam.dims_tile.z + gid.x;
    let py = cam.dims_tile.w + gid.y;
    if (gid.x >= cam.scene_counts.z || gid.y >= cam.scene_counts.w || px >= width || py >= height) {
        return;
    }

    let sample_index = cam.trace_params.x;
    var rng: u32 = splitmix32(px ^ splitmix32(py ^ splitmix32(sample_index)));

    rng = pcg_step(rng);
    let jx = rand_f32(rng);
    rng = pcg_step(rng);
    let jy = rand_f32(rng);
    rng = pcg_step(rng);
    let lens_u = rand_f32(rng);
    rng = pcg_step(rng);
    let lens_v = rand_f32(rng);

    let ndc_x = ((f32(px) + jx) / f32(max(width, 1u))) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((f32(py) + jy) / f32(max(height, 1u))) * 2.0;

    let cam_eye = cam.eye_fov.xyz;
    let fov_param = cam.eye_fov.w;
    let cam_right = cam.right_aspect.xyz;
    let aspect = cam.right_aspect.w;
    let cam_up = cam.up_lens.xyz;
    let aperture_radius = cam.up_lens.w;
    let cam_forward = cam.forward_focus.xyz;
    let focus_dist = cam.forward_focus.w;

    let flags = cam.trace_params.w;
    let is_ortho = (flags & 1u) != 0u;
    let has_ground = (flags & 2u) != 0u;
    let is_dark = (flags & 16u) != 0u;

    var origin: vec3<f32> = cam_eye;
    var dir: vec3<f32> = cam_forward;
    if (is_ortho) {
        let hh = max(fov_param, 1e-6);
        let hw = hh * aspect;
        origin = cam_eye + cam_right * (ndc_x * hw) + cam_up * (ndc_y * hh);
        dir = normalize_or(cam_forward, vec3<f32>(0.0, 1.0, 0.0));
    } else {
        let tan_half = max(fov_param, 1e-6);
        let pinhole_dir = normalize_or(
            cam_forward + cam_right * (ndc_x * aspect * tan_half) + cam_up * (ndc_y * tan_half),
            cam_forward,
        );
        if (aperture_radius > 0.0) {
            let cos_view = max(dot(pinhole_dir, cam_forward), 1e-6);
            let p_focus = cam_eye + pinhole_dir * (focus_dist / cos_view);
            let disk = concentric_sample_disk(lens_u, lens_v);
            origin = cam_eye + cam_right * (disk.x * aperture_radius) + cam_up * (disk.y * aperture_radius);
            dir = normalize_or(p_focus - origin, pinhole_dir);
        } else {
            origin = cam_eye;
            dir = pinhole_dir;
        }
    }

    let ground_albedo = select(vec3<f32>(0.68, 0.70, 0.73), vec3<f32>(0.20, 0.22, 0.25), is_dark);
    let max_bounces = max(cam.trace_params.y, 1u);
    let mat_count = max(arrayLength(&materials), 1u);

    var throughput: vec3<f32> = vec3<f32>(1.0);
    var radiance: vec3<f32> = vec3<f32>(0.0);

    for (var bounce: u32 = 0u; bounce < max_bounces; bounce = bounce + 1u) {
        let geom_hit = trace_bvh_closest(origin, dir, 1e-4, RAY_T_MAX);
        var plane_t: f32 = -1.0;
        if (has_ground) {
            plane_t = intersect_ground_plane(origin, dir, cam.env_params.w);
        }

        let hit_body = geom_hit.hit && (plane_t < 0.0 || geom_hit.t <= plane_t);
        let hit_ground = (!hit_body) && (plane_t > 0.0);

        rng = pcg_step(rng);
        let r_cc = rand_f32(rng);
        rng = pcg_step(rng);
        let r_trans = rand_f32(rng);
        rng = pcg_step(rng);
        let r_lobe = rand_f32(rng);
        rng = pcg_step(rng);
        let u1 = rand_f32(rng);
        rng = pcg_step(rng);
        let u2 = rand_f32(rng);
        rng = pcg_step(rng);
        let r_rr = rand_f32(rng);

        if (!hit_body && !hit_ground) {
            radiance += throughput * eval_environment(dir);
            break;
        } else if (hit_ground) {
            let pt = origin + dir * plane_t;
            let g_n = select(vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, 1.0), dir.z < 0.0);
            let next_dir = sample_cosine_hemisphere(g_n, u1, u2);
            throughput *= ground_albedo;
            origin = pt + g_n * ray_offset_eps(pt);
            dir = next_dir;
        } else {
            let mat = materials[min(geom_hit.material_id, mat_count - 1u)];
            let bsdf = eval_surface_bounce(
                geom_hit.shading_normal,
                geom_hit.geo_normal,
                geom_hit.front_face,
                -dir,
                mat,
                r_cc,
                r_trans,
                r_lobe,
                u1,
                u2,
            );
            if (!bsdf.valid) {
                break;
            }
            throughput *= bsdf.weight;
            let offset_sign = select(1.0, -1.0, bsdf.is_transmission);
            origin = geom_hit.point + geom_hit.geo_normal * (offset_sign * ray_offset_eps(geom_hit.point));
            dir = bsdf.next_dir;
        }

        if (bounce >= 2u) {
            let p_survive = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05, 0.95);
            if (r_rr > p_survive) {
                break;
            }
            throughput *= (1.0 / p_survive);
        }
    }

    let clamp_limit = cam.env_params.z;
    if (clamp_limit > 0.0) {
        radiance = min(radiance, vec3<f32>(clamp_limit));
    }
    radiance = max(radiance, vec3<f32>(0.0));

    let pixel_idx = py * width + px;
    if (sample_index == 0u) {
        accum_buf[pixel_idx] = vec4<f32>(radiance, 1.0);
    } else {
        accum_buf[pixel_idx] = accum_buf[pixel_idx] + vec4<f32>(radiance, 1.0);
    }
}
