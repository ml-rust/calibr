//! Physically based Cook-Torrance GGX shading, procedural HDRI image-based lighting,
//! ACES filmic tone mapping, soft ground-plane shadow attenuation, and depth-based SSAO.

use serde::{Deserialize, Serialize};

const PI: f32 = std::f32::consts::PI;

/// Procedural high-dynamic-range environment presets for image-based lighting.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum HdriEnvironment {
    /// Balanced studio softbox rig with neutral overhead key and cool fill panels.
    #[default]
    StudioSoftbox,
    /// Warm industrial bay lighting with skylight strips and dark concrete bounce.
    Warehouse,
    /// Diffuse overcast daylight sky dome with soft horizon bounce.
    OvercastOutdoor,
    /// High-contrast inspection laboratory with crisp directional rim highlights.
    HighContrastLab,
}

#[derive(Clone, Copy)]
struct ShCoeffs {
    /// 9 RGB spherical-harmonics irradiance coefficients (L0, L1, L2).
    c: [[f32; 3]; 9],
}

#[derive(Clone, Copy)]
struct EnvPanel {
    dir: [f32; 3],
    radiance: [f32; 3],
    sharpness: f32,
}

#[inline]
fn normalize3_f32(v: [f32; 3]) -> [f32; 3] {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if !len_sq.is_finite() || len_sq <= 1e-12 {
        return [0.0, 0.0, 1.0];
    }
    let inv = len_sq.sqrt().recip();
    [v[0] * inv, v[1] * inv, v[2] * inv]
}

#[inline]
fn dot3_f32(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn reflect_f32(incident: [f32; 3], normal: [f32; 3]) -> [f32; 3] {
    let d = 2.0 * dot3_f32(incident, normal);
    normalize3_f32([
        incident[0] - d * normal[0],
        incident[1] - d * normal[1],
        incident[2] - d * normal[2],
    ])
}

#[inline]
fn sh_coeffs_for_env(env: HdriEnvironment) -> ShCoeffs {
    match env {
        HdriEnvironment::StudioSoftbox => ShCoeffs {
            c: [
                [0.48, 0.50, 0.54], // L00
                [0.04, 0.04, 0.05], // L1,-1 (y)
                [0.24, 0.25, 0.28], // L1,0  (z up)
                [0.09, 0.08, 0.07], // L1,1  (x)
                [0.02, 0.02, 0.02], // L2,-2 (xy)
                [0.03, 0.03, 0.04], // L2,-1 (yz)
                [0.08, 0.08, 0.09], // L2,0  (3z^2 - 1)
                [0.05, 0.05, 0.04], // L2,1  (xz)
                [0.02, 0.02, 0.02], // L2,2  (x^2 - y^2)
            ],
        },
        HdriEnvironment::Warehouse => ShCoeffs {
            c: [
                [0.42, 0.39, 0.35],
                [-0.03, -0.02, -0.02],
                [0.26, 0.22, 0.17],
                [0.11, 0.09, 0.06],
                [-0.02, -0.02, -0.01],
                [0.04, 0.03, 0.02],
                [0.10, 0.09, 0.07],
                [0.06, 0.05, 0.03],
                [0.03, 0.02, 0.01],
            ],
        },
        HdriEnvironment::OvercastOutdoor => ShCoeffs {
            c: [
                [0.56, 0.60, 0.66],
                [0.01, 0.01, 0.02],
                [0.32, 0.36, 0.42],
                [0.02, 0.02, 0.03],
                [0.00, 0.00, 0.00],
                [0.01, 0.01, 0.02],
                [0.06, 0.07, 0.09],
                [0.01, 0.01, 0.01],
                [0.00, 0.00, 0.00],
            ],
        },
        HdriEnvironment::HighContrastLab => ShCoeffs {
            c: [
                [0.36, 0.38, 0.43],
                [-0.08, -0.07, -0.06],
                [0.22, 0.24, 0.29],
                [0.16, 0.17, 0.19],
                [0.04, 0.04, 0.05],
                [-0.05, -0.04, -0.03],
                [0.12, 0.13, 0.15],
                [0.10, 0.10, 0.11],
                [0.05, 0.05, 0.06],
            ],
        },
    }
}

#[inline]
fn env_panels(env: HdriEnvironment) -> [EnvPanel; 4] {
    match env {
        HdriEnvironment::StudioSoftbox => [
            EnvPanel {
                dir: [0.48, -0.38, 0.79],
                radiance: [1.65, 1.62, 1.58],
                sharpness: 18.0,
            },
            EnvPanel {
                dir: [-0.62, 0.48, 0.62],
                radiance: [0.95, 1.02, 1.12],
                sharpness: 10.0,
            },
            EnvPanel {
                dir: [0.0, 0.85, 0.52],
                radiance: [0.80, 0.85, 0.94],
                sharpness: 14.0,
            },
            EnvPanel {
                dir: [0.0, 0.0, -1.0],
                radiance: [0.22, 0.24, 0.27],
                sharpness: 2.0,
            },
        ],
        HdriEnvironment::Warehouse => [
            EnvPanel {
                dir: [0.32, -0.20, 0.93],
                radiance: [1.85, 1.55, 1.15],
                sharpness: 24.0,
            },
            EnvPanel {
                dir: [-0.72, -0.35, 0.60],
                radiance: [1.20, 1.00, 0.78],
                sharpness: 16.0,
            },
            EnvPanel {
                dir: [0.25, 0.82, 0.51],
                radiance: [0.65, 0.72, 0.85],
                sharpness: 12.0,
            },
            EnvPanel {
                dir: [0.0, 0.0, -1.0],
                radiance: [0.16, 0.15, 0.14],
                sharpness: 2.0,
            },
        ],
        HdriEnvironment::OvercastOutdoor => [
            EnvPanel {
                dir: [0.10, -0.10, 0.99],
                radiance: [1.25, 1.32, 1.44],
                sharpness: 4.0,
            },
            EnvPanel {
                dir: [-0.70, 0.50, 0.51],
                radiance: [0.75, 0.82, 0.92],
                sharpness: 3.0,
            },
            EnvPanel {
                dir: [0.70, 0.50, 0.51],
                radiance: [0.72, 0.79, 0.88],
                sharpness: 3.0,
            },
            EnvPanel {
                dir: [0.0, 0.0, -1.0],
                radiance: [0.28, 0.29, 0.30],
                sharpness: 2.0,
            },
        ],
        HdriEnvironment::HighContrastLab => [
            EnvPanel {
                dir: [0.58, -0.45, 0.68],
                radiance: [2.40, 2.45, 2.55],
                sharpness: 42.0,
            },
            EnvPanel {
                dir: [-0.75, 0.52, 0.41],
                radiance: [1.45, 1.65, 1.95],
                sharpness: 28.0,
            },
            EnvPanel {
                dir: [0.15, 0.92, 0.36],
                radiance: [1.10, 1.05, 0.98],
                sharpness: 32.0,
            },
            EnvPanel {
                dir: [0.0, 0.0, -1.0],
                radiance: [0.09, 0.10, 0.12],
                sharpness: 2.0,
            },
        ],
    }
}

/// Evaluates 2nd-order spherical-harmonics diffuse irradiance for `env` along unit `normal`.
///
/// Output channels are strictly finite and non-negative linear RGB radiance values.
#[must_use]
pub fn sample_hdri_irradiance(env: HdriEnvironment, normal: [f32; 3]) -> [f32; 3] {
    let n = normalize3_f32(normal);
    let sh = sh_coeffs_for_env(env);
    let x = n[0];
    let y = n[1];
    let z = n[2];

    // Standard real spherical harmonics basis weights (L0..L2).
    let b = [
        0.886_227,
        1.023_326 * y,
        1.023_326 * z,
        1.023_326 * x,
        0.858_086 * x * y,
        0.858_086 * y * z,
        0.247_708 * (3.0 * z * z - 1.0),
        0.858_086 * x * z,
        0.429_043 * (x * x - y * y),
    ];

    let mut rgb = [0.0_f32; 3];
    for (coef, weight) in sh.c.iter().zip(b.iter()) {
        rgb[0] += coef[0] * weight;
        rgb[1] += coef[1] * weight;
        rgb[2] += coef[2] * weight;
    }

    [rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0)]
}

/// Evaluates prefiltered procedural HDRI specular radiance along `reflect_dir` at `roughness`.
///
/// As `roughness` approaches `1.0`, the lobe broadens and converges smoothly toward diffuse
/// spherical-harmonics irradiance.
#[must_use]
pub fn sample_hdri_specular(
    env: HdriEnvironment,
    reflect_dir: [f32; 3],
    roughness: f32,
) -> [f32; 3] {
    let r = normalize3_f32(reflect_dir);
    let rough = if roughness.is_finite() {
        roughness.clamp(0.04, 1.0)
    } else {
        0.5
    };
    let diffuse = sample_hdri_irradiance(env, r);
    let panels = env_panels(env);

    // Effective lobe exponent scales inversely with roughness^2.
    let rough_sq = rough * rough;
    let lobe_scale = (1.0 - rough_sq).max(0.04) / rough_sq.max(0.01);

    let mut spec = [0.0_f32; 3];
    for p in &panels {
        let d = normalize3_f32(p.dir);
        let cos_a = dot3_f32(r, d).max(0.0);
        let exp = (p.sharpness * lobe_scale * 0.12).clamp(1.0, 256.0);
        let weight = cos_a.powf(exp) * (1.0 - 0.65 * rough);
        spec[0] += p.radiance[0] * weight;
        spec[1] += p.radiance[1] * weight;
        spec[2] += p.radiance[2] * weight;
    }

    let blend = rough * rough;
    [
        (spec[0] * (1.0 - blend) + diffuse[0] * (0.45 + 0.55 * blend)).max(0.0),
        (spec[1] * (1.0 - blend) + diffuse[1] * (0.45 + 0.55 * blend)).max(0.0),
        (spec[2] * (1.0 - blend) + diffuse[2] * (0.45 + 0.55 * blend)).max(0.0),
    ]
}

/// Schlick Fresnel approximation for base reflectance `f0`.
#[inline]
#[must_use]
pub fn fresnel_schlick(cos_theta: f32, f0: [f32; 3]) -> [f32; 3] {
    let c = if cos_theta.is_finite() {
        cos_theta.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let f = (1.0 - c).powi(5);
    [
        (f0[0] + (1.0 - f0[0]) * f).clamp(0.0, 1.0),
        (f0[1] + (1.0 - f0[1]) * f).clamp(0.0, 1.0),
        (f0[2] + (1.0 - f0[2]) * f).clamp(0.0, 1.0),
    ]
}

/// Roughness-attenuated Schlick Fresnel term for image-based specular lighting.
#[inline]
#[must_use]
pub fn fresnel_schlick_roughness(cos_theta: f32, f0: [f32; 3], roughness: f32) -> [f32; 3] {
    let c = if cos_theta.is_finite() {
        cos_theta.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let one_minus_r = 1.0 - roughness.clamp(0.04, 1.0);
    let f = (1.0 - c).powi(5);
    [
        (f0[0] + (one_minus_r.max(f0[0]) - f0[0]) * f).clamp(0.0, 1.0),
        (f0[1] + (one_minus_r.max(f0[1]) - f0[1]) * f).clamp(0.0, 1.0),
        (f0[2] + (one_minus_r.max(f0[2]) - f0[2]) * f).clamp(0.0, 1.0),
    ]
}

/// Trowbridge-Reitz GGX microfacet normal distribution function `D(h)`.
#[inline]
#[must_use]
pub fn ggx_distribution(n_dot_h: f32, roughness: f32) -> f32 {
    let r = if roughness.is_finite() {
        roughness.clamp(0.04, 1.0)
    } else {
        0.5
    };
    let a = r * r;
    let a2 = a * a;
    let ndh = n_dot_h.clamp(0.0, 1.0);
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let d = PI * denom * denom;
    if d > 1e-12 { (a2 / d).max(0.0) } else { 0.0 }
}

/// Smith Schlick-GGX geometry masking-shadowing function `G(v, l)`.
#[inline]
#[must_use]
pub fn smith_geometry_ggx(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    let r = if roughness.is_finite() {
        roughness.clamp(0.04, 1.0)
    } else {
        0.5
    };
    let k = (r + 1.0) * (r + 1.0) * 0.125;
    let ndv = n_dot_v.clamp(0.0, 1.0);
    let ndl = n_dot_l.clamp(0.0, 1.0);
    let gv = ndv / (ndv * (1.0 - k) + k).max(1e-6);
    let gl = ndl / (ndl * (1.0 - k) + k).max(1e-6);
    (gv * gl).clamp(0.0, 1.0)
}

/// Evaluates the direct Cook-Torrance GGX + Lambertian BRDF `f(v, l)` (without light radiance).
///
/// Returns `[0.0, 0.0, 0.0]` when the light or view direction lies below the surface hemisphere.
#[must_use]
pub fn eval_cook_torrance_brdf(
    albedo: [f32; 3],
    metallic: f32,
    roughness: f32,
    normal: [f32; 3],
    view_dir: [f32; 3],
    light_dir: [f32; 3],
) -> [f32; 3] {
    let n = normalize3_f32(normal);
    let v = normalize3_f32(view_dir);
    let l = normalize3_f32(light_dir);
    let n_dot_v = dot3_f32(n, v);
    let n_dot_l = dot3_f32(n, l);
    if n_dot_v <= 0.0 || n_dot_l <= 0.0 {
        return [0.0, 0.0, 0.0];
    }

    let alb = [
        albedo[0].clamp(0.0, 1.0),
        albedo[1].clamp(0.0, 1.0),
        albedo[2].clamp(0.0, 1.0),
    ];
    let metal = metallic.clamp(0.0, 1.0);
    let rough = roughness.clamp(0.04, 1.0);

    let h = normalize3_f32([v[0] + l[0], v[1] + l[1], v[2] + l[2]]);
    let n_dot_h = dot3_f32(n, h).max(0.0);
    let h_dot_v = dot3_f32(h, v).clamp(0.0, 1.0);

    let f0 = [
        0.04 + (alb[0] - 0.04) * metal,
        0.04 + (alb[1] - 0.04) * metal,
        0.04 + (alb[2] - 0.04) * metal,
    ];
    let f = fresnel_schlick(h_dot_v, f0);
    let d = ggx_distribution(n_dot_h, rough);
    let g = smith_geometry_ggx(n_dot_v, n_dot_l, rough);

    let spec_denom = (4.0 * n_dot_v * n_dot_l).max(1e-4);
    let spec_scalar = (d * g) / spec_denom;
    let inv_pi = 1.0 / PI;

    let mut out = [0.0_f32; 3];
    for c in 0..3 {
        let kd = (1.0 - f[c]) * (1.0 - metal);
        let diff = kd * alb[c] * inv_pi;
        let spec = f[c] * spec_scalar;
        out[c] = (diff + spec).max(0.0);
    }
    out
}

/// Evaluates full Cook-Torrance GGX direct lighting plus procedural HDRI image-based lighting.
///
/// Output is linear HDR radiance ready for [`aces_tonemap`].
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn eval_cook_torrance_pbr(
    albedo: [f32; 3],
    metallic: f32,
    roughness: f32,
    normal: [f32; 3],
    view_dir: [f32; 3],
    light_dir: [f32; 3],
    light_radiance: [f32; 3],
    env: HdriEnvironment,
    ao: f32,
) -> [f32; 3] {
    let n = normalize3_f32(normal);
    let v = normalize3_f32(view_dir);
    let l = normalize3_f32(light_dir);
    let alb = [
        albedo[0].clamp(0.0, 1.0),
        albedo[1].clamp(0.0, 1.0),
        albedo[2].clamp(0.0, 1.0),
    ];
    let metal = metallic.clamp(0.0, 1.0);
    let rough = roughness.clamp(0.04, 1.0);
    let ao_c = if ao.is_finite() {
        ao.clamp(0.0, 1.0)
    } else {
        1.0
    };

    let n_dot_l = dot3_f32(n, l).max(0.0);
    let brdf = eval_cook_torrance_brdf(alb, metal, rough, n, v, l);
    let direct = [
        brdf[0] * light_radiance[0].max(0.0) * n_dot_l,
        brdf[1] * light_radiance[1].max(0.0) * n_dot_l,
        brdf[2] * light_radiance[2].max(0.0) * n_dot_l,
    ];

    // Procedural HDRI IBL diffuse + prefiltered specular with energy conservation.
    let n_dot_v = dot3_f32(n, v).clamp(0.0, 1.0);
    let f0 = [
        0.04 + (alb[0] - 0.04) * metal,
        0.04 + (alb[1] - 0.04) * metal,
        0.04 + (alb[2] - 0.04) * metal,
    ];
    let f_ibl = fresnel_schlick_roughness(n_dot_v, f0, rough);
    let irradiance = sample_hdri_irradiance(env, n);
    let refl = reflect_f32([-v[0], -v[1], -v[2]], n);
    let prefiltered = sample_hdri_specular(env, refl, rough);

    // Analytic BRDF split-sum approximation (Lazarov / Karis polynomial).
    let env_scale = 1.0 - 0.45 * rough;
    let env_bias = 0.04 * (1.0 - rough).powi(2);

    let mut hdr = [0.0_f32; 3];
    for c in 0..3 {
        let kd = (1.0 - f_ibl[c]) * (1.0 - metal);
        let ibl_diff = kd * irradiance[c] * alb[c];
        let ibl_spec = prefiltered[c] * (f_ibl[c] * env_scale + env_bias);
        hdr[c] = (direct[c] + (ibl_diff + ibl_spec) * ao_c).max(0.0);
    }
    hdr
}

/// Narkowicz ACES filmic tone-mapping curve for a single linear HDR channel.
///
/// Monotonically maps `[0.0, +inf)` into `[0.0, 1.0]`. Non-finite or negative values map to `0.0`.
#[inline]
#[must_use]
pub fn aces_tonemap_channel(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    let a = 2.51_f32;
    let b = 0.03_f32;
    let c = 2.43_f32;
    let d = 0.59_f32;
    let e = 0.14_f32;
    let num = x * (a * x + b);
    let den = x * (c * x + d) + e;
    if den > 0.0 {
        (num / den).clamp(0.0, 1.0)
    } else {
        1.0
    }
}

/// Applies ACES filmic tone mapping channel-wise to a linear HDR RGB triple.
#[inline]
#[must_use]
pub fn aces_tonemap(hdr: [f32; 3]) -> [f32; 3] {
    [
        aces_tonemap_channel(hdr[0]),
        aces_tonemap_channel(hdr[1]),
        aces_tonemap_channel(hdr[2]),
    ]
}

/// Computes soft directional ground-plane shadow attenuation in `[0.35, 1.0]`.
///
/// Projects `body_bounds` along `key_dir` onto `z = ground_z` and evaluates a smooth penumbra
/// falloff around the projected footprint. Returns `1.0` when `body_bounds` is `None` or the
/// light does not shine downward.
#[must_use]
pub fn ground_plane_shadow_attenuation(
    world_pos: [f64; 3],
    ground_z: f64,
    key_dir: [f64; 3],
    body_bounds: Option<([f64; 3], [f64; 3])>,
) -> f32 {
    let Some((bmin, bmax)) = body_bounds else {
        return 1.0;
    };
    if !key_dir[2].is_finite() || key_dir[2] <= 1e-4 {
        return 1.0;
    }

    let center_z = 0.5 * (bmin[2] + bmax[2]);
    let height = (center_z - ground_z).max(0.0);
    let shift_x = -height * (key_dir[0] / key_dir[2]);
    let shift_y = -height * (key_dir[1] / key_dir[2]);

    let cx = 0.5 * (bmin[0] + bmax[0]) + shift_x;
    let cy = 0.5 * (bmin[1] + bmax[1]) + shift_y;
    let hx = (0.5 * (bmax[0] - bmin[0])).max(1e-3);
    let hy = (0.5 * (bmax[1] - bmin[1])).max(1e-3);
    let penumbra = (0.35 * height + 0.18 * hx.hypot(hy)).max(1e-2);

    let dx = ((world_pos[0] - cx).abs() - hx).max(0.0);
    let dy = ((world_pos[1] - cy).abs() - hy).max(0.0);
    let outside_dist = dx.hypot(dy);
    let t = (outside_dist / penumbra).clamp(0.0, 1.0);
    // Smoothstep from dark contact core (0.38) to unshadowed (1.0).
    let smooth = t * t * (3.0 - 2.0 * t);
    let elevation_fade = 1.0 / (1.0 + 0.08 * (bmin[2] - ground_z).max(0.0));
    let max_darkening = 0.62 * elevation_fade;
    (1.0 - max_darkening * (1.0 - smooth)).clamp(0.35, 1.0) as f32
}

/// Applies deterministic screen-space depth-buffer ambient occlusion (SSAO) in place.
///
/// Compares each finite depth pixel against an 8-direction ring neighborhood at `radius_px`
/// and attenuates linear RGB channels in `color` proportionally to `strength`.
pub fn apply_screen_space_ao(
    color: &mut [[f32; 4]],
    depth: &[f32],
    width: usize,
    height: usize,
    radius_px: usize,
    strength: f32,
) {
    let total = width.saturating_mul(height);
    if width < 3 || height < 3 || color.len() < total || depth.len() < total {
        return;
    }
    let str_clamped = if strength.is_finite() {
        strength.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if str_clamped <= 0.0 {
        return;
    }

    let r = radius_px.max(1) as isize;
    let r_diag = ((r as f32) * 0.707_106_77).round().max(1.0) as isize;
    let offsets: [(isize, isize); 8] = [
        (r, 0),
        (-r, 0),
        (0, r),
        (0, -r),
        (r_diag, r_diag),
        (-r_diag, r_diag),
        (r_diag, -r_diag),
        (-r_diag, -r_diag),
    ];

    let bias = 1.5e-4_f32;
    let range = 0.045_f32;
    let w_i = width as isize;
    let h_i = height as isize;

    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let idx = row + x;
            let z0 = depth[idx];
            if !z0.is_finite() || z0 >= 1.0 {
                continue;
            }

            let mut occ = 0.0_f32;
            let mut valid = 0.0_f32;
            for &(ox, oy) in &offsets {
                let nx = (x as isize + ox).clamp(0, w_i - 1) as usize;
                let ny = (y as isize + oy).clamp(0, h_i - 1) as usize;
                let zn = depth[ny * width + nx];
                if !zn.is_finite() || zn >= 1.0 {
                    continue;
                }
                valid += 1.0;
                let dz = z0 - zn;
                if dz > bias && dz < range {
                    let w = 1.0 - (dz / range);
                    occ += w;
                }
            }

            if valid > 0.0 {
                let ao = (1.0 - str_clamped * (occ / valid)).clamp(0.25, 1.0);
                color[idx][0] *= ao;
                color[idx][1] *= ao;
                color[idx][2] *= ao;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ggx_brdf_non_negative_and_energy_bounded() {
        let normal = [0.0, 0.0, 1.0];
        let view = [0.0, 0.3, 0.953_939_2];
        let albedo = [0.8, 0.5, 0.3];

        for &metallic in &[0.0_f32, 0.5, 1.0] {
            for &roughness in &[0.1_f32, 0.35, 0.8, 1.0] {
                let mut hemi_integral = [0.0_f32; 3];
                let n_theta = 16usize;
                let n_phi = 32usize;
                let d_theta = (0.5 * PI) / (n_theta as f32);
                let d_phi = (2.0 * PI) / (n_phi as f32);

                for it in 0..n_theta {
                    let theta = (it as f32 + 0.5) * d_theta;
                    let sin_t = theta.sin();
                    let cos_t = theta.cos();
                    for ip in 0..n_phi {
                        let phi = (ip as f32 + 0.5) * d_phi;
                        let light = [sin_t * phi.cos(), sin_t * phi.sin(), cos_t];
                        let brdf = eval_cook_torrance_brdf(
                            albedo, metallic, roughness, normal, view, light,
                        );
                        for c in 0..3 {
                            assert!(brdf[c].is_finite() && brdf[c] >= 0.0);
                            hemi_integral[c] += brdf[c] * cos_t * sin_t * d_theta * d_phi;
                        }
                    }
                }

                // Hemispherical directional reflectance must remain <= 1.0 (energy conservation).
                for (c, &refl) in hemi_integral.iter().enumerate() {
                    assert!(
                        refl <= 1.05,
                        "energy exceeded for metal={metallic} rough={roughness} chan={c}: {refl}"
                    );
                }
            }
        }
    }

    #[test]
    fn aces_tonemap_monotonic_and_bounded() {
        let mut prev = aces_tonemap_channel(0.0);
        assert_eq!(prev, 0.0);
        for i in 1..=2000 {
            let x = (i as f32) * 0.05;
            let y = aces_tonemap_channel(x);
            assert!(y.is_finite());
            assert!((0.0..=1.0).contains(&y));
            assert!(y >= prev, "ACES not monotonic at x={x}: {y} < {prev}");
            prev = y;
        }
        let high = aces_tonemap([1000.0, 0.0, -5.0]);
        assert!((0.0..=1.0).contains(&high[0]));
        assert_eq!(high[1], 0.0);
        assert_eq!(high[2], 0.0);
    }

    #[test]
    fn hdri_irradiance_and_specular_continuity() {
        let envs = [
            HdriEnvironment::StudioSoftbox,
            HdriEnvironment::Warehouse,
            HdriEnvironment::OvercastOutdoor,
            HdriEnvironment::HighContrastLab,
        ];
        for env in envs {
            let base_n = normalize3_f32([0.3, -0.4, 0.86]);
            let eps_n = normalize3_f32([0.305, -0.398, 0.859]);
            let irr_a = sample_hdri_irradiance(env, base_n);
            let irr_b = sample_hdri_irradiance(env, eps_n);
            for c in 0..3 {
                assert!(irr_a[c].is_finite() && irr_a[c] >= 0.0);
                assert!(irr_b[c].is_finite() && irr_b[c] >= 0.0);
                assert!(
                    (irr_a[c] - irr_b[c]).abs() < 0.05,
                    "irradiance discontinuity for {env:?} chan={c}"
                );
            }
            let spec = sample_hdri_specular(env, base_n, 0.25);
            for &s in &spec {
                assert!(s.is_finite() && s >= 0.0);
            }
        }
    }

    #[test]
    fn ssao_deterministic_and_darkens_crevice() {
        let w = 16usize;
        let h = 16usize;
        let mut depth = vec![0.5_f32; w * h];
        // Center pixel lies deeper (recessed crevice) than surrounding neighbors.
        depth[8 * w + 8] = 0.52;

        let mut col_a = vec![[0.8_f32, 0.8, 0.8, 1.0]; w * h];
        let mut col_b = col_a.clone();

        apply_screen_space_ao(&mut col_a, &depth, w, h, 2, 0.6);
        apply_screen_space_ao(&mut col_b, &depth, w, h, 2, 0.6);

        assert_eq!(col_a, col_b);
        // Crevice pixel must be darker than an unoccluded flat pixel.
        assert!(col_a[8 * w + 8][0] < col_a[2 * w + 2][0]);
        assert!((col_a[2 * w + 2][0] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn ground_plane_shadow_attenuates_under_body() {
        let bounds = Some(([-10.0, -10.0, 0.0], [10.0, 10.0, 20.0]));
        let key = [0.0, 0.0, 1.0];
        let center_att = ground_plane_shadow_attenuation([0.0, 0.0, 0.0], 0.0, key, bounds);
        let far_att = ground_plane_shadow_attenuation([200.0, 200.0, 0.0], 0.0, key, bounds);
        assert!(center_att < 0.7);
        assert!((far_att - 1.0).abs() < 1e-5);
    }
}
