//! Progressive physically based Monte Carlo BVH path tracer with GGX VNDF microfacet shading,
//! clearcoat, dielectric refraction, thin-lens depth of field, and ACES filmic tone mapping.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::bvh::{RayHit, SceneBvh};
use crate::camera::{add3, cross3, dot3, norm3, normalize_or, orthonormal_basis, scale3, sub3};
use crate::error::ViewError;
use crate::pbr::{HdriEnvironment, aces_tonemap, sample_hdri_specular};
use crate::scene::{CadScene, DisplayMaterial};
use crate::theme::{ThemeMode, linear_to_srgb_chan};

const TWO_PI_F64: f64 = 2.0 * std::f64::consts::PI;

/// Environment lighting source used by [`ProgressivePathTracer`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum PathTraceEnv {
    /// Uses the scene's active procedural [`HdriEnvironment`] with azimuthal rotation.
    #[default]
    SceneHdri,
    /// Analytical uniform white furnace environment with constant linear radiance in all directions.
    UniformWhite(f32),
}

/// Configuration for progressive physically based BVH path tracing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathTraceConfig {
    /// Output image width in pixels (`> 0`).
    pub width: u32,
    /// Output image height in pixels (`> 0`).
    pub height: u32,
    /// Maximum ray bounce depth (default `6`).
    pub max_bounces: u32,
    /// Number of Monte Carlo samples per pixel traced in a single pass (default `1`).
    pub samples_per_pass: u32,
    /// Linear exposure multiplier applied before ACES filmic tone mapping (default `1.0`).
    pub exposure: f32,
    /// Maximum per-channel sample radiance clamp to suppress fireflies (default `10.0`; `<= 0.0` disables).
    pub clamp_radiance: f32,
    /// Enables an infinite matte studio ground plane at the scene AABB `min_z` (default `true`).
    pub enable_ground_plane: bool,
    /// Azimuthal rotation of the procedural HDRI environment around `+Z` in radians (default `0.0`).
    pub hdri_rotation_rad: f32,
    /// Environment lighting mode (default [`PathTraceEnv::SceneHdri`]).
    pub environment: PathTraceEnv,
}

impl Default for PathTraceConfig {
    #[inline]
    fn default() -> Self {
        Self {
            width: 640,
            height: 480,
            max_bounces: 6,
            samples_per_pass: 1,
            exposure: 1.0,
            clamp_radiance: 10.0,
            enable_ground_plane: true,
            hdri_rotation_rad: 0.0,
            environment: PathTraceEnv::SceneHdri,
        }
    }
}

/// Computes normal-incidence dielectric Fresnel reflectance `F0 = ((ior - 1) / (ior + 1))^2`.
#[inline]
#[must_use]
pub fn dielectric_f0(ior: f32) -> f32 {
    let n = if ior.is_finite() && ior > 1.0 {
        ior
    } else {
        1.5
    };
    let r = (n - 1.0) / (n + 1.0);
    r * r
}

/// Progressive physically based Monte Carlo BVH path tracer with linear RGB HDR accumulation.
#[derive(Debug, Clone)]
pub struct ProgressivePathTracer {
    accum_hdr: Vec<[f64; 3]>,
    samples_accumulated: u32,
    width: u32,
    height: u32,
}

impl ProgressivePathTracer {
    /// Creates a new progressive path tracer buffer for a `width x height` viewport.
    pub fn new(width: u32, height: u32) -> Result<Self, ViewError> {
        if width == 0 || height == 0 {
            return Err(ViewError::InvalidViewport(width, height));
        }
        let total = (width as usize)
            .checked_mul(height as usize)
            .ok_or(ViewError::InvalidViewport(width, height))?;
        Ok(Self {
            accum_hdr: vec![[0.0_f64; 3]; total],
            samples_accumulated: 0,
            width,
            height,
        })
    }

    /// Clears accumulated linear HDR radiance and resets the sample counter to zero.
    pub fn reset(&mut self) {
        self.accum_hdr.fill([0.0_f64; 3]);
        self.samples_accumulated = 0;
    }

    /// Returns the number of completed samples per pixel accumulated since the last reset.
    #[inline]
    #[must_use]
    pub fn samples_accumulated(&self) -> u32 {
        self.samples_accumulated
    }

    /// Returns the accumulation buffer width in pixels.
    #[inline]
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Returns the accumulation buffer height in pixels.
    #[inline]
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Traces `config.samples_per_pass` Monte Carlo samples per pixel and accumulates linear HDR radiance.
    ///
    /// Returns `Ok(false)` immediately if `cancel` is signalled before or during the pass without
    /// partially mutating the accumulated buffer; returns `Ok(true)` when the pass completes.
    pub fn trace_pass(
        &mut self,
        scene: &CadScene,
        bvh: &SceneBvh,
        config: &PathTraceConfig,
        cancel: Option<&AtomicBool>,
    ) -> Result<bool, ViewError> {
        scene.camera.validate()?;
        if config.width != self.width
            || config.height != self.height
            || self.width == 0
            || self.height == 0
        {
            return Err(ViewError::InvalidViewport(config.width, config.height));
        }
        if is_cancelled(cancel) {
            return Ok(false);
        }
        if config.samples_per_pass == 0 {
            return Ok(true);
        }

        let w = self.width as usize;
        let h = self.height as usize;
        let total = w * h;
        let aspect = (self.width as f64) / (self.height as f64);
        let ground_z = if config.enable_ground_plane {
            scene.bounding_box().map(|(bmin, _)| bmin[2] - 1e-4)
        } else {
            None
        };
        let ground_albedo = match scene.theme {
            ThemeMode::Light => [0.68_f64, 0.70, 0.73],
            ThemeMode::Dark => [0.20_f64, 0.22, 0.25],
        };

        if cancel.is_none() {
            for _ in 0..config.samples_per_pass {
                let sample_index = self.samples_accumulated;
                for y in 0..self.height {
                    let row_offset = (y as usize) * w;
                    for x in 0..self.width {
                        let rad = sample_pixel(
                            x,
                            y,
                            self.width,
                            self.height,
                            sample_index,
                            aspect,
                            scene,
                            bvh,
                            config,
                            ground_z,
                            ground_albedo,
                        );
                        let dst = &mut self.accum_hdr[row_offset + (x as usize)];
                        dst[0] += rad[0];
                        dst[1] += rad[1];
                        dst[2] += rad[2];
                    }
                }
                self.samples_accumulated = self.samples_accumulated.saturating_add(1);
            }
            return Ok(true);
        }

        let mut sample_buf = vec![[0.0_f64; 3]; total];
        for _ in 0..config.samples_per_pass {
            let sample_index = self.samples_accumulated;
            for y in 0..self.height {
                if is_cancelled(cancel) {
                    return Ok(false);
                }
                let row_offset = (y as usize) * w;
                for x in 0..self.width {
                    sample_buf[row_offset + (x as usize)] = sample_pixel(
                        x,
                        y,
                        self.width,
                        self.height,
                        sample_index,
                        aspect,
                        scene,
                        bvh,
                        config,
                        ground_z,
                        ground_albedo,
                    );
                }
            }

            for (dst, src) in self.accum_hdr.iter_mut().zip(sample_buf.iter()) {
                dst[0] += src[0];
                dst[1] += src[1];
                dst[2] += src[2];
            }
            self.samples_accumulated = self.samples_accumulated.saturating_add(1);
        }

        Ok(true)
    }

    /// Returns the averaged linear RGB HDR image buffer (`len == width * height`).
    #[must_use]
    pub fn resolved_linear_rgb(&self) -> Vec<[f32; 3]> {
        let inv = if self.samples_accumulated > 0 {
            1.0 / f64::from(self.samples_accumulated)
        } else {
            0.0
        };
        self.accum_hdr
            .iter()
            .map(|&rgb| {
                [
                    (rgb[0] * inv) as f32,
                    (rgb[1] * inv) as f32,
                    (rgb[2] * inv) as f32,
                ]
            })
            .collect()
    }

    /// Resolves the accumulated linear HDR buffer to tightly packed `RGBA8` pixels using
    /// `exposure`, ACES filmic tone mapping, and sRGB gamma encoding.
    #[must_use]
    pub fn resolve_rgba8(&self, exposure: f32) -> Vec<u8> {
        let inv = if self.samples_accumulated > 0 {
            1.0 / f64::from(self.samples_accumulated)
        } else {
            0.0
        };
        let exp_mul = if exposure.is_finite() && exposure > 0.0 {
            exposure
        } else {
            1.0
        };

        let mut rgba = Vec::with_capacity(self.accum_hdr.len().saturating_mul(4));
        for &rgb in &self.accum_hdr {
            let lin = [
                (rgb[0] * inv) as f32 * exp_mul,
                (rgb[1] * inv) as f32 * exp_mul,
                (rgb[2] * inv) as f32 * exp_mul,
            ];
            let mapped = aces_tonemap(lin);
            let r = (linear_to_srgb_chan(mapped[0]) * 255.0 + 0.5) as u8;
            let g = (linear_to_srgb_chan(mapped[1]) * 255.0 + 0.5) as u8;
            let b = (linear_to_srgb_chan(mapped[2]) * 255.0 + 0.5) as u8;
            rgba.push(r);
            rgba.push(g);
            rgba.push(b);
            rgba.push(255);
        }
        rgba
    }
}

#[inline]
fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn sample_pixel(
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    sample_index: u32,
    aspect: f64,
    scene: &CadScene,
    bvh: &SceneBvh,
    config: &PathTraceConfig,
    ground_z: Option<f64>,
    ground_albedo: [f64; 3],
) -> [f64; 3] {
    let mut rng = Rng::from_pixel_sample(x, y, sample_index);
    let jx = rng.next_f64();
    let jy = rng.next_f64();
    let ndc_x = ((f64::from(x) + jx) / f64::from(width)) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((f64::from(y) + jy) / f64::from(height)) * 2.0;
    let lens_u = rng.next_f64();
    let lens_v = rng.next_f64();

    let (origin, dir) = scene
        .camera
        .thin_lens_ray(ndc_x, ndc_y, aspect, lens_u, lens_v);
    trace_ray(
        origin,
        dir,
        scene,
        bvh,
        config,
        ground_z,
        ground_albedo,
        &mut rng,
    )
}

#[allow(clippy::too_many_arguments)]
fn trace_ray(
    mut origin: [f64; 3],
    mut dir: [f64; 3],
    scene: &CadScene,
    bvh: &SceneBvh,
    config: &PathTraceConfig,
    ground_z: Option<f64>,
    ground_albedo: [f64; 3],
    rng: &mut Rng,
) -> [f64; 3] {
    let mut throughput = [1.0_f64; 3];
    let mut radiance = [0.0_f64; 3];
    let max_bounces = config.max_bounces.max(1);

    for bounce in 0..max_bounces {
        let geom_hit = bvh.closest_hit(origin, dir, 1e-4, f64::INFINITY);
        let plane_hit = intersect_ground_plane(origin, dir, ground_z);

        let hit_kind = match (geom_hit, plane_hit) {
            (Some(gh), Some((pt, pt_pos))) => {
                if gh.t <= pt {
                    SurfaceHit::Body(gh)
                } else {
                    SurfaceHit::Ground(pt_pos)
                }
            }
            (Some(gh), None) => SurfaceHit::Body(gh),
            (None, Some((_, pt_pos))) => SurfaceHit::Ground(pt_pos),
            (None, None) => SurfaceHit::Miss,
        };

        match hit_kind {
            SurfaceHit::Miss => {
                let env_rad = eval_environment(
                    scene.hdri_env,
                    config.environment,
                    dir,
                    config.hdri_rotation_rad,
                );
                radiance[0] += throughput[0] * env_rad[0];
                radiance[1] += throughput[1] * env_rad[1];
                radiance[2] += throughput[2] * env_rad[2];
                break;
            }
            SurfaceHit::Ground(pt) => {
                let g_normal = if dir[2] < 0.0 {
                    [0.0, 0.0, 1.0]
                } else {
                    [0.0, 0.0, -1.0]
                };
                let next_dir = sample_cosine_hemisphere(g_normal, rng.next_f64(), rng.next_f64());
                throughput[0] *= ground_albedo[0];
                throughput[1] *= ground_albedo[1];
                throughput[2] *= ground_albedo[2];
                let eps = ray_offset_eps(pt);
                origin = add3(pt, scale3(g_normal, eps));
                dir = next_dir;
            }
            SurfaceHit::Body(hit) => {
                let mat = scene
                    .bodies
                    .get(&hit.body_id)
                    .map(|b| b.material)
                    .unwrap_or_default();
                let view_dir = scale3(dir, -1.0);
                let Some(sample) = eval_surface_bounce(&hit, view_dir, &mat, rng) else {
                    break;
                };
                throughput[0] *= sample.weight[0];
                throughput[1] *= sample.weight[1];
                throughput[2] *= sample.weight[2];
                let eps = ray_offset_eps(hit.point);
                let offset_sign = if sample.is_transmission { -1.0 } else { 1.0 };
                origin = add3(hit.point, scale3(hit.geometric_normal, offset_sign * eps));
                dir = sample.next_dir;
            }
        }

        if bounce >= 2 {
            let p_survive = throughput[0]
                .max(throughput[1])
                .max(throughput[2])
                .clamp(0.05, 0.95);
            if rng.next_f64() > p_survive {
                break;
            }
            let inv_p = 1.0 / p_survive;
            throughput[0] *= inv_p;
            throughput[1] *= inv_p;
            throughput[2] *= inv_p;
        }
    }

    if config.clamp_radiance.is_finite() && config.clamp_radiance > 0.0 {
        let limit = f64::from(config.clamp_radiance);
        radiance[0] = radiance[0].min(limit);
        radiance[1] = radiance[1].min(limit);
        radiance[2] = radiance[2].min(limit);
    }

    [
        if radiance[0].is_finite() {
            radiance[0].max(0.0)
        } else {
            0.0
        },
        if radiance[1].is_finite() {
            radiance[1].max(0.0)
        } else {
            0.0
        },
        if radiance[2].is_finite() {
            radiance[2].max(0.0)
        } else {
            0.0
        },
    ]
}

enum SurfaceHit {
    Body(RayHit),
    Ground([f64; 3]),
    Miss,
}

struct BounceSample {
    next_dir: [f64; 3],
    weight: [f64; 3],
    is_transmission: bool,
}

#[inline]
fn ray_offset_eps(point: [f64; 3]) -> f64 {
    1e-4 * (1.0 + norm3(point) * 1e-3)
}

#[inline]
fn intersect_ground_plane(
    origin: [f64; 3],
    dir: [f64; 3],
    ground_z: Option<f64>,
) -> Option<(f64, [f64; 3])> {
    let gz = ground_z?;
    if dir[2].abs() <= 1e-9 {
        return None;
    }
    let t = (gz - origin[2]) / dir[2];
    if t.is_finite() && t > 1e-4 {
        Some((t, add3(origin, scale3(dir, t))))
    } else {
        None
    }
}

/// Samples a single physically based BSDF bounce for `material` at `hit` using GGX VNDF,
/// clearcoat, dielectric Snell/Schlick refraction, and cosine-weighted Lambertian diffuse.
fn eval_surface_bounce(
    hit: &RayHit,
    view_dir: [f64; 3],
    material: &DisplayMaterial,
    rng: &mut Rng,
) -> Option<BounceSample> {
    let n = hit.shading_normal;
    let g_n = hit.geometric_normal;
    let v = normalize_or(view_dir, n);
    let n_dot_v = dot3(n, v);
    if n_dot_v <= 1e-7 {
        return None;
    }

    let albedo = [
        clamp_f32_or(material.base_rgb[0], 0.0, 1.0, 0.0),
        clamp_f32_or(material.base_rgb[1], 0.0, 1.0, 0.0),
        clamp_f32_or(material.base_rgb[2], 0.0, 1.0, 0.0),
    ];
    let metallic = clamp_f32_or(material.metallic, 0.0, 1.0, 0.0);
    let roughness = clamp_f32_or(material.roughness, 0.02, 1.0, 0.5);
    let ior = if material.ior.is_finite() && material.ior > 1.0 {
        f64::from(material.ior)
    } else {
        1.5
    };
    let transmission = clamp_f32_or(material.transmission, 0.0, 1.0, 0.0);
    let clearcoat = clamp_f32_or(material.clearcoat, 0.0, 1.0, 0.0);
    let clearcoat_roughness = clamp_f32_or(material.clearcoat_roughness, 0.02, 1.0, 0.1);
    let anisotropy = clamp_f32_or(material.anisotropy, -0.95, 0.95, 0.0);

    // 1. Optional dielectric clearcoat top layer (front face only).
    if clearcoat > 0.0 && hit.front_face {
        let f_cc = 0.04 + 0.96 * (1.0 - n_dot_v).powi(5);
        let p_cc = (clearcoat * f_cc).clamp(0.0, 0.95);
        if rng.next_f64() < p_cc {
            let alpha_cc = (clearcoat_roughness * clearcoat_roughness).clamp(0.001, 1.0);
            let (l_dir, g2_over_g1, _) = sample_ggx_vndf_reflection(
                n,
                v,
                alpha_cc,
                alpha_cc,
                rng.next_f64(),
                rng.next_f64(),
            )?;
            if dot3(l_dir, g_n) <= 1e-7 {
                return None;
            }
            return Some(BounceSample {
                next_dir: l_dir,
                weight: [g2_over_g1; 3],
                is_transmission: false,
            });
        }
    }

    // 2. Optional dielectric refraction/transmission lobe.
    let p_trans = (1.0 - metallic) * transmission;
    if p_trans > 0.0 && rng.next_f64() < p_trans {
        let (ax, ay) = ggx_aniso_alphas(roughness, anisotropy);
        let (t_u, t_v) = orthonormal_basis(n);
        let v_local = [dot3(v, t_u), dot3(v, t_v), n_dot_v];
        let h_local = sample_ggx_vndf_half(v_local, ax, ay, rng.next_f64(), rng.next_f64());
        let h = normalize_or(
            add3(
                add3(scale3(t_u, h_local[0]), scale3(t_v, h_local[1])),
                scale3(n, h_local[2]),
            ),
            n,
        );
        let cos_i = dot3(v, h).clamp(0.0, 1.0);
        let eta = if hit.front_face { 1.0 / ior } else { ior };
        let sin2_t = eta * eta * (1.0 - cos_i * cos_i);
        let f0_d = f64::from(dielectric_f0(material.ior));

        let (tir, cos_t) = if sin2_t >= 1.0 {
            (true, 0.0)
        } else {
            (false, (1.0 - sin2_t).sqrt())
        };
        let schlick_cos = if hit.front_face { cos_i } else { cos_t };
        let f_r = if tir {
            1.0
        } else {
            (f0_d + (1.0 - f0_d) * (1.0 - schlick_cos).powi(5)).clamp(0.0, 1.0)
        };

        if rng.next_f64() < f_r {
            let l_dir = normalize_or(sub3(scale3(h, 2.0 * cos_i), v), n);
            let l_local = [dot3(l_dir, t_u), dot3(l_dir, t_v), dot3(l_dir, n)];
            if l_local[2] <= 1e-7 || dot3(l_dir, g_n) <= 1e-7 {
                return None;
            }
            let g2_g1 = smith_g2_over_g1(v_local, l_local, ax, ay);
            return Some(BounceSample {
                next_dir: l_dir,
                weight: [g2_g1; 3],
                is_transmission: false,
            });
        }

        // Refracted direction via Snell's law: eta * (-v) + (eta * cos_i - cos_t) * h.
        let refr_raw = add3(scale3(v, -eta), scale3(h, eta * cos_i - cos_t));
        let l_dir = normalize_or(refr_raw, scale3(n, -1.0));
        if dot3(l_dir, g_n) >= -1e-7 {
            return None;
        }
        return Some(BounceSample {
            next_dir: l_dir,
            weight: albedo,
            is_transmission: true,
        });
    }

    // 3. Opaque GGX microfacet specular + cosine-weighted Lambertian diffuse.
    let f0_d = f64::from(dielectric_f0(material.ior));
    let f0 = [
        f0_d + (albedo[0] - f0_d) * metallic,
        f0_d + (albedo[1] - f0_d) * metallic,
        f0_d + (albedo[2] - f0_d) * metallic,
    ];
    let f_nv = fresnel_schlick_f64(n_dot_v, f0);
    let spec_lum = luma_f64(f_nv).clamp(0.0, 1.0);
    let diff_lum = ((1.0 - metallic) * (1.0 - spec_lum) * luma_f64(albedo)).max(0.0);
    let total_lum = spec_lum + diff_lum;
    let p_spec = if metallic >= 0.999 {
        1.0
    } else if total_lum <= 1e-8 {
        0.5
    } else {
        (spec_lum / total_lum).clamp(0.01, 0.99)
    };

    if rng.next_f64() < p_spec {
        let (ax, ay) = ggx_aniso_alphas(roughness, anisotropy);
        let (l_dir, g2_over_g1, v_dot_h) =
            sample_ggx_vndf_reflection(n, v, ax, ay, rng.next_f64(), rng.next_f64())?;
        if dot3(l_dir, g_n) <= 1e-7 {
            return None;
        }
        let f_h = fresnel_schlick_f64(v_dot_h, f0);
        let inv_p = 1.0 / p_spec;
        Some(BounceSample {
            next_dir: l_dir,
            weight: [
                f_h[0] * g2_over_g1 * inv_p,
                f_h[1] * g2_over_g1 * inv_p,
                f_h[2] * g2_over_g1 * inv_p,
            ],
            is_transmission: false,
        })
    } else {
        let l_dir = sample_cosine_hemisphere(n, rng.next_f64(), rng.next_f64());
        if dot3(l_dir, g_n) <= 1e-7 {
            return None;
        }
        let inv_p = 1.0 / (1.0 - p_spec).max(1e-6);
        let one_minus_m = 1.0 - metallic;
        Some(BounceSample {
            next_dir: l_dir,
            weight: [
                one_minus_m * (1.0 - f_nv[0]) * albedo[0] * inv_p,
                one_minus_m * (1.0 - f_nv[1]) * albedo[1] * inv_p,
                one_minus_m * (1.0 - f_nv[2]) * albedo[2] * inv_p,
            ],
            is_transmission: false,
        })
    }
}

#[inline]
fn clamp_f32_or(v: f32, lo: f32, hi: f32, fallback: f32) -> f64 {
    if v.is_nan() {
        f64::from(fallback)
    } else {
        f64::from(v.clamp(lo, hi))
    }
}

#[inline]
fn ggx_aniso_alphas(roughness: f64, anisotropy: f64) -> (f64, f64) {
    let alpha = (roughness * roughness).clamp(0.001, 1.0);
    let aspect = (1.0 - 0.9 * anisotropy.abs()).sqrt().max(0.1);
    if anisotropy >= 0.0 {
        (
            (alpha / aspect).clamp(0.001, 1.0),
            (alpha * aspect).clamp(0.001, 1.0),
        )
    } else {
        (
            (alpha * aspect).clamp(0.001, 1.0),
            (alpha / aspect).clamp(0.001, 1.0),
        )
    }
}

#[inline]
fn fresnel_schlick_f64(cos_theta: f64, f0: [f64; 3]) -> [f64; 3] {
    let c = cos_theta.clamp(0.0, 1.0);
    let f = (1.0 - c).powi(5);
    [
        (f0[0] + (1.0 - f0[0]) * f).clamp(0.0, 1.0),
        (f0[1] + (1.0 - f0[1]) * f).clamp(0.0, 1.0),
        (f0[2] + (1.0 - f0[2]) * f).clamp(0.0, 1.0),
    ]
}

#[inline]
fn luma_f64(rgb: [f64; 3]) -> f64 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

/// Samples a GGX visible normal half-vector in local tangent space (Heitz 2018).
fn sample_ggx_vndf_half(v_local: [f64; 3], ax: f64, ay: f64, u1: f64, u2: f64) -> [f64; 3] {
    let vh = normalize_or(
        [ax * v_local[0], ay * v_local[1], v_local[2]],
        [0.0, 0.0, 1.0],
    );
    let lensq = vh[0] * vh[0] + vh[1] * vh[1];
    let t1 = if lensq > 1e-12 {
        let inv = lensq.sqrt().recip();
        [-vh[1] * inv, vh[0] * inv, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let t2 = cross3(vh, t1);

    let r = u1.clamp(0.0, 0.999_999_999).sqrt();
    let phi = TWO_PI_F64 * u2;
    let p1 = r * phi.cos();
    let mut p2 = r * phi.sin();
    let s = 0.5 * (1.0 + vh[2]);
    p2 = (1.0 - s) * (1.0 - p1 * p1).max(0.0).sqrt() + s * p2;

    let nz = (1.0 - p1 * p1 - p2 * p2).max(0.0).sqrt();
    let nh = add3(add3(scale3(t1, p1), scale3(t2, p2)), scale3(vh, nz));
    normalize_or([ax * nh[0], ay * nh[1], nh[2].max(0.0)], [0.0, 0.0, 1.0])
}

/// Height-correlated Smith GGX `G2(v, l) / G1(v)` weight in `(0.0, 1.0]`.
#[inline]
fn smith_g2_over_g1(v_local: [f64; 3], l_local: [f64; 3], ax: f64, ay: f64) -> f64 {
    let lambda = |w: [f64; 3]| -> f64 {
        let wz = w[2].max(1e-7);
        let rx = (ax * w[0]) / wz;
        let ry = (ay * w[1]) / wz;
        0.5 * ((1.0 + rx * rx + ry * ry).sqrt() - 1.0)
    };
    let lv = lambda(v_local);
    let ll = lambda(l_local);
    ((1.0 + lv) / (1.0 + lv + ll)).clamp(0.0, 1.0)
}

/// Samples a GGX VNDF specular reflection direction in world space and returns `(l_world, g2_over_g1, v_dot_h)`.
fn sample_ggx_vndf_reflection(
    n: [f64; 3],
    v: [f64; 3],
    ax: f64,
    ay: f64,
    u1: f64,
    u2: f64,
) -> Option<([f64; 3], f64, f64)> {
    let (t_u, t_v) = orthonormal_basis(n);
    let v_local = [dot3(v, t_u), dot3(v, t_v), dot3(v, n)];
    if v_local[2] <= 1e-7 {
        return None;
    }
    let h_local = sample_ggx_vndf_half(v_local, ax, ay, u1, u2);
    let v_dot_h = dot3(v_local, h_local);
    if v_dot_h <= 1e-7 {
        return None;
    }
    let l_local = sub3(scale3(h_local, 2.0 * v_dot_h), v_local);
    if l_local[2] <= 1e-7 {
        return None;
    }
    let g2_g1 = smith_g2_over_g1(v_local, l_local, ax, ay);
    let l_world = normalize_or(
        add3(
            add3(scale3(t_u, l_local[0]), scale3(t_v, l_local[1])),
            scale3(n, l_local[2]),
        ),
        n,
    );
    Some((l_world, g2_g1, v_dot_h.clamp(0.0, 1.0)))
}

/// Samples a cosine-weighted hemisphere direction around unit `normal`.
#[inline]
fn sample_cosine_hemisphere(normal: [f64; 3], u1: f64, u2: f64) -> [f64; 3] {
    let r = u1.clamp(0.0, 1.0).sqrt();
    let phi = TWO_PI_F64 * u2;
    let x = r * phi.cos();
    let y = r * phi.sin();
    let z = (1.0 - r * r).max(0.0).sqrt();
    let (t_u, t_v) = orthonormal_basis(normal);
    normalize_or(
        add3(add3(scale3(t_u, x), scale3(t_v, y)), scale3(normal, z)),
        normal,
    )
}

fn eval_environment(
    env: HdriEnvironment,
    mode: PathTraceEnv,
    dir: [f64; 3],
    rotation_rad: f32,
) -> [f64; 3] {
    match mode {
        PathTraceEnv::UniformWhite(intensity) => {
            let v = if intensity.is_finite() && intensity > 0.0 {
                f64::from(intensity)
            } else {
                0.0
            };
            [v, v, v]
        }
        PathTraceEnv::SceneHdri => {
            let rot = if rotation_rad.is_finite() {
                f64::from(rotation_rad)
            } else {
                0.0
            };
            let (s, c) = rot.sin_cos();
            let rx = dir[0] * c - dir[1] * s;
            let ry = dir[0] * s + dir[1] * c;
            let rz = dir[2];
            let rad = sample_hdri_specular(env, [rx as f32, ry as f32, rz as f32], 0.04);
            [f64::from(rad[0]), f64::from(rad[1]), f64::from(rad[2])]
        }
    }
}

/// Pure-Rust deterministic SplitMix64 PRNG (`wasm32`-safe, zero dependencies).
#[derive(Debug, Clone, Copy)]
struct Rng {
    state: u64,
}

impl Rng {
    #[inline]
    fn from_pixel_sample(x: u32, y: u32, sample: u32) -> Self {
        let seed = u64::from(x).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ u64::from(y).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ u64::from(sample).wrapping_mul(0x94D0_49BB_1331_11EB)
            ^ 0xD1B5_4A32_D192_ED03;
        Self {
            state: splitmix64(seed),
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        splitmix64(self.state)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use cadr::brep::{BrepModel, FaceId, TessellatedMesh, TessellationLod};
    use calibr_model::BodyId;

    use super::*;
    use crate::pbr::fresnel_schlick;

    fn make_uv_sphere_mesh(
        center: [f64; 3],
        radius: f64,
        stacks: usize,
        slices: usize,
        face_id: FaceId,
    ) -> TessellatedMesh {
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        for i in 0..=stacks {
            let v = (i as f64) / (stacks as f64);
            let phi = v * std::f64::consts::PI;
            let sin_p = phi.sin();
            let cos_p = phi.cos();
            for j in 0..=slices {
                let u = (j as f64) / (slices as f64);
                let theta = u * TWO_PI_F64;
                let nx = sin_p * theta.cos();
                let ny = sin_p * theta.sin();
                let nz = cos_p;
                normals.push([nx, ny, nz]);
                positions.push([
                    center[0] + radius * nx,
                    center[1] + radius * ny,
                    center[2] + radius * nz,
                ]);
            }
        }

        let stride = slices + 1;
        let mut triangles = Vec::new();
        let mut face_normals = Vec::new();
        let mut triangle_faces = Vec::new();
        for i in 0..stacks {
            for j in 0..slices {
                let a = i * stride + j;
                let b = (i + 1) * stride + j;
                let c = (i + 1) * stride + j + 1;
                let d = i * stride + j + 1;
                if i > 0 {
                    triangles.push([a, b, d]);
                    face_normals.push([normals[a], normals[b], normals[d]]);
                    triangle_faces.push(face_id);
                }
                if i + 1 < stacks {
                    triangles.push([b, c, d]);
                    face_normals.push([normals[b], normals[c], normals[d]]);
                    triangle_faces.push(face_id);
                }
            }
        }

        TessellatedMesh {
            welded_positions: positions,
            welded_triangles: triangles,
            face_normals,
            triangle_faces,
            edges: Vec::new(),
            vertices: BTreeMap::new(),
        }
    }

    fn dummy_face_id() -> Result<FaceId, ViewError> {
        let mut model = BrepModel::new();
        let b = model.make_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])?;
        let mesh = model.tessellate_solid(b, TessellationLod::Drag)?;
        mesh.triangle_faces
            .first()
            .copied()
            .ok_or(ViewError::EmptyScene)
    }

    #[test]
    fn white_furnace_energy_conservation_diffuse_and_smooth_mirror() -> Result<(), ViewError> {
        let fid = dummy_face_id()?;

        // 1. Diffuse albedo-1.0 white sphere inside uniform unit white furnace.
        let mut diffuse_scene = CadScene::new();
        let diffuse_mat = DisplayMaterial {
            base_rgb: [1.0, 1.0, 1.0],
            metallic: 0.0,
            roughness: 1.0,
            opacity: 1.0,
            ior: 1.5,
            transmission: 0.0,
            clearcoat: 0.0,
            clearcoat_roughness: 0.1,
            anisotropy: 0.0,
        };
        diffuse_scene.add_mesh(
            BodyId(1),
            "DiffuseWhiteSphere",
            make_uv_sphere_mesh([0.0, 0.0, 0.0], 10.0, 20, 32, fid),
            diffuse_mat,
            false,
        )?;
        diffuse_scene.camera.eye = [0.0, -35.0, 0.0];
        diffuse_scene.camera.target = [0.0, 0.0, 0.0];
        diffuse_scene.camera.up = [0.0, 0.0, 1.0];
        diffuse_scene.camera.f_stop = 0.0;

        let bvh_diff = SceneBvh::build(&diffuse_scene);
        let cfg = PathTraceConfig {
            width: 16,
            height: 16,
            max_bounces: 6,
            samples_per_pass: 64,
            exposure: 1.0,
            clamp_radiance: 0.0,
            enable_ground_plane: false,
            hdri_rotation_rad: 0.0,
            environment: PathTraceEnv::UniformWhite(1.0),
        };
        let mut tracer = ProgressivePathTracer::new(cfg.width, cfg.height)?;
        assert!(tracer.trace_pass(&diffuse_scene, &bvh_diff, &cfg, None)?);
        assert_eq!(tracer.samples_accumulated(), 64);

        let linear = tracer.resolved_linear_rgb();
        let mut center_sum = [0.0_f64; 3];
        let mut center_cnt = 0usize;
        for y in 6..10 {
            for x in 6..10 {
                let px = linear[y * 16 + x];
                for c in 0..3 {
                    assert!(
                        px[c] <= 1.05,
                        "diffuse white furnace exceeded 1.05 at ({x},{y}) chan={c}: {}",
                        px[c]
                    );
                    center_sum[c] += f64::from(px[c]);
                }
                center_cnt += 1;
            }
        }
        for (c, &s) in center_sum.iter().enumerate() {
            let mean = s / (center_cnt as f64);
            assert!(
                (0.85..=1.05).contains(&mean),
                "diffuse white furnace mean out of [0.85, 1.05] for chan={c}: {mean}"
            );
        }

        // 2. Smooth metallic mirror sphere (metallic = 1.0, roughness = 0.05) inside uniform white furnace.
        let mut mirror_scene = CadScene::new();
        let mirror_mat = DisplayMaterial {
            base_rgb: [1.0, 1.0, 1.0],
            metallic: 1.0,
            roughness: 0.05,
            opacity: 1.0,
            ior: 1.5,
            transmission: 0.0,
            clearcoat: 0.0,
            clearcoat_roughness: 0.1,
            anisotropy: 0.0,
        };
        mirror_scene.add_mesh(
            BodyId(2),
            "MirrorSphere",
            make_uv_sphere_mesh([0.0, 0.0, 0.0], 10.0, 20, 32, fid),
            mirror_mat,
            false,
        )?;
        mirror_scene.camera.eye = [0.0, -35.0, 0.0];
        mirror_scene.camera.target = [0.0, 0.0, 0.0];
        mirror_scene.camera.up = [0.0, 0.0, 1.0];
        mirror_scene.camera.f_stop = 0.0;

        let bvh_mirror = SceneBvh::build(&mirror_scene);
        tracer.reset();
        assert_eq!(tracer.samples_accumulated(), 0);
        assert!(tracer.trace_pass(&mirror_scene, &bvh_mirror, &cfg, None)?);

        let linear_m = tracer.resolved_linear_rgb();
        for y in 6..10 {
            for x in 6..10 {
                let px = linear_m[y * 16 + x];
                for (c, &val) in px.iter().enumerate() {
                    assert!(
                        (0.85..=1.05).contains(&val),
                        "smooth mirror white furnace out of [0.85, 1.05] at ({x},{y}) chan={c}: {val}"
                    );
                }
            }
        }

        // Verify resolve_rgba8 produces valid opaque RGBA8 output.
        let rgba = tracer.resolve_rgba8(1.0);
        assert_eq!(rgba.len(), 16 * 16 * 4);
        assert!(rgba.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
        Ok(())
    }

    #[test]
    fn fresnel_reflectance_parity_at_normal_and_grazing_incidence() {
        let f0 = dielectric_f0(1.5);
        assert!(
            (f0 - 0.04).abs() < 1e-5,
            "expected dielectric_f0(1.5) == 0.04, got {f0}"
        );

        let normal_inc = fresnel_schlick(1.0, [f0; 3]);
        for &val in &normal_inc {
            assert!(
                (val - 0.04).abs() < 1e-5,
                "expected normal-incidence Fresnel 0.04, got {val}"
            );
        }

        let grazing = fresnel_schlick(0.0, [f0; 3]);
        let near_grazing = fresnel_schlick(1e-4, [f0; 3]);
        for c in 0..3 {
            assert!((grazing[c] - 1.0).abs() < 1e-5);
            assert!(near_grazing[c] > 0.999);
        }
    }

    #[test]
    fn g1_smooth_normal_cylinder_highlight_continuity() -> Result<(), ViewError> {
        let mut model = BrepModel::new();
        let cyl = model.make_cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0, 20.0)?;

        let mut scene = CadScene::new();
        scene.add_solid(
            BodyId(1),
            "SmoothCylinder",
            &model,
            cyl,
            TessellationLod::Fine,
            DisplayMaterial::aluminum(),
        )?;
        let bvh = SceneBvh::build(&scene);

        // Sweep 17 horizontal rays across y in [-4.0, 4.0] spanning multiple adjacent facets.
        let mut prev_n: Option<[f64; 3]> = None;
        for step in 0..=16 {
            let y = -4.0 + 0.5 * (step as f64);
            let hit = bvh
                .closest_hit([25.0, y, 10.0], [-1.0, 0.0, 0.0], 1e-4, 100.0)
                .ok_or(ViewError::EmptyScene)?;
            assert!(hit.front_face);
            assert!(
                hit.shading_normal[2].abs() < 1e-4,
                "expected cylinder shading_normal perpendicular to Z axis, got {:?}",
                hit.shading_normal
            );
            let radial = normalize_or([hit.point[0], hit.point[1], 0.0], [1.0, 0.0, 0.0]);
            let err = norm3(sub3(hit.shading_normal, radial));
            assert!(
                err < 1e-3,
                "shading_normal {:?} deviated from analytical radial {:?} by {err}",
                hit.shading_normal,
                radial
            );

            if let Some(pn) = prev_n {
                let delta = norm3(sub3(hit.shading_normal, pn));
                // Adjacent 0.5 mm steps on R=10 cylinder change angle by ~0.05 rad; no flat-facet jumps.
                assert!(
                    delta > 0.03 && delta < 0.08,
                    "expected smooth non-zero normal progression, got delta={delta}"
                );
            }
            prev_n = Some(hit.shading_normal);
        }
        Ok(())
    }

    #[test]
    fn trace_pass_exits_immediately_when_cancelled() -> Result<(), ViewError> {
        let mut model = BrepModel::new();
        let box_s = model.make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
        let mut scene = CadScene::new();
        scene.add_solid(
            BodyId(1),
            "Box",
            &model,
            box_s,
            TessellationLod::Drag,
            DisplayMaterial::car_paint_red(),
        )?;
        let bvh = SceneBvh::build(&scene);
        let cfg = PathTraceConfig {
            width: 32,
            height: 24,
            ..PathTraceConfig::default()
        };
        let mut tracer = ProgressivePathTracer::new(cfg.width, cfg.height)?;
        let cancel = AtomicBool::new(true);

        let completed = tracer.trace_pass(&scene, &bvh, &cfg, Some(&cancel))?;
        assert!(!completed);
        assert_eq!(tracer.samples_accumulated(), 0);
        Ok(())
    }
}
