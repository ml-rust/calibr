//! Render configuration, output frame types, and software framebuffer primitives.

use std::io::BufWriter;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::error::ViewError;
use crate::pbr::PbrBsdfParams;
use crate::scene::{CadScene, SceneBody};
use crate::section::SectionPlane;
use crate::theme::{ThemePalette, linear_to_srgb_chan, srgb_to_linear};

#[inline]
const fn default_dpi_scale() -> f32 {
    1.0
}

/// Offscreen rasterization configuration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RenderConfig {
    /// Output image width in pixels (`> 0`).
    pub width: u32,
    /// Output image height in pixels (`> 0`).
    pub height: u32,
    /// Uniform SSAA factor (`1..=4`, e.g., `2` for 2x2 supersampling).
    pub supersample: u8,
    /// Explicit UI/HUD DPI scale factor (`1.0` default; `0.0` falls back to viewport size heuristic).
    #[serde(default = "default_dpi_scale")]
    pub dpi_scale: f32,
}

impl Default for RenderConfig {
    #[inline]
    fn default() -> Self {
        Self {
            width: 640,
            height: 480,
            supersample: 1,
            dpi_scale: 1.0,
        }
    }
}

impl RenderConfig {
    /// Validates viewport dimensions and supersample factor.
    pub fn validate(&self) -> Result<(), ViewError> {
        if self.width == 0 || self.height == 0 || self.supersample == 0 || self.supersample > 4 {
            return Err(ViewError::InvalidViewport(self.width, self.height));
        }
        Ok(())
    }

    /// Returns the effective UI scale factor for drawing sheets and 2D HUD overlays.
    ///
    /// Respects any positive finite `dpi_scale` (clamped to `[0.5, 4.0]`). When `dpi_scale` is
    /// `0.0` (or non-positive / non-finite), falls back to `2.0` for high-resolution viewports
    /// (`width >= 1400 || height >= 1000`) and `1.0` otherwise.
    #[inline]
    #[must_use]
    pub fn effective_dpi_scale(&self) -> f32 {
        if self.dpi_scale.is_finite() && self.dpi_scale > 0.0 {
            self.dpi_scale.clamp(0.5, 4.0)
        } else if self.width >= 1400 || self.height >= 1000 {
            2.0
        } else {
            1.0
        }
    }
}

/// Rendered RGBA8 viewport image buffer with PNG export and structural similarity (SSIM) metrics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedFrame {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Tightly packed row-major RGBA8 pixel data (`len == 4 * width * height`).
    pub rgba: Vec<u8>,
}

impl RenderedFrame {
    /// Encodes the RGBA8 pixel buffer as a standard 8-bit RGBA PNG byte vector.
    pub fn encode_png(&self) -> Result<Vec<u8>, ViewError> {
        if self.width == 0 || self.height == 0 {
            return Err(ViewError::InvalidViewport(self.width, self.height));
        }
        let expected = (self.width as usize)
            .saturating_mul(self.height as usize)
            .saturating_mul(4);
        if self.rgba.len() != expected {
            return Err(ViewError::PngEncode(format!(
                "RGBA buffer length {} does not match {}x{}x4",
                self.rgba.len(),
                self.width,
                self.height
            )));
        }

        let mut out = Vec::with_capacity(expected / 2 + 128);
        {
            let writer_buf = BufWriter::new(&mut out);
            let mut encoder = png::Encoder::new(writer_buf, self.width, self.height);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder
                .write_header()
                .map_err(|e| ViewError::PngEncode(e.to_string()))?;
            writer
                .write_image_data(&self.rgba)
                .map_err(|e| ViewError::PngEncode(e.to_string()))?;
            writer
                .finish()
                .map_err(|e| ViewError::PngEncode(e.to_string()))?;
        }
        Ok(out)
    }

    /// Computes luminance Structural Similarity Index (`SSIM` in `[0.0, 1.0]`) against `other`.
    ///
    /// Returns `1.0` when frames are pixel-identical and `0.0` when dimensions mismatch.
    pub fn ssim(&self, other: &Self) -> f64 {
        if self.width != other.width
            || self.height != other.height
            || self.rgba.len() != other.rgba.len()
            || self.width == 0
            || self.height == 0
        {
            return 0.0;
        }
        if self.rgba == other.rgba {
            return 1.0;
        }

        let w = self.width as usize;
        let h = self.height as usize;
        let lum_a = rgba_to_luminance(&self.rgba);
        let lum_b = rgba_to_luminance(&other.rgba);

        let win = 8usize.min(w).min(h).max(1);
        let step = (win / 2).max(1);
        let c1 = (0.01_f64).powi(2);
        let c2 = (0.03_f64).powi(2);

        let mut sum_ssim = 0.0_f64;
        let mut count = 0usize;

        let mut y0 = 0usize;
        while y0 + win <= h {
            let mut x0 = 0usize;
            while x0 + win <= w {
                let n = (win * win) as f64;
                let mut mu_a = 0.0_f64;
                let mut mu_b = 0.0_f64;
                for dy in 0..win {
                    let row = (y0 + dy) * w + x0;
                    for dx in 0..win {
                        mu_a += lum_a[row + dx];
                        mu_b += lum_b[row + dx];
                    }
                }
                mu_a /= n;
                mu_b /= n;

                let mut var_a = 0.0_f64;
                let mut var_b = 0.0_f64;
                let mut cov = 0.0_f64;
                for dy in 0..win {
                    let row = (y0 + dy) * w + x0;
                    for dx in 0..win {
                        let da = lum_a[row + dx] - mu_a;
                        let db = lum_b[row + dx] - mu_b;
                        var_a += da * da;
                        var_b += db * db;
                        cov += da * db;
                    }
                }
                var_a /= n;
                var_b /= n;
                cov /= n;

                let num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2);
                let den = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2);
                sum_ssim += if den > 0.0 { num / den } else { 1.0 };
                count += 1;
                x0 += step;
            }
            y0 += step;
        }

        if count == 0 {
            1.0
        } else {
            (sum_ssim / (count as f64)).clamp(0.0, 1.0)
        }
    }
}

pub(super) fn rgba_to_luminance(rgba: &[u8]) -> Vec<f64> {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .map(|&[r, g, b, _]| {
            (0.2126 * f64::from(r) + 0.7152 * f64::from(g) + 0.0722 * f64::from(b)) / 255.0
        })
        .collect()
}

pub(super) fn clamp_inclusive_pixel_bounds(
    min_f: f32,
    max_f: f32,
    limit: usize,
) -> Option<(usize, usize)> {
    if limit == 0 || !min_f.is_finite() || !max_f.is_finite() {
        return None;
    }
    let max_limit = (limit - 1) as isize;
    let lo_i = min_f.floor() as isize;
    let hi_i = max_f.ceil() as isize;
    if hi_i < 0 || lo_i > max_limit || lo_i > hi_i {
        return None;
    }
    let lo = lo_i.clamp(0, max_limit) as usize;
    let hi = hi_i.clamp(0, max_limit) as usize;
    (lo <= hi).then_some((lo, hi))
}

/// Returns the cached 4097-entry linear-to-sRGB8 lookup table (max error < 0.5 ULP).
#[inline]
pub(super) fn linear_to_srgb_lut() -> &'static [u8; 4097] {
    static LUT: OnceLock<[u8; 4097]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0_u8; 4097];
        for (i, slot) in table.iter_mut().enumerate() {
            let lin = (i as f32) / 4096.0;
            *slot = (linear_to_srgb_chan(lin) * 255.0 + 0.5) as u8;
        }
        table
    })
}

/// Converts a linear-light channel in `[0.0, 1.0]` to sRGB8 using `lut`.
#[inline]
pub(super) fn linear_to_srgb_u8_with_lut(lut: &[u8; 4097], c: f32) -> u8 {
    if c.is_nan() || c <= 0.0 {
        return 0;
    }
    if c >= 1.0 {
        return 255;
    }
    let idx = (c * 4096.0 + 0.5) as usize;
    lut[idx.min(4096)]
}

/// Converts a single linear-light channel in `[0.0, 1.0]` to sRGB8 via a 4097-entry LUT.
#[cfg(test)]
#[inline]
pub(super) fn linear_to_srgb_u8(c: f32) -> u8 {
    linear_to_srgb_u8_with_lut(linear_to_srgb_lut(), c)
}

#[derive(Debug, Clone, Default)]
pub(super) struct FrameBuffer {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) sw: usize,
    pub(super) sh: usize,
    pub(super) ss: f32,
    pub(super) ss_usize: usize,
    pub(super) color: Vec<[f32; 4]>,
    pub(super) depth: Vec<f32>,
}

impl FrameBuffer {
    #[cfg(test)]
    pub(super) fn new(width: u32, height: u32, supersample: u8, palette: &ThemePalette) -> Self {
        let mut fb = Self::default();
        fb.reset_for_palette(width, height, supersample, palette);
        fb
    }

    fn reset_dims(&mut self, w: u32, h: u32, supersample: u32) -> usize {
        let ss_u32 = supersample.max(1);
        let ss_usize = ss_u32 as usize;
        let sw = (w as usize).saturating_mul(ss_usize);
        let sh = (h as usize).saturating_mul(ss_usize);
        let total = sw.saturating_mul(sh);
        self.width = w;
        self.height = h;
        self.sw = sw;
        self.sh = sh;
        self.ss = ss_u32 as f32;
        self.ss_usize = ss_usize;
        self.depth.clear();
        self.depth.resize(total, f32::INFINITY);
        total
    }

    pub(super) fn reset_for(&mut self, w: u32, h: u32, supersample: u32, clear_color: [f32; 4]) {
        let total = self.reset_dims(w, h, supersample);
        self.color.clear();
        self.color.resize(total, clear_color);
    }

    pub(super) fn reset_for_palette(
        &mut self,
        w: u32,
        h: u32,
        supersample: u8,
        palette: &ThemePalette,
    ) {
        let total = self.reset_dims(w, h, u32::from(supersample));
        if self.color.len() < total {
            self.color.resize(total, [0.0_f32; 4]);
        } else {
            self.color.truncate(total);
        }
        let top_lin = srgb_to_linear([palette.bg_top[0], palette.bg_top[1], palette.bg_top[2]]);
        let bot_lin = srgb_to_linear([
            palette.bg_bottom[0],
            palette.bg_bottom[1],
            palette.bg_bottom[2],
        ]);
        let sw = self.sw;
        let sh = self.sh;
        for y in 0..sh {
            let t = if sh > 1 {
                (y as f32) / ((sh - 1) as f32)
            } else {
                0.0
            };
            let row_col = [
                top_lin[0] + t * (bot_lin[0] - top_lin[0]),
                top_lin[1] + t * (bot_lin[1] - top_lin[1]),
                top_lin[2] + t * (bot_lin[2] - top_lin[2]),
                1.0,
            ];
            let row_start = y * sw;
            self.color[row_start..row_start + sw].fill(row_col);
        }
    }

    #[inline]
    pub(super) fn blend_pixel(&mut self, x: usize, y: usize, src_lin: [f32; 3], alpha: f32) {
        let a = alpha.clamp(0.0, 1.0);
        if a <= 0.0 || x >= self.sw || y >= self.sh {
            return;
        }
        let idx = y * self.sw + x;
        let dst = self.color[idx];
        let inv = 1.0 - a;
        self.color[idx] = [
            src_lin[0] * a + dst[0] * inv,
            src_lin[1] * a + dst[1] * inv,
            src_lin[2] * a + dst[2] * inv,
            1.0,
        ];
    }

    #[inline]
    pub(super) fn write_opaque_pixel(&mut self, x: usize, y: usize, z: f32, col_lin: [f32; 3]) {
        if x >= self.sw || y >= self.sh {
            return;
        }
        let idx = y * self.sw + x;
        self.depth[idx] = z;
        self.color[idx] = [col_lin[0], col_lin[1], col_lin[2], 1.0];
    }

    pub(super) fn draw_aa_line(&mut self, line: AaLineArgs) {
        let col_lin = srgb_to_linear([line.color[0], line.color[1], line.color[2]]);
        self.draw_aa_line_linear(LinearAaLineArgs {
            a: line.a,
            b: line.b,
            za: line.za,
            zb: line.zb,
            color_lin: col_lin,
            alpha: line.color[3],
            width: line.width,
            dashed: line.dashed,
            dash_offset_px: line.dash_offset_px,
            depth_bias: line.depth_bias,
            depth_mode: line.depth_mode,
            rim: None,
        });
    }

    pub(super) fn draw_aa_line_linear(&mut self, line: LinearAaLineArgs) {
        let x0 = line.a[0];
        let y0 = line.a[1];
        let x1 = line.b[0];
        let y1 = line.b[1];
        let half_w = (0.5 * line.width * self.ss).max(0.5);
        let rim_half_w = line
            .rim
            .map_or(0.0, |(_, _, rim_w)| (0.5 * rim_w * self.ss).max(0.5));
        let max_half_w = half_w.max(rim_half_w);
        let pad = max_half_w + 1.5;

        let Some((min_x, max_x)) =
            clamp_inclusive_pixel_bounds(x0.min(x1) - pad, x0.max(x1) + pad, self.sw)
        else {
            return;
        };
        let Some((min_y, max_y)) =
            clamp_inclusive_pixel_bounds(y0.min(y1) - pad, y0.max(y1) + pad, self.sh)
        else {
            return;
        };

        let dx = x1 - x0;
        let dy = y1 - y0;
        let len_sq = dx * dx + dy * dy;
        let seg_len = if line.dashed { len_sq.sqrt() } else { 0.0 };
        let col_lin = line.color_lin;
        let base_alpha = line.alpha.clamp(0.0, 1.0);
        let max_reach = max_half_w + 0.65;
        let max_reach_sq = max_reach * max_reach;
        let period_ss = 8.0 * self.ss;
        let on_ss = 4.0 * self.ss;
        let dash_base_ss = line.dash_offset_px * self.ss;
        let inv_len_sq = if len_sq > 1e-8 { 1.0 / len_sq } else { 0.0 };

        for py in min_y..=max_y {
            let fy = (py as f32) + 0.5;
            let row = py * self.sw;
            for px in min_x..=max_x {
                let fx = (px as f32) + 0.5;
                let t = if inv_len_sq > 0.0 {
                    (((fx - x0) * dx + (fy - y0) * dy) * inv_len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                if line.dashed {
                    let dist_ss = dash_base_ss + t * seg_len;
                    if dist_ss.rem_euclid(period_ss) >= on_ss {
                        continue;
                    }
                }
                let cx = x0 + t * dx;
                let cy = y0 + t * dy;
                let rx = fx - cx;
                let ry = fy - cy;
                let dist_sq = rx * rx + ry * ry;
                if dist_sq >= max_reach_sq {
                    continue;
                }
                let dist = dist_sq.sqrt();
                let cov = (half_w + 0.65 - dist).clamp(0.0, 1.0);
                let cov_rim = if line.rim.is_some() {
                    (rim_half_w + 0.65 - dist).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                if cov <= 0.0 && cov_rim <= 0.0 {
                    continue;
                }
                let idx = row + px;
                if let (Some(za), Some(zb)) = (line.za, line.zb) {
                    let z = za + t * (zb - za) - line.depth_bias;
                    match line.depth_mode {
                        DepthTestMode::None => {}
                        DepthTestMode::VisibleOnly => {
                            if z > self.depth[idx] {
                                continue;
                            }
                        }
                        DepthTestMode::OccludedOnly => {
                            if !self.depth[idx].is_finite() || z <= self.depth[idx] {
                                continue;
                            }
                        }
                    }
                }
                let a_core = (base_alpha * cov).clamp(0.0, 1.0);
                if let Some((rim_lin, rim_alpha, _)) = line.rim {
                    if a_core >= 1.0 {
                        self.color[idx] = [col_lin[0], col_lin[1], col_lin[2], 1.0];
                    } else {
                        let a_rim = (rim_alpha.clamp(0.0, 1.0) * cov_rim).clamp(0.0, 1.0);
                        let mut dst = self.color[idx];
                        if a_rim > 0.0 {
                            let inv_r = 1.0 - a_rim;
                            dst = [
                                rim_lin[0] * a_rim + dst[0] * inv_r,
                                rim_lin[1] * a_rim + dst[1] * inv_r,
                                rim_lin[2] * a_rim + dst[2] * inv_r,
                                1.0,
                            ];
                        }
                        if a_core > 0.0 {
                            let inv_c = 1.0 - a_core;
                            dst = [
                                col_lin[0] * a_core + dst[0] * inv_c,
                                col_lin[1] * a_core + dst[1] * inv_c,
                                col_lin[2] * a_core + dst[2] * inv_c,
                                1.0,
                            ];
                        }
                        self.color[idx] = dst;
                    }
                } else if a_core > 0.0 {
                    let dst = self.color[idx];
                    let inv = 1.0 - a_core;
                    self.color[idx] = [
                        col_lin[0] * a_core + dst[0] * inv,
                        col_lin[1] * a_core + dst[1] * inv,
                        col_lin[2] * a_core + dst[2] * inv,
                        1.0,
                    ];
                }
            }
        }
    }

    pub(super) fn downsample_into(&self, out: &mut Vec<u8>) {
        let ss = self.ss_usize.max(1);
        let w = self.width as usize;
        let h = self.height as usize;
        let needed = w.saturating_mul(h).saturating_mul(4);
        out.clear();
        out.resize(needed, 255);
        let lut = linear_to_srgb_lut();
        if ss == 1 {
            let pixel_count = w.saturating_mul(h).min(self.color.len());
            for (dst, &px) in out
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(self.color[..pixel_count].iter())
            {
                dst[0] = linear_to_srgb_u8_with_lut(lut, px[0]);
                dst[1] = linear_to_srgb_u8_with_lut(lut, px[1]);
                dst[2] = linear_to_srgb_u8_with_lut(lut, px[2]);
            }
            return;
        }
        let inv_area = 1.0 / ((ss * ss) as f32);
        for y in 0..h {
            let row_out = y * w * 4;
            for x in 0..w {
                let mut acc = [0.0_f32; 3];
                for sy in 0..ss {
                    let row = (y * ss + sy) * self.sw + x * ss;
                    for sx in 0..ss {
                        let px = self.color[row + sx];
                        acc[0] += px[0];
                        acc[1] += px[1];
                        acc[2] += px[2];
                    }
                }
                let base = row_out + x * 4;
                out[base] = linear_to_srgb_u8_with_lut(lut, acc[0] * inv_area);
                out[base + 1] = linear_to_srgb_u8_with_lut(lut, acc[1] * inv_area);
                out[base + 2] = linear_to_srgb_u8_with_lut(lut, acc[2] * inv_area);
            }
        }
    }

    #[cfg(test)]
    pub(super) fn downsample(&self, width: u32, height: u32) -> RenderedFrame {
        let mut rgba = Vec::new();
        self.downsample_into(&mut rgba);
        RenderedFrame {
            width,
            height,
            rgba,
        }
    }
}

/// Reusable scratch buffers for allocation-free repeated CPU viewport rasterization.
#[derive(Debug, Clone, Default)]
pub struct CpuRasterScratch {
    pub(super) fb: FrameBuffer,
    pub(super) active_planes: Vec<SectionPlane>,
    pub(super) all_cap_segments: Vec<(usize, [f64; 3], [f64; 3])>,
    pub(super) other_planes: Vec<SectionPlane>,
    pub(super) near_tris: Vec<NearClippedTri>,
    pub(super) clip_poly: Vec<ClipVert>,
    pub(super) clip_out: Vec<ClipVert>,
    pub(super) tri_curv: Vec<f32>,
    pub(super) segs_2d: Vec<([f64; 2], [f64; 2])>,
}

impl CpuRasterScratch {
    /// Creates an empty [`CpuRasterScratch`] ready to reuse buffers across frames.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ClipVert {
    pub(super) p: [f64; 3],
    pub(super) n: [f64; 3],
    pub(super) s: f32,
    pub(super) clip: [f64; 4],
}

#[derive(Debug, Clone, Copy)]
pub(super) struct NearClippedTri {
    pub(super) p: [[f64; 3]; 3],
    pub(super) n: [[f64; 3]; 3],
    pub(super) s: [f32; 3],
    pub(super) clip: [[f64; 4]; 3],
}

#[derive(Clone, Copy)]
pub(super) enum DepthTestMode {
    None,
    VisibleOnly,
    OccludedOnly,
}

#[derive(Clone, Copy)]
pub(super) struct AaLineArgs {
    pub(super) a: [f32; 2],
    pub(super) b: [f32; 2],
    pub(super) za: Option<f32>,
    pub(super) zb: Option<f32>,
    pub(super) color: [f32; 4],
    pub(super) width: f32,
    pub(super) dashed: bool,
    pub(super) dash_offset_px: f32,
    pub(super) depth_bias: f32,
    pub(super) depth_mode: DepthTestMode,
}

#[derive(Clone, Copy)]
pub(super) struct LinearAaLineArgs {
    pub(super) a: [f32; 2],
    pub(super) b: [f32; 2],
    pub(super) za: Option<f32>,
    pub(super) zb: Option<f32>,
    pub(super) color_lin: [f32; 3],
    pub(super) alpha: f32,
    pub(super) width: f32,
    pub(super) dashed: bool,
    pub(super) dash_offset_px: f32,
    pub(super) depth_bias: f32,
    pub(super) depth_mode: DepthTestMode,
    pub(super) rim: Option<([f32; 3], f32, f32)>,
}

#[derive(Clone, Copy)]
pub(super) struct EdgeDrawOpts {
    pub(super) color: [f32; 4],
    pub(super) width: f32,
    pub(super) dashed: bool,
    pub(super) dash_offset_px: f32,
    pub(super) depth_bias: f32,
    pub(super) depth_mode: DepthTestMode,
}

#[derive(Clone, Copy)]
pub(super) struct LinearEdgeDrawOpts {
    pub(super) color_lin: [f32; 3],
    pub(super) alpha: f32,
    pub(super) width: f32,
    pub(super) dashed: bool,
    pub(super) dash_offset_px: f32,
    pub(super) depth_bias: f32,
    pub(super) depth_mode: DepthTestMode,
    pub(super) rim: Option<([f32; 3], f32, f32)>,
}

pub(super) struct ShadeContext<'a> {
    pub(super) scene: &'a CadScene,
    pub(super) body: &'a SceneBody,
    pub(super) vp: [[f64; 4]; 4],
    pub(super) eye: [f64; 3],
    pub(super) cam_forward: [f64; 3],
    pub(super) key_dir: [f64; 3],
    pub(super) fill_dir: [f64; 3],
    pub(super) rim_dir: [f64; 3],
    pub(super) pull_dir: [f64; 3],
    pub(super) zebra_axis: [f64; 3],
    pub(super) hidden_line_lin: [f32; 3],
    pub(super) select_lin: [f32; 3],
    pub(super) hover_lin: [f32; 3],
    pub(super) albedo_lin: [f32; 3],
    pub(super) diffuse_tint_lin: [f32; 3],
    pub(super) f0_matte: [f32; 3],
    pub(super) amb_base: f32,
    pub(super) spec_pow_broad: f32,
    pub(super) spec_pow_tight: f32,
    pub(super) spec_weight_broad: f32,
    pub(super) spec_weight_tight: f32,
    pub(super) diff_tint_lin: Option<[f32; 3]>,
    pub(super) diff_highlight_lin: Option<[f32; 3]>,
    pub(super) draft_core_lin: [f32; 3],
    pub(super) draft_cavity_lin: [f32; 3],
    pub(super) draft_marginal_lin: [f32; 3],
    pub(super) pbr_params: PbrBsdfParams,
}
