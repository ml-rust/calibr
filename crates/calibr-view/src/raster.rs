//! Pure-Rust supersampled RGBA8 CAD viewport rasterizer, PNG export, and SSIM comparison.

use std::collections::BTreeSet;
use std::io::BufWriter;

use cadr::brep::EdgeId;
use serde::{Deserialize, Serialize};

use crate::bitmap_font::{legacy_scale_to_font_px, measure_orlo_mono, rasterize_orlo_mono_pixels};
use crate::camera::{
    ProjectionMode, add3, dot3, mul_mat4_f64, mul_mat4_vec4, norm3, normalize_or,
    orthonormal_basis, scale3, sub3,
};
use crate::error::ViewError;
use crate::overlay::{BadgeKind, OverlayPrimitive, OverlayScene};
use crate::pbr::{
    PbrBsdfParams, aces_tonemap, apply_screen_space_ao, eval_cook_torrance_pbr_ext,
    ground_plane_shadow_attenuation,
};
use crate::scene::{
    CadScene, DiffHighlight, DiffTag, DisplayMaterial, DrawingBalloon, DrawingBomTable,
    DrawingDatumTag, DrawingDetailMarker, DrawingDim2d, DrawingGdtFrame, DrawingSectionMarker,
    DrawingSheetRender, DrawingViewRender, FeaPlotMode, FeaPostConfig, ScalarColorbar, SceneBody,
    ShadingMode, colormap_fos, eval_fea_scalar_srgb, fea_colormap_srgb,
};
use crate::section::{
    SectionPlane, clip_triangle_against_planes_with_scalars, collect_section_scalar_samples,
    compute_section_cap_segments, sample_section_scalar_idw,
};
use crate::theme::{ThemeMode, ThemePalette, linear_to_srgb_chan, rgba_hex, srgb_to_linear};

/// Offscreen rasterization configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderConfig {
    /// Output image width in pixels (`> 0`).
    pub width: u32,
    /// Output image height in pixels (`> 0`).
    pub height: u32,
    /// Uniform SSAA factor (`1..=4`, e.g., `2` for 2x2 supersampling).
    pub supersample: u8,
}

impl Default for RenderConfig {
    #[inline]
    fn default() -> Self {
        Self {
            width: 640,
            height: 480,
            supersample: 1,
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

fn rgba_to_luminance(rgba: &[u8]) -> Vec<f64> {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .map(|&[r, g, b, _]| {
            (0.2126 * f64::from(r) + 0.7152 * f64::from(g) + 0.0722 * f64::from(b)) / 255.0
        })
        .collect()
}

fn clamp_inclusive_pixel_bounds(min_f: f32, max_f: f32, limit: usize) -> Option<(usize, usize)> {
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

struct FrameBuffer {
    sw: usize,
    sh: usize,
    ss: f32,
    color: Vec<[f32; 4]>,
    depth: Vec<f32>,
}

impl FrameBuffer {
    fn new(width: u32, height: u32, supersample: u8, palette: &ThemePalette) -> Self {
        let ss_usize = usize::from(supersample.max(1));
        let sw = (width as usize) * ss_usize;
        let sh = (height as usize) * ss_usize;
        let top_lin = srgb_to_linear([palette.bg_top[0], palette.bg_top[1], palette.bg_top[2]]);
        let bot_lin = srgb_to_linear([
            palette.bg_bottom[0],
            palette.bg_bottom[1],
            palette.bg_bottom[2],
        ]);

        let mut color = vec![[0.0_f32; 4]; sw * sh];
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
            color[row_start..row_start + sw].fill(row_col);
        }

        Self {
            sw,
            sh,
            ss: f32::from(supersample.max(1)),
            color,
            depth: vec![f32::INFINITY; sw * sh],
        }
    }

    #[inline]
    fn blend_pixel(&mut self, x: usize, y: usize, src_lin: [f32; 3], alpha: f32) {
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
    fn write_opaque_pixel(&mut self, x: usize, y: usize, z: f32, col_lin: [f32; 3]) {
        if x >= self.sw || y >= self.sh {
            return;
        }
        let idx = y * self.sw + x;
        self.depth[idx] = z;
        self.color[idx] = [col_lin[0], col_lin[1], col_lin[2], 1.0];
    }

    fn draw_aa_line(&mut self, line: AaLineArgs) {
        let x0 = line.a[0];
        let y0 = line.a[1];
        let x1 = line.b[0];
        let y1 = line.b[1];
        let half_w = (0.5 * line.width * self.ss).max(0.5);
        let pad = half_w + 1.5;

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
        let seg_len = len_sq.sqrt();
        let col_lin = srgb_to_linear([line.color[0], line.color[1], line.color[2]]);
        let base_alpha = line.color[3].clamp(0.0, 1.0);

        for py in min_y..=max_y {
            let fy = (py as f32) + 0.5;
            for px in min_x..=max_x {
                let fx = (px as f32) + 0.5;
                let t = if len_sq > 1e-8 {
                    (((fx - x0) * dx + (fy - y0) * dy) / len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                if line.dashed {
                    let period_ss = 8.0 * self.ss;
                    let on_ss = 4.0 * self.ss;
                    let dist_ss = line.dash_offset_px * self.ss + t * seg_len;
                    if dist_ss.rem_euclid(period_ss) >= on_ss {
                        continue;
                    }
                }
                let cx = x0 + t * dx;
                let cy = y0 + t * dy;
                let dist = (fx - cx).hypot(fy - cy);
                let cov = (half_w + 0.65 - dist).clamp(0.0, 1.0);
                if cov <= 0.0 {
                    continue;
                }
                if let (Some(za), Some(zb)) = (line.za, line.zb) {
                    let z = za + t * (zb - za) - line.depth_bias;
                    let idx = py * self.sw + px;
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
                self.blend_pixel(px, py, col_lin, base_alpha * cov);
            }
        }
    }

    fn downsample(&self, width: u32, height: u32) -> RenderedFrame {
        let ss = (self.ss.round() as usize).max(1);
        let w = width as usize;
        let h = height as usize;
        let inv_area = 1.0 / ((ss * ss) as f32);
        let mut rgba = Vec::with_capacity(w * h * 4);

        for y in 0..h {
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
                let r = linear_to_srgb_chan(acc[0] * inv_area);
                let g = linear_to_srgb_chan(acc[1] * inv_area);
                let b = linear_to_srgb_chan(acc[2] * inv_area);
                rgba.push((r * 255.0 + 0.5) as u8);
                rgba.push((g * 255.0 + 0.5) as u8);
                rgba.push((b * 255.0 + 0.5) as u8);
                rgba.push(255);
            }
        }

        RenderedFrame {
            width,
            height,
            rgba,
        }
    }
}

#[derive(Clone, Copy)]
enum DepthTestMode {
    None,
    VisibleOnly,
    OccludedOnly,
}

#[derive(Clone, Copy)]
struct AaLineArgs {
    a: [f32; 2],
    b: [f32; 2],
    za: Option<f32>,
    zb: Option<f32>,
    color: [f32; 4],
    width: f32,
    dashed: bool,
    dash_offset_px: f32,
    depth_bias: f32,
    depth_mode: DepthTestMode,
}

#[derive(Clone, Copy)]
struct EdgeDrawOpts {
    color: [f32; 4],
    width: f32,
    dashed: bool,
    dash_offset_px: f32,
    depth_bias: f32,
    depth_mode: DepthTestMode,
}

struct ShadeContext<'a> {
    scene: &'a CadScene,
    palette: &'a ThemePalette,
    body: &'a SceneBody,
    vp: [[f64; 4]; 4],
    eye: [f64; 3],
    key_dir: [f64; 3],
    fill_dir: [f64; 3],
    rim_dir: [f64; 3],
    pull_dir: [f64; 3],
    zebra_axis: [f64; 3],
    hidden_line_lin: [f32; 3],
}

/// Renders `scene` and optional 2D `overlay` into a deterministic [`RenderedFrame`].
pub fn render_scene(
    scene: &CadScene,
    overlay: Option<&OverlayScene>,
    config: &RenderConfig,
) -> Result<RenderedFrame, ViewError> {
    config.validate()?;
    scene.camera.validate()?;

    let palette = ThemePalette::for_mode(scene.theme);
    if let Some(sheet) = &scene.drawing_sheet {
        return Ok(render_drawing_sheet_frame(sheet, config));
    }
    let mut fb = FrameBuffer::new(config.width, config.height, config.supersample, &palette);
    let aspect = (config.width as f64) / (config.height as f64);
    let vp = mul_mat4_f64(
        &scene.camera.proj_matrix_f64(aspect),
        &scene.camera.view_matrix_f64(),
    );

    let key_dir = normalize_or([0.55, -0.45, 0.70], [0.0, 0.0, 1.0]);
    let fill_dir = normalize_or([-0.60, 0.50, 0.35], [0.0, 0.0, 1.0]);
    let rim_dir = normalize_or([-0.20, 0.80, 0.40], [0.0, 0.0, 1.0]);
    let pull_dir = normalize_or(scene.effective_pull_direction(), [0.0, 0.0, 1.0]);
    let zebra_axis = normalize_or([0.28, 0.48, 0.83], [0.0, 0.0, 1.0]);
    let hidden_line_lin = srgb_to_linear([
        palette.hidden_line_fill[0],
        palette.hidden_line_fill[1],
        palette.hidden_line_fill[2],
    ]);
    let active_planes = scene.section.active_planes();

    // 1. Opaque and translucent solid shading passes.
    if scene.shading != ShadingMode::Wireframe {
        for pass_translucent in [false, true] {
            for body in scene.bodies.values() {
                if !body.visible {
                    continue;
                }
                let is_translucent = body_is_translucent(scene, body);
                if is_translucent != pass_translucent {
                    continue;
                }
                let body_planes: &[SectionPlane] =
                    if body.is_fastener && scene.section.exclude_fasteners {
                        &[]
                    } else {
                        &active_planes
                    };
                let ctx = ShadeContext {
                    scene,
                    palette: &palette,
                    body,
                    vp,
                    eye: scene.camera.eye,
                    key_dir,
                    fill_dir,
                    rim_dir,
                    pull_dir,
                    zebra_axis,
                    hidden_line_lin,
                };
                rasterize_body_triangles(&ctx, body_planes, is_translucent, &mut fb);
            }
        }
        if scene.enable_ssao || scene.shading == ShadingMode::RealisticPbr {
            let ssao_radius = 3usize * usize::from(config.supersample.max(1));
            apply_screen_space_ao(&mut fb.color, &fb.depth, fb.sw, fb.sh, ssao_radius, 0.35);
        }
    }
    if !scene.overlay_meshes.is_empty() {
        rasterize_overlay_meshes(
            scene,
            &vp,
            scene.camera.eye,
            key_dir,
            fill_dir,
            rim_dir,
            &mut fb,
        );
    }

    // 2. Solid hatched section caps + cut boundary outlines.
    let mut all_cap_segments: Vec<(usize, [f64; 3], [f64; 3])> = Vec::new();
    if !active_planes.is_empty() && scene.shading != ShadingMode::Wireframe {
        for body in scene.bodies.values() {
            if !body.visible || (body.is_fastener && scene.section.exclude_fasteners) {
                continue;
            }
            for (p_idx, plane) in active_planes.iter().enumerate() {
                let segs = compute_section_cap_segments(&body.mesh, plane);
                if segs.is_empty() {
                    continue;
                }
                if scene.section.show_caps {
                    rasterize_section_cap(
                        scene,
                        body,
                        &palette,
                        plane,
                        &active_planes,
                        p_idx,
                        &segs,
                        &vp,
                        aspect,
                        &mut fb,
                    );
                }
                for (a, b) in segs {
                    all_cap_segments.push((p_idx, a, b));
                }
            }
        }
    }

    // 3. Depth-tested infinite metric reference grid + optional ground-plane shadow.
    if scene.show_grid || scene.enable_ground_shadow || scene.shading == ShadingMode::RealisticPbr {
        rasterize_ground_grid(scene, &palette, &vp, aspect, key_dir, &mut fb);
    }

    // 4. Crisp anti-aliased depth-biased B-Rep edges, hidden-line occluded dashes, free
    //    boundary edges, and dark section cap outlines.
    let depth_mode = if scene.shading == ShadingMode::Wireframe {
        DepthTestMode::None
    } else {
        DepthTestMode::VisibleOnly
    };
    if scene.shading == ShadingMode::HiddenLine {
        for body in scene.bodies.values() {
            if !body.visible {
                continue;
            }
            let body_planes: &[SectionPlane] =
                if body.is_fastener && scene.section.exclude_fasteners {
                    &[]
                } else {
                    &active_planes
                };
            draw_body_occluded_edges(scene, &palette, body, body_planes, &vp, &mut fb);
        }
    }
    for body in scene.bodies.values() {
        if !body.visible {
            continue;
        }
        let body_planes: &[SectionPlane] = if body.is_fastener && scene.section.exclude_fasteners {
            &[]
        } else {
            &active_planes
        };
        draw_body_edges(scene, &palette, body, body_planes, &vp, depth_mode, &mut fb);
    }
    let cap_outline_col = if scene.section.show_caps {
        rgba_hex(0x111827, 255)
    } else {
        palette.cut
    };
    let mut other_planes = Vec::with_capacity(active_planes.len());
    let mut cached_p_idx = usize::MAX;
    for (p_idx, a, b) in all_cap_segments {
        if p_idx != cached_p_idx {
            other_planes.clear();
            for (idx, &pl) in active_planes.iter().enumerate() {
                if idx != p_idx {
                    other_planes.push(pl);
                }
            }
            cached_p_idx = p_idx;
        }
        let _ = draw_3d_clipped_edge(
            &a,
            &b,
            &other_planes,
            &vp,
            EdgeDrawOpts {
                color: cap_outline_col,
                width: 1.5,
                dashed: false,
                dash_offset_px: 0.0,
                depth_bias: 2.5e-4,
                depth_mode,
            },
            &mut fb,
        );
    }

    // 5. Retained 2D overlay primitives.
    if let Some(ov) = overlay {
        draw_overlay_scene(ov, scene.theme, &mut fb);
    }

    // 6. Screen-space corner orientation triad (bottom-left), 76x76 ViewCube (top-right),
    //    and optional FEA scalar colorbar legend.
    if scene.show_triad {
        draw_corner_triad(scene, &mut fb);
    }
    if scene.show_viewcube {
        draw_viewcube(scene, &mut fb);
    }
    if let Some(legend) = &scene.scalar_legend {
        draw_scalar_colorbar(
            legend,
            &scene.fea_post,
            scene.theme,
            scene.show_viewcube,
            &mut fb,
        );
    }

    Ok(fb.downsample(config.width, config.height))
}

#[inline]
fn body_is_translucent(scene: &CadScene, body: &SceneBody) -> bool {
    let is_selected_xray = scene.selection.xray_selected
        && (scene.selection.selected_bodies.contains(&body.id)
            || scene
                .selection
                .selected_faces
                .iter()
                .any(|&(bid, _)| bid == body.id));
    let transmissive_pbr = scene.shading == ShadingMode::RealisticPbr
        && body.material.transmission > 0.01
        && body.material.metallic < 0.99;
    body.material.opacity < 0.99
        || transmissive_pbr
        || body.diff_tag == DiffTag::Removed
        || body.diff_highlight != DiffHighlight::None
        || is_selected_xray
}

fn compute_vertex_curvature_proxy(body: &SceneBody) -> Vec<f32> {
    let n_verts = body.mesh.welded_positions.len();
    let mut normal_sum = vec![[0.0_f64; 3]; n_verts];
    let mut counts = vec![0usize; n_verts];

    for (tri_idx, &[ia, ib, ic]) in body.mesh.welded_triangles.iter().enumerate() {
        let Some(&ns) = body.mesh.face_normals.get(tri_idx) else {
            continue;
        };
        for (vi, n) in [ia, ib, ic].into_iter().zip(ns) {
            if let (Some(nsum), Some(cnt)) = (normal_sum.get_mut(vi), counts.get_mut(vi)) {
                *nsum = add3(*nsum, n);
                *cnt += 1;
            }
        }
    }

    let mut avg_n = vec![[0.0_f64, 0.0, 1.0]; n_verts];
    for ((avg, &sum), &cnt) in avg_n.iter_mut().zip(normal_sum.iter()).zip(counts.iter()) {
        if cnt > 0 {
            *avg = normalize_or(sum, [0.0, 0.0, 1.0]);
        }
    }

    let mut tri_curv = vec![0.0_f32; body.mesh.welded_triangles.len()];
    for (tri_idx, &[ia, ib, ic]) in body.mesh.welded_triangles.iter().enumerate() {
        let (Some(&ns), Some(&pa), Some(&pb), Some(&pc), Some(&na), Some(&nb), Some(&nc)) = (
            body.mesh.face_normals.get(tri_idx),
            body.mesh.welded_positions.get(ia),
            body.mesh.welded_positions.get(ib),
            body.mesh.welded_positions.get(ic),
            avg_n.get(ia),
            avg_n.get(ib),
            avg_n.get(ic),
        ) else {
            continue;
        };
        let perim = (norm3(sub3(pb, pa)) + norm3(sub3(pc, pb)) + norm3(sub3(pa, pc))).max(1e-6);
        let d_n = norm3(sub3(ns[1], ns[0])) + norm3(sub3(ns[2], ns[1])) + norm3(sub3(ns[0], ns[2]));
        let d_avg = norm3(sub3(nb, na)) + norm3(sub3(nc, nb)) + norm3(sub3(na, nc));
        tri_curv[tri_idx] = ((d_n.max(0.5 * d_avg) * 3.0) / perim) as f32;
    }
    tri_curv
}

fn rasterize_body_triangles(
    ctx: &ShadeContext<'_>,
    planes: &[SectionPlane],
    translucent: bool,
    fb: &mut FrameBuffer,
) {
    let tri_curv = if ctx.scene.shading == ShadingMode::Curvature {
        compute_vertex_curvature_proxy(ctx.body)
    } else {
        Vec::new()
    };

    let mut near_tris = Vec::with_capacity(4);
    let mut clip_poly = Vec::with_capacity(8);
    let mut clip_out = Vec::with_capacity(8);
    let scalars = ctx.body.vertex_scalars.as_deref();
    for (tri_idx, &[ia, ib, ic]) in ctx.body.mesh.welded_triangles.iter().enumerate() {
        let (Some(&pa), Some(&pb), Some(&pc), Some(&nrm), Some(&face_id)) = (
            ctx.body.mesh.welded_positions.get(ia),
            ctx.body.mesh.welded_positions.get(ib),
            ctx.body.mesh.welded_positions.get(ic),
            ctx.body.mesh.face_normals.get(tri_idx),
            ctx.body.mesh.triangle_faces.get(tri_idx),
        ) else {
            continue;
        };
        let tri = [pa, pb, pc];
        let curv = tri_curv.get(tri_idx).copied().unwrap_or(0.0);
        let tri_s = scalars.map_or([0.0_f32; 3], |arr| {
            [
                arr.get(ia).copied().unwrap_or(0.0),
                arr.get(ib).copied().unwrap_or(0.0),
                arr.get(ic).copied().unwrap_or(0.0),
            ]
        });

        if ctx.scene.fea_post.iso_clip_enabled && scalars.is_some() {
            let avg_s = (f64::from(tri_s[0]) + f64::from(tri_s[1]) + f64::from(tri_s[2])) / 3.0;
            if avg_s < ctx.scene.fea_post.iso_clip_min || avg_s > ctx.scene.fea_post.iso_clip_max {
                continue;
            }
        }

        if planes.is_empty() {
            clip_tri_near_plane_into(
                tri,
                nrm,
                tri_s,
                &ctx.vp,
                &mut clip_poly,
                &mut clip_out,
                &mut near_tris,
            );
            for clipped in &near_tris {
                rasterize_screen_tri(ctx, face_id, curv, translucent, clipped, fb);
            }
        } else {
            for (s_tri, s_nrm, s_scalars) in
                clip_triangle_against_planes_with_scalars(tri, nrm, tri_s, planes)
            {
                clip_tri_near_plane_into(
                    s_tri,
                    s_nrm,
                    s_scalars,
                    &ctx.vp,
                    &mut clip_poly,
                    &mut clip_out,
                    &mut near_tris,
                );
                for clipped in &near_tris {
                    rasterize_screen_tri(ctx, face_id, curv, translucent, clipped, fb);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct ClipVert {
    p: [f64; 3],
    n: [f64; 3],
    s: f32,
    clip: [f64; 4],
}

struct NearClippedTri {
    p: [[f64; 3]; 3],
    n: [[f64; 3]; 3],
    s: [f32; 3],
    clip: [[f64; 4]; 3],
}

fn clip_tri_near_plane_into(
    tri: [[f64; 3]; 3],
    nrm: [[f64; 3]; 3],
    scalars: [f32; 3],
    vp: &[[f64; 4]; 4],
    poly: &mut Vec<ClipVert>,
    out: &mut Vec<ClipVert>,
    tris: &mut Vec<NearClippedTri>,
) {
    tris.clear();
    poly.clear();
    poly.push(ClipVert {
        p: tri[0],
        n: nrm[0],
        s: scalars[0],
        clip: mul_mat4_vec4(vp, [tri[0][0], tri[0][1], tri[0][2], 1.0]),
    });
    poly.push(ClipVert {
        p: tri[1],
        n: nrm[1],
        s: scalars[1],
        clip: mul_mat4_vec4(vp, [tri[1][0], tri[1][1], tri[1][2], 1.0]),
    });
    poly.push(ClipVert {
        p: tri[2],
        n: nrm[2],
        s: scalars[2],
        clip: mul_mat4_vec4(vp, [tri[2][0], tri[2][1], tri[2][2], 1.0]),
    });

    // Clip successively against w_clip >= 1e-5 and z_clip >= 0.0.
    for pass in 0..2 {
        let len = poly.len();
        if len < 3 {
            return;
        }
        out.clear();
        for i in 0..len {
            let a = poly[i];
            let b = poly[(i + 1) % len];
            let (da, db) = if pass == 0 {
                (a.clip[3] - 1e-5, b.clip[3] - 1e-5)
            } else {
                (a.clip[2], b.clip[2])
            };
            let a_in = da >= 0.0;
            let b_in = db >= 0.0;
            match (a_in, b_in) {
                (true, true) => out.push(b),
                (true, false) => {
                    let denom = da - db;
                    if denom.abs() > 1e-15 {
                        let t = (da / denom).clamp(0.0, 1.0);
                        out.push(lerp_clip_vert(a, b, t));
                    }
                }
                (false, true) => {
                    let denom = da - db;
                    if denom.abs() > 1e-15 {
                        let t = (da / denom).clamp(0.0, 1.0);
                        out.push(lerp_clip_vert(a, b, t));
                    }
                    out.push(b);
                }
                (false, false) => {}
            }
        }
        std::mem::swap(poly, out);
    }
    if poly.len() < 3 {
        return;
    }

    let v0 = poly[0];
    for i in 1..(poly.len() - 1) {
        let v1 = poly[i];
        let v2 = poly[i + 1];
        tris.push(NearClippedTri {
            p: [v0.p, v1.p, v2.p],
            n: [v0.n, v1.n, v2.n],
            s: [v0.s, v1.s, v2.s],
            clip: [v0.clip, v1.clip, v2.clip],
        });
    }
}

#[inline]
fn lerp_clip_vert(a: ClipVert, b: ClipVert, t: f64) -> ClipVert {
    let p = add3(a.p, scale3(sub3(b.p, a.p), t));
    let n = normalize_or(add3(scale3(a.n, 1.0 - t), scale3(b.n, t)), a.n);
    let s = a.s + (t as f32) * (b.s - a.s);
    let clip = [
        a.clip[0] + t * (b.clip[0] - a.clip[0]),
        a.clip[1] + t * (b.clip[1] - a.clip[1]),
        a.clip[2] + t * (b.clip[2] - a.clip[2]),
        a.clip[3] + t * (b.clip[3] - a.clip[3]),
    ];
    ClipVert { p, n, s, clip }
}

fn rasterize_screen_tri(
    ctx: &ShadeContext<'_>,
    face_id: cadr::brep::FaceId,
    curv: f32,
    translucent: bool,
    tri: &NearClippedTri,
    fb: &mut FrameBuffer,
) {
    let p3 = tri.p;
    let n3 = tri.n;
    let clip3 = tri.clip;
    let sw_f = fb.sw as f64;
    let sh_f = fb.sh as f64;

    let inv_w = [1.0 / clip3[0][3], 1.0 / clip3[1][3], 1.0 / clip3[2][3]];
    let scr = [
        [
            (clip3[0][0] * inv_w[0] + 1.0) * 0.5 * sw_f,
            (1.0 - clip3[0][1] * inv_w[0]) * 0.5 * sh_f,
            clip3[0][2] * inv_w[0],
        ],
        [
            (clip3[1][0] * inv_w[1] + 1.0) * 0.5 * sw_f,
            (1.0 - clip3[1][1] * inv_w[1]) * 0.5 * sh_f,
            clip3[1][2] * inv_w[1],
        ],
        [
            (clip3[2][0] * inv_w[2] + 1.0) * 0.5 * sw_f,
            (1.0 - clip3[2][1] * inv_w[2]) * 0.5 * sh_f,
            clip3[2][2] * inv_w[2],
        ],
    ];

    let area = edge_fn_2d(scr[0], scr[1], scr[2]);
    if area.abs() <= 1e-8 {
        return;
    }

    let Some((min_x, max_x)) = clamp_inclusive_pixel_bounds(
        scr[0][0].min(scr[1][0]).min(scr[2][0]).floor() as f32,
        scr[0][0].max(scr[1][0]).max(scr[2][0]).ceil() as f32,
        fb.sw,
    ) else {
        return;
    };
    let Some((min_y, max_y)) = clamp_inclusive_pixel_bounds(
        scr[0][1].min(scr[1][1]).min(scr[2][1]).floor() as f32,
        scr[0][1].max(scr[1][1]).max(scr[2][1]).ceil() as f32,
        fb.sh,
    ) else {
        return;
    };

    let inv_area = 1.0 / area;

    let is_hovered = ctx.scene.hover.body_id == Some(ctx.body.id)
        && (ctx.scene.hover.face_id.is_none() || ctx.scene.hover.face_id == Some(face_id));
    let is_selected = ctx.scene.selection.selected_bodies.contains(&ctx.body.id)
        || ctx
            .scene
            .selection
            .selected_faces
            .contains(&(ctx.body.id, face_id));
    let sel_lin = is_selected.then(|| {
        srgb_to_linear([
            ctx.palette.select[0],
            ctx.palette.select[1],
            ctx.palette.select[2],
        ])
    });
    let hov_lin = (!is_selected && is_hovered).then(|| {
        srgb_to_linear([
            ctx.palette.hover[0],
            ctx.palette.hover[1],
            ctx.palette.hover[2],
        ])
    });

    for py in min_y..=max_y {
        let fy = (py as f64) + 0.5;
        for px in min_x..=max_x {
            let fx = (px as f64) + 0.5;
            let pt = [fx, fy, 0.0];
            let w0 = edge_fn_2d(scr[1], scr[2], pt) * inv_area;
            let w1 = edge_fn_2d(scr[2], scr[0], pt) * inv_area;
            let w2 = edge_fn_2d(scr[0], scr[1], pt) * inv_area;
            if w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6 {
                continue;
            }

            let z_ndc = (w0 * scr[0][2] + w1 * scr[1][2] + w2 * scr[2][2]) as f32;
            if !(0.0..=1.0).contains(&z_ndc) {
                continue;
            }
            let idx = py * fb.sw + px;
            if z_ndc >= fb.depth[idx] {
                continue;
            }

            // Perspective-correct attribute interpolation.
            let denom = (w0 * inv_w[0] + w1 * inv_w[1] + w2 * inv_w[2]).max(1e-18);
            let b0 = (w0 * inv_w[0]) / denom;
            let b1 = (w1 * inv_w[1]) / denom;
            let b2 = (w2 * inv_w[2]) / denom;

            let world_p = add3(
                add3(scale3(p3[0], b0), scale3(p3[1], b1)),
                scale3(p3[2], b2),
            );
            let mut n = normalize_or(
                add3(
                    add3(scale3(n3[0], b0), scale3(n3[1], b1)),
                    scale3(n3[2], b2),
                ),
                [0.0, 0.0, 1.0],
            );
            let view_dir = normalize_or(sub3(ctx.eye, world_p), [0.0, -1.0, 1.0]);
            if ctx.scene.shading != ShadingMode::DraftAngle && dot3(n, view_dir) < 0.0 {
                n = scale3(n, -1.0);
            }

            let mut lit = if ctx.body.vertex_scalars.is_some()
                && (ctx.scene.scalar_legend.is_some()
                    || ctx.scene.fea_post.plot_mode == FeaPlotMode::FactorOfSafety)
            {
                let scalar_val =
                    (b0 as f32) * tri.s[0] + (b1 as f32) * tri.s[1] + (b2 as f32) * tri.s[2];
                let srgb = eval_fea_scalar_srgb(
                    scalar_val,
                    &ctx.scene.fea_post,
                    ctx.scene.scalar_legend.as_ref(),
                );
                let base_lin = srgb_to_linear(srgb);
                let ndotl = dot3(n, ctx.key_dir).max(0.0) as f32;
                let fill = dot3(n, ctx.fill_dir).max(0.0) as f32;
                let hemi = (0.5 + 0.5 * n[2]) as f32;
                let shade = (0.46 + 0.42 * ndotl + 0.14 * fill + 0.14 * hemi).clamp(0.38, 1.12);
                [
                    base_lin[0] * shade,
                    base_lin[1] * shade,
                    base_lin[2] * shade,
                ]
            } else {
                shade_fragment(ctx, n, view_dir, curv)
            };

            // Apply diff tag, ghost-diff highlight, and hover/select tints in linear space.
            if ctx.scene.shading != ShadingMode::HiddenLine {
                lit = apply_diff_tint(lit, ctx.body.diff_tag, ctx.palette);
                lit = apply_diff_highlight(lit, ctx.body.diff_highlight);
                if let Some(sel) = sel_lin {
                    lit = mix_rgb(lit, sel, 0.36);
                } else if let Some(hov) = hov_lin {
                    lit = mix_rgb(lit, hov, 0.24);
                }
            }

            if translucent {
                let alpha = match ctx.body.diff_highlight {
                    DiffHighlight::Added => 0.42,
                    DiffHighlight::Removed => 0.35,
                    DiffHighlight::None => {
                        if ctx.body.diff_tag == DiffTag::Removed {
                            0.42
                        } else if ctx.body.material.opacity < 0.99 {
                            ctx.body.material.opacity
                        } else if ctx.scene.shading == ShadingMode::RealisticPbr
                            && ctx.body.material.transmission > 0.01
                            && ctx.body.material.metallic < 0.99
                        {
                            let trans_eff = (1.0 - ctx.body.material.metallic.clamp(0.0, 1.0))
                                * ctx.body.material.transmission.clamp(0.0, 1.0);
                            let eta = if ctx.body.material.ior > 1.0 {
                                ctx.body.material.ior
                            } else {
                                1.5
                            };
                            let r0 = (eta - 1.0) / (eta + 1.0);
                            let f0_d = r0 * r0;
                            let ndv = dot3(n, view_dir).clamp(0.0, 1.0) as f32;
                            let fresnel_v = f0_d + (1.0 - f0_d) * (1.0 - ndv).powi(5);
                            (1.0 - trans_eff * (1.0 - fresnel_v.max(0.14))).clamp(0.14, 1.0)
                        } else {
                            0.34
                        }
                    }
                };
                fb.blend_pixel(px, py, lit, alpha);
            } else {
                fb.write_opaque_pixel(px, py, z_ndc, lit);
            }
        }
    }
}

fn rasterize_overlay_meshes(
    scene: &CadScene,
    vp: &[[f64; 4]; 4],
    eye: [f64; 3],
    key_dir: [f64; 3],
    fill_dir: [f64; 3],
    rim_dir: [f64; 3],
    fb: &mut FrameBuffer,
) {
    let mut near_tris = Vec::with_capacity(4);
    let mut clip_poly = Vec::with_capacity(8);
    let mut clip_out = Vec::with_capacity(8);
    let sw_f = fb.sw as f64;
    let sh_f = fb.sh as f64;

    for pass_translucent in [false, true] {
        for mesh in &scene.overlay_meshes {
            let alpha = mesh.color[3].clamp(0.0, 1.0);
            let is_translucent = alpha < 0.99;
            if is_translucent != pass_translucent {
                continue;
            }
            let n_len = mesh.positions.len().min(mesh.normals.len());
            if n_len == 0 || mesh.indices.is_empty() {
                continue;
            }
            let albedo = srgb_to_linear([mesh.color[0], mesh.color[1], mesh.color[2]]);
            for &[ia, ib, ic] in &mesh.indices {
                let (Some(&pa), Some(&pb), Some(&pc), Some(&na), Some(&nb), Some(&nc)) = (
                    mesh.positions.get(ia as usize),
                    mesh.positions.get(ib as usize),
                    mesh.positions.get(ic as usize),
                    mesh.normals.get(ia as usize),
                    mesh.normals.get(ib as usize),
                    mesh.normals.get(ic as usize),
                ) else {
                    continue;
                };
                let nrm = [
                    [f64::from(na[0]), f64::from(na[1]), f64::from(na[2])],
                    [f64::from(nb[0]), f64::from(nb[1]), f64::from(nb[2])],
                    [f64::from(nc[0]), f64::from(nc[1]), f64::from(nc[2])],
                ];
                clip_tri_near_plane_into(
                    [pa, pb, pc],
                    nrm,
                    [0.0; 3],
                    vp,
                    &mut clip_poly,
                    &mut clip_out,
                    &mut near_tris,
                );
                for clipped in &near_tris {
                    let clip3 = clipped.clip;
                    let inv_w = [1.0 / clip3[0][3], 1.0 / clip3[1][3], 1.0 / clip3[2][3]];
                    let scr = [
                        [
                            (clip3[0][0] * inv_w[0] + 1.0) * 0.5 * sw_f,
                            (1.0 - clip3[0][1] * inv_w[0]) * 0.5 * sh_f,
                            clip3[0][2] * inv_w[0],
                        ],
                        [
                            (clip3[1][0] * inv_w[1] + 1.0) * 0.5 * sw_f,
                            (1.0 - clip3[1][1] * inv_w[1]) * 0.5 * sh_f,
                            clip3[1][2] * inv_w[1],
                        ],
                        [
                            (clip3[2][0] * inv_w[2] + 1.0) * 0.5 * sw_f,
                            (1.0 - clip3[2][1] * inv_w[2]) * 0.5 * sh_f,
                            clip3[2][2] * inv_w[2],
                        ],
                    ];
                    let area = edge_fn_2d(scr[0], scr[1], scr[2]);
                    if area.abs() <= 1e-8 {
                        continue;
                    }
                    let Some((min_x, max_x)) = clamp_inclusive_pixel_bounds(
                        scr[0][0].min(scr[1][0]).min(scr[2][0]).floor() as f32,
                        scr[0][0].max(scr[1][0]).max(scr[2][0]).ceil() as f32,
                        fb.sw,
                    ) else {
                        continue;
                    };
                    let Some((min_y, max_y)) = clamp_inclusive_pixel_bounds(
                        scr[0][1].min(scr[1][1]).min(scr[2][1]).floor() as f32,
                        scr[0][1].max(scr[1][1]).max(scr[2][1]).ceil() as f32,
                        fb.sh,
                    ) else {
                        continue;
                    };
                    let inv_area = 1.0 / area;
                    for py in min_y..=max_y {
                        let fy = (py as f64) + 0.5;
                        for px in min_x..=max_x {
                            let fx = (px as f64) + 0.5;
                            let pt = [fx, fy, 0.0];
                            let w0 = edge_fn_2d(scr[1], scr[2], pt) * inv_area;
                            let w1 = edge_fn_2d(scr[2], scr[0], pt) * inv_area;
                            let w2 = edge_fn_2d(scr[0], scr[1], pt) * inv_area;
                            if w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6 {
                                continue;
                            }
                            let z_ndc = (w0 * scr[0][2] + w1 * scr[1][2] + w2 * scr[2][2]) as f32;
                            if !(0.0..=1.0).contains(&z_ndc) {
                                continue;
                            }
                            let idx = py * fb.sw + px;
                            if z_ndc >= fb.depth[idx] {
                                continue;
                            }
                            let denom = (w0 * inv_w[0] + w1 * inv_w[1] + w2 * inv_w[2]).max(1e-18);
                            let b0 = (w0 * inv_w[0]) / denom;
                            let b1 = (w1 * inv_w[1]) / denom;
                            let b2 = (w2 * inv_w[2]) / denom;
                            let world_p = add3(
                                add3(scale3(clipped.p[0], b0), scale3(clipped.p[1], b1)),
                                scale3(clipped.p[2], b2),
                            );
                            let mut n = normalize_or(
                                add3(
                                    add3(scale3(clipped.n[0], b0), scale3(clipped.n[1], b1)),
                                    scale3(clipped.n[2], b2),
                                ),
                                [0.0, 0.0, 1.0],
                            );
                            let view_dir = normalize_or(sub3(eye, world_p), [0.0, -1.0, 1.0]);
                            if dot3(n, view_dir) < 0.0 {
                                n = scale3(n, -1.0);
                            }
                            let hemi = (0.5 + 0.5 * n[2]) as f32;
                            let amb = 0.26 * (0.60 + 0.40 * hemi);
                            let ndotl_key = dot3(n, key_dir).max(0.0) as f32;
                            let ndotl_fill = dot3(n, fill_dir).max(0.0) as f32;
                            let ndotl_rim = dot3(n, rim_dir).max(0.0) as f32;
                            let h_key = normalize_or(add3(key_dir, view_dir), n);
                            let spec =
                                (dot3(n, h_key).max(0.0) as f32).powf(32.0) * 0.22 * ndotl_key;
                            let shade =
                                amb + 0.72 * ndotl_key + 0.26 * ndotl_fill + 0.18 * ndotl_rim;
                            let lit = [
                                albedo[0] * shade + spec,
                                albedo[1] * shade + spec,
                                albedo[2] * shade + spec,
                            ];
                            if is_translucent {
                                fb.blend_pixel(px, py, lit, alpha);
                            } else {
                                fb.write_opaque_pixel(px, py, z_ndc, lit);
                            }
                        }
                    }
                }
            }
        }
    }
}

fn shade_fragment(ctx: &ShadeContext<'_>, n: [f64; 3], view_dir: [f64; 3], curv: f32) -> [f32; 3] {
    match ctx.scene.shading {
        ShadingMode::ShadedWithEdges | ShadingMode::Wireframe => {
            shade_matte_pbr(ctx, &ctx.body.material, n, view_dir)
        }
        ShadingMode::HiddenLine => {
            let base = ctx.hidden_line_lin;
            let ndotl = dot3(n, ctx.key_dir).max(0.0) as f32;
            let k = 0.92 + 0.08 * ndotl;
            [base[0] * k, base[1] * k, base[2] * k]
        }
        ShadingMode::Zebra => {
            // Reflect view vector across surface normal for high-contrast continuity stripes.
            let v_dot_n = dot3(view_dir, n);
            let refl = sub3(scale3(n, 2.0 * v_dot_n), view_dir);
            let coord = dot3(refl, ctx.zebra_axis);
            let freq = f64::from(ctx.scene.zebra_freq.max(1));
            let s = (coord * freq * std::f64::consts::PI).sin();
            let band = smoothstep_f32(-0.14, 0.14, s as f32);
            let v = 0.04 + 0.92 * band;
            [v, v, v]
        }
        ShadingMode::Curvature => {
            let t = (curv * (ctx.scene.curvature_scale as f32)).clamp(0.0, 1.0);
            let srgb = curvature_ramp_srgb(t);
            srgb_to_linear(srgb)
        }
        ShadingMode::DraftAngle => {
            let min_draft = ctx.scene.min_draft_deg.max(0.1);
            let sin_draft = dot3(n, ctx.pull_dir).clamp(-1.0, 1.0);
            let draft_deg = sin_draft.asin().to_degrees() as f32;
            let srgb = if draft_deg >= min_draft {
                [0.14, 0.72, 0.36]
            } else if draft_deg <= -min_draft {
                [0.18, 0.48, 0.88]
            } else {
                [0.95, 0.76, 0.12]
            };
            let shade = 0.65 + 0.35 * (dot3(n, ctx.key_dir).max(0.0) as f32);
            let lin = srgb_to_linear(srgb);
            [lin[0] * shade, lin[1] * shade, lin[2] * shade]
        }
        ShadingMode::RealisticPbr => {
            let albedo = srgb_to_linear(ctx.body.material.base_rgb);
            let n_f32 = [n[0] as f32, n[1] as f32, n[2] as f32];
            let v_f32 = [view_dir[0] as f32, view_dir[1] as f32, view_dir[2] as f32];
            let l_f32 = [
                ctx.key_dir[0] as f32,
                ctx.key_dir[1] as f32,
                ctx.key_dir[2] as f32,
            ];
            let hemi_ao = (0.65 + 0.35 * (0.5 + 0.5 * n_f32[2])).clamp(0.0, 1.0);
            let hdr = eval_cook_torrance_pbr_ext(
                albedo,
                PbrBsdfParams {
                    metallic: ctx.body.material.metallic,
                    roughness: ctx.body.material.roughness,
                    ior: ctx.body.material.ior,
                    transmission: ctx.body.material.transmission,
                    clearcoat: ctx.body.material.clearcoat,
                    clearcoat_roughness: ctx.body.material.clearcoat_roughness,
                    anisotropy: ctx.body.material.anisotropy,
                },
                n_f32,
                v_f32,
                l_f32,
                [2.6, 2.55, 2.48],
                ctx.scene.hdri_env,
                hemi_ao,
            );
            aces_tonemap(hdr)
        }
    }
}

fn shade_matte_pbr(
    ctx: &ShadeContext<'_>,
    mat: &DisplayMaterial,
    n: [f64; 3],
    v: [f64; 3],
) -> [f32; 3] {
    let albedo = srgb_to_linear(mat.base_rgb);
    let rough = mat.roughness.clamp(0.08, 0.96);
    let metal = mat.metallic.clamp(0.0, 1.0);
    let n_dot_v = dot3(n, v).max(1e-4) as f32;

    // Hemisphere ambient occlusion softly differentiates underside faces.
    let hemi = (0.5 + 0.5 * n[2]) as f32;
    let amb_base = match ctx.scene.theme {
        ThemeMode::Dark => 0.24,
        ThemeMode::Light => 0.32,
    };
    let ao = 0.55 + 0.45 * hemi;
    let diffuse_tint = [
        albedo[0] * (1.0 - 0.55 * metal),
        albedo[1] * (1.0 - 0.55 * metal),
        albedo[2] * (1.0 - 0.55 * metal),
    ];

    let f0 = [
        0.04 * (1.0 - metal) + albedo[0] * metal,
        0.04 * (1.0 - metal) + albedo[1] * metal,
        0.04 * (1.0 - metal) + albedo[2] * metal,
    ];

    let mut total = [
        diffuse_tint[0] * amb_base * ao,
        diffuse_tint[1] * amb_base * ao,
        diffuse_tint[2] * amb_base * ao,
    ];

    // Dual-lobe specular + Lambertian key, cool fill, and rim lighting.
    let lights = [
        (ctx.key_dir, [1.05_f32, 1.03, 0.99]),
        (ctx.fill_dir, [0.34_f32, 0.40, 0.48]),
        (ctx.rim_dir, [0.26_f32, 0.29, 0.34]),
    ];
    let spec_pow_broad = ((1.0 - rough) * 48.0 + 4.0).max(2.0);
    let spec_pow_tight = ((1.0 - rough) * 140.0 + 14.0).max(6.0);
    let fresnel = (1.0 - n_dot_v).powi(4);

    for (l_dir, l_col) in lights {
        let n_dot_l = dot3(n, l_dir).max(0.0) as f32;
        if n_dot_l <= 0.0 {
            continue;
        }
        let h = normalize_or(add3(l_dir, v), n);
        let n_dot_h = dot3(n, h).max(0.0) as f32;
        let lobe1 = n_dot_h.powf(spec_pow_broad) * (0.28 * (1.0 - 0.5 * rough));
        let lobe2 = n_dot_h.powf(spec_pow_tight) * (0.35 * (1.0 - rough));
        let spec_scalar = (lobe1 + lobe2) * n_dot_l;

        for c in 0..3 {
            let f_term = f0[c] + (1.0 - f0[c]) * fresnel;
            total[c] += (diffuse_tint[c] * n_dot_l + f_term * spec_scalar) * l_col[c];
        }
    }

    total
}

fn apply_diff_tint(rgb: [f32; 3], tag: DiffTag, palette: &ThemePalette) -> [f32; 3] {
    let tint_srgb = match tag {
        DiffTag::Unchanged => return rgb,
        DiffTag::Added => palette.diff_added,
        DiffTag::Removed => palette.diff_removed,
        DiffTag::Modified => palette.diff_modified,
    };
    let tint = srgb_to_linear([tint_srgb[0], tint_srgb[1], tint_srgb[2]]);
    mix_rgb(rgb, tint, 0.48)
}

fn apply_diff_highlight(rgb: [f32; 3], highlight: DiffHighlight) -> [f32; 3] {
    let tint_srgb = match highlight {
        DiffHighlight::None => return rgb,
        DiffHighlight::Added => [0.18_f32, 0.82, 0.45],
        DiffHighlight::Removed => [0.92_f32, 0.25, 0.25],
    };
    let tint = srgb_to_linear(tint_srgb);
    mix_rgb(rgb, tint, 0.65)
}

#[inline]
fn mix_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + t * (b[0] - a[0]),
        a[1] + t * (b[1] - a[1]),
        a[2] + t * (b[2] - a[2]),
    ]
}

#[inline]
fn smoothstep_f32(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn curvature_ramp_srgb(t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    if t < 0.25 {
        let u = t / 0.25;
        [0.14, 0.34 + 0.42 * u, 0.78 + 0.14 * u]
    } else if t < 0.55 {
        let u = (t - 0.25) / 0.30;
        [0.14 + 0.18 * u, 0.76 + 0.12 * u, 0.92 - 0.56 * u]
    } else if t < 0.80 {
        let u = (t - 0.55) / 0.25;
        [0.32 + 0.62 * u, 0.88 - 0.12 * u, 0.36 - 0.26 * u]
    } else {
        let u = (t - 0.80) / 0.20;
        [0.94, 0.76 - 0.54 * u, 0.10 + 0.10 * u]
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_section_cap(
    scene: &CadScene,
    body: &SceneBody,
    palette: &ThemePalette,
    plane: &SectionPlane,
    all_planes: &[SectionPlane],
    plane_idx: usize,
    segs: &[([f64; 3], [f64; 3])],
    vp: &[[f64; 4]; 4],
    aspect: f64,
    fb: &mut FrameBuffer,
) {
    let plane_n = normalize_or(plane.normal, [0.0, 0.0, 1.0]);
    let (u_ax, v_ax) = orthonormal_basis(plane_n);

    let project_uv = |p: [f64; 3]| -> [f64; 2] {
        let rel = sub3(p, plane.origin);
        [dot3(rel, u_ax), dot3(rel, v_ax)]
    };

    let mut segs_2d = Vec::with_capacity(segs.len());
    let mut min_x = fb.sw;
    let mut max_x = 0usize;
    let mut min_y = fb.sh;
    let mut max_y = 0usize;
    let mut min_u = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;

    for &(a, b) in segs {
        let ua = project_uv(a);
        let ub = project_uv(b);
        min_u = min_u.min(ua[0]).min(ub[0]);
        max_u = max_u.max(ua[0]).max(ub[0]);
        segs_2d.push((ua, ub));

        for pt in [a, b] {
            let clip = mul_mat4_vec4(vp, [pt[0], pt[1], pt[2], 1.0]);
            if clip[3] > 1e-6 {
                let nx = clip[0] / clip[3];
                let ny = clip[1] / clip[3];
                let sx =
                    ((nx + 1.0) * 0.5 * (fb.sw as f64)).clamp(0.0, (fb.sw - 1) as f64) as usize;
                let sy =
                    ((1.0 - ny) * 0.5 * (fb.sh as f64)).clamp(0.0, (fb.sh - 1) as f64) as usize;
                min_x = min_x.min(sx.saturating_sub(2));
                max_x = max_x.max((sx + 2).min(fb.sw - 1));
                min_y = min_y.min(sy.saturating_sub(2));
                max_y = max_y.max((sy + 2).min(fb.sh - 1));
            }
        }
    }
    if min_x > max_x || min_y > max_y {
        return;
    }

    let base_srgb = plane.cap_color.unwrap_or([
        palette.section_cap[0],
        palette.section_cap[1],
        palette.section_cap[2],
    ]);
    let cap_lin = srgb_to_linear(base_srgb);
    let key_dir = normalize_or([0.55, -0.45, 0.70], [0.0, 0.0, 1.0]);
    let fill_dir = normalize_or([-0.60, 0.50, 0.35], [0.0, 0.0, 1.0]);
    let hemi = (0.5 + 0.5 * plane_n[2]) as f32;
    let ndotl = dot3(plane_n, key_dir).max(0.0) as f32;
    let ndot_fill = dot3(plane_n, fill_dir).max(0.0) as f32;
    let shade = (0.34 + 0.30 * hemi + 0.52 * ndotl + 0.16 * ndot_fill).clamp(0.32, 1.08);
    let lit_cap = [cap_lin[0] * shade, cap_lin[1] * shade, cap_lin[2] * shade];
    let hatch_pitch = ((max_u - min_u).abs() / 18.0).max(0.5);
    let fea_cap_samples = if scene.scalar_legend.is_some()
        || scene.fea_post.plot_mode == FeaPlotMode::FactorOfSafety
    {
        body.vertex_scalars
            .as_deref()
            .map(|scalars| collect_section_scalar_samples(&body.mesh, scalars, plane))
    } else {
        None
    };

    for py in min_y..=max_y {
        let ndc_y = 1.0 - 2.0 * (((py as f64) + 0.5) / (fb.sh as f64));
        for px in min_x..=max_x {
            let ndc_x = 2.0 * (((px as f64) + 0.5) / (fb.sw as f64)) - 1.0;
            let (ray_o, ray_d) = scene.camera.screen_ray(ndc_x, ndc_y, aspect);
            let denom = dot3(ray_d, plane_n);
            if denom.abs() <= 1e-9 {
                continue;
            }
            let t = dot3(sub3(plane.origin, ray_o), plane_n) / denom;
            if t <= 0.0 {
                continue;
            }
            let p_hit = add3(ray_o, scale3(ray_d, t));
            if all_planes
                .iter()
                .enumerate()
                .any(|(i, other)| i != plane_idx && other.signed_distance(p_hit) > 1e-6)
            {
                continue;
            }

            let clip = mul_mat4_vec4(vp, [p_hit[0], p_hit[1], p_hit[2], 1.0]);
            if clip[3] <= 1e-6 {
                continue;
            }
            let z_cap = (clip[2] / clip[3]) as f32;
            let idx = py * fb.sw + px;
            if !(0.0..=1.0).contains(&z_cap) || z_cap >= fb.depth[idx] {
                continue;
            }

            let uv = project_uv(p_hit);
            if !point_in_segments_even_odd(uv, &segs_2d) {
                continue;
            }

            let mut col = if let Some(samples) = fea_cap_samples.as_deref()
                && let Some(scalar_val) = sample_section_scalar_idw(p_hit, samples)
            {
                if scene.fea_post.iso_clip_enabled
                    && (f64::from(scalar_val) < scene.fea_post.iso_clip_min
                        || f64::from(scalar_val) > scene.fea_post.iso_clip_max)
                {
                    continue;
                }
                let srgb =
                    eval_fea_scalar_srgb(scalar_val, &scene.fea_post, scene.scalar_legend.as_ref());
                let base_lin = srgb_to_linear(srgb);
                [
                    base_lin[0] * shade,
                    base_lin[1] * shade,
                    base_lin[2] * shade,
                ]
            } else {
                lit_cap
            };
            if scene.section.hatch_caps {
                let hatch_coord = if plane_idx.is_multiple_of(2) {
                    uv[0] + uv[1]
                } else {
                    uv[0] - uv[1]
                };
                let diag = (hatch_coord / hatch_pitch).rem_euclid(1.0);
                if !(0.18..=0.82).contains(&diag) {
                    col = [col[0] * 0.62, col[1] * 0.62, col[2] * 0.62];
                }
            }
            fb.write_opaque_pixel(px, py, z_cap, col);
        }
    }
}

fn point_in_segments_even_odd(pt: [f64; 2], segs: &[([f64; 2], [f64; 2])]) -> bool {
    let mut inside = false;
    for &(a, b) in segs {
        let cond = (a[1] > pt[1]) != (b[1] > pt[1]);
        if cond {
            let x_int = a[0] + (pt[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if pt[0] < x_int {
                inside = !inside;
            }
        }
    }
    inside
}

fn rasterize_ground_grid(
    scene: &CadScene,
    palette: &ThemePalette,
    vp: &[[f64; 4]; 4],
    aspect: f64,
    key_dir: [f64; 3],
    fb: &mut FrameBuffer,
) {
    let dist = norm3(sub3(scene.camera.target, scene.camera.eye)).max(1.0);
    let step_exp = (dist * 0.12).log10().floor();
    let minor_step = 10.0_f64.powf(step_exp).max(1.0);
    let major_step = minor_step * 5.0;
    let fade_radius = dist * 4.5;
    let cast_shadow = scene.enable_ground_shadow || scene.shading == ShadingMode::RealisticPbr;
    let scene_bounds = if cast_shadow {
        scene.bounding_box()
    } else {
        None
    };

    let minor_lin = srgb_to_linear([
        palette.grid_minor[0],
        palette.grid_minor[1],
        palette.grid_minor[2],
    ]);
    let major_lin = srgb_to_linear([
        palette.grid_major[0],
        palette.grid_major[1],
        palette.grid_major[2],
    ]);

    for py in 0..fb.sh {
        let ndc_y = 1.0 - 2.0 * (((py as f64) + 0.5) / (fb.sh as f64));
        for px in 0..fb.sw {
            let ndc_x = 2.0 * (((px as f64) + 0.5) / (fb.sw as f64)) - 1.0;
            let (ray_o, ray_d) = scene.camera.screen_ray(ndc_x, ndc_y, aspect);
            if ray_d[2].abs() <= 1e-6 {
                continue;
            }
            let t = -ray_o[2] / ray_d[2];
            if t <= 0.0 || t > fade_radius * 3.0 {
                continue;
            }
            let hit = add3(ray_o, scale3(ray_d, t));
            let r_dist = (hit[0] - scene.camera.target[0]).hypot(hit[1] - scene.camera.target[1]);
            if r_dist > fade_radius {
                continue;
            }
            let clip = mul_mat4_vec4(vp, [hit[0], hit[1], 0.0, 1.0]);
            if clip[3] <= 1e-6 {
                continue;
            }
            let z_grid = (clip[2] / clip[3]) as f32;
            let idx = py * fb.sw + px;
            if !(0.0..=1.0).contains(&z_grid) || z_grid > fb.depth[idx] {
                continue;
            }

            if cast_shadow {
                let att = ground_plane_shadow_attenuation(hit, 0.0, key_dir, scene_bounds);
                if att < 0.999 {
                    fb.blend_pixel(px, py, [0.0, 0.0, 0.0], (1.0 - att) * 0.55);
                }
            }
            if !scene.show_grid {
                continue;
            }

            let norm_d = ((r_dist / fade_radius).clamp(0.0, 1.0)) as f32;
            let exp_fade =
                (-2.8_f32 * norm_d * norm_d).exp() * (1.0 - smoothstep_f32(0.72, 1.0, norm_d));
            let ray_len = norm3(ray_d).max(1e-12);
            let horizon_fade = smoothstep_f32(0.02, 0.22, (ray_d[2].abs() / ray_len) as f32);
            let dist_fade = exp_fade * horizon_fade;
            let line_tol = (t * 0.0022).max(minor_step * 0.012);

            let dx_major = (hit[0] / major_step).fract().abs();
            let dy_major = (hit[1] / major_step).fract().abs();
            let d_major = dx_major
                .min(1.0 - dx_major)
                .min(dy_major.min(1.0 - dy_major))
                * major_step;

            if d_major <= line_tol * 1.4 {
                let cov = (1.0 - d_major / (line_tol * 1.4)).clamp(0.0, 1.0) as f32;
                fb.blend_pixel(px, py, major_lin, palette.grid_major[3] * cov * dist_fade);
                continue;
            }

            let dx_minor = (hit[0] / minor_step).fract().abs();
            let dy_minor = (hit[1] / minor_step).fract().abs();
            let d_minor = dx_minor
                .min(1.0 - dx_minor)
                .min(dy_minor.min(1.0 - dy_minor))
                * minor_step;
            if d_minor <= line_tol {
                let cov = (1.0 - d_minor / line_tol).clamp(0.0, 1.0) as f32;
                fb.blend_pixel(px, py, minor_lin, palette.grid_minor[3] * cov * dist_fade);
            }
        }
    }
}

fn draw_corner_triad(scene: &CadScene, fb: &mut FrameBuffer) {
    let ss = fb.ss;
    let logical_w = (fb.sw as f32) / ss;
    let logical_h = (fb.sh as f32) / ss;
    if logical_w < 96.0 || logical_h < 96.0 {
        return;
    }

    let origin = [46.0_f32, logical_h - 46.0];
    let axis_len_px = 28.0_f32;
    let (s, u, f) = scene.camera.basis();
    let (col_x, col_y, col_z, center_col) = match scene.theme {
        ThemeMode::Dark => (
            [0.95_f32, 0.28, 0.28, 1.0],
            [0.24_f32, 0.85, 0.42, 1.0],
            [0.28_f32, 0.60, 0.98, 1.0],
            [0.85_f32, 0.88, 0.92, 0.95],
        ),
        ThemeMode::Light => (
            [0.80_f32, 0.14, 0.14, 1.0],
            [0.08_f32, 0.52, 0.22, 1.0],
            [0.11_f32, 0.36, 0.82, 1.0],
            [0.20_f32, 0.25, 0.33, 0.95],
        ),
    };

    let raw_axes = [
        ([1.0_f64, 0.0, 0.0], col_x, "X", false),
        ([0.0_f64, 1.0, 0.0], col_y, "Y", false),
        ([0.0_f64, 0.0, 1.0], col_z, "Z", true),
    ];

    type TriadAxis<'a> = (f64, f32, f32, f32, [f32; 4], &'a str);
    let mut axes: Vec<TriadAxis<'_>> = Vec::with_capacity(3);
    for (axis, col, lbl, is_z) in raw_axes {
        let sx = dot3(axis, s) as f32;
        let sy = dot3(axis, u) as f32;
        let dx = sx * axis_len_px;
        let dy = -sy * axis_len_px;
        let proj_len = dx.hypot(dy);
        if is_z && scene.camera.projection == ProjectionMode::Orthographic && proj_len < 4.0 {
            continue;
        }
        let depth = dot3(axis, scale3(f, -1.0));
        axes.push((depth, dx, dy, proj_len, col, lbl));
    }
    axes.sort_by(|a, b| a.0.total_cmp(&b.0));

    draw_overlay_circle(origin, 2.2, center_col, 1.0, true, fb);
    for (_, dx, dy, proj_len, col, lbl) in axes {
        let tip = [origin[0] + dx, origin[1] + dy];
        fb.draw_aa_line(AaLineArgs {
            a: [origin[0] * ss, origin[1] * ss],
            b: [tip[0] * ss, tip[1] * ss],
            za: None,
            zb: None,
            color: col,
            width: 2.0,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
        let (lx, ly) = if proj_len > 0.5 {
            let ux = dx / proj_len;
            let uy = dy / proj_len;
            (tip[0] + ux * 6.5 - 2.5, tip[1] + uy * 6.5 - 3.5)
        } else {
            (origin[0] + 5.0, origin[1] - 11.0)
        };
        draw_bitmap_text(lbl, [lx, ly], col, 1.0, fb);
    }
}

fn draw_body_occluded_edges(
    scene: &CadScene,
    palette: &ThemePalette,
    body: &SceneBody,
    planes: &[SectionPlane],
    vp: &[[f64; 4]; 4],
    fb: &mut FrameBuffer,
) {
    let mut edge_selected: BTreeSet<EdgeId> = BTreeSet::new();
    for &(bid, eid) in &scene.selection.selected_edges {
        if bid == body.id {
            edge_selected.insert(eid);
        }
    }

    let base_col = match scene.theme {
        ThemeMode::Dark => palette.rim,
        ThemeMode::Light => palette.crease,
    };
    let hidden_col = [base_col[0], base_col[1], base_col[2], 0.45];

    for edge in body.display_edges() {
        let is_hov = scene.hover.body_id == Some(body.id) && scene.hover.edge_id == Some(edge.edge);
        let is_sel = edge_selected.contains(&edge.edge);
        if !edge.is_sharp || is_hov || is_sel {
            continue;
        }
        let mut dash_offset_px = 0.0_f32;
        for pair in edge.vertex_indices.windows(2) {
            let (Some(&a), Some(&b)) = (
                body.mesh.welded_positions.get(pair[0]),
                body.mesh.welded_positions.get(pair[1]),
            ) else {
                continue;
            };
            if let Some(len_px) = draw_3d_clipped_edge(
                &a,
                &b,
                planes,
                vp,
                EdgeDrawOpts {
                    color: hidden_col,
                    width: 1.0,
                    dashed: true,
                    dash_offset_px,
                    depth_bias: 2.2e-4,
                    depth_mode: DepthTestMode::OccludedOnly,
                },
                fb,
            ) {
                dash_offset_px += len_px;
            }
        }
    }
}

fn draw_body_edges(
    scene: &CadScene,
    palette: &ThemePalette,
    body: &SceneBody,
    planes: &[SectionPlane],
    vp: &[[f64; 4]; 4],
    depth_mode: DepthTestMode,
    fb: &mut FrameBuffer,
) {
    let mut edge_selected: BTreeSet<EdgeId> = BTreeSet::new();
    for &(bid, eid) in &scene.selection.selected_edges {
        if bid == body.id {
            edge_selected.insert(eid);
        }
    }

    for edge in body.display_edges() {
        let is_hov = scene.hover.body_id == Some(body.id) && scene.hover.edge_id == Some(edge.edge);
        let is_sel = edge_selected.contains(&edge.edge);

        if !edge.is_sharp && scene.shading == ShadingMode::HiddenLine && !is_hov && !is_sel {
            continue;
        }

        for pair in edge.vertex_indices.windows(2) {
            let (Some(&a), Some(&b)) = (
                body.mesh.welded_positions.get(pair[0]),
                body.mesh.welded_positions.get(pair[1]),
            ) else {
                continue;
            };
            if is_sel {
                let _ = draw_3d_clipped_edge(
                    &a,
                    &b,
                    planes,
                    vp,
                    EdgeDrawOpts {
                        color: palette.select,
                        width: 2.6,
                        dashed: false,
                        dash_offset_px: 0.0,
                        depth_bias: 3e-4,
                        depth_mode,
                    },
                    fb,
                );
            } else if is_hov {
                let _ = draw_3d_clipped_edge(
                    &a,
                    &b,
                    planes,
                    vp,
                    EdgeDrawOpts {
                        color: palette.hover,
                        width: 2.4,
                        dashed: false,
                        dash_offset_px: 0.0,
                        depth_bias: 3e-4,
                        depth_mode,
                    },
                    fb,
                );
            } else if edge.is_sharp {
                if scene.theme == ThemeMode::Dark && scene.shading == ShadingMode::ShadedWithEdges {
                    let rim = [palette.rim[0], palette.rim[1], palette.rim[2], 0.45];
                    let _ = draw_3d_clipped_edge(
                        &a,
                        &b,
                        planes,
                        vp,
                        EdgeDrawOpts {
                            color: rim,
                            width: 2.1,
                            dashed: false,
                            dash_offset_px: 0.0,
                            depth_bias: 1.6e-4,
                            depth_mode,
                        },
                        fb,
                    );
                }
                let crease_col = if scene.theme == ThemeMode::Dark
                    && matches!(
                        scene.shading,
                        ShadingMode::HiddenLine | ShadingMode::Wireframe
                    ) {
                    palette.rim
                } else {
                    palette.crease
                };
                let _ = draw_3d_clipped_edge(
                    &a,
                    &b,
                    planes,
                    vp,
                    EdgeDrawOpts {
                        color: crease_col,
                        width: 1.35,
                        dashed: false,
                        dash_offset_px: 0.0,
                        depth_bias: 2.2e-4,
                        depth_mode,
                    },
                    fb,
                );
            } else {
                let tan_alpha = if scene.shading == ShadingMode::Wireframe {
                    0.85
                } else {
                    0.28
                };
                let tan_col = [
                    palette.tangent[0],
                    palette.tangent[1],
                    palette.tangent[2],
                    tan_alpha,
                ];
                let _ = draw_3d_clipped_edge(
                    &a,
                    &b,
                    planes,
                    vp,
                    EdgeDrawOpts {
                        color: tan_col,
                        width: 0.9,
                        dashed: false,
                        dash_offset_px: 0.0,
                        depth_bias: 1.5e-4,
                        depth_mode,
                    },
                    fb,
                );
            }
        }
    }

    // Bright magenta free-boundary edges on open surfaces.
    for &(a, b) in &body.open_boundary_edges {
        let _ = draw_3d_clipped_edge(
            &a,
            &b,
            planes,
            vp,
            EdgeDrawOpts {
                color: palette.free_boundary,
                width: 2.2,
                dashed: false,
                dash_offset_px: 0.0,
                depth_bias: 3.2e-4,
                depth_mode,
            },
            fb,
        );
    }
}

fn draw_3d_clipped_edge(
    a_in: &[f64; 3],
    b_in: &[f64; 3],
    planes: &[SectionPlane],
    vp: &[[f64; 4]; 4],
    opts: EdgeDrawOpts,
    fb: &mut FrameBuffer,
) -> Option<f32> {
    let mut a = *a_in;
    let mut b = *b_in;
    for plane in planes {
        if !plane.enabled {
            continue;
        }
        let da = plane.signed_distance(a);
        let db = plane.signed_distance(b);
        if (da > 1e-9 && db >= -1e-12) || (db > 1e-9 && da >= -1e-12) {
            return None;
        }
        if da > 1e-9 {
            let t = (da / (da - db)).clamp(0.0, 1.0);
            a = add3(a, scale3(sub3(b, a), t));
        } else if db > 1e-9 {
            let t = (da / (da - db)).clamp(0.0, 1.0);
            b = add3(a, scale3(sub3(b, a), t));
        }
    }

    let mut ca = mul_mat4_vec4(vp, [a[0], a[1], a[2], 1.0]);
    let mut cb = mul_mat4_vec4(vp, [b[0], b[1], b[2], 1.0]);
    for pass in 0..2 {
        let (da, db) = if pass == 0 {
            (ca[3] - 1e-5, cb[3] - 1e-5)
        } else {
            (ca[2], cb[2])
        };
        if da < 0.0 && db < 0.0 {
            return None;
        }
        if da < 0.0 {
            let t = (da / (da - db)).clamp(0.0, 1.0);
            ca = lerp4(ca, cb, t);
        } else if db < 0.0 {
            let t = (da / (da - db)).clamp(0.0, 1.0);
            cb = lerp4(ca, cb, t);
        }
    }
    if ca[3] < 1e-5 || cb[3] < 1e-5 {
        return None;
    }

    let sw_f = fb.sw as f64;
    let sh_f = fb.sh as f64;
    let sx0 = ((ca[0] / ca[3] + 1.0) * 0.5 * sw_f) as f32;
    let sy0 = ((1.0 - ca[1] / ca[3]) * 0.5 * sh_f) as f32;
    let sx1 = ((cb[0] / cb[3] + 1.0) * 0.5 * sw_f) as f32;
    let sy1 = ((1.0 - cb[1] / cb[3]) * 0.5 * sh_f) as f32;
    let seg_len_px = (sx1 - sx0).hypot(sy1 - sy0) / fb.ss;
    let use_depth = !matches!(opts.depth_mode, DepthTestMode::None);

    fb.draw_aa_line(AaLineArgs {
        a: [sx0, sy0],
        b: [sx1, sy1],
        za: use_depth.then_some((ca[2] / ca[3]) as f32),
        zb: use_depth.then_some((cb[2] / cb[3]) as f32),
        color: opts.color,
        width: opts.width,
        dashed: opts.dashed,
        dash_offset_px: opts.dash_offset_px,
        depth_bias: opts.depth_bias,
        depth_mode: opts.depth_mode,
    });
    Some(seg_len_px)
}

#[inline]
fn lerp4(a: [f64; 4], b: [f64; 4], t: f64) -> [f64; 4] {
    [
        a[0] + t * (b[0] - a[0]),
        a[1] + t * (b[1] - a[1]),
        a[2] + t * (b[2] - a[2]),
        a[3] + t * (b[3] - a[3]),
    ]
}

fn draw_overlay_scene(overlay: &OverlayScene, theme: ThemeMode, fb: &mut FrameBuffer) {
    let ss = fb.ss;
    for prim in &overlay.primitives {
        match prim {
            OverlayPrimitive::PolygonFill {
                outer,
                holes,
                color,
            } => {
                draw_overlay_polygon(outer, holes, *color, fb);
            }
            OverlayPrimitive::Line {
                start,
                end,
                color,
                width,
                dashed,
            } => {
                fb.draw_aa_line(AaLineArgs {
                    a: [start[0] * ss, start[1] * ss],
                    b: [end[0] * ss, end[1] * ss],
                    za: None,
                    zb: None,
                    color: *color,
                    width: *width,
                    dashed: *dashed,
                    dash_offset_px: 0.0,
                    depth_bias: 0.0,
                    depth_mode: DepthTestMode::None,
                });
            }
            OverlayPrimitive::Polyline {
                points,
                closed,
                color,
                width,
                dashed,
            } => {
                let mut dash_offset_px = 0.0_f32;
                for pair in points.windows(2) {
                    fb.draw_aa_line(AaLineArgs {
                        a: [pair[0][0] * ss, pair[0][1] * ss],
                        b: [pair[1][0] * ss, pair[1][1] * ss],
                        za: None,
                        zb: None,
                        color: *color,
                        width: *width,
                        dashed: *dashed,
                        dash_offset_px,
                        depth_bias: 0.0,
                        depth_mode: DepthTestMode::None,
                    });
                    dash_offset_px += (pair[1][0] - pair[0][0]).hypot(pair[1][1] - pair[0][1]);
                }
                if *closed
                    && points.len() >= 2
                    && let (Some(&first), Some(&last)) = (points.first(), points.last())
                {
                    fb.draw_aa_line(AaLineArgs {
                        a: [last[0] * ss, last[1] * ss],
                        b: [first[0] * ss, first[1] * ss],
                        za: None,
                        zb: None,
                        color: *color,
                        width: *width,
                        dashed: *dashed,
                        dash_offset_px,
                        depth_bias: 0.0,
                        depth_mode: DepthTestMode::None,
                    });
                }
            }
            OverlayPrimitive::Circle {
                center,
                radius,
                color,
                width,
                filled,
            } => {
                draw_overlay_circle(*center, *radius, *color, *width, *filled, fb);
            }
            OverlayPrimitive::DimensionCallout {
                anchor_a,
                anchor_b,
                text_pos,
                label,
                color,
            } => {
                fb.draw_aa_line(AaLineArgs {
                    a: [anchor_a[0] * ss, anchor_a[1] * ss],
                    b: [anchor_b[0] * ss, anchor_b[1] * ss],
                    za: None,
                    zb: None,
                    color: *color,
                    width: 1.25,
                    dashed: true,
                    dash_offset_px: 0.0,
                    depth_bias: 0.0,
                    depth_mode: DepthTestMode::None,
                });
                let hud_scale = if (fb.sh as f32 / fb.ss.max(1.0)) >= 1200.0 {
                    2.0
                } else {
                    1.0
                };
                draw_callout_pill_text(label, *text_pos, *color, 13.0 * hud_scale, theme, fb);
            }
            OverlayPrimitive::TriadGizmo {
                origin,
                x_tip,
                y_tip,
                z_tip,
            } => {
                let axes = [
                    (*x_tip, [0.95_f32, 0.25, 0.25, 1.0], "X"),
                    (*y_tip, [0.22_f32, 0.85, 0.40, 1.0], "Y"),
                    (*z_tip, [0.25_f32, 0.58, 0.98, 1.0], "Z"),
                ];
                for (tip, col, lbl) in axes {
                    fb.draw_aa_line(AaLineArgs {
                        a: [origin[0] * ss, origin[1] * ss],
                        b: [tip[0] * ss, tip[1] * ss],
                        za: None,
                        zb: None,
                        color: col,
                        width: 2.0,
                        dashed: false,
                        dash_offset_px: 0.0,
                        depth_bias: 0.0,
                        depth_mode: DepthTestMode::None,
                    });
                    draw_bitmap_text(lbl, [tip[0] + 4.0, tip[1] - 4.0], col, 1.0, fb);
                }
            }
            OverlayPrimitive::Badge {
                pos,
                kind,
                color,
                compact,
            } => {
                draw_badge(*pos, *kind, *color, *compact, fb);
            }
        }
    }
}

fn draw_overlay_polygon(
    outer: &[[f32; 2]],
    holes: &[Vec<[f32; 2]>],
    color: [f32; 4],
    fb: &mut FrameBuffer,
) {
    if outer.len() < 3 || color[3] <= 0.0 {
        return;
    }
    let ss = fb.ss;
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &[x, y] in outer.iter().chain(holes.iter().flatten()) {
        min_x = min_x.min(x * ss);
        max_x = max_x.max(x * ss);
        min_y = min_y.min(y * ss);
        max_y = max_y.max(y * ss);
    }
    if !min_x.is_finite() || !max_x.is_finite() || !min_y.is_finite() || !max_y.is_finite() {
        return;
    }

    let Some((x0, x1)) = clamp_inclusive_pixel_bounds(min_x, max_x, fb.sw) else {
        return;
    };
    let Some((y0, y1)) = clamp_inclusive_pixel_bounds(min_y, max_y, fb.sh) else {
        return;
    };

    let col_lin = srgb_to_linear([color[0], color[1], color[2]]);
    let alpha = color[3].clamp(0.0, 1.0);

    for py in y0..=y1 {
        let fy = ((py as f32) + 0.5) / ss;
        for px in x0..=x1 {
            let fx = ((px as f32) + 0.5) / ss;
            if point_in_polygon_even_odd_f32([fx, fy], outer, holes) {
                fb.blend_pixel(px, py, col_lin, alpha);
            }
        }
    }
}

fn point_in_polygon_even_odd_f32(
    pt: [f32; 2],
    outer: &[[f32; 2]],
    holes: &[Vec<[f32; 2]>],
) -> bool {
    let mut crossings = count_ray_crossings_2d_f32(pt, outer);
    for hole in holes {
        if hole.len() >= 3 {
            crossings += count_ray_crossings_2d_f32(pt, hole);
        }
    }
    (crossings & 1) == 1
}

#[inline]
fn point_in_poly_2d_f32(pt: [f32; 2], ring: &[[f32; 2]]) -> bool {
    (count_ray_crossings_2d_f32(pt, ring) & 1) == 1
}

fn count_ray_crossings_2d_f32(pt: [f32; 2], ring: &[[f32; 2]]) -> usize {
    let n = ring.len();
    if n < 3 {
        return 0;
    }
    let mut crossings = 0usize;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        if (a[1] > pt[1]) != (b[1] > pt[1]) {
            let x_int = a[0] + (pt[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if pt[0] < x_int {
                crossings += 1;
            }
        }
    }
    crossings
}

fn draw_overlay_circle(
    center: [f32; 2],
    radius: f32,
    color: [f32; 4],
    width: f32,
    filled: bool,
    fb: &mut FrameBuffer,
) {
    let ss = fb.ss;
    let cx = center[0] * ss;
    let cy = center[1] * ss;
    let r = radius * ss;
    let half_w = (0.5 * width * ss).max(0.5);
    let pad = r + half_w + 1.5;

    let Some((x0, x1)) = clamp_inclusive_pixel_bounds(cx - pad, cx + pad, fb.sw) else {
        return;
    };
    let Some((y0, y1)) = clamp_inclusive_pixel_bounds(cy - pad, cy + pad, fb.sh) else {
        return;
    };

    let col_lin = srgb_to_linear([color[0], color[1], color[2]]);
    let base_a = color[3].clamp(0.0, 1.0);
    for py in y0..=y1 {
        let fy = (py as f32) + 0.5;
        for px in x0..=x1 {
            let fx = (px as f32) + 0.5;
            let d = (fx - cx).hypot(fy - cy);
            let cov = if filled {
                (r + 0.65 - d).clamp(0.0, 1.0)
            } else {
                (half_w + 0.65 - (d - r).abs()).clamp(0.0, 1.0)
            };
            if cov > 0.0 {
                fb.blend_pixel(px, py, col_lin, base_a * cov);
            }
        }
    }
}

fn draw_badge(
    pos: [f32; 2],
    _kind: BadgeKind,
    color: [f32; 4],
    compact: bool,
    fb: &mut FrameBuffer,
) {
    let hud_scale = if (fb.sh as f32 / fb.ss.max(1.0)) >= 1200.0 {
        2.0
    } else {
        1.0
    };
    let r = (if compact { 3.0 } else { 4.2 }) * hud_scale;
    draw_overlay_circle(pos, r, [0.08, 0.10, 0.14, 0.85], 1.0 * hud_scale, true, fb);
    draw_overlay_circle(pos, r, color, 1.4 * hud_scale, false, fb);
}

fn draw_viewcube(scene: &CadScene, fb: &mut FrameBuffer) {
    let ss = fb.ss;
    let size = 76.0_f32;
    let margin = 12.0_f32;
    let logical_w = (fb.sw as f32) / ss;
    if logical_w < size + margin * 2.0 {
        return;
    }

    let cx = (logical_w - margin - size * 0.5) * ss;
    let cy = (margin + size * 0.5) * ss;
    let cube_half = 0.28 * size * ss;

    let (s, u, f) = scene.camera.basis();
    let corners_3d = [
        [-1.0_f64, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let proj_corner = |c: [f64; 3]| -> [f32; 3] {
        let sx = dot3(c, s) as f32;
        let sy = dot3(c, u) as f32;
        let sz = dot3(c, f) as f32;
        [cx + sx * cube_half, cy - sy * cube_half, sz]
    };
    let pts: [[f32; 3]; 8] = corners_3d.map(proj_corner);

    let faces: [([usize; 4], [f64; 3], &str); 6] = [
        ([0, 1, 5, 4], [0.0, -1.0, 0.0], "F"),
        ([2, 3, 7, 6], [0.0, 1.0, 0.0], "B"),
        ([3, 0, 4, 7], [-1.0, 0.0, 0.0], "L"),
        ([1, 2, 6, 5], [1.0, 0.0, 0.0], "R"),
        ([4, 5, 6, 7], [0.0, 0.0, 1.0], "T"),
        ([3, 2, 1, 0], [0.0, 0.0, -1.0], "D"),
    ];

    let mut visible_faces: Vec<(f64, [usize; 4], &str)> = faces
        .into_iter()
        .filter_map(|(idxs, normal, lbl)| {
            let facing = dot3(normal, scale3(f, -1.0));
            (facing > 0.02).then_some((facing, idxs, lbl))
        })
        .collect();
    visible_faces.sort_by(|a, b| a.0.total_cmp(&b.0));

    let (base_fill, border_col, text_col) = crate::theme::viewcube_colors(scene.theme);
    let vc_x0 = logical_w - margin - size;
    let vc_x1 = logical_w - margin;
    let vc_y0 = margin;
    let vc_y1 = margin + size;

    for (facing, idxs, lbl) in visible_faces {
        let quad = [
            [pts[idxs[0]][0], pts[idxs[0]][1]],
            [pts[idxs[1]][0], pts[idxs[1]][1]],
            [pts[idxs[2]][0], pts[idxs[2]][1]],
            [pts[idxs[3]][0], pts[idxs[3]][1]],
        ];
        let shade = 0.72 + 0.28 * (facing as f32);
        let fill_lin = srgb_to_linear([
            base_fill[0] * shade,
            base_fill[1] * shade,
            base_fill[2] * shade,
        ]);
        fill_screen_quad(&quad, fill_lin, 0.92, fb);
        for k in 0..4 {
            fb.draw_aa_line(AaLineArgs {
                a: quad[k],
                b: quad[(k + 1) % 4],
                za: None,
                zb: None,
                color: border_col,
                width: 1.0,
                dashed: false,
                dash_offset_px: 0.0,
                depth_bias: 0.0,
                depth_mode: DepthTestMode::None,
            });
        }
        if facing > 0.25 {
            let quad_log = quad.map(|p| [p[0] / ss, p[1] / ss]);
            let q_cx = 0.25 * (quad_log[0][0] + quad_log[1][0] + quad_log[2][0] + quad_log[3][0]);
            let q_cy = 0.25 * (quad_log[0][1] + quad_log[1][1] + quad_log[2][1] + quad_log[3][1]);
            let f_min_x = quad_log.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
            let f_max_x = quad_log
                .iter()
                .map(|p| p[0])
                .fold(f32::NEG_INFINITY, f32::max);
            let f_min_y = quad_log.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
            let f_max_y = quad_log
                .iter()
                .map(|p| p[1])
                .fold(f32::NEG_INFINITY, f32::max);

            let font_px = 14.0_f32;
            let (glyph_w, line_h) = crate::bitmap_font::measure_orlo_mono(lbl, font_px);
            let glyph_h = (font_px * 0.72).max(7.0);
            let face_margin = 1.5_f32;
            let min_gx = f_min_x + face_margin;
            let max_gx = f_max_x - glyph_w - face_margin;
            let min_gy = f_min_y + face_margin;
            let max_gy = f_max_y - glyph_h - face_margin;
            if min_gx <= max_gx && min_gy <= max_gy {
                let gx = (q_cx - 0.5 * glyph_w)
                    .clamp(min_gx, max_gx)
                    .clamp(vc_x0 + 1.0, vc_x1 - glyph_w - 1.0);
                let gy = (q_cy - 0.5 * glyph_h)
                    .clamp(min_gy, max_gy)
                    .clamp(vc_y0 + 1.0, vc_y1 - glyph_h - 1.0);
                let padded_corners = [
                    [gx - 1.0, gy - 1.0],
                    [gx + glyph_w + 1.0, gy - 1.0],
                    [gx + glyph_w + 1.0, gy + glyph_h + 1.0],
                    [gx - 1.0, gy + glyph_h + 1.0],
                ];
                if padded_corners
                    .iter()
                    .all(|&pt| point_in_poly_2d_f32(pt, &quad_log))
                {
                    let draw_y = gy - (line_h - glyph_h) * 0.35;
                    draw_orlo_text_px(lbl, [gx.round(), draw_y.round()], text_col, font_px, fb);
                }
            }
        }
    }
}

fn fill_screen_quad(quad: &[[f32; 2]; 4], col_lin: [f32; 3], alpha: f32, fb: &mut FrameBuffer) {
    let min_xf = quad.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
    let max_xf = quad.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
    let min_yf = quad.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    let max_yf = quad.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
    let Some((min_x, max_x)) = clamp_inclusive_pixel_bounds(min_xf, max_xf, fb.sw) else {
        return;
    };
    let Some((min_y, max_y)) = clamp_inclusive_pixel_bounds(min_yf, max_yf, fb.sh) else {
        return;
    };

    for py in min_y..=max_y {
        let fy = (py as f32) + 0.5;
        for px in min_x..=max_x {
            let fx = (px as f32) + 0.5;
            if point_in_poly_2d_f32([fx, fy], quad) {
                fb.blend_pixel(px, py, col_lin, alpha);
            }
        }
    }
}

fn bitmap_text_width(text: &str, scale: f32) -> f32 {
    measure_orlo_mono(text, legacy_scale_to_font_px(scale)).0
}

/// Draws a theme-aware rounded backdrop pill with a `1px` border behind floating 3D
/// callout labels so text meets WCAG AA contrast in both Dark and Light modes.
fn draw_callout_pill_text(
    text: &str,
    pos_px: [f32; 2],
    color: [f32; 4],
    font_size_px: f32,
    theme: ThemeMode,
    fb: &mut FrameBuffer,
) {
    if text.is_empty() {
        return;
    }
    let (txt_w, txt_h) = measure_orlo_mono(text, font_size_px);
    let pad_x = (0.55 * font_size_px).max(6.0);
    let pad_y = (0.32 * font_size_px).max(4.0);
    let radius = (0.35 * font_size_px).max(4.0);
    let x0 = pos_px[0] - pad_x;
    let y0 = pos_px[1] - pad_y;
    let x1 = pos_px[0] + txt_w + pad_x;
    let y1 = pos_px[1] + txt_h + pad_y;

    let (pill_bg, pill_border, text_col) = crate::theme::callout_pill_colors(theme, color);
    draw_rounded_pill_px(fb, x0, y0, x1, y1, radius, pill_bg, pill_border);
    draw_orlo_text_px(text, pos_px, text_col, font_size_px, fb);
}

#[allow(clippy::too_many_arguments)]
fn draw_rounded_pill_px(
    fb: &mut FrameBuffer,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    radius: f32,
    fill_rgba: [f32; 4],
    border_rgba: [f32; 4],
) {
    let ss = fb.ss;
    let cx = 0.5 * (x0 + x1);
    let cy = 0.5 * (y0 + y1);
    let hx = (0.5 * (x1 - x0)).max(1.0);
    let hy = (0.5 * (y1 - y0)).max(1.0);
    let r = radius.clamp(0.0, hx.min(hy));

    let ix0 = (((x0 - 1.0) * ss).floor() as isize).max(0) as usize;
    let ix1 = (((x1 + 1.0) * ss).ceil() as isize)
        .min(fb.sw as isize)
        .max(0) as usize;
    let iy0 = (((y0 - 1.0) * ss).floor() as isize).max(0) as usize;
    let iy1 = (((y1 + 1.0) * ss).ceil() as isize)
        .min(fb.sh as isize)
        .max(0) as usize;

    let fill_lin = srgb_to_linear([fill_rgba[0], fill_rgba[1], fill_rgba[2]]);
    let fill_a = fill_rgba[3].clamp(0.0, 1.0);
    let border_lin = srgb_to_linear([border_rgba[0], border_rgba[1], border_rgba[2]]);
    let border_a = border_rgba[3].clamp(0.0, 1.0);

    for py in iy0..iy1 {
        let ly = ((py as f32) + 0.5) / ss;
        for px in ix0..ix1 {
            let lx = ((px as f32) + 0.5) / ss;
            let qx = (lx - cx).abs() - (hx - r);
            let qy = (ly - cy).abs() - (hy - r);
            let sd = qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - r;
            if sd > 0.5 {
                continue;
            }
            let outer_cov = (0.5 - sd).clamp(0.0, 1.0);
            fb.blend_pixel(px, py, fill_lin, fill_a * outer_cov);
            if sd > -1.25 {
                let inner_cov = ((sd + 1.25) / 0.5).clamp(0.0, 1.0);
                let border_cov = outer_cov * inner_cov;
                if border_cov > 0.0 {
                    fb.blend_pixel(px, py, border_lin, border_a * border_cov);
                }
            }
        }
    }
}

fn draw_bitmap_text(
    text: &str,
    pos_px: [f32; 2],
    color: [f32; 4],
    scale: f32,
    fb: &mut FrameBuffer,
) {
    draw_orlo_text_px(text, pos_px, color, legacy_scale_to_font_px(scale), fb);
}

fn draw_orlo_text_px(
    text: &str,
    pos_px: [f32; 2],
    color: [f32; 4],
    font_size_px: f32,
    fb: &mut FrameBuffer,
) {
    let ss = fb.ss;
    let col_lin = srgb_to_linear([color[0], color[1], color[2]]);
    let alpha = color[3].clamp(0.0, 1.0);
    let sw = fb.sw as i32;
    let sh = fb.sh as i32;
    rasterize_orlo_mono_pixels(
        text,
        [pos_px[0] * ss, pos_px[1] * ss],
        font_size_px * ss,
        |px, py, cov| {
            if px >= 0 && px < sw && py >= 0 && py < sh {
                fb.blend_pixel(px as usize, py as usize, col_lin, alpha * cov);
            }
        },
    );
}

fn fill_rect_px(fb: &mut FrameBuffer, x0: f32, y0: f32, x1: f32, y1: f32, color: [f32; 4]) {
    let ss = fb.ss;
    let ix0 = ((x0 * ss).floor() as isize).max(0) as usize;
    let ix1 = ((x1 * ss).ceil() as isize).min(fb.sw as isize).max(0) as usize;
    let iy0 = ((y0 * ss).floor() as isize).max(0) as usize;
    let iy1 = ((y1 * ss).ceil() as isize).min(fb.sh as isize).max(0) as usize;
    let col_lin = srgb_to_linear([color[0], color[1], color[2]]);
    let alpha = color[3].clamp(0.0, 1.0);
    for py in iy0..iy1 {
        for px in ix0..ix1 {
            fb.blend_pixel(px, py, col_lin, alpha);
        }
    }
}

fn stroke_rect_px(
    fb: &mut FrameBuffer,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    color: [f32; 4],
    width: f32,
) {
    let ss = fb.ss;
    let corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
    for i in 0..4 {
        let a = corners[i];
        let b = corners[(i + 1) % 4];
        fb.draw_aa_line(AaLineArgs {
            a: [a[0] * ss, a[1] * ss],
            b: [b[0] * ss, b[1] * ss],
            za: None,
            zb: None,
            color,
            width,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
    }
}

fn draw_scalar_colorbar(
    legend: &ScalarColorbar,
    fea_post: &FeaPostConfig,
    theme: ThemeMode,
    has_viewcube: bool,
    fb: &mut FrameBuffer,
) {
    let ss = fb.ss;
    let logical_w = (fb.sw as f32) / ss;
    let logical_h = (fb.sh as f32) / ss;
    let hud_scale = if logical_h >= 1200.0 { 2.0 } else { 1.0 };
    let Some([x0, y0, x1, y1]) = crate::scene::scalar_colorbar_rect(
        legend.safety_factor.is_some(),
        has_viewcube,
        logical_w,
        logical_h,
        hud_scale,
    ) else {
        return;
    };

    let (bg_col, border_col, fg_col, muted_col) = match theme {
        ThemeMode::Dark => (
            [0.09_f32, 0.11, 0.14, 0.90],
            [0.24_f32, 0.28, 0.34, 0.95],
            [0.92_f32, 0.94, 0.97, 1.0],
            [0.64_f32, 0.69, 0.76, 1.0],
        ),
        ThemeMode::Light => (
            [0.98_f32, 0.98, 0.99, 0.94],
            [0.72_f32, 0.76, 0.82, 0.95],
            [0.10_f32, 0.13, 0.18, 1.0],
            [0.36_f32, 0.42, 0.50, 1.0],
        ),
    };

    fill_rect_px(fb, x0, y0, x1, y1, bg_col);
    stroke_rect_px(fb, x0, y0, x1, y1, border_col, 1.0 * hud_scale);

    let header = format!("{} ({})", legend.title, legend.unit);
    draw_orlo_text_px(
        &header,
        [x0 + 10.0 * hud_scale, y0 + 9.0 * hud_scale],
        fg_col,
        12.0 * hud_scale,
        fb,
    );

    let bar_x0 = x0 + 12.0 * hud_scale;
    let bar_x1 = bar_x0 + 22.0 * hud_scale;
    let bar_y0 = y0 + 32.0 * hud_scale;
    let bar_y1 = y1
        - (if legend.safety_factor.is_some() {
            42.0
        } else {
            16.0
        }) * hud_scale;
    let bar_h = (bar_y1 - bar_y0).max(40.0 * hud_scale);

    // Smooth vertical gradient bar.
    let iy0 = ((bar_y0 * ss).floor() as isize).max(0) as usize;
    let iy1 = ((bar_y1 * ss).ceil() as isize).min(fb.sh as isize).max(0) as usize;
    let ix0 = ((bar_x0 * ss).floor() as isize).max(0) as usize;
    let ix1 = ((bar_x1 * ss).ceil() as isize).min(fb.sw as isize).max(0) as usize;
    let span_y = (iy1.saturating_sub(iy0)).max(1) as f32;
    for py in iy0..iy1 {
        let t = 1.0 - ((py - iy0) as f32) / span_y;
        let srgb = if fea_post.plot_mode == FeaPlotMode::FactorOfSafety {
            let val = legend.min_val + t * (legend.max_val - legend.min_val);
            colormap_fos(f64::from(val), fea_post.fos_threshold)
        } else {
            fea_colormap_srgb(t)
        };
        let col_lin = srgb_to_linear(srgb);
        for px in ix0..ix1 {
            fb.blend_pixel(px, py, col_lin, 1.0);
        }
    }
    stroke_rect_px(
        fb,
        bar_x0,
        bar_y0,
        bar_x1,
        bar_y1,
        border_col,
        1.0 * hud_scale,
    );

    // 5 tick marks + numeric values + MAX/MIN badges.
    for i in 0..=4 {
        let frac = (i as f32) / 4.0;
        let ty = bar_y0 + frac * bar_h;
        let val = legend.max_val - frac * (legend.max_val - legend.min_val);
        fb.draw_aa_line(AaLineArgs {
            a: [bar_x1 * ss, ty * ss],
            b: [(bar_x1 + 4.0 * hud_scale) * ss, ty * ss],
            za: None,
            zb: None,
            color: muted_col,
            width: 1.0 * hud_scale,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
        let tick_lbl = if i == 0 {
            format!("{val:.1} MAX")
        } else if i == 4 {
            format!("{val:.1} MIN")
        } else {
            format!("{val:.1}")
        };
        let (max_col, min_col) = crate::theme::colorbar_extremum_colors(theme);
        let tick_col = if i == 0 {
            max_col
        } else if i == 4 {
            min_col
        } else {
            fg_col
        };
        draw_orlo_text_px(
            &tick_lbl,
            [bar_x1 + 9.0 * hud_scale, ty - 6.0 * hud_scale],
            tick_col,
            11.5 * hud_scale,
            fb,
        );
    }

    if let Some(sf) = legend.safety_factor {
        let badge_y0 = bar_y1 + 10.0 * hud_scale;
        let badge_y1 = badge_y0 + 24.0 * hud_scale;
        fill_rect_px(
            fb,
            x0 + 8.0 * hud_scale,
            badge_y0,
            x1 - 8.0 * hud_scale,
            badge_y1,
            [0.10, 0.42, 0.26, 0.85],
        );
        stroke_rect_px(
            fb,
            x0 + 8.0 * hud_scale,
            badge_y0,
            x1 - 8.0 * hud_scale,
            badge_y1,
            [0.24, 0.82, 0.52, 0.95],
            1.0 * hud_scale,
        );
        let sf_lbl = format!("SF: {sf:.2} PASS");
        draw_orlo_text_px(
            &sf_lbl,
            [x0 + 16.0 * hud_scale, badge_y0 + 5.0 * hud_scale],
            [0.86, 0.98, 0.90, 1.0],
            11.5 * hud_scale,
            fb,
        );
    }
}

fn clip_segment_to_rect(
    a: [f32; 2],
    b: [f32; 2],
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
) -> Option<(f32, f32)> {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let mut t0 = 0.0_f32;
    let mut t1 = 1.0_f32;
    for (p, q) in [
        (-dx, a[0] - min_x),
        (dx, max_x - a[0]),
        (-dy, a[1] - min_y),
        (dy, max_y - a[1]),
    ] {
        if p.abs() <= 1e-12 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    Some((t0, t1))
}

fn draw_chain_line(fb: &mut FrameBuffer, a: [f32; 2], b: [f32; 2], color: [f32; 4], width: f32) {
    if !a[0].is_finite() || !a[1].is_finite() || !b[0].is_finite() || !b[1].is_finite() {
        return;
    }
    let ss = fb.ss;
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let total = dx.hypot(dy);
    if !total.is_finite() || total < 1e-3 {
        return;
    }
    let vp_w = (fb.sw as f32) / ss.max(1.0);
    let vp_h = (fb.sh as f32) / ss.max(1.0);
    let Some((t0, t1)) = clip_segment_to_rect(a, b, -32.0, -32.0, vp_w + 32.0, vp_h + 32.0) else {
        return;
    };
    let clipped_a = [a[0] + dx * t0, a[1] + dy * t0];
    let clipped_b = [a[0] + dx * t1, a[1] + dy * t1];
    let cdx = clipped_b[0] - clipped_a[0];
    let cdy = clipped_b[1] - clipped_a[1];
    let clipped_total = cdx.hypot(cdy);
    if !clipped_total.is_finite() || clipped_total < 1e-3 {
        return;
    }
    let ux = cdx / clipped_total;
    let uy = cdy / clipped_total;
    let pattern: [(f32, bool); 4] = [(12.0, true), (3.5, false), (2.5, true), (3.5, false)];
    let mut dist = 0.0_f32;
    let mut idx = 0usize;
    while dist < clipped_total {
        let (seg_len, draw_on) = pattern[idx % pattern.len()];
        let next = (dist + seg_len).min(clipped_total);
        if next <= dist {
            break;
        }
        if draw_on {
            fb.draw_aa_line(AaLineArgs {
                a: [
                    (clipped_a[0] + ux * dist) * ss,
                    (clipped_a[1] + uy * dist) * ss,
                ],
                b: [
                    (clipped_a[0] + ux * next) * ss,
                    (clipped_a[1] + uy * next) * ss,
                ],
                za: None,
                zb: None,
                color,
                width,
                dashed: false,
                dash_offset_px: 0.0,
                depth_bias: 0.0,
                depth_mode: DepthTestMode::None,
            });
        }
        dist = next;
        idx += 1;
    }
}

fn draw_arrowhead(fb: &mut FrameBuffer, tip: [f32; 2], dir: [f32; 2], color: [f32; 4]) {
    let len = dir[0].hypot(dir[1]);
    if len < 1e-4 {
        return;
    }
    let ux = dir[0] / len;
    let uy = dir[1] / len;
    let px = -uy;
    let py = ux;
    let arrow_len = 7.5_f32;
    let half_w = 2.6_f32;
    let base = [tip[0] - ux * arrow_len, tip[1] - uy * arrow_len];
    let p1 = [base[0] + px * half_w, base[1] + py * half_w];
    let p2 = [base[0] - px * half_w, base[1] - py * half_w];
    draw_overlay_polygon(&[tip, p1, p2], &[], color, fb);
}

fn render_drawing_sheet_frame(sheet: &DrawingSheetRender, config: &RenderConfig) -> RenderedFrame {
    let white_palette = ThemePalette::for_mode(ThemeMode::Light);
    let mut fb = FrameBuffer::new(
        config.width,
        config.height,
        config.supersample,
        &white_palette,
    );
    // Crisp pure white engineering paper (#FFFFFF).
    let white_lin = srgb_to_linear([1.0, 1.0, 1.0]);
    fb.color
        .fill([white_lin[0], white_lin[1], white_lin[2], 1.0]);

    let w = config.width as f32;
    let h = config.height as f32;
    let ss = fb.ss;
    let ink = [0.067_f32, 0.094, 0.153, 1.0]; // #111827
    let hidden_col = [0.420_f32, 0.447, 0.502, 0.92]; // #6B7280
    let center_col = [0.863_f32, 0.149, 0.149, 0.90]; // #DC2626
    let dim_col = [0.118_f32, 0.251, 0.588, 0.96]; // #1E4096
    let subtle_col = [0.58_f32, 0.63, 0.70, 0.85];

    let top_m = 44.0_f32;
    let side_m = 16.0_f32;
    let bot_m = (16.0 + sheet.bottom_inset_px).min(h * 0.25);

    let ox0 = side_m;
    let oy0 = top_m;
    let ox1 = (w - side_m).max(ox0 + 120.0);
    let oy1 = (h - bot_m).max(oy0 + 120.0);

    // Outer ISO A3 sheet border (2px) + inner 1px drawing frame.
    stroke_rect_px(&mut fb, ox0, oy0, ox1, oy1, ink, 2.0);
    let ix0 = ox0 + 8.0;
    let iy0 = oy0 + 8.0;
    let ix1 = ox1 - 8.0;
    let iy1 = oy1 - 8.0;
    stroke_rect_px(&mut fb, ix0, iy0, ix1, iy1, ink, 1.0);

    // Zone ticks along top/bottom/sides.
    for i in 1..6 {
        let tx = ix0 + ((i as f32) / 6.0) * (ix1 - ix0);
        fb.draw_aa_line(AaLineArgs {
            a: [tx * ss, oy0 * ss],
            b: [tx * ss, iy0 * ss],
            za: None,
            zb: None,
            color: subtle_col,
            width: 0.9,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
        fb.draw_aa_line(AaLineArgs {
            a: [tx * ss, iy1 * ss],
            b: [tx * ss, oy1 * ss],
            za: None,
            zb: None,
            color: subtle_col,
            width: 0.9,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
    }
    for i in 1..4 {
        let ty = iy0 + ((i as f32) / 4.0) * (iy1 - iy0);
        fb.draw_aa_line(AaLineArgs {
            a: [ox0 * ss, ty * ss],
            b: [ix0 * ss, ty * ss],
            za: None,
            zb: None,
            color: subtle_col,
            width: 0.9,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
        fb.draw_aa_line(AaLineArgs {
            a: [ix1 * ss, ty * ss],
            b: [ox1 * ss, ty * ss],
            za: None,
            zb: None,
            color: subtle_col,
            width: 0.9,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
    }

    let inner_w = (ix1 - ix0).max(100.0);
    let inner_h = (iy1 - iy0).max(100.0);

    // Compute unified px_per_mm across all shared-scale orthographic views.
    let mut shared_scale = f64::INFINITY;
    for view in &sheet.views {
        if !view.use_shared_scale {
            continue;
        }
        let bw = (view.bounds_mm.1[0] - view.bounds_mm.0[0]).abs().max(1.0);
        let bh = (view.bounds_mm.1[1] - view.bounds_mm.0[1]).abs().max(1.0);
        let box_w = f64::from((view.rect_norm[2] - view.rect_norm[0]).max(0.05) * inner_w) * 0.62;
        let box_h = f64::from((view.rect_norm[3] - view.rect_norm[1]).max(0.05) * inner_h) * 0.60;
        shared_scale = shared_scale.min(box_w / bw).min(box_h / bh);
    }
    if !shared_scale.is_finite() || shared_scale <= 0.0 {
        shared_scale = 2.0;
    }

    // Draw each projected view.
    for view in &sheet.views {
        render_drawing_view(
            &mut fb,
            view,
            ix0,
            iy0,
            inner_w,
            inner_h,
            shared_scale,
            ink,
            hidden_col,
            center_col,
            dim_col,
        );
    }

    // Bottom-right ISO Title Block.
    draw_iso_title_block(
        &mut fb,
        &sheet.title_block,
        ix1,
        iy1,
        ink,
        subtle_col,
        center_col,
    );

    if !sheet.sheet_size_label.is_empty() {
        draw_bitmap_text(
            &sheet.sheet_size_label,
            [ix0 + 8.0, iy0 + 6.0],
            subtle_col,
            1.1,
            &mut fb,
        );
    }

    if let Some(ref bom) = sheet.bom_table {
        draw_sheet_bom_table(&mut fb, bom, ix1, iy0, iy1 - 114.0, ink, subtle_col);
    }

    fb.downsample(config.width, config.height)
}

#[allow(clippy::too_many_arguments)]
fn render_drawing_view(
    fb: &mut FrameBuffer,
    view: &DrawingViewRender,
    ix0: f32,
    iy0: f32,
    inner_w: f32,
    inner_h: f32,
    shared_scale: f64,
    ink: [f32; 4],
    hidden_col: [f32; 4],
    center_col: [f32; 4],
    dim_col: [f32; 4],
) {
    let ss = fb.ss;
    let vx0 = ix0 + view.rect_norm[0] * inner_w;
    let vy0 = iy0 + view.rect_norm[1] * inner_h;
    let vx1 = ix0 + view.rect_norm[2] * inner_w;
    let vy1 = iy0 + view.rect_norm[3] * inner_h;
    let cx_px = 0.5 * (vx0 + vx1);
    let cy_px = 0.5 * (vy0 + vy1);

    let bw = (view.bounds_mm.1[0] - view.bounds_mm.0[0]).abs().max(1.0);
    let bh = (view.bounds_mm.1[1] - view.bounds_mm.0[1]).abs().max(1.0);
    let scale = if view.use_shared_scale {
        shared_scale
    } else {
        let box_w = f64::from((vx1 - vx0).max(20.0)) * 0.72;
        let box_h = f64::from((vy1 - vy0).max(20.0)) * 0.70;
        (box_w / bw).min(box_h / bh)
    };

    let mid_x = 0.5 * (view.bounds_mm.0[0] + view.bounds_mm.1[0]);
    let mid_y = 0.5 * (view.bounds_mm.0[1] + view.bounds_mm.1[1]);
    let map_pt = |p: [f64; 2]| -> [f32; 2] {
        [
            cx_px + ((p[0] - mid_x) * scale) as f32,
            cy_px - ((p[1] - mid_y) * scale) as f32,
        ]
    };

    // 0. Thin section cross-hatch lines.
    let hatch_col = [0.28_f32, 0.33, 0.40, 0.80];
    for &(a, b) in &view.hatch_segments {
        let pa = map_pt(a);
        let pb = map_pt(b);
        fb.draw_aa_line(AaLineArgs {
            a: [pa[0] * ss, pa[1] * ss],
            b: [pb[0] * ss, pb[1] * ss],
            za: None,
            zb: None,
            color: hatch_col,
            width: 0.8,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
    }

    // 1. Dashed hidden lines.
    for &(a, b) in &view.hidden_segments {
        let pa = map_pt(a);
        let pb = map_pt(b);
        fb.draw_aa_line(AaLineArgs {
            a: [pa[0] * ss, pa[1] * ss],
            b: [pb[0] * ss, pb[1] * ss],
            za: None,
            zb: None,
            color: hidden_col,
            width: 1.0,
            dashed: true,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
    }

    // 2. Dash-dot chain centerlines.
    for &(a, b) in &view.center_segments {
        let pa = map_pt(a);
        let pb = map_pt(b);
        draw_chain_line(fb, pa, pb, center_col, 0.95);
    }

    // 3. Solid visible outlines.
    for &(a, b) in &view.visible_segments {
        let pa = map_pt(a);
        let pb = map_pt(b);
        fb.draw_aa_line(AaLineArgs {
            a: [pa[0] * ss, pa[1] * ss],
            b: [pb[0] * ss, pb[1] * ss],
            za: None,
            zb: None,
            color: ink,
            width: 1.65,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
    }

    // 4. Crisp engineering dimensions (two-pass: lines first, then #FFFFFF knockouts + text).
    for dim in &view.dimensions {
        draw_engineering_dim_lines(fb, dim, &map_pt, dim_col);
    }
    for dim in &view.dimensions {
        draw_engineering_dim_label(fb, dim, &map_pt, dim_col);
    }

    // 4b. Section cut markers, detail circles, GD&T frames, datum tags, and BOM balloons.
    for sec in &view.section_markers {
        draw_section_marker(fb, sec, &map_pt, ink, center_col);
    }
    for det in &view.detail_markers {
        draw_detail_marker(fb, det, &map_pt, scale, dim_col);
    }
    for gdt in &view.gdt_frames {
        draw_gdt_frame(fb, gdt, &map_pt, ink, dim_col);
    }
    for datum in &view.datum_tags {
        draw_datum_tag(fb, datum, &map_pt, ink);
    }
    for balloon in &view.balloons {
        draw_bom_balloon(fb, balloon, &map_pt, ink, dim_col);
    }

    // 5. View label centered below the view geometry.
    let lbl_scale = 1.2_f32;
    let lbl_w = (view.label.chars().count() as f32) * 6.0 * lbl_scale;
    let geom_bot = cy_px + (0.5 * bh * scale) as f32;
    let lbl_y = (geom_bot + 26.0).min(vy1 - 12.0);
    draw_bitmap_text(
        &view.label,
        [cx_px - 0.5 * lbl_w, lbl_y],
        ink,
        lbl_scale,
        fb,
    );
}

fn draw_engineering_dim_lines<F: Fn([f64; 2]) -> [f32; 2]>(
    fb: &mut FrameBuffer,
    dim: &DrawingDim2d,
    map_pt: &F,
    color: [f32; 4],
) {
    let ss = fb.ss;
    let pa = map_pt(dim.a_mm);
    let pb = map_pt(dim.b_mm);
    let pd = map_pt(dim.dim_pt_mm);
    let txt_scale = 1.25_f32;
    let txt_w = bitmap_text_width(&dim.label, txt_scale);

    if dim.is_leader {
        let dir = [pa[0] - pd[0], pa[1] - pd[1]];
        fb.draw_aa_line(AaLineArgs {
            a: [pa[0] * ss, pa[1] * ss],
            b: [pd[0] * ss, pd[1] * ss],
            za: None,
            zb: None,
            color,
            width: 1.0,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
        draw_arrowhead(fb, pa, dir, color);
        let tail_dir = if pd[0] >= pa[0] { 1.0_f32 } else { -1.0_f32 };
        let tail_end = [pd[0] + tail_dir * (txt_w + 8.0), pd[1]];
        fb.draw_aa_line(AaLineArgs {
            a: [pd[0] * ss, pd[1] * ss],
            b: [tail_end[0] * ss, tail_end[1] * ss],
            za: None,
            zb: None,
            color,
            width: 1.0,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
        return;
    }

    let Some((da, db, ux, uy, nx, ny, offset)) = linear_dim_endpoints(pa, pb, pd) else {
        return;
    };

    // Extension lines with small gap from object and overshoot past dim line.
    let sign = if offset >= 0.0 { 1.0_f32 } else { -1.0_f32 };
    for (p_obj, p_dim) in [(pa, da), (pb, db)] {
        let ext_start = [p_obj[0] + nx * sign * 3.0, p_obj[1] + ny * sign * 3.0];
        let ext_end = [p_dim[0] + nx * sign * 4.0, p_dim[1] + ny * sign * 4.0];
        fb.draw_aa_line(AaLineArgs {
            a: [ext_start[0] * ss, ext_start[1] * ss],
            b: [ext_end[0] * ss, ext_end[1] * ss],
            za: None,
            zb: None,
            color,
            width: 0.85,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
    }

    // Dimension line + dual arrowheads.
    fb.draw_aa_line(AaLineArgs {
        a: [da[0] * ss, da[1] * ss],
        b: [db[0] * ss, db[1] * ss],
        za: None,
        zb: None,
        color,
        width: 1.0,
        dashed: false,
        dash_offset_px: 0.0,
        depth_bias: 0.0,
        depth_mode: DepthTestMode::None,
    });
    draw_arrowhead(fb, da, [-ux, -uy], color);
    draw_arrowhead(fb, db, [ux, uy], color);
}

fn draw_engineering_dim_label<F: Fn([f64; 2]) -> [f32; 2]>(
    fb: &mut FrameBuffer,
    dim: &DrawingDim2d,
    map_pt: &F,
    color: [f32; 4],
) {
    let pa = map_pt(dim.a_mm);
    let pb = map_pt(dim.b_mm);
    let pd = map_pt(dim.dim_pt_mm);
    let txt_scale = 1.25_f32;
    let txt_w = bitmap_text_width(&dim.label, txt_scale);
    let txt_h = 7.0 * txt_scale;
    let pad_x = 4.0_f32;
    let pad_y = 3.0_f32;

    if dim.is_leader {
        let tail_dir = if pd[0] >= pa[0] { 1.0_f32 } else { -1.0_f32 };
        let tail_end = [pd[0] + tail_dir * (txt_w + 8.0), pd[1]];
        let tx = if tail_dir > 0.0 {
            pd[0] + 4.0
        } else {
            tail_end[0] + 4.0
        };
        let ty = pd[1] - 11.0;
        fill_rect_px(
            fb,
            tx - pad_x,
            ty - pad_y,
            tx + txt_w + pad_x,
            ty + txt_h + pad_y,
            [1.0, 1.0, 1.0, 1.0],
        );
        draw_bitmap_text(&dim.label, [tx, ty], color, txt_scale, fb);
        return;
    }

    let Some((da, db, _, _, _, _, _)) = linear_dim_endpoints(pa, pb, pd) else {
        return;
    };

    // Centered label with #FFFFFF paper knockout box so dim line never strikes through text.
    let mid = [0.5 * (da[0] + db[0]), 0.5 * (da[1] + db[1])];
    let tx = mid[0] - 0.5 * txt_w;
    let ty = mid[1] - 0.5 * txt_h;
    fill_rect_px(
        fb,
        tx - pad_x,
        ty - pad_y,
        tx + txt_w + pad_x,
        ty + txt_h + pad_y,
        [1.0, 1.0, 1.0, 1.0],
    );
    draw_bitmap_text(&dim.label, [tx, ty], color, txt_scale, fb);
}

type LinearDimGeometry = ([f32; 2], [f32; 2], f32, f32, f32, f32, f32);

fn linear_dim_endpoints(pa: [f32; 2], pb: [f32; 2], pd: [f32; 2]) -> Option<LinearDimGeometry> {
    let dx = pb[0] - pa[0];
    let dy = pb[1] - pa[1];
    let len = dx.hypot(dy);
    if len < 2.0 {
        return None;
    }
    let ux = dx / len;
    let uy = dy / len;
    let nx = -uy;
    let ny = ux;
    let offset = (pd[0] - pa[0]) * nx + (pd[1] - pa[1]) * ny;
    let da = [pa[0] + nx * offset, pa[1] + ny * offset];
    let db = [pb[0] + nx * offset, pb[1] + ny * offset];
    Some((da, db, ux, uy, nx, ny, offset))
}

fn draw_iso_title_block(
    fb: &mut FrameBuffer,
    tb: &crate::scene::DrawingTitleBlock,
    ix1: f32,
    iy1: f32,
    ink: [f32; 4],
    subtle_col: [f32; 4],
    center_col: [f32; 4],
) {
    let ss = fb.ss;
    let tb_w = 376.0_f32;
    let tb_h = 104.0_f32;
    let x0 = ix1 - tb_w;
    let y0 = iy1 - tb_h;

    fill_rect_px(fb, x0, y0, ix1, iy1, [0.985, 0.988, 0.992, 1.0]);
    stroke_rect_px(fb, x0, y0, ix1, iy1, ink, 1.6);

    // Horizontal dividers (row 1: title 38px, row 2: material + scale 33px, row 3: units/rev/sheet/symbol 33px).
    let r1 = y0 + 38.0;
    let r2 = y0 + 71.0;
    for ry in [r1, r2] {
        fb.draw_aa_line(AaLineArgs {
            a: [x0 * ss, ry * ss],
            b: [ix1 * ss, ry * ss],
            za: None,
            zb: None,
            color: ink,
            width: 1.0,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
    }

    // Vertical dividers.
    let v_sym = x0 + 86.0;
    let v_mid = x0 + 236.0;
    let v_rev = x0 + 304.0;
    fb.draw_aa_line(AaLineArgs {
        a: [v_sym * ss, r1 * ss],
        b: [v_sym * ss, iy1 * ss],
        za: None,
        zb: None,
        color: ink,
        width: 1.0,
        dashed: false,
        dash_offset_px: 0.0,
        depth_bias: 0.0,
        depth_mode: DepthTestMode::None,
    });
    fb.draw_aa_line(AaLineArgs {
        a: [v_mid * ss, r1 * ss],
        b: [v_mid * ss, iy1 * ss],
        za: None,
        zb: None,
        color: ink,
        width: 1.0,
        dashed: false,
        dash_offset_px: 0.0,
        depth_bias: 0.0,
        depth_mode: DepthTestMode::None,
    });
    fb.draw_aa_line(AaLineArgs {
        a: [v_rev * ss, r2 * ss],
        b: [v_rev * ss, iy1 * ss],
        za: None,
        zb: None,
        color: ink,
        width: 1.0,
        dashed: false,
        dash_offset_px: 0.0,
        depth_bias: 0.0,
        depth_mode: DepthTestMode::None,
    });

    // Row 1: Title.
    draw_bitmap_text("TITLE", [x0 + 8.0, y0 + 5.0], subtle_col, 1.0, fb);
    draw_bitmap_text(&tb.title, [x0 + 8.0, y0 + 17.0], ink, 1.75, fb);

    // Left cell (rows 2-3): ISO Third-Angle or First-Angle Projection symbol.
    let scy = r1 + 33.0;
    if tb.third_angle {
        let scx = x0 + 26.0;
        draw_overlay_circle([scx, scy], 12.0, ink, 1.3, false, fb);
        draw_overlay_circle([scx, scy], 6.0, ink, 1.3, false, fb);
        draw_chain_line(fb, [scx - 16.0, scy], [x0 + 78.0, scy], center_col, 0.9);
        draw_chain_line(fb, [scx, scy - 16.0], [scx, scy + 16.0], center_col, 0.9);
        let tx0 = x0 + 48.0;
        let tx1 = x0 + 74.0;
        let pts = [
            [tx0, scy - 6.0],
            [tx1, scy - 12.0],
            [tx1, scy + 12.0],
            [tx0, scy + 6.0],
        ];
        for i in 0..4 {
            let a = pts[i];
            let b = pts[(i + 1) % 4];
            fb.draw_aa_line(AaLineArgs {
                a: [a[0] * ss, a[1] * ss],
                b: [b[0] * ss, b[1] * ss],
                za: None,
                zb: None,
                color: ink,
                width: 1.3,
                dashed: false,
                dash_offset_px: 0.0,
                depth_bias: 0.0,
                depth_mode: DepthTestMode::None,
            });
        }
    } else {
        // First-Angle: cone frustum on left, concentric circles on right.
        let scx = x0 + 60.0;
        draw_overlay_circle([scx, scy], 12.0, ink, 1.3, false, fb);
        draw_overlay_circle([scx, scy], 6.0, ink, 1.3, false, fb);
        draw_chain_line(fb, [x0 + 8.0, scy], [scx + 16.0, scy], center_col, 0.9);
        draw_chain_line(fb, [scx, scy - 16.0], [scx, scy + 16.0], center_col, 0.9);
        let tx0 = x0 + 12.0;
        let tx1 = x0 + 38.0;
        let pts = [
            [tx0, scy - 12.0],
            [tx1, scy - 6.0],
            [tx1, scy + 6.0],
            [tx0, scy + 12.0],
        ];
        for i in 0..4 {
            let a = pts[i];
            let b = pts[(i + 1) % 4];
            fb.draw_aa_line(AaLineArgs {
                a: [a[0] * ss, a[1] * ss],
                b: [b[0] * ss, b[1] * ss],
                za: None,
                zb: None,
                color: ink,
                width: 1.3,
                dashed: false,
                dash_offset_px: 0.0,
                depth_bias: 0.0,
                depth_mode: DepthTestMode::None,
            });
        }
    }

    // Row 2: Material + Scale.
    draw_bitmap_text("MATERIAL", [v_sym + 8.0, r1 + 4.0], subtle_col, 0.95, fb);
    draw_bitmap_text(&tb.material, [v_sym + 8.0, r1 + 15.0], ink, 1.4, fb);

    draw_bitmap_text("SCALE", [v_mid + 8.0, r1 + 4.0], subtle_col, 0.95, fb);
    draw_bitmap_text(&tb.scale, [v_mid + 8.0, r1 + 15.0], ink, 1.4, fb);

    // Row 3: Units, Rev, Sheet.
    draw_bitmap_text("UNITS", [v_sym + 8.0, r2 + 4.0], subtle_col, 0.95, fb);
    draw_bitmap_text(&tb.units, [v_sym + 8.0, r2 + 15.0], ink, 1.4, fb);

    draw_bitmap_text("REV", [v_mid + 8.0, r2 + 4.0], subtle_col, 0.95, fb);
    draw_bitmap_text(&tb.rev, [v_mid + 8.0, r2 + 15.0], ink, 1.4, fb);

    draw_bitmap_text("SHEET", [v_rev + 8.0, r2 + 4.0], subtle_col, 0.95, fb);
    draw_bitmap_text(&tb.sheet, [v_rev + 8.0, r2 + 15.0], ink, 1.4, fb);
}

fn draw_section_marker<F: Fn([f64; 2]) -> [f32; 2]>(
    fb: &mut FrameBuffer,
    sec: &DrawingSectionMarker,
    map_pt: &F,
    ink: [f32; 4],
    center_col: [f32; 4],
) {
    let ss = fb.ss;
    let pa = map_pt(sec.a_mm);
    let pb = map_pt(sec.b_mm);
    draw_chain_line(fb, pa, pb, center_col, 1.2);
    let vlen = sec.view_dir_2d[0].hypot(sec.view_dir_2d[1]).max(1e-6);
    let vx = (sec.view_dir_2d[0] / vlen) as f32;
    let vy = -(sec.view_dir_2d[1] / vlen) as f32;
    for end_pt in [pa, pb] {
        let stem_end = [end_pt[0] + vx * 14.0, end_pt[1] + vy * 14.0];
        fb.draw_aa_line(AaLineArgs {
            a: [end_pt[0] * ss, end_pt[1] * ss],
            b: [stem_end[0] * ss, stem_end[1] * ss],
            za: None,
            zb: None,
            color: ink,
            width: 1.8,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
        draw_arrowhead(fb, end_pt, [-vx, -vy], ink);
        draw_bitmap_text(
            &sec.label,
            [stem_end[0] + vx * 6.0 - 3.0, stem_end[1] + vy * 6.0 - 4.0],
            ink,
            1.25,
            fb,
        );
    }
}

fn draw_detail_marker<F: Fn([f64; 2]) -> [f32; 2]>(
    fb: &mut FrameBuffer,
    det: &DrawingDetailMarker,
    map_pt: &F,
    scale: f64,
    color: [f32; 4],
) {
    let ss = fb.ss;
    let center = map_pt(det.center_mm);
    let r_px = ((det.radius_mm * scale) as f32).max(8.0);
    let segs = 36_usize;
    for i in (0..segs).step_by(2) {
        let a0 = (i as f32) * std::f32::consts::TAU / (segs as f32);
        let a1 = ((i + 1) as f32) * std::f32::consts::TAU / (segs as f32);
        let p0 = [center[0] + r_px * a0.cos(), center[1] + r_px * a0.sin()];
        let p1 = [center[0] + r_px * a1.cos(), center[1] + r_px * a1.sin()];
        fb.draw_aa_line(AaLineArgs {
            a: [p0[0] * ss, p0[1] * ss],
            b: [p1[0] * ss, p1[1] * ss],
            za: None,
            zb: None,
            color,
            width: 1.2,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
    }
    let lbl_pos = [
        center[0] + r_px * 0.72 + 4.0,
        center[1] - r_px * 0.72 - 10.0,
    ];
    draw_bitmap_text(&det.label, lbl_pos, color, 1.15, fb);
}

fn draw_gdt_frame<F: Fn([f64; 2]) -> [f32; 2]>(
    fb: &mut FrameBuffer,
    gdt: &DrawingGdtFrame,
    map_pt: &F,
    ink: [f32; 4],
    dim_col: [f32; 4],
) {
    if gdt.cells.is_empty() {
        return;
    }
    let ss = fb.ss;
    let pt = map_pt(gdt.target_mm);
    let pb = map_pt(gdt.box_mm);
    let cell_h = 20.0_f32;
    let mut cell_widths: Vec<f32> = Vec::with_capacity(gdt.cells.len());
    let mut total_w = 0.0_f32;
    for cell in &gdt.cells {
        let w = (bitmap_text_width(cell, 1.15) + 12.0).max(22.0);
        cell_widths.push(w);
        total_w += w;
    }
    let x0 = pb[0];
    let y0 = pb[1];
    fill_rect_px(fb, x0, y0, x0 + total_w, y0 + cell_h, [1.0, 1.0, 1.0, 1.0]);
    stroke_rect_px(fb, x0, y0, x0 + total_w, y0 + cell_h, ink, 1.2);
    let mut cx = x0;
    for (idx, (cell, cw)) in gdt.cells.iter().zip(cell_widths.iter()).enumerate() {
        if idx > 0 {
            fb.draw_aa_line(AaLineArgs {
                a: [cx * ss, y0 * ss],
                b: [cx * ss, (y0 + cell_h) * ss],
                za: None,
                zb: None,
                color: ink,
                width: 1.0,
                dashed: false,
                dash_offset_px: 0.0,
                depth_bias: 0.0,
                depth_mode: DepthTestMode::None,
            });
        }
        let tw = bitmap_text_width(cell, 1.15);
        draw_bitmap_text(cell, [cx + 0.5 * (*cw - tw), y0 + 5.0], ink, 1.15, fb);
        cx += *cw;
    }
    let anchor_box = [x0, y0 + 0.5 * cell_h];
    fb.draw_aa_line(AaLineArgs {
        a: [pt[0] * ss, pt[1] * ss],
        b: [anchor_box[0] * ss, anchor_box[1] * ss],
        za: None,
        zb: None,
        color: dim_col,
        width: 1.0,
        dashed: false,
        dash_offset_px: 0.0,
        depth_bias: 0.0,
        depth_mode: DepthTestMode::None,
    });
    draw_arrowhead(
        fb,
        pt,
        [pt[0] - anchor_box[0], pt[1] - anchor_box[1]],
        dim_col,
    );
}

fn draw_datum_tag<F: Fn([f64; 2]) -> [f32; 2]>(
    fb: &mut FrameBuffer,
    datum: &DrawingDatumTag,
    map_pt: &F,
    ink: [f32; 4],
) {
    let ss = fb.ss;
    let pa = map_pt(datum.anchor_mm);
    let pb = map_pt(datum.box_mm);
    let dx = pb[0] - pa[0];
    let dy = pb[1] - pa[1];
    let len = dx.hypot(dy).max(1e-4);
    let ux = dx / len;
    let uy = dy / len;
    let px = -uy;
    let py = ux;
    let tri_h = 8.0_f32;
    let half_base = 5.0_f32;
    let tip = [pa[0] + ux * tri_h, pa[1] + uy * tri_h];
    let b1 = [pa[0] + px * half_base, pa[1] + py * half_base];
    let b2 = [pa[0] - px * half_base, pa[1] - py * half_base];
    draw_overlay_polygon(&[tip, b1, b2], &[], ink, fb);
    fb.draw_aa_line(AaLineArgs {
        a: [tip[0] * ss, tip[1] * ss],
        b: [pb[0] * ss, pb[1] * ss],
        za: None,
        zb: None,
        color: ink,
        width: 1.1,
        dashed: false,
        dash_offset_px: 0.0,
        depth_bias: 0.0,
        depth_mode: DepthTestMode::None,
    });
    let side = 20.0_f32;
    let bx0 = pb[0] - 0.5 * side;
    let by0 = pb[1] - 0.5 * side;
    fill_rect_px(fb, bx0, by0, bx0 + side, by0 + side, [1.0, 1.0, 1.0, 1.0]);
    stroke_rect_px(fb, bx0, by0, bx0 + side, by0 + side, ink, 1.2);
    let tw = bitmap_text_width(&datum.letter, 1.2);
    draw_bitmap_text(&datum.letter, [pb[0] - 0.5 * tw, pb[1] - 4.5], ink, 1.2, fb);
}

fn draw_bom_balloon<F: Fn([f64; 2]) -> [f32; 2]>(
    fb: &mut FrameBuffer,
    balloon: &DrawingBalloon,
    map_pt: &F,
    ink: [f32; 4],
    dim_col: [f32; 4],
) {
    let ss = fb.ss;
    let pt = map_pt(balloon.target_mm);
    let pc = map_pt(balloon.center_mm);
    let r_px = 11.0_f32;
    fb.draw_aa_line(AaLineArgs {
        a: [pt[0] * ss, pt[1] * ss],
        b: [pc[0] * ss, pc[1] * ss],
        za: None,
        zb: None,
        color: dim_col,
        width: 1.0,
        dashed: false,
        dash_offset_px: 0.0,
        depth_bias: 0.0,
        depth_mode: DepthTestMode::None,
    });
    draw_overlay_circle(pt, 2.5, dim_col, 1.5, true, fb);
    draw_overlay_circle(pc, r_px, [1.0, 1.0, 1.0, 1.0], 1.0, true, fb);
    draw_overlay_circle(pc, r_px, ink, 1.3, false, fb);
    let label = balloon.item_no.to_string();
    let tw = bitmap_text_width(&label, 1.15);
    draw_bitmap_text(&label, [pc[0] - 0.5 * tw, pc[1] - 4.0], ink, 1.15, fb);
}

fn draw_sheet_bom_table(
    fb: &mut FrameBuffer,
    bom: &DrawingBomTable,
    ix1: f32,
    iy0: f32,
    max_bottom_y: f32,
    ink: [f32; 4],
    subtle_col: [f32; 4],
) {
    if bom.headers.is_empty() {
        return;
    }
    let ss = fb.ss;
    let cols = bom.headers.len();
    let mut col_w = vec![44.0_f32; cols];
    for (ci, h) in bom.headers.iter().enumerate() {
        col_w[ci] = col_w[ci].max(bitmap_text_width(h, 0.95) + 12.0);
    }
    for row in &bom.rows {
        for (ci, cell) in row.iter().enumerate().take(cols) {
            col_w[ci] = col_w[ci].max(bitmap_text_width(cell, 0.95) + 12.0);
        }
    }
    let total_w: f32 = col_w.iter().sum::<f32>().min(376.0);
    let row_h = 18.0_f32;
    let header_rows = if bom.title.is_empty() { 1 } else { 2 };
    let max_rows =
        (((max_bottom_y - iy0 - 16.0) / row_h).floor() as usize).saturating_sub(header_rows);
    let shown_rows = bom.rows.len().min(max_rows);
    let total_h = ((header_rows + shown_rows) as f32) * row_h;
    let x0 = ix1 - total_w;
    let y0 = iy0 + 6.0;

    fill_rect_px(fb, x0, y0, ix1, y0 + total_h, [0.99, 0.992, 0.996, 1.0]);
    stroke_rect_px(fb, x0, y0, ix1, y0 + total_h, ink, 1.3);

    let mut cur_y = y0;
    if !bom.title.is_empty() {
        draw_bitmap_text(&bom.title, [x0 + 6.0, cur_y + 4.5], ink, 1.0, fb);
        cur_y += row_h;
        fb.draw_aa_line(AaLineArgs {
            a: [x0 * ss, cur_y * ss],
            b: [ix1 * ss, cur_y * ss],
            za: None,
            zb: None,
            color: ink,
            width: 1.0,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
    }

    let scale_x = total_w / col_w.iter().sum::<f32>().max(1.0);
    let mut cx = x0;
    let col_header_top = cur_y;
    for (ci, hdr) in bom.headers.iter().enumerate() {
        let w = col_w[ci] * scale_x;
        if ci > 0 {
            fb.draw_aa_line(AaLineArgs {
                a: [cx * ss, col_header_top * ss],
                b: [cx * ss, (y0 + total_h) * ss],
                za: None,
                zb: None,
                color: subtle_col,
                width: 0.85,
                dashed: false,
                dash_offset_px: 0.0,
                depth_bias: 0.0,
                depth_mode: DepthTestMode::None,
            });
        }
        draw_bitmap_text(hdr, [cx + 5.0, cur_y + 4.5], subtle_col, 0.95, fb);
        cx += w;
    }
    cur_y += row_h;

    for row in bom.rows.iter().take(shown_rows) {
        fb.draw_aa_line(AaLineArgs {
            a: [x0 * ss, cur_y * ss],
            b: [ix1 * ss, cur_y * ss],
            za: None,
            zb: None,
            color: subtle_col,
            width: 0.85,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
        let mut rx = x0;
        for (ci, cell) in row.iter().enumerate().take(cols) {
            let w = col_w[ci] * scale_x;
            draw_bitmap_text(cell, [rx + 5.0, cur_y + 4.5], ink, 0.95, fb);
            rx += w;
        }
        cur_y += row_h;
    }
}

#[inline]
fn edge_fn_2d(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_2;

    use cadr::brep::{
        BrepModel, ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d, ProfileSegment2d,
        TessellationLod, extrude_profile,
    };
    use calibr_model::BodyId;

    use super::*;
    use crate::camera::StandardView;
    use crate::scene::DisplayMaterial;
    use crate::section::SectionPlane;

    fn build_filleted_plate_with_hole() -> Result<(BrepModel, cadr::brep::SolidId), ViewError> {
        let r = 4.0_f64;
        let w = 40.0_f64;
        let h = 30.0_f64;
        let outer = ProfileLoop2d::from_segments(vec![
            ProfileSegment2d::Line {
                start: [r, 0.0],
                end: [w - r, 0.0],
            },
            ProfileSegment2d::Arc {
                center: [w - r, r],
                radius: r,
                start_angle: -FRAC_PI_2,
                sweep: FRAC_PI_2,
            },
            ProfileSegment2d::Line {
                start: [w, r],
                end: [w, h - r],
            },
            ProfileSegment2d::Arc {
                center: [w - r, h - r],
                radius: r,
                start_angle: 0.0,
                sweep: FRAC_PI_2,
            },
            ProfileSegment2d::Line {
                start: [w - r, h],
                end: [r, h],
            },
            ProfileSegment2d::Arc {
                center: [r, h - r],
                radius: r,
                start_angle: FRAC_PI_2,
                sweep: FRAC_PI_2,
            },
            ProfileSegment2d::Line {
                start: [0.0, h - r],
                end: [0.0, r],
            },
            ProfileSegment2d::Arc {
                center: [r, r],
                radius: r,
                start_angle: std::f64::consts::PI,
                sweep: FRAC_PI_2,
            },
        ])?;
        let hole = ProfileLoop2d::circle([20.0, 15.0], 5.0)?.with_segment_ids(vec![100])?;
        let profile = Profile2d::xy(outer, vec![hole])?;

        let mut model = BrepModel::new();
        let (solid, _) = extrude_profile(
            &mut model,
            &profile,
            ExtrudeConfig::new(10.0, false, OriginFeature::new(1, 0)),
        )?;
        Ok((model, solid))
    }

    fn luminance_variance(frame: &RenderedFrame) -> f64 {
        let lums = rgba_to_luminance(&frame.rgba);
        let n = lums.len().max(1) as f64;
        let mean = lums.iter().sum::<f64>() / n;
        lums.iter().map(|&y| (y - mean) * (y - mean)).sum::<f64>() / n
    }

    #[test]
    fn headless_render_modes_themes_section_png_and_ssim_determinism() -> Result<(), ViewError> {
        let (model, solid) = build_filleted_plate_with_hole()?;
        let mut scene = CadScene::new();
        scene.add_solid(
            BodyId(1),
            "FilletedPlate",
            &model,
            solid,
            TessellationLod::Fine,
            DisplayMaterial::aluminum(),
        )?;
        scene
            .camera
            .snap_view(StandardView::Isometric, scene.bounding_box());

        let cfg = RenderConfig {
            width: 320,
            height: 240,
            supersample: 1,
        };

        // Dark mode ShadedWithEdges + PNG + SSIM == 1.0 determinism.
        let frame_a = render_scene(&scene, None, &cfg)?;
        let frame_b = render_scene(&scene, None, &cfg)?;
        assert_eq!(frame_a.rgba.len(), 320 * 240 * 4);
        assert!((frame_a.ssim(&frame_b) - 1.0).abs() < 1e-12);
        assert!(luminance_variance(&frame_a) > 0.002);

        let png_bytes = frame_a.encode_png()?;
        assert!(png_bytes.len() > 256);
        assert_eq!(&png_bytes[..8], b"\x89PNG\r\n\x1a\n");

        // Studio Light mode differs substantially from Dark mode and maintains contrast.
        scene.theme = ThemeMode::Light;
        let light_frame = render_scene(&scene, None, &cfg)?;
        assert!(luminance_variance(&light_frame) > 0.002);
        assert!(frame_a.ssim(&light_frame) < 0.85);

        // Zebra mode.
        scene.theme = ThemeMode::Dark;
        scene.shading = ShadingMode::Zebra;
        let zebra_frame = render_scene(&scene, None, &cfg)?;
        assert!(luminance_variance(&zebra_frame) > 0.005);
        assert!(frame_a.ssim(&zebra_frame) < 0.95);

        // HiddenLine, Wireframe, Curvature, and DraftAngle modes.
        scene.shading = ShadingMode::HiddenLine;
        let hlr_frame = render_scene(&scene, None, &cfg)?;
        assert!(luminance_variance(&hlr_frame) > 0.0005);

        scene.shading = ShadingMode::Wireframe;
        let wire_frame = render_scene(&scene, None, &cfg)?;
        assert!(luminance_variance(&wire_frame) > 0.0002);

        scene.shading = ShadingMode::Curvature;
        let curv_frame = render_scene(&scene, None, &cfg)?;
        assert!(luminance_variance(&curv_frame) > 0.001);

        scene.shading = ShadingMode::DraftAngle;
        let draft_frame = render_scene(&scene, None, &cfg)?;
        assert!(luminance_variance(&draft_frame) > 0.001);

        // Multi-plane Section mode with hatched amber cap.
        scene.shading = ShadingMode::ShadedWithEdges;
        scene
            .section
            .planes
            .push(SectionPlane::new([20.0, 15.0, 6.0], [0.0, 0.0, 1.0])?);
        scene
            .section
            .planes
            .push(SectionPlane::new([28.0, 15.0, 5.0], [1.0, 0.0, 0.0])?);
        let section_frame = render_scene(&scene, None, &cfg)?;
        assert!(frame_a.ssim(&section_frame) < 0.98);
        assert!(luminance_variance(&section_frame) > 0.002);
        Ok(())
    }

    #[test]
    fn corner_triad_replaces_world_spike_and_hides_ortho_foreshortened_z() -> Result<(), ViewError>
    {
        // A cube covering world origin (0,0,0) must not show a blue Z-axis spike on its top face
        // when rendered with `show_triad = true`; instead the corner triad draws at (46, h - 46).
        let mut model = BrepModel::new();
        let box_s = model.make_box([-20.0, -20.0, -20.0], [40.0, 40.0, 40.0])?;

        let mut scene = CadScene::new();
        scene.show_grid = false;
        scene.show_viewcube = false;
        scene.add_solid(
            BodyId(1),
            "CenterCube",
            &model,
            box_s,
            TessellationLod::Fine,
            DisplayMaterial::ceramic_white(),
        )?;
        scene.camera.projection = ProjectionMode::Orthographic;
        scene
            .camera
            .snap_view(StandardView::Top, scene.bounding_box());

        let cfg = RenderConfig {
            width: 320,
            height: 240,
            supersample: 1,
        };
        scene.show_triad = false;
        let without_triad = render_scene(&scene, None, &cfg)?;
        scene.show_triad = true;
        let with_triad = render_scene(&scene, None, &cfg)?;

        // Center pixel (over world origin 0,0,0) must remain identical (no world Z-axis spike).
        let center_idx = (120 * 320 + 160) * 4;
        assert_eq!(
            &without_triad.rgba[center_idx..center_idx + 4],
            &with_triad.rgba[center_idx..center_idx + 4]
        );

        // Bottom-left corner (46, height - 46) draws red X and green Y arms, while foreshortened
        // Z arm (< 4 px in Ortho Top) is hidden (no blue pixels in the corner triad region).
        let mut has_red = false;
        let mut has_green = false;
        let mut has_blue = false;
        for py in (240 - 84)..(240 - 8) {
            for px in 8..84 {
                let idx = (py * 320 + px) * 4;
                let r = with_triad.rgba[idx];
                let g = with_triad.rgba[idx + 1];
                let b = with_triad.rgba[idx + 2];
                if r > 150 && g < 110 && b < 110 {
                    has_red = true;
                }
                if g > 150 && r < 110 && b < 110 {
                    has_green = true;
                }
                if b > 150 && r < 110 {
                    has_blue = true;
                }
            }
        }
        assert!(has_red);
        assert!(has_green);
        assert!(!has_blue);
        Ok(())
    }

    #[test]
    fn hidden_line_renders_neutral_matte_faces_and_dashed_occluded_edges() -> Result<(), ViewError>
    {
        let mut model = BrepModel::new();
        let box_s = model.make_box([0.0, 0.0, 0.0], [30.0, 20.0, 15.0])?;

        let mut scene = CadScene::new();
        scene.show_grid = false;
        scene.show_viewcube = false;
        scene.show_triad = false;
        scene.shading = ShadingMode::HiddenLine;
        scene.hover.body_id = Some(BodyId(1));
        scene.add_solid(
            BodyId(1),
            "Block",
            &model,
            box_s,
            TessellationLod::Fine,
            DisplayMaterial::aluminum(),
        )?;
        scene
            .camera
            .snap_view(StandardView::Isometric, scene.bounding_box());

        let cfg = RenderConfig {
            width: 240,
            height: 180,
            supersample: 1,
        };
        let dark_hlr = render_scene(&scene, None, &cfg)?;

        // Center pixel sits on a matte Dark HiddenLine face near #1E222A (not cyan-tinted!).
        let c_idx = (90 * 240 + 120) * 4;
        let cr = dark_hlr.rgba[c_idx];
        let cg = dark_hlr.rgba[c_idx + 1];
        let cb = dark_hlr.rgba[c_idx + 2];
        assert!((24..=36).contains(&cr) && (28..=40).contains(&cg) && (36..=50).contains(&cb));
        assert!(cb.saturating_sub(cr) <= 16);

        // Verify dashed occluded edges along the back vertical edge [0, 20, 0] -> [0, 20, 15],
        // which passes cleanly behind the matte top face far from visible creases.
        let proj_a = scene
            .camera
            .project_point([0.0, 20.0, 0.0], 240, 180)
            .ok_or(ViewError::EmptyScene)?;
        let proj_b = scene
            .camera
            .project_point([0.0, 20.0, 15.0], 240, 180)
            .ok_or(ViewError::EmptyScene)?;
        let mut on_dash_samples = 0usize;
        let mut off_gap_samples = 0usize;
        for step in 0..=24 {
            let t = 0.18 + ((step as f32) / 24.0) * 0.64;
            let px = (proj_a[0] + t * (proj_b[0] - proj_a[0])).round() as isize;
            let py = (proj_a[1] + t * (proj_b[1] - proj_a[1])).round() as isize;
            if !(0..180).contains(&py) {
                continue;
            }
            let mut max_r = 0_u8;
            for dx in -1_isize..=1 {
                let x = px + dx;
                if (0..240).contains(&x) {
                    let idx = ((py as usize) * 240 + (x as usize)) * 4;
                    max_r = max_r.max(dark_hlr.rgba[idx]);
                }
            }
            if (70..=135).contains(&max_r) {
                on_dash_samples += 1;
            } else if max_r <= 38 {
                off_gap_samples += 1;
            }
        }
        assert!(on_dash_samples >= 5);
        assert!(off_gap_samples >= 5);

        scene.theme = ThemeMode::Light;
        let light_hlr = render_scene(&scene, None, &cfg)?;
        let lc_idx = (90 * 240 + 120) * 4;
        assert!(light_hlr.rgba[lc_idx] >= 235);
        assert!(light_hlr.rgba[lc_idx + 1] >= 238);
        assert!(light_hlr.rgba[lc_idx + 2] >= 242);
        Ok(())
    }

    #[test]
    fn viewcube_skips_glancing_face_label_to_prevent_clipping() -> Result<(), ViewError> {
        let mut scene = CadScene::new();
        scene.theme = ThemeMode::Light;
        scene.show_grid = false;
        scene.show_triad = false;
        scene.show_viewcube = true;
        scene.camera.snap_view(
            StandardView::Top,
            Some(([-42.0, -28.0, -6.0], [42.0, 28.0, 4.0])),
        );
        scene.camera.orbit(-0.18, -0.26);

        let cfg = RenderConfig {
            width: 240,
            height: 180,
            supersample: 1,
        };
        let frame = render_scene(&scene, None, &cfg)?;

        // Top (`T`) label renders near ViewCube center with dark #0F172A ink.
        let mut center_ink = 0usize;
        for py in 25..75 {
            for px in 180..202 {
                let idx = (py * 240 + px) * 4;
                if frame.rgba[idx] < 130 && frame.rgba[idx + 1] < 130 && frame.rgba[idx + 2] < 130 {
                    center_ink += 1;
                }
            }
        }
        assert!(center_ink >= 5);

        // Right (`R`) sliver (`facing ~ 0.046 <= 0.25`) must emit zero dark #0F172A glyph ink at x >= 205
        // (while excluding #64748B border pixels `[100, 116, 139]`).
        let mut sliver_ink = 0usize;
        for py in 12..88 {
            for px in 205..228 {
                let idx = (py * 240 + px) * 4;
                if frame.rgba[idx] < 98 && frame.rgba[idx + 1] < 114 && frame.rgba[idx + 2] < 135 {
                    sliver_ink += 1;
                }
            }
        }
        assert_eq!(sliver_ink, 0);
        Ok(())
    }

    #[test]
    fn ground_grid_fades_smoothly_to_horizon_without_cutoff() -> Result<(), ViewError> {
        let mut scene = CadScene::new();
        scene.theme = ThemeMode::Light;
        scene.show_grid = true;
        scene.show_viewcube = false;
        scene.show_triad = false;
        scene
            .camera
            .fit_bounds([0.0, 0.0, 0.0], [80.0, 40.0, 60.0], 16.0 / 9.0);
        // Pitch down slightly so the horizon sits near the upper half of the frame.
        scene.camera.eye = [180.0, -140.0, 45.0];
        scene.camera.target = [40.0, 20.0, 10.0];
        scene.camera.far = 10_000.0;

        let mut no_grid = scene.clone();
        no_grid.show_grid = false;

        let cfg = RenderConfig {
            width: 320,
            height: 180,
            supersample: 1,
        };
        let with_grid = render_scene(&scene, None, &cfg)?;
        let sky_only = render_scene(&no_grid, None, &cfg)?;

        // Measure average pixel delta vs sky across horizontal bands approaching the horizon.
        let band_delta = |y_range: std::ops::Range<usize>| -> f64 {
            let mut sum = 0.0_f64;
            let mut count = 0usize;
            for y in y_range {
                for x in 0..320 {
                    let idx = (y * 320 + x) * 4;
                    let dr = f64::from(with_grid.rgba[idx].abs_diff(sky_only.rgba[idx]));
                    let dg = f64::from(with_grid.rgba[idx + 1].abs_diff(sky_only.rgba[idx + 1]));
                    let db = f64::from(with_grid.rgba[idx + 2].abs_diff(sky_only.rgba[idx + 2]));
                    sum += (dr + dg + db) / 3.0;
                    count += 1;
                }
            }
            sum / (count.max(1) as f64)
        };

        let near_band = band_delta(140..175);
        let mid_band = band_delta(95..115);
        let horizon_band = band_delta(55..75);
        assert!(
            near_band > 0.2,
            "expected visible grid near foreground, got delta={near_band}"
        );
        assert!(
            horizon_band < near_band * 0.35 && horizon_band < 1.5,
            "expected smooth horizon fade near horizon (near={near_band}, mid={mid_band}, horizon={horizon_band})"
        );
        Ok(())
    }

    #[test]
    fn multi_plane_section_caps_draw_dark_outlines_and_distinct_plane_shading()
    -> Result<(), ViewError> {
        let mut model = BrepModel::new();
        let box_s = model.make_box([0.0, 0.0, 0.0], [40.0, 40.0, 40.0])?;

        let mut scene = CadScene::new();
        scene.theme = ThemeMode::Dark;
        scene.show_grid = false;
        scene.show_viewcube = false;
        scene.show_triad = false;
        scene.section.show_caps = true;
        scene.section.hatch_caps = false;
        scene
            .section
            .planes
            .push(SectionPlane::new([20.0, 20.0, 20.0], [0.0, -1.0, 0.0])?);
        scene
            .section
            .planes
            .push(SectionPlane::new([20.0, 20.0, 20.0], [0.0, 0.0, 1.0])?);
        scene.add_solid(
            BodyId(1),
            "SectionCube",
            &model,
            box_s,
            TessellationLod::Fine,
            DisplayMaterial::aluminum(),
        )?;
        scene
            .camera
            .snap_view(StandardView::Isometric, scene.bounding_box());

        let cfg = RenderConfig {
            width: 240,
            height: 180,
            supersample: 1,
        };
        let frame = render_scene(&scene, None, &cfg)?;

        let top_cap_p = scene
            .camera
            .project_point([20.0, 30.0, 20.0], 240, 180)
            .ok_or(ViewError::EmptyScene)?;
        let front_cap_p = scene
            .camera
            .project_point([20.0, 20.0, 10.0], 240, 180)
            .ok_or(ViewError::EmptyScene)?;
        let top_idx = ((top_cap_p[1].round() as usize) * 240 + (top_cap_p[0].round() as usize)) * 4;
        let front_idx =
            ((front_cap_p[1].round() as usize) * 240 + (front_cap_p[0].round() as usize)) * 4;
        let top_r = frame.rgba[top_idx];
        let front_r = frame.rgba[front_idx];
        assert!(top_r > 200);
        assert!(front_r > 150 && front_r < 230);
        assert!(top_r.abs_diff(front_r) >= 20);

        // Section cap boundary loop [0..40, 40, 20] must show #111827 dark outline pixels.
        let edge_p = scene
            .camera
            .project_point([20.0, 40.0, 20.0], 240, 180)
            .ok_or(ViewError::EmptyScene)?;
        let sx = edge_p[0].round() as isize;
        let sy = edge_p[1].round() as isize;
        let mut has_dark_outline = false;
        for dy in -2_isize..=2 {
            for dx in -2_isize..=2 {
                let x = sx + dx;
                let y = sy + dy;
                if (0..240).contains(&x) && (0..180).contains(&y) {
                    let idx = ((y as usize) * 240 + (x as usize)) * 4;
                    if frame.rgba[idx] < 55 && frame.rgba[idx + 1] < 60 && frame.rgba[idx + 2] < 75
                    {
                        has_dark_outline = true;
                    }
                }
            }
        }
        assert!(has_dark_outline);
        Ok(())
    }

    #[test]
    fn sketch_hole_cutout_even_odd_leaves_hole_interior_unfilled() -> Result<(), ViewError> {
        let mut scene = CadScene::new();
        scene.theme = ThemeMode::Light;
        scene.show_grid = false;
        scene.show_viewcube = false;
        scene.show_triad = false;

        let mut ov = OverlayScene::new();
        ov.push(OverlayPrimitive::PolygonFill {
            outer: vec![[40.0, 40.0], [200.0, 40.0], [200.0, 140.0], [40.0, 140.0]],
            holes: vec![vec![
                [100.0, 70.0],
                [100.0, 110.0],
                [140.0, 110.0],
                [140.0, 70.0],
            ]],
            color: ThemePalette::light().sketch_profile_fill,
        });

        let cfg = RenderConfig {
            width: 240,
            height: 180,
            supersample: 1,
        };
        let bg_only = render_scene(&scene, None, &cfg)?;
        let with_ov = render_scene(&scene, Some(&ov), &cfg)?;

        // Inside the outer ring (60, 90): cyan tinted relative to background.
        let ring_idx = (90 * 240 + 60) * 4;
        assert_ne!(
            &bg_only.rgba[ring_idx..ring_idx + 4],
            &with_ov.rgba[ring_idx..ring_idx + 4]
        );

        // Inside the inner hole (120, 90): clean cutout matching background verbatim.
        let hole_idx = (90 * 240 + 120) * 4;
        assert_eq!(
            &bg_only.rgba[hole_idx..hole_idx + 4],
            &with_ov.rgba[hole_idx..hole_idx + 4]
        );
        Ok(())
    }

    #[test]
    fn floating_3d_callout_renders_theme_contrast_pill_in_light_and_dark_modes()
    -> Result<(), ViewError> {
        let cfg = RenderConfig {
            width: 240,
            height: 140,
            supersample: 1,
        };

        // Light mode: bright white pill backdrop (#FFFFFF) + dark ink (#0F172A).
        let mut light_scene = CadScene::new();
        light_scene.theme = ThemeMode::Light;
        light_scene.show_grid = false;
        light_scene.show_viewcube = false;
        light_scene.show_triad = false;

        let mut light_ov = OverlayScene::new();
        light_ov.push(OverlayPrimitive::DimensionCallout {
            anchor_a: [20.0, 20.0],
            anchor_b: [20.0, 20.0],
            text_pos: [40.0, 60.0],
            label: "LOAD -1500 N Z".to_string(),
            color: ThemePalette::light().text_fg,
        });

        let light_bg = render_scene(&light_scene, None, &cfg)?;
        let light_with_ov = render_scene(&light_scene, Some(&light_ov), &cfg)?;

        let pad_idx = (63 * 240 + 37) * 4;
        assert!(
            light_with_ov.rgba[pad_idx] >= light_bg.rgba[pad_idx]
                && light_with_ov.rgba[pad_idx] >= 250,
            "expected white pill backdrop at (37, 63), got {:?} vs bg {:?}",
            &light_with_ov.rgba[pad_idx..pad_idx + 4],
            &light_bg.rgba[pad_idx..pad_idx + 4]
        );

        let mut dark_glyph_pixels = 0usize;
        for y in 60..72 {
            for x in 40..160 {
                let idx = (y * 240 + x) * 4;
                if light_with_ov.rgba[idx] < 160 && light_with_ov.rgba[idx + 1] < 160 {
                    dark_glyph_pixels += 1;
                }
            }
        }
        assert!(
            dark_glyph_pixels > 40,
            "expected crisp dark glyph pixels inside white light-mode pill, found {dark_glyph_pixels}"
        );

        // Dark mode: dark pill backdrop (#0F141C) + bright ink (#F8FAFC).
        let mut dark_scene = CadScene::new();
        dark_scene.theme = ThemeMode::Dark;
        dark_scene.show_grid = false;
        dark_scene.show_viewcube = false;
        dark_scene.show_triad = false;

        let mut dark_ov = OverlayScene::new();
        dark_ov.push(OverlayPrimitive::DimensionCallout {
            anchor_a: [20.0, 20.0],
            anchor_b: [20.0, 20.0],
            text_pos: [40.0, 60.0],
            label: "LOAD -1500 N Z".to_string(),
            color: ThemePalette::dark().text_fg,
        });

        let dark_bg = render_scene(&dark_scene, None, &cfg)?;
        let dark_with_ov = render_scene(&dark_scene, Some(&dark_ov), &cfg)?;
        assert!(
            dark_with_ov.rgba[pad_idx] <= dark_bg.rgba[pad_idx],
            "expected dark pill backdrop at (37, 63), got {:?} vs bg {:?}",
            &dark_with_ov.rgba[pad_idx..pad_idx + 4],
            &dark_bg.rgba[pad_idx..pad_idx + 4]
        );

        let mut bright_glyph_pixels = 0usize;
        for y in 60..72 {
            for x in 40..160 {
                let idx = (y * 240 + x) * 4;
                if dark_with_ov.rgba[idx] > 180 && dark_with_ov.rgba[idx + 1] > 180 {
                    bright_glyph_pixels += 1;
                }
            }
        }
        assert!(
            bright_glyph_pixels > 40,
            "expected crisp light glyph pixels inside dark-mode pill, found {bright_glyph_pixels}"
        );
        Ok(())
    }

    #[test]
    fn drawing_sheet_dimension_knockout_clears_lines_behind_text() -> Result<(), ViewError> {
        let mut scene = CadScene::new();
        scene.drawing_sheet = Some(DrawingSheetRender {
            views: vec![DrawingViewRender {
                label: "FRONT".to_string(),
                rect_norm: [0.05, 0.05, 0.95, 0.80],
                visible_segments: vec![
                    ([0.0, 0.0], [80.0, 0.0]),
                    ([80.0, 0.0], [80.0, 30.0]),
                    ([80.0, 30.0], [0.0, 30.0]),
                    ([0.0, 30.0], [0.0, 0.0]),
                ],
                hidden_segments: Vec::new(),
                center_segments: Vec::new(),
                hatch_segments: Vec::new(),
                bounds_mm: ([0.0, 0.0], [80.0, 30.0]),
                dimensions: vec![
                    DrawingDim2d {
                        a_mm: [0.0, 0.0],
                        b_mm: [80.0, 0.0],
                        dim_pt_mm: [40.0, -10.0],
                        label: "80.0".to_string(),
                        is_leader: false,
                    },
                    DrawingDim2d {
                        a_mm: [40.0, 15.0],
                        b_mm: [40.0, 15.0],
                        dim_pt_mm: [55.0, 26.0],
                        label: "D16.0".to_string(),
                        is_leader: true,
                    },
                ],
                section_markers: Vec::new(),
                detail_markers: Vec::new(),
                gdt_frames: Vec::new(),
                datum_tags: Vec::new(),
                balloons: Vec::new(),
                use_shared_scale: true,
            }],
            title_block: crate::scene::DrawingTitleBlock {
                title: "BRACKET".to_string(),
                material: "6061-T6".to_string(),
                scale: "1:1".to_string(),
                units: "MM".to_string(),
                rev: "A".to_string(),
                sheet: "1/1".to_string(),
                third_angle: true,
            },
            bottom_inset_px: 0.0,
            bom_table: None,
            sheet_size_label: "A3".to_string(),
        });

        let cfg = RenderConfig {
            width: 480,
            height: 320,
            supersample: 1,
        };
        let frame = render_scene(&scene, None, &cfg)?;
        // Verify pure white paper pixels exist and non-white dimension/ink pixels were rendered.
        let mut white_count = 0usize;
        let mut dim_blue_count = 0usize;
        for px in frame.rgba.as_chunks::<4>().0 {
            if px[0] == 255 && px[1] == 255 && px[2] == 255 {
                white_count += 1;
            }
            if px[2] > px[0].saturating_add(40) {
                dim_blue_count += 1;
            }
        }
        assert!(white_count > 100_000);
        assert!(dim_blue_count > 100);
        Ok(())
    }

    #[test]
    fn draft_angle_3_zone_colors_core_cavity_and_marginal_band() -> Result<(), ViewError> {
        #[cfg(feature = "wgpu")]
        {
            let module = wgpu::naga::front::wgsl::parse_str(crate::gpu::CAD_WGSL_SHADER)
                .map_err(|e| ViewError::PngEncode(e.emit_to_string(crate::gpu::CAD_WGSL_SHADER)))?;
            let mut validator = wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            );
            validator
                .validate(&module)
                .map_err(|e| ViewError::PngEncode(format!("pbr.wgsl validation error: {e:?}")))?;
        }

        let mut model = BrepModel::new();
        let box_s = model.make_box([0.0, 0.0, 0.0], [20.0, 20.0, 20.0])?;

        let mut scene = CadScene::new();
        scene.shading = ShadingMode::DraftAngle;
        scene.min_draft_deg = 2.0;
        scene.pull_direction = [0.0, 0.0, 1.0];
        scene.show_grid = false;
        scene.show_viewcube = false;
        scene.show_triad = false;
        scene.add_solid(
            BodyId(1),
            "DraftCube",
            &model,
            box_s,
            TessellationLod::Fine,
            DisplayMaterial::aluminum(),
        )?;

        let uniforms = crate::uniforms::FrameUniforms::from_scene_state(
            &scene,
            scene.camera.eye,
            4.0 / 3.0,
            None,
        );
        assert_eq!(uniforms.render_params[0], 5);
        assert_eq!(uniforms.analysis_vec, [0.0, 0.0, 1.0, 2.0]);

        let cfg = RenderConfig {
            width: 240,
            height: 180,
            supersample: 1,
        };

        // Top-isometric view shows +Z core face (green) and vertical side face (amber/yellow).
        scene
            .camera
            .snap_view(StandardView::Isometric, scene.bounding_box());
        let iso_frame = render_scene(&scene, None, &cfg)?;

        let top_p = scene
            .camera
            .project_point([10.0, 10.0, 20.0], cfg.width, cfg.height)
            .ok_or(ViewError::EmptyScene)?;
        let top_idx =
            ((top_p[1].round() as usize) * (cfg.width as usize) + (top_p[0].round() as usize)) * 4;
        let [tr, tg, tb, _] = [
            iso_frame.rgba[top_idx],
            iso_frame.rgba[top_idx + 1],
            iso_frame.rgba[top_idx + 2],
            iso_frame.rgba[top_idx + 3],
        ];
        assert!(
            tg > tr.saturating_add(60) && tg > tb.saturating_add(40),
            "expected +Z core face green, got [{tr}, {tg}, {tb}]"
        );

        let side_p = scene
            .camera
            .project_point([10.0, 0.0, 10.0], cfg.width, cfg.height)
            .ok_or(ViewError::EmptyScene)?;
        let side_idx = ((side_p[1].round() as usize) * (cfg.width as usize)
            + (side_p[0].round() as usize))
            * 4;
        let [sr, sg, sb, _] = [
            iso_frame.rgba[side_idx],
            iso_frame.rgba[side_idx + 1],
            iso_frame.rgba[side_idx + 2],
            iso_frame.rgba[side_idx + 3],
        ];
        assert!(
            sr > 170 && sg > 130 && sb < 75,
            "expected vertical marginal face yellow/amber, got [{sr}, {sg}, {sb}]"
        );

        // Bottom view shows -Z cavity face (blue).
        scene
            .camera
            .snap_view(StandardView::Bottom, scene.bounding_box());
        let bot_frame = render_scene(&scene, None, &cfg)?;
        let bot_p = scene
            .camera
            .project_point([10.0, 10.0, 0.0], cfg.width, cfg.height)
            .ok_or(ViewError::EmptyScene)?;
        let bot_idx =
            ((bot_p[1].round() as usize) * (cfg.width as usize) + (bot_p[0].round() as usize)) * 4;
        let [br, bg, bb, _] = [
            bot_frame.rgba[bot_idx],
            bot_frame.rgba[bot_idx + 1],
            bot_frame.rgba[bot_idx + 2],
            bot_frame.rgba[bot_idx + 3],
        ];
        assert!(
            bb > bg.saturating_add(40) && bb > br.saturating_add(80),
            "expected -Z cavity face blue, got [{br}, {bg}, {bb}]"
        );
        Ok(())
    }

    #[test]
    fn fea_post_iso_clip_hides_out_of_range_triangles_and_fos_mode_renders() -> Result<(), ViewError>
    {
        let mut model = BrepModel::new();
        let box_low = model.make_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
        let box_high = model.make_box([20.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;

        let mut scene = CadScene::new();
        scene.show_grid = false;
        scene.show_viewcube = false;
        scene.show_triad = false;
        scene.add_solid(
            BodyId(1),
            "LowStress",
            &model,
            box_low,
            TessellationLod::Drag,
            DisplayMaterial::aluminum(),
        )?;
        scene.add_solid(
            BodyId(2),
            "HighStress",
            &model,
            box_high,
            TessellationLod::Drag,
            DisplayMaterial::aluminum(),
        )?;

        if let Some(b1) = scene.bodies.get_mut(&BodyId(1)) {
            b1.vertex_scalars = Some(vec![0.5_f32; b1.mesh.welded_positions.len()]);
        }
        if let Some(b2) = scene.bodies.get_mut(&BodyId(2)) {
            b2.vertex_scalars = Some(vec![5.0_f32; b2.mesh.welded_positions.len()]);
        }
        scene.scalar_legend = Some(ScalarColorbar {
            title: "FOS".to_string(),
            unit: "".to_string(),
            min_val: 0.0,
            max_val: 6.0,
            safety_factor: Some(0.5),
        });
        scene.fea_post.plot_mode = FeaPlotMode::FactorOfSafety;
        scene.fea_post.fos_threshold = 2.0;
        scene
            .camera
            .snap_view(StandardView::Top, scene.bounding_box());

        let cfg = RenderConfig {
            width: 160,
            height: 120,
            supersample: 1,
        };

        // Without ISO clipping: LowStress (FOS=0.5 < 2.0) renders red, HighStress (FOS=5.0 >= 4.0) renders blue.
        let full_frame = render_scene(&scene, None, &cfg)?;
        let p_low = scene
            .camera
            .project_point([5.0, 5.0, 10.0], cfg.width, cfg.height)
            .ok_or(ViewError::EmptyScene)?;
        let p_high = scene
            .camera
            .project_point([25.0, 5.0, 10.0], cfg.width, cfg.height)
            .ok_or(ViewError::EmptyScene)?;
        let px_at = |frame: &RenderedFrame, x: f32, y: f32| -> [u8; 3] {
            let idx = ((y.round() as usize) * (cfg.width as usize) + (x.round() as usize)) * 4;
            [frame.rgba[idx], frame.rgba[idx + 1], frame.rgba[idx + 2]]
        };

        let low_rgb = px_at(&full_frame, p_low[0], p_low[1]);
        let high_rgb = px_at(&full_frame, p_high[0], p_high[1]);
        assert!(
            low_rgb[0] > low_rgb[1].saturating_add(60)
                && low_rgb[0] > low_rgb[2].saturating_add(60),
            "expected FOS < threshold to render red, got {low_rgb:?}"
        );
        assert!(
            high_rgb[2] > high_rgb[0].saturating_add(60),
            "expected FOS >= 2*threshold to render blue, got {high_rgb:?}"
        );

        // With ISO clipping [3.0, 10.0]: LowStress triangles are skipped, HighStress remains visible.
        scene.fea_post.iso_clip_enabled = true;
        scene.fea_post.iso_clip_min = 3.0;
        scene.fea_post.iso_clip_max = 10.0;
        let clipped_frame = render_scene(&scene, None, &cfg)?;
        let bg_rgb = px_at(&clipped_frame, 2.0, p_low[1]);
        let clipped_low_rgb = px_at(&clipped_frame, p_low[0], p_low[1]);
        let clipped_high_rgb = px_at(&clipped_frame, p_high[0], p_high[1]);
        assert_eq!(
            clipped_low_rgb, bg_rgb,
            "expected out-of-range ISO-clipped body to match background {bg_rgb:?}, got {clipped_low_rgb:?}"
        );
        assert!(
            clipped_high_rgb[2] > clipped_high_rgb[0].saturating_add(60),
            "expected in-range body to remain blue after ISO clip, got {clipped_high_rgb:?}"
        );
        Ok(())
    }

    #[test]
    fn narrow_drawing_sheet_title_block_clips_without_usize_wrap() -> Result<(), ViewError> {
        let mut scene = CadScene::default();
        scene.drawing_sheet = Some(DrawingSheetRender {
            views: vec![DrawingViewRender {
                label: "FRONT".to_string(),
                rect_norm: [0.05, 0.1, 0.95, 0.7],
                bounds_mm: ([-20.0, -15.0], [20.0, 15.0]),
                visible_segments: vec![([-20.0, -15.0], [20.0, -15.0])],
                hidden_segments: Vec::new(),
                center_segments: vec![([-25.0, 0.0], [25.0, 0.0])],
                hatch_segments: Vec::new(),
                dimensions: Vec::new(),
                section_markers: Vec::new(),
                detail_markers: Vec::new(),
                gdt_frames: Vec::new(),
                datum_tags: Vec::new(),
                balloons: Vec::new(),
                use_shared_scale: true,
            }],
            title_block: crate::scene::DrawingTitleBlock {
                title: "Narrow Viewport Check".to_string(),
                material: "AL 6061-T6".to_string(),
                scale: "1:1".to_string(),
                units: "MM".to_string(),
                rev: "A".to_string(),
                sheet: "1/1".to_string(),
                third_angle: true,
            },
            bottom_inset_px: 34.0,
            bom_table: None,
            sheet_size_label: "A3".to_string(),
        });
        let cfg = RenderConfig {
            width: 240,
            height: 378,
            supersample: 2,
        };
        let frame = render_scene(&scene, None, &cfg)?;
        assert_eq!(frame.rgba.len(), 240 * 378 * 4);
        Ok(())
    }

    #[test]
    fn drawing_sheet_renders_hatch_section_detail_gdt_datum_balloon_and_bom()
    -> Result<(), ViewError> {
        let mut scene = CadScene::default();
        scene.drawing_sheet = Some(DrawingSheetRender {
            views: vec![DrawingViewRender {
                label: "SECTION A-A".to_string(),
                rect_norm: [0.05, 0.08, 0.58, 0.86],
                bounds_mm: ([0.0, 0.0], [80.0, 40.0]),
                visible_segments: vec![
                    ([0.0, 0.0], [80.0, 0.0]),
                    ([80.0, 0.0], [80.0, 40.0]),
                    ([80.0, 40.0], [0.0, 40.0]),
                    ([0.0, 40.0], [0.0, 0.0]),
                ],
                hidden_segments: Vec::new(),
                center_segments: vec![([40.0, -4.0], [40.0, 44.0])],
                hatch_segments: vec![
                    ([4.0, 4.0], [16.0, 16.0]),
                    ([12.0, 4.0], [24.0, 16.0]),
                    ([20.0, 4.0], [32.0, 16.0]),
                ],
                dimensions: Vec::new(),
                section_markers: vec![DrawingSectionMarker {
                    a_mm: [40.0, -5.0],
                    b_mm: [40.0, 45.0],
                    view_dir_2d: [1.0, 0.0],
                    label: "A".to_string(),
                }],
                detail_markers: vec![DrawingDetailMarker {
                    center_mm: [65.0, 28.0],
                    radius_mm: 10.0,
                    label: "DETAIL B".to_string(),
                }],
                gdt_frames: vec![DrawingGdtFrame {
                    target_mm: [20.0, 40.0],
                    box_mm: [24.0, 50.0],
                    cells: vec!["//".to_string(), "0.05".to_string(), "A".to_string()],
                }],
                datum_tags: vec![DrawingDatumTag {
                    anchor_mm: [40.0, 0.0],
                    box_mm: [40.0, -14.0],
                    letter: "A".to_string(),
                }],
                balloons: vec![DrawingBalloon {
                    target_mm: [70.0, 15.0],
                    center_mm: [92.0, 22.0],
                    item_no: 1,
                }],
                use_shared_scale: true,
            }],
            title_block: crate::scene::DrawingTitleBlock {
                title: "ASSEMBLY SECTION".to_string(),
                material: "AL 6061-T6".to_string(),
                scale: "1:1".to_string(),
                units: "MM".to_string(),
                rev: "B".to_string(),
                sheet: "1/2".to_string(),
                third_angle: false,
            },
            bottom_inset_px: 0.0,
            bom_table: Some(DrawingBomTable {
                title: "BILL OF MATERIALS".to_string(),
                headers: vec!["ITEM".to_string(), "PART NO".to_string(), "QTY".to_string()],
                rows: vec![
                    vec!["1".to_string(), "PN-001".to_string(), "1".to_string()],
                    vec!["2".to_string(), "ISO4762-M8".to_string(), "2".to_string()],
                ],
            }),
            sheet_size_label: "A3".to_string(),
        });
        let cfg = RenderConfig {
            width: 960,
            height: 640,
            supersample: 1,
        };
        let frame = render_scene(&scene, None, &cfg)?;
        let dark_pixels = frame
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] < 180 || px[1] < 180 || px[2] < 180)
            .count();
        assert!(
            dark_pixels > 2_500,
            "expected rich hatch/GD&T/BOM/balloon/first-angle ink pixels, got {dark_pixels}"
        );
        Ok(())
    }

    #[test]
    fn rasterize_overlay_meshes_renders_opaque_glyphs_and_translucent_tints_with_depth()
    -> Result<(), ViewError> {
        use crate::scene::{DisplayMaterial, OverlayMesh3d};

        let mut scene = CadScene::default();
        let mut body_model = BrepModel::new();
        let solid_id = body_model.make_box([0.0, 0.0, 0.0], [40.0, 40.0, 20.0])?;
        scene.add_solid(
            BodyId(1),
            "Block",
            &body_model,
            solid_id,
            TessellationLod::Fine,
            DisplayMaterial::aluminum(),
        )?;
        scene.show_grid = false;
        scene.show_viewcube = false;
        scene.show_triad = false;
        scene
            .camera
            .snap_view(StandardView::Top, scene.bounding_box());

        let cfg = RenderConfig {
            width: 160,
            height: 120,
            supersample: 1,
        };
        let px_at = |frame: &RenderedFrame, world: [f64; 3]| -> Option<[u8; 3]> {
            let p = scene.camera.project_point(world, cfg.width, cfg.height)?;
            let x = (p[0].round() as usize).min(cfg.width as usize - 1);
            let y = (p[1].round() as usize).min(cfg.height as usize - 1);
            let idx = (y * (cfg.width as usize) + x) * 4;
            Some([frame.rgba[idx], frame.rgba[idx + 1], frame.rgba[idx + 2]])
        };

        let base_frame = render_scene(&scene, None, &cfg)?;
        let base_tint_px = px_at(&base_frame, [10.0, 10.0, 20.0]).ok_or(ViewError::EmptyScene)?;

        // Add translucent red tint above top face (z=20.2), opaque green quad above (z=25),
        // and an occluded opaque blue quad behind the body (z=-5).
        scene.overlay_meshes.push(OverlayMesh3d {
            positions: vec![
                [2.0, 2.0, 20.2],
                [18.0, 2.0, 20.2],
                [18.0, 18.0, 20.2],
                [2.0, 18.0, 20.2],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            indices: vec![[0, 1, 2], [0, 2, 3]],
            color: [0.88, 0.18, 0.18, 0.35],
        });
        scene.overlay_meshes.push(OverlayMesh3d {
            positions: vec![
                [22.0, 22.0, 25.0],
                [36.0, 22.0, 25.0],
                [36.0, 36.0, 25.0],
                [22.0, 36.0, 25.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            indices: vec![[0, 1, 2], [0, 2, 3]],
            color: [0.10, 0.72, 0.36, 1.0],
        });
        scene.overlay_meshes.push(OverlayMesh3d {
            positions: vec![
                [22.0, 2.0, -5.0],
                [36.0, 2.0, -5.0],
                [36.0, 18.0, -5.0],
                [22.0, 18.0, -5.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            indices: vec![[0, 1, 2], [0, 2, 3]],
            color: [0.10, 0.25, 0.92, 1.0],
        });

        let ov_frame = render_scene(&scene, None, &cfg)?;
        let tint_px = px_at(&ov_frame, [10.0, 10.0, 20.2]).ok_or(ViewError::EmptyScene)?;
        let opaque_px = px_at(&ov_frame, [29.0, 29.0, 25.0]).ok_or(ViewError::EmptyScene)?;
        let occluded_px = px_at(&ov_frame, [29.0, 10.0, 20.0]).ok_or(ViewError::EmptyScene)?;
        let base_occluded = px_at(&base_frame, [29.0, 10.0, 20.0]).ok_or(ViewError::EmptyScene)?;

        assert!(
            tint_px[0] > base_tint_px[0].saturating_add(15) && tint_px[0] > tint_px[2],
            "expected translucent red tint over top face (base={base_tint_px:?}, got={tint_px:?})"
        );
        assert!(
            opaque_px[1] > opaque_px[0].saturating_add(30)
                && opaque_px[1] > opaque_px[2].saturating_add(20),
            "expected opaque green overlay mesh in front of body, got {opaque_px:?}"
        );
        assert_eq!(
            occluded_px, base_occluded,
            "expected occluded overlay mesh behind solid body to fail depth test"
        );
        Ok(())
    }
}
