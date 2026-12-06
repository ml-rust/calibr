//! TrueType font loading and anti-aliased glyph rasterization using `ab_glyph`.

use std::sync::OnceLock;

use ab_glyph::{Font, FontVec, GlyphId, PxScale, ScaleFont, point};
use tiny_skia::PixmapMut;

static SHARED_FONTS: OnceLock<FontSet> = OnceLock::new();

const REGULAR_CANDIDATES: &[&str] = &[
    "/usr/share/fonts/truetype/inter/Inter-Regular.ttf",
    "/usr/share/fonts/opentype/inter/Inter-Regular.otf",
    "/usr/share/fonts/truetype/inter/Inter-Medium.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "C:\\Windows\\Fonts\\segoeui.ttf",
    "C:\\Windows\\Fonts\\arial.ttf",
];

const BOLD_CANDIDATES: &[&str] = &[
    "/usr/share/fonts/truetype/inter/Inter-SemiBold.ttf",
    "/usr/share/fonts/truetype/inter/Inter-Bold.ttf",
    "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf",
    "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:\\Windows\\Fonts\\segoeuib.ttf",
    "C:\\Windows\\Fonts\\arialbd.ttf",
];

const MONO_CANDIDATES: &[&str] = &[
    "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf",
    "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Medium.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "C:\\Windows\\Fonts\\consola.ttf",
];

/// Typographic face variant used across CAD chrome, trees, and tabular numeric readouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum TextStyle {
    /// Clean proportional sans-serif UI text.
    #[default]
    Regular,
    /// Semibold/bold UI section headers and active titles.
    Bold,
    /// Fixed-width tabular numbers, coordinates, CST lines, and digests.
    Mono,
}

/// Measured bounding box `(width, height)` for a rendered line of text in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TextMetrics {
    /// Advance width in pixels.
    pub width: f32,
    /// Line height in pixels (`ascent - descent`).
    pub height: f32,
    /// Baseline offset down from the top of the text box.
    pub ascent: f32,
}

/// Loaded Regular, Bold, and Monospace TrueType fonts with a panic-free fallback renderer.
#[derive(Debug)]
pub struct FontSet {
    regular: Option<FontVec>,
    bold: Option<FontVec>,
    mono: Option<FontVec>,
}

impl FontSet {
    /// Loads system sans, bold, and monospace TrueType fonts from standard OS paths.
    ///
    /// Never panics when font files are absent; falls back across weights and ultimately to
    /// an internal crisp 5x7 geometric ASCII glyph rasterizer.
    pub fn load() -> Self {
        let regular = load_first_font(REGULAR_CANDIDATES);
        let bold = load_first_font(BOLD_CANDIDATES);
        let mono = load_first_font(MONO_CANDIDATES);
        Self {
            regular,
            bold,
            mono,
        }
    }

    fn font_for(&self, style: TextStyle) -> Option<&FontVec> {
        match style {
            TextStyle::Regular => self.regular.as_ref().or(self.bold.as_ref()),
            TextStyle::Bold => self.bold.as_ref().or(self.regular.as_ref()),
            TextStyle::Mono => self.mono.as_ref().or(self.regular.as_ref()),
        }
    }

    /// Measures exact layout width, height, and baseline ascent for `text` at `size_px`.
    pub fn measure(&self, text: &str, size_px: f32, style: TextStyle) -> TextMetrics {
        let size = size_px.max(4.0);
        if text.is_empty() {
            return TextMetrics {
                width: 0.0,
                height: size,
                ascent: size * 0.8,
            };
        }

        if let Some(font) = self.font_for(style) {
            let scaled = font.as_scaled(PxScale::from(size));
            let mut width = 0.0_f32;
            let mut prev: Option<GlyphId> = None;
            for ch in text.chars() {
                let gid = font.glyph_id(ch);
                if let Some(p) = prev {
                    width += scaled.kern(p, gid);
                }
                width += scaled.h_advance(gid);
                prev = Some(gid);
            }
            let height = (scaled.ascent() - scaled.descent()).max(size);
            return TextMetrics {
                width,
                height,
                ascent: scaled.ascent(),
            };
        }

        let cell_w = size * 0.58;
        let step_w = cell_w + (size * 0.10).max(1.0);
        let char_cnt = text.chars().count() as f32;
        TextMetrics {
            width: (char_cnt * step_w).max(0.0),
            height: size,
            ascent: size * 0.82,
        }
    }

    /// Draws anti-aliased `text` onto `pixmap` with top-left `(x, y_top)` in pixels.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_text(
        &self,
        pixmap: &mut PixmapMut<'_>,
        text: &str,
        x: f32,
        y_top: f32,
        size_px: f32,
        color: [u8; 4],
        style: TextStyle,
    ) {
        self.draw_text_in_bounds(
            pixmap,
            text,
            x,
            y_top,
            size_px,
            color,
            style,
            [0.0, 0.0, pixmap.width() as f32, pixmap.height() as f32],
        );
    }

    /// Draws `text` clipped cleanly to `max_width`, appending `"..."` if truncated.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_text_clipped(
        &self,
        pixmap: &mut PixmapMut<'_>,
        text: &str,
        x: f32,
        y_top: f32,
        max_width: f32,
        size_px: f32,
        color: [u8; 4],
        style: TextStyle,
    ) {
        if max_width <= 4.0 || text.is_empty() {
            return;
        }
        let full = self.measure(text, size_px, style);
        if full.width <= max_width {
            self.draw_text(pixmap, text, x, y_top, size_px, color, style);
            return;
        }

        let ellipsis = "...";
        let ell_w = self.measure(ellipsis, size_px, style).width;
        if ell_w >= max_width {
            return;
        }
        let target_w = max_width - ell_w;
        let mut cut_bytes = 0usize;
        for (idx, ch) in text.char_indices() {
            let next_bytes = idx + ch.len_utf8();
            if self.measure(&text[..next_bytes], size_px, style).width > target_w {
                break;
            }
            cut_bytes = next_bytes;
        }
        let truncated = format!("{}{}", &text[..cut_bytes], ellipsis);
        self.draw_text_in_bounds(
            pixmap,
            &truncated,
            x,
            y_top,
            size_px,
            color,
            style,
            [
                x.max(0.0),
                0.0,
                (x + max_width).min(pixmap.width() as f32),
                pixmap.height() as f32,
            ],
        );
    }

    /// Draws anti-aliased `text` clipped inside `clip_rect = [x0, y0, x1, y1]`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_text_in_bounds(
        &self,
        pixmap: &mut PixmapMut<'_>,
        text: &str,
        x: f32,
        y_top: f32,
        size_px: f32,
        color: [u8; 4],
        style: TextStyle,
        clip_rect: [f32; 4],
    ) {
        if text.is_empty() || color[3] == 0 {
            return;
        }
        let size = size_px.max(4.0);
        let pw = pixmap.width() as i32;
        let ph = pixmap.height() as i32;
        let clip_x0 = (clip_rect[0].floor() as i32).max(0);
        let clip_y0 = (clip_rect[1].floor() as i32).max(0);
        let clip_x1 = (clip_rect[2].ceil() as i32).min(pw);
        let clip_y1 = (clip_rect[3].ceil() as i32).min(ph);
        if clip_x0 >= clip_x1 || clip_y0 >= clip_y1 {
            return;
        }

        if let Some(font) = self.font_for(style) {
            let scale = PxScale::from(size);
            let scaled = font.as_scaled(scale);
            let baseline_y = (y_top + scaled.ascent()).round();
            let mut caret_x = x.round();
            let mut prev: Option<GlyphId> = None;
            let buf = pixmap.data_mut();
            let stride_px = pw as usize;

            for ch in text.chars() {
                let gid = font.glyph_id(ch);
                if let Some(p) = prev {
                    caret_x += scaled.kern(p, gid);
                }
                let glyph = gid.with_scale_and_position(scale, point(caret_x.round(), baseline_y));
                if let Some(outlined) = font.outline_glyph(glyph) {
                    let bounds = outlined.px_bounds();
                    let bx = bounds.min.x.floor() as i32;
                    let by = bounds.min.y.floor() as i32;
                    outlined.draw(|gx, gy, cov| {
                        let c = if cov.is_finite() {
                            cov.clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        if c <= 0.0 {
                            return;
                        }
                        let px = bx + (gx as i32);
                        let py = by + (gy as i32);
                        if px >= clip_x0 && px < clip_x1 && py >= clip_y0 && py < clip_y1 {
                            let idx = ((py as usize) * stride_px + (px as usize)) * 4;
                            if idx + 3 < buf.len() {
                                blend_premultiplied_rgba(&mut buf[idx..idx + 4], color, c);
                            }
                        }
                    });
                }
                caret_x += scaled.h_advance(gid);
                prev = Some(gid);
            }
            return;
        }

        draw_fallback_ascii(
            pixmap,
            text,
            x,
            y_top,
            size,
            color,
            [clip_x0, clip_y0, clip_x1, clip_y1],
        );
    }
}

/// Returns a lazily initialized process-wide [`FontSet`] instance.
pub fn shared_fonts() -> &'static FontSet {
    SHARED_FONTS.get_or_init(FontSet::load)
}

/// Measures exact pixel `(width, height)` for `text` using the shared system [`FontSet`].
pub fn measure_text(text: &str, size: f32, style: TextStyle) -> (f32, f32) {
    let m = shared_fonts().measure(text, size, style);
    (m.width, m.height)
}

fn load_first_font(candidates: &[&str]) -> Option<FontVec> {
    for &path in candidates {
        if let Ok(bytes) = std::fs::read(path)
            && let Ok(font) = FontVec::try_from_vec(bytes)
        {
            return Some(font);
        }
    }
    None
}

#[inline]
fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(v: f32) -> f32 {
    let clamped = v.clamp(0.0, 1.0);
    if clamped <= 0.0031308 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn blend_premultiplied_rgba(dst: &mut [u8], src_straight: [u8; 4], coverage: f32) {
    let sr = f32::from(src_straight[0]) / 255.0;
    let sg = f32::from(src_straight[1]) / 255.0;
    let sb = f32::from(src_straight[2]) / 255.0;

    // Gamma-corrected coverage prevents dark-mode stem thinning on small glyphs.
    let src_luma = 0.2126 * sr + 0.7152 * sg + 0.0722 * sb;
    let adj_cov = if src_luma > 0.5 {
        coverage.clamp(0.0, 1.0).powf(0.75)
    } else {
        coverage.clamp(0.0, 1.0)
    };
    let alpha = (f32::from(src_straight[3]) / 255.0) * adj_cov;
    if alpha <= 0.0 {
        return;
    }
    let inv = 1.0 - alpha;

    let da = f32::from(dst[3]) / 255.0;
    let dr_s = if da > 0.0 {
        (f32::from(dst[0]) / 255.0 / da).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dg_s = if da > 0.0 {
        (f32::from(dst[1]) / 255.0 / da).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let db_s = if da > 0.0 {
        (f32::from(dst[2]) / 255.0 / da).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let out_a = (alpha + da * inv).clamp(0.0, 1.0);
    if out_a <= 0.0 {
        return;
    }
    let out_r_lin = (srgb_to_linear(sr) * alpha + srgb_to_linear(dr_s) * da * inv) / out_a;
    let out_g_lin = (srgb_to_linear(sg) * alpha + srgb_to_linear(dg_s) * da * inv) / out_a;
    let out_b_lin = (srgb_to_linear(sb) * alpha + srgb_to_linear(db_s) * da * inv) / out_a;

    let out_r = (linear_to_srgb(out_r_lin) * out_a).clamp(0.0, out_a);
    let out_g = (linear_to_srgb(out_g_lin) * out_a).clamp(0.0, out_a);
    let out_b = (linear_to_srgb(out_b_lin) * out_a).clamp(0.0, out_a);

    dst[0] = (out_r * 255.0 + 0.5) as u8;
    dst[1] = (out_g * 255.0 + 0.5) as u8;
    dst[2] = (out_b * 255.0 + 0.5) as u8;
    dst[3] = (out_a * 255.0 + 0.5) as u8;
}

fn draw_fallback_ascii(
    pixmap: &mut PixmapMut<'_>,
    text: &str,
    x: f32,
    y_top: f32,
    size: f32,
    color: [u8; 4],
    clip: [i32; 4],
) {
    let pw = pixmap.width() as usize;
    let buf = pixmap.data_mut();
    let px_scale = (size / 8.0).max(1.0);
    let step_x = size * 0.66;
    let mut cx = x;

    for ch in text.chars() {
        let rows = fallback_glyph_rows(ch);
        for (ry, row_bits) in rows.iter().enumerate() {
            for rx in 0..5usize {
                if (row_bits >> (4 - rx)) & 1 == 0 {
                    continue;
                }
                let x0 = (cx + (rx as f32) * px_scale).floor() as i32;
                let y0 = (y_top + (ry as f32) * px_scale).floor() as i32;
                let x1 = (cx + ((rx + 1) as f32) * px_scale).ceil() as i32;
                let y1 = (y_top + ((ry + 1) as f32) * px_scale).ceil() as i32;
                for py in y0.max(clip[1])..y1.min(clip[3]) {
                    for px in x0.max(clip[0])..x1.min(clip[2]) {
                        let idx = ((py as usize) * pw + (px as usize)) * 4;
                        if idx + 3 < buf.len() {
                            blend_premultiplied_rgba(&mut buf[idx..idx + 4], color, 0.92);
                        }
                    }
                }
            }
        }
        cx += step_x;
    }
}

const fn fallback_glyph_rows(ch: char) -> [u8; 7] {
    let b = if ch.is_ascii() { ch as u8 } else { b'?' };
    match b.to_ascii_uppercase() {
        b'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        b'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        b'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        b'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        b'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        b'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        b'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        b'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        b'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        b'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        b'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        b'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        b'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        b'O' | b'0' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        b'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        b'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        b'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        b'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        b'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        b'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        b'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        b'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        b'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        b'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        b'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        b'1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        b'3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        b'4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        b'5' => [0x1F, 0x10, 0x10, 0x1E, 0x01, 0x01, 0x1E],
        b'6' => [0x0E, 0x10, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        b'7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        b'8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        b'9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x01, 0x0E],
        b'.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        b',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        b':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        b'-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        b'+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        b'/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        b'=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        b' ' => [0x00; 7],
        _ => [0x0E, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04],
    }
}
