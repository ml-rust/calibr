//! Antialiased Orlo Mono TrueType text engine for software and GPU viewport overlays.

use std::sync::LazyLock;

use ab_glyph::{Font, FontRef, PxScale, ScaleFont, point};

/// Bundled Orlo Mono variable TrueType font bytes (`wght` 100–900, SIL OFL 1.1).
pub const ORLO_MONO_VARIABLE_TTF: &[u8] = include_bytes!("../assets/OrloMono[wght].ttf");

static ORLO_MONO_FONT: LazyLock<Option<FontRef<'static>>> =
    LazyLock::new(|| FontRef::try_from_slice(ORLO_MONO_VARIABLE_TTF).ok());

fn orlo_mono_font() -> Option<&'static FontRef<'static>> {
    ORLO_MONO_FONT.as_ref()
}

/// Converts a legacy 5×7 bitmap scale factor into an Orlo Mono em pixel size.
pub(crate) fn legacy_scale_to_font_px(scale: f32) -> f32 {
    (scale * 10.5).max(9.0)
}

/// Measures the `(advance_width, line_height)` in pixels of `text` rendered in Orlo Mono at
/// `font_size_px`.
pub(crate) fn measure_orlo_mono(text: &str, font_size_px: f32) -> (f32, f32) {
    if text.is_empty() {
        return (0.0, 0.0);
    }
    let px = font_size_px.max(1.0);
    if let Some(font) = orlo_mono_font() {
        let scaled = font.as_scaled(PxScale::from(px));
        let mut pen_x = 0.0_f32;
        let mut prev = None;
        for ch in text.chars() {
            let gid = font.glyph_id(ch);
            if let Some(p) = prev {
                pen_x += scaled.kern(p, gid);
            }
            pen_x += scaled.h_advance(gid);
            prev = Some(gid);
        }
        return (pen_x, scaled.ascent() - scaled.descent());
    }
    ((text.chars().count() as f32) * px * 0.57, px)
}

/// Rasterizes `text` in Orlo Mono at `font_size_px` with `origin_px` as the top-left of the text
/// box, invoking `plot(px, py, coverage)` for each covered pixel (`coverage > 0.01`).
pub(crate) fn rasterize_orlo_mono_pixels(
    text: &str,
    origin_px: [f32; 2],
    font_size_px: f32,
    mut plot: impl FnMut(i32, i32, f32),
) {
    if text.is_empty() {
        return;
    }
    let Some(font) = orlo_mono_font() else {
        return;
    };
    let px = font_size_px.max(1.0);
    let scale = PxScale::from(px);
    let scaled = font.as_scaled(scale);
    let baseline_y = origin_px[1] + scaled.ascent();
    let mut pen_x = origin_px[0];
    let mut prev = None;

    for ch in text.chars() {
        let gid = font.glyph_id(ch);
        if let Some(p) = prev {
            pen_x += scaled.kern(p, gid);
        }
        let glyph = gid.with_scale_and_position(scale, point(pen_x, baseline_y));
        if let Some(outlined) = font.outline_glyph(glyph) {
            let bb = outlined.px_bounds();
            let base_x = bb.min.x.floor() as i32;
            let base_y = bb.min.y.floor() as i32;
            outlined.draw(|gx, gy, cov| {
                if cov > 0.01 {
                    plot(base_x + gx as i32, base_y + gy as i32, cov.clamp(0.0, 1.0));
                }
            });
        }
        pen_x += scaled.h_advance(gid);
        prev = Some(gid);
    }
}

/// Rasterizes `text` in Orlo Mono into horizontal coverage runs `(x0, y0, x1, y1, avg_cov)` for
/// compact antialiased GPU 2D overlay quads.
#[cfg(any(feature = "wgpu", test))]
pub(crate) fn rasterize_orlo_mono_runs(
    text: &str,
    origin_px: [f32; 2],
    font_size_px: f32,
    mut emit_run: impl FnMut(f32, f32, f32, f32, f32),
) {
    if text.is_empty() {
        return;
    }
    let Some(font) = orlo_mono_font() else {
        return;
    };
    let px = font_size_px.max(1.0);
    let scale = PxScale::from(px);
    let scaled = font.as_scaled(scale);
    let baseline_y = origin_px[1] + scaled.ascent();
    let mut pen_x = origin_px[0];
    let mut prev = None;

    for ch in text.chars() {
        let gid = font.glyph_id(ch);
        if let Some(p) = prev {
            pen_x += scaled.kern(p, gid);
        }
        let glyph = gid.with_scale_and_position(scale, point(pen_x, baseline_y));
        if let Some(outlined) = font.outline_glyph(glyph) {
            let bb = outlined.px_bounds();
            let w = (bb.width().ceil() as usize).max(1);
            let h = (bb.height().ceil() as usize).max(1);
            let mut buf = vec![0.0_f32; w * h];
            outlined.draw(|gx, gy, cov| {
                let x = gx as usize;
                let y = gy as usize;
                if x < w && y < h {
                    buf[y * w + x] = cov.clamp(0.0, 1.0);
                }
            });
            let base_x = bb.min.x.floor();
            let base_y = bb.min.y.floor();
            for y in 0..h {
                let row = &buf[y * w..(y + 1) * w];
                let mut x = 0usize;
                while x < w {
                    let c0 = row[x];
                    if c0 <= 0.06 {
                        x += 1;
                        continue;
                    }
                    let start = x;
                    let mut sum = c0;
                    x += 1;
                    while x < w && row[x] > 0.06 && (row[x] - c0).abs() < 0.06 {
                        sum += row[x];
                        x += 1;
                    }
                    let avg_cov = (sum / ((x - start) as f32)).clamp(0.0, 1.0);
                    emit_run(
                        base_x + (start as f32),
                        base_y + (y as f32),
                        base_x + (x as f32),
                        base_y + ((y + 1) as f32),
                        avg_cov,
                    );
                }
            }
        }
        pen_x += scaled.h_advance(gid);
        prev = Some(gid);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        measure_orlo_mono, orlo_mono_font, rasterize_orlo_mono_pixels, rasterize_orlo_mono_runs,
    };

    #[test]
    fn orlo_mono_font_loads_and_measures() {
        assert!(orlo_mono_font().is_some());
        let (w, h) = measure_orlo_mono("Min Gap: 16.000 mm", 12.0);
        assert!(w > 0.0, "expected positive width, got {w}");
        assert!(h > 0.0, "expected positive height, got {h}");
        assert_eq!(measure_orlo_mono("", 12.0), (0.0, 0.0));
    }

    #[test]
    fn lowercase_p_has_true_descender_below_uppercase_p() {
        let mut max_y_lower = i32::MIN;
        rasterize_orlo_mono_pixels("p", [0.0, 0.0], 16.0, |_, y, _| {
            max_y_lower = max_y_lower.max(y);
        });
        let mut max_y_upper = i32::MIN;
        rasterize_orlo_mono_pixels("P", [0.0, 0.0], 16.0, |_, y, _| {
            max_y_upper = max_y_upper.max(y);
        });
        assert!(
            max_y_lower > max_y_upper,
            "expected 'p' max_y ({max_y_lower}) > 'P' max_y ({max_y_upper})"
        );
    }

    #[test]
    fn lowercase_m_is_distinct_from_uppercase_m_and_runs_non_empty() {
        let mut lower_pixels = Vec::new();
        rasterize_orlo_mono_pixels("m", [0.0, 0.0], 14.0, |x, y, _| {
            lower_pixels.push((x, y));
        });
        let mut upper_pixels = Vec::new();
        rasterize_orlo_mono_pixels("M", [0.0, 0.0], 14.0, |x, y, _| {
            upper_pixels.push((x, y));
        });
        assert!(!lower_pixels.is_empty());
        assert!(!upper_pixels.is_empty());
        assert_ne!(lower_pixels, upper_pixels);

        let mut run_count = 0usize;
        rasterize_orlo_mono_runs(
            "VON MISES (MPa)",
            [0.0, 0.0],
            12.0,
            |x0, y0, x1, y1, cov| {
                assert!(x1 > x0);
                assert!(y1 > y0);
                assert!(cov > 0.0);
                run_count += 1;
            },
        );
        assert!(run_count > 0, "expected non-empty runs for FEA header");
    }
}
