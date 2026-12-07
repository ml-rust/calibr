//! Pure-Rust headless screenshot capture for Calibr Studio via `DioxusDocument`,
//! `blitz-paint`, `anyrender_vello_cpu`, and `png`.

use std::sync::Arc;

use anyrender::ImageRenderer as _;
use anyrender_vello_cpu::VelloCpuImageRenderer;
use blitz_dom::Document as _;
use blitz_traits::shell::{ColorScheme, Viewport};
use calibr::view::ThemeMode;
use dioxus_native::prelude::VirtualDom;
use dioxus_native::{DioxusDocument, DocumentConfig};

use crate::components::{StudioRoot, StudioRootProps};
use crate::error::AppError;
use crate::state::{InitialStudioState, LayoutMetrics, StudioState, compute_layout};

/// Default logical width in pixels for studio documentation screenshots.
pub const DEFAULT_SHOT_WIDTH: u32 = 1440;

/// Default logical height in pixels for studio documentation screenshots.
pub const DEFAULT_SHOT_HEIGHT: u32 = 900;

/// Default HiDPI pixel scale factor for crisp Retina documentation screenshots.
pub const DEFAULT_SHOT_SCALE: f32 = 2.0;

const INTER_REGULAR_TTF: &[u8] = include_bytes!("../assets/fonts/Inter-Regular.ttf");
const INTER_MEDIUM_TTF: &[u8] = include_bytes!("../assets/fonts/Inter-Medium.ttf");
const JETBRAINS_MONO_TTF: &[u8] = include_bytes!("../assets/fonts/JetBrainsMono-Regular.ttf");

/// Builds a Parley [`blitz_dom::FontContext`] preloaded with bundled Inter and JetBrains Mono.
pub fn build_bundled_font_ctx() -> blitz_dom::FontContext {
    let mut font_ctx = blitz_dom::FontContext::new();
    for bytes in [INTER_REGULAR_TTF, INTER_MEDIUM_TTF, JETBRAINS_MONO_TTF] {
        font_ctx
            .collection
            .register_fonts(peniko::Blob::new(Arc::new(bytes)), None);
    }
    font_ctx
}

/// Renders `state` headlessly at `scale` through `DioxusDocument` + `VelloCpuImageRenderer`
/// into straight-alpha RGBA8 pixels (`phys_w * phys_h * 4` bytes).
///
/// # Errors
///
/// Returns [`AppError::Render`] if dimensions or `scale` are invalid or exceed `u16::MAX`.
pub fn render_state_rgba8_scaled(
    state: &StudioState,
    width: u32,
    height: u32,
    scale: f32,
) -> Result<(Vec<u8>, u32, u32, LayoutMetrics), AppError> {
    if width == 0 || height == 0 || !scale.is_finite() || scale <= 0.0 {
        return Err(AppError::Render(format!(
            "screenshot dimensions and scale must be positive, got {width}x{height}@{scale}"
        )));
    }
    let phys_w = ((width as f32) * scale).round() as u32;
    let phys_h = ((height as f32) * scale).round() as u32;
    if phys_w == 0 || phys_h == 0 || phys_w > u32::from(u16::MAX) || phys_h > u32::from(u16::MAX) {
        return Err(AppError::Render(format!(
            "scaled screenshot dimensions exceed u16::MAX, got {phys_w}x{phys_h}"
        )));
    }

    let metrics = compute_layout(state, width, height);
    let mut owned = state.clone();
    owned.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);

    let vdom = VirtualDom::new_with_props(
        StudioRoot,
        StudioRootProps {
            initial_state: InitialStudioState(Arc::new(owned)),
        },
    );

    let color_scheme = match state.theme {
        ThemeMode::Dark => ColorScheme::Dark,
        ThemeMode::Light => ColorScheme::Light,
    };

    let config = DocumentConfig {
        viewport: Some(Viewport::new(phys_w, phys_h, scale, color_scheme)),
        font_ctx: Some(build_bundled_font_ctx()),
        ..Default::default()
    };

    let mut doc = DioxusDocument::new(vdom, config);
    doc.initial_build();
    doc.resolve_and_settle(0.0, None);

    let mut renderer = VelloCpuImageRenderer::new(phys_w, phys_h);
    let mut rgba = Vec::new();
    renderer.render_to_vec(
        |painter| {
            let mut inner = doc.inner.borrow_mut();
            blitz_paint::paint_scene(painter, &mut inner, f64::from(scale), phys_w, phys_h, 0, 0);
        },
        &mut rgba,
    );

    unpremultiply_rgba8(&mut rgba);
    Ok((rgba, phys_w, phys_h, metrics))
}

/// Renders `state` headlessly at `1.0x` scale into straight-alpha RGBA8 pixels.
///
/// # Errors
///
/// Returns [`AppError::Render`] if `width` or `height` is zero or exceeds `u16::MAX`.
pub fn render_state_rgba8(
    state: &StudioState,
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, LayoutMetrics), AppError> {
    let (rgba, _pw, _ph, metrics) = render_state_rgba8_scaled(state, width, height, 1.0)?;
    Ok((rgba, metrics))
}

/// Renders `state` headlessly at HiDPI `2.0x` scale and encodes an 8-bit RGBA PNG byte vector.
///
/// # Errors
///
/// Returns [`AppError::Render`] if rendering or PNG encoding fails.
pub fn render_state_png(
    state: &StudioState,
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, LayoutMetrics), AppError> {
    let (rgba, phys_w, phys_h, metrics) =
        render_state_rgba8_scaled(state, width, height, DEFAULT_SHOT_SCALE)?;
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, phys_w, phys_h);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|err| AppError::Render(format!("PNG header error: {err}")))?;
        writer
            .write_image_data(&rgba)
            .map_err(|err| AppError::Render(format!("PNG data error: {err}")))?;
    }
    Ok((out, metrics))
}

/// Converts premultiplied RGBA8 pixels in-place to straight-alpha RGBA8.
fn unpremultiply_rgba8(rgba: &mut [u8]) {
    for px in rgba.as_chunks_mut::<4>().0 {
        let a = px[3];
        if a > 0 && a < 255 {
            let a16 = u16::from(a);
            let half = a16 / 2;
            px[0] = ((u16::from(px[0]) * 255 + half) / a16).min(255) as u8;
            px[1] = ((u16::from(px[1]) * 255 + half) / a16).min(255) as u8;
            px[2] = ((u16::from(px[2]) * 255 + half) / a16).min(255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::{render_state_png, render_state_rgba8};
    use crate::error::AppError;
    use crate::scenes::all_shots;

    #[test]
    fn renders_a01_and_b01_headlessly_into_non_blank_pngs() -> Result<(), AppError> {
        let shots = all_shots()?;
        for target_id in ["A01_dark_bracket", "B01_startup_dark"] {
            let shot = shots
                .iter()
                .find(|s| s.id == target_id)
                .ok_or_else(|| AppError::Render(format!("missing {target_id}")))?;

            let (rgba, _metrics) = render_state_rgba8(&shot.state, 640, 400)?;
            assert_eq!(rgba.len(), 640 * 400 * 4);

            let distinct_colors: BTreeSet<[u8; 3]> = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .step_by(19)
                .map(|px| [px[0], px[1], px[2]])
                .collect();
            assert!(
                distinct_colors.len() > 8,
                "expected non-uniform pixels for {target_id}, got {}",
                distinct_colors.len()
            );

            let (png_bytes, _) = render_state_png(&shot.state, 640, 400)?;
            assert!(
                png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
                "expected PNG magic header for {target_id}"
            );
            assert!(png_bytes.len() > 1024);
        }
        Ok(())
    }

    #[test]
    fn renders_maker_and_drafting_drawing_profiles_headlessly() -> Result<(), AppError> {
        use crate::state::{StudioState, WorkspaceMode, WorkspaceProfile};

        let mut maker = StudioState::default();
        maker.set_profile(WorkspaceProfile::Maker);
        let (maker_png, _) = render_state_png(&maker, 640, 400)?;
        assert!(maker_png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(maker_png.len() > 1024);

        let mut drafting = StudioState::default();
        drafting.set_profile(WorkspaceProfile::Drafting2d);
        drafting.set_workspace(WorkspaceMode::Drawing);
        let (draft_png, _) = render_state_png(&drafting, 640, 400)?;
        assert!(draft_png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(draft_png.len() > 1024);

        Ok(())
    }
}
