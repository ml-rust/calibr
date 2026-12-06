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

/// Renders `state` headlessly through `DioxusDocument` + `VelloCpuImageRenderer` into
/// straight-alpha RGBA8 pixels (`width * height * 4` bytes).
///
/// # Errors
///
/// Returns [`AppError::Render`] if `width` or `height` is zero or exceeds `u16::MAX`.
pub fn render_state_rgba8(
    state: &StudioState,
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, LayoutMetrics), AppError> {
    if width == 0 || height == 0 {
        return Err(AppError::Render(format!(
            "screenshot dimensions must be non-zero, got {width}x{height}"
        )));
    }
    if width > u32::from(u16::MAX) || height > u32::from(u16::MAX) {
        return Err(AppError::Render(format!(
            "screenshot dimensions exceed u16::MAX, got {width}x{height}"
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
        viewport: Some(Viewport::new(width, height, 1.0, color_scheme)),
        ..Default::default()
    };

    let mut doc = DioxusDocument::new(vdom, config);
    doc.initial_build();
    doc.resolve_and_settle(0.0, None);

    let mut renderer = VelloCpuImageRenderer::new(width, height);
    let mut rgba = Vec::new();
    renderer.render_to_vec(
        |painter| {
            let mut inner = doc.inner.borrow_mut();
            blitz_paint::paint_scene(painter, &mut inner, 1.0, width, height, 0, 0);
        },
        &mut rgba,
    );

    unpremultiply_rgba8(&mut rgba);
    Ok((rgba, metrics))
}

/// Renders `state` headlessly and encodes the result as an 8-bit RGBA PNG byte vector.
///
/// # Errors
///
/// Returns [`AppError::Render`] if rendering or PNG encoding fails.
pub fn render_state_png(
    state: &StudioState,
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, LayoutMetrics), AppError> {
    let (rgba, metrics) = render_state_rgba8(state, width, height)?;
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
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
