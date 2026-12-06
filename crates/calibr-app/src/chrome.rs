//! 2026 Calibr Studio UI layout metrics and pure-Rust `tiny-skia` + `ab_glyph` compositor.

use calibr::model::{BodyId, LifecycleState};
use calibr::view::{
    BadgeKind, CadScene, DiffTag, NavPreset, OverlayPrimitive, OverlayScene, ProjectionMode,
    RenderConfig, RenderedFrame, ShadingMode, ThemeMode, ThemePalette, render_scene,
};
use serde::{Deserialize, Serialize};
use tiny_skia::{
    FillRule, LineCap, LineJoin, Paint, PathBuilder, Pixmap, PixmapMut, Rect, Stroke, Transform,
};

use crate::error::AppError;
use crate::font::{FontSet, TextStyle, shared_fonts};
use crate::icons::{CadIcon, draw_brand_mark, draw_icon};
use crate::state::{InspectorPanel, StudioState, WorkspaceMode};

/// Computed layout proportions and viewport rectangle for a Studio frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LayoutMetrics {
    /// Total composited frame width in pixels.
    pub width: u32,
    /// Total composited frame height in pixels.
    pub height: u32,
    /// Combined top chrome height (`Row 1 + Row 2`, `<= 76` px).
    pub top_bar_px: u32,
    /// Collapsible Left Dock width (`248` px when open, `0` px when closed/zen).
    pub left_dock_px: u32,
    /// Contextual Right Inspector width (`260` px when active, `0` px when hidden/modal/zen).
    pub right_inspector_px: u32,
    /// Bottom parametric timeline + status strip height (`<= 50` px).
    pub bottom_strip_px: u32,
    /// Active 3D CAD viewport rectangle `[x, y, w, h]` in pixels.
    pub viewport_rect: [u32; 4],
    /// Ratio of 3D viewport pixel area to total window pixel area.
    pub viewport_area_ratio: f64,
}

#[derive(Debug, Clone, Copy)]
struct TopChromeHeights {
    row1: u32,
    row2: u32,
    total: u32,
    timeline: u32,
    status: u32,
    bottom_total: u32,
}

fn bar_heights(state: &StudioState, width: u32, height: u32) -> TopChromeHeights {
    if state.zen_mode {
        let row1 = if height >= 960 { 36 } else { 32 }.min(height);
        let status = if height >= 960 { 24 } else { 22 }.min(height.saturating_sub(row1));
        return TopChromeHeights {
            row1,
            row2: 0,
            total: row1,
            timeline: 0,
            status,
            bottom_total: status,
        };
    }

    let compact = width < 1600 || height < 960;
    let (row1, row2, timeline, status) = if compact {
        (32, 36, 24, 22)
    } else {
        (36, 40, 26, 24)
    };
    let total = (row1 + row2).min(height);
    let bottom_total = (timeline + status).min(height.saturating_sub(total));
    TopChromeHeights {
        row1,
        row2: total.saturating_sub(row1),
        total,
        timeline: bottom_total.saturating_sub(status),
        status: status.min(bottom_total),
        bottom_total,
    }
}

/// Computes exact pixel rectangles and viewport canvas ratios for `state` at `width x height`.
///
/// Enforces a crisp `<= 76 px` top bar, `248 px` collapsible left dock, `260 px` contextual
/// right inspector (`0 px` when idle), `>= 0.72` viewport ratio when idle, and `>= 0.90` in
/// zen mode.
#[must_use]
pub fn compute_layout(state: &StudioState, width: u32, height: u32) -> LayoutMetrics {
    let w = width.max(1);
    let h = height.max(1);
    let bars = bar_heights(state, w, h);

    let left_dock_px = if !state.zen_mode && state.left_dock_open && w >= 640 {
        248
    } else {
        0
    };
    let wants_right = !state.zen_mode
        && !matches!(
            state.inspector,
            InspectorPanel::Hidden | InspectorPanel::ExportModal { .. }
        );
    let right_inspector_px = if wants_right && w.saturating_sub(left_dock_px) >= 600 {
        260
    } else {
        0
    };

    let vp_x = left_dock_px;
    let vp_y = bars.total;
    let vp_w = w
        .saturating_sub(left_dock_px)
        .saturating_sub(right_inspector_px)
        .max(1);
    let vp_h = h
        .saturating_sub(bars.total)
        .saturating_sub(bars.bottom_total)
        .max(1);

    let viewport_area_ratio = (f64::from(vp_w) * f64::from(vp_h)) / (f64::from(w) * f64::from(h));

    LayoutMetrics {
        width: w,
        height: h,
        top_bar_px: bars.total,
        left_dock_px,
        right_inspector_px,
        bottom_strip_px: bars.bottom_total,
        viewport_rect: [vp_x, vp_y, vp_w, vp_h],
        viewport_area_ratio,
    }
}

#[derive(Debug, Clone, Copy)]
struct UiPalette {
    chrome_bg: [u8; 4],
    panel_bg: [u8; 4],
    popover_bg: [u8; 4],
    elevated_bg: [u8; 4],
    border: [u8; 4],
    text_primary: [u8; 4],
    text_muted: [u8; 4],
    text_chrome_muted: [u8; 4],
    add_accent: [u8; 4],
    cta_bg: [u8; 4],
    cta_fg: [u8; 4],
    warning_pill_bg: [u8; 4],
    cut_accent: [u8; 4],
    warning: [u8; 4],
    hover: [u8; 4],
    error: [u8; 4],
    error_pill_bg: [u8; 4],
    diff_added: [u8; 4],
    magenta: [u8; 4],
    badge_ink_dark: [u8; 4],
    badge_ink_light: [u8; 4],
    scrim: [u8; 4],
    is_dark: bool,
}

const fn hex_rgba(rgb: u32, a: u8) -> [u8; 4] {
    [
        ((rgb >> 16) & 0xFF) as u8,
        ((rgb >> 8) & 0xFF) as u8,
        (rgb & 0xFF) as u8,
        a,
    ]
}

fn ui_palette(mode: ThemeMode) -> UiPalette {
    match mode {
        ThemeMode::Dark => UiPalette {
            chrome_bg: hex_rgba(0x14161A, 255),
            panel_bg: hex_rgba(0x1A1D23, 255),
            popover_bg: hex_rgba(0x22262E, 255),
            elevated_bg: hex_rgba(0x2A303B, 255),
            border: hex_rgba(0x2C313C, 255),
            text_primary: hex_rgba(0xE6EAF0, 255),
            text_muted: hex_rgba(0x8B94A5, 255),
            text_chrome_muted: hex_rgba(0x94A0B2, 255),
            add_accent: hex_rgba(0x14B8A6, 255),
            cta_bg: hex_rgba(0x0D9488, 255),
            cta_fg: hex_rgba(0x0B0D10, 255),
            warning_pill_bg: hex_rgba(0xC2410C, 255),
            cut_accent: hex_rgba(0xF97316, 255),
            warning: hex_rgba(0xF59E0B, 255),
            hover: hex_rgba(0x38BDF8, 255),
            error: hex_rgba(0xFCA5A5, 255),
            error_pill_bg: hex_rgba(0xB91C1C, 255),
            diff_added: hex_rgba(0x10B981, 255),
            magenta: hex_rgba(0xEC4899, 255),
            badge_ink_dark: hex_rgba(0x0B0D10, 255),
            badge_ink_light: hex_rgba(0xF8FAFC, 255),
            scrim: [10, 12, 16, 118],
            is_dark: true,
        },
        ThemeMode::Light => UiPalette {
            chrome_bg: hex_rgba(0xF1F3F6, 255),
            panel_bg: hex_rgba(0xFFFFFF, 255),
            popover_bg: hex_rgba(0xFFFFFF, 255),
            elevated_bg: hex_rgba(0xE2E8F0, 255),
            border: hex_rgba(0xD8DEE6, 255),
            text_primary: hex_rgba(0x0F172A, 255),
            text_muted: hex_rgba(0x475569, 255),
            text_chrome_muted: hex_rgba(0x475569, 255),
            add_accent: hex_rgba(0x0F766E, 255),
            cta_bg: hex_rgba(0x0F766E, 255),
            cta_fg: hex_rgba(0xFFFFFF, 255),
            warning_pill_bg: hex_rgba(0xC2410C, 255),
            cut_accent: hex_rgba(0xC2410C, 255),
            warning: hex_rgba(0xB45309, 255),
            hover: hex_rgba(0x0284C7, 255),
            error: hex_rgba(0xB91C1C, 255),
            error_pill_bg: hex_rgba(0xB91C1C, 255),
            diff_added: hex_rgba(0x047857, 255),
            magenta: hex_rgba(0xDB2777, 255),
            badge_ink_dark: hex_rgba(0x0F172A, 255),
            badge_ink_light: hex_rgba(0xFFFFFF, 255),
            scrim: [15, 23, 42, 72],
            is_dark: false,
        },
    }
}

struct DrawCtx<'a, 'b> {
    pm: &'a mut PixmapMut<'b>,
    fonts: &'a FontSet,
    pal: &'a UiPalette,
    dpi_mul: f32,
}

impl DrawCtx<'_, '_> {
    fn hairline(&self) -> f32 {
        (if self.dpi_mul > 1.25 {
            1.25_f32
        } else {
            1.0_f32
        })
        .max(1.0)
    }

    fn text(&mut self, s: &str, x: f32, y_top: f32, size: f32, col: [u8; 4], style: TextStyle) {
        self.fonts.draw_text(self.pm, s, x, y_top, size, col, style);
    }

    fn text_clipped(
        &mut self,
        s: &str,
        pos: [f32; 2],
        max_w: f32,
        size: f32,
        col: [u8; 4],
        style: TextStyle,
    ) {
        self.fonts
            .draw_text_clipped(self.pm, s, pos[0], pos[1], max_w, size, col, style);
    }

    fn measure(&self, s: &str, size: f32, style: TextStyle) -> (f32, f32) {
        let m = self.fonts.measure(s, size, style);
        (m.width, m.height)
    }

    fn icon(&mut self, icon: CadIcon, x: f32, y: f32, size: f32, fg: [u8; 4]) {
        draw_icon(
            self.pm,
            icon,
            x,
            y,
            size,
            fg,
            self.pal.add_accent,
            self.pal.cut_accent,
        );
    }
}

type ProjectedCallout = ([f32; 2], [f32; 2], [f32; 2], String, [u8; 4]);

struct PreparedOverlays {
    raster_overlay: OverlayScene,
    badges: Vec<([f32; 2], BadgeKind, [f32; 4], bool)>,
    callouts: Vec<ProjectedCallout>,
}

fn prepare_viewport_overlays(
    state: &StudioState,
    vp_w: u32,
    vp_h: u32,
) -> Result<PreparedOverlays, AppError> {
    let mut combined = OverlayScene::new();

    if let Some((sketch, icon_cfg)) = &state.active_sketch {
        let sk_ov = OverlayScene::from_sketch(
            sketch,
            &state.scene.camera,
            vp_w,
            vp_h,
            state.theme,
            1e-9,
            icon_cfg,
        )?;
        combined.primitives.extend(sk_ov.primitives);
    }

    for &(res, prec) in &state.active_measures {
        let before = combined.primitives.len();
        combined.push_measure_callout(&res, prec, &state.scene.camera, vp_w, vp_h, state.theme);
        if res.center_distance_mm.is_some() {
            for prim in combined.primitives.iter_mut().skip(before) {
                if let OverlayPrimitive::DimensionCallout { label, .. } = prim {
                    *label = format!("Min Gap: {label}");
                }
            }
        }
    }

    if let Some(anchor) = state.world_triad_anchor
        && let Some(px) = state.scene.camera.project_point(anchor, vp_w, vp_h)
    {
        combined.push_triad(&state.scene.camera, [px[0], px[1]], 44.0);
    }

    let vp_pal = ThemePalette::for_mode(state.theme);
    for (wa, wb, col) in &state.witness_lines {
        if let (Some(pa), Some(pb)) = (
            state.scene.camera.project_point(*wa, vp_w, vp_h),
            state.scene.camera.project_point(*wb, vp_w, vp_h),
        ) {
            combined.push(OverlayPrimitive::Line {
                start: [pa[0], pa[1]],
                end: [pb[0], pb[1]],
                color: *col,
                width: 1.0,
                dashed: true,
            });
        }
    }

    let callout_col = vp_pal.text_fg;
    for (wa, wb, wt, label) in &state.world_callouts {
        if let (Some(pa), Some(pb), Some(pt)) = (
            state.scene.camera.project_point(*wa, vp_w, vp_h),
            state.scene.camera.project_point(*wb, vp_w, vp_h),
            state.scene.camera.project_point(*wt, vp_w, vp_h),
        ) {
            combined.push(OverlayPrimitive::DimensionCallout {
                anchor_a: [pa[0], pa[1]],
                anchor_b: [pb[0], pb[1]],
                text_pos: [pt[0], pt[1]],
                label: label.clone(),
                color: callout_col,
            });
        }
    }

    for ((wa, wb, wt, label), col) in &state.colored_callouts {
        if let (Some(pa), Some(pb), Some(pt)) = (
            state.scene.camera.project_point(*wa, vp_w, vp_h),
            state.scene.camera.project_point(*wb, vp_w, vp_h),
            state.scene.camera.project_point(*wt, vp_w, vp_h),
        ) {
            combined.push(OverlayPrimitive::DimensionCallout {
                anchor_a: [pa[0], pa[1]],
                anchor_b: [pb[0], pb[1]],
                text_pos: [pt[0], pt[1]],
                label: label.clone(),
                color: *col,
            });
        }
    }

    combined.primitives.extend(state.overlay.primitives.clone());

    let mut raster_overlay = OverlayScene::new();
    let mut badges = Vec::new();
    let mut callouts = Vec::new();

    for prim in combined.primitives {
        match prim {
            OverlayPrimitive::Badge {
                pos,
                kind,
                color,
                compact,
            } => {
                badges.push((pos, kind, color, compact));
            }
            OverlayPrimitive::DimensionCallout {
                anchor_a,
                anchor_b,
                text_pos,
                label,
                color,
            } => {
                callouts.push((anchor_a, anchor_b, text_pos, label, f32_to_u8_col(color)));
            }
            other => raster_overlay.push(other),
        }
    }

    Ok(PreparedOverlays {
        raster_overlay,
        badges,
        callouts,
    })
}

/// Renders the full 2D CAD Studio chrome + supersampled 3D viewport into an RGBA8 [`RenderedFrame`].
pub fn render_studio_frame(
    state: &StudioState,
    width: u32,
    height: u32,
) -> Result<(RenderedFrame, LayoutMetrics), AppError> {
    if width == 0 || height == 0 {
        return Err(AppError::Render(format!(
            "invalid frame dimensions {width}x{height}"
        )));
    }

    let layout = compute_layout(state, width, height);
    let bars = bar_heights(state, layout.width, layout.height);
    let pal = ui_palette(state.theme);
    let fonts = shared_fonts();

    let mut pixmap = Pixmap::new(layout.width, layout.height).ok_or_else(|| {
        AppError::Render(format!(
            "failed to allocate {}x{} pixmap",
            layout.width, layout.height
        ))
    })?;
    pixmap.fill(tiny_skia::Color::from_rgba8(
        pal.chrome_bg[0],
        pal.chrome_bg[1],
        pal.chrome_bg[2],
        255,
    ));

    let [vp_x, vp_y, vp_w, vp_h] = layout.viewport_rect;
    let prepared = prepare_viewport_overlays(state, vp_w, vp_h)?;

    let mut scene_to_render = state.scene.clone();
    scene_to_render.theme = state.theme;
    if state.lifecycle == LifecycleState::Released && state.scene.show_viewcube {
        scene_to_render.show_viewcube = false;
    }
    let vp_frame = render_scene(
        &scene_to_render,
        Some(&prepared.raster_overlay),
        &RenderConfig {
            width: vp_w,
            height: vp_h,
            supersample: 2,
        },
    )?;

    blit_viewport_opaque(&mut pixmap, &vp_frame, vp_x, vp_y);

    let mut pm = pixmap.as_mut();
    let mut ctx = DrawCtx {
        pm: &mut pm,
        fonts,
        pal: &pal,
        dpi_mul: state.dpi_scale.clamp(1.0, 2.0),
    };

    draw_viewport_vector_overlays(&mut ctx, &layout, &prepared);
    draw_viewport_hud(&mut ctx, state, &layout);
    draw_top_bar(&mut ctx, state, &layout, &bars);

    if layout.left_dock_px > 0 {
        draw_left_dock(&mut ctx, state, &layout);
    }
    if layout.right_inspector_px > 0 {
        draw_right_inspector(&mut ctx, state, &layout);
    }

    draw_bottom_strip(&mut ctx, state, &layout, &bars);
    draw_floating_overlays(&mut ctx, state, &layout);

    let rgba = pixmap_to_straight_rgba(&pixmap);
    let frame = RenderedFrame {
        width: layout.width,
        height: layout.height,
        rgba,
    };

    Ok((frame, layout))
}

fn blit_viewport_opaque(pixmap: &mut Pixmap, vp: &RenderedFrame, dst_x: u32, dst_y: u32) {
    let full_w = pixmap.width() as usize;
    let full_h = pixmap.height() as usize;
    let dx = dst_x as usize;
    let dy = dst_y as usize;
    if dx >= full_w || dy >= full_h {
        return;
    }
    let copy_w = (vp.width as usize).min(full_w - dx);
    let copy_h = (vp.height as usize).min(full_h - dy);
    let dst = pixmap.data_mut();
    let src_stride = (vp.width as usize) * 4;
    let row_bytes = copy_w * 4;

    for row in 0..copy_h {
        let src_start = row * src_stride;
        let dst_start = ((dy + row) * full_w + dx) * 4;
        if src_start + row_bytes <= vp.rgba.len() && dst_start + row_bytes <= dst.len() {
            dst[dst_start..dst_start + row_bytes]
                .copy_from_slice(&vp.rgba[src_start..src_start + row_bytes]);
        }
    }
}

fn pixmap_to_straight_rgba(pixmap: &Pixmap) -> Vec<u8> {
    let src = pixmap.data();
    let mut out = Vec::with_capacity(src.len());
    for px in src.as_chunks::<4>().0 {
        let a = px[3];
        if a == 255 || a == 0 {
            out.extend_from_slice(px);
        } else {
            let a_u16 = u16::from(a);
            let half = a_u16 / 2;
            let unpremul = |c: u8| -> u8 { (((u16::from(c) * 255) + half) / a_u16).min(255) as u8 };
            out.push(unpremul(px[0]));
            out.push(unpremul(px[1]));
            out.push(unpremul(px[2]));
            out.push(a);
        }
    }
    out
}

fn draw_viewport_vector_overlays(
    ctx: &mut DrawCtx<'_, '_>,
    layout: &LayoutMetrics,
    prepared: &PreparedOverlays,
) {
    let [vx, vy, vw, vh] = layout.viewport_rect;
    let x0 = vx as f32 + 4.0;
    let y0 = vy as f32 + 4.0;
    let x1 = (vx + vw) as f32 - 4.0;
    let y1 = (vy + vh) as f32 - 4.0;

    for &(pos, kind, color_f, compact) in &prepared.badges {
        let bx = vx as f32 + pos[0];
        let by = vy as f32 + pos[1];
        if bx < x0 || bx > x1 || by < y0 || by > y1 {
            continue;
        }
        let col = f32_to_u8_col(color_f);
        let r = if compact { 6.0 } else { 7.5 };
        let bg = if ctx.pal.is_dark {
            [18, 22, 28, 228]
        } else {
            [255, 255, 255, 236]
        };
        fill_circle(ctx.pm, bx, by, r, bg);
        stroke_circle(ctx.pm, bx, by, r, col, 1.25);

        let sym = badge_symbol(kind);
        let font_sz = if compact { 8.0 } else { 9.5 };
        let (tw, th) = ctx.measure(sym, font_sz, TextStyle::Bold);
        ctx.text(
            sym,
            bx - tw * 0.5,
            by - th * 0.5,
            font_sz,
            col,
            TextStyle::Bold,
        );
    }

    for (anchor_a, anchor_b, pos, label, ink) in &prepared.callouts {
        let ax = vx as f32 + anchor_a[0];
        let ay = vy as f32 + anchor_a[1];
        let bx = vx as f32 + anchor_b[0];
        let by = vy as f32 + anchor_b[1];
        if ax >= x0 - 16.0
            && ax <= x1 + 16.0
            && bx >= x0 - 16.0
            && bx <= x1 + 16.0
            && ay >= y0 - 16.0
            && ay <= y1 + 16.0
            && by >= y0 - 16.0
            && by <= y1 + 16.0
        {
            let dx = bx - ax;
            let dy = by - ay;
            let len = dx.hypot(dy);
            if len >= 2.0 {
                let ux = dx / len;
                let uy = dy / len;
                let nx = -uy;
                let ny = ux;
                draw_segment(ctx.pm, [ax, ay], [bx, by], *ink, 1.3);
                draw_segment(
                    ctx.pm,
                    [ax - 4.5 * nx, ay - 4.5 * ny],
                    [ax + 4.5 * nx, ay + 4.5 * ny],
                    *ink,
                    1.1,
                );
                draw_segment(
                    ctx.pm,
                    [bx - 4.5 * nx, by - 4.5 * ny],
                    [bx + 4.5 * nx, by + 4.5 * ny],
                    *ink,
                    1.1,
                );
                if len >= 16.0 {
                    let ah = 6.5_f32;
                    let aw = 2.6_f32;
                    fill_triangle(
                        ctx.pm,
                        [ax, ay],
                        [ax + ah * ux + aw * nx, ay + ah * uy + aw * ny],
                        [ax + ah * ux - aw * nx, ay + ah * uy - aw * ny],
                        *ink,
                    );
                    fill_triangle(
                        ctx.pm,
                        [bx, by],
                        [bx - ah * ux + aw * nx, by - ah * uy + aw * ny],
                        [bx - ah * ux - aw * nx, by - ah * uy - aw * ny],
                        *ink,
                    );
                }
            }
        }

        let px = vx as f32 + pos[0];
        let py = vy as f32 + pos[1];
        if px < x0 || px > x1 || py < y0 || py > y1 {
            continue;
        }
        let (tw, th) = ctx.measure(label, 10.5, TextStyle::Mono);
        let pw = tw + 12.0;
        let ph = th + 6.0;
        let rx = (px - pw * 0.5).clamp(x0, (x1 - pw).max(x0));
        let ry = (py - ph * 0.5).clamp(y0, (y1 - ph).max(y0));
        let pill_bg = [
            ctx.pal.popover_bg[0],
            ctx.pal.popover_bg[1],
            ctx.pal.popover_bg[2],
            238,
        ];
        fill_rounded(ctx.pm, rx, ry, pw, ph, 5.0, pill_bg);
        stroke_rounded(ctx.pm, rx, ry, pw, ph, 5.0, ctx.pal.border, 1.0);
        ctx.text(label, rx + 6.0, ry + 3.0, 10.5, *ink, TextStyle::Mono);
    }
}

const fn badge_symbol(kind: BadgeKind) -> &'static str {
    match kind {
        BadgeKind::Fixed => "F",
        BadgeKind::Coincident => "O",
        BadgeKind::Distance => "D",
        BadgeKind::Horizontal => "H",
        BadgeKind::Vertical => "V",
        BadgeKind::Parallel => "//",
        BadgeKind::Perpendicular => "T",
        BadgeKind::Angle => "A",
        BadgeKind::PointOnEntity => "P",
        BadgeKind::Tangent => "G",
        BadgeKind::Equal => "=",
        BadgeKind::Concentric => "C",
        BadgeKind::Midpoint => "M",
        BadgeKind::Symmetric => "S",
        BadgeKind::Radius => "R",
        BadgeKind::BrokenProjection => "!",
    }
}

fn draw_top_bar(
    ctx: &mut DrawCtx<'_, '_>,
    state: &StudioState,
    layout: &LayoutMetrics,
    bars: &TopChromeHeights,
) {
    let w = layout.width as f32;
    let r1_h = bars.row1 as f32;
    let hl = ctx.hairline();

    // Row 1 Chrome background
    fill_rect(ctx.pm, 0.0, 0.0, w, r1_h, ctx.pal.chrome_bg);
    draw_hline(ctx.pm, 0.0, w, r1_h - hl, ctx.pal.border, hl);

    // Center Workspace Segmented Tabs geometry (computed early so Config pill stays collision-free)
    let modes = [
        WorkspaceMode::Part,
        WorkspaceMode::Sketch,
        WorkspaceMode::Inspect,
    ];
    let seg_pad = 10.0;
    let tab_h = (r1_h - 6.0).max(24.0);
    let icon_sz = if tab_h >= 28.0 { 20.0 } else { 18.0 };
    let mut tab_widths = [0.0_f32; 3];
    for (idx, &m) in modes.iter().enumerate() {
        let tw = ctx.measure(m.label(), 11.5, TextStyle::Bold).0;
        tab_widths[idx] = icon_sz + 5.0 + tw + seg_pad * 2.0;
    }
    let total_tabs_w = tab_widths[0] + tab_widths[1] + tab_widths[2] + 8.0;
    let tabs_x = ((w - total_tabs_w) * 0.5).max(380.0);

    let mark_sz = (r1_h - 12.0).clamp(16.0, 20.0);
    let cy_mark = (r1_h - mark_sz) * 0.5;
    draw_brand_mark(ctx.pm, 12.0, cy_mark, mark_sz, ctx.pal.is_dark);

    let mut x = 12.0 + mark_sz + 8.0;
    let title_sz = 12.5;
    let (_, th_b) = ctx.measure("Calibr", title_sz, TextStyle::Bold);
    ctx.text(
        "Calibr",
        x,
        (r1_h - th_b) * 0.5,
        title_sz,
        ctx.pal.text_primary,
        TextStyle::Bold,
    );
    x += ctx.measure("Calibr", title_sz, TextStyle::Bold).0 + 8.0;

    let is_locked = state.lifecycle == LifecycleState::Released;

    if !state.zen_mode {
        ctx.text(
            "/",
            x,
            (r1_h - th_b) * 0.5,
            12.0,
            ctx.pal.text_chrome_muted,
            TextStyle::Regular,
        );
        x += 12.0;

        let (lc_lbl, lc_bg, lc_fg) = match state.lifecycle {
            LifecycleState::InWork => ("IN WORK", ctx.pal.cta_bg, ctx.pal.cta_fg),
            LifecycleState::InReview => (
                "IN REVIEW",
                hex_rgba(0xB45309, 255),
                ctx.pal.badge_ink_light,
            ),
            LifecycleState::Released => {
                ("RELEASED", ctx.pal.warning_pill_bg, ctx.pal.badge_ink_light)
            }
            LifecycleState::Obsolete => ("OBSOLETE", ctx.pal.elevated_bg, ctx.pal.text_muted),
        };
        let lc_w = ctx.measure(lc_lbl, 9.5, TextStyle::Bold).0
            + 16.0
            + if state.lifecycle == LifecycleState::Released {
                13.0
            } else {
                0.0
            };
        let reserve_after_doc = if state.startup_modal {
            16.0
        } else {
            lc_w + if state.active_config.is_empty() {
                18.0
            } else {
                112.0
            }
        };
        let doc_max = (tabs_x - x - reserve_after_doc).clamp(160.0, 290.0);
        let doc_w = ctx
            .measure(&state.doc_title, 12.0, TextStyle::Regular)
            .0
            .min(doc_max);
        ctx.text_clipped(
            &state.doc_title,
            [x, (r1_h - th_b) * 0.5],
            doc_max,
            12.0,
            ctx.pal.text_primary,
            TextStyle::Regular,
        );
        x += doc_w + 10.0;

        if !state.startup_modal {
            let pill_h = (r1_h - 12.0).max(18.0);
            let pill_y = (r1_h - pill_h) * 0.5;
            fill_rounded(ctx.pm, x, pill_y, lc_w, pill_h, 4.0, lc_bg);
            let mut lx = x + 7.0;
            if state.lifecycle == LifecycleState::Released {
                draw_icon(
                    ctx.pm,
                    CadIcon::Lock,
                    lx,
                    pill_y + (pill_h - 12.0) * 0.5,
                    12.0,
                    lc_fg,
                    lc_fg,
                    lc_fg,
                );
                lx += 14.0;
            }
            let (_, lth) = ctx.measure(lc_lbl, 9.5, TextStyle::Bold);
            ctx.text(
                lc_lbl,
                lx,
                pill_y + (pill_h - lth) * 0.5,
                9.5,
                lc_fg,
                TextStyle::Bold,
            );
            x += lc_w + 8.0;

            // Config switcher pill (bounded safely before centered tabs)
            let cfg_budget = (tabs_x - 10.0 - x).max(0.0);
            if !state.active_config.is_empty() && cfg_budget >= 68.0 {
                let max_txt_w = (cfg_budget - 36.0).clamp(24.0, 120.0);
                let cfg_txt_w = ctx
                    .measure(&state.active_config, 11.0, TextStyle::Regular)
                    .0
                    .min(max_txt_w);
                let cfg_w = 18.0 + cfg_txt_w + 18.0;
                fill_rounded(ctx.pm, x, pill_y, cfg_w, pill_h, 4.0, ctx.pal.panel_bg);
                stroke_rounded(ctx.pm, x, pill_y, cfg_w, pill_h, 4.0, ctx.pal.border, 1.0);
                ctx.icon(
                    CadIcon::Layers,
                    x + 5.0,
                    pill_y + (pill_h - 12.0) * 0.5,
                    12.0,
                    ctx.pal.text_chrome_muted,
                );
                ctx.text_clipped(
                    &state.active_config,
                    [x + 20.0, pill_y + (pill_h - 11.0) * 0.5 - 0.5],
                    max_txt_w,
                    11.0,
                    ctx.pal.text_primary,
                    TextStyle::Regular,
                );
                ctx.icon(
                    CadIcon::ChevronDown,
                    x + cfg_w - 15.0,
                    pill_y + (pill_h - 11.0) * 0.5,
                    11.0,
                    ctx.pal.text_chrome_muted,
                );
            }
        }
    }

    // Center Workspace Segmented Tabs (Part | Sketch | Inspect)
    let tab_y = (r1_h - tab_h) * 0.5;
    fill_rounded(
        ctx.pm,
        tabs_x,
        tab_y,
        total_tabs_w,
        tab_h,
        6.0,
        ctx.pal.panel_bg,
    );
    stroke_rounded(
        ctx.pm,
        tabs_x,
        tab_y,
        total_tabs_w,
        tab_h,
        6.0,
        ctx.pal.border,
        1.0,
    );

    let mut tx = tabs_x + 2.0;
    for (idx, &mode) in modes.iter().enumerate() {
        let tw = tab_widths[idx];
        let active = state.workspace == mode;
        if active {
            fill_rounded(
                ctx.pm,
                tx,
                tab_y + 2.0,
                tw,
                tab_h - 4.0,
                4.0,
                ctx.pal.elevated_bg,
            );
            stroke_rounded(
                ctx.pm,
                tx,
                tab_y + 2.0,
                tw,
                tab_h - 4.0,
                4.0,
                ctx.pal.cta_bg,
                1.0,
            );
        }
        let icon_fg = if active {
            ctx.pal.text_primary
        } else {
            ctx.pal.text_chrome_muted
        };
        ctx.icon(
            mode.icon(),
            tx + seg_pad,
            tab_y + (tab_h - icon_sz) * 0.5,
            icon_sz,
            icon_fg,
        );
        let (_, lth) = ctx.measure(mode.label(), 11.5, TextStyle::Bold);
        ctx.text(
            mode.label(),
            tx + seg_pad + icon_sz + 5.0,
            tab_y + (tab_h - lth) * 0.5,
            11.5,
            icon_fg,
            if active {
                TextStyle::Bold
            } else {
                TextStyle::Regular
            },
        );
        tx += tw + 2.0;
    }

    // Right cluster: Ctrl+K search pill, Undo, Redo, Theme toggle (or Zen indicator)
    let btn_sz = (r1_h - 10.0).max(20.0);
    let btn_y = (r1_h - btn_sz) * 0.5;
    let mut rx = w - 12.0 - btn_sz;

    // Theme toggle icon
    let theme_icon = if state.theme == ThemeMode::Dark {
        CadIcon::Sun
    } else {
        CadIcon::Moon
    };
    fill_rounded(ctx.pm, rx, btn_y, btn_sz, btn_sz, 5.0, ctx.pal.panel_bg);
    stroke_rounded(ctx.pm, rx, btn_y, btn_sz, btn_sz, 5.0, ctx.pal.border, 1.0);
    ctx.icon(
        theme_icon,
        rx + (btn_sz - 16.0) * 0.5,
        btn_y + (btn_sz - 16.0) * 0.5,
        16.0,
        ctx.pal.text_primary,
    );

    if !state.zen_mode {
        let disabled_fg = [
            ctx.pal.text_muted[0],
            ctx.pal.text_muted[1],
            ctx.pal.text_muted[2],
            92,
        ];
        rx -= btn_sz + 6.0;
        fill_rounded(
            ctx.pm,
            rx,
            btn_y,
            btn_sz,
            btn_sz,
            5.0,
            if is_locked {
                ctx.pal.chrome_bg
            } else {
                ctx.pal.panel_bg
            },
        );
        ctx.icon(
            CadIcon::Redo,
            rx + (btn_sz - 16.0) * 0.5,
            btn_y + (btn_sz - 16.0) * 0.5,
            16.0,
            if is_locked {
                disabled_fg
            } else {
                ctx.pal.text_chrome_muted
            },
        );

        rx -= btn_sz + 4.0;
        fill_rounded(
            ctx.pm,
            rx,
            btn_y,
            btn_sz,
            btn_sz,
            5.0,
            if is_locked {
                ctx.pal.chrome_bg
            } else {
                ctx.pal.panel_bg
            },
        );
        ctx.icon(
            CadIcon::Undo,
            rx + (btn_sz - 16.0) * 0.5,
            btn_y + (btn_sz - 16.0) * 0.5,
            16.0,
            if is_locked {
                disabled_fg
            } else {
                ctx.pal.text_primary
            },
        );

        // Ctrl+K search pill
        let search_w = 176.0_f32;
        rx -= search_w + 10.0;
        if rx > tx + 16.0 {
            fill_rounded(ctx.pm, rx, btn_y, search_w, btn_sz, 5.0, ctx.pal.panel_bg);
            stroke_rounded(
                ctx.pm,
                rx,
                btn_y,
                search_w,
                btn_sz,
                5.0,
                ctx.pal.border,
                1.0,
            );
            ctx.icon(
                CadIcon::Search,
                rx + 7.0,
                btn_y + (btn_sz - 13.0) * 0.5,
                13.0,
                ctx.pal.text_chrome_muted,
            );
            ctx.text(
                "Commands...",
                rx + 24.0,
                btn_y + (btn_sz - 11.0) * 0.5,
                10.5,
                ctx.pal.text_chrome_muted,
                TextStyle::Regular,
            );
            fill_rounded(
                ctx.pm,
                rx + search_w - 46.0,
                btn_y + 3.0,
                41.0,
                btn_sz - 6.0,
                3.0,
                ctx.pal.chrome_bg,
            );
            ctx.text(
                "Ctrl+K",
                rx + search_w - 42.0,
                btn_y + (btn_sz - 9.5) * 0.5,
                9.0,
                ctx.pal.text_chrome_muted,
                TextStyle::Mono,
            );
        }
    } else {
        let zen_lbl = "ZEN (Tab)";
        let zw = ctx.measure(zen_lbl, 10.5, TextStyle::Mono).0 + 14.0;
        rx -= zw + 8.0;
        fill_rounded(ctx.pm, rx, btn_y, zw, btn_sz, 4.0, ctx.pal.elevated_bg);
        ctx.text(
            zen_lbl,
            rx + 7.0,
            btn_y + (btn_sz - 11.0) * 0.5,
            10.5,
            ctx.pal.add_accent,
            TextStyle::Mono,
        );
    }

    // Row 2 Monochrome Vector CAD Command Strip (ZERO text-only ribbon pills)
    if bars.row2 > 0 {
        let y2 = r1_h;
        let h2 = bars.row2 as f32;
        fill_rect(ctx.pm, 0.0, y2, w, h2, ctx.pal.panel_bg);
        draw_hline(ctx.pm, 0.0, w, y2 + h2 - hl, ctx.pal.border, hl);

        let groups: &[&[CadIcon]] = match state.workspace {
            WorkspaceMode::Part => &[
                &[
                    CadIcon::Sketch,
                    CadIcon::Extrude,
                    CadIcon::CutExtrude,
                    CadIcon::Revolve,
                    CadIcon::Hole,
                ],
                &[CadIcon::Fillet, CadIcon::Chamfer],
                &[
                    CadIcon::PatternLinear,
                    CadIcon::PatternCircular,
                    CadIcon::Mirror,
                ],
                &[CadIcon::MoveFace, CadIcon::OffsetFace, CadIcon::DeleteFace],
                &[
                    CadIcon::Heal,
                    CadIcon::Diff,
                    CadIcon::Check,
                    CadIcon::Export,
                ],
            ],
            WorkspaceMode::Sketch => &[
                &[
                    CadIcon::Line,
                    CadIcon::Arc,
                    CadIcon::Circle,
                    CadIcon::Rectangle,
                    CadIcon::Spline,
                ],
                &[
                    CadIcon::Trim,
                    CadIcon::Extend,
                    CadIcon::Offset2d,
                    CadIcon::Fillet2d,
                    CadIcon::Mirror,
                ],
                &[CadIcon::Constraint, CadIcon::Measure, CadIcon::Diff],
                &[CadIcon::Check],
            ],
            WorkspaceMode::Inspect => &[
                &[
                    CadIcon::Measure,
                    CadIcon::Section,
                    CadIcon::Diff,
                    CadIcon::Heal,
                    CadIcon::Check,
                    CadIcon::Layers,
                ],
                &[CadIcon::Export],
            ],
        };

        let btn_box = (h2 - 8.0).clamp(24.0, 30.0);
        let btn_top = y2 + (h2 - btn_box) * 0.5;
        let mut gx = 12.0;

        for (g_idx, group) in groups.iter().enumerate() {
            if g_idx > 0 {
                draw_vline(
                    ctx.pm,
                    gx + 3.0,
                    y2 + 7.0,
                    y2 + h2 - 7.0,
                    ctx.pal.border,
                    hl,
                );
                gx += 10.0;
            }
            for &tool in *group {
                let flyout = has_flyout_menu(tool);
                let bw = btn_box + if flyout { 6.0 } else { 0.0 };
                let disabled = is_locked && !is_read_only_tool(tool);
                let is_active = !disabled && state.active_tool == Some(tool);
                if is_active {
                    fill_rounded(ctx.pm, gx, btn_top, bw, btn_box, 5.0, ctx.pal.elevated_bg);
                    stroke_rounded(ctx.pm, gx, btn_top, bw, btn_box, 5.0, ctx.pal.cta_bg, 1.0);
                }
                let fg = if disabled {
                    [
                        ctx.pal.text_muted[0],
                        ctx.pal.text_muted[1],
                        ctx.pal.text_muted[2],
                        88,
                    ]
                } else if is_active {
                    ctx.pal.text_primary
                } else {
                    ctx.pal.text_muted
                };
                let icon_x = gx + if flyout { 4.0 } else { (btn_box - 18.0) * 0.5 };
                let icon_y = btn_top + (btn_box - 18.0) * 0.5;
                if disabled {
                    draw_icon(ctx.pm, tool, icon_x, icon_y, 18.0, fg, fg, fg);
                } else {
                    ctx.icon(tool, icon_x, icon_y, 18.0, fg);
                }
                if flyout {
                    draw_flyout_caret(ctx.pm, gx + bw - 7.5, btn_top + btn_box * 0.5 + 3.5, fg);
                }
                gx += bw + 4.0;
            }
        }
    }
}

const fn has_flyout_menu(tool: CadIcon) -> bool {
    matches!(
        tool,
        CadIcon::Extrude
            | CadIcon::Hole
            | CadIcon::Fillet
            | CadIcon::PatternLinear
            | CadIcon::MoveFace
            | CadIcon::Arc
            | CadIcon::Rectangle
            | CadIcon::Trim
            | CadIcon::Constraint
            | CadIcon::Measure
            | CadIcon::Section
            | CadIcon::Heal
    )
}

const fn is_read_only_tool(tool: CadIcon) -> bool {
    matches!(
        tool,
        CadIcon::Measure
            | CadIcon::Section
            | CadIcon::Diff
            | CadIcon::Check
            | CadIcon::Layers
            | CadIcon::Export
    )
}

fn draw_left_dock(ctx: &mut DrawCtx<'_, '_>, state: &StudioState, layout: &LayoutMetrics) {
    let dock_w = layout.left_dock_px as f32;
    let y0 = layout.top_bar_px as f32;
    let y1 = (layout.height - layout.bottom_strip_px) as f32;
    let hl = ctx.hairline();

    fill_rect(ctx.pm, 0.0, y0, dock_w, y1 - y0, ctx.pal.panel_bg);
    draw_vline(ctx.pm, dock_w - hl, y0, y1, ctx.pal.border, hl);

    let mut cy = y0;

    // 1. FEATURES Section
    let feat_hdr_h = 26.0;
    let feat_cnt = format!("{}", state.features.len());
    cy = draw_dock_section_header(
        ctx,
        0.0,
        cy,
        dock_w - 1.0,
        feat_hdr_h,
        "FEATURES",
        &feat_cnt,
    );

    let row_h = 22.0;
    let max_feat_y = (y0 + (y1 - y0) * 0.50).max(cy + 36.0);
    let mut drawn_rollback = false;

    for (idx, row) in state.features.iter().enumerate() {
        if cy + row_h > max_feat_y {
            break;
        }
        if row.is_selected {
            fill_rounded(
                ctx.pm,
                6.0,
                cy + 1.0,
                dock_w - 14.0,
                row_h - 2.0,
                4.0,
                ctx.pal.elevated_bg,
            );
            fill_rect(ctx.pm, 6.0, cy + 4.0, 2.5, row_h - 8.0, ctx.pal.cta_bg);
        }
        let icon_col = if row.has_error {
            ctx.pal.error
        } else if row.suppressed || row.rolled_back {
            ctx.pal.text_muted
        } else {
            ctx.pal.text_primary
        };
        let label_col = if row.has_error {
            ctx.pal.error
        } else if row.suppressed || row.rolled_back {
            ctx.pal.text_muted
        } else {
            ctx.pal.text_primary
        };

        ctx.icon(row.icon, 12.0, cy + 4.0, 14.0, icon_col);
        ctx.text_clipped(
            &row.label,
            [32.0, cy + 4.5],
            dock_w - 64.0,
            11.0,
            label_col,
            TextStyle::Regular,
        );
        if row.suppressed {
            let tw = ctx
                .measure(&row.label, 11.0, TextStyle::Regular)
                .0
                .min(dock_w - 64.0);
            draw_hline(ctx.pm, 32.0, 32.0 + tw, cy + 11.5, ctx.pal.text_muted, 1.0);
            ctx.text(
                "SUP",
                dock_w - 30.0,
                cy + 5.5,
                8.5,
                ctx.pal.warning,
                TextStyle::Mono,
            );
        } else if row.has_error {
            ctx.icon(CadIcon::Error, dock_w - 22.0, cy + 4.5, 13.0, ctx.pal.error);
        } else if row.rolled_back {
            ctx.text(
                "RB",
                dock_w - 26.0,
                cy + 5.5,
                8.5,
                ctx.pal.text_muted,
                TextStyle::Mono,
            );
        }

        cy += row_h;

        if state.rollback_index == Some(idx) {
            draw_rollback_bar(ctx, 8.0, cy + 1.0, dock_w - 16.0);
            cy += 6.0;
            drawn_rollback = true;
        }
    }

    if !drawn_rollback && !state.features.is_empty() && state.rollback_index.is_none() {
        draw_rollback_bar(ctx, 8.0, cy + 1.0, dock_w - 16.0);
        cy += 6.0;
    }

    cy = cy.max(y0 + feat_hdr_h + 10.0) + 4.0;
    draw_hline(ctx.pm, 0.0, dock_w - 1.0, cy, ctx.pal.border, hl);

    // 2. BODIES Section
    let body_cnt = format!("{}", state.bodies.len());
    cy = draw_dock_section_header(ctx, 0.0, cy + 1.0, dock_w - 1.0, 26.0, "BODIES", &body_cnt);
    let params_reserve = if state.params.is_empty() && state.configs.len() <= 1 {
        42.0
    } else {
        125.0
    };
    let max_body_y = (y1 - params_reserve).max(cy + 28.0);
    for body in &state.bodies {
        if cy + 22.0 > max_body_y {
            break;
        }
        let is_deleted = state
            .scene
            .bodies
            .get(&BodyId(body.id))
            .is_some_and(|sb| sb.diff_tag == DiffTag::Removed);
        let sw_col = [body.color_hex[0], body.color_hex[1], body.color_hex[2], 255];
        fill_rounded(ctx.pm, 12.0, cy + 5.0, 10.0, 10.0, 2.5, sw_col);
        stroke_rounded(ctx.pm, 12.0, cy + 5.0, 10.0, 10.0, 2.5, ctx.pal.border, 0.8);

        ctx.text_clipped(
            &body.label,
            [28.0, cy + 4.5],
            dock_w - 94.0,
            11.0,
            if body.visible {
                ctx.pal.text_primary
            } else {
                ctx.pal.text_muted
            },
            TextStyle::Regular,
        );

        let (kind_lbl, kind_bg, kind_fg) = if is_deleted {
            ("DEL", ctx.pal.error_pill_bg, ctx.pal.badge_ink_light)
        } else if body.is_open_surface {
            ("OPEN", ctx.pal.magenta, ctx.pal.badge_ink_light)
        } else {
            ("SOLID", ctx.pal.elevated_bg, ctx.pal.text_muted)
        };
        let badge_w = 34.0_f32;
        let badge_x = dock_w - 60.0;
        fill_rounded(ctx.pm, badge_x, cy + 4.0, badge_w, 14.0, 3.0, kind_bg);
        let kw = ctx.measure(kind_lbl, 8.5, TextStyle::Bold).0;
        ctx.text(
            kind_lbl,
            badge_x + (badge_w - kw) * 0.5,
            cy + 5.5,
            8.5,
            kind_fg,
            TextStyle::Bold,
        );

        let eye_icon = if body.visible {
            CadIcon::Eye
        } else {
            CadIcon::EyeOff
        };
        ctx.icon(
            eye_icon,
            dock_w - 22.0,
            cy + 4.0,
            13.0,
            if body.visible {
                ctx.pal.text_muted
            } else {
                ctx.pal.cut_accent
            },
        );
        cy += 22.0;
    }

    // 3. PARAMETERS & CONFIGS Section
    if cy + 44.0 < y1 {
        draw_hline(ctx.pm, 0.0, dock_w - 1.0, cy + 4.0, ctx.pal.border, hl);
        let p_cnt = format!("{}", state.params.len());
        cy = draw_dock_section_header(
            ctx,
            0.0,
            cy + 5.0,
            dock_w - 1.0,
            26.0,
            "PARAMETERS & CONFIGS",
            &p_cnt,
        );

        if state.configs.len() > 1 && cy + 20.0 < y1 {
            fill_rounded(
                ctx.pm,
                10.0,
                cy,
                dock_w - 20.0,
                18.0,
                4.0,
                ctx.pal.elevated_bg,
            );
            ctx.icon(CadIcon::Layers, 14.0, cy + 3.0, 12.0, ctx.pal.add_accent);
            ctx.text_clipped(
                &format!("Config: {}", state.active_config),
                [30.0, cy + 3.5],
                dock_w - 46.0,
                10.0,
                ctx.pal.text_primary,
                TextStyle::Bold,
            );
            cy += 22.0;
        }

        for param in &state.params {
            let need_h = if param.error.is_some() { 34.0 } else { 20.0 };
            if cy + need_h > y1 - 4.0 {
                break;
            }
            ctx.text_clipped(
                &param.name,
                [12.0, cy + 3.0],
                82.0,
                10.5,
                if param.error.is_some() {
                    ctx.pal.error
                } else {
                    ctx.pal.text_primary
                },
                TextStyle::Mono,
            );
            let is_formula = param.error.is_none()
                && (param.expr.contains('+')
                    || param.expr.contains('*')
                    || param.expr.contains('/')
                    || param.expr.contains(" - "));
            let right_txt = if param.error.is_some() {
                param.expr.clone()
            } else if is_formula {
                format!("{} = {}", param.expr, param.value)
            } else {
                param.expr.clone()
            };
            let max_rw = dock_w - 106.0;
            let rw = ctx.measure(&right_txt, 10.5, TextStyle::Mono).0.min(max_rw);
            ctx.text_clipped(
                &right_txt,
                [dock_w - 10.0 - rw, cy + 3.0],
                max_rw,
                10.5,
                if param.error.is_some() {
                    ctx.pal.error
                } else {
                    ctx.pal.add_accent
                },
                TextStyle::Mono,
            );
            if let Some(err) = &param.error {
                draw_hline(ctx.pm, 12.0, dock_w - 12.0, cy + 17.0, ctx.pal.error, 1.5);
                ctx.text_clipped(
                    err,
                    [12.0, cy + 19.0],
                    dock_w - 24.0,
                    9.5,
                    ctx.pal.error,
                    TextStyle::Regular,
                );
            }
            cy += need_h;
        }
    }
}

fn draw_dock_section_header(
    ctx: &mut DrawCtx<'_, '_>,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    title: &str,
    count_lbl: &str,
) -> f32 {
    fill_rect(ctx.pm, x, y, w, h, ctx.pal.chrome_bg);
    ctx.icon(
        CadIcon::ChevronDown,
        x + 8.0,
        y + (h - 12.0) * 0.5,
        12.0,
        ctx.pal.text_muted,
    );
    ctx.text(
        title,
        x + 24.0,
        y + (h - 10.5) * 0.5,
        10.0,
        ctx.pal.text_chrome_muted,
        TextStyle::Bold,
    );
    let cw = ctx.measure(count_lbl, 9.5, TextStyle::Mono).0 + 10.0;
    fill_rounded(
        ctx.pm,
        x + w - cw - 8.0,
        y + (h - 15.0) * 0.5,
        cw,
        15.0,
        3.5,
        ctx.pal.panel_bg,
    );
    ctx.text(
        count_lbl,
        x + w - cw - 3.0,
        y + (h - 10.0) * 0.5,
        9.5,
        ctx.pal.text_muted,
        TextStyle::Mono,
    );
    y + h
}

fn draw_rollback_bar(ctx: &mut DrawCtx<'_, '_>, x: f32, y: f32, w: f32) {
    fill_rect(ctx.pm, x, y, w - 5.0, 2.5, ctx.pal.cut_accent);
    fill_circle(ctx.pm, x + w - 4.0, y + 1.25, 3.5, ctx.pal.cut_accent);
}

fn draw_viewport_hud(ctx: &mut DrawCtx<'_, '_>, state: &StudioState, layout: &LayoutMetrics) {
    let [vx, vy, vw, vh] = layout.viewport_rect;
    let vx_f = vx as f32;
    let vy_f = vy as f32;
    let vw_f = vw as f32;
    let vh_f = vh as f32;
    let hl = ctx.hairline();

    let vc_offset = if state.lifecycle == LifecycleState::Released {
        40.0_f32
    } else {
        0.0_f32
    };

    // LifecycleState::Released read-only banner across top of viewport
    if state.lifecycle == LifecycleState::Released {
        let ban_h = 32.0_f32;
        let ban_bg = if ctx.pal.is_dark {
            [68, 32, 16, 236]
        } else {
            [255, 237, 213, 246]
        };
        fill_rect(ctx.pm, vx_f, vy_f, vw_f, ban_h, ban_bg);
        draw_hline(
            ctx.pm,
            vx_f,
            vx_f + vw_f,
            vy_f + ban_h - hl,
            ctx.pal.warning_pill_bg,
            hl,
        );
        ctx.icon(
            CadIcon::Lock,
            vx_f + 14.0,
            vy_f + 8.5,
            15.0,
            ctx.pal.warning_pill_bg,
        );
        ctx.text(
            "RELEASED REVISION (READ-ONLY) | Edits blocked by release lock.",
            vx_f + 36.0,
            vy_f + 9.5,
            11.0,
            ctx.pal.text_primary,
            TextStyle::Bold,
        );
        let btn_lbl = "Create Revision";
        let lbl_w = ctx.measure(btn_lbl, 10.5, TextStyle::Bold).0;
        let bw = lbl_w + 20.0;
        let bx = vx_f + vw_f - bw - 14.0;
        if bx > vx_f + 380.0 {
            fill_rounded(
                ctx.pm,
                bx,
                vy_f + 5.5,
                bw,
                21.0,
                4.0,
                ctx.pal.warning_pill_bg,
            );
            ctx.text(
                btn_lbl,
                bx + (bw - lbl_w) * 0.5,
                vy_f + 9.5,
                10.5,
                ctx.pal.badge_ink_light,
                TextStyle::Bold,
            );
        }
    }

    let vc_x = vx_f + vw_f - 88.0;
    let vc_y = vy_f + 12.0 + vc_offset;

    if vc_offset > 0.0 && state.scene.show_viewcube && vw >= 110 && vh >= 170 {
        draw_studio_viewcube(ctx, &state.scene, vc_x, vc_y);
    }

    // Top-right Shading Mode Pill strictly left of the 76x76 ViewCube
    let shading_lbl = shading_label(state.scene.shading);
    let mode_tw = ctx.measure(shading_lbl, 11.0, TextStyle::Bold).0;
    let pill_w = (22.0 + mode_tw + 20.0).clamp(118.0, 156.0);
    let pill_h = 26.0_f32;
    let pill_right = vc_x - 12.0;
    let pill_x = pill_right - pill_w;
    let pill_y = vy_f + 14.0 + vc_offset;

    if pill_x > vx_f + 70.0 && state.scene.show_viewcube {
        let bg = [
            ctx.pal.popover_bg[0],
            ctx.pal.popover_bg[1],
            ctx.pal.popover_bg[2],
            238,
        ];
        fill_rounded(ctx.pm, pill_x, pill_y, pill_w, pill_h, 6.0, bg);
        stroke_rounded(
            ctx.pm,
            pill_x,
            pill_y,
            pill_w,
            pill_h,
            6.0,
            if state.active_mode_pill_open {
                ctx.pal.cta_bg
            } else {
                ctx.pal.border
            },
            hl,
        );
        ctx.icon(
            CadIcon::Cube,
            pill_x + 7.0,
            pill_y + 6.0,
            14.0,
            ctx.pal.text_primary,
        );
        ctx.text(
            shading_lbl,
            pill_x + 25.0,
            pill_y + 7.0,
            11.0,
            ctx.pal.text_primary,
            TextStyle::Bold,
        );
        ctx.icon(
            CadIcon::ChevronDown,
            pill_x + pill_w - 17.0,
            pill_y + 7.0,
            12.0,
            ctx.pal.text_muted,
        );

        if state.active_mode_pill_open {
            let menu_w = 156.0_f32;
            let menu_x = (vc_x - menu_w - 12.0).max(vx_f + 12.0);
            draw_shading_dropdown(ctx, state.scene.shading, menu_x, pill_y + pill_h + 4.0);
        }
    }

    // ViewCube hover halo + Ortho/Persp & Fit controls strictly below 76x76 ViewCube
    if state.scene.show_viewcube && vw >= 110 && vh >= 130 {
        if state.viewcube_hovered {
            stroke_rounded(
                ctx.pm,
                vc_x - 2.0,
                vc_y - 2.0,
                80.0,
                80.0,
                8.0,
                ctx.pal.cta_bg,
                1.5,
            );
            let h_lbl = "Snap Iso";
            let hw = ctx.measure(h_lbl, 9.5, TextStyle::Bold).0 + 10.0;
            fill_rounded(
                ctx.pm,
                vc_x + 38.0 - hw * 0.5,
                vc_y - 9.0,
                hw,
                15.0,
                3.5,
                ctx.pal.cta_bg,
            );
            ctx.text(
                h_lbl,
                vc_x + 43.0 - hw * 0.5,
                vc_y - 7.0,
                9.5,
                ctx.pal.cta_fg,
                TextStyle::Bold,
            );
        }

        let ctrl_y = vc_y + 80.0;
        let proj_lbl = match state.scene.camera.projection {
            ProjectionMode::Perspective => "Persp",
            ProjectionMode::Orthographic => "Ortho",
        };
        let bg = [
            ctx.pal.popover_bg[0],
            ctx.pal.popover_bg[1],
            ctx.pal.popover_bg[2],
            234,
        ];
        fill_rounded(ctx.pm, vc_x, ctrl_y, 44.0, 20.0, 4.0, bg);
        stroke_rounded(ctx.pm, vc_x, ctrl_y, 44.0, 20.0, 4.0, ctx.pal.border, hl);
        ctx.text(
            proj_lbl,
            vc_x + 7.0,
            ctrl_y + 4.5,
            10.0,
            ctx.pal.text_primary,
            TextStyle::Regular,
        );

        fill_rounded(ctx.pm, vc_x + 48.0, ctrl_y, 28.0, 20.0, 4.0, bg);
        stroke_rounded(
            ctx.pm,
            vc_x + 48.0,
            ctrl_y,
            28.0,
            20.0,
            4.0,
            ctx.pal.border,
            hl,
        );
        ctx.text(
            "Fit",
            vc_x + 55.0,
            ctrl_y + 4.5,
            10.0,
            ctx.pal.add_accent,
            TextStyle::Bold,
        );
    }

    // Analysis Legend for Zebra / Curvature / DraftAngle (below ViewCube controls)
    if matches!(
        state.scene.shading,
        ShadingMode::Zebra | ShadingMode::Curvature | ShadingMode::DraftAngle
    ) && !state.zen_mode
        && vh >= 300
    {
        let leg_x = if state.scene.shading == ShadingMode::Zebra {
            vx_f + vw_f - 128.0
        } else {
            vx_f + vw_f - 104.0
        };
        draw_analysis_legend(ctx, state.scene.shading, leg_x, vy_f + 124.0 + vc_offset);
    }

    // Active Sketch or Section context pill inside top-left of viewport
    let hud_x = vx_f + 14.0;
    let hud_y = vy_f + 14.0 + vc_offset;
    if matches!(state.workspace, WorkspaceMode::Sketch) && !state.zen_mode {
        let lbl = format!("SKETCH PLANE  |  {}", state.sketch_dof_label);
        let lw = ctx.measure(&lbl, 10.5, TextStyle::Mono).0 + 24.0;
        if hud_x + lw < pill_x - 10.0 {
            let bg = [
                ctx.pal.popover_bg[0],
                ctx.pal.popover_bg[1],
                ctx.pal.popover_bg[2],
                232,
            ];
            fill_rounded(ctx.pm, hud_x, hud_y, lw, 24.0, 5.0, bg);
            stroke_rounded(ctx.pm, hud_x, hud_y, lw, 24.0, 5.0, ctx.pal.border, hl);
            ctx.text(
                &lbl,
                hud_x + 12.0,
                hud_y + 6.0,
                10.5,
                ctx.pal.text_primary,
                TextStyle::Mono,
            );
        }
    } else if !state.scene.section.planes.is_empty() && !state.zen_mode {
        let active_cnt = state.scene.section.active_planes().len();
        let lbl = format!("SECTION CLIP: {active_cnt} plane(s)  |  Cap Hatch ON");
        let tw = ctx.measure(&lbl, 10.5, TextStyle::Mono).0;
        let lw = 28.0 + tw + 12.0;
        if hud_x + lw < pill_x - 10.0 {
            let bg = [
                ctx.pal.popover_bg[0],
                ctx.pal.popover_bg[1],
                ctx.pal.popover_bg[2],
                234,
            ];
            fill_rounded(ctx.pm, hud_x, hud_y, lw, 24.0, 5.0, bg);
            stroke_rounded(ctx.pm, hud_x, hud_y, lw, 24.0, 5.0, ctx.pal.cut_accent, hl);
            ctx.icon(
                CadIcon::Section,
                hud_x + 8.0,
                hud_y + 5.0,
                14.0,
                ctx.pal.cut_accent,
            );
            ctx.text(
                &lbl,
                hud_x + 28.0,
                hud_y + 6.0,
                10.5,
                ctx.pal.text_primary,
                TextStyle::Mono,
            );
        }
    }

    // Calibrated WCAG AA/AAA & 100% DPI Swatch Matrix (B17)
    if state.show_contrast_matrix && vw >= 420 && vh >= 220 {
        draw_contrast_calibration_card(ctx, state, vx_f + 14.0, vy_f + vh_f - 142.0);
    }
}

const fn shading_label(mode: ShadingMode) -> &'static str {
    match mode {
        ShadingMode::ShadedWithEdges => "Shaded + Edges",
        ShadingMode::Wireframe => "Wireframe",
        ShadingMode::HiddenLine => "Hidden Line",
        ShadingMode::Zebra => "Zebra Stripes",
        ShadingMode::Curvature => "Curvature",
        ShadingMode::DraftAngle => "Draft Angle",
    }
}

fn draw_shading_dropdown(ctx: &mut DrawCtx<'_, '_>, active: ShadingMode, x: f32, y: f32) {
    let modes = [
        ShadingMode::ShadedWithEdges,
        ShadingMode::Wireframe,
        ShadingMode::HiddenLine,
        ShadingMode::Zebra,
        ShadingMode::Curvature,
        ShadingMode::DraftAngle,
    ];
    let w = 156.0_f32;
    let h = 8.0 + (modes.len() as f32) * 24.0;
    fill_rounded(ctx.pm, x, y, w, h, 6.0, ctx.pal.popover_bg);
    stroke_rounded(ctx.pm, x, y, w, h, 6.0, ctx.pal.border, ctx.hairline());

    for (idx, &m) in modes.iter().enumerate() {
        let ry = y + 4.0 + (idx as f32) * 24.0;
        let is_cur = m == active;
        if is_cur {
            fill_rounded(ctx.pm, x + 4.0, ry, w - 8.0, 22.0, 4.0, ctx.pal.elevated_bg);
            ctx.icon(CadIcon::Check, x + 10.0, ry + 5.0, 12.0, ctx.pal.add_accent);
        }
        ctx.text(
            shading_label(m),
            x + 28.0,
            ry + 5.0,
            11.0,
            if is_cur {
                ctx.pal.text_primary
            } else {
                ctx.pal.text_muted
            },
            if is_cur {
                TextStyle::Bold
            } else {
                TextStyle::Regular
            },
        );
    }
}

fn draw_analysis_legend(ctx: &mut DrawCtx<'_, '_>, mode: ShadingMode, x: f32, y: f32) {
    let bg = [
        ctx.pal.popover_bg[0],
        ctx.pal.popover_bg[1],
        ctx.pal.popover_bg[2],
        238,
    ];
    if mode == ShadingMode::Zebra {
        let w = 116.0_f32;
        let h = 132.0_f32;
        fill_rounded(ctx.pm, x, y, w, h, 6.0, bg);
        stroke_rounded(ctx.pm, x, y, w, h, 6.0, ctx.pal.border, ctx.hairline());
        ctx.text(
            "ZEBRA G1/G2",
            x + 10.0,
            y + 8.0,
            9.5,
            ctx.pal.text_primary,
            TextStyle::Bold,
        );
        let swatch_bg = if ctx.pal.is_dark {
            hex_rgba(0x161920, 255)
        } else {
            hex_rgba(0xF8FAFC, 255)
        };
        let rows = ["G2 Smooth", "G1 Tang.", "G0 Crease"];
        for (idx, lbl) in rows.iter().enumerate() {
            let ry = y + 28.0 + (idx as f32) * 32.0;
            let bx = x + 10.0;
            let by = ry;
            fill_rounded(ctx.pm, bx, by, 28.0, 24.0, 4.0, swatch_bg);
            stroke_rounded(ctx.pm, bx, by, 28.0, 24.0, 4.0, ctx.pal.border, 1.0);
            match idx {
                0 => {
                    let mut pb = PathBuilder::new();
                    pb.move_to(bx + 3.0, by + 17.5);
                    pb.cubic_to(
                        bx + 11.0,
                        by + 17.5,
                        bx + 17.0,
                        by + 6.0,
                        bx + 25.0,
                        by + 6.0,
                    );
                    if let Some(p) = pb.finish() {
                        stroke_vector_path(ctx.pm, &p, ctx.pal.add_accent, 2.0);
                    }
                    let mut pb2 = PathBuilder::new();
                    pb2.move_to(bx + 3.0, by + 20.5);
                    pb2.cubic_to(
                        bx + 12.0,
                        by + 20.5,
                        bx + 18.0,
                        by + 9.5,
                        bx + 25.0,
                        by + 9.5,
                    );
                    if let Some(p2) = pb2.finish() {
                        stroke_vector_path(ctx.pm, &p2, ctx.pal.text_muted, 1.0);
                    }
                }
                1 => {
                    let mut pb = PathBuilder::new();
                    pb.move_to(bx + 3.0, by + 17.5);
                    pb.line_to(bx + 14.0, by + 6.5);
                    pb.line_to(bx + 25.0, by + 17.5);
                    if let Some(p) = pb.finish() {
                        stroke_vector_path(ctx.pm, &p, ctx.pal.warning, 2.0);
                    }
                    fill_circle(ctx.pm, bx + 14.0, by + 6.5, 2.0, ctx.pal.warning);
                }
                _ => {
                    draw_segment(
                        ctx.pm,
                        [bx + 3.0, by + 18.0],
                        [bx + 12.0, by + 15.5],
                        ctx.pal.error,
                        2.0,
                    );
                    draw_segment(
                        ctx.pm,
                        [bx + 16.0, by + 8.5],
                        [bx + 25.0, by + 6.0],
                        ctx.pal.error,
                        2.0,
                    );
                    fill_circle(ctx.pm, bx + 12.0, by + 15.5, 1.8, ctx.pal.error);
                    fill_circle(ctx.pm, bx + 16.0, by + 8.5, 1.8, ctx.pal.error);
                }
            }
            ctx.text(
                lbl,
                bx + 34.0,
                by + 6.5,
                9.5,
                ctx.pal.text_primary,
                TextStyle::Mono,
            );
        }
        return;
    }

    let w = 92.0_f32;
    let h = 166.0_f32;
    fill_rounded(ctx.pm, x, y, w, h, 6.0, bg);
    stroke_rounded(ctx.pm, x, y, w, h, 6.0, ctx.pal.border, ctx.hairline());

    let (title, top_lbl, mid_lbl, bot_lbl, ramp_stops): (&str, &str, &str, &str, [[u8; 4]; 5]) =
        match mode {
            ShadingMode::Curvature => (
                "CURVATURE",
                "+0.40 mm^-1",
                "0.00 Flat",
                "-0.40 mm^-1",
                [
                    [239, 68, 68, 255],
                    [245, 158, 11, 255],
                    [16, 185, 129, 255],
                    [6, 182, 212, 255],
                    [59, 130, 246, 255],
                ],
            ),
            ShadingMode::DraftAngle => (
                "DRAFT (+Z)",
                "+5.0 deg OK",
                "0.0 deg",
                "-3.0 deg Cut",
                [
                    [16, 185, 129, 255],
                    [132, 204, 22, 255],
                    [245, 158, 11, 255],
                    [249, 115, 22, 255],
                    [239, 68, 68, 255],
                ],
            ),
            _ => return,
        };

    ctx.text(
        title,
        x + 8.0,
        y + 7.0,
        9.5,
        ctx.pal.text_primary,
        TextStyle::Bold,
    );
    let bar_x = x + 10.0;
    let bar_y = y + 25.0;
    let bar_w = 14.0_f32;
    let bar_h = 128.0_f32;
    let seg_h = bar_h / (ramp_stops.len() as f32);
    for (i, &col) in ramp_stops.iter().enumerate() {
        fill_rect(
            ctx.pm,
            bar_x,
            bar_y + (i as f32) * seg_h,
            bar_w,
            seg_h + 0.5,
            col,
        );
    }
    stroke_rect(ctx.pm, bar_x, bar_y, bar_w, bar_h, ctx.pal.border, 1.0);

    ctx.text(
        top_lbl,
        bar_x + 19.0,
        bar_y + 2.0,
        9.0,
        ctx.pal.text_primary,
        TextStyle::Mono,
    );
    ctx.text(
        mid_lbl,
        bar_x + 19.0,
        bar_y + bar_h * 0.48,
        9.0,
        ctx.pal.text_primary,
        TextStyle::Mono,
    );
    ctx.text(
        bot_lbl,
        bar_x + 19.0,
        bar_y + bar_h - 11.0,
        9.0,
        ctx.pal.text_primary,
        TextStyle::Mono,
    );
}

fn draw_contrast_calibration_card(ctx: &mut DrawCtx<'_, '_>, state: &StudioState, x: f32, y: f32) {
    let w = 382.0_f32;
    let h = 126.0_f32;
    let bg = [
        ctx.pal.popover_bg[0],
        ctx.pal.popover_bg[1],
        ctx.pal.popover_bg[2],
        242,
    ];
    fill_rounded(ctx.pm, x, y, w, h, 8.0, bg);
    stroke_rounded(ctx.pm, x, y, w, h, 8.0, ctx.pal.border, ctx.hairline());

    ctx.text(
        "Contrast & Edge Matrix (100% DPI)",
        x + 12.0,
        y + 9.0,
        10.5,
        ctx.pal.text_primary,
        TextStyle::Bold,
    );
    let theme_lbl = match state.theme {
        ThemeMode::Dark => "Dark Theme",
        ThemeMode::Light => "Studio Light",
    };
    let dw = ctx.measure(theme_lbl, 9.5, TextStyle::Mono).0 + 12.0;
    fill_rounded(
        ctx.pm,
        x + w - dw - 10.0,
        y + 7.0,
        dw,
        16.0,
        3.5,
        ctx.pal.elevated_bg,
    );
    ctx.text(
        theme_lbl,
        x + w - dw - 4.0,
        y + 9.5,
        9.5,
        ctx.pal.add_accent,
        TextStyle::Mono,
    );

    let vp_pal = ThemePalette::for_mode(state.theme);
    let crease_col = f32_to_u8_col(vp_pal.crease);
    let hover_col = f32_to_u8_col(vp_pal.hover);
    let select_col = f32_to_u8_col(vp_pal.select);
    let cut_col = f32_to_u8_col(vp_pal.cut);
    let (pri_ratio, mut_ratio) = if ctx.pal.is_dark {
        ("14.8:1 AAA", "5.6:1 AA")
    } else {
        ("17.9:1 AAA", "7.6:1 AAA")
    };
    let crease_border = if ctx.pal.is_dark {
        hex_rgba(0x9AA6B8, 255)
    } else {
        ctx.pal.text_muted
    };

    let swatches = [
        (
            "Primary Ink",
            ctx.pal.text_primary,
            pri_ratio,
            ctx.pal.border,
        ),
        ("Muted Ink", ctx.pal.text_muted, mut_ratio, ctx.pal.border),
        ("Hover Glow", hover_col, "Preselect", ctx.pal.border),
        ("Select X-Ray", select_col, "Active", ctx.pal.border),
        ("Crease / Tan", crease_col, "1.35 / 0.9px", crease_border),
        ("Cut / Cap", cut_col, "Section", ctx.pal.border),
    ];

    for (idx, (lbl, col, tag, rim_col)) in swatches.iter().enumerate() {
        let col_i = idx % 3;
        let row_i = idx / 3;
        let sx = x + 12.0 + (col_i as f32) * 120.0;
        let sy = y + 34.0 + (row_i as f32) * 42.0;
        fill_rounded(ctx.pm, sx, sy, 14.0, 26.0, 3.0, *col);
        stroke_rounded(ctx.pm, sx, sy, 14.0, 26.0, 3.0, *rim_col, 1.0);
        ctx.text(
            lbl,
            sx + 20.0,
            sy + 1.0,
            9.5,
            ctx.pal.text_primary,
            TextStyle::Bold,
        );
        ctx.text(
            tag,
            sx + 20.0,
            sy + 14.0,
            9.0,
            ctx.pal.text_muted,
            TextStyle::Mono,
        );
    }
}

fn draw_right_inspector(ctx: &mut DrawCtx<'_, '_>, state: &StudioState, layout: &LayoutMetrics) {
    let insp_w = layout.right_inspector_px as f32;
    let x0 = (layout.width - layout.right_inspector_px) as f32;
    let y0 = layout.top_bar_px as f32;
    let y1 = (layout.height - layout.bottom_strip_px) as f32;
    let hl = ctx.hairline();

    fill_rect(ctx.pm, x0, y0, insp_w, y1 - y0, ctx.pal.panel_bg);
    draw_vline(ctx.pm, x0, y0, y1, ctx.pal.border, hl);

    let mut cy = y0;
    match &state.inspector {
        InspectorPanel::Hidden | InspectorPanel::ExportModal { .. } => {}
        InspectorPanel::FeatureEdit {
            title,
            fields,
            mode_chips,
        } => {
            cy = draw_inspector_header(ctx, x0, cy, insp_w, CadIcon::Extrude, title);
            if !mode_chips.is_empty() {
                let mut cx = x0 + 12.0;
                cy += 10.0;
                for (lbl, active) in mode_chips {
                    let cw = ctx.measure(lbl, 10.0, TextStyle::Bold).0 + 14.0;
                    if cx + cw > x0 + insp_w - 10.0 {
                        cx = x0 + 12.0;
                        cy += 24.0;
                    }
                    let bg = if *active {
                        ctx.pal.cta_bg
                    } else {
                        ctx.pal.elevated_bg
                    };
                    let fg = if *active {
                        ctx.pal.cta_fg
                    } else {
                        ctx.pal.text_muted
                    };
                    fill_rounded(ctx.pm, cx, cy, cw, 20.0, 4.0, bg);
                    ctx.text(lbl, cx + 7.0, cy + 4.5, 10.0, fg, TextStyle::Bold);
                    cx += cw + 6.0;
                }
                cy += 28.0;
            } else {
                cy += 8.0;
            }
            for (k, v) in fields {
                if cy + 44.0 > y1 - 48.0 {
                    break;
                }
                ctx.text_clipped(
                    k,
                    [x0 + 12.0, cy],
                    insp_w - 24.0,
                    10.0,
                    ctx.pal.text_muted,
                    TextStyle::Bold,
                );
                cy += 14.0;
                fill_rounded(
                    ctx.pm,
                    x0 + 12.0,
                    cy,
                    insp_w - 24.0,
                    24.0,
                    4.0,
                    ctx.pal.chrome_bg,
                );
                stroke_rounded(
                    ctx.pm,
                    x0 + 12.0,
                    cy,
                    insp_w - 24.0,
                    24.0,
                    4.0,
                    ctx.pal.border,
                    hl,
                );
                ctx.text_clipped(
                    v,
                    [x0 + 20.0, cy + 6.0],
                    insp_w - 40.0,
                    11.0,
                    ctx.pal.text_primary,
                    TextStyle::Mono,
                );
                cy += 32.0;
            }
            let ok_lbl = if title.starts_with("Configurations") || title.starts_with("FamilyTable")
            {
                "Switch Config"
            } else {
                "Apply Feature"
            };
            draw_inspector_footer_actions(ctx, x0, y1, insp_w, "Cancel", ok_lbl);
        }
        InspectorPanel::DirectEdit {
            title,
            op_name,
            delta_label,
            ptn_status,
        } => {
            cy = draw_inspector_header(ctx, x0, cy, insp_w, CadIcon::MoveFace, title);
            cy += 12.0;
            ctx.text(
                "OPERATION",
                x0 + 12.0,
                cy,
                9.5,
                ctx.pal.text_muted,
                TextStyle::Bold,
            );
            cy += 14.0;
            fill_rounded(
                ctx.pm,
                x0 + 12.0,
                cy,
                insp_w - 24.0,
                24.0,
                4.0,
                ctx.pal.elevated_bg,
            );
            ctx.text(
                op_name,
                x0 + 20.0,
                cy + 6.0,
                11.0,
                ctx.pal.text_primary,
                TextStyle::Bold,
            );
            cy += 34.0;

            ctx.text(
                "DELTA VECTOR",
                x0 + 12.0,
                cy,
                9.5,
                ctx.pal.text_muted,
                TextStyle::Bold,
            );
            cy += 14.0;
            fill_rounded(
                ctx.pm,
                x0 + 12.0,
                cy,
                insp_w - 24.0,
                26.0,
                4.0,
                ctx.pal.chrome_bg,
            );
            stroke_rounded(
                ctx.pm,
                x0 + 12.0,
                cy,
                insp_w - 24.0,
                26.0,
                4.0,
                ctx.pal.add_accent,
                hl,
            );
            ctx.text_clipped(
                delta_label,
                [x0 + 20.0, cy + 7.0],
                insp_w - 40.0,
                11.5,
                ctx.pal.add_accent,
                TextStyle::Mono,
            );
            cy += 38.0;

            ctx.text(
                "PTN CONTINUITY",
                x0 + 12.0,
                cy,
                9.5,
                ctx.pal.text_muted,
                TextStyle::Bold,
            );
            cy += 14.0;
            fill_rounded(
                ctx.pm,
                x0 + 12.0,
                cy,
                insp_w - 24.0,
                44.0,
                5.0,
                ctx.pal.chrome_bg,
            );
            stroke_rounded(
                ctx.pm,
                x0 + 12.0,
                cy,
                insp_w - 24.0,
                44.0,
                5.0,
                ctx.pal.diff_added,
                hl,
            );
            ctx.icon(
                CadIcon::Check,
                x0 + 18.0,
                cy + 14.0,
                15.0,
                ctx.pal.diff_added,
            );
            draw_wrapped_text(
                ctx,
                ptn_status,
                x0 + 38.0,
                cy + 8.0,
                insp_w - 56.0,
                10.0,
                ctx.pal.text_primary,
                TextStyle::Regular,
                2,
            );
            draw_inspector_footer_actions(ctx, x0, y1, insp_w, "Cancel", "Commit Edit");
        }
        InspectorPanel::HealReport(rep) => {
            cy = draw_inspector_header(ctx, x0, cy, insp_w, CadIcon::Heal, "STEP Heal & Sew");
            cy += 10.0;
            let cards = [
                ("Entities", rep.entity_count, ctx.pal.text_primary),
                ("Solids", rep.closed_solids, ctx.pal.diff_added),
                (
                    "Open",
                    rep.open_surfaces,
                    if rep.open_surfaces > 0 {
                        ctx.pal.magenta
                    } else {
                        ctx.pal.text_muted
                    },
                ),
            ];
            let card_w = (insp_w - 36.0) / 3.0;
            for (i, (lbl, val, col)) in cards.iter().enumerate() {
                let cx = x0 + 12.0 + (i as f32) * (card_w + 6.0);
                fill_rounded(ctx.pm, cx, cy, card_w, 42.0, 4.0, ctx.pal.chrome_bg);
                stroke_rounded(ctx.pm, cx, cy, card_w, 42.0, 4.0, ctx.pal.border, hl);
                let vs = format!("{val}");
                ctx.text(&vs, cx + 8.0, cy + 6.0, 14.0, *col, TextStyle::Mono);
                ctx.text(
                    lbl,
                    cx + 8.0,
                    cy + 25.0,
                    9.5,
                    ctx.pal.text_muted,
                    TextStyle::Regular,
                );
            }
            cy += 52.0;

            let rows = [
                ("Merged Vertices", rep.merged_vertices),
                ("Merged Edges", rep.merged_edges),
                ("Split T-Edges", rep.split_edges),
                ("Flipped Faces Repaired", rep.flipped_faces),
                ("Removed Slivers", rep.removed_slivers),
                ("Repaired PCurves", rep.repaired_pcurves),
            ];
            for (lbl, cnt) in rows {
                ctx.text(
                    lbl,
                    x0 + 12.0,
                    cy,
                    10.5,
                    ctx.pal.text_muted,
                    TextStyle::Regular,
                );
                let cs = format!("{cnt}");
                let cw = ctx.measure(&cs, 10.5, TextStyle::Mono).0;
                ctx.text(
                    &cs,
                    x0 + insp_w - 14.0 - cw,
                    cy,
                    10.5,
                    if cnt > 0 {
                        ctx.pal.add_accent
                    } else {
                        ctx.pal.text_primary
                    },
                    TextStyle::Mono,
                );
                cy += 18.0;
            }

            // Sew Tolerance Slider
            cy += 8.0;
            draw_hline(
                ctx.pm,
                x0 + 12.0,
                x0 + insp_w - 12.0,
                cy,
                ctx.pal.border,
                hl,
            );
            cy += 10.0;
            ctx.text(
                "SEW TOLERANCE",
                x0 + 12.0,
                cy,
                9.5,
                ctx.pal.text_muted,
                TextStyle::Bold,
            );
            let tol_lbl = "0.050 mm";
            let tw = ctx.measure(tol_lbl, 10.0, TextStyle::Mono).0;
            ctx.text(
                tol_lbl,
                x0 + insp_w - 12.0 - tw,
                cy,
                10.0,
                ctx.pal.add_accent,
                TextStyle::Mono,
            );
            cy += 18.0;
            let track_w = insp_w - 24.0;
            fill_rounded(ctx.pm, x0 + 12.0, cy, track_w, 4.0, 2.0, ctx.pal.chrome_bg);
            let fill_frac = if rep.open_surfaces > 0 { 0.32 } else { 0.52 };
            fill_rounded(
                ctx.pm,
                x0 + 12.0,
                cy,
                track_w * fill_frac,
                4.0,
                2.0,
                if rep.open_surfaces > 0 {
                    ctx.pal.magenta
                } else {
                    ctx.pal.add_accent
                },
            );
            fill_circle(
                ctx.pm,
                x0 + 12.0 + track_w * fill_frac,
                cy + 2.0,
                6.0,
                ctx.pal.text_primary,
            );
            cy += 18.0;

            if !rep.warnings.is_empty() {
                ctx.text(
                    "WARNINGS",
                    x0 + 12.0,
                    cy,
                    9.5,
                    ctx.pal.warning,
                    TextStyle::Bold,
                );
                cy += 14.0;
                for w in &rep.warnings {
                    if cy + 32.0 > y1 - 80.0 {
                        break;
                    }
                    fill_rounded(
                        ctx.pm,
                        x0 + 12.0,
                        cy,
                        insp_w - 24.0,
                        34.0,
                        4.0,
                        ctx.pal.chrome_bg,
                    );
                    draw_wrapped_text(
                        ctx,
                        w,
                        x0 + 18.0,
                        cy + 5.0,
                        insp_w - 36.0,
                        9.5,
                        if rep.open_surfaces > 0 {
                            ctx.pal.magenta
                        } else {
                            ctx.pal.text_muted
                        },
                        TextStyle::Regular,
                        2,
                    );
                    cy += 40.0;
                }
            }

            if cy + 68.0 <= y1 - 8.0 {
                cy += 4.0;
                let btn_w = insp_w - 24.0;
                let sew_lbl = "Re-Sew Tolerance";
                let sw = ctx.measure(sew_lbl, 10.5, TextStyle::Bold).0;
                fill_rounded(ctx.pm, x0 + 12.0, cy, btn_w, 26.0, 4.0, ctx.pal.cta_bg);
                ctx.text(
                    sew_lbl,
                    x0 + 12.0 + (btn_w - sw) * 0.5,
                    cy + 7.0,
                    10.5,
                    ctx.pal.cta_fg,
                    TextStyle::Bold,
                );
                cy += 34.0;

                let edge_lbl = "Highlight Free Edges";
                let ew = ctx.measure(edge_lbl, 10.5, TextStyle::Bold).0;
                let edge_rim = if rep.open_surfaces > 0 {
                    ctx.pal.magenta
                } else {
                    ctx.pal.border
                };
                fill_rounded(ctx.pm, x0 + 12.0, cy, btn_w, 26.0, 4.0, ctx.pal.elevated_bg);
                stroke_rounded(ctx.pm, x0 + 12.0, cy, btn_w, 26.0, 4.0, edge_rim, hl);
                ctx.text(
                    edge_lbl,
                    x0 + 12.0 + (btn_w - ew) * 0.5,
                    cy + 7.0,
                    10.5,
                    ctx.pal.text_primary,
                    TextStyle::Bold,
                );
            }
        }
        InspectorPanel::Measure(res) => {
            cy = draw_inspector_header(ctx, x0, cy, insp_w, CadIcon::Measure, "Measure Probe");
            cy += 10.0;
            ctx.text(
                "MIN GAP (WALL-TO-WALL)",
                x0 + 12.0,
                cy,
                9.5,
                ctx.pal.text_muted,
                TextStyle::Bold,
            );
            cy += 14.0;
            fill_rounded(
                ctx.pm,
                x0 + 12.0,
                cy,
                insp_w - 24.0,
                32.0,
                5.0,
                ctx.pal.chrome_bg,
            );
            stroke_rounded(
                ctx.pm,
                x0 + 12.0,
                cy,
                insp_w - 24.0,
                32.0,
                5.0,
                ctx.pal.cta_bg,
                hl,
            );
            ctx.text(
                &format!("{:.3} mm", res.min_distance_mm),
                x0 + 20.0,
                cy + 8.0,
                14.5,
                ctx.pal.add_accent,
                TextStyle::Mono,
            );
            cy += 42.0;

            if let Some(cd) = res.center_distance_mm {
                draw_kv_row(
                    ctx,
                    x0,
                    cy,
                    insp_w,
                    "Center-to-Center",
                    &format!("{cd:.3} mm"),
                );
                cy += 20.0;
            }
            if let Some(md) = res.max_distance_mm {
                draw_kv_row(
                    ctx,
                    x0,
                    cy,
                    insp_w,
                    "Max Outer Wall",
                    &format!("{md:.3} mm"),
                );
                cy += 20.0;
            }
            if let Some(ang) = res.angle_deg {
                draw_kv_row(ctx, x0, cy, insp_w, "Axial Angle", &format!("{ang:.2} deg"));
                cy += 20.0;
            }
            cy += 4.0;
            draw_hline(
                ctx.pm,
                x0 + 12.0,
                x0 + insp_w - 12.0,
                cy,
                ctx.pal.border,
                hl,
            );
            cy += 10.0;
            ctx.text(
                "XYZ DELTAS",
                x0 + 12.0,
                cy,
                9.5,
                ctx.pal.text_muted,
                TextStyle::Bold,
            );
            cy += 15.0;
            draw_kv_row(
                ctx,
                x0,
                cy,
                insp_w,
                "dX",
                &format!("{:+.3} mm", res.delta_xyz_mm[0]),
            );
            cy += 18.0;
            draw_kv_row(
                ctx,
                x0,
                cy,
                insp_w,
                "dY",
                &format!("{:+.3} mm", res.delta_xyz_mm[1]),
            );
            cy += 18.0;
            draw_kv_row(
                ctx,
                x0,
                cy,
                insp_w,
                "dZ",
                &format!("{:+.3} mm", res.delta_xyz_mm[2]),
            );
            cy += 22.0;

            if let Some(mass_txt) = &state.mass_summary {
                draw_hline(
                    ctx.pm,
                    x0 + 12.0,
                    x0 + insp_w - 12.0,
                    cy,
                    ctx.pal.border,
                    hl,
                );
                cy += 10.0;
                ctx.text(
                    "MASS PROPERTIES",
                    x0 + 12.0,
                    cy,
                    9.5,
                    ctx.pal.text_muted,
                    TextStyle::Bold,
                );
                cy += 15.0;
                fill_rounded(
                    ctx.pm,
                    x0 + 12.0,
                    cy,
                    insp_w - 24.0,
                    56.0,
                    5.0,
                    ctx.pal.chrome_bg,
                );
                draw_wrapped_text(
                    ctx,
                    mass_txt,
                    x0 + 18.0,
                    cy + 7.0,
                    insp_w - 36.0,
                    10.0,
                    ctx.pal.text_primary,
                    TextStyle::Mono,
                    3,
                );
            }
        }
        InspectorPanel::CstDiff {
            old_lines,
            new_lines,
            volume_delta_mm3,
            mass_delta_g,
        } => {
            cy = draw_inspector_header(ctx, x0, cy, insp_w, CadIcon::Diff, "Git CST & 3D Diff");
            cy += 8.0;
            // DiffTag legend
            let removed_dot = if ctx.pal.is_dark {
                hex_rgba(0xEF4444, 255)
            } else {
                ctx.pal.error_pill_bg
            };
            let tags = [
                ("Added", ctx.pal.diff_added),
                ("Removed", removed_dot),
                ("Modified", ctx.pal.warning),
            ];
            let mut tx = x0 + 12.0;
            for (lbl, col) in tags {
                fill_circle(ctx.pm, tx + 4.0, cy + 7.0, 4.0, col);
                ctx.text(
                    lbl,
                    tx + 11.0,
                    cy + 2.0,
                    9.5,
                    ctx.pal.text_primary,
                    TextStyle::Regular,
                );
                tx += 76.0;
            }
            cy += 22.0;
            draw_kv_row(
                ctx,
                x0,
                cy,
                insp_w,
                "Volume Delta",
                &format!("{:+.1} mm3", volume_delta_mm3),
            );
            cy += 18.0;
            draw_kv_row(
                ctx,
                x0,
                cy,
                insp_w,
                "Mass Delta",
                &format!("{:+.2} g", mass_delta_g),
            );
            cy += 22.0;
            draw_hline(
                ctx.pm,
                x0 + 12.0,
                x0 + insp_w - 12.0,
                cy,
                ctx.pal.border,
                hl,
            );
            cy += 8.0;
            ctx.text(
                ".CALIBR CST DIFF",
                x0 + 12.0,
                cy,
                9.5,
                ctx.pal.text_muted,
                TextStyle::Bold,
            );
            cy += 15.0;

            for line in old_lines {
                if cy + 16.0 > y1 - 8.0 {
                    break;
                }
                let bg = if ctx.pal.is_dark {
                    [62, 22, 24, 210]
                } else {
                    [254, 226, 226, 255]
                };
                fill_rect(ctx.pm, x0 + 10.0, cy, insp_w - 20.0, 15.0, bg);
                ctx.text_clipped(
                    &format!("- {line}"),
                    [x0 + 14.0, cy + 2.5],
                    insp_w - 28.0,
                    9.5,
                    ctx.pal.error,
                    TextStyle::Mono,
                );
                cy += 16.0;
            }
            for line in new_lines {
                if cy + 16.0 > y1 - 8.0 {
                    break;
                }
                let bg = if ctx.pal.is_dark {
                    [16, 54, 38, 210]
                } else {
                    [209, 250, 229, 255]
                };
                fill_rect(ctx.pm, x0 + 10.0, cy, insp_w - 20.0, 15.0, bg);
                ctx.text_clipped(
                    &format!("+ {line}"),
                    [x0 + 14.0, cy + 2.5],
                    insp_w - 28.0,
                    9.5,
                    ctx.pal.diff_added,
                    TextStyle::Mono,
                );
                cy += 16.0;
            }
        }
        InspectorPanel::ErrorDetail {
            title,
            code,
            detail,
            hint,
        } => {
            cy = draw_inspector_header(ctx, x0, cy, insp_w, CadIcon::Error, title);
            cy += 12.0;
            let code_w = (ctx.measure(code, 9.5, TextStyle::Bold).0 + 16.0).min(insp_w - 24.0);
            fill_rounded(
                ctx.pm,
                x0 + 12.0,
                cy,
                code_w,
                20.0,
                4.0,
                ctx.pal.error_pill_bg,
            );
            ctx.text_clipped(
                code,
                [x0 + 20.0, cy + 5.0],
                insp_w - 36.0,
                9.5,
                ctx.pal.badge_ink_light,
                TextStyle::Bold,
            );
            cy += 28.0;

            ctx.text(
                "DIAGNOSTIC",
                x0 + 12.0,
                cy,
                9.5,
                ctx.pal.text_muted,
                TextStyle::Bold,
            );
            cy += 14.0;
            fill_rounded(
                ctx.pm,
                x0 + 12.0,
                cy,
                insp_w - 24.0,
                124.0,
                5.0,
                ctx.pal.chrome_bg,
            );
            stroke_rounded(
                ctx.pm,
                x0 + 12.0,
                cy,
                insp_w - 24.0,
                124.0,
                5.0,
                ctx.pal.error,
                hl,
            );
            draw_wrapped_text(
                ctx,
                detail,
                x0 + 18.0,
                cy + 8.0,
                insp_w - 36.0,
                9.5,
                ctx.pal.text_primary,
                TextStyle::Mono,
                8,
            );
            cy += 136.0;

            ctx.text(
                "RESOLUTION",
                x0 + 12.0,
                cy,
                9.5,
                ctx.pal.add_accent,
                TextStyle::Bold,
            );
            cy += 14.0;
            fill_rounded(
                ctx.pm,
                x0 + 12.0,
                cy,
                insp_w - 24.0,
                74.0,
                5.0,
                ctx.pal.chrome_bg,
            );
            stroke_rounded(
                ctx.pm,
                x0 + 12.0,
                cy,
                insp_w - 24.0,
                74.0,
                5.0,
                ctx.pal.border,
                hl,
            );
            draw_wrapped_text(
                ctx,
                hint,
                x0 + 18.0,
                cy + 8.0,
                insp_w - 36.0,
                10.0,
                ctx.pal.text_muted,
                TextStyle::Regular,
                4,
            );
        }
        InspectorPanel::ModelStoreDrawer {
            check_ok,
            vef,
            euler_r,
            euler_chi,
            solid_count,
            digest_short,
            undo_capacity,
            undo_entries,
        } => {
            cy = draw_inspector_header(ctx, x0, cy, insp_w, CadIcon::Check, "Check & Store");
            cy += 10.0;
            let (status_bg, status_fg) = if *check_ok {
                if ctx.pal.is_dark {
                    (ctx.pal.diff_added, ctx.pal.badge_ink_dark)
                } else {
                    (ctx.pal.cta_bg, ctx.pal.cta_fg)
                }
            } else {
                (ctx.pal.error_pill_bg, ctx.pal.badge_ink_light)
            };
            let status_lbl = if *check_ok {
                "MANIFOLD & EULER PASS"
            } else {
                "TOPOLOGY CHECK FAILED"
            };
            fill_rounded(ctx.pm, x0 + 12.0, cy, insp_w - 24.0, 26.0, 4.0, status_bg);
            ctx.text(
                status_lbl,
                x0 + 20.0,
                cy + 7.0,
                10.5,
                status_fg,
                TextStyle::Bold,
            );
            cy += 34.0;

            let vef_cols = [("Vertices", vef.0), ("Edges", vef.1), ("Faces", vef.2)];
            let cw = (insp_w - 36.0) / 3.0;
            for (i, (lbl, val)) in vef_cols.iter().enumerate() {
                let cx = x0 + 12.0 + (i as f32) * (cw + 6.0);
                fill_rounded(ctx.pm, cx, cy, cw, 40.0, 4.0, ctx.pal.chrome_bg);
                stroke_rounded(ctx.pm, cx, cy, cw, 40.0, 4.0, ctx.pal.border, hl);
                ctx.text(
                    &format!("{val}"),
                    cx + 8.0,
                    cy + 6.0,
                    13.0,
                    ctx.pal.text_primary,
                    TextStyle::Mono,
                );
                ctx.text(
                    lbl,
                    cx + 8.0,
                    cy + 24.0,
                    9.0,
                    ctx.pal.text_muted,
                    TextStyle::Regular,
                );
            }
            cy += 46.0;

            let euler_formula = if *euler_r > 0 {
                format!(
                    "{solid_count} Solids | V-E+F-R: {} - {} + {} - {} = {euler_chi}",
                    vef.0, vef.1, vef.2, euler_r
                )
            } else {
                format!(
                    "{solid_count} Solids | V-E+F: {} - {} + {} = {euler_chi}",
                    vef.0, vef.1, vef.2
                )
            };
            fill_rounded(
                ctx.pm,
                x0 + 12.0,
                cy,
                insp_w - 24.0,
                22.0,
                4.0,
                ctx.pal.chrome_bg,
            );
            stroke_rounded(
                ctx.pm,
                x0 + 12.0,
                cy,
                insp_w - 24.0,
                22.0,
                4.0,
                ctx.pal.border,
                hl,
            );
            ctx.text_clipped(
                &euler_formula,
                [x0 + 18.0, cy + 5.5],
                insp_w - 36.0,
                9.5,
                ctx.pal.add_accent,
                TextStyle::Mono,
            );
            cy += 32.0;

            ctx.text(
                "BLAKE3 CANONICAL DIGEST",
                x0 + 12.0,
                cy,
                9.5,
                ctx.pal.text_muted,
                TextStyle::Bold,
            );
            cy += 14.0;
            fill_rounded(
                ctx.pm,
                x0 + 12.0,
                cy,
                insp_w - 24.0,
                24.0,
                4.0,
                ctx.pal.chrome_bg,
            );
            let copy_w = 40.0_f32;
            let copy_x = x0 + insp_w - 16.0 - copy_w;
            ctx.text_clipped(
                digest_short,
                [x0 + 18.0, cy + 6.0],
                insp_w - 36.0 - copy_w - 6.0,
                10.0,
                ctx.pal.add_accent,
                TextStyle::Mono,
            );
            fill_rounded(
                ctx.pm,
                copy_x,
                cy + 4.0,
                copy_w,
                16.0,
                3.0,
                ctx.pal.elevated_bg,
            );
            stroke_rounded(
                ctx.pm,
                copy_x,
                cy + 4.0,
                copy_w,
                16.0,
                3.0,
                ctx.pal.border,
                0.8,
            );
            let cp_lbl = "Copy";
            let cp_w = ctx.measure(cp_lbl, 9.0, TextStyle::Bold).0;
            ctx.text(
                cp_lbl,
                copy_x + (copy_w - cp_w) * 0.5,
                cy + 6.5,
                9.0,
                ctx.pal.text_primary,
                TextStyle::Bold,
            );
            cy += 34.0;

            draw_hline(
                ctx.pm,
                x0 + 12.0,
                x0 + insp_w - 12.0,
                cy,
                ctx.pal.border,
                hl,
            );
            cy += 10.0;
            ctx.text(
                "UNDO HISTORY",
                x0 + 12.0,
                cy,
                9.5,
                ctx.pal.text_muted,
                TextStyle::Bold,
            );
            let depth_lbl = format!("{} / {}", undo_entries.len(), undo_capacity);
            let dw = ctx.measure(&depth_lbl, 9.5, TextStyle::Mono).0;
            ctx.text(
                &depth_lbl,
                x0 + insp_w - 12.0 - dw,
                cy,
                9.5,
                ctx.pal.add_accent,
                TextStyle::Mono,
            );
            cy += 16.0;
            for (i, entry) in undo_entries.iter().enumerate() {
                if cy + 24.0 > y1 - 10.0 {
                    break;
                }
                fill_rounded(
                    ctx.pm,
                    x0 + 12.0,
                    cy,
                    insp_w - 24.0,
                    22.0,
                    4.0,
                    ctx.pal.chrome_bg,
                );
                ctx.text(
                    &format!("#{}", undo_entries.len() - i),
                    x0 + 18.0,
                    cy + 5.5,
                    9.5,
                    ctx.pal.add_accent,
                    TextStyle::Mono,
                );
                ctx.text_clipped(
                    entry,
                    [x0 + 42.0, cy + 5.5],
                    insp_w - 60.0,
                    10.0,
                    ctx.pal.text_primary,
                    TextStyle::Regular,
                );
                cy += 26.0;
            }
        }
    }
}

fn draw_inspector_header(
    ctx: &mut DrawCtx<'_, '_>,
    x: f32,
    y: f32,
    w: f32,
    icon: CadIcon,
    title: &str,
) -> f32 {
    let h = 34.0;
    fill_rect(ctx.pm, x + 1.0, y, w - 1.0, h, ctx.pal.chrome_bg);
    draw_hline(
        ctx.pm,
        x + 1.0,
        x + w,
        y + h - ctx.hairline(),
        ctx.pal.border,
        ctx.hairline(),
    );
    ctx.icon(icon, x + 12.0, y + 9.0, 16.0, ctx.pal.text_primary);
    ctx.text_clipped(
        title,
        [x + 34.0, y + 10.0],
        w - 46.0,
        12.0,
        ctx.pal.text_primary,
        TextStyle::Bold,
    );
    y + h
}

fn draw_kv_row(ctx: &mut DrawCtx<'_, '_>, x: f32, y: f32, w: f32, key: &str, val: &str) {
    ctx.text(
        key,
        x + 12.0,
        y,
        10.5,
        ctx.pal.text_muted,
        TextStyle::Regular,
    );
    let vw = ctx.measure(val, 10.5, TextStyle::Mono).0;
    ctx.text(
        val,
        x + w - 14.0 - vw,
        y,
        10.5,
        ctx.pal.text_primary,
        TextStyle::Mono,
    );
}

fn draw_inspector_footer_actions(
    ctx: &mut DrawCtx<'_, '_>,
    x0: f32,
    y1: f32,
    w: f32,
    cancel_lbl: &str,
    ok_lbl: &str,
) {
    let fy = y1 - 40.0;
    draw_hline(ctx.pm, x0 + 1.0, x0 + w, fy, ctx.pal.border, ctx.hairline());
    let btn_w = (w - 30.0) * 0.5;
    fill_rounded(
        ctx.pm,
        x0 + 12.0,
        fy + 8.0,
        btn_w,
        24.0,
        4.0,
        ctx.pal.elevated_bg,
    );
    stroke_rounded(
        ctx.pm,
        x0 + 12.0,
        fy + 8.0,
        btn_w,
        24.0,
        4.0,
        ctx.pal.border,
        0.9,
    );
    let cw = ctx.measure(cancel_lbl, 10.5, TextStyle::Regular).0;
    ctx.text_clipped(
        cancel_lbl,
        [x0 + 12.0 + ((btn_w - cw) * 0.5).max(4.0), fy + 14.0],
        btn_w - 8.0,
        10.5,
        ctx.pal.text_primary,
        TextStyle::Regular,
    );
    fill_rounded(
        ctx.pm,
        x0 + 18.0 + btn_w,
        fy + 8.0,
        btn_w,
        24.0,
        4.0,
        ctx.pal.cta_bg,
    );
    let ow = ctx.measure(ok_lbl, 10.5, TextStyle::Bold).0;
    ctx.text_clipped(
        ok_lbl,
        [x0 + 18.0 + btn_w + ((btn_w - ow) * 0.5).max(4.0), fy + 14.0],
        btn_w - 8.0,
        10.5,
        ctx.pal.cta_fg,
        TextStyle::Bold,
    );
}

fn draw_bottom_strip(
    ctx: &mut DrawCtx<'_, '_>,
    state: &StudioState,
    layout: &LayoutMetrics,
    bars: &TopChromeHeights,
) {
    let w = layout.width as f32;
    let h = layout.height as f32;
    let hl = ctx.hairline();
    let y_strip = h - (bars.bottom_total as f32);

    // 1. Timeline / Rollback Scrub Bar
    if bars.timeline > 0 {
        let th = bars.timeline as f32;
        fill_rect(ctx.pm, 0.0, y_strip, w, th, ctx.pal.panel_bg);
        draw_hline(ctx.pm, 0.0, w, y_strip, ctx.pal.border, hl);
        draw_hline(ctx.pm, 0.0, w, y_strip + th - hl, ctx.pal.border, hl);

        ctx.text(
            "TIMELINE",
            12.0,
            y_strip + (th - 10.0) * 0.5,
            9.0,
            ctx.pal.text_muted,
            TextStyle::Bold,
        );
        let mut px = 78.0;
        let pip_sz = (th - 8.0).clamp(16.0, 20.0);
        let pip_y = y_strip + (th - pip_sz) * 0.5;
        let mut drew_rb = false;

        for (idx, row) in state.features.iter().enumerate() {
            if px + pip_sz > w - 24.0 {
                break;
            }
            let bg = if row.is_selected {
                ctx.pal.elevated_bg
            } else {
                ctx.pal.chrome_bg
            };
            fill_rounded(ctx.pm, px, pip_y, pip_sz, pip_sz, 3.5, bg);
            let border_col = if row.has_error {
                ctx.pal.error
            } else if row.is_selected {
                ctx.pal.cta_bg
            } else {
                ctx.pal.border
            };
            stroke_rounded(ctx.pm, px, pip_y, pip_sz, pip_sz, 3.5, border_col, 1.0);
            ctx.icon(
                row.icon,
                px + (pip_sz - 12.0) * 0.5,
                pip_y + (pip_sz - 12.0) * 0.5,
                12.0,
                if row.suppressed || row.rolled_back {
                    ctx.pal.text_muted
                } else {
                    ctx.pal.text_primary
                },
            );
            px += pip_sz + 5.0;

            if state.rollback_index == Some(idx) {
                fill_rect(ctx.pm, px, y_strip + 3.0, 2.5, th - 6.0, ctx.pal.cut_accent);
                px += 7.0;
                drew_rb = true;
            }
        }
        if !drew_rb && !state.features.is_empty() && state.rollback_index.is_none() {
            fill_rect(ctx.pm, px, y_strip + 3.0, 2.5, th - 6.0, ctx.pal.cut_accent);
        }
    }

    // 2. Slim Status Strip
    let sy = h - (bars.status as f32);
    let sh = bars.status as f32;
    fill_rect(ctx.pm, 0.0, sy, w, sh, ctx.pal.chrome_bg);
    if bars.timeline == 0 {
        draw_hline(ctx.pm, 0.0, w, sy, ctx.pal.border, hl);
    }

    let ty = sy + (sh - 10.5) * 0.5;
    let items = [
        format!("Units: {}", state.unit_label),
        state.sketch_dof_label.clone(),
        state.fps_label.clone(),
        format!("Nav: {}", nav_preset_label(state.nav_preset)),
    ];
    let mut sx = 12.0;
    let mut nav_anchor_x = sx;
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            draw_vline(ctx.pm, sx, sy + 5.0, sy + sh - 5.0, ctx.pal.border, hl);
            sx += 10.0;
        }
        if idx == 3 {
            nav_anchor_x = sx;
        }
        let col = if idx == 1
            && (state.sketch_dof_label.contains("conflict")
                || state.sketch_dof_label.contains("Error")
                || state.sketch_dof_label.contains("Broken"))
        {
            ctx.pal.error
        } else {
            ctx.pal.text_chrome_muted
        };
        ctx.text(item, sx, ty, 10.0, col, TextStyle::Mono);
        sx += ctx.measure(item, 10.0, TextStyle::Mono).0 + 10.0;
    }

    let sel_w = ctx.measure(&state.selection_label, 10.0, TextStyle::Mono).0;
    ctx.text(
        &state.selection_label,
        w - 14.0 - sel_w,
        ty,
        10.0,
        ctx.pal.text_primary,
        TextStyle::Mono,
    );

    if state.nav_menu_open {
        let menu_bottom = if bars.timeline > 0 {
            y_strip - 6.0
        } else {
            sy - 6.0
        };
        draw_nav_preset_menu(ctx, state.nav_preset, nav_anchor_x, menu_bottom);
    }
}

const fn nav_preset_label(preset: NavPreset) -> &'static str {
    match preset {
        NavPreset::Calibr => "Calibr Default",
        NavPreset::ClassicCad => "Classic CAD",
        NavPreset::Trackpad => "Trackpad",
        NavPreset::RightDrag => "Right-Drag Orbit",
        NavPreset::MiddleOrbit => "Middle Orbit",
        NavPreset::ShiftMiddlePan => "Shift+Middle Pan",
    }
}

fn draw_nav_preset_menu(ctx: &mut DrawCtx<'_, '_>, active: NavPreset, x: f32, bottom_y: f32) {
    let presets = [
        NavPreset::Calibr,
        NavPreset::ClassicCad,
        NavPreset::Trackpad,
        NavPreset::RightDrag,
        NavPreset::MiddleOrbit,
        NavPreset::ShiftMiddlePan,
    ];
    let w = 176.0_f32;
    let h = 10.0 + (presets.len() as f32) * 23.0;
    let y = (bottom_y - h).max(40.0);
    fill_rounded(ctx.pm, x, y, w, h, 6.0, ctx.pal.popover_bg);
    stroke_rounded(ctx.pm, x, y, w, h, 6.0, ctx.pal.border, 1.25);

    for (idx, &p) in presets.iter().enumerate() {
        let ry = y + 5.0 + (idx as f32) * 23.0;
        let is_cur = p == active;
        if is_cur {
            fill_rounded(ctx.pm, x + 4.0, ry, w - 8.0, 21.0, 4.0, ctx.pal.elevated_bg);
            ctx.icon(CadIcon::Check, x + 10.0, ry + 4.5, 12.0, ctx.pal.add_accent);
        }
        ctx.text(
            nav_preset_label(p),
            x + 28.0,
            ry + 4.5,
            10.5,
            if is_cur {
                ctx.pal.text_primary
            } else {
                ctx.pal.text_muted
            },
            if is_cur {
                TextStyle::Bold
            } else {
                TextStyle::Regular
            },
        );
    }
}

fn draw_floating_overlays(ctx: &mut DrawCtx<'_, '_>, state: &StudioState, layout: &LayoutMetrics) {
    let w = layout.width as f32;
    let h = layout.height as f32;
    let [vx, vy, vw, vh] = layout.viewport_rect;
    let hl = ctx.hairline();

    // 1. Export Modal (B16)
    if let InspectorPanel::ExportModal {
        active_format,
        unit,
        lod_fine,
        tri_count,
        face_count,
        est_bytes,
    } = &state.inspector
    {
        fill_rect(ctx.pm, 0.0, 0.0, w, h, ctx.pal.scrim);
        let mw = 560.0_f32.min(w - 40.0);
        let mh = 340.0_f32.min(h - 40.0);
        let mx = (w - mw) * 0.5;
        let my = (h - mh) * 0.5;
        fill_rounded(ctx.pm, mx, my, mw, mh, 10.0, ctx.pal.popover_bg);
        stroke_rounded(ctx.pm, mx, my, mw, mh, 10.0, ctx.pal.border, hl);

        ctx.icon(
            CadIcon::Export,
            mx + 18.0,
            my + 16.0,
            18.0,
            ctx.pal.add_accent,
        );
        ctx.text(
            "Export CAD & Mesh Interchange",
            mx + 44.0,
            my + 17.0,
            14.0,
            ctx.pal.text_primary,
            TextStyle::Bold,
        );
        draw_hline(ctx.pm, mx, mx + mw, my + 46.0, ctx.pal.border, hl);

        let formats = [
            "STEP AP214",
            "STEP AP242",
            "STL",
            "3MF",
            "OBJ",
            "GLB",
            "DXF",
            "SVG",
        ];
        let mut fx = mx + 18.0;
        let mut fy = my + 60.0;
        for fmt in formats {
            let fw = ctx.measure(fmt, 10.5, TextStyle::Bold).0 + 18.0;
            if fx + fw > mx + mw - 18.0 {
                fx = mx + 18.0;
                fy += 30.0;
            }
            let sel = fmt.eq_ignore_ascii_case(active_format);
            fill_rounded(
                ctx.pm,
                fx,
                fy,
                fw,
                24.0,
                5.0,
                if sel {
                    ctx.pal.cta_bg
                } else {
                    ctx.pal.chrome_bg
                },
            );
            stroke_rounded(
                ctx.pm,
                fx,
                fy,
                fw,
                24.0,
                5.0,
                if sel { ctx.pal.cta_bg } else { ctx.pal.border },
                hl,
            );
            ctx.text(
                fmt,
                fx + 9.0,
                fy + 6.0,
                10.5,
                if sel {
                    ctx.pal.cta_fg
                } else {
                    ctx.pal.text_primary
                },
                TextStyle::Bold,
            );
            fx += fw + 6.0;
        }

        let is_brep_or_2d =
            active_format.starts_with("STEP") || active_format == "DXF" || active_format == "SVG";

        let row_y = fy + 44.0;
        ctx.text(
            "EXPORT UNIT",
            mx + 18.0,
            row_y,
            9.5,
            ctx.pal.text_muted,
            TextStyle::Bold,
        );
        let mut ux = mx + 18.0;
        for u_opt in ["mm", "m", "in"] {
            let sel = u_opt.eq_ignore_ascii_case(unit);
            fill_rounded(
                ctx.pm,
                ux,
                row_y + 16.0,
                52.0,
                24.0,
                4.0,
                if sel {
                    ctx.pal.cta_bg
                } else {
                    ctx.pal.chrome_bg
                },
            );
            stroke_rounded(
                ctx.pm,
                ux,
                row_y + 16.0,
                52.0,
                24.0,
                4.0,
                if sel { ctx.pal.cta_bg } else { ctx.pal.border },
                hl,
            );
            let u_style = if sel {
                TextStyle::Bold
            } else {
                TextStyle::Mono
            };
            let uw = ctx.measure(u_opt, 11.0, u_style).0;
            ctx.text(
                u_opt,
                ux + (52.0 - uw) * 0.5,
                row_y + 22.0,
                11.0,
                if sel {
                    ctx.pal.cta_fg
                } else {
                    ctx.pal.text_primary
                },
                u_style,
            );
            ux += 58.0;
        }

        let lx = mx + 250.0;
        if is_brep_or_2d {
            ctx.text(
                "INTERCHANGE GEOMETRY",
                lx,
                row_y,
                9.5,
                ctx.pal.text_muted,
                TextStyle::Bold,
            );
            let mode_lbl = if active_format.starts_with("STEP") {
                "Exact NURBS B-Rep Topology"
            } else {
                "Exact 2D True-Arc Profile"
            };
            fill_rounded(
                ctx.pm,
                lx,
                row_y + 16.0,
                276.0,
                24.0,
                4.0,
                ctx.pal.elevated_bg,
            );
            stroke_rounded(
                ctx.pm,
                lx,
                row_y + 16.0,
                276.0,
                24.0,
                4.0,
                ctx.pal.cta_bg,
                hl,
            );
            ctx.icon(
                CadIcon::Check,
                lx + 8.0,
                row_y + 21.0,
                13.0,
                ctx.pal.add_accent,
            );
            ctx.text(
                mode_lbl,
                lx + 26.0,
                row_y + 22.0,
                10.5,
                ctx.pal.text_primary,
                TextStyle::Bold,
            );
        } else {
            ctx.text(
                "TESSELLATION LOD",
                lx,
                row_y,
                9.5,
                ctx.pal.text_muted,
                TextStyle::Bold,
            );
            for (i, (lbl, is_fine)) in [("Drag Preview", false), ("Fine Engineering", true)]
                .iter()
                .enumerate()
            {
                let bx = lx + (i as f32) * 142.0;
                let sel = *is_fine == *lod_fine;
                fill_rounded(
                    ctx.pm,
                    bx,
                    row_y + 16.0,
                    134.0,
                    24.0,
                    4.0,
                    if sel {
                        ctx.pal.cta_bg
                    } else {
                        ctx.pal.chrome_bg
                    },
                );
                stroke_rounded(
                    ctx.pm,
                    bx,
                    row_y + 16.0,
                    134.0,
                    24.0,
                    4.0,
                    if sel { ctx.pal.cta_bg } else { ctx.pal.border },
                    hl,
                );
                let lw = ctx.measure(lbl, 10.5, TextStyle::Bold).0;
                ctx.text(
                    lbl,
                    bx + (134.0 - lw) * 0.5,
                    row_y + 22.0,
                    10.5,
                    if sel {
                        ctx.pal.cta_fg
                    } else {
                        ctx.pal.text_primary
                    },
                    TextStyle::Bold,
                );
            }
        }

        let stat_y = row_y + 56.0;
        fill_rounded(
            ctx.pm,
            mx + 18.0,
            stat_y,
            mw - 36.0,
            44.0,
            5.0,
            ctx.pal.chrome_bg,
        );
        stroke_rounded(
            ctx.pm,
            mx + 18.0,
            stat_y,
            mw - 36.0,
            44.0,
            5.0,
            ctx.pal.border,
            hl,
        );
        let size_lbl = if *est_bytes >= 1024 * 1024 {
            format!("{:.2} MB", (*est_bytes as f64) / (1024.0 * 1024.0))
        } else {
            format!("{:.1} KB", (*est_bytes as f64) / 1024.0)
        };
        let stat_line = if is_brep_or_2d {
            format!(
                "Active: {active_format}  |  Solids: {}  |  Faces: {face_count}  |  Est Size: {size_lbl}",
                state.bodies.len()
            )
        } else {
            format!("Active: {active_format}  |  Triangles: {tri_count}  |  Est Size: {size_lbl}")
        };
        ctx.text(
            &stat_line,
            mx + 30.0,
            stat_y + 15.5,
            11.0,
            ctx.pal.text_primary,
            TextStyle::Mono,
        );

        let foot_y = my + mh - 46.0;
        draw_hline(ctx.pm, mx, mx + mw, foot_y, ctx.pal.border, hl);
        let cancel_x = mx + mw - 216.0;
        fill_rounded(
            ctx.pm,
            cancel_x,
            foot_y + 10.0,
            88.0,
            26.0,
            5.0,
            ctx.pal.elevated_bg,
        );
        stroke_rounded(
            ctx.pm,
            cancel_x,
            foot_y + 10.0,
            88.0,
            26.0,
            5.0,
            ctx.pal.border,
            0.9,
        );
        let cancel_w = ctx.measure("Cancel", 11.0, TextStyle::Regular).0;
        ctx.text(
            "Cancel",
            cancel_x + (88.0 - cancel_w) * 0.5,
            foot_y + 16.5,
            11.0,
            ctx.pal.text_primary,
            TextStyle::Regular,
        );
        let exp_x = mx + mw - 118.0;
        fill_rounded(
            ctx.pm,
            exp_x,
            foot_y + 10.0,
            100.0,
            26.0,
            5.0,
            ctx.pal.cta_bg,
        );
        let exp_w = ctx.measure("Export", 11.0, TextStyle::Bold).0;
        ctx.text(
            "Export",
            exp_x + (100.0 - exp_w) * 0.5,
            foot_y + 16.5,
            11.0,
            ctx.pal.cta_fg,
            TextStyle::Bold,
        );
    }

    // 2. Startup Hub Modal (B01)
    if state.startup_modal {
        let mw = 600.0_f32.min(vw as f32 - 36.0);
        let mh = 370.0_f32.min(vh as f32 - 36.0);
        let mx = vx as f32 + ((vw as f32) - mw) * 0.5;
        let my = vy as f32 + ((vh as f32) - mh) * 0.5;

        fill_rounded(ctx.pm, mx, my, mw, mh, 10.0, ctx.pal.popover_bg);
        stroke_rounded(ctx.pm, mx, my, mw, mh, 10.0, ctx.pal.border, hl);

        draw_brand_mark(ctx.pm, mx + 22.0, my + 20.0, 26.0, ctx.pal.is_dark);
        ctx.text(
            "Calibr Studio",
            mx + 58.0,
            my + 20.0,
            16.0,
            ctx.pal.text_primary,
            TextStyle::Bold,
        );
        ctx.text(
            "Pure-Rust Parametric B-Rep CAD  |  calibr new / open / import",
            mx + 58.0,
            my + 40.0,
            10.5,
            ctx.pal.text_muted,
            TextStyle::Regular,
        );
        draw_hline(ctx.pm, mx, mx + mw, my + 68.0, ctx.pal.border, hl);

        let actions = [
            (
                CadIcon::Part,
                "New Part (.calibr)",
                "Parametric part document",
                true,
            ),
            (
                CadIcon::Heal,
                "Import STEP",
                "AP214 / AP242 with auto healing",
                false,
            ),
            (
                CadIcon::Folder,
                "Open Project",
                "Load existing workspace & Store",
                false,
            ),
        ];
        let cw = (mw - 60.0) / 3.0;
        for (i, (ic, title, sub, pri)) in actions.iter().enumerate() {
            let cx = mx + 20.0 + (i as f32) * (cw + 10.0);
            let cy = my + 84.0;
            fill_rounded(ctx.pm, cx, cy, cw, 92.0, 6.0, ctx.pal.chrome_bg);
            stroke_rounded(
                ctx.pm,
                cx,
                cy,
                cw,
                92.0,
                6.0,
                if *pri { ctx.pal.cta_bg } else { ctx.pal.border },
                if *pri { 1.5 } else { hl },
            );
            ctx.icon(*ic, cx + 12.0, cy + 12.0, 20.0, ctx.pal.text_primary);
            ctx.text_clipped(
                title,
                [cx + 12.0, cy + 42.0],
                cw - 24.0,
                11.5,
                ctx.pal.text_primary,
                TextStyle::Bold,
            );
            draw_wrapped_text(
                ctx,
                sub,
                cx + 12.0,
                cy + 60.0,
                cw - 24.0,
                9.5,
                ctx.pal.text_muted,
                TextStyle::Regular,
                2,
            );
        }

        ctx.text(
            "CALIBR NEW TEMPLATES",
            mx + 20.0,
            my + 194.0,
            9.5,
            ctx.pal.text_muted,
            TextStyle::Bold,
        );
        let tpls = [
            ("Machined Bracket (mm)", "IN WORK | L-flange + M6 bores"),
            ("Revolved Valve Body (mm)", "IN WORK | Axisymmetric profile"),
            ("Precision Enclosure (in)", "IN WORK | Thin-wall + bosses"),
        ];
        let mut ty = my + 214.0;
        for (t_title, t_sub) in tpls {
            fill_rounded(
                ctx.pm,
                mx + 20.0,
                ty,
                mw - 40.0,
                38.0,
                5.0,
                ctx.pal.chrome_bg,
            );
            stroke_rounded(
                ctx.pm,
                mx + 20.0,
                ty,
                mw - 40.0,
                38.0,
                5.0,
                ctx.pal.border,
                hl,
            );
            ctx.icon(
                CadIcon::Cube,
                mx + 32.0,
                ty + 11.0,
                16.0,
                ctx.pal.add_accent,
            );
            ctx.text(
                t_title,
                mx + 56.0,
                ty + 6.5,
                11.0,
                ctx.pal.text_primary,
                TextStyle::Bold,
            );
            ctx.text(
                t_sub,
                mx + 56.0,
                ty + 21.5,
                9.5,
                ctx.pal.text_muted,
                TextStyle::Mono,
            );
            ty += 44.0;
        }
    }

    // 3. Hover Tooltip (dismissed automatically while Command Palette is open)
    if state.command_palette.is_none()
        && let Some((icon, title, shortcut, desc)) = &state.tooltip
    {
        let tw = 248.0_f32;
        let th = 84.0_f32;
        let tx = (vx as f32 + 12.0).min(w - tw - 12.0);
        let ty = vy as f32 + 6.0;
        fill_rounded(ctx.pm, tx, ty, tw, th, 7.0, ctx.pal.popover_bg);
        stroke_rounded(ctx.pm, tx, ty, tw, th, 7.0, ctx.pal.hover, hl);
        ctx.icon(*icon, tx + 10.0, ty + 10.0, 18.0, ctx.pal.text_primary);
        ctx.text(
            title,
            tx + 34.0,
            ty + 12.0,
            12.0,
            ctx.pal.text_primary,
            TextStyle::Bold,
        );
        let sw = ctx.measure(shortcut, 9.5, TextStyle::Mono).0 + 10.0;
        fill_rounded(
            ctx.pm,
            tx + tw - sw - 10.0,
            ty + 10.0,
            sw,
            17.0,
            3.5,
            ctx.pal.chrome_bg,
        );
        ctx.text(
            shortcut,
            tx + tw - sw - 5.0,
            ty + 13.0,
            9.5,
            ctx.pal.add_accent,
            TextStyle::Mono,
        );
        draw_wrapped_text(
            ctx,
            desc,
            tx + 10.0,
            ty + 38.0,
            tw - 20.0,
            10.0,
            ctx.pal.text_muted,
            TextStyle::Regular,
            2,
        );
    }

    // 4. Ctrl+K Fuzzy Command Palette (B03)
    if let Some((query, results)) = &state.command_palette {
        let q_lower = query.trim().to_ascii_lowercase();
        let filtered: Vec<&(String, String, CadIcon)> = if q_lower.is_empty() {
            results.iter().collect()
        } else {
            results
                .iter()
                .filter(|(lbl, _, _)| lbl.to_ascii_lowercase().contains(&q_lower))
                .collect()
        };
        let pw = 440.0_f32.min(vw as f32 - 32.0);
        let row_cnt = filtered.len().min(6);
        let ph = 50.0 + (row_cnt as f32) * 32.0 + 8.0;
        let px = vx as f32 + ((vw as f32) - pw) * 0.5;
        let py = vy as f32 + 28.0;

        fill_rounded(ctx.pm, px, py, pw, ph, 8.0, ctx.pal.popover_bg);
        stroke_rounded(ctx.pm, px, py, pw, ph, 8.0, ctx.pal.cta_bg, 1.25);

        ctx.icon(
            CadIcon::Search,
            px + 14.0,
            py + 15.0,
            16.0,
            ctx.pal.add_accent,
        );
        ctx.text(
            query,
            px + 40.0,
            py + 16.0,
            13.0,
            ctx.pal.text_primary,
            TextStyle::Mono,
        );
        let qw = ctx.measure(query, 13.0, TextStyle::Mono).0;
        fill_rect(ctx.pm, px + 41.0 + qw, py + 14.0, 1.5, 16.0, ctx.pal.cta_bg);
        draw_hline(ctx.pm, px, px + pw, py + 46.0, ctx.pal.border, hl);

        for (i, (cmd_lbl, shortcut, ic)) in filtered.iter().take(6).enumerate() {
            let ry = py + 50.0 + (i as f32) * 32.0;
            if i == 0 {
                fill_rounded(
                    ctx.pm,
                    px + 6.0,
                    ry,
                    pw - 12.0,
                    28.0,
                    5.0,
                    ctx.pal.elevated_bg,
                );
            }
            ctx.icon(
                *ic,
                px + 14.0,
                ry + 6.0,
                16.0,
                if i == 0 {
                    ctx.pal.text_primary
                } else {
                    ctx.pal.text_muted
                },
            );
            ctx.text_clipped(
                cmd_lbl,
                [px + 38.0, ry + 7.5],
                pw - 115.0,
                11.5,
                ctx.pal.text_primary,
                if i == 0 {
                    TextStyle::Bold
                } else {
                    TextStyle::Regular
                },
            );
            let sw = ctx.measure(shortcut, 9.5, TextStyle::Mono).0 + 10.0;
            fill_rounded(
                ctx.pm,
                px + pw - sw - 14.0,
                ry + 5.5,
                sw,
                17.0,
                3.5,
                ctx.pal.chrome_bg,
            );
            ctx.text(
                shortcut,
                px + pw - sw - 9.0,
                ry + 8.5,
                9.5,
                ctx.pal.text_muted,
                TextStyle::Mono,
            );
        }
    }

    // 5. Suppression Cascade Confirmation Dialog (B11)
    if let Some((blocked, deps)) = &state.cascade_dialog {
        let dw = 432.0_f32.min(vw as f32 - 36.0);
        let dh = (156.0 + (deps.len().min(4) as f32) * 20.0).min(vh as f32 - 32.0);
        let dx = vx as f32 + ((vw as f32) - dw) * 0.5;
        let dy = vy as f32 + ((vh as f32) - dh) * 0.5;
        fill_rounded(ctx.pm, dx, dy, dw, dh, 8.0, ctx.pal.popover_bg);
        stroke_rounded(ctx.pm, dx, dy, dw, dh, 8.0, ctx.pal.warning_pill_bg, 1.25);

        ctx.icon(
            CadIcon::Warning,
            dx + 14.0,
            dy + 14.0,
            18.0,
            ctx.pal.warning_pill_bg,
        );
        let clean_blocked = blocked.replace('`', "");
        ctx.text_clipped(
            &format!("Suppress {clean_blocked}?"),
            [dx + 40.0, dy + 15.0],
            dw - 54.0,
            13.0,
            ctx.pal.text_primary,
            TextStyle::Bold,
        );
        ctx.text(
            "Active dependents will also be suppressed:",
            dx + 16.0,
            dy + 42.0,
            10.5,
            ctx.pal.text_muted,
            TextStyle::Regular,
        );
        let mut ly = dy + 64.0;
        for dep in deps.iter().take(4) {
            let clean_dep = dep.replace('`', "");
            fill_rounded(
                ctx.pm,
                dx + 16.0,
                ly,
                dw - 32.0,
                18.0,
                3.5,
                ctx.pal.chrome_bg,
            );
            ctx.text_clipped(
                &format!("-> {clean_dep}"),
                [dx + 24.0, ly + 3.5],
                dw - 44.0,
                10.0,
                ctx.pal.warning,
                TextStyle::Mono,
            );
            ly += 21.0;
        }
        let fy = dy + dh - 40.0;
        let cancel_x = dx + dw - 248.0;
        fill_rounded(ctx.pm, cancel_x, fy, 90.0, 26.0, 4.0, ctx.pal.elevated_bg);
        stroke_rounded(ctx.pm, cancel_x, fy, 90.0, 26.0, 4.0, ctx.pal.border, 0.9);
        let cw = ctx.measure("Cancel", 10.5, TextStyle::Regular).0;
        ctx.text(
            "Cancel",
            cancel_x + (90.0 - cw) * 0.5,
            fy + 6.5,
            10.5,
            ctx.pal.text_primary,
            TextStyle::Regular,
        );
        let ok_x = dx + dw - 150.0;
        fill_rounded(ctx.pm, ok_x, fy, 134.0, 26.0, 4.0, ctx.pal.warning_pill_bg);
        let ok_lbl = "Cascade Suppress";
        let ow = ctx.measure(ok_lbl, 10.5, TextStyle::Bold).0;
        ctx.text(
            ok_lbl,
            ok_x + (134.0 - ow) * 0.5,
            fy + 6.5,
            10.5,
            ctx.pal.badge_ink_light,
            TextStyle::Bold,
        );
    }

    // 6. Floating Bottom Notification / Error Toast (B12)
    if let Some((is_err, msg)) = &state.toast {
        let tw = (ctx.measure(msg, 11.0, TextStyle::Bold).0 + 54.0).clamp(240.0, w - 40.0);
        let tx = vx as f32 + ((vw as f32) - tw) * 0.5;
        let ty = (vy + vh) as f32 - 44.0;
        let accent = if *is_err {
            ctx.pal.error
        } else {
            ctx.pal.diff_added
        };
        let ic = if *is_err {
            CadIcon::Error
        } else {
            CadIcon::Check
        };
        fill_rounded(ctx.pm, tx, ty, tw, 30.0, 6.0, ctx.pal.popover_bg);
        stroke_rounded(ctx.pm, tx, ty, tw, 30.0, 6.0, accent, 1.25);
        ctx.icon(ic, tx + 10.0, ty + 7.5, 15.0, accent);
        ctx.text_clipped(
            msg,
            [tx + 32.0, ty + 8.5],
            tw - 44.0,
            11.0,
            ctx.pal.text_primary,
            TextStyle::Bold,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_wrapped_text(
    ctx: &mut DrawCtx<'_, '_>,
    text: &str,
    x: f32,
    y_top: f32,
    max_w: f32,
    size: f32,
    col: [u8; 4],
    style: TextStyle,
    max_lines: usize,
) {
    if max_w <= 12.0 || max_lines == 0 {
        return;
    }
    let mut lines: Vec<String> = Vec::new();
    for raw_line in text.split('\n') {
        if lines.len() >= max_lines {
            break;
        }
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            lines.push(String::new());
            continue;
        }
        let mut cur = String::new();
        for word in trimmed.split_whitespace() {
            let cand = if cur.is_empty() {
                word.to_string()
            } else {
                format!("{cur} {word}")
            };
            if ctx.measure(&cand, size, style).0 <= max_w {
                cur = cand;
            } else {
                if !cur.is_empty() {
                    lines.push(std::mem::take(&mut cur));
                    if lines.len() >= max_lines {
                        break;
                    }
                }
                cur = word.to_string();
            }
        }
        if !cur.is_empty() && lines.len() < max_lines {
            lines.push(cur);
        }
    }
    for (idx, line) in lines.iter().enumerate() {
        ctx.text_clipped(
            line,
            [x, y_top + (idx as f32) * (size + 4.0)],
            max_w,
            size,
            col,
            style,
        );
    }
}

#[inline]
fn f32_to_u8_col(c: [f32; 4]) -> [u8; 4] {
    [
        (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
    ]
}

fn fill_rect(pm: &mut PixmapMut<'_>, x: f32, y: f32, w: f32, h: f32, col: [u8; 4]) {
    if let Some(rect) = Rect::from_xywh(x, y, w.max(0.1), h.max(0.1)) {
        let mut paint = Paint::default();
        paint.set_color_rgba8(col[0], col[1], col[2], col[3]);
        paint.anti_alias = false;
        pm.fill_rect(rect, &paint, Transform::identity(), None);
    }
}

fn stroke_rect(pm: &mut PixmapMut<'_>, x: f32, y: f32, w: f32, h: f32, col: [u8; 4], width: f32) {
    if let Some(rect) = Rect::from_xywh(x, y, w.max(0.1), h.max(0.1)) {
        let mut pb = PathBuilder::new();
        pb.push_rect(rect);
        if let Some(path) = pb.finish() {
            let mut paint = Paint::default();
            paint.set_color_rgba8(col[0], col[1], col[2], col[3]);
            paint.anti_alias = false;
            let stroke = Stroke {
                width,
                ..Stroke::default()
            };
            pm.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }
}

fn rounded_rect_path(x: f32, y: f32, w: f32, h: f32, r: f32) -> Option<tiny_skia::Path> {
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    let rad = r.max(0.0).min(w * 0.5).min(h * 0.5);
    let mut pb = PathBuilder::new();
    pb.move_to(x + rad, y);
    pb.line_to(x + w - rad, y);
    pb.quad_to(x + w, y, x + w, y + rad);
    pb.line_to(x + w, y + h - rad);
    pb.quad_to(x + w, y + h, x + w - rad, y + h);
    pb.line_to(x + rad, y + h);
    pb.quad_to(x, y + h, x, y + h - rad);
    pb.line_to(x, y + rad);
    pb.quad_to(x, y, x + rad, y);
    pb.close();
    pb.finish()
}

fn fill_rounded(pm: &mut PixmapMut<'_>, x: f32, y: f32, w: f32, h: f32, r: f32, col: [u8; 4]) {
    if let Some(path) = rounded_rect_path(x, y, w, h, r) {
        let mut paint = Paint::default();
        paint.set_color_rgba8(col[0], col[1], col[2], col[3]);
        paint.anti_alias = true;
        pm.fill_path(
            &path,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn stroke_rounded(
    pm: &mut PixmapMut<'_>,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    col: [u8; 4],
    width: f32,
) {
    if let Some(path) = rounded_rect_path(x, y, w, h, r) {
        let mut paint = Paint::default();
        paint.set_color_rgba8(col[0], col[1], col[2], col[3]);
        paint.anti_alias = true;
        let stroke = Stroke {
            width,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            ..Stroke::default()
        };
        pm.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

fn fill_circle(pm: &mut PixmapMut<'_>, cx: f32, cy: f32, r: f32, col: [u8; 4]) {
    let mut pb = PathBuilder::new();
    pb.push_circle(cx, cy, r);
    if let Some(path) = pb.finish() {
        let mut paint = Paint::default();
        paint.set_color_rgba8(col[0], col[1], col[2], col[3]);
        paint.anti_alias = true;
        pm.fill_path(
            &path,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
    }
}

fn stroke_circle(pm: &mut PixmapMut<'_>, cx: f32, cy: f32, r: f32, col: [u8; 4], width: f32) {
    let mut pb = PathBuilder::new();
    pb.push_circle(cx, cy, r);
    if let Some(path) = pb.finish() {
        let mut paint = Paint::default();
        paint.set_color_rgba8(col[0], col[1], col[2], col[3]);
        paint.anti_alias = true;
        let stroke = Stroke {
            width,
            ..Stroke::default()
        };
        pm.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

fn draw_hline(pm: &mut PixmapMut<'_>, x0: f32, x1: f32, y: f32, col: [u8; 4], width: f32) {
    let mut pb = PathBuilder::new();
    pb.move_to(x0, y);
    pb.line_to(x1, y);
    if let Some(path) = pb.finish() {
        let mut paint = Paint::default();
        paint.set_color_rgba8(col[0], col[1], col[2], col[3]);
        paint.anti_alias = false;
        let stroke = Stroke {
            width,
            ..Stroke::default()
        };
        pm.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

fn draw_vline(pm: &mut PixmapMut<'_>, x: f32, y0: f32, y1: f32, col: [u8; 4], width: f32) {
    let mut pb = PathBuilder::new();
    pb.move_to(x, y0);
    pb.line_to(x, y1);
    if let Some(path) = pb.finish() {
        let mut paint = Paint::default();
        paint.set_color_rgba8(col[0], col[1], col[2], col[3]);
        paint.anti_alias = false;
        let stroke = Stroke {
            width,
            ..Stroke::default()
        };
        pm.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

fn draw_segment(pm: &mut PixmapMut<'_>, a: [f32; 2], b: [f32; 2], col: [u8; 4], width: f32) {
    let mut pb = PathBuilder::new();
    pb.move_to(a[0], a[1]);
    pb.line_to(b[0], b[1]);
    if let Some(path) = pb.finish() {
        stroke_vector_path(pm, &path, col, width);
    }
}

fn stroke_vector_path(pm: &mut PixmapMut<'_>, path: &tiny_skia::Path, col: [u8; 4], width: f32) {
    let mut paint = Paint::default();
    paint.set_color_rgba8(col[0], col[1], col[2], col[3]);
    paint.anti_alias = true;
    let stroke = Stroke {
        width,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Stroke::default()
    };
    pm.stroke_path(path, &paint, &stroke, Transform::identity(), None);
}

fn fill_triangle(pm: &mut PixmapMut<'_>, a: [f32; 2], b: [f32; 2], c: [f32; 2], col: [u8; 4]) {
    let mut pb = PathBuilder::new();
    pb.move_to(a[0], a[1]);
    pb.line_to(b[0], b[1]);
    pb.line_to(c[0], c[1]);
    pb.close();
    if let Some(path) = pb.finish() {
        let mut paint = Paint::default();
        paint.set_color_rgba8(col[0], col[1], col[2], col[3]);
        paint.anti_alias = true;
        pm.fill_path(
            &path,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
    }
}

fn draw_flyout_caret(pm: &mut PixmapMut<'_>, cx: f32, cy: f32, col: [u8; 4]) {
    fill_triangle(
        pm,
        [cx - 2.5, cy - 1.5],
        [cx + 2.5, cy - 1.5],
        [cx, cy + 2.0],
        col,
    );
}

fn draw_studio_viewcube(ctx: &mut DrawCtx<'_, '_>, scene: &CadScene, vc_x: f32, vc_y: f32) {
    let size = 76.0_f32;
    let cx = vc_x + size * 0.5;
    let cy = vc_y + size * 0.5;
    let cube_half = 0.28 * size;
    let (s, u, f) = scene.camera.basis();
    let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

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
    let pts: [[f32; 2]; 8] = corners_3d.map(|c| {
        let sx = dot3(c, s) as f32;
        let sy = dot3(c, u) as f32;
        [cx + sx * cube_half, cy - sy * cube_half]
    });

    let faces: [([usize; 4], [f64; 3], &str); 6] = [
        ([0, 1, 5, 4], [0.0, -1.0, 0.0], "F"),
        ([2, 3, 7, 6], [0.0, 1.0, 0.0], "B"),
        ([3, 0, 4, 7], [-1.0, 0.0, 0.0], "L"),
        ([1, 2, 6, 5], [1.0, 0.0, 0.0], "R"),
        ([4, 5, 6, 7], [0.0, 0.0, 1.0], "T"),
        ([3, 2, 1, 0], [0.0, 0.0, -1.0], "D"),
    ];
    let mut visible: Vec<(f64, [usize; 4], &str)> = faces
        .into_iter()
        .filter_map(|(idxs, normal, lbl)| {
            let facing = -(dot3(normal, f));
            (facing > 0.02).then_some((facing, idxs, lbl))
        })
        .collect();
    visible.sort_by(|a, b| a.0.total_cmp(&b.0));

    let base_fill = match scene.theme {
        ThemeMode::Dark => [0.22_f32, 0.25, 0.30],
        ThemeMode::Light => [0.86_f32, 0.89, 0.93],
    };
    let vp_pal = ThemePalette::for_mode(scene.theme);
    let border_col = f32_to_u8_col(vp_pal.rim);
    let text_col = f32_to_u8_col(vp_pal.text_fg);

    for (facing, idxs, lbl) in visible {
        let quad = [pts[idxs[0]], pts[idxs[1]], pts[idxs[2]], pts[idxs[3]]];
        let shade = 0.72 + 0.28 * (facing as f32);
        let fill_col = f32_to_u8_col([
            base_fill[0] * shade,
            base_fill[1] * shade,
            base_fill[2] * shade,
            0.92,
        ]);
        let mut pb = PathBuilder::new();
        pb.move_to(quad[0][0], quad[0][1]);
        pb.line_to(quad[1][0], quad[1][1]);
        pb.line_to(quad[2][0], quad[2][1]);
        pb.line_to(quad[3][0], quad[3][1]);
        pb.close();
        if let Some(path) = pb.finish() {
            let mut paint = Paint::default();
            paint.set_color_rgba8(fill_col[0], fill_col[1], fill_col[2], fill_col[3]);
            paint.anti_alias = true;
            ctx.pm.fill_path(
                &path,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
            stroke_vector_path(ctx.pm, &path, border_col, 1.0);
        }
        if facing > 0.25 {
            let q_cx = 0.25 * (quad[0][0] + quad[1][0] + quad[2][0] + quad[3][0]);
            let q_cy = 0.25 * (quad[0][1] + quad[1][1] + quad[2][1] + quad[3][1]);
            let (tw, th) = ctx.measure(lbl, 9.5, TextStyle::Bold);
            ctx.text(
                lbl,
                q_cx - tw * 0.5,
                q_cy - th * 0.5,
                9.5,
                text_col,
                TextStyle::Bold,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_enforces_hd_and_fhd_proportions() {
        let idle = StudioState::default();
        let hd = compute_layout(&idle, 1440, 900);
        assert!(hd.top_bar_px <= 76);
        assert_eq!(hd.left_dock_px, 248);
        assert_eq!(hd.right_inspector_px, 0);
        assert!(hd.viewport_area_ratio >= 0.72);

        let fhd = compute_layout(&idle, 1920, 1080);
        assert_eq!(fhd.top_bar_px, 76);
        assert_eq!(fhd.left_dock_px, 248);
        assert_eq!(fhd.right_inspector_px, 0);
        assert_eq!(fhd.bottom_strip_px, 50);
        assert!(fhd.viewport_area_ratio >= 0.72);

        let zen = StudioState {
            zen_mode: true,
            ..StudioState::default()
        };
        let zen_hd = compute_layout(&zen, 1440, 900);
        assert_eq!(zen_hd.left_dock_px, 0);
        assert_eq!(zen_hd.right_inspector_px, 0);
        assert!(zen_hd.viewport_area_ratio >= 0.90);
    }

    #[test]
    fn active_inspector_reserves_260_px_and_export_modal_stays_zero() {
        let active = StudioState {
            inspector: InspectorPanel::DirectEdit {
                title: "Direct".to_string(),
                op_name: "OffsetFace".to_string(),
                delta_label: "+4.000 mm".to_string(),
                ptn_status: "OK".to_string(),
            },
            ..StudioState::default()
        };
        let m_active = compute_layout(&active, 1440, 900);
        assert_eq!(m_active.right_inspector_px, 260);

        let modal = StudioState {
            inspector: InspectorPanel::ExportModal {
                active_format: "STEP AP242".to_string(),
                unit: "mm".to_string(),
                lod_fine: true,
                tri_count: 256,
                face_count: 14,
                est_bytes: 16384,
            },
            ..StudioState::default()
        };
        let m_modal = compute_layout(&modal, 1440, 900);
        assert_eq!(m_modal.right_inspector_px, 0);
    }
}
