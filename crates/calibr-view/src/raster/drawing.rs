//! 2D engineering drawing sheet, view projection, dimensions, GD&T, and BOM rendering.

use crate::scene::{
    DrawingBalloon, DrawingBomTable, DrawingDatumTag, DrawingDetailMarker, DrawingDim2d,
    DrawingGdtFrame, DrawingSectionMarker, DrawingSheetRender, DrawingViewRender,
};
use crate::theme::{ThemeMode, ThemePalette, srgb_to_linear};

use super::framebuffer::{AaLineArgs, DepthTestMode, FrameBuffer, RenderConfig, RenderedFrame};
use super::overlays::{
    bitmap_text_width, draw_arrowhead, draw_bitmap_text, draw_chain_line, draw_overlay_circle,
    draw_overlay_polygon, fill_rect_px, stroke_rect_px,
};

fn sheet_aspect_ratio(size_label: &str) -> f32 {
    let trimmed = size_label.trim();
    if trimmed.eq_ignore_ascii_case("ANSI A")
        || trimmed.eq_ignore_ascii_case("ANSIA")
        || trimmed.eq_ignore_ascii_case("ANSI C")
        || trimmed.eq_ignore_ascii_case("ANSIC")
    {
        279.4 / 215.9
    } else if trimmed.eq_ignore_ascii_case("ANSI B")
        || trimmed.eq_ignore_ascii_case("ANSIB")
        || trimmed.eq_ignore_ascii_case("ANSI D")
        || trimmed.eq_ignore_ascii_case("ANSID")
    {
        431.8 / 279.4
    } else {
        // ISO A-series landscape aspect ratio (420 x 297 mm, sqrt(2)).
        420.0 / 297.0
    }
}

pub(super) fn render_drawing_sheet_frame(
    sheet: &DrawingSheetRender,
    config: &RenderConfig,
) -> RenderedFrame {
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

    let ui_scale = config.effective_dpi_scale();
    let top_m = (24.0 * ui_scale).min(h * 0.12);
    let side_m = (24.0 * ui_scale).min(w * 0.12);
    let bot_m = ((16.0 + sheet.bottom_inset_px) * ui_scale).min(h * 0.25);

    let avail_w = (w - 2.0 * side_m).max(1.0);
    let avail_h = (h - top_m - bot_m).max(1.0);
    let sheet_aspect = sheet_aspect_ratio(&sheet.sheet_size_label);
    let (sheet_w, sheet_h) = if avail_w / avail_h > sheet_aspect {
        (avail_h * sheet_aspect, avail_h)
    } else {
        (avail_w, avail_w / sheet_aspect)
    };

    let ox0 = (0.5 * (w - sheet_w)).clamp(side_m, (w - side_m).max(side_m));
    let ox1 = (ox0 + sheet_w).min(w - side_m).max(ox0 + 1.0);
    let oy0 = (top_m + 0.5 * (avail_h - sheet_h)).clamp(top_m, (h - bot_m).max(top_m));
    let oy1 = (oy0 + sheet_h).min(h - bot_m).max(oy0 + 1.0);

    // Outer ISO sheet border + inner drawing frame.
    stroke_rect_px(&mut fb, ox0, oy0, ox1, oy1, ink, 2.0 * ui_scale);
    let frame_gap = (8.0 * ui_scale).min(0.1 * (ox1 - ox0).min(oy1 - oy0));
    let ix0 = ox0 + frame_gap;
    let iy0 = oy0 + frame_gap;
    let ix1 = ox1 - frame_gap;
    let iy1 = oy1 - frame_gap;
    stroke_rect_px(&mut fb, ix0, iy0, ix1, iy1, ink, 1.0 * ui_scale);

    // Zone ticks along top/bottom/sides.
    let tick_w = 0.9 * ui_scale;
    for i in 1..6 {
        let tx = ix0 + ((i as f32) / 6.0) * (ix1 - ix0);
        fb.draw_aa_line(AaLineArgs {
            a: [tx * ss, oy0 * ss],
            b: [tx * ss, iy0 * ss],
            za: None,
            zb: None,
            color: subtle_col,
            width: tick_w,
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
            width: tick_w,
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
            width: tick_w,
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
            width: tick_w,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
    }

    let inner_w = (ix1 - ix0).max(1.0);
    let inner_h = (iy1 - iy0).max(1.0);
    let tb_scale = ui_scale.min(1.45);
    let reserved_tb_h = (104.0 * tb_scale).min(inner_h * 0.17);
    let views_h = (inner_h - reserved_tb_h * 0.78).max(1.0);

    // Compute unified px_per_mm across all shared-scale orthographic views.
    let mut shared_scale = f64::INFINITY;
    for view in &sheet.views {
        if !view.use_shared_scale {
            continue;
        }
        let bw = (view.bounds_mm.1[0] - view.bounds_mm.0[0]).abs().max(1.0);
        let bh = (view.bounds_mm.1[1] - view.bounds_mm.0[1]).abs().max(1.0);
        let box_w = f64::from((view.rect_norm[2] - view.rect_norm[0]).max(0.05) * inner_w) * 0.62;
        let box_h = f64::from((view.rect_norm[3] - view.rect_norm[1]).max(0.05) * views_h) * 0.60;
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
            views_h,
            shared_scale,
            ui_scale,
            ink,
            hidden_col,
            center_col,
            dim_col,
        );
    }

    // Bottom-right ISO Title Block.
    let tb_h = draw_iso_title_block(
        &mut fb,
        &sheet.title_block,
        ix1,
        iy1,
        inner_w,
        inner_h,
        tb_scale,
        ink,
        subtle_col,
        center_col,
    );

    if !sheet.sheet_size_label.is_empty() {
        draw_bitmap_text(
            &sheet.sheet_size_label,
            [ix0 + 8.0 * ui_scale, iy0 + 6.0 * ui_scale],
            subtle_col,
            1.1 * ui_scale,
            &mut fb,
        );
    }

    if let Some(ref bom) = sheet.bom_table {
        draw_sheet_bom_table(
            &mut fb,
            bom,
            ix1,
            iy0,
            iy1 - tb_h - 10.0 * ui_scale,
            inner_w,
            ui_scale,
            ink,
            subtle_col,
        );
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
    ui_scale: f32,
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
            width: 0.8 * ui_scale,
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
            width: 1.0 * ui_scale,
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
        draw_chain_line(fb, pa, pb, center_col, 0.95 * ui_scale);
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
            width: 1.65 * ui_scale,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
    }

    // 4. Crisp engineering dimensions (two-pass: lines first, then #FFFFFF knockouts + text).
    for dim in &view.dimensions {
        draw_engineering_dim_lines(fb, dim, &map_pt, ui_scale, dim_col);
    }
    for dim in &view.dimensions {
        draw_engineering_dim_label(fb, dim, &map_pt, ui_scale, dim_col);
    }

    // 4b. Section cut markers, detail circles, GD&T frames, datum tags, and BOM balloons.
    for sec in &view.section_markers {
        draw_section_marker(fb, sec, &map_pt, ui_scale, ink, center_col);
    }
    for det in &view.detail_markers {
        draw_detail_marker(fb, det, &map_pt, scale, ui_scale, dim_col);
    }
    for gdt in &view.gdt_frames {
        draw_gdt_frame(fb, gdt, &map_pt, ui_scale, ink, dim_col);
    }
    for datum in &view.datum_tags {
        draw_datum_tag(fb, datum, &map_pt, ui_scale, ink);
    }
    for balloon in &view.balloons {
        draw_bom_balloon(fb, balloon, &map_pt, ui_scale, ink, dim_col);
    }

    // 5. View label centered below the view geometry.
    let view_h = (vy1 - vy0).max(1.0);
    let lbl_scale = (1.2_f32 * ui_scale).min((view_h * 0.08) / 7.0).max(0.75);
    let lbl_w = bitmap_text_width(&view.label, lbl_scale);
    let geom_bot = cy_px + (0.5 * bh * scale) as f32;
    let lbl_y = (geom_bot + 26.0 * ui_scale).min(vy1 - 12.0 * ui_scale);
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
    ui_scale: f32,
    color: [f32; 4],
) {
    let ss = fb.ss;
    let pa = map_pt(dim.a_mm);
    let pb = map_pt(dim.b_mm);
    let pd = map_pt(dim.dim_pt_mm);
    let txt_scale = 1.25_f32 * ui_scale;
    let txt_w = bitmap_text_width(&dim.label, txt_scale);

    if dim.is_leader {
        let dir = [pa[0] - pd[0], pa[1] - pd[1]];
        fb.draw_aa_line(AaLineArgs {
            a: [pa[0] * ss, pa[1] * ss],
            b: [pd[0] * ss, pd[1] * ss],
            za: None,
            zb: None,
            color,
            width: 1.0 * ui_scale,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
        draw_arrowhead(fb, pa, dir, color, ui_scale);
        let tail_dir = if pd[0] >= pa[0] { 1.0_f32 } else { -1.0_f32 };
        let tail_end = [pd[0] + tail_dir * (txt_w + 8.0 * ui_scale), pd[1]];
        fb.draw_aa_line(AaLineArgs {
            a: [pd[0] * ss, pd[1] * ss],
            b: [tail_end[0] * ss, tail_end[1] * ss],
            za: None,
            zb: None,
            color,
            width: 1.0 * ui_scale,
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
        let ext_start = [
            p_obj[0] + nx * sign * 3.0 * ui_scale,
            p_obj[1] + ny * sign * 3.0 * ui_scale,
        ];
        let ext_end = [
            p_dim[0] + nx * sign * 4.0 * ui_scale,
            p_dim[1] + ny * sign * 4.0 * ui_scale,
        ];
        fb.draw_aa_line(AaLineArgs {
            a: [ext_start[0] * ss, ext_start[1] * ss],
            b: [ext_end[0] * ss, ext_end[1] * ss],
            za: None,
            zb: None,
            color,
            width: 0.85 * ui_scale,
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
        width: 1.0 * ui_scale,
        dashed: false,
        dash_offset_px: 0.0,
        depth_bias: 0.0,
        depth_mode: DepthTestMode::None,
    });
    draw_arrowhead(fb, da, [-ux, -uy], color, ui_scale);
    draw_arrowhead(fb, db, [ux, uy], color, ui_scale);
}

fn draw_engineering_dim_label<F: Fn([f64; 2]) -> [f32; 2]>(
    fb: &mut FrameBuffer,
    dim: &DrawingDim2d,
    map_pt: &F,
    ui_scale: f32,
    color: [f32; 4],
) {
    let pa = map_pt(dim.a_mm);
    let pb = map_pt(dim.b_mm);
    let pd = map_pt(dim.dim_pt_mm);
    let txt_scale = 1.25_f32 * ui_scale;
    let txt_w = bitmap_text_width(&dim.label, txt_scale);
    let txt_h = 7.0 * txt_scale;
    let pad_x = 4.0_f32 * ui_scale;
    let pad_y = 3.0_f32 * ui_scale;

    if dim.is_leader {
        let tail_dir = if pd[0] >= pa[0] { 1.0_f32 } else { -1.0_f32 };
        let tail_end = [pd[0] + tail_dir * (txt_w + 8.0 * ui_scale), pd[1]];
        let tx = if tail_dir > 0.0 {
            pd[0] + 4.0 * ui_scale
        } else {
            tail_end[0] + 4.0 * ui_scale
        };
        let ty = pd[1] - 11.0 * ui_scale;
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

#[allow(clippy::too_many_arguments)]
fn draw_iso_title_block(
    fb: &mut FrameBuffer,
    tb: &crate::scene::DrawingTitleBlock,
    ix1: f32,
    iy1: f32,
    inner_w: f32,
    inner_h: f32,
    ui_scale: f32,
    ink: [f32; 4],
    subtle_col: [f32; 4],
    center_col: [f32; 4],
) -> f32 {
    let ss = fb.ss;
    let s = ui_scale
        .min((inner_w * 0.55) / 376.0)
        .min((inner_h * 0.28) / 104.0)
        .max(0.5);
    let tb_w = 376.0_f32 * s;
    let tb_h = 104.0_f32 * s;
    let x0 = ix1 - tb_w;
    let y0 = iy1 - tb_h;

    fill_rect_px(fb, x0, y0, ix1, iy1, [0.985, 0.988, 0.992, 1.0]);
    stroke_rect_px(fb, x0, y0, ix1, iy1, ink, 1.6 * s);

    // Horizontal dividers (row 1: title 38px, row 2: material + scale 33px, row 3: units/rev/sheet/symbol 33px).
    let r1 = y0 + 38.0 * s;
    let r2 = y0 + 71.0 * s;
    for ry in [r1, r2] {
        fb.draw_aa_line(AaLineArgs {
            a: [x0 * ss, ry * ss],
            b: [ix1 * ss, ry * ss],
            za: None,
            zb: None,
            color: ink,
            width: 1.0 * s,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
    }

    // Vertical dividers.
    let v_sym = x0 + 86.0 * s;
    let v_mid = x0 + 236.0 * s;
    let v_rev = x0 + 304.0 * s;
    fb.draw_aa_line(AaLineArgs {
        a: [v_sym * ss, r1 * ss],
        b: [v_sym * ss, iy1 * ss],
        za: None,
        zb: None,
        color: ink,
        width: 1.0 * s,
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
        width: 1.0 * s,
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
        width: 1.0 * s,
        dashed: false,
        dash_offset_px: 0.0,
        depth_bias: 0.0,
        depth_mode: DepthTestMode::None,
    });

    // Row 1: Title.
    draw_bitmap_text(
        "TITLE",
        [x0 + 8.0 * s, y0 + 5.0 * s],
        subtle_col,
        1.0 * s,
        fb,
    );
    draw_bitmap_text(&tb.title, [x0 + 8.0 * s, y0 + 17.0 * s], ink, 1.75 * s, fb);

    // Left cell (rows 2-3): ISO Third-Angle or First-Angle Projection symbol.
    let scy = r1 + 33.0 * s;
    if tb.third_angle {
        let scx = x0 + 26.0 * s;
        draw_overlay_circle([scx, scy], 12.0 * s, ink, 1.3 * s, false, fb);
        draw_overlay_circle([scx, scy], 6.0 * s, ink, 1.3 * s, false, fb);
        draw_chain_line(
            fb,
            [scx - 16.0 * s, scy],
            [x0 + 78.0 * s, scy],
            center_col,
            0.9 * s,
        );
        draw_chain_line(
            fb,
            [scx, scy - 16.0 * s],
            [scx, scy + 16.0 * s],
            center_col,
            0.9 * s,
        );
        let tx0 = x0 + 48.0 * s;
        let tx1 = x0 + 74.0 * s;
        let pts = [
            [tx0, scy - 6.0 * s],
            [tx1, scy - 12.0 * s],
            [tx1, scy + 12.0 * s],
            [tx0, scy + 6.0 * s],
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
                width: 1.3 * s,
                dashed: false,
                dash_offset_px: 0.0,
                depth_bias: 0.0,
                depth_mode: DepthTestMode::None,
            });
        }
    } else {
        // First-Angle: cone frustum on left, concentric circles on right.
        let scx = x0 + 60.0 * s;
        draw_overlay_circle([scx, scy], 12.0 * s, ink, 1.3 * s, false, fb);
        draw_overlay_circle([scx, scy], 6.0 * s, ink, 1.3 * s, false, fb);
        draw_chain_line(
            fb,
            [x0 + 8.0 * s, scy],
            [scx + 16.0 * s, scy],
            center_col,
            0.9 * s,
        );
        draw_chain_line(
            fb,
            [scx, scy - 16.0 * s],
            [scx, scy + 16.0 * s],
            center_col,
            0.9 * s,
        );
        let tx0 = x0 + 12.0 * s;
        let tx1 = x0 + 38.0 * s;
        let pts = [
            [tx0, scy - 12.0 * s],
            [tx1, scy - 6.0 * s],
            [tx1, scy + 6.0 * s],
            [tx0, scy + 12.0 * s],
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
                width: 1.3 * s,
                dashed: false,
                dash_offset_px: 0.0,
                depth_bias: 0.0,
                depth_mode: DepthTestMode::None,
            });
        }
    }

    // Row 2: Material + Scale.
    draw_bitmap_text(
        "MATERIAL",
        [v_sym + 8.0 * s, r1 + 4.0 * s],
        subtle_col,
        0.95 * s,
        fb,
    );
    draw_bitmap_text(
        &tb.material,
        [v_sym + 8.0 * s, r1 + 15.0 * s],
        ink,
        1.4 * s,
        fb,
    );

    draw_bitmap_text(
        "SCALE",
        [v_mid + 8.0 * s, r1 + 4.0 * s],
        subtle_col,
        0.95 * s,
        fb,
    );
    draw_bitmap_text(
        &tb.scale,
        [v_mid + 8.0 * s, r1 + 15.0 * s],
        ink,
        1.4 * s,
        fb,
    );

    // Row 3: Units, Rev, Sheet.
    draw_bitmap_text(
        "UNITS",
        [v_sym + 8.0 * s, r2 + 4.0 * s],
        subtle_col,
        0.95 * s,
        fb,
    );
    draw_bitmap_text(
        &tb.units,
        [v_sym + 8.0 * s, r2 + 15.0 * s],
        ink,
        1.4 * s,
        fb,
    );

    draw_bitmap_text(
        "REV",
        [v_mid + 8.0 * s, r2 + 4.0 * s],
        subtle_col,
        0.95 * s,
        fb,
    );
    draw_bitmap_text(&tb.rev, [v_mid + 8.0 * s, r2 + 15.0 * s], ink, 1.4 * s, fb);

    draw_bitmap_text(
        "SHEET",
        [v_rev + 8.0 * s, r2 + 4.0 * s],
        subtle_col,
        0.95 * s,
        fb,
    );
    draw_bitmap_text(
        &tb.sheet,
        [v_rev + 8.0 * s, r2 + 15.0 * s],
        ink,
        1.4 * s,
        fb,
    );
    tb_h
}

fn draw_section_marker<F: Fn([f64; 2]) -> [f32; 2]>(
    fb: &mut FrameBuffer,
    sec: &DrawingSectionMarker,
    map_pt: &F,
    ui_scale: f32,
    ink: [f32; 4],
    center_col: [f32; 4],
) {
    let ss = fb.ss;
    let pa = map_pt(sec.a_mm);
    let pb = map_pt(sec.b_mm);
    draw_chain_line(fb, pa, pb, center_col, 1.2 * ui_scale);
    let vlen = sec.view_dir_2d[0].hypot(sec.view_dir_2d[1]).max(1e-6);
    let vx = (sec.view_dir_2d[0] / vlen) as f32;
    let vy = -(sec.view_dir_2d[1] / vlen) as f32;
    for end_pt in [pa, pb] {
        let stem_end = [
            end_pt[0] + vx * 14.0 * ui_scale,
            end_pt[1] + vy * 14.0 * ui_scale,
        ];
        fb.draw_aa_line(AaLineArgs {
            a: [end_pt[0] * ss, end_pt[1] * ss],
            b: [stem_end[0] * ss, stem_end[1] * ss],
            za: None,
            zb: None,
            color: ink,
            width: 1.8 * ui_scale,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
        draw_arrowhead(fb, end_pt, [-vx, -vy], ink, ui_scale);
        draw_bitmap_text(
            &sec.label,
            [
                stem_end[0] + vx * 6.0 * ui_scale - 3.0 * ui_scale,
                stem_end[1] + vy * 6.0 * ui_scale - 4.0 * ui_scale,
            ],
            ink,
            1.25 * ui_scale,
            fb,
        );
    }
}

fn draw_detail_marker<F: Fn([f64; 2]) -> [f32; 2]>(
    fb: &mut FrameBuffer,
    det: &DrawingDetailMarker,
    map_pt: &F,
    scale: f64,
    ui_scale: f32,
    color: [f32; 4],
) {
    let ss = fb.ss;
    let center = map_pt(det.center_mm);
    let r_px = ((det.radius_mm * scale) as f32).max(8.0 * ui_scale);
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
            width: 1.2 * ui_scale,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
    }
    let lbl_pos = [
        center[0] + r_px * 0.72 + 4.0 * ui_scale,
        center[1] - r_px * 0.72 - 10.0 * ui_scale,
    ];
    draw_bitmap_text(&det.label, lbl_pos, color, 1.15 * ui_scale, fb);
}

fn draw_gdt_frame<F: Fn([f64; 2]) -> [f32; 2]>(
    fb: &mut FrameBuffer,
    gdt: &DrawingGdtFrame,
    map_pt: &F,
    ui_scale: f32,
    ink: [f32; 4],
    dim_col: [f32; 4],
) {
    if gdt.cells.is_empty() {
        return;
    }
    let ss = fb.ss;
    let pt = map_pt(gdt.target_mm);
    let pb = map_pt(gdt.box_mm);
    let txt_scale = 1.15 * ui_scale;
    let cell_h = 20.0_f32 * ui_scale;
    let mut cell_widths: Vec<f32> = Vec::with_capacity(gdt.cells.len());
    let mut total_w = 0.0_f32;
    for cell in &gdt.cells {
        let w = (bitmap_text_width(cell, txt_scale) + 12.0 * ui_scale).max(22.0 * ui_scale);
        cell_widths.push(w);
        total_w += w;
    }
    let x0 = pb[0];
    let y0 = pb[1];
    fill_rect_px(fb, x0, y0, x0 + total_w, y0 + cell_h, [1.0, 1.0, 1.0, 1.0]);
    stroke_rect_px(fb, x0, y0, x0 + total_w, y0 + cell_h, ink, 1.2 * ui_scale);
    let mut cx = x0;
    for (idx, (cell, cw)) in gdt.cells.iter().zip(cell_widths.iter()).enumerate() {
        if idx > 0 {
            fb.draw_aa_line(AaLineArgs {
                a: [cx * ss, y0 * ss],
                b: [cx * ss, (y0 + cell_h) * ss],
                za: None,
                zb: None,
                color: ink,
                width: 1.0 * ui_scale,
                dashed: false,
                dash_offset_px: 0.0,
                depth_bias: 0.0,
                depth_mode: DepthTestMode::None,
            });
        }
        let tw = bitmap_text_width(cell, txt_scale);
        draw_bitmap_text(
            cell,
            [cx + 0.5 * (*cw - tw), y0 + 5.0 * ui_scale],
            ink,
            txt_scale,
            fb,
        );
        cx += *cw;
    }
    let anchor_box = [x0, y0 + 0.5 * cell_h];
    fb.draw_aa_line(AaLineArgs {
        a: [pt[0] * ss, pt[1] * ss],
        b: [anchor_box[0] * ss, anchor_box[1] * ss],
        za: None,
        zb: None,
        color: dim_col,
        width: 1.0 * ui_scale,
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
        ui_scale,
    );
}

fn draw_datum_tag<F: Fn([f64; 2]) -> [f32; 2]>(
    fb: &mut FrameBuffer,
    datum: &DrawingDatumTag,
    map_pt: &F,
    ui_scale: f32,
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
    let tri_h = 8.0_f32 * ui_scale;
    let half_base = 5.0_f32 * ui_scale;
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
        width: 1.1 * ui_scale,
        dashed: false,
        dash_offset_px: 0.0,
        depth_bias: 0.0,
        depth_mode: DepthTestMode::None,
    });
    let side = 20.0_f32 * ui_scale;
    let bx0 = pb[0] - 0.5 * side;
    let by0 = pb[1] - 0.5 * side;
    fill_rect_px(fb, bx0, by0, bx0 + side, by0 + side, [1.0, 1.0, 1.0, 1.0]);
    stroke_rect_px(fb, bx0, by0, bx0 + side, by0 + side, ink, 1.2 * ui_scale);
    let txt_scale = 1.2 * ui_scale;
    let tw = bitmap_text_width(&datum.letter, txt_scale);
    draw_bitmap_text(
        &datum.letter,
        [pb[0] - 0.5 * tw, pb[1] - 4.5 * ui_scale],
        ink,
        txt_scale,
        fb,
    );
}

fn draw_bom_balloon<F: Fn([f64; 2]) -> [f32; 2]>(
    fb: &mut FrameBuffer,
    balloon: &DrawingBalloon,
    map_pt: &F,
    ui_scale: f32,
    ink: [f32; 4],
    dim_col: [f32; 4],
) {
    let ss = fb.ss;
    let pt = map_pt(balloon.target_mm);
    let pc = map_pt(balloon.center_mm);
    let r_px = 11.0_f32 * ui_scale;
    fb.draw_aa_line(AaLineArgs {
        a: [pt[0] * ss, pt[1] * ss],
        b: [pc[0] * ss, pc[1] * ss],
        za: None,
        zb: None,
        color: dim_col,
        width: 1.0 * ui_scale,
        dashed: false,
        dash_offset_px: 0.0,
        depth_bias: 0.0,
        depth_mode: DepthTestMode::None,
    });
    draw_overlay_circle(pt, 2.5 * ui_scale, dim_col, 1.5 * ui_scale, true, fb);
    draw_overlay_circle(pc, r_px, [1.0, 1.0, 1.0, 1.0], 1.0 * ui_scale, true, fb);
    draw_overlay_circle(pc, r_px, ink, 1.3 * ui_scale, false, fb);
    let label = balloon.item_no.to_string();
    let txt_scale = 1.15 * ui_scale;
    let tw = bitmap_text_width(&label, txt_scale);
    draw_bitmap_text(
        &label,
        [pc[0] - 0.5 * tw, pc[1] - 4.0 * ui_scale],
        ink,
        txt_scale,
        fb,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_sheet_bom_table(
    fb: &mut FrameBuffer,
    bom: &DrawingBomTable,
    ix1: f32,
    iy0: f32,
    max_bottom_y: f32,
    inner_w: f32,
    ui_scale: f32,
    ink: [f32; 4],
    subtle_col: [f32; 4],
) {
    if bom.headers.is_empty() {
        return;
    }
    let ss = fb.ss;
    let s = ui_scale.min((inner_w * 0.55) / 376.0).max(0.5);
    let txt_scale = 0.95 * s;
    let title_scale = 1.0 * s;
    let cols = bom.headers.len();
    let mut col_w = vec![44.0_f32 * s; cols];
    for (ci, h) in bom.headers.iter().enumerate() {
        col_w[ci] = col_w[ci].max(bitmap_text_width(h, txt_scale) + 12.0 * s);
    }
    for row in &bom.rows {
        for (ci, cell) in row.iter().enumerate().take(cols) {
            col_w[ci] = col_w[ci].max(bitmap_text_width(cell, txt_scale) + 12.0 * s);
        }
    }
    let max_table_w = (376.0 * s).min(inner_w * 0.55);
    let total_w: f32 = col_w.iter().sum::<f32>().min(max_table_w);
    let row_h = 18.0_f32 * s;
    let header_rows = if bom.title.is_empty() { 1 } else { 2 };
    let max_rows = (((max_bottom_y - iy0 - 16.0 * s) / row_h).floor().max(0.0) as usize)
        .saturating_sub(header_rows);
    let shown_rows = bom.rows.len().min(max_rows);
    let total_h = ((header_rows + shown_rows) as f32) * row_h;
    let x0 = ix1 - total_w;
    let y0 = iy0 + 6.0 * s;

    fill_rect_px(fb, x0, y0, ix1, y0 + total_h, [0.99, 0.992, 0.996, 1.0]);
    stroke_rect_px(fb, x0, y0, ix1, y0 + total_h, ink, 1.3 * s);

    let mut cur_y = y0;
    if !bom.title.is_empty() {
        draw_bitmap_text(
            &bom.title,
            [x0 + 6.0 * s, cur_y + 4.5 * s],
            ink,
            title_scale,
            fb,
        );
        cur_y += row_h;
        fb.draw_aa_line(AaLineArgs {
            a: [x0 * ss, cur_y * ss],
            b: [ix1 * ss, cur_y * ss],
            za: None,
            zb: None,
            color: ink,
            width: 1.0 * s,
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
                width: 0.85 * s,
                dashed: false,
                dash_offset_px: 0.0,
                depth_bias: 0.0,
                depth_mode: DepthTestMode::None,
            });
        }
        draw_bitmap_text(
            hdr,
            [cx + 5.0 * s, cur_y + 4.5 * s],
            subtle_col,
            txt_scale,
            fb,
        );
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
            width: 0.85 * s,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
        let mut rx = x0;
        for (ci, cell) in row.iter().enumerate().take(cols) {
            let w = col_w[ci] * scale_x;
            draw_bitmap_text(cell, [rx + 5.0 * s, cur_y + 4.5 * s], ink, txt_scale, fb);
            rx += w;
        }
        cur_y += row_h;
    }
}
