use calibr_axp::UiTreeSnapshot;

/// Screen-space synthetic pointer cursor and optional click-ripple state in physical pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SyntheticPointer {
    /// Cursor hotspot X coordinate in physical framebuffer pixels.
    pub x: f32,
    /// Cursor hotspot Y coordinate in physical framebuffer pixels.
    pub y: f32,
    /// Normalized click-ripple progress in `0.0..=1.0`, if a click animation is active.
    pub click_progress: Option<f32>,
}

/// Resolves the physical framebuffer center of `semantic_id` from a `UiTreeSnapshot`.
#[must_use]
pub fn resolve_pointer_from_ui_tree(
    tree: &UiTreeSnapshot,
    semantic_id: &str,
    click_progress: Option<f32>,
) -> Option<SyntheticPointer> {
    let elem = tree
        .elements
        .iter()
        .find(|el| el.id == semantic_id && el.visible)?;
    let [rx, ry, rw, rh] = elem.rect_physical;
    if rw <= 0 || rh <= 0 {
        return None;
    }
    let local_x = (rx - tree.window_geometry.x) as f32 + (rw as f32) * 0.5;
    let local_y = (ry - tree.window_geometry.y) as f32 + (rh as f32) * 0.5;
    Some(SyntheticPointer {
        x: local_x,
        y: local_y,
        click_progress,
    })
}

pub(super) fn restore_rect_rgba8(dst: &mut [u8], src: &[u8], width: u32, rect: [u32; 4]) {
    let [rx, ry, rw, rh] = rect;
    if rw == 0 || rh == 0 || width == 0 {
        return;
    }
    let row_bytes = (rw as usize).saturating_mul(4);
    let stride = (width as usize).saturating_mul(4);
    for row in ry..ry.saturating_add(rh) {
        let start = (row as usize)
            .saturating_mul(stride)
            .saturating_add((rx as usize).saturating_mul(4));
        let end = start.saturating_add(row_bytes);
        if let (Some(dst_slice), Some(src_slice)) = (dst.get_mut(start..end), src.get(start..end)) {
            dst_slice.copy_from_slice(src_slice);
        }
    }
}

pub(super) fn blit_subrect_with_premultiplied_overlay(
    dst: &mut [u8],
    dst_width: u32,
    rect: [u32; 4],
    vp_rgba: &[u8],
    overlay_pm: &[u8],
) {
    let [vx, vy, vw, vh] = rect;
    if vw == 0 || vh == 0 || dst_width == 0 {
        return;
    }
    let dst_stride = (dst_width as usize).saturating_mul(4);
    let sub_stride = (vw as usize).saturating_mul(4);
    for row in 0..vh as usize {
        let dst_off = (vy as usize)
            .saturating_add(row)
            .saturating_mul(dst_stride)
            .saturating_add((vx as usize).saturating_mul(4));
        let sub_off = row.saturating_mul(sub_stride);
        let Some(dst_row) = dst.get_mut(dst_off..dst_off + sub_stride) else {
            continue;
        };
        let Some(src_row) = vp_rgba.get(sub_off..sub_off + sub_stride) else {
            continue;
        };
        let Some(ov_row) = overlay_pm.get(sub_off..sub_off + sub_stride) else {
            continue;
        };
        for ((dst_px, src_px), ov_px) in dst_row
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src_row.as_chunks::<4>().0.iter())
            .zip(ov_row.as_chunks::<4>().0.iter())
        {
            let a = ov_px[3];
            if a == 0 {
                *dst_px = *src_px;
            } else if a == 255 {
                dst_px[0] = ov_px[0];
                dst_px[1] = ov_px[1];
                dst_px[2] = ov_px[2];
                dst_px[3] = 255;
            } else {
                let inv = 255_u16 - u16::from(a);
                dst_px[0] =
                    (u16::from(ov_px[0]) + (u16::from(src_px[0]) * inv + 127) / 255).min(255) as u8;
                dst_px[1] =
                    (u16::from(ov_px[1]) + (u16::from(src_px[1]) * inv + 127) / 255).min(255) as u8;
                dst_px[2] =
                    (u16::from(ov_px[2]) + (u16::from(src_px[2]) * inv + 127) / 255).min(255) as u8;
                dst_px[3] = 255;
            }
        }
    }
}

/// Composites an anti-aliased pointer arrow and optional expanding click-ripple onto straight
/// RGBA8 `rgba`, returning the physical dirty bounding rect `[x, y, width, height]` touched.
pub(super) fn composite_synthetic_pointer(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    scale: f32,
    pointer: SyntheticPointer,
) -> Option<[u32; 4]> {
    if width == 0 || height == 0 || !pointer.x.is_finite() || !pointer.y.is_finite() {
        return None;
    }
    let s = scale.clamp(0.75, 3.0);
    let mut dirty_bounds: Option<[i32; 4]> = None;
    let mut expand_dirty = |x0: i32, y0: i32, x1: i32, y1: i32| {
        if x0 <= x1 && y0 <= y1 {
            dirty_bounds = Some(match dirty_bounds {
                None => [x0, y0, x1, y1],
                Some([bx0, by0, bx1, by1]) => [bx0.min(x0), by0.min(y0), bx1.max(x1), by1.max(y1)],
            });
        }
    };

    // 1. Two concentric high-contrast click-ripple rings + inner press-dot pulse beneath the arrow cursor.
    if let Some(progress) = pointer.click_progress
        && progress.is_finite()
    {
        let t = progress.clamp(0.0, 1.0);
        let primary_radius = (4.0 + 24.0 * ease_out_cubic(t)) * s;
        let primary_half_stroke = 1.40 * s;
        let primary_halo_half_stroke = 1.85 * s;
        let primary_alpha = ripple_alpha_envelope(t);

        let secondary = (t > 0.18)
            .then(|| {
                let t2 = ((t - 0.18) / 0.82).clamp(0.0, 1.0);
                let radius = (4.0 + 22.0 * ease_out_cubic(t2)) * s;
                let half_stroke = 1.15 * s;
                let alpha = 0.78 * ripple_alpha_envelope(t2);
                (radius, half_stroke, alpha)
            })
            .filter(|&(_, _, a)| a > 0.002);

        let press_dot = (t < 0.30)
            .then(|| {
                let dt = (t / 0.30).clamp(0.0, 1.0);
                let radius = (5.0 - 1.5 * dt) * s;
                let fade = ((dt - 0.5).max(0.0) * 2.0).clamp(0.0, 1.0);
                let alpha = 1.0 - fade * fade * (3.0 - 2.0 * fade);
                (radius, alpha)
            })
            .filter(|&(_, a)| a > 0.002);

        let mut max_reach = 0.0_f32;
        if primary_alpha > 0.002 {
            max_reach = max_reach.max(primary_radius + primary_halo_half_stroke + 0.75);
        }
        if let Some((r2, hw2, _)) = secondary {
            max_reach = max_reach.max(r2 + hw2 + 0.75);
        }
        if let Some((r_dot, _)) = press_dot {
            max_reach = max_reach.max(r_dot + 0.75);
        }

        if max_reach > 0.0 {
            let pad = max_reach + 1.5;
            let x0 = ((pointer.x - pad).floor() as i32).max(0);
            let y0 = ((pointer.y - pad).floor() as i32).max(0);
            let x1 = ((pointer.x + pad).ceil() as i32).min(width as i32 - 1);
            let y1 = ((pointer.y + pad).ceil() as i32).min(height as i32 - 1);
            expand_dirty(x0, y0, x1, y1);
            for py in y0..=y1 {
                for px in x0..=x1 {
                    let dx = (px as f32 + 0.5) - pointer.x;
                    let dy = (py as f32 + 0.5) - pointer.y;
                    let dist = (dx * dx + dy * dy).sqrt();
                    if let Some((r_dot, a_dot)) = press_dot {
                        let cov = (r_dot + 0.65 - dist).clamp(0.0, 1.0);
                        let a = cov * a_dot;
                        if a > 0.002 {
                            blend_rgba_pixel(rgba, width, px as u32, py as u32, [2, 132, 199], a);
                        }
                        let inner_cov = (r_dot * 0.58 + 0.65 - dist).clamp(0.0, 1.0);
                        let inner_a = inner_cov * a_dot;
                        if inner_a > 0.002 {
                            blend_rgba_pixel(
                                rgba,
                                width,
                                px as u32,
                                py as u32,
                                [14, 165, 233],
                                inner_a,
                            );
                        }
                    }
                    if let Some((r2, hw2, a2)) = secondary {
                        let cov = (hw2 + 0.75 - (dist - r2).abs()).clamp(0.0, 1.0);
                        let a = cov * a2;
                        if a > 0.002 {
                            blend_rgba_pixel(rgba, width, px as u32, py as u32, [2, 132, 199], a);
                        }
                    }
                    if primary_alpha > 0.002 {
                        let delta = (dist - primary_radius).abs();
                        let halo_cov = (primary_halo_half_stroke + 0.75 - delta).clamp(0.0, 1.0);
                        let halo_a = halo_cov * primary_alpha * 0.45;
                        if halo_a > 0.002 {
                            blend_rgba_pixel(
                                rgba,
                                width,
                                px as u32,
                                py as u32,
                                [7, 89, 133],
                                halo_a,
                            );
                        }
                        let cov = (primary_half_stroke + 0.75 - delta).clamp(0.0, 1.0);
                        let a = cov * primary_alpha;
                        if a > 0.002 {
                            blend_rgba_pixel(rgba, width, px as u32, py as u32, [14, 165, 233], a);
                        }
                    }
                }
            }
        }
    }

    // 2. Anti-aliased CAD pointer arrow polygon with dark outline and drop shadow.
    const ARROW_VERTS: [[f32; 2]; 7] = [
        [0.0, 0.0],
        [0.0, 16.5],
        [4.2, 12.6],
        [6.8, 18.5],
        [9.2, 17.4],
        [6.6, 11.6],
        [11.6, 11.4],
    ];
    let verts = ARROW_VERTS.map(|[vx, vy]| [pointer.x + vx * s, pointer.y + vy * s]);
    let min_x = ((pointer.x - 3.0 * s).floor() as i32).max(0);
    let min_y = ((pointer.y - 3.0 * s).floor() as i32).max(0);
    let max_x = ((pointer.x + 14.5 * s).ceil() as i32).min(width as i32 - 1);
    let max_y = ((pointer.y + 21.5 * s).ceil() as i32).min(height as i32 - 1);
    expand_dirty(min_x, min_y, max_x, max_y);

    let outline_w = 1.25 * s;
    for py in min_y..=max_y {
        for px in min_x..=max_x {
            let p = [px as f32 + 0.5, py as f32 + 0.5];
            let shadow_d = sd_polygon([p[0] - 1.2 * s, p[1] - 1.5 * s], &verts);
            let shadow_cov = (outline_w + 0.9 - shadow_d).clamp(0.0, 1.0);
            if shadow_cov > 0.002 {
                blend_rgba_pixel(
                    rgba,
                    width,
                    px as u32,
                    py as u32,
                    [0, 0, 0],
                    shadow_cov * 0.28,
                );
            }

            let d = sd_polygon(p, &verts);
            let outline_cov = (outline_w + 0.65 - d).clamp(0.0, 1.0);
            if outline_cov > 0.002 {
                blend_rgba_pixel(rgba, width, px as u32, py as u32, [15, 23, 42], outline_cov);
            }
            let fill_cov = (0.65 - d).clamp(0.0, 1.0);
            if fill_cov > 0.002 {
                blend_rgba_pixel(rgba, width, px as u32, py as u32, [255, 255, 255], fill_cov);
            }
        }
    }

    dirty_bounds.map(|[x0, y0, x1, y1]| {
        [
            x0 as u32,
            y0 as u32,
            (x1 - x0 + 1) as u32,
            (y1 - y0 + 1) as u32,
        ]
    })
}

pub(super) fn ease_out_cubic(t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    1.0 - (1.0 - u).powi(3)
}

fn ripple_alpha_envelope(phase: f32) -> f32 {
    let t = phase.clamp(0.0, 1.0);
    if t <= 0.65 {
        1.0
    } else {
        let fade = ((t - 0.65) / 0.35).clamp(0.0, 1.0);
        1.0 - fade * fade * (3.0 - 2.0 * fade)
    }
}

fn sd_polygon(p: [f32; 2], verts: &[[f32; 2]; 7]) -> f32 {
    let mut min_d2 = f32::INFINITY;
    let mut inside = false;
    let n = verts.len();
    for i in 0..n {
        let a = verts[i];
        let b = verts[(i + 1) % n];
        let e = [b[0] - a[0], b[1] - a[1]];
        let w = [p[0] - a[0], p[1] - a[1]];
        let denom = e[0] * e[0] + e[1] * e[1];
        let t = if denom > 1e-8 {
            ((w[0] * e[0] + w[1] * e[1]) / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let proj = [w[0] - e[0] * t, w[1] - e[1] * t];
        min_d2 = min_d2.min(proj[0] * proj[0] + proj[1] * proj[1]);

        let cond_y = (a[1] > p[1]) != (b[1] > p[1]);
        if cond_y {
            let x_cross = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if p[0] < x_cross {
                inside = !inside;
            }
        }
    }
    let d = min_d2.sqrt();
    if inside { -d } else { d }
}

#[inline]
fn blend_rgba_pixel(rgba: &mut [u8], width: u32, px: u32, py: u32, rgb: [u8; 3], alpha: f32) {
    let Some(idx) = (py as usize)
        .checked_mul(width as usize)
        .and_then(|row| row.checked_add(px as usize))
        .and_then(|p| p.checked_mul(4))
    else {
        return;
    };
    let Some(dst) = rgba.get_mut(idx..idx + 4) else {
        return;
    };
    let a = alpha.clamp(0.0, 1.0);
    let inv = 1.0 - a;
    dst[0] = (f32::from(rgb[0]) * a + f32::from(dst[0]) * inv)
        .round()
        .clamp(0.0, 255.0) as u8;
    dst[1] = (f32::from(rgb[1]) * a + f32::from(dst[1]) * inv)
        .round()
        .clamp(0.0, 255.0) as u8;
    dst[2] = (f32::from(rgb[2]) * a + f32::from(dst[2]) * inv)
        .round()
        .clamp(0.0, 255.0) as u8;
    dst[3] = (255.0 * a + f32::from(dst[3]) * inv)
        .round()
        .clamp(0.0, 255.0) as u8;
}
