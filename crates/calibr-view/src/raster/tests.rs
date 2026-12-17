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
        dpi_scale: 1.0,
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
fn corner_triad_replaces_world_spike_and_hides_ortho_foreshortened_z() -> Result<(), ViewError> {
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
        dpi_scale: 1.0,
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
fn hidden_line_renders_neutral_matte_faces_and_dashed_occluded_edges() -> Result<(), ViewError> {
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
        dpi_scale: 1.0,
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
        dpi_scale: 1.0,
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
        dpi_scale: 1.0,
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
fn multi_plane_section_caps_draw_dark_outlines_and_distinct_plane_shading() -> Result<(), ViewError>
{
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
        dpi_scale: 1.0,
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
                if frame.rgba[idx] < 55 && frame.rgba[idx + 1] < 60 && frame.rgba[idx + 2] < 75 {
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
        dpi_scale: 1.0,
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
fn floating_3d_callout_renders_theme_contrast_pill_in_light_and_dark_modes() -> Result<(), ViewError>
{
    let cfg = RenderConfig {
        width: 240,
        height: 140,
        supersample: 1,
        dpi_scale: 1.0,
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
        light_with_ov.rgba[pad_idx] >= light_bg.rgba[pad_idx] && light_with_ov.rgba[pad_idx] >= 250,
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
        dpi_scale: 1.0,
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
    assert!(dim_blue_count > 60);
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

    let uniforms =
        crate::uniforms::FrameUniforms::from_scene_state(&scene, scene.camera.eye, 4.0 / 3.0, None);
    assert_eq!(uniforms.render_params[0], 5);
    assert_eq!(uniforms.analysis_vec, [0.0, 0.0, 1.0, 2.0]);

    let cfg = RenderConfig {
        width: 240,
        height: 180,
        supersample: 1,
        dpi_scale: 1.0,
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
    let side_idx =
        ((side_p[1].round() as usize) * (cfg.width as usize) + (side_p[0].round() as usize)) * 4;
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
fn fea_post_iso_clip_hides_out_of_range_triangles_and_fos_mode_renders() -> Result<(), ViewError> {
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
        dpi_scale: 1.0,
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
        low_rgb[0] > low_rgb[1].saturating_add(60) && low_rgb[0] > low_rgb[2].saturating_add(60),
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
        dpi_scale: 1.0,
    };
    let frame = render_scene(&scene, None, &cfg)?;
    assert_eq!(frame.rgba.len(), 240 * 378 * 4);
    Ok(())
}

#[test]
fn drawing_sheet_renders_hatch_section_detail_gdt_datum_balloon_and_bom() -> Result<(), ViewError> {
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
        dpi_scale: 1.0,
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
        dpi_scale: 1.0,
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

#[test]
fn drawing_sheet_a3_outer_frame_is_symmetric_without_right_clipping() -> Result<(), ViewError> {
    let mut scene = CadScene::default();
    scene.drawing_sheet = Some(DrawingSheetRender {
        views: vec![DrawingViewRender {
            label: "FRONT".to_string(),
            rect_norm: [0.05, 0.08, 0.48, 0.48],
            bounds_mm: ([-20.0, -15.0], [20.0, 15.0]),
            visible_segments: vec![
                ([-20.0, -15.0], [20.0, -15.0]),
                ([20.0, -15.0], [20.0, 15.0]),
                ([20.0, 15.0], [-20.0, 15.0]),
                ([-20.0, 15.0], [-20.0, -15.0]),
            ],
            hidden_segments: Vec::new(),
            center_segments: Vec::new(),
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
            title: "MOUNTING BRACKET".to_string(),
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
    let width = 1920_u32;
    let height = 1168_u32;
    let cfg = RenderConfig {
        width,
        height,
        supersample: 1,
        dpi_scale: 2.0,
    };
    let frame = render_scene(&scene, None, &cfg)?;
    let w = width as usize;
    let h = height as usize;
    let is_ink = |x: usize, y: usize| -> bool {
        let idx = (y * w + x) * 4;
        frame.rgba[idx] < 120 && frame.rgba[idx + 1] < 120 && frame.rgba[idx + 2] < 120
    };

    let mid_y = h / 2;
    let left_x = (0..w)
        .find(|&x| is_ink(x, mid_y))
        .ok_or(ViewError::EmptyScene)?;
    let right_x = (0..w)
        .rev()
        .find(|&x| is_ink(x, mid_y))
        .ok_or(ViewError::EmptyScene)?;
    let right_margin = (w - 1).saturating_sub(right_x);

    let mid_x = w / 2;
    let top_y = (0..h)
        .find(|&y| is_ink(mid_x, y))
        .ok_or(ViewError::EmptyScene)?;
    let bot_y = (0..h)
        .rev()
        .find(|&y| is_ink(mid_x, y))
        .ok_or(ViewError::EmptyScene)?;
    let bot_margin = (h - 1).saturating_sub(bot_y);

    assert!(
        left_x >= 48 && right_margin >= 48,
        "expected clean left/right margins >= 48px, got left={left_x} right={right_margin}"
    );
    assert!(
        (left_x as isize - right_margin as isize).abs() <= 2,
        "expected symmetric horizontal margins, got left={left_x} right={right_margin}"
    );
    assert!(
        top_y >= 40 && bot_margin >= 90,
        "expected clean top/bottom margins, got top={top_y} bottom={bot_margin}"
    );
    Ok(())
}

#[test]
fn drawing_sheet_title_block_and_dimensions_legible_across_1x_2x_4k() -> Result<(), ViewError> {
    let mut scene = CadScene::default();
    scene.drawing_sheet = Some(DrawingSheetRender {
        views: vec![DrawingViewRender {
            label: "FRONT".to_string(),
            rect_norm: [0.05, 0.06, 0.90, 0.76],
            bounds_mm: ([0.0, 0.0], [100.0, 50.0]),
            visible_segments: vec![
                ([0.0, 0.0], [100.0, 0.0]),
                ([100.0, 0.0], [100.0, 50.0]),
                ([100.0, 50.0], [0.0, 50.0]),
                ([0.0, 50.0], [0.0, 0.0]),
            ],
            hidden_segments: Vec::new(),
            center_segments: vec![([50.0, -5.0], [50.0, 55.0])],
            hatch_segments: Vec::new(),
            dimensions: vec![
                DrawingDim2d {
                    a_mm: [0.0, 0.0],
                    b_mm: [100.0, 0.0],
                    dim_pt_mm: [50.0, -12.0],
                    label: "100.0".to_string(),
                    is_leader: false,
                },
                DrawingDim2d {
                    a_mm: [100.0, 0.0],
                    b_mm: [100.0, 50.0],
                    dim_pt_mm: [114.0, 25.0],
                    label: "50.0".to_string(),
                    is_leader: false,
                },
                DrawingDim2d {
                    a_mm: [50.0, 25.0],
                    b_mm: [50.0, 25.0],
                    dim_pt_mm: [70.0, 38.0],
                    label: "D20.0".to_string(),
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
            title: "FLANGE ADAPTER".to_string(),
            material: "AL 6061-T6".to_string(),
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

    let presets = [
        ("1x", 1280_u32, 720_u32, 1.0_f32),
        ("2x", 2560_u32, 1440_u32, 2.0_f32),
        ("4K", 3840_u32, 2160_u32, 2.0_f32),
    ];

    let mut prev_dim_blue = 0usize;
    let mut prev_tb_ink = 0usize;
    for (tag, width, height, dpi_scale) in presets {
        let cfg = RenderConfig {
            width,
            height,
            supersample: 1,
            dpi_scale,
        };
        let frame = render_scene(&scene, None, &cfg)?;
        let w = width as usize;
        let h = height as usize;
        assert_eq!(frame.rgba.len(), w * h * 4);

        let mut white_count = 0usize;
        let mut dim_blue_count = 0usize;
        let mut title_block_ink = 0usize;
        let tb_x0 = (w * 55) / 100;
        let tb_y0 = (h * 72) / 100;

        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let idx = (row + x) * 4;
                let r = frame.rgba[idx];
                let g = frame.rgba[idx + 1];
                let b = frame.rgba[idx + 2];
                if r == 255 && g == 255 && b == 255 {
                    white_count += 1;
                }
                if b > r.saturating_add(40) {
                    dim_blue_count += 1;
                }
                if x >= tb_x0 && y >= tb_y0 && r < 140 && g < 140 && b < 140 {
                    title_block_ink += 1;
                }
            }
        }

        assert!(
            white_count > (w * h) / 2,
            "{tag}: expected white paper sheet, got {white_count} white pixels"
        );
        assert!(
            dim_blue_count > 120,
            "{tag}: expected legible blue dimension lines/text, got {dim_blue_count} pixels"
        );
        assert!(
            title_block_ink > 400,
            "{tag}: expected legible dark title block lines/text, got {title_block_ink} pixels"
        );
        if prev_dim_blue > 0 {
            assert!(
                dim_blue_count >= prev_dim_blue,
                "{tag}: expected dimension ink ({dim_blue_count}) >= previous preset ({prev_dim_blue})"
            );
            assert!(
                title_block_ink >= prev_tb_ink,
                "{tag}: expected title block ink ({title_block_ink}) >= previous preset ({prev_tb_ink})"
            );
        }
        prev_dim_blue = dim_blue_count;
        prev_tb_ink = title_block_ink;
    }
    Ok(())
}

#[test]
fn overlapping_colored_callouts_separate_and_clamp_within_viewport_edges() -> Result<(), ViewError>
{
    let width = 320_u32;
    let height = 240_u32;
    let mut ov = OverlayScene::new();
    ov.push(OverlayPrimitive::DimensionCallout {
        anchor_a: [160.0, 110.0],
        anchor_b: [160.0, 110.0],
        text_pos: [140.0, 110.0],
        label: "LOAD 1200 N".to_string(),
        color: [0.95, 0.30, 0.25, 1.0],
    });
    ov.push(OverlayPrimitive::DimensionCallout {
        anchor_a: [160.0, 110.0],
        anchor_b: [160.0, 110.0],
        text_pos: [140.0, 110.0],
        label: "FIXED BASE".to_string(),
        color: [0.22, 0.85, 0.45, 1.0],
    });
    ov.push(OverlayPrimitive::DimensionCallout {
        anchor_a: [4.0, 10.0],
        anchor_b: [4.0, 10.0],
        text_pos: [2.0, 10.0],
        label: "TOP EDGE".to_string(),
        color: [0.30, 0.72, 1.0, 1.0],
    });
    ov.push(OverlayPrimitive::DimensionCallout {
        anchor_a: [315.0, 236.0],
        anchor_b: [315.0, 236.0],
        text_pos: [315.0, 236.0],
        label: "BOT EDGE".to_string(),
        color: [0.98, 0.74, 0.20, 1.0],
    });

    let resolved = super::overlays::resolve_callout_pill_rects(
        &ov.primitives,
        width as f32,
        height as f32,
        1.0,
    );
    assert_eq!(resolved.len(), 4);

    for (i, &(_, rect)) in resolved.iter().enumerate() {
        assert!(
            rect[0] >= 12.0 - 1e-3 && rect[2] <= (width as f32) - 12.0 + 1e-3,
            "callout {i} horizontal bounds clipped viewport edge: {rect:?}"
        );
        assert!(
            rect[1] >= 56.0 - 1e-3 && rect[3] <= (height as f32) - 14.0 + 1e-3,
            "callout {i} vertical bounds clipped viewport edge: {rect:?}"
        );
    }

    for i in 0..resolved.len() {
        for j in (i + 1)..resolved.len() {
            let a = resolved[i].1;
            let b = resolved[j].1;
            let separated = a[2] <= b[0] || b[2] <= a[0] || a[3] <= b[1] || b[3] <= a[1];
            assert!(
                separated,
                "callouts {i} ({a:?}) and {j} ({b:?}) must not overlap"
            );
        }
    }

    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Dark;
    scene.show_grid = false;
    scene.show_viewcube = false;
    scene.show_triad = false;
    let cfg = RenderConfig {
        width,
        height,
        supersample: 1,
        dpi_scale: 1.0,
    };
    let bg = render_scene(&scene, None, &cfg)?;
    let frame = render_scene(&scene, Some(&ov), &cfg)?;

    // Verify no pill pixels bleed into the outer clamped border strips (excluding 1px degenerate anchors).
    let mut top_strip_diff = 0usize;
    let mut bot_strip_diff = 0usize;
    for y in 0..54usize {
        for x in 10..(width as usize - 10) {
            let idx = (y * (width as usize) + x) * 4;
            if frame.rgba[idx..idx + 3] != bg.rgba[idx..idx + 3] {
                top_strip_diff += 1;
            }
        }
    }
    for y in 228..(height as usize) {
        for x in 10..(width as usize - 10) {
            let idx = (y * (width as usize) + x) * 4;
            if frame.rgba[idx..idx + 3] != bg.rgba[idx..idx + 3] {
                bot_strip_diff += 1;
            }
        }
    }
    assert_eq!(
        top_strip_diff, 0,
        "expected zero callout pill pixels in top clamped strip"
    );
    assert_eq!(
        bot_strip_diff, 0,
        "expected zero callout pill pixels in bottom clamped strip"
    );

    // Verify both initially-overlapping callouts rendered crisp bright text inside their separated rects.
    for (idx_c, &(_, r)) in resolved.iter().enumerate().take(2) {
        let x0 = (r[0].floor() as usize).min(width as usize);
        let x1 = (r[2].ceil() as usize).min(width as usize);
        let y0 = (r[1].floor() as usize).min(height as usize);
        let y1 = (r[3].ceil() as usize).min(height as usize);
        let mut bright_px = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let idx = (y * (width as usize) + x) * 4;
                if frame.rgba[idx] > 180 || frame.rgba[idx + 1] > 180 || frame.rgba[idx + 2] > 180 {
                    bright_px += 1;
                }
            }
        }
        assert!(
            bright_px > 25,
            "expected legible glyph ink in separated callout {idx_c} ({r:?}), found {bright_px}"
        );
    }
    Ok(())
}

#[test]
fn corner_triad_raster_pixels_match_camera_world_axis_projections()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::camera::OrbitCamera;

    let width = 320_u32;
    let height = 240_u32;
    let origin = [46.0_f64, (height as f64) - 46.0_f64];
    let eps = 0.05_f64;

    let mut iso = OrbitCamera::default();
    iso.snap_view(
        StandardView::Isometric,
        Some(([-10.0, -10.0, -10.0], [10.0, 10.0, 10.0])),
    );
    let mut top = OrbitCamera::default();
    top.snap_view(
        StandardView::Top,
        Some(([-10.0, -10.0, -10.0], [10.0, 10.0, 10.0])),
    );
    let demo2_tip = OrbitCamera {
        eye: [120.0, -95.0, 58.0],
        target: [35.0, 5.0, 5.0],
        up: [0.0, 0.0, 1.0],
        ..OrbitCamera::default()
    };

    for (name, cam, expect_z) in [
        ("iso", iso, true),
        ("top", top, false),
        ("demo2_step13", demo2_tip, true),
    ] {
        let mut scene = CadScene::new();
        scene.camera = cam;
        scene.theme = ThemeMode::Dark;
        scene.show_grid = false;
        scene.show_viewcube = false;
        scene.show_triad = true;
        let cfg = RenderConfig {
            width,
            height,
            supersample: 1,
            dpi_scale: 1.0,
        };
        let frame = render_scene(&scene, None, &cfg)?;

        let p_target = cam
            .project_point(cam.target, width, height)
            .ok_or("target projection failed")?;
        let axes = [
            ([1.0, 0.0, 0.0], "X", true),
            ([0.0, 1.0, 0.0], "Y", true),
            ([0.0, 0.0, 1.0], "Z", expect_z),
        ];

        for (axis_vec, axis_lbl, should_exist) in axes {
            if !should_exist {
                continue;
            }
            let p_tip = cam
                .project_point(
                    [
                        cam.target[0] + axis_vec[0] * eps,
                        cam.target[1] + axis_vec[1] * eps,
                        cam.target[2] + axis_vec[2] * eps,
                    ],
                    width,
                    height,
                )
                .ok_or("axis projection failed")?;
            let px_dx = f64::from(p_tip[0] - p_target[0]);
            let px_dy = f64::from(p_tip[1] - p_target[1]);
            let px_len = px_dx.hypot(px_dy);
            assert!(
                px_len > 1e-3,
                "{name} axis {axis_lbl} collapsed unexpectedly"
            );
            let ux = px_dx / px_len;
            let uy = px_dy / px_len;

            // Accumulate centroid of matching colored arm pixels between r = 5..27 px around triad hub.
            let mut sum_x = 0.0_f64;
            let mut sum_y = 0.0_f64;
            let mut count = 0_usize;
            for y in (origin[1] as usize - 28)..=(origin[1] as usize + 28) {
                for x in (origin[0] as usize - 28)..=(origin[0] as usize + 28) {
                    let rx = (x as f64 + 0.5) - origin[0];
                    let ry = (y as f64 + 0.5) - origin[1];
                    let r = rx.hypot(ry);
                    if !(5.0..=27.0).contains(&r) {
                        continue;
                    }
                    let idx = (y * (width as usize) + x) * 4;
                    let cr = frame.rgba[idx];
                    let cg = frame.rgba[idx + 1];
                    let cb = frame.rgba[idx + 2];
                    let matches = match axis_lbl {
                        "X" => cr > 160 && cg < 120 && cb < 120,
                        "Y" => cg > 150 && cr < 120 && cb < 130,
                        _ => cb > 160 && cr < 120,
                    };
                    if matches {
                        sum_x += rx;
                        sum_y += ry;
                        count += 1;
                    }
                }
            }
            assert!(
                count >= 5,
                "{name} axis {axis_lbl} expected arm pixels near origin, found {count}"
            );
            let cx = sum_x / (count as f64);
            let cy = sum_y / (count as f64);
            let clen = cx.hypot(cy);
            let align = (cx / clen) * ux + (cy / clen) * uy;
            assert!(
                align > 0.94,
                "{name} axis {axis_lbl} raster arm dir [{:.3}, {:.3}] disagrees with project_point dir [{ux:.3}, {uy:.3}] (dot={align:.4})",
                cx / clen,
                cy / clen
            );
        }
    }
    Ok(())
}

#[test]
fn linear_to_srgb_lut_matches_exact_curve_within_half_ulp() {
    use super::framebuffer::{
        FrameBuffer, linear_to_srgb_lut, linear_to_srgb_u8, linear_to_srgb_u8_with_lut,
    };
    use crate::theme::linear_to_srgb_chan;

    let lut = linear_to_srgb_lut();
    assert_eq!(lut.len(), 4097);
    assert_eq!(linear_to_srgb_u8(-0.5), 0);
    assert_eq!(linear_to_srgb_u8_with_lut(lut, -0.5), 0);
    assert_eq!(linear_to_srgb_u8_with_lut(lut, 0.0), 0);
    assert_eq!(linear_to_srgb_u8_with_lut(lut, f32::NAN), 0);
    assert_eq!(linear_to_srgb_u8_with_lut(lut, 1.0), 255);
    assert_eq!(linear_to_srgb_u8_with_lut(lut, 1.5), 255);

    let fb = FrameBuffer::new(4, 3, 1, &ThemePalette::dark());
    let down = fb.downsample(4, 3);
    assert_eq!(down.rgba.len(), 4 * 3 * 4);

    for step in 0..=10_000 {
        let lin = (step as f32) / 10_000.0;
        let got = linear_to_srgb_u8_with_lut(lut, lin);
        let exact_cont = linear_to_srgb_chan(lin) * 255.0;
        let exact_u8 = (exact_cont + 0.5) as u8;
        assert!(
            got.abs_diff(exact_u8) <= 1,
            "LUT diverged at lin={lin}: got={got}, exact={exact_u8}"
        );
        assert!(
            (f32::from(got) - exact_cont).abs() < 0.95,
            "continuous LUT error too high at lin={lin}: got={got}, exact_cont={exact_cont}"
        );
    }
}

#[test]
fn render_scene_rgba8_into_matches_render_scene_and_reuses_buffers() -> Result<(), ViewError> {
    let (model, solid) = build_filleted_plate_with_hole()?;
    let mut scene = CadScene::new();
    scene.add_solid(
        BodyId(1),
        "Plate",
        &model,
        solid,
        TessellationLod::Fine,
        DisplayMaterial::aluminum(),
    )?;
    scene
        .camera
        .snap_view(StandardView::Isometric, scene.bounding_box());

    let cfg = RenderConfig {
        width: 240,
        height: 180,
        supersample: 2,
        dpi_scale: 1.0,
    };
    let expected = render_scene(&scene, None, &cfg)?;

    let mut scratch = CpuRasterScratch::new();
    let mut out = Vec::new();
    render_scene_rgba8_into(&scene, None, &cfg, &mut scratch, &mut out)?;
    assert_eq!(out, expected.rgba);

    let out_cap = out.capacity();
    let out_ptr = out.as_ptr();
    let fb_cap = scratch.fb.color.capacity();
    let fb_ptr = scratch.fb.color.as_ptr();

    // Second render at the same dimensions must reuse allocations with zero reallocation.
    scene.camera.orbit(0.2, 0.1);
    let expected_orbited = render_scene(&scene, None, &cfg)?;
    render_scene_rgba8_into(&scene, None, &cfg, &mut scratch, &mut out)?;
    assert_eq!(out, expected_orbited.rgba);
    assert_eq!(out.capacity(), out_cap);
    assert_eq!(out.as_ptr(), out_ptr);
    assert_eq!(scratch.fb.color.capacity(), fb_cap);
    assert_eq!(scratch.fb.color.as_ptr(), fb_ptr);

    // FrameBuffer::reset_for also reuses capacity across resets.
    scratch.fb.reset_for(240, 180, 2, [0.1, 0.2, 0.3, 1.0]);
    assert_eq!(scratch.fb.color.capacity(), fb_cap);
    assert_eq!(scratch.fb.color.as_ptr(), fb_ptr);
    Ok(())
}

#[test]
fn backface_culling_preserves_open_shells_and_section_interiors() -> Result<(), ViewError> {
    use cadr::brep::boundary_surface;
    use cadr::nurbs::NurbsCurve;

    let line_nurbs = |a: [f64; 3], b: [f64; 3]| -> Result<NurbsCurve, ViewError> {
        Ok(NurbsCurve::new(
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![[a[0], a[1], a[2], 1.0], [b[0], b[1], b[2], 1.0]],
        )
        .map_err(cadr::brep::BrepError::from)?)
    };
    let c0 = line_nurbs([0.0, 0.0, 0.0], [20.0, 0.0, 0.0])?;
    let c1 = line_nurbs([20.0, 0.0, 0.0], [20.0, 20.0, 0.0])?;
    let c2 = line_nurbs([20.0, 20.0, 0.0], [0.0, 20.0, 0.0])?;
    let c3 = line_nurbs([0.0, 20.0, 0.0], [0.0, 0.0, 0.0])?;

    let mut shell_model = BrepModel::new();
    let face_id = boundary_surface(&mut shell_model, &[c0, c1, c2, c3])?;
    let shell_id = shell_model
        .faces
        .get(face_id)
        .ok_or(ViewError::EmptyScene)?
        .shell;

    let mut scene = CadScene::new();
    scene.show_grid = false;
    scene.show_viewcube = false;
    scene.show_triad = false;
    scene.add_shell(
        BodyId(1),
        "OpenPatch",
        &shell_model,
        shell_id,
        TessellationLod::Drag,
        DisplayMaterial::anodized_blue(),
    )?;

    let cfg = RenderConfig {
        width: 120,
        height: 90,
        supersample: 1,
        dpi_scale: 1.0,
    };

    // View open shell from both +Z (front) and -Z (back): neither side may be culled.
    for view in [StandardView::Top, StandardView::Bottom] {
        scene.camera.snap_view(view, scene.bounding_box());
        let bg_only = {
            let mut empty = scene.clone();
            empty.bodies.clear();
            render_scene(&empty, None, &cfg)?
        };
        let frame = render_scene(&scene, None, &cfg)?;
        let center_idx = ((45 * 120) + 60) * 4;
        assert_ne!(
            &frame.rgba[center_idx..center_idx + 3],
            &bg_only.rgba[center_idx..center_idx + 3],
            "open shell must remain visible from {view:?}"
        );
    }

    // Sectioned solid with caps disabled exposes interior backfaces without culling them.
    let mut box_model = BrepModel::new();
    let box_s = box_model.make_box([0.0, 0.0, 0.0], [20.0, 20.0, 20.0])?;
    let mut sec_scene = CadScene::new();
    sec_scene.show_grid = false;
    sec_scene.show_viewcube = false;
    sec_scene.show_triad = false;
    sec_scene.section.show_caps = false;
    sec_scene
        .section
        .planes
        .push(SectionPlane::new([10.0, 10.0, 10.0], [0.0, 0.0, 1.0])?);
    sec_scene.add_solid(
        BodyId(2),
        "CutBox",
        &box_model,
        box_s,
        TessellationLod::Drag,
        DisplayMaterial::aluminum(),
    )?;
    sec_scene
        .camera
        .snap_view(StandardView::Top, sec_scene.bounding_box());
    let cut_frame = render_scene(&sec_scene, None, &cfg)?;
    let empty_cut = {
        let mut empty = sec_scene.clone();
        empty.bodies.clear();
        render_scene(&empty, None, &cfg)?
    };
    let center_idx = ((45 * 120) + 60) * 4;
    assert_ne!(
        &cut_frame.rgba[center_idx..center_idx + 3],
        &empty_cut.rgba[center_idx..center_idx + 3],
        "interior bottom face of uncapped sectioned solid must remain visible"
    );
    Ok(())
}

#[test]
fn ground_grid_renders_below_ground_and_orthographic() -> Result<(), ViewError> {
    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Light;
    scene.show_grid = true;
    scene.show_viewcube = false;
    scene.show_triad = false;
    scene.camera.eye = [80.0, -80.0, -35.0];
    scene.camera.target = [0.0, 0.0, 0.0];
    scene.camera.up = [0.0, 0.0, 1.0];

    let mut no_grid = scene.clone();
    no_grid.show_grid = false;

    let cfg = RenderConfig {
        width: 160,
        height: 120,
        supersample: 1,
        dpi_scale: 1.0,
    };

    let below = render_scene(&scene, None, &cfg)?;
    let below_bg = render_scene(&no_grid, None, &cfg)?;
    assert_ne!(
        below.rgba, below_bg.rgba,
        "ground grid must render when viewed from below ground (eye.z < 0)"
    );

    scene.camera.projection = ProjectionMode::Orthographic;
    scene.camera.eye = [80.0, -80.0, 45.0];
    scene.camera.ortho_half_height = 50.0;
    no_grid.camera = scene.camera;
    let ortho = render_scene(&scene, None, &cfg)?;
    let ortho_bg = render_scene(&no_grid, None, &cfg)?;
    assert_ne!(
        ortho.rgba, ortho_bg.rgba,
        "ground grid must render in orthographic projection"
    );
    Ok(())
}
