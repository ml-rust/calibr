use calibr::view::ThemeMode;
use calibr_axp::{UiElementRect, UiTreeSnapshot, WindowGeometry};

use super::digests::state_render_digests;
use super::pointer::{composite_synthetic_pointer, ease_out_cubic};
use super::*;
use crate::state::{StudioState, WorkspaceMode, WorkspaceProfile, compute_layout};

fn has_non_black(rgba: &[u8]) -> bool {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .any(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
}

#[test]
fn persistent_studio_renderer_caches_unchanged_reuses_buffer_and_composites_pointer()
-> Result<(), String> {
    let mut state = StudioState::blank();
    state.doc_title = "bracket.calibr".to_string();
    let mut renderer = PersistentStudioRenderer::new(&state, 480, 320, 1.0)?;

    let frame0 = renderer.render_frame(&state, true, None)?.to_vec();
    assert_eq!(frame0.len(), 480 * 320 * 4);
    assert!(has_non_black(&frame0));
    let (addr0, cap0) = renderer.rgba_buffer_stats();
    let settles_after_0 = renderer.settle_count();
    let rasters_after_0 = renderer.raster_count();
    assert_eq!(settles_after_0, 1);
    assert_eq!(rasters_after_0, 1);

    // Identical state + motion + no pointer hits cached base frame cleanly.
    let frame_cached = renderer.render_frame(&state, true, None)?;
    assert_eq!(frame_cached, frame0.as_slice());
    assert_eq!(renderer.settle_count(), settles_after_0);
    assert_eq!(renderer.raster_count(), rasters_after_0);

    // Synthetic pointer + click ripple composites without re-settling or re-rasterizing DOM.
    let ptr = SyntheticPointer {
        x: 120.0,
        y: 90.0,
        click_progress: Some(0.4),
    };
    let frame_ptr = renderer.render_frame(&state, true, Some(ptr))?.to_vec();
    assert_ne!(frame_ptr, frame0);
    assert_eq!(renderer.settle_count(), settles_after_0);
    assert_eq!(renderer.raster_count(), rasters_after_0);

    // Removing pointer still returns the untouched cached base frame.
    let frame_after_ptr = renderer.render_frame(&state, true, None)?;
    assert_eq!(frame_after_ptr, frame0.as_slice());
    assert_eq!(renderer.settle_count(), settles_after_0);
    assert_eq!(renderer.raster_count(), rasters_after_0);

    // Switching `motion` from true -> false updates supersample and re-rasterizes without DOM settle.
    let frame_still = renderer.render_frame(&state, false, None)?.to_vec();
    assert_eq!(frame_still.len(), 480 * 320 * 4);
    assert_eq!(renderer.settle_count(), settles_after_0);
    assert_eq!(renderer.raster_count(), rasters_after_0 + 1);
    assert_eq!(renderer.rgba_buffer_stats(), (addr0, cap0));

    // Mutating StudioState re-settles once and produces distinct pixels with zero buffer reallocation.
    state.theme = ThemeMode::Light;
    state.doc_title = "housing.calibr".to_string();
    state.scene_revision = state.scene_revision.saturating_add(1);
    let frame_light = renderer.render_frame(&state, false, None)?.to_vec();
    assert!(has_non_black(&frame_light));
    assert_ne!(frame_light, frame_still);
    assert_eq!(renderer.settle_count(), settles_after_0 + 1);
    assert_eq!(renderer.raster_count(), rasters_after_0 + 2);
    assert_eq!(renderer.rgba_buffer_stats(), (addr0, cap0));
    Ok(())
}

#[test]
fn resolve_pointer_from_ui_tree_computes_visible_element_center() {
    let tree = UiTreeSnapshot {
        window_geometry: WindowGeometry {
            x: 100,
            y: 50,
            w: 1280,
            h: 720,
            scale: 1.0,
        },
        safe_open_center: [640, 360],
        elements: vec![
            UiElementRect {
                id: "tool.hidden".to_string(),
                role: "button".to_string(),
                enabled: false,
                visible: false,
                rect_physical: [200, 100, 40, 20],
            },
            UiElementRect {
                id: "tool.extrude".to_string(),
                role: "button".to_string(),
                enabled: true,
                visible: true,
                rect_physical: [220, 130, 60, 30],
            },
        ],
    };

    assert!(resolve_pointer_from_ui_tree(&tree, "tool.hidden", None).is_none());
    assert!(resolve_pointer_from_ui_tree(&tree, "tool.missing", None).is_none());
    assert_eq!(
        resolve_pointer_from_ui_tree(&tree, "tool.extrude", Some(0.25)),
        Some(SyntheticPointer {
            x: 150.0,
            y: 95.0,
            click_progress: Some(0.25),
        })
    );
}

#[test]
fn element_rect_physical_resolves_distinct_topbar_controls_and_scales_hidpi() -> Result<(), String>
{
    let mut state = StudioState::blank();
    let _ = state.new_document_tab();

    let renderer_1x = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
    assert_eq!(renderer_1x.physical_dimensions(), (1280, 720));
    let sw_1x = renderer_1x
        .element_rect_physical("topbar.file-menu")
        .ok_or_else(|| "missing topbar.file-menu at 1280x720@1.0".to_owned())?;
    let tab0_1x = renderer_1x
        .element_rect_physical("topbar.doc-tab.0")
        .ok_or_else(|| "missing topbar.doc-tab.0 at 1280x720@1.0".to_owned())?;
    let tab1_1x = renderer_1x
        .element_rect_physical("topbar.doc-tab.1")
        .ok_or_else(|| "missing topbar.doc-tab.1 at 1280x720@1.0".to_owned())?;
    assert!(renderer_1x.element_rect_physical("left.tree").is_none());

    let expected_1x = crate::screenshots::inspect_rendered_dom_rects(
        &state,
        1280,
        720,
        1.0,
        &["topbar.file-menu", "topbar.doc-tab.0", "topbar.doc-tab.1"],
    )
    .map_err(|err| err.to_string())?;
    let actual_sw_1x = expected_1x
        .get("topbar.file-menu")
        .ok_or_else(|| "missing inspect rect for topbar.file-menu".to_owned())?;
    for (i, (&got, &exp)) in sw_1x.iter().zip(actual_sw_1x.iter()).enumerate() {
        assert!(
            (got - exp).abs() <= 0.5,
            "element_rect_physical mismatch at index {i}: {sw_1x:?} vs {actual_sw_1x:?}"
        );
    }
    assert!(
        sw_1x[0] + sw_1x[2] <= tab0_1x[0] + 1.0,
        "expected file-menu ({sw_1x:?}) left of doc-tab.0 ({tab0_1x:?})"
    );
    assert!(
        tab0_1x[0] + tab0_1x[2] <= tab1_1x[0] + 1.0,
        "expected doc-tab.0 ({tab0_1x:?}) left of doc-tab.1 ({tab1_1x:?})"
    );

    let renderer_2x = PersistentStudioRenderer::new(&state, 1280, 720, 2.0)?;
    assert_eq!(renderer_2x.physical_dimensions(), (2560, 1440));
    let sw_2x = renderer_2x
        .element_rect_physical("topbar.file-menu")
        .ok_or_else(|| "missing topbar.file-menu at 2560x1440@2.0".to_owned())?;
    let tab0_2x = renderer_2x
        .element_rect_physical("topbar.doc-tab.0")
        .ok_or_else(|| "missing topbar.doc-tab.0 at 2560x1440@2.0".to_owned())?;
    for (i, (&got_2x, &got_1x)) in sw_2x.iter().zip(sw_1x.iter()).enumerate() {
        assert!(
            (got_2x - got_1x * 2.0).abs() <= 1.0,
            "expected 2x physical scaling at index {i}: 1x={sw_1x:?}, 2x={sw_2x:?}"
        );
    }
    assert!(
        sw_2x[0] + sw_2x[2] <= tab0_2x[0] + 2.0,
        "expected 2x file-menu ({sw_2x:?}) left of doc-tab.0 ({tab0_2x:?})"
    );
    Ok(())
}

#[test]
fn top_bar_sections_and_sketch_ribbon_do_not_clip_at_1024x768_and_2560x1440() -> Result<(), String>
{
    let mut state = StudioState::blank();
    state.doc_title = "mounting_bracket.calibr".to_string();

    for (w, h, scale, expected_phys) in [
        (1024_u32, 768_u32, 1.0_f32, (1024_u32, 768_u32)),
        (1280_u32, 720_u32, 1.0_f32, (1280_u32, 720_u32)),
        (1280_u32, 720_u32, 2.0_f32, (2560_u32, 1440_u32)),
    ] {
        let renderer = PersistentStudioRenderer::new(&state, w, h, scale)?;
        assert_eq!(renderer.physical_dimensions(), expected_phys);
        let phys_w = (w as f32) * scale;

        let file_menu = renderer
            .element_rect_physical("topbar.file-menu")
            .ok_or_else(|| format!("missing topbar.file-menu at {w}x{h}@{scale}"))?;
        let tabs = renderer
            .element_rect_physical("topbar.doc-tabs")
            .ok_or_else(|| format!("missing topbar.doc-tabs at {w}x{h}@{scale}"))?;
        let tab_new = renderer
            .element_rect_physical("topbar.doc-new")
            .ok_or_else(|| format!("missing topbar.doc-new at {w}x{h}@{scale}"))?;
        let undo = renderer
            .element_rect_physical("topbar.undo")
            .ok_or_else(|| format!("missing topbar.undo at {w}x{h}@{scale}"))?;
        let search = renderer
            .element_rect_physical("topbar.search")
            .ok_or_else(|| format!("missing topbar.search at {w}x{h}@{scale}"))?;
        let assistant = renderer
            .element_rect_physical("topbar.assistant")
            .ok_or_else(|| format!("missing topbar.assistant at {w}x{h}@{scale}"))?;
        let rail = renderer
            .element_rect_physical("rail.workspaces")
            .ok_or_else(|| format!("missing rail.workspaces at {w}x{h}@{scale}"))?;
        let rail_part = renderer
            .element_rect_physical("rail.part")
            .ok_or_else(|| format!("missing rail.part at {w}x{h}@{scale}"))?;
        let create_sketch = renderer
            .element_rect_physical("tool.create-sketch")
            .ok_or_else(|| format!("missing tool.create-sketch at {w}x{h}@{scale}"))?;

        assert!(
            file_menu[0] + file_menu[2] <= tabs[0] + 1.0,
            "{w}x{h}@{scale}: file-menu ({file_menu:?}) overlaps doc-tabs ({tabs:?})"
        );
        assert!(
            tabs[0] + tabs[2] <= undo[0] + 1.0,
            "{w}x{h}@{scale}: doc-tabs ({tabs:?}) overlaps topbar.undo ({undo:?})"
        );
        assert!(
            tab_new[0] + tab_new[2] <= undo[0] + 1.0,
            "{w}x{h}@{scale}: doc-new ({tab_new:?}) overlaps topbar.undo ({undo:?})"
        );
        assert!(
            undo[0] + undo[2] <= search[0] + 1.0,
            "{w}x{h}@{scale}: topbar.undo ({undo:?}) overlaps topbar.search ({search:?})"
        );
        assert!(
            search[0] + search[2] <= assistant[0] + 1.0,
            "{w}x{h}@{scale}: topbar.search ({search:?}) overlaps topbar.assistant ({assistant:?})"
        );
        assert!(
            assistant[0] + assistant[2] <= phys_w + 1.0,
            "{w}x{h}@{scale}: topbar.assistant ({assistant:?}) clipped right edge {phys_w}"
        );
        assert!(
            rail[0] >= 0.0 && rail[2] > 0.0 && rail_part[2] > 0.0,
            "{w}x{h}@{scale}: invalid workspace rail rects rail={rail:?} rail.part={rail_part:?}"
        );
        assert!(
            create_sketch[0] >= rail[0] + rail[2] - 1.0 && create_sketch[2] > 0.0,
            "{w}x{h}@{scale}: invalid tool.create-sketch rect {create_sketch:?}"
        );
    }

    // Contextual Sketch and Part ribbons must fit inside .central-region without right-edge
    // clipping or sliced secondary buttons at 1024x768@1.0, 1280x720@2.0 (640px 3-col central
    // region), and 2560x1440@1.0.
    let mut sketch_state = StudioState::blank();
    sketch_state.enter_sketch_session();
    sketch_state
        .sketch_start_with_offset(Some("xy"), None, None)
        .map_err(|e| e.to_string())?;
    for (w, h, scale, left_open) in [
        (1024_u32, 768_u32, 1.0_f32, false),
        (1280_u32, 720_u32, 2.0_f32, false),
        (1280_u32, 720_u32, 2.0_f32, true),
        (2560_u32, 1440_u32, 1.0_f32, true),
    ] {
        sketch_state.left_dock_open = left_open;
        let renderer = PersistentStudioRenderer::new(&sketch_state, w, h, scale)?;
        let phys_w = (w as f32) * scale;
        let inspector_left_phys = if sketch_state.has_docked_inspector() {
            let metrics = crate::state::compute_layout(&sketch_state, w, h);
            phys_w - (metrics.right_inspector_px as f32) * scale
        } else {
            phys_w
        };
        let is_3col = left_open && sketch_state.has_docked_inspector();
        let collapsed = w <= 1024 || (w <= 1599 && is_3col);
        let mut ids = vec![
            "tool.finish-sketch",
            "tool.cancel-sketch",
            "tool.line",
            "tool.rect",
            "tool.circle",
            "tool.arc",
            "tool.dimension",
            "tool.constraint",
            "tool.trim",
            "tool.offset",
        ];
        if collapsed {
            ids.push("tool.sketch-more");
        } else {
            ids.push("tool.spline");
            ids.push("tool.shapes");
            ids.push("tool.construction");
            ids.push("tool.convert");
            ids.push("tool.sketch-modify");
            ids.push("tool.region");
        }
        for id in ids {
            let rect = renderer
                .element_rect_physical(id)
                .ok_or_else(|| format!("missing {id} in sketch ribbon at {w}x{h}@{scale}"))?;
            assert!(
                rect[0] >= 0.0 && rect[0] + rect[2] <= inspector_left_phys + 1.0,
                "{w}x{h}@{scale} (left={left_open}): sketch tool '{id}' clipped right edge ({rect:?}, limit={inspector_left_phys})"
            );
        }
        if collapsed {
            let more_rect = renderer
                .element_rect_physical("tool.sketch-more")
                .ok_or_else(|| format!("missing tool.sketch-more at {w}x{h}@{scale}"))?;
            let cancel_rect = renderer
                .element_rect_physical("tool.cancel-sketch")
                .ok_or_else(|| format!("missing tool.cancel-sketch at {w}x{h}@{scale}"))?;
            assert!(
                more_rect[0] + more_rect[2] <= cancel_rect[0] + 1.0,
                "{w}x{h}@{scale} (left={left_open}): tool.sketch-more ({more_rect:?}) overlapped tool.cancel-sketch ({cancel_rect:?})"
            );
            for collapsed_id in [
                "tool.spline",
                "tool.shapes",
                "tool.construction",
                "tool.convert",
                "tool.sketch-modify",
                "tool.region",
            ] {
                assert!(
                    renderer.element_rect_physical(collapsed_id).is_none(),
                    "{w}x{h}@{scale}: secondary sketch tool '{collapsed_id}' must collapse into tool.sketch-more"
                );
            }
        } else {
            assert!(
                renderer.element_rect_physical("tool.sketch-more").is_none(),
                "{w}x{h}@{scale} (left={left_open}): tool.sketch-more must be hidden when not <= 1024px or 3-col compact"
            );
        }
    }

    // Verify Model (Part) ribbon in studio-body-left at 1280x720@2.0 (right inspector closed,
    // 960px central region) displays all Model tools expanded with tool.part-more hidden.
    let part_left_state = StudioState {
        left_dock_open: true,
        ..Default::default()
    };
    let part_left_renderer = PersistentStudioRenderer::new(&part_left_state, 1280, 720, 2.0)?;
    for id in [
        "tool.create-sketch",
        "tool.extrude",
        "tool.cut",
        "tool.revolve",
        "tool.hole",
        "tool.fillet",
        "tool.chamfer",
        "tool.shell",
        "tool.pattern",
        "tool.mirror",
        "tool.direct-edit",
        "tool.export",
    ] {
        let rect = part_left_renderer
            .element_rect_physical(id)
            .ok_or_else(|| {
                format!("missing {id} in studio-body-left Part ribbon at 1280x720@2.0")
            })?;
        assert!(
            rect[0] >= 0.0 && rect[0] + rect[2] <= 2560.0 + 1.0,
            "1280x720@2.0 (studio-body-left): Part tool '{id}' clipped right edge ({rect:?})"
        );
    }
    assert!(
        part_left_renderer
            .element_rect_physical("tool.part-more")
            .is_none(),
        "1280x720@2.0 (studio-body-left): tool.part-more must be hidden when right inspector is closed"
    );

    // Verify Model (Part) ribbon with Extrude Boss inspector open at 1280x720@2.0 (640px 3-col
    // central region) fits core tools + tool.part-more with zero sliced secondary buttons.
    let mut part_fb_state = StudioState {
        left_dock_open: true,
        ..Default::default()
    };
    part_fb_state.open_feature_builder(crate::state::FeatureBuilderKind::Extrude);
    let part_fb_renderer = PersistentStudioRenderer::new(&part_fb_state, 1280, 720, 2.0)?;
    let part_metrics = crate::state::compute_layout(&part_fb_state, 1280, 720);
    let part_central_right_phys = (2560.0_f32) - (part_metrics.right_inspector_px as f32) * 2.0;
    for id in [
        "tool.create-sketch",
        "tool.extrude",
        "tool.cut",
        "tool.revolve",
        "tool.hole",
        "tool.fillet",
        "tool.chamfer",
        "tool.shell",
        "tool.pattern",
        "tool.part-more",
    ] {
        let rect = part_fb_renderer
            .element_rect_physical(id)
            .ok_or_else(|| format!("missing {id} in Part ribbon at 1280x720@2.0"))?;
        assert!(
            rect[0] >= 0.0 && rect[0] + rect[2] <= part_central_right_phys + 1.0,
            "1280x720@2.0: Part tool '{id}' clipped right edge ({rect:?}, limit={part_central_right_phys})"
        );
    }
    for collapsed in ["tool.mirror", "tool.direct-edit", "tool.export"] {
        assert!(
            part_fb_renderer.element_rect_physical(collapsed).is_none(),
            "1280x720@2.0: secondary Part tool '{collapsed}' must collapse into tool.part-more"
        );
    }
    Ok(())
}

#[test]
fn inspector_and_toolbar_semantic_ids_resolve_physical_rects() -> Result<(), String> {
    use crate::state::FeatureBuilderKind;

    // 1. FeatureBuilder semantic IDs: feature.primary, feature.merge, feature.apply, feature.close.
    let mut fb_state = StudioState::default();
    fb_state.open_feature_builder(FeatureBuilderKind::Extrude);
    let fb_renderer = PersistentStudioRenderer::new(&fb_state, 1280, 720, 1.0)?;
    for id in [
        "feature.primary",
        "feature.merge",
        "feature.symmetric",
        "feature.apply",
        "feature.close",
    ] {
        assert!(
            fb_renderer.element_rect_physical(id).is_some(),
            "missing FeatureBuilder semantic element '{id}'"
        );
    }

    // 2. SimBrowser + single-object Sim Inspector semantic IDs + WorkspaceRail rail.sim
    // (Sim workspace omits Row 2 ToolStrip).
    use crate::state::{SimBrowserSelection, SimSetupTab};

    let mut sim_state = StudioState::default();
    sim_state.set_workspace(WorkspaceMode::Sim);
    sim_state.open_sim_setup_inspector();
    let sim_renderer = PersistentStudioRenderer::new(&sim_state, 1280, 720, 1.0)?;
    assert!(
        sim_renderer.element_rect_physical("tool.fea").is_none(),
        "Sim workspace must omit Row 2 tool.fea in v0.2 shell"
    );
    for id in [
        "rail.sim",
        "sim.browser",
        "sim.browser.study-settings",
        "sim.browser.materials.add",
        "sim.browser.supports.add",
        "sim.browser.loads.add",
        "sim.browser.mesh.more",
        "sim.browser.global-mesh",
        "sim.browser.results",
        "sim.study_kind",
        "sim.run_study",
    ] {
        assert!(
            sim_renderer.element_rect_physical(id).is_some(),
            "missing SimBrowser/StudySettings semantic element '{id}'"
        );
    }

    sim_state.sim_setup.selected_node = SimBrowserSelection::Material(0);
    let mat_renderer = PersistentStudioRenderer::new(&sim_state, 1280, 720, 1.0)?;
    for id in [
        "sim.material",
        "sim.material.e",
        "sim.material.nu",
        "sim.material.yield",
    ] {
        assert!(
            mat_renderer.element_rect_physical(id).is_some(),
            "missing Sim Material inspector semantic element '{id}'"
        );
    }

    sim_state.sim_setup.selected_node = SimBrowserSelection::Support(0);
    let sup_renderer = PersistentStudioRenderer::new(&sim_state, 1280, 720, 1.0)?;
    for id in [
        "sim.support.entity_type",
        "sim.fixed_set",
        "sim.support.kind",
    ] {
        assert!(
            sup_renderer.element_rect_physical(id).is_some(),
            "missing Sim Support inspector semantic element '{id}'"
        );
    }

    sim_state.sim_setup.selected_node = SimBrowserSelection::Load(0);
    let load_renderer = PersistentStudioRenderer::new(&sim_state, 1280, 720, 1.0)?;
    for id in [
        "sim.load_target_kind",
        "sim.load_set",
        "sim.load_kind",
        "sim.load_direction",
        "sim.force_fz",
    ] {
        assert!(
            load_renderer.element_rect_physical(id).is_some(),
            "missing Sim Load inspector semantic element '{id}'"
        );
    }

    sim_state.sim_setup.selected_node = SimBrowserSelection::GlobalMesh;
    let mesh_renderer = PersistentStudioRenderer::new(&sim_state, 1280, 720, 1.0)?;
    for id in ["sim.element_order", "sim.mesh.method", "sim.mesh.generate"] {
        assert!(
            mesh_renderer.element_rect_physical(id).is_some(),
            "missing Sim GlobalMesh inspector semantic element '{id}'"
        );
    }

    sim_state.sim_setup.active_tab = SimSetupTab::Results;
    sim_state.sim_setup.selected_node = SimBrowserSelection::Results;
    let res_renderer = PersistentStudioRenderer::new(&sim_state, 1280, 720, 1.0)?;
    for id in [
        "sim.browser",
        "sim.browser.mesh.more",
        "sim.run_study",
        "sim.plot.von_mises",
        "sim.plot.displacement",
        "sim.plot.fos",
        "sim.iso_clip",
        "sim.probe",
        "sim.return_to_setup",
    ] {
        assert!(
            res_renderer.element_rect_physical(id).is_some(),
            "missing Sim Results inspector semantic element '{id}'"
        );
    }

    // 3. Drawing toolbar tool.base-view.
    let mut draw_state = StudioState::default();
    draw_state.set_workspace(WorkspaceMode::Drawing);
    let draw_renderer = PersistentStudioRenderer::new(&draw_state, 1280, 720, 1.0)?;
    assert!(
        draw_renderer
            .element_rect_physical("tool.base-view")
            .is_some(),
        "missing Drawing toolbar semantic element 'tool.base-view'"
    );
    Ok(())
}

#[test]
fn dirty_rect_pointer_compositing_is_bit_exact_across_sequential_moves() -> Result<(), String> {
    let state = StudioState::blank();
    for scale in [1.0_f32, 2.0_f32] {
        let mut renderer = PersistentStudioRenderer::new(&state, 480, 320, scale)?;
        let (phys_w, phys_h) = renderer.physical_dimensions();
        let base = renderer.render_frame(&state, true, None)?.to_vec();
        let rasters0 = renderer.raster_count();
        let settles0 = renderer.settle_count();

        let sequence = [
            SyntheticPointer {
                x: 120.0 * scale,
                y: 90.0 * scale,
                click_progress: None,
            },
            SyntheticPointer {
                x: 2.0,
                y: 2.0,
                click_progress: Some(0.15),
            },
            SyntheticPointer {
                x: 240.0 * scale,
                y: 160.0 * scale,
                click_progress: Some(0.85),
            },
            SyntheticPointer {
                x: -100.0,
                y: -100.0,
                click_progress: None,
            },
            SyntheticPointer {
                x: (phys_w as f32) - 4.0,
                y: (phys_h as f32) - 5.0,
                click_progress: Some(0.45),
            },
        ];

        for ptr in sequence {
            let got = renderer.render_frame(&state, true, Some(ptr))?;
            let mut expected = base.clone();
            let _ = composite_synthetic_pointer(&mut expected, phys_w, phys_h, scale, ptr);
            assert_eq!(
                got,
                expected.as_slice(),
                "dirty-rect pointer compositing differed from full copy at scale={scale} ptr={ptr:?}"
            );
            assert_eq!(renderer.raster_count(), rasters0);
            assert_eq!(renderer.settle_count(), settles0);
        }
    }
    Ok(())
}

#[test]
fn click_ripple_covers_two_ring_bounds_and_fades_after_hold() -> Result<(), String> {
    let w = 200u32;
    let h = 200u32;
    let cx = 100.0_f32;
    let cy = 100.0_f32;
    let base = vec![0u8; (w * h * 4) as usize];

    let mut at_065 = base.clone();
    let rect_065 = composite_synthetic_pointer(
        &mut at_065,
        w,
        h,
        1.0,
        SyntheticPointer {
            x: cx,
            y: cy,
            click_progress: Some(0.65),
        },
    )
    .ok_or_else(|| "expected dirty rect at t=0.65".to_owned())?;
    assert!(
        rect_065[2] >= 56 && rect_065[3] >= 56,
        "dirty rect must cover full two-ring ripple bounds, got {rect_065:?}"
    );

    let mut at_015 = base.clone();
    let _ = composite_synthetic_pointer(
        &mut at_015,
        w,
        h,
        1.0,
        SyntheticPointer {
            x: cx,
            y: cy,
            click_progress: Some(0.15),
        },
    );
    // Inner press dot at (-3, -3) away from arrow body must be lit during 0.0..0.30.
    let dot_off = (97 * w as usize + 97) * 4;
    assert!(
        at_015[dot_off + 2] > 0,
        "expected press-dot pixel at t=0.15"
    );

    let mut at_055 = base.clone();
    let _ = composite_synthetic_pointer(
        &mut at_055,
        w,
        h,
        1.0,
        SyntheticPointer {
            x: cx,
            y: cy,
            click_progress: Some(0.55),
        },
    );
    // Secondary trailing ring (t2=(0.55-0.18)/0.82≈0.45, radius≈22px) and primary (radius≈26px)
    // both contribute to the left of the arrow at y=100.
    let sec_r = (4.0 + 22.0 * ease_out_cubic((0.55 - 0.18) / 0.82)).round() as usize;
    let pri_r = (4.0 + 24.0 * ease_out_cubic(0.55)).round() as usize;
    let sec_off = (100 * w as usize + (100 - sec_r)) * 4;
    let pri_off = (100 * w as usize + (100 - pri_r)) * 4;
    assert!(at_055[sec_off + 2] > 0, "expected secondary ring pixel");
    assert!(at_055[pri_off + 2] > 0, "expected primary ring pixel");

    let mut at_100 = base.clone();
    let _ = composite_synthetic_pointer(
        &mut at_100,
        w,
        h,
        1.0,
        SyntheticPointer {
            x: cx,
            y: cy,
            click_progress: Some(1.0),
        },
    );
    let mut arrow_only = base;
    let _ = composite_synthetic_pointer(
        &mut arrow_only,
        w,
        h,
        1.0,
        SyntheticPointer {
            x: cx,
            y: cy,
            click_progress: None,
        },
    );
    assert_eq!(at_100, arrow_only, "ripple must fade to zero by t=1.0");
    Ok(())
}

#[test]
fn viewport_rect_only_camera_motion_keeps_raster_count_and_preserves_dom_hud() -> Result<(), String>
{
    let mut state = StudioState::default();
    let _ = state.evaluate_and_sync_scene().map_err(|e| e.to_string())?;
    let mut renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;

    let frame0 = renderer.render_frame(&state, true, None)?.to_vec();
    let rasters0 = renderer.raster_count();
    let settles0 = renderer.settle_count();
    assert_eq!(rasters0, 1);

    let hud_fit = renderer
        .element_rect_physical("hud.fit")
        .ok_or_else(|| "missing hud.fit element rect".to_owned())?;

    // Orbit camera during motion=true: hits viewport-rect-only fast path without Blitz paint_scene.
    state.orbit_by(35.0, 20.0);
    let frame1 = renderer.render_frame(&state, true, None)?.to_vec();
    assert_eq!(renderer.raster_count(), rasters0);
    assert_eq!(renderer.settle_count(), settles0);
    assert_ne!(frame1, frame0, "3D viewport pixels should update on orbit");

    // Compare against a fresh full Blitz rasterization of the same orbited state.
    let mut ref_renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
    let ref_frame = ref_renderer.render_frame(&state, true, None)?.to_vec();
    let x0 = (hud_fit[0].ceil() as usize).saturating_add(1);
    let y0 = (hud_fit[1].ceil() as usize).saturating_add(1);
    let x1 = ((hud_fit[0] + hud_fit[2]).floor() as usize).saturating_sub(1);
    let y1 = ((hud_fit[1] + hud_fit[3]).floor() as usize).saturating_sub(1);
    assert!(x1 > x0 && y1 > y0, "invalid hud.fit interior bounds");

    let mut max_diff = 0u8;
    for y in y0..y1 {
        for x in x0..x1 {
            let off = (y * 1280 + x) * 4;
            for c in 0..3 {
                let diff = frame1[off + c].abs_diff(ref_frame[off + c]);
                max_diff = max_diff.max(diff);
            }
        }
    }
    assert!(
        max_diff <= 2,
        "floating hud.fit pixels diverged from full render by {max_diff} (> 2)"
    );

    // Settled frame (motion=false) runs full supersample=2 render as before.
    let _settled = renderer.render_frame(&state, false, None)?;
    assert_eq!(renderer.raster_count(), rasters0 + 1);
    Ok(())
}

#[test]
fn sim_setup_mesh_and_run_buttons_do_not_clip_at_1440p_2x_and_drawing_hides_3d_hud()
-> Result<(), String> {
    let mut sim_state = StudioState::default();
    sim_state.set_workspace(WorkspaceMode::Sim);
    sim_state.open_sim_setup_inspector();
    sim_state
        .sim_set_fixed_support(Some("X-min"), None)
        .map_err(|e| format!("sim_set_fixed_support failed: {e}"))?;
    sim_state
        .sim_set_load(Some([0.0, 0.0, -1000.0]), Some("X-max"), None)
        .map_err(|e| format!("sim_set_load failed: {e}"))?;
    sim_state
        .sim_generate_mesh()
        .map_err(|e| format!("sim_generate_mesh failed: {e}"))?;
    sim_state
        .run_live_fea()
        .map_err(|e| format!("run_live_fea failed: {e}"))?;
    use crate::state::{SimBrowserSelection, SimSetupTab};

    let mut sim_renderer = PersistentStudioRenderer::new(&sim_state, 2560, 1440, 2.0)?;
    let (_, sim_phys_h) = sim_renderer.physical_dimensions();
    assert!(
        sim_renderer.element_rect_physical("sim.browser").is_some(),
        "missing 'sim.browser' on Results tab at 2560x1440@2.0x"
    );
    for id in [
        "sim.browser.mesh.more",
        "sim.browser.global-mesh",
        "sim.run_study",
        "sim.plot.von_mises",
        "sim.plot.displacement",
        "sim.reactions_f",
    ] {
        let rect = sim_renderer
            .element_rect_physical(id)
            .ok_or_else(|| format!("missing '{id}' on Results tab at 2560x1440@2.0x"))?;
        assert!(
            rect[1] >= 0.0 && rect[1] + rect[3] <= (sim_phys_h as f32) - 56.0,
            "'{id}' clipped vertically at 2560x1440@2.0x (phys_h={sim_phys_h}): {rect:?}"
        );
    }
    sim_state.sim_setup.active_tab = SimSetupTab::Setup;
    sim_state.sim_setup.selected_node = SimBrowserSelection::StudySettings;
    let _ = sim_renderer.render_frame(&sim_state, false, None)?;
    for id in [
        "sim.study_kind",
        "sim.browser.mesh.more",
        "sim.browser.global-mesh",
        "sim.run_study",
    ] {
        let rect = sim_renderer
            .element_rect_physical(id)
            .ok_or_else(|| format!("missing '{id}' on Setup tab at 2560x1440@2.0x"))?;
        assert!(
            rect[1] >= 0.0 && rect[1] + rect[3] <= (sim_phys_h as f32) - 56.0,
            "'{id}' clipped vertically on Setup tab at 2560x1440@2.0x: {rect:?}"
        );
    }

    // Also verify sticky footer (`sim.run_study`), browser mesh actions, and active Results readouts stay pinned and unclipped at 1440p physical (`1280x720@2.0x`).
    sim_state.sim_setup.active_tab = SimSetupTab::Results;
    sim_state.sim_setup.selected_node = SimBrowserSelection::Results;
    let mut sim_1440p_renderer = PersistentStudioRenderer::new(&sim_state, 1280, 720, 2.0)?;
    for id in [
        "sim.browser.mesh.more",
        "sim.browser.global-mesh",
        "sim.run_study",
        "sim.plot.von_mises",
        "sim.plot.displacement",
        "sim.reactions_f",
    ] {
        let rect = sim_1440p_renderer
            .element_rect_physical(id)
            .ok_or_else(|| format!("missing '{id}' on Results tab at 1280x720@2.0x"))?;
        assert!(
            rect[1] >= 0.0 && rect[1] + rect[3] <= 1440.0 - 56.0,
            "'{id}' clipped vertically on Results tab at 1440p@2.0x: {rect:?}"
        );
    }
    sim_state.sim_setup.active_tab = SimSetupTab::Setup;
    sim_state.sim_setup.selected_node = SimBrowserSelection::StudySettings;
    let _ = sim_1440p_renderer.render_frame(&sim_state, false, None)?;
    for id in [
        "sim.study_kind",
        "sim.browser.mesh.more",
        "sim.browser.global-mesh",
        "sim.run_study",
    ] {
        let rect = sim_1440p_renderer
            .element_rect_physical(id)
            .ok_or_else(|| format!("missing '{id}' on Setup tab at 1280x720@2.0x"))?;
        assert!(
            rect[1] >= 0.0 && rect[1] + rect[3] <= 1440.0 - 56.0,
            "'{id}' clipped vertically on Setup tab at 1440p@2.0x: {rect:?}"
        );
    }
    sim_state.sim_setup.selected_node = SimBrowserSelection::GlobalMesh;
    let mesh_1440p_renderer = PersistentStudioRenderer::new(&sim_state, 1280, 720, 2.0)?;
    let mesh_gen_rect = mesh_1440p_renderer
        .element_rect_physical("sim.mesh.generate")
        .ok_or_else(|| "missing 'sim.mesh.generate' on GlobalMesh at 1280x720@2.0x".to_owned())?;
    assert!(
        mesh_gen_rect[1] >= 0.0 && mesh_gen_rect[1] + mesh_gen_rect[3] <= 1440.0 - 56.0,
        "'sim.mesh.generate' clipped vertically on GlobalMesh at 1440p@2.0x: {mesh_gen_rect:?}"
    );

    let mut draw_state = StudioState::default();
    draw_state.set_workspace(WorkspaceMode::Drawing);
    let draw_renderer = PersistentStudioRenderer::new(&draw_state, 1280, 720, 1.0)?;
    for hud_id in ["hud.shading", "hud.projection", "hud.fit", "hud.iso"] {
        assert!(
            draw_renderer.element_rect_physical(hud_id).is_none(),
            "3D HUD '{hud_id}' leaked into empty Drawing workspace"
        );
    }
    assert!(
        draw_renderer
            .element_rect_physical("drawing.empty_prompt")
            .is_some(),
        "missing 'drawing.empty_prompt' in empty Drawing workspace"
    );

    let mut datum_state = StudioState::blank();
    datum_state.enter_sketch_session();
    let datum_renderer = PersistentStudioRenderer::new(&datum_state, 1280, 720, 1.0)?;
    for sem_id in [
        "sketch.pick_plane.xy",
        "sketch.pick_plane.xz",
        "sketch.pick_plane.yz",
        "sketch.pick_plane.offset",
        "sketch.pick_plane.cancel",
        "tool.sketch-pick-prompt",
        "tool.cancel-sketch",
    ] {
        assert!(
            datum_renderer.element_rect_physical(sem_id).is_some(),
            "missing datum-plane picker element '{sem_id}'"
        );
    }
    for hidden_id in [
        "tool.finish-sketch",
        "tool.line",
        "tool.rect",
        "tool.region",
    ] {
        assert!(
            datum_renderer.element_rect_physical(hidden_id).is_none(),
            "gated sketch ribbon must hide '{hidden_id}' while pending_sketch_plane_pick is true"
        );
    }
    datum_state
        .sketch_start_with_offset(Some("xy"), None, None)
        .map_err(|e| e.to_string())?;
    let active_sketch_renderer = PersistentStudioRenderer::new(&datum_state, 1280, 720, 1.0)?;
    for active_id in [
        "tool.finish-sketch",
        "tool.cancel-sketch",
        "tool.line",
        "tool.sketch-more",
    ] {
        assert!(
            active_sketch_renderer
                .element_rect_physical(active_id)
                .is_some(),
            "expected '{active_id}' after SketchStart"
        );
    }
    assert!(
        active_sketch_renderer
            .element_rect_physical("tool.region")
            .is_none(),
        "expected 'tool.region' collapsed into tool.sketch-more at 1280x720"
    );
    Ok(())
}

#[test]
fn state_render_digests_invalidates_dom_on_sim_sketch_and_drawing_changes() -> Result<(), String> {
    use crate::state::{SimCollectorTarget, SimStudyKind};
    use calibr::sim::ElementOrder;

    let mut state = StudioState::default();
    state.evaluate_and_sync_scene().map_err(|e| e.to_string())?;
    let vp = [0, 0, 1280, 720];

    let d0 = state_render_digests(&state, vp).0;

    state.active_sim_collector = Some(SimCollectorTarget::Fixed);
    let d_collector = state_render_digests(&state, vp).0;
    assert_ne!(
        d0, d_collector,
        "active_sim_collector must invalidate dom_h"
    );

    state.pending_sketch_plane_pick = true;
    let d_pick = state_render_digests(&state, vp).0;
    assert_ne!(
        d_collector, d_pick,
        "pending_sketch_plane_pick must invalidate dom_h"
    );

    state.sketch_plane_offset_mm = 15.0;
    let d_offset = state_render_digests(&state, vp).0;
    assert_ne!(
        d_pick, d_offset,
        "sketch_plane_offset_mm must invalidate dom_h"
    );

    state.sim_setup.element_order = ElementOrder::Tet10Curved;
    let d_order = state_render_digests(&state, vp).0;
    assert_ne!(
        d_offset, d_order,
        "sim_setup.element_order must invalidate dom_h"
    );

    state.sim_setup.study_kind = SimStudyKind::Modal;
    let d_study = state_render_digests(&state, vp).0;
    assert_ne!(
        d_order, d_study,
        "sim_setup.study_kind must invalidate dom_h"
    );

    state.sim_setup.fixed_set = "X-min".to_owned();
    let d_fixed = state_render_digests(&state, vp).0;
    assert_ne!(
        d_study, d_fixed,
        "sim_setup.fixed_set must invalidate dom_h"
    );

    let _ = state
        .rebuild_drawing_sheet(false, true, true)
        .map_err(|e| e.to_string())?;
    let d_sheet = state_render_digests(&state, vp).0;
    assert_ne!(
        d_fixed, d_sheet,
        "scene.drawing_sheet must invalidate dom_h"
    );

    state.open_popover_id = Some("topbar.workspace-switcher".to_owned());
    let d_pop = state_render_digests(&state, vp).0;
    assert_ne!(d_sheet, d_pop, "open_popover_id must invalidate dom_h");
    Ok(())
}

#[test]
fn state_render_digests_invalidates_dom_on_hud_explode_tree_and_panel_states() -> Result<(), String>
{
    use crate::render_studio::RenderQualityPreset;
    use crate::state::ExplodeStepEntry;
    use crate::study::StudyMethodKind;
    use calibr::view::{HdriEnvironment, ProjectionMode, ShadingMode};
    use calibr_ergo::PostureMode;

    let mut state = StudioState::default();
    state.evaluate_and_sync_scene().map_err(|e| e.to_string())?;
    let vp = [0, 0, 1280, 720];

    let d0 = state_render_digests(&state, vp);
    assert_eq!(
        d0,
        state_render_digests(&state, vp),
        "digest must be deterministic"
    );
    let mut prev = d0.0;

    state.scene.shading = ShadingMode::Wireframe;
    let d = state_render_digests(&state, vp).0;
    assert_ne!(prev, d, "scene.shading must invalidate dom_h");
    prev = d;

    state.scene.camera.projection = ProjectionMode::Orthographic;
    let d = state_render_digests(&state, vp).0;
    assert_ne!(prev, d, "camera.projection must invalidate dom_h");
    prev = d;

    state.explode_factor = 0.45;
    let d = state_render_digests(&state, vp).0;
    assert_ne!(prev, d, "explode_factor must invalidate dom_h");
    prev = d;

    state.explode_steps.push(ExplodeStepEntry {
        id: 1,
        label: "Block".to_owned(),
        body_id: 1,
        axis: [1.0, 0.0, 0.0],
        distance_mm: 40.0,
    });
    let d = state_render_digests(&state, vp).0;
    assert_ne!(prev, d, "explode_steps must invalidate dom_h");
    prev = d;

    state.explode_selected_step = Some(1);
    let d = state_render_digests(&state, vp).0;
    assert_ne!(prev, d, "explode_selected_step must invalidate dom_h");
    prev = d;

    state.explode_draft_body_id = Some(1);
    let d = state_render_digests(&state, vp).0;
    assert_ne!(prev, d, "explode_draft_body_id must invalidate dom_h");
    prev = d;

    state.explode_draft_axis = "+Y".to_owned();
    let d = state_render_digests(&state, vp).0;
    assert_ne!(prev, d, "explode_draft_axis must invalidate dom_h");
    prev = d;

    state.explode_draft_distance_text = "75 mm".to_owned();
    let d = state_render_digests(&state, vp).0;
    assert_ne!(prev, d, "explode_draft_distance_text must invalidate dom_h");
    prev = d;

    state.collapsed_bodies.insert(1);
    let d = state_render_digests(&state, vp).0;
    assert_ne!(prev, d, "collapsed_bodies must invalidate dom_h");
    prev = d;

    state.hole_bodies.insert(1);
    let d = state_render_digests(&state, vp).0;
    assert_ne!(prev, d, "hole_bodies must invalidate dom_h");
    prev = d;

    state.render_studio.preset = RenderQualityPreset::Production;
    let d = state_render_digests(&state, vp).0;
    assert_ne!(prev, d, "render_studio must invalidate dom_h");
    prev = d;

    state.scene.hdri_env = HdriEnvironment::OvercastOutdoor;
    let d = state_render_digests(&state, vp).0;
    assert_ne!(prev, d, "scene.hdri_env must invalidate dom_h");
    prev = d;

    state.scene.camera.focal_length_mm = 85.0;
    let d = state_render_digests(&state, vp).0;
    assert_ne!(prev, d, "camera.focal_length_mm must invalidate dom_h");
    prev = d;

    state.scene.camera.f_stop = 2.8;
    let d = state_render_digests(&state, vp).0;
    assert_ne!(prev, d, "camera.f_stop must invalidate dom_h");
    prev = d;

    state.scene.camera.focus_distance_mm = 240.0;
    let d = state_render_digests(&state, vp).0;
    assert_ne!(prev, d, "camera.focus_distance_mm must invalidate dom_h");
    prev = d;

    state.design_study.method = StudyMethodKind::Nsga2;
    let d = state_render_digests(&state, vp).0;
    assert_ne!(prev, d, "design_study must invalidate dom_h");
    prev = d;

    state.ergo.posture = PostureMode::Seated;
    let d = state_render_digests(&state, vp).0;
    assert_ne!(prev, d, "ergo must invalidate dom_h");
    prev = d;

    state.recompute_ergonomics();
    let d = state_render_digests(&state, vp).0;
    assert_ne!(prev, d, "ergo.report must invalidate dom_h");
    prev = d;

    state.print_preflight.config.max_overhang_deg = 30.0;
    let d = state_render_digests(&state, vp).0;
    assert_ne!(prev, d, "print_preflight must invalidate dom_h");
    let _ = prev;
    Ok(())
}

#[test]
fn tool_setup_inspector_exposes_semantic_ids_for_all_controls() -> Result<(), String> {
    use crate::state::ToolSetupKind;

    let mut state = StudioState::default();
    state.open_tool_setup(ToolSetupKind::AddBox);
    let box_renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
    for id in [
        "tool_setup.primary",
        "tool_setup.secondary",
        "tool_setup.tertiary",
        "tool_setup.apply",
        "tool_setup.cancel",
    ] {
        assert!(
            box_renderer.element_rect_physical(id).is_some(),
            "expected '{id}' for AddBox ToolSetup"
        );
    }

    state.open_tool_setup(ToolSetupKind::LinearPattern);
    let pattern_renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
    for id in [
        "tool_setup.primary",
        "tool_setup.secondary",
        "tool_setup.axis.x",
        "tool_setup.axis.y",
        "tool_setup.axis.z",
        "tool_setup.apply",
        "tool_setup.cancel",
    ] {
        assert!(
            pattern_renderer.element_rect_physical(id).is_some(),
            "expected '{id}' for LinearPattern ToolSetup"
        );
    }

    state.open_tool_setup(ToolSetupKind::Boolean);
    let bool_renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
    for id in [
        "tool_setup.mode.union",
        "tool_setup.mode.cut",
        "tool_setup.mode.intersect",
        "tool_setup.apply",
        "tool_setup.cancel",
    ] {
        assert!(
            bool_renderer.element_rect_physical(id).is_some(),
            "expected '{id}' for Boolean ToolSetup"
        );
    }
    Ok(())
}

#[test]
fn drawing_insert_base_view_and_datum_picker_rects_are_centered_without_translate_offset()
-> Result<(), String> {
    let mut draw_state = StudioState::default();
    draw_state.set_workspace(WorkspaceMode::Drawing);
    let draw_vp = compute_layout(&draw_state, 1280, 720).viewport_rect;
    let vp_cx = draw_vp[0] as f32 + (draw_vp[2] as f32) * 0.5;
    let draw_renderer = PersistentStudioRenderer::new(&draw_state, 1280, 720, 1.0)?;
    let empty_prompt = draw_renderer
        .element_rect_physical("drawing.empty_prompt")
        .ok_or_else(|| "missing drawing.empty_prompt".to_owned())?;
    let empty_cx = empty_prompt[0] + empty_prompt[2] * 0.5;
    assert!(
        empty_prompt[0] < vp_cx && empty_prompt[0] + empty_prompt[2] > vp_cx,
        "drawing.empty_prompt {empty_prompt:?} must span viewport center x={vp_cx}"
    );
    assert!(
        (empty_cx - vp_cx).abs() < 4.0,
        "drawing.empty_prompt center {empty_cx} diverged from viewport center {vp_cx}"
    );

    let mut datum_state = StudioState::blank();
    datum_state.enter_sketch_session();
    let datum_vp = compute_layout(&datum_state, 1280, 720).viewport_rect;
    let datum_vp_cx = datum_vp[0] as f32 + (datum_vp[2] as f32) * 0.5;
    let datum_renderer = PersistentStudioRenderer::new(&datum_state, 1280, 720, 1.0)?;
    let xy_rect = datum_renderer
        .element_rect_physical("sketch.pick_plane.xy")
        .ok_or_else(|| "missing sketch.pick_plane.xy".to_owned())?;
    let cancel_rect = datum_renderer
        .element_rect_physical("sketch.pick_plane.cancel")
        .ok_or_else(|| "missing sketch.pick_plane.cancel".to_owned())?;
    assert!(
        xy_rect[0] < datum_vp_cx && cancel_rect[0] + cancel_rect[2] > datum_vp_cx,
        "datum-picker-bar buttons xy={xy_rect:?} cancel={cancel_rect:?} must span viewport center x={datum_vp_cx}"
    );
    Ok(())
}

#[test]
fn open_popover_id_syncs_workspace_switcher_and_searchable_sim_material_dropdowns()
-> Result<(), String> {
    let mut state = StudioState::default();
    let mut renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
    assert!(
        renderer.element_rect_physical("topbar.home").is_none(),
        "topbar.home file-menu option must be closed initially"
    );
    assert!(
        renderer.element_rect_physical("rail.sim").is_some()
            && renderer.element_rect_physical("rail.drawing").is_some(),
        "WorkspaceRail buttons must always be present in v0.2 shell"
    );

    state.open_popover_id = Some("topbar.file-menu".to_owned());
    let _ = renderer.render_frame(&state, false, None)?;
    let portal_rect = renderer
        .element_rect_physical("shell.overlay_portal")
        .ok_or_else(|| "missing shell.overlay_portal when popover open".to_owned())?;
    assert!(portal_rect[2] > 100.0 && portal_rect[3] > 100.0);
    let trigger_rect = renderer
        .element_rect_physical("topbar.file-menu")
        .ok_or_else(|| "missing topbar.file-menu".to_owned())?;
    let home_opt_rect = renderer
        .element_rect_physical("topbar.home")
        .ok_or_else(|| "missing topbar.home option when file menu open".to_owned())?;
    let export_opt_rect = renderer
        .element_rect_physical("topbar.file-menu.opt.4")
        .ok_or_else(|| "missing topbar.file-menu.opt.4 option when file menu open".to_owned())?;
    assert!(
        home_opt_rect[1] > trigger_rect[1] + trigger_rect[3]
            && (home_opt_rect[0] - trigger_rect[0]).abs() < 24.0,
        "topbar.home {home_opt_rect:?} should anchor below trigger {trigger_rect:?}"
    );
    assert!(
        export_opt_rect[1] > home_opt_rect[1] && export_opt_rect[1] > export_opt_rect[3],
        "expected export option {export_opt_rect:?} stacked below home {home_opt_rect:?}"
    );

    state.set_workspace(WorkspaceMode::Sim);
    assert!(
        state.open_popover_id.is_none(),
        "set_workspace must clear open_popover_id"
    );
    state.open_sim_setup_inspector();
    state.sim_setup.selected_node = crate::state::SimBrowserSelection::Material(0);
    state.material_library_modal.open = true;
    state.material_library_modal.category = "all".to_owned();
    state.material_library_modal.search.clear();
    state.material_library_modal.preview_slug = state.sim_setup.material_id.clone();
    let _ = renderer.render_frame(&state, false, None)?;
    let mat_trigger = renderer
        .element_rect_physical("sim.material")
        .ok_or_else(|| "missing sim.material trigger".to_owned())?;
    let search_rect = renderer
        .element_rect_physical("sim.material.search")
        .ok_or_else(|| "missing sim.material.search input".to_owned())?;
    let al_rect = renderer
        .element_rect_physical("sim.mat.al_6061_t6")
        .ok_or_else(|| "missing sim.mat.al_6061_t6 row".to_owned())?;
    let apply_rect = renderer
        .element_rect_physical("sim.material.apply")
        .ok_or_else(|| "missing sim.material.apply button".to_owned())?;
    assert!(
        mat_trigger[2] > 0.0
            && search_rect[2] > 0.0
            && al_rect[2] > 0.0
            && apply_rect[2] > 0.0
            && apply_rect[1] > al_rect[1],
        "material modal rects must be positive and non-clipped: trigger={mat_trigger:?} search={search_rect:?} al={al_rect:?} apply={apply_rect:?}"
    );

    state.dismiss_overlays();
    assert!(
        !state.material_library_modal.open,
        "dismiss_overlays must close material_library_modal"
    );
    let _ = renderer.render_frame(&state, false, None)?;
    assert!(
        renderer
            .element_rect_physical("sim.material.apply")
            .is_none(),
        "material modal must unmount after dismiss_overlays"
    );
    Ok(())
}

#[test]
fn status_bar_affordance_classes_hide_timeline_when_tree_open_and_topbar_shows_fea()
-> Result<(), String> {
    use crate::state::FeatureTreeRow;

    fn collect_dom_summary(renderer: &PersistentStudioRenderer) -> (bool, bool, bool, String) {
        let inner = renderer.doc.inner.borrow();
        let mut has_status_chip = false;
        let mut has_status_readout = false;
        let mut has_timeline_chip = false;
        let mut full_text = String::new();
        inner.visit(|_id, node| {
            if let Some(el) = node.element_data() {
                if let Some(cls) = el.attr(blitz_dom::local_name!("class")) {
                    for tok in cls.split_whitespace() {
                        if tok == "status-chip" {
                            has_status_chip = true;
                        } else if tok == "status-readout" {
                            has_status_readout = true;
                        } else if tok == "timeline-chip" {
                            has_timeline_chip = true;
                        }
                    }
                }
            } else if let Some(txt) = node.text_data() {
                full_text.push_str(&txt.content);
                full_text.push(' ');
            }
        });
        (
            has_status_chip,
            has_status_readout,
            has_timeline_chip,
            full_text,
        )
    }

    let mut state = StudioState {
        left_dock_open: true,
        fps_label: "1166.6 ms".to_owned(),
        last_render_ms: Some(1166.6),
        open_popover_id: None,
        ..StudioState::default()
    };
    state.features.push(FeatureTreeRow {
        id: 1,
        body_id: Some(1),
        icon: crate::components::icons::CadIcon::Extrude,
        label: "Extrude Base".to_owned(),
        suppressed: false,
        rolled_back: false,
        has_error: false,
        is_selected: false,
    });

    let mut renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
    for sem_id in [
        "topbar.file-menu",
        "rail.sim",
        "status.nav-preset",
        "status.ui-zoom",
    ] {
        assert!(
            renderer.element_rect_physical(sem_id).is_some(),
            "missing status/shell semantic id '{sem_id}'"
        );
    }
    assert!(
        renderer.element_rect_physical("status.osnap").is_none()
            && renderer.element_rect_physical("status.ortho").is_none(),
        "OSNAP/ORTHO toggles must stay hidden in 3D Part MCAD mode"
    );

    let (has_chip, has_readout, has_timeline, text) = collect_dom_summary(&renderer);
    assert!(
        !has_chip,
        "status bar must not render bordered .status-chip"
    );
    assert!(
        has_readout,
        "status bar must render borderless .status-readout spans"
    );
    assert!(
        !has_timeline,
        "redundant .timeline-chip strip must hide when left Feature Tree is open"
    );
    assert!(
        !text.contains("1166.6 ms"),
        "conflicting raw frame timer must not render in status bar"
    );
    assert!(
        !text.contains("FEA/CFD"),
        "WorkspaceRail must not advertise unimplemented CFD"
    );
    assert!(
        text.contains("Sim") && text.contains('▾'),
        "WorkspaceRail must show Sim and status pickers must include ▾ chevron"
    );

    state.active_profile = WorkspaceProfile::Drafting2d;
    let _ = renderer.render_frame(&state, false, None)?;
    assert!(
        renderer.element_rect_physical("status.osnap").is_some()
            && renderer.element_rect_physical("status.ortho").is_some(),
        "Drafting2d profile must show status.osnap and status.ortho toggles"
    );

    state.left_dock_open = false;
    let _ = renderer.render_frame(&state, false, None)?;
    let (_chip2, _readout2, has_timeline_closed, _text2) = collect_dom_summary(&renderer);
    assert!(
        !has_timeline_closed,
        "status bar must not render .timeline-chip even when left Feature Tree is collapsed"
    );
    Ok(())
}

#[test]
fn g0d4_global_control_sweep_removes_mode_chips_and_wires_virtual_primitives() -> Result<(), String>
{
    use crate::state::{BodyTreeRow, InspectorPanel, ParamRow, StudioState};

    let component_sources = [
        (
            "inspector/mod.rs",
            include_str!("../components/inspector/mod.rs"),
        ),
        (
            "inspector/panel.rs",
            include_str!("../components/inspector/panel.rs"),
        ),
        (
            "inspector/part.rs",
            include_str!("../components/inspector/part.rs"),
        ),
        (
            "inspector/sim.rs",
            include_str!("../components/inspector/sim.rs"),
        ),
        (
            "inspector/sim_sections.rs",
            include_str!("../components/inspector/sim_sections.rs"),
        ),
        (
            "inspector/assembly_drawing.rs",
            include_str!("../components/inspector/assembly_drawing.rs"),
        ),
        (
            "inspector/tool_setup.rs",
            include_str!("../components/inspector/tool_setup.rs"),
        ),
        (
            "inspector/collectors.rs",
            include_str!("../components/inspector/collectors.rs"),
        ),
        (
            "inspector/diagnostics.rs",
            include_str!("../components/inspector/diagnostics.rs"),
        ),
        ("viewport.rs", include_str!("../components/viewport.rs")),
        (
            "design_study_panel.rs",
            include_str!("../components/design_study_panel.rs"),
        ),
        ("ergo_panel.rs", include_str!("../components/ergo_panel.rs")),
        (
            "render_studio_panel.rs",
            include_str!("../components/render_studio_panel.rs"),
        ),
        ("assistant.rs", include_str!("../components/assistant.rs")),
        (
            "sidebar/mod.rs",
            include_str!("../components/sidebar/mod.rs"),
        ),
        (
            "sidebar/sketch_browser.rs",
            include_str!("../components/sidebar/sketch_browser.rs"),
        ),
        (
            "sidebar/model_browser.rs",
            include_str!("../components/sidebar/model_browser.rs"),
        ),
        (
            "sidebar/workbench_browsers.rs",
            include_str!("../components/sidebar/workbench_browsers.rs"),
        ),
        (
            "sim_browser.rs",
            include_str!("../components/sim_browser.rs"),
        ),
        (
            "workspace_rail.rs",
            include_str!("../components/workspace_rail.rs"),
        ),
    ];
    for (name, src) in component_sources {
        assert!(
            !src.contains("mode-chip"),
            "{name} must not contain legacy .mode-chip controls"
        );
    }

    fn dom_has_classes(renderer: &PersistentStudioRenderer) -> (bool, bool, bool, bool, bool) {
        let inner = renderer.doc.inner.borrow();
        let mut has_mode_chip = false;
        let mut has_vtree = false;
        let mut has_vgrid = false;
        let mut has_slider = false;
        let mut has_popover = false;
        inner.visit(|_id, node| {
            if let Some(el) = node.element_data()
                && let Some(cls) = el.attr(blitz_dom::local_name!("class"))
            {
                for tok in cls.split_whitespace() {
                    match tok {
                        "mode-chip" => has_mode_chip = true,
                        "virtual-tree" => has_vtree = true,
                        "virtual-grid" => has_vgrid = true,
                        "numeric-slider" => has_slider = true,
                        "popover-select-trigger" => has_popover = true,
                        _ => {}
                    }
                }
            }
        });
        (has_mode_chip, has_vtree, has_vgrid, has_slider, has_popover)
    }

    let mut state = StudioState {
        left_dock_open: true,
        inspector: InspectorPanel::ExplodedView,
        ..StudioState::default()
    };
    state.bodies.push(BodyTreeRow {
        id: 1,
        label: "Bracket".to_owned(),
        visible: true,
        is_open_surface: false,
        color_hex: [180, 190, 200],
    });
    state.params.push(ParamRow {
        name: "width".to_owned(),
        expr: "40.0 mm".to_owned(),
        value: "40.0 mm".to_owned(),
        error: None,
    });

    let mut renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
    let (has_mode_chip, has_vtree, has_vgrid, has_slider, has_popover) = dom_has_classes(&renderer);
    assert!(!has_mode_chip, "rendered DOM must not contain .mode-chip");
    assert!(has_vtree, "sidebar Bodies must render VirtualTree");
    assert!(has_vgrid, "sidebar Parameters must render VirtualDataGrid");
    assert!(has_slider, "ExplodedView must render NumericSlider");
    assert!(
        has_popover,
        "HUD/StatusBar/ExplodedView must render PopoverSelect"
    );
    for sem_id in [
        "hud.shading",
        "status.nav-preset",
        "status.ui-zoom",
        "sidebar.bodies.tree",
        "sidebar.params.grid",
        "explode.factor",
        "explode.part",
        "explode.distance",
    ] {
        assert!(
            renderer.element_rect_physical(sem_id).is_some(),
            "missing semantic id '{sem_id}'"
        );
    }

    for panel in [
        InspectorPanel::DesignStudy,
        InspectorPanel::Ergonomics,
        InspectorPanel::PrintPreflight,
        InspectorPanel::RenderStudio,
        InspectorPanel::CamSetup,
        InspectorPanel::MotionSetup,
    ] {
        state.inspector = panel;
        let _ = renderer.render_frame(&state, false, None)?;
        let (mc, _, _, _, _) = dom_has_classes(&renderer);
        assert!(!mc, "inspector panel must not render .mode-chip");
    }

    state.design_table_modal.open = true;
    let _ = renderer.render_frame(&state, false, None)?;
    let (mc_dt, _, vgrid_dt, _, _) = dom_has_classes(&renderer);
    assert!(!mc_dt, "design_table modal must not render .mode-chip");
    assert!(vgrid_dt, "design_table modal must render VirtualDataGrid");
    assert!(
        renderer
            .element_rect_physical("design_table.modal")
            .is_some(),
        "missing semantic id 'design_table.modal'"
    );
    assert!(
        renderer
            .element_rect_physical("design_table.grid")
            .is_some(),
        "missing semantic id 'design_table.grid'"
    );
    state.dismiss_overlays();
    assert!(
        !state.design_table_modal.open,
        "dismiss_overlays must close design_table_modal"
    );
    Ok(())
}

#[test]
fn sim_setup_multi_item_ui_digest_patch_and_equilibrium_coverage() -> Result<(), String> {
    use crate::state::{SimMeshControlItem, SimTargetRegion, WorkspaceMode};
    use calibr_axp::StudioAction;

    fn collect_sim_dom_text_and_mode_chip(renderer: &PersistentStudioRenderer) -> (bool, String) {
        let inner = renderer.doc.inner.borrow();
        let mut has_mode_chip = false;
        let mut text = String::new();
        inner.visit(|_id, node| {
            if let Some(el) = node.element_data() {
                if let Some(cls) = el.attr(blitz_dom::local_name!("class"))
                    && cls.split_whitespace().any(|t| t == "mode-chip")
                {
                    has_mode_chip = true;
                }
            } else if let Some(t) = node.text_data() {
                text.push_str(&t.content);
                text.push(' ');
            }
        });
        (has_mode_chip, text)
    }

    let mut state = StudioState::default();
    state.set_workspace(WorkspaceMode::Sim);
    state.open_sim_setup_inspector();
    let vp = compute_layout(&state, 1600, 1200).viewport_rect;
    let mut prev_dom_h = state_render_digests(&state, vp).0;

    let add_support_fixed: StudioAction = serde_json::from_value(serde_json::json!({
        "action": "sim_add_support",
        "kind": "fixed",
        "face_set": "X-min"
    }))
    .map_err(|e| format!("parse SimAddSupport fixed: {e}"))?;
    let res_sup_0 = state
        .dispatch_human_action(&add_support_fixed)
        .map_err(|e| format!("SimAddSupport fixed error: {e}"))?;
    assert!(
        res_sup_0.ok,
        "SimAddSupport fixed failed: {}",
        res_sup_0.summary
    );
    let add_support_empty: StudioAction = serde_json::from_value(serde_json::json!({
        "action": "sim_add_support",
        "kind": "roller"
    }))
    .map_err(|e| format!("parse SimAddSupport roller: {e}"))?;
    let res_sup_1 = state
        .dispatch_human_action(&add_support_empty)
        .map_err(|e| format!("SimAddSupport roller error: {e}"))?;
    assert!(
        res_sup_1.ok,
        "SimAddSupport roller failed: {}",
        res_sup_1.summary
    );
    assert_eq!(state.sim_setup.supports.len(), 2);
    let dom_h = state_render_digests(&state, vp).0;
    assert_ne!(prev_dom_h, dom_h, "adding support must invalidate dom_h");
    prev_dom_h = dom_h;

    let add_load_force: StudioAction = serde_json::from_value(serde_json::json!({
        "action": "sim_add_load",
        "kind": "distributed_force",
        "face_set": "Z-max",
        "force_n": [0.0, 0.0, -500.0]
    }))
    .map_err(|e| format!("parse SimAddLoad force: {e}"))?;
    let res_load_0 = state
        .dispatch_human_action(&add_load_force)
        .map_err(|e| format!("SimAddLoad force error: {e}"))?;
    assert!(
        res_load_0.ok,
        "SimAddLoad force failed: {}",
        res_load_0.summary
    );
    let add_load_empty: StudioAction = serde_json::from_value(serde_json::json!({
        "action": "sim_add_load",
        "kind": "pressure",
        "pressure_mpa": 2.5
    }))
    .map_err(|e| format!("parse SimAddLoad pressure: {e}"))?;
    let res_load_1 = state
        .dispatch_human_action(&add_load_empty)
        .map_err(|e| format!("SimAddLoad pressure error: {e}"))?;
    assert!(
        res_load_1.ok,
        "SimAddLoad pressure failed: {}",
        res_load_1.summary
    );
    assert_eq!(state.sim_setup.loads.len(), 2);
    let dom_h = state_render_digests(&state, vp).0;
    assert_ne!(prev_dom_h, dom_h, "adding load must invalidate dom_h");
    prev_dom_h = dom_h;

    state.sim_setup.active_support_idx = 0;
    let dom_h = state_render_digests(&state, vp).0;
    assert_ne!(
        prev_dom_h, dom_h,
        "active_support_idx change must invalidate dom_h"
    );
    prev_dom_h = dom_h;

    state.sim_setup.active_load_idx = 0;
    let dom_h = state_render_digests(&state, vp).0;
    assert_ne!(
        prev_dom_h, dom_h,
        "active_load_idx change must invalidate dom_h"
    );
    prev_dom_h = dom_h;

    state.sim_setup.mesh_controls.push(SimMeshControlItem {
        id: 7,
        name: "Control 1".to_owned(),
        enabled: true,
        target: SimTargetRegion::CircularPatch {
            face: "Z-max".to_owned(),
            center_mm: [10.0, 0.0, 5.0],
            diameter_mm: 10.0,
        },
        target_edge_mm: 2.0,
        growth_rate: 1.35,
        radius_mm: None,
    });
    let dom_h = state_render_digests(&state, vp).0;
    assert_ne!(
        prev_dom_h, dom_h,
        "mesh_controls change must invalidate dom_h"
    );
    prev_dom_h = dom_h;

    state.sim_setup.total_applied_load_n = Some([0.0, 0.0, -500.0]);
    state.sim_setup.total_reaction_n = Some([0.0, 0.0, 500.0]);
    state.sim_setup.reaction_balance_residual_n = Some(1.0e-5);
    state.sim_setup.net_applied_moment_nm = Some([0.0, 12.5, 0.0]);
    state.sim_setup.net_reaction_moment_nm = Some([0.0, -12.5, 0.0]);
    state.sim_setup.moment_balance_residual_n_m = Some(2.0e-6);
    let dom_h = state_render_digests(&state, vp).0;
    assert_ne!(
        prev_dom_h, dom_h,
        "equilibrium moment readout change must invalidate dom_h"
    );

    state.sim_setup.selected_node = crate::state::SimBrowserSelection::Load(0);
    let renderer_load = PersistentStudioRenderer::new(&state, 1600, 1200, 1.0)?;
    for sem_id in [
        "sim.browser",
        "sim.browser.study-settings",
        "sim.browser.materials",
        "sim.browser.materials.add",
        "sim.browser.material.0",
        "sim.browser.supports",
        "sim.browser.supports.add",
        "sim.browser.support.0",
        "sim.browser.support.1",
        "sim.browser.loads",
        "sim.browser.loads.add",
        "sim.browser.load.0",
        "sim.browser.load.1",
        "sim.browser.mesh",
        "sim.browser.mesh.add",
        "sim.browser.mesh.more",
        "sim.browser.global-mesh",
        "sim.browser.mesh_control.0",
        "sim.browser.results",
        "sim.load_kind",
        "sim.load_target_kind",
        "sim.load_set",
        "sim.load_direction",
        "sim.force_fz",
        "sim.run_study",
    ] {
        assert!(
            renderer_load.element_rect_physical(sem_id).is_some(),
            "missing SimBrowser/Load semantic id '{sem_id}'"
        );
    }
    assert!(
        renderer_load
            .element_rect_physical("sim.support.kind")
            .is_none(),
        "inactive support inspector must remain hidden while Load(0) is selected"
    );
    assert!(
        renderer_load
            .element_rect_physical("sim.fixed_set")
            .is_none(),
        "inactive support collector must remain hidden while Load(0) is selected"
    );

    let sel_sup_0: StudioAction = serde_json::from_value(serde_json::json!({
        "action": "sim_select_support",
        "index": 0
    }))
    .map_err(|e| format!("parse SimSelectSupport: {e}"))?;
    let res_sel_sup = state
        .dispatch_human_action(&sel_sup_0)
        .map_err(|e| format!("SimSelectSupport error: {e}"))?;
    assert!(res_sel_sup.ok);
    state.sim_setup.selected_node = crate::state::SimBrowserSelection::Support(0);
    let renderer_sup = PersistentStudioRenderer::new(&state, 1600, 1200, 1.0)?;
    assert!(
        renderer_sup
            .element_rect_physical("sim.support.kind")
            .is_some()
            && renderer_sup
                .element_rect_physical("sim.fixed_set")
                .is_some(),
        "selecting Support(0) must render support form and collector"
    );
    assert!(
        renderer_sup
            .element_rect_physical("sim.load_kind")
            .is_none()
            && renderer_sup.element_rect_physical("sim.load_set").is_none(),
        "selecting Support(0) must hide inactive load form"
    );

    let (has_mc_setup, _) = collect_sim_dom_text_and_mode_chip(&renderer_sup);
    assert!(
        !has_mc_setup,
        "SimSetup Setup tab must not render .mode-chip"
    );

    state.sim_setup.selected_node = crate::state::SimBrowserSelection::GlobalMesh;
    let renderer_mesh = PersistentStudioRenderer::new(&state, 1600, 1200, 1.0)?;
    for sem_id in ["sim.mesh_controls.count", "sim.mesh.generate"] {
        assert!(
            renderer_mesh.element_rect_physical(sem_id).is_some(),
            "missing GlobalMesh semantic id '{sem_id}'"
        );
    }

    let mut renderer = renderer_sup;
    state.sim_setup.active_tab = crate::state::SimSetupTab::Results;
    state.sim_setup.selected_node = crate::state::SimBrowserSelection::Results;
    let dom_h = state_render_digests(&state, vp).0;
    assert_ne!(
        prev_dom_h, dom_h,
        "SimSetup active_tab switch must invalidate dom_h"
    );
    let _ = renderer.render_frame(&state, false, None)?;
    for sem_id in [
        "sim.browser",
        "sim.browser.mesh.more",
        "sim.run_study",
        "sim.plot.von_mises",
        "sim.plot.displacement",
        "sim.plot.fos",
        "sim.iso_clip",
        "sim.probe",
        "sim.reactions_f",
        "sim.return_to_setup",
    ] {
        assert!(
            renderer.element_rect_physical(sem_id).is_some(),
            "missing SimSetup Results-tab semantic id '{sem_id}'"
        );
    }

    let (has_mc_results, text_results) = collect_sim_dom_text_and_mode_chip(&renderer);
    assert!(
        !has_mc_results,
        "SimSetup Results tab must not render .mode-chip"
    );
    assert!(
        text_results.contains("ΣM (N·m)") && text_results.contains("||ΣM_app+ΣM_react||"),
        "SimSetup inspector must display moment equilibrium readouts; got: {text_results}"
    );

    state.sim_setup.active_tab = crate::state::SimSetupTab::Setup;
    state.sim_setup.selected_node = crate::state::SimBrowserSelection::Load(0);
    let sel_load_0: StudioAction = serde_json::from_value(serde_json::json!({
        "action": "sim_select_load",
        "index": 0
    }))
    .map_err(|e| format!("parse SimSelectLoad: {e}"))?;
    let res_sel_ld = state
        .dispatch_human_action(&sel_load_0)
        .map_err(|e| format!("SimSelectLoad error: {e}"))?;
    assert!(res_sel_ld.ok);
    state.sim_setup.loads[0].target = SimTargetRegion::CircularPatch {
        face: "Z-max".to_owned(),
        center_mm: [12.0, 4.0, 10.0],
        diameter_mm: 10.0,
    };
    state.sim_setup.reconcile_legacy_sync();
    let _ = renderer.render_frame(&state, false, None)?;
    let (has_mc_patch, text_patch) = collect_sim_dom_text_and_mode_chip(&renderer);
    assert!(
        !has_mc_patch,
        "CircularPatch editor must not render .mode-chip"
    );
    assert!(
        text_patch.contains("Patch ØD") && text_patch.contains("Center X"),
        "CircularPatch mode must render Patch ØD and Center X inputs; got: {text_patch}"
    );
    assert!(
        renderer.element_rect_physical("sim.load_set").is_some(),
        "sim.load_set collector must remain visible for CircularPatch host face"
    );
    Ok(())
}

#[test]
fn sim_setup_collapsible_layer_tree_and_per_body_materials() -> Result<(), String> {
    use crate::state::SimBodyMaterial;
    use calibr::model::{BodyId, CstDocument};
    use calibr_axp::StudioAction;

    fn collect_dom_text(renderer: &PersistentStudioRenderer) -> String {
        let inner = renderer.doc.inner.borrow();
        let mut text = String::new();
        inner.visit(|_id, node| {
            if let Some(t) = node.text_data() {
                text.push_str(&t.content);
                text.push(' ');
            }
        });
        text
    }

    // 1. Single-body study renders `Materials (1)` in SimBrowser and material props when Material(0) is selected.
    let mut single_state = StudioState::default();
    single_state.set_workspace(WorkspaceMode::Sim);
    single_state.open_sim_setup_inspector();
    let renderer = PersistentStudioRenderer::new(&single_state, 1600, 1200, 1.0)?;
    for sem_id in [
        "sim.browser",
        "sim.browser.materials",
        "sim.browser.materials.add",
        "sim.browser.material.0",
    ] {
        assert!(
            renderer.element_rect_physical(sem_id).is_some(),
            "single-body SimBrowser must render id '{sem_id}'"
        );
    }
    let text_single = collect_dom_text(&renderer);
    assert!(
        text_single.contains("Materials (1)"),
        "single-body header must read Materials (1); got: {text_single}"
    );
    assert!(
        renderer.element_rect_physical("sim.material").is_none()
            && !text_single.contains("2700 kg/m³"),
        "StudySettings selection must hide material inspector picker and telemetry until Material(0) is selected"
    );

    single_state.sim_setup.selected_node = crate::state::SimBrowserSelection::Material(0);
    let mat_renderer = PersistentStudioRenderer::new(&single_state, 1600, 1200, 1.0)?;
    for sem_id in [
        "sim.material",
        "sim.material.e",
        "sim.material.nu",
        "sim.material.yield",
    ] {
        assert!(
            mat_renderer.element_rect_physical(sem_id).is_some(),
            "selecting Material(0) must render '{sem_id}' in Sim inspector"
        );
    }
    let text_expanded = collect_dom_text(&mat_renderer);
    let expected_density = format!("{:.0} kg/m³", single_state.sim_setup.density_kg_m3);
    assert!(
        text_expanded.contains(&expected_density) && text_expanded.contains("Young's Modulus (E)"),
        "Material(0) inspector must show E and density telemetry ({expected_density}); got: {text_expanded}"
    );

    let vp = compute_layout(&single_state, 1600, 1200).viewport_rect;
    let h_before_expand = state_render_digests(&single_state, vp).0;
    single_state.sim_setup.expanded_material_body = Some(BodyId(1));
    let h_after_expand = state_render_digests(&single_state, vp).0;
    assert_ne!(
        h_before_expand, h_after_expand,
        "expanded_material_body must invalidate dom_h"
    );
    single_state.sim_setup.materials_section_open = false;
    let h_after_collapse = state_render_digests(&single_state, vp).0;
    assert_ne!(
        h_after_expand, h_after_collapse,
        "materials_section_open toggle must invalidate dom_h"
    );

    // 2. Multi-body study renders one material row per solid body in SimBrowser and targets Body 2 via modal.
    let two_body_src = concat!(
        "calibr 1\nunits mm\nlifecycle in_work\n",
        "body 1 \"Bracket\"\n",
        "feature 1 sketch \"Sk1\" {\n    plane = xy\n    width = 20 mm\n    height = 20 mm\n}\n",
        "feature 2 extrude \"Pad1\" body=1 deps=1 {\n",
        "    plane = xy\n    width = 20 mm\n    height = 20 mm\n    distance = 10 mm\n",
        "}\n",
        "body 2 \"Connector\"\n",
        "feature 3 sketch \"Sk2\" {\n    plane = xy\n    width = 20 mm\n    height = 20 mm\n}\n",
        "feature 4 extrude \"Pad2\" body=2 deps=3 {\n",
        "    plane = xy\n    width = 20 mm\n    height = 20 mm\n    distance = 10 mm\n",
        "}\n",
    );
    let mut multi_state = StudioState::default();
    multi_state.history.doc = CstDocument::parse(two_body_src).map_err(|e| e.to_string())?;
    multi_state.active_config_id = None;
    let _ = multi_state
        .evaluate_and_sync_scene()
        .map_err(|e| e.to_string())?;
    multi_state.set_workspace(WorkspaceMode::Sim);
    multi_state.open_sim_setup_inspector();
    multi_state.sim_setup.selected_node = crate::state::SimBrowserSelection::Material(1);
    let mut multi_renderer = PersistentStudioRenderer::new(&multi_state, 1600, 1200, 1.0)?;
    for sem_id in [
        "sim.browser.material.0",
        "sim.browser.material.1",
        "sim.material",
    ] {
        assert!(
            multi_renderer.element_rect_physical(sem_id).is_some(),
            "two-body SimBrowser/inspector must render '{sem_id}'"
        );
    }
    let text_two = collect_dom_text(&multi_renderer);
    assert!(
        text_two.contains("Materials (2)")
            && text_two.contains("Bracket")
            && text_two.contains("Connector"),
        "two-body Materials tree must display both body names; got: {text_two}"
    );

    let vp2 = compute_layout(&multi_state, 1600, 1200).viewport_rect;
    let h_modal_0 = state_render_digests(&multi_state, vp2).0;
    multi_state.sim_setup.material_modal_target_body = Some(BodyId(2));
    multi_state.material_library_modal.open = true;
    multi_state.material_library_modal.preview_slug = "abs_fdm".to_owned();
    let h_modal_1 = state_render_digests(&multi_state, vp2).0;
    assert_ne!(
        h_modal_0, h_modal_1,
        "material_modal_target_body change must invalidate dom_h"
    );
    let _ = multi_renderer.render_frame(&multi_state, false, None)?;
    let modal_text = collect_dom_text(&multi_renderer);
    assert!(
        modal_text.contains("Material Library — Connector"),
        "Material Library modal header must show target body name; got: {modal_text}"
    );

    let apply_abs = StudioAction::SimApplyMaterial {
        slug: "abs_fdm".to_owned(),
    };
    let res_abs = multi_state
        .dispatch_human_action(&apply_abs)
        .map_err(|e| format!("SimApplyMaterial error: {e}"))?;
    assert!(res_abs.ok);
    assert_eq!(multi_state.sim_setup.material_id, "al_6061_t6");
    assert_eq!(
        multi_state
            .sim_setup
            .effective_material_for_body(BodyId(2))
            .material_id,
        "abs_fdm"
    );
    let h_after_body_mat = state_render_digests(&multi_state, vp2).0;
    assert_ne!(h_modal_1, h_after_body_mat);

    // Verify direct body_materials mutation also invalidates dom_h.
    let h_before_mut = state_render_digests(&multi_state, vp2).0;
    if let Some(steel) = SimBodyMaterial::from_slug("steel_1045") {
        multi_state
            .sim_setup
            .body_materials
            .insert(BodyId(2), steel);
    }
    assert_ne!(
        h_before_mut,
        state_render_digests(&multi_state, vp2).0,
        "body_materials map edit must invalidate dom_h"
    );
    Ok(())
}

#[test]
fn sketch_ui_state_invalidates_dom_h_and_dim_edit_blur_preserves_cancel_and_driven()
-> Result<(), String> {
    use blitz_dom::Document as _;
    use blitz_traits::events::{
        BlitzKeyEvent, BlitzPointerEvent, BlitzPointerId, KeyState, MouseEventButton,
        MouseEventButtons, Point, PointerCoords, PointerDetails, UiEvent,
    };
    use calibr::sketch::{PointHandle, Sketch2d, SketchConstraint, SketchPlane};
    use calibr::view::{ProjectionMode, StandardView};
    use dioxus_native::prelude::dioxus_html::input_data::keyboard_types::{
        Code, Key, Location, Modifiers, NamedKey,
    };

    let collect_text_by_id = |renderer: &PersistentStudioRenderer, id: &str| -> String {
        let inner = renderer.doc.inner.borrow();
        let Some(root_id) = inner.get_element_by_id(id) else {
            return String::new();
        };
        let mut text = String::new();
        let mut stack = vec![root_id];
        while let Some(nid) = stack.pop() {
            if let Some(node) = inner.get_node(nid) {
                if let Some(t) = node.text_data() {
                    text.push_str(&t.content);
                }
                for &child in node.children.iter().rev() {
                    stack.push(child);
                }
            }
        }
        text
    };

    let make_pointer = |x: f32, y: f32, buttons: MouseEventButtons| BlitzPointerEvent {
        id: BlitzPointerId::mouse(),
        is_primary: true,
        coords: PointerCoords {
            page_x: x,
            page_y: y,
            screen_x: x,
            screen_y: y,
            client_x: x,
            client_y: y,
        },
        button: MouseEventButton::Main,
        buttons,
        mods: Modifiers::empty(),
        details: PointerDetails::default(),
        element: Point { x, y },
        active_pointers: Default::default(),
    };

    let click_id = |renderer: &mut PersistentStudioRenderer, id: &str| -> Result<(), String> {
        let rect = renderer
            .element_rect_logical(id)
            .ok_or_else(|| format!("missing element '{id}'"))?;
        let cx = rect[0] + rect[2] * 0.5;
        let cy = rect[1] + rect[3] * 0.5;
        renderer
            .doc
            .handle_ui_event(UiEvent::PointerDown(make_pointer(
                cx,
                cy,
                MouseEventButtons::Primary,
            )));
        renderer
            .doc
            .handle_ui_event(UiEvent::PointerUp(make_pointer(
                cx,
                cy,
                MouseEventButtons::None,
            )));
        let _ = renderer.doc.poll(None);
        renderer.doc.resolve_and_settle(0.0, None);
        Ok(())
    };

    let mut state = StudioState::blank();
    state.set_workspace(WorkspaceMode::Sketch);
    state.scene.camera.projection = ProjectionMode::Orthographic;
    state.snap_view(StandardView::Top);
    let mut sk = Sketch2d::new(SketchPlane::xy());
    let p0 = sk
        .add_point([0.0, 0.0], true, false)
        .map_err(|e| e.to_string())?;
    let p1 = sk
        .add_point([10.0, 0.0], false, false)
        .map_err(|e| e.to_string())?;
    let seg = sk
        .add_line([0.0, 0.0], [10.0, 0.0], false, false)
        .map_err(|e| e.to_string())?;
    let dim_cid = sk
        .add_constraint(SketchConstraint::HorizontalDistance(
            PointHandle::Point(p0),
            PointHandle::Point(p1),
            10.0,
        ))
        .map_err(|e| e.to_string())?;
    let glyph_cid = sk
        .add_constraint(SketchConstraint::Horizontal(seg))
        .map_err(|e| e.to_string())?;
    state.active_sketch = Some((sk, Default::default()));
    state.pending_sketch_plane_pick = false;
    state.bump_sketch_revision();

    let vp = compute_layout(&state, 1280, 800).viewport_rect;
    let mut prev_dom_h = state_render_digests(&state, vp).0;

    state.sketch_construction_mode = true;
    let dom_h = state_render_digests(&state, vp).0;
    assert_ne!(
        prev_dom_h, dom_h,
        "sketch_construction_mode must invalidate dom_h"
    );
    prev_dom_h = dom_h;

    state.hovered_sketch_constraint = Some(glyph_cid);
    let dom_h = state_render_digests(&state, vp).0;
    assert_ne!(
        prev_dom_h, dom_h,
        "hovered_sketch_constraint must invalidate dom_h"
    );
    prev_dom_h = dom_h;

    state.selected_sketch_constraint = Some(glyph_cid);
    let dom_h = state_render_digests(&state, vp).0;
    assert_ne!(
        prev_dom_h, dom_h,
        "selected_sketch_constraint must invalidate dom_h"
    );
    prev_dom_h = dom_h;

    assert!(state.open_sketch_dim_edit(dim_cid, [240.0, 200.0]));
    let dom_h = state_render_digests(&state, vp).0;
    assert_ne!(
        prev_dom_h, dom_h,
        "opening sketch_dim_edit must invalidate dom_h"
    );
    prev_dom_h = dom_h;

    if let Some(ref mut edit) = state.sketch_dim_edit {
        edit.expr_text = "25.0".to_owned();
    }
    let dom_h = state_render_digests(&state, vp).0;
    assert_ne!(
        prev_dom_h, dom_h,
        "sketch_dim_edit.expr_text change must invalidate dom_h"
    );
    prev_dom_h = dom_h;

    if let Some(ref mut edit) = state.sketch_dim_edit {
        edit.driven = true;
    }
    let dom_h = state_render_digests(&state, vp).0;
    assert_ne!(
        prev_dom_h, dom_h,
        "sketch_dim_edit.driven change must invalidate dom_h"
    );
    prev_dom_h = dom_h;

    if let Some(ref mut edit) = state.sketch_dim_edit {
        edit.error = Some("bad expr".to_owned());
    }
    let dom_h = state_render_digests(&state, vp).0;
    assert_ne!(
        prev_dom_h, dom_h,
        "sketch_dim_edit.error change must invalidate dom_h"
    );

    // Verify #sketch.constraint_pill renders when a constraint is selected and dim_edit is closed.
    state.sketch_dim_edit = None;
    let pill_renderer = PersistentStudioRenderer::new(&state, 1280, 800, 1.0)?;
    assert!(
        pill_renderer
            .element_rect_physical("sketch.constraint_pill")
            .is_some()
    );

    // Reset edit to driving "10.00" and verify DOM popover blur/Driven/Cancel behavior.
    assert!(state.open_sketch_dim_edit(dim_cid, [240.0, 200.0]));
    let mut renderer = PersistentStudioRenderer::new(&state, 1280, 800, 1.0)?;
    assert!(
        renderer
            .element_rect_physical("sketch.dim_edit.popover")
            .is_some()
    );
    assert_eq!(
        collect_text_by_id(&renderer, "sketch.dim_edit.driven"),
        "Driving"
    );

    // Focus input, type a draft value ("42"), then click Driven:
    // blur MUST NOT prematurely commit "42" or close the popover, and Driven must persist.
    click_id(&mut renderer, "sketch.dim_edit").map_err(|e| format!("initial focus click: {e}"))?;
    for ch in ["4", "2"] {
        renderer
            .doc
            .handle_ui_event(UiEvent::KeyDown(BlitzKeyEvent {
                key: Key::Character(ch.into()),
                code: Code::Digit4,
                modifiers: Modifiers::empty(),
                location: Location::Standard,
                is_auto_repeating: false,
                is_composing: false,
                state: KeyState::Pressed,
                text: Some(ch.into()),
            }));
    }
    let _ = renderer.doc.poll(None);
    renderer.doc.resolve_and_settle(0.0, None);

    click_id(&mut renderer, "sketch.dim_edit.driven").map_err(|e| format!("driven click: {e}"))?;
    assert!(
        renderer
            .element_rect_physical("sketch.dim_edit.popover")
            .is_some(),
        "clicking Driven must blur input without closing #sketch.dim_edit.popover"
    );
    assert_eq!(
        collect_text_by_id(&renderer, "sketch.dim_edit.driven"),
        "Driven",
        "Driven toggle must persist in DOM"
    );

    // Clicking Cancel closes popover cleanly without committing draft expression.
    click_id(&mut renderer, "sketch.dim_edit.cancel").map_err(|e| format!("cancel click: {e}"))?;
    assert!(
        renderer
            .element_rect_physical("sketch.dim_edit.popover")
            .is_none(),
        "clicking Cancel must close #sketch.dim_edit.popover"
    );
    let bridge_snap = renderer
        .bridge
        .lock()
        .map_err(|e| e.to_string())?
        .latest
        .clone();
    let (sk_after, _) = bridge_snap
        .active_sketch
        .as_ref()
        .ok_or_else(|| "missing active_sketch on bridge".to_owned())?;
    assert!(
        (sk_after.get_point(p1).map_err(|e| e.to_string())?.xy[0] - 10.0).abs() < 1e-6,
        "Cancel must preserve original constraint value (10.0 mm)"
    );

    // Sync host state with closed popover, then re-open, type "24", and press Enter to commit.
    state.sketch_dim_edit = None;
    let _ = renderer.render_frame(&state, false, None)?;
    assert!(state.open_sketch_dim_edit(dim_cid, [260.0, 220.0]));
    let _ = renderer.render_frame(&state, false, None)?;
    click_id(&mut renderer, "sketch.dim_edit").map_err(|e| format!("reopen focus click: {e}"))?;
    renderer
        .doc
        .handle_ui_event(UiEvent::KeyDown(BlitzKeyEvent {
            key: Key::Named(NamedKey::Enter),
            code: Code::Enter,
            modifiers: Modifiers::empty(),
            location: Location::Standard,
            is_auto_repeating: false,
            is_composing: false,
            state: KeyState::Pressed,
            text: None,
        }));
    let _ = renderer.doc.poll(None);
    renderer.doc.resolve_and_settle(0.0, None);
    assert!(
        renderer
            .element_rect_physical("sketch.dim_edit.popover")
            .is_none(),
        "pressing Enter must commit and close #sketch.dim_edit.popover"
    );
    Ok(())
}

#[test]
fn g1d2_virtual_feature_tree_rollback_cascade_and_part_collectors_dom() -> Result<(), String> {
    use crate::state::{FeatureBuilderKind, InspectorPanel, PartCollectorTarget, ToolSetupKind};
    use calibr::model::CstDocument;

    let src = concat!(
        "calibr 1\nunits mm\nlifecycle in_work\nbody 1 \"Plate\"\n",
        "config 1 \"Default\" {\n}\n",
        "feature 1 box \"Base 1\" body=1 {\n",
        "    width = 40 mm\n    depth = 30 mm\n    height = 10 mm\n}\n",
        "feature 2 hole \"Mount Hole\" body=1 deps=1 {\n",
        "    diameter = 6 mm\n    depth = through\n    entry_point = [20 mm, 15 mm, 10 mm]\n    direction = [0, 0, -1]\n}\n",
        "feature 3 fillet \"Fillet 3\" body=1 deps=2 {\n",
        "    radius = 1 mm\n    edges = sharp\n}\n",
    );
    let mut state = StudioState::default();
    state.history.doc = CstDocument::parse(src).map_err(|e| e.to_string())?;
    let _ = state.evaluate_and_sync_scene().map_err(|e| e.to_string())?;
    state.left_dock_open = true;
    state.rollback_index = Some(1);
    state.hovered_feature_id = Some(2);
    state.cascade_dialog = Some(("Extrude 2".to_string(), vec!["Fillet 3".to_string()]));
    state.cascade_blocked_feature = Some((2, vec![3]));

    let mut renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
    for sem_id in [
        "sidebar.features.tree",
        "sidebar.rollback_bar",
        "cascade.suppress_dependents",
        "cascade.cancel",
    ] {
        assert!(
            renderer.element_rect_physical(sem_id).is_some(),
            "missing feature tree semantic id '{sem_id}'"
        );
    }

    // Open FeatureBuilder(Extrude) with OffsetFromSurface + Direction 2 + Thin Feature.
    state.cascade_dialog = None;
    state.open_feature_builder(FeatureBuilderKind::Extrude);
    if let InspectorPanel::FeatureBuilder(ref mut fb) = state.inspector {
        fb.end_condition = "Offset from Surface".to_string();
        fb.direction2_enabled = true;
        fb.thin_feature = true;
    }
    let _ = renderer.render_frame(&state, false, None)?;
    for sem_id in [
        "feature.collector.body",
        "feature.end_condition",
        "feature.collector.face",
        "feature.offset_from_surface",
        "feature.draft_angle",
        "feature.direction2",
        "feature.direction2_distance",
        "feature.thin_feature",
        "feature.thin_wall",
        "feature.apply",
    ] {
        assert!(
            renderer.element_rect_physical(sem_id).is_some(),
            "missing Extrude collector/SOTA semantic id '{sem_id}'"
        );
    }

    // Open FeatureBuilder(Hole) with ISO Metric standard -> verify PopoverSelects.
    state.open_feature_builder(FeatureBuilderKind::Hole);
    if let InspectorPanel::FeatureBuilder(ref mut fb) = state.inspector {
        fb.hole_standard = "ISO Metric".to_string();
    }
    let _ = renderer.render_frame(&state, false, None)?;
    for sem_id in [
        "feature.collector.face",
        "feature.hole_standard",
        "feature.hole_kind",
        "feature.hole_size",
        "feature.hole_fit",
    ] {
        assert!(
            renderer.element_rect_physical(sem_id).is_some(),
            "missing Hole Wizard semantic id '{sem_id}'"
        );
    }

    // Open ToolSetup(CircularPattern) -> verify Class B axis collector, equal_spacing & skip input.
    state.open_tool_setup(ToolSetupKind::CircularPattern);
    let _ = renderer.render_frame(&state, false, None)?;
    for sem_id in [
        "tool.part-more",
        "tool_setup.collector.body",
        "tool_setup.collector.axis",
        "tool_setup.primary",
        "tool_setup.secondary",
        "tool_setup.equal_spacing",
        "tool_setup.skip_instances",
        "tool_setup.apply",
    ] {
        assert!(
            renderer.element_rect_physical(sem_id).is_some(),
            "missing CircularPattern semantic id '{sem_id}'"
        );
    }

    // Rollback before a nested sketch at index 0 must still render `sidebar.rollback_bar`.
    let nested_sketch_src = concat!(
        "calibr 1\nunits mm\nlifecycle in_work\nbody 1 \"Plate\"\n",
        "feature 1 sketch \"Sk1\" {\n    plane = xy\n    width = 20 mm\n    height = 20 mm\n}\n",
        "feature 2 extrude \"Boss\" body=1 deps=1 {\n",
        "    plane = xy\n    width = 20 mm\n    height = 20 mm\n    distance = 10 mm\n",
        "}\n",
    );
    let mut nested_state = StudioState::default();
    nested_state.history.doc = CstDocument::parse(nested_sketch_src).map_err(|e| e.to_string())?;
    nested_state.active_config_id = None;
    let _ = nested_state
        .evaluate_and_sync_scene()
        .map_err(|e| e.to_string())?;
    nested_state.left_dock_open = true;
    nested_state.rollback_index = Some(0);
    let nested_renderer = PersistentStudioRenderer::new(&nested_state, 1280, 720, 1.0)?;
    assert!(
        nested_renderer
            .element_rect_physical("sidebar.rollback_bar")
            .is_some(),
        "sidebar.rollback_bar must stay visible when rolled back at nested sketch"
    );

    // Verify dom_h invalidation on feature tree UI state mutations.
    let rect = [0, 0, 1280, 720];
    let base_h = state_render_digests(&state, rect).0;
    state.active_part_collector = Some(PartCollectorTarget::ToolAxis);
    let after_col = state_render_digests(&state, rect).0;
    assert_ne!(base_h, after_col, "active_part_collector must update dom_h");

    state.renaming_feature = Some((2, "Renamed".to_string()));
    let after_ren = state_render_digests(&state, rect).0;
    assert_ne!(after_col, after_ren, "renaming_feature must update dom_h");

    state.collapsed_features.insert(2);
    let after_colp = state_render_digests(&state, rect).0;
    assert_ne!(
        after_ren, after_colp,
        "collapsed_features must update dom_h"
    );

    state.hovered_feature_id = Some(3);
    let after_hov = state_render_digests(&state, rect).0;
    assert_ne!(
        after_colp, after_hov,
        "hovered_feature_id must update dom_h"
    );
    Ok(())
}

#[test]
fn ui_click_id_switches_workspace_via_real_dioxus_onclick() -> Result<(), String> {
    let mut state = StudioState::blank();
    assert_eq!(state.workspace, WorkspaceMode::Part);
    let mut renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
    let frame_before = renderer.render_frame(&state, false, None)?.to_vec();

    let clicked = renderer.ui_click_id("rail.assembly", &mut state)?;
    assert!(clicked[0] > 0.0 && clicked[1] > 0.0);
    assert_eq!(state.workspace, WorkspaceMode::Assembly);

    let frame_after = renderer.render_frame(&state, false, None)?;
    assert_ne!(
        frame_before.as_slice(),
        frame_after,
        "clicking rail.assembly must re-render the Assembly workbench"
    );
    assert!(
        renderer.ui_click_id("does.not.exist", &mut state).is_err(),
        "missing DOM element must return a descriptive error"
    );
    Ok(())
}

#[test]
fn ui_click_and_type_drive_motion_slider_joint_through_dom_events() -> Result<(), String> {
    use calibr::model::CstDocument;

    use crate::motion::MotionJointKind;

    let cst_src = concat!(
        "calibr 1\nunits mm\nlifecycle in_work\nbody 1 \"Plate\"\n",
        "feature 1 sketch \"Sk1\" {\n    plane = xy\n    width = 20 mm\n    height = 20 mm\n}\n",
        "feature 2 extrude \"Boss\" body=1 deps=1 {\n",
        "    plane = xy\n    width = 20 mm\n    height = 20 mm\n    distance = 10 mm\n",
        "}\n",
    );
    let mut state = StudioState::default();
    state.history.doc = CstDocument::parse(cst_src).map_err(|e| e.to_string())?;
    state.active_config_id = None;
    let _ = state.evaluate_and_sync_scene().map_err(|e| e.to_string())?;
    let metrics = compute_layout(&state, 1280, 720);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);

    let mut renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
    let _ = renderer.ui_click_id("rail.motion", &mut state)?;
    assert_eq!(state.workspace, WorkspaceMode::Motion);

    let _ = renderer.ui_click_id("motion.add_slider", &mut state)?;
    assert_eq!(state.motion.joints.len(), 1);
    assert_eq!(state.motion.joints[0].kind, MotionJointKind::SliderForce);

    let _ = renderer.ui_type_into_id("motion.joint_force", "0.015", true, &mut state)?;
    assert!(
        (state.motion.joints[0].force_n - 0.015).abs() < 1e-6,
        "expected Slider force 0.015 after real DOM type+Enter, got {}",
        state.motion.joints[0].force_n
    );
    let _ = renderer.render_frame(&state, false, None)?;
    Ok(())
}

#[test]
fn ui_select_popover_option_opens_portal_selects_option_and_escape_dismisses() -> Result<(), String>
{
    use calibr::sim::ElementOrder;

    use crate::state::{InspectorPanel, SimBrowserSelection};

    let mut state = StudioState::blank();
    state.set_workspace(WorkspaceMode::Sim);
    state.sim_setup.selected_node = SimBrowserSelection::GlobalMesh;
    state.inspector = InspectorPanel::SimSetup;
    let metrics = compute_layout(&state, 1280, 720);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);

    let mut renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
    assert_eq!(state.sim_setup.element_order, ElementOrder::Tet4);

    let _ = renderer.ui_click_id("sim.element_order", &mut state)?;
    assert!(
        renderer
            .element_rect_physical("shell.overlay_portal")
            .is_some(),
        "clicking sim.element_order must open #shell.overlay_portal"
    );
    renderer.ui_key_press("Escape", &mut state)?;
    assert!(
        renderer
            .element_rect_physical("shell.overlay_portal")
            .is_none(),
        "Escape key_press must close #shell.overlay_portal"
    );

    let opt_pos =
        renderer.ui_select_popover_option("sim.element_order", "sim.order.tet10", &mut state)?;
    assert!(opt_pos[0] > 0.0 && opt_pos[1] > 0.0);
    assert_eq!(state.sim_setup.element_order, ElementOrder::Tet10Straight);
    assert!(
        renderer
            .element_rect_physical("shell.overlay_portal")
            .is_none(),
        "selecting option must close #shell.overlay_portal"
    );
    let _ = renderer.render_frame(&state, false, None)?;
    Ok(())
}

#[test]
fn ui_motion_panel_and_lower_panel_tabs_fit_without_clipping_at_1440p()
-> Result<(), Box<dyn std::error::Error>> {
    let mut state = StudioState::blank();
    state
        .open_sample("mounting-bracket")
        .map_err(|e| e.to_string())?;
    let shcs_bid = state
        .insert_hardware_fastener("ISO 4762 SHCS", "M10", 25.0)
        .map_err(|e| e.to_string())?;
    let comp = state
        .assembly_components
        .get(&shcs_bid)
        .ok_or("missing inserted ISO 4762 SHCS component")?;
    assert_eq!(comp.name, "ISO4762-M10-25");
    assert!(
        !comp.name.contains("(ISO 4762)"),
        "fastener label must not duplicate ISO 4762: {}",
        comp.name
    );

    let metrics = compute_layout(&state, 1280, 720);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);
    let mut renderer = PersistentStudioRenderer::new(&state, 1280, 720, 2.0)?;
    let _ = renderer.ui_click_id("rail.motion", &mut state)?;
    let _ = renderer.ui_click_id("motion.add_slider", &mut state)?;
    let _ = renderer.ui_click_id("motion.open_timeline", &mut state)?;
    let _ = renderer.ui_click_id("motion.run", &mut state)?;

    assert!(
        renderer.element_rect_physical("motion.timeline").is_none(),
        "duplicated right-dock Step slider must collapse while Lower Panel Timeline is open"
    );
    assert!(
        renderer
            .element_rect_physical("lower_panel.timeline.slider")
            .is_some(),
        "Lower Panel timeline slider must remain mounted"
    );

    let jobs_tab = renderer
        .element_rect_physical("lower_panel.tab.jobs")
        .ok_or("missing lower_panel.tab.jobs")?;
    let conv_tab = renderer
        .element_rect_physical("lower_panel.tab.convergence")
        .ok_or("missing lower_panel.tab.convergence")?;
    let timeline_tab = renderer
        .element_rect_physical("lower_panel.tab.timeline")
        .ok_or("missing lower_panel.tab.timeline")?;
    assert!(
        jobs_tab[2] >= 140.0,
        "Jobs / Output tab clipped too narrow: {jobs_tab:?}"
    );
    assert!(
        jobs_tab[0] + jobs_tab[2] <= conv_tab[0] + 1.0
            && conv_tab[0] + conv_tab[2] <= timeline_tab[0] + 1.0,
        "Lower panel tabs must lay out without overlap: jobs={jobs_tab:?}, conv={conv_tab:?}, timeline={timeline_tab:?}"
    );

    let (_, phys_h) = renderer.physical_dimensions();
    let max_bottom = (phys_h as f32) - 56.0;
    for id in [
        "motion.fixed.1",
        "motion.fixed.5",
        "motion.open_timeline",
        "motion.status",
    ] {
        let rect = renderer
            .element_rect_physical(id)
            .ok_or_else(|| format!("missing `{id}` in Motion panel"))?;
        assert!(
            rect[1] >= 0.0 && rect[1] + rect[3] <= max_bottom,
            "`{id}` clipped vertically at 1440p (max_bottom={max_bottom}): {rect:?}"
        );
        assert!(
            rect[0] + rect[2] <= 2560.0,
            "`{id}` clipped horizontally at 1440p: {rect:?}"
        );
    }
    Ok(())
}

#[test]
fn ui_sim_mesh_generate_and_fos_limit_update_live_state() -> Result<(), Box<dyn std::error::Error>>
{
    use calibr::model::CstDocument;

    use crate::state::{InspectorPanel, SimBrowserSelection, SimSetupTab};

    let cst_src = concat!(
        "calibr 1\nunits mm\nlifecycle in_work\nbody 1 \"Plate\"\n",
        "feature 1 sketch \"Sk1\" {\n    plane = xy\n    width = 40 mm\n    height = 10 mm\n}\n",
        "feature 2 extrude \"Boss\" body=1 deps=1 {\n",
        "    plane = xy\n    width = 40 mm\n    height = 10 mm\n    distance = 10 mm\n}\n",
    );
    let mut state = StudioState::default();
    state.history.doc = CstDocument::parse(cst_src).map_err(|e| e.to_string())?;
    state.active_config_id = None;
    let _ = state.evaluate_and_sync_scene().map_err(|e| e.to_string())?;
    state.set_workspace(WorkspaceMode::Sim);
    state.sim_setup.selected_node = SimBrowserSelection::GlobalMesh;
    state.inspector = InspectorPanel::SimSetup;
    let metrics = compute_layout(&state, 1280, 720);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);

    let mut renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
    let _ = renderer.ui_click_id("sim.mesh.generate", &mut state)?;
    assert!(!state.sim_setup.is_solving);
    assert!(
        state.sim_setup.last_fea_mesh.is_some(),
        "clicking sim.mesh.generate must populate sim_setup.last_fea_mesh"
    );
    assert!(
        !state.sim_mesh_wireframe_lines.is_empty(),
        "clicking sim.mesh.generate must populate sim_mesh_wireframe_lines"
    );

    state.sim_setup.selected_node = SimBrowserSelection::Results;
    state.sim_setup.active_tab = SimSetupTab::Results;
    let _ = renderer.render_frame(&state, false, None)?;
    let _ = renderer.ui_type_into_id("sim.fos_limit", "2.5", true, &mut state)?;
    assert!(
        (state.sim_setup.fos_threshold - 2.5).abs() < 1e-6,
        "typing 2.5 into sim.fos_limit must update fos_threshold, got {}",
        state.sim_setup.fos_threshold
    );
    Ok(())
}

fn encode_rgba_png_file(
    path: &std::path::Path,
    w: u32,
    h: u32,
    rgba: &[u8],
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, w, h);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header()?;
        writer.write_image_data(rgba)?;
    }
    std::fs::write(path, out)?;
    Ok(())
}

#[test]
fn ui_insert_part_renders_fastener_2d_3d_catalog_preview() -> Result<(), Box<dyn std::error::Error>>
{
    use crate::state::{InspectorPanel, ToolSetupKind};

    let mut state = StudioState::blank();
    state
        .open_sample("mounting-bracket")
        .map_err(|e| e.to_string())?;
    let metrics = compute_layout(&state, 1280, 720);
    state.set_viewport_size(metrics.viewport_rect[2], metrics.viewport_rect[3]);

    let mut renderer = PersistentStudioRenderer::new(&state, 1280, 720, 2.0)?;
    let _ = renderer.ui_click_id("rail.assembly", &mut state)?;
    assert_eq!(state.workspace, WorkspaceMode::Assembly);

    let _ = renderer.ui_click_id("tool.insert-part", &mut state)?;
    assert!(matches!(
        &state.inspector,
        InspectorPanel::ToolSetup(ts) if ts.kind == ToolSetupKind::AssemblyInsert
    ));

    let (phys_w, phys_h) = renderer.physical_dimensions();
    let max_bottom = (phys_h as f32) - 56.0;
    let inspector_left_phys =
        (phys_w as f32) - (compute_layout(&state, 1280, 720).right_inspector_px as f32) * 2.0;

    let assert_preview_and_footer_fit = |r: &PersistentStudioRenderer,
                                         label: &str|
     -> Result<(), Box<dyn std::error::Error>> {
        for id in [
            "tool_setup.hw_preview",
            "tool_setup.hw_preview_3d",
            "tool_setup.hw_preview_2d",
            "tool_setup.cancel",
            "tool_setup.apply",
        ] {
            let rect = r
                .element_rect_physical(id)
                .ok_or_else(|| format!("[{label}] missing `{id}` in Insert Part inspector"))?;
            assert!(
                rect[2] > 10.0 && rect[3] > 10.0,
                "[{label}] `{id}` has degenerate rect: {rect:?}"
            );
            assert!(
                rect[0] >= inspector_left_phys - 2.0 && rect[0] + rect[2] <= (phys_w as f32) + 2.0,
                "[{label}] `{id}` overflowed inspector width ({inspector_left_phys}..{phys_w}): {rect:?}"
            );
            assert!(
                rect[1] >= 0.0 && rect[1] + rect[3] <= max_bottom + 2.0,
                "[{label}] `{id}` clipped vertically (max_bottom={max_bottom}): {rect:?}"
            );
        }
        Ok(())
    };

    assert_preview_and_footer_fit(&renderer, "ISO 4762 SHCS M8x20")?;

    let frame_m8_20 = renderer.render_frame(&state, false, None)?.to_vec();
    if let Some(out_path) = std::env::var_os("CALIBR_PREVIEW_CHECK_PNG") {
        encode_rgba_png_file(
            std::path::Path::new(&out_path),
            phys_w,
            phys_h,
            &frame_m8_20,
        )?;
    }

    // Also verify 1280x720@1.0 layout fits without clipping Cancel / Apply.
    let renderer_1x = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
    for id in [
        "tool_setup.hw_preview",
        "tool_setup.hw_preview_3d",
        "tool_setup.hw_preview_2d",
        "tool_setup.cancel",
        "tool_setup.apply",
    ] {
        let rect = renderer_1x
            .element_rect_physical(id)
            .ok_or_else(|| format!("missing `{id}` at 1280x720@1.0"))?;
        assert!(
            rect[1] >= 0.0 && rect[1] + rect[3] <= 720.0 - 28.0 + 1.0,
            "`{id}` clipped at 1280x720@1.0: {rect:?}"
        );
    }

    // Switch Size M8 -> M12 and verify rendered pixels update.
    let _ = renderer.ui_select_popover_option(
        "tool_setup.assembly_hw_size",
        "tool_setup.assembly_hw_size.m12",
        &mut state,
    )?;
    let frame_m12_20 = renderer.render_frame(&state, false, None)?.to_vec();
    assert_ne!(
        frame_m8_20, frame_m12_20,
        "changing fastener Size M8 -> M12 must update preview pixels"
    );

    // Edit Length 20 -> 45 and verify rendered pixels update.
    let _ = renderer.ui_type_into_id("tool_setup.assembly_hw_len", "45", false, &mut state)?;
    let frame_m12_45 = renderer.render_frame(&state, false, None)?.to_vec();
    assert_ne!(
        frame_m12_20, frame_m12_45,
        "changing fastener Length 20 -> 45 must update preview pixels"
    );

    // Switch through all remaining catalog families and confirm rendered updates & unclipped layout.
    let mut prev_frame = frame_m12_45;
    for (opt_id, label) in [
        (
            "tool_setup.assembly_hw_kind.asme_b18_3_shcs",
            "ASME B18.3 SHCS",
        ),
        (
            "tool_setup.assembly_hw_kind.asme_b18_2_1_hex_bolt",
            "ASME B18.2.1 Hex Bolt",
        ),
        (
            "tool_setup.assembly_hw_kind.asme_b18_2_2_hex_nut",
            "ASME B18.2.2 Hex Nut",
        ),
        (
            "tool_setup.assembly_hw_kind.asme_b18_21_1_washer",
            "ASME B18.21.1 Washer",
        ),
        (
            "tool_setup.assembly_hw_kind.din_7991_countersunk",
            "DIN 7991 Countersunk",
        ),
    ] {
        let _ =
            renderer.ui_select_popover_option("tool_setup.assembly_hw_kind", opt_id, &mut state)?;
        assert_preview_and_footer_fit(&renderer, label)?;
        let next_frame = renderer.render_frame(&state, false, None)?.to_vec();
        assert_ne!(
            prev_frame, next_frame,
            "switching Catalog to {label} must update rendered pixels"
        );
        prev_frame = next_frame;
    }

    state.theme = ThemeMode::Light;
    let light_frame = renderer.render_frame(&state, false, None)?.to_vec();
    assert_ne!(
        prev_frame, light_frame,
        "switching Light theme must update preview pixels"
    );

    // Switching Source to Part File hides the fastener catalog preview.
    let _ = renderer.ui_select_popover_option(
        "tool_setup.assembly_source",
        "tool_setup.assembly_source.part_file",
        &mut state,
    )?;
    let _ = renderer.render_frame(&state, false, None)?;
    assert!(
        renderer
            .element_rect_physical("tool_setup.hw_preview")
            .is_none(),
        "fastener preview must hide when Source == Part File"
    );

    Ok(())
}
